//! MTProto 2FA SRP client proof (`inputCheckPasswordSRP`).
//!
//! Implements the algorithm
//! `passwordKdfAlgoSHA256SHA256PBKDF2HMACSHA512iter100000SHA256ModPow` from
//! <https://core.telegram.org/api/srp>:
//!
//! ```text
//! H(data)         = SHA256(data)
//! SH(data, salt)  = H(salt | data | salt)
//! PH1(pw, s1, s2) = SH(SH(pw, s1), s2)
//! PH2(pw, s1, s2) = SH(PBKDF2(SHA512, PH1(pw, s1, s2), s1, 100000), s2)
//! x  = PH2            v  = g^x mod p
//! k  = H(p | g)       A  = g^a mod p        u = H(A | B)
//! t  = (B - k v) mod p                      S = t^(a + u x) mod p
//! K  = H(S)
//! M1 = H(H(p) xor H(g) | H(salt1) | H(salt2) | A | B | K)
//! ```
//!
//! with `p`, `g`, `A`, `B`, `S` padded to 256 big-endian bytes.
//!
//! The big-number math is implemented here on top of [`crate::bignum`]; the
//! hash primitives come from a caller-supplied [`SrpHash`] backend because
//! `rock` has no SHA-2 yet.
//!
//! # Constant-Time Scope and Zeroization
//!
//! The password-derived `x`, the exponent `a + u x`, `S`, and `K` are secret:
//! they are only processed with constant-time bignum operations
//! ([`Modulus::pow_ct`], Montgomery multiplication, masked add/sub) and wiped
//! after use. Checks on `p`, `g`, `B`, and `u` concern public values and may
//! return early. The hash backend's own constant-time properties are the
//! backend's responsibility.

use core::fmt;

use crate::bignum::{self, Modulus, U2048};
use crate::dh::{self, PrivateExponent};
use crate::zeroize;

#[cfg(test)]
mod tests;

/// Length in bytes of `p` and of the padded values `g`, `A`, `B`, `S`.
pub const PRIME_LEN: usize = 256;

/// PBKDF2 iteration count fixed by the MTProto algorithm name.
pub const PBKDF2_ITERATIONS: u32 = 100_000;

/// Hash primitives needed by SRP.
///
/// Implementations must compute standard SHA-256 and PBKDF2-HMAC-SHA512.
/// `password` passed to [`SrpHash::pbkdf2_hmac_sha512`] is secret
/// password-derived material.
pub trait SrpHash {
    /// Returns `SHA256(parts[0] | parts[1] | ...)`.
    fn sha256(&self, parts: &[&[u8]]) -> [u8; 32];

    /// Fills `out` with PBKDF2-HMAC-SHA512(`password`, `salt`, `iterations`).
    fn pbkdf2_hmac_sha512(&self, password: &[u8], salt: &[u8], iterations: u32, out: &mut [u8; 64]);
}

/// Errors returned by SRP computations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// `p` is not exactly [`PRIME_LEN`] bytes.
    InvalidPrimeLength {
        /// Supplied length.
        got: usize,
    },
    /// `p` is zero, one, or even.
    InvalidPrime,
    /// `g` is not in `2..=7`.
    InvalidGenerator {
        /// Supplied generator.
        g: u32,
    },
    /// `B` (`srp_B`) is longer than [`PRIME_LEN`] bytes.
    InvalidPublicValueLength {
        /// Supplied length.
        got: usize,
    },
    /// `B` is not in `1..p`.
    PublicValueOutOfRange,
    /// The private exponent `a` is zero.
    ZeroPrivateExponent,
    /// `A = g^a mod p` is zero (degenerate group).
    DegenerateClientValue,
    /// `u = H(A | B)` is zero.
    ZeroScrambler,
    /// `B - k v mod p` is zero.
    DegenerateServerValue,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPrimeLength { got } => {
                write!(f, "SRP prime must be {PRIME_LEN} bytes, got {got}")
            }
            Self::InvalidPrime => f.write_str("SRP prime is zero, one, or even"),
            Self::InvalidGenerator { g } => write!(f, "SRP generator {g} is not in 2..=7"),
            Self::InvalidPublicValueLength { got } => {
                write!(f, "SRP B longer than {PRIME_LEN} bytes: {got}")
            }
            Self::PublicValueOutOfRange => f.write_str("SRP B is not in 1..p"),
            Self::ZeroPrivateExponent => f.write_str("SRP private exponent is zero"),
            Self::DegenerateClientValue => f.write_str("SRP A is zero"),
            Self::ZeroScrambler => f.write_str("SRP u is zero"),
            Self::DegenerateServerValue => f.write_str("SRP B - k v is zero modulo p"),
        }
    }
}

impl core::error::Error for Error {}

/// SRP group parameters `(p, g)`.
#[derive(Clone, Debug)]
pub struct Group {
    modulus: Modulus<32>,
    p: [u8; PRIME_LEN],
    g: u32,
}

impl Group {
    /// Uses a fully validated MTProto DH group (safe prime, generator
    /// conditions), e.g. [`dh::Group::telegram`]. This is the recommended
    /// constructor.
    #[must_use]
    pub fn from_dh_group(group: &dh::Group) -> Self {
        Self {
            modulus: group.modulus().clone(),
            p: group.prime().to_be_array(),
            g: group.generator(),
        }
    }

    /// Accepts `(p, g)` with only structural checks: `p` is 256 bytes, odd,
    /// and greater than one; `g ∈ 2..=7`.
    ///
    /// The prime is **not** checked for primality or safety. Use this only for
    /// test vectors or after the caller has verified `p` (for example by
    /// comparing with [`dh::TELEGRAM_PRIME`]).
    pub fn new_unvalidated(p: &[u8], g: u32) -> Result<Self, Error> {
        let p: [u8; PRIME_LEN] = p
            .try_into()
            .map_err(|_| Error::InvalidPrimeLength { got: p.len() })?;
        if !(2..=7).contains(&g) {
            return Err(Error::InvalidGenerator { g });
        }
        let value = U2048::from_be_bytes(&p).map_err(|_| Error::InvalidPrime)?;
        let modulus = Modulus::new(value).map_err(|_| Error::InvalidPrime)?;
        Ok(Self { modulus, p, g })
    }

    /// Returns `g` as a reduced residue (`g mod p`, relevant for tiny test
    /// primes only).
    fn g_residue(&self) -> U2048 {
        self.modulus.reduce(&U2048::from_u64(u64::from(self.g)))
    }

    fn g_padded(&self) -> [u8; PRIME_LEN] {
        U2048::from_u64(u64::from(self.g)).to_be_array()
    }
}

/// The SRP client answer: `A` and `M1` for `inputCheckPasswordSRP`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Proof {
    /// `A = g^a mod p`, 256 big-endian bytes.
    pub a: [u8; PRIME_LEN],
    /// The client proof `M1`.
    pub m1: [u8; 32],
}

/// Computes `x = PH2(password, salt1, salt2)` (secret, 32 bytes).
fn ph2<H: SrpHash>(hash: &H, password: &[u8], salt1: &[u8], salt2: &[u8]) -> [u8; 32] {
    let mut inner = hash.sha256(&[salt1, password, salt1]);
    let mut ph1 = hash.sha256(&[salt2, &inner, salt2]);
    let mut stretched = [0u8; 64];
    hash.pbkdf2_hmac_sha512(&ph1, salt1, PBKDF2_ITERATIONS, &mut stretched);
    let x = hash.sha256(&[salt2, &stretched, salt2]);
    zeroize::bytes(&mut inner);
    zeroize::bytes(&mut ph1);
    zeroize::bytes(&mut stretched);
    x
}

/// Computes the password verifier `v = g^PH2(password, salt1, salt2) mod p`
/// (`new_password_hash` of `account.passwordInputSettings`), 256 bytes.
///
/// The caller must have extended `salt1` with its own random bytes as the
/// MTProto documentation requires.
pub fn password_verifier<H: SrpHash>(
    hash: &H,
    group: &Group,
    password: &[u8],
    salt1: &[u8],
    salt2: &[u8],
) -> [u8; PRIME_LEN] {
    let _clear = zeroize::ClearStack::<{ bignum::WORK_STACK_2048 }>;
    password_verifier_core(hash, group, password, salt1, salt2)
}

#[inline(never)]
fn password_verifier_core<H: SrpHash>(
    hash: &H,
    group: &Group,
    password: &[u8],
    salt1: &[u8],
    salt2: &[u8],
) -> [u8; PRIME_LEN] {
    let mut x = ph2(hash, password, salt1, salt2);
    let g = group.g_residue();
    // `g` is reduced by construction, so pow_ct cannot fail.
    let mut v = group.modulus.pow_ct(&g, &x).unwrap_or(U2048::ZERO);
    zeroize::bytes(&mut x);
    let out = v.to_be_array();
    v.zeroize();
    out
}

/// Computes the client proof for `account.password` data.
///
/// - `salt1`, `salt2`: the KDF salts of `current_algo`.
/// - `srp_b`: the server value `B` (`srp_B`), big-endian, at most 256 bytes;
///   must satisfy `0 < B < p`.
/// - `a`: 256 fresh random bytes from a CSPRNG used as the exponent `a`.
///
/// Fails with [`Error::PublicValueOutOfRange`] for bad `B`,
/// [`Error::ZeroScrambler`] when `u == 0`, and the other [`Error`] variants
/// for degenerate inputs.
pub fn compute_proof<H: SrpHash>(
    hash: &H,
    group: &Group,
    password: &[u8],
    salt1: &[u8],
    salt2: &[u8],
    srp_b: &[u8],
    a: &PrivateExponent,
) -> Result<Proof, Error> {
    let _clear = zeroize::ClearStack::<{ bignum::WORK_STACK_2048 }>;
    compute_proof_core(hash, group, password, salt1, salt2, srp_b, a)
}

#[inline(never)]
fn compute_proof_core<H: SrpHash>(
    hash: &H,
    group: &Group,
    password: &[u8],
    salt1: &[u8],
    salt2: &[u8],
    srp_b: &[u8],
    a: &PrivateExponent,
) -> Result<Proof, Error> {
    let modulus = &group.modulus;

    let b = U2048::from_be_bytes_padded(srp_b)
        .map_err(|_| Error::InvalidPublicValueLength { got: srp_b.len() })?;
    if b.ct_is_zero().declassify() || modulus.check_reduced(&b).is_err() {
        return Err(Error::PublicValueOutOfRange);
    }
    let a_bytes = a.expose();
    // Read in place: a `Uint` made for the comparison would be one more copy of `a` to wipe.
    if crate::constant_time_eq(a_bytes, &[0; PRIME_LEN]) {
        return Err(Error::ZeroPrivateExponent);
    }

    let g = group.g_residue();
    let g_padded = group.g_padded();
    let b_padded: [u8; PRIME_LEN] = b.to_be_array();

    // A = g^a. Public once sent, but computed with the secret exponent.
    let big_a = modulus.pow_ct(&g, a_bytes).map_err(map_internal)?;
    if big_a.ct_is_zero().declassify() {
        return Err(Error::DegenerateClientValue);
    }
    let a_padded: [u8; PRIME_LEN] = big_a.to_be_array();

    let u_bytes = hash.sha256(&[&a_padded, &b_padded]);
    if u_bytes.iter().all(|&byte| byte == 0) {
        return Err(Error::ZeroScrambler);
    }
    let k_bytes = hash.sha256(&[&group.p, &g_padded]);

    // x and v = g^x (secret).
    let mut x_bytes = ph2(hash, password, salt1, salt2);
    let mut v = modulus.pow_ct(&g, &x_bytes).map_err(map_internal)?;

    // t = (B - k v) mod p. k is a 256-bit hash, reduced first for small p.
    let k = modulus.reduce(&U2048::from_be_bytes_padded(&k_bytes).map_err(map_internal)?);
    let mut kv = modulus.mul(&k, &v).map_err(map_internal)?;
    let mut t = modulus.sub(&b, &kv).map_err(map_internal)?;
    v.zeroize();
    kv.zeroize();
    // t depends on the secret v, but t == 0 means B = k v, a degenerate server
    // value that must be rejected; the outcome is not secret in practice.
    if t.ct_is_zero().declassify() {
        t.zeroize();
        zeroize::bytes(&mut x_bytes);
        return Err(Error::DegenerateServerValue);
    }

    // exponent = a + u x as 33 limbs (2112 bits) -> 264 big-endian bytes.
    let mut exponent_limbs = [0u64; 33];
    let mut a_value = U2048::from_be_bytes(a_bytes).map_err(map_internal)?;
    exponent_limbs[..32].copy_from_slice(a_value.limbs());
    a_value.zeroize();
    let u_limbs = be32_to_limbs(&u_bytes);
    let mut x_limbs = be32_to_limbs(&x_bytes);
    zeroize::bytes(&mut x_bytes);
    // Cannot carry out: a < 2^2048 and u x < 2^512 fit in 2112 bits.
    let _ = bignum::add_product(&mut exponent_limbs, &u_limbs, &x_limbs);
    zeroize::u64s(&mut x_limbs);
    let mut exponent = [0u8; 33 * 8];
    for (index, limb) in exponent_limbs.iter().rev().enumerate() {
        exponent[index * 8..index * 8 + 8].copy_from_slice(&limb.to_be_bytes());
    }
    zeroize::u64s(&mut exponent_limbs);

    let mut s = modulus.pow_ct(&t, &exponent).map_err(map_internal)?;
    zeroize::bytes(&mut exponent);
    t.zeroize();
    let mut s_padded: [u8; PRIME_LEN] = s.to_be_array();
    s.zeroize();
    let mut k_a = hash.sha256(&[&s_padded]);
    zeroize::bytes(&mut s_padded);

    let h_p = hash.sha256(&[&group.p]);
    let h_g = hash.sha256(&[&g_padded]);
    let mut h_pg = [0u8; 32];
    for (out, (&left, &right)) in h_pg.iter_mut().zip(h_p.iter().zip(&h_g)) {
        *out = left ^ right;
    }
    let h_salt1 = hash.sha256(&[salt1]);
    let h_salt2 = hash.sha256(&[salt2]);
    let m1 = hash.sha256(&[&h_pg, &h_salt1, &h_salt2, &a_padded, &b_padded, &k_a]);
    zeroize::bytes(&mut k_a);

    Ok(Proof { a: a_padded, m1 })
}

/// Internal invariant failures map to the closest public error; they are
/// unreachable for validated inputs.
fn map_internal(_: bignum::Error) -> Error {
    Error::InvalidPrime
}

/// Converts 32 big-endian bytes into 4 little-endian limbs.
fn be32_to_limbs(bytes: &[u8; 32]) -> [u64; 4] {
    let mut limbs = [0u64; 4];
    for (index, limb) in limbs.iter_mut().enumerate() {
        let start = 32 - (index + 1) * 8;
        let mut word = [0u8; 8];
        word.copy_from_slice(&bytes[start..start + 8]);
        *limb = u64::from_be_bytes(word);
    }
    limbs
}
