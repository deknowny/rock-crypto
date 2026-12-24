//! MTProto DH-2048 key agreement (auth key creation).
//!
//! Implements the client side of the Diffie–Hellman exchange from the MTProto
//! auth-key handshake (<https://core.telegram.org/mtproto/auth_key>): parameter
//! validation of `(dh_prime, g)`, validation of the peer value `g_a`,
//! computation of the client value `g_b = g^b mod p`, and of the shared secret
//! `auth_key = g_a^b mod p`.
//!
//! # Validation
//!
//! Following the MTProto documentation, a [`Group`] requires
//! `2^2047 < p < 2^2048`, `g ∈ {2..7}` generating the subgroup of order
//! `(p-1)/2` (the quadratic-residue condition on `p mod 4g`), and `p` a safe
//! prime. Telegram's known prime ([`TELEGRAM_PRIME`]) is accepted directly;
//! any other prime is checked with a variable-time test (public data): trial
//! division, Miller–Rabin on `q = (p-1)/2` with fixed small-prime bases, then
//! the Pocklington criterion `2^(p-1) ≡ 1 (mod p)`, which proves `p` prime
//! once `q` is prime. Fixed Miller–Rabin bases are a heuristic against
//! adversarially constructed `q`; protocol code should prefer requiring
//! [`TELEGRAM_PRIME`].
//!
//! Public values must satisfy `1 < x < p - 1` and
//! `2^(2048-64) <= x <= p - 2^(2048-64)`, for `g_a` as well as for our own
//! `g_b` (the caller draws a new exponent when [`Error::GeneratedValueOutOfRange`]
//! is returned).
//!
//! # Constant-Time Scope and Zeroization
//!
//! Exponentiation with the secret exponent uses [`Modulus::pow_ct`].
//! [`PrivateExponent`] and [`SharedSecret`] wipe their bytes on drop with the
//! crate's best-effort zeroization helper (see `crate::zeroize` for limits).
//! Validation results are declassified: they concern public protocol values.

use core::fmt;

use crate::bignum::{self, Modulus, U2048};
use crate::zeroize::{self, Wiped};

#[cfg(test)]
mod tests;

/// Length in bytes of the DH prime, public values, and shared secret.
pub const PRIME_LEN: usize = 256;

/// Telegram's fixed 2048-bit DH prime (`dh_prime` in `server_DH_inner_data`), a
/// known safe prime. Groups built on it skip the probabilistic primality test.
#[rustfmt::skip]
pub const TELEGRAM_PRIME: [u8; PRIME_LEN] = [
    0xc7, 0x1c, 0xae, 0xb9, 0xc6, 0xb1, 0xc9, 0x04, 0x8e, 0x6c, 0x52, 0x2f,
    0x70, 0xf1, 0x3f, 0x73, 0x98, 0x0d, 0x40, 0x23, 0x8e, 0x3e, 0x21, 0xc1,
    0x49, 0x34, 0xd0, 0x37, 0x56, 0x3d, 0x93, 0x0f, 0x48, 0x19, 0x8a, 0x0a,
    0xa7, 0xc1, 0x40, 0x58, 0x22, 0x94, 0x93, 0xd2, 0x25, 0x30, 0xf4, 0xdb,
    0xfa, 0x33, 0x6f, 0x6e, 0x0a, 0xc9, 0x25, 0x13, 0x95, 0x43, 0xae, 0xd4,
    0x4c, 0xce, 0x7c, 0x37, 0x20, 0xfd, 0x51, 0xf6, 0x94, 0x58, 0x70, 0x5a,
    0xc6, 0x8c, 0xd4, 0xfe, 0x6b, 0x6b, 0x13, 0xab, 0xdc, 0x97, 0x46, 0x51,
    0x29, 0x69, 0x32, 0x84, 0x54, 0xf1, 0x8f, 0xaf, 0x8c, 0x59, 0x5f, 0x64,
    0x24, 0x77, 0xfe, 0x96, 0xbb, 0x2a, 0x94, 0x1d, 0x5b, 0xcd, 0x1d, 0x4a,
    0xc8, 0xcc, 0x49, 0x88, 0x07, 0x08, 0xfa, 0x9b, 0x37, 0x8e, 0x3c, 0x4f,
    0x3a, 0x90, 0x60, 0xbe, 0xe6, 0x7c, 0xf9, 0xa4, 0xa4, 0xa6, 0x95, 0x81,
    0x10, 0x51, 0x90, 0x7e, 0x16, 0x27, 0x53, 0xb5, 0x6b, 0x0f, 0x6b, 0x41,
    0x0d, 0xba, 0x74, 0xd8, 0xa8, 0x4b, 0x2a, 0x14, 0xb3, 0x14, 0x4e, 0x0e,
    0xf1, 0x28, 0x47, 0x54, 0xfd, 0x17, 0xed, 0x95, 0x0d, 0x59, 0x65, 0xb4,
    0xb9, 0xdd, 0x46, 0x58, 0x2d, 0xb1, 0x17, 0x8d, 0x16, 0x9c, 0x6b, 0xc4,
    0x65, 0xb0, 0xd6, 0xff, 0x9c, 0xa3, 0x92, 0x8f, 0xef, 0x5b, 0x9a, 0xe4,
    0xe4, 0x18, 0xfc, 0x15, 0xe8, 0x3e, 0xbe, 0xa0, 0xf8, 0x7f, 0xa9, 0xff,
    0x5e, 0xed, 0x70, 0x05, 0x0d, 0xed, 0x28, 0x49, 0xf4, 0x7b, 0xf9, 0x59,
    0xd9, 0x56, 0x85, 0x0c, 0xe9, 0x29, 0x85, 0x1f, 0x0d, 0x81, 0x15, 0xf6,
    0x35, 0xb1, 0x05, 0xee, 0x2e, 0x4e, 0x15, 0xd0, 0x4b, 0x24, 0x54, 0xbf,
    0x6f, 0x4f, 0xad, 0xf0, 0x34, 0xb1, 0x04, 0x03, 0x11, 0x9c, 0xd8, 0xe3,
    0xb9, 0x2f, 0xcc, 0x5b,
];

/// Distance from `0` and `p` that public values must keep: `2^(2048-64)`.
const SAFETY_BITS: usize = 2048 - 64;

/// Miller–Rabin rounds (fixed small-prime bases) for non-Telegram primes.
const MILLER_RABIN_BASES: [u64; 24] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
];

/// Errors returned by DH parameter validation and key agreement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The prime is not exactly [`PRIME_LEN`] bytes.
    InvalidPrimeLength {
        /// Supplied length.
        got: usize,
    },
    /// The prime is not in `(2^2047, 2^2048)` or is even.
    PrimeOutOfRange,
    /// The prime is not a safe prime (or not prime at all).
    PrimeNotSafe,
    /// The generator is not in `2..=7`.
    InvalidGenerator {
        /// Supplied generator.
        g: u32,
    },
    /// The generator does not generate the subgroup of order `(p-1)/2`
    /// (it is not a quadratic residue modulo `p`).
    GeneratorNotQuadraticResidue {
        /// Supplied generator.
        g: u32,
    },
    /// A public value encoding is longer than [`PRIME_LEN`] bytes.
    InvalidPublicValueLength {
        /// Supplied length.
        got: usize,
    },
    /// The peer's public value is outside the allowed range.
    PublicValueOutOfRange,
    /// Our own `g^b` is outside the allowed range; draw a new exponent.
    GeneratedValueOutOfRange,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPrimeLength { got } => {
                write!(f, "DH prime must be {PRIME_LEN} bytes, got {got}")
            }
            Self::PrimeOutOfRange => f.write_str("DH prime is not an odd 2048-bit number"),
            Self::PrimeNotSafe => f.write_str("DH prime is not a safe prime"),
            Self::InvalidGenerator { g } => write!(f, "DH generator {g} is not in 2..=7"),
            Self::GeneratorNotQuadraticResidue { g } => {
                write!(f, "DH generator {g} is not a quadratic residue modulo p")
            }
            Self::InvalidPublicValueLength { got } => {
                write!(f, "DH public value longer than {PRIME_LEN} bytes: {got}")
            }
            Self::PublicValueOutOfRange => f.write_str("DH public value is out of range"),
            Self::GeneratedValueOutOfRange => {
                f.write_str("generated DH public value is out of range; retry with a new exponent")
            }
        }
    }
}

impl core::error::Error for Error {}

/// A secret DH exponent `b`, 256 big-endian bytes.
///
/// Any 256-byte string is accepted (MTProto uses 2048 random bits); the caller
/// must supply bytes from a cryptographically secure RNG. Wiped on drop; no
/// `Debug` or `Clone`.
pub struct PrivateExponent([u8; PRIME_LEN]);

impl PrivateExponent {
    /// Wraps 256 random bytes as a secret exponent.
    #[must_use]
    pub fn from_bytes(mut bytes: [u8; PRIME_LEN]) -> Self {
        let bytes = Wiped(&mut bytes);
        Self(*bytes.0)
    }

    /// Returns the exponent bytes for crate-internal protocol code.
    pub(crate) fn expose(&self) -> &[u8; PRIME_LEN] {
        &self.0
    }
}

impl Drop for PrivateExponent {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

/// The DH shared secret `g_a^b mod p` as 256 big-endian bytes (the MTProto
/// `auth_key`). Wiped on drop; no `Debug` or `Clone`.
pub struct SharedSecret([u8; PRIME_LEN]);

impl SharedSecret {
    /// Returns the secret bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; PRIME_LEN] {
        &self.0
    }
}

impl Drop for SharedSecret {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

/// A validated MTProto DH group `(p, g)`.
#[derive(Clone, Debug)]
pub struct Group {
    modulus: Modulus<32>,
    g: u32,
    /// `2^(2048-64)`.
    low: U2048,
    /// `p - 2^(2048-64)`.
    high: U2048,
}

impl Group {
    /// Builds the group on [`TELEGRAM_PRIME`] with generator `g`.
    ///
    /// Only the generator conditions are checked; the prime is known safe.
    pub fn telegram(g: u32) -> Result<Self, Error> {
        Self::new(&TELEGRAM_PRIME, g)
    }

    /// Validates `(p, g)` as received in `server_DH_inner_data`.
    ///
    /// `p` must be exactly 256 big-endian bytes. Returns the first failing
    /// check as an [`Error`]. For primes other than [`TELEGRAM_PRIME`] this
    /// runs a variable-time safe-prime test costing a few dozen 2048-bit
    /// modular exponentiations.
    pub fn new(p: &[u8], g: u32) -> Result<Self, Error> {
        if p.len() != PRIME_LEN {
            return Err(Error::InvalidPrimeLength { got: p.len() });
        }
        let p_value =
            U2048::from_be_bytes(p).map_err(|_| Error::InvalidPrimeLength { got: p.len() })?;
        // 2^2047 < p < 2^2048: top bit set; p odd excludes p == 2^2047.
        if p_value.bit(2047) == 0 || p_value.bit(0) == 0 {
            return Err(Error::PrimeOutOfRange);
        }
        check_generator(&p_value, g)?;
        let modulus = Modulus::new(p_value).map_err(|_| Error::PrimeOutOfRange)?;
        if p != TELEGRAM_PRIME.as_slice() && !is_safe_prime_vartime(&modulus) {
            return Err(Error::PrimeNotSafe);
        }

        let low = U2048::power_of_two(SAFETY_BITS).map_err(|_| Error::PrimeOutOfRange)?;
        let high = p_value.sub_borrow(&low).0;
        Ok(Self {
            modulus,
            g,
            low,
            high,
        })
    }

    /// Returns the prime `p`.
    #[must_use]
    pub fn prime(&self) -> &U2048 {
        self.modulus.value()
    }

    /// Returns the generator `g`.
    #[must_use]
    pub fn generator(&self) -> u32 {
        self.g
    }

    pub(crate) fn modulus(&self) -> &Modulus<32> {
        &self.modulus
    }

    /// Parses and range-checks a peer public value (`g_a`).
    ///
    /// Accepts big-endian encodings of up to 256 bytes (MTProto may send
    /// minimal-length integers). Returns [`Error::InvalidPublicValueLength`]
    /// or [`Error::PublicValueOutOfRange`].
    pub fn check_public_value(&self, value: &[u8]) -> Result<U2048, Error> {
        let x = U2048::from_be_bytes_padded(value)
            .map_err(|_| Error::InvalidPublicValueLength { got: value.len() })?;
        if self.in_range(&x) {
            Ok(x)
        } else {
            Err(Error::PublicValueOutOfRange)
        }
    }

    /// Range condition on public values; the result is declassified.
    fn in_range(&self, x: &U2048) -> bool {
        let p = self.modulus.value();
        let one = U2048::ONE;
        let p_minus_1 = p.sub_borrow(&one).0;
        let basic = one.ct_lt(x).and(x.ct_lt(&p_minus_1));
        // low <= x <= high  <=>  !(x < low) && !(high < x)
        let safe = x.ct_lt(&self.low).not().and(self.high.ct_lt(x).not());
        basic.and(safe).declassify()
    }

    /// Computes our public value `g^b mod p` as 256 big-endian bytes.
    ///
    /// Returns [`Error::GeneratedValueOutOfRange`] when the value fails the
    /// MTProto range check; the caller must then draw a new exponent.
    pub fn public_value(&self, secret: &PrivateExponent) -> Result<[u8; PRIME_LEN], Error> {
        let _clear = zeroize::ClearStack::<{ bignum::WORK_STACK_2048 }>;
        self.public_value_core(secret)
    }

    #[inline(never)]
    fn public_value_core(&self, secret: &PrivateExponent) -> Result<[u8; PRIME_LEN], Error> {
        let g = U2048::from_u64(u64::from(self.g));
        let mut value = self
            .modulus
            .pow_ct(&g, secret.expose())
            .map_err(|_| Error::PrimeOutOfRange)?;
        let ok = self.in_range(&value);
        let out = value.to_be_array();
        value.zeroize();
        if ok {
            Ok(out)
        } else {
            Err(Error::GeneratedValueOutOfRange)
        }
    }

    /// Computes the shared secret `peer^b mod p` after validating `peer`.
    pub fn agree(&self, secret: &PrivateExponent, peer: &[u8]) -> Result<SharedSecret, Error> {
        let _clear = zeroize::ClearStack::<{ bignum::WORK_STACK_2048 }>;
        self.agree_core(secret, peer)
    }

    #[inline(never)]
    fn agree_core(&self, secret: &PrivateExponent, peer: &[u8]) -> Result<SharedSecret, Error> {
        let peer = self.check_public_value(peer)?;
        let mut shared = self
            .modulus
            .pow_ct(&peer, secret.expose())
            .map_err(|_| Error::PublicValueOutOfRange)?;
        let mut out = Wiped([0; PRIME_LEN]);
        let written = shared.write_be_bytes(&mut out.0);
        debug_assert!(written.is_ok());
        shared.zeroize();
        Ok(SharedSecret(out.0))
    }
}

/// Checks `g ∈ 2..=7` and the MTProto quadratic-residue condition on `p`.
///
/// From the MTProto docs: `p mod 8 = 7` for g = 2; `p mod 3 = 2` for g = 3;
/// no condition for g = 4; `p mod 5 ∈ {1, 4}` for g = 5; `p mod 24 ∈ {19, 23}`
/// for g = 6; `p mod 7 ∈ {3, 5, 6}` for g = 7.
fn check_generator(p: &U2048, g: u32) -> Result<(), Error> {
    let ok = match g {
        2 => p.rem_u64(8) == 7,
        3 => p.rem_u64(3) == 2,
        4 => true,
        5 => matches!(p.rem_u64(5), 1 | 4),
        6 => matches!(p.rem_u64(24), 19 | 23),
        7 => matches!(p.rem_u64(7), 3 | 5 | 6),
        _ => return Err(Error::InvalidGenerator { g }),
    };
    if ok {
        Ok(())
    } else {
        Err(Error::GeneratorNotQuadraticResidue { g })
    }
}

/// Variable-time safe-prime test for a public 2048-bit `p` (see module docs).
fn is_safe_prime_vartime(p_mod: &Modulus<32>) -> bool {
    let p = *p_mod.value();
    // p = 2q + 1 with q odd requires p = 3 (mod 4).
    if p.rem_u64(4) != 3 {
        return false;
    }
    let q = p.shr1();
    // Trial division of both p and q by small odd primes.
    for d in SMALL_PRIMES {
        if p.rem_u64(d) == 0 || q.rem_u64(d) == 0 {
            return false;
        }
    }
    let Ok(q_mod) = Modulus::new(q) else {
        return false;
    };
    if !miller_rabin_vartime(&q_mod) {
        return false;
    }
    // Pocklington with q prime, q > sqrt(p): p is prime iff 2^(p-1) = 1 mod p
    // and gcd(2^2 - 1, p) = 1 (p is not divisible by 3, checked above).
    let p_minus_1: [u8; PRIME_LEN] = p.sub_borrow(&U2048::ONE).0.to_be_array();
    matches!(p_mod.pow_public_vartime(&U2048::from_u64(2), &p_minus_1), Ok(r) if r == U2048::ONE)
}

const SMALL_PRIMES: [u64; 53] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251,
];

/// Miller–Rabin with [`MILLER_RABIN_BASES`] on an odd public `n > 89`.
fn miller_rabin_vartime(n_mod: &Modulus<32>) -> bool {
    let n = *n_mod.value();
    let n_minus_1 = n.sub_borrow(&U2048::ONE).0;
    let mut d = n_minus_1;
    let mut s = 0;
    while d.bit(0) == 0 {
        d = d.shr1();
        s += 1;
    }
    let d_bytes: [u8; PRIME_LEN] = d.to_be_array();
    let two_bytes = [2u8];
    'bases: for base in MILLER_RABIN_BASES {
        let Ok(mut x) = n_mod.pow_public_vartime(&U2048::from_u64(base), &d_bytes) else {
            return false;
        };
        if x == U2048::ONE || x == n_minus_1 {
            continue;
        }
        for _ in 1..s {
            x = match n_mod.pow_public_vartime(&x, &two_bytes) {
                Ok(value) => value,
                Err(_) => return false,
            };
            if x == n_minus_1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}
