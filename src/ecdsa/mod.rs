//! ECDSA over NIST P-256 and P-384 with SHA-256 / SHA-384 (FIPS 186-5 §6,
//! SEC 1 §4.1), deterministic signing per RFC 6979.
//!
//! # Verification
//!
//! [`VerificationAlgorithm::verify`] takes a SEC 1 uncompressed public key,
//! the message and a signature in one of two formats:
//!
//! - `FIXED`: `r || s`, each exactly the scalar length (32 or 48 bytes,
//!   big-endian, zero-padded), as in PKCS #11 and IEEE P1363;
//! - `ASN1`: DER `SEQUENCE { INTEGER r, INTEGER s }` with the same strictness
//!   as ring 0.17: minimal lengths (short form below 128, `0x81` only for
//!   128..=255, `0x82` only for 256..), minimal non-negative integers (a
//!   leading zero only when the next byte has its top bit set), no negative
//!   values, no trailing bytes inside or after the sequence.
//!
//! In both formats `r` and `s` must lie in `[1, n - 1]`. The public key must
//! be a valid point (see [`crate::ecdh`] for the exact rules). The message
//! digest is truncated to the leftmost `log2(n)` bits (SHA-384 with P-256)
//! or used whole (SHA-256 with P-384), then reduced mod `n`. Accepted inputs
//! match `ring::signature::ECDSA_*` exactly; this is checked against ring's
//! and Wycheproof's vectors. Verification handles public data only and is
//! variable time.
//!
//! # Signing
//!
//! [`SigningKey::sign`] derives the nonce with RFC 6979 §3.2 (HMAC-DRBG over
//! the same hash as the message digest), so signatures are deterministic and
//! need no random number generator; RFC 6979 Appendix A.2.5/A.2.6 vectors
//! are reproduced exactly. Scalar multiplication, nonce inversion and the
//! private-key arithmetic are constant time; see `audit/nist.md`. Rejection
//! of an out-of-range DRBG candidate (probability below `2^-32`) is the only
//! secret-derived branch and it reveals nothing beyond that rare event.

use core::fmt;

use crate::hash::Hash;
use crate::hmac;
use crate::nist::field::{Elem, FieldParams};
use crate::nist::p256::P256;
use crate::nist::p384::P384;
use crate::nist::point::{Curve, Point};
use crate::sha2::{self, Sha256, Sha384};
use crate::zeroize::{self, Wiped};

/// Largest scalar length (P-384) in bytes.
const MAX_SCALAR_LEN: usize = 48;
/// Largest uncompressed public key length (P-384) in bytes.
pub const MAX_PUBLIC_KEY_LEN: usize = 1 + 2 * MAX_SCALAR_LEN;
/// Largest signature length in bytes: a P-384 DER signature with both
/// integers needing a leading zero (`2 + 2 * (2 + 49)`).
pub const MAX_SIGNATURE_LEN: usize = 2 + 2 * (2 + MAX_SCALAR_LEN + 1);

/// Errors from ECDSA operations. Verification reports only which input was
/// rejected, never why a signature failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The public key is not a valid uncompressed point on the curve.
    InvalidPublicKey,
    /// The signature is malformed, out of range or does not verify.
    InvalidSignature,
    /// The private key has the wrong length, is zero or is `>= n`.
    InvalidPrivateKey,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidPublicKey => "ECDSA public key is not a valid curve point",
            Error::InvalidSignature => "ECDSA signature is invalid",
            Error::InvalidPrivateKey => "ECDSA private key is not in [1, n - 1]",
        })
    }
}

impl core::error::Error for Error {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CurveId {
    P256,
    P384,
}

impl CurveId {
    const fn scalar_len(self) -> usize {
        match self {
            CurveId::P256 => 32,
            CurveId::P384 => 48,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DigestId {
    Sha256,
    Sha384,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Fixed,
    Asn1,
}

/// An ECDSA verification algorithm: curve, message digest and signature
/// format. Use one of the `ECDSA_*` statics.
#[derive(Debug)]
pub struct VerificationAlgorithm {
    curve: CurveId,
    digest: DigestId,
    format: Format,
}

/// An ECDSA signing algorithm: curve, message digest and signature format.
/// Use one of the `ECDSA_*_SIGNING` statics.
#[derive(Debug)]
pub struct SigningAlgorithm {
    curve: CurveId,
    digest: DigestId,
    format: Format,
}

macro_rules! algorithms {
    ($( $verify:ident, $sign:ident, $curve:ident, $digest:ident, $format:ident, $doc:literal; )*) => {
        $(
            #[doc = concat!("Verification of ", $doc, ".")]
            pub static $verify: VerificationAlgorithm = VerificationAlgorithm {
                curve: CurveId::$curve,
                digest: DigestId::$digest,
                format: Format::$format,
            };
            #[doc = concat!("Deterministic (RFC 6979) signing producing ", $doc, ".")]
            pub static $sign: SigningAlgorithm = SigningAlgorithm {
                curve: CurveId::$curve,
                digest: DigestId::$digest,
                format: Format::$format,
            };
        )*
    };
}

algorithms! {
    ECDSA_P256_SHA256_FIXED, ECDSA_P256_SHA256_FIXED_SIGNING, P256, Sha256, Fixed,
        "P-256 / SHA-256 signatures in fixed `r || s` form (64 bytes)";
    ECDSA_P256_SHA256_ASN1, ECDSA_P256_SHA256_ASN1_SIGNING, P256, Sha256, Asn1,
        "P-256 / SHA-256 signatures in DER form";
    ECDSA_P256_SHA384_FIXED, ECDSA_P256_SHA384_FIXED_SIGNING, P256, Sha384, Fixed,
        "P-256 / SHA-384 signatures in fixed `r || s` form (64 bytes)";
    ECDSA_P256_SHA384_ASN1, ECDSA_P256_SHA384_ASN1_SIGNING, P256, Sha384, Asn1,
        "P-256 / SHA-384 signatures in DER form";
    ECDSA_P384_SHA384_FIXED, ECDSA_P384_SHA384_FIXED_SIGNING, P384, Sha384, Fixed,
        "P-384 / SHA-384 signatures in fixed `r || s` form (96 bytes)";
    ECDSA_P384_SHA384_ASN1, ECDSA_P384_SHA384_ASN1_SIGNING, P384, Sha384, Asn1,
        "P-384 / SHA-384 signatures in DER form";
    ECDSA_P384_SHA256_FIXED, ECDSA_P384_SHA256_FIXED_SIGNING, P384, Sha256, Fixed,
        "P-384 / SHA-256 signatures in fixed `r || s` form (96 bytes)";
    ECDSA_P384_SHA256_ASN1, ECDSA_P384_SHA256_ASN1_SIGNING, P384, Sha256, Asn1,
        "P-384 / SHA-256 signatures in DER form";
}

/// The message digest in a fixed buffer, with its length.
struct MessageDigest {
    bytes: [u8; 48],
    len: usize,
}

impl MessageDigest {
    fn compute(id: DigestId, message: &[u8]) -> Self {
        let mut bytes = [0u8; 48];
        let len = match id {
            DigestId::Sha256 => {
                bytes[..32].copy_from_slice(&sha2::sha256(message));
                32
            }
            DigestId::Sha384 => {
                bytes.copy_from_slice(&sha2::sha384(message));
                48
            }
        };
        Self { bytes, len }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

/// `bits2int` (RFC 6979 §2.3.2) for a group order of exactly `8 len` bits:
/// the leftmost `len` bytes of a longer digest, or a shorter digest
/// right-aligned. Returns `len` big-endian bytes in a fixed buffer.
fn bits2int_bytes(digest: &[u8], len: usize) -> [u8; MAX_SCALAR_LEN] {
    let mut out = [0u8; MAX_SCALAR_LEN];
    if digest.len() >= len {
        out[..len].copy_from_slice(&digest[..len]);
    } else {
        out[len - digest.len()..len].copy_from_slice(digest);
    }
    out
}

impl VerificationAlgorithm {
    /// Verifies `signature` over `message` under `public_key` (SEC 1
    /// uncompressed point).
    ///
    /// Returns [`Error::InvalidPublicKey`] if the key does not decode to a
    /// curve point and [`Error::InvalidSignature`] for every other failure
    /// (malformed encoding, `r` or `s` outside `[1, n - 1]`, or a signature
    /// that does not verify). Variable time; all inputs are public.
    pub fn verify(&self, public_key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), Error> {
        let len = self.curve.scalar_len();
        let (r, s) = parse_signature(self.format, signature, len).ok_or(Error::InvalidSignature)?;
        let digest = MessageDigest::compute(self.digest, message);
        let e = bits2int_bytes(digest.as_bytes(), len);
        match self.curve {
            CurveId::P256 => verify_core::<P256, 4>(public_key, &e[..len], &r[..len], &s[..len]),
            CurveId::P384 => verify_core::<P384, 6>(public_key, &e[..len], &r[..len], &s[..len]),
        }
    }
}

/// ECDSA verification (SEC 1 §4.1.4) on decoded inputs: `e` is the
/// `bits2int` digest, `r` and `s` are big-endian scalar-length strings.
fn verify_core<C: Curve<N>, const N: usize>(
    public_key: &[u8],
    e: &[u8],
    r: &[u8],
    s: &[u8],
) -> Result<(), Error> {
    let q = Point::<C, N>::from_uncompressed(public_key).map_err(|_| Error::InvalidPublicKey)?;
    let r = Elem::<C::S, N>::from_be_bytes(r).ok_or(Error::InvalidSignature)?;
    let s = Elem::<C::S, N>::from_be_bytes(s).ok_or(Error::InvalidSignature)?;
    if r.is_zero().bit() == 1 || s.is_zero().bit() == 1 {
        return Err(Error::InvalidSignature);
    }
    let e = Elem::<C::S, N>::from_be_bytes_reduced(e);
    let w = s.invert_vartime();
    let u1 = e.mul(&w).to_canonical_limbs();
    let u2 = r.mul(&w).to_canonical_limbs();
    let point = Point::<C, N>::double_mul_vartime(&u1, &u2, &q);
    // x(R) mod n == r, and x(R) < p < 2n, so x(R) is r or r + n (the latter
    // only when r + n < p). Both are compared projectively (X == x Z) to
    // avoid an inversion; the identity never matches.
    let r_limbs = r.to_canonical_limbs();
    let n = <C::S as FieldParams<N>>::MODULUS.m;
    let mut candidates = [None, None];
    candidates[0] = Elem::<C::F, N>::from_limbs_vartime(&r_limbs);
    let mut sum = [0u64; N];
    let mut carry = false;
    for ((out, a), b) in sum.iter_mut().zip(&r_limbs).zip(&n) {
        let (value, c1) = a.overflowing_add(*b);
        let (value, c2) = value.overflowing_add(u64::from(carry));
        *out = value;
        carry = c1 || c2;
    }
    if !carry {
        candidates[1] = Elem::<C::F, N>::from_limbs_vartime(&sum);
    }
    if candidates
        .iter()
        .flatten()
        .any(|x| point.x_equals_vartime(x))
    {
        Ok(())
    } else {
        Err(Error::InvalidSignature)
    }
}

/// Splits a signature into zero-padded big-endian `r` and `s` of `len`
/// bytes each, enforcing the format's encoding rules (not the range).
fn parse_signature(
    format: Format,
    signature: &[u8],
    len: usize,
) -> Option<([u8; MAX_SCALAR_LEN], [u8; MAX_SCALAR_LEN])> {
    let (r, s) = match format {
        Format::Fixed => {
            if signature.len() != 2 * len {
                return None;
            }
            signature.split_at(len)
        }
        Format::Asn1 => {
            let (sequence, rest) = der_tlv(signature, 0x30)?;
            if !rest.is_empty() {
                return None;
            }
            let (r, sequence) = der_positive_integer(sequence)?;
            let (s, sequence) = der_positive_integer(sequence)?;
            if !sequence.is_empty() {
                return None;
            }
            (r, s)
        }
    };
    if r.len() > len || s.len() > len {
        return None;
    }
    let mut r_out = [0u8; MAX_SCALAR_LEN];
    let mut s_out = [0u8; MAX_SCALAR_LEN];
    r_out[len - r.len()..len].copy_from_slice(r);
    s_out[len - s.len()..len].copy_from_slice(s);
    Some((r_out, s_out))
}

/// Reads one DER tag-length-value with the given tag; returns the value and
/// the remaining input. Lengths must be minimal and at most two bytes long
/// (the same rules as ring's `io::der`).
fn der_tlv(input: &[u8], tag: u8) -> Option<(&[u8], &[u8])> {
    let (&actual, rest) = input.split_first()?;
    if actual != tag {
        return None;
    }
    let (&first, rest) = rest.split_first()?;
    let (length, rest) = match first {
        n if n & 0x80 == 0 => (usize::from(n), rest),
        0x81 => {
            let (&byte, rest) = rest.split_first()?;
            if byte < 0x80 {
                return None;
            }
            (usize::from(byte), rest)
        }
        0x82 => {
            let (&hi, rest) = rest.split_first()?;
            let (&lo, rest) = rest.split_first()?;
            let length = (usize::from(hi) << 8) | usize::from(lo);
            if length < 0x100 {
                return None;
            }
            (length, rest)
        }
        _ => return None,
    };
    if rest.len() < length {
        return None;
    }
    Some(rest.split_at(length))
}

/// Reads a DER INTEGER that must be strictly positive and minimally
/// encoded; returns its magnitude without the sign byte.
fn der_positive_integer(input: &[u8]) -> Option<(&[u8], &[u8])> {
    let (value, rest) = der_tlv(input, 0x02)?;
    let (&first, tail) = value.split_first()?;
    let magnitude = if first == 0 {
        match tail.first() {
            // The value zero is not positive.
            None => return None,
            // A leading zero is allowed only before a byte with the top bit
            // set (otherwise the encoding is not minimal).
            Some(&second) if second & 0x80 != 0 => tail,
            Some(_) => return None,
        }
    } else if first & 0x80 == 0 {
        value
    } else {
        // Negative.
        return None;
    };
    Some((magnitude, rest))
}

/// An ECDSA private key bound to a [`SigningAlgorithm`], with its public key.
///
/// The private scalar is wiped on drop (best effort, see `crate::zeroize`).
/// Not `Clone`, `Copy` or `Debug`.
pub struct SigningKey {
    algorithm: &'static SigningAlgorithm,
    private: [u8; MAX_SCALAR_LEN],
    public: [u8; MAX_PUBLIC_KEY_LEN],
}

/// A signature produced by [`SigningKey::sign`] (fixed or DER, depending on
/// the algorithm).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Signature {
    bytes: [u8; MAX_SIGNATURE_LEN],
    len: usize,
}

impl Signature {
    /// The encoded signature.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl AsRef<[u8]> for Signature {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// Validates a private scalar (`1 <= d < n`) in constant time; only the
/// outcome is branched on.
#[inline(never)]
fn private_is_valid<C: Curve<N>, const N: usize>(bytes: &[u8]) -> bool {
    let (mut d, canonical) = Elem::<C::S, N>::from_be_bytes_ct(bytes);
    let valid = canonical.0 & !d.is_zero().0;
    d.zeroize();
    valid & 1 == 1
}

#[inline(never)]
fn public_key_core<C: Curve<N>, const N: usize>(private: &[u8], out: &mut [u8]) {
    let (mut d, _) = Elem::<C::S, N>::from_be_bytes_ct(private);
    let mut limbs = d.to_canonical_limbs();
    let mut point = Point::<C, N>::mul_base_ct(&limbs);
    point.write_uncompressed(out);
    point.zeroize();
    d.zeroize();
    zeroize::u64s(&mut limbs);
}

/// Stack that the operations with the private key or a nonce use, overwritten afterwards.
const WORK_STACK: usize = 8192;

impl SigningKey {
    /// Builds a signing key from a big-endian private scalar of the curve's
    /// scalar length (32 bytes for P-256, 48 for P-384) and computes its
    /// public key in constant time.
    ///
    /// Returns [`Error::InvalidPrivateKey`] if the length is wrong or the
    /// scalar is zero or `>= n`.
    pub fn from_private_key(
        algorithm: &'static SigningAlgorithm,
        private_key: &[u8],
    ) -> Result<Self, Error> {
        let len = algorithm.curve.scalar_len();
        if private_key.len() != len {
            return Err(Error::InvalidPrivateKey);
        }
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        let valid = match algorithm.curve {
            CurveId::P256 => private_is_valid::<P256, 4>(private_key),
            CurveId::P384 => private_is_valid::<P384, 6>(private_key),
        };
        if !valid {
            return Err(Error::InvalidPrivateKey);
        }
        let mut private = Wiped([0u8; MAX_SCALAR_LEN]);
        let mut public = [0u8; MAX_PUBLIC_KEY_LEN];
        private.0[..len].copy_from_slice(private_key);
        let public_len = 1 + 2 * len;
        match algorithm.curve {
            CurveId::P256 => {
                public_key_core::<P256, 4>(&private.0[..len], &mut public[..public_len])
            }
            CurveId::P384 => {
                public_key_core::<P384, 6>(&private.0[..len], &mut public[..public_len])
            }
        }
        Ok(Self {
            algorithm,
            private: private.0,
            public,
        })
    }

    /// The SEC 1 uncompressed public key `04 || x || y`.
    #[must_use]
    pub fn public_key(&self) -> &[u8] {
        &self.public[..1 + 2 * self.algorithm.curve.scalar_len()]
    }

    /// Signs `message` deterministically (RFC 6979). Constant time in the
    /// private key and nonce; the message is treated as public.
    #[must_use]
    pub fn sign(&self, message: &[u8]) -> Signature {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.sign_message(message)
    }

    #[inline(never)]
    fn sign_message(&self, message: &[u8]) -> Signature {
        let algorithm = self.algorithm;
        let len = algorithm.curve.scalar_len();
        let digest = MessageDigest::compute(algorithm.digest, message);
        let private = &self.private[..len];
        let mut r = [0u8; MAX_SCALAR_LEN];
        let mut s = [0u8; MAX_SCALAR_LEN];
        let (r_out, s_out) = (&mut r[..len], &mut s[..len]);
        match (algorithm.curve, algorithm.digest) {
            (CurveId::P256, DigestId::Sha256) => {
                sign_core::<P256, Sha256, 4>(private, digest.as_bytes(), r_out, s_out)
            }
            (CurveId::P256, DigestId::Sha384) => {
                sign_core::<P256, Sha384, 4>(private, digest.as_bytes(), r_out, s_out)
            }
            (CurveId::P384, DigestId::Sha256) => {
                sign_core::<P384, Sha256, 6>(private, digest.as_bytes(), r_out, s_out)
            }
            (CurveId::P384, DigestId::Sha384) => {
                sign_core::<P384, Sha384, 6>(private, digest.as_bytes(), r_out, s_out)
            }
        }
        let mut out = Signature {
            bytes: [0u8; MAX_SIGNATURE_LEN],
            len: 0,
        };
        match algorithm.format {
            Format::Fixed => {
                out.bytes[..len].copy_from_slice(&r[..len]);
                out.bytes[len..2 * len].copy_from_slice(&s[..len]);
                out.len = 2 * len;
            }
            Format::Asn1 => {
                let mut pos = 2;
                der_write_integer(&mut out.bytes, &mut pos, &r[..len]);
                der_write_integer(&mut out.bytes, &mut pos, &s[..len]);
                out.bytes[0] = 0x30;
                // At most 2 * (2 + 49) = 102 < 128: short-form length.
                out.bytes[1] = (pos - 2) as u8;
                out.len = pos;
            }
        }
        out
    }
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.private);
    }
}

/// Appends a minimal DER INTEGER for the non-zero big-endian `value`.
fn der_write_integer(out: &mut [u8], pos: &mut usize, value: &[u8]) {
    let start = value
        .iter()
        .position(|&b| b != 0)
        .unwrap_or(value.len() - 1);
    let magnitude = &value[start..];
    let pad = usize::from(magnitude[0] & 0x80 != 0);
    out[*pos] = 0x02;
    out[*pos + 1] = (magnitude.len() + pad) as u8;
    *pos += 2;
    if pad == 1 {
        out[*pos] = 0;
        *pos += 1;
    }
    out[*pos..*pos + magnitude.len()].copy_from_slice(magnitude);
    *pos += magnitude.len();
}

/// `HMAC_K(parts[0] || parts[1] || ...)` written to `out[..H::OUTPUT_LEN]`.
fn hmac_parts<H: Hash>(key: &[u8], parts: &[&[u8]], out: &mut [u8]) {
    let key = hmac::Key::<H>::new_inner(key);
    let mut context = hmac::Context::with_key(&key);
    for part in parts {
        context.update(part);
    }
    context.finish_into(&mut out[..H::OUTPUT_LEN]);
}

/// RFC 6979 deterministic ECDSA signing (§3.2 nonce generation, SEC 1
/// §4.1.3 signature). `private` is a validated scalar, `digest` the message
/// hash under `H`; writes big-endian `r` and `s` (`8 N` bytes each).
fn sign_core<C: Curve<N>, H: Hash, const N: usize>(
    private: &[u8],
    digest: &[u8],
    r_out: &mut [u8],
    s_out: &mut [u8],
) {
    let len = 8 * N;
    let hlen = H::OUTPUT_LEN;
    let (mut d, _) = Elem::<C::S, N>::from_be_bytes_ct(private);
    // e = bits2int(H(m)) mod n; h1 = bits2octets(H(m)) is its encoding.
    let e = Elem::<C::S, N>::from_be_bytes_reduced(&bits2int_bytes(digest, len)[..len]);
    let mut h1 = [0u8; MAX_SCALAR_LEN];
    e.write_be_bytes(&mut h1[..len]);

    // HMAC-DRBG state; both values depend on the private key.
    let mut v = [0x01u8; 64];
    let mut k = [0x00u8; 64];
    let mut next = [0u8; 64];
    hmac_parts::<H>(
        &k[..hlen],
        &[&v[..hlen], &[0x00u8], private, &h1[..len]],
        &mut next,
    );
    k[..hlen].copy_from_slice(&next[..hlen]);
    hmac_parts::<H>(&k[..hlen], &[&v[..hlen]], &mut next);
    v[..hlen].copy_from_slice(&next[..hlen]);
    hmac_parts::<H>(
        &k[..hlen],
        &[&v[..hlen], &[0x01u8], private, &h1[..len]],
        &mut next,
    );
    k[..hlen].copy_from_slice(&next[..hlen]);
    hmac_parts::<H>(&k[..hlen], &[&v[..hlen]], &mut next);
    v[..hlen].copy_from_slice(&next[..hlen]);

    let mut t = [0u8; 2 * MAX_SCALAR_LEN];
    loop {
        // T = V_1 || V_2 || ... until at least qlen bits; bits2int keeps the
        // leftmost `len` bytes (qlen = 8 len for both curves).
        let mut filled = 0;
        while filled < len {
            hmac_parts::<H>(&k[..hlen], &[&v[..hlen]], &mut next);
            v[..hlen].copy_from_slice(&next[..hlen]);
            let take = hlen.min(len - filled);
            t[filled..filled + take].copy_from_slice(&v[..take]);
            filled += take;
        }
        let (mut nonce, in_range) = Elem::<C::S, N>::from_be_bytes_ct(&t[..len]);
        let usable = in_range.0 & !nonce.is_zero().0;
        // Branch on the (public, negligible-probability) rejection only.
        if usable & 1 == 1 {
            let mut nonce_limbs = nonce.to_canonical_limbs();
            let mut point = Point::<C, N>::mul_base_ct(&nonce_limbs);
            let mut x = [0u8; MAX_SCALAR_LEN];
            point.write_affine_x(&mut x[..len]);
            let r = Elem::<C::S, N>::from_be_bytes_reduced(&x[..len]);
            let mut nonce_inv = nonce.invert();
            let mut rd = r.mul(&d);
            let s = nonce_inv.mul(&e.add(&rd));
            point.zeroize();
            nonce.zeroize();
            nonce_inv.zeroize();
            rd.zeroize();
            zeroize::u64s(&mut nonce_limbs);
            // r and s are the public output; zero values (probability about
            // 2^-256) restart with the next DRBG output.
            if r.is_zero().bit() == 0 && s.is_zero().bit() == 0 {
                r.write_be_bytes(r_out);
                s.write_be_bytes(s_out);
                break;
            }
        }
        nonce.zeroize();
        hmac_parts::<H>(&k[..hlen], &[&v[..hlen], &[0x00u8]], &mut next);
        k[..hlen].copy_from_slice(&next[..hlen]);
        hmac_parts::<H>(&k[..hlen], &[&v[..hlen]], &mut next);
        v[..hlen].copy_from_slice(&next[..hlen]);
    }
    d.zeroize();
    zeroize::bytes(&mut k);
    zeroize::bytes(&mut v);
    zeroize::bytes(&mut next);
    zeroize::bytes(&mut t);
    zeroize::bytes(&mut h1);
}

#[cfg(test)]
mod tests;
