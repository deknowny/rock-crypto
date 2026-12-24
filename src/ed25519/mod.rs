//! Ed25519 signatures (RFC 8032 §5.1, pure Ed25519 without context or
//! prehash).
//!
//! # Signing
//!
//! [`SigningKey::from_seed`] expands the 32-byte seed with SHA-512 into the
//! clamped secret scalar `a` and the nonce prefix; both are wiped when the key
//! is dropped. Signing is deterministic: `r = SHA-512(prefix || M) mod L`,
//! `R = r B`, `S = r + SHA-512(R || A || M) a mod L`. The fixed-base
//! multiplication and scalar arithmetic are constant time in `a`, `r` and the
//! prefix; the message length is public. Signatures are byte-identical to
//! `ring::signature::Ed25519KeyPair` for the same seed.
//!
//! # Verification rules
//!
//! [`PublicKey::verify`] accepts `(A, M, R || S)` exactly when ring 0.17's
//! `ED25519` verifier does:
//!
//! 1. the signature is 64 bytes and the public key 32 bytes (slice APIs);
//! 2. `S < L` (non-canonical `S`, i.e. malleated signatures, are rejected);
//! 3. `A` decodes to a curve point. As in ring/BoringSSL, the `y` coordinate
//!    of `A` is **not** required to be canonical (`y` in `[p, 2^255)` is read
//!    mod p) and `x = 0` with the sign bit set is accepted. Small-order and
//!    mixed-order `A` are accepted;
//! 4. with `k = SHA-512(R || A || M) mod L` (hashing the bytes of `A` as
//!    given), the canonical encoding of `[S]B - [k]A` equals the 32 bytes of
//!    `R`. This is the cofactorless equation; because the comparison is on
//!    canonical encodings, an `R` with non-canonical `y` or a negative-zero
//!    `x` never verifies, and `R` is never decoded on its own.
//!
//! Verification is variable time; every input to it is public.

use core::fmt;

use crate::curve25519::edwards::{self, Point};
use crate::curve25519::scalar::{self, Scalar};
use crate::sha2::Sha512;
use crate::zeroize;

/// Seed length in bytes.
pub const SEED_LEN: usize = 32;
/// Public key length in bytes.
pub const PUBLIC_KEY_LEN: usize = 32;
/// Signature length in bytes (`R || S`).
pub const SIGNATURE_LEN: usize = 64;

/// Errors from Ed25519 key parsing and verification.
///
/// Verification deliberately reports a single variant for every failure
/// reason so callers cannot build oracles on the cause.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// A byte slice had the wrong length.
    InvalidLength,
    /// The signature is not valid for this public key and message.
    InvalidSignature,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidLength => "Ed25519 input has the wrong length",
            Error::InvalidSignature => "Ed25519 signature verification failed",
        })
    }
}

impl core::error::Error for Error {}

/// An Ed25519 signing key derived from a 32-byte seed.
///
/// Holds the clamped secret scalar, the nonce prefix (both wiped on drop,
/// best effort per `crate::zeroize`) and the encoded public key. The seed
/// itself is not retained. Not `Clone`, `Copy` or `Debug`.
pub struct SigningKey {
    scalar: [u8; 32],
    prefix: [u8; 32],
    public: PublicKey,
}

/// An encoded Ed25519 public key (32 bytes). Parsing is deferred to
/// [`PublicKey::verify`], as in ring's `UnparsedPublicKey`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PublicKey([u8; PUBLIC_KEY_LEN]);

/// An Ed25519 signature `R || S` (64 bytes). Validity is checked only by
/// [`PublicKey::verify`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Signature([u8; SIGNATURE_LEN]);

/// SHA-512 over the concatenation of `parts`.
fn sha512(parts: &[&[u8]]) -> [u8; 64] {
    let mut context = Sha512::new();
    for part in parts {
        context.update(part);
    }
    context.finish()
}

/// Stack that the operations with the secret scalar or a nonce use, overwritten afterwards.
const WORK_STACK: usize = 4096;

impl SigningKey {
    /// Derives the signing key from a 32-byte seed (RFC 8032 §5.1.5).
    ///
    /// The seed should come from a CSPRNG and be kept secret; it is
    /// equivalent to the private key. Constant time in the seed.
    #[must_use]
    pub fn from_seed(seed: &[u8; SEED_LEN]) -> Self {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Self::expand_seed(seed)
    }

    #[inline(never)]
    fn expand_seed(seed: &[u8; SEED_LEN]) -> Self {
        let mut h = sha512(&[&seed[..]]);
        let mut scalar = [0u8; 32];
        let mut prefix = [0u8; 32];
        scalar.copy_from_slice(&h[..32]);
        prefix.copy_from_slice(&h[32..]);
        zeroize::bytes(&mut h);
        scalar[0] &= 248;
        scalar[31] &= 127;
        scalar[31] |= 64;
        let mut point = edwards::mul_base(&scalar);
        let public = PublicKey(point.encode());
        point.zeroize();
        Self {
            scalar,
            prefix,
            public,
        }
    }

    /// Derives the signing key from a seed slice.
    ///
    /// Returns [`Error::InvalidLength`] unless `seed` is exactly 32 bytes.
    pub fn from_seed_slice(seed: &[u8]) -> Result<Self, Error> {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Self::expand_slice(seed)
    }

    /// Makes the key in the place of the caller's result: `Ok` of a finished key would move it.
    #[inline(never)]
    fn expand_slice(seed: &[u8]) -> Result<Self, Error> {
        let seed: &[u8; SEED_LEN] = seed.try_into().map_err(|_| Error::InvalidLength)?;
        Ok(Self::expand_seed(seed))
    }

    /// The public key `A = a B`.
    #[must_use]
    pub fn public_key(&self) -> PublicKey {
        self.public
    }

    /// Signs `message` deterministically (RFC 8032 §5.1.6).
    ///
    /// Constant time in the secret scalar and prefix; the message and its
    /// length are treated as public.
    #[must_use]
    pub fn sign(&self, message: &[u8]) -> Signature {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.sign_message(message)
    }

    #[inline(never)]
    fn sign_message(&self, message: &[u8]) -> Signature {
        let mut nonce_hash = sha512(&[&self.prefix[..], message]);
        let r = Scalar::from_bytes_wide(&nonce_hash);
        zeroize::bytes(&mut nonce_hash);
        let mut r_bytes = r.to_bytes();
        let mut r_point = edwards::mul_base(&r_bytes);
        zeroize::bytes(&mut r_bytes);
        let r_encoded = r_point.encode();
        r_point.zeroize();

        let k = Scalar::from_bytes_wide(&sha512(&[&r_encoded[..], &self.public.0[..], message]));
        let s = r.mul_add(&k, &self.scalar);

        let mut out = [0u8; SIGNATURE_LEN];
        out[..32].copy_from_slice(&r_encoded);
        out[32..].copy_from_slice(&s.to_bytes());
        Signature(out)
    }
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.scalar);
        zeroize::bytes(&mut self.prefix);
    }
}

impl PublicKey {
    /// Wraps 32 encoded public key bytes (validated during verification).
    #[must_use]
    pub const fn from_bytes(bytes: [u8; PUBLIC_KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Wraps a public key from a slice.
    ///
    /// Returns [`Error::InvalidLength`] unless `bytes` is exactly 32 bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
        Ok(Self(bytes.try_into().map_err(|_| Error::InvalidLength)?))
    }

    /// The 32 encoded bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_LEN] {
        &self.0
    }

    /// Verifies `signature` on `message` under the module-level rules.
    ///
    /// Returns [`Error::InvalidSignature`] for every rejection reason.
    /// Variable time (all inputs are public).
    pub fn verify(&self, message: &[u8], signature: &Signature) -> Result<(), Error> {
        let r_bytes: &[u8; 32] = signature.0[..32].try_into().expect("32-byte half");
        let s_bytes: &[u8; 32] = signature.0[32..].try_into().expect("32-byte half");
        if !scalar::is_canonical(s_bytes) {
            return Err(Error::InvalidSignature);
        }
        let a = Point::decode_vartime(&self.0).ok_or(Error::InvalidSignature)?;
        let k = Scalar::from_bytes_wide(&sha512(&[&r_bytes[..], &self.0[..], message]));
        // [S]B - [k]A = [k](-A) + [S]B.
        let check = edwards::double_scalar_mul_vartime(&k.to_bytes(), &a.neg(), s_bytes);
        if check.encode() == *r_bytes {
            Ok(())
        } else {
            Err(Error::InvalidSignature)
        }
    }
}

impl Signature {
    /// Wraps 64 signature bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; SIGNATURE_LEN]) -> Self {
        Self(bytes)
    }

    /// Wraps a signature from a slice.
    ///
    /// Returns [`Error::InvalidLength`] unless `bytes` is exactly 64 bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
        Ok(Self(bytes.try_into().map_err(|_| Error::InvalidLength)?))
    }

    /// The 64 bytes `R || S`.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; SIGNATURE_LEN] {
        &self.0
    }
}

/// Verifies a signature given as byte slices (convenience for protocol
/// parsers). Wrong lengths are reported as [`Error::InvalidSignature`], like
/// any other rejection.
pub fn verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> Result<(), Error> {
    let public_key = PublicKey::from_slice(public_key).map_err(|_| Error::InvalidSignature)?;
    let signature = Signature::from_slice(signature).map_err(|_| Error::InvalidSignature)?;
    public_key.verify(message, &signature)
}

#[cfg(test)]
mod tests;
