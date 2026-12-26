//! Elliptic-curve Diffie-Hellman over NIST P-256 and P-384 (SEC 1 §3.3.1,
//! NIST SP 800-56A "ECC CDH" primitive).
//!
//! Each curve has its own module ([`p256`], [`p384`]) with typed keys:
//!
//! - `PrivateKey` holds a scalar `d` with `1 <= d < n`, checked on
//!   construction, and is wiped on drop. The crate has no random number
//!   generator: callers draw `d` from a CSPRNG and retry on
//!   [`Error::InvalidPrivateKey`] (probability below `2^-32` per draw for
//!   uniformly random bytes).
//! - `PublicKey` is a validated SEC 1 uncompressed point `04 || x || y`:
//!   correct length and tag, canonical coordinates (`< p`) and on the curve.
//!   The identity, compressed points and every other encoding are rejected,
//!   as in `ring::agreement`. Both curves have cofactor 1, so every accepted
//!   point has prime order `n`.
//! - `SharedSecret` is the big-endian affine `x` coordinate of `d Q`
//!   (SP 800-56A `Z`), wiped on drop. Use it as KDF input, never directly as
//!   a key.
//!
//! Scalar multiplication by `d` is constant time (fixed window with masked
//! table scans, no exceptional points, inversion with a fixed number of steps); see `audit/nist.md`.
//! Because `1 <= d < n` and the peer point has order `n`, `d Q` is never the
//! identity, so agreement on validated inputs cannot fail.

use core::fmt;

use crate::nist::field::Elem;
use crate::nist::point::{Curve, Point};
use crate::zeroize;

/// Errors from ECDH key handling.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// A byte slice had the wrong length for the curve.
    InvalidLength,
    /// The private scalar is zero or not below the group order `n`.
    InvalidPrivateKey,
    /// The peer public key is not a valid uncompressed point on the curve
    /// (wrong length or tag, identity, compressed form, coordinate `>= p`,
    /// or not on the curve). The agreement must be aborted.
    InvalidPublicKey,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidLength => "ECDH input has the wrong length",
            Error::InvalidPrivateKey => "ECDH private key is not in [1, n - 1]",
            Error::InvalidPublicKey => "ECDH peer public key is not a valid curve point",
        })
    }
}

impl core::error::Error for Error {}

/// Stack that the checks of a new private key use, overwritten afterwards: up to 576 bytes in the
/// builds of `scripts/residue.py`.
const LOAD_STACK: usize = 1024;

/// Decodes a private scalar: the canonical limbs iff `1 <= d < n`. The
/// range check is constant time; only its outcome (public: it decides
/// acceptance) is branched on. The caller wipes the returned limbs.
fn decode_private<C: Curve<N>, const N: usize>(bytes: &[u8], limbs: &mut [u64; N]) -> bool {
    let (mut d, canonical) = Elem::<C::S, N>::from_be_bytes_ct(bytes);
    let valid = canonical.0 & !d.is_zero().0;
    *limbs = d.to_canonical_limbs();
    d.zeroize();
    valid & 1 == 1
}

/// Writes the uncompressed public key `d G` for an already validated `d`.
#[inline(never)]
fn public_key_core<C: Curve<N>, const N: usize>(private: &[u8], out: &mut [u8]) {
    let mut k = [0u64; N];
    let valid = decode_private::<C, N>(private, &mut k);
    debug_assert!(valid, "private key validated on construction");
    let mut point = Point::<C, N>::mul_base_ct(&k);
    point.write_uncompressed(out);
    point.zeroize();
    zeroize::u64s(&mut k);
}

/// Writes the shared secret `x(d Q)` for an already validated `d` and `Q`.
#[inline(never)]
fn agree_core<C: Curve<N>, const N: usize>(private: &[u8], peer: &[u8], out: &mut [u8]) {
    let peer = Point::<C, N>::from_uncompressed(peer).expect("public key validated on parse");
    let mut k = [0u64; N];
    let valid = decode_private::<C, N>(private, &mut k);
    debug_assert!(valid, "private key validated on construction");
    let mut shared = peer.mul_ct(&k);
    // d in [1, n - 1] and Q of order n: d Q is never the identity.
    debug_assert_eq!(shared.is_identity().bit(), 0);
    shared.write_affine_x(out);
    shared.zeroize();
    zeroize::u64s(&mut k);
}

/// Validates a peer public key encoding.
fn validate_public<C: Curve<N>, const N: usize>(bytes: &[u8]) -> Result<(), Error> {
    if bytes.len() != Point::<C, N>::UNCOMPRESSED_LEN {
        return Err(Error::InvalidPublicKey);
    }
    Point::<C, N>::from_uncompressed(bytes)
        .map(|_| ())
        .map_err(|_| Error::InvalidPublicKey)
}

/// Generates the typed key API for one curve.
macro_rules! ecdh_curve {
    (
        $(#[$meta:meta])*
        mod $module:ident;
        curve = $curve:ty;
        limbs = $limbs:literal;
        len = $len:literal;
        name = $name:literal;
    ) => {
        $(#[$meta])*
        pub mod $module {
            use super::{LOAD_STACK, Error, agree_core, decode_private, public_key_core, validate_public};
            use crate::zeroize::{self, Wiped};

            #[doc = concat!("Length of a ", $name, " private key (big-endian scalar) in bytes.")]
            pub const PRIVATE_KEY_LEN: usize = $len;
            #[doc = concat!("Length of a ", $name, " SEC 1 uncompressed public key (`04 || x || y`) in bytes.")]
            pub const PUBLIC_KEY_LEN: usize = 1 + 2 * $len;
            #[doc = concat!("Length of a ", $name, " shared secret (the `x` coordinate) in bytes.")]
            pub const SHARED_SECRET_LEN: usize = $len;

            #[doc = concat!("A ", $name, " ECDH private key: a scalar `d` with `1 <= d < n`.")]
            ///
            /// Stores the big-endian scalar; wiped on drop (best effort, see
            /// `crate::zeroize`). Not `Clone`, `Copy` or `Debug`.
            pub struct PrivateKey([u8; PRIVATE_KEY_LEN]);

            #[doc = concat!("A validated ", $name, " public key in SEC 1 uncompressed form.")]
            ///
            /// Construction checks length, the `0x04` tag, canonical
            /// coordinates and the curve equation, so every value of this
            /// type is a non-identity point of prime order.
            #[derive(Clone, Copy, PartialEq, Eq, Debug)]
            pub struct PublicKey([u8; PUBLIC_KEY_LEN]);

            #[doc = concat!("The ", $name, " shared secret: the big-endian affine `x` coordinate of `d Q`.")]
            ///
            /// Use it as input keying material for a KDF (for example
            /// [`crate::hkdf`]), never directly as a key. Wiped on drop; not
            /// `Clone`, `Copy` or `Debug`.
            pub struct SharedSecret([u8; SHARED_SECRET_LEN]);

            impl PrivateKey {
                /// Wraps a big-endian private scalar.
                ///
                /// Returns [`Error::InvalidPrivateKey`] if the scalar is zero
                /// or `>= n` (checked in constant time; only the outcome is
                /// revealed). Draw the bytes from a CSPRNG and retry with
                /// fresh bytes on error.
                pub fn from_bytes(bytes: &[u8; PRIVATE_KEY_LEN]) -> Result<Self, Error> {
                    let _clear = zeroize::ClearStack::<LOAD_STACK>;
                    Self::load(bytes)
                }

                #[inline(never)]
                fn load(bytes: &[u8; PRIVATE_KEY_LEN]) -> Result<Self, Error> {
                    let mut limbs = [0u64; $limbs];
                    let valid = decode_private::<$curve, $limbs>(bytes, &mut limbs);
                    zeroize::u64s(&mut limbs);
                    if !valid {
                        return Err(Error::InvalidPrivateKey);
                    }
                    Ok(Self(*bytes))
                }

                /// Wraps a private scalar from a slice.
                ///
                /// Returns [`Error::InvalidLength`] unless the slice has
                /// [`PRIVATE_KEY_LEN`] bytes, then behaves like
                /// [`PrivateKey::from_bytes`].
                pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
                    let array: &[u8; PRIVATE_KEY_LEN] =
                        bytes.try_into().map_err(|_| Error::InvalidLength)?;
                    Self::from_bytes(array)
                }

                /// Computes the public key `d G` in constant time.
                #[must_use]
                pub fn public_key(&self) -> PublicKey {
                    let _clear = zeroize::ClearStack::<8192>;
                    let mut out = [0u8; PUBLIC_KEY_LEN];
                    public_key_core::<$curve, $limbs>(&self.0, &mut out);
                    PublicKey(out)
                }

                /// Computes the shared secret with `peer`, constant time in
                /// the private key. Infallible: `peer` was validated when it
                /// was parsed and `d Q` is never the identity.
                #[must_use]
                pub fn agree(&self, peer: &PublicKey) -> SharedSecret {
                    let _clear = zeroize::ClearStack::<8192>;
                    let mut shared = Wiped([0u8; SHARED_SECRET_LEN]);
                    agree_core::<$curve, $limbs>(&self.0, &peer.0, &mut shared.0);
                    SharedSecret(shared.0)
                }
            }

            impl Drop for PrivateKey {
                fn drop(&mut self) {
                    zeroize::bytes(&mut self.0);
                }
            }

            impl PublicKey {
                /// Parses and validates a SEC 1 uncompressed point.
                ///
                /// Returns [`Error::InvalidPublicKey`] for any other input:
                /// wrong length (including the empty string and the one-byte
                /// identity `00`), a tag other than `0x04` (compressed
                /// points are not supported, as in ring), a coordinate
                /// `>= p`, or a point not on the curve. Variable time (the
                /// input is public).
                pub fn from_sec1(bytes: &[u8]) -> Result<Self, Error> {
                    validate_public::<$curve, $limbs>(bytes)?;
                    let mut out = [0u8; PUBLIC_KEY_LEN];
                    out.copy_from_slice(bytes);
                    Ok(Self(out))
                }

                /// The uncompressed encoding `04 || x || y`.
                #[must_use]
                pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_LEN] {
                    &self.0
                }
            }

            impl SharedSecret {
                /// The secret bytes. Copies made by the caller are not wiped.
                #[must_use]
                pub fn as_bytes(&self) -> &[u8; SHARED_SECRET_LEN] {
                    &self.0
                }
            }

            impl Drop for SharedSecret {
                fn drop(&mut self) {
                    zeroize::bytes(&mut self.0);
                }
            }
        }
    };
}

ecdh_curve! {
    /// ECDH over NIST P-256 (secp256r1): 32-byte scalars and secrets,
    /// 65-byte public keys.
    mod p256;
    curve = crate::nist::p256::P256;
    limbs = 4;
    len = 32;
    name = "P-256";
}

ecdh_curve! {
    /// ECDH over NIST P-384 (secp384r1): 48-byte scalars and secrets,
    /// 97-byte public keys.
    mod p384;
    curve = crate::nist::p384::P384;
    limbs = 6;
    len = 48;
    name = "P-384";
}

#[cfg(test)]
mod tests;
