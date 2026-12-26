//! X25519 Diffie-Hellman key agreement (RFC 7748).
//!
//! [`PrivateKey`] holds 32 secret bytes; the scalar is clamped at use
//! (RFC 7748 §5), so any 32 bytes are a valid key. [`PrivateKey::agree`] runs
//! the constant-time Montgomery ladder on the peer's u-coordinate and rejects
//! an all-zero result, which arises exactly when the peer sent a point of
//! small order (RFC 7748 §6.1); this matches `ring::agreement::X25519`.
//!
//! Public keys are derived with the constant-time edwards25519 fixed-base
//! multiplication and mapped to Montgomery `u` (RFC 7748 §4.1), which gives
//! the same result as the ladder on `u = 9`.
//!
//! The ladder and the fixed-base path have no branches or memory accesses
//! that depend on the private key; see `audit/curve25519.md`. This module
//! has no random number generator: callers supply private key bytes from a
//! CSPRNG.

use core::fmt;

use crate::curve25519::edwards;
use crate::curve25519::field::{Fe, Mask};
use crate::zeroize::{self, Wiped};

/// Private key, public key and shared secret length in bytes.
pub const KEY_LEN: usize = 32;

/// An X25519 private key.
///
/// Stores the raw 32 bytes (clamping happens on every use). Wiped on drop
/// (best effort, see `crate::zeroize`). Not `Clone`, `Copy` or `Debug`.
pub struct PrivateKey([u8; KEY_LEN]);

/// An X25519 public key (a Montgomery u-coordinate, 32 bytes little endian).
///
/// Any 32 bytes are accepted: bit 255 is ignored and non-canonical values
/// are reduced mod p, as RFC 7748 §5 requires. Invalid or small-order peer
/// keys are detected by [`PrivateKey::agree`] through the all-zero check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PublicKey([u8; KEY_LEN]);

/// The 32-byte output of a successful agreement.
///
/// Use it as input keying material for a KDF (for example
/// [`crate::hkdf`]), never directly as a key. Wiped on drop; not `Clone`,
/// `Copy` or `Debug`.
pub struct SharedSecret([u8; KEY_LEN]);

/// Errors from X25519 agreement.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The peer public key is a point of small order (or equivalent to one
    /// after reduction), so the shared secret would be all zeros and carry
    /// no contribution from the private key. The agreement must be aborted.
    SmallOrderPublicKey,
    /// A byte slice had the wrong length (expected [`KEY_LEN`]).
    InvalidLength,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::SmallOrderPublicKey => "X25519 peer public key has small order",
            Error::InvalidLength => "X25519 key must be 32 bytes",
        })
    }
}

impl core::error::Error for Error {}

/// RFC 7748 §5 clamping: clear the low three bits (cofactor), clear bit 255
/// and set bit 254.
fn clamp(bytes: &[u8; KEY_LEN]) -> [u8; KEY_LEN] {
    let mut k = *bytes;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;
    k
}

/// RFC 7748 §5 X25519 function on an already clamped scalar: the Montgomery
/// ladder over the u-coordinate, constant time in `k`.
///
/// Returns the raw output, including the all-zero value for small-order `u`.
///
/// It differs from the pseudocode of the RFC in two ways that keep the result:
///
/// - The RFC swaps the points `(x2 : z2)` and `(x3 : z3)` before a step. Here only the two inputs
///   of the doubling are selected. The differential addition takes both points and is symmetric:
///   a swap turns `da + cb` into itself and `da - cb` into its negative, and both are squared.
/// - The lowest three bits of a clamped scalar are 0. Their steps only double `(x2 : z2)`, and
///   nothing reads the other point afterwards.
///
/// In terms of a tight limb `T` of the portable [`Fe`], sums are at most `2 T` and differences
/// `3 T`: loose values, and only results of multiplications are added or subtracted.
pub(crate) fn scalar_mult(k: &[u8; KEY_LEN], u: &[u8; KEY_LEN]) -> [u8; KEY_LEN] {
    debug_assert!(k[0] & 7 == 0 && k[31] >> 6 == 1);
    let x1 = Fe::from_bytes(u);
    let mut x2 = Fe::ONE;
    let mut z2 = Fe::ZERO;
    let mut x3 = x1;
    let mut z3 = Fe::ONE;
    let mut swap = 0u64;
    // Bit 255 of a clamped scalar is zero, so the ladder covers bits 254..3.
    for t in (3..255).rev() {
        let bit = ((k[t >> 3] >> (t & 7)) & 1) as u64;
        let choice = Mask::from_bit(swap ^ bit);
        swap = bit;

        let a = x2.add(&z2);
        let b = x2.sub(&z2);
        let c = x3.add(&z3);
        let d = x3.sub(&z3);
        let da = d.mul(&a);
        let cb = c.mul(&b);
        (x2, z2) = double(&a.select(&c, choice), &b.select(&d, choice));
        x3 = da.add(&cb).square();
        z3 = x1.mul(&da.sub(&cb).square());
    }
    let choice = Mask::from_bit(swap);
    x2.assign_if(&x3, choice);
    z2.assign_if(&z3, choice);
    for _ in 0..3 {
        (x2, z2) = double(&x2.add(&z2), &x2.sub(&z2));
    }

    let mut z2_inv = z2.invert();
    let out = x2.mul(&z2_inv).to_bytes();
    for fe in [&mut x2, &mut z2, &mut x3, &mut z3, &mut z2_inv] {
        fe.zeroize();
    }
    out
}

/// The double of the point `(x : z)` from `x + z` and `x - z`.
#[inline(always)]
fn double(sum: &Fe, difference: &Fe) -> (Fe, Fe) {
    // (A - 2) / 4 for Curve25519, A = 486662.
    const A24: u32 = 121_665;
    let aa = sum.square();
    let bb = difference.square();
    let e = aa.sub(&bb);
    (aa.mul(&bb), e.mul(&aa.add(&e.mul_small(A24))))
}

impl PrivateKey {
    /// Wraps 32 private key bytes. The bytes should come from a CSPRNG; any
    /// value is valid because the scalar is clamped on use.
    #[must_use]
    pub fn from_bytes(mut bytes: [u8; KEY_LEN]) -> Self {
        let bytes = Wiped(&mut bytes);
        Self(*bytes.0)
    }

    /// Wraps a private key from a slice.
    ///
    /// Returns [`Error::InvalidLength`] unless `bytes` is exactly 32 bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
        let array: &[u8; KEY_LEN] = bytes.try_into().map_err(|_| Error::InvalidLength)?;
        Ok(Self(*array))
    }

    /// The 32 private key bytes (secret; copies made by the caller are not wiped). Protocols
    /// that derive a second secret from the same ephemeral key (REALITY's authentication key)
    /// need them.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; KEY_LEN] {
        &self.0
    }

    /// Computes the public key `X25519(k, 9)` in constant time, via the
    /// edwards25519 fixed-base multiplication.
    #[must_use]
    pub fn public_key(&self) -> PublicKey {
        let _clear = zeroize::ClearStack::<4096>;
        self.public_key_core()
    }

    #[inline(never)]
    fn public_key_core(&self) -> PublicKey {
        let mut k = clamp(&self.0);
        let mut point = edwards::mul_base(&k);
        let u = point.to_montgomery_u();
        point.zeroize();
        zeroize::bytes(&mut k);
        PublicKey(u)
    }

    /// Computes the shared secret with `peer`.
    ///
    /// Constant time in the private key. Returns
    /// [`Error::SmallOrderPublicKey`] if the result is all zeros (checked
    /// without early exit), matching `ring::agreement::agree_ephemeral`.
    pub fn agree(&self, peer: &PublicKey) -> Result<SharedSecret, Error> {
        let _clear = zeroize::ClearStack::<2048>;
        self.agree_core(peer)
    }

    #[inline(never)]
    fn agree_core(&self, peer: &PublicKey) -> Result<SharedSecret, Error> {
        let mut k = clamp(&self.0);
        let out = Wiped(scalar_mult(&k, &peer.0));
        zeroize::bytes(&mut k);
        let mut acc = 0u64;
        for &byte in &out.0 {
            acc |= byte as u64;
        }
        // The zero/non-zero outcome is public (it is reported to the caller).
        if Mask::eq_u64(acc, 0).bit() == 1 {
            return Err(Error::SmallOrderPublicKey);
        }
        Ok(SharedSecret(out.0))
    }
}

impl Drop for PrivateKey {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

impl PublicKey {
    /// Wraps 32 public key bytes (no validation; see the type docs).
    #[must_use]
    pub const fn from_bytes(bytes: [u8; KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Wraps a public key from a slice.
    ///
    /// Returns [`Error::InvalidLength`] unless `bytes` is exactly 32 bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, Error> {
        let array: [u8; KEY_LEN] = bytes.try_into().map_err(|_| Error::InvalidLength)?;
        Ok(Self(array))
    }

    /// The 32 encoded bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; KEY_LEN] {
        &self.0
    }
}

impl SharedSecret {
    /// The 32 secret bytes. Copies made by the caller are not wiped.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; KEY_LEN] {
        &self.0
    }
}

impl Drop for SharedSecret {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

#[cfg(test)]
mod tests;
