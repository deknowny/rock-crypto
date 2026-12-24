//! Poly1305 one-time authenticator.
//!
//! Poly1305 is a polynomial message authentication code over the field
//! `GF(2^130 - 5)`. It authenticates a byte string with a 32-byte one-time key
//! and returns a 16-byte tag.
//!
//! # Key Reuse
//!
//! A Poly1305 key is a **one-time** key. Reusing the same key for two different
//! messages breaks the security proof and can allow forgeries. In protocols such
//! as ChaCha20-Poly1305, the one-time key is derived from an encryption key and a
//! nonce; this standalone API expects the caller to provide an already unique
//! one-time key.
//!
//! # Constant-Time Scope
//!
//! The portable backend avoids secret-dependent branches and table lookups in
//! block arithmetic. Message length and streaming chunk boundaries are treated as
//! public: loops and partial-block handling may branch on those values.
//!
//! # Zeroization
//!
//! Secret key material is cleared on drop with best-effort volatile stores and
//! compiler fences from `crate::zeroize`. This prevents the wipe stores
//! themselves from being optimized away, but it does not erase register copies,
//! stack spills, moved temporaries, or caller-owned key material.
//!
//! Longer reference-comparison, produced-assembly, and backend roadmap notes
//! live in `audit/poly1305.md`.

use core::fmt;

use crate::zeroize;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
mod ifma;
mod portable;
#[cfg(target_pointer_width = "64")]
mod wide;
#[cfg(target_pointer_width = "64")]
mod words;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
pub(crate) use ifma::EightLanes;
/// Poly1305 over whole blocks for the AEAD.
#[cfg(not(target_pointer_width = "64"))]
pub(crate) use portable::Blocks;
#[cfg(target_pointer_width = "64")]
pub(crate) use words::Blocks;

impl Blocks {
    /// Absorbs bytes, with zeros after a last block shorter than 16 bytes.
    #[inline]
    pub(crate) fn absorb(&mut self, bytes: &[u8]) {
        let (pairs, rest) = bytes.as_chunks::<32>();
        for pair in pairs {
            self.pair(pair);
        }
        let (blocks, rest) = rest.as_chunks::<16>();
        for block in blocks {
            self.number(u128::from_le_bytes(*block));
        }
        if !rest.is_empty() {
            self.number(short_number(rest));
        }
    }
}

/// Fewer than 16 bytes as a little-endian number. The branches depend on the length.
fn short_number(bytes: &[u8]) -> u128 {
    let len = bytes.len();
    // From eight or four bytes on, two loads that may overlap.
    if let (Some(low), Some(high)) = (bytes.first_chunk(), bytes.last_chunk()) {
        let high = u128::from(u64::from_le_bytes(*high));
        return u128::from(u64::from_le_bytes(*low)) | high << (8 * (len - 8));
    }
    if let (Some(low), Some(high)) = (bytes.first_chunk(), bytes.last_chunk()) {
        let high = u64::from(u32::from_le_bytes(*high));
        return u128::from(u64::from(u32::from_le_bytes(*low)) | high << (8 * (len - 4)));
    }
    let number = |number, &byte: &u8| number << 8 | u128::from(byte);
    bytes.iter().rev().fold(0, number)
}

#[cfg(not(target_pointer_width = "64"))]
use portable as scalar;
/// The scalar backend: 44-bit limbs with 128-bit products on 64-bit targets,
/// 26-bit limbs elsewhere (the 5x26 code stays the differential-test oracle).
#[cfg(target_pointer_width = "64")]
use wide as scalar;

#[cfg(test)]
mod tests;

/// Length in bytes of a Poly1305 one-time key.
///
/// The first 16 bytes encode `r`, which is internally clamped before use. The
/// last 16 bytes encode `s`, the final additive pad.
pub const KEY_LEN: usize = 32;

/// Length in bytes of a Poly1305 authentication tag.
///
/// Poly1305 tags are serialized little-endian values modulo `2^128`.
pub const TAG_LEN: usize = 16;

/// A Poly1305 one-time key.
///
/// The first 16 bytes are the clamped `r` value and the last 16 bytes are the
/// final additive pad. A `Key` must be used for exactly one message.
///
/// This type intentionally does not implement `Debug`, because keys are secret
/// material. The key bytes are best-effort zeroized on drop.
pub struct Key([u8; KEY_LEN]);

impl Key {
    /// Creates a Poly1305 one-time key from raw bytes.
    ///
    /// The bytes are not validated because every 32-byte string is a valid
    /// Poly1305 key after the required internal clamping step. This constructor
    /// does not enforce one-time use; protocol code must ensure uniqueness.
    #[inline]
    #[must_use]
    pub fn new(bytes: [u8; KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Copies a Poly1305 one-time key from a byte slice.
    ///
    /// This is a convenience constructor for protocol code that stores keys in
    /// slices. It returns [`InvalidKeyLength`] unless `bytes` is exactly
    /// [`KEY_LEN`] bytes long.
    pub fn copy_from_slice(bytes: &[u8]) -> Result<Self, InvalidKeyLength> {
        let key: [u8; KEY_LEN] = bytes.try_into().map_err(|_| InvalidKeyLength)?;
        Ok(Self::new(key))
    }

    /// Returns the raw key bytes.
    ///
    /// This accessor is crate-private so tests and backend glue can inspect key
    /// material without exposing secret bytes in the public API.
    #[cfg(test)]
    pub(crate) fn expose_bytes_for_tests(&self) -> &[u8; KEY_LEN] {
        &self.0
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

impl From<[u8; KEY_LEN]> for Key {
    #[inline]
    fn from(bytes: [u8; KEY_LEN]) -> Self {
        Self::new(bytes)
    }
}

impl TryFrom<&[u8]> for Key {
    type Error = InvalidKeyLength;

    #[inline]
    fn try_from(bytes: &[u8]) -> Result<Self, Self::Error> {
        Self::copy_from_slice(bytes)
    }
}

/// Error returned when a raw Poly1305 key is not exactly [`KEY_LEN`] bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidKeyLength;

impl fmt::Display for InvalidKeyLength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Poly1305 keys must be exactly 32 bytes")
    }
}

impl core::error::Error for InvalidKeyLength {}

/// A Poly1305 authentication tag.
///
/// Tags are fixed-size public values. This type intentionally does not
/// implement `PartialEq` or `Eq`, because derived equality for byte arrays may
/// short-circuit and should not be used for MAC verification. Use [`verify`]
/// when checking an untrusted expected tag.
///
/// `Tag` implements `Debug` because tags are not secret.
#[derive(Clone, Copy, Debug)]
pub struct Tag([u8; TAG_LEN]);

impl Tag {
    /// Returns the tag bytes.
    ///
    /// The returned bytes are the canonical 16-byte little-endian Poly1305 tag.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; TAG_LEN] {
        &self.0
    }
}

impl From<Tag> for [u8; TAG_LEN] {
    #[inline]
    fn from(tag: Tag) -> Self {
        tag.0
    }
}

/// Error returned when Poly1305 verification fails.
///
/// This error intentionally carries no details. A MAC verification failure
/// should not reveal whether the key, message, or expected tag was wrong.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifyError;

impl fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Poly1305 verification failed")
    }
}

impl core::error::Error for VerifyError {}

/// Computes a Poly1305 tag for `message` with a one-time `key`.
///
/// This function is deterministic and does not allocate. The portable backend
/// avoids secret-dependent branches and table lookups; message length is public.
///
/// This is equivalent to creating a [`Context`], calling [`Context::update`]
/// once with `message`, and then calling [`Context::finish`].
///
/// The key is consumed to make accidental one-time key reuse less convenient.
/// Raw `[u8; 32]` values can be passed directly because [`Key`] implements
/// `From<[u8; 32]>`. Consuming [`Key`] prevents reusing the same key object, but
/// it cannot prevent reuse of copied raw key bytes held by the caller.
#[inline]
#[must_use]
pub fn sign<K>(key: K, message: &[u8]) -> Tag
where
    K: Into<Key>,
{
    let key = key.into();
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    sign_core(&key.0, message)
}

/// Stack that one call uses, overwritten afterwards.
const WORK_STACK: usize = 1024;

#[inline(never)]
fn sign_core(key: &[u8; KEY_LEN], message: &[u8]) -> Tag {
    Tag(scalar::sign(key, message))
}

/// Verifies that `expected` is the Poly1305 tag for `message` under `key`.
///
/// Verification computes the tag and compares it with [`crate::constant_time_eq`]
/// so the comparison does not short-circuit on the first different byte. The key
/// is consumed for the same reason as [`sign`]: it discourages accidental reuse
/// of a [`Key`] object, but it cannot prevent reuse of copied raw key bytes that
/// remain in caller-owned memory.
pub fn verify<K>(key: K, message: &[u8], expected: &Tag) -> Result<(), VerifyError>
where
    K: Into<Key>,
{
    let actual = sign(key, message);
    if crate::constant_time_eq(actual.as_bytes(), expected.as_bytes()) {
        Ok(())
    } else {
        Err(VerifyError)
    }
}

/// Incremental Poly1305 authenticator state.
///
/// A `Context` processes one message for one [`Key`]. It buffers partial blocks
/// internally and returns a [`Tag`] when consumed by [`Context::finish`].
///
/// The context owns derived key material and the accumulator. It should not be
/// cloned or reused for another message.
pub struct Context(scalar::Context);

impl Context {
    /// Starts a Poly1305 computation with a one-time `key`.
    ///
    /// The key must not be reused with any other message. The constructor
    /// immediately clamps `r` in the backend state and copies the additive pad.
    /// The original key object is consumed and best-effort zeroized on drop.
    // Not inlined, here and in `finish`: that can put more copies of the state in the caller.
    #[inline(never)]
    #[must_use]
    pub fn new<K>(key: K) -> Self
    where
        K: Into<Key>,
    {
        let key = key.into();
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Self::new_inner(&key)
    }

    #[inline(never)]
    fn new_inner(key: &Key) -> Self {
        Self(scalar::Context::new(&key.0))
    }

    /// Adds message bytes to the authenticator.
    ///
    /// Input length and call boundaries are public. The accumulated message
    /// contents are processed without secret-dependent table lookups or branches
    /// in the portable backend.
    ///
    /// Calling `update` any number of times is equivalent to concatenating the
    /// inputs and authenticating them with [`sign`].
    pub fn update(&mut self, input: &[u8]) {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.update_core(input);
    }

    #[inline(never)]
    fn update_core(&mut self, input: &[u8]) {
        self.0.update(input);
    }

    /// Finishes authentication and returns the Poly1305 tag.
    ///
    /// This consumes the context so the same one-time key state cannot be
    /// accidentally finalized twice through this API. The compiler may keep a copy of the moved
    /// context on the caller's stack; [`sign`] leaves none.
    #[inline(never)]
    #[must_use]
    pub fn finish(mut self) -> Tag {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.finish_inner()
    }

    /// Takes a reference, because a move leaves a copy. The context is of no use after this.
    #[inline(never)]
    fn finish_inner(&mut self) -> Tag {
        Tag(self.0.finish())
    }
}
