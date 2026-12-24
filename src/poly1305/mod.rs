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

use core::fmt;

use crate::zeroize;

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
    todo!()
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

/// Incremental Poly1305 authenticator state for one message under one key.
///
/// It buffers partial blocks and returns a [`Tag`] when [`Context::finish`] consumes it. It owns
/// secret state: no `Clone`, no `Debug`, wiped on drop.
pub struct Context(());

impl Context {
    /// Starts a computation with a one-time `key`, which must not be used for another message.
    #[must_use]
    pub fn new<K>(key: K) -> Self
    where
        K: Into<Key>,
    {
        todo!()
    }

    /// Adds message bytes. Any split of the message into calls gives the same tag.
    pub fn update(&mut self, input: &[u8]) {
        todo!()
    }

    /// Returns the tag of the message.
    #[must_use]
    pub fn finish(self) -> Tag {
        todo!()
    }
}
