//! ChaCha20 stream cipher.
//!
//! This module implements the RFC 8439 ChaCha20 block function and stream XOR
//! interface with a 256-bit key, 96-bit nonce, and 32-bit block counter. The
//! cipher is constant-time with respect to key, nonce, counter, and message
//! bytes: arithmetic uses fixed rotate/add/xor operations and has no
//! secret-indexed tables. Message length is public, so loops and final-block
//! handling branch on length.

use core::fmt;

use crate::zeroize;

mod portable;

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod asm;

#[cfg(test)]
mod tests;

/// Length in bytes of a ChaCha20 key.
pub const KEY_LEN: usize = 32;

/// Length in bytes of an RFC 8439 ChaCha20 nonce.
pub const NONCE_LEN: usize = 12;

/// Length in bytes of one ChaCha20 block.
pub const BLOCK_LEN: usize = 64;

/// A ChaCha20 256-bit key.
///
/// This type intentionally does not implement `Debug`, because keys are secret
/// material. Key bytes are best-effort zeroized on drop.
pub struct Key([u8; KEY_LEN]);

impl Key {
    /// Creates a ChaCha20 key from raw bytes.
    #[inline]
    #[must_use]
    pub fn new(bytes: [u8; KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Copies a ChaCha20 key from a byte slice.
    pub fn copy_from_slice(bytes: &[u8]) -> Result<Self, InvalidKeyLength> {
        let key: &[u8; KEY_LEN] = bytes.try_into().map_err(|_| InvalidKeyLength)?;
        Ok(Self(*key))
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

/// A ChaCha20 96-bit nonce.
///
/// Nonces are not secret, but they must be unique for a given key and counter
/// range. Reusing `(key, nonce, counter block)` repeats keystream and breaks
/// confidentiality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nonce([u8; NONCE_LEN]);

impl Nonce {
    /// Creates a nonce from raw bytes.
    #[inline]
    #[must_use]
    pub fn new(bytes: [u8; NONCE_LEN]) -> Self {
        Self(bytes)
    }

    /// Returns the nonce bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; NONCE_LEN] {
        &self.0
    }
}

impl From<[u8; NONCE_LEN]> for Nonce {
    #[inline]
    fn from(bytes: [u8; NONCE_LEN]) -> Self {
        Self::new(bytes)
    }
}

/// Error returned when a raw ChaCha20 key is not exactly [`KEY_LEN`] bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidKeyLength;

impl fmt::Display for InvalidKeyLength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ChaCha20 keys must be exactly 32 bytes")
    }
}

impl core::error::Error for InvalidKeyLength {}

/// Error returned when a message would exceed the 32-bit block counter space.
///
/// RFC 8439 ChaCha20 has a 32-bit block counter, so a single `(key, nonce,
/// starting counter)` stream cannot cover more than the remaining counter range.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CounterOverflow;

impl fmt::Display for CounterOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ChaCha20 counter would overflow")
    }
}

impl core::error::Error for CounterOverflow {}

/// Returns one 64-byte ChaCha20 keystream block.
#[inline]
#[must_use]
pub fn keystream_block<K, N>(key: K, counter: u32, nonce: N) -> [u8; BLOCK_LEN]
where
    K: Into<Key>,
    N: Into<Nonce>,
{
    let key = key.into();
    let nonce = nonce.into();
    let _clear = zeroize::ClearStack::<1024>;
    block(&key.0, counter, &nonce.0)
}

/// XORs ChaCha20 keystream into `buffer` in place.
///
/// Encryption and decryption are the same operation. The caller must ensure the
/// `(key, nonce, counter range)` is never reused with another plaintext.
pub fn apply_keystream<K, N>(
    key: K,
    nonce: N,
    counter: u32,
    buffer: &mut [u8],
) -> Result<(), CounterOverflow>
where
    K: Into<Key>,
    N: Into<Nonce>,
{
    let key = key.into();
    let nonce = nonce.into();
    let _clear = zeroize::ClearStack::<3072>;
    apply_keystream_inner(&key.0, &nonce, counter, buffer)
}

/// [`apply_keystream`] for the AEAD, which overwrites its stack itself.
#[inline(never)]
pub(crate) fn apply_keystream_inner(
    key: &[u8; KEY_LEN],
    nonce: &Nonce,
    counter: u32,
    buffer: &mut [u8],
) -> Result<(), CounterOverflow> {
    let nonce = &nonce.0;
    let blocks = buffer.len().div_ceil(BLOCK_LEN);
    let remaining = (u64::from(u32::MAX) + 1) - u64::from(counter);
    if blocks as u64 > remaining {
        return Err(CounterOverflow);
    }

    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    if crate::cpu::neon() {
        asm::apply_keystream(key, nonce, counter, buffer);
        return Ok(());
    }

    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if crate::cpu::vector_baseline() {
        asm::apply_keystream(key, nonce, counter, buffer);
        return Ok(());
    }

    apply_keystream_portable(key, nonce, counter, buffer);
    Ok(())
}

/// [`apply_keystream`] over the longest prefix the interleaved kernels take,
/// together with Poly1305 over its ciphertext. Returns the length of that
/// prefix, 0 when there is no such kernel. The caller has checked that the
/// counter does not overflow and that `poly` has no partial block.
pub(crate) fn xor_and_authenticate<const OPEN: bool>(
    key: &[u8; KEY_LEN],
    nonce: &Nonce,
    counter: u32,
    buffer: &mut [u8],
    poly: &mut crate::poly1305::Context,
) -> usize {
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        target_pointer_width = "64",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    {
        asm::xor_and_authenticate::<OPEN>(key, &nonce.0, counter, buffer, poly)
    }
    #[cfg(not(all(
        feature = "asm",
        not(feature = "portable"),
        target_pointer_width = "64",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )))]
    {
        let _ = (key, nonce, counter, buffer, poly);
        0
    }
}

/// The length of the groups of [`xor_and_authenticate`].
pub(crate) const FUSED_GROUP_LEN: usize = if cfg!(target_arch = "aarch64") {
    256
} else {
    512
};

/// XORs the keystream from block 0 on into `blocks`, whole groups of four blocks, of which at
/// least the first `used` bytes are done. Vector code makes four blocks in about the time of one,
/// and an AEAD needs block 0 for the key of its tag anyway.
pub(crate) fn first_blocks(key: &[u8; KEY_LEN], nonce: &Nonce, used: usize, blocks: &mut [u8]) {
    debug_assert!(blocks.len().is_multiple_of(4 * BLOCK_LEN) && used <= blocks.len());
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    if used > BLOCK_LEN && crate::cpu::neon() {
        for (index, group) in blocks.as_chunks_mut().0.iter_mut().enumerate() {
            asm::xor_four(key, &nonce.0, 4 * index as u32, group);
        }
        return;
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if crate::cpu::vector_baseline() {
        return asm::apply_keystream(key, &nonce.0, 0, blocks);
    }
    apply_keystream_portable(key, &nonce.0, 0, &mut blocks[..used]);
}

fn apply_keystream_portable(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    for (block_index, chunk) in buffer.chunks_mut(BLOCK_LEN).enumerate() {
        let counter = counter.wrapping_add(block_index as u32);
        let mut keystream = portable::block(key, counter, nonce);
        for (byte, &key_byte) in chunk.iter_mut().zip(keystream.iter()) {
            *byte ^= key_byte;
        }
        zeroize::bytes(&mut keystream);
    }
}

/// HChaCha20 (draft-irtf-cfrg-xchacha section 2.2): a new key from `key` and
/// 16 bytes of a long nonce. The output is secret.
#[must_use]
pub fn hchacha20(key: &[u8; KEY_LEN], input: &[u8; 16]) -> [u8; KEY_LEN] {
    let _clear = zeroize::ClearStack::<1024>;
    hchacha20_inner(key, input)
}

/// [`hchacha20`] for the AEAD, which overwrites its stack itself.
#[inline(never)]
pub(crate) fn hchacha20_inner(key: &[u8; KEY_LEN], input: &[u8; 16]) -> [u8; KEY_LEN] {
    portable::hchacha20(key, input)
}

#[inline(never)]
fn block(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> [u8; BLOCK_LEN] {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    if crate::cpu::neon() {
        return asm::block(key, counter, nonce);
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if crate::cpu::vector_baseline() {
        let mut blocks = [0u8; 4 * BLOCK_LEN];
        asm::xor_four(key, nonce, counter, &mut blocks);
        let mut first = [0u8; BLOCK_LEN];
        first.copy_from_slice(&blocks[..BLOCK_LEN]);
        zeroize::bytes(&mut blocks);
        return first;
    }
    portable::block(key, counter, nonce)
}
