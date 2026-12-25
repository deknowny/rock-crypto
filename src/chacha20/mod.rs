//! ChaCha20 stream cipher.
//!
//! This module implements the RFC 8439 ChaCha20 block function and stream XOR
//! interface with a 256-bit key, 96-bit nonce, and 32-bit block counter. The
//! cipher is constant-time with respect to key, nonce, counter, and message
//! bytes: arithmetic uses fixed rotate/add/xor operations and has no
//! secret-indexed tables. Message length is public, so loops and final-block
//! handling branch on length. `audit/chacha20-rfc.md` has the derivation and the sources.
//!
//! There are vector kernels for NEON and SVE2 on AArch64 and for AVX2 and AVX-512VL on x86_64. Every
//! other CPU, also an x86_64 one without AVX2 and BMI2, computes one block at a time on the integer
//! units.

use core::fmt;

use crate::zeroize;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
pub(crate) mod aarch64;
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) mod kernel;
pub(crate) mod portable;
#[cfg(test)]
mod tests;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
pub(crate) mod x86_64;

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

/// The 16 words of RFC 8439, section 2.3: constants, key, counter, nonce.
pub(crate) type State = [u32; 16];

/// Stack that the functions here use, overwritten afterwards: words of the state are spilled there.
const WORK_STACK: usize = if cfg!(rock_check_only_stack_use) {
    128
} else {
    4096
};

/// The state before the rounds. The last row is the counter with the nonce, or for HChaCha20 the
/// input of 16 bytes.
#[inline(always)]
fn state_of(key: &[u8; KEY_LEN], last_row: [u32; 4]) -> State {
    let mut state = [0; 16];
    let (rows, _) = state.as_chunks_mut::<4>();
    // "expand 32-byte k"
    rows[0] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
    for (word, bytes) in rows[1..3].iter_mut().flatten().zip(key.as_chunks().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    rows[3] = last_row;
    state
}

/// The state for the block `counter`.
#[inline(always)]
pub(crate) fn initial_state(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> State {
    let mut last_row = [counter, 0, 0, 0];
    for (word, bytes) in last_row[1..].iter_mut().zip(nonce.as_chunks().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    state_of(key, last_row)
}

/// Returns one 64-byte ChaCha20 keystream block.
#[inline]
#[must_use]
pub fn keystream_block<K, N>(key: K, counter: u32, nonce: N) -> [u8; BLOCK_LEN]
where
    K: Into<Key>,
    N: Into<Nonce>,
{
    let key: Key = key.into();
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    keystream_block_inner(&key, counter, &nonce.into())
}

#[inline(never)]
fn keystream_block_inner(key: &Key, counter: u32, nonce: &Nonce) -> [u8; BLOCK_LEN] {
    let mut out = [0; BLOCK_LEN];
    portable::block(&initial_state(&key.0, counter, &nonce.0), &mut out);
    out
}

/// XORs ChaCha20 keystream into `buffer` in place.
///
/// Encryption and decryption are the same operation. The caller must ensure the
/// `(key, nonce, counter range)` is never reused with another plaintext.
///
/// The last block may have the counter `u32::MAX`. A longer buffer is refused and left unchanged.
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
    let key: Key = key.into();
    let blocks_left = (1u64 << 32) - u64::from(counter);
    if buffer.len().div_ceil(BLOCK_LEN) as u64 > blocks_left {
        return Err(CounterOverflow);
    }
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    apply_keystream_inner(&key, &nonce.into(), counter, buffer);
    Ok(())
}

#[inline(never)]
fn apply_keystream_inner(key: &Key, nonce: &Nonce, counter: u32, buffer: &mut [u8]) {
    let state = initial_state(&key.0, counter, &nonce.0);
    // For a single block a kernel would throw away most of its work.
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if buffer.len() > BLOCK_LEN && xor_on_vectors(&state, buffer) {
        return;
    }
    portable::xor(&state, buffer);
}

/// XORs the keystream into `buffer` with the best kernel of this CPU, or returns `false`.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[inline]
fn xor_on_vectors(state: &State, buffer: &mut [u8]) -> bool {
    use aarch64::{Best, NEON_BLOCKS};
    let state = &mut { *state };
    match Best::detect() {
        Some(Best::Sve2(sve2)) => kernel::xor::<4>(sve2, state, buffer),
        Some(Best::Xar(xar)) => kernel::xor::<NEON_BLOCKS>(xar.neon(), state, buffer),
        Some(Best::Neon(neon)) => kernel::xor::<NEON_BLOCKS>(neon, state, buffer),
        None => return false,
    }
    true
}

/// XORs the keystream into `buffer` with the best kernel of this CPU, or returns `false`.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[inline]
fn xor_on_vectors(state: &State, buffer: &mut [u8]) -> bool {
    use x86_64::Best;
    let state = &mut { *state };
    match Best::detect() {
        Some(Best::Avx512Vl(avx512)) => kernel::xor(avx512, state, buffer),
        Some(Best::Avx2(avx2)) => kernel::xor(avx2, state, buffer),
        None => return false,
    }
    true
}

/// HChaCha20 (draft-irtf-cfrg-xchacha section 2.2): a new key from `key` and
/// 16 bytes of a long nonce. The output is secret.
#[must_use]
pub fn hchacha20(key: &[u8; KEY_LEN], input: &[u8; 16]) -> [u8; KEY_LEN] {
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    hchacha20_inner(key, input)
}

/// [`hchacha20`] for the AEAD, which overwrites its stack itself.
#[inline(never)]
pub(crate) fn hchacha20_inner(key: &[u8; KEY_LEN], input: &[u8; 16]) -> [u8; KEY_LEN] {
    let mut last_row = [0; 4];
    for (word, bytes) in last_row.iter_mut().zip(input.as_chunks().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    let state = portable::rounds(state_of(key, last_row));
    // The first and the last row, as they are after the rounds.
    let mut out = [0; KEY_LEN];
    for (bytes, word) in out
        .as_chunks_mut()
        .0
        .iter_mut()
        .zip(state[..4].iter().chain(&state[12..]))
    {
        *bytes = word.to_le_bytes();
    }
    out
}
