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

mod kernel;
mod portable;
pub(crate) use kernel::{Kernel, MOST_BLOCKS};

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

/// Temporary.
#[doc(hidden)]
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
pub mod lab {
    use super::asm::x86_64::lanes::avx2;
    use crate::poly1305::Blocks;
    use core::hint::black_box;
    use std::{println, time::Instant};

    fn time(name: &str, mut operation: impl FnMut()) {
        let mut best = f64::MAX;
        for _ in 0..15 {
            let start = Instant::now();
            for _ in 0..20000 {
                operation();
            }
            best = best.min(start.elapsed().as_secs_f64() / 20000.0 * 1e9);
        }
        println!("lab {name:<28} {best:7.1}");
    }

    #[inline(never)]
    fn sse_clear<const N: usize>() {
        let mut area = [const { core::mem::MaybeUninit::<u8>::uninit() }; N];
        // SAFETY: writes the array.
        unsafe {
            core::arch::asm!(
                "xorps {z}, {z}",
                "2:",
                "movups [{at}], {z}", "movups [{at} + 16], {z}",
                "movups [{at} + 32], {z}", "movups [{at} + 48], {z}",
                "add {at}, 64", "sub {left}, 64", "jne 2b",
                at = inout(reg) area.as_mut_ptr() => _,
                left = inout(reg) N => _,
                z = out(xmm_reg) _,
                options(nostack),
            );
        }
    }

    pub fn run() {
        let (key, nonce) = ([7u8; 32], [9u8; 12]);
        let mut big = std::vec![1u8; 4096];
        // SAFETY: the lab runs on CPUs with AVX2.
        unsafe {
            let out = big.first_chunk_mut().unwrap();
            time("rows two", || {
                avx2::two_blocks(&key, &nonce, &[1, 2], black_box(out))
            });
            let out = big.first_chunk_mut().unwrap();
            time("rows four", || {
                avx2::four_blocks(&key, &nonce, &[1, 2, 3, 4], black_box(out))
            });
            let out = big.first_chunk_mut().unwrap();
            time("rows six", || {
                avx2::six_blocks(&key, &nonce, &[1, 2, 3, 4, 5, 6], black_box(out))
            });
            let out = big.first_chunk_mut().unwrap();
            time("eight", || {
                avx2::some_blocks(&key, &nonce, &[1; 8], black_box(out))
            });
            let out = big.as_chunks_mut().0;
            time("8 groups", || {
                avx2::groups(&key, &nonce, 1, black_box(&mut out[..8]))
            });
            let mut tag = Blocks::new(&key);
            time("8 groups with tag, open", || {
                avx2::groups_with_tag::<true>(
                    &key,
                    &nonce,
                    1,
                    &[],
                    black_box(&mut out[..8]),
                    &mut tag,
                )
            });
        }
        time("portable block", || {
            black_box(super::portable::block(&key, 1, &nonce));
        });
        for len in [16, 256, 512, 4096] {
            time(&std::format!("tag {len}"), || {
                let mut tag = Blocks::new(black_box(&key));
                tag.absorb(black_box(&big[..len]));
                black_box(tag.finish());
            });
        }
        time("clear 2048", || drop(crate::zeroize::ClearStack::<2048>));
        time("clear 6144", || drop(crate::zeroize::ClearStack::<6144>));
        time("sse clear 2048", sse_clear::<2048>);
        time("sse clear 6144", sse_clear::<6144>);
    }
}
