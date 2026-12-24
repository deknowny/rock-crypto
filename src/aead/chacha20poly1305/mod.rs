//! ChaCha20-Poly1305 AEAD (RFC 8439 §2.8).
//!
//! Composed from [`crate::chacha20`] and [`crate::poly1305`]:
//!
//! 1. The one-time Poly1305 key is the first 32 bytes of the ChaCha20 block
//!    with counter 0.
//! 2. The payload is encrypted with ChaCha20 starting at counter 1.
//! 3. The tag is Poly1305 over `aad || pad16 || ciphertext || pad16 ||
//!    le64(aad_len) || le64(ciphertext_len)`.
//!
//! # Security Contract
//!
//! - A `(key, nonce)` pair must never be used to seal two different
//!   messages; reuse reveals the XOR of plaintexts and permits forgeries.
//! - [`Key::open_in_place_detached`] may decrypt long messages while it
//!   authenticates them. It compares tags with [`crate::constant_time_eq`] and
//!   on failure zeroes the whole buffer before it returns, so no plaintext and
//!   no unauthenticated ciphertext is left for the caller.
//! - Lengths of the AAD and payload are public. Payloads are limited to
//!   [`MAX_IN_OUT_LEN`] bytes by the 32-bit block counter.
//! - The key is best-effort zeroized on drop; the per-message Poly1305 key
//!   and keystream blocks are wiped by the underlying primitives.

use core::fmt;

use crate::chacha20::{self, BLOCK_LEN, Kernel};
use crate::{poly1305, zeroize};

#[cfg(test)]
mod tests;

/// Key length in bytes.
pub const KEY_LEN: usize = chacha20::KEY_LEN;
/// Nonce length in bytes.
pub const NONCE_LEN: usize = chacha20::NONCE_LEN;
/// Tag length in bytes.
pub const TAG_LEN: usize = poly1305::TAG_LEN;
/// Largest payload in bytes: `(2^32 - 1)` ChaCha20 blocks, because counter 0
/// is reserved for the Poly1305 key.
pub const MAX_IN_OUT_LEN: u64 = ((1u64 << 32) - 1) * chacha20::BLOCK_LEN as u64;

/// The 96-bit nonce. Nonces are public but must be unique per key.
pub use crate::chacha20::Nonce;

/// A ChaCha20-Poly1305 256-bit key.
///
/// Secret: no `Debug`, no `Clone`, best-effort zeroized on drop.
pub struct Key([u8; KEY_LEN]);

impl Key {
    /// Creates a key from raw bytes.
    #[inline]
    #[must_use]
    pub fn new(bytes: [u8; KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Copies a key from a slice; fails unless it is exactly [`KEY_LEN`]
    /// bytes.
    pub fn copy_from_slice(bytes: &[u8]) -> Result<Self, chacha20::InvalidKeyLength> {
        let key: &[u8; KEY_LEN] = bytes.try_into().map_err(|_| chacha20::InvalidKeyLength)?;
        Ok(Self(*key))
    }

    /// Encrypts `in_out` in place and returns the detached tag over `aad` and
    /// the ciphertext.
    ///
    /// Returns [`Error::TooLong`] (leaving `in_out` unchanged) if the payload
    /// exceeds [`MAX_IN_OUT_LEN`].
    pub fn seal_in_place_detached(
        &self,
        nonce: Nonce,
        aad: &[u8],
        in_out: &mut [u8],
    ) -> Result<Tag, Error> {
        crypt(Kernel::best(), &self.0, &nonce, aad, in_out, None)
    }

    /// Verifies `tag` over `aad` and the ciphertext in `in_out` and decrypts in
    /// place.
    ///
    /// On [`Error::AuthenticationFailed`] `in_out` is zeroed: neither plaintext
    /// nor ciphertext is left in it. On [`Error::TooLong`] the buffer is left
    /// unchanged (the length is public and no authentication was attempted).
    ///
    /// A long message may be decrypted in `in_out` before `tag` is checked. If
    /// other code can read that memory while this function runs (shared memory,
    /// a file mapping), it can see plaintext that has not been authenticated;
    /// open a private copy instead.
    pub fn open_in_place_detached(
        &self,
        nonce: Nonce,
        aad: &[u8],
        in_out: &mut [u8],
        tag: &Tag,
    ) -> Result<(), Error> {
        crypt(Kernel::best(), &self.0, &nonce, aad, in_out, Some(tag)).map(|_| ())
    }
}

/// Seals, or opens if there is a `received` tag. Returns the tag.
fn crypt(
    kernel: Kernel,
    key: &[u8; KEY_LEN],
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    received: Option<&Tag>,
) -> Result<Tag, Error> {
    check_len(in_out)?;
    // Less keystream needs less stack, and what is used has to be cleared.
    if in_out.len() <= SHORT {
        let _clear = zeroize::ClearStack::<SHORT_WORK_STACK>;
        return crypt_core::<SHORT_BLOCKS>(kernel, key, nonce, aad, in_out, received);
    }
    if kernel.is_wide(in_out.len()) {
        let _clear = zeroize::ClearStack::<WIDE_WORK_STACK>;
        return crypt_core::<{ chacha20::MOST_BLOCKS_WIDE }>(
            kernel, key, nonce, aad, in_out, received,
        );
    }
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    crypt_core::<{ chacha20::MOST_BLOCKS }>(kernel, key, nonce, aad, in_out, received)
}

/// [`crypt`] with room for `BLOCKS` keystream blocks outside the groups.
///
/// The keystream of a message has block 0 for the key of the tag, blocks 1 to n for the n whole
/// blocks of the message and block n + 1 for the rest. The groups at the end of the whole blocks
/// go through the kernels that interleave encryption with Poly1305. All other blocks come from one
/// batch: vector code makes several in about the time of one.
#[inline(never)]
fn crypt_core<const BLOCKS: usize>(
    kernel: Kernel,
    key: &[u8; KEY_LEN],
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    received: Option<&Tag>,
) -> Result<Tag, Error> {
    let len = in_out.len();
    let whole = len / BLOCK_LEN;
    let partial = !len.is_multiple_of(BLOCK_LEN);
    let before = kernel.blocks_before_groups(whole, partial);
    // At most 2^32 - 1 blocks (`check_len`), so counters that are used do not wrap. Those behind
    // them may, and those blocks are ignored.
    let counters: [u32; BLOCKS] = core::array::from_fn(|index| {
        if index <= before {
            index as u32
        } else {
            (whole as u32).wrapping_add((index - before) as u32)
        }
    });
    let mut keystream = [[0u8; BLOCK_LEN]; BLOCKS];
    let used = 1 + before + usize::from(partial);
    kernel.blocks(key, nonce.as_bytes(), &counters, used, &mut keystream);
    let (tag_key, keystream) = keystream
        .as_flattened()
        .split_first_chunk::<BLOCK_LEN>()
        .expect("at least one block");
    let (start_stream, end_stream) = keystream.split_at(before * BLOCK_LEN);

    let mut tag = poly1305::Blocks::new(tag_key.first_chunk().expect("64 bytes"));
    tag.absorb(aad);
    let (body, end) = in_out.split_at_mut(whole * BLOCK_LEN);
    let (start, groups) = body.split_at_mut(before * BLOCK_LEN);
    let counter = 1 + before as u32;
    let lengths = aad.len() as u128 | (len as u128) << 64;

    let Some(received) = received else {
        xor_bytes(start, start_stream);
        xor_bytes(end, end_stream);
        kernel.groups_with_tag::<false>(key, nonce.as_bytes(), counter, start, groups, &mut tag);
        tag.absorb(end);
        tag.number(lengths);
        return Ok(Tag(tag.finish()));
    };
    // Each group is hashed before it is decrypted. Until the comparison below the plaintext stays
    // inside this function.
    tag.absorb(start);
    kernel.groups_with_tag::<true>(key, nonce.as_bytes(), counter, &[], groups, &mut tag);
    tag.absorb(end);
    tag.number(lengths);
    let expected = Tag(tag.finish());
    if !crate::constant_time_eq(expected.as_bytes(), received.as_bytes()) {
        in_out.fill(0);
        return Err(Error::AuthenticationFailed);
    }
    xor_bytes(start, start_stream);
    xor_bytes(end, end_stream);
    Ok(expected)
}

fn xor_bytes(bytes: &mut [u8], keystream: &[u8]) {
    for (byte, &key_byte) in bytes.iter_mut().zip(keystream) {
        *byte ^= key_byte;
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

/// A detached 128-bit authentication tag.
///
/// Public once produced. No `PartialEq`: compare untrusted tags only through
/// [`Key::open_in_place_detached`].
#[derive(Clone, Copy, Debug)]
pub struct Tag([u8; TAG_LEN]);

impl Tag {
    /// Wraps received tag bytes for [`Key::open_in_place_detached`].
    #[inline]
    #[must_use]
    pub fn new(bytes: [u8; TAG_LEN]) -> Self {
        Self(bytes)
    }

    /// Returns the tag bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; TAG_LEN] {
        &self.0
    }
}

impl From<[u8; TAG_LEN]> for Tag {
    #[inline]
    fn from(bytes: [u8; TAG_LEN]) -> Self {
        Self(bytes)
    }
}

impl From<Tag> for [u8; TAG_LEN] {
    #[inline]
    fn from(tag: Tag) -> Self {
        tag.0
    }
}

/// ChaCha20-Poly1305 failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The payload exceeds [`MAX_IN_OUT_LEN`].
    TooLong,
    /// The tag did not verify. Carries no detail about why.
    AuthenticationFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TooLong => "ChaCha20-Poly1305 payload too long",
            Self::AuthenticationFailed => "ChaCha20-Poly1305 authentication failed",
        })
    }
}

impl core::error::Error for Error {}

fn check_len(in_out: &[u8]) -> Result<(), Error> {
    check_len_value(in_out.len())
}

/// Length rule split out so tests can exercise the limit without allocating
/// 256 GiB.
fn check_len_value(len: usize) -> Result<(), Error> {
    if len as u64 > MAX_IN_OUT_LEN {
        Err(Error::TooLong)
    } else {
        Ok(())
    }
}

/// Payloads up to this length are done with one batch of blocks by most kernels.
const SHORT: usize = (SHORT_BLOCKS - 1) * BLOCK_LEN;
/// Block 0 and the payload, as many as the kernels make at the cost of a few.
const SHORT_BLOCKS: usize = if cfg!(target_arch = "x86_64") { 6 } else { 5 };

/// Stack that sealing and opening use, overwritten afterwards: the kernels keep the key and the
/// keystream there. `ct-check` (`residue`) measures it. Clearing takes a good part of the time of a
/// short message, so there is a size for each group of lengths.
const SHORT_WORK_STACK: usize = 2048;
const WORK_STACK: usize = 3072;
const WIDE_WORK_STACK: usize = 6144;
