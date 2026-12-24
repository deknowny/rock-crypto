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

use crate::{chacha20, poly1305, zeroize};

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
        if in_out.len() < SHORT {
            let _clear = zeroize::ClearStack::<SHORT_WORK_STACK>;
            return self.seal_core(nonce, aad, in_out);
        }
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.seal_core(nonce, aad, in_out)
    }

    #[inline(never)]
    fn seal_core(&self, nonce: Nonce, aad: &[u8], in_out: &mut [u8]) -> Result<Tag, Error> {
        check_len(in_out)?;
        let len = in_out.len();
        let mut first = [0u8; FIRST_BLOCKS];
        let used = chacha20::BLOCK_LEN + start_len(len);
        chacha20::first_blocks(&self.0, &nonce, used, &mut first);
        let mut poly = start_tag(poly1305_key(&first), aad);
        let (start, rest) = in_out.split_at_mut(start_len(len));
        xor_bytes(start, &first[chacha20::BLOCK_LEN..]);
        poly.update(start);
        let counter = counter_after(start.len());
        let done =
            chacha20::xor_and_authenticate::<false>(&self.0, &nonce, counter, rest, &mut poly);
        let rest = &mut rest[done..];
        if !rest.is_empty() {
            chacha20::apply_keystream(self.0, nonce, counter_after(start.len() + done), rest)
                .map_err(|_| Error::TooLong)?;
            poly.update(rest);
        }
        Ok(finish_tag(poly, aad.len(), len))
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
        if in_out.len() < SHORT {
            let _clear = zeroize::ClearStack::<SHORT_WORK_STACK>;
            return self.open_core(nonce, aad, in_out, tag);
        }
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.open_core(nonce, aad, in_out, tag)
    }

    #[inline(never)]
    fn open_core(
        &self,
        nonce: Nonce,
        aad: &[u8],
        in_out: &mut [u8],
        tag: &Tag,
    ) -> Result<(), Error> {
        check_len(in_out)?;
        let len = in_out.len();
        let mut first = [0u8; FIRST_BLOCKS];
        let used = chacha20::BLOCK_LEN + start_len(len);
        chacha20::first_blocks(&self.0, &nonce, used, &mut first);
        let mut poly = start_tag(poly1305_key(&first), aad);
        let start = start_len(len);
        poly.update(&in_out[..start]);
        // Each group is hashed before it is decrypted. Until the comparison
        // below the plaintext stays inside this function.
        let done = chacha20::xor_and_authenticate::<true>(
            &self.0,
            &nonce,
            counter_after(start),
            &mut in_out[start..],
            &mut poly,
        );
        poly.update(&in_out[start + done..]);
        let expected = finish_tag(poly, aad.len(), len);
        if !crate::constant_time_eq(expected.as_bytes(), tag.as_bytes()) {
            in_out.fill(0);
            return Err(Error::AuthenticationFailed);
        }
        xor_bytes(&mut in_out[..start], &first[chacha20::BLOCK_LEN..]);
        let rest = &mut in_out[start + done..];
        if rest.is_empty() {
            return Ok(());
        }
        chacha20::apply_keystream(self.0, nonce, counter_after(start + done), rest)
            .map_err(|_| Error::TooLong)
    }
}

/// The key of the tag is the start of ChaCha20 block 0.
fn poly1305_key(first: &[u8; FIRST_BLOCKS]) -> poly1305::Key {
    let mut key_bytes = [0u8; poly1305::KEY_LEN];
    key_bytes.copy_from_slice(&first[..poly1305::KEY_LEN]);
    // The array is moved into the key, which wipes it on drop; the caller
    // clears the stack with the local copy.
    poly1305::Key::new(key_bytes)
}

/// The key of the tag and three blocks for the start of the payload.
const FIRST_BLOCKS: usize = 4 * chacha20::BLOCK_LEN;

/// How much of the payload to handle with the first keystream blocks: all of it when it fits,
/// otherwise whole blocks that would not have filled a group of the vector kernels.
fn start_len(len: usize) -> usize {
    const MOST: usize = FIRST_BLOCKS - chacha20::BLOCK_LEN;
    if len <= MOST {
        return len;
    }
    let left = len % chacha20::FUSED_GROUP_LEN;
    (left - left % chacha20::BLOCK_LEN).min(MOST)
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

/// The block counter of the payload byte `offset`, a multiple of the block
/// length (or the end of the payload). The payload starts at counter 1.
fn counter_after(offset: usize) -> u32 {
    // At most 2^32 - 1 blocks (`check_len`). When the whole maximum is done,
    // the counter wraps to 0 and nothing is left to encrypt with it.
    1u32.wrapping_add((offset / chacha20::BLOCK_LEN) as u32)
}

const ZEROS: [u8; 16] = [0u8; 16];

/// Stack that sealing and opening use, overwritten afterwards: the vector kernels keep the key and
/// the keystream there.
const WORK_STACK: usize = 3072;

/// Payloads below this length never reach the vector kernels and need less stack.
const SHORT: usize = 256;
const SHORT_WORK_STACK: usize = 1024;

/// Starts the RFC 8439 §2.8 MAC data: the padded AAD.
fn start_tag(poly_key: poly1305::Key, aad: &[u8]) -> poly1305::Context {
    let mut context = poly1305::Context::new(poly_key);
    context.update(aad);
    context.update(&ZEROS[..(16 - aad.len() % 16) % 16]);
    context
}

/// Completes the MAC data after the ciphertext: its padding and the lengths.
fn finish_tag(mut context: poly1305::Context, aad_len: usize, len: usize) -> Tag {
    context.update(&ZEROS[..(16 - len % 16) % 16]);
    let mut lengths = [0u8; 16];
    lengths[..8].copy_from_slice(&(aad_len as u64).to_le_bytes());
    lengths[8..].copy_from_slice(&(len as u64).to_le_bytes());
    context.update(&lengths);
    Tag(*context.finish().as_bytes())
}
