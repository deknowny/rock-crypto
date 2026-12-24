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

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod fused;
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
        check_len(in_out)?;
        if in_out.len() <= SHORT_LEN {
            let _clear = zeroize::ClearStack::<SHORT_STACK>;
            return Ok(Tag(crypt::<false>(self, &nonce, aad, in_out)));
        }
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Ok(Tag(crypt::<false>(self, &nonce, aad, in_out)))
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
        check_len(in_out)?;
        if in_out.len() <= SHORT_LEN {
            let _clear = zeroize::ClearStack::<SHORT_STACK>;
            return self.open_checked(&nonce, aad, in_out, tag);
        }
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.open_checked(&nonce, aad, in_out, tag)
    }

    #[inline(never)]
    fn open_checked(
        &self,
        nonce: &Nonce,
        aad: &[u8],
        in_out: &mut [u8],
        tag: &Tag,
    ) -> Result<(), Error> {
        // Until the comparison the plaintext stays inside this function.
        let mut expected = crypt::<true>(self, nonce, aad, in_out);
        let ok = crate::constant_time_eq(&expected, &tag.0);
        zeroize::bytes(&mut expected);
        if !ok {
            in_out.fill(0);
            return Err(Error::AuthenticationFailed);
        }
        Ok(())
    }
}

/// Stack that sealing and opening use, overwritten afterwards.
const WORK_STACK: usize = 4096;

/// Messages up to this length take a way that needs only [`SHORT_STACK`].
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
const SHORT_LEN: usize = fused::SHORT_LEN;
#[cfg(not(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64")))]
const SHORT_LEN: usize = 0;

/// The same as [`WORK_STACK`] for short messages, where the time for it matters.
const SHORT_STACK: usize = if SHORT_LEN == 0 { WORK_STACK } else { 1536 };

fn check_len(in_out: &[u8]) -> Result<(), Error> {
    if in_out.len() as u64 > MAX_IN_OUT_LEN {
        return Err(Error::TooLong);
    }
    Ok(())
}

/// Encrypts (`OPEN = false`) or decrypts `in_out` and returns the tag over `aad` and the
/// ciphertext. The caller has checked the length.
#[inline(never)]
fn crypt<const OPEN: bool>(
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if let Some(tag) = fused::crypt::<OPEN>(key, nonce, aad, in_out) {
        return tag;
    }
    two_passes::<OPEN>(key, nonce, aad, in_out)
}

/// The construction of RFC 8439, section 2.8, one step after the other.
#[inline(never)]
fn two_passes<const OPEN: bool>(
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    let mut state = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut first = [0; chacha20::BLOCK_LEN];
    chacha20::portable::block(&state, &mut first);
    let mut mac = match first.first_chunk() {
        Some(key) => poly1305::State::new(key),
        None => unreachable!(),
    };
    state[12] = 1;

    mac.padded(aad);
    if OPEN {
        mac.padded(in_out);
    }
    chacha20::portable::xor(&state, in_out);
    if !OPEN {
        mac.padded(in_out);
    }
    mac.blocks(&[length_block(aad, in_out)]);
    mac.tag()
}

/// The lengths in bytes as two little-endian numbers.
#[inline(always)]
fn length_block(aad: &[u8], in_out: &[u8]) -> [u8; 16] {
    (aad.len() as u128 | (in_out.len() as u128) << 64).to_le_bytes()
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
