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
//! - [`Key::open_in_place_detached`] compares tags with [`crate::constant_time_eq`]. Messages of
//!   up to 256 bytes, and messages of any length on a CPU without a vector kernel, are decrypted
//!   only after the right tag was found. A longer one is decrypted while it is authenticated,
//!   so its plaintext is in the buffer before the comparison. In both cases a wrong tag zeroes the
//!   whole buffer before the function returns: neither plaintext nor unauthenticated ciphertext
//!   is left for the caller.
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
        clearing_stack(in_out.len(), || self.seal_uncleared(&nonce, aad, in_out))
    }

    /// [`Key::seal_in_place_detached`] for a caller that clears the stack.
    #[inline(never)]
    pub(super) fn seal_uncleared(
        &self,
        nonce: &Nonce,
        aad: &[u8],
        in_out: &mut [u8],
    ) -> Result<Tag, Error> {
        // No test notices if this call is missing: that would take a message of 256 GiB.
        check_len(in_out.len() as u64)?;
        let mut tag = Tag([0; TAG_LEN]);
        crypt::<false>(self, nonce, aad, in_out, &mut tag.0);
        Ok(tag)
    }

    /// Verifies `tag` over `aad` and the ciphertext in `in_out` and decrypts in
    /// place.
    ///
    /// On [`Error::AuthenticationFailed`] `in_out` is zeroed: neither plaintext
    /// nor ciphertext is left in it. On [`Error::TooLong`] the buffer is left
    /// unchanged (the length is public and no authentication was attempted).
    ///
    /// A message of more than 256 bytes may be decrypted in `in_out` before `tag` is compared; a
    /// shorter one never is. If other code can read that memory while this function runs (shared
    /// memory, a file mapping), it can see plaintext that has not been authenticated; open a
    /// private copy instead.
    pub fn open_in_place_detached(
        &self,
        nonce: Nonce,
        aad: &[u8],
        in_out: &mut [u8],
        tag: &Tag,
    ) -> Result<(), Error> {
        clearing_stack(in_out.len(), || {
            self.open_uncleared(&nonce, aad, in_out, *tag)
        })
    }

    /// [`Key::open_in_place_detached`] for a caller that clears the stack.
    #[inline(never)]
    pub(super) fn open_uncleared(
        &self,
        nonce: &Nonce,
        aad: &[u8],
        in_out: &mut [u8],
        mut tag: Tag,
    ) -> Result<(), Error> {
        // As above, not tested here.
        check_len(in_out.len() as u64)?;
        if !crypt::<true>(self, nonce, aad, in_out, &mut tag.0) {
            in_out.fill(0);
            return Err(Error::AuthenticationFailed);
        }
        Ok(())
    }
}

/// Stack that sealing and opening use, overwritten afterwards, here and for XChaCha20-Poly1305. The most
/// that `ct-check` has seen at the optimization levels 1, 3, s and z is in `audit/chacha20-rfc.md`; it
/// depends on the compiler.
const WORK_STACK: usize = if cfg!(rock_check_only_stack_use) {
    128
} else {
    5120
};

/// The same for short messages, see [`little_stack`].
const SHORT_STACK: usize = if cfg!(rock_check_only_stack_use) {
    128
} else if cfg!(target_arch = "x86_64") {
    3072
} else {
    2048
};

/// The same for up to 256 bytes with `XAR` of the SHA-3 extension.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
const XAR_STACK: usize = if cfg!(rock_check_only_stack_use) {
    128
} else {
    3328
};

/// Whether a message of `len` bytes needs only [`SHORT_STACK`]. The time of such a message is not much
/// longer than that of clearing. It goes through `fused::short`, or on x86_64 without a vector kernel
/// through [`two_passes`]. SVE2 has no kernel with less stack.
#[inline]
fn little_stack(len: usize) -> bool {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    let fits = len <= 64
        && matches!(
            fused::Best::detect(),
            Some(fused::Best::Neon(_) | fused::Best::Xar(_))
        );
    #[cfg(not(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64")))]
    let fits = len <= 320 && cfg!(target_arch = "x86_64");
    fits
}

/// Runs an operation on a message of `len` bytes and overwrites the stack that it has used. The operation
/// must be a call that is not inlined. One area for all of it: one inside another would end deeper.
#[inline(always)]
pub(super) fn clearing_stack<T>(len: usize, operation: impl FnOnce() -> T) -> T {
    if little_stack(len) {
        let _clear = zeroize::ClearStack::<SHORT_STACK>;
        return operation();
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    if len <= fused::XAR_LEN && matches!(fused::Best::detect(), Some(fused::Best::Xar(_))) {
        let _clear = zeroize::ClearStack::<XAR_STACK>;
        return operation();
    }
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    operation()
}

/// Whether the block counter suffices for `len` bytes.
fn check_len(len: u64) -> Result<(), Error> {
    if len > MAX_IN_OUT_LEN {
        return Err(Error::TooLong);
    }
    Ok(())
}

/// Encrypts `in_out`, writes the tag to `tag` and returns `true`, or with `OPEN` decrypts `in_out` and
/// returns whether `tag` was right. If it was not, what `in_out` has is unspecified.
#[inline(never)]
fn crypt<const OPEN: bool>(
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool {
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if let Some(best) = fused::Best::detect() {
        return fused::crypt::<OPEN>(best, key, nonce, aad, in_out, tag);
    }
    two_passes::<OPEN>(key, nonce, aad, in_out, tag)
}

/// The end of [`crypt`], with the tag that the message should have.
#[inline(always)]
fn give_or_compare<const OPEN: bool>(right: &[u8; TAG_LEN], tag: &mut [u8; TAG_LEN]) -> bool {
    if OPEN {
        return crate::constant_time_eq(right, tag);
    }
    *tag = *right;
    true
}

/// The text of RFC 8439, section 2.8, as it stands: one primitive after the other. Opening decrypts
/// only what has the right tag.
#[inline(never)]
fn two_passes<const OPEN: bool>(
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool {
    let mut state = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut first = [0; chacha20::BLOCK_LEN];
    chacha20::portable::block(&state, &mut first);
    let mut mac = match first.first_chunk() {
        Some(key) => poly1305::State::new(key),
        None => unreachable!(),
    };
    state[12] = 1;

    if !OPEN {
        chacha20::portable::xor(&state, in_out);
    }
    mac.padded(aad);
    mac.padded(in_out);
    mac.blocks(&[length_block(aad, in_out)]);
    let done = give_or_compare::<OPEN>(&mac.tag(), tag);
    if OPEN && done {
        chacha20::portable::xor(&state, in_out);
    }
    done
}

/// The last block that is authenticated: both lengths in bytes.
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
