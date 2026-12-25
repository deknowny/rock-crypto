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
//! `audit/poly1305-rfc.md` has the derivation and the sources.
//!
//! # Zeroization
//!
//! Secret key material is cleared on drop with best-effort volatile stores and
//! compiler fences from `crate::zeroize`. This prevents the wipe stores
//! themselves from being optimized away, but it does not erase register copies,
//! stack spills, moved temporaries, or caller-owned key material.

use core::fmt;

use crate::zeroize;

#[cfg(any(test, not(target_pointer_width = "64")))]
pub(crate) mod narrow;
#[cfg(test)]
mod tests;
#[cfg(any(test, target_pointer_width = "64"))]
pub(crate) mod wide;

#[cfg(not(target_pointer_width = "64"))]
pub(crate) use narrow as limbs;
#[cfg(target_pointer_width = "64")]
pub(crate) use wide as limbs;

/// Stack that the functions here use, overwritten afterwards.
const WORK_STACK: usize = if cfg!(rock_check_only_stack_use) {
    128
} else {
    768
};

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
    let key: Key = key.into();
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    sign_inner(&key, message)
}

#[inline(never)]
fn sign_inner(key: &Key, message: &[u8]) -> Tag {
    let mut state = State::new(&key.0);
    let (blocks, rest) = message.as_chunks();
    state.blocks(blocks);
    state.last(rest);
    Tag(state.tag())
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

/// The authenticator between two blocks: `r`, the accumulator and `s`. Secret, and without a `Drop`
/// of its own: the owner wipes it or the stack.
pub(crate) struct State {
    r: limbs::Multiplier,
    sum: limbs::Sum,
    pad: [u8; 16],
}

impl State {
    #[inline(always)]
    pub(crate) fn new(key: &[u8; KEY_LEN]) -> Self {
        let (mut r, mut pad) = ([0; 16], [0; 16]);
        r.copy_from_slice(&key[..16]);
        pad.copy_from_slice(&key[16..]);
        Self {
            r: limbs::Multiplier::new(&r),
            sum: Default::default(),
            pad,
        }
    }

    /// Absorbs whole blocks.
    #[inline]
    pub(crate) fn blocks(&mut self, blocks: &[[u8; 16]]) {
        let (r, mut sum) = (self.r, self.sum);
        for block in blocks {
            sum = r.absorb(sum, block, limbs::FULL_BLOCK);
        }
        self.sum = sum;
    }

    /// Absorbs the end of a message, less than a block, as RFC 8439, section 2.5, says.
    #[inline]
    fn last(&mut self, rest: &[u8]) {
        if !rest.is_empty() {
            let block = with_zeros(rest) | 1 << (8 * rest.len());
            self.sum = self.r.absorb(self.sum, &block.to_le_bytes(), 0);
        }
    }

    /// Absorbs bytes and the zeros that fill the last block, as the AEAD does.
    #[inline]
    pub(crate) fn padded(&mut self, bytes: &[u8]) {
        let (blocks, rest) = bytes.as_chunks();
        self.blocks(blocks);
        if !rest.is_empty() {
            self.blocks(&[with_zeros(rest).to_le_bytes()]);
        }
    }

    #[inline(always)]
    pub(crate) fn tag(&self) -> [u8; TAG_LEN] {
        limbs::tag(self.sum, &self.pad)
    }
}

/// Up to 15 bytes with zeros after them, as a little-endian number.
///
/// Two loads that overlap, and no copy into a buffer: that is a call of `memcpy`, and then the CPU can
/// only load a word of the buffer when all stores that it consists of have left the store queue.
#[inline(always)]
fn with_zeros(bytes: &[u8]) -> u128 {
    debug_assert!(bytes.len() < 16);
    let bits = 8 * bytes.len();
    if let (Some(first), Some(last)) = (bytes.first_chunk(), bytes.last_chunk()) {
        u128::from(u64::from_le_bytes(*first))
            | u128::from(u64::from_le_bytes(*last)) << (bits - 64)
    } else if let (Some(first), Some(last)) = (bytes.first_chunk(), bytes.last_chunk()) {
        u128::from(u32::from_le_bytes(*first))
            | u128::from(u32::from_le_bytes(*last)) << (bits - 32)
    } else {
        let number = |number, byte: &u8| number << 8 | u128::from(*byte);
        bytes.iter().rev().fold(0, number)
    }
}

/// Whole blocks that are absorbed `PER_ROUND` at a time between the rounds of a ChaCha20 kernel.
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) struct Beside<'a, const PER_ROUND: usize> {
    r: limbs::Multiplier,
    sum: limbs::Sum,
    blocks: &'a [[u8; 16]],
}

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl<'a, const PER_ROUND: usize> Beside<'a, PER_ROUND> {
    #[inline(always)]
    pub(crate) fn new(state: &State, blocks: &'a [[u8; 16]]) -> Self {
        Self {
            r: state.r,
            sum: state.sum,
            blocks,
        }
    }

    /// Absorbs what is left and updates `state`.
    #[inline(always)]
    pub(crate) fn finish(self, state: &mut State) {
        state.sum = self.sum;
        state.blocks(self.blocks);
    }
}

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl<const PER_ROUND: usize> crate::chacha20::kernel::Side for Beside<'_, PER_ROUND> {
    #[inline(always)]
    fn round(&mut self, _: usize) {
        if let Some((now, later)) = self.blocks.split_first_chunk::<PER_ROUND>() {
            for block in now {
                self.sum = self.r.absorb(self.sum, block, limbs::FULL_BLOCK);
            }
            self.blocks = later;
        }
    }
}

/// Incremental Poly1305 authenticator state for one message under one key.
///
/// It buffers partial blocks and returns a [`Tag`] when [`Context::finish`] consumes it. It owns
/// secret state: no `Clone`, no `Debug`, wiped on drop.
pub struct Context {
    state: State,
    /// The start of a block that is not complete, `used < 16` bytes long.
    buffer: [u8; 16],
    used: usize,
}

impl Context {
    /// Starts a computation with a one-time `key`, which must not be used for another message.
    #[must_use]
    pub fn new<K>(key: K) -> Self
    where
        K: Into<Key>,
    {
        let key: Key = key.into();
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Self::start(&key)
    }

    #[inline(never)]
    fn start(key: &Key) -> Self {
        Self {
            state: State::new(&key.0),
            buffer: [0; 16],
            used: 0,
        }
    }

    /// Adds message bytes. Any split of the message into calls gives the same tag.
    pub fn update(&mut self, input: &[u8]) {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.update_inner(input);
    }

    #[inline(never)]
    fn update_inner(&mut self, mut input: &[u8]) {
        if self.used > 0 {
            let free = &mut self.buffer[self.used..];
            let (start, rest) = input.split_at(input.len().min(free.len()));
            free[..start.len()].copy_from_slice(start);
            self.used += start.len();
            if self.used < 16 {
                return;
            }
            self.state.blocks(&[self.buffer]);
            input = rest;
        }
        let (blocks, rest) = input.as_chunks();
        self.state.blocks(blocks);
        self.buffer[..rest.len()].copy_from_slice(rest);
        self.used = rest.len();
    }

    /// Returns the tag of the message.
    #[must_use]
    pub fn finish(mut self) -> Tag {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.finish_inner()
    }

    #[inline(never)]
    fn finish_inner(&mut self) -> Tag {
        self.state.last(&self.buffer[..self.used]);
        Tag(self.state.tag())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        self.state.r.wipe();
        limbs::wipe(&mut self.state.sum);
        zeroize::bytes(&mut self.state.pad);
        zeroize::bytes(&mut self.buffer);
        zeroize::usize(&mut self.used);
    }
}
