//! HMAC-SHA1 (RFC 2104), legacy use only.

use core::fmt;

use super::{BLOCK_LEN, OUTPUT_LEN, Sha1};
use crate::zeroize;

/// Stack that one call uses, overwritten afterwards.
const WORK_STACK: usize = 2048;

/// Streaming HMAC-SHA1 (RFC 2104 / FIPS 198-1) for legacy protocols.
///
/// Keys of any length are accepted: keys longer than the 64-byte SHA-1 block
/// are first hashed, shorter keys are zero-padded, exactly as RFC 2104
/// specifies. The padded key blocks are wiped after the inner and outer
/// hashers absorb them; the hashers themselves wipe on drop. The type does
/// not implement `Debug` because its state is key-derived.
///
/// HMAC-SHA1 is not affected by SHA-1 collision attacks in the way plain
/// SHA-1 signatures are, but new designs should still prefer HMAC-SHA256.
#[derive(Clone)]
pub struct HmacSha1 {
    inner: Sha1,
    outer: Sha1,
}

impl HmacSha1 {
    /// Creates an HMAC-SHA1 context keyed with `key`. Never fails.
    #[must_use]
    pub fn new(key: &[u8]) -> Self {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Self::new_core(key)
    }

    #[inline(never)]
    fn new_core(key: &[u8]) -> Self {
        let mut block = [0u8; BLOCK_LEN];
        if key.len() > BLOCK_LEN {
            let mut hashed = super::digest(key);
            block[..OUTPUT_LEN].copy_from_slice(&hashed);
            zeroize::bytes(&mut hashed);
        } else {
            block[..key.len()].copy_from_slice(key);
        }

        let mut pad = [0u8; BLOCK_LEN];
        for (pad_byte, &key_byte) in pad.iter_mut().zip(&block) {
            *pad_byte = key_byte ^ 0x36;
        }
        let mut inner = Sha1::new();
        inner.update(&pad);

        for (pad_byte, &key_byte) in pad.iter_mut().zip(&block) {
            *pad_byte = key_byte ^ 0x5c;
        }
        let mut outer = Sha1::new();
        outer.update(&pad);

        zeroize::bytes(&mut pad);
        zeroize::bytes(&mut block);
        Self { inner, outer }
    }

    /// Appends `data` to the authenticated message.
    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    /// Returns the 20-byte tag of the message absorbed so far.
    // Not inlined: that would put another copy of the hash states in the caller.
    #[inline(never)]
    #[must_use]
    pub fn finalize(self) -> [u8; OUTPUT_LEN] {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.finalize_core()
    }

    /// Works on copies in its own frame, which is overwritten; `self` is wiped where it is.
    #[inline(never)]
    fn finalize_core(&self) -> [u8; OUTPUT_LEN] {
        let mut outer = self.outer.clone();
        let mut inner_digest = self.inner.clone().finalize();
        outer.update(&inner_digest);
        zeroize::bytes(&mut inner_digest);
        outer.finalize()
    }

    /// Checks `tag` against the message absorbed so far in constant time.
    ///
    /// Returns [`VerifyError`] when the tag differs or its length is not
    /// [`OUTPUT_LEN`]. Tag length is treated as public; truncated tags are
    /// not accepted.
    pub fn verify(self, tag: &[u8]) -> Result<(), VerifyError> {
        let expected = self.finalize();
        if crate::constant_time_eq(&expected, tag) {
            Ok(())
        } else {
            Err(VerifyError)
        }
    }
}

/// Returns HMAC-SHA1 of `message` under `key` in one call.
#[must_use]
pub fn hmac_sha1(key: &[u8], message: &[u8]) -> [u8; OUTPUT_LEN] {
    let mut context = HmacSha1::new(key);
    context.update(message);
    context.finalize()
}

/// Error returned when an HMAC-SHA1 tag does not verify.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifyError;

impl fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("HMAC-SHA1 tag mismatch")
    }
}

impl core::error::Error for VerifyError {}
