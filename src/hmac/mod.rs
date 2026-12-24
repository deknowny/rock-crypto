//! HMAC (RFC 2104, FIPS 198-1), generic over the crate's hash functions.
//!
//! Use `hmac::Key::<Sha256>`, `hmac::Key::<Sha384>`, or `hmac::Key::<Sha512>`
//! for HMAC-SHA256/384/512.
//!
//! # Security Contract
//!
//! - Keys of any length are accepted. Keys longer than the hash block length
//!   are first hashed, as RFC 2104 requires. The key *length* is treated as
//!   public; key bytes are not.
//! - [`verify`] recomputes the tag and compares it with
//!   [`crate::constant_time_eq`], which scans every byte. Only full-length
//!   tags are accepted: a truncated or over-long expected tag is rejected
//!   without comparison, because tag length is public protocol data.
//! - [`Key`] stores the hash states after absorbing `K ^ ipad` and
//!   `K ^ opad`, not the raw key. Those states are secret, are best-effort
//!   zeroized on drop by the hash contexts, and the type has no `Debug`.

use core::fmt;

use crate::hash::{Digest, Hash, MAX_BLOCK_LEN};
use crate::zeroize;

#[cfg(test)]
mod tests;

const IPAD: u8 = 0x36;
const OPAD: u8 = 0x5c;

/// Stack that one call uses, overwritten afterwards: copies of the hash states, the padded key and
/// the message schedule. For SHA-512 they are estimated to take 1.6 KiB.
pub(crate) const WORK_STACK: usize = 2048;

/// A precomputed HMAC key for hash function `H`.
///
/// Holds the inner and outer hash states after absorbing the padded key, so
/// each message costs only the message blocks plus two finalizations. Cloning
/// copies those secret states; every copy is wiped on drop.
pub struct Key<H: Hash> {
    inner: H,
    outer: H,
}

impl<H: Hash> Clone for Key<H> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            outer: self.outer.clone(),
        }
    }
}

impl<H: Hash> Key<H> {
    /// Derives an HMAC key from raw key bytes of any length.
    ///
    /// Keys longer than `H::BLOCK_LEN` are replaced by `H(key)`; shorter keys
    /// are zero-padded. An empty key is valid (and equivalent to an all-zero
    /// key of any length up to the block size), which HKDF relies on for an
    /// absent salt. The padded key block is wiped before returning.
    #[must_use]
    pub fn new(key: &[u8]) -> Self {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        Self::new_inner(key)
    }

    /// [`Self::new`] for callers that overwrite their stack themselves.
    #[inline(never)]
    pub(crate) fn new_inner(key: &[u8]) -> Self {
        let mut padded = [0u8; MAX_BLOCK_LEN];
        let block = &mut padded[..H::BLOCK_LEN];
        // Branch on the public key length only.
        if key.len() > H::BLOCK_LEN {
            let digest = H::digest(key);
            block[..H::OUTPUT_LEN].copy_from_slice(digest.as_bytes());
        } else {
            block[..key.len()].copy_from_slice(key);
        }

        for byte in block.iter_mut() {
            *byte ^= IPAD;
        }
        let mut inner = H::new();
        inner.update(block);

        for byte in block.iter_mut() {
            *byte ^= IPAD ^ OPAD;
        }
        let mut outer = H::new();
        outer.update(block);

        zeroize::bytes(&mut padded);
        Self { inner, outer }
    }
}

/// An HMAC tag of length `H::OUTPUT_LEN`.
///
/// Tags are public once produced, but they deliberately do not implement
/// `PartialEq`: derived equality may short-circuit. Use [`verify`] to check
/// an untrusted tag.
#[derive(Clone)]
pub struct Tag(Digest);

impl Tag {
    /// Returns the tag bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl AsRef<[u8]> for Tag {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl fmt::Debug for Tag {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Tag")
            .field(&self.as_bytes())
            .finish()
    }
}

/// Incremental HMAC computation over one message.
pub struct Context<H: Hash> {
    inner: H,
    outer: H,
}

impl<H: Hash> Context<H> {
    /// Starts an HMAC computation under `key`. The key is not consumed and
    /// can authenticate any number of messages.
    #[must_use]
    pub fn with_key(key: &Key<H>) -> Self {
        Self {
            inner: key.inner.clone(),
            outer: key.outer.clone(),
        }
    }

    /// Absorbs message bytes. Call boundaries are public; repeated calls are
    /// equivalent to one call on the concatenation.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    /// Finishes the computation and returns the tag.
    // Not inlined: that would put another copy of the hash states in the caller.
    #[inline(never)]
    #[must_use]
    pub fn finish(mut self) -> Tag {
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.finish_core()
    }

    #[inline(never)]
    fn finish_core(&mut self) -> Tag {
        Tag(Digest::new(H::OUTPUT_LEN, |out| self.finish_into(out)))
    }

    /// Writes the tag to `out` (`H::OUTPUT_LEN` bytes) without moving the hash states, because a
    /// move leaves a copy. The context is of no use after this.
    pub(crate) fn finish_into(&mut self, out: &mut [u8]) {
        self.inner.finish_into(out);
        self.outer.update(out);
        self.outer.finish_into(out);
    }
}

/// Computes the HMAC tag of `data` under `key`.
#[must_use]
pub fn sign<H: Hash>(key: &Key<H>, data: &[u8]) -> Tag {
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    sign_inner(key, data)
}

/// [`sign`] for callers that overwrite their stack themselves.
#[inline(never)]
pub(crate) fn sign_inner<H: Hash>(key: &Key<H>, data: &[u8]) -> Tag {
    let mut context = Context::with_key(key);
    context.update(data);
    context.finish_core()
}

/// Error returned when HMAC verification fails.
///
/// Carries no detail: callers learn only that the tag did not verify, not
/// whether the length or the bytes were wrong.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifyError;

impl fmt::Display for VerifyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("HMAC verification failed")
    }
}

impl core::error::Error for VerifyError {}

/// Verifies that `expected_tag` is the full-length HMAC of `data` under
/// `key`.
///
/// The tag is recomputed and compared with [`crate::constant_time_eq`]. A
/// tag whose length differs from `H::OUTPUT_LEN` (for example a truncated
/// tag) is rejected; truncated-HMAC protocols must compare explicitly.
pub fn verify<H: Hash>(key: &Key<H>, data: &[u8], expected_tag: &[u8]) -> Result<(), VerifyError> {
    let actual = sign(key, data);
    if crate::constant_time_eq(actual.as_bytes(), expected_tag) {
        Ok(())
    } else {
        Err(VerifyError)
    }
}
