//! Common interface for the crate's cryptographic hash functions.
//!
//! [`Hash`] is the abstraction that keyed constructions such as
//! [`crate::hmac`] and [`crate::hkdf`] are generic over. It is sealed: only
//! hash functions implemented and reviewed inside `rock` can implement it, so
//! generic code can rely on the documented block and output lengths.

use crate::zeroize;

/// Largest digest produced by any [`Hash`] implementation, in bytes.
pub const MAX_OUTPUT_LEN: usize = 64;

/// Largest input block length of any [`Hash`] implementation, in bytes.
pub const MAX_BLOCK_LEN: usize = 128;

mod private {
    /// Seals [`super::Hash`] so downstream crates cannot add implementations.
    pub trait Sealed {}
}

pub(crate) use private::Sealed;

/// A streaming cryptographic hash function.
///
/// Implementations process input of any length without secret-dependent
/// branches or table lookups; the total input length and the boundaries of
/// `update` calls are treated as public. Contexts are `Clone` so keyed
/// constructions can precompute a state and fork it per message; every clone
/// is best-effort zeroized on drop.
pub trait Hash: Clone + Sealed {
    /// Input block length in bytes (64 for SHA-256, 128 for SHA-384/512).
    const BLOCK_LEN: usize;

    /// Digest length in bytes.
    const OUTPUT_LEN: usize;

    /// Creates a context in the algorithm's initial state.
    fn new() -> Self;

    /// Absorbs `data`. Repeated calls are equivalent to one call with the
    /// concatenation of all inputs.
    ///
    /// # Panics
    ///
    /// Panics if the total input exceeds the algorithm's FIPS 180-4 length
    /// limit (2^61 bytes for SHA-256, far beyond any addressable input).
    fn update(&mut self, data: &[u8]);

    /// Consumes the context and returns the digest.
    fn finish_digest(self) -> Digest;

    /// One-shot digest of `data`.
    #[must_use]
    fn digest(data: &[u8]) -> Digest {
        let mut context = Self::new();
        context.update(data);
        context.finish_digest()
    }
}

/// A hash output of at most [`MAX_OUTPUT_LEN`] bytes.
///
/// Digests are often secret in keyed constructions (HMAC inner hashes, HKDF
/// pseudorandom keys), so the buffer is best-effort zeroized on drop and the
/// type does not implement `PartialEq`; compare untrusted values with
/// [`crate::constant_time_eq`].
#[derive(Clone)]
pub struct Digest {
    bytes: [u8; MAX_OUTPUT_LEN],
    len: usize,
}

impl Digest {
    /// Builds a digest from the first `len` bytes of `bytes`.
    pub(crate) fn from_prefix(bytes: &[u8], len: usize) -> Self {
        debug_assert!(len <= MAX_OUTPUT_LEN);
        let mut out = Self {
            bytes: [0u8; MAX_OUTPUT_LEN],
            len,
        };
        out.bytes[..len].copy_from_slice(&bytes[..len]);
        out
    }

    /// Returns the digest bytes; the length equals the algorithm's
    /// [`Hash::OUTPUT_LEN`].
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl AsRef<[u8]> for Digest {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl core::fmt::Debug for Digest {
    /// Digests may be secret (for example HKDF PRKs), so `Debug` prints only
    /// the length.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Digest")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Drop for Digest {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.bytes);
    }
}
