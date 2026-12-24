//! HKDF (RFC 5869), generic over the crate's hash functions.
//!
//! [`extract`] turns input keying material and an optional salt into a
//! pseudorandom key ([`Prk`]); [`Prk::expand`] derives output keying material
//! for a context string `info`. TLS 1.3 key schedules use
//! [`Prk::from_secret`] to continue from a previously derived secret.
//!
//! # Security Contract
//!
//! - Output lengths above `255 * H::OUTPUT_LEN` are rejected with
//!   [`OutputTooLong`] before any output byte is written.
//! - Salt, `info`, and output lengths are public. Key material is processed
//!   by HMAC without secret-dependent branches.
//! - A [`Prk`] holds only the precomputed HMAC key states, which are
//!   best-effort zeroized on drop; intermediate expansion blocks are wiped.

use core::fmt;

use crate::hash::{Hash, MAX_OUTPUT_LEN};
use crate::hmac;
use crate::zeroize;

#[cfg(test)]
mod tests;

/// A pseudorandom key for hash function `H`, the output of HKDF-Extract.
///
/// No `Debug` implementation: the key is secret.
pub struct Prk<H: Hash> {
    key: hmac::Key<H>,
}

impl<H: Hash> Clone for Prk<H> {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
        }
    }
}

/// Error returned when the requested HKDF output exceeds `255 * HashLen`
/// bytes (RFC 5869 §2.3).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputTooLong {
    /// The requested output length in bytes.
    pub requested: usize,
    /// The maximum output length for the hash function in bytes.
    pub max: usize,
}

impl fmt::Display for OutputTooLong {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "HKDF output of {} bytes exceeds the maximum of {} bytes",
            self.requested, self.max
        )
    }
}

impl core::error::Error for OutputTooLong {}

/// HKDF-Extract: `PRK = HMAC-Hash(salt, ikm)`.
///
/// An empty `salt` is equivalent to `HashLen` zero bytes, as RFC 5869
/// specifies for an absent salt.
#[must_use]
pub fn extract<H: Hash>(salt: &[u8], ikm: &[u8]) -> Prk<H> {
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    extract_core(salt, ikm)
}

/// Stack that one call uses, overwritten afterwards: that of HMAC below a frame with its states.
const WORK_STACK: usize = 2 * hmac::WORK_STACK;

#[inline(never)]
fn extract_core<H: Hash>(salt: &[u8], ikm: &[u8]) -> Prk<H> {
    let salt_key = hmac::Key::<H>::new_inner(salt);
    let prk = hmac::sign_inner(&salt_key, ikm);
    Prk {
        key: hmac::Key::new_inner(prk.as_bytes()),
    }
}

impl<H: Hash> Prk<H> {
    /// Uses `secret` directly as a PRK, skipping HKDF-Extract.
    ///
    /// Only appropriate when `secret` is already uniformly random of at least
    /// `HashLen` bytes, for example a TLS 1.3 traffic secret or the output of
    /// a previous [`Prk::expand`].
    #[must_use]
    pub fn from_secret(secret: &[u8]) -> Self {
        Self {
            key: hmac::Key::new(secret),
        }
    }

    /// Returns the largest output length [`Prk::expand`] accepts:
    /// `255 * H::OUTPUT_LEN`.
    #[must_use]
    pub const fn max_output_len() -> usize {
        255 * H::OUTPUT_LEN
    }

    /// HKDF-Expand: fills `out` with `L = out.len()` bytes of output keying
    /// material for the context `info`, given as slices to be concatenated
    /// (convenient for TLS `HkdfLabel` structures).
    ///
    /// Returns [`OutputTooLong`] and leaves `out` untouched if
    /// `out.len() > 255 * H::OUTPUT_LEN`. An empty `out` is valid.
    pub fn expand(&self, info: &[&[u8]], out: &mut [u8]) -> Result<(), OutputTooLong> {
        let max = Self::max_output_len();
        if out.len() > max {
            return Err(OutputTooLong {
                requested: out.len(),
                max,
            });
        }
        let _clear = zeroize::ClearStack::<WORK_STACK>;
        self.expand_core(info, out);
        Ok(())
    }

    /// [`Self::expand`] for a valid length.
    #[inline(never)]
    fn expand_core(&self, info: &[&[u8]], out: &mut [u8]) {
        // T(0) = empty; T(i) = HMAC(PRK, T(i-1) || info || i).
        let mut previous = [0u8; MAX_OUTPUT_LEN];
        let mut previous_len = 0;
        for (index, chunk) in out.chunks_mut(H::OUTPUT_LEN).enumerate() {
            let mut context = hmac::Context::with_key(&self.key);
            context.update(&previous[..previous_len]);
            for part in info {
                context.update(part);
            }
            // `index < 255` is guaranteed by the length check above.
            context.update(&[(index + 1) as u8]);
            context.finish_into(&mut previous[..H::OUTPUT_LEN]);
            previous_len = H::OUTPUT_LEN;
            chunk.copy_from_slice(&previous[..chunk.len()]);
        }
        zeroize::bytes(&mut previous);
    }
}
