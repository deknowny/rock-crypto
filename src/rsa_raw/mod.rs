//! Raw RSA public-key operation for 2048-bit keys (MTProto handshake).
//!
//! MTProto encrypts its own `RSA_PAD` block with the server's public key using
//! textbook RSA: `c = m^e mod n` with no PKCS#1 padding. This module provides
//! exactly that operation and nothing else; it is **not** a general-purpose RSA
//! encryption API and must not be used where OAEP or PKCS#1 v1.5 is expected.
//!
//! # Constant-Time Scope
//!
//! The modulus and public exponent are public, so exponentiation uses the
//! variable-time public-exponent path ([`Modulus::pow_public_vartime`]). The
//! message is processed with constant-time Montgomery multiplication; the range
//! check `m < n` is declassified because MTProto retries with a fresh random
//! block on rejection, which reveals the outcome anyway.

use core::fmt;

use crate::bignum::{self, Modulus, U2048};

#[cfg(test)]
mod tests;

/// Length in bytes of a 2048-bit RSA modulus, message block, and ciphertext.
pub const MODULUS_LEN: usize = 256;

/// Largest accepted public exponent, `2^33 - 1` (the bound MTProto clients use).
pub const MAX_PUBLIC_EXPONENT: u64 = (1 << 33) - 1;

/// Errors returned by raw RSA key loading and encryption.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The modulus is not exactly 2048 bits long after stripping leading zeros.
    InvalidModulusSize {
        /// Bit length of the supplied modulus.
        bits: usize,
    },
    /// The modulus is even.
    ModulusEven,
    /// The public exponent is even, below 3, above [`MAX_PUBLIC_EXPONENT`], or
    /// encoded in more than 8 bytes.
    InvalidExponent,
    /// The message block is not exactly [`MODULUS_LEN`] bytes.
    InvalidMessageLength {
        /// Supplied length.
        got: usize,
    },
    /// The message block, read as a big-endian integer, is not below `n`.
    MessageOutOfRange,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModulusSize { bits } => {
                write!(f, "RSA modulus must be 2048 bits, got {bits}")
            }
            Self::ModulusEven => f.write_str("RSA modulus is even"),
            Self::InvalidExponent => f.write_str("invalid RSA public exponent"),
            Self::InvalidMessageLength { got } => {
                write!(f, "RSA block must be {MODULUS_LEN} bytes, got {got}")
            }
            Self::MessageOutOfRange => f.write_str("RSA block is not below the modulus"),
        }
    }
}

impl core::error::Error for Error {}

/// A validated 2048-bit RSA public key `(n, e)`.
///
/// The key is public data. Construction rejects moduli that are not exactly
/// 2048 bits or are even, and exponents outside `3..=2^33-1` or even.
#[derive(Clone, Debug)]
pub struct PublicKey {
    modulus: Modulus<32>,
    exponent: u64,
}

impl PublicKey {
    /// Loads a key from big-endian modulus and exponent bytes.
    ///
    /// Leading zero bytes are stripped first (DER integers carry a sign byte),
    /// then the modulus must be exactly 2048 bits with its top bit set.
    pub fn from_be_bytes(n: &[u8], e: &[u8]) -> Result<Self, Error> {
        let n = strip_leading_zeros(n);
        let e = strip_leading_zeros(e);
        if n.len() != MODULUS_LEN || n[0] & 0x80 == 0 {
            let bits = if n.is_empty() {
                0
            } else {
                n.len() * 8 - n[0].leading_zeros() as usize
            };
            return Err(Error::InvalidModulusSize { bits });
        }
        if e.len() > 8 {
            return Err(Error::InvalidExponent);
        }
        let mut e_buf = [0u8; 8];
        e_buf[8 - e.len()..].copy_from_slice(e);
        let exponent = u64::from_be_bytes(e_buf);
        if !(3..=MAX_PUBLIC_EXPONENT).contains(&exponent) || exponent & 1 == 0 {
            return Err(Error::InvalidExponent);
        }

        let n = U2048::from_be_bytes(n).map_err(|_| Error::InvalidModulusSize { bits: 0 })?;
        let modulus = Modulus::new(n).map_err(|error| match error {
            bignum::Error::ModulusEven => Error::ModulusEven,
            // Zero/one cannot occur: the top bit is set.
            _ => Error::InvalidModulusSize { bits: 0 },
        })?;
        Ok(Self { modulus, exponent })
    }

    /// Returns the modulus `n`.
    #[must_use]
    pub fn modulus(&self) -> &U2048 {
        self.modulus.value()
    }

    /// Returns the public exponent `e`.
    #[must_use]
    pub fn exponent(&self) -> u64 {
        self.exponent
    }

    /// Computes `block^e mod n` and returns it as 256 big-endian bytes.
    ///
    /// `block` must be exactly [`MODULUS_LEN`] bytes and, read big-endian,
    /// strictly below `n`; otherwise [`Error::InvalidMessageLength`] or
    /// [`Error::MessageOutOfRange`] is returned so the caller can draw a new
    /// random block. No padding is applied.
    pub fn encrypt_raw(&self, block: &[u8]) -> Result<[u8; MODULUS_LEN], Error> {
        let m = U2048::from_be_bytes(block)
            .map_err(|_| Error::InvalidMessageLength { got: block.len() })?;
        let c = self
            .modulus
            .pow_public_vartime(&m, &self.exponent.to_be_bytes())
            .map_err(|_| Error::MessageOutOfRange)?;
        Ok(c.to_be_array())
    }
}

fn strip_leading_zeros(bytes: &[u8]) -> &[u8] {
    let first = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    &bytes[first..]
}
