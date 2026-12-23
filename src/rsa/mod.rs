//! RSA signature verification (RFC 8017): RSASSA-PKCS1-v1_5 and RSASSA-PSS with SHA-256,
//! SHA-384 and SHA-512, for public moduli of 2048 to 4096 bits. This is what X.509 chains and
//! TLS 1.3 `CertificateVerify` (`rsa_pss_rsae_*`) need; there is no signing and no
//! encryption here (see [`crate::rsa_raw`] for MTProto's raw operation).
//!
//! PSS requires the salt length to equal the digest length, as TLS 1.3 (RFC 8446 §4.2.3) and
//! the Web PKI profile do, and MGF1 with the same hash.
//!
//! # Constant-Time Scope
//!
//! Everything here is public: the key, the message, the signature. Exponentiation uses the
//! variable-time public-exponent path.

use core::fmt;

use crate::bignum::{Modulus, Uint};
use crate::hash::Hash;
use crate::sha2::{Sha256, Sha384, Sha512};

#[cfg(test)]
mod tests;

/// Smallest accepted modulus in bits.
pub const MIN_MODULUS_BITS: usize = 2048;
/// Largest accepted modulus in bits.
pub const MAX_MODULUS_BITS: usize = 4096;
const MAX_LEN: usize = MAX_MODULUS_BITS / 8;

/// Errors from key loading and verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The modulus is outside 2048..=4096 bits or even.
    InvalidModulus,
    /// The exponent is even, below 3 or above 2^33 - 1.
    InvalidExponent,
    /// The signature does not verify (wrong length, not below n, or a padding/digest
    /// mismatch).
    InvalidSignature,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidModulus => "invalid RSA modulus",
            Self::InvalidExponent => "invalid RSA public exponent",
            Self::InvalidSignature => "invalid RSA signature",
        })
    }
}

impl core::error::Error for Error {}

/// The digest of a signature scheme.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Digest {
    /// SHA-256.
    Sha256,
    /// SHA-384.
    Sha384,
    /// SHA-512.
    Sha512,
}

impl Digest {
    fn len(self) -> usize {
        match self {
            Self::Sha256 => 32,
            Self::Sha384 => 48,
            Self::Sha512 => 64,
        }
    }

    /// The DER `DigestInfo` prefix for PKCS#1 v1.5 (RFC 8017 §9.2 note 1).
    fn digest_info_prefix(self) -> &'static [u8] {
        match self {
            Self::Sha256 => &[
                0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
                0x01, 0x05, 0x00, 0x04, 0x20,
            ],
            Self::Sha384 => &[
                0x30, 0x41, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
                0x02, 0x05, 0x00, 0x04, 0x30,
            ],
            Self::Sha512 => &[
                0x30, 0x51, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
                0x03, 0x05, 0x00, 0x04, 0x40,
            ],
        }
    }

    /// Hashes the concatenation of `parts` into `out[..len]`.
    fn hash(self, parts: &[&[u8]], out: &mut [u8; 64]) -> usize {
        fn run<H: Hash>(parts: &[&[u8]], out: &mut [u8; 64]) -> usize {
            let mut context = H::new();
            for part in parts {
                context.update(part);
            }
            let digest = context.finish_digest();
            let bytes = digest.as_bytes();
            out[..bytes.len()].copy_from_slice(bytes);
            bytes.len()
        }
        match self {
            Self::Sha256 => run::<Sha256>(parts, out),
            Self::Sha384 => run::<Sha384>(parts, out),
            Self::Sha512 => run::<Sha512>(parts, out),
        }
    }
}

/// The modulus at the width that fits it (fewer limbs, faster Montgomery arithmetic).
///
/// Public keys are short-lived and never boxed (no allocation in the crate), so
/// the size difference between widths is accepted.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum Width {
    W2048(Modulus<32>),
    W3072(Modulus<48>),
    W4096(Modulus<64>),
}

/// A validated RSA public key `(n, e)`.
#[derive(Clone, Debug)]
pub struct PublicKey {
    modulus: Width,
    /// Modulus length in bytes (k).
    len: usize,
    /// Modulus length in bits.
    bits: usize,
    exponent: u64,
}

fn strip_leading_zeros(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|&byte| byte != 0)
        .unwrap_or(bytes.len());
    &bytes[start..]
}

fn modulus<const L: usize>(n: &[u8]) -> Result<Modulus<L>, Error> {
    let value = Uint::<L>::from_be_bytes_padded(n).map_err(|_| Error::InvalidModulus)?;
    Modulus::new(value).map_err(|_| Error::InvalidModulus)
}

fn exponentiate<const L: usize>(
    modulus: &Modulus<L>,
    signature: &[u8],
    exponent: u64,
    out: &mut [u8],
) -> Result<(), Error> {
    let s = Uint::<L>::from_be_bytes_padded(signature).map_err(|_| Error::InvalidSignature)?;
    let m = modulus
        .pow_public_vartime(&s, &exponent.to_be_bytes())
        .map_err(|_| Error::InvalidSignature)?;
    let mut full = [0u8; MAX_LEN];
    let width = L * 8;
    m.write_be_bytes(&mut full[..width])
        .map_err(|_| Error::InvalidSignature)?;
    // The value is below n, so the high `width - k` bytes are zero.
    out.copy_from_slice(&full[width - out.len()..width]);
    Ok(())
}

impl PublicKey {
    /// Loads a key from big-endian `n` and `e` (DER integers: leading zeros allowed).
    pub fn from_be_bytes(n: &[u8], e: &[u8]) -> Result<Self, Error> {
        let n = strip_leading_zeros(n);
        let e = strip_leading_zeros(e);
        if n.is_empty() {
            return Err(Error::InvalidModulus);
        }
        let bits = n.len() * 8 - n[0].leading_zeros() as usize;
        if !(MIN_MODULUS_BITS..=MAX_MODULUS_BITS).contains(&bits) || n[n.len() - 1] & 1 == 0 {
            return Err(Error::InvalidModulus);
        }
        if e.is_empty() || e.len() > 8 {
            return Err(Error::InvalidExponent);
        }
        let mut buffer = [0u8; 8];
        buffer[8 - e.len()..].copy_from_slice(e);
        let exponent = u64::from_be_bytes(buffer);
        if exponent < 3 || exponent & 1 == 0 || exponent > (1 << 33) - 1 {
            return Err(Error::InvalidExponent);
        }
        let modulus = if bits <= 2048 {
            Width::W2048(modulus(n)?)
        } else if bits <= 3072 {
            Width::W3072(modulus(n)?)
        } else {
            Width::W4096(modulus(n)?)
        };
        Ok(Self {
            modulus,
            len: n.len(),
            bits,
            exponent,
        })
    }

    /// Modulus length in bits.
    #[must_use]
    pub fn bits(&self) -> usize {
        self.bits
    }

    /// RSAVP1: `s^e mod n` as k big-endian bytes into `out[..k]`.
    fn public_op<'a>(
        &self,
        signature: &[u8],
        out: &'a mut [u8; MAX_LEN],
    ) -> Result<&'a [u8], Error> {
        if signature.len() != self.len {
            return Err(Error::InvalidSignature);
        }
        let out = &mut out[..self.len];
        match &self.modulus {
            Width::W2048(modulus) => exponentiate(modulus, signature, self.exponent, out)?,
            Width::W3072(modulus) => exponentiate(modulus, signature, self.exponent, out)?,
            Width::W4096(modulus) => exponentiate(modulus, signature, self.exponent, out)?,
        }
        Ok(out)
    }

    /// RSASSA-PKCS1-v1_5-VERIFY (RFC 8017 §8.2.2).
    pub fn verify_pkcs1v15(
        &self,
        digest: Digest,
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), Error> {
        let mut buffer = [0u8; MAX_LEN];
        let em = self.public_op(signature, &mut buffer)?;
        let mut hash = [0u8; 64];
        let hash_len = digest.hash(&[message], &mut hash);
        let prefix = digest.digest_info_prefix();
        let t_len = prefix.len() + hash_len;
        // EM = 0x00 || 0x01 || PS (>= 8 bytes of 0xff) || 0x00 || T.
        if em.len() < t_len + 11 {
            return Err(Error::InvalidSignature);
        }
        let ps_end = em.len() - t_len - 1;
        let ok = em[0] == 0
            && em[1] == 1
            && em[2..ps_end].iter().all(|&byte| byte == 0xff)
            && em[ps_end] == 0
            && &em[ps_end + 1..ps_end + 1 + prefix.len()] == prefix
            && em[ps_end + 1 + prefix.len()..] == hash[..hash_len];
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidSignature)
        }
    }

    /// RSASSA-PSS-VERIFY (RFC 8017 §8.1.2) with MGF1 over the same digest and a salt as long
    /// as the digest.
    pub fn verify_pss(
        &self,
        digest: Digest,
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), Error> {
        let mut buffer = [0u8; MAX_LEN];
        let decrypted = self.public_op(signature, &mut buffer)?;
        let em_bits = self.bits - 1;
        let em_len = em_bits.div_ceil(8);
        // When modBits - 1 is a multiple of 8 the leading byte of the k-byte value is zero.
        let (leading, em) = decrypted.split_at(decrypted.len() - em_len);
        if leading.iter().any(|&byte| byte != 0) {
            return Err(Error::InvalidSignature);
        }
        let h_len = digest.len();
        let s_len = h_len;
        let mut m_hash = [0u8; 64];
        digest.hash(&[message], &mut m_hash);
        if em_len < h_len + s_len + 2 || em[em_len - 1] != 0xbc {
            return Err(Error::InvalidSignature);
        }
        let db_len = em_len - h_len - 1;
        let masked_db = &em[..db_len];
        let h = &em[db_len..db_len + h_len];
        let unused_bits = 8 * em_len - em_bits;
        let top_mask = 0xffu8 >> unused_bits;
        if masked_db[0] & !top_mask != 0 {
            return Err(Error::InvalidSignature);
        }
        // DB = maskedDB xor MGF1(H, dbLen).
        let mut db = [0u8; MAX_LEN];
        let db = &mut db[..db_len];
        db.copy_from_slice(masked_db);
        let mut counter = 0u32;
        let mut offset = 0;
        while offset < db_len {
            let mut block = [0u8; 64];
            digest.hash(&[h, &counter.to_be_bytes()], &mut block);
            for (byte, mask) in db[offset..].iter_mut().zip(&block[..h_len]) {
                *byte ^= mask;
            }
            offset += h_len;
            counter += 1;
        }
        db[0] &= top_mask;
        let ps_len = em_len - h_len - s_len - 2;
        if db[..ps_len].iter().any(|&byte| byte != 0) || db[ps_len] != 0x01 {
            return Err(Error::InvalidSignature);
        }
        let salt = &db[db_len - s_len..];
        let mut expected = [0u8; 64];
        digest.hash(&[&[0u8; 8], &m_hash[..h_len], salt], &mut expected);
        if expected[..h_len] == *h {
            Ok(())
        } else {
            Err(Error::InvalidSignature)
        }
    }
}
