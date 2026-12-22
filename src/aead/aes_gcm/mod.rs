//! AES-GCM (NIST SP 800-38D) with 96-bit nonces and 128-bit tags: AES-128-GCM and
//! AES-256-GCM, the TLS 1.3 suites `TLS_AES_128_GCM_SHA256` and `TLS_AES_256_GCM_SHA384`.
//!
//! # Constant-Time Scope
//!
//! The block cipher is rock's AES (hardware AES on aarch64, bitsliced elsewhere). GHASH uses
//! the carry-less multiplication by integer multiplication with interleaved holes (the
//! "ctmul64" construction from BearSSL): no table lookups and no branches on the hash key or
//! data. Tags are compared in constant time and a failed open zeroes the buffer.

use core::fmt;

use crate::aes::modes::Ctr;
use crate::aes::{self, Aes128, Aes256, BLOCK_LEN, BlockCipher};
use crate::zeroize;

#[cfg(test)]
mod tests;

/// Nonce length in bytes.
pub const NONCE_LEN: usize = 12;
/// Tag length in bytes.
pub const TAG_LEN: usize = 16;
/// Largest plaintext: 2^32 - 2 blocks (SP 800-38D §5.2.1.1).
pub const MAX_IN_OUT_LEN: u64 = ((1u64 << 32) - 2) * BLOCK_LEN as u64;

/// A 128-bit GCM tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag(pub [u8; TAG_LEN]);

impl Tag {
    /// The tag bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; TAG_LEN] {
        &self.0
    }
}

/// Errors from sealing and opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The payload exceeds [`MAX_IN_OUT_LEN`].
    TooLong,
    /// The tag did not verify; the buffer was zeroed.
    AuthenticationFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TooLong => "AES-GCM payload too long",
            Self::AuthenticationFailed => "AES-GCM authentication failed",
        })
    }
}

impl core::error::Error for Error {}

/// Carry-less 64x64 -> 64 (low half) multiplication with 4-bit holes (BearSSL `bmul64`).
#[inline(always)]
fn bmul64(x: u64, y: u64) -> u64 {
    const M0: u64 = 0x1111_1111_1111_1111;
    const M1: u64 = 0x2222_2222_2222_2222;
    const M2: u64 = 0x4444_4444_4444_4444;
    const M3: u64 = 0x8888_8888_8888_8888;
    let (x0, x1, x2, x3) = (x & M0, x & M1, x & M2, x & M3);
    let (y0, y1, y2, y3) = (y & M0, y & M1, y & M2, y & M3);
    let z0 = x0.wrapping_mul(y0) ^ x1.wrapping_mul(y3) ^ x2.wrapping_mul(y2) ^ x3.wrapping_mul(y1);
    let z1 = x0.wrapping_mul(y1) ^ x1.wrapping_mul(y0) ^ x2.wrapping_mul(y3) ^ x3.wrapping_mul(y2);
    let z2 = x0.wrapping_mul(y2) ^ x1.wrapping_mul(y1) ^ x2.wrapping_mul(y0) ^ x3.wrapping_mul(y3);
    let z3 = x0.wrapping_mul(y3) ^ x1.wrapping_mul(y2) ^ x2.wrapping_mul(y1) ^ x3.wrapping_mul(y0);
    (z0 & M0) | (z1 & M1) | (z2 & M2) | (z3 & M3)
}

/// GHASH state over hash key H.
#[derive(Clone)]
struct Ghash {
    h0: u64,
    h1: u64,
    h0r: u64,
    h1r: u64,
    h2: u64,
    h2r: u64,
    y0: u64,
    y1: u64,
}

impl Ghash {
    fn new(h: &[u8; 16]) -> Self {
        let h1 = u64::from_be_bytes(h[..8].try_into().expect("8 bytes"));
        let h0 = u64::from_be_bytes(h[8..].try_into().expect("8 bytes"));
        let h0r = h0.reverse_bits();
        let h1r = h1.reverse_bits();
        Self {
            h0,
            h1,
            h0r,
            h1r,
            h2: h0 ^ h1,
            h2r: h0r ^ h1r,
            y0: 0,
            y1: 0,
        }
    }

    /// Absorbs one 16-byte block (BearSSL `br_ghash_ctmul64` inner loop).
    fn block(&mut self, block: &[u8; 16]) {
        let y1 = self.y1 ^ u64::from_be_bytes(block[..8].try_into().expect("8 bytes"));
        let y0 = self.y0 ^ u64::from_be_bytes(block[8..].try_into().expect("8 bytes"));
        let y0r = y0.reverse_bits();
        let y1r = y1.reverse_bits();
        let y2 = y0 ^ y1;
        let y2r = y0r ^ y1r;

        let z0 = bmul64(y0, self.h0);
        let z1 = bmul64(y1, self.h1);
        let mut z2 = bmul64(y2, self.h2);
        let mut z0h = bmul64(y0r, self.h0r);
        let mut z1h = bmul64(y1r, self.h1r);
        let mut z2h = bmul64(y2r, self.h2r);
        z2 ^= z0 ^ z1;
        z2h ^= z0h ^ z1h;
        z0h = z0h.reverse_bits() >> 1;
        z1h = z1h.reverse_bits() >> 1;
        z2h = z2h.reverse_bits() >> 1;

        let mut v0 = z0;
        let mut v1 = z0h ^ z2;
        let mut v2 = z1 ^ z2h;
        let mut v3 = z1h;

        v3 = (v3 << 1) | (v2 >> 63);
        v2 = (v2 << 1) | (v1 >> 63);
        v1 = (v1 << 1) | (v0 >> 63);
        v0 <<= 1;

        v2 ^= v0 ^ (v0 >> 1) ^ (v0 >> 2) ^ (v0 >> 7);
        v1 ^= (v0 << 63) ^ (v0 << 62) ^ (v0 << 57);
        v3 ^= v1 ^ (v1 >> 1) ^ (v1 >> 2) ^ (v1 >> 7);
        v2 ^= (v1 << 63) ^ (v1 << 62) ^ (v1 << 57);

        self.y0 = v2;
        self.y1 = v3;
    }

    /// Absorbs `data` zero-padded to whole blocks.
    fn update_padded(&mut self, data: &[u8]) {
        let (blocks, rest) = data.as_chunks::<16>();
        for block in blocks {
            self.block(block);
        }
        if !rest.is_empty() {
            let mut block = [0u8; 16];
            block[..rest.len()].copy_from_slice(rest);
            self.block(&block);
            zeroize::bytes(&mut block);
        }
    }

    fn finish(mut self, aad_len: usize, text_len: usize) -> [u8; 16] {
        let mut lengths = [0u8; 16];
        lengths[..8].copy_from_slice(&((aad_len as u64) * 8).to_be_bytes());
        lengths[8..].copy_from_slice(&((text_len as u64) * 8).to_be_bytes());
        self.block(&lengths);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.y1.to_be_bytes());
        out[8..].copy_from_slice(&self.y0.to_be_bytes());
        out
    }
}

impl Drop for Ghash {
    fn drop(&mut self) {
        zeroize::u64(&mut self.h0);
        zeroize::u64(&mut self.h1);
        zeroize::u64(&mut self.h0r);
        zeroize::u64(&mut self.h1r);
        zeroize::u64(&mut self.h2);
        zeroize::u64(&mut self.h2r);
        zeroize::u64(&mut self.y0);
        zeroize::u64(&mut self.y1);
    }
}

fn check_len(in_out: &[u8]) -> Result<(), Error> {
    if in_out.len() as u64 > MAX_IN_OUT_LEN {
        return Err(Error::TooLong);
    }
    Ok(())
}

/// J0 = nonce || 0^31 || 1.
fn counter_block(nonce: &[u8; NONCE_LEN], counter: u32) -> [u8; BLOCK_LEN] {
    let mut block = [0u8; BLOCK_LEN];
    block[..NONCE_LEN].copy_from_slice(nonce);
    block[NONCE_LEN..].copy_from_slice(&counter.to_be_bytes());
    block
}

fn seal<C: BlockCipher>(
    cipher: &C,
    h: &[u8; 16],
    encrypt_block: impl Fn(&mut [u8; 16]),
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> Result<Tag, Error> {
    check_len(in_out)?;
    Ctr::new(cipher, &counter_block(nonce, 2)).apply_keystream(in_out);
    let mut ghash = Ghash::new(h);
    ghash.update_padded(aad);
    ghash.update_padded(in_out);
    let mut tag = ghash.finish(aad.len(), in_out.len());
    let mut mask = counter_block(nonce, 1);
    encrypt_block(&mut mask);
    for (byte, mask) in tag.iter_mut().zip(&mask) {
        *byte ^= mask;
    }
    zeroize::bytes(&mut mask);
    Ok(Tag(tag))
}

fn open<C: BlockCipher>(
    cipher: &C,
    h: &[u8; 16],
    encrypt_block: impl Fn(&mut [u8; 16]),
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &Tag,
) -> Result<(), Error> {
    check_len(in_out)?;
    let mut ghash = Ghash::new(h);
    ghash.update_padded(aad);
    ghash.update_padded(in_out);
    let mut expected = ghash.finish(aad.len(), in_out.len());
    let mut mask = counter_block(nonce, 1);
    encrypt_block(&mut mask);
    for (byte, mask) in expected.iter_mut().zip(&mask) {
        *byte ^= mask;
    }
    zeroize::bytes(&mut mask);
    let ok = crate::constant_time_eq(&expected, &tag.0);
    zeroize::bytes(&mut expected);
    if !ok {
        in_out.fill(0);
        return Err(Error::AuthenticationFailed);
    }
    Ctr::new(cipher, &counter_block(nonce, 2)).apply_keystream(in_out);
    Ok(())
}

macro_rules! gcm_type {
    ($name:ident, $cipher:ident, $key_len:path, $bits:literal) => {
        #[doc = concat!("An AES-", $bits, "-GCM key: the expanded AES key and the GHASH key.")]
        ///
        /// Secret: redacting `Debug`, best-effort zeroized on drop.
        #[derive(Clone)]
        pub struct $name {
            cipher: $cipher,
            h: [u8; 16],
        }

        impl $name {
            /// Expands `key`.
            #[must_use]
            pub fn new(key: &[u8; $key_len]) -> Self {
                let cipher = $cipher::new(key);
                let mut h = [0u8; 16];
                cipher.encrypt_block(&mut h);
                Self { cipher, h }
            }

            /// Expands a key given as a slice of exactly the key length.
            pub fn from_slice(key: &[u8]) -> Result<Self, aes::InvalidKeyLength> {
                let key: &[u8; $key_len] = key.try_into().map_err(|_| aes::InvalidKeyLength)?;
                Ok(Self::new(key))
            }

            /// Encrypts `in_out` in place; returns the tag over `aad` and the ciphertext.
            pub fn seal_in_place_detached(
                &self,
                nonce: &[u8; NONCE_LEN],
                aad: &[u8],
                in_out: &mut [u8],
            ) -> Result<Tag, Error> {
                seal(
                    &self.cipher,
                    &self.h,
                    |block| self.cipher.encrypt_block(block),
                    nonce,
                    aad,
                    in_out,
                )
            }

            /// Verifies `tag`, then decrypts `in_out` in place. On failure the buffer is
            /// zeroed.
            pub fn open_in_place_detached(
                &self,
                nonce: &[u8; NONCE_LEN],
                aad: &[u8],
                in_out: &mut [u8],
                tag: &Tag,
            ) -> Result<(), Error> {
                open(
                    &self.cipher,
                    &self.h,
                    |block| self.cipher.encrypt_block(block),
                    nonce,
                    aad,
                    in_out,
                    tag,
                )
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(concat!(stringify!($name), "(<key redacted>)"))
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                zeroize::bytes(&mut self.h);
            }
        }
    };
}

gcm_type!(Aes128Gcm, Aes128, aes::AES128_KEY_LEN, "128");
gcm_type!(Aes256Gcm, Aes256, aes::AES256_KEY_LEN, "256");
