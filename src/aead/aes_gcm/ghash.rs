//! GHASH (SP 800-38D §6.4) with a carry-less-multiply backend where the CPU has one.
//!
//! - Portable: BearSSL's "ctmul64" construction (integer multiplication with
//!   interleaved holes): no tables, no branches on the key or data.
//! - AArch64 (`asm`, CPU feature `aes`, which in Rust also covers `PMULL`) and
//!   x86_64 (`asm`, `pclmulqdq` + `ssse3`): eight blocks per reduction with
//!   precomputed powers `H^1..H^8`, computed in the POLYVAL domain (RFC 8452
//!   Appendix A), where GCM's bit-reflected field becomes plain little-endian
//!   polynomials. See `audit/aead.md`.
//!
//! The backend is chosen once per key from public CPU features; all backends
//! give identical results (differential tests in `tests.rs`).

use crate::zeroize;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
pub(super) mod aarch64;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
pub(super) mod x86_64;

/// `x^128 = x^127 + x^126 + x^121 + 1` in POLYVAL's field: the constant that
/// `mulX_POLYVAL` folds back in (RFC 8452 Appendix A).
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const POLYVAL_X128: u128 = 0xc200_0000_0000_0000_0000_0000_0000_0001;

/// The POLYVAL key equivalent to GHASH key `h`: `mulX_POLYVAL(ByteReverse(h))`,
/// as a little-endian integer. Constant time: the carry is a mask.
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn polyval_key(h: &[u8; 16]) -> u128 {
    let v = u128::from_be_bytes(*h);
    let carry = 0u128.wrapping_sub(v >> 127);
    (v << 1) ^ (carry & POLYVAL_X128)
}

/// A GHASH key: the hash subkey `H = E(K, 0^128)` prepared for one backend.
///
/// Secret; best-effort zeroized on drop by each variant.
#[derive(Clone)]
// Without an allocator the larger variant cannot be boxed.
#[allow(clippy::large_enum_variant)]
pub(super) enum Key {
    Portable(Portable),
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    Pmull(aarch64::Key),
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    Clmul(x86_64::Key),
}

impl Key {
    /// A key for the fastest backend this CPU supports, without `h` yet: see [`Self::fill`].
    pub(super) fn empty() -> Self {
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
        if let Some(key) = aarch64::Key::empty() {
            return Self::Pmull(key);
        }
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
        if let Some(key) = x86_64::Key::empty() {
            return Self::Clmul(key);
        }
        Self::empty_portable()
    }

    /// [`Self::empty`] for the portable backend regardless of CPU features.
    pub(super) fn empty_portable() -> Self {
        Self::Portable(Portable::default())
    }

    /// Prepares `h` in place, so that no copies of the key are made.
    pub(super) fn fill(&mut self, h: &[u8; 16]) {
        match self {
            Self::Portable(key) => key.fill(h),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Pmull(key) => key.fill(h),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Clmul(key) => key.fill(h),
        }
    }

    /// `GHASH_H(A || 0^v || C || 0^u || [len(A)]_64 || [len(C)]_64)`.
    pub(super) fn hash(&self, aad: &[u8], text: &[u8]) -> [u8; 16] {
        let mut lengths = [0u8; 16];
        lengths[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
        lengths[8..].copy_from_slice(&((text.len() as u64) * 8).to_be_bytes());
        let mut y = [0u8; 16];
        self.update_padded(&mut y, aad);
        self.update_padded(&mut y, text);
        self.blocks(&mut y, core::slice::from_ref(&lengths));
        y
    }

    /// Absorbs `data` zero-padded to whole blocks into the GHASH value `y`.
    fn update_padded(&self, y: &mut [u8; 16], data: &[u8]) {
        let (blocks, rest) = data.as_chunks::<16>();
        if !blocks.is_empty() {
            self.blocks(y, blocks);
        }
        if !rest.is_empty() {
            let mut block = [0u8; 16];
            block[..rest.len()].copy_from_slice(rest);
            self.blocks(y, core::slice::from_ref(&block));
            zeroize::bytes(&mut block);
        }
    }

    /// `y = (...((y ^ X_1) H ^ X_2) H ...) H` over whole blocks.
    fn blocks(&self, y: &mut [u8; 16], blocks: &[[u8; 16]]) {
        match self {
            Self::Portable(key) => key.blocks(y, blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Pmull(key) => key.blocks(y, blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Clmul(key) => key.blocks(y, blocks),
        }
    }
}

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

/// Portable GHASH key (BearSSL `br_ghash_ctmul64` layout).
#[derive(Clone, Default)]
pub(super) struct Portable {
    h0: u64,
    h1: u64,
    h0r: u64,
    h1r: u64,
    h2: u64,
    h2r: u64,
}

impl Portable {
    fn fill(&mut self, h: &[u8; 16]) {
        self.h1 = u64::from_be_bytes(h[..8].try_into().expect("8 bytes"));
        self.h0 = u64::from_be_bytes(h[8..].try_into().expect("8 bytes"));
        self.h0r = self.h0.reverse_bits();
        self.h1r = self.h1.reverse_bits();
        self.h2 = self.h0 ^ self.h1;
        self.h2r = self.h0r ^ self.h1r;
    }

    fn blocks(&self, y: &mut [u8; 16], blocks: &[[u8; 16]]) {
        let mut y1 = u64::from_be_bytes(y[..8].try_into().expect("8 bytes"));
        let mut y0 = u64::from_be_bytes(y[8..].try_into().expect("8 bytes"));
        for block in blocks {
            (y0, y1) = self.block(y0, y1, block);
        }
        y[..8].copy_from_slice(&y1.to_be_bytes());
        y[8..].copy_from_slice(&y0.to_be_bytes());
        zeroize::u64(&mut y0);
        zeroize::u64(&mut y1);
    }

    /// Absorbs one 16-byte block (BearSSL `br_ghash_ctmul64` inner loop).
    #[inline]
    fn block(&self, y0: u64, y1: u64, block: &[u8; 16]) -> (u64, u64) {
        let y1 = y1 ^ u64::from_be_bytes(block[..8].try_into().expect("8 bytes"));
        let y0 = y0 ^ u64::from_be_bytes(block[8..].try_into().expect("8 bytes"));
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

        (v2, v3)
    }
}

impl Drop for Portable {
    fn drop(&mut self) {
        zeroize::u64(&mut self.h0);
        zeroize::u64(&mut self.h1);
        zeroize::u64(&mut self.h0r);
        zeroize::u64(&mut self.h1r);
        zeroize::u64(&mut self.h2);
        zeroize::u64(&mut self.h2r);
    }
}
