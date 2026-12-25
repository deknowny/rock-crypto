//! GHASH on `PCLMULQDQ` (with `SSSE3` for the byte reversal).
//!
//! Same algorithm as the AArch64 backend (`aarch64.rs`): POLYVAL domain, eight
//! Karatsuba products summed per reduction (sixteen in the wide kernels of
//! `fused/x86_64.rs`), two Montgomery folds. A [`Key`]
//! exists only after `crate::cpu::aes_clmul()` confirmed `aes`, `pclmulqdq`
//! and `ssse3`, which is the safety argument for every `unsafe` call.
//! Constant time: `PCLMULQDQ` has data-independent latency on every
//! implementation that has it; no secret-dependent branches or addresses.
//! See `audit/aead.md`.

use core::arch::x86_64::{
    __m128i, _mm_clmulepi64_si128, _mm_loadu_si128, _mm_set_epi8, _mm_set_epi64x,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_storeu_si128, _mm_xor_si128,
};

use crate::zeroize;

/// Blocks per reduction here.
const WIDTH: usize = 8;
/// Precomputed key powers.
pub(crate) const POWERS: usize = 16;
const FOLD: i64 = 0xc200_0000_0000_0000_u64 as i64;

/// The widest registers the one-pass kernels may use with a key.
#[derive(Clone, Copy, Debug, Eq, PartialEq, PartialOrd)]
pub(crate) enum Width {
    Xmm,
    /// `VAES` and `VPCLMULQDQ` with AVX2.
    Ymm,
    /// The same with AVX-512 F and BW.
    Zmm,
}

/// Powers of the POLYVAL key, little-endian bytes, the highest first: `powers[j]` is `H^(16 - j)`,
/// so any consecutive ones can be loaded together for consecutive blocks. `folds[j]` is that power
/// XOR itself with the halves swapped, the middle operand of Karatsuba's method. The first eight
/// are zero, and not used, without `VAES`. Wiped on drop. The order of the fields is fixed, so that
/// every power is aligned for SSE operands and no wider load crosses a cache line.
#[derive(Clone)]
#[repr(C, align(64))]
pub(crate) struct Key {
    powers: [[u8; 16]; POWERS],
    folds: [[u8; 16]; POWERS],
    width: Width,
}

impl Key {
    /// Room for the powers, or `None` without `PCLMULQDQ`/`SSSE3`. To be followed by
    /// [`Self::fill`].
    pub(crate) fn empty() -> Option<Self> {
        if !crate::cpu::aes_clmul() {
            return None;
        }
        // `--cfg rock_gcm_width="xmm"` or `"ymm"` keeps the one-pass kernels narrower than the CPU
        // allows, to check and measure them on a machine with wider registers. Nothing sets it
        // otherwise.
        let width = if cfg!(rock_gcm_width = "xmm") {
            Width::Xmm
        } else if crate::cpu::vaes512() && !cfg!(rock_gcm_width = "ymm") {
            Width::Zmm
        } else if crate::cpu::vaes() {
            Width::Ymm
        } else {
            Width::Xmm
        };
        Some(Self {
            powers: [[0u8; 16]; POWERS],
            folds: [[0u8; 16]; POWERS],
            width,
        })
    }

    /// Precomputes the powers in place.
    #[inline(never)]
    pub(crate) fn fill(&mut self, h: &[u8; 16]) {
        let mut h1 = super::polyval_key(h).to_le_bytes();
        // SAFETY: a `Key` exists only after the feature check in `empty`.
        unsafe { compute_powers(&h1, self) };
        zeroize::bytes(&mut h1);
    }

    /// Having `Ymm` or `Zmm` here proves that the CPU has the features named in [`Width`].
    #[inline]
    pub(crate) fn width(&self) -> Width {
        self.width
    }

    /// Restricts the one-pass kernels to registers this CPU has and not wider than `width`.
    #[cfg(test)]
    pub(crate) fn limit(&mut self, width: Width) {
        if width < self.width {
            self.width = width;
        }
    }

    /// The powers and folds for a whole group of `N` blocks with one reduction.
    #[inline(always)]
    pub(crate) fn operands<const N: usize>(&self) -> (&[[u8; 16]; N], &[[u8; 16]; N]) {
        (
            self.powers.last_chunk().expect("at most `POWERS`"),
            self.folds.last_chunk().expect("at most `POWERS`"),
        )
    }

    /// Starts a sum of exactly `count` blocks, at most eight.
    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    pub(crate) fn sum(&self, count: usize) -> Sum<'_> {
        Sum {
            powers: self.powers[POWERS - count..].iter(),
            folds: self.folds[POWERS - count..].iter(),
            acc: Acc::new(),
        }
    }

    pub(crate) fn blocks(&self, y: &mut [u8; 16], blocks: &[[u8; 16]]) {
        // SAFETY: a `Key` exists only after the feature check in `empty`.
        unsafe { update(self, y, blocks) }
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        zeroize::bytes(self.powers.as_flattened_mut());
        zeroize::bytes(self.folds.as_flattened_mut());
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
pub(crate) fn load(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` is a valid 16-byte reference; unaligned load.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
pub(crate) fn store(bytes: &mut [u8; 16], value: __m128i) {
    // SAFETY: `bytes` is a valid, writable 16-byte reference; unaligned store.
    unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), value) }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
pub(crate) fn reverse(value: __m128i) -> __m128i {
    _mm_shuffle_epi8(
        value,
        _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    )
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn swap(value: __m128i) -> __m128i {
    _mm_shuffle_epi32::<0x4e>(value)
}

#[derive(Clone, Copy)]
pub(crate) struct Acc {
    pub(crate) lo: __m128i,
    pub(crate) mid: __m128i,
    pub(crate) hi: __m128i,
}

impl Acc {
    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    pub(crate) fn new() -> Self {
        Self {
            lo: _mm_setzero_si128(),
            mid: _mm_setzero_si128(),
            hi: _mm_setzero_si128(),
        }
    }

    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    pub(crate) fn mul_add(&mut self, x: __m128i, h: __m128i, h_fold: __m128i) {
        self.lo = _mm_xor_si128(self.lo, _mm_clmulepi64_si128::<0x00>(x, h));
        self.hi = _mm_xor_si128(self.hi, _mm_clmulepi64_si128::<0x11>(x, h));
        self.mid = _mm_xor_si128(
            self.mid,
            _mm_clmulepi64_si128::<0x00>(_mm_xor_si128(x, swap(x)), h_fold),
        );
    }

    /// The product is `hi x^128 + m x^64 + lo` with the Karatsuba middle part `m`. Each fold
    /// multiplies the lower half of its input by `FOLD` and adds the input with its halves swapped.
    /// The lower half of `lo + (m << 64)` is that of `lo`, so `m` changes only the swapped part of
    /// the first fold: `m_lo` in its lower half. Adding all of `m` there instead also puts `m_hi`
    /// in the upper half, which the second fold moves to the lower half of the result without
    /// multiplying it, where the `m_hi` of `hi + (m >> 64)` was. The tests compare this with the
    /// portable code.
    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    pub(crate) fn reduce(self) -> __m128i {
        let mid = _mm_xor_si128(self.mid, _mm_xor_si128(self.lo, self.hi));
        let fold = _mm_set_epi64x(0, FOLD);
        let u = _mm_xor_si128(swap(self.lo), _mm_clmulepi64_si128::<0x00>(self.lo, fold));
        let u = _mm_xor_si128(u, mid);
        let v = _mm_xor_si128(swap(u), _mm_clmulepi64_si128::<0x00>(u, fold));
        _mm_xor_si128(v, self.hi)
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn fold_key(h: __m128i) -> __m128i {
    _mm_xor_si128(h, swap(h))
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn dot(a: __m128i, b: __m128i) -> __m128i {
    let mut acc = Acc::new();
    acc.mul_add(a, b, fold_key(b));
    acc.reduce()
}

#[target_feature(enable = "pclmulqdq,ssse3")]
fn compute_powers(h1: &[u8; 16], key: &mut Key) {
    let h = load(h1);
    let count = if key.width == Width::Xmm {
        WIDTH
    } else {
        POWERS
    };
    let mut power = h;
    let slots = key.powers.iter_mut().zip(&mut key.folds).rev().take(count);
    for (index, (slot, fold)) in slots.enumerate() {
        if index != 0 {
            power = dot(power, h);
        }
        store(slot, power);
        store(fold, fold_key(power));
    }
}

/// Blocks times descending powers, reduced once.
pub(crate) struct Sum<'key> {
    powers: core::slice::Iter<'key, [u8; 16]>,
    folds: core::slice::Iter<'key, [u8; 16]>,
    acc: Acc,
}

impl Sum<'_> {
    /// Adds the next block, byte-reversed; the running value belongs into the first one.
    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    pub(crate) fn add(&mut self, block: __m128i) {
        if let (Some(power), Some(fold)) = (self.powers.next(), self.folds.next()) {
            self.acc.mul_add(block, load(power), load(fold));
        }
    }

    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    pub(crate) fn reduce(self) -> __m128i {
        self.acc.reduce()
    }
}

/// Absorbs whole blocks into the byte-reversed GHASH value `y`.
#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
pub(crate) fn absorb(key: &Key, mut y: __m128i, blocks: &[[u8; 16]]) -> __m128i {
    for group in blocks.chunks(WIDTH) {
        let mut sum = key.sum(group.len());
        for block in group {
            sum.add(_mm_xor_si128(reverse(load(block)), y));
            y = _mm_setzero_si128();
        }
        y = sum.reduce();
    }
    y
}

#[target_feature(enable = "pclmulqdq,ssse3")]
fn update(key: &Key, y_bytes: &mut [u8; 16], blocks: &[[u8; 16]]) {
    let y = absorb(key, reverse(load(y_bytes)), blocks);
    store(y_bytes, reverse(y));
}
