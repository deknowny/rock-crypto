//! GHASH on `PMULL`/`PMULL2` (FEAT_PMULL; Rust target feature `aes`).
//!
//! Works in the POLYVAL domain (RFC 8452 Appendix A): blocks are byte-reversed
//! into little-endian polynomials, where `dot(a, b) = a b x^-128 mod p` with
//! `p = x^128 + x^127 + x^126 + x^121 + 1`. Each product is a three-multiply
//! Karatsuba; eight products (blocks times `H^8..H^1`) are summed unreduced and
//! reduced once by two Montgomery folds with `0xc2 << 56`.
//!
//! A [`Key`] exists only after `crate::cpu::aes()` confirmed the instructions,
//! which is the safety argument for every `unsafe` call. Constant time: only
//! `PMULL`, XORs and fixed lane moves; no secret-dependent branches or
//! addresses. See `audit/aead.md`.

use core::arch::aarch64::{
    uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u64, vld1q_u8, vreinterpretq_u8_u64,
    vreinterpretq_u64_u8, vrev64q_u8, vst1q_u8,
};
use core::arch::asm;

use crate::zeroize;

/// Blocks per reduction; also the number of precomputed key powers.
const WIDTH: usize = 8;

/// The Montgomery folding constant `x^63 + x^62 + x^57`.
const FOLD: u64 = 0xc200_0000_0000_0000;

/// Powers of the POLYVAL key, the highest first: `powers[j]` is `H^(8 - j)` in little-endian
/// bytes with its halves swapped, because `REV64` alone gives a block in the same form.
/// `folds[j]` is that power XOR itself with the halves swapped, the middle operand of
/// Karatsuba's method. Wiped on drop.
#[derive(Clone)]
pub(crate) struct Key {
    powers: [[u8; 16]; WIDTH],
    folds: [[u8; 16]; WIDTH],
}

impl Key {
    /// Room for the powers, or `None` without `PMULL`. To be followed by [`Self::fill`].
    pub(crate) fn empty() -> Option<Self> {
        if !crate::cpu::aes() {
            return None;
        }
        Some(Self {
            powers: [[0u8; 16]; WIDTH],
            folds: [[0u8; 16]; WIDTH],
        })
    }

    /// Precomputes the powers in place.
    #[inline(never)]
    pub(crate) fn fill(&mut self, h: &[u8; 16]) {
        let mut h1 = super::polyval_key(h).to_le_bytes();
        // SAFETY: a `Key` exists only after the PMULL check in `empty`.
        unsafe { compute_powers(&h1, self) };
        zeroize::bytes(&mut h1);
    }

    /// The powers and folds for a whole group with one reduction.
    #[inline(always)]
    pub(crate) fn operands(&self) -> (&[[u8; 16]; WIDTH], &[[u8; 16]; WIDTH]) {
        (&self.powers, &self.folds)
    }

    /// Starts a sum of exactly `count` blocks, at most eight.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn sum(&self, count: usize) -> Sum<'_> {
        Sum {
            powers: self.powers[WIDTH - count..].iter(),
            folds: self.folds[WIDTH - count..].iter(),
            acc: Acc::new(),
        }
    }

    pub(crate) fn blocks(&self, y: &mut [u8; 16], blocks: &[[u8; 16]]) {
        // SAFETY: a `Key` exists only after the PMULL check in `empty`.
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
#[target_feature(enable = "aes")]
pub(crate) fn load(bytes: &[u8; 16]) -> uint64x2_t {
    // SAFETY: `bytes` is a valid 16-byte reference; `vld1q_u8` has no
    // alignment requirement.
    vreinterpretq_u64_u8(unsafe { vld1q_u8(bytes.as_ptr()) })
}

#[inline]
#[target_feature(enable = "aes")]
pub(crate) fn store(bytes: &mut [u8; 16], value: uint64x2_t) {
    // SAFETY: `bytes` is a valid, writable 16-byte reference.
    unsafe { vst1q_u8(bytes.as_mut_ptr(), vreinterpretq_u8_u64(value)) }
}

/// GHASH bytes <-> POLYVAL little-endian with the halves swapped.
#[inline]
#[target_feature(enable = "aes")]
pub(crate) fn reverse_halves(value: uint64x2_t) -> uint64x2_t {
    vreinterpretq_u64_u8(vrev64q_u8(vreinterpretq_u8_u64(value)))
}

#[inline]
#[target_feature(enable = "aes")]
pub(crate) fn swap(value: uint64x2_t) -> uint64x2_t {
    vextq_u64::<1>(value, value)
}

/// `a.lo * b.lo`, carry-less, 128-bit result.
///
/// Not the intrinsic: with that LLVM takes the operands apart into halves and moves key powers
/// through general registers.
#[inline]
#[target_feature(enable = "aes")]
fn mul_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out: uint64x2_t;
    // SAFETY: a register-only instruction of the `aes` feature; the output is declared.
    unsafe {
        asm!(
            "pmull {out:v}.1q, {a:v}.1d, {b:v}.1d",
            out = lateout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// `a.hi * b.hi`, carry-less, 128-bit result; see [`mul_lo`].
#[inline]
#[target_feature(enable = "aes")]
fn mul_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out: uint64x2_t;
    // SAFETY: a register-only instruction of the `aes` feature; the output is declared.
    unsafe {
        asm!(
            "pmull2 {out:v}.1q, {a:v}.2d, {b:v}.2d",
            out = lateout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// Unreduced 256-bit sum of Karatsuba products: `lo`, `mid`, `hi` partials.
#[derive(Clone, Copy)]
pub(crate) struct Acc {
    lo: uint64x2_t,
    mid: uint64x2_t,
    hi: uint64x2_t,
}

impl Acc {
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn new() -> Self {
        let zero = vdupq_n_u64(0);
        Self {
            lo: zero,
            mid: zero,
            hi: zero,
        }
    }

    /// Adds `x * h`. The operands have their halves swapped; `h_fold` is `h.lo ^ h.hi`.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn mul_add(&mut self, x: uint64x2_t, h: uint64x2_t, h_fold: uint64x2_t) {
        self.lo = veorq_u64(self.lo, mul_hi(x, h));
        self.hi = veorq_u64(self.hi, mul_lo(x, h));
        self.mid = veorq_u64(self.mid, mul_lo(veorq_u64(x, swap(x)), h_fold));
    }

    /// Montgomery-reduces the 256-bit sum: returns `sum * x^-128 mod p`, its halves in place.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn reduce(self) -> uint64x2_t {
        let zero = vdupq_n_u64(0);
        // Karatsuba: the middle term is (a0^a1)(b0^b1) - lo - hi.
        let mid = veorq_u64(self.mid, veorq_u64(self.lo, self.hi));
        // 256-bit product T3:T2:T1:T0 = hi:lo with mid added at bit 64.
        let low = veorq_u64(self.lo, vextq_u64::<1>(zero, mid));
        let high = veorq_u64(self.hi, vextq_u64::<1>(mid, zero));
        // Two folds of 64 bits each: T + T0 p cancels T0 (p = 1 mod x^64) and
        // T0 (p - 1 - x^128) = x^64 T0 FOLD, then the value moves down 64 bits.
        let fold = vdupq_n_u64(FOLD);
        let u = veorq_u64(swap(low), mul_lo(low, fold));
        let v = veorq_u64(swap(u), mul_lo(u, fold));
        veorq_u64(v, high)
    }
}

/// `h.lo ^ h.hi`, the Karatsuba middle operand.
#[inline]
#[target_feature(enable = "aes")]
fn fold_key(h: uint64x2_t) -> uint64x2_t {
    veorq_u64(h, swap(h))
}

/// The powers are taken under `a b x^-128 mod p`, so a sum of `X_j * H^k` products reduces to
/// the same value as `k` sequential GHASH steps.
#[target_feature(enable = "aes")]
fn compute_powers(h1: &[u8; 16], key: &mut Key) {
    let h = swap(load(h1));
    let h_fold = fold_key(h);
    let mut power = h;
    let slots = key.powers.iter_mut().zip(&mut key.folds).rev();
    for (index, (slot, fold)) in slots.enumerate() {
        if index != 0 {
            let mut acc = Acc::new();
            acc.mul_add(power, h, h_fold);
            power = swap(acc.reduce());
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
    /// Adds the next block from [`reverse_halves`]; the running value belongs into the first.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn add(&mut self, block: uint64x2_t) {
        if let (Some(power), Some(fold)) = (self.powers.next(), self.folds.next()) {
            self.acc.mul_add(block, load(power), load(fold));
        }
    }

    /// The new running value, its halves swapped like those of the blocks.
    #[inline]
    #[target_feature(enable = "aes")]
    pub(crate) fn reduce(self) -> uint64x2_t {
        swap(self.acc.reduce())
    }
}

/// Absorbs whole blocks into `y`, which has its halves swapped.
#[inline]
#[target_feature(enable = "aes")]
pub(crate) fn absorb(key: &Key, mut y: uint64x2_t, blocks: &[[u8; 16]]) -> uint64x2_t {
    for group in blocks.chunks(WIDTH) {
        // Block `j` of `n` is multiplied by `H^(n - j)`.
        let mut sum = key.sum(group.len());
        for block in group {
            sum.add(veorq_u64(reverse_halves(load(block)), y));
            y = vdupq_n_u64(0);
        }
        y = sum.reduce();
    }
    y
}

#[target_feature(enable = "aes")]
fn update(key: &Key, y_bytes: &mut [u8; 16], blocks: &[[u8; 16]]) {
    let y = absorb(key, reverse_halves(load(y_bytes)), blocks);
    store(y_bytes, reverse_halves(y));
}
