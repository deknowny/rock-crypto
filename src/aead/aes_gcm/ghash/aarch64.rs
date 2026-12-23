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
    uint8x16_t, uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u8, vextq_u64, vgetq_lane_u64, vld1q_u8,
    vmull_high_p64, vmull_p64, vreinterpretq_p64_u64, vreinterpretq_u8_u64, vreinterpretq_u64_p128,
    vreinterpretq_u64_u8, vrev64q_u8, vst1q_u8,
};

use crate::zeroize;

/// Blocks per reduction; also the number of precomputed key powers.
const WIDTH: usize = 8;

/// The Montgomery folding constant `x^63 + x^62 + x^57`.
const FOLD: u64 = 0xc200_0000_0000_0000;

/// Powers `H^1..H^8` of the POLYVAL key, little-endian bytes. Wiped on drop.
#[derive(Clone)]
pub(crate) struct Key {
    powers: [[u8; 16]; WIDTH],
}

impl Key {
    /// Precomputes the powers, or returns `None` without `PMULL`.
    pub(crate) fn new(h: &[u8; 16]) -> Option<Self> {
        if !crate::cpu::aes() {
            return None;
        }
        let mut h1 = super::polyval_key(h).to_le_bytes();
        let mut powers = [[0u8; 16]; WIDTH];
        // SAFETY: the `aes` feature (which includes PMULL) was confirmed above.
        unsafe { compute_powers(&h1, &mut powers) };
        zeroize::bytes(&mut h1);
        Some(Self { powers })
    }

    pub(crate) fn blocks(&self, y: &mut [u8; 16], blocks: &[[u8; 16]]) {
        // SAFETY: a `Key` exists only after the PMULL check in `new`.
        unsafe { update(&self.powers, y, blocks) }
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        zeroize::bytes(self.powers.as_flattened_mut());
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn load(bytes: &[u8; 16]) -> uint64x2_t {
    // SAFETY: `bytes` is a valid 16-byte reference; `vld1q_u8` has no
    // alignment requirement.
    vreinterpretq_u64_u8(unsafe { vld1q_u8(bytes.as_ptr()) })
}

#[inline]
#[target_feature(enable = "aes")]
fn store(bytes: &mut [u8; 16], value: uint64x2_t) {
    // SAFETY: `bytes` is a valid, writable 16-byte reference.
    unsafe { vst1q_u8(bytes.as_mut_ptr(), vreinterpretq_u8_u64(value)) }
}

/// `ByteReverse` of a 16-byte block: GHASH bytes <-> POLYVAL little-endian.
#[inline]
#[target_feature(enable = "aes")]
fn reverse(value: uint64x2_t) -> uint64x2_t {
    let bytes: uint8x16_t = vrev64q_u8(vreinterpretq_u8_u64(value));
    vreinterpretq_u64_u8(vextq_u8::<8>(bytes, bytes))
}

#[inline]
#[target_feature(enable = "aes")]
fn swap(value: uint64x2_t) -> uint64x2_t {
    vextq_u64::<1>(value, value)
}

/// `a.lo * b.lo`, carry-less, 128-bit result.
#[inline]
#[target_feature(enable = "aes")]
fn mul_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    vreinterpretq_u64_p128(vmull_p64(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b)))
}

/// `a.hi * b.hi`, carry-less, 128-bit result.
#[inline]
#[target_feature(enable = "aes")]
fn mul_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    vreinterpretq_u64_p128(vmull_high_p64(
        vreinterpretq_p64_u64(a),
        vreinterpretq_p64_u64(b),
    ))
}

/// Unreduced 256-bit sum of Karatsuba products: `lo`, `mid`, `hi` partials.
struct Acc {
    lo: uint64x2_t,
    mid: uint64x2_t,
    hi: uint64x2_t,
}

impl Acc {
    #[inline]
    #[target_feature(enable = "aes")]
    fn new() -> Self {
        let zero = vdupq_n_u64(0);
        Self {
            lo: zero,
            mid: zero,
            hi: zero,
        }
    }

    /// Adds `x * h`, where `h_fold` holds `h.lo ^ h.hi` in its low lane.
    #[inline]
    #[target_feature(enable = "aes")]
    fn mul_add(&mut self, x: uint64x2_t, h: uint64x2_t, h_fold: uint64x2_t) {
        self.lo = veorq_u64(self.lo, mul_lo(x, h));
        self.hi = veorq_u64(self.hi, mul_hi(x, h));
        self.mid = veorq_u64(self.mid, mul_lo(veorq_u64(x, swap(x)), h_fold));
    }

    /// Montgomery-reduces the 256-bit sum: returns `sum * x^-128 mod p`.
    #[inline]
    #[target_feature(enable = "aes")]
    fn reduce(self) -> uint64x2_t {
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

/// `h.lo ^ h.hi` in the low lane, the Karatsuba middle operand.
#[inline]
#[target_feature(enable = "aes")]
fn fold_key(h: uint64x2_t) -> uint64x2_t {
    veorq_u64(h, swap(h))
}

#[inline]
#[target_feature(enable = "aes")]
fn dot(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let mut acc = Acc::new();
    acc.mul_add(a, b, fold_key(b));
    acc.reduce()
}

/// `powers[i] = H^(i+1)` under `dot`, so a sum of `X_j * H^k` products
/// reduces to the same value as `k` sequential GHASH steps.
#[target_feature(enable = "aes")]
fn compute_powers(h1: &[u8; 16], powers: &mut [[u8; 16]; WIDTH]) {
    let h = load(h1);
    let mut power = h;
    store(&mut powers[0], h);
    for slot in powers.iter_mut().skip(1) {
        power = dot(power, h);
        store(slot, power);
    }
}

#[target_feature(enable = "aes")]
fn update(powers: &[[u8; 16]; WIDTH], y_bytes: &mut [u8; 16], blocks: &[[u8; 16]]) {
    let h: [uint64x2_t; WIDTH] = core::array::from_fn(|index| load(&powers[index]));
    let h_fold: [uint64x2_t; WIDTH] = core::array::from_fn(|index| fold_key(h[index]));
    let mut y = reverse(load(y_bytes));

    let (groups, rest) = blocks.as_chunks::<WIDTH>();
    for group in groups {
        // Block j of the group is multiplied by H^(8 - j); the running value
        // joins the first block, which also takes H^8.
        let mut acc = Acc::new();
        for (index, block) in group.iter().enumerate() {
            let mut x = reverse(load(block));
            if index == 0 {
                x = veorq_u64(x, y);
            }
            acc.mul_add(x, h[WIDTH - 1 - index], h_fold[WIDTH - 1 - index]);
        }
        y = acc.reduce();
    }
    if !rest.is_empty() {
        let count = rest.len();
        let mut acc = Acc::new();
        for (index, block) in rest.iter().enumerate() {
            let mut x = reverse(load(block));
            if index == 0 {
                x = veorq_u64(x, y);
            }
            acc.mul_add(x, h[count - 1 - index], h_fold[count - 1 - index]);
        }
        y = acc.reduce();
    }
    store(y_bytes, reverse(y));
}
