//! Poly1305 on eight blocks at once with the 52-bit multiplier of AVX-512 (`IFMA`), for the AEAD.
//!
//! The blocks `m_1, m_2, ...` go to eight lanes in turn. Each lane is a polynomial in `r^8`, and
//! the last step multiplies the lanes by `r^8, r^7, ..., r` and adds them up (D. J. Bernstein and
//! P. Schwabe, "NEON crypto", 2012, section 4, with four times as many lanes). A lane holds
//!
//! ```text
//! a = a0 + a1*2^44 + a2*2^88
//! ```
//!
//! `VPMADD52LUQ` and `VPMADD52HUQ` add the low and the high 52 bits of a product of 52-bit
//! numbers. The high half of a product at `2^(44 i)` belongs to `2^(44 i + 52)`, which is `2^8`
//! times the next limb. `2^132 = 20` modulo `p = 2^130 - 5`, so what lands above the limbs comes
//! back times 20, as `s1 = 20 r1` and `s2 = 20 r2`.
//!
//! Constant time: products, additions, masks and shifts by constants. The number of steps depends
//! on the length alone.
//!
//! # Bounds
//!
//! For the powers of `r`: `r0, r1 < 2^44`, `r2 < 2^42 + 2^24`, so `s1 < 2^49` and `s2 < 2^47`.
//! [`multiply`] takes `a0, a1 < 2^45 + 2^8` and `a2 < 2^43`, all below `2^52`. In it
//!
//! - a sum of three low halves is below `3 * 2^52`, one of high halves below `2^41`;
//! - with the high halves and the carry from below, a limb is below `2^54`;
//! - what is above `2^130` is `top < 2^12 + 2^48`, and `a0 + 5 top < 2^52`;
//! - it returns `a0 < 2^44`, `a1 < 2^44 + 2^8`, `a2 < 2^42`.
//!
//! A block adds less than `2^44`, `2^44` and `2^41` to these, and the accumulator of [`Blocks`]
//! at the start less than `2^44`, `2^44` and `2^42 + 2^24` to a block, which is what
//! [`multiply`] takes. The sum of eight lanes at the end is below `2^47`, `2^48` and `2^45`.

use core::arch::x86_64::{
    __m512i, _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_madd52hi_epu64,
    _mm512_madd52lo_epu64, _mm512_or_si512, _mm512_reduce_add_epi64, _mm512_set1_epi64,
    _mm512_setr_epi64, _mm512_setzero_si512, _mm512_slli_epi64, _mm512_srli_epi64,
    _mm512_unpackhi_epi64, _mm512_unpacklo_epi64,
};

use super::Blocks;

const MASK_44: u64 = (1 << 44) - 1;
const MASK_42: u64 = (1 << 42) - 1;

/// The limbs of eight numbers.
type Limbs = [__m512i; 3];

/// A multiplier for each lane, with `s1` and `s2`.
#[derive(Clone, Copy)]
struct Multipliers {
    r: Limbs,
    s1: __m512i,
    s2: __m512i,
}

#[inline]
#[target_feature(enable = "avx512f")]
fn splat(word: u64) -> __m512i {
    _mm512_set1_epi64(word as i64)
}

impl Multipliers {
    /// `lanes[j]` are the limbs for lane `j`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn new(lanes: [[u64; 3]; 8]) -> Self {
        let limb = |i: usize, factor: u64| {
            let [a, b, c, d, e, f, g, h] = lanes.map(|limbs| (limbs[i] * factor) as i64);
            _mm512_setr_epi64(a, b, c, d, e, f, g, h)
        };
        Self {
            r: [limb(0, 1), limb(1, 1), limb(2, 1)],
            s1: limb(1, 20),
            s2: limb(2, 20),
        }
    }
}

/// `a * m` in every lane, with the carries of the module documentation.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn multiply(a: Limbs, m: &Multipliers) -> Limbs {
    // The low and the high halves of a0 x + a1 y + a2 z.
    let column = |x, y, z| {
        let zero = _mm512_setzero_si512();
        let low = _mm512_madd52lo_epu64(zero, a[0], x);
        let low = _mm512_madd52lo_epu64(low, a[1], y);
        let low = _mm512_madd52lo_epu64(low, a[2], z);
        let high = _mm512_madd52hi_epu64(zero, a[0], x);
        let high = _mm512_madd52hi_epu64(high, a[1], y);
        let high = _mm512_madd52hi_epu64(high, a[2], z);
        (low, high)
    };
    let [r0, r1, r2] = m.r;
    let (low0, high0) = column(r0, m.s2, m.s1);
    let (low1, high1) = column(r1, r0, m.s2);
    let (low2, high2) = column(r2, r1, r0);

    let low1 = _mm512_add_epi64(low1, _mm512_slli_epi64::<8>(high0));
    let low1 = _mm512_add_epi64(low1, _mm512_srli_epi64::<44>(low0));
    let low2 = _mm512_add_epi64(low2, _mm512_slli_epi64::<8>(high1));
    let low2 = _mm512_add_epi64(low2, _mm512_srli_epi64::<44>(low1));
    // Bit 52 above the limb at 2^88 is 2^10 times 2^130.
    let top = _mm512_add_epi64(
        _mm512_srli_epi64::<42>(low2),
        _mm512_slli_epi64::<10>(high2),
    );
    let mask = splat(MASK_44);
    let a0 = _mm512_add_epi64(_mm512_and_si512(low0, mask), top);
    let a0 = _mm512_add_epi64(a0, _mm512_slli_epi64::<2>(top));
    [
        _mm512_and_si512(a0, mask),
        _mm512_add_epi64(_mm512_and_si512(low1, mask), _mm512_srli_epi64::<44>(a0)),
        _mm512_and_si512(low2, splat(MASK_42)),
    ]
}

/// The limbs of eight blocks with their high bits. The lanes 0 to 7 get the blocks 0, 4, 1, 5, 2,
/// 6, 3 and 7.
#[inline]
#[target_feature(enable = "avx512f")]
fn load(blocks: &[u8; 128]) -> Limbs {
    let [first, second] = blocks.as_chunks::<64>().0 else {
        unreachable!("128 bytes")
    };
    // SAFETY: both are 64 readable bytes; the unaligned form has no other requirement.
    let (first, second) = unsafe {
        (
            _mm512_loadu_si512(first.as_ptr().cast()),
            _mm512_loadu_si512(second.as_ptr().cast()),
        )
    };
    let low = _mm512_unpacklo_epi64(first, second);
    let high = _mm512_unpackhi_epi64(first, second);
    let mask = splat(MASK_44);
    let middle = _mm512_or_si512(_mm512_srli_epi64::<44>(low), _mm512_slli_epi64::<20>(high));
    [
        _mm512_and_si512(low, mask),
        _mm512_and_si512(middle, mask),
        _mm512_or_si512(_mm512_srli_epi64::<24>(high), splat(1 << 40)),
    ]
}

#[inline]
#[target_feature(enable = "avx512f")]
fn add(a: Limbs, b: Limbs) -> Limbs {
    [
        _mm512_add_epi64(a[0], b[0]),
        _mm512_add_epi64(a[1], b[1]),
        _mm512_add_epi64(a[2], b[2]),
    ]
}

/// The state between the first and the last eight blocks of a run.
#[derive(Clone, Copy)]
pub(crate) struct EightLanes {
    a: Limbs,
    /// `r^8` in every lane.
    step: Multipliers,
    /// The powers for the last step, `r^8` for block 0 to `r` for block 7.
    last: Multipliers,
}

impl EightLanes {
    /// Goes on from `state` with eight blocks.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) fn start(state: &Blocks, blocks: &[u8; 128]) -> Self {
        let powers = state.powers();
        let [h0, h1, h2] = state.limbs().map(|limb| limb as i64);
        let before = [
            _mm512_setr_epi64(h0, 0, 0, 0, 0, 0, 0, 0),
            _mm512_setr_epi64(h1, 0, 0, 0, 0, 0, 0, 0),
            _mm512_setr_epi64(h2, 0, 0, 0, 0, 0, 0, 0),
        ];
        Self {
            a: add(load(blocks), before),
            step: Multipliers::new([powers[7]; 8]),
            // `powers[i]` is r^(i + 1); block i needs r^(8 - i). The order is that of `load`.
            last: Multipliers::new([7, 3, 6, 2, 5, 1, 4, 0].map(|index: usize| powers[index])),
        }
    }

    /// Absorbs the next eight blocks.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) fn absorb(&mut self, blocks: &[u8; 128]) {
        self.a = add(multiply(self.a, &self.step), load(blocks));
    }

    /// Puts the accumulator back into `state`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) fn finish(self, state: &mut Blocks) {
        let sums = multiply(self.a, &self.last);
        state.set_limbs(sums.map(|limb| _mm512_reduce_add_epi64(limb) as u64));
    }
}
