//! Powers with small digits in the lanes of AVX2 registers, on `VPMULUDQ`.
//!
//! A digit has `W` bits and a word of 64, so the products of digits are added up without carries.
//! Gueron and Krasnov, "Software Implementation of Modular Exponentiation, Using Advanced Vector
//! Instructions Architectures", WAIFI 2012, describe such digits, and that a Montgomery multiplication needs
//! no final subtraction if `4 m < R`: for factors below `2 m` the result is below
//! `(4 m^2 + R m) / R < 2 m`. Here `R = 2^(4 B W)`.
//!
//! The multiplication takes the second factor by `B` blocks of four digits, and so does the reduction. For
//! each block the four lowest columns are summed in general registers, which gives the four digits of the
//! multiple of `m`. All other columns get their eight products in one pass, and the sum moves down by one
//! register, which is a store at another address.
//!
//! # Bounds
//!
//! A digit of a factor is below `2^W + 2^10`, see [`normalize`], one of the multiple below `2^W`. A column has at
//! most two products for each digit that is not zero, `D` of them, and carries below `2^40`: the sum is less than
//! `2 D (2^W + 2^10)^2 + 2^40`, which [`pow`] checks to be below `2^64`.
//!
//! There are no jumps and no addresses that depend on more than the length of the numbers and of the exponent.

use core::arch::x86_64::{
    __m256i, _mm_cvtsi64_si128, _mm256_add_epi64, _mm256_alignr_epi8, _mm256_and_si256,
    _mm256_blend_epi32, _mm256_load_si256, _mm256_mul_epu32, _mm256_or_si256,
    _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_setzero_si256,
    _mm256_srl_epi64, _mm256_store_si256,
};

use super::{Modulus, TABLE_LEN, Uint, WINDOW_BITS, ct_eq_u64};
use crate::zeroize;

/// Four digits in one register.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Lanes([u64; 4]);

impl Lanes {
    const ZERO: Self = Self([0; 4]);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load(&self) -> __m256i {
        // SAFETY: 32 bytes with that alignment.
        unsafe { _mm256_load_si256((&raw const self.0).cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store(&mut self, value: __m256i) {
        // SAFETY: as above.
        unsafe { _mm256_store_si256((&raw mut self.0).cast(), value) }
    }
}

/// A number of `4 N` digits, the lowest first.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Digits<const N: usize>([Lanes; N]);

impl<const N: usize> Digits<N> {
    const ZERO: Self = Self([Lanes::ZERO; N]);

    fn from_uint<const L: usize>(x: &Uint<L>, bits: usize) -> Self {
        let mut out = Self::ZERO;
        for (i, digit) in out.0.iter_mut().flat_map(|lanes| &mut lanes.0).enumerate() {
            let (word, shift) = (i * bits / 64, i * bits % 64);
            let at = |i: usize| u128::from(x.limbs.get(i).copied().unwrap_or(0));
            *digit = ((at(word) | (at(word + 1) << 64)) >> shift) as u64 & ((1 << bits) - 1);
        }
        out
    }

    /// The four digits after those at `i`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn above(&self, i: usize) -> __m256i {
        match self.0.get(i + 1) {
            Some(lanes) => lanes.load(),
            None => _mm256_setzero_si256(),
        }
    }

    /// The number has to fit.
    fn to_uint<const L: usize>(self, bits: usize) -> Uint<L> {
        let mut out = Uint::ZERO;
        let mut carry = 0;
        for (i, &digit) in self.0.iter().flat_map(|lanes| &lanes.0).enumerate() {
            let sum = digit + carry;
            carry = sum >> bits;
            let (word, shift) = (i * bits / 64, i * bits % 64);
            let digit = u128::from(sum & ((1 << bits) - 1)) << shift;
            for (word, part) in [(word, digit as u64), (word + 1, (digit >> 64) as u64)] {
                if let Some(word) = out.limbs.get_mut(word) {
                    *word |= part;
                }
            }
        }
        out
    }

    fn zeroize(&mut self) {
        for lanes in &mut self.0 {
            zeroize::u64s(&mut lanes.0);
        }
    }
}

/// The digits 4 to 7 of the eight in `low` and `high`, then 3 to 6, 2 to 5 and 1 to 4.
#[inline]
#[target_feature(enable = "avx2")]
fn shifts(low: __m256i, high: __m256i) -> [__m256i; 4] {
    let middle = _mm256_permute2x128_si256::<0x21>(low, high);
    [
        high,
        _mm256_alignr_epi8::<8>(high, middle),
        middle,
        _mm256_alignr_epi8::<8>(middle, low),
    ]
}

/// A factor moved up by 0 to 3 digits, without the lowest four digits after that: all operands of
/// the vector multiplications are aligned then.
struct Shifted<const N: usize>([[Lanes; 4]; N]);

impl<const N: usize> Shifted<N> {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(x: &Digits<N>) -> Self {
        let mut out = Self([[Lanes::ZERO; 4]; N]);
        let mut low = x.0[0].load();
        for (i, out) in out.0.iter_mut().enumerate() {
            let high = x.above(i);
            for (out, digits) in out.iter_mut().zip(shifts(low, high)) {
                out.store(digits);
            }
            low = high;
        }
        out
    }
}

/// The modulus, and `-1 / m mod 2^W`.
struct Constants<const N: usize> {
    m: Digits<N>,
    shifted: Shifted<N>,
    inverse: u64,
}

/// The four lowest columns with the products of `a` and `b`. Returns the digits of the multiple of `m` that
/// makes them zero, and the carry.
#[inline(always)]
fn lowest_columns<const N: usize, const W: usize>(
    columns: &[u64; 4],
    mut carry: u64,
    a: &[u64; 4],
    b: &[u64; 4],
    constants: &Constants<N>,
) -> ([u64; 4], u64) {
    let m = &constants.m.0[0].0;
    let mut u = [0; 4];
    for i in 0..4 {
        let mut column = columns[i] + carry;
        for j in 0..=i {
            column += a[j] * b[i - j];
        }
        for j in 0..i {
            column += u[j] * m[i - j];
        }
        u[i] = column.wrapping_mul(constants.inverse) & ((1 << W) - 1);
        carry = (column + u[i] * m[0]) >> W;
    }
    (u, carry)
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat(digits: &[u64; 4]) -> [__m256i; 4] {
    [
        opaque(_mm256_set1_epi64x(digits[0].cast_signed())),
        opaque(_mm256_set1_epi64x(digits[1].cast_signed())),
        opaque(_mm256_set1_epi64x(digits[2].cast_signed())),
        opaque(_mm256_set1_epi64x(digits[3].cast_signed())),
    ]
}

/// The same value, of which the compiler knows nothing. It would take a multiplication by a digit apart.
#[inline]
#[target_feature(enable = "avx2")]
fn opaque(mut x: __m256i) -> __m256i {
    // SAFETY: no instructions.
    unsafe {
        core::arch::asm!("/* {0} */", inout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags));
    }
    x
}

/// `sum + x[0] y[0] + ... + x[3] y[3]`
#[inline]
#[target_feature(enable = "avx2")]
fn add_products(mut sum: __m256i, x: &[__m256i; 4], y: &[Lanes; 4]) -> __m256i {
    for i in 0..4 {
        sum = _mm256_add_epi64(sum, _mm256_mul_epu32(x[i], y[i].load()));
    }
    sum
}

/// `a b / R mod m`, below `2 m`, for `a` and `b` below that.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn mul<const N: usize, const B: usize, const W: usize>(
    a: &Digits<N>,
    b: &Digits<N>,
    constants: &Constants<N>,
) -> Digits<N> {
    let shifted = Shifted::new(a);
    let mut sum = Digits::<N>::ZERO;
    let mut carry = 0;
    for b in &b.0[..B] {
        let u;
        (u, carry) = lowest_columns::<N, W>(&sum.0[0].0, carry, &a.0[0].0, &b.0, constants);
        let (b, u) = (splat(&b.0), splat(&u));
        for i in 0..N {
            let column = add_products(sum.above(i), &b, &shifted.0[i]);
            sum.0[i].store(add_products(column, &u, &constants.shifted.0[i]));
        }
    }
    sum.0[0].0[0] += carry;
    normalize::<N, W>(&mut sum);
    sum
}

/// [`mul`] for two equal factors: products of different digits only once, but with twice the digit.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn square<const N: usize, const B: usize, const W: usize>(
    a: &Digits<N>,
    constants: &Constants<N>,
) -> Digits<N> {
    let mut double = *a;
    for lanes in &mut double.0 {
        lanes.store(_mm256_add_epi64(lanes.load(), lanes.load()));
    }
    let shifted = Shifted::new(&double);
    let mut sum = Digits::<N>::ZERO;
    let mut carry = 0;
    for (at, b) in a.0[..B].iter().enumerate() {
        // The products of this block of digits with the lower ones are there already.
        let factor = if at == 0 { &b.0 } else { &[0; 4] };
        let u;
        (u, carry) = lowest_columns::<N, W>(&sum.0[0].0, carry, factor, &b.0, constants);
        let digits = b.load();
        let (b, u) = (splat(&b.0), splat(&u));
        // The digits of the block itself are not doubled. Below them are zeros, above them doubled ones.
        let above = double.above(at);
        let mut edges = [[Lanes::ZERO; 4]; 2];
        for (edge, digits) in edges[0]
            .iter_mut()
            .zip(shifts(_mm256_setzero_si256(), digits))
        {
            edge.store(digits);
        }
        for (edge, digits) in edges[1].iter_mut().zip(shifts(digits, above)) {
            edge.store(digits);
        }
        // First the columns that have multiples of `m` only.
        let zeros = at.saturating_sub(1);
        for i in 0..zeros {
            let column = sum.0[i + 1].load();
            sum.0[i].store(add_products(column, &u, &constants.shifted.0[i]));
        }
        if at > 0 {
            let column = add_products(sum.0[at].load(), &b, &edges[0]);
            sum.0[at - 1].store(add_products(column, &u, &constants.shifted.0[at - 1]));
        }
        let column = add_products(sum.above(at), &b, &edges[1]);
        sum.0[at].store(add_products(column, &u, &constants.shifted.0[at]));
        for i in at + 1..N {
            let column = add_products(sum.above(i), &b, &shifted.0[i]);
            sum.0[i].store(add_products(column, &u, &constants.shifted.0[i]));
        }
    }
    sum.0[0].0[0] += carry;
    normalize::<N, W>(&mut sum);
    sum
}

/// Passes carries up twice. A word is below `2^64`, so its first carry is below `2^(64 - W)`, the word below
/// `2^W + 2^(64 - W)` after that, and the second carry below `2^(64 - 2 W) + 1`, at most `2^10`.
#[inline]
#[target_feature(enable = "avx2")]
fn normalize<const N: usize, const W: usize>(sum: &mut Digits<N>) {
    let mask = _mm256_set1_epi64x((1 << W) - 1);
    let bits = _mm_cvtsi64_si128(W as i64);
    for _ in 0..2 {
        let mut below = _mm256_setzero_si256();
        for lanes in &mut sum.0 {
            let word = lanes.load();
            // The words 3, 0, 1 and 2.
            let carries = _mm256_permute4x64_epi64::<0b10_01_00_11>(_mm256_srl_epi64(word, bits));
            let carried = _mm256_blend_epi32::<0b11>(carries, below);
            below = carries;
            lanes.store(_mm256_add_epi64(_mm256_and_si256(word, mask), carried));
        }
    }
}

/// The entries of the table, two digits in a word.
struct Table<const N: usize>([[Lanes; N]; TABLE_LEN / 2]);

/// Copies `table[index]` by a scan of the whole table. The entries `i` and `i + 16` share their words.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn lookup<const N: usize>(table: &Table<N>, index: u64) -> Digits<N> {
    let mut entry = [_mm256_setzero_si256(); N];
    for (position, candidate) in table.0.iter().enumerate() {
        let mask = ct_eq_u64(position as u64, index % (TABLE_LEN as u64 / 2));
        let mask = _mm256_set1_epi64x(mask.cast_signed());
        for i in 0..N {
            entry[i] = _mm256_or_si256(entry[i], _mm256_and_si256(candidate[i].load(), mask));
        }
    }
    let shift = _mm_cvtsi64_si128(32 * (index / (TABLE_LEN as u64 / 2)).cast_signed());
    let mask = _mm256_set1_epi64x(u32::MAX.into());
    let mut out = Digits::ZERO;
    for i in 0..N {
        out.0[i].store(_mm256_and_si256(_mm256_srl_epi64(entry[i], shift), mask));
    }
    out
}

/// [`Modulus::pow_ct_bits`], if the processor has the instructions and there are digits for the width.
pub(super) fn power<const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Option<Uint<L>> {
    if !crate::cpu::avx2() {
        return None;
    }
    // SAFETY: the processor has AVX2.
    unsafe {
        match L {
            32 => Some(pow::<19, 19, 28, L>(modulus, base, windows, window)),
            48 => Some(pow::<28, 28, 28, L>(modulus, base, windows, window)),
            64 => Some(pow::<38, 38, 27, L>(modulus, base, windows, window)),
            _ => None,
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn pow<const N: usize, const B: usize, const W: usize, const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Uint<L> {
    // Digits that are not zero, for values below 2 m, which is 2^(64 L + 1) at most.
    let digits = (64 * L + 1).div_ceil(W) as u128;
    assert!(4 * B * W >= 64 * L + 2 && B <= N);
    assert!(2 * digits * ((1 << W) + (1 << 10)) * ((1 << W) + (1 << 10)) + (1 << 40) < 1 << 64);
    let m = Digits::<N>::from_uint(&modulus.m, W);
    let constants = Constants {
        shifted: Shifted::new(&m),
        m,
        inverse: modulus.m_inv[0] & ((1 << W) - 1),
    };
    // R^2 mod m, with R = 2^(4 B W). The modulus has 2^(128 L); the square of that by this multiplication is
    // 2^(256 L) / R, and the product with R^4 / 2^(256 L) is it. That factor is not below 2 m for a
    // short modulus, but far below R, which is enough: the result is still below 2 m.
    let r2 = Digits::from_uint(&modulus.r2, W);
    let mut shift = Digits::ZERO;
    let bit = 4 * (4 * B * W - 64 * L);
    shift.0[bit / W / 4].0[bit / W % 4] = 1 << (bit % W);
    let r2 = mul::<N, B, W>(&square::<N, B, W>(&r2, &constants), &shift, &constants);
    let mut one = Digits::ZERO;
    one.0[0].0[0] = 1;

    let first = mul::<N, B, W>(&r2, &Digits::from_uint(base, W), &constants);
    let mut table = Table([[Lanes::ZERO; N]; TABLE_LEN / 2]);
    let mut power = mul::<N, B, W>(&r2, &one, &constants);
    for index in 0..TABLE_LEN {
        for (lanes, digits) in table.0[index % (TABLE_LEN / 2)].iter_mut().zip(&power.0) {
            for (word, digit) in lanes.0.iter_mut().zip(&digits.0) {
                *word |= digit << (32 * (index / (TABLE_LEN / 2)));
            }
        }
        power = mul::<N, B, W>(&power, &first, &constants);
    }

    let mut entry = lookup(&table, window(windows - 1));
    power = entry;
    for at in (0..windows - 1).rev() {
        for _ in 0..WINDOW_BITS {
            power = square::<N, B, W>(&power, &constants);
        }
        entry = lookup(&table, window(at));
        power = mul::<N, B, W>(&power, &entry, &constants);
    }
    // Out of Montgomery form: below (2 m + R m) / R, so at most m.
    power = mul::<N, B, W>(&power, &one, &constants);
    let result = power.to_uint(W);
    for lanes in table.0.as_flattened_mut() {
        zeroize::u64s(&mut lanes.0);
    }
    power.zeroize();
    entry.zeroize();
    modulus.final_subtract(result, 0)
}
