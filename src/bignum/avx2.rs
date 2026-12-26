//! Powers with small digits in the lanes of AVX2 registers, on `VPMULUDQ`.
//!
//! A digit has `W` bits and a word of 64, so the products of digits are added up without carries.
//! Gueron and Krasnov, "Software Implementation of Modular Exponentiation, Using Advanced Vector
//! Instructions Architectures", WAIFI 2012, describe such digits, and that a Montgomery multiplication needs
//! no final subtraction if `4 M < R`: for factors below `2 M` the result is below
//! `(4 M^2 + R M) / R < 2 M`. Here `R = 2^(4 N W)`.
//!
//! The multiplication takes the second factor by blocks of four digits, and so does the reduction. For
//! each block the four lowest columns are summed in general registers, which gives the four digits of the
//! multiple of `M`, see [`Constants`]. All other columns get their eight products in one pass, and the sum moves down by one
//! register, which is a store at another address.
//!
//! # Bounds
//!
//! A digit of a factor is below `2^W + 2^10`, see [`normalize`], one of the multiple below `2^W`. A column has at
//! most two products for each digit that is not zero, `D` of them (in a square one, or half as many with twice the digit), and carries below `2^40`: the sum is less than
//! `2 D (2^W + 2^10)^2 + 2^40`, which [`pow`] checks to be below `2^64`.
//!
//! There are no jumps and no addresses that depend on more than the length of the numbers and of the exponent.

use core::arch::x86_64::{
    __m256i, _mm_cvtsi64_si128, _mm256_add_epi64, _mm256_alignr_epi8, _mm256_and_si256,
    _mm256_blend_epi32, _mm256_load_si256, _mm256_or_si256, _mm256_permute2x128_si256,
    _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_srl_epi64,
    _mm256_srli_epi64, _mm256_store_si256,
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
    fn to_words<const L: usize>(self, bits: usize) -> [[u64; L]; 2] {
        let mut out = [[0; L]; 2];
        let words = out.as_flattened_mut();
        let mut carry = 0;
        for (i, &digit) in self.0.iter().flat_map(|lanes| &lanes.0).enumerate() {
            let sum = digit + carry;
            carry = sum >> bits;
            let (word, shift) = (i * bits / 64, i * bits % 64);
            let digit = u128::from(sum & ((1 << bits) - 1)) << shift;
            words[word] |= digit as u64;
            words[word + 1] |= (digit >> 64) as u64;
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

/// The columns of a multiplication from the lowest one that is not zero yet, and zeros above them.
#[repr(C)]
struct Columns<const N: usize>(Digits<N>, Lanes);

/// The multiple `M = k m` of the modulus with `k < 2^W` that is `-1 mod 2^W`. Everything here is computed modulo
/// `M`.
///
/// So the lowest digit `t` of a column is the digit of the multiple of `M` that makes the column zero, and the
/// carry after that is `(t + t (2^W - 1)) / 2^W = t`, without a multiplication.
struct Constants<const N: usize> {
    m: Digits<N>,
    shifted: Shifted<N>,
}

impl<const N: usize> Constants<N> {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new<const L: usize>(modulus: &Modulus<L>, bits: usize) -> Self {
        let mask = (1 << bits) - 1;
        let mut m = Digits::<N>::from_uint(&modulus.m, bits);
        let mut carry = 0;
        for digit in m.0.iter_mut().flat_map(|lanes| &mut lanes.0) {
            let product = *digit * (modulus.m_inv[0] & mask) + carry;
            *digit = product & mask;
            carry = product >> bits;
        }
        debug_assert_eq!(carry, 0);
        debug_assert_eq!(m.0[0].0[0], mask);
        Self {
            shifted: Shifted::new(&m),
            m,
        }
    }
}

/// The four lowest columns with the products of `a` and `b`. Returns the digits of the multiple of `M` that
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
        u[i] = column & ((1 << W) - 1);
        carry = (column >> W) + u[i];
    }
    (u, carry)
}

/// One block of a multiplication: adds the products of the digits `b` and `u` with the factors `a` and `m`
/// to the columns, and moves these down by four. The first `skipped` registers get no products of `a`.
#[inline]
#[target_feature(enable = "avx2")]
fn add_block<const N: usize>(
    columns: &mut Columns<N>,
    a: &Shifted<N>,
    b: &[u64; 4],
    m: &Shifted<N>,
    u: &[u64; 4],
    skipped: usize,
) {
    assert!(skipped < N);
    let (b, u) = (splat(b), splat(u));
    // SAFETY: reads `4 N` registers of `a` and of `m` and `N + 1` of `columns`, and writes the first `N` of
    // these. The first loop ends at `skipped`, which is below `N`, the second one at `N`. The
    // registers and flags that change are declared; the function has the feature.
    unsafe {
        core::arch::asm!(
            "xor {at:e}, {at:e}",
            "test {skipped}, {skipped}",
            "jz 3f",
            "2:",
            "vpmuludq {p}, {u0}, [{m} + 4 * {at}]",
            "vpmuludq {q}, {u1}, [{m} + 4 * {at} + 32]",
            "vpaddq {sum}, {p}, [{columns} + {at} + 32]",
            "vpmuludq {p}, {u2}, [{m} + 4 * {at} + 64]",
            "vpaddq {sum}, {sum}, {q}",
            "vpmuludq {q}, {u3}, [{m} + 4 * {at} + 96]",
            "vpaddq {sum}, {sum}, {p}",
            "vpaddq {sum}, {sum}, {q}",
            "vmovdqa [{columns} + {at}], {sum}",
            "add {at}, 32",
            "cmp {at}, {skipped}",
            "jne 2b",
            "3:",
            "vpmuludq {p}, {b0}, [{a} + 4 * {at}]",
            "vpmuludq {q}, {u0}, [{m} + 4 * {at}]",
            "vpaddq {sum}, {p}, [{columns} + {at} + 32]",
            "vpmuludq {p}, {b1}, [{a} + 4 * {at} + 32]",
            "vpaddq {sum}, {sum}, {q}",
            "vpmuludq {q}, {u1}, [{m} + 4 * {at} + 32]",
            "vpaddq {sum}, {sum}, {p}",
            "vpmuludq {p}, {b2}, [{a} + 4 * {at} + 64]",
            "vpaddq {sum}, {sum}, {q}",
            "vpmuludq {q}, {u2}, [{m} + 4 * {at} + 64]",
            "vpaddq {sum}, {sum}, {p}",
            "vpmuludq {p}, {b3}, [{a} + 4 * {at} + 96]",
            "vpaddq {sum}, {sum}, {q}",
            "vpmuludq {q}, {u3}, [{m} + 4 * {at} + 96]",
            "vpaddq {sum}, {sum}, {p}",
            "vpaddq {sum}, {sum}, {q}",
            "vmovdqa [{columns} + {at}], {sum}",
            "add {at}, 32",
            "cmp {at}, {end}",
            "jne 3b",
            at = out(reg) _,
            skipped = in(reg) 32 * skipped,
            end = in(reg) 32 * N,
            columns = in(reg) &raw mut *columns,
            a = in(reg) &raw const *a,
            m = in(reg) &raw const *m,
            b0 = in(ymm_reg) b[0], b1 = in(ymm_reg) b[1], b2 = in(ymm_reg) b[2], b3 = in(ymm_reg) b[3],
            u0 = in(ymm_reg) u[0], u1 = in(ymm_reg) u[1], u2 = in(ymm_reg) u[2], u3 = in(ymm_reg) u[3],
            sum = out(ymm_reg) _, p = out(ymm_reg) _, q = out(ymm_reg) _,
            options(nostack),
        );
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat(digits: &[u64; 4]) -> [__m256i; 4] {
    [
        _mm256_set1_epi64x(digits[0].cast_signed()),
        _mm256_set1_epi64x(digits[1].cast_signed()),
        _mm256_set1_epi64x(digits[2].cast_signed()),
        _mm256_set1_epi64x(digits[3].cast_signed()),
    ]
}

/// `a b / R mod M`, below `2 M`, for `a` and `b` below that.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn mul<const N: usize, const W: usize>(
    a: &Digits<N>,
    b: &Digits<N>,
    constants: &Constants<N>,
) -> Digits<N> {
    let shifted = Shifted::new(a);
    let mut columns = Columns(Digits::ZERO, Lanes::ZERO);
    let mut carry = 0;
    for b in &b.0 {
        let lowest = &columns.0.0[0].0;
        let u;
        (u, carry) = lowest_columns::<N, W>(lowest, carry, &a.0[0].0, &b.0, constants);
        add_block(&mut columns, &shifted, &b.0, &constants.shifted, &u, 0);
    }
    normalize::<N, W>(&columns.0, carry)
}

/// [`mul`] for two equal factors: products of different digits only once, but with twice the digit.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn square<const N: usize, const W: usize>(a: &Digits<N>, constants: &Constants<N>) -> Digits<N> {
    let mut double = *a;
    for lanes in &mut double.0 {
        lanes.store(_mm256_add_epi64(lanes.load(), lanes.load()));
    }
    let mut shifted = Shifted::new(&double);
    let mut columns = Columns(Digits::ZERO, Lanes::ZERO);
    let mut carry = 0;
    for (at, b) in a.0.iter().enumerate() {
        // The products of this block of digits with the lower ones are there already, and those with itself
        // are not doubled. So the other factor has zeros, then these digits, then the doubled ones above.
        for (out, digits) in shifted.0[at]
            .iter_mut()
            .zip(shifts(b.load(), double.above(at)))
        {
            out.store(digits);
        }
        let factor = if at == 0 {
            &b.0
        } else {
            for (out, digits) in shifted.0[at - 1]
                .iter_mut()
                .zip(shifts(_mm256_setzero_si256(), b.load()))
            {
                out.store(digits);
            }
            &[0; 4]
        };
        let lowest = &columns.0.0[0].0;
        let u;
        (u, carry) = lowest_columns::<N, W>(lowest, carry, factor, &b.0, constants);
        add_block(
            &mut columns,
            &shifted,
            &b.0,
            &constants.shifted,
            &u,
            at.saturating_sub(1),
        );
    }
    normalize::<N, W>(&columns.0, carry)
}

/// Passes carries up twice. A word is below `2^64`, so its first carry is below `2^(64 - W)`, the word below
/// `2^W + 2^(64 - W)` after that, and the second carry below `2^(64 - 2 W) + 1`, at most `2^10`.
#[inline]
#[target_feature(enable = "avx2")]
fn normalize<const N: usize, const W: usize>(columns: &Digits<N>, carry: u64) -> Digits<N> {
    let mask = _mm256_set1_epi64x((1 << W) - 1);
    let bits = _mm_cvtsi64_si128(W as i64);
    let mut out = Digits::ZERO;
    // The words 3 of a register and 0 to 2 of the next one, for the carries of both passes.
    let mut first =
        _mm256_permute4x64_epi64::<0b00_00_00_00>(_mm256_set1_epi64x(carry.cast_signed()));
    let mut second = _mm256_setzero_si256();
    for (out, columns) in out.0.iter_mut().zip(&columns.0) {
        let mut word = columns.load();
        for below in [&mut first, &mut second] {
            // The words 3, 0, 1 and 2.
            let carries = _mm256_permute4x64_epi64::<0b10_01_00_11>(_mm256_srl_epi64(word, bits));
            let carried = _mm256_blend_epi32::<0b11>(carries, *below);
            *below = carries;
            word = _mm256_add_epi64(_mm256_and_si256(word, mask), carried);
        }
        out.store(word);
    }
    out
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
    // The lower halves of the words for the entries below 16, else the upper ones.
    let lower = ct_eq_u64(index / (TABLE_LEN as u64 / 2), 0);
    let (lower, upper) = (lower & u64::from(u32::MAX), !lower & u64::from(u32::MAX));
    let lower = _mm256_set1_epi64x(lower.cast_signed());
    let upper = _mm256_set1_epi64x(upper.cast_signed());
    let mut out = Digits::ZERO;
    for i in 0..N {
        let low = _mm256_and_si256(entry[i], lower);
        let high = _mm256_and_si256(_mm256_srli_epi64::<32>(entry[i]), upper);
        out.0[i].store(_mm256_or_si256(low, high));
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
    if !(crate::cpu::avx2() && crate::cpu::bmi2()) {
        return None;
    }
    // SAFETY: the processor has AVX2.
    unsafe {
        match L {
            32 => Some(pow::<19, 28, L>(modulus, base, windows, window)),
            48 => Some(pow::<28, 28, L>(modulus, base, windows, window)),
            64 => Some(pow::<39, 27, L>(modulus, base, windows, window)),
            _ => None,
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
fn pow<const N: usize, const W: usize, const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Uint<L> {
    // Digits that are not zero, for values below 2 M, which is 2^(64 L + W + 1) at most.
    let digits = (64 * L + W + 1).div_ceil(W) as u128;
    assert!(4 * N * W >= 64 * L + W + 2 && digits < 4 * N as u128 + 2);
    assert!(2 * digits * ((1 << W) + (1 << 10)) * ((1 << W) + (1 << 10)) + (1 << 40) < 1 << 64);
    let constants = Constants::<N>::new(modulus, W);
    // R^2 mod m, with R = 2^(4 N W). The modulus has 2^(128 L); the square of that by this multiplication is
    // 2^(256 L) / R, and the product with R^4 / 2^(256 L) is it. That factor is not below 2 m for a
    // short modulus, but far below R, which is enough: the result is still below 2 m.
    let r2 = Digits::from_uint(&modulus.r2, W);
    let mut shift = Digits::ZERO;
    let bit = 4 * (4 * N * W - 64 * L);
    shift.0[bit / W / 4].0[bit / W % 4] = 1 << (bit % W);
    let r2 = mul::<N, W>(&square::<N, W>(&r2, &constants), &shift, &constants);
    let mut one = Digits::ZERO;
    one.0[0].0[0] = 1;

    let first = mul::<N, W>(&r2, &Digits::from_uint(base, W), &constants);
    let mut table = Table([[Lanes::ZERO; N]; TABLE_LEN / 2]);
    let mut power = mul::<N, W>(&r2, &one, &constants);
    for index in 0..TABLE_LEN {
        for (lanes, digits) in table.0[index % (TABLE_LEN / 2)].iter_mut().zip(&power.0) {
            for (word, digit) in lanes.0.iter_mut().zip(&digits.0) {
                *word |= digit << (32 * (index / (TABLE_LEN / 2)));
            }
        }
        power = mul::<N, W>(&power, &first, &constants);
    }

    let mut entry = lookup(&table, window(windows - 1));
    power = entry;
    for at in (0..windows - 1).rev() {
        for _ in 0..WINDOW_BITS {
            power = square::<N, W>(&power, &constants);
        }
        entry = lookup(&table, window(at));
        power = mul::<N, W>(&power, &entry, &constants);
    }
    // From Montgomery form with R to that with 2^(64 L), below 2 M, and out of that modulo m.
    power = mul::<N, W>(&power, &Digits::from_uint(&modulus.one, W), &constants);
    let result = super::blocks::reduce(power.to_words(W), modulus);
    for lanes in table.0.as_flattened_mut() {
        zeroize::u64s(&mut lanes.0);
    }
    power.zeroize();
    entry.zeroize();
    result
}

#[cfg(test)]
mod tests {
    use num_bigint::BigUint;

    use super::super::tests::TestRng;
    use super::*;

    fn value<const N: usize>(x: &Digits<N>, bits: usize) -> BigUint {
        let digits = x.0.iter().flat_map(|lanes| lanes.0).rev();
        digits.fold(BigUint::ZERO, |sum, digit| (sum << bits) + digit)
    }

    /// Factors with the largest digits that [`normalize`] can leave, where the columns are largest.
    fn width<const N: usize, const W: usize, const L: usize>() {
        let mut rng = TestRng::new(0xa2);
        let largest = (1 << W) + (1 << 10) - 1;
        let digits = (64 * L + W + 1).div_ceil(W);
        for round in 0..200 {
            let mut m = Uint::from_limbs([u64::MAX; L]);
            if round % 2 == 1 {
                m = rng.odd_modulus();
                m.limbs[L - 1] |= 1 << 63;
            }
            let modulus = Modulus::new(m).unwrap();
            let mut factors = [Digits::<N>::ZERO; 2];
            for factor in &mut factors {
                let digits = factor
                    .0
                    .as_mut_slice()
                    .iter_mut()
                    .flat_map(|lanes| &mut lanes.0)
                    .take(digits);
                for digit in digits {
                    let random = rng.next_u64();
                    *digit = if round < 2 || !random.is_multiple_of(4) {
                        largest
                    } else {
                        (random >> 2) % largest
                    };
                }
            }
            let [a, b] = factors;
            // SAFETY: the caller has checked for AVX2.
            let (constants, product, square) = unsafe {
                let constants = Constants::<N>::new(&modulus, W);
                let product = mul::<N, W>(&a, &b, &constants);
                let square = square::<N, W>(&a, &constants);
                (constants, product, square)
            };
            let multiple = value(&constants.m, W);
            for (out, b) in [(product, &b), (square, &a)] {
                assert!(
                    out.0
                        .iter()
                        .flat_map(|lanes| lanes.0)
                        .all(|digit| digit <= largest)
                );
                let left = (value(&out, W) << (4 * N * W)) % &multiple;
                assert_eq!(left, value(&a, W) * value(b, W) % &multiple);
            }
        }
    }

    #[test]
    fn largest_digits() {
        if crate::cpu::avx2() && crate::cpu::bmi2() {
            width::<19, 28, 32>();
            width::<28, 28, 48>();
            width::<39, 27, 64>();
        }
    }
}
