//! Powers with digits of 52 bits on `VPMADD52LUQ` and `VPMADD52HUQ` (AVX-512 IFMA), which add the low or the
//! high half of a product of two such digits to a word of 64 bits.
//!
//! A number has `8 N` digits, one in each lane of `N` registers. The multiplication is Montgomery's, digit
//! by digit, with `R = 2^(208 B)` for `B` blocks of four digits that hold at least two bits more than the modulus. Then
//! `4 m < R`, and for factors below `2 m` the result is below `(4 m^2 + R m) / R < 2 m` again, so there is
//! no subtraction between the steps: Gueron and Krasnov, "Software Implementation of Modular Exponentiation,
//! Using Advanced Vector Instructions Architectures", WAIFI 2012, describe digits smaller than the word and
//! this bound. Only the result of the whole power is reduced below `m`.
//!
//! In the loop a word gets at most four halves below `2^52` per digit and then moves on, so it stays below
//! `16 B 2^52 + 2^12 < 2^61`. The carries wait there until the end of the multiplication.
//!
//! There are no jumps and no addresses that depend on more than the length of the numbers and of the exponent.
//! The code is the same for the instructions and for `Emulated`, which does their work in portable Rust: for the
//! tests on every processor, and with `--cfg rock_check_only_portable_ifma` for Valgrind, which does not know them.

use super::{Modulus, TABLE_LEN, Uint, WINDOW_BITS, ct_eq_u64};
use crate::zeroize;

/// The bits of a digit.
const DIGIT: usize = 52;
const MASK: u64 = (1 << DIGIT) - 1;

/// Eight words of 64 bits. The functions are unsafe because the processor needs the instructions.
trait Lanes: Copy {
    unsafe fn load(words: &[u64; 8]) -> Self;
    unsafe fn store(self, words: &mut [u64; 8]);
    unsafe fn splat(word: u64) -> Self;
    /// `self + the low half of a b`, of the 104 bits of the product of the lowest 52 bits.
    unsafe fn add_low(self, a: Self, b: Self) -> Self;
    /// `self + the high half of a b`.
    unsafe fn add_high(self, a: Self, b: Self) -> Self;
    unsafe fn add(self, other: Self) -> Self;
    unsafe fn and(self, other: Self) -> Self;
    /// `self | a & b`.
    unsafe fn or_and(self, a: Self, b: Self) -> Self;
    /// The words shifted right by 52 bits.
    unsafe fn carries(self) -> Self;
    unsafe fn lowest_four(self) -> [u64; 4];
    /// The words 4 to 7 and the words 0 to 3 of `next`.
    unsafe fn down(self, next: Self) -> Self;
    /// The word 7 of `previous` and the words 0 to 6.
    unsafe fn up(self, previous: Self) -> Self;
    /// A bit for each word, whether it is greater than [`MASK`], and whether it is equal.
    unsafe fn compare(self) -> (u8, u8);
    /// Adds one to the words whose bit is set in `bits`.
    unsafe fn increment(self, bits: u8) -> Self;
    /// [`mul`], compiled for the instructions.
    unsafe fn mul<const N: usize, const B: usize>(
        a: &Digits<N>,
        b: &Digits<N>,
        constants: &Constants<N>,
    ) -> Digits<N>;
    /// [`lookup`], compiled for the instructions.
    unsafe fn lookup<const N: usize>(table: &[Digits<N>; TABLE_LEN], index: u64) -> Digits<N>;
}

/// A register.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
mod register {
    use core::arch::x86_64::{
        __m512i, _mm256_storeu_si256, _mm512_add_epi64, _mm512_alignr_epi64, _mm512_and_si512,
        _mm512_castsi512_si256, _mm512_cmpeq_epu64_mask, _mm512_cmpgt_epu64_mask,
        _mm512_loadu_si512, _mm512_madd52hi_epu64, _mm512_madd52lo_epu64, _mm512_mask_sub_epi64,
        _mm512_set1_epi64, _mm512_srli_epi64, _mm512_storeu_si512, _mm512_ternarylogic_epi64,
    };

    use super::{Constants, DIGIT, Digits, Lanes, MASK, TABLE_LEN, lookup, mul};

    #[derive(Clone, Copy)]
    pub(super) struct Register(__m512i);

    // SAFETY of all: the caller says that the processor has AVX-512 F and IFMA; the pointers come from
    // references to eight words.
    impl Lanes for Register {
        #[inline(always)]
        unsafe fn load(words: &[u64; 8]) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_loadu_si512(words.as_ptr().cast())) }
        }
        #[inline(always)]
        unsafe fn store(self, words: &mut [u64; 8]) {
            // SAFETY: see above.
            unsafe { _mm512_storeu_si512(words.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        unsafe fn splat(word: u64) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_set1_epi64(word.cast_signed())) }
        }
        #[inline(always)]
        unsafe fn add_low(self, a: Self, b: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_madd52lo_epu64(self.0, a.0, b.0)) }
        }
        #[inline(always)]
        unsafe fn add_high(self, a: Self, b: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_madd52hi_epu64(self.0, a.0, b.0)) }
        }
        #[inline(always)]
        unsafe fn add(self, other: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_add_epi64(self.0, other.0)) }
        }
        #[inline(always)]
        unsafe fn and(self, other: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_and_si512(self.0, other.0)) }
        }
        #[inline(always)]
        unsafe fn or_and(self, a: Self, b: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_ternarylogic_epi64::<0xf8>(self.0, a.0, b.0)) }
        }
        #[inline(always)]
        unsafe fn carries(self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_srli_epi64::<{ DIGIT as u32 }>(self.0)) }
        }
        #[inline(always)]
        unsafe fn lowest_four(self) -> [u64; 4] {
            let mut out = [0; 4];
            // SAFETY: see above; this writes four words.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm512_castsi512_si256(self.0)) };
            out
        }
        #[inline(always)]
        unsafe fn down(self, next: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_alignr_epi64::<4>(next.0, self.0)) }
        }
        #[inline(always)]
        unsafe fn up(self, previous: Self) -> Self {
            // SAFETY: see above.
            unsafe { Self(_mm512_alignr_epi64::<7>(self.0, previous.0)) }
        }
        #[inline(always)]
        unsafe fn compare(self) -> (u8, u8) {
            // SAFETY: see above.
            unsafe {
                let mask = _mm512_set1_epi64(MASK.cast_signed());
                (
                    _mm512_cmpgt_epu64_mask(self.0, mask),
                    _mm512_cmpeq_epu64_mask(self.0, mask),
                )
            }
        }
        #[inline(always)]
        unsafe fn increment(self, bits: u8) -> Self {
            // SAFETY: see above.
            unsafe {
                Self(_mm512_mask_sub_epi64(
                    self.0,
                    bits,
                    self.0,
                    _mm512_set1_epi64(-1),
                ))
            }
        }
        #[inline(always)]
        unsafe fn mul<const N: usize, const B: usize>(
            a: &Digits<N>,
            b: &Digits<N>,
            constants: &Constants<N>,
        ) -> Digits<N> {
            #[inline(never)]
            #[target_feature(enable = "avx512f,avx512ifma")]
            fn compiled<const N: usize, const B: usize>(
                a: &Digits<N>,
                b: &Digits<N>,
                constants: &Constants<N>,
            ) -> Digits<N> {
                // SAFETY: this function has the features.
                unsafe { mul::<Register, N, B>(a, b, constants) }
            }
            // SAFETY: see above.
            unsafe { compiled::<N, B>(a, b, constants) }
        }
        #[inline(always)]
        unsafe fn lookup<const N: usize>(table: &[Digits<N>; TABLE_LEN], index: u64) -> Digits<N> {
            #[inline(never)]
            #[target_feature(enable = "avx512f,avx512ifma")]
            fn compiled<const N: usize>(table: &[Digits<N>; TABLE_LEN], index: u64) -> Digits<N> {
                // SAFETY: this function has the features.
                unsafe { lookup::<Register, N>(table, index) }
            }
            // SAFETY: see above.
            unsafe { compiled::<N>(table, index) }
        }
    }
}

/// The instructions in portable Rust, without jumps.
#[cfg(any(test, rock_check_only_portable_ifma))]
#[derive(Clone, Copy)]
struct Emulated([u64; 8]);

#[cfg(any(test, rock_check_only_portable_ifma))]
impl Emulated {
    #[inline(always)]
    fn map(self, other: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        Self(core::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

#[cfg(any(test, rock_check_only_portable_ifma))]
#[inline(always)]
fn product(a: u64, b: u64) -> u128 {
    u128::from(a & MASK) * u128::from(b & MASK)
}

#[cfg(any(test, rock_check_only_portable_ifma))]
impl Lanes for Emulated {
    unsafe fn load(words: &[u64; 8]) -> Self {
        Self(*words)
    }
    unsafe fn store(self, words: &mut [u64; 8]) {
        *words = self.0;
    }
    unsafe fn splat(word: u64) -> Self {
        Self([word; 8])
    }
    unsafe fn add_low(self, a: Self, b: Self) -> Self {
        self.map(
            a.map(b, |a, b| product(a, b) as u64 & MASK),
            u64::wrapping_add,
        )
    }
    unsafe fn add_high(self, a: Self, b: Self) -> Self {
        self.map(
            a.map(b, |a, b| (product(a, b) >> DIGIT) as u64),
            u64::wrapping_add,
        )
    }
    unsafe fn add(self, other: Self) -> Self {
        self.map(other, u64::wrapping_add)
    }
    unsafe fn and(self, other: Self) -> Self {
        self.map(other, |a, b| a & b)
    }
    unsafe fn or_and(self, a: Self, b: Self) -> Self {
        self.map(a.map(b, |a, b| a & b), |a, b| a | b)
    }
    unsafe fn carries(self) -> Self {
        Self(self.0.map(|word| word >> DIGIT))
    }
    unsafe fn lowest_four(self) -> [u64; 4] {
        core::array::from_fn(|i| self.0[i])
    }
    unsafe fn down(self, next: Self) -> Self {
        Self(core::array::from_fn(|i| {
            if i < 4 { self.0[i + 4] } else { next.0[i - 4] }
        }))
    }
    unsafe fn up(self, previous: Self) -> Self {
        Self(core::array::from_fn(|i| {
            if i > 0 { self.0[i - 1] } else { previous.0[7] }
        }))
    }
    unsafe fn compare(self) -> (u8, u8) {
        let bits = |f: fn(u64) -> u64| {
            let words = self.0.iter().enumerate();
            words.fold(0, |bits, (i, &word)| bits | ((f(word) as u8 & 1) << i))
        };
        (
            bits(|word| MASK.wrapping_sub(word) >> 63),
            bits(|word| ct_eq_u64(word, MASK)),
        )
    }
    unsafe fn increment(self, bits: u8) -> Self {
        Self(core::array::from_fn(|i| {
            self.0[i].wrapping_add(u64::from(bits >> i) & 1)
        }))
    }
    unsafe fn mul<const N: usize, const B: usize>(
        a: &Digits<N>,
        b: &Digits<N>,
        constants: &Constants<N>,
    ) -> Digits<N> {
        // SAFETY: needs no instructions.
        unsafe { mul::<Self, N, B>(a, b, constants) }
    }
    unsafe fn lookup<const N: usize>(table: &[Digits<N>; TABLE_LEN], index: u64) -> Digits<N> {
        // SAFETY: needs no instructions.
        unsafe { lookup::<Self, N>(table, index) }
    }
}

/// A number of `8 N` digits, the lowest first. Each one is below `2^52`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Digits<const N: usize>([[u64; 8]; N]);

impl<const N: usize> Digits<N> {
    const ZERO: Self = Self([[0; 8]; N]);

    fn from_uint<const L: usize>(x: &Uint<L>) -> Self {
        let mut out = Self::ZERO;
        for (i, digit) in out.0.as_flattened_mut().iter_mut().enumerate() {
            let (word, shift) = (i * DIGIT / 64, i * DIGIT % 64);
            let at = |i: usize| u128::from(x.limbs.get(i).copied().unwrap_or(0));
            *digit = ((at(word) | (at(word + 1) << 64)) >> shift) as u64 & MASK;
        }
        out
    }

    /// The number has to fit.
    fn to_uint<const L: usize>(self) -> Uint<L> {
        let mut out = Uint::ZERO;
        for (i, &digit) in self.0.as_flattened().iter().enumerate() {
            let (word, shift) = (i * DIGIT / 64, i * DIGIT % 64);
            let digit = u128::from(digit) << shift;
            for (word, part) in [(word, digit as u64), (word + 1, (digit >> 64) as u64)] {
                if let Some(word) = out.limbs.get_mut(word) {
                    *word |= part;
                }
            }
        }
        out
    }

    fn zeroize(&mut self) {
        zeroize::u64s(self.0.as_flattened_mut());
    }
}

/// A factor moved up by 0 to 4 digits, without the lowest four digits after that.
#[repr(C, align(64))]
struct Shifted<const N: usize>([[[u64; 8]; N]; 5]);

impl<const N: usize> Shifted<N> {
    #[inline(always)]
    fn new(x: &Digits<N>) -> Self {
        let mut out = Self([[[0; 8]; N]; 5]);
        let x = x.0.as_flattened();
        for (shift, out) in out.0.iter_mut().enumerate() {
            let x = &x[4 - shift..];
            out.as_flattened_mut()[..x.len()].copy_from_slice(x);
        }
        out
    }
}

/// The modulus, and `-1 / m mod 2^52`.
struct Constants<const N: usize> {
    m: Digits<N>,
    shifted: Shifted<N>,
    inverse: u64,
}

/// The four lowest columns with the products of `a` and `b`, but without the high halves in the
/// fourth one. Returns the digits of the multiple of `m` that makes them zero, and the carry.
#[inline(always)]
fn lowest_columns<const N: usize>(
    columns: &[u64; 4],
    carry: u64,
    a: &[u64; 4],
    b: &[u64; 4],
    constants: &Constants<N>,
) -> ([u64; 4], u64) {
    let m: &[u64; 4] = constants.m.0[0].first_chunk().expect("four digits");
    let mut u = [0; 4];
    let mut carry = u128::from(carry);
    for i in 0..3 {
        let mut column = u128::from(columns[i]) + carry;
        for j in 0..=i {
            column += u128::from(a[j]) * u128::from(b[i - j]);
        }
        for j in 0..i {
            column += u128::from(u[j]) * u128::from(m[i - j]);
        }
        u[i] = (column as u64).wrapping_mul(constants.inverse) & MASK;
        carry = (column + u128::from(u[i]) * u128::from(m[0])) >> DIGIT;
    }
    let mut column = columns[3] + carry as u64;
    for j in 0..4 {
        column += a[j].wrapping_mul(b[3 - j]) & MASK;
    }
    for j in 0..3 {
        column += u[j].wrapping_mul(m[3 - j]) & MASK;
    }
    u[3] = column.wrapping_mul(constants.inverse) & MASK;
    (u, (column + (u[3].wrapping_mul(m[0]) & MASK)) >> DIGIT)
}

/// `a b / 2^(208 B) mod m`, below `2 m`, for `a` and `b` below that.
#[inline(always)]
unsafe fn mul<V: Lanes, const N: usize, const B: usize>(
    a: &Digits<N>,
    b: &Digits<N>,
    constants: &Constants<N>,
) -> Digits<N> {
    // SAFETY: the caller says that the processor has the instructions of `V`.
    unsafe {
        let zero = V::splat(0);
        let shifted = Shifted::new(a);
        let a: &[u64; 4] = a.0[0].first_chunk().expect("four digits");
        // The columns: four in general registers, and those above them.
        let mut lowest = [0; 4];
        let mut sum = [zero; N];
        let mut carry = 0;
        for b in &b.0.as_flattened().as_chunks::<4>().0[..B] {
            let u;
            (u, carry) = lowest_columns(&lowest, carry, a, b, constants);
            // By themselves first, so that the sums need not wait for all of them in turn.
            let mut products = [zero; N];
            let mut multiples = [zero; N];
            for j in 0..4 {
                let (b, u) = (V::splat(b[j]), V::splat(u[j]));
                for i in 0..N {
                    products[i] = products[i]
                        .add_low(V::load(&shifted.0[j][i]), b)
                        .add_high(V::load(&shifted.0[j + 1][i]), b);
                    multiples[i] = multiples[i]
                        .add_low(V::load(&constants.shifted.0[j][i]), u)
                        .add_high(V::load(&constants.shifted.0[j + 1][i]), u);
                }
            }
            for i in 0..N {
                sum[i] = sum[i].add(products[i]).add(multiples[i]);
            }
            // Down by four digits.
            lowest = sum[0].lowest_four();
            for i in 0..N {
                sum[i] = sum[i].down(if i + 1 < N { sum[i + 1] } else { zero });
            }
        }
        normalize(&lowest, carry, &sum)
    }
}

/// The digits below `2^52` of a sum: the columns are the four in `lowest`, with `carry` for the first one, and
/// then the words of `sum`, all below `2^64`. The result is right modulo `2^(416 N)`.
#[inline(always)]
unsafe fn normalize<V: Lanes, const N: usize>(
    lowest: &[u64; 4],
    carry: u64,
    sum: &[V; N],
) -> Digits<N> {
    // SAFETY: the caller says that the processor has the instructions of `V`.
    unsafe {
        let zero = V::splat(0);
        // All digits in place again, and the carries of up to 12 bits. Then a word is below 2^52 + 2^12.
        let mask = V::splat(MASK);
        let mut words = [0; 8];
        words[4..].copy_from_slice(lowest);
        words[4] += carry;
        let mut below = V::load(&words);
        let mut previous = zero;
        let (mut above, mut equal) = (0u128, 0u128);
        let mut digits = [zero; N];
        for i in 0..N {
            let word = below.down(sum[i]);
            below = sum[i];
            let carries = word.carries();
            digits[i] = word.and(mask).add(carries.up(previous));
            previous = carries;
            let (greater, same) = digits[i].compare();
            above |= u128::from(greater) << (8 * i);
            equal |= u128::from(same) << (8 * i);
        }
        // The last carries are one bit each: a digit above the mask makes one, and one equal to it
        // passes one on. An addition does that for all digits at once.
        let carries = (above << 1).wrapping_add(equal) ^ equal;
        let mut out = Digits::ZERO;
        for i in 0..N {
            let digits = digits[i].increment((carries >> (8 * i)) as u8).and(mask);
            digits.store(&mut out.0[i]);
        }
        out
    }
}

/// Copies `table[index]` by a scan of the whole table.
#[inline(always)]
unsafe fn lookup<V: Lanes, const N: usize>(
    table: &[Digits<N>; TABLE_LEN],
    index: u64,
) -> Digits<N> {
    // SAFETY: the caller says that the processor has the instructions of `V`.
    unsafe {
        let mut entry = [V::splat(0); N];
        for (position, candidate) in table.iter().enumerate() {
            let mask = V::splat(ct_eq_u64(position as u64, index));
            for i in 0..N {
                entry[i] = entry[i].or_and(V::load(&candidate.0[i]), mask);
            }
        }
        let mut out = Digits::ZERO;
        for i in 0..N {
            entry[i].store(&mut out.0[i]);
        }
        out
    }
}

/// [`Modulus::pow_ct_bits`], if the processor has the instructions and there are digits for the width.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
pub(super) fn power<const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Option<Uint<L>> {
    #[cfg(rock_check_only_portable_ifma)]
    return dispatch::<Emulated, L>(modulus, base, windows, window);
    #[cfg(not(rock_check_only_portable_ifma))]
    if !crate::cpu::ifma() {
        return None;
    }
    #[cfg(not(rock_check_only_portable_ifma))]
    dispatch::<register::Register, L>(modulus, base, windows, window)
}

/// [`power`] without the instructions.
#[cfg(test)]
pub(super) fn power_emulated<const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Option<Uint<L>> {
    dispatch::<Emulated, L>(modulus, base, windows, window)
}

/// The numbers of registers and of blocks of four digits for the widths.
#[inline(always)]
fn dispatch<V: Lanes, const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Option<Uint<L>> {
    // SAFETY: the caller checked for the instructions of `V`.
    unsafe {
        match L {
            32 => Some(pow::<V, 5, 10, L>(modulus, base, windows, window)),
            48 => Some(pow::<V, 8, 15, L>(modulus, base, windows, window)),
            64 => Some(pow::<V, 10, 20, L>(modulus, base, windows, window)),
            _ => None,
        }
    }
}

#[inline(never)]
unsafe fn pow<V: Lanes, const N: usize, const B: usize, const L: usize>(
    modulus: &Modulus<L>,
    base: &Uint<L>,
    windows: usize,
    window: impl Fn(usize) -> u64,
) -> Uint<L> {
    assert!(B <= 2 * N && 4 * B * DIGIT >= 64 * L + 2);
    // SAFETY: the caller says that the processor has the instructions of `V`.
    unsafe {
        let m = Digits::from_uint(&modulus.m);
        let constants = Constants {
            shifted: Shifted::new(&m),
            m,
            inverse: modulus.m_inv[0] & MASK,
        };
        let mul = |a: &_, b: &_| V::mul::<N, B>(a, b, &constants);
        // R^2 = 2^(416 B) mod m. The modulus has 2^(128 L); the square of that by this multiplication is
        // 2^(256 L - 208 B), and the product with 2^(4 (208 B - 64 L)) is it. That factor is not below 2 m for
        // a short modulus, but far below R, which is enough: the result is still at most m + 1.
        let r2 = Digits::from_uint(&modulus.r2);
        let mut shift = Digits::ZERO;
        let bit = 4 * (4 * B * DIGIT - 64 * L);
        shift.0.as_flattened_mut()[bit / DIGIT] = 1 << (bit % DIGIT);
        let r2 = mul(&mul(&r2, &r2), &shift);
        let mut one = Digits::ZERO;
        one.0[0][0] = 1;

        let mut table = [Digits::<N>::ZERO; TABLE_LEN];
        table[0] = mul(&r2, &one);
        table[1] = mul(&r2, &Digits::from_uint(base));
        for index in 2..TABLE_LEN {
            table[index] = if index % 2 == 0 {
                mul(&table[index / 2], &table[index / 2])
            } else {
                mul(&table[index - 1], &table[1])
            };
        }

        let mut power = table[0];
        let mut entry = Digits::ZERO;
        for at in (0..windows).rev() {
            if at + 1 != windows {
                for _ in 0..WINDOW_BITS {
                    power = mul(&power, &power);
                }
            }
            entry = V::lookup(&table, window(at));
            power = mul(&power, &entry);
        }
        // Out of Montgomery form: below (2 m + R m) / R, so at most m.
        power = mul(&power, &one);
        let result = power.to_uint();
        for value in &mut table {
            value.zeroize();
        }
        power.zeroize();
        entry.zeroize();
        modulus.final_subtract(result, 0)
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use num_bigint::BigUint;

    use super::super::tests::TestRng;
    use super::*;

    fn value(digits: &[u64]) -> BigUint {
        let digits = digits.iter().rev();
        digits.fold(BigUint::ZERO, |sum, &digit| (sum << DIGIT) + digit)
    }

    /// The last carries at the words where they go furthest.
    fn check_normalize<V: Lanes>() {
        const N: usize = 5;
        let mut rng = TestRng::new(0x52);
        for round in 0..4000 {
            let mut words = [0; 8 * N + 4];
            for word in &mut words {
                *word = match (round + rng.next_u64()) % 8 {
                    0..=3 => MASK,
                    4 => MASK - 1,
                    5 => MASK + 1,
                    6 => 0,
                    // As large as a column gets.
                    _ => rng.next_u64() >> 3,
                };
            }
            // Short runs of random words too.
            if round % 4 == 0 {
                words[4..].fill(MASK);
            }
            words[0] >>= 3;
            let (lowest, sum) = words.split_first_chunk::<4>().unwrap();
            let carry = rng.next_u64() >> 12;
            // SAFETY: the caller has checked for the instructions.
            let digits = unsafe {
                let sum = core::array::from_fn(|i| V::load(&sum.as_chunks::<8>().0[i]));
                normalize::<V, N>(lowest, carry, &sum)
            };
            let digits: Vec<u64> = digits.0.concat();
            assert!(digits.iter().all(|&digit| digit <= MASK));
            let modulus = BigUint::from(1u32) << (8 * N * DIGIT);
            assert_eq!(value(&digits), (value(&words) + carry) % modulus);
        }
    }

    #[test]
    fn carries() {
        check_normalize::<Emulated>();
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if crate::cpu::ifma() {
            check_normalize::<register::Register>();
        }
    }
}
