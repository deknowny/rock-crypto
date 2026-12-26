//! Montgomery multiplication and squaring by blocks of four words, on assembly kernels.
//!
//! Everything is made of one operation, `row`: `t <- t + r + x b` for `x` and `r` of four words
//! and `b` and `t` of `n` words, where four more words come out above `t`. The result fits:
//!
//! `(2^(64 n) - 1) + (2^256 - 1) + (2^256 - 1) (2^(64 n) - 1) = 2^(64 (n + 4)) - 1`.
//!
//! The product or square of `2 L` words is made first and reduced after that, by four words at a
//! time: the separated operand scanning of Koc, Acar and Kaliski, "Analyzing and Comparing
//! Montgomery Multiplication Algorithms", IEEE Micro 16(3), 1996, with digits of 256 bits.
//!
//! For a multiple of eight words, and on x86_64 with ADX, the blocks have eight words and not four: the same method with other
//! kernels.
//!
//! The scratch space is not wiped, see "Zeroization" in the module above. The Rust code there is
//! the fallback, and the reference in the tests.

use super::{Choice, Modulus, Uint, adc, mac};

#[cfg(target_arch = "aarch64")]
#[rustfmt::skip]
mod aarch64;
#[cfg(target_arch = "aarch64")]
#[rustfmt::skip]
mod aarch64_wide;
#[cfg(target_arch = "aarch64")]
use {aarch64 as kernels, aarch64_wide as wide_kernels};
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
mod x86_64;
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
mod adx;
#[cfg(target_arch = "x86_64")]
use {adx as wide_kernels, x86_64 as kernels};

/// Whether the functions of this module may be called for integers of `words` words.
#[inline(always)]
pub(super) fn available(words: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    let instructions = true;
    #[cfg(target_arch = "x86_64")]
    let instructions = crate::cpu::bmi2();
    words != 0 && words.is_multiple_of(4) && instructions
}

/// Whether the kernels for blocks of eight words may be called for integers of `words` words.
#[inline(always)]
fn wide(words: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    let instructions = true;
    #[cfg(target_arch = "x86_64")]
    let instructions = crate::cpu::adx();
    words != 0 && words.is_multiple_of(8) && instructions
}

/// Eight words of `words` from `at` on.
#[inline(always)]
fn eight(words: &mut [u64], at: usize) -> &mut [u64; 8] {
    words[at..].first_chunk_mut().expect("eight words")
}

/// Calls a kernel for blocks of four words, or with `wide` for blocks of eight.
macro_rules! kernel {
    (wide $name:ident($($argument:expr),*)) => { kernel!(wide_kernels, $name($($argument),*)) };
    ($name:ident($($argument:expr),*)) => { kernel!(kernels, $name($($argument),*)) };
    ($module:ident, $name:ident($($argument:expr),*)) => {{
        #[cfg(target_arch = "aarch64")]
        let result = $module::$name($($argument),*);
        // SAFETY: the callers of this module checked `available`, and `wide` before the kernels of that name.
        #[cfg(target_arch = "x86_64")]
        let result = unsafe { $module::$name($($argument),*) };
        result
    }};
}

/// The lowest four words of `x y`.
#[inline(always)]
fn low_product(x: &[u64; 4], y: &[u64; 4]) -> [u64; 4] {
    let (r0, c) = mac(0, x[0], y[0], 0);
    let (r1, c) = mac(0, x[0], y[1], c);
    let (r2, c) = mac(0, x[0], y[2], c);
    let r3 = x[0].wrapping_mul(y[3]).wrapping_add(c);
    let (r1, c) = mac(r1, x[1], y[0], 0);
    let (r2, c) = mac(r2, x[1], y[1], c);
    let r3 = r3.wrapping_add(x[1].wrapping_mul(y[2])).wrapping_add(c);
    let (r2, c) = mac(r2, x[2], y[0], 0);
    let r3 = r3.wrapping_add(x[2].wrapping_mul(y[1])).wrapping_add(c);
    let r3 = r3.wrapping_add(x[3].wrapping_mul(y[0]));
    [r0, r1, r2, r3]
}

/// Four words of `words` from `at` on.
#[inline(always)]
fn block(words: &[u64], at: usize) -> [u64; 4] {
    [words[at], words[at + 1], words[at + 2], words[at + 3]]
}

/// `T / R mod m` for `T < R m`, where `T` is `t`, the low half first.
///
/// Each round adds a multiple `u m 2^(64 i)` that clears the words `i` to `i + 3`. All of them
/// together add less than `R m`, so the sum stays below `2 R m`: above the `2 L` words there is
/// never more than one bit, `high`, and the words `L..2 L` with that bit are below `2 m`.
#[inline(always)]
pub(super) fn reduce<const L: usize>(mut t: [[u64; L]; 2], modulus: &Modulus<L>) -> Uint<L> {
    let m = &modulus.m.limbs;
    let words = t.as_flattened_mut();
    let mut high = 0;
    if wide(L) {
        let (lowest, others) = m.split_first_chunk::<8>().expect("eight words");
        for i in (0..L).step_by(8) {
            let (digit, rest) = words[i..]
                .split_first_chunk_mut::<8>()
                .expect("eight words");
            let mut above = kernel!(wide reduce_block(digit, lowest, modulus.m_inv[0]));
            if !others.is_empty() {
                kernel!(wide row(&mut rest[..L - 8], digit, others, &mut above));
            }
            for (word, carry) in rest[L - 8..L].iter_mut().zip(above) {
                (*word, high) = adc(*word, carry, high);
            }
        }
        return subtract(t[1], high, modulus);
    }
    for i in (0..L).step_by(4) {
        let u = low_product(&block(words, i), &modulus.m_inv);
        let above = kernel!(row(&mut words[i..i + L], &u, m, [0; 4]));
        // `high` has the weight of the word i + L here.
        for (word, carry) in words[i + L..i + L + 4].iter_mut().zip(above) {
            (*word, high) = adc(*word, carry, high);
        }
    }
    subtract(t[1], high, modulus)
}

/// `value + high 2^(64 L)`, which is below `2 m`, modulo `m`.
#[inline(always)]
fn subtract<const L: usize>(value: [u64; L], high: u64, modulus: &Modulus<L>) -> Uint<L> {
    let m = &modulus.m.limbs;
    let value = Uint::from_limbs(value);
    let mut reduced = Uint::ZERO;
    let borrow = kernel!(sub(&mut reduced.limbs, &value.limbs, m));
    // Subtract if the value has the bit above its words or is not below m.
    Uint::ct_select(&reduced, &value, Choice::from_bit(high | (borrow ^ 1)))
}

/// `a b / R mod m` for `a < R` and `b < m`.
#[inline(never)]
pub(super) fn mul<const L: usize>(a: &Uint<L>, b: &Uint<L>, modulus: &Modulus<L>) -> Uint<L> {
    let mut t = [[0; L]; 2];
    let words = t.as_flattened_mut();
    if wide(L) {
        for (i, x) in a.limbs.as_chunks::<8>().0.iter().enumerate() {
            let mut above = [0; 8];
            kernel!(wide row(&mut words[8 * i..8 * i + L], x, &b.limbs, &mut above));
            *eight(words, 8 * i + L) = above;
        }
        return reduce(t, modulus);
    }
    for i in (0..L).step_by(4) {
        let x = block(&a.limbs, i);
        let above = kernel!(row(&mut words[i..i + L], &x, &b.limbs, [0; 4]));
        words[i + L..i + L + 4].copy_from_slice(&above);
    }
    reduce(t, modulus)
}

/// `a^2 / R mod m` for `a < m`.
///
/// First the products `a_j a_k` with `j < k`. After the block at `i` the sum is at most
/// `(a mod 2^(64 (i + 4))) a < 2^(64 (i + 4 + L))`, so the words from `i + 4 + L` on are still 0.
#[inline(never)]
pub(super) fn square<const L: usize>(a: &Uint<L>, modulus: &Modulus<L>) -> Uint<L> {
    let mut t = [[0; L]; 2];
    let words = t.as_flattened_mut();
    if wide(L) {
        for (i, x) in a.limbs.as_chunks::<8>().0.iter().enumerate() {
            let i = 8 * i;
            let rest = &a.limbs[i + 8..];
            let mut above = kernel!(wide square_block(eight(words, 2 * i), x));
            if !rest.is_empty() {
                kernel!(wide row(&mut words[2 * i + 8..i + L], x, rest, &mut above));
            }
            *eight(words, i + L) = above;
        }
        kernel!(wide double_and_add_squares(words, &a.limbs));
        return reduce(t, modulus);
    }
    for i in (0..L).step_by(4) {
        let x = block(&a.limbs, i);
        // The products inside the block: the words 1 to 3 go to `t`, the rest to the row, which
        // starts at word 4. No `mac` overflows.
        let [_, t1, t2, t3] = block(words, 2 * i);
        let (t1, c) = mac(t1, x[0], x[1], 0);
        let (t2, c) = mac(t2, x[0], x[2], c);
        let (t3, r0) = mac(t3, x[0], x[3], c);
        let (t3, c) = mac(t3, x[1], x[2], 0);
        let (r0, r1) = mac(r0, x[1], x[3], c);
        let (r1, r2) = mac(r1, x[2], x[3], 0);
        words[2 * i + 1..2 * i + 4].copy_from_slice(&[t1, t2, t3]);
        let mut above = [r0, r1, r2, 0];
        let rest = &a.limbs[i + 4..];
        if !rest.is_empty() {
            above = kernel!(row(&mut words[2 * i + 4..i + L], &x, rest, above));
        }
        words[i + L..i + L + 4].copy_from_slice(&above);
    }
    // Twice that and the squares of the words: a^2, which fits.
    kernel!(double_and_add_squares(words, &a.limbs));
    reduce(t, modulus)
}

/// `a / R mod m` for `a < R`.
#[inline(never)]
pub(super) fn from_montgomery<const L: usize>(a: &Uint<L>, modulus: &Modulus<L>) -> Uint<L> {
    // T = a < R, which is below R m.
    reduce([a.limbs, [0; L]], modulus)
}
