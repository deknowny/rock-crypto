//! Montgomery multiplication, squaring and inversion for the two moduli of P-256, which use their
//! special forms. Results equal those of the generic code in `nist::field`, which the tests check.
//!
//! A product `T` of 8 words is reduced one word at a time. The low half `r` goes through four
//! rounds `r <- (r + u m) / 2^64`, with `u` such that the lowest word becomes 0. For `r < 2^256`
//! the result is below `2^192 + m < 2^256` for both moduli, so 4 words always hold it. The high half
//! of `T` is added at the end. For factors below `m` that gives at most
//! `(m^2 + (2^256 - 1) m) / 2^256 < 2m`, and one masked subtraction finishes.
//!
//! There are also assembly kernels: `aarch64` and `x86_64`. The Rust code here is their
//! fallback, and the reference in their tests.

use super::{Base, Scalar};
use crate::nist::field::{Elem, FieldParams, adc, add_mod, mac, reduce_once, sbb, sub_mod};

// Miri does not run assembly.
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "aarch64"
))]
#[rustfmt::skip]
mod aarch64;
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[rustfmt::skip]
mod x86_64;

/// The product, by rows. No intermediate value overflows, see [`mac`].
#[inline(always)]
fn wide_mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let mut t = [0u64; 8];
    for (i, y) in b.iter().enumerate() {
        let mut carry = 0;
        for (j, x) in a.iter().enumerate() {
            (t[i + j], carry) = mac(t[i + j], *x, *y, carry);
        }
        t[i + 4] = carry;
    }
    t
}

/// The square: 6 products of different words, doubled, and 4 squares.
#[inline(always)]
fn wide_square(a: &[u64; 4]) -> [u64; 8] {
    let (t1, c) = mac(0, a[0], a[1], 0);
    let (t2, c) = mac(0, a[0], a[2], c);
    let (t3, t4) = mac(0, a[0], a[3], c);
    let (t3, c) = mac(t3, a[1], a[2], 0);
    let (t4, t5) = mac(t4, a[1], a[3], c);
    let (t5, t6) = mac(t5, a[2], a[3], 0);

    let (s0, c) = mac(0, a[0], a[0], 0);
    let (s1, c) = adc(t1 << 1, c, 0);
    let (lo, hi) = mac(0, a[1], a[1], 0);
    let (s2, c) = adc((t2 << 1) | (t1 >> 63), lo, c);
    let (s3, c) = adc((t3 << 1) | (t2 >> 63), hi, c);
    let (lo, hi) = mac(0, a[2], a[2], 0);
    let (s4, c) = adc((t4 << 1) | (t3 >> 63), lo, c);
    let (s5, c) = adc((t5 << 1) | (t4 >> 63), hi, c);
    let (lo, hi) = mac(0, a[3], a[3], 0);
    let (s6, c) = adc((t6 << 1) | (t5 >> 63), lo, c);
    // The square is below 2^512: no carry.
    let (s7, _) = adc(t6 >> 63, hi, c);
    [s0, s1, s2, s3, s4, s5, s6, s7]
}

/// Adds the high half of the product to the reduced low half and subtracts `m` if needed.
#[inline(always)]
fn finish(r: [u64; 4], t: &[u64; 8], m: &[u64; 4]) -> [u64; 4] {
    let (s0, c) = adc(r[0], t[4], 0);
    let (s1, c) = adc(r[1], t[5], c);
    let (s2, c) = adc(r[2], t[6], c);
    let (s3, c) = adc(r[3], t[7], c);
    reduce_once(&[s0, s1, s2, s3], c, m)
}

/// `T / 2^256 mod p`. Here `-1 / p mod 2^64` is 1, so `u` is the lowest word itself, and
///
/// `(r + u p) / 2^64 = (r >> 64) + u 2^32 + u (2^64 - 2^32 + 1) 2^128`,
///
/// where the last factor needs only shifts and a subtraction.
#[inline(always)]
fn reduce_base(t: &[u64; 8]) -> [u64; 4] {
    let mut r = [t[0], t[1], t[2], t[3]];
    for _ in 0..4 {
        let u = r[0];
        let (low, high) = (u << 32, u >> 32);
        let (w2, borrow) = sbb(u, low, 0);
        let (w3, _) = sbb(u, high, borrow);
        let (r0, c) = adc(r[1], low, 0);
        let (r1, c) = adc(r[2], high, c);
        let (r2, c) = adc(r[3], w2, c);
        let (r3, _) = adc(w3, 0, c);
        r = [r0, r1, r2, r3];
    }
    finish(r, t, &Base::MODULUS.m)
}

/// `T / 2^256 mod n`. The two upper words of `n` are special:
///
/// `n = n0 + n1 2^64 + 2^128 (2^128 - 2^96 + 2^64 - 1)`,
///
/// so only the two lower ones are multiplied by `u`.
#[inline(always)]
fn reduce_scalar(t: &[u64; 8]) -> [u64; 4] {
    let n = &Scalar::MODULUS.m;
    let mut r = [t[0], t[1], t[2], t[3]];
    for _ in 0..4 {
        let u = r[0].wrapping_mul(Scalar::MODULUS.n0);
        // u (2^128 - 2^96 + 2^64 - 1) in three words. It is not negative, so the last borrow is 0.
        let (w2, borrow) = sbb(0, u, 0);
        let (w3, borrow) = sbb(u, u << 32, borrow);
        let (w4, _) = sbb(u, u >> 32, borrow);
        let (_, c) = mac(r[0], u, n[0], 0);
        let (r0, c) = mac(r[1], u, n[1], c);
        let (r1, c) = adc(r[2], w2, c);
        let (r2, c) = adc(r[3], w3, c);
        let (r3, _) = adc(w4, 0, c);
        r = [r0, r1, r2, r3];
    }
    finish(r, t, n)
}

/// Whether the processor has the instructions of the multiplication for x86_64.
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
use crate::cpu::bmi2;

/// Runs a kernel where there is one, otherwise the Rust code.
macro_rules! with_kernel {
    ($name:ident($($argument:ident),*), $needs:expr, $portable:expr) => {{
        #[cfg(all(
            feature = "asm",
            not(any(feature = "portable", miri)),
            target_arch = "aarch64"
        ))]
        let result = if true { aarch64::$name($($argument),*) } else { $portable };
        #[cfg(all(
            feature = "asm",
            not(any(feature = "portable", miri)),
            target_arch = "x86_64",
            target_pointer_width = "64"
        ))]
        let result = if $needs {
            // SAFETY: the processor has the instructions of this kernel.
            unsafe { x86_64::$name($($argument),*) }
        } else {
            $portable
        };
        #[cfg(any(
            not(feature = "asm"),
            feature = "portable",
            miri,
            not(any(
                target_arch = "aarch64",
                all(target_arch = "x86_64", target_pointer_width = "64")
            ))
        ))]
        let result = $portable;
        result
    }};
}

// The kernels are inlined: their results stay in registers, which is up to a sixth faster in the
// whole operations. The Rust code is called.

#[inline(never)]
fn mul_base_portable(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    reduce_base(&wide_mul(a, b))
}

#[inline(never)]
fn square_base_portable(a: &[u64; 4]) -> [u64; 4] {
    reduce_base(&wide_square(a))
}

#[inline(never)]
fn mul_scalar_portable(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    reduce_scalar(&wide_mul(a, b))
}

#[inline(never)]
fn square_scalar_portable(a: &[u64; 4]) -> [u64; 4] {
    reduce_scalar(&wide_square(a))
}

/// `a b / 2^256 mod p` for `a, b < p`.
#[inline(always)]
pub(super) fn mul_base(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    with_kernel!(mul(a, b), bmi2(), mul_base_portable(a, b))
}

/// `a^2 / 2^256 mod p` for `a < p`.
#[inline(always)]
pub(super) fn square_base(a: &[u64; 4]) -> [u64; 4] {
    with_kernel!(square(a), bmi2(), square_base_portable(a))
}

/// `a b / 2^256 mod n` for `a, b < n`.
#[inline(always)]
pub(super) fn mul_scalar(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    with_kernel!(mul_scalar(a, b), bmi2(), mul_scalar_portable(a, b))
}

/// `a^2 / 2^256 mod n` for `a < n`.
#[inline(always)]
pub(super) fn square_scalar(a: &[u64; 4]) -> [u64; 4] {
    with_kernel!(square_scalar(a), bmi2(), square_scalar_portable(a))
}

/// `a + b mod p` for `a, b < p`.
#[inline(always)]
pub(super) fn add_base(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    with_kernel!(add(a, b), true, add_mod(a, b, &Base::MODULUS.m))
}

/// `a - b mod p` for `a, b < p`.
#[inline(always)]
pub(super) fn sub_base(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    with_kernel!(sub(a, b), true, sub_mod(a, b, &Base::MODULUS.m))
}

/// `x^(2^count) y`.
fn square_mul<F: FieldParams<4>>(x: &Elem<F, 4>, count: u32, y: &Elem<F, 4>) -> Elem<F, 4> {
    let mut out = *x;
    for _ in 0..count {
        out = out.square();
    }
    out.mul(y)
}

/// `x^(p - 2)`, the inverse of `x`, or 0 for 0. The exponent is public: 255 squarings and 12
/// multiplications, always the same ones. Written in words of 32 bits it is
/// `ffffffff 00000001 00000000 00000000 00000000 ffffffff ffffffff fffffffd`.
pub(super) fn invert_base(x: &Elem<Base, 4>) -> Elem<Base, 4> {
    // ones[i] is x to the power of a number of 2, 3, 6, 12, 15, 30, 32 binary ones.
    let mut ones = [*x; 7];
    ones[0] = square_mul(x, 1, x);
    ones[1] = square_mul(&ones[0], 1, x);
    ones[2] = square_mul(&ones[1], 3, &ones[1]);
    ones[3] = square_mul(&ones[2], 6, &ones[2]);
    ones[4] = square_mul(&ones[3], 3, &ones[1]);
    ones[5] = square_mul(&ones[4], 15, &ones[4]);
    ones[6] = square_mul(&ones[5], 2, &ones[0]);
    let mut out = square_mul(&ones[6], 32, x);
    out = square_mul(&out, 96 + 32, &ones[6]);
    out = square_mul(&out, 32, &ones[6]);
    out = square_mul(&out, 30, &ones[5]);
    out = square_mul(&out, 2, x);
    for power in &mut ones {
        power.zeroize();
    }
    out
}

/// `x^(n - 2)`, the inverse of `x`, or 0 for 0. The exponent is public, so the operations are
/// always the same: its upper half is `ffffffff 00000000 ffffffff ffffffff`, the lower one goes in
/// windows of up to 4 bits that end in a one.
pub(super) fn invert_scalar(x: &Elem<Scalar, 4>) -> Elem<Scalar, 4> {
    const LOW: u128 = 0xbce6_faad_a717_9e84_f3b9_cac2_fc63_254f;
    // odd[i] = x^(2 i + 1)
    let mut odd = [*x; 8];
    let mut square = x.square();
    for i in 1..8 {
        odd[i] = odd[i - 1].mul(&square);
    }
    let mut ones8 = square_mul(&odd[7], 4, &odd[7]);
    let mut ones16 = square_mul(&ones8, 8, &ones8);
    let mut ones32 = square_mul(&ones16, 16, &ones16);
    let mut out = square_mul(&ones32, 64, &ones32);
    out = square_mul(&out, 32, &ones32);
    let mut left = 128;
    while left > 0 {
        if (LOW >> (left - 1)) & 1 == 0 {
            out = out.square();
            left -= 1;
            continue;
        }
        let mut width = left.min(4);
        while (LOW >> (left - width)) & 1 == 0 {
            width -= 1;
        }
        left -= width;
        let window = (LOW >> left) as usize & ((1 << width) - 1);
        out = square_mul(&out, width, &odd[window / 2]);
    }
    for power in odd
        .iter_mut()
        .chain([&mut square, &mut ones8, &mut ones16, &mut ones32])
    {
        power.zeroize();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nist::field::mont_mul;
    use crate::test_util::TestRng;

    /// With the kernels in use nothing else runs the Rust code.
    #[test]
    fn portable_code_matches_generic_code() {
        let mut rng = TestRng::new(0xa417);
        let mut value = |m| {
            let limbs = core::array::from_fn(|_| match rng.below(4) {
                0 => 0,
                1 => u64::MAX,
                _ => rng.next_u64(),
            });
            reduce_once(&limbs, 0, m)
        };
        let (p, n) = (&Base::MODULUS, &Scalar::MODULUS);
        for _ in 0..20_000 {
            let (a, b) = (value(&p.m), value(&p.m));
            assert_eq!(mul_base_portable(&a, &b), mont_mul(&a, &b, p));
            assert_eq!(square_base_portable(&a), mont_mul(&a, &a, p));
            let (a, b) = (value(&n.m), value(&n.m));
            assert_eq!(mul_scalar_portable(&a, &b), mont_mul(&a, &b, n));
            assert_eq!(square_scalar_portable(&a), mont_mul(&a, &a, n));
        }
    }
}
