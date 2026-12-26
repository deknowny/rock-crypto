//! Montgomery multiplication and squaring modulo `p = 2^384 - 2^128 - 2^96 + 2^32 - 1`, which use
//! this form. Results equal those of the generic code in `nist::field`, which the tests check.
//!
//! A product `T` of 12 words is reduced one word at a time: its low half `r` goes through six rounds
//! `r <- (r + u p) / 2^64`, with `u` such that the lowest word becomes 0. For `r < 2^384` the result is
//! below `2^320 + p < 2^384`, so 6 words always hold it. The high half of `T` is added at the end.
//! For factors below `p` that gives at most `(p^2 + (2^384 - 1) p) / 2^384 < 2p`, and one masked
//! subtraction finishes.

use super::Base;
use crate::nist::field::{FieldParams, adc, mac, reduce_once, sbb};

/// The product, by rows. No intermediate value overflows, see [`mac`].
#[inline(always)]
#[allow(dead_code)]
fn wide_mul(a: &[u64; 6], b: &[u64; 6]) -> [u64; 12] {
    let mut t = [0u64; 12];
    for (i, y) in b.iter().enumerate() {
        let mut carry = 0;
        for (j, x) in a.iter().enumerate() {
            (t[i + j], carry) = mac(t[i + j], *x, *y, carry);
        }
        t[i + 6] = carry;
    }
    t
}

/// The square: 15 products of different words, doubled, and 6 squares.
#[inline(always)]
fn wide_square(a: &[u64; 6]) -> [u64; 12] {
    let mut t = [0u64; 12];
    for i in 0..5 {
        let mut carry = 0;
        for j in i + 1..6 {
            (t[i + j], carry) = mac(t[i + j], a[i], a[j], carry);
        }
        t[i + 6] = carry;
    }
    let (mut carry, mut above) = (0, 0);
    for (i, x) in a.iter().enumerate() {
        let (low, high) = mac(0, *x, *x, 0);
        let (t0, t1) = (t[2 * i], t[2 * i + 1]);
        // The square is below 2^768: the last carry is 0.
        (t[2 * i], carry) = adc((t0 << 1) | above, low, carry);
        (t[2 * i + 1], carry) = adc((t1 << 1) | (t0 >> 63), high, carry);
        above = t1 >> 63;
    }
    t
}

/// `T / 2^384 mod p` for `T < 2^384 p`.
///
/// `-1 / p = 2^32 + 1 mod 2^64`, so `u = r0 + 2^32 r0 mod 2^64`; let `c` be the carry of this sum. Then
/// `u (2^32 - 1) + r0 = 2^64 ((u >> 32) + c)`, and a round is
/// `r <- (r >> 64) + 2^320 u - (2^64 u + 2^32 u - (u >> 32) - c)`.
#[inline(always)]
fn reduce(t: &[u64; 12]) -> [u64; 6] {
    let [mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, ..] = *t;
    for _ in 0..6 {
        let (u, c) = adc(r0, r0 << 32, 0);
        // What to subtract, below 2^129. It is not negative.
        let (k0, borrow) = sbb(u << 32, u >> 32, c);
        let (k1, k2) = adc(u, u >> 32, 0);
        let (k1, borrow) = sbb(k1, borrow, 0);
        let k2 = k2 - borrow;
        let (n0, b) = sbb(r1, k0, 0);
        let (n1, b) = sbb(r2, k1, b);
        let (n2, b) = sbb(r3, k2, b);
        let (n3, b) = sbb(r4, 0, b);
        let (n4, b) = sbb(r5, 0, b);
        // The result is not negative, so this does not wrap.
        (r0, r1, r2, r3, r4, r5) = (n0, n1, n2, n3, n4, u - b);
    }
    let (s0, c) = adc(r0, t[6], 0);
    let (s1, c) = adc(r1, t[7], c);
    let (s2, c) = adc(r2, t[8], c);
    let (s3, c) = adc(r3, t[9], c);
    let (s4, c) = adc(r4, t[10], c);
    let (s5, c) = adc(r5, t[11], c);
    reduce_once(&[s0, s1, s2, s3, s4, s5], c, &Base::MODULUS.m)
}

// Not inlined: a doubling and an addition of points have 22 of these.

/// `a b / 2^384 mod p` for `a, b < p`.
#[inline(never)]
pub(super) fn mul(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    let ([mut r0, mut r1, mut r2, mut r3, mut r4, mut r5], mut r6) = ([0u64; 6], 0u64);
    for y in b {
        let (t0, c) = mac(r0, a[0], *y, 0);
        let (t1, c) = mac(r1, a[1], *y, c);
        let (t2, c) = mac(r2, a[2], *y, c);
        let (t3, c) = mac(r3, a[3], *y, c);
        let (t4, c) = mac(r4, a[4], *y, c);
        let (t5, c) = mac(r5, a[5], *y, c);
        let (t6, t7) = adc(r6, c, 0);
        let (u, c) = adc(t0, t0 << 32, 0);
        let (k0, borrow) = sbb(u << 32, u >> 32, c);
        let (k1, k2) = adc(u, u >> 32, 0);
        let (k1, borrow) = sbb(k1, borrow, 0);
        let k2 = k2 - borrow;
        let (n0, b) = sbb(t1, k0, 0);
        let (n1, b) = sbb(t2, k1, b);
        let (n2, b) = sbb(t3, k2, b);
        let (n3, b) = sbb(t4, 0, b);
        let (n4, b) = sbb(t5, 0, b);
        let (n5, b) = sbb(t6, 0, b);
        let (n5, c) = adc(n5, u, 0);
        // The value is not negative and below 2p.
        (r0, r1, r2, r3, r4, r5, r6) = (n0, n1, n2, n3, n4, n5, (t7 + c).wrapping_sub(b));
    }
    reduce_once(&[r0, r1, r2, r3, r4, r5], r6, &Base::MODULUS.m)
}

/// `a^2 / 2^384 mod p` for `a < p`.
#[inline(never)]
pub(super) fn square(a: &[u64; 6]) -> [u64; 6] {
    reduce(&wide_square(a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nist::field::mont_mul;
    use crate::test_util::TestRng;

    #[test]
    fn matches_generic_code() {
        let mut rng = TestRng::new(0xa384);
        let p = &Base::MODULUS;
        let mut value = || {
            let limbs = core::array::from_fn(|_| match rng.below(6) {
                0 => 0,
                1 => u64::MAX,
                2 => u64::MAX << 32,
                3 => u64::from(u32::MAX),
                _ => rng.next_u64(),
            });
            reduce_once(&limbs, 0, &p.m)
        };
        for _ in 0..50_000 {
            let (a, b) = (value(), value());
            assert_eq!(mul(&a, &b), mont_mul(&a, &b, p));
            assert_eq!(square(&a), mont_mul(&a, &a, p));
        }
        let mut last = p.m;
        last[0] -= 1;
        assert_eq!(mul(&last, &last), mont_mul(&last, &last, p));
        assert_eq!(square(&last), mont_mul(&last, &last, p));
    }
}
