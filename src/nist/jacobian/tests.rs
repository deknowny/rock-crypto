//! The multiplications of both curves against the complete formulas of `nist::point`, which share neither
//! the coordinates nor the digits nor the tables with them.

use std::{vec, vec::Vec};

use num_bigint::{BigInt, BigUint};

use super::*;
use crate::nist::p256::P256;
use crate::nist::p384::P384;
use crate::nist::tests::encoding;
use crate::test_util::TestRng;

fn from_big<const N: usize>(value: &BigUint) -> [u64; N] {
    let mut limbs = [0u64; N];
    for (limb, digit) in limbs.iter_mut().zip(value.iter_u64_digits()) {
        *limb = digit;
    }
    limbs
}

fn to_big<const N: usize>(limbs: &[u64; N]) -> BigUint {
    BigUint::from_bytes_le(&limbs.map(u64::to_le_bytes).concat())
}

/// Neighbours of 0, `n / 2`, `2^(64 N - 1)`, `n` and `2^(64 N)`; every hexadecimal digit in all places, which
/// gives digits of 8 and -8 and carries through the whole number; places with a zero digit.
fn edge_scalars<C: Curve<N>, const N: usize>() -> Vec<[u64; N]> {
    let one = BigUint::from(1u8);
    let n = to_big(&<C::S as FieldParams<N>>::MODULUS.m);
    let limit: BigUint = &one << (64 * N);
    let mut values: Vec<BigUint> = Vec::new();
    for center in [
        BigUint::ZERO,
        &n >> 1usize,
        &one << (64 * N - 1),
        n,
        limit.clone(),
    ] {
        for offset in 0..10u8 {
            values.push(&center + offset);
            if center >= BigUint::from(offset) {
                values.push(&center - offset);
            }
        }
    }
    for nibble in 1..16u64 {
        let word = nibble * 0x1111_1111_1111_1111;
        for mask in [u64::MAX, 0x0f0f_0f0f_0f0f_0f0f, 0xf0f0_f0f0_f0f0_f0f0] {
            values.push(to_big(&[word & mask; N]));
        }
    }
    for (first, second) in [
        (0, u64::MAX),
        (u64::MAX, 0),
        (1, 1 << 63),
        (8, 0),
        (1 << 63, 0),
    ] {
        values.push(to_big::<N>(&core::array::from_fn(|i| {
            [first, second][i % 2]
        })));
        let mut ends = [0; N];
        (ends[0], ends[N - 1]) = (first, second);
        values.push(to_big(&ends));
    }
    values.retain(|value| *value < limit);
    values.iter().map(from_big).collect()
}

fn random_scalar<const N: usize>(rng: &mut TestRng) -> [u64; N] {
    core::array::from_fn(|_| rng.next_u64())
}

/// `table[i][j] = (j + 1) 2^(width groups i) G` and `odd[i] = (2 i + 1) G`.
pub(in crate::nist) fn check_tables<C: Curve<N>, const N: usize, const M: usize, const H: usize>(
    table: &[[[u64; M]; H]],
    width: u32,
    groups: usize,
    odd: &[[u64; M]; 32],
) {
    let as_point = |entry| {
        let entry = Affine::<C, N>::from_table(entry);
        encoding(&Jacobian::from_affine(&entry).to_point())
    };
    assert_eq!(table.len(), digit_count(width, N).div_ceil(groups));
    let mut row_base = Point::<C, N>::generator();
    for row in table {
        let mut expected = Point::IDENTITY;
        for entry in row {
            expected = expected.add(&row_base);
            assert_eq!(as_point(entry), encoding(&expected));
        }
        for _ in 0..width as usize * groups {
            row_base = row_base.double();
        }
    }
    let twice = Point::<C, N>::generator().double();
    let mut expected = Point::generator();
    for entry in odd {
        assert_eq!(as_point(entry), encoding(&expected));
        expected = expected.add(&twice);
    }
}

fn check_signed_digits<C: Curve<N>, const N: usize, const W: u32, const D: usize>() {
    let n = BigInt::from(to_big(&<C::S as FieldParams<N>>::MODULUS.m));
    let mut rng = TestRng::new(0xd161);
    let mut scalars = edge_scalars::<C, N>();
    scalars.extend((0..500).map(|_| random_scalar(&mut rng)));
    let half = 1i8 << (W - 1);
    let top = BigInt::from(1u8) << (64 * N - 1);
    for scalar in &scalars {
        let mut digits = [0i8; D];
        let negated = signed_digits::<C, N, W, D>(scalar, &mut digits).bit() == 1;
        let mut sum = BigInt::ZERO;
        for digit in digits.iter().rev() {
            sum = (sum << W as usize) + *digit;
        }
        // The bounds that the module's proof relies on.
        assert!(digits.iter().all(|digit| (-half..=half).contains(digit)));
        assert!(digits[D - 1] >= 0 && sum <= top);
        assert!(BigInt::from(digits[D - 1]) << (W as usize * (D - 1)) <= top);
        let sum = if negated { -sum } else { sum };
        assert_eq!((BigInt::from(to_big(scalar)) - sum) % &n, BigInt::ZERO);
    }
    // Step 4 of the proof: the largest |S| is below n.
    let mut largest = BigInt::from(1u8) << (64 * N - 1);
    for place in 0..D - 1 {
        largest += BigInt::from(half) << (W as usize * place);
    }
    assert!(largest < n);
}

#[test]
fn signed_digits_add_up() {
    check_signed_digits::<P256, 4, 4, 64>();
    check_signed_digits::<P256, 4, 5, 52>();
    check_signed_digits::<P256, 4, 6, 43>();
    check_signed_digits::<P384, 6, 4, 96>();
    check_signed_digits::<P384, 6, 5, 77>();
    check_signed_digits::<P384, 6, 6, 64>();
}

#[test]
fn magnitude_and_sign_of_every_digit() {
    // `signed_digits` allows at most 6 bits.
    for digit in -32..=32i8 {
        let (magnitude, negative) = magnitude_and_sign(digit);
        assert_eq!(magnitude, u64::from(digit.unsigned_abs()));
        assert_eq!(negative.bit() == 1, digit < 0);
    }
}

fn check_base<C: Curve<N>, const N: usize>(seed: u64) {
    let g = Point::<C, N>::generator();
    let mut rng = TestRng::new(seed);
    let mut scalars = edge_scalars::<C, N>();
    scalars.extend((0..64 * N).map(|bit| from_big(&(BigUint::from(1u8) << bit))));
    scalars.extend((0..64).map(|_| random_scalar(&mut rng)));
    for scalar in &scalars {
        let expected = encoding(&g.mul_ct_complete(scalar));
        assert_eq!(encoding(&C::mul_base_ct(scalar)), expected, "{scalar:x?}");
    }
}

#[test]
fn base_matches_complete_formulas() {
    check_base::<P256, 4>(0xba5e);
    check_base::<P384, 6>(0xba5f);
}

fn check_point<C: Curve<N>, const N: usize>(seed: u64) {
    let mut rng = TestRng::new(seed);
    let mut scalars = edge_scalars::<C, N>();
    scalars.extend((0..64).map(|_| random_scalar(&mut rng)));
    let g = Point::<C, N>::generator();
    for scalar in &scalars {
        // Z is not 1 here.
        let p = g.mul_ct_complete(&random_scalar(&mut rng));
        let expected = encoding(&p.mul_ct_complete(scalar));
        assert_eq!(encoding(&C::mul_ct(&p, scalar)), expected, "{scalar:x?}");
    }
}

#[test]
fn point_matches_complete_formulas() {
    check_point::<P256, 4>(0x9017);
    check_point::<P384, 6>(0x9018);
}

/// Small multiples of the generator make the two halves of the sum meet in equal and in opposite
/// points, and scalars that add up to 0 end in the identity.
fn check_double<C: Curve<N>, const N: usize>(seed: u64) {
    let g = Point::<C, N>::generator();
    let mut rng = TestRng::new(seed);
    let small = |k: u64| from_big::<N>(&BigUint::from(k));
    let q_values = [g, g.neg(), g.double(), g.double().add(&g).neg()];
    let check = |u1: &[u64; N], u2: &[u64; N], q: &Point<C, N>| {
        let expected = g.mul_ct_complete(u1).add(&q.mul_ct_complete(u2));
        let sum = C::double_mul_vartime(u1, u2, q);
        assert_eq!(encoding(&sum), encoding(&expected), "{u1:x?} {u2:x?}");
    };
    for u1 in 0..20 {
        for u2 in 0..20 {
            check(
                &small(u1),
                &small(u2),
                &q_values[(u1 + u2 / 4) as usize % 4],
            );
        }
    }
    let edges = edge_scalars::<C, N>();
    for (i, u1) in edges.iter().enumerate() {
        let p = g.mul_ct_complete(&random_scalar(&mut rng));
        check(u1, &edges[(i * 7 + 3) % edges.len()], &p);
        check(u1, u1, &q_values[i % 4]);
        check(&random_scalar(&mut rng), &random_scalar(&mut rng), &p);
    }
    check(&small(3), &small(5), &Point::IDENTITY);
}

#[test]
fn double_vartime_matches_complete_formulas() {
    check_double::<P256, 4>(0xd0b1e);
    check_double::<P384, 6>(0xd0b1f);
}

fn check_wnaf<const N: usize, const L: usize, const W: usize>(scalars: &[[u64; N]]) {
    for scalar in scalars {
        let digits = wnaf_vartime::<N, L, W>(scalar);
        let mut sum = BigInt::ZERO;
        let mut zeros = W;
        for digit in &digits {
            if *digit == 0 {
                zeros += 1;
                continue;
            }
            assert!(digit & 1 == 1 && i32::from(digit.unsigned_abs()) < 1 << (W - 1));
            assert!(zeros >= W - 1);
            zeros = 0;
        }
        for digit in digits.iter().rev() {
            sum = sum * 2 + *digit;
        }
        assert_eq!(sum, BigInt::from(to_big(scalar)));
    }
}

fn check_wnafs<C: Curve<N>, const N: usize, const L: usize>() {
    let mut scalars = edge_scalars::<C, N>();
    let limit: BigUint = BigUint::from(1u8) << (64 * N);
    // The last digits, where a carry could fall off the end.
    scalars.extend((1..600u32).map(|offset| from_big(&(&limit - offset))));
    scalars.extend(
        (0..10usize).map(|bit| from_big(&(&limit - (BigUint::from(1u8) << (64 * N - 10 + bit))))),
    );
    let mut rng = TestRng::new(0x3af);
    scalars.extend((0..500).map(|_| random_scalar(&mut rng)));
    check_wnaf::<N, L, 5>(&scalars);
    check_wnaf::<N, L, 7>(&scalars);
}

#[test]
fn wnaf_adds_up() {
    check_wnafs::<P256, 4, 257>();
    check_wnafs::<P384, 6, 385>();
}

fn check_identity<C: Curve<N>, const N: usize>() {
    let identity = Jacobian::<C, N>::IDENTITY;
    assert_eq!(identity.double().is_identity().bit(), 1);
    let (x, y) = Point::<C, N>::generator().to_affine();
    let g = Affine { x, y };
    let lifted = Jacobian::from_affine(&g);
    let expected = vec![encoding(&Point::<C, N>::generator()); 3];
    let sums = [
        identity.add_affine_vartime(&g),
        identity.add_vartime(&Addend::new(lifted)),
        lifted.add_vartime(&Addend::new(identity)),
    ];
    assert_eq!(sums.map(|sum| encoding(&sum.to_point())).to_vec(), expected);
}

#[test]
fn doubling_and_addition_at_the_identity() {
    check_identity::<P256, 4>();
    check_identity::<P384, 6>();
}
