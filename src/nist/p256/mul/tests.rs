//! The P-256 multiplications against the complete formulas of `nist::point`, which share neither
//! the coordinates nor the digits nor the tables with them.

use std::vec::Vec;

use num_bigint::{BigInt, BigUint};

use super::*;
use crate::nist::tests::encoding;
use crate::test_util::TestRng;

type P = Point<P256, 4>;

fn from_big(value: &BigUint) -> [u64; 4] {
    let mut limbs = [0u64; 4];
    for (limb, digit) in limbs.iter_mut().zip(value.iter_u64_digits()) {
        *limb = digit;
    }
    limbs
}

fn to_big(limbs: &[u64; 4]) -> BigUint {
    BigUint::from_bytes_le(&limbs.map(u64::to_le_bytes).concat())
}

/// Neighbours of 0, `n / 2`, `2^255`, `n` and `2^256`; every hexadecimal digit in all places, which
/// gives digits of 8 and -8 and carries through the whole number; places with a zero digit.
fn edge_scalars() -> Vec<[u64; 4]> {
    let one = BigUint::from(1u8);
    let n = to_big(&Scalar::MODULUS.m);
    let limit: BigUint = &one << 256usize;
    let mut values: Vec<BigUint> = Vec::new();
    for center in [BigUint::ZERO, &n >> 1usize, &one << 255usize, n, limit.clone()] {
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
            values.push(to_big(&[word & mask; 4]));
        }
    }
    for limbs in [
        [0, u64::MAX, 0, 0],
        [u64::MAX, 0, u64::MAX, 0],
        [0, 0, 0, 1 << 60],
        [1, 0, 0, 1 << 63],
        [0x8000_0000_0000_0000, 0, 8, 0],
    ] {
        values.push(to_big(&limbs));
    }
    values.retain(|value| *value < limit);
    values.iter().map(from_big).collect()
}

fn random_scalar(rng: &mut TestRng) -> [u64; 4] {
    core::array::from_fn(|_| rng.next_u64())
}

#[test]
fn tables_hold_the_documented_multiples() {
    let as_point = |entry| encoding(&Jacobian::from_affine(&Affine::from_table(entry)).to_point());
    let mut row_base = P::generator();
    for row in &BASE_TABLE {
        let mut expected = P::IDENTITY;
        for entry in row {
            expected = expected.add(&row_base);
            assert_eq!(as_point(entry), encoding(&expected));
        }
        for _ in 0..8 {
            row_base = row_base.double();
        }
    }
}

#[test]
fn signed_digits_add_up() {
    let n = BigInt::from(to_big(&Scalar::MODULUS.m));
    let mut rng = TestRng::new(0xd161);
    let mut scalars = edge_scalars();
    scalars.extend((0..500).map(|_| random_scalar(&mut rng)));
    for scalar in &scalars {
        let mut digits = [0i8; 64];
        let negated = signed_digits(scalar, &mut digits).bit() == 1;
        let mut sum = BigInt::ZERO;
        for digit in digits.iter().rev() {
            sum = sum * 16 + *digit;
        }
        // The bounds that the module's proof relies on.
        assert!(digits.iter().all(|digit| (-8..=8).contains(digit)));
        assert!(digits[63] >= 0 && sum <= BigInt::from(1u8) << 255usize);
        let sum = if negated { -sum } else { sum };
        assert_eq!((BigInt::from(to_big(scalar)) - sum) % &n, BigInt::ZERO);
    }
}

#[test]
fn magnitude_and_sign_of_every_digit() {
    for digit in -8..=8i8 {
        let (magnitude, negative) = magnitude_and_sign(digit);
        assert_eq!(magnitude, u64::from(digit.unsigned_abs()));
        assert_eq!(negative.bit() == 1, digit < 0);
    }
}

#[test]
fn base_matches_complete_formulas() {
    let g = P::generator();
    let mut rng = TestRng::new(0xba5e);
    let mut scalars = edge_scalars();
    scalars.extend((0..256usize).map(|bit| from_big(&(BigUint::from(1u8) << bit))));
    scalars.extend((0..64).map(|_| random_scalar(&mut rng)));
    for scalar in &scalars {
        let expected = encoding(&g.mul_ct_complete(scalar));
        assert_eq!(encoding(&base(scalar)), expected, "{scalar:x?}");
    }
}

#[test]
fn point_matches_complete_formulas() {
    let mut rng = TestRng::new(0x9017);
    let mut scalars = edge_scalars();
    scalars.extend((0..64).map(|_| random_scalar(&mut rng)));
    let g = P::generator();
    for scalar in &scalars {
        // Z is not 1 here.
        let p = g.mul_ct_complete(&random_scalar(&mut rng));
        let expected = encoding(&p.mul_ct_complete(scalar));
        assert_eq!(encoding(&point(&p, scalar)), expected, "{scalar:x?}");
    }
}
