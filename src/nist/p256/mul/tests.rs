//! The P-256 multiplications against the complete formulas of `nist::point`, which share neither
//! the coordinates nor the digits nor the tables with them.

use std::{vec, vec::Vec};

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
    for center in [
        BigUint::ZERO,
        &n >> 1usize,
        &one << 255usize,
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
        for _ in 0..WIDTH as usize * GROUPS {
            row_base = row_base.double();
        }
    }
    let twice = P::generator().double();
    let mut expected = P::generator();
    for entry in &ODD_TABLE {
        assert_eq!(as_point(entry), encoding(&expected));
        expected = expected.add(&twice);
    }
}

fn check_signed_digits<const W: u32, const D: usize>() {
    let n = BigInt::from(to_big(&Scalar::MODULUS.m));
    let mut rng = TestRng::new(0xd161);
    let mut scalars = edge_scalars();
    scalars.extend((0..500).map(|_| random_scalar(&mut rng)));
    let half = 1i8 << (W - 1);
    let top = BigInt::from(1u8) << 255usize;
    for scalar in &scalars {
        let mut digits = [0i8; D];
        let negated = signed_digits::<W, D>(scalar, &mut digits).bit() == 1;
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
    let mut largest = BigInt::from(1u8) << 255usize;
    for place in 0..D - 1 {
        largest += BigInt::from(half) << (W as usize * place);
    }
    assert!(largest < n);
}

#[test]
fn signed_digits_add_up() {
    check_signed_digits::<4, 64>();
    check_signed_digits::<5, 52>();
    check_signed_digits::<6, 43>();
    check_signed_digits::<WIDTH, DIGITS>();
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

/// Small multiples of the generator make the two halves of the sum meet in equal and in opposite
/// points, and scalars that add up to 0 end in the identity.
#[test]
fn double_vartime_matches_complete_formulas() {
    let g = P::generator();
    let mut rng = TestRng::new(0xd0b1e);
    let small: Vec<[u64; 4]> = (0..20).map(|k| [k, 0, 0, 0]).collect();
    let q_values = [g, g.neg(), g.double(), g.double().add(&g).neg()];
    let check = |u1: &[u64; 4], u2: &[u64; 4], q: &P| {
        let expected = g.mul_ct_complete(u1).add(&q.mul_ct_complete(u2));
        let sum = double_vartime(u1, u2, q);
        assert_eq!(encoding(&sum), encoding(&expected), "{u1:x?} {u2:x?}");
    };
    for u1 in &small {
        for u2 in &small {
            check(u1, u2, &q_values[(u1[0] + u2[0] / 4) as usize % 4]);
        }
    }
    let edges = edge_scalars();
    for (i, u1) in edges.iter().enumerate() {
        let p = g.mul_ct_complete(&random_scalar(&mut rng));
        check(u1, &edges[(i * 7 + 3) % edges.len()], &p);
        check(u1, u1, &q_values[i % 4]);
        check(&random_scalar(&mut rng), &random_scalar(&mut rng), &p);
    }
    check(&[3, 0, 0, 0], &[5, 0, 0, 0], &P::IDENTITY);
}

fn check_wnaf<const W: usize>(scalars: &[[u64; 4]]) {
    for scalar in scalars {
        let digits = wnaf_vartime::<W>(scalar);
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

#[test]
fn wnaf_adds_up() {
    let mut scalars = edge_scalars();
    let limit: BigUint = BigUint::from(1u8) << 256usize;
    // The last digits, where a carry could fall off the end.
    scalars.extend((1..600u32).map(|offset| from_big(&(&limit - offset))));
    scalars
        .extend((0..10usize).map(|bit| from_big(&(&limit - (BigUint::from(1u8) << (246 + bit))))));
    let mut rng = TestRng::new(0x3af);
    scalars.extend((0..500).map(|_| random_scalar(&mut rng)));
    check_wnaf::<5>(&scalars);
    check_wnaf::<7>(&scalars);
}

#[test]
fn doubling_and_addition_at_the_identity() {
    let identity = Jacobian::IDENTITY;
    let mut twice = identity;
    twice.double(Any);
    assert_eq!(twice.is_identity().bit(), 1);
    let g = Affine::from_table(&ODD_TABLE[0]);
    let lifted = Jacobian::from_affine(&g);
    let expected = vec![encoding(&P::generator()); 3];
    let sums = [
        identity.add_affine_vartime(Any, &g),
        identity.add_vartime(Any, &Addend::new(Any, lifted)),
        lifted.add_vartime(Any, &Addend::new(Any, identity)),
    ];
    assert_eq!(sums.map(|sum| encoding(&sum.to_point())).to_vec(), expected);
}
