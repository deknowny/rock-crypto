use std::{vec, vec::Vec};

use num_bigint::BigUint;

use super::*;
use crate::nist::point::Curve;
use crate::nist::{p256, p384};
use crate::test_util::{TestRng, read_data, records};

fn encode<F: FieldParams<N>, const N: usize>(value: &Elem<F, N>) -> Vec<u8> {
    let mut out = vec![0u8; 8 * N];
    value.write_be_bytes(&mut out);
    out
}

fn limbs_to_be<const N: usize>(limbs: &[u64; N]) -> Vec<u8> {
    limbs
        .iter()
        .rev()
        .flat_map(|limb| limb.to_be_bytes())
        .collect()
}

/// Checks every record for `name` in `nist_field_tests.txt` (Python big
/// integer results, independent of the limb code) and returns the count.
fn check_vectors<F: FieldParams<N>, const N: usize>(name: &str) -> usize {
    let text = read_data("nist_field_tests.txt");
    let mut count = 0;
    for record in records(&text) {
        if record.get("Modulus") != Some(name) {
            continue;
        }
        let a_bytes = record.bytes("A");
        let b_bytes = record.bytes("B");
        let a = Elem::<F, N>::from_be_bytes(&a_bytes).expect("canonical A");
        let b = Elem::<F, N>::from_be_bytes(&b_bytes).expect("canonical B");
        assert_eq!(encode(&a), a_bytes, "{name} round trip");
        assert_eq!(encode(&a.add(&b)), record.bytes("Sum"), "{name} sum");
        assert_eq!(encode(&a.sub(&b)), record.bytes("Diff"), "{name} diff");
        assert_eq!(encode(&a.mul(&b)), record.bytes("Prod"), "{name} prod");
        assert_eq!(encode(&a.invert()), record.bytes("InvA"), "{name} inv");
        // Derived identities on the same inputs.
        assert_eq!(encode(&a.square()), encode(&a.mul(&a)));
        assert_eq!(encode(&a.double()), encode(&a.add(&a)));
        assert_eq!(a.add(&a.neg()).is_zero().bit(), 1);
        assert_eq!(a.ct_eq(&b).bit() == 1, a_bytes == b_bytes);
        // from_be_bytes_reduced agrees with strict decoding on canonical input.
        assert_eq!(
            encode(&Elem::<F, N>::from_be_bytes_reduced(&a_bytes)),
            a_bytes
        );
        count += 1;
    }
    count
}

#[test]
fn field_vectors_all_moduli() {
    // 9 x 9 edge-value pairs (0, 1, 2, m - 1, m - 2, 2^(64N-1), (m-1)/2,
    // 2^64 - 1, 2^64) plus 64 random pairs per modulus.
    assert_eq!(check_vectors::<p256::Base, 4>("P-256-p"), 145);
    assert_eq!(check_vectors::<p256::Scalar, 4>("P-256-n"), 145);
    assert_eq!(check_vectors::<p384::Base, 6>("P-384-p"), 145);
    assert_eq!(check_vectors::<p384::Scalar, 6>("P-384-n"), 145);
}

/// Strict decoding must reject `m` and every larger value and accept
/// `m - 1`; reduced decoding must map `m` to zero and `2^(64N) - 1` to
/// `2^(64N) - 1 - m`.
fn check_decoding<F: FieldParams<N>, const N: usize>() {
    let m = F::MODULUS.m;
    let m_bytes = limbs_to_be(&m);
    assert!(Elem::<F, N>::from_be_bytes(&m_bytes).is_none());
    let (zero, ok) = Elem::<F, N>::from_be_bytes_ct(&m_bytes);
    assert_eq!(ok.bit(), 0);
    assert_eq!(zero.is_zero().bit(), 1);
    let all_ones = vec![0xffu8; 8 * N];
    assert!(Elem::<F, N>::from_be_bytes(&all_ones).is_none());
    // m + 1 (with carry propagation: P-256 p has an all-ones low limb).
    let mut above = m;
    let mut carry = 1u64;
    for limb in above.iter_mut() {
        let (sum, c) = adc(*limb, 0, carry);
        *limb = sum;
        carry = c;
    }
    assert_eq!(carry, 0);
    assert!(Elem::<F, N>::from_be_bytes(&limbs_to_be(&above)).is_none());
    let mut below = m;
    below[0] -= 1;
    let below_bytes = limbs_to_be(&below);
    let max = Elem::<F, N>::from_be_bytes(&below_bytes).expect("m - 1 is canonical");
    assert_eq!(encode(&max), below_bytes);
    assert_eq!(encode(&max.add(&Elem::ONE)), vec![0u8; 8 * N]);

    assert_eq!(
        Elem::<F, N>::from_be_bytes_reduced(&m_bytes)
            .is_zero()
            .bit(),
        1
    );
    let reduced = Elem::<F, N>::from_be_bytes_reduced(&all_ones).to_canonical_limbs();
    let mut carry = 0u64;
    for (limb, m_limb) in reduced.iter().zip(m.iter()) {
        let (sum, c) = adc(*limb, *m_limb, carry);
        assert_eq!(sum, u64::MAX);
        carry = c;
    }
    assert_eq!(carry, 0);
}

#[test]
fn canonical_decoding_edges() {
    check_decoding::<p256::Base, 4>();
    check_decoding::<p256::Scalar, 4>();
    check_decoding::<p384::Base, 6>();
    check_decoding::<p384::Scalar, 6>();
}

fn check_constants<F: FieldParams<N>, const N: usize>() {
    let md = &F::MODULUS;
    // n0 = -m^-1 mod 2^64.
    assert_eq!(md.m[0].wrapping_mul(md.n0), u64::MAX);
    let mut one = [0u64; N];
    one[0] = 1;
    assert_eq!(Elem::<F, N>::ONE.to_canonical_limbs(), one);
    assert_eq!(
        Elem::<F, N>::from_canonical_limbs(one)
            .ct_eq(&Elem::ONE)
            .bit(),
        1
    );
    // R^2 in Montgomery form decodes to R mod m.
    assert_eq!(
        Elem::<F, N>::from_mont_limbs(md.r2).to_canonical_limbs(),
        md.r
    );
    // Inverse of zero is zero (the documented Fermat behaviour).
    assert_eq!(Elem::<F, N>::ZERO.invert().is_zero().bit(), 1);
}

#[test]
fn montgomery_constants() {
    check_constants::<p256::Base, 4>();
    check_constants::<p256::Scalar, 4>();
    check_constants::<p384::Base, 6>();
    check_constants::<p384::Scalar, 6>();
}

#[test]
fn select_takes_rhs_only_on_true_mask() {
    let a = Elem::<p256::Base, 4>::ONE;
    let b = a.double();
    assert_eq!(a.select(&b, Mask::from_bit(0)).ct_eq(&a).bit(), 1);
    assert_eq!(a.select(&b, Mask::from_bit(1)).ct_eq(&b).bit(), 1);
}

fn big<const N: usize>(limbs: &[u64; N]) -> BigUint {
    BigUint::from_bytes_le(&limbs.map(u64::to_le_bytes).concat())
}

/// Values with every limb 0, 1 or all ones, and the neighbours of 0, `m`, `m / 2`, `2^(64 N) - m`
/// and `2^(64 N)`: the places where carries, borrows and the final subtraction change.
fn boundary<const N: usize>(m: &BigUint, patterns: &[u64]) -> Vec<[u64; N]> {
    let limit = BigUint::from(1u8) << (64 * N);
    let mut values: Vec<BigUint> = Vec::new();
    for mut index in 0..patterns.len().pow(N as u32) {
        let mut limbs = [0u64; N];
        for limb in &mut limbs {
            *limb = patterns[index % patterns.len()];
            index /= patterns.len();
        }
        values.push(big(&limbs));
    }
    for center in [BigUint::ZERO, m.clone(), m >> 1, &limit - m, limit.clone()] {
        for offset in 0..4u8 {
            values.push(&center + offset);
            if center >= BigUint::from(offset) {
                values.push(&center - offset);
            }
        }
    }
    values.retain(|value| *value < limit);
    values.sort();
    values.dedup();
    values
        .iter()
        .map(|value| {
            let mut limbs = [0u64; N];
            for (limb, digit) in limbs.iter_mut().zip(value.iter_u64_digits()) {
                *limb = digit;
            }
            limbs
        })
        .collect()
}

fn check<F: FieldParams<N>, const N: usize>(patterns: &[u64]) {
    let modulus = &F::MODULUS;
    let m = big(&modulus.m);
    let r = BigUint::from(1u8) << (64 * N);
    let all = boundary::<N>(&m, patterns);

    for value in &all {
        let v = big(value);
        assert_eq!(big(&reduce_once(value, 0, &modulus.m)), &v % &m);
        // With a carry word the value still has to be below 2m.
        if &v + &r < &m << 1 {
            assert_eq!(big(&reduce_once(value, 1, &modulus.m)), (&v + &r) % &m);
        }
        let mut bytes = vec![0u8; 8 * N];
        for (chunk, limb) in bytes.as_chunks_mut::<8>().0.iter_mut().rev().zip(value) {
            chunk.copy_from_slice(&limb.to_be_bytes());
        }
        let (decoded, canonical) = Elem::<F, N>::from_be_bytes_ct(&bytes);
        assert_eq!(canonical.bit() == 1, v < m);
        assert_eq!(Elem::<F, N>::from_be_bytes(&bytes).is_some(), v < m);
        assert_eq!(Elem::<F, N>::from_limbs_vartime(value).is_some(), v < m);
        let reduced = Elem::<F, N>::from_be_bytes_reduced(&bytes);
        assert_eq!(big(&reduced.to_canonical_limbs()), &v % &m);
        if v < m {
            assert_eq!(decoded.to_canonical_limbs(), *value);
            let half = Elem::<F, N>::from_mont_limbs(*value).half();
            assert!(big(&half.limbs) < m);
            assert_eq!(half.double().limbs, *value);
            let product = decoded.mul(&decoded.invert()).to_canonical_limbs();
            assert_eq!(big(&product), BigUint::from(u8::from(v != BigUint::ZERO)));
        }
    }

    let reduced: Vec<_> = all.iter().filter(|value| big(value) < m).collect();
    for a in &reduced {
        let x = big(a);
        assert_eq!(F::mont_square(a), mont_mul(a, a, modulus));
        for b in &reduced {
            let y = big(b);
            assert_eq!(big(&add_mod(a, b, &modulus.m)), (&x + &y) % &m);
            assert_eq!(big(&sub_mod(a, b, &modulus.m)), (&x + &m - &y) % &m);
            let product = big(&mont_mul(a, b, modulus));
            assert!(product < m);
            assert_eq!((product * &r) % &m, (&x * &y) % &m);
            assert_eq!(F::mont_mul(a, b), mont_mul(a, b, modulus));
            assert_eq!(F::add(a, b), add_mod(a, b, &modulus.m));
            assert_eq!(F::sub(a, b), sub_mod(a, b, &modulus.m));
        }
    }
}

/// The code for one modulus against the generic one, on random values and on random words mixed
/// with words of zeros and ones.
fn check_special_forms<F: FieldParams<N>, const N: usize>(seed: u64) {
    let mut rng = TestRng::new(seed);
    let mut value = || {
        let limbs = core::array::from_fn(|_| match rng.below(4) {
            0 => 0,
            1 => u64::MAX,
            _ => rng.next_u64(),
        });
        reduce_once(&limbs, 0, &F::MODULUS.m)
    };
    for round in 0..20_000 {
        let (a, b) = (value(), value());
        assert_eq!(F::mont_mul(&a, &b), mont_mul(&a, &b, &F::MODULUS));
        assert_eq!(F::mont_square(&a), mont_mul(&a, &a, &F::MODULUS));
        assert_eq!(F::add(&a, &b), add_mod(&a, &b, &F::MODULUS.m));
        assert_eq!(F::sub(&a, &b), sub_mod(&a, &b, &F::MODULUS.m));
        if round % 100 == 0 {
            let x = Elem::<F, N>::from_mont_limbs(a);
            assert_eq!(x.invert().limbs, x.invert_by_windows().limbs);
        }
    }
}

#[test]
fn special_forms_match_generic_code() {
    check_special_forms::<p256::Base, 4>(0x256b);
    check_special_forms::<p256::Scalar, 4>(0x2565);
}

#[test]
fn boundary_values_match_bigint() {
    check::<<p256::P256 as Curve<4>>::F, 4>(&[0, 1, u64::MAX]);
    check::<<p256::P256 as Curve<4>>::S, 4>(&[0, 1, u64::MAX]);
    check::<<p384::P384 as Curve<6>>::F, 6>(&[0, u64::MAX]);
    check::<<p384::P384 as Curve<6>>::S, 6>(&[0, u64::MAX]);
}
