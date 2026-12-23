use std::string::ToString;

use super::*;
use crate::test_util::{TestRng, read_data, records};

fn fe(bytes: &[u8]) -> Fe {
    Fe::from_bytes(bytes.try_into().expect("32 bytes"))
}

#[test]
fn python_bigint_vectors() {
    // Independent oracle: every expected value was computed with Python
    // arbitrary-precision integers (scripts/gen_curve25519_field_vectors.py),
    // including non-canonical inputs (>= p) and inputs with bit 255 set,
    // which decoding must ignore.
    let mut count = 0;
    for record in records(&read_data("curve25519_field_tests.txt")) {
        let a = fe(&record.bytes("A"));
        let b = fe(&record.bytes("B"));
        let ctx = record.get("A").unwrap().to_string();
        assert_eq!(a.add(&b).to_bytes().to_vec(), record.bytes("Sum"), "{ctx}");
        assert_eq!(a.sub(&b).to_bytes().to_vec(), record.bytes("Diff"), "{ctx}");
        assert_eq!(a.mul(&b).to_bytes().to_vec(), record.bytes("Prod"), "{ctx}");
        assert_eq!(
            a.square().to_bytes().to_vec(),
            record.bytes("SqrA"),
            "{ctx}"
        );
        assert_eq!(a.mul(&a).to_bytes().to_vec(), record.bytes("SqrA"), "{ctx}");
        assert_eq!(
            a.invert().to_bytes().to_vec(),
            record.bytes("InvA"),
            "{ctx}"
        );
        assert_eq!(
            a.mul_small(121666).to_bytes().to_vec(),
            record.bytes("Mul121666"),
            "{ctx}"
        );
        let (root, was_square) = Fe::sqrt_ratio(&a, &b);
        match record.get("SqrtRatio").unwrap() {
            "none" => assert_eq!(was_square.bit(), 0, "{ctx}"),
            _ => {
                assert_eq!(was_square.bit(), 1, "{ctx}");
                // The root's sign is unspecified; normalise to the even one.
                let even = root.neg_if(Mask::from_bit(root.is_negative()));
                assert_eq!(even.to_bytes().to_vec(), record.bytes("SqrtRatio"), "{ctx}");
            }
        }
        count += 1;
    }
    assert_eq!(count, 325);
}

#[test]
fn canonical_encoding_edges() {
    // p, p + 1 and 2^255 - 1 are non-canonical encodings of 0, 1 and 18; the
    // encoder must fully reduce them. Bit 255 is ignored on decode.
    let p = {
        let mut b = [0xffu8; 32];
        b[0] = 0xed;
        b[31] = 0x7f;
        b
    };
    assert_eq!(fe(&p).to_bytes(), [0u8; 32]);
    assert_eq!(fe(&p).is_zero().bit(), 1);
    let mut p1 = p;
    p1[0] = 0xee;
    let mut one = [0u8; 32];
    one[0] = 1;
    assert_eq!(fe(&p1).to_bytes(), one);
    let mut max = [0xffu8; 32];
    max[31] = 0x7f;
    let mut eighteen = [0u8; 32];
    eighteen[0] = 18;
    assert_eq!(fe(&max).to_bytes(), eighteen);
    let mut top = [0u8; 32];
    top[31] = 0x80;
    assert_eq!(fe(&top).to_bytes(), [0u8; 32]);
    // p - 1 is canonical and must round-trip unchanged.
    let mut pm1 = p;
    pm1[0] = 0xec;
    assert_eq!(fe(&pm1).to_bytes(), pm1);
    assert_eq!(fe(&pm1).is_negative(), 0);
    assert_eq!(Fe::ONE.neg().to_bytes(), pm1);
}

#[test]
fn unreduced_limb_inputs_stay_correct() {
    // Operations accept limbs above 51 bits (sums of reduced values); check
    // that chained additions fed into mul/square/sub agree with the same
    // computation on reduced inputs, at the documented bounds.
    let mut rng = TestRng::new(0xfe25519);
    for _ in 0..200 {
        let mut bytes = [0u8; 32];
        rng.fill(&mut bytes);
        let a = Fe::from_bytes(&bytes);
        rng.fill(&mut bytes);
        let b = Fe::from_bytes(&bytes);
        // Max-limb element: every limb 2^52 - 1 (value < 2^256, unreduced).
        let wide = Fe([(1 << 52) - 1; 5]);
        let wide_reduced = Fe::from_bytes(&wide.to_bytes());
        assert_eq!(wide.mul(&a).to_bytes(), wide_reduced.mul(&a).to_bytes());
        assert_eq!(wide.square().to_bytes(), wide_reduced.square().to_bytes());
        assert_eq!(a.sub(&wide).to_bytes(), a.sub(&wide_reduced).to_bytes());
        assert_eq!(
            wide.mul_small(121666).to_bytes(),
            wide_reduced.mul_small(121666).to_bytes()
        );
        // a * b * b^-1 = a and (a + b) - b = a.
        assert_eq!(a.mul(&b).mul(&b.invert()).to_bytes(), a.to_bytes());
        assert_eq!(a.add(&b).sub(&b).to_bytes(), a.to_bytes());
        assert_eq!(
            a.square_n(3).to_bytes(),
            a.square().square().square().to_bytes()
        );
    }
}

#[test]
fn conditional_operations() {
    let a = Fe::from_bytes(&[3u8; 32]);
    let b = Fe::from_bytes(&[9u8; 32]);
    let yes = Mask::from_bit(1);
    let no = Mask::from_bit(0);
    assert_eq!(a.select(&b, yes).to_bytes(), b.to_bytes());
    assert_eq!(a.select(&b, no).to_bytes(), a.to_bytes());
    let (mut x, mut y) = (a, b);
    Fe::swap_if(&mut x, &mut y, no);
    assert_eq!((x.to_bytes(), y.to_bytes()), (a.to_bytes(), b.to_bytes()));
    Fe::swap_if(&mut x, &mut y, yes);
    assert_eq!((x.to_bytes(), y.to_bytes()), (b.to_bytes(), a.to_bytes()));
    assert_eq!(a.neg_if(yes).add(&a).is_zero().bit(), 1);
    assert_eq!(a.neg_if(no).to_bytes(), a.to_bytes());
    assert_eq!(a.ct_eq(&a).bit(), 1);
    assert_eq!(a.ct_eq(&b).bit(), 0);
    assert_eq!(Mask::eq_u64(5, 5).bit(), 1);
    assert_eq!(Mask::eq_u64(5, 4).bit(), 0);
    assert_eq!(Mask::eq_u64(0, u64::MAX).bit(), 0);
    let mut z = a;
    z.zeroize();
    assert_eq!(z.0, [0; 5]);
}

/// Every operation on limbs at their documented bounds, against `num-bigint`.
#[test]
fn boundary_limbs_match_bigint() {
    use num_bigint::BigUint;
    use std::vec::Vec;

    let p = (BigUint::from(1u8) << 255) - 19u8;
    let value = |x: &Fe| {
        x.0.iter()
            .rev()
            .fold(BigUint::ZERO, |sum, &limb| (sum << 51) + limb)
    };
    let encoded = |x: &Fe| BigUint::from_bytes_le(&x.to_bytes());
    let elements = |patterns: &[u64]| -> Vec<Fe> {
        (0..patterns.len().pow(5))
            .map(|mut index| {
                Fe([(); 5].map(|()| {
                    let limb = patterns[index % patterns.len()];
                    index /= patterns.len();
                    limb
                }))
            })
            .collect()
    };
    let reduced = |x: &Fe| x.0.iter().all(|&limb| limb < (1 << 51) + (1 << 18));
    let reduced_product = |x: &Fe| x.0.iter().all(|&limb| limb < (1 << 51) + (1 << 31));

    // The encoding, around p and 2p and for any limbs.
    for x in elements(&[0, LOW_51 - 18, LOW_51 - 19, LOW_51, LOW_51 + (1 << 18)]) {
        assert_eq!(encoded(&x), value(&x) % &p);
    }
    for x in elements(&[0, 1, u64::MAX]) {
        assert_eq!(encoded(&x), value(&x) % &p);
        assert!(reduced(&x.reduce()));
    }

    // Products of the largest allowed inputs.
    let large = elements(&[0, LOW_51, 1 << 59]);
    for a in &large {
        let square = a.square();
        assert_eq!(encoded(&square), value(a) * value(a) % &p);
        assert!(reduced_product(&square));
        for b in large.iter().step_by(5) {
            let product = a.mul(b);
            assert_eq!(encoded(&product), value(a) * value(b) % &p);
            assert!(reduced_product(&product));
        }
    }

    // Sums and differences; a subtrahend has limbs of at most 2^55 - 304.
    let small = elements(&[0, LOW_51 + (1 << 18), (1 << 55) - 304]);
    for a in &small {
        for b in small.iter().step_by(5) {
            let (sum, difference) = (a.add(b), a.sub(b));
            assert_eq!(encoded(&sum), (value(a) + value(b)) % &p);
            assert_eq!(encoded(&difference), (value(a) + (&p << 5) - value(b)) % &p);
            assert!(reduced(&sum) && reduced(&difference));
        }
    }
}
