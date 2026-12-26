use super::*;
use crate::test_util::TestRng;

/// `2 p`, the largest limbs of a subtrahend.
const TWICE_P: [u64; 5] = [
    (1 << 52) - 38,
    (1 << 52) - 2,
    (1 << 52) - 2,
    (1 << 52) - 2,
    (1 << 52) - 2,
];

#[test]
fn unreduced_limb_inputs_stay_correct() {
    // Operations accept limbs above 51 bits (sums of reduced values); check
    // that such limbs fed into mul/square/sub agree with the same
    // computation on reduced inputs.
    let mut rng = TestRng::new(0xfe25519);
    for _ in 0..200 {
        let mut bytes = [0u8; 32];
        rng.fill(&mut bytes);
        let a = Fe::from_bytes(&bytes);
        // The limbs of 2 p, the largest subtrahend.
        let wide = Fe(TWICE_P);
        let wide_reduced = Fe::from_bytes(&wide.to_bytes());
        assert_eq!(wide.mul(&a).to_bytes(), wide_reduced.mul(&a).to_bytes());
        assert_eq!(wide.square().to_bytes(), wide_reduced.square().to_bytes());
        assert_eq!(a.sub(&wide).to_bytes(), a.sub(&wide_reduced).to_bytes());
        assert_eq!(
            wide.mul_small(121666).to_bytes(),
            wide_reduced.mul_small(121666).to_bytes()
        );
    }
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
    let tight = |x: &Fe| x.0.iter().all(|&limb| limb < (1 << 51) + (1 << 18));

    // The encoding, around p and 2p and for any limbs.
    for x in elements(&[0, LOW_51 - 18, LOW_51 - 19, LOW_51, LOW_51 + (1 << 18)]) {
        assert_eq!(encoded(&x), value(&x) % &p);
    }
    for x in elements(&[0, 1, u64::MAX]) {
        assert_eq!(encoded(&x), value(&x) % &p);
        assert!(tight(&x.reduce()));
    }

    // Products of the largest allowed inputs.
    let large = elements(&[0, LOW_51, 1 << 54]);
    for a in &large {
        let square = a.square();
        assert_eq!(encoded(&square), value(a) * value(a) % &p);
        assert!(tight(&square));
        let small_product = a.mul_small((1 << 20) - 1);
        assert_eq!(encoded(&small_product), value(a) * ((1u32 << 20) - 1) % &p);
        assert!(tight(&small_product));
        let negative = a.neg();
        assert_eq!(encoded(&negative.add(a)), BigUint::ZERO);
        assert!(tight(&negative));
        for b in large.iter().step_by(5) {
            let product = a.mul(b);
            assert_eq!(encoded(&product), value(a) * value(b) % &p);
            assert!(tight(&product));
            assert_eq!(a.ct_eq(b).bit() == 1, value(a) % &p == value(b) % &p);
        }
    }

    // The largest columns of all, with every limb at the bound.
    let largest = Fe([1 << 54; 5]);
    assert_eq!(
        encoded(&largest.square()),
        value(&largest) * value(&largest) % &p
    );
    assert_eq!(largest.mul(&largest).0, largest.square().0);

    // Sums and differences are exact integers: a subtrahend is at most 2 p limb by limb.
    let subtrahends = [Fe::ZERO, Fe([(1 << 51) + (1 << 18) - 1; 5]), Fe(TWICE_P)];
    for a in &large {
        for b in &subtrahends {
            assert_eq!(value(&a.add(b)), value(a) + value(b));
            assert_eq!(value(&a.sub(b)), value(a) + (&p << 1) - value(b));
        }
    }
}

/// A larger subtrahend is caught even where no limb underflows.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the subtrahend is above 2 p")]
fn large_subtrahend() {
    let mut limbs = TWICE_P;
    limbs[4] += 1;
    let _ = Fe([1; 5]).sub(&Fe(limbs));
}
