use super::*;
use crate::test_util::{read_data, records};

/// Builds a scalar from a value already below `L` (zero-extended to 64 bytes
/// and passed through the wide reduction, which must leave it unchanged).
fn scalar(bytes: &[u8]) -> Scalar {
    let mut wide = [0u8; 64];
    wide[..32].copy_from_slice(bytes);
    let s = Scalar::from_bytes_wide(&wide);
    assert_eq!(s.to_bytes().as_slice(), bytes);
    s
}

#[test]
fn python_bigint_vectors() {
    // Independent oracle (scripts/gen_curve25519_scalar_vectors.py): wide
    // reduction edge cases (0, L - 1, L, 2^512 - 1, multiples of L) and
    // multiply-add with A up to 2^256 - 1, beyond the clamped range.
    let mut count = 0;
    for record in records(&read_data("curve25519_scalar_tests.txt")) {
        let wide: [u8; 64] = record.bytes("Wide").try_into().unwrap();
        let reduced = Scalar::from_bytes_wide(&wide);
        assert_eq!(reduced.to_bytes().to_vec(), record.bytes("Reduced"));
        assert!(is_canonical(&reduced.to_bytes()));

        let k = scalar(&record.bytes("K"));
        let r = scalar(&record.bytes("R"));
        let a: [u8; 32] = record.bytes("A").try_into().unwrap();
        assert_eq!(
            r.mul_add(&k, &a).to_bytes().to_vec(),
            record.bytes("MulAdd")
        );
        count += 1;
    }
    assert_eq!(count, 131);
}

#[test]
fn canonical_check_boundaries() {
    // S must satisfy S < L exactly: L - 1 passes; L, L + 1, values that
    // differ from L only in a low limb, and 2^256 - 1 fail.
    let l = Scalar(L).to_bytes();
    let mut below = l;
    below[0] -= 1;
    assert!(is_canonical(&below));
    assert!(!is_canonical(&l));
    let mut above = l;
    above[0] += 1;
    assert!(!is_canonical(&above));
    // Same top limbs as L, larger second limb: rejected.
    let mut middle_above = [0u8; 32];
    middle_above[31] = 0x10;
    middle_above[8..16].fill(0xff);
    assert!(!is_canonical(&middle_above));
    assert!(is_canonical(&[0u8; 32]));
    assert!(!is_canonical(&[0xffu8; 32]));
    let mut top_only = [0u8; 32];
    top_only[31] = 0x10; // exactly 2^252 < L
    assert!(is_canonical(&top_only));
}

/// The limb arithmetic on boundary values, against `num-bigint`.
#[test]
fn boundary_values_match_bigint() {
    use num_bigint::BigUint;
    use std::vec::Vec;

    let big = |x: &[u64; 4]| BigUint::from_bytes_le(&x.map(u64::to_le_bytes).concat());
    let limbs = |x: &BigUint| {
        let mut out = [0u64; 4];
        for (limb, digit) in out.iter_mut().zip(x.iter_u64_digits()) {
            *limb = digit;
        }
        out
    };
    let l = big(&L);
    let r = BigUint::from(1u8) << 256;
    let mut any: Vec<[u64; 4]> = Vec::new();
    for index in 0..256usize {
        any.push([0, 2, 4, 6].map(|shift| [0, 1, u64::MAX - 1, u64::MAX][index >> shift & 3]));
    }
    for multiple in 0..=15u8 {
        for offset in 0..3u8 {
            any.push(limbs(&(&l * multiple + offset)));
            any.push(limbs(&(&l * (multiple + 1) - offset)));
        }
    }
    let below: Vec<_> = any.iter().filter(|x| big(x) < l).collect();
    for a in &any {
        for b in &below {
            let product = big(&mont_mul(a, b));
            assert!(product < l);
            assert_eq!(product * &r % &l, big(a) * big(b) % &l);
            if big(a) < l {
                assert_eq!(big(&add_mod(a, b)), (big(a) + big(b)) % &l);
            }
        }
        let bytes: [u8; 32] = a.map(u64::to_le_bytes).concat().try_into().unwrap();
        assert_eq!(is_canonical(&bytes), big(a) < l);
    }
    for high in any.iter().step_by(3) {
        for low in any.iter().step_by(3) {
            let bytes: [u8; 64] = [*high, *low]
                .concat()
                .iter()
                .flat_map(|limb| limb.to_le_bytes())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let wide = BigUint::from_bytes_le(&bytes) % &l;
            assert_eq!(big(&Scalar::from_bytes_wide(&bytes).0), wide);
        }
    }
}
