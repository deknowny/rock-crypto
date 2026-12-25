use super::*;
use crate::test_util::{TestRng, hex};

/// Reference scalar multiplication by plain double-and-add over the
/// extended-coordinate `add` (structurally different from the radix-16
/// table walk and the NAF walk under test).
fn mul_naive(s: &[u8; 32], p: &Point) -> Point {
    let mut acc = Point::IDENTITY;
    for i in (0..256).rev() {
        acc = acc.add(&acc);
        if (s[i / 8] >> (i % 8)) & 1 == 1 {
            acc = acc.add(p);
        }
    }
    acc
}

fn scalar_from_u64(v: u64) -> [u8; 32] {
    let mut s = [0u8; 32];
    s[..8].copy_from_slice(&v.to_le_bytes());
    s
}

/// The group order L, little endian.
fn order() -> [u8; 32] {
    hex("edd3f55c1a631258d69cf7a2def9de1400000000000000000000000000000010")
        .try_into()
        .unwrap()
}

#[test]
fn base_point_encoding_and_montgomery_u() {
    // RFC 8032 §5.1: B encodes as y = 4/5 with even x; RFC 7748 §4.1: it
    // maps to the Curve25519 base point u = 9.
    assert_eq!(
        Point::BASE.encode().to_vec(),
        hex("5866666666666666666666666666666666666666666666666666666666666666")
    );
    assert_eq!(Point::BASE.to_montgomery_u(), scalar_from_u64(9));
    assert_eq!(Point::IDENTITY.encode(), scalar_from_u64(1));
}

#[test]
fn small_multiples_and_group_order() {
    // 0 B = identity, 1 B = B, 2 B = B + B, L B = identity, (L - 1) B = -B.
    assert!(mul_base(&[0u8; 32]).ct_eq(&Point::IDENTITY));
    assert!(mul_base(&scalar_from_u64(1)).ct_eq(&Point::BASE));
    assert!(mul_base(&scalar_from_u64(2)).ct_eq(&Point::BASE.add(&Point::BASE)));
    assert!(mul_base(&order()).ct_eq(&Point::IDENTITY));
    let mut l_minus_1 = order();
    l_minus_1[0] -= 1;
    assert!(mul_base(&l_minus_1).ct_eq(&Point::BASE.neg()));
    // Each digit value -8..=8 in every position: s = 8 * 16^i and similar
    // exercise the carry into the last digit and every table row.
    for i in 0..32 {
        for byte in [0x08u8, 0x88, 0xf8, 0x7f, 0x80] {
            let mut s = [0u8; 32];
            s[i] = byte;
            s[31] &= 0x7f;
            assert!(
                mul_base(&s).ct_eq(&mul_naive(&s, &Point::BASE)),
                "i={i} {byte:#x}"
            );
        }
    }
}

#[test]
fn fixed_base_matches_naive_and_double_scalar() {
    // Random scalars below 2^255 (the mul_base contract), checked against
    // naive double-and-add and the variable-time NAF path with a = 0.
    let mut rng = TestRng::new(0xed25519);
    for _ in 0..40 {
        let mut s = [0u8; 32];
        rng.fill(&mut s);
        s[31] &= 0x7f;
        let fixed = mul_base(&s);
        assert!(fixed.ct_eq(&mul_naive(&s, &Point::BASE)));
        assert!(double_scalar_mul_vartime(&[0u8; 32], &Point::BASE, &s).ct_eq(&fixed));
    }
}

#[test]
fn double_scalar_matches_naive() {
    // a A + b B for random full 256-bit a, b (NAF needs the 257th digit for
    // values near 2^256) and random A = c B.
    let mut rng = TestRng::new(0xdb1);
    for round in 0..30 {
        let (mut a, mut b, mut c) = ([0u8; 32], [0u8; 32], [0u8; 32]);
        rng.fill(&mut a);
        rng.fill(&mut b);
        rng.fill(&mut c);
        c[31] &= 0x7f;
        if round == 0 {
            a = [0xff; 32];
            b = [0xff; 32];
        }
        let point_a = mul_base(&c);
        let expected = mul_naive(&a, &point_a).add(&mul_naive(&b, &Point::BASE));
        assert!(double_scalar_mul_vartime(&a, &point_a, &b).ct_eq(&expected));
    }
    // Both scalars zero: identity.
    let point = mul_base(&scalar_from_u64(7));
    assert!(double_scalar_mul_vartime(&[0u8; 32], &point, &[0u8; 32]).ct_eq(&Point::IDENTITY));
}

#[test]
fn odd_multiples_of_the_base_point() {
    // Every digit of the width-8 NAF by itself, and negated by the borrow of a higher one:
    // 2^8 - d recodes to the digits -d and 1.
    for d in (1..128).step_by(2) {
        for s in [d, 256 - d] {
            let s = scalar_from_u64(s);
            let expected = mul_naive(&s, &Point::BASE);
            assert!(double_scalar_mul_vartime(&[0; 32], &Point::BASE, &s).ct_eq(&expected));
            // The same digits of the other scalar, with small tables of their own.
            assert!(double_scalar_mul_vartime(&s, &Point::BASE, &[0; 32]).ct_eq(&expected));
        }
    }
}

/// The digits of a width-`W` NAF are 0 or odd and below `2^(W-1)`, any two that are not 0 are at
/// least `W` positions apart, and `sum(naf[i] 2^i) == s`.
fn check_naf<const W: usize>(s: &[u8; 32]) {
    let naf = naf::<W>(s);
    let mut last = None;
    for (i, &d) in naf.iter().enumerate() {
        if d != 0 {
            assert!(d % 2 != 0 && (d.unsigned_abs() as usize) < 1 << (W - 1));
            if let Some(j) = last {
                assert!(i - j >= W);
            }
            last = Some(i);
        }
    }
    // Checked with a signed accumulator.
    assert_eq!(reconstruct(&naf, 1), *s);
}

#[test]
fn recodings_reconstruct_the_scalar() {
    // Runs of ones, which carry, that begin and end at every bit, the end of the scalar included.
    for from in 0..256 {
        for to in from..256 {
            let mut s = [0u8; 32];
            for bit in from..=to {
                s[bit / 8] |= 1 << (bit % 8);
            }
            check_naf::<5>(&s);
            check_naf::<8>(&s);
        }
    }
    let mut rng = TestRng::new(0x7ec0de);
    for _ in 0..200 {
        let mut s = [0u8; 32];
        rng.fill(&mut s);
        check_naf::<5>(&s);
        check_naf::<8>(&s);

        s[31] &= 0x7f;
        let radix = signed_radix16(&s);
        assert!(radix[..63].iter().all(|d| (-8..8).contains(d)));
        assert!((-8..=8).contains(&radix[63]));
        assert_eq!(reconstruct(&radix, 4), s);
    }
}

/// Evaluates `sum(digits[i] 2^(shift i))` into 32 little-endian bytes using
/// i128 limbs of 64 bits (test-only, variable time).
#[allow(clippy::needless_range_loop)]
fn reconstruct(digits: &[i8], shift: usize) -> [u8; 32] {
    let mut limbs = [0i128; 6];
    for (i, &d) in digits.iter().enumerate() {
        let bit = i * shift;
        limbs[bit / 64] += (d as i128) << (bit % 64);
    }
    for i in 0..5 {
        let carry = limbs[i] >> 64;
        limbs[i] -= carry << 64;
        limbs[i + 1] += carry;
    }
    assert_eq!(limbs[4], 0, "value exceeds 256 bits");
    assert_eq!(limbs[5], 0);
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&(limbs[i] as u64).to_le_bytes());
    }
    out
}

#[test]
fn decode_round_trips_and_ring_relaxations() {
    let mut rng = TestRng::new(0xdec0);
    for _ in 0..50 {
        let mut s = [0u8; 32];
        rng.fill(&mut s);
        s[31] &= 0x7f;
        let point = mul_base(&s);
        let encoded = point.encode();
        let decoded = Point::decode_vartime(&encoded).expect("valid point");
        assert!(decoded.ct_eq(&point));
        assert_eq!(decoded.encode(), encoded);
    }

    // Non-square (y^2 - 1) / (d y^2 + 1): y = 2, 7, 8, 11 are not on the
    // curve (checked with Python), with either sign bit.
    for y in [2u64, 7, 8, 11] {
        let mut bytes = scalar_from_u64(y);
        assert!(Point::decode_vartime(&bytes).is_none(), "y={y}");
        bytes[31] |= 0x80;
        assert!(Point::decode_vartime(&bytes).is_none(), "y={y} negative");
    }

    // ring/BoringSSL accept a non-canonical y (y + p) and decode it as y.
    // y = 1 + p (bytes ee ff .. 7f) is the identity; re-encoding yields the
    // canonical form, so a byte comparison distinguishes them.
    let mut y_plus_p = [0xffu8; 32];
    y_plus_p[0] = 0xee;
    y_plus_p[31] = 0x7f;
    let decoded = Point::decode_vartime(&y_plus_p).expect("accepted like ring");
    assert!(decoded.ct_eq(&Point::IDENTITY));
    assert_eq!(decoded.encode(), scalar_from_u64(1));

    // x = 0 with the sign bit set ("negative zero") is accepted as x = 0.
    let mut negative_zero = scalar_from_u64(1);
    negative_zero[31] |= 0x80;
    let decoded = Point::decode_vartime(&negative_zero).expect("accepted like ring");
    assert!(decoded.ct_eq(&Point::IDENTITY));
    // y = -1 (p - 1) is the order-2 point (0, -1): also x = 0.
    let mut minus_one = [0xffu8; 32];
    minus_one[0] = 0xec;
    minus_one[31] = 0x7f;
    let order2 = Point::decode_vartime(&minus_one).expect("order-2 point");
    assert!(order2.add(&order2).ct_eq(&Point::IDENTITY));
}
