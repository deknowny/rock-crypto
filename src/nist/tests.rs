//! Group-law and scalar-multiplication tests shared by P-256 and P-384.

use std::{vec, vec::Vec};

use super::field::{Elem, FieldParams};
use super::p256::P256;
use super::p384::P384;
use super::point::{Curve, Point, PointError};
use crate::test_util::{TestRng, read_data, records};

/// Big-endian bytes (exactly `8 N`) to little-endian limbs.
fn limbs<const N: usize>(bytes: &[u8]) -> [u64; N] {
    assert_eq!(bytes.len(), 8 * N);
    let mut out = [0u64; N];
    for (i, limb) in out.iter_mut().enumerate() {
        let start = 8 * (N - 1 - i);
        *limb = u64::from_be_bytes(bytes[start..start + 8].try_into().unwrap());
    }
    out
}

/// Uncompressed encoding, or `None` for the identity.
pub(super) fn encoding<C: Curve<N>, const N: usize>(point: &Point<C, N>) -> Option<Vec<u8>> {
    if point.is_identity().bit() == 1 {
        return None;
    }
    let mut out = vec![0u8; Point::<C, N>::UNCOMPRESSED_LEN];
    point.write_uncompressed(&mut out);
    Some(out)
}

/// The group order `n` as little-endian limbs.
fn order<C: Curve<N>, const N: usize>() -> [u64; N] {
    <C::S as FieldParams<N>>::MODULUS.m
}

/// Checks `nist_point_tests.txt` (Python affine arithmetic): `K G` through
/// the constant-time path, the variable-time double multiplication with
/// either scalar zero, and the generic `mul_ct` on the generator.
fn check_point_vectors<C: Curve<N>, const N: usize>(name: &str) -> usize {
    let text = read_data("nist_point_tests.txt");
    let mut count = 0;
    let zero = [0u64; N];
    let g = Point::<C, N>::generator();
    for record in records(&text) {
        if record.get("Curve") != Some(name) {
            continue;
        }
        let k = limbs::<N>(&record.bytes("K"));
        let mut expected = vec![0x04];
        expected.extend(record.bytes("X"));
        expected.extend(record.bytes("Y"));
        let expected = Some(expected);
        assert_eq!(
            encoding(&Point::<C, N>::mul_base_ct(&k)),
            expected,
            "{name}"
        );
        assert_eq!(encoding(&g.mul_ct(&k)), expected, "{name}");
        assert_eq!(
            encoding(&Point::<C, N>::double_mul_vartime(&k, &zero, &g)),
            expected
        );
        assert_eq!(
            encoding(&Point::<C, N>::double_mul_vartime(&zero, &k, &g)),
            expected
        );
        count += 1;
    }
    count
}

#[test]
fn scalar_mult_vectors() {
    // 12 edge scalars (1..4, 15..17, n-1, n-2, n-3, (n-1)/2, (n+1)/2),
    // 5 powers of two, 24 random per curve.
    assert_eq!(check_point_vectors::<P256, 4>("P-256"), 41);
    assert_eq!(check_point_vectors::<P384, 6>("P-384"), 41);
}

/// Complete formulas: identity, doubling through `add`, inverse points and
/// `n G = O` all go through the same code without special cases.
fn check_group_laws<C: Curve<N>, const N: usize>(seed: u64) {
    let identity = Point::<C, N>::IDENTITY;
    let g = Point::<C, N>::generator();
    assert_eq!(identity.add(&identity).is_identity().bit(), 1);
    assert_eq!(identity.double().is_identity().bit(), 1);
    assert_eq!(encoding(&g.add(&identity)), encoding(&g));
    assert_eq!(encoding(&identity.add(&g)), encoding(&g));
    assert_eq!(g.add(&g.neg()).is_identity().bit(), 1);

    let n = order::<C, N>();
    let mut n_minus_1 = n;
    n_minus_1[0] -= 1;
    assert_eq!(encoding(&g.mul_ct(&n_minus_1)), encoding(&g.neg()));
    assert_eq!(g.mul_ct(&[0u64; N]).is_identity().bit(), 1);
    // n G = O through both the constant-time and the variable-time paths.
    assert_eq!(g.mul_ct(&n).is_identity().bit(), 1);
    assert_eq!(
        Point::<C, N>::double_mul_vartime(&n, &[0u64; N], &g)
            .is_identity()
            .bit(),
        1
    );
    // u1 G + u2 G with u1 + u2 = n cancels (the Shamir intermediate edge).
    let mut one = [0u64; N];
    one[0] = 1;
    assert_eq!(
        Point::<C, N>::double_mul_vartime(&one, &n_minus_1, &g)
            .is_identity()
            .bit(),
        1
    );

    let mut rng = TestRng::new(seed);
    for _ in 0..8 {
        let mut k = [0u64; N];
        for limb in k.iter_mut() {
            *limb = rng.next_u64();
        }
        k[N - 1] >>= 1; // stay below n
        let p = g.mul_ct(&k);
        assert_eq!(encoding(&p.double()), encoding(&p.add(&p)));
        assert_eq!(encoding(&p.add(&g)), encoding(&g.add(&p)));
        // (k + 1) G = k G + G, through the double multiplication.
        assert_eq!(
            encoding(&Point::<C, N>::double_mul_vartime(&one, &k, &g)),
            encoding(&p.add(&g))
        );
        // Encoding round trip through strict decoding.
        let bytes = encoding(&p).unwrap();
        let decoded = Point::<C, N>::from_uncompressed(&bytes).unwrap();
        assert_eq!(encoding(&decoded), Some(bytes));
    }
}

#[test]
fn group_laws() {
    check_group_laws::<P256, 4>(0x256);
    check_group_laws::<P384, 6>(0x384);
}

/// SEC 1 decoding rejects every malformed or off-curve encoding.
fn check_decoding_rejects<C: Curve<N>, const N: usize>() {
    let len = 8 * N;
    let mut good = vec![0u8; Point::<C, N>::UNCOMPRESSED_LEN];
    Point::<C, N>::generator().write_uncompressed(&mut good);
    assert!(Point::<C, N>::from_uncompressed(&good).is_ok());

    let reject = |bytes: &[u8], expected: PointError| {
        assert_eq!(
            Point::<C, N>::from_uncompressed(bytes).err(),
            Some(expected),
            "{bytes:02x?}"
        );
    };
    // Lengths: empty, identity `00`, lone tags, truncated, extended,
    // compressed-length.
    reject(&[], PointError::Encoding);
    reject(&[0x00], PointError::Encoding);
    reject(&[0x04], PointError::Encoding);
    reject(&good[..good.len() - 1], PointError::Encoding);
    let mut extended = good.clone();
    extended.push(0);
    reject(&extended, PointError::Encoding);
    reject(&good[..1 + len], PointError::Encoding);
    // Wrong tags on a full-length encoding.
    for tag in [0x00u8, 0x02, 0x03, 0x05, 0x06, 0x07, 0xff] {
        let mut bad = good.clone();
        bad[0] = tag;
        reject(&bad, PointError::Encoding);
    }
    // Off-curve: y + 1.
    let mut off = good.clone();
    let last = off.len() - 1;
    off[last] ^= 1;
    reject(&off, PointError::NotOnCurve);
    // All-zero coordinates (not on the curve since b != 0).
    let mut zeros = vec![0u8; good.len()];
    zeros[0] = 0x04;
    reject(&zeros, PointError::NotOnCurve);
    // Non-canonical coordinates: x = p, y = p and x = 2^(64N) - 1.
    let p_bytes: Vec<u8> = <C::F as FieldParams<N>>::MODULUS
        .m
        .iter()
        .rev()
        .flat_map(|limb| limb.to_be_bytes())
        .collect();
    let mut x_is_p = good.clone();
    x_is_p[1..1 + len].copy_from_slice(&p_bytes);
    reject(&x_is_p, PointError::NotOnCurve);
    let mut y_is_p = good.clone();
    y_is_p[1 + len..].copy_from_slice(&p_bytes);
    reject(&y_is_p, PointError::NotOnCurve);
    let mut x_max = good.clone();
    x_max[1..1 + len].fill(0xff);
    reject(&x_max, PointError::NotOnCurve);
    // -G (y replaced by p - y) is on the curve and must decode.
    let mut neg = vec![0u8; good.len()];
    Point::<C, N>::generator()
        .neg()
        .write_uncompressed(&mut neg);
    assert!(Point::<C, N>::from_uncompressed(&neg).is_ok());
}

#[test]
fn sec1_decoding_rejects_malformed_points() {
    check_decoding_rejects::<P256, 4>();
    check_decoding_rejects::<P384, 6>();
}

#[test]
fn curve_constants_are_consistent() {
    // b and G decode back to the FIPS 186-5 values through the Montgomery
    // conversion (catches a wrong R^2 or limb order).
    let mut b = [0u8; 32];
    <P256 as Curve<4>>::B.write_be_bytes(&mut b);
    assert_eq!(
        b.to_vec(),
        crate::test_util::hex("5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b")
    );
    let mut gx = [0u8; 48];
    <P384 as Curve<6>>::GX.write_be_bytes(&mut gx);
    assert_eq!(
        gx.to_vec(),
        crate::test_util::hex(
            "aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7"
        )
    );
    // Elem::BYTES matches the curve sizes.
    assert_eq!(Elem::<<P256 as Curve<4>>::F, 4>::BYTES, 32);
    assert_eq!(Elem::<<P384 as Curve<6>>::F, 6>::BYTES, 48);
}

/// The Jacobian/wNAF double multiplication equals the constant-time complete-formula path
/// on random full-width scalars and points, including `q = G` with equal scalars (the
/// accumulator meets equal operands, exercising the add-to-double branch) and `q = -G`.
fn check_double_mul_differential<C: Curve<N>, const N: usize>(seed: u64) {
    let g = Point::<C, N>::generator();
    let mut rng = TestRng::new(seed);
    let random_scalar = |rng: &mut TestRng| {
        let mut k = [0u64; N];
        for limb in k.iter_mut() {
            *limb = rng.next_u64();
        }
        k[N - 1] >>= 1;
        k
    };
    for round in 0..24 {
        let u1 = random_scalar(&mut rng);
        let u2 = if round % 4 == 0 {
            u1
        } else {
            random_scalar(&mut rng)
        };
        let q = match round % 4 {
            0 => g,
            1 => g.neg(),
            _ => g.mul_ct(&random_scalar(&mut rng)),
        };
        let expected = g.mul_ct(&u1).add(&q.mul_ct(&u2));
        let fast = Point::<C, N>::double_mul_vartime(&u1, &u2, &q);
        assert_eq!(encoding(&fast), encoding(&expected), "round {round}");
    }
}

#[test]
fn double_mul_matches_constant_time_path() {
    check_double_mul_differential::<P256, 4>(0x2560);
    check_double_mul_differential::<P384, 6>(0x3840);
}
