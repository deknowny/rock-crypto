//! NIST P-256 (secp256r1) parameters, FIPS 186-5 / SEC 2.
//!
//! Limbs are little-endian `u64`; `scripts/gen_nist_vectors.py --constants`
//! prints them and checks that `G` is on the curve and `n G = O`.

use super::divsteps;
use super::field::{Elem, FieldParams, Modulus};
use super::point::{Curve, Point};

mod arith;
mod mul;
mod table;

/// The P-256 curve marker.
#[derive(Clone, Copy)]
pub(crate) struct P256;

/// Base field `p = 2^256 - 2^224 + 2^192 + 2^96 - 1`.
#[derive(Clone, Copy)]
pub(crate) struct Base;

/// Scalar field: the group order `n`.
#[derive(Clone, Copy)]
pub(crate) struct Scalar;

impl FieldParams<4> for Base {
    const MODULUS: Modulus<4> = Modulus::new([
        0xffffffffffffffff,
        0x00000000ffffffff,
        0x0000000000000000,
        0xffffffff00000001,
    ]);

    #[inline(always)]
    fn mont_mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        arith::mul_base(a, b)
    }

    #[inline(always)]
    fn mont_square(a: &[u64; 4]) -> [u64; 4] {
        arith::square_base(a)
    }

    #[inline(always)]
    fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        arith::add_base(a, b)
    }

    #[inline(always)]
    fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        arith::sub_base(a, b)
    }

    fn invert(x: &Elem<Self, 4>) -> Elem<Self, 4> {
        divsteps::invert::<Self, false>(x)
    }
}

impl FieldParams<4> for Scalar {
    const MODULUS: Modulus<4> = Modulus::new([
        0xf3b9cac2fc632551,
        0xbce6faada7179e84,
        0xffffffffffffffff,
        0xffffffff00000000,
    ]);

    #[inline(always)]
    fn mont_mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        arith::mul_scalar(a, b)
    }

    #[inline(always)]
    fn mont_square(a: &[u64; 4]) -> [u64; 4] {
        arith::square_scalar(a)
    }

    fn invert(x: &Elem<Self, 4>) -> Elem<Self, 4> {
        divsteps::invert::<Self, false>(x)
    }

    fn invert_vartime(x: &Elem<Self, 4>) -> Elem<Self, 4> {
        divsteps::invert::<Self, true>(x)
    }
}

impl Curve<4> for P256 {
    type F = Base;
    type S = Scalar;
    const B: Elem<Base, 4> = Elem::from_canonical_limbs([
        0x3bce3c3e27d2604b,
        0x651d06b0cc53b0f6,
        0xb3ebbd55769886bc,
        0x5ac635d8aa3a93e7,
    ]);
    const GX: Elem<Base, 4> = Elem::from_canonical_limbs([
        0xf4a13945d898c296,
        0x77037d812deb33a0,
        0xf8bce6e563a440f2,
        0x6b17d1f2e12c4247,
    ]);
    const GY: Elem<Base, 4> = Elem::from_canonical_limbs([
        0xcbb6406837bf51f5,
        0x2bce33576b315ece,
        0x8ee7eb4a7c0f9e16,
        0x4fe342e2fe1a7f9b,
    ]);

    fn mul_ct(point: &Point<Self, 4>, scalar: &[u64; 4]) -> Point<Self, 4> {
        mul::point(point, scalar)
    }

    fn mul_base_ct(scalar: &[u64; 4]) -> Point<Self, 4> {
        mul::base(scalar)
    }

    fn double_mul_vartime(u1: &[u64; 4], u2: &[u64; 4], q: &Point<Self, 4>) -> Point<Self, 4> {
        mul::double_vartime(u1, u2, q)
    }
}
