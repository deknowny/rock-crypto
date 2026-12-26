//! NIST P-384 (secp384r1) parameters, FIPS 186-5 / SEC 2.
//!
//! Limbs are little-endian `u64`; `scripts/gen_nist_vectors.py --constants`
//! prints them and checks that `G` is on the curve and `n G = O`.

use super::divsteps;
use super::field::{Elem, FieldParams, Modulus};
use super::jacobian;
use super::point::{Curve, Point};

mod arith;
mod table;
use table::{BASE_TABLE, GROUPS, ODD_TABLE, WIDTH};

/// The P-384 curve marker.
#[derive(Clone, Copy)]
pub(crate) struct P384;

/// Base field `p = 2^384 - 2^128 - 2^96 + 2^32 - 1`.
#[derive(Clone, Copy)]
pub(crate) struct Base;

/// Scalar field: the group order `n`.
#[derive(Clone, Copy)]
pub(crate) struct Scalar;

impl FieldParams<6> for Base {
    const MODULUS: Modulus<6> = Modulus::new([
        0x00000000ffffffff,
        0xffffffff00000000,
        0xfffffffffffffffe,
        0xffffffffffffffff,
        0xffffffffffffffff,
        0xffffffffffffffff,
    ]);

    #[inline(always)]
    fn mont_mul(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
        arith::mul(a, b)
    }

    #[inline(always)]
    fn mont_square(a: &[u64; 6]) -> [u64; 6] {
        arith::square(a)
    }

    fn invert(x: &Elem<Self, 6>) -> Elem<Self, 6> {
        divsteps::invert::<Self, 6, 7>(x)
    }
}

impl FieldParams<6> for Scalar {
    const MODULUS: Modulus<6> = Modulus::new([
        0xecec196accc52973,
        0x581a0db248b0a77a,
        0xc7634d81f4372ddf,
        0xffffffffffffffff,
        0xffffffffffffffff,
        0xffffffffffffffff,
    ]);

    fn invert(x: &Elem<Self, 6>) -> Elem<Self, 6> {
        divsteps::invert::<Self, 6, 7>(x)
    }
}

impl Curve<6> for P384 {
    type F = Base;
    type S = Scalar;
    const B: Elem<Base, 6> = Elem::from_canonical_limbs([
        0x2a85c8edd3ec2aef,
        0xc656398d8a2ed19d,
        0x0314088f5013875a,
        0x181d9c6efe814112,
        0x988e056be3f82d19,
        0xb3312fa7e23ee7e4,
    ]);
    #[cfg(test)]
    const GX: Elem<Base, 6> = Elem::from_canonical_limbs([
        0x3a545e3872760ab7,
        0x5502f25dbf55296c,
        0x59f741e082542a38,
        0x6e1d3b628ba79b98,
        0x8eb1c71ef320ad74,
        0xaa87ca22be8b0537,
    ]);
    #[cfg(test)]
    const GY: Elem<Base, 6> = Elem::from_canonical_limbs([
        0x7a431d7c90ea0e5f,
        0x0a60b1ce1d7e819d,
        0xe9da3113b5f0b8c0,
        0xf8f41dbd289a147c,
        0x5d9e98bf9292dc29,
        0x3617de4a96262c6f,
    ]);

    fn mul_ct(point: &Point<Self, 6>, scalar: &[u64; 6]) -> Point<Self, 6> {
        jacobian::point::<_, 6, 5, 77, 16>(point, scalar)
    }

    fn mul_base_ct(scalar: &[u64; 6]) -> Point<Self, 6> {
        jacobian::base::<_, 6, 12, WIDTH, { jacobian::digit_count(WIDTH, 6) }, 16>(
            &BASE_TABLE,
            GROUPS,
            scalar,
        )
    }

    fn double_mul_vartime(u1: &[u64; 6], u2: &[u64; 6], q: &Point<Self, 6>) -> Point<Self, 6> {
        jacobian::double_vartime::<_, 6, 12, 385>(&ODD_TABLE, u1, u2, q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_hold_the_documented_multiples() {
        jacobian::tests::check_tables::<P384, 6, 12, 16>(&BASE_TABLE, WIDTH, GROUPS, &ODD_TABLE);
    }
}
