//! Scalar multiplication on P-256: the code of [`jacobian`] with the tables of the generator, or
//! the kernels for points.

use super::P256;
use super::table::{BASE_TABLE, GROUPS, ODD_TABLE, WIDTH};
use crate::nist::jacobian;
use crate::nist::point::Point;
use crate::zeroize;

// Miri does not run assembly.
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod x86_64;

/// Digits of the scalar of [`base`].
const DIGITS: usize = jacobian::digit_count(WIDTH, 4);

/// `k G` for a secret scalar, in constant time.
pub(super) fn base(scalar: &[u64; 4]) -> Point<P256, 4> {
    let _clear = zeroize::ClearStack::<4096>;
    #[cfg(all(
        feature = "asm",
        not(any(feature = "portable", miri)),
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    if let Some(kernels) = super::arith::x86_64::Bmi2::get() {
        return x86_64::base(kernels, scalar);
    }
    base_core(scalar)
}

#[inline(never)]
fn base_core(scalar: &[u64; 4]) -> Point<P256, 4> {
    jacobian::base::<_, 4, 8, WIDTH, DIGITS, 16>(&BASE_TABLE, GROUPS, scalar)
}

/// `k P` for a secret scalar and a point other than the identity, in constant time.
pub(super) fn point(point: &Point<P256, 4>, scalar: &[u64; 4]) -> Point<P256, 4> {
    #[cfg(all(
        feature = "asm",
        not(any(feature = "portable", miri)),
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    if let Some(kernels) = super::arith::x86_64::Bmi2::get() {
        return x86_64::point(kernels, point, scalar);
    }
    jacobian::point::<_, 4, 4, 64, 8>(point, scalar)
}

/// `u1 G + u2 q` for all public scalars and points. Variable time.
pub(super) fn double_vartime(u1: &[u64; 4], u2: &[u64; 4], q: &Point<P256, 4>) -> Point<P256, 4> {
    #[cfg(all(
        feature = "asm",
        not(any(feature = "portable", miri)),
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    if let Some(kernels) = super::arith::x86_64::Bmi2::get()
        && q.is_identity().bit() == 0
    {
        return x86_64::double_vartime(kernels, u1, u2, q);
    }
    jacobian::double_vartime::<_, 4, 8, 257>(&ODD_TABLE, u1, u2, q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nist::tests::encoding;
    use crate::test_util::TestRng;

    #[test]
    fn tables_hold_the_documented_multiples() {
        jacobian::tests::check_tables::<P256, 4, 8, 16>(&BASE_TABLE, WIDTH, GROUPS, &ODD_TABLE);
    }

    /// The tests of `jacobian` run the kernels for points where the processor has them.
    #[test]
    fn rust_code_and_kernels_agree() {
        let mut rng = TestRng::new(0x256);
        let mut q = Point::<P256, 4>::generator();
        for _ in 0..40 {
            let k = core::array::from_fn(|_| rng.next_u64());
            let l = core::array::from_fn(|_| rng.next_u64());
            q = q.double();
            assert_eq!(encoding(&base(&k)), encoding(&base_core(&k)));
            assert_eq!(
                encoding(&point(&q, &k)),
                encoding(&jacobian::point::<_, 4, 4, 64, 8>(&q, &k))
            );
            assert_eq!(
                encoding(&double_vartime(&k, &l, &q)),
                encoding(&jacobian::double_vartime::<_, 4, 8, 257>(
                    &ODD_TABLE, &k, &l, &q
                ))
            );
        }
    }
}
