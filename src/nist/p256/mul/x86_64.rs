//! The three multiplications of [`jacobian`] with the kernels for points, for processors with BMI2.
//!
//! The digits, the tables and the order of the additions are those of [`jacobian`], and with them the
//! proof there. What differs is that the sum stays in one place, where the kernels change it.

use super::{BASE_TABLE, DIGITS, GROUPS, ODD_TABLE, P256, WIDTH};
use crate::curve25519::field::Mask;
use crate::nist::field::Elem;
use crate::nist::jacobian::{self, magnitude_and_sign, signed_digits, wipe_digits, wnaf_vartime};
use crate::nist::p256::Base;
use crate::nist::p256::arith::x86_64::{ADDEND, Bmi2, R, SKIP, SUM, State};
use crate::nist::point::Point;
use crate::zeroize;

type Fe = Elem<Base, 4>;
type Affine = jacobian::Affine<P256, 4>;
type Addend = jacobian::Addend<P256, 4>;
type Jacobian = jacobian::Jacobian<P256, 4>;

/// The words of an [`Addend`]: `X Y Z Z^2 Z^3`.
type Words = [u64; 20];

/// A sum and the point that the next addition adds.
struct Accumulator {
    kernels: Bmi2,
    state: State,
}

impl Accumulator {
    /// The identity.
    #[inline(always)]
    fn new(kernels: Bmi2) -> Self {
        let mut this = Self {
            kernels,
            state: [0; 77],
        };
        this.set_sum(&Jacobian::IDENTITY);
        this
    }

    #[inline(always)]
    fn slot(&self, slot: usize) -> Fe {
        let words = &self.state[4 * slot..4 * slot + 4];
        Fe::from_mont_limbs([words[0], words[1], words[2], words[3]])
    }

    #[inline(always)]
    fn set_slot(&mut self, slot: usize, value: &Fe) {
        self.state[4 * slot..4 * slot + 4].copy_from_slice(&value.mont_limbs());
    }

    #[inline(always)]
    fn sum(&self) -> Jacobian {
        Jacobian {
            x: self.slot(SUM),
            y: self.slot(SUM + 1),
            z: self.slot(SUM + 2),
        }
    }

    #[inline(always)]
    fn set_sum(&mut self, sum: &Jacobian) {
        self.set_slot(SUM, &sum.x);
        self.set_slot(SUM + 1, &sum.y);
        self.set_slot(SUM + 2, &sum.z);
    }

    /// The words of the point to add.
    #[inline(always)]
    fn addend(&mut self) -> &mut [u64] {
        &mut self.state[4 * ADDEND..4 * ADDEND + 20]
    }

    #[inline(always)]
    fn set_addend_affine(&mut self, point: &Affine) {
        self.set_slot(ADDEND, &point.x);
        self.set_slot(ADDEND + 1, &point.y);
        self.set_slot(ADDEND + 2, &Fe::ONE);
    }

    /// Negates the point to add under a mask.
    #[inline(always)]
    fn negate_addend_if(&mut self, choice: Mask) {
        let y = self.slot(ADDEND + 1);
        self.set_slot(ADDEND + 1, &y.select(&y.neg(), choice));
    }

    #[inline(always)]
    fn double(&mut self) {
        self.kernels.double(&mut self.state);
    }

    /// Wrong for equal points.
    #[inline(always)]
    fn add_affine(&mut self) {
        self.kernels.add_affine(&mut self.state);
    }

    /// Wrong for equal points.
    #[inline(always)]
    fn add(&mut self) {
        self.kernels.add(&mut self.state);
    }

    /// Corrects the last addition if it was of equal points: `X Y Z` is 0 then. Variable time.
    #[inline(always)]
    fn double_if_equal_vartime(&mut self) {
        if self.slot(SUM + 2).is_zero().bit() == 1 && self.slot(R).is_zero().bit() == 1 {
            self.set_sum(&Jacobian {
                x: self.slot(ADDEND),
                y: self.slot(ADDEND + 1),
                z: self.slot(ADDEND + 2),
            });
            self.double();
        }
    }

    fn zeroize(&mut self) {
        zeroize::u64s(&mut self.state);
    }
}

fn words(point: Jacobian) -> Words {
    let Addend { point, zz, zzz } = Addend::new(point);
    let mut words = [0; 20];
    for (out, value) in words
        .as_chunks_mut()
        .0
        .iter_mut()
        .zip([&point.x, &point.y, &point.z, &zz, &zzz])
    {
        *out = value.mont_limbs();
    }
    words
}

/// [`jacobian::base`].
#[inline(never)]
pub(super) fn base(kernels: Bmi2, scalar: &[u64; 4]) -> Point<P256, 4> {
    let mut digits = [0i8; DIGITS];
    let negated = signed_digits::<P256, 4, WIDTH, DIGITS>(scalar, &mut digits);
    let mut sum = Accumulator::new(kernels);
    sum.set_slot(ADDEND + 2, &Fe::ONE);
    for group in (0..GROUPS).rev() {
        if group + 1 < GROUPS {
            for _ in 0..WIDTH {
                sum.double();
            }
        }
        for (row, digit) in BASE_TABLE
            .iter()
            .zip(digits.iter().skip(group).step_by(GROUPS))
        {
            let (magnitude, negative) = magnitude_and_sign(*digit);
            let mut entry = [0u64; 8];
            for (i, candidate) in row.iter().enumerate() {
                let wanted = Mask::eq_u64(magnitude, i as u64 + 1);
                for (word, other) in entry.iter_mut().zip(candidate) {
                    *word |= other & wanted.0;
                }
            }
            sum.addend()[..8].copy_from_slice(&entry);
            sum.negate_addend_if(negative);
            sum.state[SKIP] = Mask::eq_u64(magnitude, 0).0;
            sum.add_affine();
        }
    }
    wipe_digits(&mut digits);
    let result = sum.sum().negate_if(negated).to_point();
    sum.zeroize();
    result
}

/// [`jacobian::point`].
#[inline(never)]
pub(super) fn point(kernels: Bmi2, point: &Point<P256, 4>, scalar: &[u64; 4]) -> Point<P256, 4> {
    let mut digits = [0i8; 64];
    let negated = signed_digits::<P256, 4, 4, 64>(scalar, &mut digits);
    let mut sum = Accumulator::new(kernels);
    // table[i] = (i + 1) P.
    let mut table = [words(Jacobian::from_point(point)); 8];
    for i in 1..8 {
        if i % 2 == 1 {
            sum.state[..12].copy_from_slice(&table[i / 2][..12]);
            sum.double();
        } else {
            sum.state[..12].copy_from_slice(&table[i - 1][..12]);
            sum.addend().copy_from_slice(&table[0]);
            sum.add();
        }
        table[i] = words(sum.sum());
    }
    sum.set_sum(&Jacobian::IDENTITY);
    for (place, digit) in digits.iter().enumerate().rev() {
        if place != 63 {
            for _ in 0..4 {
                sum.double();
            }
        }
        let (magnitude, negative) = magnitude_and_sign(*digit);
        let mut entry = [0u64; 20];
        for (i, candidate) in table.iter().enumerate() {
            let wanted = Mask::eq_u64(magnitude, i as u64 + 1);
            for (word, other) in entry.iter_mut().zip(candidate) {
                *word |= other & wanted.0;
            }
        }
        sum.addend().copy_from_slice(&entry);
        sum.negate_addend_if(negative);
        sum.state[SKIP] = Mask::eq_u64(magnitude, 0).0;
        sum.add();
        zeroize::u64s(&mut entry);
    }
    wipe_digits(&mut digits);
    for entry in &mut table {
        zeroize::u64s(entry);
    }
    let result = sum.sum().negate_if(negated).to_point();
    sum.zeroize();
    result
}

/// [`jacobian::double_vartime`], for `q` other than the identity. Variable time.
#[inline(never)]
pub(super) fn double_vartime(
    kernels: Bmi2,
    u1: &[u64; 4],
    u2: &[u64; 4],
    q: &Point<P256, 4>,
) -> Point<P256, 4> {
    let digits1 = wnaf_vartime::<4, 257, 7>(u1);
    let digits2 = wnaf_vartime::<4, 257, 5>(u2);
    let mut sum = Accumulator::new(kernels);
    // q, 3 q, ..., 15 q. No addition here is of equal or opposite points: the order is large.
    let q = Jacobian::from_point(q);
    let mut table = [words(q); 8];
    sum.set_sum(&q);
    sum.double();
    let twice = words(sum.sum());
    sum.set_sum(&q);
    sum.addend().copy_from_slice(&twice);
    for entry in &mut table[1..] {
        sum.add();
        *entry = words(sum.sum());
    }
    sum.set_sum(&Jacobian::IDENTITY);
    let mut started = false;
    for (digit1, digit2) in digits1.iter().zip(&digits2).rev() {
        if started {
            sum.double();
        }
        if *digit1 != 0 {
            let mut addend = Affine::from_table(&ODD_TABLE[usize::from(digit1.unsigned_abs() / 2)]);
            if *digit1 < 0 {
                addend.y = addend.y.neg();
            }
            sum.set_addend_affine(&addend);
            sum.add_affine();
            sum.double_if_equal_vartime();
            started = true;
        }
        if *digit2 != 0 {
            sum.addend()
                .copy_from_slice(&table[usize::from(digit2.unsigned_abs() / 2)]);
            if *digit2 < 0 {
                let y = sum.slot(ADDEND + 1);
                sum.set_slot(ADDEND + 1, &y.neg());
            }
            sum.add();
            sum.double_if_equal_vartime();
            started = true;
        }
    }
    sum.sum().to_point()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nist::field::reduce_once;
    use crate::nist::p256::FieldParams;
    use crate::test_util::TestRng;

    /// The kernels are polynomials in the coordinates, so they equal the Rust code for all values
    /// below `p`, not only for points of the curve.
    #[test]
    fn kernels_match_rust_code() {
        let Some(kernels) = Bmi2::get() else {
            // Not `println`, which a test that passes does not show.
            let _ = std::io::Write::write_all(
                &mut std::io::stderr(),
                b"NOT TESTED: the P-256 kernels for points, this processor has no BMI2\n",
            );
            return;
        };
        let mut rng = TestRng::new(0x9e0);
        let mut value = || {
            let limbs = core::array::from_fn(|_| match rng.below(4) {
                0 => 0,
                1 => u64::MAX,
                _ => rng.next_u64(),
            });
            Fe::from_mont_limbs(reduce_once(&limbs, 0, &Base::MODULUS.m))
        };
        let coordinates = |point: &Jacobian| [point.x, point.y, point.z].map(|v| v.mont_limbs());
        for turn in 0..20_000 {
            let mut this = Accumulator::new(kernels);
            let mut point = || Jacobian {
                x: value(),
                y: value(),
                z: value(),
            };
            let (mut a, b) = (point(), point());
            if turn % 16 == 0 {
                a.z = Fe::ZERO;
            }
            let skip = turn % 5 == 0;
            this.state[SKIP] = if skip { 1 << (turn % 64) } else { 0 };
            let expected = |sum: Jacobian, addend: Jacobian| {
                coordinates(&if skip {
                    a
                } else if a.is_identity().bit() == 1 {
                    addend
                } else {
                    sum
                })
            };

            this.set_sum(&a);
            this.double();
            assert_eq!(coordinates(&this.sum()), coordinates(&a.double()));

            let affine = Affine { x: b.x, y: b.y };
            this.set_sum(&a);
            this.set_addend_affine(&affine);
            this.add_affine();
            let sum = expected(a.add_affine(&affine), Jacobian::from_affine(&affine));
            assert_eq!(coordinates(&this.sum()), sum);
            let (_, r) = a.differences_affine(&affine);
            assert_eq!(this.slot(R).mont_limbs(), r.mont_limbs());

            this.set_sum(&a);
            this.addend().copy_from_slice(&words(b));
            this.add();
            let sum = expected(a.add(&Addend::new(b)), b);
            assert_eq!(coordinates(&this.sum()), sum);
            let (_, _, _, r) = a.differences(&Addend::new(b));
            assert_eq!(this.slot(R).mont_limbs(), r.mont_limbs());
            assert_eq!(*this.addend(), words(b));
        }
    }
}
