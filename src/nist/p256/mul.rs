//! Scalar multiplication on P-256: a precomputed table for the generator, and Jacobian
//! coordinates `x = X / Z^2`, `y = Y / Z^3` for all three operations.
//!
//! The additions here are the usual ones (Cohen, Miyaji and Ono, "Efficient elliptic curve
//! exponentiation using mixed coordinates", 1998). They are wrong when an operand is the identity or when
//! the operands have the same `x`, that is, for `A + A` and `A + (-A)`. (Doubling has no such case:
//! the identity, `Z = 0`, gives `Z = 0` again, and the group order is odd.) This is why
//! [`base`] and [`point`], whose scalar is secret, never meet the second case:
//!
//! 1. The scalar becomes `D` digits `d[i]` of radix `2^w` with `|d[i]| <= 2^(w - 1)`, the last one
//!    at least 0 and `d[D - 1] 2^(w (D - 1)) <= 2^255`, [`signed_digits`]. [`point`] has `w = 4`,
//!    [`base`] `w = WIDTH`; both have `w >= 4`.
//! 2. Every addition is `A + d[j] 2^(w j) P`, after multiplying both by a power of 2, where `d[j]`
//!    is not zero and `A` is the sum of `d[i] 2^(w i) P` over some other places `i`. `P` has the
//!    prime order `n`. So the operands have the same `x` only if `n` divides
//!    `S = sum of c[i] 2^(w i)`, with `c[j] = d[j]` or `-d[j]`, and `c[i] = d[i]` or 0 elsewhere.
//! 3. `S` is not 0: let `m` be the lowest place with `c[m] != 0`. All other terms are multiples of
//!    `2^(w (m + 1))`, but `c[m] 2^(w m)` is not, because `0 < |c[m]| <= 2^(w - 1) < 2^w`.
//! 4. `|S| <= 2^(w - 1) (2^(w (D - 1)) - 1) / (2^w - 1) + 2^255 < (8 / 15 + 1) 2^255
//!    < 0.77 * 2^256 < n`. So `n` does not divide `S`.
//!
//! The same argument without `d[j]` shows that `A` is the identity only if all its digits are 0.
//! That case and `d[j] = 0` do occur; the sum is then replaced under a mask, in constant time.

use super::table::{BASE_TABLE, GROUPS, ODD_TABLE, WIDTH};
use super::{Base, P256, Scalar};
use crate::curve25519::field::Mask;
use crate::nist::field::{Elem, FieldParams, reduce_once, sub_mod};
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

type Fe = Elem<Base, 4>;

/// A point other than the identity.
#[derive(Clone, Copy)]
struct Affine {
    x: Fe,
    y: Fe,
}

impl Affine {
    const fn from_table(entry: &[u64; 8]) -> Self {
        let [x0, x1, x2, x3, y0, y1, y2, y3] = *entry;
        Self {
            x: Fe::from_mont_limbs([x0, x1, x2, x3]),
            y: Fe::from_mont_limbs([y0, y1, y2, y3]),
        }
    }
}

/// A point to add many times: with `Z^2` and `Z^3`, which every addition needs.
#[derive(Clone, Copy)]
struct Addend {
    point: Jacobian,
    zz: Fe,
    zzz: Fe,
}

impl Addend {
    /// All words 0.
    const EMPTY: Self = Self {
        point: Jacobian {
            x: Fe::ZERO,
            y: Fe::ZERO,
            z: Fe::ZERO,
        },
        zz: Fe::ZERO,
        zzz: Fe::ZERO,
    };

    fn new(point: Jacobian) -> Self {
        let zz = point.z.square();
        let zzz = zz.mul(&point.z);
        Self { point, zz, zzz }
    }

    fn select(&self, rhs: &Self, choice: Mask) -> Self {
        Self {
            point: self.point.select(&rhs.point, choice),
            zz: self.zz.select(&rhs.zz, choice),
            zzz: self.zzz.select(&rhs.zzz, choice),
        }
    }

    fn zeroize(&mut self) {
        self.point.zeroize();
        self.zz.zeroize();
        self.zzz.zeroize();
    }
}

/// A point in Jacobian coordinates; the identity has `Z = 0` and `Y != 0`.
#[derive(Clone, Copy)]
struct Jacobian {
    x: Fe,
    y: Fe,
    z: Fe,
}

impl Jacobian {
    const IDENTITY: Self = Self {
        x: Fe::ONE,
        y: Fe::ONE,
        z: Fe::ZERO,
    };

    fn from_affine(point: &Affine) -> Self {
        Self {
            x: point.x,
            y: point.y,
            z: Fe::ONE,
        }
    }

    fn from_point(point: &Point<P256, 4>) -> Self {
        let (x, y, z) = point.to_jacobian();
        Self { x, y, z }
    }

    fn to_point(self) -> Point<P256, 4> {
        Point::from_jacobian(&self.x, &self.y, &self.z)
    }

    fn is_identity(&self) -> Mask {
        self.z.is_zero()
    }

    fn select(&self, rhs: &Self, choice: Mask) -> Self {
        Self {
            x: self.x.select(&rhs.x, choice),
            y: self.y.select(&rhs.y, choice),
            z: self.z.select(&rhs.z, choice),
        }
    }

    fn negate_if(&self, choice: Mask) -> Self {
        Self {
            x: self.x,
            y: self.y.select(&self.y.neg(), choice),
            z: self.z,
        }
    }

    fn zeroize(&mut self) {
        self.x.zeroize();
        self.y.zeroize();
        self.z.zeroize();
    }

    /// `2 self`, for every point: 4 multiplications and 4 squarings.
    ///
    /// The usual formulas with `Z3 = Y Z` instead of `2 Y Z`, so with `X3` and `Y3` divided by 4 and
    /// 8, which takes fewer additions: `M = 3 (X - Z^2) (X + Z^2) / 2` since `a = -3`, `S = X Y^2`,
    /// `X3 = M^2 - 2S`, `Y3 = M (S - X3) - Y^4`.
    fn double(&self) -> Self {
        let zz = self.z.square();
        let t = self.x.sub(&zz).mul(&self.x.add(&zz));
        let m = t.half().add(&t);
        let yy = self.y.square();
        let s = yy.mul(&self.x);
        let x = m.square().sub(&s).sub(&s);
        let y = m.mul(&s.sub(&x)).sub(&yy.square());
        Self {
            x,
            y,
            z: self.y.mul(&self.z),
        }
    }

    /// The rest of an addition from `U1 = x1 (Z1 Z2)^2`, `S1 = y1 (Z1 Z2)^3`,
    /// `H = U2 - U1`, `R = S2 - S1` and `Z = Z1 Z2`: 5 multiplications and 2 squarings.
    ///
    /// `X3 = R^2 - H^3 - 2 U1 H^2`, `Y3 = R (U1 H^2 - X3) - S1 H^3`, `Z3 = Z H`.
    #[inline(always)]
    fn finish_add(u1: &Fe, s1: &Fe, h: &Fe, r: &Fe, z: &Fe) -> Self {
        let hh = h.square();
        let hhh = hh.mul(h);
        let v = hh.mul(u1);
        let x = r.square().sub(&hhh).sub(&v).sub(&v);
        let y = r.mul(&v.sub(&x)).sub(&hhh.mul(s1));
        Self { x, y, z: z.mul(h) }
    }

    /// `H` and `R` of `self + rhs`, 3 multiplications and 1 squaring.
    #[inline(always)]
    fn differences_affine(&self, rhs: &Affine) -> (Fe, Fe) {
        let zz = self.z.square();
        let u2 = rhs.x.mul(&zz);
        let s2 = rhs.y.mul(&self.z.mul(&zz));
        (u2.sub(&self.x), s2.sub(&self.y))
    }

    /// `self + rhs`, wrong if `self` is the identity, `rhs` or `-rhs`.
    fn add_affine(&self, rhs: &Affine) -> Self {
        let (h, r) = self.differences_affine(rhs);
        Self::finish_add(&self.x, &self.y, &h, &r, &self.z)
    }

    /// `U1`, `S1`, `H` and `R` of `self + rhs`, 5 multiplications and 1 squaring.
    #[inline(always)]
    fn differences(&self, rhs: &Addend) -> (Fe, Fe, Fe, Fe) {
        let zz1 = self.z.square();
        let u1 = self.x.mul(&rhs.zz);
        let u2 = rhs.point.x.mul(&zz1);
        let s1 = self.y.mul(&rhs.zzz);
        let s2 = rhs.point.y.mul(&self.z.mul(&zz1));
        (u1, s1, u2.sub(&u1), s2.sub(&s1))
    }

    /// `self + rhs`, wrong if one of them is the identity or `self` is `rhs` or `-rhs`.
    fn add(&self, rhs: &Addend) -> Self {
        let (u1, s1, h, r) = self.differences(rhs);
        Self::finish_add(&u1, &s1, &h, &r, &self.z.mul(&rhs.point.z))
    }

    /// `self + rhs` for all points. Branches on them: public inputs only.
    fn add_affine_vartime(&self, rhs: &Affine) -> Self {
        if self.is_identity().bit() == 1 {
            return Self::from_affine(rhs);
        }
        let (h, r) = self.differences_affine(rhs);
        if h.is_zero().bit() == 1 {
            return self.same_x_vartime(&r);
        }
        Self::finish_add(&self.x, &self.y, &h, &r, &self.z)
    }

    /// `self + rhs` for all points. Branches on them: public inputs only.
    fn add_vartime(&self, rhs: &Addend) -> Self {
        if rhs.point.is_identity().bit() == 1 {
            return *self;
        }
        if self.is_identity().bit() == 1 {
            return rhs.point;
        }
        let (u1, s1, h, r) = self.differences(rhs);
        if h.is_zero().bit() == 1 {
            return self.same_x_vartime(&r);
        }
        Self::finish_add(&u1, &s1, &h, &r, &self.z.mul(&rhs.point.z))
    }

    /// The sum with a point of the same `x`: the same point if `R = 0`, else the opposite one.
    #[cold]
    fn same_x_vartime(&self, r: &Fe) -> Self {
        if r.is_zero().bit() == 1 {
            self.double()
        } else {
            Self::IDENTITY
        }
    }
}

/// Digits of the scalar of [`base`].
const DIGITS: usize = 255 / WIDTH as usize + 1;

/// Writes digits of `k mod n` or, where that is `>= 2^255`, of `n - (k mod n)`, and returns a mask
/// that is true in the second case: `+-k = sum of digits[i] 2^(W i)`, with `digits[i]` in
/// `[-2^(W - 1), 2^(W - 1))` and the last one at least 0, `digits[D - 1] 2^(W (D - 1)) <= 2^255`.
/// Constant time. The digits are as secret as `k`.
fn signed_digits<const W: u32, const D: usize>(scalar: &[u64; 4], digits: &mut [i8; D]) -> Mask {
    // 255 bits in D - 1 digits and what remains, with the carry, in the last one, which the
    // second condition keeps within the range of the others. Digits fit in i8.
    const {
        assert!(W >= 4 && W <= 6 && D == 255 / W as usize + 1);
        assert!(255 - W as usize * (D - 1) < W as usize);
    };
    let n = &Scalar::MODULUS.m;
    // One subtraction is enough: 2^256 < 2 n.
    let mut k = reduce_once(scalar, 0, n);
    let mut opposite = sub_mod(&[0; 4], &k, n);
    // n < 2^256, so n - k < 2^255 for k >= 2^255. Without this step the carry out of the last
    // digit would need a table row of its own.
    let negated = Mask::from_bit(k[3] >> 63);
    for (limb, other) in k.iter_mut().zip(&opposite) {
        *limb ^= (*limb ^ other) & negated.0;
    }
    let mut carry = 0;
    for (i, digit) in digits.iter_mut().enumerate() {
        let (word, shift) = (W as usize * i / 64, W as usize * i % 64);
        // The second shift is by 1 to 64, as two shifts. Place W (D - 1) is at most 255.
        let next = if word < 3 { k[word + 1] } else { 0 };
        let bits = ((k[word] >> shift) | ((next << 1) << (63 - shift))) & ((1 << W) - 1);
        // At most 2^W - 1 + 1; the last one stays as it is.
        let value = bits as i8 + carry;
        carry = if i == D - 1 {
            0
        } else {
            (value + (1 << (W - 1))) >> W
        };
        *digit = value - (carry << W);
    }
    zeroize::u64s(&mut k);
    zeroize::u64s(&mut opposite);
    negated
}

fn wipe_digits<const D: usize>(digits: &mut [i8; D]) {
    digits.fill(0);
    let _ = core::hint::black_box(digits);
}

/// `|digit|` and whether `digit < 0`, without a jump.
#[inline(always)]
fn magnitude_and_sign(digit: i8) -> (u64, Mask) {
    let sign = digit >> 7;
    let magnitude = (digit ^ sign).wrapping_sub(sign);
    (magnitude as u64, Mask::from_bit((sign & 1) as u64))
}

/// `accumulator + digit * row[0]`, where `row[i]` is `(i + 1) row[0]` and `|digit| <= H`. Constant
/// time: reads the whole row and always computes the addition.
#[inline(always)]
fn add_from_row<const H: usize>(
    accumulator: &Jacobian,
    row: &[[u64; 8]; H],
    digit: i8,
) -> Jacobian {
    let (magnitude, negative) = magnitude_and_sign(digit);
    let mut words = [0u64; 8];
    for (i, entry) in row.iter().enumerate() {
        let wanted = Mask::eq_u64(magnitude, i as u64 + 1);
        for (word, other) in words.iter_mut().zip(entry) {
            *word |= other & wanted.0;
        }
    }
    let mut addend = Affine::from_table(&words);
    addend.y = addend.y.select(&addend.y.neg(), negative);
    accumulator
        .add_affine(&addend)
        .select(&Jacobian::from_affine(&addend), accumulator.is_identity())
        .select(accumulator, Mask::eq_u64(magnitude, 0))
}

/// `k G` for a secret scalar, in constant time.
///
/// `DIGITS` additions of points from the table and `WIDTH (GROUPS - 1)` doublings: row `i` of the
/// table has the multiples of `2^(WIDTH GROUPS i) G`, so the digits at places `GROUPS i + g` are
/// added first for the highest `g`, then the sum is multiplied by `2^WIDTH`, and so on.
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
    let mut digits = [0i8; DIGITS];
    let negated = signed_digits::<WIDTH, DIGITS>(scalar, &mut digits);
    let mut sum = Jacobian::IDENTITY;
    for group in (0..GROUPS).rev() {
        if group + 1 < GROUPS {
            for _ in 0..WIDTH {
                sum = sum.double();
            }
        }
        for (row, digit) in BASE_TABLE
            .iter()
            .zip(digits.iter().skip(group).step_by(GROUPS))
        {
            sum = add_from_row(&sum, row, *digit);
        }
    }
    wipe_digits(&mut digits);
    let result = sum.negate_if(negated).to_point();
    sum.zeroize();
    result
}

/// `k P` for a secret scalar and a point other than the identity, in constant time: 252 doublings
/// and 64 additions of a multiple up to `8 P`, which a masked scan takes from a table on the stack.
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
    let mut digits = [0i8; 64];
    let negated = signed_digits::<4, 64>(scalar, &mut digits);
    // table[i] = (i + 1) P. No addition here is of equal or opposite points: the order is large.
    let mut table = [Addend::new(Jacobian::from_point(point)); 8];
    for i in 1..8 {
        table[i] = Addend::new(if i % 2 == 1 {
            table[i / 2].point.double()
        } else {
            table[i - 1].point.add(&table[0])
        });
    }
    let mut sum = Jacobian::IDENTITY;
    for (place, digit) in digits.iter().enumerate().rev() {
        if place != 63 {
            for _ in 0..4 {
                sum = sum.double();
            }
        }
        let (magnitude, negative) = magnitude_and_sign(*digit);
        let mut addend = Addend::EMPTY;
        for (i, entry) in table.iter().enumerate() {
            addend = addend.select(entry, Mask::eq_u64(magnitude, i as u64 + 1));
        }
        addend.point = addend.point.negate_if(negative);
        sum = sum
            .add(&addend)
            .select(&addend.point, sum.is_identity())
            .select(&sum, Mask::eq_u64(magnitude, 0));
        addend.zeroize();
    }
    wipe_digits(&mut digits);
    for entry in &mut table {
        entry.zeroize();
    }
    let result = sum.negate_if(negated).to_point();
    sum.zeroize();
    result
}

/// `u1 G + u2 q` for all public scalars and points: 256 doublings with about 32 additions from the
/// 2 KiB table of the generator and 43 of multiples of `q`. Variable time.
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
    let digits1 = wnaf_vartime::<7>(u1);
    let digits2 = wnaf_vartime::<5>(u2);
    // q, 3 q, ..., 15 q.
    let mut table = [Addend::new(Jacobian::from_point(q)); 8];
    let twice = Addend::new(table[0].point.double());
    for i in 1..8 {
        table[i] = Addend::new(table[i - 1].point.add_vartime(&twice));
    }
    let mut sum = Jacobian::IDENTITY;
    for (digit1, digit2) in digits1.iter().zip(&digits2).rev() {
        if sum.is_identity().bit() == 0 {
            sum = sum.double();
        }
        if *digit1 != 0 {
            let mut addend = Affine::from_table(&ODD_TABLE[usize::from(digit1.unsigned_abs() / 2)]);
            if *digit1 < 0 {
                addend.y = addend.y.neg();
            }
            sum = sum.add_affine_vartime(&addend);
        }
        if *digit2 != 0 {
            let mut addend = table[usize::from(digit2.unsigned_abs() / 2)];
            if *digit2 < 0 {
                addend.point.y = addend.point.y.neg();
            }
            sum = sum.add_vartime(&addend);
        }
    }
    sum.to_point()
}

/// Width-`W` non-adjacent form of any 256-bit number: `k = sum of digits[i] 2^i`, every digit is 0
/// or odd with `|digit| < 2^(W - 1)`, and `W - 1` zeros follow it. Variable time.
fn wnaf_vartime<const W: usize>(k: &[u64; 4]) -> [i8; 257] {
    const { assert!(W >= 2 && W <= 8) };
    let mut digits = [0i8; 257];
    let mut carry = 0;
    let mut place = 0;
    // What is left at `place` is (k >> place) + carry <= 2^(256 - place). A carry comes from
    // a digit with this rest above 2^(W - 1), so the next place is 256 at most and gets it.
    while place <= 256 {
        let limb = |i: usize| k.get(i).copied().unwrap_or(0);
        let low = limb(place / 64) >> (place % 64);
        // The second shift is by 1 to 64, as two shifts.
        let high = (limb(place / 64 + 1) << 1) << (63 - place % 64);
        let window = ((low | high) & ((1 << W) - 1)) as i16;
        if window & 1 == carry {
            // The rest is even.
            place += 1;
            continue;
        }
        let mut digit = window + carry;
        carry = i16::from(digit >= 1 << (W - 1));
        digit -= carry << W;
        digits[place] = digit as i8;
        place += W;
    }
    digits
}

#[cfg(test)]
mod tests;
