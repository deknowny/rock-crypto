//! Group arithmetic on short Weierstrass curves `y^2 = x^3 - 3x + b` of
//! prime order (P-256, P-384), shared through the [`Curve`] trait.
//!
//! Points use homogeneous projective coordinates `(X : Y : Z)`, `x = X / Z`,
//! `y = Y / Z`, with the identity `(0 : 1 : 0)`. Addition and doubling are
//! the complete formulas of Renes, Costello and Batina, "Complete addition
//! formulas for prime order elliptic curves" (EUROCRYPT 2016), Algorithms 4
//! (addition, `a = -3`) and 6 (doubling, `a = -3`): they are correct for
//! every pair of inputs, including the identity, equal points and inverse
//! points, so no input is exceptional and no code path depends on point
//! values.
//!
//! The multiplications of the curves are in `jacobian` and use other formulas. The tests compare
//! them with the complete ones here, through `mul_ct_complete`: a fixed 4-bit window with a masked
//! scan of the whole 16-entry table.

use super::field::{Elem, FieldParams};
use crate::curve25519::field::Mask;

/// Parameters of a curve `y^2 = x^3 - 3x + b` with `N`-limb coordinates and
/// scalars. Implemented by the zero-sized markers in `p256` and `p384`.
pub(crate) trait Curve<const N: usize>: Copy + 'static {
    /// Base field (coordinates).
    type F: FieldParams<N>;
    /// Scalar field (integers mod the group order `n`).
    type S: FieldParams<N>;
    /// The curve coefficient `b`.
    const B: Elem<Self::F, N>;
    /// Affine `x` of the generator.
    #[cfg(test)]
    const GX: Elem<Self::F, N>;
    /// Affine `y` of the generator.
    #[cfg(test)]
    const GY: Elem<Self::F, N>;

    /// `k P` for a secret scalar `k < n` and a point `P` other than the identity, constant time.
    /// The conditions are for additions that are not complete.
    fn mul_ct(point: &Point<Self, N>, scalar: &[u64; N]) -> Point<Self, N>;

    /// `k G` for a secret scalar `k < n`, constant time.
    fn mul_base_ct(scalar: &[u64; N]) -> Point<Self, N>;

    /// `u1 G + u2 q` for public inputs, variable time.
    fn double_mul_vartime(u1: &[u64; N], u2: &[u64; N], q: &Point<Self, N>) -> Point<Self, N>;
}

/// Why a SEC1 point encoding was rejected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PointError {
    /// Wrong length or a first byte other than `0x04` (this includes the
    /// one-byte identity encoding `0x00` and compressed points).
    Encoding,
    /// A coordinate is `>= p`, or `(x, y)` does not satisfy the curve
    /// equation.
    NotOnCurve,
}

/// A curve point in homogeneous projective coordinates. `Copy` for
/// arithmetic convenience; holders of secret-derived points wipe them with
/// [`Point::zeroize`].
#[derive(Clone, Copy)]
pub(crate) struct Point<C: Curve<N>, const N: usize> {
    x: Elem<C::F, N>,
    y: Elem<C::F, N>,
    z: Elem<C::F, N>,
}

type Fe<C, const N: usize> = Elem<<C as Curve<N>>::F, N>;

impl<C: Curve<N>, const N: usize> Point<C, N> {
    /// The point at infinity `(0 : 1 : 0)`.
    #[cfg(test)]
    pub(crate) const IDENTITY: Self = Self {
        x: Elem::ZERO,
        y: Elem::ONE,
        z: Elem::ZERO,
    };

    /// Length of the SEC1 uncompressed encoding `04 || x || y`.
    pub(crate) const UNCOMPRESSED_LEN: usize = 1 + 2 * 8 * N;

    /// The standard generator `G`.
    #[cfg(test)]
    pub(crate) fn generator() -> Self {
        Self::from_affine(C::GX, C::GY)
    }

    fn from_affine(x: Fe<C, N>, y: Fe<C, N>) -> Self {
        Self { x, y, z: Elem::ONE }
    }

    /// From Jacobian coordinates `x = X / Z^2`, `y = Y / Z^3`: `(X Z : Y : Z^3)`. The identity
    /// has `Z = 0` and `Y != 0` in both.
    pub(super) fn from_jacobian(x: &Fe<C, N>, y: &Fe<C, N>, z: &Fe<C, N>) -> Self {
        Self {
            x: x.mul(z),
            y: *y,
            z: z.square().mul(z),
        }
    }

    /// Jacobian `(X Z, Y Z^2, Z)` of this point, which is not the identity.
    pub(super) fn to_jacobian(self) -> (Fe<C, N>, Fe<C, N>, Fe<C, N>) {
        (self.x.mul(&self.z), self.y.mul(&self.z.square()), self.z)
    }

    /// `-self` (negates `Y`; the identity maps to itself). Test-only.
    #[cfg(test)]
    pub(crate) fn neg(&self) -> Self {
        Self {
            x: self.x,
            y: self.y.neg(),
            z: self.z,
        }
    }

    /// Complete addition, RCB 2016 Algorithm 4 (`a = -3`): 12 field
    /// multiplications, 2 multiplications by `b`, 29 additions.
    #[cfg(test)]
    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let b = C::B;
        let (x1, y1, z1) = (&self.x, &self.y, &self.z);
        let (x2, y2, z2) = (&rhs.x, &rhs.y, &rhs.z);
        let mut t0 = x1.mul(x2);
        let mut t1 = y1.mul(y2);
        let mut t2 = z1.mul(z2);
        let mut t3 = x1.add(y1);
        let mut t4 = x2.add(y2);
        t3 = t3.mul(&t4);
        t4 = t0.add(&t1);
        t3 = t3.sub(&t4);
        t4 = y1.add(z1);
        let mut x3 = y2.add(z2);
        t4 = t4.mul(&x3);
        x3 = t1.add(&t2);
        t4 = t4.sub(&x3);
        x3 = x1.add(z1);
        let mut y3 = x2.add(z2);
        x3 = x3.mul(&y3);
        y3 = t0.add(&t2);
        y3 = x3.sub(&y3);
        let mut z3 = b.mul(&t2);
        x3 = y3.sub(&z3);
        z3 = x3.double();
        x3 = x3.add(&z3);
        z3 = t1.sub(&x3);
        x3 = t1.add(&x3);
        y3 = b.mul(&y3);
        t1 = t2.double();
        t2 = t1.add(&t2);
        y3 = y3.sub(&t2);
        y3 = y3.sub(&t0);
        t1 = y3.double();
        y3 = t1.add(&y3);
        t1 = t0.double();
        t0 = t1.add(&t0);
        t0 = t0.sub(&t2);
        t1 = t4.mul(&y3);
        t2 = t0.mul(&y3);
        y3 = x3.mul(&z3);
        y3 = y3.add(&t2);
        x3 = t3.mul(&x3);
        x3 = x3.sub(&t1);
        z3 = t4.mul(&z3);
        t1 = t3.mul(&t0);
        z3 = z3.add(&t1);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Complete doubling, RCB 2016 Algorithm 6 (`a = -3`): 8 field
    /// multiplications, 3 squarings, 2 multiplications by `b`.
    #[cfg(test)]
    pub(crate) fn double(&self) -> Self {
        let b = C::B;
        let (x, y, z) = (&self.x, &self.y, &self.z);
        let mut t0 = x.square();
        let t1 = y.square();
        let mut t2 = z.square();
        let mut t3 = x.mul(y);
        t3 = t3.double();
        let mut z3 = x.mul(z);
        z3 = z3.double();
        let mut y3 = b.mul(&t2);
        y3 = y3.sub(&z3);
        let mut x3 = y3.double();
        y3 = x3.add(&y3);
        x3 = t1.sub(&y3);
        y3 = t1.add(&y3);
        y3 = x3.mul(&y3);
        x3 = x3.mul(&t3);
        t3 = t2.double();
        t2 = t2.add(&t3);
        z3 = b.mul(&z3);
        z3 = z3.sub(&t2);
        z3 = z3.sub(&t0);
        t3 = z3.double();
        z3 = z3.add(&t3);
        t3 = t0.double();
        t0 = t3.add(&t0);
        t0 = t0.sub(&t2);
        t0 = t0.mul(&z3);
        y3 = y3.add(&t0);
        t0 = y.mul(z);
        t0 = t0.double();
        z3 = t0.mul(&z3);
        x3 = x3.sub(&z3);
        z3 = t0.mul(&t1);
        z3 = z3.double();
        z3 = z3.double();
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Mask that is true iff `self` is the identity (`Z = 0`).
    pub(crate) fn is_identity(&self) -> Mask {
        self.z.is_zero()
    }

    /// Returns `rhs` if `choice` is true, otherwise `self`, by masking.
    #[cfg(test)]
    pub(crate) fn select(&self, rhs: &Self, choice: Mask) -> Self {
        Self {
            x: self.x.select(&rhs.x, choice),
            y: self.y.select(&rhs.y, choice),
            z: self.z.select(&rhs.z, choice),
        }
    }

    /// Affine coordinates `(X / Z, Y / Z)`. The identity maps to `(0, 0)`
    /// (the inverse of zero is zero); callers check [`Point::is_identity`]
    /// first when it matters. Constant time.
    pub(crate) fn to_affine(self) -> (Fe<C, N>, Fe<C, N>) {
        let mut z_inv = self.z.invert();
        let out = (self.x.mul(&z_inv), self.y.mul(&z_inv));
        z_inv.zeroize();
        out
    }

    /// Decodes a SEC1 uncompressed point `04 || x || y` with canonical
    /// coordinates (`< p`) on the curve. The identity has no uncompressed
    /// encoding, so every accepted point is a non-identity point of the
    /// prime-order group (the cofactor is 1).
    ///
    /// Variable time: the input is public.
    pub(crate) fn from_uncompressed(bytes: &[u8]) -> Result<Self, PointError> {
        let len = 8 * N;
        if bytes.len() != Self::UNCOMPRESSED_LEN || bytes[0] != 0x04 {
            return Err(PointError::Encoding);
        }
        let x = Fe::<C, N>::from_be_bytes(&bytes[1..1 + len]).ok_or(PointError::NotOnCurve)?;
        let y = Fe::<C, N>::from_be_bytes(&bytes[1 + len..]).ok_or(PointError::NotOnCurve)?;
        // y^2 = (x^2 - 3) x + b
        let three = Fe::<C, N>::ONE.double().add(&Fe::<C, N>::ONE);
        let rhs = x.square().sub(&three).mul(&x).add(&C::B);
        if y.square().ct_eq(&rhs).bit() == 0 {
            return Err(PointError::NotOnCurve);
        }
        Ok(Self::from_affine(x, y))
    }

    /// Writes `04 || x || y` (`out.len()` must be
    /// [`Point::UNCOMPRESSED_LEN`]). The caller guarantees `self` is not the
    /// identity (it has no uncompressed encoding). Constant time.
    pub(crate) fn write_uncompressed(&self, out: &mut [u8]) {
        let len = 8 * N;
        assert_eq!(out.len(), Self::UNCOMPRESSED_LEN);
        let (mut x, mut y) = self.to_affine();
        out[0] = 0x04;
        x.write_be_bytes(&mut out[1..1 + len]);
        y.write_be_bytes(&mut out[1 + len..]);
        x.zeroize();
        y.zeroize();
    }

    /// Writes the affine `x` coordinate as `8 N` big-endian bytes (the ECDH
    /// shared secret). Constant time.
    pub(crate) fn write_affine_x(&self, out: &mut [u8]) {
        let (mut x, mut y) = self.to_affine();
        x.write_be_bytes(out);
        x.zeroize();
        y.zeroize();
    }

    /// `[i] self` for `i = 0..16`, by repeated complete addition.
    #[cfg(test)]
    fn window_table(&self) -> [Self; 16] {
        let mut table = [Self::IDENTITY; 16];
        let mut acc = Self::IDENTITY;
        for entry in table.iter_mut().skip(1) {
            acc = acc.add(self);
            *entry = acc;
        }
        acc.zeroize();
        table
    }

    /// `k self` for a secret scalar given as canonical little-endian limbs, `k < n`. `self` must
    /// not be the identity. Constant time.
    pub(crate) fn mul_ct(&self, scalar: &[u64; N]) -> Self {
        C::mul_ct(self, scalar)
    }

    /// [`Point::mul_ct`] for every curve.
    ///
    /// Constant time: fixed 4-bit windows from the most significant end, four
    /// doublings and one complete addition per window, and every window
    /// reads all 16 table entries through a masked select keyed by the
    /// secret nibble. The table, the selected entry and the accumulator
    /// copies are wiped (best effort).
    #[cfg(test)]
    pub(super) fn mul_ct_complete(&self, scalar: &[u64; N]) -> Self {
        let mut table = self.window_table();
        let mut acc = Self::IDENTITY;
        for limb in scalar.iter().rev() {
            for shift in (0..16).rev() {
                for _ in 0..4 {
                    acc = acc.double();
                }
                let nibble = (limb >> (4 * shift)) & 0xf;
                let mut selected = Self::IDENTITY;
                for (i, entry) in table.iter().enumerate() {
                    selected = selected.select(entry, Mask::eq_u64(i as u64, nibble));
                }
                acc = acc.add(&selected);
                selected.zeroize();
            }
        }
        for entry in table.iter_mut() {
            entry.zeroize();
        }
        acc
    }

    /// `k G` for a secret scalar, constant time.
    pub(crate) fn mul_base_ct(scalar: &[u64; N]) -> Self {
        C::mul_base_ct(scalar)
    }

    /// `u1 G + u2 q` for public scalars (ECDSA verification). Variable time
    /// and for public inputs only.
    pub(crate) fn double_mul_vartime(u1: &[u64; N], u2: &[u64; N], q: &Self) -> Self {
        C::double_mul_vartime(u1, u2, q)
    }

    /// Whether the affine `x` of `self` equals `x` (`X == x Z`), without an
    /// inversion. Variable time; public inputs only. False for the identity.
    pub(crate) fn x_equals_vartime(&self, x: &Fe<C, N>) -> bool {
        self.z.is_zero().bit() == 0 && self.x.ct_eq(&x.mul(&self.z)).bit() == 1
    }

    /// Best-effort wipe of all three coordinates.
    pub(crate) fn zeroize(&mut self) {
        self.x.zeroize();
        self.y.zeroize();
        self.z.zeroize();
    }
}
