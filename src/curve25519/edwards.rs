//! Points on the twisted Edwards curve `-x^2 + y^2 = 1 + d x^2 y^2` over
//! GF(2^255 - 19) (edwards25519, RFC 8032 §5.1).
//!
//! Points are kept in extended coordinates `(X : Y : Z : T)` with
//! `x = X/Z`, `y = Y/Z`, `x y = T/Z` (Hisil, Wong, Carter, Dawson 2008).
//! Addition and doubling go through a "completed" intermediate
//! `(E, F, G, H)` from which `X = E F`, `Y = G H`, `Z = F G`, `T = E H`.
//! The `a = -1` formulas used here are complete for this curve (no
//! exceptional inputs), so they never branch on point values.
//!
//! Sums and differences are not carried (see "Bounds" in [`super::field`]). In terms of a
//! tight limb `T` of the portable representation: coordinates are tight, `y - x`, `e = b - a` and `g = a - b` are at most
//! `3 T`, `e` of a doubling and `f = d - c` at most `4 T` and `f` of a doubling at most `5 T`.
//! The entries of tables are at most `3 T`.
//!
//! [`mul_base`] is constant time in the scalar (fixed-length schedule, masked
//! table selection). [`double_scalar_mul_vartime`] and
//! [`Point::decode_vartime`] are variable time and must only see public data
//! (Ed25519 verification).

use super::field::{Fe, Mask};
use super::tables::{BASE_ODD_MULTIPLES, BASE_TABLE, D, D2};
#[cfg(test)]
use super::tables::{BASE_T, BASE_X, BASE_Y};

/// A point in extended coordinates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

/// A point `(X : Y : Z)` without the `T` that only additions read.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Projective {
    x: Fe,
    y: Fe,
    z: Fe,
}

/// An affine point precomputed as `(y + x, y - x, 2 d x y)`; the form used by
/// the fixed-base table (implicit `Z = 1`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct AffineNiels {
    pub(crate) y_plus_x: Fe,
    pub(crate) y_minus_x: Fe,
    pub(crate) xy2d: Fe,
}

/// A projective point precomputed as `(Y + X, Y - X, Z, 2 d T)`.
#[derive(Clone, Copy, Debug)]
struct ProjectiveNiels {
    y_plus_x: Fe,
    y_minus_x: Fe,
    z: Fe,
    t2d: Fe,
}

/// The completed intermediate of an addition or doubling.
struct Completed {
    e: Fe,
    f: Fe,
    g: Fe,
    h: Fe,
}

impl Completed {
    #[inline(always)]
    fn to_point(&self) -> Point {
        Point {
            x: self.e.mul(&self.f),
            y: self.g.mul(&self.h),
            z: self.f.mul(&self.g),
            t: self.e.mul(&self.h),
        }
    }

    /// Without `T`, which takes a multiplication less.
    #[inline(always)]
    fn to_projective(&self) -> Projective {
        Projective {
            x: self.e.mul(&self.f),
            y: self.g.mul(&self.h),
            z: self.f.mul(&self.g),
        }
    }
}

impl Projective {
    /// The neutral element `(0, 1)`.
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
    };

    /// `2 P` (dbl-2008-hwcd with `a = -1`, signs folded so the outputs match
    /// the addition formulas).
    #[inline(always)]
    fn double(&self) -> Completed {
        let a = self.x.square();
        let b = self.y.square();
        let zz = self.z.square();
        let h = a.add(&b);
        let e = h.sub(&self.x.add(&self.y).square());
        let g = a.sub(&b);
        let f = g.add(&zz).add(&zz);
        Completed { e, f, g, h }
    }

    /// The RFC 8032 §5.1.2 encoding: canonical `y` with the low bit of `x`
    /// in bit 255. Constant time.
    pub(crate) fn encode(&self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(&z_inv);
        let y = self.y.mul(&z_inv);
        let mut out = y.to_bytes();
        out[31] |= (x.is_negative() as u8) << 7;
        out
    }

    /// Projective equality (`X1 Z2 = X2 Z1` and `Y1 Z2 = Y2 Z1`); for tests.
    #[cfg(test)]
    pub(crate) fn ct_eq(&self, other: &Point) -> bool {
        let x_eq = self.x.mul(&other.z).ct_eq(&other.x.mul(&self.z));
        let y_eq = self.y.mul(&other.z).ct_eq(&other.y.mul(&self.z));
        x_eq.bit() & y_eq.bit() == 1
    }
}

impl AffineNiels {
    /// The neutral element `(1, 1, 0)`.
    const IDENTITY: Self = Self {
        y_plus_x: Fe::ONE,
        y_minus_x: Fe::ONE,
        xy2d: Fe::ZERO,
    };

    /// Overwrites `self` with `other` if `choice` is true.
    #[inline(always)]
    fn assign_if(&mut self, other: &Self, choice: Mask) {
        self.y_plus_x.assign_if(&other.y_plus_x, choice);
        self.y_minus_x.assign_if(&other.y_minus_x, choice);
        self.xy2d.assign_if(&other.xy2d, choice);
    }

    /// Negates the point if `choice` is true: `-(x, y) = (-x, y)` swaps
    /// `y + x` with `y - x` and negates `2 d x y`.
    #[inline(always)]
    fn neg_if(&mut self, choice: Mask) {
        Fe::swap_if(&mut self.y_plus_x, &mut self.y_minus_x, choice);
        self.xy2d = self.xy2d.neg_if(choice);
    }
}

impl Point {
    /// The neutral element `(0, 1)`.
    pub(crate) const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    /// The RFC 8032 base point `B`; for tests.
    #[cfg(test)]
    pub(crate) const BASE: Self = Self {
        x: BASE_X,
        y: BASE_Y,
        z: Fe::ONE,
        t: BASE_T,
    };

    /// `P + Q` for an affine Niels `Q` (madd-2008-hwcd-3, `Z2 = 1`).
    #[inline(always)]
    fn add_affine(&self, q: &AffineNiels) -> Completed {
        let a = self.y.sub(&self.x).mul(&q.y_minus_x);
        let b = self.y.add(&self.x).mul(&q.y_plus_x);
        let c = self.t.mul(&q.xy2d);
        let d = self.z.add(&self.z);
        Completed {
            e: b.sub(&a),
            f: d.sub(&c),
            g: d.add(&c),
            h: b.add(&a),
        }
    }

    /// `P - Q` for an affine Niels `Q`, see [`Self::sub_projective`].
    #[inline(always)]
    fn sub_affine(&self, q: &AffineNiels) -> Completed {
        let a = self.y.sub(&self.x).mul(&q.y_plus_x);
        let b = self.y.add(&self.x).mul(&q.y_minus_x);
        let c = self.t.mul(&q.xy2d);
        let d = self.z.add(&self.z);
        Completed {
            e: b.sub(&a),
            f: d.add(&c),
            g: d.sub(&c),
            h: b.add(&a),
        }
    }

    /// `P + Q` for a projective Niels `Q` (add-2008-hwcd-3).
    #[inline(always)]
    fn add_projective(&self, q: &ProjectiveNiels) -> Completed {
        let a = self.y.sub(&self.x).mul(&q.y_minus_x);
        let b = self.y.add(&self.x).mul(&q.y_plus_x);
        let c = self.t.mul(&q.t2d);
        let zz = self.z.mul(&q.z);
        let d = zz.add(&zz);
        Completed {
            e: b.sub(&a),
            f: d.sub(&c),
            g: d.add(&c),
            h: b.add(&a),
        }
    }

    /// `P - Q` for a projective Niels `Q`: adding `-Q` swaps `Y + X` with
    /// `Y - X` and negates `2 d T`, which flips the roles of `F` and `G`.
    #[inline(always)]
    fn sub_projective(&self, q: &ProjectiveNiels) -> Completed {
        let a = self.y.sub(&self.x).mul(&q.y_plus_x);
        let b = self.y.add(&self.x).mul(&q.y_minus_x);
        let c = self.t.mul(&q.t2d);
        let zz = self.z.mul(&q.z);
        let d = zz.add(&zz);
        Completed {
            e: b.sub(&a),
            f: d.add(&c),
            g: d.sub(&c),
            h: b.add(&a),
        }
    }

    fn to_projective_niels(self) -> ProjectiveNiels {
        ProjectiveNiels {
            y_plus_x: self.y.add(&self.x),
            y_minus_x: self.y.sub(&self.x),
            z: self.z,
            t2d: self.t.mul(&D2),
        }
    }

    /// `P + Q` in extended coordinates (tests only).
    #[cfg(test)]
    pub(crate) fn add(&self, q: &Point) -> Point {
        self.add_projective(&q.to_projective_niels()).to_point()
    }

    /// `-P`.
    pub(crate) fn neg(&self) -> Point {
        Point {
            x: self.x.neg(),
            y: self.y,
            z: self.z,
            t: self.t.neg(),
        }
    }

    /// The same point without `T`.
    #[inline(always)]
    fn to_projective(self) -> Projective {
        Projective {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }

    /// `2 P`.
    #[inline(always)]
    fn double(&self) -> Completed {
        self.to_projective().double()
    }

    /// See [`Projective::encode`].
    pub(crate) fn encode(&self) -> [u8; 32] {
        self.to_projective().encode()
    }

    /// Montgomery `u = (1 + y) / (1 - y) = (Z + Y) / (Z - Y)` of this point
    /// (the birational map to Curve25519, RFC 7748 §4.1). Constant time. The
    /// identity maps to `u = 0` (inversion of zero yields zero).
    pub(crate) fn to_montgomery_u(self) -> [u8; 32] {
        let num = self.z.add(&self.y);
        let den = self.z.sub(&self.y);
        num.mul(&den.invert()).to_bytes()
    }

    /// Decodes a point the way ring 0.17 / BoringSSL
    /// `x25519_ge_frombytes_vartime` does (RFC 8032 §5.1.3 with two
    /// documented relaxations):
    ///
    /// - `y` is read with bit 255 ignored and is **not** required to be
    ///   canonical: `y` in `[p, 2^255)` is accepted as `y - p`;
    /// - `x = 0` with the sign bit set is accepted (as `x = 0`).
    ///
    /// Returns `None` only if `(y^2 - 1) / (d y^2 + 1)` has no square root.
    /// Variable time: only for public data.
    pub(crate) fn decode_vartime(bytes: &[u8; 32]) -> Option<Point> {
        let y = Fe::from_bytes(bytes);
        let yy = y.square();
        let u = yy.sub(&Fe::ONE);
        let v = yy.mul(&D).add(&Fe::ONE);
        let (mut x, was_square) = Fe::sqrt_ratio(&u, &v);
        if was_square.bit() == 0 {
            return None;
        }
        let sign = (bytes[31] >> 7) as u64;
        if x.is_negative() != sign {
            x = x.neg();
        }
        Some(Point {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(&y),
        })
    }

    /// See [`Projective::ct_eq`]; for tests.
    #[cfg(test)]
    pub(crate) fn ct_eq(&self, other: &Point) -> bool {
        self.to_projective().ct_eq(other)
    }

    /// Wipes the coordinates (best effort).
    pub(crate) fn zeroize(&mut self) {
        self.x.zeroize();
        self.y.zeroize();
        self.z.zeroize();
        self.t.zeroize();
    }
}

/// Recodes a scalar `s < 2^255` (top bit clear) into 64 signed radix-16
/// digits `e[i]` in `[-8, 8)` (the last in `[-8, 8]`) with
/// `s = sum(e[i] 16^i)`. Fixed time: no branches on digit values.
fn signed_radix16(s: &[u8; 32]) -> [i8; 64] {
    let mut e = [0i8; 64];
    for (i, &byte) in s.iter().enumerate() {
        e[2 * i] = (byte & 15) as i8;
        e[2 * i + 1] = (byte >> 4) as i8;
    }
    // Move each digit into [-8, 8) and carry the excess upward.
    let mut carry = 0i8;
    for digit in e.iter_mut().take(63) {
        *digit += carry;
        carry = (*digit + 8) >> 4;
        *digit -= carry << 4;
    }
    e[63] += carry;
    e
}

/// Selects `|digit| * row[0]`-style multiple from a table row and negates it
/// for negative digits, scanning all eight entries with masks.
#[inline(always)]
fn select(row: &[AffineNiels; 8], digit: i8) -> AffineNiels {
    // Branch-free |digit| and sign.
    let negative = ((digit as u8) >> 7) as u64;
    let magnitude = (digit as i16 + ((digit as i16 >> 15) & (-2 * digit as i16))) as u64;
    let mut out = AffineNiels::IDENTITY;
    for (j, entry) in row.iter().enumerate() {
        out.assign_if(entry, Mask::eq_u64(magnitude, j as u64 + 1));
    }
    out.neg_if(Mask::from_bit(negative));
    out
}

/// Computes `s B` for the base point `B` in constant time.
///
/// `s` must be below `2^255` (bit 255 clear), which holds for clamped
/// Ed25519 secret scalars and for values reduced mod `L`. The digit schedule,
/// table scans and point operations do not depend on `s`.
pub(crate) fn mul_base(s: &[u8; 32]) -> Point {
    debug_assert!(s[31] <= 127);
    let mut e = signed_radix16(s);
    // s B = sum_i e[i] 16^i B. Table row j holds multiples of 16^(2j) B, so
    // odd digits are accumulated first and shifted by one radix-16 place
    // (four doublings), then even digits are added.
    let mut h = Point::IDENTITY;
    for i in (1..64).step_by(2) {
        h = h.add_affine(&select(&BASE_TABLE[i / 2], e[i])).to_point();
    }
    for _ in 0..4 {
        h = h.double().to_point();
    }
    for i in (0..64).step_by(2) {
        h = h.add_affine(&select(&BASE_TABLE[i / 2], e[i])).to_point();
    }
    // The digits are a secret-equivalent encoding of s.
    for digit in e.iter_mut() {
        *digit = 0;
    }
    let _ = core::hint::black_box(&mut e);
    h
}

/// Width-`W` non-adjacent form of a 256-bit little-endian scalar: digits are
/// zero or odd in `(-2^(W-1), 2^(W-1))`, `s = sum(naf[i] 2^i)`, and of `W` digits
/// in a row at most one is not zero. Variable time.
fn naf<const W: usize>(s: &[u8; 32]) -> [i8; 257] {
    const { assert!(W >= 2 && W <= 8) };
    // One more word, so that a window may reach over the end.
    let mut k = [0u64; 5];
    for (word, chunk) in k.iter_mut().zip(s.as_chunks::<8>().0) {
        *word = u64::from_le_bytes(*chunk);
    }
    let mut naf = [0i8; 257];
    let mut carry = 0;
    let mut i = 0;
    // The digits so far stand for `s mod 2^i - carry 2^i`.
    while i < 257 {
        let window =
            (k[i / 64] >> (i % 64)) as u128 | ((k[(i / 64 + 1) % 5] as u128) << (64 - i % 64));
        let value = (window as u64 & ((1 << W) - 1)) + carry;
        if value & 1 == 0 {
            // The bit and the carry are equal: the digit is 0 and the carry stays.
            i += 1;
            continue;
        }
        // An odd value below 2^W: it, or it minus 2^W with a carry behind the window.
        carry = value >> (W - 1);
        naf[i] = (value as i64 - ((carry as i64) << W)) as i8;
        i += W;
    }
    naf
}

/// Odd multiples `P, 3P, ..., 15P` for width-5 NAF.
fn odd_multiples(p: &Point) -> [ProjectiveNiels; 8] {
    let p2 = p.double().to_point().to_projective_niels();
    let mut out = [p.to_projective_niels(); 8];
    let mut acc = *p;
    for entry in out.iter_mut().skip(1) {
        acc = acc.add_projective(&p2).to_point();
        *entry = acc.to_projective_niels();
    }
    out
}

/// Computes `a A + b B` (B the base point). **Variable time** in `a`, `b`
/// and `A`: only for public inputs (Ed25519 verification).
///
/// One chain of doublings for both scalars. The multiples of `B` are constants and affine, so
/// their window is wider and their addition cheaper. Only an addition reads `T`, so the points
/// between two doublings do without it.
pub(crate) fn double_scalar_mul_vartime(a: &[u8; 32], point_a: &Point, b: &[u8; 32]) -> Projective {
    let naf_a = naf::<5>(a);
    let naf_b = naf::<8>(b);
    let table_a = odd_multiples(point_a);

    let mut r = Projective::IDENTITY;
    let digits = naf_a.iter().zip(&naf_b).rev();
    for (&digit_a, &digit_b) in digits.skip_while(|&(&a, &b)| a == 0 && b == 0) {
        let mut sum = r.double();
        if digit_a != 0 {
            let entry = &table_a[(digit_a.unsigned_abs() / 2) as usize];
            let point = sum.to_point();
            sum = if digit_a > 0 {
                point.add_projective(entry)
            } else {
                point.sub_projective(entry)
            };
        }
        if digit_b != 0 {
            let entry = &BASE_ODD_MULTIPLES[(digit_b.unsigned_abs() / 2) as usize];
            let point = sum.to_point();
            sum = if digit_b > 0 {
                point.add_affine(entry)
            } else {
                point.sub_affine(entry)
            };
        }
        r = sum.to_projective();
    }
    r
}

#[cfg(test)]
mod tests;
