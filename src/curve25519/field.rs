//! Arithmetic in GF(2^255 - 19).
//!
//! Elements are five unsigned 51-bit limbs, `value = sum(limb[i] * 2^(51 i))`,
//! multiplied with `u64 x u64 -> u128` products. Representations are not
//! unique: a value may carry limbs slightly above 2^51 and the integer may be
//! `p` or more; only [`Fe::to_bytes`] produces the canonical
//! (fully reduced) encoding.
//!
//! # Limb bounds
//!
//! Two bounds are enough for every formula of this crate:
//!
//! - *tight*: limbs below `2^51 + 2^18`. [`Fe::from_bytes`], [`Fe::mul`], [`Fe::square`],
//!   [`Fe::mul_small`], [`Fe::invert`] and [`Fe::neg`] return such limbs;
//! - *loose*: limbs of at most `2^54`. Every function accepts them, except that the
//!   subtrahend of [`Fe::sub`] has to be at most `2 p` limb by limb.
//!
//! [`Fe::add`] and [`Fe::sub`] do not carry: the next multiplication does. With `T` for a tight
//! limb, a sum is at most the sum of its terms and a difference `x - y` at most `x + 2 T`, so the
//! callers have to show that what they multiply stays below `8 T - 2^21 < 2^54`. The group
//! formulas and the ladder reach `5 T`. Debug builds check the bounds of every multiplication.
//!
//! # Constant time
//!
//! No function here branches on, or indexes memory by, element values.
//! Conditional operations take a [`Mask`] (`0` or `u64::MAX`) and blend limbs
//! with bitwise operations. Inversion and square roots use fixed addition
//! chains. See `audit/curve25519.md`.

use core::hint::black_box;

/// Low 51 bits.
const LOW_51: u64 = (1 << 51) - 1;

/// A selection mask: either `0` (false) or `u64::MAX` (true).
///
/// Masks are derived from secret bits with [`Mask::from_bit`], which routes
/// the value through [`black_box`] so LLVM cannot prove it is boolean and
/// rewrite mask blends into branches. `black_box` is a best-effort barrier;
/// produced assembly is reviewed in `audit/curve25519.md`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mask(pub(crate) u64);

impl Mask {
    /// Expands `bit` (`0` or `1`) into a mask.
    #[inline(always)]
    pub(crate) fn from_bit(bit: u64) -> Self {
        debug_assert!(bit <= 1);
        Self(0u64.wrapping_sub(black_box(bit)))
    }

    /// Mask that is true iff `a == b`, without branching.
    #[inline(always)]
    pub(crate) fn eq_u64(a: u64, b: u64) -> Self {
        let x = a ^ b;
        // `x | -x` has its top bit set iff `x != 0`.
        let nonzero = (x | x.wrapping_neg()) >> 63;
        Self::from_bit(nonzero ^ 1)
    }

    /// Returns `1` if the mask is true and `0` otherwise. Use only when the
    /// result is public (for example, a verification outcome).
    #[inline(always)]
    pub(crate) fn bit(self) -> u64 {
        self.0 & 1
    }
}

/// An element of GF(2^255 - 19) in 5x51-bit limbs (see module docs for the
/// limb bounds each operation accepts).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fe(pub(crate) [u64; 5]);

impl Fe {
    /// The additive identity.
    pub(crate) const ZERO: Self = Self([0; 5]);
    /// The multiplicative identity.
    pub(crate) const ONE: Self = Self([1, 0, 0, 0, 0]);

    /// Decodes 32 little-endian bytes, ignoring the most significant bit
    /// (RFC 7748 §5). Values in `[p, 2^255)` are accepted and represent
    /// `value - p`; callers needing canonical input must check separately.
    pub(crate) fn from_bytes(bytes: &[u8; 32]) -> Self {
        let word = |i: usize| {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
            u64::from_le_bytes(chunk)
        };
        let (w0, w1, w2, w3) = (word(0), word(1), word(2), word(3));
        Self([
            w0 & LOW_51,
            ((w0 >> 51) | (w1 << 13)) & LOW_51,
            ((w1 >> 38) | (w2 << 26)) & LOW_51,
            ((w2 >> 25) | (w3 << 39)) & LOW_51,
            (w3 >> 12) & LOW_51,
        ])
    }

    /// Returns the canonical 32-byte little-endian encoding (value fully
    /// reduced into `[0, p)`, top bit clear).
    pub(crate) fn to_bytes(self) -> [u8; 32] {
        // After `reduce`, limbs are < 2^51 + 2^18, so the integer h is below
        // 2p. `q` is 1 iff h >= p, computed by propagating the carry of
        // h + 19 through the limbs: h >= p  <=>  h + 19 >= 2^255.
        let mut l = self.reduce().0;
        let mut q = (l[0] + 19) >> 51;
        q = (l[1] + q) >> 51;
        q = (l[2] + q) >> 51;
        q = (l[3] + q) >> 51;
        q = (l[4] + q) >> 51;

        // h - q p = h + 19 q - q 2^255: add 19 q, carry, drop bit 255.
        l[0] += 19 * q;
        l[1] += l[0] >> 51;
        l[0] &= LOW_51;
        l[2] += l[1] >> 51;
        l[1] &= LOW_51;
        l[3] += l[2] >> 51;
        l[2] &= LOW_51;
        l[4] += l[3] >> 51;
        l[3] &= LOW_51;
        l[4] &= LOW_51;

        let words = [
            l[0] | (l[1] << 51),
            (l[1] >> 13) | (l[2] << 38),
            (l[2] >> 26) | (l[3] << 25),
            (l[3] >> 39) | (l[4] << 12),
        ];
        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        out
    }

    /// Carries every limb into the next (top carry folded back times 19).
    /// Accepts any limbs; returns limbs `< 2^51 + 2^18`.
    #[inline(always)]
    fn reduce(&self) -> Self {
        let l = self.0;
        // All carries are taken from the inputs in parallel, so each output
        // limb is (input & LOW_51) + carry with carry < 2^13 (limb 0:
        // 19 * 2^13 < 2^18). Two passes would be needed for exact 51 bits;
        // the slack is covered by the documented bounds.
        let c = [l[0] >> 51, l[1] >> 51, l[2] >> 51, l[3] >> 51, l[4] >> 51];
        Self([
            (l[0] & LOW_51) + c[4] * 19,
            (l[1] & LOW_51) + c[0],
            (l[2] & LOW_51) + c[1],
            (l[3] & LOW_51) + c[2],
            (l[4] & LOW_51) + c[3],
        ])
    }

    /// `self + rhs`, limb by limb without a carry.
    #[inline(always)]
    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let (a, b) = (&self.0, &rhs.0);
        Self([
            a[0] + b[0],
            a[1] + b[1],
            a[2] + b[2],
            a[3] + b[3],
            a[4] + b[4],
        ])
    }

    /// `self - rhs + 2 p`, limb by limb without a carry. The limbs of `rhs` must not exceed those
    /// of `2 p`: `2^52 - 38` and four times `2^52 - 2`, which is true for tight ones.
    #[inline(always)]
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        const P2_0: u64 = 2 * ((1 << 51) - 19);
        const P2_N: u64 = 2 * ((1 << 51) - 1);
        let (a, b) = (&self.0, &rhs.0);
        Self([
            (a[0] + P2_0) - b[0],
            (a[1] + P2_N) - b[1],
            (a[2] + P2_N) - b[2],
            (a[3] + P2_N) - b[3],
            (a[4] + P2_N) - b[4],
        ])
    }

    /// `-self`, tight. Accepts loose limbs.
    #[inline(always)]
    pub(crate) fn neg(&self) -> Self {
        Self::ZERO.sub(&self.reduce()).reduce()
    }

    /// Whether the limbs are at most `2^54`, for the assertions of debug builds.
    #[inline(always)]
    fn is_loose(&self) -> bool {
        self.0.iter().all(|&limb| limb <= 1 << 54)
    }

    /// Carries the five columns of a product of loose factors; returns tight limbs.
    ///
    /// The columns are at most `77, 59, 41, 23` and `5` times `2^108`: column
    /// `k` has `k + 1` products and `4 - k` that count 19 times. So
    ///
    /// - the carry out of column 0 is at most `77 * 2^57 < 2^64`, and later ones are smaller,
    ///   also with the carry that came in: they fit a word;
    /// - the last one is below `5 * 2^57 + 2^12`, and 19 times that with the lowest limb below
    ///   `95 * 2^57 + 2^17 + 2^51 < 2^64`: this fits a word too, and its carry into limb 1 is
    ///   below `2^13`.
    #[inline(always)]
    fn carry_wide(r: [u128; 5]) -> Self {
        let r1 = r[1] + (r[0] >> 51) as u64 as u128;
        let r2 = r[2] + (r1 >> 51) as u64 as u128;
        let r3 = r[3] + (r2 >> 51) as u64 as u128;
        let r4 = r[4] + (r3 >> 51) as u64 as u128;
        let l0 = (r[0] as u64 & LOW_51) + (r4 >> 51) as u64 * 19;
        Self([
            l0 & LOW_51,
            (r1 as u64 & LOW_51) + (l0 >> 51),
            r2 as u64 & LOW_51,
            r3 as u64 & LOW_51,
            r4 as u64 & LOW_51,
        ])
    }

    /// `self * rhs`, tight, for loose factors.
    #[inline(always)]
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        #[inline(always)]
        fn m(a: u64, b: u64) -> u128 {
            (a as u128) * (b as u128)
        }
        debug_assert!(self.is_loose() && rhs.is_loose());
        let a = &self.0;
        let b = &rhs.0;
        // 2^255 = 19 (mod p): columns >= 5 wrap around multiplied by 19.
        let b19 = [b[1] * 19, b[2] * 19, b[3] * 19, b[4] * 19];
        Self::carry_wide([
            m(a[0], b[0]) + m(a[1], b19[3]) + m(a[2], b19[2]) + m(a[3], b19[1]) + m(a[4], b19[0]),
            m(a[0], b[1]) + m(a[1], b[0]) + m(a[2], b19[3]) + m(a[3], b19[2]) + m(a[4], b19[1]),
            m(a[0], b[2]) + m(a[1], b[1]) + m(a[2], b[0]) + m(a[3], b19[3]) + m(a[4], b19[2]),
            m(a[0], b[3]) + m(a[1], b[2]) + m(a[2], b[1]) + m(a[3], b[0]) + m(a[4], b19[3]),
            m(a[0], b[4]) + m(a[1], b[3]) + m(a[2], b[2]) + m(a[3], b[1]) + m(a[4], b[0]),
        ])
    }

    /// `self^2`, tight, for a loose `self`.
    #[inline(always)]
    pub(crate) fn square(&self) -> Self {
        #[inline(always)]
        fn m(a: u64, b: u64) -> u128 {
            (a as u128) * (b as u128)
        }
        debug_assert!(self.is_loose());
        let a = &self.0;
        let (d0, d1, d2) = (a[0] * 2, a[1] * 2, a[2] * 2);
        let (a3_19, a4_19) = (a[3] * 19, a[4] * 19);
        Self::carry_wide([
            m(a[0], a[0]) + m(d1, a4_19) + m(d2, a3_19),
            m(d0, a[1]) + m(d2, a4_19) + m(a[3], a3_19),
            m(d0, a[2]) + m(a[1], a[1]) + m(a[3] * 2, a4_19),
            m(d0, a[3]) + m(d1, a[2]) + m(a[4], a4_19),
            m(d0, a[4]) + m(d1, a[3]) + m(a[2], a[2]),
        ])
    }

    /// `self^(2^k)` for public `k >= 1`.
    #[inline(always)]
    pub(crate) fn square_n(&self, k: u32) -> Self {
        let mut out = self.square();
        for _ in 1..k {
            out = out.square();
        }
        out
    }

    /// `self * c` for a small public constant `c < 2^20`, tight, for a loose `self`.
    #[inline(always)]
    pub(crate) fn mul_small(&self, c: u32) -> Self {
        debug_assert!(self.is_loose() && c < 1 << 20);
        let c = c as u128;
        let a = &self.0;
        Self::carry_wide([
            a[0] as u128 * c,
            a[1] as u128 * c,
            a[2] as u128 * c,
            a[3] as u128 * c,
            a[4] as u128 * c,
        ])
    }

    /// Returns `(self^(2^250 - 1), self^11)`, the shared prefix of the
    /// inversion and square-root addition chains.
    fn pow_2_250_minus_1(&self) -> (Self, Self) {
        let z2 = self.square(); // 2
        let z8 = z2.square_n(2); // 8
        let z9 = z8.mul(self); // 9
        let z11 = z9.mul(&z2); // 11
        let z_5_0 = z11.square().mul(&z9); // 2^5 - 1
        let z_10_0 = z_5_0.square_n(5).mul(&z_5_0); // 2^10 - 1
        let z_20_0 = z_10_0.square_n(10).mul(&z_10_0); // 2^20 - 1
        let z_40_0 = z_20_0.square_n(20).mul(&z_20_0); // 2^40 - 1
        let z_50_0 = z_40_0.square_n(10).mul(&z_10_0); // 2^50 - 1
        let z_100_0 = z_50_0.square_n(50).mul(&z_50_0); // 2^100 - 1
        let z_200_0 = z_100_0.square_n(100).mul(&z_100_0); // 2^200 - 1
        let z_250_0 = z_200_0.square_n(50).mul(&z_50_0); // 2^250 - 1
        (z_250_0, z11)
    }

    /// Multiplicative inverse `self^(p - 2)`; maps zero to zero. Fixed
    /// addition chain (254 squarings, 11 multiplications).
    pub(crate) fn invert(&self) -> Self {
        let (z_250_0, z11) = self.pow_2_250_minus_1();
        // (2^250 - 1) 2^5 + 11 = 2^255 - 21 = p - 2.
        z_250_0.square_n(5).mul(&z11)
    }

    /// `self^((p - 5) / 8) = self^(2^252 - 3)`, used for square roots.
    pub(crate) fn pow_p58(&self) -> Self {
        let (z_250_0, _) = self.pow_2_250_minus_1();
        // (2^250 - 1) 4 + 1 = 2^252 - 3.
        z_250_0.square_n(2).mul(self)
    }

    /// Mask that is true iff the element is zero (mod p).
    pub(crate) fn is_zero(&self) -> Mask {
        let bytes = self.to_bytes();
        let mut acc = 0u64;
        for &byte in &bytes {
            acc |= byte as u64;
        }
        Mask::eq_u64(acc, 0)
    }

    /// Mask that is true iff `self == rhs` (mod p), for loose limbs.
    pub(crate) fn ct_eq(&self, rhs: &Self) -> Mask {
        self.sub(&rhs.reduce()).is_zero()
    }

    /// The low bit of the canonical encoding ("negative" in RFC 8032 terms).
    pub(crate) fn is_negative(&self) -> u64 {
        (self.to_bytes()[0] & 1) as u64
    }

    /// Returns `rhs` if `choice` is true, else `self`, without branching.
    #[inline(always)]
    pub(crate) fn select(&self, rhs: &Self, choice: Mask) -> Self {
        let mut out = self.0;
        for (limb, &other) in out.iter_mut().zip(&rhs.0) {
            *limb ^= (*limb ^ other) & choice.0;
        }
        Self(out)
    }

    /// Overwrites `self` with `rhs` if `choice` is true.
    #[inline(always)]
    pub(crate) fn assign_if(&mut self, rhs: &Self, choice: Mask) {
        *self = self.select(rhs, choice);
    }

    /// Swaps `a` and `b` if `choice` is true, without branching.
    #[inline(always)]
    pub(crate) fn swap_if(a: &mut Self, b: &mut Self, choice: Mask) {
        for (x, y) in a.0.iter_mut().zip(b.0.iter_mut()) {
            let t = (*x ^ *y) & choice.0;
            *x ^= t;
            *y ^= t;
        }
    }

    /// Negates a tight `self` if `choice` is true; the result is at most `2 p` limb by limb.
    #[inline(always)]
    pub(crate) fn neg_if(&self, choice: Mask) -> Self {
        self.select(&Self::ZERO.sub(self), choice)
    }

    /// Square root of `u / v` (RFC 8032 §5.1.3 decoding step).
    ///
    /// Returns `(x, was_square)` where `x^2 v = u` if `was_square` is true.
    /// If `u / v` is not a square, `x` is unspecified. Constant time; the
    /// caller decides whether the outcome is public.
    pub(crate) fn sqrt_ratio(u: &Self, v: &Self) -> (Self, Mask) {
        let v3 = v.square().mul(v);
        let v7 = v3.square().mul(v);
        // x = u v^3 (u v^7)^((p-5)/8)
        let mut x = u.mul(&v3).mul(&u.mul(&v7).pow_p58());
        let vxx = x.square().mul(v);
        let root_ok = vxx.ct_eq(u);
        let root_flipped = vxx.ct_eq(&u.neg());
        let x_flipped = x.mul(&super::tables::SQRT_M1);
        x.assign_if(&x_flipped, root_flipped);
        (x, Mask(root_ok.0 | root_flipped.0))
    }

    /// Wipes the limbs (best effort, see `crate::zeroize`).
    pub(crate) fn zeroize(&mut self) {
        crate::zeroize::u64s(&mut self.0);
    }
}

#[cfg(test)]
mod tests;
