//! Elements as five limbs of 51 bits, `value = sum(limb[i] * 2^(51 i))`, multiplied with
//! `u64 x u64 -> u128` products. Portable Rust.
//!
//! A value may have limbs slightly above 2^51 and may be `p` or more.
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
//! callers have to show that what they multiply is at most `8 T - 2^21 = 2^54`. The group
//! formulas and the ladder reach `5 T`. Debug builds check the bounds of every multiplication and
//! of every subtrahend.

use super::Mask;

/// Low 51 bits.
const LOW_51: u64 = (1 << 51) - 1;

/// An element of GF(2^255 - 19) in 5x51-bit limbs (see the module docs for the
/// limb bounds each operation accepts).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fe(pub(super) [u64; 5]);

impl Fe {
    /// The additive identity.
    pub(crate) const ZERO: Self = Self([0; 5]);
    /// The multiplicative identity.
    pub(crate) const ONE: Self = Self([1, 0, 0, 0, 0]);

    /// An element from its canonical limbs of 51 bits, the form of the constants.
    pub(crate) const fn from_limbs51(limbs: [u64; 5]) -> Self {
        Self(limbs)
    }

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
    pub(super) fn reduce(&self) -> Self {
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

    /// `self + rhs`, limb by limb without a carry; loose.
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

    /// `self - rhs + 2 p`, limb by limb without a carry; loose. The limbs of `rhs` must not exceed those
    /// of `2 p`: `2^52 - 38` and four times `2^52 - 2`, which is true for tight ones.
    #[inline(always)]
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        const P2_0: u64 = 2 * ((1 << 51) - 19);
        const P2_N: u64 = 2 * ((1 << 51) - 1);
        debug_assert!(
            rhs.0[0] <= P2_0 && rhs.0[1..].iter().all(|&limb| limb <= P2_N),
            "the subtrahend is above 2 p"
        );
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

    /// Returns `rhs` if `choice` is true, else `self`, without branching.
    #[inline(always)]
    pub(crate) fn select(&self, rhs: &Self, choice: Mask) -> Self {
        let mut out = self.0;
        for (limb, &other) in out.iter_mut().zip(&rhs.0) {
            *limb ^= (*limb ^ other) & choice.0;
        }
        Self(out)
    }
}

#[cfg(test)]
mod tests;
