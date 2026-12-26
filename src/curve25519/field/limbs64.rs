//! Elements as four words, `value = sum(word[i] * 2^(64 i))`, on assembly
//! kernels for AArch64.
//!
//! Every value of four words is allowed and stands for its residue mod `p`. Since
//! `2^256 = 38 (mod p)`, what goes over the words comes back 38 times.
//!
//! # Bounds
//!
//! - *tight*: below `2^255 + 2^26`. [`Fe::from_bytes`], [`Fe::mul`], [`Fe::square`],
//!   [`Fe::mul_small`], [`Fe::invert`] and [`Fe::neg`] return such values;
//! - *loose*: any four words. Every function accepts them, except that the second operand of
//!   [`Fe::add`] and [`Fe::sub`] has to be tight. Then folding the carry or borrow once is enough:
//!   `x + y - 2^256` is below `2^255 + 2^26`, so adding 38 does not carry again, and with a borrow
//!   `x - y + 2^256` is above `2^255 - 2^26`, so subtracting 38 does not borrow again.
//!   Debug builds check that operand.

use super::Mask;

#[rustfmt::skip]
mod aarch64;
use aarch64 as kernels;

/// An element of GF(2^255 - 19) in four words (see the module docs for the bounds).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fe(pub(super) [u64; 4]);

impl Fe {
    /// The additive identity.
    pub(crate) const ZERO: Self = Self([0; 4]);
    /// The multiplicative identity.
    pub(crate) const ONE: Self = Self([1, 0, 0, 0]);

    /// An element from its canonical limbs of 51 bits, the form of the constants.
    pub(crate) const fn from_limbs51(l: [u64; 5]) -> Self {
        Self([
            l[0] | (l[1] << 51),
            (l[1] >> 13) | (l[2] << 38),
            (l[2] >> 26) | (l[3] << 25),
            (l[3] >> 39) | (l[4] << 12),
        ])
    }

    /// Decodes 32 little-endian bytes, ignoring the most significant bit
    /// (RFC 7748 §5). Values in `[p, 2^255)` are accepted and represent
    /// `value - p`; callers needing canonical input must check separately.
    pub(crate) fn from_bytes(bytes: &[u8; 32]) -> Self {
        let mut words = [0; 4];
        for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*chunk);
        }
        words[3] &= u64::MAX >> 1;
        Self(words)
    }

    /// Returns the canonical 32-byte little-endian encoding (value fully
    /// reduced into `[0, p)`, top bit clear).
    pub(crate) fn to_bytes(self) -> [u8; 32] {
        // `x + small`, without the carry out of the words.
        let add = |mut x: [u64; 4], small: u64| {
            let mut carry = small;
            for word in &mut x {
                let (sum, overflow) = word.overflowing_add(carry);
                (*word, carry) = (sum, overflow as u64);
            }
            x
        };
        const LOW_63: u64 = u64::MAX >> 1;
        let mut h = self.0;
        // 2^255 = 19: afterwards h < 2^255 + 19.
        let top = h[3] >> 63;
        h[3] &= LOW_63;
        h = add(h, 19 * top);
        // h < 2p, and h >= p iff h + 19 >= 2^255. Then h - p = h + 19 - 2^255.
        let q = add(h, 19)[3] >> 63;
        h = add(h, 19 * q);
        h[3] &= LOW_63;
        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<8>().0.iter_mut().zip(h) {
            *chunk = word.to_le_bytes();
        }
        out
    }

    /// Whether the value is below `2^255 + 2^26`, for the assertions of debug builds.
    #[inline(always)]
    fn is_tight(&self) -> bool {
        let [w0, w1, w2, w3] = self.0;
        w3 < 1 << 63 || (w3 == 1 << 63 && w2 == 0 && w1 == 0 && w0 < 1 << 26)
    }

    /// `self + rhs` for a tight `rhs`; loose.
    #[inline(always)]
    pub(crate) fn add(&self, rhs: &Self) -> Self {
        debug_assert!(rhs.is_tight(), "the second operand is not tight");
        Self(kernels::add(&self.0, &rhs.0))
    }

    /// `self - rhs` for a tight `rhs`; loose.
    #[inline(always)]
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        debug_assert!(rhs.is_tight(), "the second operand is not tight");
        Self(kernels::sub(&self.0, &rhs.0))
    }

    /// `self` with a tight value.
    #[inline(always)]
    pub(super) fn reduce(&self) -> Self {
        self.mul_small(1)
    }

    /// `-self`, tight.
    #[inline(always)]
    pub(crate) fn neg(&self) -> Self {
        Self::ZERO.sub(&self.reduce()).reduce()
    }

    /// `self * rhs`, tight.
    #[inline(always)]
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        Self(kernels::mul(&self.0, &rhs.0))
    }

    /// `self^2`, tight.
    #[inline(always)]
    pub(crate) fn square(&self) -> Self {
        Self(kernels::square(&self.0))
    }

    /// `self * c` for a small public constant `c < 2^20`, tight.
    #[inline(always)]
    pub(crate) fn mul_small(&self, c: u32) -> Self {
        debug_assert!(c < 1 << 20);
        Self(kernels::mul_small(&self.0, c as u64))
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
