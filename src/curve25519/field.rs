//! Arithmetic in GF(2^255 - 19).
//!
//! There are two representations with the same functions: `limbs51`, five limbs in
//! portable Rust, and `limbs64`, four words on assembly kernels, which AArch64 uses.
//! AArch64 has no instruction for a whole 128-bit product, and four words take 16
//! products instead of 25. Neither representation is unique; only
//! [`Fe::to_bytes`] produces the canonical (fully reduced) encoding.
//!
//! # Bounds
//!
//! Sums and differences are only brought in range by the next multiplication. The callers
//! distinguish *tight* values, which multiplications return, and *loose* ones, which every
//! function accepts with these exceptions:
//!
//! - both representations: the second operand of [`Fe::sub`] is tight;
//! - `limbs64`: so is the second one of [`Fe::add`];
//! - `limbs51`: a value that is multiplied is a sum of few terms, see there.
//!
//! # Constant time
//!
//! No function here branches on, or indexes memory by, element values.
//! Conditional operations take a [`Mask`] (`0` or `u64::MAX`) and blend limbs
//! with bitwise operations. Inversion and square roots use fixed addition
//! chains. See `audit/curve25519.md`.

use core::hint::black_box;

// Miri does not run assembly.
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "aarch64"
))]
mod limbs64;
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "aarch64"
))]
pub(crate) use limbs64::Fe;
#[cfg(not(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "aarch64"
)))]
mod limbs51;
#[cfg(not(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "aarch64"
)))]
pub(crate) use limbs51::Fe;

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

impl Fe {
    /// `self^(2^k)` for public `k >= 1`.
    #[inline(always)]
    pub(crate) fn square_n(&self, k: u32) -> Self {
        let mut out = self.square();
        for _ in 1..k {
            out = out.square();
        }
        out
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

    /// Mask that is true iff `self == rhs` (mod p), for loose values.
    pub(crate) fn ct_eq(&self, rhs: &Self) -> Mask {
        self.sub(&rhs.reduce()).is_zero()
    }

    /// The low bit of the canonical encoding ("negative" in RFC 8032 terms).
    pub(crate) fn is_negative(&self) -> u64 {
        (self.to_bytes()[0] & 1) as u64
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

    /// Negates a tight `self` if `choice` is true; the result is loose.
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
