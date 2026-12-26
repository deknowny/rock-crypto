//! Constant-time Montgomery arithmetic modulo a fixed odd prime of `64 N`
//! bits, shared by the P-256 (`N = 4`) and P-384 (`N = 6`) base fields and
//! scalar fields.
//!
//! # Representation
//!
//! An [`Elem`] stores `a R mod m` (`R = 2^(64 N)`) in `N` little-endian `u64`
//! limbs and is always fully reduced (`< m`). Multiplication is word-serial
//! Montgomery (CIOS) with `u64 x u64 -> u128` products and one masked final
//! subtraction; addition and subtraction keep the `< m` invariant with one
//! masked correction each. Every modulus used here has its top bit set, so
//! `R mod m = 2^(64 N) - m` and the integer `2^(64 N) - 1 < 2m`.
//!
//! # Constant time
//!
//! No function branches on, or indexes memory by, element values. Carries
//! and borrows become all-zero/all-one masks with arithmetic only, the masks
//! pass through [`black_box`], and conditional operations take a [`Mask`].
//! Inversion is Fermat's little theorem with the public exponent `m - 2`
//! (fixed 4-bit window: the window values come from the public exponent,
//! never from the element), or division steps (`divsteps`) where a field says so. Decoding reports whether the input was
//! canonical; that bit is the only output that
//! depends on the value, and callers treat it as public (it is the
//! accept/reject result). See `audit/nist.md`.
//!
//! Constants (`-m^-1 mod 2^64`, `R mod m`, `R^2 mod m`, Montgomery forms of
//! curve constants) are computed by `const fn`s at compile time from the
//! modulus limbs, so there are no hand-pasted derived values.

use core::hint::black_box;
use core::marker::PhantomData;

use crate::curve25519::field::Mask;
use crate::zeroize;

/// `a + b + carry`, returning `(sum, carry_out)` with `carry_out` in `{0, 1}`.
#[inline(always)]
pub(super) const fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let sum = a as u128 + b as u128 + carry as u128;
    (sum as u64, (sum >> 64) as u64)
}

/// `a - b - borrow`, returning `(difference, borrow_out)` with `borrow_out`
/// in `{0, 1}`.
#[inline(always)]
pub(super) const fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let diff = (a as u128)
        .wrapping_sub(b as u128)
        .wrapping_sub(borrow as u128);
    (diff as u64, ((diff >> 64) as u64) & 1)
}

/// `acc + a * b + carry` as `(low, high)`; cannot overflow `u128`
/// (`(2^64 - 1) + (2^64 - 1)^2 + (2^64 - 1) = 2^128 - 1`).
#[inline(always)]
pub(super) const fn mac(acc: u64, a: u64, b: u64, carry: u64) -> (u64, u64) {
    let sum = acc as u128 + (a as u128) * (b as u128) + carry as u128;
    (sum as u64, (sum >> 64) as u64)
}

/// Reduces `hi 2^(64 N) + t` (`hi` in `{0, 1}`, value `< 2m`) to `[0, m)`
/// with one masked subtraction.
#[inline(always)]
pub(super) const fn reduce_once<const N: usize>(t: &[u64; N], hi: u64, m: &[u64; N]) -> [u64; N] {
    let mut d = [0u64; N];
    let mut borrow = 0;
    let mut i = 0;
    while i < N {
        let (x, b) = sbb(t[i], m[i], borrow);
        d[i] = x;
        borrow = b;
        i += 1;
    }
    // The value is below m exactly when `t - m` borrows and there is no
    // carry word: then keep `t`, otherwise take `t - m`.
    // Without the barrier LLVM sees that the mask has two values and turns the
    // loop below into a branch on it.
    let keep = black_box(0u64.wrapping_sub(borrow & (hi ^ 1)));
    let mut out = [0u64; N];
    i = 0;
    while i < N {
        out[i] = (t[i] & keep) | (d[i] & !keep);
        i += 1;
    }
    out
}

/// `(a + b) mod m` for `a, b < m`.
#[inline(always)]
pub(super) const fn add_mod<const N: usize>(a: &[u64; N], b: &[u64; N], m: &[u64; N]) -> [u64; N] {
    let mut s = [0u64; N];
    let mut carry = 0;
    let mut i = 0;
    while i < N {
        let (x, c) = adc(a[i], b[i], carry);
        s[i] = x;
        carry = c;
        i += 1;
    }
    reduce_once(&s, carry, m)
}

/// `(a - b) mod m` for `a, b < m`: subtract, then add `m` under the borrow
/// mask.
#[inline(always)]
pub(super) const fn sub_mod<const N: usize>(a: &[u64; N], b: &[u64; N], m: &[u64; N]) -> [u64; N] {
    let mut d = [0u64; N];
    let mut borrow = 0;
    let mut i = 0;
    while i < N {
        let (x, b2) = sbb(a[i], b[i], borrow);
        d[i] = x;
        borrow = b2;
        i += 1;
    }
    let mask = black_box(0u64.wrapping_sub(borrow));
    let mut carry = 0;
    i = 0;
    while i < N {
        let (x, c) = adc(d[i], m[i] & mask, carry);
        d[i] = x;
        carry = c;
        i += 1;
    }
    d
}

/// Montgomery product `a b R^-1 mod m` (CIOS) for `a, b < m`.
///
/// The accumulator `t` has two extra words (`hi`, `hi2`); after each
/// multiply-and-reduce round `t < 2m`, so the final value needs one masked
/// subtraction.
#[inline(always)]
pub(super) const fn mont_mul<const N: usize>(
    a: &[u64; N],
    b: &[u64; N],
    md: &Modulus<N>,
) -> [u64; N] {
    let m = &md.m;
    let mut t = [0u64; N];
    let mut hi = 0u64;
    let mut i = 0;
    while i < N {
        // t += a * b[i]
        let mut carry = 0;
        let mut j = 0;
        while j < N {
            let (lo, c) = mac(t[j], a[j], b[i], carry);
            t[j] = lo;
            carry = c;
            j += 1;
        }
        let (h, hi2) = adc(hi, carry, 0);
        hi = h;

        // t = (t + u m) / 2^64 with u chosen so the low word cancels.
        let u = t[0].wrapping_mul(md.n0);
        let (_, mut carry) = mac(t[0], u, m[0], 0);
        j = 1;
        while j < N {
            let (lo, c) = mac(t[j], u, m[j], carry);
            t[j - 1] = lo;
            carry = c;
            j += 1;
        }
        let (lo, c) = adc(hi, carry, 0);
        t[N - 1] = lo;
        hi = hi2 + c;
        i += 1;
    }
    reduce_once(&t, hi, m)
}

/// A modulus with its Montgomery constants. Built at compile time by
/// [`Modulus::new`].
pub(crate) struct Modulus<const N: usize> {
    /// The modulus `m` (odd, top bit set), little-endian limbs.
    pub(crate) m: [u64; N],
    /// `-m^-1 mod 2^64`.
    pub(super) n0: u64,
    /// `R mod m`: the Montgomery form of 1.
    r: [u64; N],
    /// `R^2 mod m`: converts canonical values into Montgomery form.
    pub(super) r2: [u64; N],
}

impl<const N: usize> Modulus<N> {
    /// Derives the Montgomery constants of `m`. `m` must be odd with its top
    /// bit set (checked at compile time through the `assert!`s).
    pub(crate) const fn new(m: [u64; N]) -> Self {
        assert!(m[0] & 1 == 1);
        assert!(m[N - 1] >> 63 == 1);
        // Newton iteration: each step doubles the number of correct low bits
        // of m^-1 mod 2^64 (1 -> 2 -> ... -> 64).
        let mut inv: u64 = 1;
        let mut i = 0;
        while i < 6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(m[0].wrapping_mul(inv)));
            i += 1;
        }
        assert!(m[0].wrapping_mul(inv) == 1);
        // R mod m = 2^(64 N) - m because m > 2^(64 N - 1).
        let mut r = [0u64; N];
        let mut borrow = 0;
        i = 0;
        while i < N {
            let (x, b) = sbb(0, m[i], borrow);
            r[i] = x;
            borrow = b;
            i += 1;
        }
        // R^2 mod m by doubling R mod m another 64 N times.
        let mut r2 = r;
        i = 0;
        while i < 64 * N {
            r2 = add_mod(&r2, &r2, &m);
            i += 1;
        }
        Self {
            m,
            n0: inv.wrapping_neg(),
            r,
            r2,
        }
    }
}

/// Supplies the modulus of a field. Implemented by zero-sized marker types,
/// one per modulus, so elements of different fields cannot be mixed.
pub(crate) trait FieldParams<const N: usize>: Copy + 'static {
    /// The modulus and its Montgomery constants.
    const MODULUS: Modulus<N>;

    /// `a b / R mod m` for `a, b < m`, below `m`, in constant time.
    #[inline(always)]
    fn mont_mul(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        mont_mul(a, b, &Self::MODULUS)
    }

    /// `a^2 / R mod m` for `a < m`, below `m`, in constant time.
    #[inline(always)]
    fn mont_square(a: &[u64; N]) -> [u64; N] {
        Self::mont_mul(a, a)
    }

    /// `a + b mod m` for `a, b < m`, in constant time.
    #[inline(always)]
    fn add(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        add_mod(a, b, &Self::MODULUS.m)
    }

    /// `a - b mod m` for `a, b < m`, in constant time.
    #[inline(always)]
    fn sub(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
        sub_mod(a, b, &Self::MODULUS.m)
    }

    /// `x^(m - 2)`, in constant time.
    #[inline(always)]
    fn invert(x: &Elem<Self, N>) -> Elem<Self, N> {
        x.invert_by_windows()
    }

    /// The same for a public `x`, in any time.
    #[inline(always)]
    fn invert_vartime(x: &Elem<Self, N>) -> Elem<Self, N> {
        Self::invert(x)
    }
}

/// An element of the field described by `F`, in Montgomery form, fully
/// reduced. `Copy` for arithmetic convenience; holders of secret values wipe
/// them with [`Elem::zeroize`].
#[derive(Clone, Copy)]
pub(crate) struct Elem<F: FieldParams<N>, const N: usize> {
    limbs: [u64; N],
    field: PhantomData<F>,
}

impl<F: FieldParams<N>, const N: usize> Elem<F, N> {
    /// The additive identity.
    pub(crate) const ZERO: Self = Self::from_mont_limbs([0; N]);
    /// The multiplicative identity (`R mod m`).
    pub(crate) const ONE: Self = Self::from_mont_limbs(F::MODULUS.r);
    /// Encoded length in bytes.
    pub(crate) const BYTES: usize = 8 * N;

    /// Wraps limbs that are in Montgomery form and `< m` already.
    pub(super) const fn from_mont_limbs(limbs: [u64; N]) -> Self {
        Self {
            limbs,
            field: PhantomData,
        }
    }

    /// The limbs in Montgomery form.
    pub(super) const fn mont_limbs(&self) -> [u64; N] {
        self.limbs
    }

    /// Converts canonical little-endian limbs (`< m`, caller-checked) into
    /// Montgomery form. Usable in constants.
    pub(crate) const fn from_canonical_limbs(limbs: [u64; N]) -> Self {
        Self::from_mont_limbs(mont_mul(&limbs, &F::MODULUS.r2, &F::MODULUS))
    }

    /// Reads `8 N` big-endian bytes into limbs (no reduction).
    ///
    /// # Panics
    ///
    /// Panics if `bytes.len() != 8 N` (a caller bug: lengths are fixed per
    /// curve and checked at the public API).
    fn limbs_from_be(bytes: &[u8]) -> [u64; N] {
        assert_eq!(bytes.len(), Self::BYTES);
        let mut limbs = [0u64; N];
        for (i, limb) in limbs.iter_mut().enumerate() {
            let start = Self::BYTES - 8 * (i + 1);
            let mut word = [0u8; 8];
            word.copy_from_slice(&bytes[start..start + 8]);
            *limb = u64::from_be_bytes(word);
        }
        limbs
    }

    /// Mask that is true iff the little-endian limbs are `< m`, computed as
    /// the borrow of `limbs - m` without branches.
    fn is_canonical(limbs: &[u64; N]) -> Mask {
        let mut borrow = 0;
        for (limb, m) in limbs.iter().zip(F::MODULUS.m.iter()) {
            borrow = sbb(*limb, *m, borrow).1;
        }
        Mask::from_bit(borrow)
    }

    /// Strict decoding of `8 N` big-endian bytes: returns the element and a
    /// mask that is true iff the value was `< m`. On a false mask the
    /// returned element is zero. Constant time in the value.
    pub(crate) fn from_be_bytes_ct(bytes: &[u8]) -> (Self, Mask) {
        let mut limbs = Self::limbs_from_be(bytes);
        let ok = Self::is_canonical(&limbs);
        for limb in limbs.iter_mut() {
            *limb &= ok.0;
        }
        let out = Self::from_canonical_limbs(limbs);
        zeroize::u64s(&mut limbs);
        (out, ok)
    }

    /// Strict decoding for public inputs: `None` unless the value is `< m`.
    pub(crate) fn from_be_bytes(bytes: &[u8]) -> Option<Self> {
        let (value, ok) = Self::from_be_bytes_ct(bytes);
        // The canonical/non-canonical outcome is the public result.
        if ok.bit() == 1 { Some(value) } else { None }
    }

    /// Canonical little-endian limbs to an element, or `None` if they are
    /// `>= m`. For public values (the canonical check is the public result).
    pub(crate) fn from_limbs_vartime(limbs: &[u64; N]) -> Option<Self> {
        if Self::is_canonical(limbs).bit() == 1 {
            Some(Self::from_canonical_limbs(*limbs))
        } else {
            None
        }
    }

    /// Decodes any `8 N` big-endian bytes, reducing mod `m` (one masked
    /// subtraction suffices because `2^(64 N) < 2m`).
    pub(crate) fn from_be_bytes_reduced(bytes: &[u8]) -> Self {
        let mut limbs = Self::limbs_from_be(bytes);
        let mut reduced = reduce_once(&limbs, 0, &F::MODULUS.m);
        let out = Self::from_canonical_limbs(reduced);
        zeroize::u64s(&mut limbs);
        zeroize::u64s(&mut reduced);
        out
    }

    /// The canonical value (`< m`) as little-endian limbs.
    pub(crate) fn to_canonical_limbs(self) -> [u64; N] {
        let mut one = [0u64; N];
        one[0] = 1;
        mont_mul(&self.limbs, &one, &F::MODULUS)
    }

    /// Writes the canonical big-endian encoding into `out` (`8 N` bytes).
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != 8 N`.
    pub(crate) fn write_be_bytes(&self, out: &mut [u8]) {
        assert_eq!(out.len(), Self::BYTES);
        let mut limbs = self.to_canonical_limbs();
        for (i, limb) in limbs.iter().enumerate() {
            let start = Self::BYTES - 8 * (i + 1);
            out[start..start + 8].copy_from_slice(&limb.to_be_bytes());
        }
        zeroize::u64s(&mut limbs);
    }

    /// `self + rhs`.
    #[inline]
    pub(crate) fn add(&self, rhs: &Self) -> Self {
        Self::from_mont_limbs(F::add(&self.limbs, &rhs.limbs))
    }

    /// `self - rhs`.
    #[inline]
    pub(crate) fn sub(&self, rhs: &Self) -> Self {
        Self::from_mont_limbs(F::sub(&self.limbs, &rhs.limbs))
    }

    /// `-self`.
    #[inline]
    pub(crate) fn neg(&self) -> Self {
        Self::ZERO.sub(self)
    }

    /// `2 self`.
    #[inline]
    pub(crate) fn double(&self) -> Self {
        self.add(self)
    }

    /// `self / 2`: `(self + m) / 2` for odd limbs, which is below `m` too.
    #[inline]
    pub(crate) fn half(&self) -> Self {
        let odd = Mask::from_bit(self.limbs[0] & 1);
        let mut limbs = [0u64; N];
        let mut carry = 0;
        for ((out, a), m) in limbs.iter_mut().zip(&self.limbs).zip(&F::MODULUS.m) {
            (*out, carry) = adc(*a, m & odd.0, carry);
        }
        for i in 0..N {
            let above = if i + 1 < N { limbs[i + 1] } else { carry };
            limbs[i] = (limbs[i] >> 1) | (above << 63);
        }
        Self::from_mont_limbs(limbs)
    }

    /// `self * rhs`.
    #[inline]
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        Self::from_mont_limbs(F::mont_mul(&self.limbs, &rhs.limbs))
    }

    /// `self^2`.
    #[inline]
    pub(crate) fn square(&self) -> Self {
        Self::from_mont_limbs(F::mont_square(&self.limbs))
    }

    /// `self^(m - 2)`, which is `self^-1` for non-zero `self` (`m` prime)
    /// and zero for zero.
    pub(crate) fn invert(&self) -> Self {
        F::invert(self)
    }

    /// [`Elem::invert`] for a public value, in any time.
    pub(crate) fn invert_vartime(&self) -> Self {
        F::invert_vartime(self)
    }

    /// [`Elem::invert`] for every modulus.
    ///
    /// Fixed 4-bit window over the public exponent: 16 table entries, then
    /// 4 squarings and one multiplication per exponent nibble. Table indices
    /// come from the exponent only, so the access pattern is independent of
    /// `self`.
    pub(super) fn invert_by_windows(&self) -> Self {
        let mut exponent = F::MODULUS.m;
        // m is odd and > 2, so subtracting 2 from the low limb cannot borrow
        // (m[0] is odd and every modulus here has m[0] >= 3).
        exponent[0] -= 2;
        let mut table = [Self::ONE; 16];
        let mut power = Self::ONE;
        for entry in table.iter_mut().skip(1) {
            power = power.mul(self);
            *entry = power;
        }
        power.zeroize();
        let mut acc = Self::ONE;
        for limb in exponent.iter().rev() {
            for shift in (0..16).rev() {
                for _ in 0..4 {
                    acc = acc.square();
                }
                let nibble = ((limb >> (4 * shift)) & 0xf) as usize;
                acc = acc.mul(&table[nibble]);
            }
        }
        for entry in table.iter_mut() {
            entry.zeroize();
        }
        acc
    }

    /// Mask that is true iff `self == 0`.
    pub(crate) fn is_zero(&self) -> Mask {
        let mut acc = 0u64;
        for limb in &self.limbs {
            acc |= limb;
        }
        Mask::eq_u64(acc, 0)
    }

    /// Mask that is true iff `self == rhs` (both are fully reduced, so limb
    /// equality is value equality).
    pub(crate) fn ct_eq(&self, rhs: &Self) -> Mask {
        let mut acc = 0u64;
        for (a, b) in self.limbs.iter().zip(rhs.limbs.iter()) {
            acc |= a ^ b;
        }
        Mask::eq_u64(acc, 0)
    }

    /// Returns `rhs` if `choice` is true, otherwise `self`, by masking.
    #[inline]
    pub(crate) fn select(&self, rhs: &Self, choice: Mask) -> Self {
        let mut limbs = self.limbs;
        for (out, b) in limbs.iter_mut().zip(rhs.limbs.iter()) {
            *out ^= (*out ^ b) & choice.0;
        }
        Self::from_mont_limbs(limbs)
    }

    /// Best-effort wipe (see `crate::zeroize`).
    pub(crate) fn zeroize(&mut self) {
        zeroize::u64s(&mut self.limbs);
    }
}

#[cfg(test)]
mod tests;
