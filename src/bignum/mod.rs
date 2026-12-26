//! Fixed-width unsigned integers and constant-time Montgomery arithmetic.
//!
//! This module provides the modular arithmetic needed by MTProto public-key
//! operations: raw RSA public encryption, DH-2048 key agreement, and the SRP
//! 2FA proof. Integers have a fixed width of `L` 64-bit limbs chosen at compile
//! time ([`U2048`] and [`U4096`] are the supported aliases), so the running time
//! of every operation depends only on `L` and on explicitly public lengths, not
//! on the numeric values involved.
//!
//! # Constant-Time Scope
//!
//! - Montgomery multiplication, squaring, reduction, modular add/sub, and
//!   [`Modulus::pow_ct`] use no secret-dependent branches or memory indices.
//!   The fixed-window exponentiation always performs the same sequence of
//!   squarings and multiplications for a given public exponent *length*, and
//!   selects table entries by scanning the whole table with masks.
//! - Comparison helpers return [`Choice`] masks. Converting a `Choice` into a
//!   Rust `bool` (for example to return an error) is a deliberate declassify
//!   step; the APIs that do so document that the compared values are public.
//! - [`Modulus::new`] and [`Modulus::pow_public_vartime`] are variable time.
//!   They must only see public data (moduli and public exponents such as
//!   `65537`).
//!
//! Masks pass through [`core::hint::black_box`] as an optimisation barrier so
//! LLVM is less likely to turn mask arithmetic back into branches. That is a
//! best-effort measure, not a guarantee; see `audit/bignum.md` for the
//! produced-assembly review and dudect results.
//!
//! # Zeroization
//!
//! [`Uint`] is a plain value type without `Drop`, because most values handled
//! here are public. Exponentiation wipes its window table and accumulator before
//! returning; protocol modules wrap secret exponents and shared secrets in
//! types that wipe on drop. The per-call scratch of Montgomery multiplication
//! and squaring lives in stack arrays that later calls overwrite; it is not
//! wiped per operation (that cost dominated small kernels) and falls under the
//! same best-effort caveat as register copies and stack spills.

// Explicit limb indices mirror the multi-precision formulas (carry chains across
// several arrays), which reads more clearly than zipped iterators here.
#![allow(clippy::needless_range_loop)]

use core::fmt;

use crate::zeroize;

// Miri does not run assembly.
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
mod avx2;
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    any(target_arch = "aarch64", target_arch = "x86_64"),
    target_pointer_width = "64"
))]
mod blocks;
// The tests run it everywhere, with portable code for the instructions.
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    any(test, all(target_arch = "x86_64", target_pointer_width = "64"))
))]
mod ifma;
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "aarch64"
))]
#[rustfmt::skip]
pub(crate) mod product256;
#[cfg(test)]
pub(crate) mod tests;

/// Returns the value of a function of `blocks` from the function around it, where there are
/// kernels and they take integers of this width.
macro_rules! return_by_blocks {
    ($width:expr, $call:expr) => {
        #[cfg(all(
            feature = "asm",
            not(any(feature = "portable", miri)),
            any(target_arch = "aarch64", target_arch = "x86_64"),
            target_pointer_width = "64"
        ))]
        {
            if blocks::available($width) {
                return $call;
            }
        }
    };
}

/// 2048-bit unsigned integer (32 limbs), the MTProto RSA/DH/SRP width.
pub type U2048 = Uint<32>;

/// 4096-bit unsigned integer (64 limbs).
pub type U4096 = Uint<64>;

/// Window width in bits for [`Modulus::pow_ct`].
///
/// A 5-bit window needs a 32-entry table; for 2048-bit exponents this is the
/// usual sweet spot between table setup/scan cost and the number of
/// multiplications.
const WINDOW_BITS: usize = 5;
const TABLE_LEN: usize = 1 << WINDOW_BITS;

/// Stack that an operation with a secret 2048-bit exponent uses, for `ClearStack`: the table takes
/// 8 to 10 KiB of it. The code for AVX2 needs most, up to 47 KiB when built for size; `residue` checks this.
pub(crate) const WORK_STACK_2048: usize = if cfg!(target_arch = "x86_64") {
    56 * 1024
} else {
    24 * 1024
};

/// A constant-time boolean represented as an all-zero or all-one 64-bit mask.
///
/// `Choice` values are produced by comparisons in this module and consumed by
/// [`Uint::ct_select`]. Turning one into `bool` with [`Choice::declassify`] is
/// only appropriate when the compared values are public.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Choice(u64);

impl Choice {
    /// The `true` mask.
    pub const TRUE: Self = Self(u64::MAX);
    /// The `false` mask.
    pub const FALSE: Self = Self(0);

    /// Builds a mask from a bit that must be exactly `0` or `1`.
    #[inline]
    fn from_bit(bit: u64) -> Self {
        debug_assert!(bit <= 1);
        Self(barrier(0u64.wrapping_sub(bit)))
    }

    /// Converts the mask into a `bool`.
    ///
    /// This branches-friendly conversion leaks the value; call it only when the
    /// compared inputs are public (for example input validation of protocol
    /// values received from the network).
    #[inline]
    #[must_use]
    pub fn declassify(self) -> bool {
        self.0 != 0
    }

    /// Logical AND of two masks, constant time.
    #[inline]
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Logical OR of two masks, constant time.
    #[inline]
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Logical NOT of a mask, constant time.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Self {
        Self(!self.0)
    }
}

/// Optimisation barrier for mask values.
#[inline(always)]
fn barrier(value: u64) -> u64 {
    core::hint::black_box(value)
}

/// Returns an all-ones mask when `a == b`, constant time.
#[inline]
fn ct_eq_u64(a: u64, b: u64) -> u64 {
    let x = a ^ b;
    // `x | -x` has its top bit set iff `x != 0`.
    let nonzero = (x | x.wrapping_neg()) >> 63;
    barrier(nonzero.wrapping_sub(1))
}

/// `a + b + carry`, returning `(sum, carry_out)` with carries in `{0, 1}`.
#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = u128::from(a) + u128::from(b) + u128::from(carry);
    (t as u64, (t >> 64) as u64)
}

/// `a - b - borrow`, returning `(difference, borrow_out)` with borrows in `{0, 1}`.
#[inline(always)]
fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let t = u128::from(a)
        .wrapping_sub(u128::from(b))
        .wrapping_sub(u128::from(borrow));
    (t as u64, ((t >> 64) as u64) & 1)
}

/// `acc + a * b + carry`, returning `(low, high)`. Never overflows `u128`.
#[inline(always)]
fn mac(acc: u64, a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = u128::from(acc) + u128::from(a) * u128::from(b) + u128::from(carry);
    (t as u64, (t >> 64) as u64)
}

/// Errors returned by fixed-width integer and modular arithmetic APIs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// A byte string does not have the length required by the API.
    InvalidLength {
        /// Required length (or maximum length for padded constructors).
        expected: usize,
        /// Length that was supplied.
        got: usize,
    },
    /// The modulus is zero.
    ModulusZero,
    /// The modulus is even; Montgomery arithmetic needs an odd modulus.
    ModulusEven,
    /// The modulus is one; the residue ring would be trivial.
    ModulusOne,
    /// An operand is not reduced, i.e. it is greater than or equal to the modulus.
    InputNotReduced,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { expected, got } => {
                write!(
                    f,
                    "invalid integer length: expected {expected} bytes, got {got}"
                )
            }
            Self::ModulusZero => f.write_str("modulus is zero"),
            Self::ModulusEven => f.write_str("modulus is even"),
            Self::ModulusOne => f.write_str("modulus is one"),
            Self::InputNotReduced => f.write_str("operand is not less than the modulus"),
        }
    }
}

impl core::error::Error for Error {}

/// Fixed-width unsigned integer with `L` little-endian 64-bit limbs.
///
/// The width is part of the type; all arithmetic runs over every limb, so
/// numerically small values cost as much as full-width ones. `Uint` is `Copy`
/// and has no `Drop`: values holding secrets must be wiped by their owner (see
/// the module docs). `Debug` prints hex and must not be used on secret values.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Uint<const L: usize> {
    limbs: [u64; L],
}

impl<const L: usize> fmt::Debug for Uint<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Uint(0x")?;
        for limb in self.limbs.iter().rev() {
            write!(f, "{limb:016x}")?;
        }
        f.write_str(")")
    }
}

impl<const L: usize> Uint<L> {
    /// Width of the integer in bits.
    pub const BITS: usize = L * 64;
    /// Width of the integer in bytes.
    pub const BYTES: usize = L * 8;
    /// The value zero.
    pub const ZERO: Self = Self { limbs: [0; L] };
    /// The value one.
    pub const ONE: Self = {
        let mut limbs = [0; L];
        limbs[0] = 1;
        Self { limbs }
    };

    /// Creates an integer from little-endian limbs.
    #[inline]
    #[must_use]
    pub const fn from_limbs(limbs: [u64; L]) -> Self {
        Self { limbs }
    }

    /// Returns the little-endian limbs.
    #[inline]
    #[must_use]
    pub const fn limbs(&self) -> &[u64; L] {
        &self.limbs
    }

    /// Creates an integer from a single `u64` value.
    #[inline]
    #[must_use]
    pub const fn from_u64(value: u64) -> Self {
        let mut limbs = [0; L];
        limbs[0] = value;
        Self { limbs }
    }

    /// Returns `2^bit`, or [`Error::InvalidLength`] if `bit >= BITS`.
    ///
    /// `bit` is treated as public.
    pub fn power_of_two(bit: usize) -> Result<Self, Error> {
        if bit >= Self::BITS {
            return Err(Error::InvalidLength {
                expected: Self::BITS,
                got: bit,
            });
        }
        let mut out = Self::ZERO;
        out.limbs[bit / 64] = 1 << (bit % 64);
        Ok(out)
    }

    /// Parses a big-endian byte string of exactly [`Self::BYTES`] bytes.
    ///
    /// Returns [`Error::InvalidLength`] for any other length.
    pub fn from_be_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != Self::BYTES {
            return Err(Error::InvalidLength {
                expected: Self::BYTES,
                got: bytes.len(),
            });
        }
        Ok(Self::from_be_bytes_unchecked(bytes))
    }

    /// Parses a big-endian byte string of at most [`Self::BYTES`] bytes,
    /// left-padding it with zeros.
    ///
    /// The input length is treated as public (protocols send minimal-length
    /// encodings of public values). Returns [`Error::InvalidLength`] when the
    /// input is longer than [`Self::BYTES`], even if the extra leading bytes are
    /// zero, so callers cannot silently accept oversized encodings.
    pub fn from_be_bytes_padded(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > Self::BYTES {
            return Err(Error::InvalidLength {
                expected: Self::BYTES,
                got: bytes.len(),
            });
        }
        Ok(Self::from_be_bytes_unchecked(bytes))
    }

    /// Parses at most `BYTES` big-endian bytes; the caller checked the length.
    fn from_be_bytes_unchecked(bytes: &[u8]) -> Self {
        debug_assert!(bytes.len() <= Self::BYTES);
        let mut out = Self::ZERO;
        for (index, &byte) in bytes.iter().rev().enumerate() {
            out.limbs[index / 8] |= u64::from(byte) << ((index % 8) * 8);
        }
        out
    }

    /// Writes the value as exactly [`Self::BYTES`] big-endian bytes.
    ///
    /// Returns [`Error::InvalidLength`] if `out` has any other length; `out` is
    /// left untouched in that case.
    pub fn write_be_bytes(&self, out: &mut [u8]) -> Result<(), Error> {
        if out.len() != Self::BYTES {
            return Err(Error::InvalidLength {
                expected: Self::BYTES,
                got: out.len(),
            });
        }
        for (index, byte) in out.iter_mut().rev().enumerate() {
            *byte = (self.limbs[index / 8] >> ((index % 8) * 8)) as u8;
        }
        Ok(())
    }

    /// Returns the value as a big-endian array of `N == BYTES` bytes.
    ///
    /// The length is checked at compile time: instantiating this with
    /// `N != L * 8` fails to build.
    #[must_use]
    pub fn to_be_array<const N: usize>(&self) -> [u8; N] {
        const { assert!(N == L * 8, "array length must equal the integer width") };
        let mut out = [0u8; N];
        // Cannot fail: the length matches by the compile-time assertion.
        let _ = self.write_be_bytes(&mut out);
        out
    }

    /// Returns bit `index` (`0` = least significant) as `0` or `1`.
    ///
    /// `index` is public; the bit value is returned without branching. Indices
    /// at or above [`Self::BITS`] return `0`.
    #[inline]
    #[must_use]
    pub fn bit(&self, index: usize) -> u64 {
        if index >= Self::BITS {
            return 0;
        }
        (self.limbs[index / 64] >> (index % 64)) & 1
    }

    /// Returns the position of the highest set bit plus one (`0` for zero).
    ///
    /// Variable time: use only on public values.
    #[must_use]
    pub fn bit_len_vartime(&self) -> usize {
        for index in (0..L).rev() {
            if self.limbs[index] != 0 {
                return index * 64 + 64 - self.limbs[index].leading_zeros() as usize;
            }
        }
        0
    }

    /// Returns whether the value is zero, constant time.
    #[must_use]
    pub fn ct_is_zero(&self) -> Choice {
        let mut acc = 0u64;
        for &limb in &self.limbs {
            acc |= limb;
        }
        Choice(ct_eq_u64(acc, 0))
    }

    /// Returns whether `self == other`, constant time.
    #[must_use]
    pub fn ct_eq(&self, other: &Self) -> Choice {
        let mut acc = 0u64;
        for (&a, &b) in self.limbs.iter().zip(&other.limbs) {
            acc |= a ^ b;
        }
        Choice(ct_eq_u64(acc, 0))
    }

    /// Returns whether `self < other`, constant time.
    #[must_use]
    pub fn ct_lt(&self, other: &Self) -> Choice {
        let (_, borrow) = self.sub_borrow(other);
        Choice::from_bit(borrow)
    }

    /// Returns `if choice { a } else { b }`, constant time.
    #[must_use]
    pub fn ct_select(a: &Self, b: &Self, choice: Choice) -> Self {
        let mut out = *b;
        out.ct_assign(a, choice);
        out
    }

    /// Replaces `self` by `other` when `choice` is true, constant time.
    #[inline]
    pub fn ct_assign(&mut self, other: &Self, choice: Choice) {
        let mask = choice.0;
        for (dst, &src) in self.limbs.iter_mut().zip(&other.limbs) {
            *dst ^= (*dst ^ src) & mask;
        }
    }

    /// Returns `(self + other) mod 2^BITS` and the carry bit, constant time.
    #[must_use]
    pub fn add_carry(&self, other: &Self) -> (Self, u64) {
        let mut out = Self::ZERO;
        let mut carry = 0;
        for index in 0..L {
            (out.limbs[index], carry) = adc(self.limbs[index], other.limbs[index], carry);
        }
        (out, carry)
    }

    /// Returns `(self - other) mod 2^BITS` and the borrow bit, constant time.
    #[must_use]
    pub fn sub_borrow(&self, other: &Self) -> (Self, u64) {
        let mut out = Self::ZERO;
        let mut borrow = 0;
        for index in 0..L {
            (out.limbs[index], borrow) = sbb(self.limbs[index], other.limbs[index], borrow);
        }
        (out, borrow)
    }

    /// Returns `self >> 1`, constant time.
    #[must_use]
    pub fn shr1(&self) -> Self {
        let mut out = Self::ZERO;
        for index in 0..L {
            let high = if index + 1 < L {
                self.limbs[index + 1] << 63
            } else {
                0
            };
            out.limbs[index] = (self.limbs[index] >> 1) | high;
        }
        out
    }

    /// Returns the remainder of `self` modulo a small public divisor.
    ///
    /// Uses hardware division, which may be variable time: call it only on
    /// public values. Used for the MTProto quadratic-residue conditions and
    /// trial division of public DH primes.
    ///
    /// # Panics
    ///
    /// Panics if `divisor == 0`.
    #[must_use]
    pub fn rem_u64(&self, divisor: u64) -> u64 {
        assert!(divisor != 0, "division by zero");
        let mut rem = 0u128;
        for &limb in self.limbs.iter().rev() {
            rem = ((rem << 64) | u128::from(limb)) % u128::from(divisor);
        }
        rem as u64
    }

    /// Wipes the limbs with the crate's best-effort zeroization helper.
    pub(crate) fn zeroize(&mut self) {
        zeroize::u64s(&mut self.limbs);
    }
}

/// Adds `x * y` into `acc` (all little-endian limbs), returning the carry out.
///
/// `acc` must be at least `x.len() + y.len()` limbs long. Runs in time that
/// depends only on the three lengths. Used by SRP to form `a + u * x`.
pub(crate) fn add_product(acc: &mut [u64], x: &[u64], y: &[u64]) -> u64 {
    assert!(acc.len() >= x.len() + y.len());
    let mut top_carry = 0u64;
    for (i, &xi) in x.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &yj) in y.iter().enumerate() {
            (acc[i + j], carry) = mac(acc[i + j], xi, yj, carry);
        }
        // Propagate the row carry through the remaining limbs of `acc`.
        let mut k = i + y.len();
        while k < acc.len() {
            (acc[k], carry) = adc(acc[k], carry, 0);
            k += 1;
        }
        top_carry |= carry;
    }
    top_carry
}

/// An odd modulus with precomputed Montgomery constants.
///
/// Montgomery form uses `R = 2^(64 L)`. Construction validates the modulus and
/// performs variable-time precomputation, so the modulus is public by contract.
/// All arithmetic methods require operands below the modulus and return
/// [`Error::InputNotReduced`] otherwise; that check leaks only whether the
/// (public) operand is reduced.
#[derive(Clone)]
pub struct Modulus<const L: usize> {
    m: Uint<L>,
    /// `-m^{-1} mod 2^256`, for `L < 4` modulo `2^(64 L)`. The word by word code needs only the
    /// first word, `-m^{-1} mod 2^64`.
    m_inv: [u64; 4],
    /// `R^2 mod m`.
    r2: Uint<L>,
    /// `R mod m`, the Montgomery form of one.
    one: Uint<L>,
}

impl<const L: usize> fmt::Debug for Modulus<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Modulus").field(&self.m).finish()
    }
}

impl<const L: usize> Modulus<L> {
    /// Validates `m` and precomputes Montgomery constants.
    ///
    /// Returns [`Error::ModulusZero`], [`Error::ModulusEven`], or
    /// [`Error::ModulusOne`] for unusable moduli. Variable time; `m` must be
    /// public. Moduli shorter than the full width are allowed.
    pub fn new(m: Uint<L>) -> Result<Self, Error> {
        if m.ct_is_zero().declassify() {
            return Err(Error::ModulusZero);
        }
        if m.limbs[0] & 1 == 0 {
            return Err(Error::ModulusEven);
        }
        if m == Uint::ONE {
            return Err(Error::ModulusOne);
        }

        // Newton iteration for m0^{-1} mod 2^64. `m0` is its own inverse mod 8
        // for odd `m0`, and each step doubles the number of correct low bits:
        // 3 -> 6 -> 12 -> 24 -> 48 -> 96.
        let m0 = m.limbs[0];
        let mut inv = m0;
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        }
        debug_assert_eq!(m0.wrapping_mul(inv), 1);
        let m0inv = inv.wrapping_neg();
        // The other words of -m^{-1}, by long division: each one makes a word of 1 + m_inv m zero.
        let mut m_inv = [0u64; 4];
        let mut rest = [1u64, 0, 0, 0];
        for i in 0..L.min(4) {
            m_inv[i] = rest[i].wrapping_mul(m0inv);
            let mut carry = 0;
            for j in i..L.min(4) {
                (rest[j], carry) = mac(rest[j], m_inv[i], m.limbs[j - i], carry);
            }
        }

        let mut modulus = Self {
            m,
            m_inv,
            r2: Uint::ZERO,
            one: Uint::ZERO,
        };
        // R^2 mod m. With x = R * 2^k, REDC(x * x) = R * 2^(2k), so doublings are needed only up
        // to k = 64 * (the odd part of L), and log2 of the rest squarings bring k to 64 * L, which
        // is R * R. The doublings start from the top bit of m: that power of two is below m, as m
        // is odd and not one. Public modulus, so the per-step comparison may branch.
        let squarings = L.trailing_zeros();
        let top = m.bit_len_vartime() - 1;
        let mut r2 = Uint::ZERO;
        r2.limbs[top / 64] = 1 << (top % 64);
        for _ in top..Uint::<L>::BITS + 64 * (L >> squarings) {
            let (doubled, carry) = r2.add_carry(&r2);
            let (reduced, borrow) = doubled.sub_borrow(&m);
            r2 = if carry == 1 || borrow == 0 {
                reduced
            } else {
                doubled
            };
        }
        for _ in 0..squarings {
            r2 = modulus.mont_sqr(&r2);
        }
        modulus.r2 = r2;
        // R mod m = REDC(R^2 * 1).
        modulus.one = modulus.mont_reduce(&r2);
        Ok(modulus)
    }

    /// Returns the modulus value.
    #[inline]
    #[must_use]
    pub fn value(&self) -> &Uint<L> {
        &self.m
    }

    /// Returns `Ok(())` when `x < m`, otherwise [`Error::InputNotReduced`].
    ///
    /// The comparison runs in constant time, but the result is declassified;
    /// use it only on public operands or where rejection is public anyway.
    pub fn check_reduced(&self, x: &Uint<L>) -> Result<(), Error> {
        if x.ct_lt(&self.m).declassify() {
            Ok(())
        } else {
            Err(Error::InputNotReduced)
        }
    }

    /// Returns `x mod m` for any full-width `x`, constant time.
    ///
    /// This works because Montgomery reduction of `x * R^2` is correct for any
    /// `x < R` when `R^2 mod m < m`.
    #[must_use]
    pub fn reduce(&self, x: &Uint<L>) -> Uint<L> {
        let x_mont = self.mont_mul(x, &self.r2);
        self.mont_reduce(&x_mont)
    }

    /// Returns `(a + b) mod m`, constant time. Both operands must be `< m`.
    pub fn add(&self, a: &Uint<L>, b: &Uint<L>) -> Result<Uint<L>, Error> {
        self.check_reduced(a)?;
        self.check_reduced(b)?;
        Ok(self.add_reduced(a, b))
    }

    /// Returns `(a - b) mod m`, constant time. Both operands must be `< m`.
    pub fn sub(&self, a: &Uint<L>, b: &Uint<L>) -> Result<Uint<L>, Error> {
        self.check_reduced(a)?;
        self.check_reduced(b)?;
        Ok(self.sub_reduced(a, b))
    }

    /// Returns `(a * b) mod m`, constant time. Both operands must be `< m`.
    pub fn mul(&self, a: &Uint<L>, b: &Uint<L>) -> Result<Uint<L>, Error> {
        self.check_reduced(a)?;
        self.check_reduced(b)?;
        // REDC(a * b) = a b R^-1; multiplying by R^2 in Montgomery form
        // restores a b.
        let t = self.mont_mul(a, b);
        Ok(self.mont_mul(&t, &self.r2))
    }

    /// Computes `base^exponent mod m` in constant time for a secret exponent.
    ///
    /// `exponent_be` is a big-endian byte string; its *length* is public and
    /// determines the running time, while its contents may be secret. The
    /// exponent may be longer than the modulus. An empty exponent yields `1`.
    /// `base` must be `< m` ([`Error::InputNotReduced`] otherwise).
    ///
    /// Uses a fixed 5-bit window: the table `base^0 .. base^31` is built in
    /// Montgomery form, every window performs five squarings (except the
    /// first) and one multiplication by a table entry chosen by a full masked
    /// scan, including the multiplication by `base^0` for zero windows.
    pub fn pow_ct(&self, base: &Uint<L>, exponent_be: &[u8]) -> Result<Uint<L>, Error> {
        self.check_reduced(base)?;
        let bits = exponent_be.len() * 8;
        Ok(self.pow_ct_bits(base, bits, |index| {
            let byte = exponent_be[exponent_be.len() - 1 - index / 8];
            u64::from((byte >> (index % 8)) & 1)
        }))
    }

    /// Computes `base^exponent mod m` in constant time for a secret
    /// full-width exponent.
    ///
    /// Equivalent to [`Self::pow_ct`] with the exponent's [`Uint::BYTES`]-byte
    /// big-endian encoding.
    pub fn pow_ct_uint(&self, base: &Uint<L>, exponent: &Uint<L>) -> Result<Uint<L>, Error> {
        self.check_reduced(base)?;
        Ok(self.pow_ct_bits(base, Uint::<L>::BITS, |index| exponent.bit(index)))
    }

    /// Fixed-window exponentiation over `bits` exponent bits given by `bit`.
    ///
    /// `bit(i)` must return the exponent bit `i` (LSB = 0) as `0` or `1`
    /// without branching on its value. The schedule depends only on `bits`.
    fn pow_ct_bits(&self, base: &Uint<L>, bits: usize, bit: impl Fn(usize) -> u64) -> Uint<L> {
        let windows = bits.div_ceil(WINDOW_BITS);
        let window = |window: usize| {
            let low = window * WINDOW_BITS;
            // Bits past the top of the exponent are zero; the bound is public.
            (0..WINDOW_BITS.min(bits - low))
                .fold(0, |index, offset| index | (bit(low + offset) << offset))
        };
        #[cfg(all(
            feature = "asm",
            not(any(feature = "portable", miri)),
            target_arch = "x86_64",
            target_pointer_width = "64"
        ))]
        if windows > 0 {
            if let Some(power) = ifma::power(self, base, windows, window) {
                return power;
            }
            if let Some(power) = avx2::power(self, base, windows, window) {
                return power;
            }
        }
        self.pow_by_words(base, windows, window)
    }

    /// [`Self::pow_ct_bits`] on words of 64 bits: `window(i)` is the number in the window `i` of the exponent.
    fn pow_by_words(
        &self,
        base: &Uint<L>,
        windows: usize,
        window: impl Fn(usize) -> u64,
    ) -> Uint<L> {
        let mut table = [Uint::<L>::ZERO; TABLE_LEN];
        table[0] = self.one;
        table[1] = self.mont_mul(base, &self.r2);
        for index in 2..TABLE_LEN {
            table[index] = if index % 2 == 0 {
                self.mont_sqr(&table[index / 2])
            } else {
                self.mont_mul(&table[index - 1], &table[1])
            };
        }

        let mut acc = self.one;
        let mut entry = Uint::<L>::ZERO;
        for at in (0..windows).rev() {
            if at + 1 != windows {
                for _ in 0..WINDOW_BITS {
                    acc = self.mont_sqr(&acc);
                }
            }
            ct_lookup(&table, window(at), &mut entry);
            acc = self.mont_mul(&acc, &entry);
        }

        let result = self.mont_reduce(&acc);
        for value in &mut table {
            value.zeroize();
        }
        acc.zeroize();
        entry.zeroize();
        result
    }

    /// Computes `base^exponent mod m` with a **variable-time** exponent.
    ///
    /// Only for public exponents such as the RSA public exponent `65537` or
    /// Miller–Rabin witnesses on public candidates. Running time reveals the
    /// exponent's bit length and Hamming weight. `base` must be `< m`.
    pub fn pow_public_vartime(&self, base: &Uint<L>, exponent_be: &[u8]) -> Result<Uint<L>, Error> {
        self.check_reduced(base)?;
        let bit = |index: usize| {
            let byte = exponent_be[exponent_be.len() - 1 - index / 8];
            (byte >> (index % 8)) & 1 == 1
        };
        let Some(top) = (0..exponent_be.len() * 8).rev().find(|&index| bit(index)) else {
            return Ok(Uint::ONE);
        };
        let base_mont = self.mont_mul(base, &self.r2);
        let mut acc = base_mont;
        for index in (0..top).rev() {
            acc = self.mont_sqr(&acc);
            if bit(index) {
                if index == 0 {
                    // The plain base takes the result out of Montgomery form at once.
                    return Ok(self.mont_mul(&acc, base));
                }
                acc = self.mont_mul(&acc, &base_mont);
            }
        }
        Ok(self.mont_reduce(&acc))
    }

    /// `(a + b) mod m` for reduced operands, constant time.
    pub(crate) fn add_reduced(&self, a: &Uint<L>, b: &Uint<L>) -> Uint<L> {
        let (sum, carry) = a.add_carry(b);
        let (reduced, borrow) = sum.sub_borrow(&self.m);
        // Keep the reduced value if the sum overflowed or was >= m.
        let keep_reduced = carry | (borrow ^ 1);
        Uint::ct_select(&reduced, &sum, Choice::from_bit(keep_reduced))
    }

    /// `(a - b) mod m` for reduced operands, constant time.
    pub(crate) fn sub_reduced(&self, a: &Uint<L>, b: &Uint<L>) -> Uint<L> {
        let (diff, borrow) = a.sub_borrow(b);
        let (wrapped, _) = diff.add_carry(&self.m);
        Uint::ct_select(&wrapped, &diff, Choice::from_bit(borrow))
    }

    /// Montgomery multiplication `a * b * R^-1 mod m`, constant time. Requires `b < m`; `a` may be
    /// any integer of this width.
    #[must_use]
    pub fn mont_mul(&self, a: &Uint<L>, b: &Uint<L>) -> Uint<L> {
        return_by_blocks!(L, blocks::mul(a, b, self));
        self.mont_mul_portable(a, b)
    }

    /// [`Self::mont_mul`] word by word.
    ///
    /// Fused CIOS: each outer step adds `a_i * b` and `u_i * m` in one pass
    /// over the limbs and shifts by one limb. Requires `b < m` and `a < R`;
    /// then every intermediate stays below `2m`, so the running value fits in
    /// `L` limbs plus one carry bit, and the final masked subtraction gives a
    /// fully reduced result.
    fn mont_mul_portable(&self, a: &Uint<L>, b: &Uint<L>) -> Uint<L> {
        let m = &self.m.limbs;
        let b = &b.limbs;
        let mut t = [0u64; L];
        // Carry bit above `t`; always 0 or 1 because t < 2m < 2R.
        let mut t_hi = 0u64;
        for &ai in &a.limbs {
            let (s0, mut c1) = mac(t[0], ai, b[0], 0);
            let u = s0.wrapping_mul(self.m_inv[0]);
            // Low word of s0 + u * m0 is zero by the choice of u.
            let (_, mut c2) = mac(s0, u, m[0], 0);
            for j in 1..L {
                let s;
                (s, c1) = mac(t[j], ai, b[j], c1);
                (t[j - 1], c2) = mac(s, u, m[j], c2);
            }
            let (s, carry_a) = adc(t_hi, c1, 0);
            let (s, carry_b) = adc(s, c2, 0);
            t[L - 1] = s;
            t_hi = carry_a + carry_b;
        }
        self.final_subtract(Uint::from_limbs(t), t_hi)
    }

    /// Montgomery squaring `a^2 * R^-1 mod m`, constant time. Requires `a < m`.
    ///
    /// With assembly kernels this takes half the partial products. In portable Rust a dedicated
    /// squaring measured slower than the multiplier, so there it is one; see `audit/bignum.md`.
    #[inline]
    #[must_use]
    pub fn mont_sqr(&self, a: &Uint<L>) -> Uint<L> {
        return_by_blocks!(L, blocks::square(a, self));
        self.mont_mul_portable(a, a)
    }

    /// `a * R^-1 mod m`, constant time: takes any `a < R` out of Montgomery form.
    fn mont_reduce(&self, a: &Uint<L>) -> Uint<L> {
        return_by_blocks!(L, blocks::from_montgomery(a, self));
        self.mont_mul_portable(a, &Uint::ONE)
    }

    /// Maps `value + high * R` (known to be `< 2m`, `high ∈ {0, 1}`) into
    /// `[0, m)` with a masked subtraction.
    #[inline]
    fn final_subtract(&self, value: Uint<L>, high: u64) -> Uint<L> {
        let (reduced, borrow) = value.sub_borrow(&self.m);
        // Subtract when the value overflowed R or is >= m.
        let keep_reduced = high | (borrow ^ 1);
        Uint::ct_select(&reduced, &value, Choice::from_bit(keep_reduced))
    }
}

/// Copies `table[index]` into `out` by scanning every entry with masks.
///
/// The memory access pattern is independent of `index`.
fn ct_lookup<const L: usize>(table: &[Uint<L>; TABLE_LEN], index: u64, out: &mut Uint<L>) {
    *out = Uint::ZERO;
    for (position, entry) in table.iter().enumerate() {
        let mask = ct_eq_u64(position as u64, index);
        for (dst, &src) in out.limbs.iter_mut().zip(&entry.limbs) {
            *dst |= src & mask;
        }
    }
}
