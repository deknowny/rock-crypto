//! Arithmetic modulo `p = 2^130 - 5` for targets with a 64-bit multiplier.
//!
//! Let `X = 2^64`. The clamping of RFC 8439, section 2.5, leaves `r = r0 + r1 X` with
//! `r0, r1 < 2^60` and `r1` a multiple of 4. The second fact gives a cheap reduction, because
//! `2^130 = 5 (mod p)`:
//!
//! ```text
//! X^2 r1 = 2^130 (r1 / 4) = 5 (r1 / 4) =: s1 (mod p),   an integer below 1.25 * 2^60.
//! ```
//!
//! For `h = h0 + h1 X + h2 X^2` with a small `h2` the product is then
//!
//! ```text
//! h r = (h0 r0 + h1 s1) + (h0 r1 + h1 r0 + h2 s1) X + h2 r0 X^2 (mod p),
//! ```
//!
//! four multiplications of 64 by 64 bits and two that fit into 64 bits. The four bits that the
//! clamping clears at the top leave room for all sums. Between blocks `h0` and `h1` are any 64-bit
//! words and `h2 <= 4`. The comments below bound each step from there; `scripts/poly1305_bounds.py`
//! computes the same bounds with exact integers, and debug builds check each addition.

/// `r` and `s1`.
#[derive(Clone, Copy)]
pub(crate) struct Multiplier {
    r0: u64,
    r1: u64,
    s1: u64,
}

/// `h0`, `h1` and `h2`.
pub(crate) type Sum = [u64; 3];

/// The bit that section 2.5 adds above a block of 16 bytes, as a part of `h2`.
pub(crate) const FULL_BLOCK: u64 = 1;

/// The low and the high half.
#[inline(always)]
fn halves(value: u128) -> (u64, u64) {
    (value as u64, (value >> 64) as u64)
}

#[inline(always)]
fn words(bytes: &[u8; 16]) -> (u64, u64) {
    halves(u128::from_le_bytes(*bytes))
}

#[inline(always)]
fn product(a: u64, b: u64) -> u128 {
    u128::from(a) * u128::from(b)
}

impl Multiplier {
    /// Clamps the first half of a one-time key.
    #[inline(always)]
    pub(crate) fn new(r: &[u8; 16]) -> Self {
        let (r0, r1) = words(r);
        let r1 = r1 & 0x0fff_fffc_0fff_fffc;
        Self {
            r0: r0 & 0x0fff_fffc_0fff_ffff,
            r1,
            s1: r1 + (r1 >> 2),
        }
    }

    /// Overwrites the multiplier in memory.
    pub(crate) fn wipe(&mut self) {
        crate::zeroize::u64(&mut self.r0);
        crate::zeroize::u64(&mut self.r1);
        crate::zeroize::u64(&mut self.s1);
    }

    /// `(h + block + top X^2) r`, for `h2 <= 4` and `top <= 1`. The result has `h2 <= 4` again.
    #[inline(always)]
    pub(crate) fn absorb(&self, h: Sum, block: &[u8; 16], top: u64) -> Sum {
        let (m0, m1) = words(block);
        let (h0, carry) = h[0].overflowing_add(m0);
        let (sum, carry) = halves(u128::from(h[1]) + u128::from(m1) + u128::from(carry));
        // At most 4 + 1 + 1 = 6.
        let (h1, h2) = (sum, h[2] + carry + top);

        // The words of the product are d0, d1 + e1 and d2, before the carries between them. The
        // products are below 2.25 * 2^124 and 2 * 2^124.
        let (d0, high0) = halves(product(h0, self.r0) + product(h1, self.s1));
        let (d1, high1) = halves(product(h0, self.r1) + product(h1, self.r0));
        // Below (2.25 + 6 * 1.25) * 2^60 and (2 + 6) * 2^60.
        let e1 = high0 + h2 * self.s1;
        let d2 = high1 + h2 * self.r0;

        // With d2 = 4 q + t: d2 X^2 = 2^130 q + t X^2 = 5 q + t X^2 (mod p). Here 5 q <= 10 * 2^60.
        // Not as (d2 & !3) + (d2 >> 2): LLVM added these to d0 one by one, and the carry had to be
        // computed with comparisons.
        let five_q = (d2 >> 2) * 5;
        // The carry out of d1 + e1 is not added to d2 first, for which 5 q would have to wait: it
        // belongs to X^2 and may as well stay in h2. So all carries are those of one sum.
        let (h0, carry) = d0.overflowing_add(five_q);
        let (h1, carry) = halves(u128::from(d1) + u128::from(e1) + u128::from(carry));
        // At most 3 + 1.
        [h0, h1, (d2 & 3) + carry]
    }
}

/// Overwrites the accumulator in memory.
pub(crate) fn wipe(h: &mut Sum) {
    crate::zeroize::u64s(h);
}

/// `(h mod p + pad) mod 2^128`, for `h2 <= 4`.
///
/// `h < 5 * 2^128 < 2 p`, so `h mod p = h - p q` where `q` is 1 if `h >= p` and 0 otherwise, and
/// `h >= p` means `h + 5 >= 2^130`. Modulo `2^128` the subtraction of `p q` is the addition of `5 q`.
#[inline(always)]
pub(crate) fn tag(h: Sum, pad: &[u8; 16]) -> [u8; 16] {
    let low = u128::from(h[0]) | u128::from(h[1]) << 64;
    let (_, carry) = low.overflowing_add(5);
    let q = (h[2] + u64::from(carry)) >> 2;
    low.wrapping_add(u128::from(5 * q))
        .wrapping_add(u128::from_le_bytes(*pad))
        .to_le_bytes()
}
