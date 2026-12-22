//! Arithmetic modulo the Ed25519 group order
//! `L = 2^252 + 27742317777372353535851937790883648493`.
//!
//! Scalars are four little-endian `u64` limbs. Multiplication uses Montgomery
//! form (CIOS, `R = 2^256`) with a final masked subtraction, so every
//! operation runs in fixed time regardless of the values. Only
//! [`is_canonical`] is variable time, and it is applied to public signature
//! bytes.

use super::field::Mask;

/// `L` in little-endian 64-bit limbs.
const L: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// `-L^-1 mod 2^64` (Montgomery reduction constant).
const L_NEG_INV: u64 = 0xd2b5_1da3_1254_7e1b;

/// `R mod L` with `R = 2^256`.
const R1: [u64; 4] = [
    0xd6ec_3174_8d98_951d,
    0xc6ef_5bf4_737d_cf70,
    0xffff_ffff_ffff_fffe,
    0x0fff_ffff_ffff_ffff,
];

/// `R^2 mod L`.
const R2: [u64; 4] = [
    0xa406_11e3_449c_0f01,
    0xd00e_1ba7_6885_9347,
    0xceec_73d2_17f5_be65,
    0x0399_411b_7c30_9a3d,
];

/// A scalar fully reduced into `[0, L)`, wiped on drop.
pub(crate) struct Scalar([u64; 4]);

impl Drop for Scalar {
    fn drop(&mut self) {
        crate::zeroize::u64s(&mut self.0);
    }
}

fn load(bytes: &[u8]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (limb, chunk) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *limb = u64::from_le_bytes(*chunk);
    }
    out
}

/// Returns `t - L` if `t >= L`, else `t`, where `t = top * 2^256 + low` and
/// `t < 2L`. Fixed time: the borrow selects with a mask.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // limb index form mirrors the arithmetic
fn sub_l_if_ge(low: [u64; 4], top: u64) -> [u64; 4] {
    let mut diff = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = low[i].overflowing_sub(L[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        diff[i] = d2;
        borrow = (b1 | b2) as u64;
    }
    // t < L exactly when the 256-bit subtraction borrowed and top == 0.
    let keep = Mask::from_bit(borrow & (top ^ 1));
    let mut out = diff;
    for (o, &l) in out.iter_mut().zip(&low) {
        *o ^= (*o ^ l) & keep.0;
    }
    out
}

/// Montgomery product `a * b * 2^-256 mod L`.
///
/// Requires `a < 2^256` (any value) and `b < L`; then the pre-subtraction
/// result is below `2L` and one masked subtraction fully reduces it.
#[allow(clippy::needless_range_loop)] // limb index form mirrors the arithmetic
fn mont_mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut t = [0u64; 6];
    for &bi in b {
        // t += a * b[i]
        let mut carry = 0u64;
        for j in 0..4 {
            let uv = t[j] as u128 + (a[j] as u128) * (bi as u128) + carry as u128;
            t[j] = uv as u64;
            carry = (uv >> 64) as u64;
        }
        let uv = t[4] as u128 + carry as u128;
        t[4] = uv as u64;
        t[5] = (uv >> 64) as u64;

        // t = (t + m L) / 2^64 with m chosen so the low word cancels.
        let m = t[0].wrapping_mul(L_NEG_INV);
        let uv = t[0] as u128 + (m as u128) * (L[0] as u128);
        let mut carry = (uv >> 64) as u64;
        for j in 1..4 {
            let uv = t[j] as u128 + (m as u128) * (L[j] as u128) + carry as u128;
            t[j - 1] = uv as u64;
            carry = (uv >> 64) as u64;
        }
        let uv = t[4] as u128 + carry as u128;
        t[3] = uv as u64;
        t[4] = t[5] + (uv >> 64) as u64;
        t[5] = 0;
    }
    let out = sub_l_if_ge([t[0], t[1], t[2], t[3]], t[4]);
    crate::zeroize::u64s(&mut t);
    out
}

/// `(a + b) mod L` for `a, b < L` (the sum fits 254 bits).
#[allow(clippy::needless_range_loop)] // limb index form mirrors the arithmetic
fn add_mod(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut sum = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let uv = a[i] as u128 + b[i] as u128 + carry as u128;
        sum[i] = uv as u64;
        carry = (uv >> 64) as u64;
    }
    sub_l_if_ge(sum, carry)
}

impl Scalar {
    /// Reduces a 64-byte little-endian integer (a SHA-512 output) mod `L`.
    ///
    /// `x = hi 2^256 + lo`, so `x mod L = mont(hi, R^2) + mont(lo, R mod L)`.
    pub(crate) fn from_bytes_wide(bytes: &[u8; 64]) -> Self {
        let mut lo = load(&bytes[..32]);
        let mut hi = load(&bytes[32..]);
        let mut a = mont_mul(&hi, &R2);
        let mut b = mont_mul(&lo, &R1);
        let out = Self(add_mod(&a, &b));
        crate::zeroize::u64s(&mut lo);
        crate::zeroize::u64s(&mut hi);
        crate::zeroize::u64s(&mut a);
        crate::zeroize::u64s(&mut b);
        out
    }

    /// Returns `(k * a + self) mod L`, where `a` is any 256-bit integer given
    /// as 32 little-endian bytes (the clamped Ed25519 secret scalar).
    pub(crate) fn mul_add(&self, k: &Scalar, a: &[u8; 32]) -> Self {
        let mut a_limbs = load(a);
        // mont(a, k) = a k / R; mont(that, R^2) = a k.
        let mut ak_over_r = mont_mul(&a_limbs, &k.0);
        let mut ak = mont_mul(&ak_over_r, &R2);
        let out = Self(add_mod(&ak, &self.0));
        crate::zeroize::u64s(&mut a_limbs);
        crate::zeroize::u64s(&mut ak_over_r);
        crate::zeroize::u64s(&mut ak);
        out
    }

    /// Little-endian 32-byte encoding (canonical, `< L`).
    pub(crate) fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (chunk, limb) in out.as_chunks_mut::<8>().0.iter_mut().zip(self.0) {
            *chunk = limb.to_le_bytes();
        }
        out
    }
}

/// Returns whether 32 little-endian bytes encode an integer `< L`.
///
/// Variable time; use only on public data (the Ed25519 signature `S`).
pub(crate) fn is_canonical(bytes: &[u8; 32]) -> bool {
    let s = load(bytes);
    for i in (0..4).rev() {
        if s[i] != L[i] {
            return s[i] < L[i];
        }
    }
    false
}

#[cfg(test)]
mod tests;
