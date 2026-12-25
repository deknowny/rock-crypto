//! Arithmetic modulo `p = 2^130 - 5` for targets with a 32-bit multiplier.
//!
//! The same idea as in `wide.rs` with `Y = 2^32`: the clamped `r = r0 + r1 Y + r2 Y^2 + r3 Y^3` has
//! `r0, .., r3 < 2^28`, and `r1, r2, r3` are multiples of 4. With `s_j = 5 r_j / 4`, below
//! `1.25 * 2^28`, `Y^4 r_j = s_j (mod p)`. For `h = h0 + .. + h4 Y^4` with a small `h4` the
//! coefficient of `Y^k` in `h r` is
//!
//! ```text
//! k < 4:  the sum of h_i r_j for i + j = k and of h_i s_j for i + j = k + 4, j > 0
//! k = 4:  h4 r0
//! ```
//!
//! No sum exceeds `4.75 * 2^60` by more than a carry, so 64 bits hold it. Between blocks `h4 <= 4`.

/// `r` and `s`; `s[0]` is not used.
#[derive(Clone, Copy)]
pub(crate) struct Multiplier {
    r: [u32; 4],
    s: [u32; 4],
}

/// `h0` to `h4`.
pub(crate) type Sum = [u32; 5];

/// The bit that RFC 8439, section 2.5, adds above a block of 16 bytes, as a part of `h4`.
pub(crate) const FULL_BLOCK: u32 = 1;

#[inline(always)]
fn words(bytes: &[u8; 16]) -> [u32; 4] {
    let mut words = [0; 4];
    for (word, bytes) in words.iter_mut().zip(bytes.as_chunks().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    words
}

#[inline(always)]
fn product(a: u32, b: u32) -> u64 {
    u64::from(a) * u64::from(b)
}

impl Multiplier {
    /// Clamps the first half of a one-time key.
    #[inline(always)]
    pub(crate) fn new(r: &[u8; 16]) -> Self {
        let mut r = words(r);
        r[0] &= 0x0fff_ffff;
        let mut s = [0; 4];
        for (r, s) in r[1..].iter_mut().zip(&mut s[1..]) {
            *r &= 0x0fff_fffc;
            *s = *r + (*r >> 2);
        }
        Self { r, s }
    }

    /// Overwrites the multiplier in memory.
    #[cfg(not(target_pointer_width = "64"))]
    pub(crate) fn wipe(&mut self) {
        crate::zeroize::u32s(&mut self.r);
        crate::zeroize::u32s(&mut self.s);
    }

    /// `(h + block + top Y^4) r`, for `h4 <= 4` and `top <= 1`. The result has `h4 <= 4` again.
    #[inline(always)]
    pub(crate) fn absorb(&self, h: Sum, block: &[u8; 16], top: u32) -> Sum {
        let m = words(block);
        let mut x = [0; 4];
        let mut carry = 0;
        for i in 0..4 {
            carry += u64::from(h[i]) + u64::from(m[i]);
            x[i] = carry as u32;
            carry >>= 32;
        }
        let [x0, x1, x2, x3] = x;
        // At most 4 + 1 + 1 = 6.
        let x4 = h[4] + carry as u32 + top;

        let [r0, r1, r2, r3] = self.r;
        let [_, s1, s2, s3] = self.s;
        let columns = [
            product(x0, r0) + product(x1, s3) + product(x2, s2) + product(x3, s1),
            product(x0, r1) + product(x1, r0) + product(x2, s3) + product(x3, s2) + product(x4, s1),
            product(x0, r2) + product(x1, r1) + product(x2, r0) + product(x3, s3) + product(x4, s2),
            product(x0, r3) + product(x1, r2) + product(x2, r1) + product(x3, r0) + product(x4, s3),
        ];
        let mut d = [0; 4];
        let mut carry = 0;
        for (d, column) in d.iter_mut().zip(columns) {
            // Below 2^63.
            carry += column;
            *d = carry as u32;
            carry >>= 32;
        }
        // The carry is below 4.01 * 2^28: together less than 10.01 * 2^28 < 2^32.
        let d4 = x4 * r0 + carry as u32;

        // With d4 = 4 q + t: d4 Y^4 = 2^130 q + t Y^4 = 5 q + t Y^4 (mod p). Here 5 q < 2^32.
        let mut carry = u64::from((d4 & !3) + (d4 >> 2));
        for d in &mut d {
            carry += u64::from(*d);
            *d = carry as u32;
            carry >>= 32;
        }
        // At most 3 + 1.
        [d[0], d[1], d[2], d[3], (d4 & 3) + carry as u32]
    }
}

/// Overwrites the accumulator in memory.
#[cfg(not(target_pointer_width = "64"))]
pub(crate) fn wipe(h: &mut Sum) {
    crate::zeroize::u32s(h);
}

/// `(h mod p + pad) mod 2^128`, for `h4 <= 4`; the derivation is at `tag` in `wide.rs`.
#[inline(always)]
pub(crate) fn tag(h: Sum, pad: &[u8; 16]) -> [u8; 16] {
    let mut carry = 5;
    for word in &h[..4] {
        carry = (carry + u64::from(*word)) >> 32;
    }
    let q = (h[4] + carry as u32) >> 2;
    let mut out = [0; 16];
    let mut carry = u64::from(5 * q);
    for ((bytes, word), pad) in out.as_chunks_mut().0.iter_mut().zip(h).zip(words(pad)) {
        carry += u64::from(word) + u64::from(pad);
        *bytes = (carry as u32).to_le_bytes();
        carry >>= 32;
    }
    out
}
