//! Poly1305 with the accumulator in two 64-bit words and the few bits above them, for the AEAD.
//!
//! ```text
//! h = h0 + h1*2^64 + h2*2^128
//! ```
//!
//! RFC 8439 clears the two low bits of the upper half `r1` of the key, so that `r1 / 4` is whole
//! and `2^128 h1 r1 = 2^130 h1 (r1 / 4) = 5 h1 (r1 / 4)` modulo `p = 2^130 - 5`. (That is what the
//! clamping is for: D. J. Bernstein, "The Poly1305-AES message-authentication code", 2005,
//! section 3.) A block takes four wide products, no power of `r` and no shift across two words,
//! which some x86_64 CPUs do slowly.
//!
//! Constant time: products, additions and shifts by constants; the last subtraction of `p` is by a
//! mask. Branches depend on lengths alone.
//!
//! # Bounds
//!
//! `r0, r1 < 2^60`, `s1 = r1 + r1 / 4 < 1.25 * 2^60`. Between blocks `h2 <= 4`; with the carry of
//! the message and its high bit `h2 <= 6` before the products. Then
//!
//! - `d0 = h0 r0 + h1 s1 < 2.25 * 2^124`;
//! - `d1 = h0 r1 + h1 r0 + h2 s1 + (d0 >> 64) < 2^125 + 2^64`, where `h2 s1 < 7.5 * 2^60` fits a word;
//! - `d2 = h2 r0 + (d1 >> 64) < 6 * 2^60 + 2^61 + 1`, below `2^63`;
//! - `5 (d2 >> 2) < 1.25 * 2^63`, which fits a word and is added to the two low words, so at most
//!   one is carried into `h2 = d2 mod 4`: again `h2 <= 4`.
//!
//! When `h2` is 4 the sum has just wrapped, so `h < 2^130 + 2^64 < 2p` and one subtraction of `p`
//! at the end is enough.

/// The state for one message. It has no `Drop`: the AEAD overwrites its whole stack.
#[derive(Clone, Copy)]
pub(crate) struct Blocks {
    r0: u64,
    r1: u64,
    s1: u64,
    h: u128,
    h2: u64,
    pad: u128,
}

#[inline(always)]
fn wide(a: u64, b: u64) -> u128 {
    u128::from(a) * u128::from(b)
}

impl Blocks {
    /// `h = (h + m + high * 2^128) r`.
    #[inline(always)]
    fn block(&mut self, m: u128, high: u64) {
        let (h, carry) = self.h.overflowing_add(m);
        let (h0, h1) = (h as u64, (h >> 64) as u64);
        let h2 = self.h2 + high + u64::from(carry);
        let d0 = wide(h0, self.r0) + wide(h1, self.s1);
        let d1 = wide(h0, self.r1) + wide(h1, self.r0) + u128::from(h2 * self.s1) + (d0 >> 64);
        let d2 = h2 * self.r0 + (d1 >> 64) as u64;
        let low = u128::from(d0 as u64) | d1 << 64;
        // 5 (d2 >> 2), as 4 (d2 >> 2) + (d2 >> 2).
        let (h, carry) = low.overflowing_add(u128::from((d2 & !3) + (d2 >> 2)));
        self.h = h;
        self.h2 = (d2 & 3) + u64::from(carry);
    }

    #[inline(always)]
    pub(crate) fn new(key: &[u8; 32]) -> Self {
        let [r, pad] = key.as_chunks::<16>().0 else {
            unreachable!("32 bytes")
        };
        let r = u128::from_le_bytes(*r) & 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffff;
        let (r0, r1) = (r as u64, (r >> 64) as u64);
        Self {
            r0,
            r1,
            s1: r1 + (r1 >> 2),
            h: 0,
            h2: 0,
            pad: u128::from_le_bytes(*pad),
        }
    }

    /// Absorbs two blocks.
    #[inline(always)]
    pub(crate) fn pair(&mut self, pair: &[u8; 32]) {
        for block in pair.as_chunks::<16>().0 {
            self.block(u128::from_le_bytes(*block), 1);
        }
    }

    /// Absorbs a block given as a little-endian number.
    #[inline(always)]
    pub(crate) fn number(&mut self, block: u128) {
        self.block(block, 1);
    }

    #[inline(always)]
    pub(crate) fn finish(self) -> [u8; 16] {
        // g = h + 5; if that reaches 2^130, h - p is g - 2^130.
        let (g, carry) = self.h.overflowing_add(5);
        let g2 = self.h2 + u64::from(carry);
        // The barrier keeps the mask a mask in the compiled code.
        let use_g = core::hint::black_box(0u64.wrapping_sub(g2 >> 2));
        let use_g = u128::from(use_g) | u128::from(use_g) << 64;
        let h = (self.h & !use_g) | (g & use_g);
        h.wrapping_add(self.pad).to_le_bytes()
    }
}

/// For the vector code, which takes limbs of 44 bits.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
impl Blocks {
    /// The limbs of `h + h2 * 2^128`: below `2^44`, `2^44` and `2^42 + 2^24`.
    #[inline(always)]
    pub(super) fn limbs(&self) -> [u64; 3] {
        const MASK: u64 = (1 << 44) - 1;
        [
            self.h as u64 & MASK,
            (self.h >> 44) as u64 & MASK,
            (self.h >> 88) as u64 | self.h2 << 40,
        ]
    }

    /// The limbs of `r` to `r^8`.
    #[inline(always)]
    pub(super) fn powers(&self) -> [[u64; 3]; 8] {
        let mut power = *self;
        (power.h, power.h2) = (u128::from(self.r0) | u128::from(self.r1) << 64, 0);
        let mut out = [power.limbs(); 8];
        for limbs in &mut out[1..] {
            power.block(0, 0);
            *limbs = power.limbs();
        }
        out
    }

    /// Sets the accumulator to `l0 + l1 * 2^44 + l2 * 2^88`, which are below `2^47`, `2^48` and
    /// `2^45`.
    #[inline(always)]
    pub(super) fn set_limbs(&mut self, [l0, l1, l2]: [u64; 3]) {
        let low = u128::from(l0) + (u128::from(l1) << 44);
        let (low, carry) = low.overflowing_add(u128::from(l2) << 88);
        // At most 2^5; from 2^130 on it comes back times 5.
        let top = (l2 >> 40) + u64::from(carry);
        let (h, carry) = low.overflowing_add(u128::from(5 * (top >> 2)));
        self.h = h;
        self.h2 = (top & 3) + u64::from(carry);
    }
}
