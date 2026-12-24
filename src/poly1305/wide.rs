//! Poly1305 for 64-bit targets: three limbs of 44/44/42 bits with
//! `u64 x u64 -> u128` products (the "donna-64" layout).
//!
//! ```text
//! h = h0 + h1*2^44 + h2*2^88
//! ```
//!
//! A block costs 9 wide multiplications instead of the 25 narrow ones of the
//! 5x26 layout in `portable.rs`, and 64-bit cores (AArch64 `MUL`/`UMULH`,
//! x86_64 `MULX`) execute them at full rate. Whole blocks are absorbed two at a
//! time as `h = (h + m1) r^2 + m2 r`, so the two products are independent and
//! the dependency chain is one multiply-reduce per two blocks.
//!
//! Constant time: no secret-dependent branches or table lookups; the final
//! conditional subtraction of `p = 2^130 - 5` uses masks. Branches depend only
//! on message length and update boundaries, which are public. `portable.rs`
//! stays the reference that the differential tests compare against. See
//! `audit/poly1305.md`.

use crate::zeroize;

const MASK_44: u64 = (1 << 44) - 1;
const MASK_42: u64 = (1 << 42) - 1;

/// Multiplier limbs and their `20 x` wrap factors (`2^132 = 4 * 2^130 = 20
/// mod p`, so a product landing at limb 3 folds back as `20 x` limb 0).
#[derive(Clone, Copy)]
struct Multiplier {
    r0: u64,
    r1: u64,
    r2: u64,
    s1: u64,
    s2: u64,
}

impl Multiplier {
    fn new(r0: u64, r1: u64, r2: u64) -> Self {
        Self {
            r0,
            r1,
            r2,
            s1: r1 * 20,
            s2: r2 * 20,
        }
    }

    fn wipe(&mut self) {
        zeroize::u64(&mut self.r0);
        zeroize::u64(&mut self.r1);
        zeroize::u64(&mut self.r2);
        zeroize::u64(&mut self.s1);
        zeroize::u64(&mut self.s2);
    }
}

/// Unreduced product columns `d0, d1, d2` of `h * r` (wrapping folded in).
///
/// Limb bounds: inputs `< 2^46`, multiplier limbs `< 2^45` (so `s < 2^50`):
/// each term is `< 2^96` and a column of up to six terms stays far below
/// `2^128`.
#[inline(always)]
fn product(h0: u64, h1: u64, h2: u64, m: &Multiplier) -> [u128; 3] {
    let w = |a: u64, b: u64| u128::from(a) * u128::from(b);
    [
        w(h0, m.r0) + w(h1, m.s2) + w(h2, m.s1),
        w(h0, m.r1) + w(h1, m.r0) + w(h2, m.s2),
        w(h0, m.r2) + w(h1, m.r1) + w(h2, m.r0),
    ]
}

/// Carries product columns back into limbs `< 2^44, < 2^44 + 2^20, < 2^42`.
#[inline(always)]
fn carry(d: [u128; 3]) -> (u64, u64, u64) {
    let [d0, mut d1, mut d2] = d;
    let mut h0 = (d0 as u64) & MASK_44;
    d1 += d0 >> 44;
    let mut h1 = (d1 as u64) & MASK_44;
    d2 += d1 >> 44;
    let h2 = (d2 as u64) & MASK_42;
    let c = (d2 >> 42) as u64;
    h0 += c * 5;
    let c = h0 >> 44;
    h0 &= MASK_44;
    h1 += c;
    (h0, h1, h2)
}

/// Splits a 16-byte little-endian block into limbs, adding `hibit` (`1 << 40`
/// at bit 128 for full blocks, `0` for the padded final block).
#[inline(always)]
fn block_limbs(block: &[u8; 16], hibit: u64) -> (u64, u64, u64) {
    let t0 = u64::from_le_bytes(block[..8].try_into().expect("8 bytes"));
    let t1 = u64::from_le_bytes(block[8..].try_into().expect("8 bytes"));
    (
        t0 & MASK_44,
        ((t0 >> 44) | (t1 << 20)) & MASK_44,
        ((t1 >> 24) & MASK_42) | hibit,
    )
}

const HIBIT: u64 = 1 << 40;

/// `(h + m1) r^2 + m2 r`.
#[inline(always)]
fn two_blocks(
    (h0, h1, h2): (u64, u64, u64),
    first: &[u8; 16],
    second: &[u8; 16],
    hibit: u64,
    r: &Multiplier,
    r2: &Multiplier,
) -> (u64, u64, u64) {
    let (m0, m1, m2) = block_limbs(first, hibit);
    let (n0, n1, n2) = block_limbs(second, hibit);
    let a = product(h0 + m0, h1 + m1, h2 + m2, r2);
    let b = product(n0, n1, n2, r);
    carry([a[0] + b[0], a[1] + b[1], a[2] + b[2]])
}

/// Block pairs absorbed one at a time between the steps of another kernel. The
/// accumulator stays out of the context, in registers, until [`Self::store`].
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) struct Pairs<'a> {
    context: &'a mut Context,
    h: (u64, u64, u64),
}

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
impl<'a> Pairs<'a> {
    /// # Panics
    ///
    /// Panics if the context has buffered a partial block.
    pub(super) fn new(context: &'a mut Context) -> Self {
        assert_eq!(context.buffer_len, 0);
        let h = (context.h0, context.h1, context.h2);
        Self { context, h }
    }

    #[inline(always)]
    pub(crate) fn absorb(&mut self, pair: &[u8; 32]) {
        let [first, second] = pair.as_chunks::<16>().0 else {
            unreachable!("32 bytes are two blocks")
        };
        let Context { r, r2, .. } = &*self.context;
        self.h = two_blocks(self.h, first, second, HIBIT, r, r2);
    }

    pub(crate) fn store(self) {
        let Context { h0, h1, h2, .. } = self.context;
        (*h0, *h1, *h2) = self.h;
    }
}

/// Poly1305 state for 64-bit targets.
pub(super) struct Context {
    r: Multiplier,
    /// `r^2`, partially reduced; used for the two-block step.
    r2: Multiplier,
    h0: u64,
    h1: u64,
    h2: u64,
    pad: [u8; 16],
    buffer: [u8; 16],
    buffer_len: usize,
}

impl Drop for Context {
    fn drop(&mut self) {
        // Best-effort, as everywhere in the crate: volatile stores cannot
        // erase register copies or stack spills.
        self.r.wipe();
        self.r2.wipe();
        zeroize::u64(&mut self.h0);
        zeroize::u64(&mut self.h1);
        zeroize::u64(&mut self.h2);
        zeroize::bytes(&mut self.pad);
        zeroize::bytes(&mut self.buffer);
        zeroize::usize(&mut self.buffer_len);
    }
}

impl Context {
    /// Clamps `r` (RFC 8439 §2.5.1) into limbs and precomputes `r^2`.
    #[inline]
    pub(super) fn new(key: &[u8; 32]) -> Self {
        let t0 = u64::from_le_bytes(key[..8].try_into().expect("8 bytes"));
        let t1 = u64::from_le_bytes(key[8..16].try_into().expect("8 bytes"));
        // The clamp masks of RFC 8439 (0x0ffffffc0ffffffc0ffffffc0fffffff)
        // split at bits 44 and 88.
        let r = Multiplier::new(
            t0 & 0x0ffc_0fff_ffff,
            ((t0 >> 44) | (t1 << 20)) & 0x0fff_ffc0_ffff,
            (t1 >> 24) & 0x000f_ffff_fc0f,
        );
        let (a0, a1, a2) = carry(product(r.r0, r.r1, r.r2, &r));
        let mut pad = [0u8; 16];
        pad.copy_from_slice(&key[16..32]);
        Self {
            r,
            r2: Multiplier::new(a0, a1, a2),
            h0: 0,
            h1: 0,
            h2: 0,
            pad,
            buffer: [0u8; 16],
            buffer_len: 0,
        }
    }

    /// Absorbs message bytes. Branches only on the public lengths.
    #[inline]
    pub(super) fn update(&mut self, mut input: &[u8]) {
        if self.buffer_len != 0 {
            let to_copy = (16 - self.buffer_len).min(input.len());
            self.buffer[self.buffer_len..self.buffer_len + to_copy]
                .copy_from_slice(&input[..to_copy]);
            self.buffer_len += to_copy;
            input = &input[to_copy..];
            if self.buffer_len == 16 {
                let mut block = self.buffer;
                self.blocks(core::slice::from_ref(&block), HIBIT);
                zeroize::bytes(&mut block);
                self.buffer_len = 0;
            }
        }

        let (blocks, remainder) = input.as_chunks::<16>();
        self.blocks(blocks, HIBIT);

        if !remainder.is_empty() {
            self.buffer[..remainder.len()].copy_from_slice(remainder);
            self.buffer_len = remainder.len();
        }
    }

    /// Absorbs whole blocks: pairs with `r^2, r`, then a single block with `r`.
    #[inline]
    fn blocks(&mut self, blocks: &[[u8; 16]], hibit: u64) {
        let (mut h0, mut h1, mut h2) = (self.h0, self.h1, self.h2);
        let (pairs, single) = blocks.as_chunks::<2>();
        for [first, second] in pairs {
            (h0, h1, h2) = two_blocks((h0, h1, h2), first, second, hibit, &self.r, &self.r2);
        }
        for block in single {
            let (m0, m1, m2) = block_limbs(block, hibit);
            (h0, h1, h2) = carry(product(h0 + m0, h1 + m1, h2 + m2, &self.r));
        }
        (self.h0, self.h1, self.h2) = (h0, h1, h2);
    }

    /// Pads the buffered partial block, reduces fully and adds the pad.
    #[inline]
    pub(super) fn finish(mut self) -> [u8; 16] {
        if self.buffer_len != 0 {
            let mut block = [0u8; 16];
            block[..self.buffer_len].copy_from_slice(&self.buffer[..self.buffer_len]);
            block[self.buffer_len] = 1;
            self.blocks(core::slice::from_ref(&block), 0);
            zeroize::bytes(&mut block);
        }

        let (mut h0, mut h1, mut h2) = (self.h0, self.h1, self.h2);
        // Two full carry passes bring every limb within its width.
        for _ in 0..2 {
            let c = h1 >> 44;
            h1 &= MASK_44;
            h2 += c;
            let c = h2 >> 42;
            h2 &= MASK_42;
            h0 += c * 5;
            let c = h0 >> 44;
            h0 &= MASK_44;
            h1 += c;
        }
        let c = h1 >> 44;
        h1 &= MASK_44;
        h2 += c;

        // g = h + 5 - 2^130; select it with a mask when it did not borrow.
        let mut g0 = h0 + 5;
        let c = g0 >> 44;
        g0 &= MASK_44;
        let mut g1 = h1 + c;
        let c = g1 >> 44;
        g1 &= MASK_44;
        let g2 = (h2 + c).wrapping_sub(1 << 42);
        // The barrier keeps the mask a mask in the compiled code.
        let use_g = core::hint::black_box((g2 >> 63).wrapping_sub(1));
        h0 = (h0 & !use_g) | (g0 & use_g);
        h1 = (h1 & !use_g) | (g1 & use_g);
        h2 = (h2 & !use_g) | (g2 & use_g);

        // h + s mod 2^128.
        let t0 = u64::from_le_bytes(self.pad[..8].try_into().expect("8 bytes"));
        let t1 = u64::from_le_bytes(self.pad[8..].try_into().expect("8 bytes"));
        h0 += t0 & MASK_44;
        let c = h0 >> 44;
        h0 &= MASK_44;
        h1 += (((t0 >> 44) | (t1 << 20)) & MASK_44) + c;
        let c = h1 >> 44;
        h1 &= MASK_44;
        h2 = (h2 + ((t1 >> 24) & MASK_42) + c) & MASK_42;

        let lo = h0 | (h1 << 44);
        let hi = (h1 >> 20) | (h2 << 24);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        (self.h0, self.h1, self.h2) = (h0, h1, h2);
        out
    }
}

/// One-shot tag.
#[inline]
pub(super) fn sign(key: &[u8; 32], message: &[u8]) -> [u8; 16] {
    let mut context = Context::new(key);
    context.update(message);
    context.finish()
}

/// Lab: the same arithmetic without the wiping context.
#[derive(Clone, Copy)]
pub(crate) struct Limbs {
    r: Multiplier,
    r2: Multiplier,
    h: (u64, u64, u64),
    pad: [u8; 16],
}

impl super::Mac for Limbs {
    #[inline(always)]
    fn new(key: &[u8; 32]) -> Self {
        let context = Context::new(key);
        Self {
            r: context.r,
            r2: context.r2,
            h: (0, 0, 0),
            pad: context.pad,
        }
    }

    #[inline(always)]
    fn pair(&mut self, pair: &[u8; 32]) {
        let [first, second] = pair.as_chunks::<16>().0 else {
            unreachable!("32 bytes are two blocks")
        };
        self.h = two_blocks(self.h, first, second, HIBIT, &self.r, &self.r2);
    }

    #[inline(always)]
    fn number(&mut self, block: u128) {
        let (m0, m1, m2) = block_limbs(&block.to_le_bytes(), HIBIT);
        let (h0, h1, h2) = self.h;
        self.h = carry(product(h0 + m0, h1 + m1, h2 + m2, &self.r));
    }

    fn finish(self) -> [u8; 16] {
        let (h0, h1, h2) = self.h;
        Context {
            r: self.r,
            r2: self.r2,
            h0,
            h1,
            h2,
            pad: self.pad,
            buffer: [0; 16],
            buffer_len: 0,
        }
        .finish()
    }
}
