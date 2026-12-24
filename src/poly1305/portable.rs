//! Portable Poly1305 backend.
//!
//! This backend uses the common scalar 5x26-bit representation:
//!
//! ```text
//! h = h0 + h1*2^26 + h2*2^52 + h3*2^78 + h4*2^104
//! ```
//!
//! Each limb fits in 26 bits after reduction. Multiplication uses `u64`
//! intermediates; the largest products stay below `2^64` for this limb layout.
//! The implementation is designed as the correctness and constant-time baseline
//! for future assembly backends.
//!
//! Branching policy:
//!
//! - Branches on message length and buffered partial-block length are allowed;
//!   those values are public.
//! - Arithmetic on `r`, `h`, and message block contents must avoid
//!   secret-dependent branches and table lookups.
//! - The final conditional subtraction of `2^130 - 5` is implemented with masks.
//!
//! Longer audit notes for reference comparisons, generated assembly, and
//! historical observations live in `audit/poly1305.md`. Codegen observations for
//! audited builds are tracked there rather than promised in rustdoc.

// On 64-bit targets `wide.rs` is the scalar backend and this one is kept as
// the reference implementation for differential tests.
#![cfg_attr(target_pointer_width = "64", allow(dead_code))]

use crate::zeroize;

const MASK_26: u64 = (1 << 26) - 1;

/// Portable Poly1305 state.
///
/// Field layout:
///
/// - `r0..r4`: clamped multiplier key `r`, split into 26-bit limbs.
/// - `s1..s4`: precomputed `r1*5..r4*5` terms. These fold high powers of
///   `2^130` back into the field because `2^130 = 5 (mod 2^130 - 5)`.
/// - `h0..h4`: accumulator limbs.
/// - `pad`: the second half of the one-time key, added only during finalization.
/// - `buffer`/`buffer_len`: public-length partial block storage for streaming.
pub(super) struct Context {
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
    r4: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    s4: u64,
    h0: u64,
    h1: u64,
    h2: u64,
    h3: u64,
    h4: u64,
    pad: [u8; 16],
    buffer: [u8; 16],
    buffer_len: usize,
}

impl Drop for Context {
    fn drop(&mut self) {
        // Wiping is best-effort: helpers use volatile stores plus compiler
        // fences so the stores are not optimized away, but this cannot erase
        // register copies, stack spills, moved temporaries, or caller-owned key
        // material.
        zeroize::u64(&mut self.r0);
        zeroize::u64(&mut self.r1);
        zeroize::u64(&mut self.r2);
        zeroize::u64(&mut self.r3);
        zeroize::u64(&mut self.r4);
        zeroize::u64(&mut self.s1);
        zeroize::u64(&mut self.s2);
        zeroize::u64(&mut self.s3);
        zeroize::u64(&mut self.s4);
        zeroize::u64(&mut self.h0);
        zeroize::u64(&mut self.h1);
        zeroize::u64(&mut self.h2);
        zeroize::u64(&mut self.h3);
        zeroize::u64(&mut self.h4);
        zeroize::bytes(&mut self.pad);
        zeroize::bytes(&mut self.buffer);
        zeroize::usize(&mut self.buffer_len);
    }
}

#[inline]
#[allow(dead_code)]
pub(super) fn sign(key: &[u8; 32], message: &[u8]) -> [u8; 16] {
    let mut context = Context::new(key);
    context.update(message);
    context.finish()
}

/// The interface of the AEAD, which absorbs whole blocks only.
#[cfg(not(target_pointer_width = "64"))]
pub(crate) struct Blocks(Context);

#[cfg(not(target_pointer_width = "64"))]
impl Blocks {
    pub(crate) fn new(key: &[u8; 32]) -> Self {
        Self(Context::new(key))
    }

    pub(crate) fn pair(&mut self, pair: &[u8; 32]) {
        self.0.update(pair);
    }

    pub(crate) fn number(&mut self, block: u128) {
        self.0.update(&block.to_le_bytes());
    }

    pub(crate) fn finish(mut self) -> [u8; 16] {
        self.0.finish()
    }
}

impl Context {
    /// Initializes backend state from a raw 32-byte key.
    ///
    /// The Poly1305 clamping mask clears selected bits of `r`. The overlapping
    /// `load32_key::<OFFSET>` calls extract the clamped value directly into
    /// 26-bit limbs in little-endian order. The offsets are const generics so
    /// every key access is statically tied to the 32-byte key array.
    #[inline]
    pub(super) fn new(key: &[u8; 32]) -> Self {
        let r0 = load32_key::<0>(key) as u64 & MASK_26;
        let r1 = ((load32_key::<3>(key) >> 2) as u64) & 0x3ffff03;
        let r2 = ((load32_key::<6>(key) >> 4) as u64) & 0x3ffc0ff;
        let r3 = ((load32_key::<9>(key) >> 6) as u64) & 0x3f03fff;
        let r4 = ((load32_key::<12>(key) >> 8) as u64) & 0x00fffff;

        let mut pad = [0u8; 16];
        pad.copy_from_slice(&key[16..32]);

        Self {
            r0,
            r1,
            r2,
            r3,
            r4,
            s1: r1 * 5,
            s2: r2 * 5,
            s3: r3 * 5,
            s4: r4 * 5,
            h0: 0,
            h1: 0,
            h2: 0,
            h3: 0,
            h4: 0,
            pad,
            buffer: [0u8; 16],
            buffer_len: 0,
        }
    }

    /// Absorbs message bytes into the accumulator.
    ///
    /// This method may branch on `input.len()` and `buffer_len`; both are public.
    /// Full 16-byte blocks are processed immediately. A trailing partial block is
    /// buffered and receives its `1` byte during `finish`.
    ///
    /// Codegen observations for audited builds are tracked in
    /// `audit/poly1305.md`.
    #[inline]
    pub(super) fn update(&mut self, mut input: &[u8]) {
        if self.buffer_len != 0 {
            // Complete a previously buffered partial block before consuming
            // fresh full blocks. This branch depends only on previous update
            // sizes, not on key or message byte values.
            let available = 16 - self.buffer_len;
            let to_copy = available.min(input.len());
            self.buffer[self.buffer_len..self.buffer_len + to_copy]
                .copy_from_slice(&input[..to_copy]);
            self.buffer_len += to_copy;
            input = &input[to_copy..];

            if self.buffer_len == 16 {
                // Full message blocks encode an implicit high bit at bit 128.
                // In 5x26 form that high bit lands in limb 4 as `1 << 24`.
                let mut block = self.buffer;
                self.process_block(&block, 1 << 24);
                zeroize::bytes(&mut block);
                self.buffer_len = 0;
            }
        }

        let (blocks, remainder) = input.as_chunks::<16>();
        for block in blocks {
            // `as_chunks::<16>()` gives the hot path a `&[u8; 16]` directly, so
            // full message blocks do not need to be copied into a temporary
            // array before fixed-offset parsing.
            self.process_block(block, 1 << 24);
        }

        if !remainder.is_empty() {
            // Partial blocks are public-length and are padded later as:
            // bytes || 0x01 || zeroes. Unlike full blocks, no extra high bit is
            // added beyond that explicit byte.
            self.buffer[..remainder.len()].copy_from_slice(remainder);
            self.buffer_len = remainder.len();
        }
    }

    /// Finalizes the accumulator and serializes the tag.
    ///
    /// Finalization performs three operations:
    ///
    /// 1. Process any buffered partial block with the Poly1305 `1` byte.
    /// 2. Canonically reduce the accumulator modulo `2^130 - 5`.
    /// 3. Add the 128-bit pad `s` and serialize the low 128 bits.
    #[inline]
    pub(super) fn finish(&mut self) -> [u8; 16] {
        if self.buffer_len != 0 {
            let mut block = pad_partial_block(self.buffer, self.buffer_len);
            self.process_block(&block, 0);
            zeroize::bytes(&mut block);
        }

        fully_reduce(
            &mut self.h0,
            &mut self.h1,
            &mut self.h2,
            &mut self.h3,
            &mut self.h4,
        );
        add_pad_and_serialize(self.h0, self.h1, self.h2, self.h3, self.h4, &self.pad)
    }

    /// Processes one already padded Poly1305 block.
    ///
    /// `hibit` is `1 << 24` for full 16-byte message blocks and `0` for the
    /// final partial block, where the required `1` bit is already present in the
    /// padded buffer.
    ///
    /// This mirrors BoringSSL/`ring` scalar parsing: five overlapping
    /// little-endian 32-bit loads produce the 26-bit limbs at offsets
    /// `0, 26, 52, 78, 104`. The full-block high bit lands in limb 4 as
    /// `1 << 24`.
    #[inline(always)]
    fn process_block(&mut self, block: &[u8; 16], hibit: u64) {
        // Parse a 17-byte integer `n` from the block and add it to the
        // accumulator. The overlapping 32-bit loads are the standard 5x26
        // extraction pattern for little-endian Poly1305 blocks.
        self.h0 += load32_block::<0>(block) as u64 & MASK_26;
        self.h1 += ((load32_block::<3>(block) >> 2) as u64) & MASK_26;
        self.h2 += ((load32_block::<6>(block) >> 4) as u64) & MASK_26;
        self.h3 += ((load32_block::<9>(block) >> 6) as u64) & MASK_26;
        self.h4 += ((load32_block::<12>(block) >> 8) as u64) | hibit;

        multiply_and_reduce(
            &mut self.h0,
            &mut self.h1,
            &mut self.h2,
            &mut self.h3,
            &mut self.h4,
            self.r0,
            self.r1,
            self.r2,
            self.r3,
            self.r4,
            self.s1,
            self.s2,
            self.s3,
            self.s4,
        );
    }
}

/// Multiplies the accumulator by `r` and partially reduces the result.
///
/// The terms containing `s1..s4` account for wraparound modulo `2^130 - 5`.
/// Carries are propagated back into five 26-bit limbs. The function is verbose
/// by design: keeping each limb explicit makes the arithmetic easier to audit
/// against BoringSSL/ring-style scalar implementations and future assembly.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn multiply_and_reduce(
    h0: &mut u64,
    h1: &mut u64,
    h2: &mut u64,
    h3: &mut u64,
    h4: &mut u64,
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
    r4: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    s4: u64,
) {
    // Polynomial product with reduction folded into the cross terms. For
    // example, a contribution to limb 5 is equivalent to `5 * limb0`.
    let d0 = (*h0 * r0) + (*h1 * s4) + (*h2 * s3) + (*h3 * s2) + (*h4 * s1);
    let d1 = (*h0 * r1) + (*h1 * r0) + (*h2 * s4) + (*h3 * s3) + (*h4 * s2);
    let d2 = (*h0 * r2) + (*h1 * r1) + (*h2 * r0) + (*h3 * s4) + (*h4 * s3);
    let d3 = (*h0 * r3) + (*h1 * r2) + (*h2 * r1) + (*h3 * r0) + (*h4 * s4);
    let d4 = (*h0 * r4) + (*h1 * r3) + (*h2 * r2) + (*h3 * r1) + (*h4 * r0);

    // Carry propagation. Every limb is masked to 26 bits, and the carry out of
    // limb 4 is multiplied by 5 and folded into limb 0 because 2^130 == 5.
    let mut c = d0 >> 26;
    *h0 = d0 & MASK_26;
    let d1 = d1 + c;
    c = d1 >> 26;
    *h1 = d1 & MASK_26;
    let d2 = d2 + c;
    c = d2 >> 26;
    *h2 = d2 & MASK_26;
    let d3 = d3 + c;
    c = d3 >> 26;
    *h3 = d3 & MASK_26;
    let d4 = d4 + c;
    c = d4 >> 26;
    *h4 = d4 & MASK_26;
    *h0 += c * 5;
    c = *h0 >> 26;
    *h0 &= MASK_26;
    *h1 += c;
}

/// Reduces the accumulator into canonical range `[0, 2^130 - 5)`.
///
/// After normal carry propagation, the function computes `g = h - p` by adding
/// 5 to limb 0 and observing whether limb 4 underflows after subtracting
/// `2^130`. It then selects `g` when `h >= p`, otherwise keeps `h`, using masks
/// instead of branching on accumulator data.
///
/// BoringSSL and `ring` do the same operation with 32-bit masks derived from the
/// sign/borrow of `g4`. This implementation keeps the same dataflow in `u64`.
/// Codegen observations for audited builds are tracked in `audit/poly1305.md`.
#[inline(always)]
fn fully_reduce(h0: &mut u64, h1: &mut u64, h2: &mut u64, h3: &mut u64, h4: &mut u64) {
    let mut c = *h1 >> 26;
    *h1 &= MASK_26;
    *h2 += c;
    c = *h2 >> 26;
    *h2 &= MASK_26;
    *h3 += c;
    c = *h3 >> 26;
    *h3 &= MASK_26;
    *h4 += c;
    c = *h4 >> 26;
    *h4 &= MASK_26;
    *h0 += c * 5;
    c = *h0 >> 26;
    *h0 &= MASK_26;
    *h1 += c;

    // Compute h + 5 - 2^130, represented as five 26-bit limbs. If this does not
    // underflow, it is the canonical h - p value.
    let mut g0 = *h0 + 5;
    c = g0 >> 26;
    g0 &= MASK_26;
    let mut g1 = *h1 + c;
    c = g1 >> 26;
    g1 &= MASK_26;
    let mut g2 = *h2 + c;
    c = g2 >> 26;
    g2 &= MASK_26;
    let mut g3 = *h3 + c;
    c = g3 >> 26;
    g3 &= MASK_26;
    let g4 = *h4 as i64 + c as i64 - (1 << 26);

    // Select h + -p when it did not underflow; otherwise keep h. This avoids a
    // branch on the accumulator, which is a function of the secret one-time key.
    let sign = ((g4 >> 63) as u64) & 1;
    let use_g_mask = core::hint::black_box(sign.wrapping_sub(1));
    *h0 = (*h0 & !use_g_mask) | (g0 & use_g_mask);
    *h1 = (*h1 & !use_g_mask) | (g1 & use_g_mask);
    *h2 = (*h2 & !use_g_mask) | (g2 & use_g_mask);
    *h3 = (*h3 & !use_g_mask) | (g3 & use_g_mask);
    *h4 = (*h4 & !use_g_mask) | ((g4 as u64) & use_g_mask);
}

/// Adds the 128-bit pad and serializes the low 128 bits as the tag.
///
/// Poly1305's final step is `(h + s) mod 2^128`. The accumulator is represented
/// as 26-bit limbs, so serialization first reassembles four little-endian
/// 32-bit words and carries the pad addition across those words.
#[inline(always)]
fn add_pad_and_serialize(h0: u64, h1: u64, h2: u64, h3: u64, h4: u64, pad: &[u8; 16]) -> [u8; 16] {
    let mut f = low32(h0 | (h1 << 26)) + load32_block::<0>(pad) as u64;
    let mut out = [0u8; 16];
    store32_tag::<0>(&mut out, f as u32);

    f = low32((h1 >> 6) | (h2 << 20)) + load32_block::<4>(pad) as u64 + (f >> 32);
    store32_tag::<4>(&mut out, f as u32);

    f = low32((h2 >> 12) | (h3 << 14)) + load32_block::<8>(pad) as u64 + (f >> 32);
    store32_tag::<8>(&mut out, f as u32);

    f = low32((h3 >> 18) | (h4 << 8)) + load32_block::<12>(pad) as u64 + (f >> 32);
    store32_tag::<12>(&mut out, f as u32);
    out
}

/// Returns the low 32 bits of a widened serialized limb expression.
#[inline(always)]
fn low32(value: u64) -> u64 {
    value & 0xffff_ffff
}

/// Loads a little-endian `u32` from a 32-byte key at a compile-time offset.
///
/// The const offset makes the valid access range explicit in each call site and
/// helps release builds lower this to a single fixed load on architectures that
/// support unaligned little-endian reads.
#[inline(always)]
fn load32_key<const OFFSET: usize>(input: &[u8; 32]) -> u32 {
    debug_assert!(OFFSET + 4 <= 32);
    u32::from(input[OFFSET])
        | (u32::from(input[OFFSET + 1]) << 8)
        | (u32::from(input[OFFSET + 2]) << 16)
        | (u32::from(input[OFFSET + 3]) << 24)
}

/// Loads a little-endian `u32` from a 16-byte block at a compile-time offset.
///
/// This is separate from [`load32_key`] so hot block parsing never goes through
/// a dynamically sized `&[u8]` helper.
#[inline(always)]
fn load32_block<const OFFSET: usize>(input: &[u8; 16]) -> u32 {
    debug_assert!(OFFSET + 4 <= 16);
    u32::from(input[OFFSET])
        | (u32::from(input[OFFSET + 1]) << 8)
        | (u32::from(input[OFFSET + 2]) << 16)
        | (u32::from(input[OFFSET + 3]) << 24)
}

/// Stores a little-endian `u32` into a fixed 16-byte tag buffer.
#[inline(always)]
fn store32_tag<const OFFSET: usize>(out: &mut [u8; 16], value: u32) {
    debug_assert!(OFFSET + 4 <= 16);
    let bytes = value.to_le_bytes();
    out[OFFSET] = bytes[0];
    out[OFFSET + 1] = bytes[1];
    out[OFFSET + 2] = bytes[2];
    out[OFFSET + 3] = bytes[3];
}

/// Pads a public-length partial block as `bytes || 0x01 || zeroes`.
///
/// `buffer_len` is always in `1..16` when this helper is called. The fixed
/// 16-iteration loop avoids dynamic slicing in finalization, keeping the release
/// assembly easier to audit for bounds-check branches.
#[inline(always)]
fn pad_partial_block(buffer: [u8; 16], buffer_len: usize) -> [u8; 16] {
    debug_assert!((1..16).contains(&buffer_len));

    let mut block = [0u8; 16];
    for index in 0..16 {
        let copy_mask = choice_mask(index < buffer_len);
        let pad_mask = choice_mask(index == buffer_len);
        block[index] = (buffer[index] & copy_mask) | (1 & pad_mask);
    }
    block
}

/// Converts a boolean into `0xff` or `0x00` for branch-free byte selection.
#[inline(always)]
fn choice_mask(choice: bool) -> u8 {
    0u8.wrapping_sub(u8::from(choice))
}
