//! AArch64 SHA-2 backend using the ARMv8 cryptographic extensions.
//!
//! SHA-256 uses `SHA256H`/`SHA256H2`/`SHA256SU0`/`SHA256SU1` (FEAT_SHA256,
//! Rust target feature `sha2`). SHA-512 uses `SHA512H`/`SHA512H2`/
//! `SHA512SU0`/`SHA512SU1` (FEAT_SHA512, folded into Rust target feature
//! `sha3`). Each kernel controls the whole multi-block compression loop; Rust
//! owns buffering, padding, and length accounting. The instructions have
//! data-independent timing on documented cores (they are listed as DIT
//! instructions on Arm and Apple implementations), there are no
//! data-dependent branches or loads, and round constants are read at fixed
//! offsets. See `audit/sha2.md`.
//!
//! Dispatch uses public CPU capabilities. Hosted builds use runtime detection
//! with `std`, while builds without it use the configured target features.

use core::arch::aarch64::{
    uint32x4_t, uint64x2_t, vaddq_u32, vaddq_u64, vextq_u64, vld1q_u8, vld1q_u32, vld1q_u64,
    vreinterpretq_u32_u8, vreinterpretq_u64_u8, vrev32q_u8, vrev64q_u8, vsha256su0q_u32,
    vsha256su1q_u32, vsha512h2q_u64, vsha512hq_u64, vsha512su0q_u64, vsha512su1q_u64, vst1q_u32,
    vst1q_u64,
};

use super::portable::{K256, K512};
use super::{SHA256_BLOCK_LEN, SHA512_BLOCK_LEN};

/// Returns whether the SHA-256 instructions are available on this CPU.
#[inline]
pub(super) fn sha256_available() -> bool {
    crate::cpu::sha2()
}

/// Returns whether the SHA-512 instructions are available on this CPU.
#[inline]
pub(super) fn sha512_available() -> bool {
    crate::cpu::sha3()
}

/// SHA-256 compression with the ARMv8 SHA-256 instructions.
///
/// Callers must have checked [`sha256_available`].
#[inline]
pub(super) fn compress256(state: &mut [u32; 8], blocks: &[[u8; SHA256_BLOCK_LEN]]) {
    debug_assert!(sha256_available());
    // SAFETY: the dispatcher calls this only after `sha256_available()`
    // reported the `sha2` feature, which is the only requirement of the
    // target-feature function. All pointers inside come from references.
    unsafe { compress256_sha2(state, blocks) }
}

/// SHA-512 compression with the ARMv8.2 SHA-512 instructions.
///
/// Callers must have checked [`sha512_available`].
#[inline]
pub(super) fn compress512(state: &mut [u64; 8], blocks: &[[u8; SHA512_BLOCK_LEN]]) {
    debug_assert!(sha512_available());
    // SAFETY: the dispatcher calls this only after `sha512_available()`
    // reported the `sha3` feature (which includes FEAT_SHA512).
    unsafe { compress512_sha3(state, blocks) }
}

/// Loads 16 message bytes as four big-endian 32-bit words.
#[inline]
#[target_feature(enable = "sha2")]
fn load_be32x4(bytes: &[u8; 16]) -> uint32x4_t {
    // SAFETY: `bytes` is a valid 16-byte reference; `vld1q_u8` reads exactly
    // 16 bytes with no alignment requirement.
    let raw = unsafe { vld1q_u8(bytes.as_ptr()) };
    vreinterpretq_u32_u8(vrev32q_u8(raw))
}

/// Loads four SHA-256 round constants starting at `K256[4 * quad]`.
#[inline]
#[target_feature(enable = "sha2")]
fn k256(quad: usize) -> uint32x4_t {
    let words: &[u32; 4] = &K256.as_chunks::<4>().0[quad];
    // SAFETY: `words` is a valid reference to four `u32` values.
    unsafe { vld1q_u32(words.as_ptr()) }
}

/// Four SHA-256 rounds: `SHA256H` and `SHA256H2` on the same inputs.
///
/// Both instructions overwrite their first operand, so one copy is needed.
/// With the intrinsics LLVM copies the operand of `SHA256H`, which puts the
/// copy into the dependency chain from one `SHA256H` to the next. Here it is
/// the old value, needed only by `SHA256H2`, that is copied.
#[inline]
#[target_feature(enable = "sha2")]
fn four_rounds(
    mut abcd: uint32x4_t,
    mut efgh: uint32x4_t,
    wk: uint32x4_t,
) -> (uint32x4_t, uint32x4_t) {
    // SAFETY: register-only instructions of the `sha2` feature, which this
    // function enables; every register written is declared.
    unsafe {
        core::arch::asm!(
            "mov {previous:v}.16b, {abcd:v}.16b",
            "sha256h {abcd:q}, {efgh:q}, {wk:v}.4s",
            "sha256h2 {efgh:q}, {previous:q}, {wk:v}.4s",
            previous = out(vreg) _,
            abcd = inout(vreg) abcd,
            efgh = inout(vreg) efgh,
            wk = in(vreg) wk,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    (abcd, efgh)
}

#[inline]
#[target_feature(enable = "sha2")]
pub(crate) fn compress256_sha2(state: &mut [u32; 8], blocks: &[[u8; SHA256_BLOCK_LEN]]) {
    // ARM's SHA256H takes the working variables in natural order: one vector
    // holds (a, b, c, d) and the other (e, f, g, h).
    let (abcd_words, efgh_words) = state.split_at_mut(4);
    // SAFETY: both halves are valid four-word slices of `state`.
    let mut abcd = unsafe { vld1q_u32(abcd_words.as_ptr()) };
    // SAFETY: as above.
    let mut efgh = unsafe { vld1q_u32(efgh_words.as_ptr()) };

    for block in blocks {
        let abcd_saved = abcd;
        let efgh_saved = efgh;
        let chunks = block.as_chunks::<16>().0;
        let mut w = [
            load_be32x4(&chunks[0]),
            load_be32x4(&chunks[1]),
            load_be32x4(&chunks[2]),
            load_be32x4(&chunks[3]),
        ];

        // One quad-round: four SHA-256 rounds on schedule vector `w[i]`. For
        // the first 48 rounds `schedule!` then replaces `w[i]` with the
        // schedule words 16 positions later: W[t+16..t+20] = SU1(SU0(W[t..], W[t+4..]),
        // W[t+8..], W[t+12..]). Indices are compile-time constants after
        // inlining, so `w` stays in vector registers.
        macro_rules! quad {
            ($i:literal, $quad:expr) => {{
                let wk = vaddq_u32(w[$i], k256($quad));
                (abcd, efgh) = four_rounds(abcd, efgh, wk);
            }};
        }
        macro_rules! schedule {
            ($i:literal) => {{
                w[$i] = vsha256su1q_u32(
                    vsha256su0q_u32(w[$i], w[($i + 1) % 4]),
                    w[($i + 2) % 4],
                    w[($i + 3) % 4],
                );
            }};
        }

        // Fully unrolled (no runtime group index) so LLVM can keep the round
        // constants in vector registers across blocks.
        macro_rules! scheduled_group {
            ($group:literal) => {{
                quad!(0, 4 * $group);
                schedule!(0);
                quad!(1, 4 * $group + 1);
                schedule!(1);
                quad!(2, 4 * $group + 2);
                schedule!(2);
                quad!(3, 4 * $group + 3);
                schedule!(3);
            }};
        }
        scheduled_group!(0);
        scheduled_group!(1);
        scheduled_group!(2);
        quad!(0, 12);
        quad!(1, 13);
        quad!(2, 14);
        quad!(3, 15);

        abcd = vaddq_u32(abcd, abcd_saved);
        efgh = vaddq_u32(efgh, efgh_saved);
    }

    // SAFETY: both halves are valid, uniquely borrowed four-word slices.
    unsafe {
        vst1q_u32(abcd_words.as_mut_ptr(), abcd);
        vst1q_u32(efgh_words.as_mut_ptr(), efgh);
    }
}

/// Loads 16 message bytes as two big-endian 64-bit words.
#[inline]
#[target_feature(enable = "sha3")]
fn load_be64x2(bytes: &[u8; 16]) -> uint64x2_t {
    // SAFETY: `bytes` is a valid 16-byte reference.
    let raw = unsafe { vld1q_u8(bytes.as_ptr()) };
    vreinterpretq_u64_u8(vrev64q_u8(raw))
}

/// Loads SHA-512 round constants `K512[2 * pair]` and `K512[2 * pair + 1]`.
#[inline]
#[target_feature(enable = "sha3")]
fn k512(pair: usize) -> uint64x2_t {
    let words: &[u64; 2] = &K512.as_chunks::<2>().0[pair];
    // SAFETY: `words` is a valid reference to two `u64` values.
    unsafe { vld1q_u64(words.as_ptr()) }
}

/// Two SHA-512 rounds.
///
/// `s` holds the working variables as (a,b), (c,d), (e,f), (g,h) pairs.
/// Instead of moving registers after every two rounds, the roles rotate:
/// in step `r` (mod 4) the pair playing "ab" is `s[(4 - r) % 4]`, "cd" is
/// `s[(5 - r) % 4]`, and so on. `wk` is the schedule pair plus constants.
/// `r` is a compile-time constant at every call site, so after inlining the
/// array stays in vector registers.
#[inline]
#[target_feature(enable = "sha3")]
fn sha512_round2(s: &mut [uint64x2_t; 4], r: usize, wk: uint64x2_t) {
    let a = (4 - r) % 4;
    let c = (5 - r) % 4;
    let e = (6 - r) % 4;
    let g = (7 - r) % 4;
    // SHA512H expects the (w+k) pair swapped and pre-added to (g,h).
    let sum = vaddq_u64(vextq_u64(wk, wk, 1), s[g]);
    let intermediate = vsha512hq_u64(sum, vextq_u64(s[e], s[g], 1), vextq_u64(s[c], s[e], 1));
    s[g] = vsha512h2q_u64(intermediate, s[c], s[a]);
    s[c] = vaddq_u64(s[c], intermediate);
}

#[target_feature(enable = "sha3")]
fn compress512_sha3(state: &mut [u64; 8], blocks: &[[u8; SHA512_BLOCK_LEN]]) {
    let pairs = state.as_chunks_mut::<2>().0;
    // SAFETY: each pair is a valid reference to two `u64` values.
    let mut s = unsafe {
        [
            vld1q_u64(pairs[0].as_ptr()),
            vld1q_u64(pairs[1].as_ptr()),
            vld1q_u64(pairs[2].as_ptr()),
            vld1q_u64(pairs[3].as_ptr()),
        ]
    };

    for block in blocks {
        let saved = s;
        let chunks = block.as_chunks::<16>().0;
        let mut w = [
            load_be64x2(&chunks[0]),
            load_be64x2(&chunks[1]),
            load_be64x2(&chunks[2]),
            load_be64x2(&chunks[3]),
            load_be64x2(&chunks[4]),
            load_be64x2(&chunks[5]),
            load_be64x2(&chunks[6]),
            load_be64x2(&chunks[7]),
        ];

        // Eight two-round steps per 16 rounds; the role rotation has period
        // four, so each group starts with the same register assignment. For
        // groups after the first, `w[i]` is first advanced 16 words:
        // W[t+16..t+18] = SU1(SU0(W[t..], W[t+2..]), W[t+14..], W[t+9..]).
        macro_rules! step {
            ($i:literal, $group:literal) => {{
                let wk = vaddq_u64(w[$i], k512(8 * $group + $i));
                sha512_round2(&mut s, $i % 4, wk);
            }};
        }
        macro_rules! schedule {
            ($i:literal) => {{
                w[$i] = vsha512su1q_u64(
                    vsha512su0q_u64(w[$i], w[($i + 1) % 8]),
                    w[($i + 7) % 8],
                    vextq_u64(w[($i + 4) % 8], w[($i + 5) % 8], 1),
                );
            }};
        }

        // Fully unrolled: every constant index is a compile-time literal.
        step!(0, 0);
        step!(1, 0);
        step!(2, 0);
        step!(3, 0);
        step!(4, 0);
        step!(5, 0);
        step!(6, 0);
        step!(7, 0);
        macro_rules! scheduled_group {
            ($group:literal) => {{
                schedule!(0);
                step!(0, $group);
                schedule!(1);
                step!(1, $group);
                schedule!(2);
                step!(2, $group);
                schedule!(3);
                step!(3, $group);
                schedule!(4);
                step!(4, $group);
                schedule!(5);
                step!(5, $group);
                schedule!(6);
                step!(6, $group);
                schedule!(7);
                step!(7, $group);
            }};
        }
        scheduled_group!(1);
        scheduled_group!(2);
        scheduled_group!(3);
        scheduled_group!(4);

        for (value, initial) in s.iter_mut().zip(saved) {
            *value = vaddq_u64(*value, initial);
        }
    }

    // SAFETY: each pair is a valid, uniquely borrowed two-word slice.
    unsafe {
        vst1q_u64(pairs[0].as_mut_ptr(), s[0]);
        vst1q_u64(pairs[1].as_mut_ptr(), s[1]);
        vst1q_u64(pairs[2].as_mut_ptr(), s[2]);
        vst1q_u64(pairs[3].as_mut_ptr(), s[3]);
    }
}

#[cfg(test)]
pub(super) fn compress256_for_tests(state: &mut [u32; 8], blocks: &[[u8; SHA256_BLOCK_LEN]]) {
    compress256(state, blocks);
}

#[cfg(test)]
pub(super) fn compress512_for_tests(state: &mut [u64; 8], blocks: &[[u8; SHA512_BLOCK_LEN]]) {
    compress512(state, blocks);
}
