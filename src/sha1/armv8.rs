//! SHA-1 on the ARMv8 instructions (`SHA1C`, `SHA1P`, `SHA1M`, `SHA1H`,
//! `SHA1SU0`, `SHA1SU1`; FEAT_SHA1, part of Rust's `sha2` target feature).
//!
//! `ABCD` has A in the lowest lane and E is a scalar. Each of `SHA1C`
//! (choose), `SHA1P` (parity) and `SHA1M` (majority) runs four rounds on
//! message words with the round constant already added; `SHA1H` rotates A by 30
//! to give the E of four rounds later.
//!
//! Constant time: data-independent instructions and public block counts only.
//! See `audit/sha1.md`.

use core::arch::aarch64::{
    uint32x4_t, vaddq_u32, vdupq_n_u32, vgetq_lane_u32, vld1q_u8, vld1q_u32, vreinterpretq_u32_u8,
    vrev32q_u8, vsha1cq_u32, vsha1h_u32, vsha1mq_u32, vsha1pq_u32, vsha1su0q_u32, vsha1su1q_u32,
    vst1q_u32,
};

use super::BLOCK_LEN;

/// Returns whether the SHA-1 instructions are available on this CPU.
#[inline]
pub(super) fn available() -> bool {
    crate::cpu::sha2()
}

/// SHA-1 compression. Callers must have checked [`available`].
#[inline]
pub(super) fn compress(state: &mut [u32; 5], blocks: &[[u8; BLOCK_LEN]]) {
    debug_assert!(available());
    // SAFETY: the dispatcher calls this only after `available()` confirmed
    // the `sha2` feature, the only requirement of the function.
    unsafe { compress_sha1(state, blocks) }
}

/// Loads four big-endian message words; the first word goes to the low lane.
#[inline]
#[target_feature(enable = "sha2")]
fn load_be(bytes: &[u8; 16]) -> uint32x4_t {
    // SAFETY: `bytes` is a valid 16-byte reference with no alignment need.
    vreinterpretq_u32_u8(vrev32q_u8(unsafe { vld1q_u8(bytes.as_ptr()) }))
}

#[target_feature(enable = "sha2")]
fn compress_sha1(state: &mut [u32; 5], blocks: &[[u8; BLOCK_LEN]]) {
    let (abcd_words, e_word) = state.split_at_mut(4);
    // SAFETY: `abcd_words` is a valid four-word slice.
    let mut abcd = unsafe { vld1q_u32(abcd_words.as_ptr()) };
    let mut e = e_word[0];
    let k = [
        vdupq_n_u32(0x5a82_7999),
        vdupq_n_u32(0x6ed9_eba1),
        vdupq_n_u32(0x8f1b_bcdc),
        vdupq_n_u32(0xca62_c1d6),
    ];

    for block in blocks {
        let (abcd_saved, e_saved) = (abcd, e);
        let chunks = block.as_chunks::<16>().0;
        let mut w = [
            load_be(&chunks[0]),
            load_be(&chunks[1]),
            load_be(&chunks[2]),
            load_be(&chunks[3]),
        ];

        // Four rounds on `w[i]` with round instruction `f` and constant `k`.
        macro_rules! quad {
            ($i:literal, $f:ident, $k:literal) => {{
                let e_next = vsha1h_u32(vgetq_lane_u32::<0>(abcd));
                abcd = $f(abcd, e, vaddq_u32(w[$i], k[$k]));
                e = e_next;
            }};
        }
        // Replaces W[t..t+4] in `w[i]` with W[t+16..t+20], then four rounds.
        macro_rules! next {
            ($i:literal, $f:ident, $k:literal) => {{
                w[$i] = vsha1su1q_u32(
                    vsha1su0q_u32(w[$i], w[($i + 1) % 4], w[($i + 2) % 4]),
                    w[($i + 3) % 4],
                );
                quad!($i, $f, $k);
            }};
        }
        quad!(0, vsha1cq_u32, 0);
        quad!(1, vsha1cq_u32, 0);
        quad!(2, vsha1cq_u32, 0);
        quad!(3, vsha1cq_u32, 0);
        next!(0, vsha1cq_u32, 0);
        next!(1, vsha1pq_u32, 1);
        next!(2, vsha1pq_u32, 1);
        next!(3, vsha1pq_u32, 1);
        next!(0, vsha1pq_u32, 1);
        next!(1, vsha1pq_u32, 1);
        next!(2, vsha1mq_u32, 2);
        next!(3, vsha1mq_u32, 2);
        next!(0, vsha1mq_u32, 2);
        next!(1, vsha1mq_u32, 2);
        next!(2, vsha1mq_u32, 2);
        next!(3, vsha1pq_u32, 3);
        next!(0, vsha1pq_u32, 3);
        next!(1, vsha1pq_u32, 3);
        next!(2, vsha1pq_u32, 3);
        next!(3, vsha1pq_u32, 3);

        abcd = vaddq_u32(abcd, abcd_saved);
        e = e.wrapping_add(e_saved);
    }

    // SAFETY: `abcd_words` is a valid, uniquely borrowed four-word slice.
    unsafe { vst1q_u32(abcd_words.as_mut_ptr(), abcd) };
    e_word[0] = e;
}
