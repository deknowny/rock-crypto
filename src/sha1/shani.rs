//! SHA-1 on the x86 SHA extensions (`SHA1RNDS4`, `SHA1NEXTE`, `SHA1MSG1`, `SHA1MSG2`).
//!
//! Written from the instruction definitions in the Intel SDM, volume 2. `ABCD`
//! has A in the highest lane, and so do the message words. `SHA1RNDS4` runs four
//! rounds and adds the round constant itself; `SHA1NEXTE` adds `rol(A, 30)` of
//! four rounds ago, which is the current E, to the first message word.
//!
//! Constant time: data-independent instructions and public block counts only.
//! See `audit/sha1.md`.

use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_set_epi8, _mm_set_epi32, _mm_sha1msg1_epu32,
    _mm_sha1msg2_epu32, _mm_sha1nexte_epu32, _mm_sha1rnds4_epu32, _mm_shuffle_epi8,
    _mm_storeu_si128, _mm_xor_si128,
};

use super::BLOCK_LEN;

/// Returns whether the SHA extensions (and `SSSE3`) are available on this CPU.
#[inline]
pub(super) fn available() -> bool {
    crate::cpu::sha_ni()
}

/// SHA-1 compression. Callers must have checked [`available`].
#[inline]
pub(super) fn compress(state: &mut [u32; 5], blocks: &[[u8; BLOCK_LEN]]) {
    debug_assert!(available());
    // SAFETY: the dispatcher calls this only after `available()` confirmed
    // both target features, the only requirement of the function.
    unsafe { compress_shani(state, blocks) }
}

/// Loads four big-endian message words; the first word goes to the high lane.
#[inline]
#[target_feature(enable = "sha,ssse3")]
fn load_be(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` is a valid 16-byte reference; unaligned load.
    let raw = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
    _mm_shuffle_epi8(
        raw,
        _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    )
}

#[target_feature(enable = "sha,ssse3")]
fn compress_shani(state: &mut [u32; 5], blocks: &[[u8; BLOCK_LEN]]) {
    let [a, b, c, d, e] = state.map(|word| word as i32);
    let mut abcd = _mm_set_epi32(a, b, c, d);
    // E alone in the high lane, where the first message word is.
    let mut e_lane = _mm_set_epi32(e, 0, 0, 0);

    for block in blocks {
        let (abcd_saved, e_saved) = (abcd, e_lane);
        let chunks = block.as_chunks::<16>().0;
        let mut w = [
            load_be(&chunks[0]),
            load_be(&chunks[1]),
            load_be(&chunks[2]),
            load_be(&chunks[3]),
        ];
        // `ABCD` before the latest four rounds; `SHA1NEXTE` derives E from it.
        let mut previous = abcd;
        abcd = _mm_sha1rnds4_epu32::<0>(abcd, _mm_add_epi32(e_lane, w[0]));

        // Four rounds on `w[i]` with round function and constant `f`.
        macro_rules! quad {
            ($i:literal, $f:literal) => {{
                let e_w = _mm_sha1nexte_epu32(previous, w[$i]);
                previous = abcd;
                abcd = _mm_sha1rnds4_epu32::<$f>(abcd, e_w);
            }};
        }
        // Replaces W[t..t+4] in `w[i]` with W[t+16..t+20], then four rounds:
        // MSG1 gives W[t] ^ W[t+2], the XOR adds W[t+8], and MSG2 adds
        // W[t+13] (including the word it produces) and rotates by one.
        macro_rules! next {
            ($i:literal, $f:literal) => {{
                let mixed = _mm_sha1msg1_epu32(w[$i], w[($i + 1) % 4]);
                w[$i] = _mm_sha1msg2_epu32(_mm_xor_si128(mixed, w[($i + 2) % 4]), w[($i + 3) % 4]);
                quad!($i, $f);
            }};
        }
        quad!(1, 0);
        quad!(2, 0);
        quad!(3, 0);
        next!(0, 0);
        next!(1, 1);
        next!(2, 1);
        next!(3, 1);
        next!(0, 1);
        next!(1, 1);
        next!(2, 2);
        next!(3, 2);
        next!(0, 2);
        next!(1, 2);
        next!(2, 2);
        next!(3, 3);
        next!(0, 3);
        next!(1, 3);
        next!(2, 3);
        next!(3, 3);

        e_lane = _mm_sha1nexte_epu32(previous, e_saved);
        abcd = _mm_add_epi32(abcd, abcd_saved);
    }

    let (mut words, mut e_words) = ([0u32; 4], [0u32; 4]);
    // SAFETY: both arrays are valid and writable for 16 bytes; unaligned stores.
    unsafe {
        _mm_storeu_si128(words.as_mut_ptr().cast(), abcd);
        _mm_storeu_si128(e_words.as_mut_ptr().cast(), e_lane);
    }
    let [d, c, b, a] = words;
    *state = [a, b, c, d, e_words[3]];
    crate::zeroize::u32s(&mut words);
    crate::zeroize::u32s(&mut e_words);
}
