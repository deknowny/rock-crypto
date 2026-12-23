//! SHA-256 on the x86 SHA extensions (`SHA256RNDS2`, `SHA256MSG1`, `SHA256MSG2`).
//!
//! Written from the instruction definitions in the Intel SDM, volume 2. The
//! state lives in two vectors, listed from the highest lane: `ABEF` and `CDGH`.
//! `SHA256RNDS2(CDGH, ABEF, WK)` runs two rounds and returns the new `ABEF`,
//! while the old `ABEF` is by definition the new `CDGH`, so the two registers
//! swap roles every two rounds.
//!
//! Constant time: the instructions, additions and fixed shuffles have
//! data-independent timing; loops depend only on the public block count. See
//! `audit/sha2.md`.

use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_loadu_si128, _mm_set_epi8, _mm_set_epi32,
    _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32, _mm_shuffle_epi8,
    _mm_shuffle_epi32, _mm_storeu_si128,
};

use super::SHA256_BLOCK_LEN;
use super::portable::K256;

/// Returns whether the SHA extensions (and `SSSE3`) are available on this CPU.
#[inline]
pub(super) fn available() -> bool {
    crate::cpu::sha_ni()
}

/// SHA-256 compression. Callers must have checked [`available`].
#[inline]
pub(super) fn compress256(state: &mut [u32; 8], blocks: &[[u8; SHA256_BLOCK_LEN]]) {
    debug_assert!(available());
    // SAFETY: the dispatcher calls this only after `available()` confirmed
    // both target features, the only requirement of the function.
    unsafe { compress256_shani(state, blocks) }
}

/// Loads four big-endian message words; the first word goes to the low lane.
#[inline]
#[target_feature(enable = "sha,ssse3")]
fn load_be(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` is a valid 16-byte reference; unaligned load.
    let raw = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
    _mm_shuffle_epi8(
        raw,
        _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3),
    )
}

/// Round constants `K256[4 * quad..][..4]`.
#[inline]
#[target_feature(enable = "sha,ssse3")]
fn k256(quad: usize) -> __m128i {
    let words: &[u32; 4] = &K256.as_chunks::<4>().0[quad];
    // SAFETY: `words` is a valid reference to 16 bytes; unaligned load.
    unsafe { _mm_loadu_si128(words.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "sha,ssse3")]
pub(crate) fn compress256_shani(state: &mut [u32; 8], blocks: &[[u8; SHA256_BLOCK_LEN]]) {
    let [a, b, c, d, e, f, g, h] = state.map(|word| word as i32);
    let mut abef = _mm_set_epi32(a, b, e, f);
    let mut cdgh = _mm_set_epi32(c, d, g, h);

    for block in blocks {
        let (abef_saved, cdgh_saved) = (abef, cdgh);
        let chunks = block.as_chunks::<16>().0;
        let mut w = [
            load_be(&chunks[0]),
            load_be(&chunks[1]),
            load_be(&chunks[2]),
            load_be(&chunks[3]),
        ];

        // Four rounds on `w[i]`: two with the low pair of W + K, two with the
        // high pair moved down. Indices are literals, so after inlining the
        // schedule stays in registers.
        macro_rules! quad {
            ($i:literal, $quad:expr) => {{
                let wk = _mm_add_epi32(w[$i], k256($quad));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0e>(wk));
            }};
        }
        // Replaces W[t..t+4] in `w[i]` with W[t+16..t+20]:
        // MSG1 gives W[t+j] + s0(W[t+j+1]), ALIGNR gives W[t+9..t+13], and
        // MSG2 adds s1 of W[t+14..], including the two words it produces.
        macro_rules! schedule {
            ($i:literal) => {{
                let next = _mm_sha256msg1_epu32(w[$i], w[($i + 1) % 4]);
                let seven_back = _mm_alignr_epi8::<4>(w[($i + 3) % 4], w[($i + 2) % 4]);
                w[$i] = _mm_sha256msg2_epu32(_mm_add_epi32(next, seven_back), w[($i + 3) % 4]);
            }};
        }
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

        abef = _mm_add_epi32(abef, abef_saved);
        cdgh = _mm_add_epi32(cdgh, cdgh_saved);
    }

    let (mut high, mut low) = ([0u32; 4], [0u32; 4]);
    // SAFETY: both arrays are valid and writable for 16 bytes; unaligned stores.
    unsafe {
        _mm_storeu_si128(high.as_mut_ptr().cast(), abef);
        _mm_storeu_si128(low.as_mut_ptr().cast(), cdgh);
    }
    let ([f, e, b, a], [h, g, d, c]) = (high, low);
    *state = [a, b, c, d, e, f, g, h];
    crate::zeroize::u32s(&mut high);
    crate::zeroize::u32s(&mut low);
}
