//! x86_64 ChaCha20 backend.
//!
//! The streaming hot path uses the kernels of `lanes` for groups of 16 or eight blocks and a
//! four-block kernel, AVX-512VL, AVX2 or SSE2, for the rest: four blocks at once cost
//! no more than one block of scalar code. SSE2 is baseline for
//! x86_64; the others are selected with runtime feature detection. Rust keeps the
//! public counter-range check, tail handling, and key ownership; the unsafe
//! boundary is limited to fixed-width SIMD operations over complete blocks.

pub(crate) mod lanes;

use crate::chacha20::asm::vertical::counters_from;
#[cfg(test)]
use crate::chacha20::portable;
use crate::chacha20::{BLOCK_LEN, KEY_LEN, NONCE_LEN};
use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_set1_epi32, _mm_slli_epi32, _mm_srli_epi32,
    _mm_storeu_si128, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm_xor_si128,
};

const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
const X4_BLOCKS: usize = 4;
const X4_BYTES: usize = X4_BLOCKS * BLOCK_LEN;

pub(super) fn apply_keystream(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    mut counter: u32,
    mut buffer: &mut [u8],
) {
    // Runs a kernel over whole groups and steps over them.
    macro_rules! run {
        ($kernel:ident) => {{
            let (groups, rest) = buffer.as_chunks_mut::<{ lanes::$kernel::GROUP_LEN }>();
            // SAFETY: the caller of the macro has checked the features.
            unsafe { lanes::$kernel::groups(key, nonce, counter, groups) };
            counter = counter.wrapping_add((groups.as_flattened().len() / BLOCK_LEN) as u32);
            buffer = rest;
        }};
    }
    if buffer.len() >= lanes::avx2::GROUP_LEN {
        if crate::cpu::avx512() {
            // CPUs with IFMA run code on ZMM registers without a large loss of frequency.
            if buffer.len() >= lanes::avx512::GROUP_LEN && crate::cpu::avx512_ifma() {
                run!(avx512);
            }
            if buffer.len() >= lanes::avx512vl::GROUP_LEN {
                run!(avx512vl);
            }
        } else if crate::cpu::avx2() {
            run!(avx2);
        }
    }

    let (groups, tail) = buffer.as_chunks_mut::<X4_BYTES>();
    for group in groups {
        xor_four(key, nonce, counter, group);
        counter = counter.wrapping_add(X4_BLOCKS as u32);
    }
    if !tail.is_empty() {
        let mut keystream = [0u8; X4_BYTES];
        xor_four(key, nonce, counter, &mut keystream);
        for (byte, &key_byte) in tail.iter_mut().zip(&keystream) {
            *byte ^= key_byte;
        }
        crate::zeroize::bytes(&mut keystream);
    }
}

/// XORs four keystream blocks into `blocks`. The counter may wrap: the caller does not use the
/// blocks after that.
pub(super) fn xor_four(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    blocks: &mut [u8; X4_BYTES],
) {
    let counters = counters_from(counter);
    // SAFETY: AVX-512VL and AVX2 are checked first, and x86_64 guarantees SSE2.
    unsafe {
        if crate::cpu::avx512() {
            lanes::avx512vl::four_blocks(key, nonce, &counters, blocks);
        } else if crate::cpu::avx2() {
            lanes::avx2::four_blocks(key, nonce, &counters, blocks);
        } else {
            xor_blocks_sse2(key, nonce, &counters, blocks);
        }
    }
}

#[cfg(test)]
pub(super) fn apply_keystream_xor4_for_tests(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    let groups4 = buffer.len() / X4_BYTES;
    for (index, group) in buffer.as_chunks_mut::<X4_BYTES>().0.iter_mut().enumerate() {
        let counter = counter.wrapping_add((index * X4_BLOCKS) as u32);
        // SAFETY: x86_64 guarantees SSE2.
        unsafe { xor_blocks_sse2(key, nonce, &counters_from(counter), group) };
    }

    let processed_blocks = groups4 * X4_BLOCKS;
    for (block_index, chunk) in buffer[processed_blocks * BLOCK_LEN..]
        .chunks_mut(BLOCK_LEN)
        .enumerate()
    {
        let counter = counter.wrapping_add((processed_blocks + block_index) as u32);
        let mut keystream = portable::block(key, counter, nonce);
        for (byte, &key_byte) in chunk.iter_mut().zip(keystream.iter()) {
            *byte ^= key_byte;
        }
        crate::zeroize::bytes(&mut keystream);
    }
}

/// XORs the keystream blocks with the given counters into `blocks`.
#[target_feature(enable = "sse2")]
pub(crate) fn xor_blocks_sse2(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counters: &[u32; X4_BLOCKS],
    blocks: &mut [u8; X4_BYTES],
) {
    // SAFETY: SSE2 is enabled, and `blocks` is one group.
    unsafe {
        let words = state4_sse2(key_words(key), counters, nonce_words(nonce));
        xor_state4_sse2(blocks.as_mut_ptr(), words);
    }
}

#[inline(always)]
unsafe fn state4_sse2(key: [u32; 8], counters: &[u32; 4], nonce: [u32; 3]) -> [__m128i; 16] {
    let mut x = [
        splat(CONSTANTS[0]),
        splat(CONSTANTS[1]),
        splat(CONSTANTS[2]),
        splat(CONSTANTS[3]),
        splat(key[0]),
        splat(key[1]),
        splat(key[2]),
        splat(key[3]),
        splat(key[4]),
        splat(key[5]),
        splat(key[6]),
        splat(key[7]),
        load_counters(counters),
        splat(nonce[0]),
        splat(nonce[1]),
        splat(nonce[2]),
    ];
    let original = x;

    for _ in 0..10 {
        quarter_round(&mut x, 0, 4, 8, 12);
        quarter_round(&mut x, 1, 5, 9, 13);
        quarter_round(&mut x, 2, 6, 10, 14);
        quarter_round(&mut x, 3, 7, 11, 15);

        quarter_round(&mut x, 0, 5, 10, 15);
        quarter_round(&mut x, 1, 6, 11, 12);
        quarter_round(&mut x, 2, 7, 8, 13);
        quarter_round(&mut x, 3, 4, 9, 14);
    }

    for (word, addend) in x.iter_mut().zip(original) {
        *word = unsafe { _mm_add_epi32(*word, addend) };
    }

    x
}

#[inline(always)]
fn quarter_round(state: &mut [__m128i; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = unsafe { _mm_add_epi32(state[a], state[b]) };
    state[d] = rotl16(unsafe { _mm_xor_si128(state[d], state[a]) });

    state[c] = unsafe { _mm_add_epi32(state[c], state[d]) };
    state[b] = rotl12(unsafe { _mm_xor_si128(state[b], state[c]) });

    state[a] = unsafe { _mm_add_epi32(state[a], state[b]) };
    state[d] = rotl8(unsafe { _mm_xor_si128(state[d], state[a]) });

    state[c] = unsafe { _mm_add_epi32(state[c], state[d]) };
    state[b] = rotl7(unsafe { _mm_xor_si128(state[b], state[c]) });
}

#[inline(always)]
fn rotl16(value: __m128i) -> __m128i {
    unsafe { _mm_xor_si128(_mm_slli_epi32::<16>(value), _mm_srli_epi32::<16>(value)) }
}

#[inline(always)]
fn rotl12(value: __m128i) -> __m128i {
    unsafe { _mm_xor_si128(_mm_slli_epi32::<12>(value), _mm_srli_epi32::<20>(value)) }
}

#[inline(always)]
fn rotl8(value: __m128i) -> __m128i {
    unsafe { _mm_xor_si128(_mm_slli_epi32::<8>(value), _mm_srli_epi32::<24>(value)) }
}

#[inline(always)]
fn rotl7(value: __m128i) -> __m128i {
    unsafe { _mm_xor_si128(_mm_slli_epi32::<7>(value), _mm_srli_epi32::<25>(value)) }
}

#[inline(always)]
fn splat(word: u32) -> __m128i {
    unsafe { _mm_set1_epi32(word as i32) }
}

#[inline(always)]
fn load_counters(counters: &[u32; 4]) -> __m128i {
    // SAFETY: 16 readable bytes; the unaligned form has no other requirement.
    unsafe { _mm_loadu_si128(counters.as_ptr().cast()) }
}

#[inline(always)]
unsafe fn xor_state4_sse2(buffer: *mut u8, words: [__m128i; 16]) {
    for word_group in 0..4 {
        let base = word_group * 4;
        let [b0, b1, b2, b3] = transpose4(
            words[base],
            words[base + 1],
            words[base + 2],
            words[base + 3],
        );
        let offset = word_group * 16;
        unsafe {
            xor_store16(buffer.add(offset), b0);
            xor_store16(buffer.add(BLOCK_LEN + offset), b1);
            xor_store16(buffer.add(2 * BLOCK_LEN + offset), b2);
            xor_store16(buffer.add(3 * BLOCK_LEN + offset), b3);
        }
    }
}

#[inline(always)]
fn transpose4(a: __m128i, b: __m128i, c: __m128i, d: __m128i) -> [__m128i; 4] {
    unsafe {
        let ab_lo = _mm_unpacklo_epi32(a, b);
        let ab_hi = _mm_unpackhi_epi32(a, b);
        let cd_lo = _mm_unpacklo_epi32(c, d);
        let cd_hi = _mm_unpackhi_epi32(c, d);
        [
            _mm_unpacklo_epi64(ab_lo, cd_lo),
            _mm_unpackhi_epi64(ab_lo, cd_lo),
            _mm_unpacklo_epi64(ab_hi, cd_hi),
            _mm_unpackhi_epi64(ab_hi, cd_hi),
        ]
    }
}

#[inline(always)]
unsafe fn xor_store16(dst: *mut u8, key: __m128i) {
    // `dst` is valid for one complete 16-byte segment in a complete 4-block
    // group. Unaligned forms are used because public buffers have no alignment
    // contract.
    unsafe {
        let data = _mm_loadu_si128(dst.cast::<__m128i>());
        _mm_storeu_si128(dst.cast::<__m128i>(), _mm_xor_si128(data, key));
    }
}

fn key_words(key: &[u8; KEY_LEN]) -> [u32; 8] {
    [
        load32::<0>(key),
        load32::<4>(key),
        load32::<8>(key),
        load32::<12>(key),
        load32::<16>(key),
        load32::<20>(key),
        load32::<24>(key),
        load32::<28>(key),
    ]
}

fn nonce_words(nonce: &[u8; NONCE_LEN]) -> [u32; 3] {
    [load32::<0>(nonce), load32::<4>(nonce), load32::<8>(nonce)]
}

#[inline(always)]
fn load32<const OFFSET: usize>(input: &[u8]) -> u32 {
    let bytes: [u8; 4] = input[OFFSET..OFFSET + 4]
        .try_into()
        .expect("static ChaCha20 load32 offset is in bounds");
    u32::from_le_bytes(bytes)
}
