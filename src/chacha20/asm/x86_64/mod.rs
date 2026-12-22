//! x86_64 ChaCha20 backend.
//!
//! The streaming hot path uses an eight-block AVX2 kernel for 512-byte groups
//! and a four-block SSE2 kernel for the 256-byte boundary. SSE2 is baseline for
//! x86_64; AVX2 is selected with runtime feature detection. Rust keeps the
//! public counter-range check, tail handling, and key ownership; the unsafe
//! boundary is limited to fixed-width SIMD operations over complete blocks.

use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_set_epi32, _mm_set1_epi32, _mm_slli_epi32,
    _mm_srli_epi32, _mm_storeu_si128, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm_xor_si128,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i, _mm256_add_epi32, _mm256_set_epi32, _mm256_set1_epi32, _mm256_slli_epi32,
    _mm256_srli_epi32, _mm256_storeu_si256, _mm256_xor_si256,
};

use crate::chacha20::{BLOCK_LEN, KEY_LEN, NONCE_LEN, portable};

const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
const X4_BLOCKS: usize = 4;
const X4_BYTES: usize = X4_BLOCKS * BLOCK_LEN;
const X8_BLOCKS: usize = 8;
const X8_BYTES: usize = X8_BLOCKS * BLOCK_LEN;

pub(super) fn is_available(buffer: &[u8]) -> bool {
    buffer.len() >= X8_BYTES && crate::cpu::avx2()
}

pub(super) fn apply_keystream(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    if is_available(buffer) {
        let groups8 = buffer.len() / X8_BYTES;
        // SAFETY: runtime feature detection confirms AVX2. The buffer covers
        // `groups8 * 512` bytes, and the public wrapper has already checked
        // counter-space overflow for the whole stream.
        unsafe {
            xor8_groups_avx2(buffer.as_mut_ptr(), key, counter, nonce, groups8);
        }

        let processed_blocks = groups8 * X8_BLOCKS;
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
        return;
    }

    if buffer.len() >= X4_BYTES {
        let groups4 = buffer.len() / X4_BYTES;
        // SAFETY: x86_64 guarantees SSE2. This shorter path exists only for
        // 256..511 byte messages, where AVX2 cannot fill one eight-block group
        // and the portable per-block loop has high fixed overhead.
        unsafe {
            xor4_groups_sse2(buffer.as_mut_ptr(), key, counter, nonce, groups4);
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
        return;
    }

    for (block_index, chunk) in buffer.chunks_mut(BLOCK_LEN).enumerate() {
        let counter = counter.wrapping_add(block_index as u32);
        let mut keystream = portable::block(key, counter, nonce);
        for (byte, &key_byte) in chunk.iter_mut().zip(keystream.iter()) {
            *byte ^= key_byte;
        }
        crate::zeroize::bytes(&mut keystream);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn xor8_groups_avx2(
    buffer: *mut u8,
    key: &[u8; KEY_LEN],
    counter: u32,
    nonce: &[u8; NONCE_LEN],
    groups: usize,
) {
    let key_words = key_words(key);
    let nonce_words = nonce_words(nonce);

    for group in 0..groups {
        let group_counter = counter.wrapping_add((group * X8_BLOCKS) as u32);
        let blocks = unsafe { blocks8_avx2(key_words, group_counter, nonce_words) };
        let group_ptr = unsafe { buffer.add(group * X8_BYTES) };
        xor_blocks8(group_ptr, &blocks);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn blocks8_avx2(
    key: [u32; 8],
    counter: u32,
    nonce: [u32; 3],
) -> [[u8; BLOCK_LEN]; X8_BLOCKS] {
    let mut x = [
        splat8(CONSTANTS[0]),
        splat8(CONSTANTS[1]),
        splat8(CONSTANTS[2]),
        splat8(CONSTANTS[3]),
        splat8(key[0]),
        splat8(key[1]),
        splat8(key[2]),
        splat8(key[3]),
        splat8(key[4]),
        splat8(key[5]),
        splat8(key[6]),
        splat8(key[7]),
        counters8(counter),
        splat8(nonce[0]),
        splat8(nonce[1]),
        splat8(nonce[2]),
    ];
    let original = x;

    for _ in 0..10 {
        quarter_round8(&mut x, 0, 4, 8, 12);
        quarter_round8(&mut x, 1, 5, 9, 13);
        quarter_round8(&mut x, 2, 6, 10, 14);
        quarter_round8(&mut x, 3, 7, 11, 15);

        quarter_round8(&mut x, 0, 5, 10, 15);
        quarter_round8(&mut x, 1, 6, 11, 12);
        quarter_round8(&mut x, 2, 7, 8, 13);
        quarter_round8(&mut x, 3, 4, 9, 14);
    }

    for (word, addend) in x.iter_mut().zip(original) {
        *word = _mm256_add_epi32(*word, addend);
    }

    store_lanes8(x)
}

#[target_feature(enable = "avx2")]
fn quarter_round8(state: &mut [__m256i; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = _mm256_add_epi32(state[a], state[b]);
    state[d] = rotl8_16(_mm256_xor_si256(state[d], state[a]));

    state[c] = _mm256_add_epi32(state[c], state[d]);
    state[b] = rotl8_12(_mm256_xor_si256(state[b], state[c]));

    state[a] = _mm256_add_epi32(state[a], state[b]);
    state[d] = rotl8_8(_mm256_xor_si256(state[d], state[a]));

    state[c] = _mm256_add_epi32(state[c], state[d]);
    state[b] = rotl8_7(_mm256_xor_si256(state[b], state[c]));
}

#[target_feature(enable = "avx2")]
fn rotl8_16(value: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_slli_epi32::<16>(value),
        _mm256_srli_epi32::<16>(value),
    )
}

#[target_feature(enable = "avx2")]
fn rotl8_12(value: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_slli_epi32::<12>(value),
        _mm256_srli_epi32::<20>(value),
    )
}

#[target_feature(enable = "avx2")]
fn rotl8_8(value: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_slli_epi32::<8>(value),
        _mm256_srli_epi32::<24>(value),
    )
}

#[target_feature(enable = "avx2")]
fn rotl8_7(value: __m256i) -> __m256i {
    _mm256_xor_si256(
        _mm256_slli_epi32::<7>(value),
        _mm256_srli_epi32::<25>(value),
    )
}

#[target_feature(enable = "avx2")]
fn splat8(word: u32) -> __m256i {
    _mm256_set1_epi32(word as i32)
}

#[target_feature(enable = "avx2")]
fn counters8(counter: u32) -> __m256i {
    _mm256_set_epi32(
        counter.wrapping_add(7) as i32,
        counter.wrapping_add(6) as i32,
        counter.wrapping_add(5) as i32,
        counter.wrapping_add(4) as i32,
        counter.wrapping_add(3) as i32,
        counter.wrapping_add(2) as i32,
        counter.wrapping_add(1) as i32,
        counter as i32,
    )
}

#[target_feature(enable = "avx2")]
fn store_lanes8(words: [__m256i; 16]) -> [[u8; BLOCK_LEN]; X8_BLOCKS] {
    let mut lanes = [[0u32; X8_BLOCKS]; 16];
    for (index, word) in words.into_iter().enumerate() {
        unsafe {
            _mm256_storeu_si256(lanes[index].as_mut_ptr().cast::<__m256i>(), word);
        }
    }

    let mut out = [[0u8; BLOCK_LEN]; X8_BLOCKS];
    for block in 0..X8_BLOCKS {
        for word in 0..16 {
            out[block][word * 4..word * 4 + 4].copy_from_slice(&lanes[word][block].to_le_bytes());
        }
    }
    out
}

fn xor_blocks8(buffer: *mut u8, blocks: &[[u8; BLOCK_LEN]; X8_BLOCKS]) {
    for (block_index, block) in blocks.iter().enumerate() {
        let block_ptr = unsafe { buffer.add(block_index * BLOCK_LEN) };
        for (offset, &key_byte) in block.iter().enumerate() {
            unsafe {
                let byte = block_ptr.add(offset);
                *byte ^= key_byte;
            }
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
    if groups4 != 0 {
        // SAFETY: same contract as the production caller, restricted to
        // complete four-block groups for direct differential tests.
        unsafe {
            xor4_groups_sse2(buffer.as_mut_ptr(), key, counter, nonce, groups4);
        }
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

#[target_feature(enable = "sse2")]
unsafe fn xor4_groups_sse2(
    buffer: *mut u8,
    key: &[u8; KEY_LEN],
    counter: u32,
    nonce: &[u8; NONCE_LEN],
    groups: usize,
) {
    let key_words = key_words(key);
    let nonce_words = nonce_words(nonce);

    for group in 0..groups {
        let group_counter = counter.wrapping_add((group * X4_BLOCKS) as u32);
        let words = unsafe { state4_sse2(key_words, group_counter, nonce_words) };
        let group_ptr = unsafe { buffer.add(group * X4_BYTES) };
        unsafe {
            xor_state4_sse2(group_ptr, words);
        }
    }
}

#[inline(always)]
unsafe fn state4_sse2(key: [u32; 8], counter: u32, nonce: [u32; 3]) -> [__m128i; 16] {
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
        counters(counter),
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
fn counters(counter: u32) -> __m128i {
    unsafe {
        _mm_set_epi32(
            counter.wrapping_add(3) as i32,
            counter.wrapping_add(2) as i32,
            counter.wrapping_add(1) as i32,
            counter as i32,
        )
    }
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
