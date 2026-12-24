//! ChaCha20 on eight blocks with AVX2, alone and interleaved with Poly1305, and on four.
//!
//! With eight blocks every ChaCha20 state word has its own register, one lane per block. Written
//! from RFC 8439 and the instruction descriptions. No branches or addresses
//! depend on secrets. `chacha20::portable` with `poly1305` is the reference
//! the tests compare against.

use core::arch::x86_64::{
    __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi32, _mm256_broadcastsi128_si256,
    _mm256_loadu_si256, _mm256_or_si256, _mm256_permute2x128_si256, _mm256_set1_epi32,
    _mm256_setr_epi8, _mm256_setr_epi32, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_unpackhi_epi32,
    _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm256_xor_si256,
};

use crate::chacha20::{KEY_LEN, NONCE_LEN};
#[cfg(target_pointer_width = "64")]
use crate::poly1305;

/// Eight blocks.
pub(super) const GROUP_LEN: usize = 512;
#[cfg(target_pointer_width = "64")]
const PAIRS_PER_ROUND: usize = 2;
// The ten double rounds must absorb the whole group, or a part of the ciphertext
// would be missing from the tag.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(10 * PAIRS_PER_ROUND * 32 >= GROUP_LEN);

/// XORs the keystream into whole groups.
#[target_feature(enable = "avx2")]
pub(super) fn xor_groups(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    groups: &mut [[u8; GROUP_LEN]],
) {
    let mut initial = initial_state(key, nonce, counter);
    for group in groups {
        let mut x = initial;
        for _ in 0..10 {
            double_round(&mut x);
        }
        xor_group(group, &x, &initial);
        initial[12] = next_counters(initial[12]);
    }
}

/// XORs four keystream blocks into `blocks`, in about the time of a single one: each register
/// holds a row of the state of two blocks, and the two pairs of blocks run side by side.
#[target_feature(enable = "avx2")]
pub(super) fn xor_four(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    blocks: &mut [u8; 256],
) {
    let [key_low, key_high] = key.as_chunks::<16>().0 else {
        unreachable!("the key has 32 bytes")
    };
    let mut last = [0u8; 16];
    last[..4].copy_from_slice(&counter.to_le_bytes());
    last[4..].copy_from_slice(nonce);
    let start = [
        both_halves(b"expand 32-byte k"),
        both_halves(key_low),
        both_halves(key_high),
        both_halves(&last),
    ];
    let counters = [
        add(start[3], _mm256_setr_epi32(0, 0, 0, 0, 1, 0, 0, 0)),
        add(start[3], _mm256_setr_epi32(2, 0, 0, 0, 3, 0, 0, 0)),
    ];
    // Two pairs of blocks, each row in a variable of its own so that it stays in a register.
    let (mut a, mut b, mut c, mut d) = (start[0], start[1], start[2], counters[0]);
    let (mut e, mut f, mut g, mut h) = (start[0], start[1], start[2], counters[1]);
    macro_rules! quarter_rounds {
        () => {
            (a, e) = (add(a, b), add(e, f));
            (d, h) = (rotl16(xor(d, a)), rotl16(xor(h, e)));
            (c, g) = (add(c, d), add(g, h));
            (b, f) = (rotl::<12, 20>(xor(b, c)), rotl::<12, 20>(xor(f, g)));
            (a, e) = (add(a, b), add(e, f));
            (d, h) = (rotl8(xor(d, a)), rotl8(xor(h, e)));
            (c, g) = (add(c, d), add(g, h));
            (b, f) = (rotl::<7, 25>(xor(b, c)), rotl::<7, 25>(xor(f, g)));
        };
    }
    for _ in 0..10 {
        quarter_rounds!();
        // The diagonals become columns, and back.
        (b, f) = (
            rotate_row::<0b00_11_10_01>(b),
            rotate_row::<0b00_11_10_01>(f),
        );
        (c, g) = (
            rotate_row::<0b01_00_11_10>(c),
            rotate_row::<0b01_00_11_10>(g),
        );
        (d, h) = (
            rotate_row::<0b10_01_00_11>(d),
            rotate_row::<0b10_01_00_11>(h),
        );
        quarter_rounds!();
        (b, f) = (
            rotate_row::<0b10_01_00_11>(b),
            rotate_row::<0b10_01_00_11>(f),
        );
        (c, g) = (
            rotate_row::<0b01_00_11_10>(c),
            rotate_row::<0b01_00_11_10>(g),
        );
        (d, h) = (
            rotate_row::<0b00_11_10_01>(d),
            rotate_row::<0b00_11_10_01>(h),
        );
    }
    let rows = [[a, b, c, d], [e, f, g, h]];
    let pairs = blocks.as_chunks_mut::<128>().0;
    for ((pair, [a, b, c, d]), counters) in pairs.iter_mut().zip(rows).zip(counters) {
        let a = add(a, start[0]);
        let b = add(b, start[1]);
        let c = add(c, start[2]);
        let d = add(d, counters);
        let halves = pair.as_chunks_mut::<32>().0;
        xor_into(&mut halves[0], _mm256_permute2x128_si256::<0x20>(a, b));
        xor_into(&mut halves[1], _mm256_permute2x128_si256::<0x20>(c, d));
        xor_into(&mut halves[2], _mm256_permute2x128_si256::<0x31>(a, b));
        xor_into(&mut halves[3], _mm256_permute2x128_si256::<0x31>(c, d));
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn rotate_row<const ORDER: i32>(row: __m256i) -> __m256i {
    _mm256_shuffle_epi32::<ORDER>(row)
}

#[inline]
#[target_feature(enable = "avx2")]
fn both_halves(bytes: &[u8; 16]) -> __m256i {
    // SAFETY: `bytes` is 16 readable bytes; the unaligned form has no other requirement.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) })
}

/// XORs whole groups and absorbs their ciphertext into `poly`, a few Poly1305
/// blocks after each double round. The vector and the integer units work at
/// the same time, so Poly1305 costs little on top of ChaCha20.
///
/// Opening hashes the group it is about to decrypt, sealing the one before.
/// Returns the number of bytes processed; the caller handles the rest.
#[cfg(target_pointer_width = "64")]
pub(crate) fn xor_and_authenticate<const OPEN: bool>(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
    poly: &mut poly1305::Context,
) -> usize {
    let groups = buffer.as_chunks_mut::<GROUP_LEN>().0;
    if groups.len() < 2 || !crate::cpu::avx2() {
        return 0;
    }
    // SAFETY: the CPU feature was checked above.
    unsafe { fused::<OPEN>(key, nonce, counter, groups, poly) };
    groups.len() * GROUP_LEN
}

#[cfg(target_pointer_width = "64")]
#[target_feature(enable = "avx2")]
fn fused<const OPEN: bool>(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    groups: &mut [[u8; GROUP_LEN]],
    poly: &mut poly1305::Context,
) {
    let mut poly = poly.pairs();
    let mut initial = initial_state(key, nonce, counter);
    for index in 0..groups.len() {
        let (before, rest) = groups.split_at_mut(index);
        let group = &mut rest[0];
        let source = if OPEN { Some(&*group) } else { before.last() };
        let pairs = source.map_or(&[][..], |bytes| bytes.as_chunks::<32>().0);
        let mut x = initial;
        for round in 0..10 {
            double_round(&mut x);
            for pair in pairs
                .iter()
                .skip(round * PAIRS_PER_ROUND)
                .take(PAIRS_PER_ROUND)
            {
                poly.absorb(pair);
            }
        }
        xor_group(group, &x, &initial);
        initial[12] = next_counters(initial[12]);
    }
    if !OPEN && let Some(last) = groups.last() {
        for pair in last.as_chunks::<32>().0 {
            poly.absorb(pair);
        }
    }
    poly.store();
}

#[inline]
#[target_feature(enable = "avx2")]
fn initial_state(key: &[u8; KEY_LEN], nonce: &[u8; NONCE_LEN], counter: u32) -> [__m256i; 16] {
    let mut state = [splat(0); 16];
    for (lane, word) in state
        .iter_mut()
        .zip([0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574])
    {
        *lane = splat(word);
    }
    for (lane, bytes) in state[4..12].iter_mut().zip(key.as_chunks::<4>().0) {
        *lane = splat(u32::from_le_bytes(*bytes));
    }
    state[12] = first_counters(counter);
    for (lane, bytes) in state[13..].iter_mut().zip(nonce.as_chunks::<4>().0) {
        *lane = splat(u32::from_le_bytes(*bytes));
    }
    state
}

/// The quarter rounds run one after the other: AVX2 has 16 registers, all taken
/// by the state. The indices are constants so that the state is not kept in
/// memory.
#[inline]
#[target_feature(enable = "avx2")]
fn double_round(x: &mut [__m256i; 16]) {
    quarter_round::<0, 4, 8, 12>(x);
    quarter_round::<1, 5, 9, 13>(x);
    quarter_round::<2, 6, 10, 14>(x);
    quarter_round::<3, 7, 11, 15>(x);
    quarter_round::<0, 5, 10, 15>(x);
    quarter_round::<1, 6, 11, 12>(x);
    quarter_round::<2, 7, 8, 13>(x);
    quarter_round::<3, 4, 9, 14>(x);
}

#[inline]
#[target_feature(enable = "avx2")]
fn quarter_round<const A: usize, const B: usize, const C: usize, const D: usize>(
    x: &mut [__m256i; 16],
) {
    x[A] = add(x[A], x[B]);
    x[D] = rotl16(xor(x[D], x[A]));
    x[C] = add(x[C], x[D]);
    x[B] = rotl::<12, 20>(xor(x[B], x[C]));
    x[A] = add(x[A], x[B]);
    x[D] = rotl8(xor(x[D], x[A]));
    x[C] = add(x[C], x[D]);
    x[B] = rotl::<7, 25>(xor(x[B], x[C]));
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat(word: u32) -> __m256i {
    _mm256_set1_epi32(word as i32)
}

#[inline]
#[target_feature(enable = "avx2")]
fn add(a: __m256i, b: __m256i) -> __m256i {
    _mm256_add_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn xor(a: __m256i, b: __m256i) -> __m256i {
    _mm256_xor_si256(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn rotl16(a: __m256i) -> __m256i {
    let indices = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9,
        14, 15, 12, 13,
    );
    _mm256_shuffle_epi8(a, indices)
}

#[inline]
#[target_feature(enable = "avx2")]
fn rotl8(a: __m256i) -> __m256i {
    let indices = _mm256_setr_epi8(
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14, 3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10,
        15, 12, 13, 14,
    );
    _mm256_shuffle_epi8(a, indices)
}

#[inline]
#[target_feature(enable = "avx2")]
fn rotl<const LEFT: i32, const RIGHT: i32>(a: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_slli_epi32::<LEFT>(a), _mm256_srli_epi32::<RIGHT>(a))
}

#[inline]
#[target_feature(enable = "avx2")]
fn first_counters(counter: u32) -> __m256i {
    add(splat(counter), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))
}

#[inline]
#[target_feature(enable = "avx2")]
fn next_counters(counters: __m256i) -> __m256i {
    add(counters, splat(8))
}

#[inline]
#[target_feature(enable = "avx2")]
fn xor_group(group: &mut [u8; GROUP_LEN], x: &[__m256i; 16], initial: &[__m256i; 16]) {
    for half in 0..2 {
        let w: [__m256i; 8] = core::array::from_fn(|i| add(x[8 * half + i], initial[8 * half + i]));
        // Transpose 8 words of 8 blocks: 32-bit, 64-bit, then 128-bit pieces.
        let ab = [
            _mm256_unpacklo_epi32(w[0], w[1]),
            _mm256_unpackhi_epi32(w[0], w[1]),
        ];
        let cd = [
            _mm256_unpacklo_epi32(w[2], w[3]),
            _mm256_unpackhi_epi32(w[2], w[3]),
        ];
        let ef = [
            _mm256_unpacklo_epi32(w[4], w[5]),
            _mm256_unpackhi_epi32(w[4], w[5]),
        ];
        let gh = [
            _mm256_unpacklo_epi32(w[6], w[7]),
            _mm256_unpackhi_epi32(w[6], w[7]),
        ];
        // `low[i]` holds words 0..4 of blocks i and i + 4, `high[i]` words 4..8.
        let low = [
            _mm256_unpacklo_epi64(ab[0], cd[0]),
            _mm256_unpackhi_epi64(ab[0], cd[0]),
            _mm256_unpacklo_epi64(ab[1], cd[1]),
            _mm256_unpackhi_epi64(ab[1], cd[1]),
        ];
        let high = [
            _mm256_unpacklo_epi64(ef[0], gh[0]),
            _mm256_unpackhi_epi64(ef[0], gh[0]),
            _mm256_unpacklo_epi64(ef[1], gh[1]),
            _mm256_unpackhi_epi64(ef[1], gh[1]),
        ];
        let halves = group.as_chunks_mut::<32>().0;
        for i in 0..4 {
            let first = _mm256_permute2x128_si256::<0x20>(low[i], high[i]);
            let second = _mm256_permute2x128_si256::<0x31>(low[i], high[i]);
            xor_into(&mut halves[2 * i + half], first);
            xor_into(&mut halves[2 * (i + 4) + half], second);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn xor_into(bytes: &mut [u8; 32], keystream: __m256i) {
    let pointer = bytes.as_mut_ptr().cast::<__m256i>();
    // SAFETY: `bytes` is 32 readable and writable bytes; the unaligned forms
    // have no alignment requirement.
    unsafe { _mm256_storeu_si256(pointer, xor(_mm256_loadu_si256(pointer), keystream)) };
}
