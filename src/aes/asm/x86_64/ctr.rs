//! CTR keystream in groups of eight registers: eight blocks in XMM, 16 in YMM (`VAES`) or 32 in ZMM
//! registers, and one batch for the blocks that are left.
//!
//! Written from SP 800-38A, FIPS 197 and the instruction descriptions. Constant time: AES
//! instructions, XORs, additions of the public counter and fixed shuffles. Branches and addresses
//! depend on lengths and on the counter, which is public too. See `audit/aes.md`.

#[cfg(any(miri, not(target_pointer_width = "64")))]
use core::arch::x86_64::_mm256_aesenc_epi128;
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi64, _mm_aesenc_si128, _mm_aesenclast_si128, _mm_set_epi8,
    _mm_set_epi64x, _mm_setzero_si128, _mm_shuffle_epi8, _mm_xor_si128, _mm256_add_epi64,
    _mm256_aesenclast_epi128, _mm256_broadcastsi128_si256, _mm256_loadu_si256, _mm256_set_epi64x,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_storeu_si256, _mm256_xor_si256,
    _mm512_add_epi64, _mm512_aesenc_epi128, _mm512_aesenclast_epi128, _mm512_broadcast_i32x4,
    _mm512_loadu_si512, _mm512_set_epi64, _mm512_setzero_si512, _mm512_shuffle_epi8,
    _mm512_storeu_si512, _mm512_xor_si512,
};

#[cfg(all(not(miri), target_pointer_width = "64"))]
use super::rounds::{round128, round256};
use super::{LANES, load, store};
use crate::aes::asm::middle_rounds;
use crate::aes::portable::RoundKeys;
use crate::cpu::Width;

/// XORs the keystream from `counter` on into `blocks` and writes the block of keystream after that
/// into `next`. The lower half of the counter must not pass 2^64 on the way.
///
/// # Safety
///
/// The CPU has AES-NI and `SSSE3`, and what `width` stands for.
pub(super) unsafe fn xor<const R: usize>(
    round_keys: &RoundKeys,
    width: Width,
    counter: u128,
    blocks: &mut [[u8; 16]],
    next: Option<&mut [u8; 16]>,
) {
    // SAFETY: the caller guarantees the features of every width up to `width`.
    unsafe {
        let mut counter = native(counter);
        let mut rest = blocks;
        if width == Width::Zmm {
            let (groups, after) = rest.as_chunks_mut::<{ 4 * LANES }>();
            if !groups.is_empty() {
                counter = groups512::<R>(round_keys, counter, groups);
            }
            rest = after;
        }
        if width >= Width::Ymm {
            let (groups, after) = rest.as_chunks_mut::<{ 2 * LANES }>();
            if !groups.is_empty() {
                counter = groups256::<R>(round_keys, counter, groups);
            }
            rest = after;
        }
        let (groups, rest) = rest.as_chunks_mut::<LANES>();
        if !groups.is_empty() {
            counter = groups128::<R>(round_keys, counter, groups);
        }
        match rest.len() + usize::from(next.is_some()) {
            0 => {}
            1 => last::<R, 1>(round_keys, counter, rest, next),
            2..=4 => last::<R, 4>(round_keys, counter, rest, next),
            _ => last::<R, LANES>(round_keys, counter, rest, next),
        }
    }
}

/// The counter as two integers, the lower half in the lower lane.
#[inline]
#[target_feature(enable = "aes,ssse3")]
fn native(counter: u128) -> __m128i {
    _mm_set_epi64x((counter >> 64) as i64, counter as i64)
}

/// The byte order that makes a counter block of [`native`].
#[inline]
#[target_feature(enable = "aes,ssse3")]
fn big_endian() -> __m128i {
    _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
}

/// Fills `x` with the counter blocks from `counter` on, already with the first round key.
#[inline]
#[target_feature(enable = "aes,ssse3")]
fn start<const N: usize>(round_keys: &RoundKeys, counter: __m128i, x: &mut [__m128i; N]) {
    let key = load(&round_keys[0]);
    for (step, lane) in x.iter_mut().enumerate() {
        let block = _mm_add_epi64(counter, _mm_set_epi64x(0, step as i64));
        *lane = _mm_xor_si128(_mm_shuffle_epi8(block, big_endian()), key);
    }
}

/// The rounds between the first key and the last round.
#[inline]
#[target_feature(enable = "aes,ssse3")]
fn middle128<const R: usize>(round_keys: &RoundKeys, x: &mut [__m128i; LANES]) {
    #[cfg(all(not(miri), target_pointer_width = "64"))]
    middle_rounds!(R, ROUND, {
        // SAFETY: reads a round key; the caller has the features.
        unsafe { round128!(x, round_keys, ROUND, [], []) };
    });
    #[cfg(any(miri, not(target_pointer_width = "64")))]
    middle_rounds!(R, ROUND, {
        let key = load(&round_keys[ROUND]);
        for lane in x.iter_mut() {
            *lane = _mm_aesenc_si128(*lane, key);
        }
    });
}

/// The blocks that are left, fewer than eight, and the block of keystream after them: at most `N`
/// together.
#[inline(never)]
#[target_feature(enable = "aes,ssse3")]
fn last<const R: usize, const N: usize>(
    round_keys: &RoundKeys,
    counter: __m128i,
    blocks: &mut [[u8; 16]],
    next: Option<&mut [u8; 16]>,
) {
    let mut x = [_mm_setzero_si128(); N];
    start(round_keys, counter, &mut x);
    if let Ok(x) = <&mut [__m128i; LANES]>::try_from(x.as_mut_slice()) {
        middle128::<R>(round_keys, x);
    } else {
        middle_rounds!(R, ROUND, {
            let key = load(&round_keys[ROUND]);
            for lane in x.iter_mut() {
                *lane = _mm_aesenc_si128(*lane, key);
            }
        });
    }
    let key = load(&round_keys[R]);
    for lane in x.iter_mut() {
        *lane = _mm_aesenclast_si128(*lane, key);
    }
    let used = blocks.len();
    for (block, stream) in blocks.iter_mut().zip(&x) {
        store(block, _mm_xor_si128(load(block), *stream));
    }
    if let Some(next) = next {
        store(next, x[used % N]);
    }
}

#[inline(never)]
#[target_feature(enable = "aes,ssse3")]
fn groups128<const R: usize>(
    round_keys: &RoundKeys,
    mut counter: __m128i,
    groups: &mut [[[u8; 16]; LANES]],
) -> __m128i {
    for group in groups {
        let mut x = [_mm_setzero_si128(); LANES];
        start(round_keys, counter, &mut x);
        counter = _mm_add_epi64(counter, _mm_set_epi64x(0, LANES as i64));
        middle128::<R>(round_keys, &mut x);
        let key = load(&round_keys[R]);
        for (block, lane) in group.iter_mut().zip(&x) {
            let stream = _mm_aesenclast_si128(*lane, key);
            store(block, _mm_xor_si128(load(block), stream));
        }
    }
    counter
}

#[inline]
#[target_feature(enable = "avx2")]
fn xor256(pair: &mut [[u8; 16]; 2], stream: __m256i) {
    // SAFETY: `pair` is a valid, writable 32-byte reference; unaligned load and store.
    unsafe {
        let at = pair.as_mut_ptr().cast();
        _mm256_storeu_si256(at, _mm256_xor_si256(_mm256_loadu_si256(at), stream));
    }
}

#[inline(never)]
#[target_feature(enable = "aes,ssse3,avx2,vaes")]
fn groups256<const R: usize>(
    round_keys: &RoundKeys,
    counter: __m128i,
    groups: &mut [[[u8; 16]; 2 * LANES]],
) -> __m128i {
    let order = _mm256_broadcastsi128_si256(big_endian());
    let blocks = (2 * LANES * groups.len()) as i64;
    let mut base = _mm256_add_epi64(
        _mm256_broadcastsi128_si256(counter),
        _mm256_set_epi64x(0, 1, 0, 0),
    );
    for group in groups {
        let mut x = [_mm256_setzero_si256(); LANES];
        let key = _mm256_broadcastsi128_si256(load(&round_keys[0]));
        for (step, lane) in x.iter_mut().enumerate() {
            let step = 2 * step as i64;
            let block = _mm256_add_epi64(base, _mm256_set_epi64x(0, step, 0, step));
            *lane = _mm256_xor_si256(_mm256_shuffle_epi8(block, order), key);
        }
        let step = 2 * LANES as i64;
        base = _mm256_add_epi64(base, _mm256_set_epi64x(0, step, 0, step));
        #[cfg(all(not(miri), target_pointer_width = "64"))]
        middle_rounds!(R, ROUND, {
            // SAFETY: reads a round key; the caller has the features.
            unsafe { round256!(x, round_keys, ROUND, [], []) };
        });
        #[cfg(any(miri, not(target_pointer_width = "64")))]
        middle_rounds!(R, ROUND, {
            let key = _mm256_broadcastsi128_si256(load(&round_keys[ROUND]));
            for lane in &mut x {
                *lane = _mm256_aesenc_epi128(*lane, key);
            }
        });
        let key = _mm256_broadcastsi128_si256(load(&round_keys[R]));
        for (pair, lane) in group.as_chunks_mut::<2>().0.iter_mut().zip(&x) {
            xor256(pair, _mm256_aesenclast_epi128(*lane, key));
        }
    }
    _mm_add_epi64(counter, _mm_set_epi64x(0, blocks))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn xor512(four: &mut [[u8; 16]; 4], stream: __m512i) {
    // SAFETY: `four` is a valid, writable 64-byte reference; unaligned load and store.
    unsafe {
        let at = four.as_mut_ptr().cast();
        _mm512_storeu_si512(at, _mm512_xor_si512(_mm512_loadu_si512(at), stream));
    }
}

#[inline(never)]
#[target_feature(enable = "aes,ssse3,avx2,avx512f,avx512bw,vaes")]
fn groups512<const R: usize>(
    round_keys: &RoundKeys,
    counter: __m128i,
    groups: &mut [[[u8; 16]; 4 * LANES]],
) -> __m128i {
    let order = _mm512_broadcast_i32x4(big_endian());
    let blocks = (4 * LANES * groups.len()) as i64;
    let mut base = _mm512_add_epi64(
        _mm512_broadcast_i32x4(counter),
        _mm512_set_epi64(0, 3, 0, 2, 0, 1, 0, 0),
    );
    for group in groups {
        let mut x = [_mm512_setzero_si512(); LANES];
        let key = _mm512_broadcast_i32x4(load(&round_keys[0]));
        for (step, lane) in x.iter_mut().enumerate() {
            let step = 4 * step as i64;
            let block =
                _mm512_add_epi64(base, _mm512_set_epi64(0, step, 0, step, 0, step, 0, step));
            *lane = _mm512_xor_si512(_mm512_shuffle_epi8(block, order), key);
        }
        let step = 4 * LANES as i64;
        base = _mm512_add_epi64(base, _mm512_set_epi64(0, step, 0, step, 0, step, 0, step));
        middle_rounds!(R, ROUND, {
            let key = _mm512_broadcast_i32x4(load(&round_keys[ROUND]));
            for lane in &mut x {
                *lane = _mm512_aesenc_epi128(*lane, key);
            }
        });
        let key = _mm512_broadcast_i32x4(load(&round_keys[R]));
        for (four, lane) in group.as_chunks_mut::<4>().0.iter_mut().zip(&x) {
            xor512(four, _mm512_aesenclast_epi128(*lane, key));
        }
    }
    _mm_add_epi64(counter, _mm_set_epi64x(0, blocks))
}
