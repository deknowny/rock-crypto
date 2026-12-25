//! The one-pass kernels on AES-NI and `PCLMULQDQ`, eight blocks at a time, and on `VAES` and
//! `VPCLMULQDQ`, 16 blocks in YMM or 32 in ZMM registers.
//!
//! Written from SP 800-38D, FIPS 197 and the instruction descriptions. Constant time: only
//! AES and carry-less multiplication instructions, XORs, additions of the public counter and
//! fixed shuffles; branches and addresses depend on lengths alone.

#[cfg(all(not(miri), target_pointer_width = "64"))]
use core::arch::asm;
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi32, _mm_aesenc_si128, _mm_aesenclast_si128,
    _mm_set_epi32, _mm_set_epi64x, _mm_setzero_si128, _mm_xor_si128, _mm256_add_epi32,
    _mm256_aesenc_epi128, _mm256_aesenclast_epi128, _mm256_broadcastsi128_si256,
    _mm256_castsi256_si128, _mm256_clmulepi64_epi128, _mm256_extracti128_si256, _mm256_loadu_si256,
    _mm256_set_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_storeu_si256, _mm256_xor_si256, _mm256_zextsi128_si256, _mm512_add_epi32,
    _mm512_aesenc_epi128, _mm512_aesenclast_epi128, _mm512_broadcast_i32x4, _mm512_castsi512_si256,
    _mm512_clmulepi64_epi128, _mm512_extracti64x4_epi64, _mm512_loadu_si512, _mm512_set_epi32,
    _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_shuffle_epi32, _mm512_storeu_si512,
    _mm512_xor_si512, _mm512_zextsi128_si512,
};

use super::super::ghash::x86_64::{Acc, Key, Width, absorb, load, reverse, store};
use super::super::{NONCE_LEN, TAG_LEN};
use super::middle_rounds;
use crate::aes::RoundKeys;

/// Registers of blocks that go through the AES rounds together, of any width.
const LANES: usize = 8;

/// The byte order of [`reverse`] for both halves of a register, aligned for the operand of
/// `PSHUFB`.
#[cfg(all(not(miri), target_pointer_width = "64"))]
#[repr(align(32))]
struct Order([[u8; 16]; 2]);

#[cfg(all(not(miri), target_pointer_width = "64"))]
static REVERSE: Order = Order([[15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]; 2]);

/// The register of ciphertext that is multiplied in a middle round, or `LANES` for none: one in
/// each of the rounds 1 to 8, also for AES-256, where spreading them over 13 rounds measured the
/// same.
#[cfg(all(not(miri), target_pointer_width = "64"))]
const fn product(round: usize) -> usize {
    if round <= LANES { round - 1 } else { LANES }
}

/// One round for eight registers in an `asm!` block, with instructions for GHASH in the middle.
/// From intrinsics the compiler makes code that takes one register after the other through all
/// rounds, in which nearly every instruction waits for the one before.
#[cfg(all(not(miri), target_pointer_width = "64"))]
macro_rules! round128 {
    ($x:ident, $keys:ident, $round:expr, [$($line:literal),* $(,)?], [$($operands:tt)*]) => {
        asm!(
            "movdqu {k}, [{keys} + {offset}]",
            "aesenc {x0}, {k}",
            "aesenc {x1}, {k}",
            "aesenc {x2}, {k}",
            "aesenc {x3}, {k}",
            $($line,)*
            "aesenc {x4}, {k}",
            "aesenc {x5}, {k}",
            "aesenc {x6}, {k}",
            "aesenc {x7}, {k}",
            keys = in(reg) $keys.as_ptr(),
            offset = const 16 * $round,
            k = out(xmm_reg) _,
            x0 = inout(xmm_reg) $x[0],
            x1 = inout(xmm_reg) $x[1],
            x2 = inout(xmm_reg) $x[2],
            x3 = inout(xmm_reg) $x[3],
            x4 = inout(xmm_reg) $x[4],
            x5 = inout(xmm_reg) $x[5],
            x6 = inout(xmm_reg) $x[6],
            x7 = inout(xmm_reg) $x[7],
            $($operands)*
            options(readonly, nostack, preserves_flags),
        )
    };
}

/// [`round128`] for registers of 256 bits.
#[cfg(all(not(miri), target_pointer_width = "64"))]
macro_rules! round256 {
    ($x:ident, $keys:ident, $round:expr, [$($line:literal),* $(,)?], [$($operands:tt)*]) => {
        asm!(
            "vbroadcasti128 {k}, xmmword ptr [{keys} + {offset}]",
            "vaesenc {x0}, {x0}, {k}",
            "vaesenc {x1}, {x1}, {k}",
            "vaesenc {x2}, {x2}, {k}",
            "vaesenc {x3}, {x3}, {k}",
            $($line,)*
            "vaesenc {x4}, {x4}, {k}",
            "vaesenc {x5}, {x5}, {k}",
            "vaesenc {x6}, {x6}, {k}",
            "vaesenc {x7}, {x7}, {k}",
            keys = in(reg) $keys.as_ptr(),
            offset = const 16 * $round,
            k = out(ymm_reg) _,
            x0 = inout(ymm_reg) $x[0],
            x1 = inout(ymm_reg) $x[1],
            x2 = inout(ymm_reg) $x[2],
            x3 = inout(ymm_reg) $x[3],
            x4 = inout(ymm_reg) $x[4],
            x5 = inout(ymm_reg) $x[5],
            x6 = inout(ymm_reg) $x[6],
            x7 = inout(ymm_reg) $x[7],
            $($operands)*
            options(readonly, nostack, preserves_flags),
        )
    };
}

/// `round_keys` must come from the hardware schedule of a key with `rounds` rounds.
pub(super) fn crypt<const OPEN: bool>(
    round_keys: &RoundKeys,
    rounds: usize,
    hash: &Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    // SAFETY: a GHASH `Key` exists only on a CPU with AES-NI, `PCLMULQDQ` and `SSSE3`.
    unsafe {
        match rounds {
            10 => message::<10, OPEN>(round_keys, hash, nonce, aad, in_out),
            _ => message::<14, OPEN>(round_keys, hash, nonce, aad, in_out),
        }
    }
}

#[target_feature(enable = "aes,pclmulqdq,ssse3")]
fn message<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    let lengths = _mm_set_epi64x(aad.len() as i64 * 8, in_out.len() as i64 * 8);
    let mut y = _mm_setzero_si128();
    if !aad.is_empty() {
        let (blocks, rest) = aad.as_chunks::<16>();
        y = absorb(hash, y, blocks);
        if !rest.is_empty() {
            y = absorb(hash, y, &[padded(rest)]);
        }
    }

    // Counter blocks are kept byte-reversed: the counter is the lowest 32-bit lane.
    let mut first = [0u8; 16];
    first[..NONCE_LEN].copy_from_slice(nonce);
    first[15] = 1;
    let first = reverse(load(&first));
    let mut counter = _mm_add_epi32(first, _mm_set_epi32(0, 0, 0, 1));

    // What is left after the groups goes to a function of its own: its buffers would otherwise be on the
    // stack below the frames of the wide kernels.
    let (whole, rest) = in_out.split_at_mut(in_out.len() / (16 * LANES) * (16 * LANES));
    let mut blocks = whole.as_chunks_mut::<16>().0;
    if hash.width() == Width::Zmm {
        let (groups, rest) = blocks.as_chunks_mut::<32>();
        if !groups.is_empty() {
            // SAFETY: the width proves the features.
            y = unsafe { groups512::<R, OPEN>(round_keys, hash, &mut counter, y, groups) };
        }
        blocks = rest;
    }
    if hash.width() >= Width::Ymm {
        let (groups, rest) = blocks.as_chunks_mut::<16>();
        if !groups.is_empty() {
            // SAFETY: as above.
            y = unsafe { groups256::<R, OPEN>(round_keys, hash, &mut counter, y, groups) };
        }
        blocks = rest;
    }

    let groups = blocks.as_chunks_mut::<LANES>().0;
    if !groups.is_empty() {
        y = groups128::<R, OPEN>(round_keys, hash, &mut counter, y, groups);
    }
    last_blocks::<R, OPEN>(round_keys, hash, first, counter, y, rest, lengths)
}

/// The end of a message, less than eight whole blocks, and the tag. `first` is the counter block of
/// its mask, `counter` that of the first block here.
#[inline(never)]
#[target_feature(enable = "aes,pclmulqdq,ssse3")]
fn last_blocks<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    first: __m128i,
    counter: __m128i,
    mut y: __m128i,
    rest: &mut [u8],
    lengths: __m128i,
) -> [u8; TAG_LEN] {
    let (blocks, partial) = rest.as_chunks_mut::<16>();
    let mut last = padded(partial);
    if OPEN {
        y = finish(hash, y, blocks, &last, !partial.is_empty(), lengths);
    }
    // The mask of the tag and the keystream for the rest of the message, encrypted together.
    let mut x = [first; 1 + LANES];
    for (step, lane) in x[1..].iter_mut().enumerate() {
        *lane = _mm_add_epi32(counter, _mm_set_epi32(0, 0, 0, step as i32));
    }
    let used = 1 + blocks.len() + usize::from(!partial.is_empty());
    if used <= 2 {
        encrypt_some::<R, 2>(round_keys, &mut x);
    } else if used <= 4 {
        encrypt_some::<R, 4>(round_keys, &mut x);
    } else {
        encrypt_some::<R, { 1 + LANES }>(round_keys, &mut x);
    }
    let (mask, x) = (x[0], &x[1..]);
    for (block, &stream) in blocks.iter_mut().zip(x) {
        store(block, _mm_xor_si128(load(block), stream));
    }
    if !partial.is_empty() {
        let output = _mm_xor_si128(load(&last), x[blocks.len() % LANES]);
        store(&mut last, output);
        let (used, padding) = last.split_at_mut(partial.len());
        partial.copy_from_slice(used);
        padding.fill(0);
    }
    if !OPEN {
        y = finish(hash, y, blocks, &last, !partial.is_empty(), lengths);
    }
    let mut tag = [0u8; TAG_LEN];
    store(&mut tag, _mm_xor_si128(reverse(y), mask));
    tag
}

/// Absorbs the last ciphertext blocks, of which `partial` is used if `has_partial`, and the
/// lengths.
#[inline]
#[target_feature(enable = "aes,pclmulqdq,ssse3")]
fn finish(
    hash: &Key,
    mut y: __m128i,
    mut blocks: &[[u8; 16]],
    partial: &[u8; 16],
    has_partial: bool,
    lengths: __m128i,
) -> __m128i {
    let extra = 1 + usize::from(has_partial);
    if blocks.len() + extra > LANES {
        y = absorb(hash, y, blocks);
        blocks = &[];
    }
    let mut sum = hash.sum(blocks.len() + extra);
    for block in blocks {
        sum.add(_mm_xor_si128(reverse(load(block)), y));
        y = _mm_setzero_si128();
    }
    if has_partial {
        sum.add(_mm_xor_si128(reverse(load(partial)), y));
        y = _mm_setzero_si128();
    }
    sum.add(_mm_xor_si128(lengths, y));
    sum.reduce()
}

fn padded(bytes: &[u8]) -> [u8; 16] {
    let mut block = [0u8; 16];
    block[..bytes.len()].copy_from_slice(bytes);
    block
}

/// Encrypts the first `N` byte-reversed counter blocks of `x`.
#[inline]
#[target_feature(enable = "aes,pclmulqdq,ssse3")]
fn encrypt_some<const R: usize, const N: usize>(
    round_keys: &RoundKeys,
    x: &mut [__m128i; 1 + LANES],
) {
    let mut lanes = [_mm_setzero_si128(); N];
    for (lane, counter) in lanes.iter_mut().zip(x.iter()) {
        *lane = reverse(*counter);
    }
    encrypt::<R, N>(round_keys, &mut lanes);
    x[..N].copy_from_slice(&lanes);
}

#[inline]
#[target_feature(enable = "aes,pclmulqdq,ssse3")]
fn encrypt<const R: usize, const N: usize>(round_keys: &RoundKeys, x: &mut [__m128i; N]) {
    let key = load(&round_keys[0]);
    for lane in x.iter_mut() {
        *lane = _mm_xor_si128(*lane, key);
    }
    middle_rounds!(R, ROUND, {
        let key = load(&round_keys[ROUND]);
        for lane in x.iter_mut() {
            *lane = _mm_aesenc_si128(*lane, key);
        }
    });
    let key = load(&round_keys[R]);
    for lane in x.iter_mut() {
        *lane = _mm_aesenclast_si128(*lane, key);
    }
}

/// Encrypts or decrypts groups of eight blocks and absorbs their ciphertext: a block in each of
/// the rounds 1 to 8, the reduction before the last round.
#[inline(never)]
#[target_feature(enable = "aes,pclmulqdq,ssse3")]
fn groups128<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    counter: &mut __m128i,
    mut y: __m128i,
    groups: &mut [[[u8; 16]; LANES]],
) -> __m128i {
    let (powers, folds) = hash.operands::<LANES>();
    // The array of registers is filled and read in place. A closure that returns it, or a loop that
    // takes it by value, adds copies to the frame in builds for size. The same in the wider kernels.
    let mut next_counters = |x: &mut [__m128i; LANES]| {
        for (step, lane) in x.iter_mut().enumerate() {
            *lane = reverse(_mm_add_epi32(*counter, _mm_set_epi32(0, 0, 0, step as i32)));
        }
        *counter = _mm_add_epi32(*counter, _mm_set_epi32(0, 0, 0, LANES as i32));
    };
    if !OPEN && let Some(group) = groups.first_mut() {
        let mut x = [_mm_setzero_si128(); LANES];
        next_counters(&mut x);
        encrypt::<R, LANES>(round_keys, &mut x);
        for (block, stream) in group.iter_mut().zip(&x) {
            store(block, _mm_xor_si128(load(block), *stream));
        }
    }
    for index in usize::from(!OPEN)..groups.len() {
        let (before, rest) = groups.split_at_mut(index);
        let group = &mut rest[0];
        let source = if OPEN { &*group } else { &before[index - 1] };
        let mut x = [_mm_setzero_si128(); LANES];
        next_counters(&mut x);
        let key = load(&round_keys[0]);
        for lane in &mut x {
            *lane = _mm_xor_si128(*lane, key);
        }
        let (mut lo, mut mid, mut hi) = (
            _mm_setzero_si128(),
            _mm_setzero_si128(),
            _mm_setzero_si128(),
        );
        #[cfg(all(not(miri), target_pointer_width = "64"))]
        middle_rounds!(R, ROUND, {
            if const { product(ROUND) == 0 } {
                let first = y;
                // SAFETY: reads the round key, the register with the number `product` of `source`,
                // `powers` and `folds`, arrays of eight, the last two aligned as `Key` is, and 16
                // bytes of `REVERSE`. The caller has the features.
                unsafe {
                    round128!(x, round_keys, ROUND, [
                        "movdqu {a}, [{source} + {at}]",
                        "pshufb {a}, [{constants}]",
                        "pxor {a}, {y}",
                        "pshufd {mid}, {a}, 0x4e",
                        "pxor {mid}, {a}",
                        "movdqa {hi}, {a}",
                        "pclmulqdq {a}, [{powers} + {at}], 0x00",
                        "pclmulqdq {hi}, [{powers} + {at}], 0x11",
                        "pclmulqdq {mid}, [{folds} + {at}], 0x00",
                        "movdqa {lo}, {a}",
                    ], [
                    at = const 16 * (product(ROUND) % LANES),
                    source = in(reg) source.as_ptr(),
                    powers = in(reg) powers.as_ptr(),
                    folds = in(reg) folds.as_ptr(),
                    constants = in(reg) REVERSE.0.as_ptr(),
                    y = in(xmm_reg) first,
                    a = out(xmm_reg) _,
                    lo = out(xmm_reg) lo,
                    mid = out(xmm_reg) mid,
                    hi = out(xmm_reg) hi,
                    ]);
                }
            } else if const { product(ROUND) < LANES } {
                // SAFETY: as above.
                unsafe {
                    round128!(x, round_keys, ROUND, [
                        "movdqu {a}, [{source} + {at}]",
                        "pshufb {a}, [{constants}]",
                        "pshufd {b}, {a}, 0x4e",
                        "pxor {b}, {a}",
                        "movdqa {c}, {a}",
                        "pclmulqdq {c}, [{powers} + {at}], 0x00",
                        "pclmulqdq {a}, [{powers} + {at}], 0x11",
                        "pclmulqdq {b}, [{folds} + {at}], 0x00",
                        "pxor {lo}, {c}",
                        "pxor {hi}, {a}",
                        "pxor {mid}, {b}",
                    ], [
                    at = const 16 * (product(ROUND) % LANES),
                    source = in(reg) source.as_ptr(),
                    powers = in(reg) powers.as_ptr(),
                    folds = in(reg) folds.as_ptr(),
                    constants = in(reg) REVERSE.0.as_ptr(),
                    a = out(xmm_reg) _,
                    b = out(xmm_reg) _,
                    c = out(xmm_reg) _,
                    lo = inout(xmm_reg) lo,
                    mid = inout(xmm_reg) mid,
                    hi = inout(xmm_reg) hi,
                    ]);
                }
            } else {
                // SAFETY: reads the round key; the caller has the features.
                unsafe { round128!(x, round_keys, ROUND, [], []) };
            }
        });
        // The same accesses made with intrinsics: for Miri, which does not run assembly, and for
        // x86_64 with 32-bit pointers, where the upper half of a register with a pointer is
        // undefined and the addresses in the assembly use all of it. The assembly itself is covered
        // by the tests at every width and by the inaccessible pages around the message in `memory`.
        #[cfg(any(miri, not(target_pointer_width = "64")))]
        {
            let mut acc = Acc { lo, mid, hi };
            middle_rounds!(R, ROUND, {
                let key = load(&round_keys[ROUND]);
                for lane in &mut x {
                    *lane = _mm_aesenc_si128(*lane, key);
                }
                if ROUND <= LANES {
                    let index = (ROUND - 1) % LANES;
                    let mut block = reverse(load(&source[index]));
                    if index == 0 {
                        block = _mm_xor_si128(block, y);
                    }
                    acc.mul_add(block, load(&powers[index]), load(&folds[index]));
                }
            });
            Acc { lo, mid, hi } = acc;
        }
        y = Acc { lo, mid, hi }.reduce();
        let key = load(&round_keys[R]);
        for (lane, block) in x.iter().zip(group) {
            let stream = _mm_aesenclast_si128(*lane, key);
            store(block, _mm_xor_si128(load(block), stream));
        }
    }
    if !OPEN && let Some(source) = groups.last() {
        y = absorb(hash, y, source);
    }
    y
}

/// Encrypts or decrypts groups of 16 blocks in eight YMM registers and absorbs their
/// ciphertext, 16 blocks per reduction.
#[target_feature(enable = "aes,pclmulqdq,ssse3,avx2,vaes,vpclmulqdq")]
fn groups256<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    counter: &mut __m128i,
    mut y: __m128i,
    groups: &mut [[[u8; 16]; 16]],
) -> __m128i {
    let (powers, folds) = hash.operands::<16>();
    let (powers, folds) = (powers.as_chunks::<2>().0, folds.as_chunks::<2>().0);
    let mut base = _mm256_add_epi32(
        _mm256_broadcastsi128_si256(*counter),
        _mm256_set_epi32(0, 0, 0, 1, 0, 0, 0, 0),
    );
    *counter = _mm_add_epi32(
        *counter,
        _mm_set_epi32(0, 0, 0, (groups.len() * 16) as u32 as i32),
    );
    let mut next_counters = |x: &mut [__m256i; LANES]| {
        for (step, lane) in x.iter_mut().enumerate() {
            let step = 2 * step as i32;
            *lane = reverse256(_mm256_add_epi32(
                base,
                _mm256_set_epi32(0, 0, 0, step, 0, 0, 0, step),
            ));
        }
        base = _mm256_add_epi32(base, _mm256_set_epi32(0, 0, 0, 16, 0, 0, 0, 16));
    };
    if !OPEN && let Some(group) = groups.first_mut() {
        let mut x = [_mm256_setzero_si256(); LANES];
        next_counters(&mut x);
        encrypt256::<R>(round_keys, &mut x);
        for (lane, part) in x.iter().zip(group.as_chunks_mut::<2>().0) {
            store256(part, _mm256_xor_si256(load256(part), *lane));
        }
    }
    for index in usize::from(!OPEN)..groups.len() {
        let (before, rest) = groups.split_at_mut(index);
        let group = &mut rest[0];
        let source = if OPEN { &*group } else { &before[index - 1] };
        let source = source.as_chunks::<2>().0;
        let mut x = [_mm256_setzero_si256(); LANES];
        next_counters(&mut x);

        let key = _mm256_broadcastsi128_si256(load(&round_keys[0]));
        for lane in &mut x {
            *lane = _mm256_xor_si256(*lane, key);
        }
        let (mut lo, mut mid, mut hi) = (
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
        );
        #[cfg(all(not(miri), target_pointer_width = "64"))]
        middle_rounds!(R, ROUND, {
            if const { product(ROUND) == 0 } {
                let first = _mm256_zextsi128_si256(y);
                // SAFETY: reads the round key, the register with the number `product` of `source`,
                // `powers` and `folds`, arrays of eight, and 32 bytes of `REVERSE`. The caller has
                // the features.
                unsafe {
                    round256!(x, round_keys, ROUND, [
                        "vmovdqu {a}, [{source} + {at}]",
                        "vpshufb {a}, {a}, [{constants}]",
                        "vpxor {a}, {a}, {y}",
                        "vpshufd {b}, {a}, 0x4e",
                        "vpxor {b}, {b}, {a}",
                        "vpclmulqdq {lo}, {a}, [{powers} + {at}], 0x00",
                        "vpclmulqdq {hi}, {a}, [{powers} + {at}], 0x11",
                        "vpclmulqdq {mid}, {b}, [{folds} + {at}], 0x00",
                    ], [
                    at = const 32 * (product(ROUND) % LANES),
                    source = in(reg) source.as_ptr(),
                    powers = in(reg) powers.as_ptr(),
                    folds = in(reg) folds.as_ptr(),
                    constants = in(reg) REVERSE.0.as_ptr(),
                    y = in(ymm_reg) first,
                    a = out(ymm_reg) _,
                    b = out(ymm_reg) _,
                    lo = out(ymm_reg) lo,
                    mid = out(ymm_reg) mid,
                    hi = out(ymm_reg) hi,
                    ]);
                }
            } else if const { product(ROUND) < LANES } {
                // SAFETY: as above.
                unsafe {
                    round256!(x, round_keys, ROUND, [
                        "vmovdqu {a}, [{source} + {at}]",
                        "vpshufb {a}, {a}, [{constants}]",
                        "vpshufd {b}, {a}, 0x4e",
                        "vpxor {b}, {b}, {a}",
                        "vpclmulqdq {c}, {a}, [{powers} + {at}], 0x00",
                        "vpclmulqdq {a}, {a}, [{powers} + {at}], 0x11",
                        "vpclmulqdq {b}, {b}, [{folds} + {at}], 0x00",
                        "vpxor {lo}, {lo}, {c}",
                        "vpxor {hi}, {hi}, {a}",
                        "vpxor {mid}, {mid}, {b}",
                    ], [
                    at = const 32 * (product(ROUND) % LANES),
                    source = in(reg) source.as_ptr(),
                    powers = in(reg) powers.as_ptr(),
                    folds = in(reg) folds.as_ptr(),
                    constants = in(reg) REVERSE.0.as_ptr(),
                    a = out(ymm_reg) _,
                    b = out(ymm_reg) _,
                    c = out(ymm_reg) _,
                    lo = inout(ymm_reg) lo,
                    mid = inout(ymm_reg) mid,
                    hi = inout(ymm_reg) hi,
                    ]);
                }
            } else {
                // SAFETY: reads the round key; the caller has the features.
                unsafe { round256!(x, round_keys, ROUND, [], []) };
            }
        });
        // As in `groups128`.
        #[cfg(any(miri, not(target_pointer_width = "64")))]
        {
            let mut acc = Acc256 { lo, mid, hi };
            middle_rounds!(R, ROUND, {
                let key = _mm256_broadcastsi128_si256(load(&round_keys[ROUND]));
                for lane in &mut x {
                    *lane = _mm256_aesenc_epi128(*lane, key);
                }
                if ROUND <= LANES {
                    let index = (ROUND - 1) % LANES;
                    let mut block = reverse256(load256(&source[index]));
                    if index == 0 {
                        block = _mm256_xor_si256(block, _mm256_zextsi128_si256(y));
                    }
                    acc.mul_add(block, load256(&powers[index]), load256(&folds[index]));
                }
            });
            Acc256 { lo, mid, hi } = acc;
        }
        y = Acc256 { lo, mid, hi }.halves().reduce();
        let key = _mm256_broadcastsi128_si256(load(&round_keys[R]));
        for (lane, pair) in x.iter().zip(group.as_chunks_mut::<2>().0) {
            let stream = _mm256_aesenclast_epi128(*lane, key);
            store256(pair, _mm256_xor_si256(load256(pair), stream));
        }
    }
    if !OPEN && let Some(source) = groups.last() {
        let mut acc = Acc256::new();
        for (index, pair) in source.as_chunks::<2>().0.iter().enumerate() {
            let mut pair = reverse256(load256(pair));
            if index == 0 {
                pair = _mm256_xor_si256(pair, _mm256_zextsi128_si256(y));
            }
            acc.mul_add(pair, load256(&powers[index]), load256(&folds[index]));
        }
        y = acc.halves().reduce();
    }
    y
}

/// [`encrypt`] for registers of 256 bits.
#[inline]
#[target_feature(enable = "aes,pclmulqdq,ssse3,avx2,vaes")]
fn encrypt256<const R: usize>(round_keys: &RoundKeys, x: &mut [__m256i; LANES]) {
    let key = _mm256_broadcastsi128_si256(load(&round_keys[0]));
    for lane in x.iter_mut() {
        *lane = _mm256_xor_si256(*lane, key);
    }
    middle_rounds!(R, ROUND, {
        let key = _mm256_broadcastsi128_si256(load(&round_keys[ROUND]));
        for lane in x.iter_mut() {
            *lane = _mm256_aesenc_epi128(*lane, key);
        }
    });
    let key = _mm256_broadcastsi128_si256(load(&round_keys[R]));
    for lane in x.iter_mut() {
        *lane = _mm256_aesenclast_epi128(*lane, key);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load256(pair: &[[u8; 16]; 2]) -> __m256i {
    // SAFETY: `pair` is 32 readable bytes; the unaligned form has no other requirement.
    unsafe { _mm256_loadu_si256(pair.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store256(pair: &mut [[u8; 16]; 2], value: __m256i) {
    // SAFETY: `pair` is 32 writable bytes; the unaligned form has no other requirement.
    unsafe { _mm256_storeu_si256(pair.as_mut_ptr().cast(), value) }
}

/// [`reverse`] in both halves.
#[inline]
#[target_feature(enable = "avx2")]
fn reverse256(value: __m256i) -> __m256i {
    let order = _mm_set_epi64x(0x0001_0203_0405_0607, 0x0809_0a0b_0c0d_0e0f);
    _mm256_shuffle_epi8(value, _mm256_broadcastsi128_si256(order))
}

/// [`Acc`] for two products at a time.
#[derive(Clone, Copy)]
struct Acc256 {
    lo: __m256i,
    mid: __m256i,
    hi: __m256i,
}

impl Acc256 {
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    fn new() -> Self {
        let zero = _mm256_setzero_si256();
        Self {
            lo: zero,
            mid: zero,
            hi: zero,
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    fn mul_add(&mut self, x: __m256i, h: __m256i, h_fold: __m256i) {
        let x_fold = _mm256_xor_si256(x, _mm256_shuffle_epi32::<0x4e>(x));
        self.lo = _mm256_xor_si256(self.lo, _mm256_clmulepi64_epi128::<0x00>(x, h));
        self.hi = _mm256_xor_si256(self.hi, _mm256_clmulepi64_epi128::<0x11>(x, h));
        self.mid = _mm256_xor_si256(self.mid, _mm256_clmulepi64_epi128::<0x00>(x_fold, h_fold));
    }

    /// The sum of both halves.
    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    fn halves(self) -> Acc {
        Acc {
            lo: xor_halves(self.lo),
            mid: xor_halves(self.mid),
            hi: xor_halves(self.hi),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn xor_halves(value: __m256i) -> __m128i {
    _mm_xor_si128(
        _mm256_castsi256_si128(value),
        _mm256_extracti128_si256::<1>(value),
    )
}

/// Encrypts or decrypts groups of 32 blocks in eight ZMM registers and absorbs their
/// ciphertext, 16 blocks per reduction: rounds 1 to 4 and 6 to 9 take four blocks each.
// The compiler looks at `y` in every copy of the round, also where the constant excludes it.
#[allow(unused_assignments)]
#[target_feature(enable = "aes,pclmulqdq,ssse3,avx2,avx512f,avx512bw,vaes,vpclmulqdq")]
fn groups512<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    counter: &mut __m128i,
    mut y: __m128i,
    groups: &mut [[[u8; 16]; 32]],
) -> __m128i {
    let (powers, folds) = hash.operands::<16>();
    let (powers, folds) = (powers.as_chunks::<4>().0, folds.as_chunks::<4>().0);
    let mut base = _mm512_add_epi32(
        _mm512_broadcast_i32x4(*counter),
        _mm512_set_epi32(0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0),
    );
    *counter = _mm_add_epi32(
        *counter,
        _mm_set_epi32(0, 0, 0, (groups.len() * 32) as u32 as i32),
    );
    let mut next_counters = |x: &mut [__m512i; LANES]| {
        for (step, lane) in x.iter_mut().enumerate() {
            *lane = reverse512(_mm512_add_epi32(base, splat_counter(4 * step as i32)));
        }
        base = _mm512_add_epi32(base, splat_counter(32));
    };
    if !OPEN && let Some(group) = groups.first_mut() {
        let mut x = [_mm512_setzero_si512(); LANES];
        next_counters(&mut x);
        encrypt512::<R>(round_keys, &mut x);
        for (lane, part) in x.iter().zip(group.as_chunks_mut::<4>().0) {
            store512(part, _mm512_xor_si512(load512(part), *lane));
        }
    }
    for index in usize::from(!OPEN)..groups.len() {
        let (before, rest) = groups.split_at_mut(index);
        let group = &mut rest[0];
        let source = if OPEN { &*group } else { &before[index - 1] };
        let source = source.as_chunks::<4>().0;
        let mut x = [_mm512_setzero_si512(); LANES];
        next_counters(&mut x);

        let key = _mm512_broadcast_i32x4(load(&round_keys[0]));
        for lane in &mut x {
            *lane = _mm512_xor_si512(*lane, key);
        }
        let mut acc = Acc512::new();
        middle_rounds!(R, ROUND, {
            let key = _mm512_broadcast_i32x4(load(&round_keys[ROUND]));
            for lane in &mut x {
                *lane = _mm512_aesenc_epi128(*lane, key);
            }
            if ROUND <= 9 {
                if ROUND == 5 {
                    y = acc.halves().reduce();
                    acc = Acc512::new();
                } else {
                    let index = if ROUND < 5 { ROUND - 1 } else { ROUND - 2 } % LANES;
                    let mut four = reverse512(load512(&source[index]));
                    if index.is_multiple_of(4) {
                        four = _mm512_xor_si512(four, _mm512_zextsi128_si512(y));
                    }
                    acc.mul_add(
                        four,
                        load512(&powers[index % 4]),
                        load512(&folds[index % 4]),
                    );
                }
            }
        });
        y = acc.halves().reduce();
        let key = _mm512_broadcast_i32x4(load(&round_keys[R]));
        for (lane, four) in x.iter().zip(group.as_chunks_mut::<4>().0) {
            let stream = _mm512_aesenclast_epi128(*lane, key);
            store512(four, _mm512_xor_si512(load512(four), stream));
        }
    }
    if !OPEN && let Some(source) = groups.last() {
        for half in source.as_chunks::<16>().0 {
            let mut acc = Acc512::new();
            for (index, four) in half.as_chunks::<4>().0.iter().enumerate() {
                let mut four = reverse512(load512(four));
                if index == 0 {
                    four = _mm512_xor_si512(four, _mm512_zextsi128_si512(y));
                }
                acc.mul_add(four, load512(&powers[index]), load512(&folds[index]));
            }
            y = acc.halves().reduce();
        }
    }
    y
}

/// `step` in the counter of each of the four blocks.
#[inline]
#[target_feature(enable = "avx512f")]
fn splat_counter(step: i32) -> __m512i {
    _mm512_set_epi32(0, 0, 0, step, 0, 0, 0, step, 0, 0, 0, step, 0, 0, 0, step)
}

/// [`encrypt`] for registers of 512 bits.
#[inline]
#[target_feature(enable = "aes,pclmulqdq,ssse3,avx512f,vaes")]
fn encrypt512<const R: usize>(round_keys: &RoundKeys, x: &mut [__m512i; LANES]) {
    let key = _mm512_broadcast_i32x4(load(&round_keys[0]));
    for lane in x.iter_mut() {
        *lane = _mm512_xor_si512(*lane, key);
    }
    middle_rounds!(R, ROUND, {
        let key = _mm512_broadcast_i32x4(load(&round_keys[ROUND]));
        for lane in x.iter_mut() {
            *lane = _mm512_aesenc_epi128(*lane, key);
        }
    });
    let key = _mm512_broadcast_i32x4(load(&round_keys[R]));
    for lane in x.iter_mut() {
        *lane = _mm512_aesenclast_epi128(*lane, key);
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn load512(four: &[[u8; 16]; 4]) -> __m512i {
    // SAFETY: `four` is 64 readable bytes; the unaligned form has no other requirement.
    unsafe { _mm512_loadu_si512(four.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn store512(four: &mut [[u8; 16]; 4], value: __m512i) {
    // SAFETY: `four` is 64 writable bytes; the unaligned form has no other requirement.
    unsafe { _mm512_storeu_si512(four.as_mut_ptr().cast(), value) }
}

/// [`reverse`] in all four parts.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn reverse512(value: __m512i) -> __m512i {
    let order = _mm_set_epi64x(0x0001_0203_0405_0607, 0x0809_0a0b_0c0d_0e0f);
    _mm512_shuffle_epi8(value, _mm512_broadcast_i32x4(order))
}

/// [`Acc`] for four products at a time.
#[derive(Clone, Copy)]
struct Acc512 {
    lo: __m512i,
    mid: __m512i,
    hi: __m512i,
}

impl Acc512 {
    #[inline]
    #[target_feature(enable = "avx512f,vpclmulqdq")]
    fn new() -> Self {
        let zero = _mm512_setzero_si512();
        Self {
            lo: zero,
            mid: zero,
            hi: zero,
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,vpclmulqdq")]
    fn mul_add(&mut self, x: __m512i, h: __m512i, h_fold: __m512i) {
        let x_fold = _mm512_xor_si512(x, _mm512_shuffle_epi32::<0x4e>(x));
        self.lo = _mm512_xor_si512(self.lo, _mm512_clmulepi64_epi128::<0x00>(x, h));
        self.hi = _mm512_xor_si512(self.hi, _mm512_clmulepi64_epi128::<0x11>(x, h));
        self.mid = _mm512_xor_si512(self.mid, _mm512_clmulepi64_epi128::<0x00>(x_fold, h_fold));
    }

    /// The sum of all four parts.
    #[inline]
    #[target_feature(enable = "avx2,avx512f,vpclmulqdq")]
    fn halves(self) -> Acc {
        Acc {
            lo: xor_quarters(self.lo),
            mid: xor_quarters(self.mid),
            hi: xor_quarters(self.hi),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
fn xor_quarters(value: __m512i) -> __m128i {
    xor_halves(_mm256_xor_si256(
        _mm512_castsi512_si256(value),
        _mm512_extracti64x4_epi64::<1>(value),
    ))
}
