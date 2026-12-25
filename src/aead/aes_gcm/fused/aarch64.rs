//! The one-pass kernel on the ARMv8 AES instructions and `PMULL`, eight blocks at a time.
//!
//! Written from SP 800-38D, FIPS 197 and the instruction descriptions. Constant time: only
//! AES and carry-less multiplication instructions, XORs, additions of the public counter and
//! fixed shuffles; branches and addresses depend on lengths alone.

use core::arch::aarch64::{
    uint8x16_t, uint32x4_t, uint64x2_t, vaddq_u32, vaeseq_u8, vaesmcq_u8, vcombine_u64,
    vcreate_u64, vdupq_n_u8, vdupq_n_u64, veorq_u8, veorq_u64, vld1q_u32, vreinterpretq_u8_u32,
    vreinterpretq_u8_u64, vreinterpretq_u32_u8, vreinterpretq_u64_u8, vrev32q_u8,
};

use super::super::ghash::aarch64::{Acc, Key, absorb, load, reverse_halves, store, swap};
use super::super::{NONCE_LEN, TAG_LEN};
use super::middle_rounds;
use crate::aes::RoundKeys;

/// Blocks that go through the AES rounds together.
const LANES: usize = 8;

/// `round_keys` must come from the hardware schedule of a key with `rounds` rounds.
pub(super) fn crypt<const OPEN: bool>(
    round_keys: &RoundKeys,
    rounds: usize,
    hash: &Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    // SAFETY: a GHASH `Key` exists only on a CPU with the `aes` feature.
    unsafe {
        match (rounds, in_out.len() <= short_most(OPEN)) {
            (10, true) => short::<10, OPEN>(round_keys, hash, nonce, aad, in_out),
            (10, false) => message::<10, OPEN>(round_keys, hash, nonce, aad, in_out),
            (_, true) => short::<14, OPEN>(round_keys, hash, nonce, aad, in_out),
            (_, false) => message::<14, OPEN>(round_keys, hash, nonce, aad, in_out),
        }
    }
}

/// The longest message for [`short`]. Sealing interleaves from a group of eight blocks on. When
/// opening the hash does not wait for the encryption, and interleaving pays off later.
const fn short_most(open: bool) -> usize {
    if open { 2 * LANES * 16 } else { LANES * 16 - 1 }
}

/// Messages of at most [`short_most`] bytes, encrypted together with the mask of the tag. The frame
/// is small, so the caller has less stack to clear, which for such a message costs as much as the
/// encryption.
#[inline(never)]
#[target_feature(enable = "aes")]
fn short<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    let lengths = length_block(aad, in_out);
    let mut y = absorb_aad(hash, aad);
    let first = first_counter(nonce);

    let (blocks, partial) = in_out.as_chunks_mut::<16>();
    let mut last = padded(partial);
    if OPEN {
        // The hash is one long chain, so it starts before the encryption.
        y = finish(hash, y, blocks, &last, !partial.is_empty(), lengths);
    }
    let total = blocks.len() + usize::from(!partial.is_empty());
    // Counter 1 is for the mask of the tag, 2 and up for the message.
    let mut x = [vreinterpretq_u8_u32(first); 1 + LANES];
    for (step, lane) in x.iter_mut().enumerate() {
        *lane = vreinterpretq_u8_u32(advance(first, 1 + step as u32));
    }
    encrypt_first::<R>(round_keys, &mut x, 1 + total);
    // By reference: a second array would double the largest part of the frame.
    let [mask, stream @ ..] = &mut x;

    let ahead = if OPEN && total > LANES { LANES } else { 0 };
    let (start, blocks) = blocks.split_at_mut(ahead);
    if ahead > 0 {
        for (block, &stream) in start.iter_mut().zip(stream.iter()) {
            xor_into(block, stream);
        }
        for (step, lane) in stream.iter_mut().enumerate() {
            let counter = advance(first, 2 + (LANES + step) as u32);
            *lane = vrev32q_u8(vreinterpretq_u8_u32(counter));
        }
        encrypt::<R, LANES>(round_keys, stream);
    }

    for (block, &stream) in blocks.iter_mut().zip(stream.iter()) {
        xor_into(block, stream);
    }
    if !partial.is_empty() {
        xor_into(&mut last, stream[blocks.len() % LANES]);
        let (used, padding) = last.split_at_mut(partial.len());
        partial.copy_from_slice(used);
        padding.fill(0);
    }
    if !OPEN {
        y = finish(hash, y, blocks, &last, !partial.is_empty(), lengths);
    }
    tag(y, *mask)
}

/// The length block in the form of `reverse_halves`.
#[inline]
#[target_feature(enable = "aes")]
fn length_block(aad: &[u8], in_out: &[u8]) -> uint64x2_t {
    vcombine_u64(
        vcreate_u64(aad.len() as u64 * 8),
        vcreate_u64(in_out.len() as u64 * 8),
    )
}

#[inline]
#[target_feature(enable = "aes")]
fn absorb_aad(hash: &Key, aad: &[u8]) -> uint64x2_t {
    let mut y = vdupq_n_u64(0);
    if !aad.is_empty() {
        let (blocks, rest) = aad.as_chunks::<16>();
        y = absorb(hash, y, blocks);
        if !rest.is_empty() {
            y = absorb(hash, y, &[padded(rest)]);
        }
    }
    y
}

/// The counter block 0 as native 32-bit words, the counter in the last lane.
#[inline]
#[target_feature(enable = "aes")]
fn first_counter(nonce: &[u8; NONCE_LEN]) -> uint32x4_t {
    let mut first = [0u8; 16];
    first[..NONCE_LEN].copy_from_slice(nonce);
    vreinterpretq_u32_u8(vrev32q_u8(bytes(&first)))
}

#[inline]
#[target_feature(enable = "aes")]
fn tag(y: uint64x2_t, mask: uint8x16_t) -> [u8; TAG_LEN] {
    let mut tag = [0u8; TAG_LEN];
    store(
        &mut tag,
        veorq_u64(reverse_halves(y), vreinterpretq_u64_u8(mask)),
    );
    tag
}

#[inline(never)]
#[target_feature(enable = "aes")]
fn message<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    let lengths = length_block(aad, in_out);
    let mut y = absorb_aad(hash, aad);
    let first = first_counter(nonce);
    let counter = advance(first, 2);

    // What is left after the groups goes to a function of its own, so that its buffers and those of the
    // groups are not on the stack together.
    let (whole, rest) = in_out.split_at_mut(in_out.len() / (16 * LANES) * (16 * LANES));
    let groups = whole.as_chunks_mut::<16>().0.as_chunks_mut::<LANES>().0;
    y = groups_of_eight::<R, OPEN>(round_keys, hash, counter, y, groups);
    let counter = advance(counter, (groups.len() * LANES) as u32);
    last_blocks::<R, OPEN>(round_keys, hash, first, counter, y, rest, lengths)
}

/// The end of a message for [`message`], less than eight whole blocks, and the tag. `first` is the
/// counter block 0, `counter` that of the first block here.
#[inline(never)]
#[target_feature(enable = "aes")]
fn last_blocks<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    first: uint32x4_t,
    counter: uint32x4_t,
    mut y: uint64x2_t,
    rest: &mut [u8],
    lengths: uint64x2_t,
) -> [u8; TAG_LEN] {
    let (blocks, partial) = rest.as_chunks_mut::<16>();
    let mut last = padded(partial);
    if OPEN {
        y = finish(hash, y, blocks, &last, !partial.is_empty(), lengths);
    }
    // The mask of the tag and the keystream for the rest of the message, encrypted together.
    let mut x = [vreinterpretq_u8_u32(advance(first, 1)); 1 + LANES];
    for (step, lane) in x[1..].iter_mut().enumerate() {
        *lane = vreinterpretq_u8_u32(advance(counter, step as u32));
    }
    let used = 1 + blocks.len() + usize::from(!partial.is_empty());
    encrypt_first::<R>(round_keys, &mut x, used);
    let (mask, x) = (x[0], &x[1..]);
    for (block, &stream) in blocks.iter_mut().zip(x) {
        xor_into(block, stream);
    }
    if !partial.is_empty() {
        xor_into(&mut last, x[blocks.len() % LANES]);
        let (used, padding) = last.split_at_mut(partial.len());
        partial.copy_from_slice(used);
        padding.fill(0);
    }
    if !OPEN {
        y = finish(hash, y, blocks, &last, !partial.is_empty(), lengths);
    }
    tag(y, mask)
}

/// Absorbs the last ciphertext blocks, of which `partial` is used if `has_partial`, and the
/// lengths.
#[inline]
#[target_feature(enable = "aes")]
fn finish(
    hash: &Key,
    mut y: uint64x2_t,
    mut blocks: &[[u8; 16]],
    partial: &[u8; 16],
    has_partial: bool,
    lengths: uint64x2_t,
) -> uint64x2_t {
    let extra = 1 + usize::from(has_partial);
    if blocks.len() + extra > LANES {
        y = absorb(hash, y, blocks);
        blocks = &[];
    }
    let mut sum = hash.sum(blocks.len() + extra);
    for block in blocks {
        sum.add(veorq_u64(reverse_halves(load(block)), y));
        y = vdupq_n_u64(0);
    }
    if has_partial {
        sum.add(veorq_u64(reverse_halves(load(partial)), y));
        y = vdupq_n_u64(0);
    }
    sum.add(veorq_u64(lengths, y));
    sum.reduce()
}

fn padded(bytes: &[u8]) -> [u8; 16] {
    let mut block = [0u8; 16];
    block[..bytes.len()].copy_from_slice(bytes);
    block
}

#[inline]
#[target_feature(enable = "aes")]
fn bytes(block: &[u8; 16]) -> uint8x16_t {
    vreinterpretq_u8_u64(load(block))
}

#[inline]
#[target_feature(enable = "aes")]
fn xor_into(block: &mut [u8; 16], stream: uint8x16_t) {
    let output = veorq_u8(bytes(block), stream);
    store(block, vreinterpretq_u64_u8(output));
}

#[inline]
#[target_feature(enable = "aes")]
fn advance(counter: uint32x4_t, step: u32) -> uint32x4_t {
    let step = [0, 0, 0, step];
    // SAFETY: `step` is four readable words.
    vaddq_u32(counter, unsafe { vld1q_u32(step.as_ptr()) })
}

/// Encrypts at least the first `used` counter blocks of `x`, given as native words.
#[inline]
#[target_feature(enable = "aes")]
fn encrypt_first<const R: usize>(
    round_keys: &RoundKeys,
    x: &mut [uint8x16_t; 1 + LANES],
    used: usize,
) {
    if used <= 2 {
        encrypt_some::<R, 2>(round_keys, x);
    } else if used <= 4 {
        encrypt_some::<R, 4>(round_keys, x);
    } else if used <= 6 {
        encrypt_some::<R, 6>(round_keys, x);
    } else {
        encrypt_some::<R, { 1 + LANES }>(round_keys, x);
    }
}

/// Encrypts the first `N` counter blocks of `x`, given as native words.
#[inline]
#[target_feature(enable = "aes")]
fn encrypt_some<const R: usize, const N: usize>(
    round_keys: &RoundKeys,
    x: &mut [uint8x16_t; 1 + LANES],
) {
    if let Some(lanes) = x.first_chunk_mut::<N>() {
        for lane in lanes.iter_mut() {
            *lane = vrev32q_u8(*lane);
        }
        encrypt::<R, N>(round_keys, lanes);
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn encrypt<const R: usize, const N: usize>(round_keys: &RoundKeys, x: &mut [uint8x16_t; N]) {
    // `AESE` adds its key before the round, unlike the description in FIPS 197.
    let key = bytes(&round_keys[0]);
    for lane in x.iter_mut() {
        *lane = vaesmcq_u8(vaeseq_u8(*lane, key));
    }
    middle_rounds!(R, ROUND, {
        let key = bytes(&round_keys[ROUND]);
        for lane in x.iter_mut() {
            *lane = if ROUND == R - 1 {
                vaeseq_u8(*lane, key)
            } else {
                vaesmcq_u8(vaeseq_u8(*lane, key))
            };
        }
    });
    let key = bytes(&round_keys[R]);
    for lane in x.iter_mut() {
        *lane = veorq_u8(*lane, key);
    }
}

/// Encrypts eight counter blocks and absorbs eight blocks of ciphertext: a block in each of the
/// rounds 1 to 8, the reduction in round 9.
#[inline]
#[target_feature(enable = "aes")]
fn encrypt_and_absorb<const R: usize>(
    round_keys: &RoundKeys,
    hash: &Key,
    x: &mut [uint8x16_t; LANES],
    mut y: uint64x2_t,
    source: &[[u8; 16]; LANES],
) -> uint64x2_t {
    let (powers, folds) = hash.operands();
    let key = bytes(&round_keys[0]);
    for lane in x.iter_mut() {
        *lane = vaesmcq_u8(vaeseq_u8(*lane, key));
    }
    let mut acc = Acc::new();
    middle_rounds!(R, ROUND, {
        let key = bytes(&round_keys[ROUND]);
        for lane in x.iter_mut() {
            *lane = if ROUND == R - 1 {
                vaeseq_u8(*lane, key)
            } else {
                vaesmcq_u8(vaeseq_u8(*lane, key))
            };
        }
        if ROUND <= LANES {
            let index = (ROUND - 1) % LANES;
            let mut block = reverse_halves(load(&source[index]));
            if index == 0 {
                block = veorq_u64(block, y);
            }
            acc.mul_add(block, load(&powers[index]), load(&folds[index]));
        }
        if ROUND == LANES + 1 {
            y = swap(acc.reduce());
        }
    });
    let key = bytes(&round_keys[R]);
    for lane in x.iter_mut() {
        *lane = veorq_u8(*lane, key);
    }
    y
}

/// Encrypts or decrypts groups of eight blocks and absorbs their ciphertext.
#[inline(never)]
#[target_feature(enable = "aes")]
fn groups_of_eight<const R: usize, const OPEN: bool>(
    round_keys: &RoundKeys,
    hash: &Key,
    mut counter: uint32x4_t,
    mut y: uint64x2_t,
    groups: &mut [[[u8; 16]; LANES]],
) -> uint64x2_t {
    // The array of registers is filled and read in place: a closure that returns it adds copies to the
    // frame in builds that optimize less.
    let mut next_counters = |x: &mut [uint8x16_t; LANES]| {
        for (step, lane) in x.iter_mut().enumerate() {
            *lane = vrev32q_u8(vreinterpretq_u8_u32(advance(counter, step as u32)));
        }
        counter = advance(counter, LANES as u32);
    };
    if !OPEN && let Some(group) = groups.first_mut() {
        let mut x = [vdupq_n_u8(0); LANES];
        next_counters(&mut x);
        encrypt::<R, LANES>(round_keys, &mut x);
        for (block, stream) in group.iter_mut().zip(&x) {
            xor_into(block, *stream);
        }
    }
    for index in usize::from(!OPEN)..groups.len() {
        let (before, rest) = groups.split_at_mut(index);
        let group = &mut rest[0];
        let source = if OPEN { &*group } else { &before[index - 1] };
        let mut x = [vdupq_n_u8(0); LANES];
        next_counters(&mut x);
        y = encrypt_and_absorb::<R>(round_keys, hash, &mut x, y, source);
        for (lane, block) in x.iter().zip(group) {
            xor_into(block, *lane);
        }
    }
    if !OPEN && let Some(source) = groups.last() {
        y = absorb(hash, y, source);
    }
    y
}
