//! CTR keystream in groups of blocks, and one batch for the blocks that are left.
//!
//! Constant time: AES instructions, XORs, additions of the public counter and fixed shuffles.
//! Branches and addresses depend on lengths and on the counter, which is public too. See
//! `audit/aes.md`.

use core::arch::aarch64::{
    uint8x16_t, uint64x2_t, vaddq_u64, vaeseq_u8, vaesmcq_u8, vcombine_u64, vcreate_u64,
    vdupq_n_u8, veorq_u8, vreinterpretq_u8_u64, vrev64q_u8,
};

use super::{load, store};
use crate::aes::asm::middle_rounds;
use crate::aes::portable::RoundKeys;

/// Blocks in flight. `AESE` with `AESMC` takes three cycles on Apple's cores, which start four per
/// cycle.
const LANES: usize = 16;

/// XORs the keystream from `counter` on into `blocks` and writes the block of keystream after that
/// into `next`. The lower half of the counter must not pass 2^64 on the way.
#[target_feature(enable = "aes")]
pub(super) fn xor<const R: usize>(
    round_keys: &RoundKeys,
    counter: u128,
    blocks: &mut [[u8; 16]],
    next: Option<&mut [u8; 16]>,
) {
    let mut counter = native(counter);
    let (groups, mut rest) = blocks.as_chunks_mut::<LANES>();
    if !groups.is_empty() {
        counter = xor_groups::<R, LANES>(round_keys, counter, groups);
    }
    if LANES > 8 {
        let (groups, after) = rest.as_chunks_mut::<8>();
        if !groups.is_empty() {
            counter = xor_groups::<R, 8>(round_keys, counter, groups);
        }
        rest = after;
    }
    match rest.len() + usize::from(next.is_some()) {
        0 => {}
        1 => last::<R, 1>(round_keys, counter, rest, next),
        2..=4 => last::<R, 4>(round_keys, counter, rest, next),
        _ => last::<R, 8>(round_keys, counter, rest, next),
    }
}

/// The counter as two integers, the upper half in the lower lane.
#[inline]
#[target_feature(enable = "aes")]
fn native(counter: u128) -> uint64x2_t {
    vcombine_u64(
        vcreate_u64((counter >> 64) as u64),
        vcreate_u64(counter as u64),
    )
}

#[inline]
#[target_feature(enable = "aes")]
fn advance(counter: uint64x2_t, blocks: u64) -> uint64x2_t {
    vaddq_u64(counter, vcombine_u64(vcreate_u64(0), vcreate_u64(blocks)))
}

/// Encrypts the `N` counter blocks from `counter` on into `x`.
#[inline]
#[target_feature(enable = "aes")]
fn keystream<const R: usize, const N: usize>(
    round_keys: &RoundKeys,
    counter: uint64x2_t,
    x: &mut [uint8x16_t; N],
) {
    let key = load(&round_keys[0]);
    for (step, lane) in x.iter_mut().enumerate() {
        let block = vrev64q_u8(vreinterpretq_u8_u64(advance(counter, step as u64)));
        *lane = vaesmcq_u8(vaeseq_u8(block, key));
    }
    middle_rounds!(R, ROUND, {
        let key = load(&round_keys[ROUND]);
        for lane in x.iter_mut() {
            *lane = if ROUND == R - 1 {
                vaeseq_u8(*lane, key)
            } else {
                vaesmcq_u8(vaeseq_u8(*lane, key))
            };
        }
    });
}

/// The blocks that are left, fewer than eight, and the block of keystream after them: at most `N`
/// together.
#[inline(never)]
#[target_feature(enable = "aes")]
fn last<const R: usize, const N: usize>(
    round_keys: &RoundKeys,
    counter: uint64x2_t,
    blocks: &mut [[u8; 16]],
    next: Option<&mut [u8; 16]>,
) {
    let mut x = [vdupq_n_u8(0); N];
    keystream::<R, N>(round_keys, counter, &mut x);
    let key = load(&round_keys[R]);
    let used = blocks.len();
    for (block, lane) in blocks.iter_mut().zip(&x) {
        store(block, veorq_u8(veorq_u8(load(block), key), *lane));
    }
    if let Some(next) = next {
        store(next, veorq_u8(x[used % N], key));
    }
}

#[inline(never)]
#[target_feature(enable = "aes")]
fn xor_groups<const R: usize, const N: usize>(
    round_keys: &RoundKeys,
    mut counter: uint64x2_t,
    groups: &mut [[[u8; 16]; N]],
) -> uint64x2_t {
    for group in groups {
        let mut x = [vdupq_n_u8(0); N];
        keystream::<R, N>(round_keys, counter, &mut x);
        counter = advance(counter, N as u64);
        let key = load(&round_keys[R]);
        for (block, lane) in group.iter_mut().zip(&x) {
            store(block, veorq_u8(veorq_u8(load(block), key), *lane));
        }
    }
    counter
}
