//! CTR keystream in groups of blocks, and one batch for the blocks that are left.
//!
//! Constant time: AES instructions, XORs, additions of the public counter and fixed shuffles.
//! Branches and addresses depend on lengths and on the counter, which is public too. See
//! `audit/aes.md`.

use core::arch::aarch64::{
    uint8x16_t, uint64x2_t, vaddq_u64, vaeseq_u8, vaesmcq_u8, vcombine_u64, vcreate_u64,
    vdupq_n_u8, veor3q_u8, veorq_u8, vreinterpretq_u8_u64, vrev64q_u8,
};

use super::{load, store};
use crate::aes::asm::middle_rounds;
use crate::aes::portable::RoundKeys;

/// Blocks in flight. Twelve and 16 were not faster on Neoverse N2 or Apple M1.
const LANES: usize = 8;

/// XORs the keystream from `counter` on into `blocks` and writes the block of keystream after that
/// into `next`. The lower half of the counter must not pass 2^64 on the way.
///
/// # Safety
///
/// The CPU has the AES instructions, and with `eor3` also the SHA-3 extension.
#[target_feature(enable = "aes")]
pub(super) unsafe fn xor<const R: usize>(
    round_keys: &RoundKeys,
    eor3: bool,
    counter: u128,
    blocks: &mut [[u8; 16]],
    next: Option<&mut [u8; 16]>,
) {
    let mut counter = native(counter);
    let (groups, rest) = blocks.as_chunks_mut::<LANES>();
    if !groups.is_empty() {
        counter = if eor3 {
            // SAFETY: the caller guarantees the extension.
            unsafe { xor_groups_eor3::<R>(round_keys, counter, groups) }
        } else {
            xor_groups::<R>(round_keys, counter, groups)
        };
    }
    match rest.len() + usize::from(next.is_some()) {
        0 => {}
        1 => last::<R, 1>(round_keys, counter, rest, next),
        2..=4 => last::<R, 4>(round_keys, counter, rest, next),
        _ => last::<R, LANES>(round_keys, counter, rest, next),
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

/// Fills the array `$x` with the counter blocks from `$counter` on, after the first round. This and
/// [`middle`] are macros, because the compiler makes a function out of a function here, with the
/// registers in memory, once it has two callers.
macro_rules! first_round {
    ($round_keys:expr, $counter:expr, $x:ident) => {
        let key = load(&$round_keys[0]);
        for (step, lane) in $x.iter_mut().enumerate() {
            let block = vrev64q_u8(vreinterpretq_u8_u64(advance($counter, step as u64)));
            *lane = vaesmcq_u8(vaeseq_u8(block, key));
        }
    };
}

/// The rounds after the first one, without the last round key.
macro_rules! middle {
    ($rounds:expr, $round_keys:expr, $x:ident) => {
        middle_rounds!($rounds, ROUND, {
            let key = load(&$round_keys[ROUND]);
            for lane in &mut $x {
                *lane = if ROUND == $rounds - 1 {
                    vaeseq_u8(*lane, key)
                } else {
                    vaesmcq_u8(vaeseq_u8(*lane, key))
                };
            }
        });
    };
}

/// One round for eight registers, with the instructions given as lines and the key loaded here.
#[cfg(all(not(miri), target_pointer_width = "64"))]
macro_rules! round8 {
    ($x:ident, $keys:ident, $round:expr, [$($line:literal),* $(,)?]) => {
        core::arch::asm!(
            "ldr {k:q}, [{keys}, {at}]",
            $($line,)*
            keys = in(reg) $keys.as_ptr(),
            at = const 16 * $round,
            k = out(vreg) _,
            x0 = inout(vreg) $x[0],
            x1 = inout(vreg) $x[1],
            x2 = inout(vreg) $x[2],
            x3 = inout(vreg) $x[3],
            x4 = inout(vreg) $x[4],
            x5 = inout(vreg) $x[5],
            x6 = inout(vreg) $x[6],
            x7 = inout(vreg) $x[7],
            options(pure, readonly, nostack, preserves_flags),
        )
    };
}

/// [`middle`] for eight registers in the order that is written here. The compiler's order for the
/// 14 rounds of AES-256 takes a fifth more time on Apple M1; for AES-128 it is as good or better.
#[cfg(all(not(miri), target_pointer_width = "64"))]
#[inline]
#[target_feature(enable = "aes")]
fn middle256(round_keys: &RoundKeys, x: &mut [uint8x16_t; LANES]) {
    middle_rounds!(14, ROUND, {
        // SAFETY: reads the round key `ROUND`, which the array has; the caller has the instructions.
        unsafe {
            if ROUND == 13 {
                round8!(
                    x,
                    round_keys,
                    ROUND,
                    [
                        "aese {x0:v}.16b, {k:v}.16b",
                        "aese {x1:v}.16b, {k:v}.16b",
                        "aese {x2:v}.16b, {k:v}.16b",
                        "aese {x3:v}.16b, {k:v}.16b",
                        "aese {x4:v}.16b, {k:v}.16b",
                        "aese {x5:v}.16b, {k:v}.16b",
                        "aese {x6:v}.16b, {k:v}.16b",
                        "aese {x7:v}.16b, {k:v}.16b",
                    ]
                );
            } else {
                round8!(
                    x,
                    round_keys,
                    ROUND,
                    [
                        "aese {x0:v}.16b, {k:v}.16b",
                        "aesmc {x0:v}.16b, {x0:v}.16b",
                        "aese {x1:v}.16b, {k:v}.16b",
                        "aesmc {x1:v}.16b, {x1:v}.16b",
                        "aese {x2:v}.16b, {k:v}.16b",
                        "aesmc {x2:v}.16b, {x2:v}.16b",
                        "aese {x3:v}.16b, {k:v}.16b",
                        "aesmc {x3:v}.16b, {x3:v}.16b",
                        "aese {x4:v}.16b, {k:v}.16b",
                        "aesmc {x4:v}.16b, {x4:v}.16b",
                        "aese {x5:v}.16b, {k:v}.16b",
                        "aesmc {x5:v}.16b, {x5:v}.16b",
                        "aese {x6:v}.16b, {k:v}.16b",
                        "aesmc {x6:v}.16b, {x6:v}.16b",
                        "aese {x7:v}.16b, {k:v}.16b",
                        "aesmc {x7:v}.16b, {x7:v}.16b",
                    ]
                );
            }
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
    first_round!(round_keys, counter, x);
    middle!(R, round_keys, x);
    let key = load(&round_keys[R]);
    let used = blocks.len();
    for (block, lane) in blocks.iter_mut().zip(&x) {
        store(block, xor3(load(block), key, *lane));
    }
    if let Some(next) = next {
        store(next, veorq_u8(x[used % N], key));
    }
}

/// The loop over whole groups. `$xor3` XORs three registers: the round key, the block and the last
/// round of the counter block.
macro_rules! groups {
    ($name:ident, $features:literal, $xor3:path) => {
        #[inline(never)]
        #[target_feature(enable = $features)]
        fn $name<const R: usize>(
            round_keys: &RoundKeys,
            mut counter: uint64x2_t,
            groups: &mut [[[u8; 16]; LANES]],
        ) -> uint64x2_t {
            for group in groups {
                let mut x = [vdupq_n_u8(0); LANES];
                first_round!(round_keys, counter, x);
                #[cfg(all(not(miri), target_pointer_width = "64"))]
                if R == 14 {
                    middle256(round_keys, &mut x);
                } else {
                    middle!(R, round_keys, x);
                }
                #[cfg(any(miri, not(target_pointer_width = "64")))]
                middle!(R, round_keys, x);
                counter = advance(counter, LANES as u64);
                let key = load(&round_keys[R]);
                for (block, lane) in group.iter_mut().zip(&x) {
                    store(block, $xor3(load(block), key, *lane));
                }
            }
            counter
        }
    };
}

groups!(xor_groups, "aes", xor3);
groups!(xor_groups_eor3, "aes,sha3", veor3q_u8);

#[inline]
#[target_feature(enable = "aes")]
fn xor3(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
    veorq_u8(veorq_u8(a, b), c)
}
