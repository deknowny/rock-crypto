//! ChaCha20 on four blocks with NEON, interleaved with Poly1305.
//!
//! Every ChaCha20 state word has its own register, one lane per block. Written
//! from RFC 8439 and the instruction descriptions. No branches or addresses
//! depend on secrets. `chacha20::portable` with `poly1305` is the reference
//! the tests compare against.

use core::arch::aarch64::{
    uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u8, veorq_u32, vld1q_u8, vld1q_u32, vqtbl1q_u8,
    vreinterpretq_u8_u32, vreinterpretq_u16_u32, vreinterpretq_u32_u8, vreinterpretq_u32_u16,
    vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrev32q_u16, vst1q_u8, vtrn1q_u32, vtrn1q_u64,
    vtrn2q_u32, vtrn2q_u64,
};

use crate::chacha20::{KEY_LEN, NONCE_LEN};
use crate::poly1305;

/// Four blocks.
const GROUP_LEN: usize = 256;
const PAIRS_PER_ROUND: usize = 1;
// The ten double rounds must absorb the whole group, or a part of the ciphertext
// would be missing from the tag.
const _: () = assert!(10 * PAIRS_PER_ROUND * 32 >= GROUP_LEN);

/// XORs whole groups and absorbs their ciphertext into `poly`, a few Poly1305
/// blocks after each double round. The vector and the integer units work at
/// the same time, so Poly1305 costs little on top of ChaCha20.
///
/// Opening hashes the group it is about to decrypt, sealing the one before.
/// Returns the number of bytes processed; the caller handles the rest.
pub(crate) fn xor_and_authenticate<const OPEN: bool>(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
    poly: &mut poly1305::Context,
) -> usize {
    let groups = buffer.as_chunks_mut::<GROUP_LEN>().0;
    if groups.len() < 2 || !crate::cpu::neon() {
        return 0;
    }
    // SAFETY: the CPU feature was checked above.
    unsafe { fused::<OPEN>(key, nonce, counter, groups, poly) };
    groups.len() * GROUP_LEN
}

#[target_feature(enable = "neon")]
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
#[target_feature(enable = "neon")]
fn initial_state(key: &[u8; KEY_LEN], nonce: &[u8; NONCE_LEN], counter: u32) -> [uint32x4_t; 16] {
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

/// Four quarter rounds side by side, written out with constant indices so that
/// the state is not kept in memory.
macro_rules! quarter_rounds {
    ($x:ident, $([$a:literal, $b:literal, $c:literal, $d:literal]),*) => {
        $($x[$a] = add($x[$a], $x[$b]);)*
        $($x[$d] = rotl16(xor($x[$d], $x[$a]));)*
        $($x[$c] = add($x[$c], $x[$d]);)*
        $($x[$b] = rotl::<12, 20>(xor($x[$b], $x[$c]));)*
        $($x[$a] = add($x[$a], $x[$b]);)*
        $($x[$d] = rotl8(xor($x[$d], $x[$a]));)*
        $($x[$c] = add($x[$c], $x[$d]);)*
        $($x[$b] = rotl::<7, 25>(xor($x[$b], $x[$c]));)*
    };
}

#[inline]
#[target_feature(enable = "neon")]
fn double_round(x: &mut [uint32x4_t; 16]) {
    quarter_rounds!(
        x,
        [0, 4, 8, 12],
        [1, 5, 9, 13],
        [2, 6, 10, 14],
        [3, 7, 11, 15]
    );
    quarter_rounds!(
        x,
        [0, 5, 10, 15],
        [1, 6, 11, 12],
        [2, 7, 8, 13],
        [3, 4, 9, 14]
    );
}

#[inline]
#[target_feature(enable = "neon")]
fn splat(word: u32) -> uint32x4_t {
    vdupq_n_u32(word)
}

#[inline]
#[target_feature(enable = "neon")]
fn add(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    vaddq_u32(a, b)
}

#[inline]
#[target_feature(enable = "neon")]
fn xor(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    veorq_u32(a, b)
}

#[inline]
#[target_feature(enable = "neon")]
fn rotl16(a: uint32x4_t) -> uint32x4_t {
    vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(a)))
}

#[inline]
#[target_feature(enable = "neon")]
fn rotl8(a: uint32x4_t) -> uint32x4_t {
    const INDICES: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
    // SAFETY: `INDICES` is 16 readable bytes.
    let indices = unsafe { vld1q_u8(INDICES.as_ptr()) };
    vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(a), indices))
}

#[inline]
#[target_feature(enable = "neon")]
fn rotl<const LEFT: i32, const RIGHT: i32>(a: uint32x4_t) -> uint32x4_t {
    let out: uint32x4_t;
    // LLVM turns the shift-and-insert intrinsic into a shift-and-accumulate,
    // which has a longer latency on some cores.
    // SAFETY: register-only NEON instructions; the output is declared.
    unsafe {
        core::arch::asm!(
            "shl {out:v}.4s, {a:v}.4s, #{left}",
            "sri {out:v}.4s, {a:v}.4s, #{right}",
            out = out(vreg) out,
            a = in(vreg) a,
            left = const LEFT,
            right = const RIGHT,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline]
#[target_feature(enable = "neon")]
fn first_counters(counter: u32) -> uint32x4_t {
    let steps = [0u32, 1, 2, 3];
    // SAFETY: `steps` is four readable words.
    add(splat(counter), unsafe { vld1q_u32(steps.as_ptr()) })
}

#[inline]
#[target_feature(enable = "neon")]
fn next_counters(counters: uint32x4_t) -> uint32x4_t {
    add(counters, splat(4))
}

#[inline]
#[target_feature(enable = "neon")]
fn xor_group(group: &mut [u8; GROUP_LEN], x: &[uint32x4_t; 16], initial: &[uint32x4_t; 16]) {
    let rows = x.as_chunks::<4>().0.iter().zip(initial.as_chunks::<4>().0);
    for (row, (words, start)) in rows.enumerate() {
        let a = add(words[0], start[0]);
        let b = add(words[1], start[1]);
        let c = add(words[2], start[2]);
        let d = add(words[3], start[3]);
        let ab_even = vreinterpretq_u64_u32(vtrn1q_u32(a, b));
        let ab_odd = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
        let cd_even = vreinterpretq_u64_u32(vtrn1q_u32(c, d));
        let cd_odd = vreinterpretq_u64_u32(vtrn2q_u32(c, d));
        let blocks = [
            vtrn1q_u64(ab_even, cd_even),
            vtrn1q_u64(ab_odd, cd_odd),
            vtrn2q_u64(ab_even, cd_even),
            vtrn2q_u64(ab_odd, cd_odd),
        ];
        for (index, keystream) in blocks.into_iter().enumerate() {
            let bytes = &mut group.as_chunks_mut::<16>().0[4 * index + row];
            let keystream = vreinterpretq_u8_u32(vreinterpretq_u32_u64(keystream));
            // SAFETY: `bytes` is 16 readable and writable bytes.
            unsafe {
                vst1q_u8(
                    bytes.as_mut_ptr(),
                    veorq_u8(vld1q_u8(bytes.as_ptr()), keystream),
                )
            };
        }
    }
}
