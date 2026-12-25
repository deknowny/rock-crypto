//! The AEAD in one pass: a vector kernel makes the keystream while the integer units authenticate.
//!
//! The first blocks are made together with block 0, which has the one-time key. From then on, opening
//! authenticates the group that it is about to decrypt. Sealing authenticates the group before,
//! because the ciphertext of the current one does not exist yet.
//!
//! What has no group of keystream beside it takes time of its own: the ciphertext of the last blocks when
//! sealing, that of the first ones when opening, because only they bring the key. Therefore opening makes
//! the keystream for the end of the message first. A rest of a group is less to authenticate than a whole
//! one, and the groups before it are all authenticated beside their own keystream.
//!
//! The reference for the tests is `two_passes`.

use super::{Key, Nonce, TAG_LEN, give_or_compare, length_block};
use crate::chacha20::kernel::{Few, Kernel, xor_bytes};
use crate::chacha20::{self, BLOCK_LEN};
use crate::poly1305;

#[cfg(target_arch = "aarch64")]
pub(super) use crate::chacha20::aarch64::Best;
#[cfg(target_arch = "aarch64")]
use crate::chacha20::aarch64::{FEW_BLOCKS, NEON_BLOCKS, XAR_BLOCKS};
#[cfg(target_arch = "x86_64")]
pub(super) use crate::chacha20::x86_64::Best;
#[cfg(target_arch = "x86_64")]
use crate::chacha20::x86_64::FEW_BLOCKS;

/// Longest message for [`short`]. One of the blocks has the one-time key. `little_stack` has the same
/// number.
pub(super) const SHORT_LEN: usize = (FEW_BLOCKS - 1) * BLOCK_LEN;
/// The same with `XAR` of the SHA-3 extension.
#[cfg(target_arch = "aarch64")]
pub(super) const XAR_LEN: usize = (XAR_BLOCKS - 1) * BLOCK_LEN;

/// [`super::crypt`] on the vector units.
#[inline]
pub(super) fn crypt<const OPEN: bool>(
    best: Best,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool {
    let is_short = in_out.len() <= SHORT_LEN;
    // What the whole groups of a longer message leave.
    #[cfg(target_arch = "aarch64")]
    let end_blocks = in_out.len().div_ceil(BLOCK_LEN) % NEON_BLOCKS;
    #[cfg(target_arch = "aarch64")]
    match best {
        Best::Sve2(k) => message::<OPEN, 4, 0, _, _>((k, k), key, nonce, aad, in_out, tag),
        Best::Xar(k) if is_short => {
            short::<OPEN, FEW_BLOCKS, _>(k.neon(), key, nonce, aad, in_out, tag)
        }
        Best::Xar(k) if in_out.len() <= XAR_LEN => {
            short::<OPEN, XAR_BLOCKS, _>(k, key, nonce, aad, in_out, tag)
        }
        // Two blocks on the integer units are faster for one block of the message. Sealing makes a whole
        // group first, which the integer units authenticate beside the end: with the end first all of the
        // last group would be left for them.
        Best::Xar(k) if OPEN && (2..XAR_BLOCKS).contains(&end_blocks) => {
            message::<OPEN, NEON_BLOCKS, XAR_BLOCKS, _, _>(
                (k.neon(), k),
                key,
                nonce,
                aad,
                in_out,
                tag,
            )
        }
        Best::Xar(k) => {
            let k = k.neon();
            message::<OPEN, NEON_BLOCKS, FEW_BLOCKS, _, _>((k, k), key, nonce, aad, in_out, tag)
        }
        Best::Neon(k) if is_short => short::<OPEN, FEW_BLOCKS, _>(k, key, nonce, aad, in_out, tag),
        Best::Neon(k) => {
            message::<OPEN, NEON_BLOCKS, FEW_BLOCKS, _, _>((k, k), key, nonce, aad, in_out, tag)
        }
    }
    #[cfg(target_arch = "x86_64")]
    match best {
        Best::Avx512Vl(k) if is_short => {
            short::<OPEN, FEW_BLOCKS, _>(k, key, nonce, aad, in_out, tag)
        }
        Best::Avx512Vl(k) => {
            message::<OPEN, 8, FEW_BLOCKS, _, _>((k, k), key, nonce, aad, in_out, tag)
        }
        Best::Avx2(k) if is_short => short::<OPEN, FEW_BLOCKS, _>(k, key, nonce, aad, in_out, tag),
        Best::Avx2(k) => message::<OPEN, 8, FEW_BLOCKS, _, _>((k, k), key, nonce, aad, in_out, tag),
    }
}

/// Decrypts what was found to have the right tag. This is a call because a compiler turned "if the
/// tag is right" into a length of zero otherwise, on which every step of the loop then depended.
/// The outcome is public, but in `ct-check` that looks like jumps on secrets.
#[inline(never)]
fn decrypt(in_out: &mut [u8], stream: &[[u8; BLOCK_LEN]]) {
    xor_bytes(in_out, stream.as_flattened());
}

/// The authenticator with the one-time key from the start of block 0.
#[inline(always)]
fn authenticator(block_0: &[u8; BLOCK_LEN]) -> poly1305::State {
    let mut key = [0; poly1305::KEY_LEN];
    key.copy_from_slice(&block_0[..poly1305::KEY_LEN]);
    poly1305::State::new(&key)
}

/// The same as [`message`] for at most `M - 1` blocks: all of the keystream first. Opening
/// decrypts only what has the right tag.
#[inline(never)]
pub(super) fn short<const OPEN: bool, const M: usize, F: Few<M>>(
    few: F,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool {
    debug_assert!(in_out.len() <= (M - 1) * BLOCK_LEN);
    let mut blocks = [[0; BLOCK_LEN]; M];
    let count = 1 + in_out.len().div_ceil(BLOCK_LEN);
    few.few(&key.0, nonce.as_bytes(), 1, count, &mut blocks);
    let (block_0, stream) = (&blocks[0], &blocks[1..]);
    let mut mac = authenticator(block_0);
    mac.padded(aad);
    if !OPEN {
        xor_bytes(in_out, stream.as_flattened());
    }
    mac.padded(in_out);
    mac.blocks(&[length_block(aad, in_out)]);
    let done = give_or_compare::<OPEN>(&mac.tag(), tag);
    if OPEN && done {
        decrypt(in_out, stream);
    }
    done
}

/// Any message in one pass, in groups of `N` blocks. Opening decrypts a message that is not longer than a
/// group only after the comparison, and of any other one the end.
#[inline(always)]
pub(super) fn message<const OPEN: bool, const N: usize, const M: usize, K, F>(
    (kernel, few): (K, F),
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool
where
    K: Kernel<N>,
    F: Few<M>,
{
    if OPEN {
        return open(kernel, few, key, nonce, aad, in_out, tag);
    }
    seal(kernel, few, key, nonce, aad, in_out, tag);
    true
}

/// [`first_blocks`] for less than `M`. On AArch64 this is a call, so that its blocks are not on the stack
/// any more when the kernel for the groups runs.
#[cfg_attr(target_arch = "aarch64", inline(never))]
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
fn first_few<const M: usize>(
    few: impl Few<M>,
    key: &Key,
    nonce: &Nonce,
    counter: u32,
    blocks: usize,
    stream: &mut [[u8; BLOCK_LEN]],
) -> poly1305::State {
    let mut made = [[0; BLOCK_LEN]; M];
    few.few(&key.0, nonce.as_bytes(), counter, 1 + blocks, &mut made);
    for (to, from) in stream.iter_mut().zip(&made[1..]) {
        *to = *from;
    }
    authenticator(&made[0])
}

/// The one-time key and the `blocks` blocks of keystream from `counter` on, at most `N`.
#[inline(always)]
fn first_blocks<const N: usize, const M: usize, K: Kernel<N>, F: Few<M>>(
    kernel: K,
    few: F,
    key: &Key,
    nonce: &Nonce,
    counter: u32,
    blocks: usize,
    stream: &mut [[u8; BLOCK_LEN]; N],
) -> poly1305::State {
    if blocks < M {
        return first_few(few, key, nonce, counter, blocks, stream);
    }
    let block_0 = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut state = block_0;
    state[12] = counter;
    let one_time_key = kernel.start(&mut state, &block_0, stream);
    // The block that the kernel makes less than usual, because it makes block 0.
    if let Some(block) = stream.get_mut(K::START)
        && blocks > K::START
    {
        chacha20::portable::block(&state, block);
    }
    poly1305::State::new(&one_time_key)
}

/// Encrypts `in_out` and writes the tag.
#[inline(never)]
fn seal<const N: usize, const M: usize, K: Kernel<N>, F: Few<M>>(
    kernel: K,
    few: F,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) {
    let lengths = length_block(aad, in_out);
    // A few blocks if there are whole groups after them, else as many as the kernel starts with.
    let rest = in_out.len().div_ceil(BLOCK_LEN) % N;
    let blocks = if (1..M).contains(&rest) {
        rest
    } else {
        K::START
    };

    let mut stream = [[0; BLOCK_LEN]; N];
    let mut mac = first_blocks(kernel, few, key, nonce, 1, blocks, &mut stream);
    mac.padded(aad);
    let mut state = chacha20::initial_state(&key.0, 1 + blocks as u32, nonce.as_bytes());

    let (first, later) = in_out.split_at_mut(in_out.len().min(blocks * BLOCK_LEN));
    xor_bytes(first, stream.as_flattened());
    // The ciphertext that is not authenticated yet.
    let mut waiting: &[u8] = first;
    if !later.is_empty() {
        let (groups, rest) = later.split_at_mut(later.len() - later.len() % (N * BLOCK_LEN));
        let groups = groups.as_chunks_mut().0.as_chunks_mut().0;
        kernel.seal(&mut state, &mut mac, waiting.as_chunks().0, groups);
        waiting = groups.last().map_or(waiting, |last| last.as_flattened());
        if !rest.is_empty() {
            kernel.stream(&mut state, &mut mac, waiting.as_chunks().0, &mut stream);
            xor_bytes(rest, stream.as_flattened());
            waiting = rest;
        }
    }
    mac.padded(waiting);
    mac.blocks(&[lengths]);
    *tag = mac.tag();
}

/// Decrypts `in_out` and returns whether `tag` was right. The end of the message comes first, see above,
/// and is decrypted last, after the comparison.
#[inline(never)]
fn open<const N: usize, const M: usize, K: Kernel<N>, F: Few<M>>(
    kernel: K,
    few: F,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &[u8; TAG_LEN],
) -> bool {
    let lengths = length_block(aad, in_out);
    // Whole groups, and an end that is empty only if the message is.
    let group = N * BLOCK_LEN;
    let (groups, end) = in_out.split_at_mut(in_out.len().saturating_sub(1) / group * group);
    // `check_len` has made sure that the number of blocks fits.
    let counter = 1 + (groups.len() / BLOCK_LEN) as u32;

    let mut stream = [[0; BLOCK_LEN]; N];
    let blocks = end.len().div_ceil(BLOCK_LEN);
    let mut mac = first_blocks(kernel, few, key, nonce, counter, blocks, &mut stream);
    mac.padded(aad);
    let mut state = chacha20::initial_state(&key.0, 1, nonce.as_bytes());
    kernel.open(
        &mut state,
        &mut mac,
        groups.as_chunks_mut().0.as_chunks_mut().0,
    );
    mac.padded(end);
    mac.blocks(&[lengths]);
    let done = crate::constant_time_eq(&mac.tag(), tag);
    if done {
        decrypt(end, &stream);
    }
    done
}
