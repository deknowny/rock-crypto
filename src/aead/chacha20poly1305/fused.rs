//! The AEAD in one pass: a vector kernel makes the keystream while the integer units authenticate.
//!
//! The first blocks are made together with block 0, which has the one-time key. From then on, opening
//! authenticates the group that it is about to decrypt. Sealing authenticates the group before,
//! because the ciphertext of the current one does not exist yet.
//!
//! The reference for the tests is `two_passes`.

use super::{Key, Nonce, TAG_LEN, give_or_compare, length_block};
use crate::chacha20::kernel::{Kernel, xor_bytes};
use crate::chacha20::{self, BLOCK_LEN};
use crate::poly1305;

#[cfg(target_arch = "aarch64")]
use crate::chacha20::aarch64::{Best, NEON_BLOCKS};
#[cfg(target_arch = "x86_64")]
use crate::chacha20::x86_64::Best;

/// The kernel for a message of `len` bytes, if this CPU has one that takes less time than
/// [`super::two_passes`].
#[inline]
pub(super) fn best(len: usize) -> Option<Best> {
    let best = Best::detect()?;
    // Two blocks one after the other on the integer units take less time than a group.
    #[cfg(target_arch = "aarch64")]
    if matches!(best, Best::Neon(_)) && len <= BLOCK_LEN {
        return None;
    }
    let _ = len;
    Some(best)
}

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
    #[cfg(target_arch = "aarch64")]
    match best {
        Best::Sve2(k) => message::<OPEN, 4, _>(k, key, nonce, aad, in_out, tag),
        Best::Neon(k) => message::<OPEN, NEON_BLOCKS, _>(k, key, nonce, aad, in_out, tag),
    }
    #[cfg(target_arch = "x86_64")]
    {
        let is_short = in_out.len() <= SHORT_LEN;
        match best {
            Best::Avx512Vl(k) if is_short => short::<OPEN, _>(k, key, nonce, aad, in_out, tag),
            Best::Avx512Vl(k) => message::<OPEN, 8, _>(k, key, nonce, aad, in_out, tag),
            Best::Avx2(k) if is_short => short::<OPEN, _>(k, key, nonce, aad, in_out, tag),
            Best::Avx2(k) => message::<OPEN, 8, _>(k, key, nonce, aad, in_out, tag),
        }
    }
}

/// Decrypts what was found to have the right tag. This is a call because a compiler turned "if the
/// tag is right" into a length of zero otherwise, on which every step of the loop then depended.
/// The outcome is public, but in `ct-check` that looks like jumps on secrets.
#[inline(never)]
fn decrypt(in_out: &mut [u8], stream: &[[u8; BLOCK_LEN]]) {
    xor_bytes(in_out, stream.as_flattened());
}

/// Longest message for [`short`]. One of the blocks has the one-time key.
#[cfg(target_arch = "x86_64")]
pub(super) const SHORT_LEN: usize = (chacha20::x86_64::MAX_ROWS_BLOCKS - 1) * BLOCK_LEN;
/// The front end clears less stack for these.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(super::SHORT_LEN == SHORT_LEN);

/// The same as [`message`] for at most [`SHORT_LEN`] bytes: all of the keystream first. Opening
/// decrypts only what has the right tag.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
pub(super) fn short<const OPEN: bool, K: chacha20::x86_64::Rows>(
    kernel: K,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool {
    debug_assert!(in_out.len() <= SHORT_LEN);
    let block_0 = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut stream = [[0; BLOCK_LEN]; chacha20::x86_64::MAX_ROWS_BLOCKS];
    kernel.rows(&block_0, 1 + in_out.len().div_ceil(BLOCK_LEN), &mut stream);
    let [first, stream @ ..] = &stream;
    let mut one_time_key = [0; poly1305::KEY_LEN];
    one_time_key.copy_from_slice(&first[..poly1305::KEY_LEN]);
    let mut mac = poly1305::State::new(&one_time_key);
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

/// Any message in one pass. Opening decrypts a message that is not longer than the first blocks,
/// [`Kernel::START`], only after the comparison, and any other one before.
#[inline(never)]
pub(super) fn message<const OPEN: bool, const N: usize, K: Kernel<N>>(
    kernel: K,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
    tag: &mut [u8; TAG_LEN],
) -> bool {
    let block_0 = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut state = block_0;
    state[12] = 1;
    let mut stream = [[0; BLOCK_LEN]; N];
    let mut mac = poly1305::State::new(&kernel.start(&mut state, &block_0, &mut stream));
    mac.padded(aad);
    let lengths = length_block(aad, in_out);

    let (first, later) = in_out.split_at_mut(in_out.len().min(K::START * BLOCK_LEN));
    if OPEN {
        mac.padded(first);
        if later.is_empty() {
            mac.blocks(&[lengths]);
            let done = give_or_compare::<OPEN>(&mac.tag(), tag);
            if done {
                decrypt(first, &stream);
            }
            return done;
        }
    }
    xor_bytes(first, stream.as_flattened());
    // The ciphertext that is not authenticated yet.
    let mut waiting: &[u8] = if OPEN { &[] } else { first };
    if !later.is_empty() {
        let (groups, rest) = later.split_at_mut(later.len() - later.len() % (N * BLOCK_LEN));
        let groups = groups.as_chunks_mut().0.as_chunks_mut().0;
        if OPEN {
            kernel.open(&mut state, &mut mac, groups);
        } else {
            kernel.seal(&mut state, &mut mac, waiting.as_chunks().0, groups);
            waiting = groups.last().map_or(waiting, |last| last.as_flattened());
        }
        if !rest.is_empty() {
            if OPEN && rest.len() <= BLOCK_LEN {
                // One block takes less time than a group, and there is little to do beside it.
                mac.padded(rest);
                chacha20::portable::block(&state, &mut stream[0]);
            } else if OPEN {
                let (blocks, end) = rest.as_chunks();
                kernel.stream(&mut state, &mut mac, blocks, &mut stream);
                mac.padded(end);
            } else {
                kernel.stream(&mut state, &mut mac, waiting.as_chunks().0, &mut stream);
            }
            xor_bytes(rest, stream.as_flattened());
            waiting = if OPEN { &[] } else { rest };
        }
    }
    mac.padded(waiting);
    mac.blocks(&[lengths]);
    give_or_compare::<OPEN>(&mac.tag(), tag)
}
