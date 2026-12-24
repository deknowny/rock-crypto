//! The AEAD in one pass: a vector kernel makes the keystream while the integer units authenticate.
//!
//! The first group of blocks is made together with block 0, which has the one-time key, so all
//! groups of the message start at a multiple of the group size. From then on, opening
//! authenticates the group that it is about to decrypt. Sealing authenticates the group before,
//! because the ciphertext of the current one does not exist yet.
//!
//! The reference for the tests is `two_passes`.

use super::{Key, Nonce, TAG_LEN, length_block};
use crate::chacha20::kernel::{Kernel, ScalarBlock, xor_bytes};
use crate::chacha20::{self, BLOCK_LEN};
use crate::poly1305::{self, Beside};

/// Encrypts (`OPEN = false`) or decrypts `in_out` and returns the tag. `None`, with nothing done, if
/// the CPU has no kernel.
#[inline]
pub(super) fn crypt<const OPEN: bool>(
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
) -> Option<[u8; TAG_LEN]> {
    #[cfg(target_arch = "aarch64")]
    {
        use crate::chacha20::aarch64::{NEON_BLOCKS, Neon, Sve2};
        if let Some(sve2) = Sve2::detect() {
            return Some(message::<OPEN, 4>(sve2, key, nonce, aad, in_out));
        }
        let neon = Neon::detect()?;
        Some(message::<OPEN, NEON_BLOCKS>(neon, key, nonce, aad, in_out))
    }
    #[cfg(target_arch = "x86_64")]
    {
        use crate::chacha20::x86_64::{Avx2, Avx512Vl};
        if let Some(avx512) = Avx512Vl::detect() {
            return Some(message::<OPEN, 8>(avx512, key, nonce, aad, in_out));
        }
        let avx2 = Avx2::detect()?;
        Some(message::<OPEN, 8>(avx2, key, nonce, aad, in_out))
    }
}

#[inline(never)]
pub(super) fn message<const OPEN: bool, const N: usize>(
    kernel: impl Kernel<N>,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    let mut state = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut block_0 = ScalarBlock::new(state);
    state[12] = 1;
    let mut stream = [[0; BLOCK_LEN]; N];
    kernel.stream(&mut state, &mut stream, &mut block_0);
    let mut mac = poly1305::State::new(&block_0.first_half());
    mac.padded(aad);
    let lengths = length_block(aad, in_out);

    let whole = in_out.len() - in_out.len() % (N * BLOCK_LEN);
    let (groups, rest) = in_out.split_at_mut(whole);
    let groups: &mut [[[u8; BLOCK_LEN]; N]] = groups.as_chunks_mut().0.as_chunks_mut().0;
    if let Some((first, later)) = groups.split_first_mut() {
        if OPEN {
            mac.blocks(first.as_flattened().as_chunks().0);
        }
        xor_bytes(first.as_flattened_mut(), stream.as_flattened());
        if OPEN {
            kernel.open(&mut state, &mut mac, later);
        } else {
            kernel.seal(&mut state, &mut mac, groups);
        }
        // Between the rounds for the rest: its own ciphertext, or that of the last group.
        let last = groups.last().map_or(&[][..], |last| last.as_flattened());
        let waiting = if OPEN { &*rest } else { last }.as_chunks().0;
        if rest.is_empty() {
            mac.blocks(waiting);
        } else {
            let mut beside = Beside::<2>::new(&mac, waiting);
            kernel.stream(&mut state, &mut stream, &mut beside);
            beside.finish(&mut mac);
            if OPEN {
                mac.padded(rest.as_chunks::<16>().1);
            }
        }
    } else if OPEN {
        mac.padded(rest);
    }
    xor_bytes(rest, stream.as_flattened());
    if !OPEN {
        mac.padded(rest);
    }
    mac.blocks(&[lengths]);
    mac.tag()
}
