//! The AEAD in one pass: a vector kernel makes the keystream while the integer units authenticate.
//!
//! The first blocks are made together with block 0, which has the one-time key. From then on, opening
//! authenticates the group that it is about to decrypt. Sealing authenticates the group before,
//! because the ciphertext of the current one does not exist yet.
//!
//! The reference for the tests is `two_passes`.

#[cfg(target_arch = "x86_64")]
use super::SHORT_LEN;
use super::{Key, Nonce, TAG_LEN, length_block};
use crate::chacha20::kernel::{Kernel, xor_bytes};
use crate::chacha20::{self, BLOCK_LEN};
use crate::poly1305;

/// Encrypts (`OPEN = false`) or decrypts `in_out` and returns the tag. `None`, with nothing done, if
/// the CPU has no kernel or the message is too short for it.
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
            return Some(message::<OPEN, 4, _>(sve2, key, nonce, aad, in_out));
        }
        // Two blocks one after the other on the integer units take less time than a group.
        if in_out.len() <= BLOCK_LEN {
            return None;
        }
        let neon = Neon::detect()?;
        Some(message::<OPEN, NEON_BLOCKS, _>(
            neon, key, nonce, aad, in_out,
        ))
    }
    #[cfg(target_arch = "x86_64")]
    {
        use crate::chacha20::x86_64::{Avx2, Avx512Vl};
        if in_out.len() <= SHORT_LEN {
            if let Some(avx512) = Avx512Vl::detect() {
                return Some(short::<OPEN, _>(avx512, key, nonce, aad, in_out));
            }
            return Some(short::<OPEN, _>(Avx2::detect()?, key, nonce, aad, in_out));
        }
        if let Some(avx512) = Avx512Vl::detect() {
            return Some(message::<OPEN, 8, _>(avx512, key, nonce, aad, in_out));
        }
        let avx2 = Avx2::detect()?;
        Some(message::<OPEN, 8, _>(avx2, key, nonce, aad, in_out))
    }
}

// One of the blocks has the one-time key.
#[cfg(target_arch = "x86_64")]
const _: () = assert!(SHORT_LEN == (chacha20::x86_64::MAX_ROWS_BLOCKS - 1) * BLOCK_LEN);

/// The same as [`message`] for at most [`SHORT_LEN`] bytes: the keystream first, then the tag.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
pub(super) fn short<const OPEN: bool, K: chacha20::x86_64::Rows>(
    kernel: K,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    debug_assert!(in_out.len() <= SHORT_LEN);
    let block_0 = chacha20::initial_state(&key.0, 0, nonce.as_bytes());
    let mut stream = [[0; BLOCK_LEN]; chacha20::x86_64::MAX_ROWS_BLOCKS];
    kernel.rows(&block_0, 1 + in_out.len().div_ceil(BLOCK_LEN), &mut stream);
    let [first, stream @ ..] = &stream;
    let mut one_time_key = [0; poly1305::KEY_LEN];
    one_time_key.copy_from_slice(&first[..poly1305::KEY_LEN]);
    let mut mac = poly1305::State::new(&one_time_key);
    mac.padded(aad);
    if OPEN {
        mac.padded(in_out);
    }
    xor_bytes(in_out, stream.as_flattened());
    if !OPEN {
        mac.padded(in_out);
    }
    mac.blocks(&[length_block(aad, in_out)]);
    mac.tag()
}

#[inline(never)]
pub(super) fn message<const OPEN: bool, const N: usize, K: Kernel<N>>(
    kernel: K,
    key: &Key,
    nonce: &Nonce,
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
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
    mac.tag()
}
