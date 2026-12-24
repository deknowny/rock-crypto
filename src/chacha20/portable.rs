//! Portable ChaCha20 backend.
//!
//! The implementation follows RFC 8439 directly: 16 little-endian 32-bit words,
//! 20 rounds arranged as 10 column/diagonal double-rounds, and feed-forward of
//! the original state. The arithmetic is add/xor/rotate with fixed rotation
//! counts and no table lookups.

use super::{BLOCK_LEN, KEY_LEN, NONCE_LEN};

const CONSTANTS: [u32; 4] = [
    0x6170_7865, // "expa"
    0x3320_646e, // "nd 3"
    0x7962_2d32, // "2-by"
    0x6b20_6574, // "te k"
];

#[allow(dead_code)]
pub(super) fn block(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> [u8; BLOCK_LEN] {
    let mut state = initial_state(key, counter, nonce);
    let mut working = state;
    rounds(&mut working);

    for (word, original) in working.iter_mut().zip(&state) {
        *word = word.wrapping_add(*original);
    }

    let out = serialize(&working);
    // `state` holds the key, `working` the keystream.
    crate::zeroize::u32s(&mut state);
    crate::zeroize::u32s(&mut working);
    out
}

/// HChaCha20: the rounds without the feed-forward, and only the words an
/// attacker could not undo them with: the first and the last row.
pub(super) fn hchacha20(key: &[u8; KEY_LEN], input: &[u8; 16]) -> [u8; KEY_LEN] {
    let mut nonce = [0; NONCE_LEN];
    nonce.copy_from_slice(&input[4..]);
    let mut state = initial_state(key, load32::<0>(input), &nonce);
    rounds(&mut state);
    let mut out = [0; KEY_LEN];
    let words = state[..4].iter().chain(&state[12..]);
    for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *bytes = word.to_le_bytes();
    }
    crate::zeroize::u32s(&mut state);
    out
}

fn rounds(state: &mut [u32; 16]) {
    for _ in 0..10 {
        quarter_round(state, 0, 4, 8, 12);
        quarter_round(state, 1, 5, 9, 13);
        quarter_round(state, 2, 6, 10, 14);
        quarter_round(state, 3, 7, 11, 15);

        quarter_round(state, 0, 5, 10, 15);
        quarter_round(state, 1, 6, 11, 12);
        quarter_round(state, 2, 7, 8, 13);
        quarter_round(state, 3, 4, 9, 14);
    }
}

pub(super) fn initial_state(
    key: &[u8; KEY_LEN],
    counter: u32,
    nonce: &[u8; NONCE_LEN],
) -> [u32; 16] {
    [
        CONSTANTS[0],
        CONSTANTS[1],
        CONSTANTS[2],
        CONSTANTS[3],
        load32::<0>(key),
        load32::<4>(key),
        load32::<8>(key),
        load32::<12>(key),
        load32::<16>(key),
        load32::<20>(key),
        load32::<24>(key),
        load32::<28>(key),
        counter,
        load32::<0>(nonce),
        load32::<4>(nonce),
        load32::<8>(nonce),
    ]
}

#[allow(dead_code)]
#[inline(always)]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

pub(super) fn serialize(state: &[u32; 16]) -> [u8; BLOCK_LEN] {
    let mut out = [0u8; BLOCK_LEN];
    for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    out
}

#[inline(always)]
fn load32<const OFFSET: usize>(input: &[u8]) -> u32 {
    let bytes: [u8; 4] = input[OFFSET..OFFSET + 4]
        .try_into()
        .expect("static ChaCha20 load32 offset is in bounds");
    u32::from_le_bytes(bytes)
}
