//! The ChaCha20 block function in safe Rust, from the text of RFC 8439, sections 2.1 to 2.4.
//!
//! Constant time: additions, XORs and rotations by fixed distances. Branches and indices depend on
//! the length of the message alone.

use super::{BLOCK_LEN, State};

/// The four steps of section 2.1 on the words `a`, `b`, `c` and `d` of the state.
#[inline(always)]
fn quarter_round(state: &mut State, a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] = (state[d] ^ state[a]).rotate_left(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_left(7);
}

/// A column round, or a diagonal round if `diagonal`.
#[inline(always)]
pub(super) fn round(state: &mut State, diagonal: bool) {
    if diagonal {
        quarter_round(state, 0, 5, 10, 15);
        quarter_round(state, 1, 6, 11, 12);
        quarter_round(state, 2, 7, 8, 13);
        quarter_round(state, 3, 4, 9, 14);
    } else {
        quarter_round(state, 0, 4, 8, 12);
        quarter_round(state, 1, 5, 9, 13);
        quarter_round(state, 2, 6, 10, 14);
        quarter_round(state, 3, 7, 11, 15);
    }
}

/// The 20 rounds without the addition of the input, which HChaCha20 leaves out.
#[inline(always)]
pub(super) fn rounds(mut state: State) -> State {
    for _ in 0..10 {
        round(&mut state, false);
        round(&mut state, true);
    }
    state
}

/// The keystream block for the counter in `input`.
#[inline(never)]
pub(crate) fn block(input: &State, out: &mut [u8; BLOCK_LEN]) {
    let state = rounds(*input);
    for ((bytes, word), start) in out.as_chunks_mut::<4>().0.iter_mut().zip(state).zip(input) {
        *bytes = word.wrapping_add(*start).to_le_bytes();
    }
}

/// XORs the keystream that starts with the counter in `input` into `data`. The caller has checked
/// that the counter suffices.
pub(crate) fn xor(input: &State, data: &mut [u8]) {
    let mut input = *input;
    let mut stream = [0; BLOCK_LEN];
    for chunk in data.chunks_mut(BLOCK_LEN) {
        block(&input, &mut stream);
        for (byte, key) in chunk.iter_mut().zip(&stream) {
            *byte ^= key;
        }
        input[12] = input[12].wrapping_add(1);
    }
}
