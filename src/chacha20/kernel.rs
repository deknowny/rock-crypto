//! What the vector kernels have in common, and the parts of a message around their loops.
//!
//! A kernel computes the keystream of `N` consecutive blocks at a time, a group. The rounds keep
//! the vector units busy, but not the integer units, so every kernel runs a [`Side`] there: the
//! authenticator, or the block with the one-time key.

use super::{BLOCK_LEN, State, portable};
use crate::poly1305;

/// Rounds of a group, and thus the calls of [`Side::round`].
pub(crate) const ROUNDS: usize = 20;

/// Work on the integer units between the rounds of a group.
pub(crate) trait Side {
    /// Runs after round `round` of the group, from 0 to 19.
    fn round(&mut self, round: usize);
}

/// Nothing to do.
pub(crate) struct Idle;

impl Side for Idle {
    #[inline(always)]
    fn round(&mut self, _: usize) {}
}

/// One more keystream block, of which the first half is wanted.
pub(crate) struct ScalarBlock {
    input: State,
    state: State,
}

impl ScalarBlock {
    #[inline(always)]
    pub(crate) fn new(input: State) -> Self {
        Self {
            input,
            state: input,
        }
    }

    #[inline(always)]
    pub(crate) fn first_half(&self) -> [u8; BLOCK_LEN / 2] {
        let mut out = [0; BLOCK_LEN / 2];
        let words = self.state.iter().zip(&self.input);
        for (bytes, (word, start)) in out.as_chunks_mut().0.iter_mut().zip(words) {
            *bytes = word.wrapping_add(*start).to_le_bytes();
        }
        out
    }
}

impl Side for ScalarBlock {
    #[inline(always)]
    fn round(&mut self, round: usize) {
        portable::round(&mut self.state, round % 2 == 1);
    }
}

pub(crate) trait Kernel<const N: usize>: Copy {
    /// Writes the keystream for the counter in `state` and the `N - 1` after it, runs `side`
    /// meanwhile and advances the counter by `N`.
    fn stream(self, state: &mut State, out: &mut [[u8; BLOCK_LEN]; N], side: &mut impl Side);

    /// XORs the keystream into whole groups and advances the counter.
    fn xor(self, state: &mut State, groups: &mut [[[u8; BLOCK_LEN]; N]]);

    /// Encrypts all groups but the first, which is encrypted already, and authenticates all but the
    /// last: the ciphertext of a group exists only after its rounds.
    fn seal(
        self,
        state: &mut State,
        mac: &mut poly1305::State,
        groups: &mut [[[u8; BLOCK_LEN]; N]],
    );

    /// Authenticates and decrypts all groups.
    fn open(
        self,
        state: &mut State,
        mac: &mut poly1305::State,
        groups: &mut [[[u8; BLOCK_LEN]; N]],
    );
}

/// `data ^= stream` for the length of `data`, which is not more than that of `stream`.
#[inline(always)]
pub(crate) fn xor_bytes(data: &mut [u8], stream: &[u8]) {
    for (byte, key) in data.iter_mut().zip(stream) {
        *byte ^= key;
    }
}

/// XORs the keystream that starts with the counter in `state` into `data`.
#[inline]
pub(crate) fn xor<const N: usize>(kernel: impl Kernel<N>, state: &mut State, data: &mut [u8]) {
    let (whole, rest) = data.split_at_mut(data.len() - data.len() % (N * BLOCK_LEN));
    kernel.xor(state, whole.as_chunks_mut().0.as_chunks_mut().0);
    if !rest.is_empty() {
        let mut stream = [[0; BLOCK_LEN]; N];
        kernel.stream(state, &mut stream, &mut Idle);
        xor_bytes(rest, stream.as_flattened());
    }
}
