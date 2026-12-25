//! What the vector kernels have in common, and the parts of a message around their loops.
//!
//! A kernel computes the keystream of `N` consecutive blocks at a time, a group. The rounds keep
//! the vector units busy, but not the integer units, so every kernel runs a [`Side`] there: the
//! authenticator, one more block of the message, or the block with the one-time key.

use super::{BLOCK_LEN, KEY_LEN, NONCE_LEN, State, portable};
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

/// One side and then the other.
#[cfg(target_arch = "aarch64")]
pub(crate) struct Both<'a, A, B>(pub(crate) &'a mut A, pub(crate) &'a mut B);

#[cfg(target_arch = "aarch64")]
impl<A: Side, B: Side> Side for Both<'_, A, B> {
    #[inline(always)]
    fn round(&mut self, round: usize) {
        self.0.round(round);
        self.1.round(round);
    }
}

/// One more keystream block.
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

    /// Writes the block to `out`, or XORs it into `out`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub(crate) fn output<const XOR: bool>(&self, out: &mut [u8; BLOCK_LEN]) {
        let words = self.state.as_chunks::<2>().0;
        let starts = self.input.as_chunks::<2>().0;
        for ((bytes, word), start) in out.as_chunks_mut().0.iter_mut().zip(words).zip(starts) {
            let low = u64::from(word[0].wrapping_add(start[0]));
            let mut both = low | u64::from(word[1].wrapping_add(start[1])) << 32;
            if XOR {
                both ^= u64::from_le_bytes(*bytes);
            }
            *bytes = both.to_le_bytes();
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

/// Every function takes the keystream from the counter in `state` on and advances the counter by the
/// blocks that it has made.
pub(crate) trait Kernel<const N: usize>: Copy {
    /// Blocks that [`Kernel::start`] makes, at most `N`.
    const START: usize;

    /// Writes [`Kernel::START`] blocks of keystream to the front of `out`. Meanwhile it computes the block for
    /// `block_0`, which has the one-time key, and returns the first half of it.
    fn start(
        self,
        state: &mut State,
        block_0: &State,
        out: &mut [[u8; BLOCK_LEN]; N],
    ) -> [u8; BLOCK_LEN / 2];

    /// Writes `N` blocks of keystream and authenticates `waiting` meanwhile.
    fn stream(
        self,
        state: &mut State,
        mac: &mut poly1305::State,
        waiting: &[[u8; 16]],
        out: &mut [[u8; BLOCK_LEN]; N],
    );

    /// XORs the keystream into whole groups.
    fn xor(self, state: &mut State, groups: &mut [[[u8; BLOCK_LEN]; N]]);

    /// Encrypts the groups. Authenticates `waiting`, the ciphertext before them, and all groups but
    /// the last: the ciphertext of a group exists only after its rounds.
    fn seal(
        self,
        state: &mut State,
        mac: &mut poly1305::State,
        waiting: &[[u8; 16]],
        groups: &mut [[[u8; BLOCK_LEN]; N]],
    );

    /// Authenticates and decrypts the groups.
    fn open(
        self,
        state: &mut State,
        mac: &mut poly1305::State,
        groups: &mut [[[u8; BLOCK_LEN]; N]],
    );
}

/// Less keystream than a group, in less time and with less stack than [`Kernel::start`].
pub(crate) trait Few<const M: usize>: Copy {
    /// Writes the first `blocks` of these to `out`: the block with the counter 0, which has the one-time
    /// key, and then those from `counter` on. `blocks` is at most `M`. The rest of `out` may change.
    fn few(
        self,
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counter: u32,
        blocks: usize,
        out: &mut [[u8; BLOCK_LEN]; M],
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
        let mut last = [[0; BLOCK_LEN]; N];
        last.as_flattened_mut()[..rest.len()].copy_from_slice(rest);
        kernel.xor(state, core::slice::from_mut(&mut last));
        rest.copy_from_slice(&last.as_flattened()[..rest.len()]);
    }
}
