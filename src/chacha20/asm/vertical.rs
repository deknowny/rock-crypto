//! ChaCha20 on several blocks at once, a lane per block, interleaved with Poly1305: the part of
//! the kernels that does not depend on the registers.
//!
//! Written from RFC 8439. A module for a register width defines
//!
//! - `Word`, the same state word of `LANES` blocks, with `splat`, `load`, `add`, `xor` and
//!   `rotl16`, `rotl12`, `rotl8`, `rotl7`;
//! - `double_round`, by one of the macros below;
//! - `xor_group`, which adds the start of the state, brings the blocks in order and XORs them into
//!   the message;
//!
//! and expands `initial_state!` and what it needs of `some_blocks!`, `groups!` and
//! `groups_with_tag!` for its CPU features. No branch or address depends on the key, the keystream
//! or the message.

/// Four quarter rounds side by side, for register files that hold the state and temporaries. The
/// indices are constants, or the compiler keeps the state in memory.
macro_rules! quarter_rounds {
    ($x:ident, $([$a:literal, $b:literal, $c:literal, $d:literal]),*) => {
        $($x[$a] = add($x[$a], $x[$b]);)*
        $($x[$d] = rotl16(xor($x[$d], $x[$a]));)*
        $($x[$c] = add($x[$c], $x[$d]);)*
        $($x[$b] = rotl12(xor($x[$b], $x[$c]));)*
        $($x[$a] = add($x[$a], $x[$b]);)*
        $($x[$d] = rotl8(xor($x[$d], $x[$a]));)*
        $($x[$c] = add($x[$c], $x[$d]);)*
        $($x[$b] = rotl7(xor($x[$b], $x[$c]));)*
    };
}

/// The counters of consecutive blocks. They may wrap in blocks that the caller does not use.
pub(crate) fn counters_from<const LANES: usize>(counter: u32) -> [u32; LANES] {
    core::array::from_fn(|lane| counter.wrapping_add(lane as u32))
}

/// A double round: columns, then diagonals.
macro_rules! double_round {
    ($features:tt) => {
        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn double_round(x: &mut [Word; 16]) {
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
    };
}

/// The start of the state in every lane.
macro_rules! initial_state {
    ($features:tt) => {
        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn initial_state(
            key: &[u8; KEY_LEN],
            nonce: &[u8; NONCE_LEN],
            counters: &[u32; LANES],
        ) -> [Word; 16] {
            let mut state = [splat(0); 16];
            for (lane, bytes) in state.iter_mut().zip(b"expand 32-byte k".as_chunks::<4>().0) {
                *lane = splat(u32::from_le_bytes(*bytes));
            }
            for (lane, bytes) in state[4..12].iter_mut().zip(key.as_chunks::<4>().0) {
                *lane = splat(u32::from_le_bytes(*bytes));
            }
            state[12] = load(counters);
            for (lane, bytes) in state[13..].iter_mut().zip(nonce.as_chunks::<4>().0) {
                *lane = splat(u32::from_le_bytes(*bytes));
            }
            state
        }
    };
}

/// Any blocks of the keystream.
macro_rules! some_blocks {
    ($features:tt) => {
        /// XORs the keystream blocks with the given counters into `blocks`.
        #[target_feature(enable = $features)]
        pub(crate) fn some_blocks(
            key: &[u8; KEY_LEN],
            nonce: &[u8; NONCE_LEN],
            counters: &[u32; LANES],
            blocks: &mut [u8; GROUP_LEN],
        ) {
            let initial = initial_state(key, nonce, counters);
            let mut x = initial;
            for _ in 0..10 {
                double_round(&mut x);
            }
            xor_group(blocks, &x, &initial);
        }
    };
}

/// Whole groups, without a tag.
macro_rules! groups {
    ($features:tt) => {
        /// XORs the keystream from block `counter` on into the groups.
        #[target_feature(enable = $features)]
        pub(crate) fn groups(
            key: &[u8; KEY_LEN],
            nonce: &[u8; NONCE_LEN],
            counter: u32,
            groups: &mut [[u8; GROUP_LEN]],
        ) {
            let mut initial = initial_state(key, nonce, &counters_from(counter));
            for group in groups {
                let mut x = initial;
                for _ in 0..10 {
                    double_round(&mut x);
                }
                xor_group(group, &x, &initial);
                initial[12] = add(initial[12], splat(LANES as u32));
            }
        }
    };
}

/// Whole groups, with Poly1305 over the ciphertext.
macro_rules! groups_with_tag {
    ($features:tt) => {
        /// XORs the keystream into the groups and absorbs ciphertext between the double rounds:
        /// the vector units and the integer multiplier work at the same time.
        ///
        /// Opening absorbs the group it is about to decrypt. Sealing absorbs the one before, and
        /// `before`, ciphertext in front of the groups, during the first; the last group is left to
        /// the caller. `before` consists of whole ChaCha20 blocks.
        #[target_feature(enable = $features)]
        pub(crate) fn groups_with_tag<const OPEN: bool>(
            key: &[u8; KEY_LEN],
            nonce: &[u8; NONCE_LEN],
            counter: u32,
            before: &[u8],
            groups: &mut [[u8; GROUP_LEN]],
            tag: &mut Blocks,
        ) {
            // A copy, so that the compiler keeps the state of Poly1305 in registers.
            let mut live = *tag;
            let mut initial = initial_state(key, nonce, &counters_from(counter));
            for index in 0..groups.len() {
                let (done, rest) = groups.split_at_mut(index);
                let group = &mut rest[0];
                let source: &[u8] = if OPEN {
                    group
                } else {
                    done.last().map_or(before, |group| group)
                };
                let pairs = source.as_chunks::<32>().0;
                // At most ten parts, one for each double round, so nothing is left out.
                let mut parts = pairs.chunks(pairs.len().div_ceil(10).max(1));
                let mut x = initial;
                for _ in 0..10 {
                    double_round(&mut x);
                    for pair in parts.next().unwrap_or_default() {
                        live.pair(pair);
                    }
                }
                xor_group(group, &x, &initial);
                initial[12] = add(initial[12], splat(LANES as u32));
            }
            *tag = live;
        }
    };
}
