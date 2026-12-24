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
//! and expands `kernels!` for the CPU features it needs. No branch or address depends on the key,
//! the keystream or the message.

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

macro_rules! double_round {
    ($features:tt) => {
        #[inline]
        #[target_feature(enable = $features)]
        fn double_round(x: &mut [Word; 16]) {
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

/// The quarter rounds one after the other, for 16 registers, which the state fills.
#[cfg(target_arch = "x86_64")]
macro_rules! double_round_in_turn {
    ($features:tt) => {
        #[inline]
        #[target_feature(enable = $features)]
        fn double_round(x: &mut [Word; 16]) {
            quarter_rounds!(x, [0, 4, 8, 12]);
            quarter_rounds!(x, [1, 5, 9, 13]);
            quarter_rounds!(x, [2, 6, 10, 14]);
            quarter_rounds!(x, [3, 7, 11, 15]);
            quarter_rounds!(x, [0, 5, 10, 15]);
            quarter_rounds!(x, [1, 6, 11, 12]);
            quarter_rounds!(x, [2, 7, 8, 13]);
            quarter_rounds!(x, [3, 4, 9, 14]);
        }
    };
}

macro_rules! kernels {
    ($features:tt) => {
        #[inline]
        #[target_feature(enable = $features)]
        fn initial_state(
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

        /// XORs the keystream into the groups and absorbs ciphertext between the double rounds:
        /// the vector units and the integer multiplier work at the same time.
        ///
        /// Opening absorbs the group it is about to decrypt. Sealing absorbs what is `LAG` steps
        /// back, where `before`, ciphertext in front of the groups, is the step before the first
        /// group. Returns how much of `before` and the groups together is absorbed.
        #[target_feature(enable = $features)]
        pub(crate) fn groups<M: Mac, const OPEN: bool, const LAG: usize>(
            key: &[u8; KEY_LEN],
            nonce: &[u8; NONCE_LEN],
            counter: u32,
            before: &[u8],
            groups: &mut [[u8; GROUP_LEN]],
            mac: &mut M,
        ) -> usize {
            let mut live = *mac;
            let mut absorbed = 0;
            let mut counters = [0; LANES];
            for (lane, step) in counters.iter_mut().zip(0..) {
                *lane = counter.wrapping_add(step);
            }
            let mut initial = initial_state(key, nonce, &counters);
            for index in 0..groups.len() {
                let (done, rest) = groups.split_at_mut(index);
                let group = &mut rest[0];
                let source: &[u8] = if OPEN {
                    &group[..]
                } else if index + 1 < LAG {
                    &[]
                } else if index + 1 == LAG {
                    before
                } else {
                    &done[index - LAG][..]
                };
                let pairs = source.as_chunks::<32>().0;
                absorbed += source.len();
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
            *mac = live;
            absorbed
        }
    };
}
