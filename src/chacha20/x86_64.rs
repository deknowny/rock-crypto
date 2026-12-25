//! ChaCha20 on YMM registers, eight blocks at a time: register `i` holds word `i` of all eight.
//!
//! In that layout a round is the same for all blocks and moves nothing between lanes; the words
//! come back into order at the end. The 16 words, the shuffle masks and a temporary do not fit into
//! the 16 registers of AVX2, so the compiler keeps some of them in memory. AVX-512VL has 32
//! registers and a rotation instruction; registers of 512 bits would make more keystream than the
//! integer units can authenticate in the same time.
//!
//! A short message does not need eight blocks. For it there is a second layout, [`Few`], with a row
//! of two blocks in a register.
//!
//! Between rounds the kernels run other work on the integer units. `audit/chacha20-rfc.md` has the
//! counts behind this.
//!
//! Constant time: additions, XORs, rotations by fixed distances and fixed permutations; addresses
//! and branches depend on lengths alone.

use core::arch::x86_64::{
    __m256i, _mm_set_epi64x, _mm256_add_epi32, _mm256_broadcastsi128_si256, _mm256_loadu_si256,
    _mm256_or_si256, _mm256_permute2x128_si256, _mm256_rol_epi32, _mm256_set1_epi32,
    _mm256_setr_epi32, _mm256_setzero_si256, _mm256_shuffle_epi32, _mm256_slli_epi32,
    _mm256_srli_epi32, _mm256_storeu_si256, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
    _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm256_xor_si256,
};

use super::kernel::{Few, Idle, Kernel, ROUNDS, ScalarBlock, Side};
use super::{BLOCK_LEN, KEY_LEN, NONCE_LEN, State};
use crate::poly1305::{self, Beside};

/// Word `i` of eight blocks in register `i`.
type Words = [__m256i; 16];

/// Blocks in a group.
const LANES: usize = 8;
type Group = [[u8; BLOCK_LEN]; LANES];

/// Blocks of the authenticator after each round. A group has 32, so the last rounds go without.
const PER_ROUND: usize = 2;

/// Permission to use AVX2 and BMI2, whose `MULX` serves the authenticator.
#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

/// Permission to use AVX-512 F and VL as well.
#[derive(Clone, Copy)]
pub(crate) struct Avx512Vl(());

impl Avx2 {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        (crate::cpu::avx2() && crate::cpu::bmi2()).then_some(Self(()))
    }
}

impl Avx512Vl {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        (crate::cpu::avx512vl() && Avx2::detect().is_some()).then_some(Self(()))
    }
}

/// The kernel for this CPU.
#[derive(Clone, Copy)]
pub(crate) enum Best {
    Avx512Vl(Avx512Vl),
    Avx2(Avx2),
}

impl Best {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        if let Some(avx512) = Avx512Vl::detect() {
            return Some(Self::Avx512Vl(avx512));
        }
        Avx2::detect().map(Self::Avx2)
    }

    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Avx512Vl(_) => "avx512vl",
            Self::Avx2(_) => "avx2",
        }
    }
}

/// The words of the eight blocks from the counter in `state` on, before the rounds.
#[inline]
#[target_feature(enable = "avx2")]
fn spread(state: &State) -> Words {
    let mut words = [_mm256_setzero_si256(); 16];
    for (word, value) in words.iter_mut().zip(state) {
        *word = _mm256_set1_epi32(value.cast_signed());
    }
    words[12] = _mm256_add_epi32(words[12], _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    words
}

/// Rotates to the left by `N`; `REST` is `32 - N`.
#[inline]
#[target_feature(enable = "avx2")]
fn by_shifts<const N: i32, const REST: i32>(x: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_slli_epi32::<N>(x), _mm256_srli_epi32::<REST>(x))
}

/// Moves the bytes of every lane. `$from` has, for each byte of the result, the place it comes from.
///
/// This is `_mm256_shuffle_epi8`, but the compiler must not know the constants. It replaced the
/// rotation by 16 by two shuffles of 16-bit halves, and moved the one by 8 from the result of an XOR
/// to both of its arguments: 72 instructions in a round instead of 64, all of the additional ones on
/// the units for shuffles, of which many CPUs have one. Here the constant also stays in memory,
/// because the registers do not even suffice for the words.
macro_rules! move_bytes {
    ($x:expr, $from:expr) => {{
        #[repr(align(32))]
        #[cfg_attr(not(miri), allow(dead_code, reason = "only the assembly reads it"))]
        struct Aligned([[u8; 16]; 2]);
        static FROM: Aligned = Aligned([$from; 2]);
        let x: __m256i = $x;
        #[cfg(not(miri))]
        {
            let moved: __m256i;
            // SAFETY: AVX2 is a feature of the function around this. The instruction reads the 32
            // bytes of `FROM` and writes one register.
            unsafe {
                core::arch::asm!(
                    "vpshufb {moved}, {x}, ymmword ptr [rip + {from}]",
                    moved = lateout(ymm_reg) moved,
                    x = in(ymm_reg) x,
                    from = sym FROM,
                    options(pure, readonly, nostack, preserves_flags),
                );
            }
            moved
        }
        // Miri does not run assembly.
        #[cfg(miri)]
        {
            // SAFETY: `FROM` is 32 bytes to read.
            let from = unsafe { _mm256_loadu_si256(FROM.0.as_ptr().cast()) };
            core::arch::x86_64::_mm256_shuffle_epi8(x, from)
        }
    }};
}

/// Rotates to the left by 16.
#[inline]
#[target_feature(enable = "avx2")]
fn by_16(x: __m256i) -> __m256i {
    move_bytes!(x, [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13])
}

/// Rotates to the left by 8.
#[inline]
#[target_feature(enable = "avx2")]
fn by_8(x: __m256i) -> __m256i {
    move_bytes!(x, [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14])
}

/// A round of the quarter rounds on the given words: the steps of all four side by side.
macro_rules! round {
    (
        $x:ident, $by_16:path, $by_12:path, $by_8:path, $by_7:path,
        $($a:literal $b:literal $c:literal $d:literal),*
    ) => {
        $(
            $x[$a] = _mm256_add_epi32($x[$a], $x[$b]);
            $x[$d] = $by_16(_mm256_xor_si256($x[$d], $x[$a]));
        )*
        $(
            $x[$c] = _mm256_add_epi32($x[$c], $x[$d]);
            $x[$b] = $by_12(_mm256_xor_si256($x[$b], $x[$c]));
        )*
        $(
            $x[$a] = _mm256_add_epi32($x[$a], $x[$b]);
            $x[$d] = $by_8(_mm256_xor_si256($x[$d], $x[$a]));
        )*
        $(
            $x[$c] = _mm256_add_epi32($x[$c], $x[$d]);
            $x[$b] = $by_7(_mm256_xor_si256($x[$b], $x[$c]));
        )*
    };
}

/// Two quarter rounds and then the other two, unlike [`round_avx512`]: 16 words and a temporary for
/// the shifts are more than the registers. In this order two words wait in memory for half a round.
/// The CPU still overlaps the halves, which do not depend on each other.
#[inline]
#[target_feature(enable = "avx2")]
fn round_avx2<const DIAGONAL: bool>(x: &mut Words) {
    if DIAGONAL {
        round!(x, by_16, by_shifts::<12, 20>, by_8, by_shifts::<7, 25>, 0 5 10 15, 1 6 11 12);
        round!(x, by_16, by_shifts::<12, 20>, by_8, by_shifts::<7, 25>, 2 7 8 13, 3 4 9 14);
    } else {
        round!(x, by_16, by_shifts::<12, 20>, by_8, by_shifts::<7, 25>, 0 4 8 12, 1 5 9 13);
        round!(x, by_16, by_shifts::<12, 20>, by_8, by_shifts::<7, 25>, 2 6 10 14, 3 7 11 15);
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512vl")]
fn round_avx512<const DIAGONAL: bool>(x: &mut Words) {
    use _mm256_rol_epi32 as rol;
    if DIAGONAL {
        round!(
            x, rol::<16>, rol::<12>, rol::<8>, rol::<7>,
            0 5 10 15, 1 6 11 12, 2 7 8 13, 3 4 9 14
        );
    } else {
        round!(
            x, rol::<16>, rol::<12>, rol::<8>, rol::<7>,
            0 4 8 12, 1 5 9 13, 2 6 10 14, 3 7 11 15
        );
    }
}

/// Blocks of [`Few`], for which there is a layout with rows in the registers.
pub(crate) const FEW_BLOCKS: usize = 6;

/// Row `i` of two blocks in register `i`, one block in each lane.
type TwoBlocks = [__m256i; 4];

/// The four quarter rounds of every block, one step after the other for all pairs: the CPU issues
/// the oldest instructions first, and pair after pair the last one would fall behind.
macro_rules! rows_round {
    ($pairs:ident, $by_16:path, $by_12:path, $by_8:path, $by_7:path) => {
        rows_round!($pairs, 0 1 3, $by_16);
        rows_round!($pairs, 2 3 1, $by_12);
        rows_round!($pairs, 0 1 3, $by_8);
        rows_round!($pairs, 2 3 1, $by_7);
    };
    ($pairs:ident, $sum:literal $term:literal $other:literal, $rotate:path) => {
        for x in $pairs.iter_mut() {
            x[$sum] = _mm256_add_epi32(x[$sum], x[$term]);
        }
        for x in $pairs.iter_mut() {
            x[$other] = _mm256_xor_si256(x[$other], x[$sum]);
        }
        for x in $pairs.iter_mut() {
            x[$other] = $rotate(x[$other]);
        }
    };
}

#[inline]
#[target_feature(enable = "avx2")]
fn rows_round_avx2<const PAIRS: usize>(x: &mut [TwoBlocks; PAIRS]) {
    rows_round!(x, by_16, by_shifts::<12, 20>, by_8, by_shifts::<7, 25>);
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512vl")]
fn rows_round_avx512<const PAIRS: usize>(x: &mut [TwoBlocks; PAIRS]) {
    use _mm256_rol_epi32 as rol;
    rows_round!(x, rol::<16>, rol::<12>, rol::<8>, rol::<7>);
}

/// Moves the diagonals of the state into the columns: that of word 4 into the first one.
///
/// Row 1 stays. It is the last result of a round and the first operand of the next one, so a move
/// of it would make the chain of every round longer. The other three rows are ready earlier.
#[inline]
#[target_feature(enable = "avx2")]
fn diagonals_to_columns(x: &mut TwoBlocks) {
    // Each pair of bits, from the lowest, is the place that a word comes from.
    x[0] = _mm256_shuffle_epi32::<0b10_01_00_11>(x[0]);
    x[2] = _mm256_shuffle_epi32::<0b00_11_10_01>(x[2]);
    x[3] = _mm256_shuffle_epi32::<0b01_00_11_10>(x[3]);
}

/// The inverse of [`diagonals_to_columns`].
#[inline]
#[target_feature(enable = "avx2")]
fn columns_to_diagonals(x: &mut TwoBlocks) {
    x[0] = _mm256_shuffle_epi32::<0b00_11_10_01>(x[0]);
    x[2] = _mm256_shuffle_epi32::<0b10_01_00_11>(x[2]);
    x[3] = _mm256_shuffle_epi32::<0b01_00_11_10>(x[3]);
}

/// The rows of the blocks with these two counters, before the rounds.
///
/// Not from a [`State`](super::State): the last row would be written to it in pieces, and then the CPU can
/// load the whole row only when these have left the store queue.
#[inline]
#[target_feature(enable = "avx2")]
fn rows_input(key: &[u8; KEY_LEN], nonce: &[u8; NONCE_LEN], counters: [u32; 2]) -> TwoBlocks {
    let (halves, _) = key.as_chunks::<16>();
    let mut last = [0; 16];
    last[4..].copy_from_slice(nonce);
    let mut x = [_mm256_setzero_si256(); 4];
    for (x, row) in x
        .iter_mut()
        .zip([*b"expand 32-byte k", halves[0], halves[1], last])
    {
        let row = u128::from_le_bytes(row);
        *x = _mm256_broadcastsi128_si256(_mm_set_epi64x((row >> 64) as i64, row as i64));
    }
    let [first, second] = counters.map(u32::cast_signed);
    x[3] = _mm256_add_epi32(x[3], _mm256_setr_epi32(first, 0, 0, 0, second, 0, 0, 0));
    x
}

#[inline]
#[target_feature(enable = "avx2")]
fn rows_output(x: &TwoBlocks, out: &mut [[u8; BLOCK_LEN]; 2]) {
    let halves = [
        [
            _mm256_permute2x128_si256::<0x20>(x[0], x[1]),
            _mm256_permute2x128_si256::<0x20>(x[2], x[3]),
        ],
        [
            _mm256_permute2x128_si256::<0x31>(x[0], x[1]),
            _mm256_permute2x128_si256::<0x31>(x[2], x[3]),
        ],
    ];
    for (halves, block) in halves.iter().zip(out) {
        for (half, bytes) in halves.iter().zip(block.as_chunks_mut::<32>().0) {
            // SAFETY: `bytes` is 32 bytes to write; no alignment is required.
            unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast(), *half) };
        }
    }
}

/// Four words of each block: lane 0 of result `i` has them for block `i`, lane 1 for block `i + 4`.
#[inline]
#[target_feature(enable = "avx2")]
fn four_words(x: &[__m256i; 4]) -> [__m256i; 4] {
    let [a, b, c, d] = *x;
    let (ab01, ab23) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let (cd01, cd23) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    [
        _mm256_unpacklo_epi64(ab01, cd01),
        _mm256_unpackhi_epi64(ab01, cd01),
        _mm256_unpacklo_epi64(ab23, cd23),
        _mm256_unpackhi_epi64(ab23, cd23),
    ]
}

/// Writes the keystream to the blocks, or XORs it into them.
#[inline]
#[target_feature(enable = "avx2")]
fn output<const XOR: bool>(x: &Words, group: &mut Group) {
    for (half, x) in x.as_chunks::<8>().0.iter().enumerate() {
        let (quarters, _) = x.as_chunks::<4>();
        let (front, back) = (four_words(&quarters[0]), four_words(&quarters[1]));
        for i in 0..4 {
            let low = _mm256_permute2x128_si256::<0x20>(front[i], back[i]);
            let high = _mm256_permute2x128_si256::<0x31>(front[i], back[i]);
            for (block, mut value) in [(i, low), (i + 4, high)] {
                let bytes = &mut group[block].as_chunks_mut::<32>().0[half];
                // SAFETY: `bytes` is 32 bytes to read and write; no alignment is required.
                unsafe {
                    if XOR {
                        value = _mm256_xor_si256(value, _mm256_loadu_si256(bytes.as_ptr().cast()));
                    }
                    _mm256_storeu_si256(bytes.as_mut_ptr().cast(), value);
                }
            }
        }
    }
}

macro_rules! kernel {
    ($name:ident, $permission:ident, $features:literal, $round:ident, $rows_round:ident) => {
        mod $name {
            use super::*;

            impl Kernel<LANES> for $permission {
                const START: usize = LANES;

                #[inline]
                fn start(self, state: &mut State, block_0: &State, out: &mut Group) -> [u8; 32] {
                    // SAFETY: the value of `self` exists only where these features do. The
                    // same holds for the functions below.
                    unsafe { start(state, block_0, out) }
                }

                #[inline]
                fn stream(
                    self,
                    state: &mut State,
                    mac: &mut poly1305::State,
                    waiting: &[[u8; 16]],
                    out: &mut Group,
                ) {
                    // SAFETY: as in `start`.
                    unsafe { stream(state, mac, waiting, out) }
                }

                #[inline]
                fn xor(self, state: &mut State, groups: &mut [Group]) {
                    // SAFETY: as in `start`.
                    unsafe { xor(state, groups) }
                }

                #[inline]
                fn seal(
                    self,
                    state: &mut State,
                    mac: &mut poly1305::State,
                    waiting: &[[u8; 16]],
                    groups: &mut [Group],
                ) {
                    // SAFETY: as in `start`.
                    unsafe { seal(state, mac, waiting, groups) }
                }

                #[inline]
                fn open(self, state: &mut State, mac: &mut poly1305::State, groups: &mut [Group]) {
                    // SAFETY: as in `start`.
                    unsafe { open(state, mac, groups) }
                }
            }

            impl Few<FEW_BLOCKS> for $permission {
                #[inline]
                fn few(
                    self,
                    key: &[u8; KEY_LEN],
                    nonce: &[u8; NONCE_LEN],
                    counter: u32,
                    blocks: usize,
                    out: &mut [[u8; BLOCK_LEN]; FEW_BLOCKS],
                ) {
                    // SAFETY: the value of `self` exists only where these features do.
                    unsafe {
                        match blocks {
                            0..=2 => rows::<1>(key, nonce, counter, out),
                            3..=4 => rows::<2>(key, nonce, counter, out),
                            _ => rows::<3>(key, nonce, counter, out),
                        }
                    }
                }
            }

            /// [`Few::few`] for `PAIRS * 2` blocks.
            #[inline(never)]
            #[target_feature(enable = $features)]
            fn rows<const PAIRS: usize>(
                key: &[u8; KEY_LEN],
                nonce: &[u8; NONCE_LEN],
                counter: u32,
                out: &mut [[u8; BLOCK_LEN]; FEW_BLOCKS],
            ) {
                let mut start = [[_mm256_setzero_si256(); 4]; PAIRS];
                for (pair, start) in start.iter_mut().enumerate() {
                    // Block 0 is before the one with `counter`. The blocks that nobody wants may be
                    // beyond the last counter.
                    let second = counter.wrapping_add(2 * pair as u32);
                    let first = if pair == 0 { 0 } else { second.wrapping_sub(1) };
                    *start = rows_input(key, nonce, [first, second]);
                }
                let mut x = start;
                for _ in 0..ROUNDS / 2 {
                    $rows_round(&mut x);
                    for x in &mut x {
                        diagonals_to_columns(x);
                    }
                    $rows_round(&mut x);
                    for x in &mut x {
                        columns_to_diagonals(x);
                    }
                }
                for ((x, start), out) in x.iter_mut().zip(&start).zip(out.as_chunks_mut().0) {
                    for (x, start) in x.iter_mut().zip(start) {
                        *x = _mm256_add_epi32(*x, *start);
                    }
                    rows_output(x, out);
                }
            }

            /// The keystream of a group as words, and the counter after it.
            #[inline]
            #[target_feature(enable = $features)]
            fn keystream(state: &mut State, side: &mut impl Side) -> Words {
                let input = spread(state);
                state[12] = state[12].wrapping_add(LANES as u32);
                let mut x = input;
                for pair in 0..ROUNDS / 2 {
                    $round::<false>(&mut x);
                    side.round(2 * pair);
                    $round::<true>(&mut x);
                    side.round(2 * pair + 1);
                }
                for (word, start) in x.iter_mut().zip(&input) {
                    *word = _mm256_add_epi32(*word, *start);
                }
                x
            }

            #[inline(never)]
            #[target_feature(enable = $features)]
            fn start(state: &mut State, block_0: &State, out: &mut Group) -> [u8; 32] {
                let mut block_0 = ScalarBlock::new(*block_0);
                let x = keystream(state, &mut block_0);
                output::<false>(&x, out);
                block_0.first_half()
            }

            #[inline(never)]
            #[target_feature(enable = $features)]
            fn stream(
                state: &mut State,
                mac: &mut poly1305::State,
                waiting: &[[u8; 16]],
                out: &mut Group,
            ) {
                let mut side = Beside::<PER_ROUND>::new(mac, waiting);
                let x = keystream(state, &mut side);
                side.finish(mac);
                output::<false>(&x, out);
            }

            #[inline(never)]
            #[target_feature(enable = $features)]
            fn xor(state: &mut State, groups: &mut [Group]) {
                for group in groups {
                    let x = keystream(state, &mut Idle);
                    output::<true>(&x, group);
                }
            }

            #[inline(never)]
            #[target_feature(enable = $features)]
            fn seal<'a>(
                state: &mut State,
                mac: &mut poly1305::State,
                mut waiting: &'a [[u8; 16]],
                groups: &'a mut [Group],
            ) {
                for group in groups {
                    let mut side = Beside::<PER_ROUND>::new(mac, waiting);
                    let x = keystream(state, &mut side);
                    side.finish(mac);
                    output::<true>(&x, group);
                    waiting = group.as_flattened().as_chunks().0;
                }
            }

            #[inline(never)]
            #[target_feature(enable = $features)]
            fn open(state: &mut State, mac: &mut poly1305::State, groups: &mut [Group]) {
                for group in groups {
                    let mut side =
                        Beside::<PER_ROUND>::new(mac, group.as_flattened().as_chunks().0);
                    let x = keystream(state, &mut side);
                    side.finish(mac);
                    output::<true>(&x, group);
                }
            }
        }
    };
}

kernel!(avx2, Avx2, "avx2,bmi2", round_avx2, rows_round_avx2);
kernel!(
    avx512,
    Avx512Vl,
    "avx2,bmi2,avx512f,avx512vl",
    round_avx512,
    rows_round_avx512
);
