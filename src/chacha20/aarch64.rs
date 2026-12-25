//! ChaCha20 on NEON registers, four blocks to a group: register `i` holds word `i` of all four.
//!
//! In that layout a round is the same for all blocks and moves nothing between lanes; the words
//! come back into order at the end. An addition, an XOR and a rotation take two cycles each on the
//! cores that this is for, and the 16 registers of a group give enough independent work for two
//! vector units. A core with four can take two groups at once.
//!
//! With SVE2 one instruction, `XAR`, does an XOR and a rotation. It works on the NEON registers as
//! the low 128 bits of the SVE registers, whatever their length, so the rest of the code is the same.
//!
//! The instruction `XAR` of the SHA-3 extension rotates words of 64 bits. A word of the state that is there
//! twice, in both halves, is rotated right by it as well. That halves the blocks per register, which pays
//! for a few blocks on a core with four vector units: see `few_xar`.
//!
//! Between rounds the kernels run other work, a [`Side`], on the integer units.
//! `audit/chacha20-rfc.md` has the counts behind this.
//!
//! Constant time: additions, XORs, rotations by fixed distances and fixed permutations; addresses
//! and branches depend on lengths alone.

use core::arch::aarch64::{
    uint8x16_t, uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u8, veorq_u32, vld1q_u8, vld1q_u32,
    vqtbl1q_u8, vreinterpretq_u8_u32, vreinterpretq_u8_u64, vreinterpretq_u16_u32,
    vreinterpretq_u32_u8, vreinterpretq_u32_u16, vreinterpretq_u32_u64, vreinterpretq_u64_u32,
    vrev32q_u16, vshlq_n_u32, vsriq_n_u32, vst1q_u8, vtrn1q_u32, vzip1q_u32, vzip1q_u64,
    vzip2q_u32, vzip2q_u64,
};

#[cfg(not(rock_check_only_no_xar))]
use core::arch::aarch64::vxarq_u64;

use super::kernel::{Both, Few, Idle, Kernel, ROUNDS, ScalarBlock, Side};
use super::{BLOCK_LEN, KEY_LEN, NONCE_LEN, State, initial_state, portable};
use crate::poly1305::{self, Beside};

/// Word `i` of four blocks in register `i`.
type Words = [uint32x4_t; 16];

/// Blocks in one group of registers.
const LANES: usize = 4;

/// Blocks at a time with [`Neon`]. The cores of Apple have four vector units, enough for eight
/// blocks. Most others have two, busy with four blocks, and integer units for a fifth.
pub(crate) const NEON_BLOCKS: usize = if cfg!(rock_check_only_kernel = "neon5") {
    5
} else if cfg!(any(
    rock_check_only_kernel = "neon8",
    rock_check_only_kernel = "xar",
    target_vendor = "apple"
)) {
    8
} else {
    5
};

/// Permission to use NEON.
#[derive(Clone, Copy)]
pub(crate) struct Neon(());

/// Whether `XAR` of the SHA-3 extension is worth using where it exists. The cores of Apple execute four at
/// a time. A Neoverse N2 executes one, and has SVE2.
const PREFER_XAR: bool = cfg!(any(
    rock_check_only_kernel = "xar",
    all(
        target_vendor = "apple",
        not(any(
            rock_check_only_kernel = "neon5",
            rock_check_only_kernel = "neon8"
        ))
    )
));

/// Permission to use NEON and the SHA-3 extension.
#[derive(Clone, Copy)]
pub(crate) struct Xar(Neon);

/// Permission to use SVE2 and NEON.
#[derive(Clone, Copy)]
pub(crate) struct Sve2(());

impl Neon {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        crate::cpu::neon().then_some(Self(()))
    }
}

impl Xar {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        let neon = Neon::detect()?;
        (cfg!(rock_check_only_no_xar) || crate::cpu::sha3()).then_some(Self(neon))
    }

    #[inline]
    pub(crate) fn neon(self) -> Neon {
        self.0
    }
}

impl Sve2 {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        (crate::cpu::neon() && crate::cpu::sve2()).then_some(Self(()))
    }
}

/// The kernel for this CPU.
#[derive(Clone, Copy)]
pub(crate) enum Best {
    Sve2(Sve2),
    /// [`Neon`] with [`NEON_BLOCKS`] and [`Xar`] for a few.
    Xar(Xar),
    /// With [`NEON_BLOCKS`].
    Neon(Neon),
}

impl Best {
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        if let Some(sve2) = Sve2::detect() {
            return Some(Self::Sve2(sve2));
        }
        if PREFER_XAR && let Some(xar) = Xar::detect() {
            return Some(Self::Xar(xar));
        }
        Neon::detect().map(Self::Neon)
    }

    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Sve2(_) => "sve2",
            Self::Xar(_) => "xar",
            Self::Neon(_) if NEON_BLOCKS == 8 => "neon8",
            Self::Neon(_) => "neon5",
        }
    }
}

/// Blocks of [`Few`] for [`Neon`].
pub(crate) const FEW_BLOCKS: usize = 2;

/// On the integer units, because a round of four blocks has a chain of 28 cycles here, and one of a
/// single block 12.
impl Few<FEW_BLOCKS> for Neon {
    #[inline]
    fn few(
        self,
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counter: u32,
        _: usize,
        out: &mut [[u8; BLOCK_LEN]; FEW_BLOCKS],
    ) {
        let inputs = [0, counter].map(|counter| initial_state(key, counter, nonce));
        portable::two_blocks(&inputs, out);
    }
}

/// Blocks of [`Few`] for [`Xar`].
pub(crate) const XAR_BLOCKS: usize = 1 + LANES;

/// Always all of them, because fewer take as long.
impl Few<XAR_BLOCKS> for Xar {
    #[inline]
    fn few(
        self,
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counter: u32,
        _: usize,
        out: &mut [[u8; BLOCK_LEN]; XAR_BLOCKS],
    ) {
        let [block_0, state] = [0, counter].map(|counter| initial_state(key, counter, nonce));
        // SAFETY: the value of `self` exists only where NEON and the SHA-3 extension do.
        unsafe { few_xar(&block_0, &state, out) }
    }
}

/// None: with `XAR` the chain of four blocks has 16 cycles, and two blocks on the integer units take as long.
impl Few<0> for Sve2 {
    #[inline]
    fn few(
        self,
        _: &[u8; KEY_LEN],
        _: &[u8; NONCE_LEN],
        _: u32,
        _: usize,
        _: &mut [[u8; BLOCK_LEN]; 0],
    ) {
    }
}

/// The words of the four blocks from the counter in `state` on, before the rounds.
#[inline]
#[target_feature(enable = "neon")]
fn spread(state: &State) -> Words {
    let mut words = [vdupq_n_u32(0); 16];
    for (word, value) in words.iter_mut().zip(state) {
        *word = vdupq_n_u32(*value);
    }
    let steps = [0, 1, 2, 3];
    // SAFETY: `steps` is four readable words.
    words[12] = vaddq_u32(words[12], unsafe { vld1q_u32(steps.as_ptr()) });
    words
}

/// Rotates every word to the left by 16.
#[inline]
#[target_feature(enable = "neon")]
fn left_16(x: uint32x4_t) -> uint32x4_t {
    vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)))
}

/// Rotates every word to the left by 8: `bytes` says where each byte comes from.
#[inline]
#[target_feature(enable = "neon")]
fn left_8(x: uint32x4_t, bytes: uint8x16_t) -> uint32x4_t {
    vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), bytes))
}

/// Rotates every word to the left by `N`; `REST` is `32 - N`.
#[inline]
#[target_feature(enable = "neon")]
fn left<const N: i32, const REST: i32>(x: uint32x4_t) -> uint32x4_t {
    vsriq_n_u32::<REST>(vshlq_n_u32::<N>(x), x)
}

/// A round of the quarter rounds on the given words: the steps of all four side by side.
macro_rules! round_neon {
    ($x:ident, $bytes:ident, $($a:literal $b:literal $c:literal $d:literal),*) => {
        $(
            $x[$a] = vaddq_u32($x[$a], $x[$b]);
            $x[$d] = left_16(veorq_u32($x[$d], $x[$a]));
        )*
        $(
            $x[$c] = vaddq_u32($x[$c], $x[$d]);
            $x[$b] = left::<12, 20>(veorq_u32($x[$b], $x[$c]));
        )*
        $(
            $x[$a] = vaddq_u32($x[$a], $x[$b]);
            $x[$d] = left_8(veorq_u32($x[$d], $x[$a]), $bytes);
        )*
        $(
            $x[$c] = vaddq_u32($x[$c], $x[$d]);
            $x[$b] = left::<7, 25>(veorq_u32($x[$b], $x[$c]));
        )*
    };
}

/// `x += y` for the words `x` and `y`, by number.
macro_rules! add {
    ($x:literal, $y:literal) => {
        concat!("add v", $x, ".4s, v", $x, ".4s, v", $y, ".4s")
    };
}

/// `x = (x ^ y) >>> n`. The instruction rotates to the right.
macro_rules! xar {
    ($x:literal, $y:literal, $n:literal) => {
        concat!("xar z", $x, ".s, z", $x, ".s, z", $y, ".s, #", $n)
    };
}

/// A round of the quarter rounds on the given words: the steps of all four side by side.
macro_rules! round_sve2 {
    ($words:ident, $($a:literal $b:literal $c:literal $d:literal),*) => {
        // SAFETY: `XAR` is an SVE2 instruction, and only a value of `Sve2` leads here. The block
        // changes nothing but its operands. `XAR` also writes the bits of the registers above
        // 128, which no code in this program can expect to keep: any NEON instruction zeroes them.
        unsafe {
            core::arch::asm!(
                ".arch_extension sve2",
                $(add!($a, $b),)*
                $(xar!($d, $a, 16),)*
                $(add!($c, $d),)*
                $(xar!($b, $c, 20),)*
                $(add!($a, $b),)*
                $(xar!($d, $a, 24),)*
                $(add!($c, $d),)*
                $(xar!($b, $c, 25),)*
                inout("v0") $words[0], inout("v1") $words[1],
                inout("v2") $words[2], inout("v3") $words[3],
                inout("v4") $words[4], inout("v5") $words[5],
                inout("v6") $words[6], inout("v7") $words[7],
                inout("v8") $words[8], inout("v9") $words[9],
                inout("v10") $words[10], inout("v11") $words[11],
                inout("v12") $words[12], inout("v13") $words[13],
                inout("v14") $words[14], inout("v15") $words[15],
                options(pure, nomem, nostack, preserves_flags),
            );
        }
    };
}

/// A column round, or a diagonal round if `DIAGONAL`.
#[inline]
#[target_feature(enable = "neon")]
fn round<const XAR: bool, const DIAGONAL: bool>(x: &mut Words, bytes: uint8x16_t) {
    match (XAR, DIAGONAL) {
        (false, false) => {
            round_neon!(x, bytes, 0 4 8 12, 1 5 9 13, 2 6 10 14, 3 7 11 15);
        }
        (false, true) => {
            round_neon!(x, bytes, 0 5 10 15, 1 6 11 12, 2 7 8 13, 3 4 9 14);
        }
        (true, false) => {
            round_sve2!(x, 0 4 8 12, 1 5 9 13, 2 6 10 14, 3 7 11 15);
        }
        (true, true) => {
            round_sve2!(x, 0 5 10 15, 1 6 11 12, 2 7 8 13, 3 4 9 14);
        }
    }
}

/// `(x ^ y) >>> N` for words that are twice in their 64 bits.
#[cfg(not(rock_check_only_no_xar))]
#[inline]
#[target_feature(enable = "neon,sha3")]
fn xor_right<const N: i32>(x: uint32x4_t, y: uint32x4_t) -> uint32x4_t {
    let rotated = vxarq_u64::<N>(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y));
    vreinterpretq_u32_u64(rotated)
}

/// The same for Valgrind, which does not know `XAR`: see `src/cpu.rs`.
#[cfg(rock_check_only_no_xar)]
#[inline]
#[target_feature(enable = "neon")]
fn xor_right<const N: i32>(x: uint32x4_t, y: uint32x4_t) -> uint32x4_t {
    use core::arch::aarch64::{vdupq_n_s64, vorrq_u64, vshlq_u64};
    let word = vreinterpretq_u64_u32(veorq_u32(x, y));
    // A negative distance shifts to the right.
    let right = vshlq_u64(word, vdupq_n_s64(-i64::from(N)));
    let left = vshlq_u64(word, vdupq_n_s64(64 - i64::from(N)));
    vreinterpretq_u32_u64(vorrq_u64(right, left))
}

/// A round of the quarter rounds on the given words: the steps of all four side by side.
macro_rules! round_xar {
    ($x:ident, $($a:literal $b:literal $c:literal $d:literal),*) => {
        $(
            $x[$a] = vaddq_u32($x[$a], $x[$b]);
            $x[$d] = xor_right::<16>($x[$d], $x[$a]);
        )*
        $(
            $x[$c] = vaddq_u32($x[$c], $x[$d]);
            $x[$b] = xor_right::<20>($x[$b], $x[$c]);
        )*
        $(
            $x[$a] = vaddq_u32($x[$a], $x[$b]);
            $x[$d] = xor_right::<24>($x[$d], $x[$a]);
        )*
        $(
            $x[$c] = vaddq_u32($x[$c], $x[$d]);
            $x[$b] = xor_right::<25>($x[$b], $x[$c]);
        )*
    };
}

/// The block for `block_0` on the integer units, and the four from the counter in `state` on, two in every 16
/// registers: each word of a block twice, side by side. A round has a chain of 16 cycles instead of
/// 28. The states fill all 32 registers, and the compiler moves some of the words through the stack.
#[inline(never)]
#[cfg_attr(not(rock_check_only_no_xar), target_feature(enable = "neon,sha3"))]
#[cfg_attr(rock_check_only_no_xar, target_feature(enable = "neon"))]
fn few_xar(block_0: &State, state: &State, out: &mut [[u8; BLOCK_LEN]; XAR_BLOCKS]) {
    let mut scalar = ScalarBlock::new(*block_0);
    let mut input = [[vdupq_n_u32(0); 16]; LANES / 2];
    for (words, steps) in input.iter_mut().zip([[0, 0, 1, 1], [2, 2, 3, 3]]) {
        for (word, value) in words.iter_mut().zip(state) {
            *word = vdupq_n_u32(*value);
        }
        // SAFETY: `steps` is four readable words.
        words[12] = vaddq_u32(words[12], unsafe { vld1q_u32(steps.as_ptr()) });
    }
    let mut x = input;
    for pair in 0..ROUNDS / 2 {
        for x in &mut x {
            round_xar!(x, 0 4 8 12, 1 5 9 13, 2 6 10 14, 3 7 11 15);
        }
        scalar.round(2 * pair);
        for x in &mut x {
            round_xar!(x, 0 5 10 15, 1 6 11 12, 2 7 8 13, 3 4 9 14);
        }
        scalar.round(2 * pair + 1);
    }

    let [first, later @ ..] = out;
    scalar.output::<false>(first);
    for ((x, input), blocks) in x.iter_mut().zip(&input).zip(later.as_chunks_mut::<2>().0) {
        for (word, start) in x.iter_mut().zip(input) {
            *word = vaddq_u32(*word, *start);
        }
        let [block_a, block_b] = blocks;
        for (row, words) in x.as_chunks::<4>().0.iter().enumerate() {
            // Two words of both blocks, then the other two.
            let (low, high) = (
                vtrn1q_u32(words[0], words[1]),
                vtrn1q_u32(words[2], words[3]),
            );
            store(low_halves(low, high), &mut block_a.as_chunks_mut().0[row]);
            store(high_halves(low, high), &mut block_b.as_chunks_mut().0[row]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn store(row: uint32x4_t, bytes: &mut [u8; 16]) {
    // SAFETY: `bytes` is 16 bytes to write; no alignment is required.
    unsafe { vst1q_u8(bytes.as_mut_ptr(), vreinterpretq_u8_u32(row)) }
}

/// The keystream of `GROUPS * 4` blocks as words, and the counter after them.
#[inline]
#[target_feature(enable = "neon")]
fn groups<const GROUPS: usize, const XAR: bool>(
    state: &mut State,
    side: &mut impl Side,
) -> [Words; GROUPS] {
    let mut input = [spread(state); GROUPS];
    for (step, input) in input.iter_mut().enumerate() {
        input[12] = vaddq_u32(input[12], vdupq_n_u32((step * LANES) as u32));
    }
    state[12] = state[12].wrapping_add((GROUPS * LANES) as u32);
    let bytes: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
    // SAFETY: `bytes` is 16 readable bytes.
    let bytes = unsafe { vld1q_u8(bytes.as_ptr()) };
    let mut x = input;
    for pair in 0..ROUNDS / 2 {
        for x in &mut x {
            round::<XAR, false>(x, bytes);
        }
        side.round(2 * pair);
        for x in &mut x {
            round::<XAR, true>(x, bytes);
        }
        side.round(2 * pair + 1);
    }
    for (x, input) in x.iter_mut().zip(&input) {
        for (word, start) in x.iter_mut().zip(input) {
            *word = vaddq_u32(*word, *start);
        }
    }
    x
}

/// The four blocks, each as four rows of 16 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn rows(x: &Words) -> [[uint32x4_t; 4]; LANES] {
    let mut blocks = [[vdupq_n_u32(0); 4]; LANES];
    for row in 0..4 {
        let [a, b, c, d] = [x[4 * row], x[4 * row + 1], x[4 * row + 2], x[4 * row + 3]];
        // Words 0 and 1 of the blocks 0 and 1, then of the blocks 2 and 3; the same for 2 and 3.
        let (ab01, ab23) = (vzip1q_u32(a, b), vzip2q_u32(a, b));
        let (cd01, cd23) = (vzip1q_u32(c, d), vzip2q_u32(c, d));
        blocks[0][row] = low_halves(ab01, cd01);
        blocks[1][row] = high_halves(ab01, cd01);
        blocks[2][row] = low_halves(ab23, cd23);
        blocks[3][row] = high_halves(ab23, cd23);
    }
    blocks
}

#[inline]
#[target_feature(enable = "neon")]
fn low_halves(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    let pair = vzip1q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b));
    vreinterpretq_u32_u8(vreinterpretq_u8_u64(pair))
}

#[inline]
#[target_feature(enable = "neon")]
fn high_halves(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    let pair = vzip2q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b));
    vreinterpretq_u32_u8(vreinterpretq_u8_u64(pair))
}

/// Writes the keystream to the blocks, or XORs it into them. `extra` is for the block after `x`.
#[inline]
#[target_feature(enable = "neon")]
fn output<const XOR: bool>(
    x: &[Words],
    extra: Option<ScalarBlock>,
    blocks: &mut [[u8; BLOCK_LEN]],
) {
    if let (Some(extra), Some(block)) = (extra, blocks.get_mut(x.len() * LANES)) {
        extra.output::<XOR>(block);
    }
    for (x, blocks) in x.iter().zip(blocks.as_chunks_mut::<LANES>().0) {
        for (rows, block) in rows(x).iter().zip(blocks) {
            for (row, bytes) in rows.iter().zip(block.as_chunks_mut::<16>().0) {
                let mut row = vreinterpretq_u8_u32(*row);
                // SAFETY: `bytes` is 16 bytes to read and write; no alignment is required.
                unsafe {
                    if XOR {
                        row = veorq_u8(row, vld1q_u8(bytes.as_ptr()));
                    }
                    vst1q_u8(bytes.as_mut_ptr(), row);
                }
            }
        }
    }
}

/// [`groups`] and, if `EXTRA`, one more block after them, computed on the integer units.
#[inline]
#[target_feature(enable = "neon")]
fn keystream<const GROUPS: usize, const XAR: bool, const EXTRA: bool>(
    state: &mut State,
    side: &mut impl Side,
) -> ([Words; GROUPS], Option<ScalarBlock>) {
    if !EXTRA {
        return (groups::<GROUPS, XAR>(state, side), None);
    }
    let mut input = *state;
    input[12] = input[12].wrapping_add((GROUPS * LANES) as u32);
    let mut extra = ScalarBlock::new(input);
    let x = groups::<GROUPS, XAR>(state, &mut Both(&mut extra, side));
    state[12] = state[12].wrapping_add(1);
    (x, Some(extra))
}

macro_rules! kernel {
    ($name:ident, $permission:ident, $groups:literal, $xar:literal, $extra:literal) => {
        mod $name {
            use super::*;

            const START: usize = $groups * LANES;
            const N: usize = START + $extra as usize;
            type Group = [[u8; BLOCK_LEN]; N];

            /// Blocks of the authenticator after each round, four for a block of the group.
            const PER_ROUND: usize = (4 * N).div_ceil(ROUNDS);

            impl Kernel<N> for $permission {
                const START: usize = START;

                #[inline]
                fn start(self, state: &mut State, block_0: &State, out: &mut Group) -> [u8; 32] {
                    // SAFETY: the value of `self` exists only where NEON does. The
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

            #[inline(never)]
            #[target_feature(enable = "neon")]
            fn start(state: &mut State, block_0: &State, out: &mut Group) -> [u8; 32] {
                let mut block_0 = ScalarBlock::new(*block_0);
                let x = super::groups::<$groups, $xar>(state, &mut block_0);
                output::<false>(&x, None, out);
                block_0.first_half()
            }

            #[inline(never)]
            #[target_feature(enable = "neon")]
            fn stream(
                state: &mut State,
                mac: &mut poly1305::State,
                waiting: &[[u8; 16]],
                out: &mut Group,
            ) {
                let mut side = Beside::<PER_ROUND>::new(mac, waiting);
                let (x, extra) = keystream::<$groups, $xar, $extra>(state, &mut side);
                side.finish(mac);
                output::<false>(&x, extra, out);
            }

            #[inline(never)]
            #[target_feature(enable = "neon")]
            fn xor(state: &mut State, groups: &mut [Group]) {
                for group in groups {
                    let (x, extra) = keystream::<$groups, $xar, $extra>(state, &mut Idle);
                    output::<true>(&x, extra, group);
                }
            }

            #[inline(never)]
            #[target_feature(enable = "neon")]
            fn seal<'a>(
                state: &mut State,
                mac: &mut poly1305::State,
                mut waiting: &'a [[u8; 16]],
                groups: &'a mut [Group],
            ) {
                for group in groups {
                    let mut side = Beside::<PER_ROUND>::new(mac, waiting);
                    let (x, extra) = keystream::<$groups, $xar, $extra>(state, &mut side);
                    side.finish(mac);
                    output::<true>(&x, extra, group);
                    waiting = group.as_flattened().as_chunks().0;
                }
            }

            #[inline(never)]
            #[target_feature(enable = "neon")]
            fn open(state: &mut State, mac: &mut poly1305::State, groups: &mut [Group]) {
                for group in groups {
                    let mut side =
                        Beside::<PER_ROUND>::new(mac, group.as_flattened().as_chunks().0);
                    let (x, extra) = keystream::<$groups, $xar, $extra>(state, &mut side);
                    side.finish(mac);
                    output::<true>(&x, extra, group);
                }
            }
        }
    };
}

kernel!(four, Neon, 1, false, false);
kernel!(five, Neon, 1, false, true);
kernel!(eight, Neon, 2, false, false);
kernel!(four_sve2, Sve2, 1, true, false);
