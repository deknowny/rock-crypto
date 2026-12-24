//! ChaCha20 with a register per state word: four blocks in NEON registers, alone or with one or
//! two more in general registers, and eight blocks in two sets of NEON registers.

use core::arch::aarch64::{
    uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u8, veorq_u32, vld1q_u8, vld1q_u32, vqtbl1q_u8,
    vreinterpretq_u8_u32, vreinterpretq_u16_u32, vreinterpretq_u32_u8, vreinterpretq_u32_u16,
    vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrev32q_u16, vst1q_u8, vtrn1q_u32, vtrn1q_u64,
    vtrn2q_u32, vtrn2q_u64,
};

/// Shifts by immediates as two instructions: LLVM turns the shift-and-insert intrinsic into a
/// shift-and-accumulate, which has a longer latency on some cores.
macro_rules! rotate {
    ($name:ident, $left:literal, $right:literal) => {
        #[inline]
        #[target_feature(enable = "neon")]
        pub(super) fn $name(a: uint32x4_t) -> uint32x4_t {
            let out: uint32x4_t;
            // SAFETY: register-only NEON instructions; the output is declared.
            unsafe {
                core::arch::asm!(
                    "shl {out:v}.4s, {a:v}.4s, #{left}",
                    "sri {out:v}.4s, {a:v}.4s, #{right}",
                    out = out(vreg) out,
                    a = in(vreg) a,
                    left = const $left,
                    right = const $right,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            out
        }
    };
}

/// One NEON register.
mod q {
    use super::*;

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn splat(word: u32) -> uint32x4_t {
        vdupq_n_u32(word)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn load(words: &[u32; 4]) -> uint32x4_t {
        // SAFETY: four readable words.
        unsafe { vld1q_u32(words.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn add(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        vaddq_u32(a, b)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn xor(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        veorq_u32(a, b)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn rotl16(a: uint32x4_t) -> uint32x4_t {
        vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(a)))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn rotl8(a: uint32x4_t) -> uint32x4_t {
        const INDICES: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
        // SAFETY: `INDICES` is 16 readable bytes.
        let indices = unsafe { vld1q_u8(INDICES.as_ptr()) };
        vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(a), indices))
    }

    rotate!(rotl12, 12, 20);
    rotate!(rotl7, 7, 25);

    /// Adds the start of the state, transposes, and XORs into four blocks.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn xor_blocks(
        group: &mut [u8; 256],
        x: &[uint32x4_t; 16],
        initial: &[uint32x4_t; 16],
    ) {
        let rows = x.as_chunks::<4>().0.iter().zip(initial.as_chunks::<4>().0);
        for (row, (words, start)) in rows.enumerate() {
            let a = add(words[0], start[0]);
            let b = add(words[1], start[1]);
            let c = add(words[2], start[2]);
            let d = add(words[3], start[3]);
            let ab_even = vreinterpretq_u64_u32(vtrn1q_u32(a, b));
            let ab_odd = vreinterpretq_u64_u32(vtrn2q_u32(a, b));
            let cd_even = vreinterpretq_u64_u32(vtrn1q_u32(c, d));
            let cd_odd = vreinterpretq_u64_u32(vtrn2q_u32(c, d));
            let blocks = [
                vtrn1q_u64(ab_even, cd_even),
                vtrn1q_u64(ab_odd, cd_odd),
                vtrn2q_u64(ab_even, cd_even),
                vtrn2q_u64(ab_odd, cd_odd),
            ];
            for (index, keystream) in blocks.into_iter().enumerate() {
                let bytes = &mut group.as_chunks_mut::<16>().0[4 * index + row];
                let keystream = vreinterpretq_u8_u32(vreinterpretq_u32_u64(keystream));
                // SAFETY: `bytes` is 16 readable and writable bytes.
                unsafe {
                    vst1q_u8(
                        bytes.as_mut_ptr(),
                        veorq_u8(vld1q_u8(bytes.as_ptr()), keystream),
                    )
                };
            }
        }
    }
}

/// One block in general registers. The rotation is `asm!`, or LLVM puts the four quarter rounds
/// of a round into a vector register.
mod w {
    macro_rules! rotate {
        ($name:ident, $right:literal) => {
            #[inline(always)]
            pub(super) fn $name(a: u32) -> u32 {
                let out: u32;
                // SAFETY: one instruction on general registers; the output is declared.
                unsafe {
                    core::arch::asm!(
                        "ror {out:w}, {a:w}, #{right}",
                        out = lateout(reg) out,
                        a = in(reg) a,
                        right = const $right,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                out
            }
        };
    }

    #[inline(always)]
    pub(super) fn splat(word: u32) -> u32 {
        word
    }

    #[inline(always)]
    pub(super) fn add(a: u32, b: u32) -> u32 {
        a.wrapping_add(b)
    }

    #[inline(always)]
    pub(super) fn xor(a: u32, b: u32) -> u32 {
        a ^ b
    }

    rotate!(rotl16, 16);
    rotate!(rotl12, 20);
    rotate!(rotl8, 24);
    rotate!(rotl7, 25);

    #[inline(always)]
    pub(super) fn xor_block(block: &mut [u8; 64], x: &[u32; 16], initial: &[u32; 16]) {
        for (index, bytes) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let low = x[2 * index].wrapping_add(initial[2 * index]);
            let high = x[2 * index + 1].wrapping_add(initial[2 * index + 1]);
            let keystream = u64::from(low) | u64::from(high) << 32;
            *bytes = (u64::from_le_bytes(*bytes) ^ keystream).to_le_bytes();
        }
    }
}

/// Four blocks.
pub(crate) mod four {
    use super::q::{add, load, rotl7, rotl8, rotl12, rotl16, splat, xor, xor_blocks as xor_group};
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Mac;
    use core::arch::aarch64::uint32x4_t as Word;

    pub(crate) const LANES: usize = 4;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    double_round!("neon");
    kernels!("neon");
}

/// Four quarter rounds side by side for [`xar`]. `XAR` (SVE2) XORs and rotates the 32-bit lanes to
/// the right in one instruction.
macro_rules! quarters {
    ($([$a:literal, $b:literal, $c:literal, $d:literal]),*) => {
        concat!(
            $("add v", $a, ".4s, v", $a, ".4s, v", $b, ".4s\n",)*
            $("xar z", $d, ".s, z", $d, ".s, z", $a, ".s, #16\n",)*
            $("add v", $c, ".4s, v", $c, ".4s, v", $d, ".4s\n",)*
            $("xar z", $b, ".s, z", $b, ".s, z", $c, ".s, #20\n",)*
            $("add v", $a, ".4s, v", $a, ".4s, v", $b, ".4s\n",)*
            $("xar z", $d, ".s, z", $d, ".s, z", $a, ".s, #24\n",)*
            $("add v", $c, ".4s, v", $c, ".4s, v", $d, ".4s\n",)*
            $("xar z", $b, ".s, z", $b, ".s, z", $c, ".s, #25\n",)*
        )
    };
}

/// Four blocks with the `XAR` instruction of SVE2 on the low 128 bits of its registers, which are
/// the NEON registers. The vector length does not matter: what is above them is not used.
pub(crate) mod xar {
    use super::q::{add, load, splat, xor_blocks as xor_group};
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Mac;
    use core::arch::aarch64::uint32x4_t as Word;

    pub(crate) const LANES: usize = 4;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    #[inline]
    #[target_feature(enable = "neon,sve2")]
    fn double_round(x: &mut [Word; 16]) {
        // SAFETY: register-only instructions of the enabled features; all operands are declared.
        unsafe {
            core::arch::asm!(
                quarters!([0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]),
                quarters!([0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]),
                inout("v0") x[0], inout("v1") x[1], inout("v2") x[2], inout("v3") x[3],
                inout("v4") x[4], inout("v5") x[5], inout("v6") x[6], inout("v7") x[7],
                inout("v8") x[8], inout("v9") x[9], inout("v10") x[10], inout("v11") x[11],
                inout("v12") x[12], inout("v13") x[13], inout("v14") x[14], inout("v15") x[15],
                options(pure, nomem, nostack, preserves_flags),
            );
        }
    }

    kernels!("neon,sve2");
}

/// Defines operations on a word made of several registers, a part after the other: `parts` lists
/// the fields and the modules for them.
macro_rules! operations {
    ($parts:tt unary $($name:ident)*) => { $(operation!($parts unary $name);)* };
    ($parts:tt binary $($name:ident)*) => { $(operation!($parts binary $name);)* };
}

macro_rules! operation {
    ([$($part:tt $of:ident),*] unary $name:ident) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn $name(a: Word) -> Word {
            ($($of::$name(a.$part)),*)
        }
    };
    ([$($part:tt $of:ident),*] binary $name:ident) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn $name(a: Word, b: Word) -> Word {
            ($($of::$name(a.$part, b.$part)),*)
        }
    };
    ([$($part:tt $of:ident),*] splat) => {
        #[inline]
        #[target_feature(enable = "neon")]
        fn splat(word: u32) -> Word {
            ($($of::splat(word)),*)
        }
    };
}

/// Four blocks in NEON and one in general registers.
pub(crate) mod five {
    use super::{q, w};
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Mac;
    use core::arch::aarch64::uint32x4_t;

    type Word = (uint32x4_t, u32);
    pub(crate) const LANES: usize = 5;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    operations!([0 q, 1 w] unary rotl16 rotl12 rotl8 rotl7);
    operations!([0 q, 1 w] binary add xor);
    operation!([0 q, 1 w] splat);

    #[inline]
    #[target_feature(enable = "neon")]
    fn load(words: &[u32; 5]) -> Word {
        (q::load(&[words[0], words[1], words[2], words[3]]), words[4])
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn xor_group(group: &mut [u8; GROUP_LEN], x: &[Word; 16], initial: &[Word; 16]) {
        let (wide, narrow) = group.split_first_chunk_mut::<256>().expect("320 bytes");
        q::xor_blocks(wide, &x.map(|word| word.0), &initial.map(|word| word.0));
        let narrow = narrow.first_chunk_mut::<64>().expect("64 bytes");
        w::xor_block(narrow, &x.map(|word| word.1), &initial.map(|word| word.1));
    }

    double_round!("neon");
    kernels!("neon");
}

/// Four blocks in NEON and two in general registers.
pub(crate) mod six {
    use super::{q, w};
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Mac;
    use core::arch::aarch64::uint32x4_t;

    type Word = (uint32x4_t, u32, u32);
    pub(crate) const LANES: usize = 6;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    operations!([0 q, 1 w, 2 w] unary rotl16 rotl12 rotl8 rotl7);
    operations!([0 q, 1 w, 2 w] binary add xor);
    operation!([0 q, 1 w, 2 w] splat);

    #[inline]
    #[target_feature(enable = "neon")]
    fn load(words: &[u32; 6]) -> Word {
        (
            q::load(&[words[0], words[1], words[2], words[3]]),
            words[4],
            words[5],
        )
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn xor_group(group: &mut [u8; GROUP_LEN], x: &[Word; 16], initial: &[Word; 16]) {
        let (wide, narrow) = group.split_first_chunk_mut::<256>().expect("384 bytes");
        q::xor_blocks(wide, &x.map(|word| word.0), &initial.map(|word| word.0));
        let [first, second] = narrow.as_chunks_mut::<64>().0 else {
            unreachable!("128 bytes")
        };
        w::xor_block(first, &x.map(|word| word.1), &initial.map(|word| word.1));
        w::xor_block(second, &x.map(|word| word.2), &initial.map(|word| word.2));
    }

    double_round!("neon");
    kernels!("neon");
}

/// Eight blocks in two sets of NEON registers.
pub(crate) mod eight {
    use super::q;
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Mac;
    use core::arch::aarch64::uint32x4_t;

    type Word = (uint32x4_t, uint32x4_t);
    pub(crate) const LANES: usize = 8;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    operations!([0 q, 1 q] unary rotl16 rotl12 rotl8 rotl7);
    operations!([0 q, 1 q] binary add xor);
    operation!([0 q, 1 q] splat);

    #[inline]
    #[target_feature(enable = "neon")]
    fn load(words: &[u32; 8]) -> Word {
        let [low, high] = words.as_chunks::<4>().0 else {
            unreachable!("eight words")
        };
        (q::load(low), q::load(high))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn xor_group(group: &mut [u8; GROUP_LEN], x: &[Word; 16], initial: &[Word; 16]) {
        let [low, high] = group.as_chunks_mut::<256>().0 else {
            unreachable!("512 bytes")
        };
        q::xor_blocks(low, &x.map(|word| word.0), &initial.map(|word| word.0));
        q::xor_blocks(high, &x.map(|word| word.1), &initial.map(|word| word.1));
    }

    double_round!("neon");
    kernels!("neon");
}

/// Two blocks in general registers, for messages of one block.
pub(crate) mod two {
    use super::w;
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Mac;

    type Word = (u32, u32);
    pub(crate) const LANES: usize = 2;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    operations!([0 w, 1 w] unary rotl16 rotl12 rotl8 rotl7);
    operations!([0 w, 1 w] binary add xor);
    operation!([0 w, 1 w] splat);

    #[inline(always)]
    fn load(words: &[u32; 2]) -> Word {
        (words[0], words[1])
    }

    #[inline(always)]
    fn xor_group(group: &mut [u8; GROUP_LEN], x: &[Word; 16], initial: &[Word; 16]) {
        let [first, second] = group.as_chunks_mut::<64>().0 else {
            unreachable!("128 bytes")
        };
        w::xor_block(first, &x.map(|word| word.0), &initial.map(|word| word.0));
        w::xor_block(second, &x.map(|word| word.1), &initial.map(|word| word.1));
    }

    double_round!("neon");
    kernels!("neon");
}
