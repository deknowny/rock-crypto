//! ChaCha20 with a register per state word: eight blocks in YMM registers with AVX2 or, with its
//! rotation and 32 registers, AVX-512VL, and 16 blocks in ZMM registers. Four blocks in rows.

use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_loadu_si128, _mm256_add_epi32, _mm256_broadcastsi128_si256,
    _mm256_loadu_si256, _mm256_or_si256, _mm256_permute2x128_si256, _mm256_rol_epi32,
    _mm256_set1_epi32, _mm256_setr_epi32, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_unpackhi_epi32,
    _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm256_xor_si256,
    _mm512_add_epi32, _mm512_loadu_si512, _mm512_rol_epi32, _mm512_set1_epi32,
    _mm512_shuffle_i32x4, _mm512_storeu_si512, _mm512_unpackhi_epi32, _mm512_unpackhi_epi64,
    _mm512_unpacklo_epi32, _mm512_unpacklo_epi64, _mm512_xor_si512,
};

/// YMM registers, without the rotations.
mod y {
    use super::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn splat(word: u32) -> __m256i {
        _mm256_set1_epi32(word as i32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn load(words: &[u32; 8]) -> __m256i {
        // SAFETY: 32 readable bytes; the unaligned form has no other requirement.
        unsafe { _mm256_loadu_si256(words.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn add(a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi32(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn xor(a: __m256i, b: __m256i) -> __m256i {
        _mm256_xor_si256(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn xor_group(group: &mut [u8; 512], x: &[__m256i; 16], initial: &[__m256i; 16]) {
        for half in 0..2 {
            let w: [__m256i; 8] =
                core::array::from_fn(|i| add(x[8 * half + i], initial[8 * half + i]));
            // Transpose 8 words of 8 blocks: 32-bit, 64-bit, then 128-bit pieces.
            let ab = [
                _mm256_unpacklo_epi32(w[0], w[1]),
                _mm256_unpackhi_epi32(w[0], w[1]),
            ];
            let cd = [
                _mm256_unpacklo_epi32(w[2], w[3]),
                _mm256_unpackhi_epi32(w[2], w[3]),
            ];
            let ef = [
                _mm256_unpacklo_epi32(w[4], w[5]),
                _mm256_unpackhi_epi32(w[4], w[5]),
            ];
            let gh = [
                _mm256_unpacklo_epi32(w[6], w[7]),
                _mm256_unpackhi_epi32(w[6], w[7]),
            ];
            // `low[i]` holds words 0..4 of blocks i and i + 4, `high[i]` words 4..8.
            let low = [
                _mm256_unpacklo_epi64(ab[0], cd[0]),
                _mm256_unpackhi_epi64(ab[0], cd[0]),
                _mm256_unpacklo_epi64(ab[1], cd[1]),
                _mm256_unpackhi_epi64(ab[1], cd[1]),
            ];
            let high = [
                _mm256_unpacklo_epi64(ef[0], gh[0]),
                _mm256_unpackhi_epi64(ef[0], gh[0]),
                _mm256_unpacklo_epi64(ef[1], gh[1]),
                _mm256_unpackhi_epi64(ef[1], gh[1]),
            ];
            let halves = group.as_chunks_mut::<32>().0;
            for i in 0..4 {
                let first = _mm256_permute2x128_si256::<0x20>(low[i], high[i]);
                let second = _mm256_permute2x128_si256::<0x31>(low[i], high[i]);
                xor_into(&mut halves[2 * i + half], first);
                xor_into(&mut halves[2 * (i + 4) + half], second);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn xor_into(bytes: &mut [u8; 32], keystream: __m256i) {
        let pointer = bytes.as_mut_ptr().cast::<__m256i>();
        // SAFETY: `bytes` is 32 readable and writable bytes; the unaligned forms
        // have no alignment requirement.
        unsafe { _mm256_storeu_si256(pointer, xor(_mm256_loadu_si256(pointer), keystream)) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn both_halves(bytes: &[u8; 16]) -> __m256i {
        // SAFETY: `bytes` is 16 readable bytes; the unaligned form has no other requirement.
        _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) })
    }
}

/// Four blocks in about the time of a single one: each register holds a row of the state of two
/// blocks, and the two pairs of blocks run side by side.
macro_rules! rows {
    ($features:tt) => {
        /// XORs the keystream blocks with the given counters into `blocks`.
        #[target_feature(enable = $features)]
        pub(crate) fn four_blocks(
            key: &[u8; KEY_LEN],
            nonce: &[u8; NONCE_LEN],
            counters: &[u32; 4],
            blocks: &mut [u8; 256],
        ) {
            let [key_low, key_high] = key.as_chunks::<16>().0 else {
                unreachable!("the key has 32 bytes")
            };
            let mut last = [0u8; 16];
            last[4..].copy_from_slice(nonce);
            let last = both_halves(&last);
            let start = [
                both_halves(b"expand 32-byte k"),
                both_halves(key_low),
                both_halves(key_high),
            ];
            let [first, second, third, fourth] = counters.map(|counter| counter as i32);
            let counters = [
                add(last, _mm256_setr_epi32(first, 0, 0, 0, second, 0, 0, 0)),
                add(last, _mm256_setr_epi32(third, 0, 0, 0, fourth, 0, 0, 0)),
            ];
            // Each row in a variable of its own so that it stays in a register.
            let (mut a, mut b, mut c, mut d) = (start[0], start[1], start[2], counters[0]);
            let (mut e, mut f, mut g, mut h) = (start[0], start[1], start[2], counters[1]);
            macro_rules! quarter_rounds {
                () => {
                    (a, e) = (add(a, b), add(e, f));
                    (d, h) = (rotl16(xor(d, a)), rotl16(xor(h, e)));
                    (c, g) = (add(c, d), add(g, h));
                    (b, f) = (rotl12(xor(b, c)), rotl12(xor(f, g)));
                    (a, e) = (add(a, b), add(e, f));
                    (d, h) = (rotl8(xor(d, a)), rotl8(xor(h, e)));
                    (c, g) = (add(c, d), add(g, h));
                    (b, f) = (rotl7(xor(b, c)), rotl7(xor(f, g)));
                };
            }
            for _ in 0..10 {
                quarter_rounds!();
                // The diagonals become columns, and back.
                (b, f) = (
                    _mm256_shuffle_epi32::<0b00_11_10_01>(b),
                    _mm256_shuffle_epi32::<0b00_11_10_01>(f),
                );
                (c, g) = (
                    _mm256_shuffle_epi32::<0b01_00_11_10>(c),
                    _mm256_shuffle_epi32::<0b01_00_11_10>(g),
                );
                (d, h) = (
                    _mm256_shuffle_epi32::<0b10_01_00_11>(d),
                    _mm256_shuffle_epi32::<0b10_01_00_11>(h),
                );
                quarter_rounds!();
                (b, f) = (
                    _mm256_shuffle_epi32::<0b10_01_00_11>(b),
                    _mm256_shuffle_epi32::<0b10_01_00_11>(f),
                );
                (c, g) = (
                    _mm256_shuffle_epi32::<0b01_00_11_10>(c),
                    _mm256_shuffle_epi32::<0b01_00_11_10>(g),
                );
                (d, h) = (
                    _mm256_shuffle_epi32::<0b00_11_10_01>(d),
                    _mm256_shuffle_epi32::<0b00_11_10_01>(h),
                );
            }
            let rows = [[a, b, c, d], [e, f, g, h]];
            let pairs = blocks.as_chunks_mut::<128>().0;
            for ((pair, [a, b, c, d]), counters) in pairs.iter_mut().zip(rows).zip(counters) {
                let a = add(a, start[0]);
                let b = add(b, start[1]);
                let c = add(c, start[2]);
                let d = add(d, counters);
                let halves = pair.as_chunks_mut::<32>().0;
                xor_into(&mut halves[0], _mm256_permute2x128_si256::<0x20>(a, b));
                xor_into(&mut halves[1], _mm256_permute2x128_si256::<0x20>(c, d));
                xor_into(&mut halves[2], _mm256_permute2x128_si256::<0x31>(a, b));
                xor_into(&mut halves[3], _mm256_permute2x128_si256::<0x31>(c, d));
            }
        }
    };
}

/// Two quarter rounds side by side: the registers `a b c d` of each, and one for shifts.
macro_rules! quarters {
    ($([$a:literal, $b:literal, $c:literal, $d:literal, $t:literal]),*) => {
        concat!(
            $("vpaddd ymm", $a, ", ymm", $a, ", ymm", $b, "\n",)*
            $("vpxor ymm", $d, ", ymm", $d, ", ymm", $a, "\n",)*
            $("vpshufb ymm", $d, ", ymm", $d, ", ymmword ptr [{turns}]\n",)*
            $("vpaddd ymm", $c, ", ymm", $c, ", ymm", $d, "\n",)*
            $("vpxor ymm", $b, ", ymm", $b, ", ymm", $c, "\n",)*
            $("vpslld ymm", $t, ", ymm", $b, ", 12\n",)*
            $("vpsrld ymm", $b, ", ymm", $b, ", 20\n",)*
            $("vpor ymm", $b, ", ymm", $b, ", ymm", $t, "\n",)*
            $("vpaddd ymm", $a, ", ymm", $a, ", ymm", $b, "\n",)*
            $("vpxor ymm", $d, ", ymm", $d, ", ymm", $a, "\n",)*
            $("vpshufb ymm", $d, ", ymm", $d, ", ymmword ptr [{turns} + 32]\n",)*
            $("vpaddd ymm", $c, ", ymm", $c, ", ymm", $d, "\n",)*
            $("vpxor ymm", $b, ", ymm", $b, ", ymm", $c, "\n",)*
            $("vpslld ymm", $t, ", ymm", $b, ", 7\n",)*
            $("vpsrld ymm", $b, ", ymm", $b, ", 25\n",)*
            $("vpor ymm", $b, ", ymm", $b, ", ymm", $t, "\n",)*
        )
    };
}

/// Eight blocks with AVX2, which rotates by whole bytes with a shuffle and by other distances with
/// two shifts. The state fills all 16 registers. Here they are assigned by hand: the third row has
/// two, and two of its words are in memory. The compiler moved twice as many words.
pub(crate) mod avx2 {
    use super::y::{add, both_halves, load, splat, xor, xor_group, xor_into};
    use super::*;
    use crate::chacha20::asm::vertical::counters_from;
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Blocks;

    type Word = __m256i;
    const LANES: usize = 8;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    /// Shuffles that rotate the 32-bit lanes to the left by 16 and by 8.
    #[repr(align(32))]
    struct Turns([[u8; 16]; 4]);
    static TURNS: Turns = {
        let by_16 = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13];
        let by_8 = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
        Turns([by_16, by_16, by_8, by_8])
    };

    /// LLVM replaces the shuffle by 16 bits with two others if it sees the constant.
    macro_rules! turn {
        ($name:ident, $index:literal) => {
            #[inline]
            #[target_feature(enable = "avx2")]
            fn $name(a: __m256i) -> __m256i {
                let order = both_halves(&TURNS.0[$index]);
                if cfg!(miri) {
                    return _mm256_shuffle_epi8(a, order);
                }
                let out;
                // SAFETY: one instruction on registers, which are declared.
                unsafe {
                    core::arch::asm!(
                        "vpshufb {out}, {a}, {order}",
                        out = lateout(ymm_reg) out,
                        a = in(ymm_reg) a,
                        order = in(ymm_reg) order,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                out
            }
        };
    }

    turn!(rotl16, 0);
    turn!(rotl8, 2);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rotl12(a: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_slli_epi32::<12>(a), _mm256_srli_epi32::<20>(a))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn rotl7(a: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_slli_epi32::<7>(a), _mm256_srli_epi32::<25>(a))
    }

    // Miri does not run assembly.
    #[cfg(miri)]
    double_round!("avx2");

    #[cfg(not(miri))]
    #[inline]
    #[target_feature(enable = "avx2")]
    fn double_round(x: &mut [Word; 16]) {
        // The words 10 and 11, and room for 8 and 9.
        let mut third = [x[10], x[11], x[8], x[9]];
        // SAFETY: reads the 64 bytes of `TURNS`, reads and writes the 128 bytes of `third`; the
        // other operands are registers, all declared.
        unsafe {
            core::arch::asm!(
                quarters!([0, 4, 8, 10, 14], [1, 5, 9, 11, 15]),
                "vmovdqu ymmword ptr [{third} + 64], ymm8",
                "vmovdqu ymmword ptr [{third} + 96], ymm9",
                "vmovdqu ymm8, ymmword ptr [{third}]",
                "vmovdqu ymm9, ymmword ptr [{third} + 32]",
                quarters!([2, 6, 8, 12, 14], [3, 7, 9, 13, 15]),
                quarters!([0, 5, 8, 13, 14], [1, 6, 9, 10, 15]),
                "vmovdqu ymmword ptr [{third}], ymm8",
                "vmovdqu ymmword ptr [{third} + 32], ymm9",
                "vmovdqu ymm8, ymmword ptr [{third} + 64]",
                "vmovdqu ymm9, ymmword ptr [{third} + 96]",
                quarters!([2, 7, 8, 11, 14], [3, 4, 9, 12, 15]),
                turns = in(reg) TURNS.0.as_ptr(),
                third = in(reg) third.as_mut_ptr(),
                inout("ymm0") x[0], inout("ymm1") x[1], inout("ymm2") x[2], inout("ymm3") x[3],
                inout("ymm4") x[4], inout("ymm5") x[5], inout("ymm6") x[6], inout("ymm7") x[7],
                inout("ymm8") x[8], inout("ymm9") x[9],
                inout("ymm10") x[12], inout("ymm11") x[13],
                inout("ymm12") x[14], inout("ymm13") x[15],
                out("ymm14") _, out("ymm15") _,
                options(nostack, preserves_flags),
            );
        }
        (x[10], x[11]) = (third[0], third[1]);
    }

    initial_state!("avx2");
    some_blocks!("avx2");
    groups!("avx2");
    groups_with_tag!("avx2");
    rows!("avx2");
}

macro_rules! rotations {
    ($features:tt, $rotate:ident, $($name:ident $by:literal),*) => {
        $(
            #[inline]
            #[target_feature(enable = $features)]
            fn $name(a: Word) -> Word {
                $rotate::<$by>(a)
            }
        )*
    };
}

/// The same with the rotation instruction and the 32 registers of AVX-512VL.
pub(crate) mod avx512vl {
    use super::y::{add, both_halves, load, splat, xor, xor_group, xor_into};
    use super::*;
    use crate::chacha20::asm::vertical::counters_from;
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::Blocks;

    type Word = __m256i;
    const LANES: usize = 8;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    rotations!("avx2,avx512f,avx512vl", _mm256_rol_epi32, rotl16 16, rotl12 12, rotl8 8, rotl7 7);
    double_round!("avx2,avx512f,avx512vl");
    initial_state!("avx2,avx512f,avx512vl");
    some_blocks!("avx2,avx512f,avx512vl");
    groups!("avx2,avx512f,avx512vl");
    groups_with_tag!("avx2,avx512f,avx512vl");
    rows!("avx2,avx512f,avx512vl");
}

/// Sixteen blocks in ZMM registers.
pub(crate) mod avx512 {
    use super::*;
    use crate::chacha20::asm::vertical::counters_from;
    use crate::chacha20::{KEY_LEN, NONCE_LEN};
    use crate::poly1305::{Blocks, EightLanes};

    type Word = __m512i;
    const LANES: usize = 16;
    pub(crate) const GROUP_LEN: usize = 64 * LANES;

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn splat(word: u32) -> __m512i {
        _mm512_set1_epi32(word as i32)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load(words: &[u32; 16]) -> __m512i {
        // SAFETY: 64 readable bytes; the unaligned form has no other requirement.
        unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn add(a: __m512i, b: __m512i) -> __m512i {
        _mm512_add_epi32(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn xor(a: __m512i, b: __m512i) -> __m512i {
        _mm512_xor_si512(a, b)
    }

    rotations!("avx512f", _mm512_rol_epi32, rotl16 16, rotl12 12, rotl8 8, rotl7 7);

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn xor_group(group: &mut [u8; GROUP_LEN], x: &[__m512i; 16], initial: &[__m512i; 16]) {
        // `rows[q][j]` holds the words 4q to 4q + 3 of the blocks j, j + 4, j + 8 and j + 12.
        let rows: [[__m512i; 4]; 4] = core::array::from_fn(|q| {
            let w: [__m512i; 4] = core::array::from_fn(|i| add(x[4 * q + i], initial[4 * q + i]));
            let ab_low = _mm512_unpacklo_epi32(w[0], w[1]);
            let ab_high = _mm512_unpackhi_epi32(w[0], w[1]);
            let cd_low = _mm512_unpacklo_epi32(w[2], w[3]);
            let cd_high = _mm512_unpackhi_epi32(w[2], w[3]);
            [
                _mm512_unpacklo_epi64(ab_low, cd_low),
                _mm512_unpackhi_epi64(ab_low, cd_low),
                _mm512_unpacklo_epi64(ab_high, cd_high),
                _mm512_unpackhi_epi64(ab_high, cd_high),
            ]
        });
        let blocks = group.as_chunks_mut::<64>().0;
        for j in 0..4 {
            // The quarters 0 and 2, then 1 and 3, of the first two rows and of the last two.
            let low_even = _mm512_shuffle_i32x4::<0b10_00_10_00>(rows[0][j], rows[1][j]);
            let low_odd = _mm512_shuffle_i32x4::<0b11_01_11_01>(rows[0][j], rows[1][j]);
            let high_even = _mm512_shuffle_i32x4::<0b10_00_10_00>(rows[2][j], rows[3][j]);
            let high_odd = _mm512_shuffle_i32x4::<0b11_01_11_01>(rows[2][j], rows[3][j]);
            let first = _mm512_shuffle_i32x4::<0b10_00_10_00>(low_even, high_even);
            let second = _mm512_shuffle_i32x4::<0b10_00_10_00>(low_odd, high_odd);
            let third = _mm512_shuffle_i32x4::<0b11_01_11_01>(low_even, high_even);
            let fourth = _mm512_shuffle_i32x4::<0b11_01_11_01>(low_odd, high_odd);
            for (index, keystream) in [first, second, third, fourth].into_iter().enumerate() {
                xor_into(&mut blocks[4 * index + j], keystream);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn xor_into(block: &mut [u8; 64], keystream: __m512i) {
        let pointer = block.as_mut_ptr().cast::<__m512i>();
        // SAFETY: `block` is 64 readable and writable bytes; the unaligned forms have no other
        // requirement.
        unsafe { _mm512_storeu_si512(pointer, xor(_mm512_loadu_si512(pointer), keystream)) };
    }

    double_round!("avx512f");
    initial_state!("avx512f");
    some_blocks!("avx512f");
    groups!("avx512f");

    /// Like the function from `groups_with_tag!`, but with eight blocks at once in Poly1305 as
    /// well, and it leaves nothing to the caller.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) fn groups_with_tag<const OPEN: bool>(
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counter: u32,
        before: &[u8],
        groups: &mut [[u8; GROUP_LEN]],
        tag: &mut Blocks,
    ) {
        let mut initial = initial_state(key, nonce, &counters_from(counter));
        // Fewer blocks than a group, one by one: they are too few for the lanes.
        let mut single = *tag;
        let mut before = before.as_chunks::<64>().0.iter();
        let mut lanes: Option<EightLanes> = None;
        for index in 0..groups.len() {
            let (done, rest) = groups.split_at_mut(index);
            let group = &mut rest[0];
            let source: Option<&[u8; GROUP_LEN]> = if OPEN { Some(&*group) } else { done.last() };
            let mut parts = source
                .map_or(&[][..], |group| group.as_chunks::<128>().0)
                .iter();
            if lanes.is_none() {
                lanes = parts.next().map(|part| EightLanes::start(&single, part));
            }
            let mut x = initial;
            for _ in 0..5 {
                // Eight parts at most in ten double rounds, and usually 15 blocks at most before.
                for _ in 0..2 {
                    double_round(&mut x);
                    if let (Some(lanes), Some(part)) = (&mut lanes, parts.next()) {
                        lanes.absorb(part);
                    }
                }
                for block in before.by_ref().take(3) {
                    single.absorb(block);
                }
            }
            // Nothing, unless there were more than a group.
            for block in before.by_ref() {
                single.absorb(block);
            }
            xor_group(group, &x, &initial);
            initial[12] = add(initial[12], splat(LANES as u32));
        }
        for block in before {
            single.absorb(block);
        }
        if !OPEN && let Some(last) = groups.last() {
            let mut parts = last.as_chunks::<128>().0.iter();
            if lanes.is_none() {
                lanes = parts.next().map(|part| EightLanes::start(&single, part));
            }
            if let Some(lanes) = &mut lanes {
                for part in parts {
                    lanes.absorb(part);
                }
            }
        }
        *tag = single;
        if let Some(lanes) = lanes {
            lanes.finish(tag);
        }
    }
}
