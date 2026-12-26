//! SHA-512 for x86_64 without SHA-512 instructions: the message schedule on XMM registers beside
//! rounds on general registers with `RORX` (BMI2) and `ANDN` (BMI1).
//!
//! Written from FIPS 180-4 and the instruction definitions in the Intel SDM, volume 2. The schedule
//! takes two words at a time, because `W[t]` depends on `W[t - 2]`. It works on the words sixteen
//! ahead of the rounds, on ports and registers that the rounds do not need. The measurements behind
//! these choices are in `audit/sha2.md`.
//!
//! Constant time: the instructions have data-independent timing, every address is fixed, and the
//! loops depend only on the public block count.

use core::arch::x86_64::{
    __m128i, _mm_add_epi64, _mm_alignr_epi8, _mm_loadu_si128, _mm_or_si128, _mm_set_epi8,
    _mm_shuffle_epi8, _mm_slli_epi64, _mm_srli_epi64, _mm_storeu_si128, _mm_xor_si128,
};

use super::SHA512_BLOCK_LEN;
use super::portable::K512;

/// Returns whether this CPU has AVX2, BMI1 and BMI2 and the system saves the vector registers.
///
/// The kernel needs only AVX of the vector extensions. AVX2 is the capability that the crate detects
/// and lets its user forbid, and practically all processors with BMI2 have it.
#[inline]
pub(super) fn available() -> bool {
    crate::cpu::avx2() && crate::cpu::bmi1() && crate::cpu::bmi2()
}

/// SHA-512 compression. Callers must have checked [`available`].
#[inline]
pub(super) fn compress512(state: &mut [u64; 8], blocks: &[[u8; SHA512_BLOCK_LEN]]) {
    debug_assert!(available());
    // SAFETY: the dispatcher calls this only after `available()` confirmed the target features, the
    // only requirement of the function.
    unsafe { compress512_avx2(state, blocks) }
}

/// The next sixteen `W[t] + K[t]`, aligned so that no load or store crosses a cache line.
#[repr(align(64))]
struct Sums([[u64; 2]; 8]);

/// Loads two big-endian message words; the first one goes to the low lane.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn load_be(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` is a valid 16-byte reference; unaligned load.
    let raw = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
    _mm_shuffle_epi8(
        raw,
        _mm_set_epi8(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7),
    )
}

/// Stores `words + constants`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn store_sum(sums: &mut [u64; 2], words: __m128i, constants: &[u64; 2]) {
    // SAFETY: both references are valid for 16 bytes, `sums` for writing; unaligned access.
    unsafe {
        let constants = _mm_loadu_si128(constants.as_ptr().cast());
        _mm_storeu_si128(sums.as_mut_ptr().cast(), _mm_add_epi64(words, constants));
    }
}

/// `x >>> R` in each lane; `L` is `64 - R`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn rotate_right<const R: i32, const L: i32>(x: __m128i) -> __m128i {
    const { assert!(R + L == 64) };
    _mm_or_si128(_mm_srli_epi64::<R>(x), _mm_slli_epi64::<L>(x))
}

/// The small sigma 0 of FIPS 180-4, equation 4.12: `x >>> 1 ^ x >>> 8 ^ x >> 7`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn small_sigma0(x: __m128i) -> __m128i {
    // A rotation by a whole byte is one shuffle instead of two shifts and an OR.
    let by_eight = _mm_shuffle_epi8(
        x,
        _mm_set_epi8(8, 15, 14, 13, 12, 11, 10, 9, 0, 7, 6, 5, 4, 3, 2, 1),
    );
    let shifted = _mm_srli_epi64::<7>(x);
    _mm_xor_si128(_mm_xor_si128(rotate_right::<1, 63>(x), by_eight), shifted)
}

/// The small sigma 1 of FIPS 180-4, equation 4.13: `x >>> 19 ^ x >>> 61 ^ x >> 6`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn small_sigma1(x: __m128i) -> __m128i {
    let rotated = _mm_xor_si128(rotate_right::<19, 45>(x), rotate_right::<61, 3>(x));
    _mm_xor_si128(rotated, _mm_srli_epi64::<6>(x))
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
fn compress512_avx2(state: &mut [u64; 8], blocks: &[[u8; SHA512_BLOCK_LEN]]) {
    let (first_constants, later_constants) = K512
        .as_chunks::<2>()
        .0
        .as_chunks::<8>()
        .0
        .split_first()
        .expect("80 constants");
    let mut sums = Sums([[0; 2]; 8]);

    for block in blocks {
        let pairs = block.as_chunks::<16>().0;
        let mut w: [__m128i; 8] = [
            load_be(&pairs[0]),
            load_be(&pairs[1]),
            load_be(&pairs[2]),
            load_be(&pairs[3]),
            load_be(&pairs[4]),
            load_be(&pairs[5]),
            load_be(&pairs[6]),
            load_be(&pairs[7]),
        ];
        for ((sums, &words), constants) in sums.0.iter_mut().zip(&w).zip(first_constants) {
            store_sum(sums, words, constants);
        }

        // The chaining value is read from `state` again for the final addition: `black_box` keeps
        // the compiler from saving a second copy of it on the stack for that.
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] =
            *core::hint::black_box(&mut *state);
        // `b ^ c`, which is `a ^ b` of the round before.
        let mut b_xor_c = b ^ c;

        // One round. Instead of moving the working variables, the caller names them in another
        // order: `$d` becomes the new `e` and `$h` the new `a`. Maj(a, b, c) is
        // `((a ^ b) & (b ^ c)) ^ b`; the two halves of Ch(e, f, g) have no bit in common, so they
        // can be added one after the other.
        macro_rules! round {
            ($t:literal, $a:ident $b:ident $c:ident $d:ident $e:ident $f:ident $g:ident $h:ident) => {
                // In assembly because the compiler orders the additions in another way and spills
                // working variables, which costs 7 to 15 % (`audit/sha2.md`).
                #[cfg(all(not(miri), target_pointer_width = "64"))]
                // SAFETY: reads the word `$t` of the sixteen in `sums` and changes only registers
                // that are declared, and flags. BMI1 and BMI2 are target features of this function.
                unsafe {
                    core::arch::asm!(
                        "add {h}, [{sums} + {offset}]",
                        "rorx {x}, {e}, 41",
                        "rorx {y}, {e}, 18",
                        "xor {x}, {y}",
                        "andn {y}, {e}, {g}",
                        "add {h}, {y}",
                        "rorx {y}, {e}, 14",
                        "xor {x}, {y}",
                        "mov {y}, {e}",
                        "and {y}, {f}",
                        "add {h}, {y}",
                        "add {h}, {x}",
                        "add {d}, {h}",
                        "rorx {x}, {a}, 39",
                        "rorx {y}, {a}, 34",
                        "xor {x}, {y}",
                        "rorx {y}, {a}, 28",
                        "xor {x}, {y}",
                        "add {h}, {x}",
                        "mov {y}, {a}",
                        "xor {y}, {b}",
                        "and {b_xor_c}, {y}",
                        "xor {b_xor_c}, {b}",
                        "add {h}, {b_xor_c}",
                        sums = in(reg) sums.0.as_ptr(),
                        offset = const 8 * $t,
                        a = in(reg) $a,
                        b = in(reg) $b,
                        d = inout(reg) $d,
                        e = in(reg) $e,
                        f = in(reg) $f,
                        g = in(reg) $g,
                        h = inout(reg) $h,
                        b_xor_c = inout(reg) b_xor_c => _,
                        x = out(reg) _,
                        y = out(reg) b_xor_c,
                        options(pure, readonly, nostack),
                    );
                }
                #[cfg(any(miri, not(target_pointer_width = "64")))]
                {
                    let big_sigma1 = $e.rotate_right(14) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
                    $h = $h
                        .wrapping_add(sums.0[$t / 2][$t % 2])
                        .wrapping_add(!$e & $g)
                        .wrapping_add($e & $f)
                        .wrapping_add(big_sigma1);
                    $d = $d.wrapping_add($h);
                    let big_sigma0 = $a.rotate_right(28) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
                    let a_xor_b = $a ^ $b;
                    $h = $h
                        .wrapping_add(big_sigma0)
                        .wrapping_add((a_xor_b & b_xor_c) ^ $b);
                    b_xor_c = a_xor_b;
                }
            };
        }
        // Sixteen rounds; `$then` gets the number of each pair of words after the rounds with it.
        macro_rules! sixteen_rounds {
            ($then:ident) => {{
                round!(0, a b c d e f g h);
                round!(1, h a b c d e f g);
                $then!(0);
                round!(2, g h a b c d e f);
                round!(3, f g h a b c d e);
                $then!(1);
                round!(4, e f g h a b c d);
                round!(5, d e f g h a b c);
                $then!(2);
                round!(6, c d e f g h a b);
                round!(7, b c d e f g h a);
                $then!(3);
                round!(8, a b c d e f g h);
                round!(9, h a b c d e f g);
                $then!(4);
                round!(10, g h a b c d e f);
                round!(11, f g h a b c d e);
                $then!(5);
                round!(12, e f g h a b c d);
                round!(13, d e f g h a b c);
                $then!(6);
                round!(14, c d e f g h a b);
                round!(15, b c d e f g h a);
                $then!(7);
            }};
        }
        macro_rules! nothing {
            ($i:literal) => {};
        }

        for constants in later_constants {
            // Replaces W[t..t + 2] in `w[i]` with W[t + 16..t + 18], the sum of W[t..], sigma 0 of
            // W[t + 1..], W[t + 9..] and sigma 1 of W[t + 14..].
            macro_rules! schedule {
                ($i:literal) => {{
                    let fifteen_back = _mm_alignr_epi8::<8>(w[($i + 1) % 8], w[$i]);
                    let seven_back = _mm_alignr_epi8::<8>(w[($i + 5) % 8], w[($i + 4) % 8]);
                    w[$i] = _mm_add_epi64(
                        _mm_add_epi64(w[$i], seven_back),
                        _mm_add_epi64(small_sigma0(fifteen_back), small_sigma1(w[($i + 7) % 8])),
                    );
                    store_sum(&mut sums.0[$i], w[$i], &constants[$i]);
                }};
            }
            sixteen_rounds!(schedule);
        }
        sixteen_rounds!(nothing);
        // The last round makes it for a next one that does not come.
        let _ = b_xor_c;

        let state = core::hint::black_box(&mut *state);
        for (word, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *word = word.wrapping_add(value);
        }
    }
    // The sums are message-derived, and the message may be a key.
    crate::zeroize::u64s(sums.0.as_flattened_mut());
}
