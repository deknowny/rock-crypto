//! Kernels modulo `p` and `n` for AArch64: base instructions on general registers only.
//!
//! No jumps, and the only addresses are those of the arguments. Corrections are selected with
//! `CSEL` or a mask, which no compiler sees, so they need no optimization barrier.

use super::Scalar;
use crate::nist::field::FieldParams;

// p = [-1, P1, 0, P3], little-endian words. `x - (-1)` with its borrow is `x + 1` with its carry:
// in both the carry flag is set exactly for x = 2^64 - 1.
const P1: u64 = 0xffff_ffff;
const P3: u64 = 0xffff_ffff_0000_0001;
// n = [N0, N1, -1, 2^64 - 2^32].
const N0: u64 = Scalar::MODULUS.m[0];
const N1: u64 = Scalar::MODULUS.m[1];

/// `r <- (r + u p) / 2^64` with `u` the lowest word, as in `reduce_base`. The names rotate:
/// the new words are `$r1 $r2 $r3 $r0`. Uses `l`, `h` and `w`.
macro_rules! round {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "lsl {l}, {", $r0, "}, #32\n",
            "lsr {h}, {", $r0, "}, #32\n",
            "subs {w}, {", $r0, "}, {l}\n",
            "sbc {", $r0, "}, {", $r0, "}, {h}\n",
            "adds {", $r1, "}, {", $r1, "}, {l}\n",
            "adcs {", $r2, "}, {", $r2, "}, {h}\n",
            "adcs {", $r3, "}, {", $r3, "}, {w}\n",
            "adc {", $r0, "}, {", $r0, "}, xzr",
        )
    };
}

/// Subtracts `p` from the five words `t0..t3, w`, if they are at least `p`. Uses four registers
/// for the difference.
macro_rules! subtract_p {
    ($d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            "adds {", $d0, "}, {t0}, #1\n",
            "sbcs {", $d1, "}, {t1}, {p1}\n",
            "sbcs {", $d2, "}, {t2}, xzr\n",
            "sbcs {", $d3, "}, {t3}, {p3}\n",
            "sbcs xzr, {w}, xzr\n",
            // Carry set: no borrow, the difference is the result.
            "csel {t0}, {", $d0, "}, {t0}, cs\n",
            "csel {t1}, {", $d1, "}, {t1}, cs\n",
            "csel {t2}, {", $d2, "}, {t2}, cs\n",
            "csel {t3}, {", $d3, "}, {t3}, cs",
        )
    };
}

/// Reduces the eight words `t0..t7`: four rounds, the sum with the high half, one subtraction.
macro_rules! reduce {
    () => {
        concat!(
            round!("t0", "t1", "t2", "t3"), "\n",
            round!("t1", "t2", "t3", "t0"), "\n",
            round!("t2", "t3", "t0", "t1"), "\n",
            round!("t3", "t0", "t1", "t2"), "\n",
            "adds {t0}, {t0}, {t4}\n",
            "adcs {t1}, {t1}, {t5}\n",
            "adcs {t2}, {t2}, {t6}\n",
            "adcs {t3}, {t3}, {t7}\n",
            "adc {w}, xzr, xzr\n",
            subtract_p!("t4", "t5", "t6", "t7"),
        )
    };
}

/// Adds `a b[i] 2^(64 i)` to the product, whose words from `$t4` on are not set yet. The first
/// chain adds the low halves, the second one the high halves; neither overflows `$t4`, because
/// the sum so far is below `2^(64 (i + 5))`.
macro_rules! row {
    ($b:literal, $t0:literal, $t1:literal, $t2:literal, $t3:literal, $t4:literal) => {
        concat!(
            "mul {l}, {a0}, {", $b, "}\n",
            "mul {h}, {a1}, {", $b, "}\n",
            "mul {w}, {a2}, {", $b, "}\n",
            "mul {v}, {a3}, {", $b, "}\n",
            "adds {", $t0, "}, {", $t0, "}, {l}\n",
            "adcs {", $t1, "}, {", $t1, "}, {h}\n",
            "adcs {", $t2, "}, {", $t2, "}, {w}\n",
            "adcs {", $t3, "}, {", $t3, "}, {v}\n",
            "adc {", $t4, "}, xzr, xzr\n",
            "umulh {l}, {a0}, {", $b, "}\n",
            "umulh {h}, {a1}, {", $b, "}\n",
            "umulh {w}, {a2}, {", $b, "}\n",
            "umulh {v}, {a3}, {", $b, "}\n",
            "adds {", $t1, "}, {", $t1, "}, {l}\n",
            "adcs {", $t2, "}, {", $t2, "}, {h}\n",
            "adcs {", $t3, "}, {", $t3, "}, {w}\n",
            "adc {", $t4, "}, {", $t4, "}, {v}",
        )
    };
}

/// The product of `a` and `b` in `t0..t7`.
macro_rules! product {
    () => {
        concat!(
            "mul {t0}, {a0}, {b0}\n",
            "umulh {l}, {a0}, {b0}\n",
            "mul {t1}, {a1}, {b0}\n",
            "umulh {h}, {a1}, {b0}\n",
            "mul {t2}, {a2}, {b0}\n",
            "umulh {w}, {a2}, {b0}\n",
            "mul {t3}, {a3}, {b0}\n",
            "umulh {t4}, {a3}, {b0}\n",
            "adds {t1}, {t1}, {l}\n",
            "adcs {t2}, {t2}, {h}\n",
            "adcs {t3}, {t3}, {w}\n",
            "adc {t4}, {t4}, xzr\n",
            row!("b1", "t1", "t2", "t3", "t4", "t5"), "\n",
            row!("b2", "t2", "t3", "t4", "t5", "t6"), "\n",
            row!("b3", "t3", "t4", "t5", "t6", "t7"),
        )
    };
}

/// The square of `a` in `t0..t7`.
macro_rules! square_product {
    () => {
        concat!(
            // The products of different words, in t1..t6. The sum fits, so t5 and t6 take the
            // last carries.
            "mul {t1}, {a0}, {a1}\n",
            "umulh {l}, {a0}, {a1}\n",
            "mul {t2}, {a0}, {a2}\n",
            "umulh {h}, {a0}, {a2}\n",
            "mul {t3}, {a0}, {a3}\n",
            "umulh {t4}, {a0}, {a3}\n",
            "adds {t2}, {t2}, {l}\n",
            "adcs {t3}, {t3}, {h}\n",
            "adc {t4}, {t4}, xzr\n",
            "mul {l}, {a1}, {a2}\n",
            "umulh {h}, {a1}, {a2}\n",
            "mul {w}, {a1}, {a3}\n",
            "umulh {t5}, {a1}, {a3}\n",
            "adds {t3}, {t3}, {l}\n",
            "adcs {t4}, {t4}, {h}\n",
            "adc {t5}, {t5}, xzr\n",
            "mul {l}, {a2}, {a3}\n",
            "umulh {t6}, {a2}, {a3}\n",
            "adds {t4}, {t4}, {w}\n",
            "adcs {t5}, {t5}, {l}\n",
            "adc {t6}, {t6}, xzr\n",
            // Twice that.
            "adds {t1}, {t1}, {t1}\n",
            "adcs {t2}, {t2}, {t2}\n",
            "adcs {t3}, {t3}, {t3}\n",
            "adcs {t4}, {t4}, {t4}\n",
            "adcs {t5}, {t5}, {t5}\n",
            "adcs {t6}, {t6}, {t6}\n",
            "adc {t7}, xzr, xzr\n",
            // The squares of the words.
            "mul {t0}, {a0}, {a0}\n",
            "umulh {l}, {a0}, {a0}\n",
            "mul {h}, {a1}, {a1}\n",
            "umulh {w}, {a1}, {a1}\n",
            "adds {t1}, {t1}, {l}\n",
            "adcs {t2}, {t2}, {h}\n",
            "adcs {t3}, {t3}, {w}\n",
            // Multiplications leave the flags alone.
            "mul {l}, {a2}, {a2}\n",
            "umulh {h}, {a2}, {a2}\n",
            "mul {w}, {a3}, {a3}\n",
            "umulh {v}, {a3}, {a3}\n",
            "adcs {t4}, {t4}, {l}\n",
            "adcs {t5}, {t5}, {h}\n",
            "adcs {t6}, {t6}, {w}\n",
            "adc {t7}, {t7}, {v}",
        )
    };
}

/// `a b / 2^256 mod p` for `a, b < p`.
#[inline(always)]
pub(super) fn mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: arithmetic on the operands only. No memory is used, the registers and flags that
    // change are declared, and every AArch64 processor has these instructions.
    unsafe {
        core::arch::asm!(
            product!(),
            reduce!(),
            a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            p1 = in(reg) P1, p3 = in(reg) P3,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a^2 / 2^256 mod p` for `a < p`.
#[inline(always)]
pub(super) fn square(a: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            square_product!(),
            reduce!(),
            a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
            p1 = in(reg) P1, p3 = in(reg) P3,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a + b mod p` for `a, b < p`.
#[inline(always)]
pub(super) fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            "adds {t0}, {t0}, {b0}",
            "adcs {t1}, {t1}, {b1}",
            "adcs {t2}, {t2}, {b2}",
            "adcs {t3}, {t3}, {b3}",
            "adc {w}, xzr, xzr",
            subtract_p!("d0", "d1", "d2", "d3"),
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            p1 = in(reg) P1, p3 = in(reg) P3,
            d0 = out(reg) _, d1 = out(reg) _, d2 = out(reg) _, d3 = out(reg) _,
            w = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a - b mod p` for `a, b < p`: adds `p` under the mask of the borrow.
#[inline(always)]
pub(super) fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            "subs {t0}, {t0}, {b0}",
            "sbcs {t1}, {t1}, {b1}",
            "sbcs {t2}, {t2}, {b2}",
            "sbcs {t3}, {t3}, {b3}",
            // All ones if there was a borrow. The words of p under it: m, m >> 32, 0, m & P3.
            "csetm {m}, cc",
            "adds {t0}, {t0}, {m}",
            "lsr {w}, {m}, #32",
            "and {m}, {m}, #0xffffffff00000001",
            "adcs {t1}, {t1}, {w}",
            "adcs {t2}, {t2}, xzr",
            "adc {t3}, {t3}, {m}",
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            m = out(reg) _, w = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `r <- (r + u n) / 2^64` with `u = -r / n mod 2^64`, as in `reduce_scalar`. The names rotate:
/// the new words are `$r1 $r2 $r3 $r0`. Uses `l`, `h`, `w`, `v`, `x` and `y`.
///
/// The words of `u n / 2^64`, rounded down, are `w`, `v`, `l` and `y`: first those of
/// `u (N0 + N1 2^64) / 2^64` in `w` and `v`, then `u (2^128 - 2^96 + 2^64 - 1) 2^64` is added. The
/// lowest word of the sum `r + u n` is 0, so its carry is 1 unless the lowest word of `r` is 0.
macro_rules! scalar_round {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "mul {x}, {", $r0, "}, {k}\n",
            "umulh {h}, {x}, {n0}\n",
            "mul {w}, {x}, {n1}\n",
            "umulh {v}, {x}, {n1}\n",
            "lsl {l}, {x}, #32\n",
            "lsr {y}, {x}, #32\n",
            "adds {w}, {w}, {h}\n",
            "adc {v}, {v}, xzr\n",
            "subs {v}, {v}, {x}\n",
            "sbcs {l}, {x}, {l}\n",
            "sbc {y}, {x}, {y}\n",
            // Sets the carry if the word is not 0.
            "cmp {", $r0, "}, #1\n",
            "adcs {", $r1, "}, {", $r1, "}, {w}\n",
            "adcs {", $r2, "}, {", $r2, "}, {v}\n",
            "adcs {", $r3, "}, {", $r3, "}, {l}\n",
            "adc {", $r0, "}, {y}, xzr",
        )
    };
}

/// Reduces the eight words `t0..t7` modulo `n`.
macro_rules! scalar_reduce {
    () => {
        concat!(
            scalar_round!("t0", "t1", "t2", "t3"),
            "\n",
            scalar_round!("t1", "t2", "t3", "t0"),
            "\n",
            scalar_round!("t2", "t3", "t0", "t1"),
            "\n",
            scalar_round!("t3", "t0", "t1", "t2"),
            "\n",
            "adds {t0}, {t0}, {t4}\n",
            "adcs {t1}, {t1}, {t5}\n",
            "adcs {t2}, {t2}, {t6}\n",
            "adcs {t3}, {t3}, {t7}\n",
            "adc {w}, xzr, xzr\n",
            "mov {v}, #0xffffffff00000000\n",
            "subs {t4}, {t0}, {n0}\n",
            "sbcs {t5}, {t1}, {n1}\n",
            // SBCS adds the complement of its operand: that of the third word of n is 0.
            "adcs {t6}, {t2}, xzr\n",
            "sbcs {t7}, {t3}, {v}\n",
            "sbcs xzr, {w}, xzr\n",
            "csel {t0}, {t4}, {t0}, cs\n",
            "csel {t1}, {t5}, {t1}, cs\n",
            "csel {t2}, {t6}, {t2}, cs\n",
            "csel {t3}, {t7}, {t3}, cs",
        )
    };
}

/// `a b / 2^256 mod n` for `a, b < n`.
#[inline(always)]
pub(super) fn mul_scalar(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            product!(),
            scalar_reduce!(),
            a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            n0 = in(reg) N0, n1 = in(reg) N1, k = in(reg) Scalar::MODULUS.n0,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            x = out(reg) _, y = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a^2 / 2^256 mod n` for `a < n`.
#[inline(always)]
pub(super) fn square_scalar(a: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            square_product!(),
            scalar_reduce!(),
            a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
            n0 = in(reg) N0, n1 = in(reg) N1, k = in(reg) Scalar::MODULUS.n0,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            x = out(reg) _, y = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}
