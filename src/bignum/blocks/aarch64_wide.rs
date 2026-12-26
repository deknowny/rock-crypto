//! Kernels for AArch64 by blocks of eight words: base instructions on general registers only.
//!
//! A step multiplies eight words by one, with one carry chain for the low halves of the products and one for
//! the high halves. That is 18 additions for eight products; the steps of four words in the other file need
//! 19 for four. The additions that set flags are what limits these processors, not the
//! multiplications.
//!
//! The only jumps close loops over the public length, and all addresses depend on it alone.

/// `r <- (t_j + r + x b_j) / 2^64` for eight words, with `b_j` and `t_j` in memory; the lowest word of the sum goes
/// to `t_j`. The names rotate: the new words are `$r1..$r7, $r0`.
///
/// With `r < 2^512` the sum is at most `2^64 - 1 + 2^512 - 1 + (2^512 - 1) (2^64 - 1) = 2^576 - 1`, so nine words
/// hold it, and the additions of the last word have no carry.
macro_rules! step {
    ($at:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal, $r4:literal, $r5:literal, $r6:literal, $r7:literal) => {
        concat!(
            "ldr {b}, [{bs}, #", $at, "]\n",
            "ldr {w}, [{t}, #", $at, "]\n",
            "mul {p}, {x0}, {b}\n",
            "mul {q}, {x1}, {b}\n",
            "adds {", $r0, "}, {", $r0, "}, {p}\n",
            "mul {p}, {x2}, {b}\n",
            "adcs {", $r1, "}, {", $r1, "}, {q}\n",
            "mul {q}, {x3}, {b}\n",
            "adcs {", $r2, "}, {", $r2, "}, {p}\n",
            "mul {p}, {x4}, {b}\n",
            "adcs {", $r3, "}, {", $r3, "}, {q}\n",
            "mul {q}, {x5}, {b}\n",
            "adcs {", $r4, "}, {", $r4, "}, {p}\n",
            "mul {p}, {x6}, {b}\n",
            "adcs {", $r5, "}, {", $r5, "}, {q}\n",
            "mul {q}, {x7}, {b}\n",
            "adcs {", $r6, "}, {", $r6, "}, {p}\n",
            "umulh {p}, {x0}, {b}\n",
            "adcs {", $r7, "}, {", $r7, "}, {q}\n",
            "umulh {q}, {x1}, {b}\n",
            "adc {c}, xzr, xzr\n",
            "adds {w}, {w}, {", $r0, "}\n",
            "adcs {", $r1, "}, {", $r1, "}, {p}\n",
            "umulh {p}, {x2}, {b}\n",
            "adcs {", $r2, "}, {", $r2, "}, {q}\n",
            "umulh {q}, {x3}, {b}\n",
            "adcs {", $r3, "}, {", $r3, "}, {p}\n",
            "umulh {p}, {x4}, {b}\n",
            "adcs {", $r4, "}, {", $r4, "}, {q}\n",
            "umulh {q}, {x5}, {b}\n",
            "adcs {", $r5, "}, {", $r5, "}, {p}\n",
            "umulh {p}, {x6}, {b}\n",
            "adcs {", $r6, "}, {", $r6, "}, {q}\n",
            "umulh {q}, {x7}, {b}\n",
            "adcs {", $r7, "}, {", $r7, "}, {p}\n",
            "adc {", $r0, "}, {c}, {q}\n",
            "str {w}, [{t}, #", $at, "]",
        )
    };
}

/// `t <- t + r + x b`. The eight words above `t` go to `r`.
#[inline(always)]
pub(super) fn row(t: &mut [u64], x: &[u64; 8], b: &[u64], r: &mut [u64; 8]) {
    assert!(t.len() == b.len() && !b.is_empty() && b.len().is_multiple_of(8));
    // SAFETY: reads the words of `b` and changes those of `t`: the loop takes eight words of both
    // at a time, and their number is a multiple of that and not 0. The registers and flags that
    // change are declared, and every AArch64 processor has these instructions.
    unsafe {
        core::arch::asm!(
            "2:",
            step!("0", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"),
            step!("8", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r0"),
            step!("16", "r2", "r3", "r4", "r5", "r6", "r7", "r0", "r1"),
            step!("24", "r3", "r4", "r5", "r6", "r7", "r0", "r1", "r2"),
            step!("32", "r4", "r5", "r6", "r7", "r0", "r1", "r2", "r3"),
            step!("40", "r5", "r6", "r7", "r0", "r1", "r2", "r3", "r4"),
            step!("48", "r6", "r7", "r0", "r1", "r2", "r3", "r4", "r5"),
            step!("56", "r7", "r0", "r1", "r2", "r3", "r4", "r5", "r6"),
            "add {bs}, {bs}, #64",
            "add {t}, {t}, #64",
            "sub {n}, {n}, #8",
            "cbnz {n}, 2b",
            t = inout(reg) t.as_mut_ptr() => _,
            bs = inout(reg) b.as_ptr() => _,
            n = inout(reg) b.len() => _,
            x0 = in(reg) x[0], x1 = in(reg) x[1], x2 = in(reg) x[2], x3 = in(reg) x[3],
            x4 = in(reg) x[4], x5 = in(reg) x[5], x6 = in(reg) x[6], x7 = in(reg) x[7],
            r0 = inout(reg) r[0], r1 = inout(reg) r[1], r2 = inout(reg) r[2], r3 = inout(reg) r[3],
            r4 = inout(reg) r[4], r5 = inout(reg) r[5], r6 = inout(reg) r[6], r7 = inout(reg) r[7],
            b = out(reg) _, w = out(reg) _, p = out(reg) _, q = out(reg) _, c = out(reg) _,
            options(nostack),
        );
    }
}

/// `r <- (r + u m) / 2^64` for the lowest eight words of `m`, with the `u` that makes the lowest word of the sum
/// zero. The names rotate: the new words are `$r1..$r7, $r0`.
///
/// `u m[0]` has the low half `-$r0`, so there is a carry unless that is 0: no multiplication for it.
macro_rules! reduction {
    ($at:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal, $r4:literal, $r5:literal, $r6:literal, $r7:literal) => {
        concat!(
            "mul {u}, {", $r0, "}, {inverse}\n",
            "str {u}, [{t}, #", $at, "]\n",
            "cmp {", $r0, "}, #1\n",
            "mul {p}, {m1}, {u}\n",
            "mul {q}, {m2}, {u}\n",
            "adcs {", $r1, "}, {", $r1, "}, {p}\n",
            "mul {p}, {m3}, {u}\n",
            "adcs {", $r2, "}, {", $r2, "}, {q}\n",
            "mul {q}, {m4}, {u}\n",
            "adcs {", $r3, "}, {", $r3, "}, {p}\n",
            "mul {p}, {m5}, {u}\n",
            "adcs {", $r4, "}, {", $r4, "}, {q}\n",
            "mul {q}, {m6}, {u}\n",
            "adcs {", $r5, "}, {", $r5, "}, {p}\n",
            "mul {p}, {m7}, {u}\n",
            "adcs {", $r6, "}, {", $r6, "}, {q}\n",
            "umulh {q}, {m0}, {u}\n",
            "adcs {", $r7, "}, {", $r7, "}, {p}\n",
            "umulh {p}, {m1}, {u}\n",
            "adc {", $r0, "}, xzr, xzr\n",
            "adds {", $r1, "}, {", $r1, "}, {q}\n",
            "umulh {q}, {m2}, {u}\n",
            "adcs {", $r2, "}, {", $r2, "}, {p}\n",
            "umulh {p}, {m3}, {u}\n",
            "adcs {", $r3, "}, {", $r3, "}, {q}\n",
            "umulh {q}, {m4}, {u}\n",
            "adcs {", $r4, "}, {", $r4, "}, {p}\n",
            "umulh {p}, {m5}, {u}\n",
            "adcs {", $r5, "}, {", $r5, "}, {q}\n",
            "umulh {q}, {m6}, {u}\n",
            "adcs {", $r6, "}, {", $r6, "}, {p}\n",
            "umulh {p}, {m7}, {u}\n",
            "adcs {", $r7, "}, {", $r7, "}, {q}\n",
            "adc {", $r0, "}, {", $r0, "}, {p}",
        )
    };
}

/// The first round of a reduction: `(t + u m) / 2^512` for the lowest eight words `m` of the modulus, with the
/// `u < 2^512` that makes the division exact. `u` replaces `t`. `inverse` is `-1 / m mod 2^64`.
#[inline(always)]
pub(super) fn reduce_block(t: &mut [u64; 8], m: &[u64; 8], inverse: u64) -> [u64; 8] {
    let [mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7] = *t;
    // SAFETY: writes the words of `t`. The registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            reduction!("0", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"),
            reduction!("8", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r0"),
            reduction!("16", "r2", "r3", "r4", "r5", "r6", "r7", "r0", "r1"),
            reduction!("24", "r3", "r4", "r5", "r6", "r7", "r0", "r1", "r2"),
            reduction!("32", "r4", "r5", "r6", "r7", "r0", "r1", "r2", "r3"),
            reduction!("40", "r5", "r6", "r7", "r0", "r1", "r2", "r3", "r4"),
            reduction!("48", "r6", "r7", "r0", "r1", "r2", "r3", "r4", "r5"),
            reduction!("56", "r7", "r0", "r1", "r2", "r3", "r4", "r5", "r6"),
            t = in(reg) t.as_mut_ptr(),
            inverse = in(reg) inverse,
            m0 = in(reg) m[0], m1 = in(reg) m[1], m2 = in(reg) m[2], m3 = in(reg) m[3],
            m4 = in(reg) m[4], m5 = in(reg) m[5], m6 = in(reg) m[6], m7 = in(reg) m[7],
            r0 = inout(reg) r0, r1 = inout(reg) r1, r2 = inout(reg) r2, r3 = inout(reg) r3,
            r4 = inout(reg) r4, r5 = inout(reg) r5, r6 = inout(reg) r6, r7 = inout(reg) r7,
            u = out(reg) _, p = out(reg) _, q = out(reg) _,
            options(nostack),
        );
    }
    [r0, r1, r2, r3, r4, r5, r6, r7]
}

/// Adds the low halves of the products `$x $y` to the words `$r`, and sets `$new` to the carry. The first
/// addition is an `adds`.
macro_rules! low_halves {
    ($x:literal, $new:literal, $r0:literal $y0:literal $(, $r:literal $y:literal)*) => {
        concat!(
            "mul {p}, {", $x, "}, {", $y0, "}\n",
            "adds {", $r0, "}, {", $r0, "}, {p}\n",
            $("mul {p}, {", $x, "}, {", $y, "}\n",
            "adcs {", $r, "}, {", $r, "}, {p}\n",)*
            "adc {", $new, "}, xzr, xzr",
        )
    };
}

/// The same for the high halves. The last one, `$x {x7}`, goes to `$new`.
macro_rules! high_halves {
    ($x:literal, $new:literal, $r0:literal $y0:literal $(, $r:literal $y:literal)*) => {
        concat!(
            "umulh {p}, {", $x, "}, {", $y0, "}\n",
            "adds {", $r0, "}, {", $r0, "}, {p}\n",
            $("umulh {p}, {", $x, "}, {", $y, "}\n",
            "adcs {", $r, "}, {", $r, "}, {p}\n",)*
            "umulh {p}, {", $x, "}, {x7}\n",
            "adc {", $new, "}, {", $new, "}, {p}",
        )
    };
}

/// Adds the products `x[j] x[k] 2^(64 (j + k))` with `j < k` to `t`, whose first word it leaves alone. Returns the
/// eight words above `t`.
#[inline(always)]
pub(super) fn square_block(t: &mut [u64; 8], x: &[u64; 8]) -> [u64; 8] {
    let [_, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, _] = *t;
    let r0;
    // SAFETY: writes the words 1 to 7 of `t`. The registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            // The word `i` of the sum is in the register `i mod 8`.
            low_halves!("x0", "r0", "r1" "x1", "r2" "x2", "r3" "x3", "r4" "x4", "r5" "x5", "r6" "x6", "r7" "x7"),
            high_halves!("x0", "r0", "r2" "x1", "r3" "x2", "r4" "x3", "r5" "x4", "r6" "x5", "r7" "x6"),
            "stp {r1}, {r2}, [{t}, #8]",
            low_halves!("x1", "r1", "r3" "x2", "r4" "x3", "r5" "x4", "r6" "x5", "r7" "x6", "r0" "x7"),
            high_halves!("x1", "r1", "r4" "x2", "r5" "x3", "r6" "x4", "r7" "x5", "r0" "x6"),
            "stp {r3}, {r4}, [{t}, #24]",
            low_halves!("x2", "r2", "r5" "x3", "r6" "x4", "r7" "x5", "r0" "x6", "r1" "x7"),
            high_halves!("x2", "r2", "r6" "x3", "r7" "x4", "r0" "x5", "r1" "x6"),
            "stp {r5}, {r6}, [{t}, #40]",
            low_halves!("x3", "r3", "r7" "x4", "r0" "x5", "r1" "x6", "r2" "x7"),
            high_halves!("x3", "r3", "r0" "x4", "r1" "x5", "r2" "x6"),
            "str {r7}, [{t}, #56]",
            low_halves!("x4", "r4", "r1" "x5", "r2" "x6", "r3" "x7"),
            high_halves!("x4", "r4", "r2" "x5", "r3" "x6"),
            low_halves!("x5", "r5", "r3" "x6", "r4" "x7"),
            high_halves!("x5", "r5", "r4" "x6"),
            low_halves!("x6", "r6", "r5" "x7"),
            "umulh {p}, {x6}, {x7}",
            "add {r6}, {r6}, {p}",
            t = in(reg) t.as_mut_ptr(),
            x0 = in(reg) x[0], x1 = in(reg) x[1], x2 = in(reg) x[2], x3 = in(reg) x[3],
            x4 = in(reg) x[4], x5 = in(reg) x[5], x6 = in(reg) x[6], x7 = in(reg) x[7],
            r0 = out(reg) r0, r1 = inout(reg) r1, r2 = inout(reg) r2, r3 = inout(reg) r3,
            r4 = inout(reg) r4, r5 = inout(reg) r5, r6 = inout(reg) r6, r7 = inout(reg) t[7] => _,
            p = out(reg) _,
            options(nostack),
        );
    }
    [r0, r1, r2, r3, r4, r5, r6, 0]
}

pub(super) use super::aarch64::double_and_add_squares;
