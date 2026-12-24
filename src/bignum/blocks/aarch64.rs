//! Kernels for AArch64: base instructions on general registers only.
//!
//! The only jumps close loops over the public length, and all addresses depend on it alone.

/// `r <- (t_j + r + x b_j) / 2^64` for the four words of `r`, with `b_j` in `$b` and `t_j` in
/// `$t`, which gets the lowest word of the sum. The names rotate: the new words are
/// `$r1 $r2 $r3 $r0`.
///
/// First come the products with the words 0 and 2 of `x`, then those with 1 and 3: the halves of
/// each pair lie side by side, so one carry chain takes them all. With `r < 2^256` the sum is at
/// most `2^64 - 1 + 2^256 - 1 + (2^256 - 1) (2^64 - 1) = 2^320 - 1`, so five words hold it: the
/// last addition of the second chain has no carry, and the new `r` is below `2^256` again.
macro_rules! step {
    ($b:literal, $t:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "mul {l0}, {x0}, {", $b, "}\n",
            "umulh {h0}, {x0}, {", $b, "}\n",
            "mul {l2}, {x2}, {", $b, "}\n",
            "umulh {h2}, {x2}, {", $b, "}\n",
            "mul {l1}, {x1}, {", $b, "}\n",
            "umulh {h1}, {x1}, {", $b, "}\n",
            "mul {l3}, {x3}, {", $b, "}\n",
            "umulh {h3}, {x3}, {", $b, "}\n",
            // The high half of a product is at most 2^64 - 2: no carry.
            "adds {l0}, {l0}, {", $t, "}\n",
            "adc {h0}, {h0}, xzr\n",
            "adds {", $t, "}, {", $r0, "}, {l0}\n",
            "adcs {", $r1, "}, {", $r1, "}, {h0}\n",
            "adcs {", $r2, "}, {", $r2, "}, {l2}\n",
            "adcs {", $r3, "}, {", $r3, "}, {h2}\n",
            "adc {", $r0, "}, xzr, xzr\n",
            "adds {", $r1, "}, {", $r1, "}, {l1}\n",
            "adcs {", $r2, "}, {", $r2, "}, {h1}\n",
            "adcs {", $r3, "}, {", $r3, "}, {l3}\n",
            "adc {", $r0, "}, {", $r0, "}, {h3}",
        )
    };
}

/// `t <- t + r + x b`, see the module `blocks`. Returns the four words above `t`.
#[inline(always)]
pub(super) fn row(t: &mut [u64], x: &[u64; 4], b: &[u64], r: [u64; 4]) -> [u64; 4] {
    let [mut r0, mut r1, mut r2, mut r3] = r;
    assert!(t.len() == b.len() && !b.is_empty() && b.len().is_multiple_of(4));
    // SAFETY: reads the words of `b` and changes those of `t`: the loop takes four words of both
    // at a time, and their number is a multiple of that and not 0. The registers and flags that
    // change are declared, and every AArch64 processor has these instructions.
    unsafe {
        core::arch::asm!(
            "2:",
            "ldp {b0}, {b1}, [{b}], #16",
            "ldp {t0}, {t1}, [{t}]",
            step!("b0", "t0", "r0", "r1", "r2", "r3"),
            step!("b1", "t1", "r1", "r2", "r3", "r0"),
            "stp {t0}, {t1}, [{t}], #16",
            "ldp {b0}, {b1}, [{b}], #16",
            "ldp {t0}, {t1}, [{t}]",
            step!("b0", "t0", "r2", "r3", "r0", "r1"),
            step!("b1", "t1", "r3", "r0", "r1", "r2"),
            "stp {t0}, {t1}, [{t}], #16",
            "sub {n}, {n}, #4",
            "cbnz {n}, 2b",
            t = inout(reg) t.as_mut_ptr() => _,
            b = inout(reg) b.as_ptr() => _,
            n = inout(reg) b.len() => _,
            x0 = in(reg) x[0], x1 = in(reg) x[1], x2 = in(reg) x[2], x3 = in(reg) x[3],
            r0 = inout(reg) r0, r1 = inout(reg) r1, r2 = inout(reg) r2, r3 = inout(reg) r3,
            b0 = out(reg) _, b1 = out(reg) _, t0 = out(reg) _, t1 = out(reg) _,
            l0 = out(reg) _, h0 = out(reg) _, l1 = out(reg) _, h1 = out(reg) _,
            l2 = out(reg) _, h2 = out(reg) _, l3 = out(reg) _, h3 = out(reg) _,
            options(nostack),
        );
    }
    [r0, r1, r2, r3]
}

/// `t <- 2 t + (the sum of a[i]^2 2^(128 i))`, which the caller knows to fit `t`.
///
/// `EXTR` doubles: it takes 63 bits of a word and the top bit of the word below. So the carry flag
/// belongs to the addition alone, from the first word to the last: nothing else here changes it.
#[inline(always)]
pub(super) fn double_and_add_squares(t: &mut [u64], a: &[u64]) {
    assert!(t.len() == 2 * a.len() && !a.is_empty() && a.len().is_multiple_of(2));
    // SAFETY: reads the words of `a` and changes those of `t`: the loop takes two words of `a` and
    // four of `t` at a time, and the number of words of `a` is a multiple of that and not 0. The
    // registers and flags that change are declared, and every AArch64 processor has these
    // instructions.
    unsafe {
        core::arch::asm!(
            // Clears the carry.
            "cmn xzr, xzr",
            "2:",
            "ldp {a0}, {a1}, [{a}], #16",
            "ldp {p0}, {p1}, [{t}]",
            "ldp {p2}, {p3}, [{t}, #16]",
            "mul {l0}, {a0}, {a0}",
            "umulh {h0}, {a0}, {a0}",
            "mul {l1}, {a1}, {a1}",
            "umulh {h1}, {a1}, {a1}",
            "extr {below}, {p0}, {below}, #63",
            "extr {p0}, {p1}, {p0}, #63",
            "extr {p1}, {p2}, {p1}, #63",
            "extr {p2}, {p3}, {p2}, #63",
            "adcs {l0}, {l0}, {below}",
            "adcs {h0}, {h0}, {p0}",
            "adcs {l1}, {l1}, {p1}",
            "adcs {h1}, {h1}, {p2}",
            "mov {below}, {p3}",
            "stp {l0}, {h0}, [{t}], #16",
            "stp {l1}, {h1}, [{t}], #16",
            "sub {n}, {n}, #2",
            "cbnz {n}, 2b",
            t = inout(reg) t.as_mut_ptr() => _,
            a = inout(reg) a.as_ptr() => _,
            n = inout(reg) a.len() => _,
            below = inout(reg) 0u64 => _,
            a0 = out(reg) _, a1 = out(reg) _,
            p0 = out(reg) _, p1 = out(reg) _, p2 = out(reg) _, p3 = out(reg) _,
            l0 = out(reg) _, h0 = out(reg) _, l1 = out(reg) _, h1 = out(reg) _,
            options(nostack),
        );
    }
}

/// `out <- a - b`. Returns the borrow, 0 or 1.
#[inline(always)]
pub(super) fn sub(out: &mut [u64], a: &[u64], b: &[u64]) -> u64 {
    assert!(out.len() == a.len() && out.len() == b.len());
    assert!(!a.is_empty() && a.len().is_multiple_of(4));
    let borrow: u64;
    // SAFETY: reads the words of `a` and `b` and writes those of `out`, four at a time, and their
    // number is a multiple of that and not 0. The registers and flags that change are declared,
    // and every AArch64 processor has these instructions.
    unsafe {
        core::arch::asm!(
            // Sets the carry, which means no borrow. Only SBCS changes it afterwards.
            "cmp xzr, xzr",
            "2:",
            "ldp {a0}, {a1}, [{a}], #16",
            "ldp {b0}, {b1}, [{b}], #16",
            "sbcs {a0}, {a0}, {b0}",
            "sbcs {a1}, {a1}, {b1}",
            "stp {a0}, {a1}, [{out}], #16",
            "ldp {a0}, {a1}, [{a}], #16",
            "ldp {b0}, {b1}, [{b}], #16",
            "sbcs {a0}, {a0}, {b0}",
            "sbcs {a1}, {a1}, {b1}",
            "stp {a0}, {a1}, [{out}], #16",
            "sub {n}, {n}, #4",
            "cbnz {n}, 2b",
            "cset {n}, cc",
            a = inout(reg) a.as_ptr() => _,
            b = inout(reg) b.as_ptr() => _,
            out = inout(reg) out.as_mut_ptr() => _,
            n = inout(reg) a.len() as u64 => borrow,
            a0 = out(reg) _, a1 = out(reg) _, b0 = out(reg) _, b1 = out(reg) _,
            options(nostack),
        );
    }
    borrow
}
