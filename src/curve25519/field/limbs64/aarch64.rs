//! Kernels for AArch64: base instructions on general registers only, no jumps.

/// Folds the product in `t0..t7` to a tight value in `t0..t3`.
///
/// `low + 38 high` is below `39 * 2^256`, so the word above, `v`, is at most 38. What lies above
/// bit 255 is then at most 77 and comes back 19 times: the value is below `2^255 + 19 * 77`.
macro_rules! reduce {
    () => {
        concat!(
            "mul {l}, {t4}, {c}\n",
            "mul {h}, {t5}, {c}\n",
            "mul {w}, {t6}, {c}\n",
            "mul {v}, {t7}, {c}\n",
            "adds {t0}, {t0}, {l}\n",
            "adcs {t1}, {t1}, {h}\n",
            "adcs {t2}, {t2}, {w}\n",
            "adcs {t3}, {t3}, {v}\n",
            // Multiplications leave the flags alone.
            "umulh {l}, {t4}, {c}\n",
            "umulh {h}, {t5}, {c}\n",
            "umulh {w}, {t6}, {c}\n",
            "umulh {v}, {t7}, {c}\n",
            "adc {v}, {v}, xzr\n",
            "adds {t1}, {t1}, {l}\n",
            "adcs {t2}, {t2}, {h}\n",
            "adcs {t3}, {t3}, {w}\n",
            "adc {v}, {v}, xzr\n",
            fold!(),
        )
    };
}

/// Takes the bits from 255 on, in `v` and the top bit of `t3`, away and adds them 19 times.
macro_rules! fold {
    () => {
        concat!(
            "extr {v}, {v}, {t3}, #63\n",
            "and {t3}, {t3}, #0x7fffffffffffffff\n",
            // 19 v = v + 2 (v + 8 v)
            "add {l}, {v}, {v}, lsl #3\n",
            "add {v}, {v}, {l}, lsl #1\n",
            "adds {t0}, {t0}, {v}\n",
            "adcs {t1}, {t1}, xzr\n",
            "adcs {t2}, {t2}, xzr\n",
            "adc {t3}, {t3}, xzr",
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

/// `a b`, tight, for any `a` and `b`.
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
            c = in(reg) 38u64,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a^2`, tight, for any `a`.
#[inline(always)]
pub(super) fn square(a: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            square_product!(),
            reduce!(),
            a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
            c = in(reg) 38u64,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a c` for any `a` and `c < 2^20`. The word above the product is below `2^20`, so the value is
/// below `2^255 + 19 * 2^21 < 2^255 + 2^26`.
#[inline(always)]
pub(super) fn mul_small(a: &[u64; 4], c: u64) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            "mul {t0}, {a0}, {c}",
            "umulh {l}, {a0}, {c}",
            "mul {t1}, {a1}, {c}",
            "umulh {h}, {a1}, {c}",
            "mul {t2}, {a2}, {c}",
            "umulh {w}, {a2}, {c}",
            "mul {t3}, {a3}, {c}",
            "umulh {v}, {a3}, {c}",
            "adds {t1}, {t1}, {l}",
            "adcs {t2}, {t2}, {h}",
            "adcs {t3}, {t3}, {w}",
            "adc {v}, {v}, xzr",
            fold!(),
            a0 = in(reg) a[0], a1 = in(reg) a[1], a2 = in(reg) a[2], a3 = in(reg) a[3],
            c = in(reg) c,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            l = out(reg) _, h = out(reg) _, w = out(reg) _, v = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a + b` for a tight `b`.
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
            "csel {c}, {c}, xzr, cs",
            "adds {t0}, {t0}, {c}",
            "adcs {t1}, {t1}, xzr",
            "adcs {t2}, {t2}, xzr",
            "adc {t3}, {t3}, xzr",
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            c = inout(reg) 38u64 => _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a - b` for a tight `b`.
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
            "csel {c}, {c}, xzr, cc",
            "subs {t0}, {t0}, {c}",
            "sbcs {t1}, {t1}, xzr",
            "sbcs {t2}, {t2}, xzr",
            "sbc {t3}, {t3}, xzr",
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            c = inout(reg) 38u64 => _,
            options(pure, nomem, nostack),
        );
    }
    [t0, t1, t2, t3]
}
