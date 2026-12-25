//! The product and the square of integers of four words, as parts of assembly kernels for AArch64:
//! P-256 and Curve25519 only differ in the reduction that follows.
//!
//! The operands of the kernel are the registers `a0..a3` and `b0..b3`, `t0..t7` for the result, and
//! `l`, `h`, `w` and `v` for halves of products. Base instructions on general registers, no jumps.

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

pub(crate) use {product, row, square_product};
