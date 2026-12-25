//! Kernels for x86_64 with BMI2: general registers only, no jumps. `rbx` and `rbp` are not
//! available to inline assembly: 13 registers are left.

/// Folds the product in `t0..t7` to a tight value in `t0..t3`.
///
/// `low + 38 high` is below `39 * 2^256`, so the word above, `t4`, is at most 38. What lies above
/// bit 255 is then at most 77 and comes back 19 times: the value is below `2^255 + 19 * 77`.
macro_rules! reduce {
    () => {
        concat!(
            "mov edx, 38\n",
            "mulx {h}, {l}, {t4}\n",
            "mov {t4:e}, 0\n",
            "add {t0}, {l}\n",
            "adc {t1}, {h}\n",
            "mulx {h}, {l}, {t6}\n",
            "adc {t2}, {l}\n",
            "adc {t3}, {h}\n",
            "adc {t4}, 0\n",
            "mulx {h}, {l}, {t5}\n",
            "add {t1}, {l}\n",
            "adc {t2}, {h}\n",
            "mulx {h}, {l}, {t7}\n",
            "adc {t3}, {l}\n",
            "adc {t4}, {h}\n",
            fold!("t4"),
        )
    };
}

/// Takes the bits from 255 on, in `$v` and the top bit of `t3`, away and adds them 19 times.
macro_rules! fold {
    ($v:literal) => {
        concat!(
            "shld {", $v, "}, {t3}, 1\n",
            "btr {t3}, 63\n",
            "imul {", $v, "}, {", $v, "}, 19\n",
            "add {t0}, {", $v, "}\n",
            "adc {t1}, 0\n",
            "adc {t2}, 0\n",
            "adc {t3}, 0",
        )
    };
}

/// `t <- t + a rdx` for the five words of `t`. First come the products of the words 0 and 2 of `a`,
/// then those of 1 and 3: the halves of each pair lie side by side, so one carry chain takes them
/// all, and `MULX` leaves its flag alone. The caller shows that the sum is below `2^320`.
macro_rules! row {
    ($t0:literal, $t1:literal, $t2:literal, $t3:literal, $t4:literal) => {
        concat!(
            "mulx {h}, {l}, [{a}]\n",
            "add {", $t0, "}, {l}\n",
            "adc {", $t1, "}, {h}\n",
            "mulx {h}, {l}, [{a} + 16]\n",
            "adc {", $t2, "}, {l}\n",
            "adc {", $t3, "}, {h}\n",
            "adc {", $t4, "}, 0\n",
            "mulx {h}, {l}, [{a} + 8]\n",
            "add {", $t1, "}, {l}\n",
            "adc {", $t2, "}, {h}\n",
            "mulx {h}, {l}, [{a} + 24]\n",
            "adc {", $t3, "}, {l}\n",
            "adc {", $t4, "}, {h}",
        )
    };
}

/// The square of the words at `$a` in `t0..t7`. Uses `l`, `h` and `rdx`.
macro_rules! square_product {
    ($a:literal) => {
        concat!(
            // The products of different words, in t1..t6. The sum fits, so t5 and t6 take the
            // last carries.
            "mov rdx, [{", $a, "}]\n",
            "mulx {t2}, {t1}, [{", $a, "} + 8]\n",
            "mulx {t3}, {l}, [{", $a, "} + 16]\n",
            "mulx {t4}, {t0}, [{", $a, "} + 24]\n",
            "add {t2}, {l}\n",
            "adc {t3}, {t0}\n",
            "adc {t4}, 0\n",
            "mov rdx, [{", $a, "} + 8]\n",
            "mulx {t0}, {l}, [{", $a, "} + 16]\n",
            "mulx {t5}, {t7}, [{", $a, "} + 24]\n",
            "add {t3}, {l}\n",
            "adc {t4}, {t0}\n",
            "adc {t5}, 0\n",
            "mov rdx, [{", $a, "} + 16]\n",
            "mulx {t6}, {l}, [{", $a, "} + 24]\n",
            "add {t4}, {t7}\n",
            "adc {t5}, {l}\n",
            "adc {t6}, 0\n",
            // Twice that.
            "xor {t7:e}, {t7:e}\n",
            "add {t1}, {t1}\n",
            "adc {t2}, {t2}\n",
            "adc {t3}, {t3}\n",
            "adc {t4}, {t4}\n",
            "adc {t5}, {t5}\n",
            "adc {t6}, {t6}\n",
            "adc {t7}, 0\n",
            // The squares of the words. MOV and MULX leave the carry alone.
            "mov rdx, [{", $a, "}]\n",
            "mulx {l}, {t0}, rdx\n",
            "add {t1}, {l}\n",
            "mov rdx, [{", $a, "} + 8]\n",
            "mulx {h}, {l}, rdx\n",
            "adc {t2}, {l}\n",
            "adc {t3}, {h}\n",
            "mov rdx, [{", $a, "} + 16]\n",
            "mulx {h}, {l}, rdx\n",
            "adc {t4}, {l}\n",
            "adc {t5}, {h}\n",
            "mov rdx, [{", $a, "} + 24]\n",
            "mulx {h}, {l}, rdx\n",
            "adc {t6}, {l}\n",
            "adc {t7}, {h}",
        )
    };
}

/// `a b`, tight, for any `a` and `b`.
#[inline(always)]
pub(super) fn mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    unsafe {
        core::arch::asm!(
            "mov rdx, [{b}]",
            "mulx {t1}, {t0}, [{a}]",
            "mulx {t2}, {t5}, [{a} + 8]",
            "mulx {t3}, {t6}, [{a} + 16]",
            "mulx {t4}, {t7}, [{a} + 24]",
            "add {t1}, {t5}",
            "adc {t2}, {t6}",
            "adc {t3}, {t7}",
            "adc {t4}, 0",
            "mov rdx, [{b} + 8]",
            "xor {t5:e}, {t5:e}",
            row!("t1", "t2", "t3", "t4", "t5"),
            "mov rdx, [{b} + 16]",
            "xor {t6:e}, {t6:e}",
            row!("t2", "t3", "t4", "t5", "t6"),
            "mov rdx, [{b} + 24]",
            "xor {t7:e}, {t7:e}",
            row!("t3", "t4", "t5", "t6", "t7"),
            reduce!(),
            a = in(reg) a.as_ptr(), b = in(reg) b.as_ptr(),
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a^2`, tight, for any `a`.
#[inline(always)]
pub(super) fn square(a: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    unsafe {
        core::arch::asm!(
            square_product!("a"),
            reduce!(),
            a = in(reg) a.as_ptr(),
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a c` for any `a` and `c < 2^20`. The word above the product is below `2^20`, so the value is
/// below `2^255 + 19 * 2^21 < 2^255 + 2^26`.
#[inline(always)]
pub(super) fn mul_small(a: &[u64; 4], c: u64) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    unsafe {
        core::arch::asm!(
            "mulx {t1}, {t0}, [{a}]",
            "mulx {t3}, {t2}, [{a} + 16]",
            "mulx {h}, {l}, [{a} + 8]",
            "add {t1}, {l}",
            "adc {t2}, {h}",
            "mulx {h}, {l}, [{a} + 24]",
            "adc {t3}, {l}",
            "adc {h}, 0",
            fold!("h"),
            a = in(reg) a.as_ptr(), in("rdx") c,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            l = out(reg) _, h = out(reg) _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a + b` for a tight `b`.
#[inline(always)]
pub(super) fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    unsafe {
        core::arch::asm!(
            "add {t0}, [{b}]",
            "adc {t1}, [{b} + 8]",
            "adc {t2}, [{b} + 16]",
            "adc {t3}, [{b} + 24]",
            "sbb {c}, {c}",
            "and {c:e}, 38",
            "add {t0}, {c}",
            "adc {t1}, 0",
            "adc {t2}, 0",
            "adc {t3}, 0",
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b = in(reg) b.as_ptr(), c = out(reg) _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a - b` for a tight `b`.
#[inline(always)]
pub(super) fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    unsafe {
        core::arch::asm!(
            "sub {t0}, [{b}]",
            "sbb {t1}, [{b} + 8]",
            "sbb {t2}, [{b} + 16]",
            "sbb {t3}, [{b} + 24]",
            "sbb {c}, {c}",
            "and {c:e}, 38",
            "sub {t0}, {c}",
            "sbb {t1}, 0",
            "sbb {t2}, 0",
            "sbb {t3}, 0",
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b = in(reg) b.as_ptr(), c = out(reg) _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}
