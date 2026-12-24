//! Kernels for x86_64, on general registers only.
//!
//! The only jumps close loops over the public length, and all addresses depend on it alone.
//! `rbx` and `rbp` are not available to inline assembly: 13 registers are left. `ADCX` and `ADOX`
//! would save carries, but Valgrind does not report them, so the check of the compiled code would
//! never see such a kernel.

/// `r <- (t[$at] + r + x b[$at]) / 2^64` for the four words of `r`; the lowest word of the sum
/// goes to `t[$at]`. The names rotate: the new words are `$r1 $r2 $r3 $r0`.
///
/// First come the products with the words 0 and 2 of `x`, then those with 1 and 3: the halves of
/// each pair lie side by side, so one carry chain takes them all, and `MULX` and `MOV` leave its
/// flag alone. With `r < 2^256` the sum is at most
/// `2^64 - 1 + 2^256 - 1 + (2^256 - 1) (2^64 - 1) = 2^320 - 1`, so five words hold it: the last
/// addition of the second chain has no carry, and the new `r` is below `2^256` again.
macro_rules! step {
    ($at:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "mov rdx, [{b} + ", $at, "]\n",
            "mulx {h}, {l}, [{x}]\n",
            // The high half of a product is at most 2^64 - 2: no carry.
            "add {l}, [{t} + ", $at, "]\n",
            "adc {h}, 0\n",
            "add {", $r0, "}, {l}\n",
            "mov [{t} + ", $at, "], {", $r0, "}\n",
            "mov {", $r0, ":e}, 0\n",
            "adc {", $r1, "}, {h}\n",
            "mulx {h}, {l}, [{x} + 16]\n",
            "adc {", $r2, "}, {l}\n",
            "adc {", $r3, "}, {h}\n",
            "adc {", $r0, "}, 0\n",
            "mulx {h}, {l}, [{x} + 8]\n",
            "add {", $r1, "}, {l}\n",
            "adc {", $r2, "}, {h}\n",
            "mulx {h}, {l}, [{x} + 24]\n",
            "adc {", $r3, "}, {l}\n",
            "adc {", $r0, "}, {h}",
        )
    };
}

/// `t <- t + r + x b`, see the module `blocks`. Returns the four words above `t`.
///
/// # Safety
///
/// The processor has BMI2.
#[inline(always)]
pub(super) unsafe fn row(t: &mut [u64], x: &[u64; 4], b: &[u64], r: [u64; 4]) -> [u64; 4] {
    let [mut r0, mut r1, mut r2, mut r3] = r;
    assert!(t.len() == b.len() && !b.is_empty() && b.len().is_multiple_of(4));
    // SAFETY: reads the words of `b` and `x` and changes those of `t`: the loop takes four words
    // of `b` and `t` at a time, and their number is a multiple of that and not 0. The registers
    // and flags that change are declared; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            "2:",
            step!("0", "r0", "r1", "r2", "r3"),
            step!("8", "r1", "r2", "r3", "r0"),
            step!("16", "r2", "r3", "r0", "r1"),
            step!("24", "r3", "r0", "r1", "r2"),
            "add {b}, 32",
            "add {t}, 32",
            "sub {n}, 4",
            "jnz 2b",
            t = inout(reg) t.as_mut_ptr() => _,
            b = inout(reg) b.as_ptr() => _,
            n = inout(reg) b.len() => _,
            x = in(reg) x.as_ptr(),
            r0 = inout(reg) r0, r1 = inout(reg) r1, r2 = inout(reg) r2, r3 = inout(reg) r3,
            l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(nostack),
        );
    }
    [r0, r1, r2, r3]
}

/// `t <- 2 t + (the sum of a[i]^2 2^(128 i))`, which the caller knows to fit `t`.
///
/// Two carries go from word to word, that of the doubling in `d` and that of the addition in `c`.
/// Between the chains they are kept as 0 or -1, and adding such a value to itself puts it back
/// into the carry flag.
///
/// # Safety
///
/// The processor has BMI2.
#[inline(always)]
pub(super) unsafe fn double_and_add_squares(t: &mut [u64], a: &[u64]) {
    assert!(t.len() == 2 * a.len() && !a.is_empty() && a.len().is_multiple_of(2));
    // SAFETY: reads the words of `a` and changes those of `t`: the loop takes two words of `a` and
    // four of `t` at a time, and the number of words of `a` is a multiple of that and not 0. The
    // registers and flags that change are declared; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            "2:",
            "mov {p0}, [{t}]",
            "mov {p1}, [{t} + 8]",
            "mov {p2}, [{t} + 16]",
            "mov {p3}, [{t} + 24]",
            "add {d}, {d}",
            "adc {p0}, {p0}",
            "adc {p1}, {p1}",
            "adc {p2}, {p2}",
            "adc {p3}, {p3}",
            "sbb {d}, {d}",
            "mov rdx, [{a}]",
            "mulx {h}, {l}, rdx",
            "add {c}, {c}",
            "adc {p0}, {l}",
            "adc {p1}, {h}",
            // MOV and MULX leave the carry alone.
            "mov rdx, [{a} + 8]",
            "mulx {h}, {l}, rdx",
            "adc {p2}, {l}",
            "adc {p3}, {h}",
            "sbb {c}, {c}",
            "mov [{t}], {p0}",
            "mov [{t} + 8], {p1}",
            "mov [{t} + 16], {p2}",
            "mov [{t} + 24], {p3}",
            "add {a}, 16",
            "add {t}, 32",
            "sub {n}, 2",
            "jnz 2b",
            t = inout(reg) t.as_mut_ptr() => _,
            a = inout(reg) a.as_ptr() => _,
            n = inout(reg) a.len() => _,
            d = inout(reg) 0u64 => _, c = inout(reg) 0u64 => _,
            p0 = out(reg) _, p1 = out(reg) _, p2 = out(reg) _, p3 = out(reg) _,
            l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(nostack),
        );
    }
}

/// `out <- a - b`. Returns the borrow, 0 or 1.
///
/// # Safety
///
/// None needed: every x86_64 processor has the instructions.
#[inline(always)]
pub(super) unsafe fn sub(out: &mut [u64], a: &[u64], b: &[u64]) -> u64 {
    assert!(out.len() == a.len() && out.len() == b.len());
    assert!(!a.is_empty() && a.len().is_multiple_of(4));
    let borrow: u64;
    // SAFETY: reads the words of `a` and `b` and writes those of `out`, four at a time, and their
    // number is a multiple of that and not 0. The registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            // Clears the carry. LEA, MOV and DEC leave it alone.
            "xor {w:e}, {w:e}",
            "2:",
            "mov {w}, [{a}]",
            "sbb {w}, [{b}]",
            "mov [{out}], {w}",
            "mov {w}, [{a} + 8]",
            "sbb {w}, [{b} + 8]",
            "mov [{out} + 8], {w}",
            "mov {w}, [{a} + 16]",
            "sbb {w}, [{b} + 16]",
            "mov [{out} + 16], {w}",
            "mov {w}, [{a} + 24]",
            "sbb {w}, [{b} + 24]",
            "mov [{out} + 24], {w}",
            "lea {a}, [{a} + 32]",
            "lea {b}, [{b} + 32]",
            "lea {out}, [{out} + 32]",
            "dec {n}",
            "jnz 2b",
            "mov {w:e}, 0",
            "adc {w}, 0",
            a = inout(reg) a.as_ptr() => _,
            b = inout(reg) b.as_ptr() => _,
            out = inout(reg) out.as_mut_ptr() => _,
            n = inout(reg) a.len() / 4 => _,
            w = out(reg) borrow,
            options(nostack),
        );
    }
    borrow
}
