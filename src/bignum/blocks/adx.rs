//! Kernels for x86_64 with `MULX`, `ADCX` and `ADOX`, by blocks of eight words.
//!
//! `ADCX` only changes the carry flag and `ADOX` only the overflow flag, so two additions run side
//! by side: one takes the low halves of the products, the other one the high halves. `MULX`, `MOV` and
//! `LEA` change no flag.
//!
//! The only jumps close loops over the public length, and all addresses depend on it alone. The
//! kernels need 15 registers. Inline assembly may not have `rbx` and `rbp` as operands, so these two
//! are kept in vector registers meanwhile; there is no jump out and no access through them.

/// `r <- r + rdx x`, with the lowest word of the sum in `$r0` before the last line. `rbx` has the
/// high half of the first product and the first addition is done; the names rotate: the new words
/// are `$r1..$r7, $r0`.
macro_rules! products {
    ($x:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal, $r4:literal, $r5:literal, $r6:literal, $r7:literal) => {
        concat!(
            "adcx ", $r1, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 8]\n",
            "adox ", $r1, ", rax\n",
            "adcx ", $r2, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 16]\n",
            "adox ", $r2, ", rax\n",
            "adcx ", $r3, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 24]\n",
            "adox ", $r3, ", rax\n",
            "adcx ", $r4, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 32]\n",
            "adox ", $r4, ", rax\n",
            "adcx ", $r5, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 40]\n",
            "adox ", $r5, ", rax\n",
            "adcx ", $r6, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 48]\n",
            "adox ", $r6, ", rax\n",
            "adcx ", $r7, ", rbx\n",
            "mulx rbx, rax, [", $x, " + 56]\n",
            "adox ", $r7, ", rax\n",
            // The sum fits nine words, so the last carries end here.
            "mov ", $r0, "d, 0\n",
            "adcx rbx, ", $r0, "\n",
            "adox ", $r0, ", rbx",
        )
    };
}

/// `r <- (t[$at] + r + x b[$at]) / 2^64`; the lowest word of the sum goes to `t[$at]`.
///
/// With `r < 2^512` the sum is at most `2^64 - 1 + 2^512 - 1 + (2^512 - 1) (2^64 - 1) = 2^576 - 1`.
macro_rules! step {
    ($at:literal, $r0:literal, $($r:literal),*) => {
        concat!(
            "mov rdx, [rsi + ", $at, "]\n",
            // Clears both flags.
            "xor eax, eax\n",
            "mulx rbx, rax, [rcx]\n",
            "adcx ", $r0, ", [rdi + ", $at, "]\n",
            "adox ", $r0, ", rax\n",
            "mov [rdi + ", $at, "], ", $r0, "\n",
            products!("rcx", $r0, $($r),*),
        )
    };
}

/// `r <- (r + u m) / 2^64` for the lowest eight words of `m`, with the `u` that makes the lowest word of the sum
/// zero. `u` goes to `t[$at]`.
macro_rules! reduction {
    ($at:literal, $r0:literal, $($r:literal),*) => {
        concat!(
            "mov rdx, ", $r0, "\n",
            "imul rdx, rbp\n",
            "mov [rdi + ", $at, "], rdx\n",
            "xor eax, eax\n",
            "mulx rbx, rax, [rsi]\n",
            "adox ", $r0, ", rax\n",
            products!("rsi", $r0, $($r),*),
        )
    };
}

/// Calls a macro eight times with the names rotated, for the words 0 to 7.
macro_rules! eight {
    ($name:ident) => {
        concat!(
            $name!("0", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"), "\n",
            $name!("8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "r8"), "\n",
            $name!("16", "r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9"), "\n",
            $name!("24", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "r10"), "\n",
            $name!("32", "r12", "r13", "r14", "r15", "r8", "r9", "r10", "r11"), "\n",
            $name!("40", "r13", "r14", "r15", "r8", "r9", "r10", "r11", "r12"), "\n",
            $name!("48", "r14", "r15", "r8", "r9", "r10", "r11", "r12", "r13"), "\n",
            $name!("56", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "r14"),
        )
    };
}

/// `t <- t + r + x b`. Returns the eight words above `t`.
///
/// # Safety
///
/// The processor has BMI2 and ADX.
#[inline(always)]
pub(super) unsafe fn row(t: &mut [u64], x: &[u64; 8], b: &[u64], r: &mut [u64; 8]) {
    assert!(t.len() == b.len() && !b.is_empty() && b.len().is_multiple_of(8));
    // SAFETY: reads the words of `b` and `x` and changes those of `t`: the loop takes eight words
    // of `b` and `t` at a time, and their number is a multiple of that and not 0. The registers
    // and flags that change are declared or put back; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            "movq {rbx}, rbx",
            "movq {rbp}, rbp",
            "mov rbp, rax",
            "2:",
            eight!(step),
            "lea rsi, [rsi + 64]",
            "lea rdi, [rdi + 64]",
            "sub rbp, 8",
            "jnz 2b",
            "movq rbx, {rbx}",
            "movq rbp, {rbp}",
            rbx = out(xmm_reg) _,
            rbp = out(xmm_reg) _,
            inout("rdi") t.as_mut_ptr() => _,
            inout("rsi") b.as_ptr() => _,
            inout("rax") b.len() => _,
            in("rcx") x.as_ptr(),
            out("rdx") _,
            inout("r8") r[0], inout("r9") r[1], inout("r10") r[2], inout("r11") r[3],
            inout("r12") r[4], inout("r13") r[5], inout("r14") r[6], inout("r15") r[7],
            options(nostack),
        );
    }
}

/// The first round of a reduction: `(t + u m) / 2^512` for the lowest eight words `m` of the modulus, with the
/// `u < 2^512` that makes the division exact. `u` replaces `t`. `inverse` is `-1 / m mod 2^64`.
///
/// # Safety
///
/// The processor has BMI2 and ADX.
#[inline(always)]
pub(super) unsafe fn reduce_block(t: &mut [u64; 8], m: &[u64; 8], inverse: u64) -> [u64; 8] {
    let [mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7] = *t;
    // SAFETY: reads the words of `m` and writes those of `t`. The registers and flags that change are
    // declared or put back; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            "movq {rbx}, rbx",
            "movq {rbp}, rbp",
            "mov rbp, rax",
            eight!(reduction),
            "movq rbx, {rbx}",
            "movq rbp, {rbp}",
            rbx = out(xmm_reg) _,
            rbp = out(xmm_reg) _,
            in("rdi") t.as_mut_ptr(),
            in("rsi") m.as_ptr(),
            inout("rax") inverse => _,
            out("rdx") _,
            inout("r8") r0, inout("r9") r1, inout("r10") r2, inout("r11") r3,
            inout("r12") r4, inout("r13") r5, inout("r14") r6, inout("r15") r7,
            options(nostack),
        );
    }
    [r0, r1, r2, r3, r4, r5, r6, r7]
}

/// One more product of a row of [`square_block`]: `rdx x[$at]` to the words `$l` and `$h`.
macro_rules! add_product {
    ($at:literal, $l:literal, $h:literal) => {
        concat!(
            "mulx rbx, rax, [rsi + ", $at, "]\n",
            "adcx ", $l, ", rax\n",
            "adox ", $h, ", rbx\n",
        )
    };
}

/// The last product of such a row; the word `$h` is new.
macro_rules! last_product {
    ($l:literal, $h:literal) => {
        concat!(
            "mulx ", $h, ", rax, [rsi + 56]\n",
            "adcx ", $l, ", rax\n",
            "mov eax, 0\n",
            "adcx ", $h, ", rax\n",
            "adox ", $h, ", rax\n",
        )
    };
}

/// Starts such a row.
macro_rules! factor {
    ($at:literal) => {
        concat!("mov rdx, [rsi + ", $at, "]\n", "xor eax, eax\n")
    };
}

/// Adds the products `x[j] x[k] 2^(64 (j + k))` with `j < k` to `t`, whose first word it leaves alone. Returns the
/// eight words above `t`.
///
/// # Safety
///
/// The processor has BMI2 and ADX.
#[inline(always)]
pub(super) unsafe fn square_block(t: &mut [u64; 8], x: &[u64; 8]) -> [u64; 8] {
    let (r0, r1, r2, r3, r4, r5, r6): (u64, u64, u64, u64, u64, u64, u64);
    // SAFETY: reads the words of `x` and changes those of `t`. The registers and flags that change are
    // declared or put back; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            "movq {rbx}, rbx",
            // x[0] and the words 1 to 8, with those of `t` in the other chain.
            factor!("0"),
            "mulx r9, r8, [rsi + 8]",
            "adcx r8, [rdi + 8]",
            "mulx r10, rax, [rsi + 16]",
            "adox r9, rax",
            "adcx r9, [rdi + 16]",
            "mulx r11, rax, [rsi + 24]",
            "adox r10, rax",
            "adcx r10, [rdi + 24]",
            "mulx r12, rax, [rsi + 32]",
            "adox r11, rax",
            "adcx r11, [rdi + 32]",
            "mulx r13, rax, [rsi + 40]",
            "adox r12, rax",
            "adcx r12, [rdi + 40]",
            "mulx r14, rax, [rsi + 48]",
            "adox r13, rax",
            "adcx r13, [rdi + 48]",
            "mulx r15, rax, [rsi + 56]",
            "adox r14, rax",
            "adcx r14, [rdi + 56]",
            "mov eax, 0",
            "adox r15, rax",
            "adcx r15, rax",
            "mov [rdi + 8], r8",
            "mov [rdi + 16], r9",
            // x[1] and the words 3 to 9.
            factor!("8"),
            add_product!("16", "r10", "r11"),
            add_product!("24", "r11", "r12"),
            add_product!("32", "r12", "r13"),
            add_product!("40", "r13", "r14"),
            add_product!("48", "r14", "r15"),
            last_product!("r15", "r8"),
            "mov [rdi + 24], r10",
            "mov [rdi + 32], r11",
            // x[2] and the words 5 to 10.
            factor!("16"),
            add_product!("24", "r12", "r13"),
            add_product!("32", "r13", "r14"),
            add_product!("40", "r14", "r15"),
            add_product!("48", "r15", "r8"),
            last_product!("r8", "r9"),
            "mov [rdi + 40], r12",
            "mov [rdi + 48], r13",
            // x[3] and the words 7 to 11.
            factor!("24"),
            add_product!("32", "r14", "r15"),
            add_product!("40", "r15", "r8"),
            add_product!("48", "r8", "r9"),
            last_product!("r9", "r10"),
            "mov [rdi + 56], r14",
            // x[4] and the words 9 to 12.
            factor!("32"),
            add_product!("40", "r8", "r9"),
            add_product!("48", "r9", "r10"),
            last_product!("r10", "r11"),
            // x[5] and the words 11 to 13.
            factor!("40"),
            add_product!("48", "r10", "r11"),
            last_product!("r11", "r12"),
            // x[6] x[7] and the words 13 and 14.
            factor!("48"),
            last_product!("r12", "r13"),
            "movq rbx, {rbx}",
            rbx = out(xmm_reg) _,
            in("rdi") t.as_mut_ptr(),
            in("rsi") x.as_ptr(),
            out("rax") _, out("rdx") _,
            out("r15") r0, out("r8") r1, out("r9") r2, out("r10") r3,
            out("r11") r4, out("r12") r5, out("r13") r6, out("r14") _,
            options(nostack),
        );
    }
    [r0, r1, r2, r3, r4, r5, r6, 0]
}

/// Two words of [`double_and_add_squares`].
macro_rules! double {
    ($a:literal, $t0:literal, $t1:literal) => {
        concat!(
            "mov rdx, [{a} + ", $a, "]\n",
            "mulx {h}, {l}, rdx\n",
            "mov {p}, [{t} + ", $t0, "]\n",
            "mov {q}, [{t} + ", $t1, "]\n",
            "adcx {p}, {p}\n",
            "adcx {q}, {q}\n",
            "adox {p}, {l}\n",
            "adox {q}, {h}\n",
            "mov [{t} + ", $t0, "], {p}\n",
            "mov [{t} + ", $t1, "], {q}",
        )
    };
}

/// `t <- 2 t + (the sum of a[i]^2 2^(128 i))`, which the caller knows to fit `t`.
///
/// # Safety
///
/// The processor has BMI2 and ADX.
#[inline(always)]
pub(super) unsafe fn double_and_add_squares(t: &mut [u64], a: &[u64]) {
    assert!(t.len() == 2 * a.len() && !a.is_empty() && a.len().is_multiple_of(4));
    // SAFETY: reads the words of `a` and changes those of `t`: the loop takes four words of `a` and
    // eight of `t` at a time, and the number of words of `a` is a multiple of that and not 0. The
    // registers and flags that change are declared; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            // Clears both flags, which then belong to the two additions up to the end.
            "xor {l:e}, {l:e}",
            "2:",
            double!("0", "0", "8"),
            double!("8", "16", "24"),
            double!("16", "32", "40"),
            double!("24", "48", "56"),
            "lea {a}, [{a} + 32]",
            "lea {t}, [{t} + 64]",
            "lea rcx, [rcx - 1]",
            "jrcxz 3f",
            "jmp 2b",
            "3:",
            t = inout(reg) t.as_mut_ptr() => _,
            a = inout(reg) a.as_ptr() => _,
            inout("rcx") a.len() / 4 => _,
            p = out(reg) _, q = out(reg) _, l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(nostack),
        );
    }
}
