//! Kernels modulo `p` and `n` for x86_64, on general registers only.
//!
//! No jumps, and the only addresses are those of the arguments. Corrections are selected with
//! `CMOVcc` or a mask, which no compiler sees, so they need no optimization barrier.
//! `rbx` and `rbp` are not available to inline assembly: 13 registers are left.

use super::Scalar;
use crate::nist::field::FieldParams;

// p = [-1, 2^32 - 1, 0, P3], little-endian words.
const P3: u64 = 0xffff_ffff_0000_0001;
// n = [N0, N1, -1, 2^64 - 2^32].
const N0: u64 = Scalar::MODULUS.m[0];
const N1: u64 = Scalar::MODULUS.m[1];

/// Subtracts `p` from the words `$t0..$t3, $c` if they are at least `p`. The other registers are
/// for the difference and for the second word of `p`.
macro_rules! subtract_p {
    ($t0:literal, $t1:literal, $t2:literal, $t3:literal, $c:literal,
     $d0:literal, $d1:literal, $d2:literal, $d3:literal, $p1:literal) => {
        concat!(
            "mov {", $d0, "}, {", $t0, "}\n",
            "mov {", $d1, "}, {", $t1, "}\n",
            "mov {", $d2, "}, {", $t2, "}\n",
            "mov {", $d3, "}, {", $t3, "}\n",
            // Zero-extended: 2^32 - 1.
            "mov {", $p1, ":e}, 0xffffffff\n",
            "sub {", $d0, "}, -1\n",
            "sbb {", $d1, "}, {", $p1, "}\n",
            "sbb {", $d2, "}, 0\n",
            "sbb {", $d3, "}, {p3}\n",
            "sbb {", $c, "}, 0\n",
            // No borrow: the difference is the result.
            "cmovnc {", $t0, "}, {", $d0, "}\n",
            "cmovnc {", $t1, "}, {", $d1, "}\n",
            "cmovnc {", $t2, "}, {", $d2, "}\n",
            "cmovnc {", $t3, "}, {", $d3, "}",
        )
    };
}

/// `t <- (t + u p) / 2^64` for the five words of `t`, with `u` the lowest one, as in
/// `reduce_base`. The names rotate: the new words are `$t1 $t2 $t3 $t4 $t0`.
macro_rules! round {
    ($t0:literal, $t1:literal, $t2:literal, $t3:literal, $t4:literal) => {
        concat!(
            "mov rdx, {", $t0, "}\n",
            "mov {l}, {", $t0, "}\n",
            "shl {l}, 32\n",
            "shr {", $t0, "}, 32\n",
            "add {", $t1, "}, {l}\n",
            "adc {", $t2, "}, {", $t0, "}\n",
            // MULX and MOV leave the flags alone.
            "mulx {h}, {l}, {p3}\n",
            "adc {", $t3, "}, {l}\n",
            "adc {", $t4, "}, {h}\n",
            "mov {", $t0, ":e}, 0\n",
            "adc {", $t0, "}, 0",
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

/// `a b / 2^256 mod p` for `a, b < p`.
///
/// # Safety
///
/// The processor has BMI2.
#[inline(always)]
pub(super) unsafe fn mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: reads the 32 bytes of `a` and of `b`; the registers and flags that change are
    // declared; the caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            "mov rdx, [{b}]",
            "mulx {t1}, {t0}, [{a}]",
            "mulx {t2}, {l}, [{a} + 8]",
            "mulx {t3}, {h}, [{a} + 16]",
            "mulx {t4}, {z}, [{a} + 24]",
            "add {t1}, {l}",
            "adc {t2}, {h}",
            "adc {t3}, {z}",
            "adc {t4}, 0",
            // `t < 2p` before each of the rows, so the sum is below `2p + p 2^64 < 2^320`.
            round!("t0", "t1", "t2", "t3", "t4"),
            "mov rdx, [{b} + 8]",
            row!("t1", "t2", "t3", "t4", "t0"),
            round!("t1", "t2", "t3", "t4", "t0"),
            "mov rdx, [{b} + 16]",
            row!("t2", "t3", "t4", "t0", "t1"),
            round!("t2", "t3", "t4", "t0", "t1"),
            "mov rdx, [{b} + 24]",
            row!("t3", "t4", "t0", "t1", "t2"),
            round!("t3", "t4", "t0", "t1", "t2"),
            // The words are t4 t0 t1 t2 and the carry t3.
            subtract_p!("t4", "t0", "t1", "t2", "t3", "l", "h", "a", "b", "z"),
            a = inout(reg) a.as_ptr() => _, b = inout(reg) b.as_ptr() => _,
            p3 = in(reg) P3,
            t4 = out(reg) t0, t0 = out(reg) t1, t1 = out(reg) t2, t2 = out(reg) t3,
            t3 = out(reg) _,
            l = out(reg) _, h = out(reg) _, z = out(reg) _, out("rdx") _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// One round on four words, which hold the result, see the module `arith`. The new words are
/// `$r1 $r2 $r3 $r0`.
macro_rules! short_round {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "mov rdx, {", $r0, "}\n",
            "mov {l}, {", $r0, "}\n",
            "shl {l}, 32\n",
            "shr {", $r0, "}, 32\n",
            "add {", $r1, "}, {l}\n",
            "adc {", $r2, "}, {", $r0, "}\n",
            "mulx {", $r0, "}, {l}, {p3}\n",
            "adc {", $r3, "}, {l}\n",
            "adc {", $r0, "}, 0",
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

/// `a^2 / 2^256 mod p` for `a < p`.
///
/// # Safety
///
/// The processor has BMI2.
#[inline(always)]
pub(super) unsafe fn square(a: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: reads the 32 bytes of `a`; the registers and flags that change are declared; the
    // caller checked for the instructions.
    unsafe {
        core::arch::asm!(
            square_product!("a"),
            short_round!("t0", "t1", "t2", "t3"),
            short_round!("t1", "t2", "t3", "t0"),
            short_round!("t2", "t3", "t0", "t1"),
            short_round!("t3", "t0", "t1", "t2"),
            "add {t0}, {t4}",
            "adc {t1}, {t5}",
            "adc {t2}, {t6}",
            "adc {t3}, {t7}",
            "mov {h:e}, 0",
            "adc {h}, 0",
            subtract_p!("t0", "t1", "t2", "t3", "h", "t4", "t5", "t6", "t7", "l"),
            a = in(reg) a.as_ptr(),
            p3 = in(reg) P3,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a + b mod p` for `a, b < p`.
///
/// # Safety
///
/// None needed: every x86_64 processor has the instructions.
#[inline(always)]
pub(super) unsafe fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: reads the 32 bytes of `b`; the registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            "add {t0}, [{b}]",
            "adc {t1}, [{b} + 8]",
            "adc {t2}, [{b} + 16]",
            "adc {t3}, [{b} + 24]",
            "mov {c:e}, 0",
            "adc {c}, 0",
            subtract_p!("t0", "t1", "t2", "t3", "c", "d0", "d1", "d2", "d3", "b"),
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b = inout(reg) b.as_ptr() => _,
            p3 = in(reg) P3,
            c = out(reg) _,
            d0 = out(reg) _, d1 = out(reg) _, d2 = out(reg) _, d3 = out(reg) _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a - b mod p` for `a, b < p`: adds `p` under the mask of the borrow.
///
/// # Safety
///
/// None needed: every x86_64 processor has the instructions.
#[inline(always)]
pub(super) unsafe fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `add`.
    unsafe {
        core::arch::asm!(
            "sub {t0}, [{b}]",
            "sbb {t1}, [{b} + 8]",
            "sbb {t2}, [{b} + 16]",
            "sbb {t3}, [{b} + 24]",
            // All ones if there was a borrow. The words of p under it: m, m mod 2^32, 0, m & P3.
            "sbb {m}, {m}",
            "mov {w:e}, {m:e}",
            "and {p3}, {m}",
            "add {t0}, {m}",
            "adc {t1}, {w}",
            "adc {t2}, 0",
            "adc {t3}, {p3}",
            t0 = inout(reg) a[0] => t0, t1 = inout(reg) a[1] => t1,
            t2 = inout(reg) a[2] => t2, t3 = inout(reg) a[3] => t3,
            b = in(reg) b.as_ptr(),
            p3 = inout(reg) P3 => _,
            m = out(reg) _, w = out(reg) _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `r <- (r + u n) / 2^64` with `u = -r / n mod 2^64`, as in `reduce_scalar`. The names rotate:
/// the new words are `$r1 $r2 $r3 $r0`. Uses `l`, `h`, `z` and `rdx`.
///
/// The words of `u n / 2^64`, rounded down, are `h`, `l`, `rdx` and `$r0`: first those of
/// `u (N0 + N1 2^64) / 2^64` in `h` and `l`, then `u (2^128 - 2^96 + 2^64 - 1) 2^64` is added. The
/// lowest word of the sum `r + u n` is 0, so its carry is 1 unless the lowest word of `r` is 0.
macro_rules! scalar_round {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "movabs rdx, {k}\n",
            "imul rdx, {", $r0, "}\n",
            "movabs {h}, {n0}\n",
            // With one destination MULX keeps the high half.
            "mulx {h}, {h}, {h}\n",
            "movabs {z}, {n1}\n",
            "mulx {l}, {z}, {z}\n",
            // Sets the carry if the word is not 0.
            "neg {", $r0, "}\n",
            "adc {h}, {z}\n",
            "adc {l}, 0\n",
            "mov {z}, rdx\n",
            "shr {z}, 32\n",
            "mov {", $r0, "}, rdx\n",
            "sub {", $r0, "}, {z}\n",
            "mov {z}, rdx\n",
            "shl {z}, 32\n",
            "sub {l}, rdx\n",
            "sbb rdx, {z}\n",
            "sbb {", $r0, "}, 0\n",
            "add {", $r1, "}, {h}\n",
            "adc {", $r2, "}, {l}\n",
            "adc {", $r3, "}, rdx\n",
            "adc {", $r0, "}, 0",
        )
    };
}

/// Reduces the eight words `t0..t6` and `$t7` modulo `n`.
macro_rules! scalar_reduce {
    ($t7:literal) => {
        concat!(
            scalar_round!("t0", "t1", "t2", "t3"),
            "\n",
            scalar_round!("t1", "t2", "t3", "t0"),
            "\n",
            scalar_round!("t2", "t3", "t0", "t1"),
            "\n",
            scalar_round!("t3", "t0", "t1", "t2"),
            "\n",
            "add {t0}, {t4}\n",
            "adc {t1}, {t5}\n",
            "adc {t2}, {t6}\n",
            "adc {t3}, {", $t7, "}\n",
            "mov {h:e}, 0\n",
            "adc {h}, 0\n",
            "mov {t4}, {t0}\n",
            "mov {t5}, {t1}\n",
            "mov {t6}, {t2}\n",
            "mov {l}, {t3}\n",
            "movabs {z}, {n0}\n",
            "sub {t4}, {z}\n",
            "movabs {z}, {n1}\n",
            "sbb {t5}, {z}\n",
            "sbb {t6}, -1\n",
            "movabs {z}, 0xffffffff00000000\n",
            "sbb {l}, {z}\n",
            "sbb {h}, 0\n",
            // No borrow: the difference is the result.
            "cmovnc {t0}, {t4}\n",
            "cmovnc {t1}, {t5}\n",
            "cmovnc {t2}, {t6}\n",
            "cmovnc {t3}, {l}",
        )
    };
}

/// `a b / 2^256 mod n` for `a, b < n`.
///
/// # Safety
///
/// The processor has BMI2.
#[inline(always)]
pub(super) unsafe fn mul_scalar(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `mul`.
    unsafe {
        core::arch::asm!(
            "mov rdx, [{b}]",
            "mulx {t1}, {t0}, [{a}]",
            "mulx {t2}, {l}, [{a} + 8]",
            "mulx {t3}, {h}, [{a} + 16]",
            "mulx {t4}, {z}, [{a} + 24]",
            "add {t1}, {l}",
            "adc {t2}, {h}",
            "adc {t3}, {z}",
            "adc {t4}, 0",
            // Each sum is a product of `a` and the words of `b` so far: five words hold its top.
            "mov rdx, [{b} + 8]",
            "mov {t5:e}, 0",
            row!("t1", "t2", "t3", "t4", "t5"),
            "mov rdx, [{b} + 16]",
            "mov {t6:e}, 0",
            row!("t2", "t3", "t4", "t5", "t6"),
            // The last word goes to the register of `b`, which is not needed any more.
            "mov rdx, [{b} + 24]",
            "mov {b:e}, 0",
            row!("t3", "t4", "t5", "t6", "b"),
            scalar_reduce!("b"),
            a = in(reg) a.as_ptr(), b = inout(reg) b.as_ptr() => _,
            k = const Scalar::MODULUS.n0, n0 = const N0, n1 = const N1,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _,
            l = out(reg) _, h = out(reg) _, z = out(reg) _, out("rdx") _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}

/// `a^2 / 2^256 mod n` for `a < n`.
///
/// # Safety
///
/// The processor has BMI2.
#[inline(always)]
pub(super) unsafe fn square_scalar(a: &[u64; 4]) -> [u64; 4] {
    let (t0, t1, t2, t3): (u64, u64, u64, u64);
    // SAFETY: as in `square`.
    unsafe {
        core::arch::asm!(
            square_product!("z"),
            scalar_reduce!("t7"),
            // `a` is not needed after the product.
            z = inout(reg) a.as_ptr() => _,
            k = const Scalar::MODULUS.n0, n0 = const N0, n1 = const N1,
            t0 = out(reg) t0, t1 = out(reg) t1, t2 = out(reg) t2, t3 = out(reg) t3,
            t4 = out(reg) _, t5 = out(reg) _, t6 = out(reg) _, t7 = out(reg) _,
            l = out(reg) _, h = out(reg) _, out("rdx") _,
            options(pure, readonly, nostack),
        );
    }
    [t0, t1, t2, t3]
}
