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
    ($a:literal, $t0:literal, $t1:literal, $t2:literal, $t3:literal, $t4:literal) => {
        concat!(
            "mulx {h}, {l}, [", $a, "]\n",
            "add {", $t0, "}, {l}\n",
            "adc {", $t1, "}, {h}\n",
            "mulx {h}, {l}, [", $a, " + 16]\n",
            "adc {", $t2, "}, {l}\n",
            "adc {", $t3, "}, {h}\n",
            "adc {", $t4, "}, 0\n",
            "mulx {h}, {l}, [", $a, " + 8]\n",
            "add {", $t1, "}, {l}\n",
            "adc {", $t2, "}, {h}\n",
            "mulx {h}, {l}, [", $a, " + 24]\n",
            "adc {", $t3, "}, {l}\n",
            "adc {", $t4, "}, {h}",
        )
    };
}

/// `a b / 2^256 mod p` in `t4 t0 t1 t2`, for `a, b < p` at the addresses `$a` and `$b`. Changes all of
/// `t0..t4`, `l`, `h`, `z`, `rdx` and, after the last use of the addresses, `$e` and `$f`.
macro_rules! mul_body {
    ($a:literal, $b:literal, $e:literal, $f:literal) => {
        concat!(
            "mov rdx, [", $b, "]\n",
            "mulx {t1}, {t0}, [", $a, "]\n",
            "mulx {t2}, {l}, [", $a, " + 8]\n",
            "mulx {t3}, {h}, [", $a, " + 16]\n",
            "mulx {t4}, {z}, [", $a, " + 24]\n",
            "add {t1}, {l}\n",
            "adc {t2}, {h}\n",
            "adc {t3}, {z}\n",
            "adc {t4}, 0\n",
            // `t < 2p` before each of the rows, so the sum is below `2p + p 2^64 < 2^320`.
            round!("t0", "t1", "t2", "t3", "t4"),
            "\nmov rdx, [", $b, " + 8]\n",
            row!($a, "t1", "t2", "t3", "t4", "t0"),
            "\n",
            round!("t1", "t2", "t3", "t4", "t0"),
            "\nmov rdx, [", $b, " + 16]\n",
            row!($a, "t2", "t3", "t4", "t0", "t1"),
            "\n",
            round!("t2", "t3", "t4", "t0", "t1"),
            "\nmov rdx, [", $b, " + 24]\n",
            row!($a, "t3", "t4", "t0", "t1", "t2"),
            "\n",
            round!("t3", "t4", "t0", "t1", "t2"),
            "\n",
            // The words are t4 t0 t1 t2 and the carry t3.
            subtract_p!("t4", "t0", "t1", "t2", "t3", "l", "h", $e, $f, "z"),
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
            mul_body!("{a}", "{b}", "a", "b"),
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

/// The square of the words at the address `$a` in `t0..t4 $t5 $t6 $t7`. Uses `l`, `h` and `rdx`.
macro_rules! square_product {
    ($a:literal, $t5:literal, $t6:literal, $t7:literal) => {
        concat!(
            // The products of different words, in t1..t6. The sum fits, so t5 and t6 take the
            // last carries.
            "mov rdx, [", $a, "]\n",
            "mulx {t2}, {t1}, [", $a, " + 8]\n",
            "mulx {t3}, {l}, [", $a, " + 16]\n",
            "mulx {t4}, {t0}, [", $a, " + 24]\n",
            "add {t2}, {l}\n",
            "adc {t3}, {t0}\n",
            "adc {t4}, 0\n",
            "mov rdx, [", $a, " + 8]\n",
            "mulx {t0}, {l}, [", $a, " + 16]\n",
            "mulx {", $t5, "}, {", $t7, "}, [", $a, " + 24]\n",
            "add {t3}, {l}\n",
            "adc {t4}, {t0}\n",
            "adc {", $t5, "}, 0\n",
            "mov rdx, [", $a, " + 16]\n",
            "mulx {", $t6, "}, {l}, [", $a, " + 24]\n",
            "add {t4}, {", $t7, "}\n",
            "adc {", $t5, "}, {l}\n",
            "adc {", $t6, "}, 0\n",
            // Twice that.
            "xor {", $t7, ":e}, {", $t7, ":e}\n",
            "add {t1}, {t1}\n",
            "adc {t2}, {t2}\n",
            "adc {t3}, {t3}\n",
            "adc {t4}, {t4}\n",
            "adc {", $t5, "}, {", $t5, "}\n",
            "adc {", $t6, "}, {", $t6, "}\n",
            "adc {", $t7, "}, 0\n",
            // The squares of the words. MOV and MULX leave the carry alone.
            "mov rdx, [", $a, "]\n",
            "mulx {l}, {t0}, rdx\n",
            "add {t1}, {l}\n",
            "mov rdx, [", $a, " + 8]\n",
            "mulx {h}, {l}, rdx\n",
            "adc {t2}, {l}\n",
            "adc {t3}, {h}\n",
            "mov rdx, [", $a, " + 16]\n",
            "mulx {h}, {l}, rdx\n",
            "adc {t4}, {l}\n",
            "adc {", $t5, "}, {h}\n",
            "mov rdx, [", $a, " + 24]\n",
            "mulx {h}, {l}, rdx\n",
            "adc {", $t6, "}, {l}\n",
            "adc {", $t7, "}, {h}",
        )
    };
}

/// `a^2 / 2^256 mod p` in `t0..t3`, for `a < p` at the address `$a`. Changes also `t4`, `$t5`, `$t6`,
/// `$t7`, `l`, `h` and `rdx`.
macro_rules! square_body {
    ($a:literal, $t5:literal, $t6:literal, $t7:literal) => {
        concat!(
            square_product!($a, $t5, $t6, $t7),
            "\n",
            short_round!("t0", "t1", "t2", "t3"),
            "\n",
            short_round!("t1", "t2", "t3", "t0"),
            "\n",
            short_round!("t2", "t3", "t0", "t1"),
            "\n",
            short_round!("t3", "t0", "t1", "t2"),
            "\nadd {t0}, {t4}\n",
            "adc {t1}, {", $t5, "}\n",
            "adc {t2}, {", $t6, "}\n",
            "adc {t3}, {", $t7, "}\n",
            "mov {h:e}, 0\n",
            "adc {h}, 0\n",
            subtract_p!("t0", "t1", "t2", "t3", "h", "t4", $t5, $t6, $t7, "l"),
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
            square_body!("{a}", "t5", "t6", "t7"),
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

/// Shows that the processor has BMI2. Only [`Bmi2::get`] makes one, so the kernels for points, which
/// are its methods, cannot run without the check.
#[derive(Clone, Copy)]
pub(in crate::nist::p256) struct Bmi2(());

/// What the kernels for points work on, slots of 4 words: the sum `X Y Z`, the point to add
/// `X Y Z Z^2 Z^3`, 13 for intermediate values, and one more word. Everything is in one place because
/// the kernels have only one register for an address.
pub(in crate::nist::p256) type State = [u64; 85];

/// Slots of [`State`]: the sum.
pub(in crate::nist::p256) const SUM: usize = 0;
/// The point to add.
pub(in crate::nist::p256) const ADDEND: usize = 3;
/// `R = Y2 Z1^3 - Y1 Z2^3` of the last addition: with `Z = 0` it tells equal from opposite points.
pub(in crate::nist::p256) const R: usize = 8;
/// The word that, if it is not 0, makes an addition leave the sum as it is.
pub(in crate::nist::p256) const SKIP: usize = 84;

macro_rules! store {
    ($slot:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "\nmov [", $slot, "], {", $r0, "}\n",
            "mov [", $slot, " + 8], {", $r1, "}\n",
            "mov [", $slot, " + 16], {", $r2, "}\n",
            "mov [", $slot, " + 24], {", $r3, "}",
        )
    };
}

macro_rules! load {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $slot:literal) => {
        concat!(
            "\nmov {", $r0, "}, [", $slot, "]\n",
            "mov {", $r1, "}, [", $slot, " + 8]\n",
            "mov {", $r2, "}, [", $slot, " + 16]\n",
            "mov {", $r3, "}, [", $slot, " + 24]",
        )
    };
}

/// Adds `p` to `$r0..$r3` if the carry is set, as in [`sub`]. Uses `$m`, `$q` and `rdx`.
macro_rules! add_p_if_borrow {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $m:literal, $q:literal) => {
        concat!(
            "\nsbb {", $m, "}, {", $m, "}\n",
            "mov edx, {", $m, ":e}\n",
            "mov {", $q, "}, {p3}\n",
            "and {", $q, "}, {", $m, "}\n",
            "add {", $r0, "}, {", $m, "}\n",
            "adc {", $r1, "}, rdx\n",
            "adc {", $r2, "}, 0\n",
            "adc {", $r3, "}, {", $q, "}",
        )
    };
}

/// `r <- r - slot mod p`. Uses `$m`, `$q` and `rdx`.
macro_rules! sub_slot {
    ($r0:literal, $r1:literal, $r2:literal, $r3:literal, $slot:literal, $m:literal, $q:literal) => {
        concat!(
            "\nsub {", $r0, "}, [", $slot, "]\n",
            "sbb {", $r1, "}, [", $slot, " + 8]\n",
            "sbb {", $r2, "}, [", $slot, " + 16]\n",
            "sbb {", $r3, "}, [", $slot, " + 24]",
            add_p_if_borrow!($r0, $r1, $r2, $r3, $m, $q),
        )
    };
}

/// `n <- slot - r mod p`. Uses `$m`, `$q` and `rdx`.
macro_rules! slot_minus {
    ($n0:literal, $n1:literal, $n2:literal, $n3:literal, $slot:literal,
     $r0:literal, $r1:literal, $r2:literal, $r3:literal, $m:literal, $q:literal) => {
        concat!(
            load!($n0, $n1, $n2, $n3, $slot),
            "\nsub {", $n0, "}, {", $r0, "}\n",
            "sbb {", $n1, "}, {", $r1, "}\n",
            "sbb {", $n2, "}, {", $r2, "}\n",
            "sbb {", $n3, "}, {", $r3, "}",
            add_p_if_borrow!($n0, $n1, $n2, $n3, $m, $q),
        )
    };
}

/// `t0..t3 <- t0..t3 + slot mod p`. Uses all other registers.
macro_rules! add_slot {
    ($slot:literal) => {
        concat!(
            "\nadd {t0}, [", $slot, "]\n",
            "adc {t1}, [", $slot, " + 8]\n",
            "adc {t2}, [", $slot, " + 16]\n",
            "adc {t3}, [", $slot, " + 24]\n",
            "mov {t4:e}, 0\n",
            "adc {t4}, 0\n",
            subtract_p!("t0", "t1", "t2", "t3", "t4", "l", "h", "z", "e", "f"),
        )
    };
}

/// The product of the slots `$a` and `$b` in `t4 t0 t1 t2`. Uses all other registers.
macro_rules! mul_slots {
    ($a:literal, $b:literal) => {
        concat!("\n", mul_body!($a, $b, "e", "f"))
    };
}

/// The square of the slot `$a` in `t0..t3`. Uses all other registers.
macro_rules! square_slot {
    ($a:literal) => {
        concat!("\n", square_body!($a, "z", "e", "f"))
    };
}

/// What both additions do after `H` and `R`, except for `Z3`: `X3 = R^2 - H^3 - 2 V`,
/// `Y3 = R (V - X3) - S1 H^3`, where `V = U1 H^2`. `$u1` and `$s1` are slots.
macro_rules! finish_add {
    ($u1:literal, $s1:literal) => {
        concat!(
            // step HH: H^2
            square_slot!("{s} + {h1}"),
            store!("{s} + {hh}", "t0", "t1", "t2", "t3"),
            // step V: V
            mul_slots!("{s} + {hh}", $u1),
            store!("{s} + {v}", "t4", "t0", "t1", "t2"),
            // step HHH: H^3
            mul_slots!("{s} + {hh}", "{s} + {h1}"),
            store!("{s} + {hhh}", "t4", "t0", "t1", "t2"),
            // step X3: X3, V - X3
            square_slot!("{s} + {r}"),
            sub_slot!("t0", "t1", "t2", "t3", "{s} + {hhh}", "t4", "l"),
            sub_slot!("t0", "t1", "t2", "t3", "{s} + {v}", "t4", "l"),
            sub_slot!("t0", "t1", "t2", "t3", "{s} + {v}", "t4", "l"),
            store!("{s} + {x3}", "t0", "t1", "t2", "t3"),
            slot_minus!("h", "z", "e", "f", "{s} + {v}", "t0", "t1", "t2", "t3", "t4", "l"),
            store!("{s} + {v}", "h", "z", "e", "f"),
            // step W: S1 H^3
            mul_slots!("{s} + {hhh}", $s1),
            store!("{s} + {w}", "t4", "t0", "t1", "t2"),
            // step Y3: Y3
            mul_slots!("{s} + {r}", "{s} + {v}"),
            sub_slot!("t4", "t0", "t1", "t2", "{s} + {w}", "l", "h"),
        )
    };
}

/// Writes the sum: `x3`, `t4 t0 t1 t2` and `z3`; the addend if `Z1 = 0`; in any case what the sum was
/// if the word `skip` is not 0. Constant time: `CMOV` always reads, and `MOV` leaves the flags alone.
macro_rules! write_sum {
    () => {
        concat!(
            "\nmov rdx, [{s} + {z1}]\n",
            "or rdx, [{s} + {z1} + 8]\n",
            "or rdx, [{s} + {z1} + 16]\n",
            "or rdx, [{s} + {z1} + 24]\n",
            "mov {t3}, [{s} + {x3}]\n",
            "mov {l}, [{s} + {x3} + 8]\n",
            "mov {h}, [{s} + {x3} + 16]\n",
            "mov {z}, [{s} + {x3} + 24]\n",
            "mov {e}, [{s} + {z3}]\n",
            "mov {f}, [{s} + {z3} + 8]\n",
            "mov {p3}, [{s} + {z3} + 16]\n",
            "mov rdx, [{s} + {z3} + 24]\n",
            "cmovz {t3}, [{s} + {x2}]\n",
            "cmovz {l}, [{s} + {x2} + 8]\n",
            "cmovz {h}, [{s} + {x2} + 16]\n",
            "cmovz {z}, [{s} + {x2} + 24]\n",
            "cmovz {t4}, [{s} + {y2}]\n",
            "cmovz {t0}, [{s} + {y2} + 8]\n",
            "cmovz {t1}, [{s} + {y2} + 16]\n",
            "cmovz {t2}, [{s} + {y2} + 24]\n",
            "cmovz {e}, [{s} + {z2}]\n",
            "cmovz {f}, [{s} + {z2} + 8]\n",
            "cmovz {p3}, [{s} + {z2} + 16]\n",
            "cmovz rdx, [{s} + {z2} + 24]\n",
            "cmp qword ptr [{s} + {skip}], 0\n",
            "cmovne {t3}, [{s} + {x1}]\n",
            "cmovne {l}, [{s} + {x1} + 8]\n",
            "cmovne {h}, [{s} + {x1} + 16]\n",
            "cmovne {z}, [{s} + {x1} + 24]\n",
            "cmovne {t4}, [{s} + {y1}]\n",
            "cmovne {t0}, [{s} + {y1} + 8]\n",
            "cmovne {t1}, [{s} + {y1} + 16]\n",
            "cmovne {t2}, [{s} + {y1} + 24]\n",
            "cmovne {e}, [{s} + {z1}]\n",
            "cmovne {f}, [{s} + {z1} + 8]\n",
            "cmovne {p3}, [{s} + {z1} + 16]\n",
            "cmovne rdx, [{s} + {z1} + 24]",
            store!("{s} + {x1}", "t3", "l", "h", "z"),
            store!("{s} + {y1}", "t4", "t0", "t1", "t2"),
            "\nmov [{s} + {z1}], {e}\n",
            "mov [{s} + {z1} + 8], {f}\n",
            "mov [{s} + {z1} + 16], {p3}\n",
            "mov [{s} + {z1} + 24], rdx",
        )
    };
}

impl Bmi2 {
    #[inline(always)]
    pub(in crate::nist::p256) fn get() -> Option<Self> {
        crate::cpu::bmi2().then_some(Self(()))
    }

    /// Doubles the sum, with the formulas of `Jacobian::double` in another order: what the next
    /// doubling needs first, `Z3`, is not the last. All coordinates are below `p`.
    #[inline(never)]
    pub(in crate::nist::p256) fn double(self, state: &mut State) {
        // SAFETY: `self` shows that the processor has BMI2. All reads and writes are at constant
        // offsets inside `state`. The registers and flags that change are declared.
        unsafe {
            core::arch::asm!(
                // step ZZ: X - Z^2, X + Z^2
                square_slot!("{s} + {z1}"),
                slot_minus!("t4", "l", "h", "z", "{s} + {x1}", "t0", "t1", "t2", "t3", "e", "f"),
                store!("{s} + {b}", "t4", "l", "h", "z"),
                add_slot!("{s} + {x1}"),
                store!("{s} + {a}", "t0", "t1", "t2", "t3"),
                // step YY: Y^2
                square_slot!("{s} + {y1}"),
                store!("{s} + {yy}", "t0", "t1", "t2", "t3"),
                // step M: T = (X - Z^2) (X + Z^2), M = T / 2 + T
                mul_slots!("{s} + {a}", "{s} + {b}"),
                store!("{s} + {m}", "t4", "t0", "t1", "t2"),
                // T + p if T is odd, in t4 t0 t1 t2 h.
                "\nmov {l}, {t4}",
                "and {l:e}, 1",
                "neg {l}",
                "mov edx, {l:e}",
                "mov {h}, {p3}",
                "and {h}, {l}",
                "add {t4}, {l}",
                "adc {t0}, rdx",
                "adc {t1}, 0",
                "adc {t2}, {h}",
                "mov {h:e}, 0",
                "adc {h}, 0",
                // Half of it in t0..t3.
                "mov {t3}, {t2}",
                "mov {l}, {t1}",
                "mov {z}, {t0}",
                "mov {t2}, {t1}",
                "mov {t1}, {t0}",
                "mov {t0}, {t4}",
                "shrd {t0}, {z}, 1",
                "shrd {t1}, {l}, 1",
                "shrd {t2}, {t3}, 1",
                "shrd {t3}, {h}, 1",
                add_slot!("{s} + {m}"),
                store!("{s} + {m}", "t0", "t1", "t2", "t3"),
                // step S: S = X Y^2
                mul_slots!("{s} + {yy}", "{s} + {x1}"),
                store!("{s} + {c}", "t4", "t0", "t1", "t2"),
                // step X3: X3 = M^2 - 2 S, S - X3
                square_slot!("{s} + {m}"),
                sub_slot!("t0", "t1", "t2", "t3", "{s} + {c}", "t4", "l"),
                sub_slot!("t0", "t1", "t2", "t3", "{s} + {c}", "t4", "l"),
                store!("{s} + {x1}", "t0", "t1", "t2", "t3"),
                slot_minus!("h", "z", "e", "f", "{s} + {c}", "t0", "t1", "t2", "t3", "t4", "l"),
                store!("{s} + {c}", "h", "z", "e", "f"),
                // step Z3: Z3 = Y Z
                mul_slots!("{s} + {y1}", "{s} + {z1}"),
                store!("{s} + {z1}", "t4", "t0", "t1", "t2"),
                // step Y4: Y^4
                square_slot!("{s} + {yy}"),
                store!("{s} + {yy}", "t0", "t1", "t2", "t3"),
                // step Y3: Y3 = M (S - X3) - Y^4
                mul_slots!("{s} + {m}", "{s} + {c}"),
                sub_slot!("t4", "t0", "t1", "t2", "{s} + {yy}", "l", "h"),
                store!("{s} + {y1}", "t4", "t0", "t1", "t2"),
                // step end
                x1 = const 0, y1 = const 32, z1 = const 64,
                a = const 32 * 8, b = const 32 * 9, c = const 32 * 10, m = const 32 * 11,
                yy = const 32 * 12,
                s = in(reg) state.as_mut_ptr(),
                p3 = in(reg) P3,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                t4 = out(reg) _, l = out(reg) _, h = out(reg) _, z = out(reg) _,
                e = out(reg) _, f = out(reg) _, out("rdx") _,
                options(nostack),
            );
        }
    }

    /// Adds the affine point `X Y` in the slots of the addend, whose `Z` must be 1, to the sum. Constant
    /// time.
    ///
    /// Right also if the sum is the identity. Leaves the sum as it is if the word [`SKIP`] is not 0.
    /// For equal and opposite points `Z` becomes 0, and only the first have [`R`] `= 0`.
    #[inline(never)]
    pub(in crate::nist::p256) fn add_affine(self, state: &mut State) {
        // SAFETY: as in `double`.
        unsafe {
            core::arch::asm!(
                // step ZZ: Z1^2
                square_slot!("{s} + {z1}"),
                store!("{s} + {zz}", "t0", "t1", "t2", "t3"),
                // step H: H = X2 Z1^2 - X1
                mul_slots!("{s} + {x2}", "{s} + {zz}"),
                sub_slot!("t4", "t0", "t1", "t2", "{s} + {x1}", "l", "h"),
                store!("{s} + {h1}", "t4", "t0", "t1", "t2"),
                // step ZZZ: Z1^3
                mul_slots!("{s} + {z1}", "{s} + {zz}"),
                store!("{s} + {zz}", "t4", "t0", "t1", "t2"),
                // step R: R = Y2 Z1^3 - Y1
                mul_slots!("{s} + {y2}", "{s} + {zz}"),
                sub_slot!("t4", "t0", "t1", "t2", "{s} + {y1}", "l", "h"),
                store!("{s} + {r}", "t4", "t0", "t1", "t2"),
                // step Z3: Z3 = Z1 H
                mul_slots!("{s} + {z1}", "{s} + {h1}"),
                store!("{s} + {z3}", "t4", "t0", "t1", "t2"),
                finish_add!("{s} + {x1}", "{s} + {y1}"),
                write_sum!(),
                // step end
                x1 = const 0, y1 = const 32, z1 = const 64, x2 = const 96, y2 = const 128,
                z2 = const 160, r = const 32 * R, h1 = const 32 * 9, zz = const 32 * 10,
                hh = const 32 * 11, hhh = const 32 * 12, v = const 32 * 13, w = const 32 * 14,
                x3 = const 32 * 15, z3 = const 32 * 16, skip = const 8 * SKIP,
                s = in(reg) state.as_mut_ptr(),
                p3 = inout(reg) P3 => _,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                t4 = out(reg) _, l = out(reg) _, h = out(reg) _, z = out(reg) _,
                e = out(reg) _, f = out(reg) _, out("rdx") _,
                options(nostack),
            );
        }
    }

    /// As [`Bmi2::add_affine`] for the point `X Y Z Z^2 Z^3` in the slots of the addend, with `Z` not 0.
    #[inline(never)]
    pub(in crate::nist::p256) fn add(self, state: &mut State) {
        // SAFETY: as in `double`.
        unsafe {
            core::arch::asm!(
                // step ZZ: Z1^2
                square_slot!("{s} + {z1}"),
                store!("{s} + {zz}", "t0", "t1", "t2", "t3"),
                // step U1: U1 = X1 Z2^2
                mul_slots!("{s} + {x1}", "{s} + {zz2}"),
                store!("{s} + {u1}", "t4", "t0", "t1", "t2"),
                // step H: H = X2 Z1^2 - U1
                mul_slots!("{s} + {x2}", "{s} + {zz}"),
                sub_slot!("t4", "t0", "t1", "t2", "{s} + {u1}", "l", "h"),
                store!("{s} + {h1}", "t4", "t0", "t1", "t2"),
                // step ZZZ: Z1^3
                mul_slots!("{s} + {z1}", "{s} + {zz}"),
                store!("{s} + {zz}", "t4", "t0", "t1", "t2"),
                // step S1: S1 = Y1 Z2^3
                mul_slots!("{s} + {y1}", "{s} + {zzz2}"),
                store!("{s} + {s1}", "t4", "t0", "t1", "t2"),
                // step R: R = Y2 Z1^3 - S1
                mul_slots!("{s} + {y2}", "{s} + {zz}"),
                sub_slot!("t4", "t0", "t1", "t2", "{s} + {s1}", "l", "h"),
                store!("{s} + {r}", "t4", "t0", "t1", "t2"),
                // step Z12: Z1 Z2
                mul_slots!("{s} + {z1}", "{s} + {z2}"),
                store!("{s} + {z3}", "t4", "t0", "t1", "t2"),
                // step Z3: Z3 = Z1 Z2 H
                mul_slots!("{s} + {z3}", "{s} + {h1}"),
                store!("{s} + {z3}", "t4", "t0", "t1", "t2"),
                finish_add!("{s} + {u1}", "{s} + {s1}"),
                write_sum!(),
                // step end
                x1 = const 0, y1 = const 32, z1 = const 64, x2 = const 96, y2 = const 128,
                z2 = const 160, zz2 = const 192, zzz2 = const 224,
                r = const 32 * R, h1 = const 32 * 9, zz = const 32 * 10, hh = const 32 * 11,
                hhh = const 32 * 12, v = const 32 * 13, w = const 32 * 14, x3 = const 32 * 15,
                z3 = const 32 * 16, u1 = const 32 * 17, s1 = const 32 * 18, skip = const 8 * SKIP,
                s = in(reg) state.as_mut_ptr(),
                p3 = inout(reg) P3 => _,
                t0 = out(reg) _, t1 = out(reg) _, t2 = out(reg) _, t3 = out(reg) _,
                t4 = out(reg) _, l = out(reg) _, h = out(reg) _, z = out(reg) _,
                e = out(reg) _, f = out(reg) _, out("rdx") _,
                options(nostack),
            );
        }
    }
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
            row!("{a}", "t1", "t2", "t3", "t4", "t5"),
            "mov rdx, [{b} + 16]",
            "mov {t6:e}, 0",
            row!("{a}", "t2", "t3", "t4", "t5", "t6"),
            // The last word goes to the register of `b`, which is not needed any more.
            "mov rdx, [{b} + 24]",
            "mov {b:e}, 0",
            row!("{a}", "t3", "t4", "t5", "t6", "b"),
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
            square_product!("{z}", "t5", "t6", "t7"),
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
