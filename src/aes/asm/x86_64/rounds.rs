//! AES rounds for eight registers at a time, for the kernels of CTR and AES-GCM.
//!
//! Not for Miri, which does not run assembly, and not with 32-bit pointers, where the upper half of
//! a register with a pointer is undefined. The kernels have the same rounds in intrinsics for them.

/// One round for eight registers in an `asm!` block, with instructions of the caller in the middle,
/// such as for GHASH.
///
/// From intrinsics the compiler makes code that takes one register after the other through all
/// rounds, in which nearly every instruction waits for the one before.
#[cfg(all(not(miri), target_pointer_width = "64"))]
macro_rules! round128 {
    ($x:ident, $keys:ident, $round:expr, [$($line:literal),* $(,)?], [$($operands:tt)*]) => {
        core::arch::asm!(
            "movdqu {k}, [{keys} + {offset}]",
            "aesenc {x0}, {k}",
            "aesenc {x1}, {k}",
            "aesenc {x2}, {k}",
            "aesenc {x3}, {k}",
            $($line,)*
            "aesenc {x4}, {k}",
            "aesenc {x5}, {k}",
            "aesenc {x6}, {k}",
            "aesenc {x7}, {k}",
            keys = in(reg) $keys.as_ptr(),
            offset = const 16 * $round,
            k = out(xmm_reg) _,
            x0 = inout(xmm_reg) $x[0],
            x1 = inout(xmm_reg) $x[1],
            x2 = inout(xmm_reg) $x[2],
            x3 = inout(xmm_reg) $x[3],
            x4 = inout(xmm_reg) $x[4],
            x5 = inout(xmm_reg) $x[5],
            x6 = inout(xmm_reg) $x[6],
            x7 = inout(xmm_reg) $x[7],
            $($operands)*
            options(readonly, nostack, preserves_flags),
        )
    };
}

/// [`round128`] for registers of 256 bits.
#[cfg(all(not(miri), target_pointer_width = "64"))]
macro_rules! round256 {
    ($x:ident, $keys:ident, $round:expr, [$($line:literal),* $(,)?], [$($operands:tt)*]) => {
        core::arch::asm!(
            "vbroadcasti128 {k}, xmmword ptr [{keys} + {offset}]",
            "vaesenc {x0}, {x0}, {k}",
            "vaesenc {x1}, {x1}, {k}",
            "vaesenc {x2}, {x2}, {k}",
            "vaesenc {x3}, {x3}, {k}",
            $($line,)*
            "vaesenc {x4}, {x4}, {k}",
            "vaesenc {x5}, {x5}, {k}",
            "vaesenc {x6}, {x6}, {k}",
            "vaesenc {x7}, {x7}, {k}",
            keys = in(reg) $keys.as_ptr(),
            offset = const 16 * $round,
            k = out(ymm_reg) _,
            x0 = inout(ymm_reg) $x[0],
            x1 = inout(ymm_reg) $x[1],
            x2 = inout(ymm_reg) $x[2],
            x3 = inout(ymm_reg) $x[3],
            x4 = inout(ymm_reg) $x[4],
            x5 = inout(ymm_reg) $x[5],
            x6 = inout(ymm_reg) $x[6],
            x7 = inout(ymm_reg) $x[7],
            $($operands)*
            options(readonly, nostack, preserves_flags),
        )
    };
}

#[cfg(all(not(miri), target_pointer_width = "64"))]
pub(crate) use {round128, round256};
