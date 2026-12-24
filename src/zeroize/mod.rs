//! Shared best-effort zeroization helpers.
//!
//! With the `asm` feature enabled, and without the `portable` feature, these
//! helpers are `no_std`-friendly and use volatile stores so LLVM cannot remove
//! the explicit wipe just because the containing value is about to be dropped.
//! Compiler fences keep surrounding memory operations ordered around the wipe
//! point.
//!
//! Without `asm`, the crate forbids unsafe code, so these helpers fall back to
//! ordinary safe stores, followed by [`core::hint::black_box`] so that they are
//! not removed as stores to dying objects. That is what current compilers do, not
//! a promise of the language, so it is a weaker wipe than the volatile one.
//!
//! This is useful hygiene for short-lived key material and intermediate state,
//! but it is not a complete memory-erasure contract. Volatile stores cannot
//! erase register copies, stack spills, moved temporaries, or caller-owned key
//! material that exists outside the value being wiped.

#[cfg(all(feature = "asm", not(feature = "portable")))]
use core::ptr;
#[cfg(all(feature = "asm", not(feature = "portable")))]
use core::sync::atomic::{Ordering, compiler_fence};

#[cfg(test)]
mod tests;

/// Clears a byte slice.
///
/// With effective asm enabled, this uses volatile stores plus compiler fences.
/// In portable mode, this uses ordinary safe stores to preserve the crate-level
/// unsafe-free build. Neither mode can wipe copies that have escaped into
/// registers, stack spills, temporaries, or caller-owned buffers.
#[inline(never)]
pub(crate) fn bytes(bytes: &mut [u8]) {
    imp::bytes(bytes);
}

/// Clears a single `u64` scalar.
///
/// Crypto backends often keep widened scalar limbs in machine words. Scalar
/// fields must use this helper instead of direct assignments in `Drop` so the
/// selected build mode controls wipe behavior consistently.
#[inline(never)]
pub(crate) fn u64(value: &mut u64) {
    imp::u64(value);
}

/// Clears a `u64` slice with one wipe boundary.
///
/// This is equivalent in intent to calling [`u64`] for each element, but asm
/// builds use one pair of compiler fences for the whole slice. That matters for
/// short-lived vector key tables where per-element fences are measurable while
/// still not adding any stronger memory-erasure guarantee.
#[inline(never)]
#[allow(dead_code)]
pub(crate) fn u64s(values: &mut [u64]) {
    imp::u64s(values);
}

/// Clears a `u32` slice with one wipe boundary.
///
/// 32-bit hash states (SHA-256 working state, HMAC chaining values) are kept
/// as `u32` words. Asm builds use one pair of compiler fences for the whole
/// slice; portable builds use ordinary safe stores.
#[inline(never)]
pub(crate) fn u32s(values: &mut [u32]) {
    imp::u32s(values);
}

/// Clears a `u16` slice with one wipe boundary (ML-KEM polynomial coefficients).
#[inline(never)]
pub(crate) fn u16s(values: &mut [u16]) {
    imp::u16s(values);
}

/// Clears an `i16` slice with one wipe boundary (ML-KEM NTT working copies).
#[inline(never)]
pub(crate) fn i16s(values: &mut [i16]) {
    imp::i16s(values);
}

/// Clears a single `usize` scalar.
///
/// This is used for public-length state such as buffer cursors. It is not
/// secret by itself, but clearing it through the same helper keeps backend
/// teardown uniform.
#[inline(never)]
pub(crate) fn usize(value: &mut usize) {
    imp::usize(value);
}

#[cfg(all(feature = "asm", not(feature = "portable")))]
mod imp {
    use super::{Ordering, compiler_fence, ptr};

    pub(super) fn bytes(bytes: &mut [u8]) {
        fence();
        // SAFETY: any bytes are a valid `u64`, and only zeros are written.
        let (head, words, tail) = unsafe { bytes.align_to_mut::<u64>() };
        for byte in head.iter_mut().chain(tail) {
            // SAFETY: `byte` is a valid, uniquely borrowed `u8` location from
            // the caller-provided mutable slice. Writing zero preserves validity.
            unsafe {
                ptr::write_volatile(byte, 0);
            }
        }
        for word in words {
            // SAFETY: as above, for an aligned `u64` location inside the slice.
            unsafe {
                ptr::write_volatile(word, 0);
            }
        }
        fence();
    }

    pub(super) fn u64(value: &mut u64) {
        fence();
        // SAFETY: `value` is a valid, uniquely borrowed `u64` location. Writing
        // zero preserves validity for all `u64` values.
        unsafe {
            ptr::write_volatile(value, 0);
        }
        fence();
    }

    #[allow(dead_code)]
    pub(super) fn u64s(values: &mut [u64]) {
        fence();
        for value in values {
            // SAFETY: `value` is a valid, uniquely borrowed `u64` location from
            // the caller-provided mutable slice. Writing zero preserves validity.
            unsafe {
                ptr::write_volatile(value, 0);
            }
        }
        fence();
    }

    pub(super) fn u32s(values: &mut [u32]) {
        fence();
        for value in values {
            // SAFETY: `value` is a valid, uniquely borrowed `u32` location from
            // the caller-provided mutable slice. Writing zero preserves validity.
            unsafe {
                ptr::write_volatile(value, 0);
            }
        }
        fence();
    }

    pub(super) fn u16s(values: &mut [u16]) {
        fence();
        for value in values {
            // SAFETY: `value` is a valid, uniquely borrowed `u16` location from
            // the caller-provided mutable slice. Writing zero preserves validity.
            unsafe {
                ptr::write_volatile(value, 0);
            }
        }
        fence();
    }

    pub(super) fn i16s(values: &mut [i16]) {
        fence();
        for value in values {
            // SAFETY: `value` is a valid, uniquely borrowed `i16` location from
            // the caller-provided mutable slice. Writing zero preserves validity.
            unsafe {
                ptr::write_volatile(value, 0);
            }
        }
        fence();
    }

    pub(super) fn usize(value: &mut usize) {
        fence();
        // SAFETY: `value` is a valid, uniquely borrowed `usize` location.
        // Writing zero preserves validity for all `usize` values.
        unsafe {
            ptr::write_volatile(value, 0);
        }
        fence();
    }

    #[inline]
    fn fence() {
        compiler_fence(Ordering::SeqCst);
    }
}

#[cfg(any(not(feature = "asm"), feature = "portable"))]
mod imp {
    /// Without this the compiler sees that a wipe only writes to its argument, and removes the call
    /// when nothing reads the value afterwards, which is the usual case.
    #[inline]
    fn keep<T: ?Sized>(value: &mut T) {
        core::hint::black_box(value);
    }

    pub(super) fn bytes(bytes: &mut [u8]) {
        bytes.fill(0);
        keep(bytes);
    }

    pub(super) fn u64(value: &mut u64) {
        *value = 0;
        keep(value);
    }

    #[allow(dead_code)]
    pub(super) fn u64s(values: &mut [u64]) {
        values.fill(0);
        keep(values);
    }

    pub(super) fn u32s(values: &mut [u32]) {
        values.fill(0);
        keep(values);
    }

    pub(super) fn u16s(values: &mut [u16]) {
        values.fill(0);
        keep(values);
    }

    pub(super) fn i16s(values: &mut [i16]) {
        values.fill(0);
        keep(values);
    }

    pub(super) fn usize(value: &mut usize) {
        *value = 0;
        keep(value);
    }
}

/// A plain value that can be overwritten in place.
pub(crate) trait Wipe {
    fn wipe(&mut self);
}

impl<const N: usize> Wipe for [u8; N] {
    fn wipe(&mut self) {
        bytes(self);
    }
}

impl<const N: usize> Wipe for &mut [u8; N] {
    fn wipe(&mut self) {
        bytes(*self);
    }
}

/// Wipes its content when it goes out of scope.
///
/// A function that returns a type with a `Drop` implementation must not build it in a variable:
/// returning the variable moves it, and nothing wipes the old place. Build the bytes in a
/// `Wiped` instead and make the type in the last expression, which writes straight to the
/// caller; the bytes here are wiped after that.
pub(crate) struct Wiped<T: Wipe>(pub(crate) T);

impl<T: Wipe> Drop for Wiped<T> {
    fn drop(&mut self) {
        self.0.wipe();
    }
}

/// Overwrites `N` bytes of dead stack below the current frame when it goes out of scope.
///
/// For work whose secrets the compiler spills or copies on its own. The work must be in an
/// `#[inline(never)]` function that is called in the last expression, so that its frame is dead
/// when this runs. Like everything here this is best effort: `N` has to cover the frames, and
/// registers keep their content.
pub(crate) struct ClearStack<const N: usize>;

impl<const N: usize> Drop for ClearStack<N> {
    #[inline(always)]
    fn drop(&mut self) {
        clear_stack::<N>();
    }
}

#[cfg(not(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64")))]
#[inline(never)]
fn clear_stack<const N: usize>() {
    let mut area = [0u8; N];
    core::hint::black_box(&mut area);
}

/// Zeroes whole cache lines, or uses plain stores where that is not available: a call of the
/// system's `memset` for one or two KiB took longer on an Apple M1 than sealing a short message.
///
/// The area has the alignment of the stack and not that of a line: the compiler would align a line
/// by leaving up to 48 bytes above it, which nothing would overwrite.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[inline(never)]
fn clear_stack<const N: usize>() {
    #[repr(align(16))]
    struct Area<const N: usize>([core::mem::MaybeUninit<u8>; N]);

    const { assert!(N >= 128 && N.is_multiple_of(64)) };
    let mut area = Area([const { core::mem::MaybeUninit::<u8>::uninit() }; N]);
    let start = area.0.as_mut_ptr();
    if zeroes_lines_of_64_bytes() {
        let to_line = (start as usize).wrapping_neg() % 64;
        // SAFETY: plain stores write the first and the last 64 bytes of `area`. `DC ZVA` is
        // permitted and zeroes the aligned 64 bytes around the address: `N - 64` bytes from the
        // first line that starts in `area`, less than 64 bytes after its start, so they end inside.
        // The bytes before and after them are among the first and the last 64.
        unsafe {
            core::arch::asm!(
                "stp xzr, xzr, [{start}]",
                "stp xzr, xzr, [{start}, #16]",
                "stp xzr, xzr, [{start}, #32]",
                "stp xzr, xzr, [{start}, #48]",
                "stp xzr, xzr, [{last}]",
                "stp xzr, xzr, [{last}, #16]",
                "stp xzr, xzr, [{last}, #32]",
                "stp xzr, xzr, [{last}, #48]",
                "2:",
                "dc zva, {at}",
                "add {at}, {at}, #64",
                "subs {left}, {left}, #64",
                "b.ne 2b",
                start = in(reg) start,
                last = in(reg) start.add(N - 64),
                at = inout(reg) start.add(to_line) => _,
                left = inout(reg) N - 64 => _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: writes the `N` bytes of `area`, 64 at a time, and `N` is a multiple of that.
        // Base AArch64 instructions and general registers only.
        unsafe {
            core::arch::asm!(
                "2:",
                "stp xzr, xzr, [{at}]",
                "stp xzr, xzr, [{at}, #16]",
                "stp xzr, xzr, [{at}, #32]",
                "stp xzr, xzr, [{at}, #48]",
                "add {at}, {at}, #64",
                "subs {left}, {left}, #64",
                "b.ne 2b",
                at = inout(reg) start => _,
                left = inout(reg) N => _,
                options(nostack),
            );
        }
    }
}

/// `DCZID_EL0`: bits 0 to 3 are the logarithm of the block size in words of four bytes, bit 4
/// prohibits `DC ZVA`. Without an operating system the memory may be of the Device type, for which
/// the instruction faults. On an Apple M1 plain stores took less time.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[inline(always)]
fn zeroes_lines_of_64_bytes() -> bool {
    if cfg!(any(target_os = "none", target_vendor = "apple", miri)) {
        return false;
    }
    let id: u64;
    // SAFETY: reads a register that every exception level may read.
    unsafe {
        core::arch::asm!(
            "mrs {id}, dczid_el0",
            id = out(reg) id,
            options(nomem, nostack, preserves_flags, pure),
        );
    }
    id & 0b1_1111 == 4
}
