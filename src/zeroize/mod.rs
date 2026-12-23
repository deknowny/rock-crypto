//! Shared best-effort zeroization helpers.
//!
//! With the `asm` feature enabled, and without the `portable` feature, these
//! helpers are `no_std`-friendly and use volatile stores so LLVM cannot remove
//! the explicit wipe just because the containing value is about to be dropped.
//! Compiler fences keep surrounding memory operations ordered around the wipe
//! point.
//!
//! Without `asm`, the crate forbids unsafe code, so these helpers fall back to
//! ordinary safe stores. That mode is useful for enforcing a pure safe-Rust
//! build, but it is a weaker wipe because optimized builds may remove stores to
//! dying objects.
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
        for byte in bytes {
            // SAFETY: `byte` is a valid, uniquely borrowed `u8` location from
            // the caller-provided mutable slice. Writing zero preserves validity.
            unsafe {
                ptr::write_volatile(byte, 0);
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
    pub(super) fn bytes(bytes: &mut [u8]) {
        bytes.fill(0);
    }

    pub(super) fn u64(value: &mut u64) {
        *value = 0;
    }

    #[allow(dead_code)]
    pub(super) fn u64s(values: &mut [u64]) {
        values.fill(0);
    }

    pub(super) fn u32s(values: &mut [u32]) {
        values.fill(0);
    }

    pub(super) fn u16s(values: &mut [u16]) {
        values.fill(0);
    }

    pub(super) fn i16s(values: &mut [i16]) {
        values.fill(0);
    }

    pub(super) fn usize(value: &mut usize) {
        *value = 0;
    }
}
