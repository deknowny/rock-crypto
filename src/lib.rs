//! `rock`: allocation-free, `no_std` cryptographic primitives with assembly backends.
//!
//! **Not audited; do not use in production yet.** Public primitives are
//! documented, tested against independent vectors (NIST CAVP, RFCs,
//! Wycheproof) and compared with `ring` where an equivalent primitive exists.
//! See the repository README for the list of primitives and features.
//!
//! Unsafe code is compiled only when the `asm` feature is active and the
//! `portable` feature is not. Portable builds forbid unsafe code.
#![no_std]
#![cfg_attr(any(not(feature = "asm"), feature = "portable"), forbid(unsafe_code))]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(any(feature = "std", test))]
extern crate std;

// The AArch64 kernels load key, message and state words in the byte order of the CPU and expect it
// to be little-endian. On `aarch64_be-*` they would give wrong results without any error.
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    target_arch = "aarch64",
    target_endian = "big"
))]
compile_error!("the AArch64 backends are little-endian only: enable the `portable` feature");

pub mod aead;
pub mod aes;
#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", feature = "std")),
    any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")
))]
pub mod backend;
pub mod bignum;
pub mod blake3;
pub mod chacha20;
pub(crate) mod curve25519;
pub mod dh;
pub mod ecdh;
pub mod ecdsa;
pub mod ed25519;
pub mod hash;
pub mod hkdf;
pub mod hmac;
pub mod md5;
pub mod mldsa;
pub mod mlkem;
pub(crate) mod nist;
pub mod poly1305;
pub mod rsa;
pub mod rsa_raw;
pub mod sha1;
pub mod sha2;
pub mod sha3;
pub mod srp;
pub mod x25519;

pub(crate) mod zeroize;

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod cpu;
#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests;

/// Returns whether two same-length byte strings are equal.
///
/// The comparison scans every byte when the lengths match, so callers can use it
/// for authentication tags and other fixed-size public values. Length mismatch
/// returns immediately because protocol lengths are expected to be public.
pub fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }

    let mut diff = 0u8;
    for (&left_byte, &right_byte) in left.iter().zip(right) {
        diff |= left_byte ^ right_byte;
    }

    // Without the barrier LLVM may split the test of `diff` into several jumps
    // when this function is inlined next to a branch on its result.
    core::hint::black_box(diff) == 0
}
