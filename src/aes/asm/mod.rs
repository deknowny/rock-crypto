//! Architecture-specific AES backend boundary.
//!
//! Only compiled with the `asm` feature, without `portable`, on AArch64 and x86_64.

#[cfg(target_arch = "aarch64")]
pub(super) mod aarch64;
#[cfg(target_arch = "x86_64")]
pub(super) mod x86_64;
