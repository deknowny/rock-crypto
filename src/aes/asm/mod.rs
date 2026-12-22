//! Architecture-specific AES backend boundary.
//!
//! Only compiled with the `asm` feature, without `portable`, on AArch64.

#[cfg(target_arch = "aarch64")]
pub(super) mod aarch64;
