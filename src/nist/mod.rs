//! Shared NIST P-256 / P-384 arithmetic for [`crate::ecdh`] and
//! [`crate::ecdsa`].
//!
//! Internal only. One const-generic implementation serves both curves:
//! `field` is Montgomery arithmetic over `N` 64-bit limbs (`N = 4` for
//! P-256, `N = 6` for P-384) used for both the base field and the scalar
//! field, `divsteps` inverts in it, `point` has points and their encodings with the [`point::Curve`]
//! trait, `jacobian` the multiplications, and `p256` / `p384` hold the constants and tables of the
//! curves. Portable Rust with `u64 x u64 -> u128` products; no secret-dependent branches or memory
//! indexing in constant-time paths. Both curves replace the multiplication in fields whose moduli have a
//! special form; P-256 also has assembly on AArch64 and x86_64. See `audit/nist.md`.

mod divsteps;
pub(crate) mod field;
mod jacobian;
pub(crate) mod p256;
pub(crate) mod p384;
pub(crate) mod point;

#[cfg(test)]
mod tests;
