//! Shared Curve25519 / edwards25519 arithmetic for [`crate::x25519`] and
//! [`crate::ed25519`].
//!
//! Internal only: the public surface is the typed key, secret and signature
//! APIs in those modules. Portable Rust, with assembly kernels for the field on
//! AArch64; no secret-dependent branches or memory indexing in constant-time paths. See
//! `audit/curve25519.md`.

pub(crate) mod edwards;
pub(crate) mod field;
pub(crate) mod scalar;
mod tables;
