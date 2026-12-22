//! Authenticated encryption with associated data (AEAD).
//!
//! Every AEAD in this module seals and opens in place with a detached tag,
//! verifies tags in constant time, and never releases plaintext from a
//! message whose tag did not verify: on failure the buffer is zeroed.

pub mod aes_gcm;
pub mod chacha20poly1305;
pub mod xchacha20poly1305;
