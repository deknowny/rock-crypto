//! AES-GCM in one pass: the counter-mode encryption of a group of blocks and the GHASH of a
//! group run at the same time, on units of the CPU that would otherwise wait for each other.
//!
//! One call handles a whole message. Opening hashes the group it is about to decrypt; sealing
//! hashes the group before, because the ciphertext of the current one does not exist yet. The
//! last blocks share one AES batch with the mask of the tag, and one reduction with the length
//! block, so a short message costs one batch and one reduction.
//!
//! The reference for the tests is the portable AES and GHASH in two passes.

use super::{NONCE_LEN, TAG_LEN, ghash};
use crate::aes::BlockCipher;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

/// Runs `$body` for each middle round, with its number in the constant `$round`. Written out
/// so that every round has only its own share of GHASH and no loop around it.
macro_rules! middle_rounds {
    ($rounds:expr, $round:ident, $body:block) => {
        middle_rounds!(@ $round, $body, 1, 2, 3, 4, 5, 6, 7, 8, 9);
        if $rounds == 14 {
            middle_rounds!(@ $round, $body, 10, 11, 12, 13);
        }
    };
    (@ $round:ident, $body:block, $($number:literal),*) => {
        $({
            const $round: usize = $number;
            $body
        })*
    };
}
use middle_rounds;

/// Whether [`crypt`] takes calls with these keys.
pub(super) fn available(cipher: &impl BlockCipher, hash: &ghash::Key) -> bool {
    cipher.schedule().hardware_encryption().is_some() && !matches!(hash, ghash::Key::Portable(_))
}

/// Encrypts (`OPEN = false`) or decrypts `in_out` and returns the tag over `aad` and the
/// ciphertext. Returns `None`, with nothing done, unless both keys are for the hardware
/// instructions. The caller has checked the length of `in_out`.
#[inline]
pub(super) fn crypt<const OPEN: bool>(
    cipher: &impl BlockCipher,
    hash: &ghash::Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> Option<[u8; TAG_LEN]> {
    let (round_keys, rounds) = cipher.schedule().hardware_encryption()?;
    match hash {
        ghash::Key::Portable(_) => None,
        #[cfg(target_arch = "aarch64")]
        ghash::Key::Pmull(hash) => Some(aarch64::crypt::<OPEN>(
            round_keys, rounds, hash, nonce, aad, in_out,
        )),
        #[cfg(target_arch = "x86_64")]
        ghash::Key::Clmul(hash) => Some(x86_64::crypt::<OPEN>(
            round_keys, rounds, hash, nonce, aad, in_out,
        )),
    }
}
