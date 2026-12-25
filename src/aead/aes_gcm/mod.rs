//! AES-GCM (NIST SP 800-38D) with 96-bit nonces and 128-bit tags: AES-128-GCM and
//! AES-256-GCM, the TLS 1.3 suites `TLS_AES_128_GCM_SHA256` and `TLS_AES_256_GCM_SHA384`.
//!
//! # Constant-Time Scope
//!
//! The block cipher is rock's AES (ARMv8 AES on aarch64, AES-NI on x86_64, bitsliced
//! elsewhere). GHASH runs on `PMULL` (aarch64) or `PCLMULQDQ` (x86_64), eight blocks per
//! reduction, and otherwise on BearSSL's "ctmul64" construction (see `ghash.rs`): no table
//! lookups and no branches on the hash key or data. With the hardware instructions both run in
//! one pass over the message (see `fused.rs`), on x86_64 in registers of 256 or 512 bits where
//! the CPU has `VAES` and `VPCLMULQDQ`. Tags are compared in constant time and a failed open
//! zeroes the buffer. Backends are chosen per key from public CPU features.

use core::fmt;

use crate::aes::modes::Ctr;
use crate::aes::{self, Aes128, Aes256, BLOCK_LEN, BlockCipher};
use crate::zeroize;

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod fused;
mod ghash;
#[cfg(test)]
mod tests;

/// Nonce length in bytes.
pub const NONCE_LEN: usize = 12;
/// Tag length in bytes.
pub const TAG_LEN: usize = 16;
/// Largest plaintext: 2^32 - 2 blocks (SP 800-38D §5.2.1.1).
pub const MAX_IN_OUT_LEN: u64 = ((1u64 << 32) - 2) * BLOCK_LEN as u64;

/// A 128-bit GCM tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag(pub [u8; TAG_LEN]);

impl Tag {
    /// The tag bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; TAG_LEN] {
        &self.0
    }
}

/// Errors from sealing and opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The payload exceeds [`MAX_IN_OUT_LEN`].
    TooLong,
    /// The tag did not verify; the buffer was zeroed.
    AuthenticationFailed,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TooLong => "AES-GCM payload too long",
            Self::AuthenticationFailed => "AES-GCM authentication failed",
        })
    }
}

impl core::error::Error for Error {}

fn check_len(in_out: &[u8]) -> Result<(), Error> {
    if in_out.len() as u64 > MAX_IN_OUT_LEN {
        return Err(Error::TooLong);
    }
    Ok(())
}

/// J0 = nonce || 0^31 || 1.
fn counter_block(nonce: &[u8; NONCE_LEN], counter: u32) -> [u8; BLOCK_LEN] {
    let mut block = [0u8; BLOCK_LEN];
    block[..NONCE_LEN].copy_from_slice(nonce);
    block[NONCE_LEN..].copy_from_slice(&counter.to_be_bytes());
    block
}

const AARCH64: bool = cfg!(target_arch = "aarch64");

/// Stack that sealing and opening use, overwritten afterwards: the kernels keep round keys, key
/// powers and the keystream there. Measured in the builds of `scripts/residue.py`: about 1090
/// bytes on AArch64 and 2860 on x86_64, which has the wide kernels, both at `opt-level` `z`; at 3 it is
/// 736 and 1672. Other compilers need more, Rust 1.89 up to 1140 and 2990, so there is a margin.
const WORK_STACK: usize = if AARCH64 { 1216 } else { 3200 };

/// Payloads up to this length take the kernel for short messages on AArch64 and stay below the wide
/// kernels on x86_64. They need less stack: about 960 bytes on AArch64 and
/// 1310 on x86_64, with Rust 1.89 up to 990 and 1560.
const fn short_most(open: bool) -> usize {
    match (AARCH64, open) {
        (true, true) => 256,
        (true, false) => 127,
        (false, _) => 255,
    }
}
const SHORT_WORK_STACK: usize = if AARCH64 { 1088 } else { 1664 };

/// Stack that the expansion of a key uses, overwritten afterwards. The frames add up to about 4.5 KiB,
/// 3.3 of them for the key on its way to the caller; the rest is a margin, because their sizes differ
/// between builds.
const KEY_STACK: usize = 6144;

/// Stack of the code without the one-pass kernels, which uses up to 1168 bytes and clears 2 KiB below
/// its own frames after the counter mode.
const TWO_PASSES_WORK_STACK: usize = 3072;

/// Runs `work`, whose frames must not be part of the caller's, and overwrites the stack that it used:
/// one area for the code that runs, because an area inside another one would reach below it.
#[inline(always)]
fn cleared<T>(
    open: bool,
    cipher: &impl BlockCipher,
    ghash: &ghash::Key,
    len: usize,
    work: impl FnOnce() -> T,
) -> T {
    if !one_pass(cipher, ghash) {
        let _clear = zeroize::ClearStack::<TWO_PASSES_WORK_STACK>;
        return work();
    }
    if len <= short_most(open) {
        let _clear = zeroize::ClearStack::<SHORT_WORK_STACK>;
        return work();
    }
    let _clear = zeroize::ClearStack::<WORK_STACK>;
    work()
}

/// Whether the one-pass kernels run with these keys.
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use fused::available as one_pass;
#[cfg(not(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
fn one_pass(_: &impl BlockCipher, _: &ghash::Key) -> bool {
    false
}

/// Encrypts or decrypts `in_out` and returns the tag over `aad` and the ciphertext. The caller
/// has checked the length.
#[inline(never)]
fn crypt<const OPEN: bool>(
    cipher: &impl BlockCipher,
    ghash: &ghash::Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if let Some(tag) = fused::crypt::<OPEN>(cipher, ghash, nonce, aad, in_out) {
        return tag;
    }
    two_passes::<OPEN>(cipher, ghash, nonce, aad, in_out)
}

/// [`crypt`] without the one-pass kernels. Not inlined, so that its variables are not on the stack
/// below them.
#[inline(never)]
fn two_passes<const OPEN: bool>(
    cipher: &impl BlockCipher,
    ghash: &ghash::Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> [u8; TAG_LEN] {
    let mut tag = [0u8; TAG_LEN];
    if OPEN {
        tag = ghash.hash(aad, in_out);
    }
    Ctr::new(cipher, &counter_block(nonce, 2)).apply_keystream(in_out);
    if !OPEN {
        tag = ghash.hash(aad, in_out);
    }
    Ctr::new(cipher, &counter_block(nonce, 1)).apply_keystream(&mut tag);
    tag
}

fn seal(
    cipher: &impl BlockCipher,
    ghash: &ghash::Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
) -> Result<Tag, Error> {
    check_len(in_out)?;
    Ok(Tag(cleared(false, cipher, ghash, in_out.len(), || {
        crypt::<false>(cipher, ghash, nonce, aad, in_out)
    })))
}

fn open(
    cipher: &impl BlockCipher,
    ghash: &ghash::Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &Tag,
) -> Result<(), Error> {
    check_len(in_out)?;
    cleared(true, cipher, ghash, in_out.len(), || {
        open_checked(cipher, ghash, nonce, aad, in_out, tag)
    })
}

#[inline(never)]
fn open_checked(
    cipher: &impl BlockCipher,
    ghash: &ghash::Key,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &Tag,
) -> Result<(), Error> {
    // Until the comparison the plaintext stays inside this function.
    let mut expected = crypt::<true>(cipher, ghash, nonce, aad, in_out);
    let ok = crate::constant_time_eq(&expected, &tag.0);
    zeroize::bytes(&mut expected);
    if !ok {
        in_out.fill(0);
        return Err(Error::AuthenticationFailed);
    }
    Ok(())
}

macro_rules! gcm_type {
    ($name:ident, $cipher:ident, $key_len:path, $bits:literal) => {
        #[doc = concat!("An AES-", $bits, "-GCM key: the expanded AES key and the GHASH key.")]
        ///
        /// Secret: redacting `Debug`, best-effort zeroized on drop.
        #[derive(Clone)]
        pub struct $name {
            cipher: $cipher,
            ghash: ghash::Key,
        }

        impl $name {
            /// Expands `key`.
            #[must_use]
            pub fn new(key: &[u8; $key_len]) -> Self {
                let _clear = zeroize::ClearStack::<KEY_STACK>;
                Self::expand(key)
            }

            // Not inlined, here and below: a copy of the key in these frames is cleared by the
            // caller, one in the frame of the caller would stay.
            #[inline(never)]
            fn expand(key: &[u8; $key_len]) -> Self {
                let mut out = Self::empty();
                out.fill(key);
                out
            }

            /// Without a key: until [`Self::fill`] writes it in place, copies hold no secret.
            fn empty() -> Self {
                Self {
                    cipher: $cipher::empty(),
                    ghash: ghash::Key::empty(),
                }
            }

            fn fill(&mut self, key: &[u8; $key_len]) {
                self.cipher.fill(key);
                let mut h = [0u8; 16];
                self.cipher.encrypt_block(&mut h);
                self.ghash.fill(&h);
                zeroize::bytes(&mut h);
            }

            /// Portable AES and GHASH regardless of CPU features, to cross-check backends.
            #[cfg(test)]
            pub(crate) fn new_portable(key: &[u8; $key_len]) -> Self {
                let mut out = Self {
                    cipher: $cipher::empty_portable(),
                    ghash: ghash::Key::empty_portable(),
                };
                out.fill(key);
                out
            }

            /// Whether both AES and GHASH run on hardware instructions (public: depends only
            /// on CPU features and build mode).
            #[must_use]
            pub fn is_hardware_accelerated(&self) -> bool {
                self.cipher.is_hardware_accelerated()
                    && !matches!(self.ghash, ghash::Key::Portable(_))
            }

            /// Expands a key given as a slice of exactly the key length.
            pub fn from_slice(key: &[u8]) -> Result<Self, aes::InvalidKeyLength> {
                let _clear = zeroize::ClearStack::<KEY_STACK>;
                Self::expand_slice(key)
            }

            #[inline(never)]
            fn expand_slice(key: &[u8]) -> Result<Self, aes::InvalidKeyLength> {
                let key: &[u8; $key_len] = key.try_into().map_err(|_| aes::InvalidKeyLength)?;
                let mut out = Self::empty();
                out.fill(key);
                Ok(out)
            }

            /// Encrypts `in_out` in place; returns the tag over `aad` and the ciphertext.
            pub fn seal_in_place_detached(
                &self,
                nonce: &[u8; NONCE_LEN],
                aad: &[u8],
                in_out: &mut [u8],
            ) -> Result<Tag, Error> {
                seal(&self.cipher, &self.ghash, nonce, aad, in_out)
            }

            /// Verifies `tag` and decrypts `in_out` in place. On failure the buffer is zeroed:
            /// neither plaintext nor ciphertext is left in it.
            ///
            /// The message may be decrypted in `in_out` before `tag` is checked. If other code
            /// can read that memory while this function runs (shared memory, a file mapping), it
            /// can see plaintext that has not been authenticated; open a private copy instead.
            pub fn open_in_place_detached(
                &self,
                nonce: &[u8; NONCE_LEN],
                aad: &[u8],
                in_out: &mut [u8],
                tag: &Tag,
            ) -> Result<(), Error> {
                open(&self.cipher, &self.ghash, nonce, aad, in_out, tag)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(concat!(stringify!($name), "(<key redacted>)"))
            }
        }
    };
}

gcm_type!(Aes128Gcm, Aes128, aes::AES128_KEY_LEN, "128");
gcm_type!(Aes256Gcm, Aes256, aes::AES256_KEY_LEN, "256");
