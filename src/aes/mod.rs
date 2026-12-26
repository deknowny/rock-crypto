//! AES-128 and AES-256 block cipher (FIPS-197) and the legacy modes MTProto
//! and its neighbours need: IGE, CTR and unpadded CBC (see [`modes`]).
//!
//! # Backends
//!
//! - Portable (always compiled, the only backend with `portable` or without
//!   `asm`): a bitsliced implementation in safe Rust with no secret-indexed
//!   table lookups and no secret-dependent branches. It processes four blocks
//!   per pass, so parallel modes (CTR, CBC decryption, multi-block ECB) are
//!   about four times cheaper per block than the sequential ones (IGE, CBC
//!   encryption, single blocks).
//! - AArch64 with default `asm`: the ARMv8 Cryptographic Extension
//!   (`AESE`/`AESMC`/`AESD`/`AESIMC`) via `core::arch` intrinsics, used when
//!   the CPU reports the `aes` feature (always on Apple arm64). Parallel modes
//!   interleave eight blocks.
//! - x86_64 with default `asm`: AES-NI via `core::arch` intrinsics, used when
//!   the CPU reports `aes`, `pclmulqdq` and `ssse3` (AES-GCM needs all three).
//!   Parallel modes interleave eight blocks, CTR 16 where the CPU also reports
//!   `vaes`, `vpclmulqdq` and `avx2`.
//!
//! The backend is chosen once per key, when the cipher is constructed, from
//! public CPU features; both produce identical outputs.
//!
//! # Key material
//!
//! Expanded key schedules are best-effort zeroized on drop. Neither the key
//! types nor the modes implement `Debug` output of key bytes. The caller still
//! owns, and must wipe, the raw key array it passes in. See `audit/aes.md`.

use core::fmt;

pub mod modes;
mod portable;

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod asm;

#[cfg(test)]
mod tests;

use portable::Sliced;

/// Length in bytes of an AES block.
pub const BLOCK_LEN: usize = 16;

/// Length in bytes of an AES-128 key.
pub const AES128_KEY_LEN: usize = 16;

/// Length in bytes of an AES-256 key.
pub const AES256_KEY_LEN: usize = 32;

/// Key-schedule backend selected at construction time.
///
/// The portable variant is larger (bitsliced round keys, ~1 KiB) than the
/// hardware one; boxing it would add a heap allocation per key, which the
/// crate avoids, so the size difference is accepted.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum Backend {
    Portable(Sliced),
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    Aarch64(asm::aarch64::Keys),
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    X86(asm::x86_64::Keys),
}

use sealed::Schedule;

/// Rounds for a key of 16 or 32 bytes.
const fn rounds(key_len: usize) -> usize {
    key_len / 4 + 6
}

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) use {asm::middle_rounds, portable::RoundKeys};

#[cfg(all(
    feature = "asm",
    not(any(feature = "portable", miri)),
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
pub(crate) use asm::x86_64::rounds;

/// Stack that the operations on more than one block use, overwritten afterwards: x86_64 without
/// AVX-512 has too few registers for all round keys and the blocks.
/// The `_core` functions leave the clearing to their caller.
const WORK_STACK: usize = 2048;

/// The same for CTR with the AES instructions, whose kernels need little: `ct-check` (`residue`)
/// finds nothing used below it at the optimization levels 1, 2, 3, s and z. See `audit/aes.md`.
const HARDWARE_CTR_STACK: usize = 1024;

/// Stack that the expansion of a key uses, overwritten afterwards. The frames add up to at most
/// 3 KiB, with the portable backend; the rest is a margin, because their sizes differ between
/// builds.
const KEY_STACK: usize = 4096;

impl Schedule {
    /// A schedule without a key for the best available backend. The expansion writes into it: a
    /// schedule that is returned or wrapped in another type is copied, and until [`Self::fill`]
    /// the copies hold no secret.
    fn empty(key_len: usize) -> Self {
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
        if let Some(keys) = asm::aarch64::Keys::empty(key_len) {
            return Self {
                backend: Backend::Aarch64(keys),
            };
        }
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
        if let Some(keys) = asm::x86_64::Keys::empty(key_len) {
            return Self {
                backend: Backend::X86(keys),
            };
        }
        Self::empty_portable(key_len)
    }

    /// [`Self::empty`] for the portable backend regardless of CPU features.
    fn empty_portable(key_len: usize) -> Self {
        Self {
            backend: Backend::Portable(Sliced::empty(rounds(key_len))),
        }
    }

    /// Expands `key`, which has the length given to [`Self::empty`].
    fn fill(&mut self, key: &[u8]) {
        match &mut self.backend {
            Backend::Portable(sliced) => sliced.fill(key),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.fill(key),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.fill(key),
        }
    }

    /// Whether this schedule runs on hardware AES instructions.
    fn is_hardware(&self) -> bool {
        !matches!(self.backend, Backend::Portable(_))
    }

    /// The encryption round keys (`rounds + 1` of them) and the number of rounds, when this
    /// schedule runs on hardware AES instructions.
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn hardware_encryption(&self) -> Option<(&portable::RoundKeys, usize)> {
        match &self.backend {
            Backend::Portable(_) => None,
            #[cfg(target_arch = "aarch64")]
            Backend::Aarch64(keys) => Some(keys.encryption()),
            #[cfg(target_arch = "x86_64")]
            Backend::X86(keys) => Some(keys.encryption()),
        }
    }

    pub(crate) fn encrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        if let [_] = blocks {
            // Not cleared, to keep a single block fast: the hardware kernels do not put keys on the
            // stack for it, which `ct-check` (`residue`) checks.
            return self.encrypt_blocks_core(blocks);
        }
        let _clear = crate::zeroize::ClearStack::<WORK_STACK>;
        self.encrypt_blocks_core(blocks);
    }

    #[inline(never)]
    fn encrypt_blocks_core(&self, blocks: &mut [[u8; 16]]) {
        match &self.backend {
            Backend::Portable(sliced) => sliced.encrypt_blocks(blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.encrypt_blocks(blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.encrypt_blocks(blocks),
        }
    }

    pub(crate) fn decrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        if let [_] = blocks {
            // Not cleared, to keep a single block fast: the hardware kernels do not put keys on the
            // stack for it, which `ct-check` (`residue`) checks.
            return self.decrypt_blocks_core(blocks);
        }
        let _clear = crate::zeroize::ClearStack::<WORK_STACK>;
        self.decrypt_blocks_core(blocks);
    }

    #[inline(never)]
    fn decrypt_blocks_core(&self, blocks: &mut [[u8; 16]]) {
        match &self.backend {
            Backend::Portable(sliced) => sliced.decrypt_blocks(blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.decrypt_blocks(blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.decrypt_blocks(blocks),
        }
    }

    pub(crate) fn ige_encrypt(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        let _clear = crate::zeroize::ClearStack::<WORK_STACK>;
        self.ige_encrypt_core(iv, blocks);
    }

    #[inline(never)]
    fn ige_encrypt_core(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        match &self.backend {
            Backend::Portable(sliced) => {
                let (mut prev_c, mut prev_p) = split_iv(iv);
                for block in blocks {
                    let plain = *block;
                    xor_into(block, &prev_c);
                    sliced.encrypt_blocks(core::slice::from_mut(block));
                    xor_into(block, &prev_p);
                    prev_c = *block;
                    prev_p = plain;
                }
                crate::zeroize::bytes(&mut prev_p);
            }
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.ige_encrypt(iv, blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.ige_encrypt(iv, blocks),
        }
    }

    pub(crate) fn ige_decrypt(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        let _clear = crate::zeroize::ClearStack::<WORK_STACK>;
        self.ige_decrypt_core(iv, blocks);
    }

    #[inline(never)]
    fn ige_decrypt_core(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        match &self.backend {
            Backend::Portable(sliced) => {
                let (mut prev_c, mut prev_p) = split_iv(iv);
                for block in blocks {
                    let cipher = *block;
                    xor_into(block, &prev_p);
                    sliced.decrypt_blocks(core::slice::from_mut(block));
                    xor_into(block, &prev_c);
                    prev_p = *block;
                    prev_c = cipher;
                }
                crate::zeroize::bytes(&mut prev_p);
            }
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.ige_decrypt(iv, blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.ige_decrypt(iv, blocks),
        }
    }

    /// IGE decryption of 64-byte groups fused with SHA-256 of the plaintext.
    /// Returns `false`, with nothing done, when there is no such kernel.
    fn ige_decrypt_sha256_core(
        &self,
        iv: &[u8; 32],
        groups: &mut [[u8; 64]],
        state: &mut [u32; 8],
    ) -> bool {
        match &self.backend {
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.ige_decrypt_sha256(iv, groups, state),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.ige_decrypt_sha256(iv, groups, state),
            Backend::Portable(_) => {
                let _ = (iv, groups, state);
                false
            }
        }
    }

    pub(crate) fn cbc_encrypt(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        let _clear = crate::zeroize::ClearStack::<WORK_STACK>;
        self.cbc_encrypt_core(iv, blocks);
    }

    #[inline(never)]
    fn cbc_encrypt_core(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        match &self.backend {
            Backend::Portable(sliced) => {
                for block in blocks {
                    xor_into(block, iv);
                    sliced.encrypt_blocks(core::slice::from_mut(block));
                    *iv = *block;
                }
            }
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.cbc_encrypt(iv, blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.cbc_encrypt(iv, blocks),
        }
    }

    pub(crate) fn cbc_decrypt(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        let _clear = crate::zeroize::ClearStack::<WORK_STACK>;
        self.cbc_decrypt_core(iv, blocks);
    }

    #[inline(never)]
    fn cbc_decrypt_core(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        match &self.backend {
            Backend::Portable(sliced) => {
                // Four ciphertext blocks are decrypted per bitsliced pass; the
                // ciphertext copy is kept for the chaining XOR.
                for group in blocks.chunks_mut(4) {
                    let mut cipher = [[0u8; 16]; 4];
                    cipher[..group.len()].copy_from_slice(group);
                    sliced.decrypt_blocks(group);
                    for (index, block) in group.iter_mut().enumerate() {
                        let chain = if index == 0 { &*iv } else { &cipher[index - 1] };
                        xor_into(block, chain);
                    }
                    *iv = cipher[group.len() - 1];
                }
            }
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.cbc_decrypt(iv, blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.cbc_decrypt(iv, blocks),
        }
    }

    /// XORs keystream for counters `*counter..` into whole blocks and writes the block of
    /// keystream after that into `next`, if there is one.
    fn ctr_xor_core(
        &self,
        counter: &mut u128,
        blocks: &mut [[u8; 16]],
        next: Option<&mut [u8; 16]>,
    ) {
        match &self.backend {
            Backend::Portable(sliced) => {
                for group in blocks.chunks_mut(4) {
                    let mut stream = [[0u8; 16]; 4];
                    for slot in stream.iter_mut().take(group.len()) {
                        *slot = counter.to_be_bytes();
                        *counter = counter.wrapping_add(1);
                    }
                    sliced.encrypt_blocks(&mut stream[..group.len()]);
                    for (block, key_block) in group.iter_mut().zip(&stream) {
                        xor_into(block, key_block);
                    }
                    crate::zeroize::bytes(stream.as_flattened_mut());
                }
                if let Some(next) = next {
                    *next = counter.to_be_bytes();
                    *counter = counter.wrapping_add(1);
                    sliced.encrypt_blocks(core::slice::from_mut(next));
                }
            }
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Backend::Aarch64(keys) => keys.ctr_xor(counter, blocks, next),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Backend::X86(keys) => keys.ctr_xor(counter, blocks, next),
        }
    }
}

fn split_iv(iv: &[u8; 32]) -> ([u8; 16], [u8; 16]) {
    let (first, second) = iv.split_at(16);
    (
        first.try_into().expect("16 bytes"),
        second.try_into().expect("16 bytes"),
    )
}

#[inline]
fn xor_into(block: &mut [u8; 16], other: &[u8; 16]) {
    for (byte, &mask) in block.iter_mut().zip(other) {
        *byte ^= mask;
    }
}

mod sealed {
    /// An expanded AES key plus its backend; shared by [`super::Aes128`] and
    /// [`super::Aes256`]. Public only inside this private module so the
    /// sealed trait can name it; it is not reachable from outside the crate.
    #[derive(Clone)]
    pub struct Schedule {
        pub(super) backend: super::Backend,
    }

    pub trait Sealed {
        fn schedule(&self) -> &Schedule;
    }
}

/// An AES block cipher usable with the [`modes`] functions.
///
/// Implemented by [`Aes128`], [`Aes256`] and references to them. The trait is
/// sealed: outside implementations are impossible, so every mode runs on a
/// schedule built by this module.
pub trait BlockCipher: sealed::Sealed {
    /// Key length in bytes (16 or 32).
    const KEY_LEN: usize;
}

impl<C: BlockCipher> sealed::Sealed for &C {
    fn schedule(&self) -> &Schedule {
        (*self).schedule()
    }
}

impl<C: BlockCipher> BlockCipher for &C {
    const KEY_LEN: usize = C::KEY_LEN;
}

macro_rules! aes_type {
    ($name:ident, $key_len:ident, $bits:literal) => {
        #[doc = concat!("An expanded AES-", $bits, " key.")]
        ///
        /// Block operations are constant-time with respect to key and data on
        /// both backends. The schedule is best-effort zeroized on drop; the
        /// type implements a redacting `Debug`. `Clone` copies the schedule
        /// (each copy is wiped independently).
        #[derive(Clone)]
        pub struct $name(Schedule);

        impl $name {
            /// Expands `key`. Never fails.
            #[must_use]
            pub fn new(key: &[u8; $key_len]) -> Self {
                let _clear = crate::zeroize::ClearStack::<KEY_STACK>;
                Self::expand(key)
            }

            /// Expands a key given as a slice.
            ///
            /// Returns [`InvalidKeyLength`] unless `key` is exactly
            #[doc = concat!("[`", stringify!($key_len), "`] bytes.")]
            pub fn from_slice(key: &[u8]) -> Result<Self, InvalidKeyLength> {
                let _clear = crate::zeroize::ClearStack::<KEY_STACK>;
                Self::expand_slice(key)
            }

            // Not inlined, here and below: a copy of the key in these frames is cleared by the
            // caller, one in the frame of the caller would stay.
            #[inline(never)]
            fn expand_slice(key: &[u8]) -> Result<Self, InvalidKeyLength> {
                let key: &[u8; $key_len] = key.try_into().map_err(|_| InvalidKeyLength)?;
                let mut out = Self::empty();
                out.fill(key);
                Ok(out)
            }

            #[inline(never)]
            fn expand(key: &[u8; $key_len]) -> Self {
                let mut out = Self::empty();
                out.fill(key);
                out
            }

            /// Without a key, to be followed by [`Self::fill`].
            pub(crate) fn empty() -> Self {
                Self(Schedule::empty($key_len))
            }

            /// [`Self::empty`] for the portable backend even when hardware AES is available. Used
            /// to cross-check backends.
            #[cfg(test)]
            pub(crate) fn empty_portable() -> Self {
                Self(Schedule::empty_portable($key_len))
            }

            /// Expands `key` in place. The caller clears the stack.
            pub(crate) fn fill(&mut self, key: &[u8; $key_len]) {
                self.0.fill(key);
            }

            /// Expands `key` for the portable backend even when hardware AES
            /// is available. Used to cross-check backends.
            #[cfg(test)]
            pub(crate) fn new_portable(key: &[u8; $key_len]) -> Self {
                let mut out = Self::empty_portable();
                out.fill(key);
                out
            }

            /// Returns whether this key runs on hardware AES instructions
            /// (public: depends only on CPU features and build mode).
            #[must_use]
            pub fn is_hardware_accelerated(&self) -> bool {
                self.0.is_hardware()
            }

            /// Encrypts one block in place.
            pub fn encrypt_block(&self, block: &mut [u8; BLOCK_LEN]) {
                self.0.encrypt_blocks(core::slice::from_mut(block));
            }

            /// Decrypts one block in place.
            pub fn decrypt_block(&self, block: &mut [u8; BLOCK_LEN]) {
                self.0.decrypt_blocks(core::slice::from_mut(block));
            }

            /// Encrypts independent blocks in place (ECB over whole blocks).
            ///
            /// ECB leaks equal plaintext blocks; use it only as a building
            /// block. Returns [`InvalidLength`] if `data` is not a multiple of
            /// [`BLOCK_LEN`]; `data` is untouched then.
            pub fn encrypt_blocks(&self, data: &mut [u8]) -> Result<(), InvalidLength> {
                self.0.encrypt_blocks(whole_blocks(data)?);
                Ok(())
            }

            /// Decrypts independent blocks in place; inverse of
            /// [`Self::encrypt_blocks`] with the same length rule.
            pub fn decrypt_blocks(&self, data: &mut [u8]) -> Result<(), InvalidLength> {
                self.0.decrypt_blocks(whole_blocks(data)?);
                Ok(())
            }
        }

        impl sealed::Sealed for $name {
            fn schedule(&self) -> &Schedule {
                &self.0
            }
        }

        impl BlockCipher for $name {
            const KEY_LEN: usize = $key_len;
        }

        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(concat!(stringify!($name), "(<key redacted>)"))
            }
        }
    };
}

aes_type!(Aes128, AES128_KEY_LEN, "128");
aes_type!(Aes256, AES256_KEY_LEN, "256");

/// Splits `data` into whole blocks or reports its length.
pub(crate) fn whole_blocks(data: &mut [u8]) -> Result<&mut [[u8; 16]], InvalidLength> {
    let len = data.len();
    match data.as_chunks_mut::<BLOCK_LEN>() {
        (blocks, []) => Ok(blocks),
        _ => Err(InvalidLength { len }),
    }
}

/// Error returned when a raw AES key slice has the wrong length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidKeyLength;

impl fmt::Display for InvalidKeyLength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid AES key length")
    }
}

impl core::error::Error for InvalidKeyLength {}

/// Error returned when a block-mode input is not a whole number of 16-byte
/// blocks. The input is left unmodified.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidLength {
    /// The rejected input length in bytes.
    pub len: usize,
}

impl fmt::Display for InvalidLength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "AES block mode input must be a multiple of 16 bytes, got {}",
            self.len
        )
    }
}

impl core::error::Error for InvalidLength {}
