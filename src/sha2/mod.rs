//! SHA-2 hash functions: SHA-256, SHA-384, and SHA-512 (FIPS 180-4).
//!
//! Each algorithm has a streaming context ([`Sha256`], [`Sha384`],
//! [`Sha512`]) and a one-shot function ([`sha256`], [`sha384`], [`sha512`]).
//! All three implement [`crate::hash::Hash`], which keyed constructions such as
//! HMAC and HKDF are generic over.
//!
//! # Constant-Time Scope
//!
//! The compression functions use only fixed add/rotate/shift/boolean
//! operations (or the equivalent SHA instructions) and no
//! data-dependent table lookups or branches. The total message length and the
//! boundaries of `update` calls are public: buffering and padding branch on
//! them.
//!
//! # Backends
//!
//! With the default `asm` feature on AArch64, the SHA-256 compression function
//! uses the ARMv8 SHA-256 instructions (`SHA256H`, `SHA256H2`, `SHA256SU0`,
//! `SHA256SU1`) when runtime detection reports `sha2`, and SHA-384/512 use the
//! ARMv8.2 SHA-512 instructions when it reports `sha3` (Apple M-series and
//! other cores with FEAT_SHA512). On x86_64, SHA-256 uses the SHA extensions
//! (`SHA256RNDS2`, `SHA256MSG1`, `SHA256MSG2`) when the CPU has them, and SHA-384/512 a kernel for AVX2, BMI1 and BMI2.
//! Every other target, and portable builds, use the safe Rust implementation. See `audit/sha2.md`.
//!
//! # Zeroization
//!
//! Contexts hold chaining values and buffered input, which may be secret
//! (HMAC keys are absorbed into them). Both are best-effort zeroized on drop.

use crate::hash::{self, Hash};
use crate::zeroize;

mod portable;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
pub(crate) mod asm;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
mod avx2;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
pub(crate) mod shani;

#[cfg(test)]
mod tests;

/// SHA-224 digest length in bytes.
pub const SHA224_OUTPUT_LEN: usize = 28;
/// SHA-256 digest length in bytes.
pub const SHA256_OUTPUT_LEN: usize = 32;
/// SHA-384 digest length in bytes.
pub const SHA384_OUTPUT_LEN: usize = 48;
/// SHA-512 digest length in bytes.
pub const SHA512_OUTPUT_LEN: usize = 64;
/// SHA-256 block length in bytes.
pub const SHA256_BLOCK_LEN: usize = 64;
/// SHA-384 and SHA-512 block length in bytes.
pub const SHA512_BLOCK_LEN: usize = 128;

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA224_IV: [u32; 8] = [
    0xc105_9ed8,
    0x367c_d507,
    0x3070_dd17,
    0xf70e_5939,
    0xffc0_0b31,
    0x6858_1511,
    0x64f9_8fa7,
    0xbefa_4fa4,
];

const SHA384_IV: [u64; 8] = [
    0xcbbb_9d5d_c105_9ed8,
    0x629a_292a_367c_d507,
    0x9159_015a_3070_dd17,
    0x152f_ecd8_f70e_5939,
    0x6733_2667_ffc0_0b31,
    0x8eb4_4a87_6858_1511,
    0xdb0c_2e0d_64f9_8fa7,
    0x47b5_481d_befa_4fa4,
];

const SHA512_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

/// Partial-block buffer shared by the 64-byte and 128-byte engines.
///
/// Invariant: `len < N` between calls; a full block is always compressed
/// immediately.
#[derive(Clone)]
struct BlockBuffer<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> BlockBuffer<N> {
    const fn new() -> Self {
        Self {
            bytes: [0u8; N],
            len: 0,
        }
    }

    /// Absorbs `input`, calling `compress` on whole blocks. Branches depend
    /// only on public lengths.
    #[inline]
    fn absorb(&mut self, mut input: &[u8], mut compress: impl FnMut(&[[u8; N]])) {
        if self.len != 0 {
            let take = (N - self.len).min(input.len());
            self.bytes[self.len..self.len + take].copy_from_slice(&input[..take]);
            self.len += take;
            input = &input[take..];
            if self.len < N {
                return;
            }
            compress(core::slice::from_ref(&self.bytes));
            self.len = 0;
        }

        let (blocks, rest) = input.as_chunks::<N>();
        if !blocks.is_empty() {
            compress(blocks);
        }
        self.bytes[..rest.len()].copy_from_slice(rest);
        self.len = rest.len();
    }

    /// Applies FIPS 180-4 padding with a big-endian bit length occupying the
    /// last `LEN_BYTES` bytes, compressing one or two final blocks.
    #[inline]
    fn pad<const LEN_BYTES: usize>(
        &mut self,
        bit_len: &[u8; LEN_BYTES],
        mut compress: impl FnMut(&[[u8; N]]),
    ) {
        self.bytes[self.len] = 0x80;
        self.bytes[self.len + 1..].fill(0);
        if self.len + 1 > N - LEN_BYTES {
            compress(core::slice::from_ref(&self.bytes));
            self.bytes.fill(0);
        }
        self.bytes[N - LEN_BYTES..].copy_from_slice(bit_len);
        compress(core::slice::from_ref(&self.bytes));
        self.len = 0;
    }

    fn wipe(&mut self) {
        zeroize::bytes(&mut self.bytes);
        zeroize::usize(&mut self.len);
    }
}

/// Streaming SHA-256 context.
///
/// Cloning forks the hash state (useful for transcript hashes). The chaining
/// value and buffered input are best-effort zeroized on drop.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: BlockBuffer<SHA256_BLOCK_LEN>,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a context in the SHA-256 initial state.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SHA256_IV,
            buffer: BlockBuffer::new(),
            total_len: 0,
        }
    }

    /// Absorbs `data`.
    ///
    /// # Panics
    ///
    /// Panics if the total input exceeds 2^61 - 1 bytes, the FIPS 180-4 limit
    /// of 2^64 - 1 bits. Such inputs cannot occur on real hardware.
    pub fn update(&mut self, data: &[u8]) {
        self.total_len = self
            .total_len
            .checked_add(data.len() as u64)
            .filter(|&len| len < (1u64 << 61))
            .expect("SHA-256 input exceeds 2^64 bits");
        let state = &mut self.state;
        self.buffer
            .absorb(data, |blocks| compress256(state, blocks));
    }

    /// How many bytes complete the buffered block (0 when none is buffered).
    pub(crate) fn bytes_to_block_boundary(&self) -> usize {
        (SHA256_BLOCK_LEN - self.buffer.len) % SHA256_BLOCK_LEN
    }

    /// Accounts for `blocks` whole blocks that `compress` absorbs into the
    /// chaining value itself. `compress` returns whether it did.
    ///
    /// # Panics
    ///
    /// Panics if a partial block is buffered, or like [`Self::update`].
    pub(crate) fn absorb_blocks_with(
        &mut self,
        blocks: usize,
        compress: impl FnOnce(&mut [u32; 8]) -> bool,
    ) -> bool {
        assert_eq!(self.buffer.len, 0);
        let total_len = self
            .total_len
            .checked_add((blocks * SHA256_BLOCK_LEN) as u64)
            .filter(|&len| len < (1u64 << 61))
            .expect("SHA-256 input exceeds 2^64 bits");
        let done = compress(&mut self.state);
        if done {
            self.total_len = total_len;
        }
        done
    }

    /// Consumes the context and returns the 32-byte digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; SHA256_OUTPUT_LEN] {
        let mut out = [0u8; SHA256_OUTPUT_LEN];
        hash::Sealed::finish_into(&mut self, &mut out);
        out
    }
}

impl Drop for Sha256 {
    fn drop(&mut self) {
        zeroize::u32s(&mut self.state);
        self.buffer.wipe();
    }
}

impl hash::Sealed for Sha256 {
    #[inline]
    fn finish_into(&mut self, out: &mut [u8]) {
        let bit_len = (self.total_len << 3).to_be_bytes();
        let state = &mut self.state;
        self.buffer
            .pad(&bit_len, |blocks| compress256(state, blocks));
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state.iter()) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
    }
}

impl Hash for Sha256 {
    const BLOCK_LEN: usize = SHA256_BLOCK_LEN;
    const OUTPUT_LEN: usize = SHA256_OUTPUT_LEN;

    #[inline]
    fn new() -> Self {
        Sha256::new()
    }

    #[inline]
    fn update(&mut self, data: &[u8]) {
        Sha256::update(self, data);
    }
}

/// Shared SHA-384/SHA-512 engine; the variants differ only in IV and output
/// truncation.
#[derive(Clone)]
struct Engine512 {
    state: [u64; 8],
    buffer: BlockBuffer<SHA512_BLOCK_LEN>,
    total_len: u64,
}

impl Engine512 {
    const fn new(iv: [u64; 8]) -> Self {
        Self {
            state: iv,
            buffer: BlockBuffer::new(),
            total_len: 0,
        }
    }

    fn update(&mut self, data: &[u8]) {
        // Byte counts are kept in a u64: the 128-bit FIPS length field can
        // never be reached by an addressable input, but overflow of the byte
        // counter is still checked rather than wrapped.
        self.total_len = self
            .total_len
            .checked_add(data.len() as u64)
            .expect("SHA-512 input length counter overflow");
        let state = &mut self.state;
        self.buffer
            .absorb(data, |blocks| compress512(state, blocks));
    }

    fn finish_into(&mut self, out: &mut [u8]) {
        let bit_len = (u128::from(self.total_len) << 3).to_be_bytes();
        let state = &mut self.state;
        self.buffer
            .pad(&bit_len, |blocks| compress512(state, blocks));
        for (chunk, word) in out.chunks_mut(8).zip(self.state.iter()) {
            chunk.copy_from_slice(&word.to_be_bytes()[..chunk.len()]);
        }
    }
}

impl Drop for Engine512 {
    fn drop(&mut self) {
        zeroize::u64s(&mut self.state);
        self.buffer.wipe();
    }
}

/// Streaming SHA-384 context.
///
/// SHA-384 is SHA-512 with a distinct IV and a 48-byte truncated output. The
/// state is best-effort zeroized on drop.
#[derive(Clone)]
pub struct Sha384(Engine512);

impl Default for Sha384 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha384 {
    /// Creates a context in the SHA-384 initial state.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(Engine512::new(SHA384_IV))
    }

    /// Absorbs `data`.
    ///
    /// # Panics
    ///
    /// Panics only if the total input length overflows a `u64` byte counter.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    /// Consumes the context and returns the 48-byte digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; SHA384_OUTPUT_LEN] {
        let mut out = [0u8; SHA384_OUTPUT_LEN];
        self.0.finish_into(&mut out);
        out
    }
}

impl hash::Sealed for Sha384 {
    fn finish_into(&mut self, out: &mut [u8]) {
        self.0.finish_into(out);
    }
}

impl Hash for Sha384 {
    const BLOCK_LEN: usize = SHA512_BLOCK_LEN;
    const OUTPUT_LEN: usize = SHA384_OUTPUT_LEN;

    #[inline]
    fn new() -> Self {
        Sha384::new()
    }

    #[inline]
    fn update(&mut self, data: &[u8]) {
        Sha384::update(self, data);
    }
}

/// Streaming SHA-512 context.
///
/// The state is best-effort zeroized on drop.
#[derive(Clone)]
pub struct Sha512(Engine512);

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    /// Creates a context in the SHA-512 initial state.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(Engine512::new(SHA512_IV))
    }

    /// Absorbs `data`.
    ///
    /// # Panics
    ///
    /// Panics only if the total input length overflows a `u64` byte counter.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    /// Consumes the context and returns the 64-byte digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; SHA512_OUTPUT_LEN] {
        let mut out = [0u8; SHA512_OUTPUT_LEN];
        self.0.finish_into(&mut out);
        out
    }
}

impl hash::Sealed for Sha512 {
    fn finish_into(&mut self, out: &mut [u8]) {
        self.0.finish_into(out);
    }
}

impl Hash for Sha512 {
    const BLOCK_LEN: usize = SHA512_BLOCK_LEN;
    const OUTPUT_LEN: usize = SHA512_OUTPUT_LEN;

    #[inline]
    fn new() -> Self {
        Sha512::new()
    }

    #[inline]
    fn update(&mut self, data: &[u8]) {
        Sha512::update(self, data);
    }
}

/// One-shot SHA-256 of `data`.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; SHA256_OUTPUT_LEN] {
    let mut context = Sha256::new();
    context.update(data);
    context.finish()
}

/// One-shot SHA-224 of `data`: SHA-256 with another initial value, the last
/// word of the output dropped (FIPS 180-4 section 5.3.2).
#[must_use]
pub fn sha224(data: &[u8]) -> [u8; SHA224_OUTPUT_LEN] {
    let mut context = Sha256::new();
    context.state = SHA224_IV;
    context.update(data);
    let mut full = context.finish();
    let mut out = [0; SHA224_OUTPUT_LEN];
    out.copy_from_slice(&full[..SHA224_OUTPUT_LEN]);
    zeroize::bytes(&mut full);
    out
}

/// One-shot SHA-384 of `data`.
#[must_use]
pub fn sha384(data: &[u8]) -> [u8; SHA384_OUTPUT_LEN] {
    let mut context = Sha384::new();
    context.update(data);
    context.finish()
}

/// One-shot SHA-512 of `data`.
#[must_use]
pub fn sha512(data: &[u8]) -> [u8; SHA512_OUTPUT_LEN] {
    let mut context = Sha512::new();
    context.update(data);
    context.finish()
}

/// SHA-256 compression dispatch.
///
/// The accelerated path is selected by runtime CPU detection, which depends only
/// on the machine, never on data.
#[inline]
fn compress256(state: &mut [u32; 8], blocks: &[[u8; SHA256_BLOCK_LEN]]) {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        if asm::sha256_available() {
            asm::compress256(state, blocks);
            return;
        }
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if shani::available() {
        shani::compress256(state, blocks);
        return;
    }
    portable::compress256(state, blocks);
}

/// SHA-512 compression dispatch (also used by SHA-384).
#[inline]
fn compress512(state: &mut [u64; 8], blocks: &[[u8; SHA512_BLOCK_LEN]]) {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        if asm::sha512_available() {
            asm::compress512(state, blocks);
            return;
        }
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if avx2::available() {
        avx2::compress512(state, blocks);
        return;
    }
    portable::compress512(state, blocks);
}

#[cfg(test)]
pub(crate) fn hash_to_vec(algorithm: Algorithm, data: &[u8]) -> std::vec::Vec<u8> {
    match algorithm {
        Algorithm::Sha256 => sha256(data).to_vec(),
        Algorithm::Sha384 => sha384(data).to_vec(),
        Algorithm::Sha512 => sha512(data).to_vec(),
    }
}

/// Test-only algorithm selector used by table-driven vector tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Algorithm {
    Sha256,
    Sha384,
    Sha512,
}
