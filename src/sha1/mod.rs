//! SHA-1 (FIPS 180-4), legacy use only.
//!
//! SHA-1 is collision-broken and must not be used for new signatures,
//! certificates, or content addressing. It is provided because legacy
//! protocols still fix it on the wire: MTProto 2.0 auth-key ids and the
//! handshake's `new_nonce` hashes, MTProto 1.0 `msg_key`, and the RSA_PAD
//! construction of the key exchange all specify SHA-1. Use it only where a
//! protocol leaves no choice.
//!
//! The portable compression uses fixed 32-bit add/rotate/xor/and operations;
//! with the default `asm` feature the ARMv8 and x86 SHA instructions run it
//! where runtime detection finds them. The code has no secret-indexed tables and no branches on message
//! bytes; buffering and padding branch only on the public message length.
//! See `audit/sha1.md`.

use crate::hash::{self, Digest, Hash};
use crate::zeroize;

mod hmac;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
mod armv8;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
mod shani;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
use armv8 as asm;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
use shani as asm;

#[cfg(test)]
mod tests;

pub use hmac::{HmacSha1, VerifyError, hmac_sha1};

/// Length in bytes of a SHA-1 digest.
pub const OUTPUT_LEN: usize = 20;

/// Length in bytes of one SHA-1 input block.
pub const BLOCK_LEN: usize = 64;

/// SHA-1 initial chaining value, FIPS 180-4 section 5.3.1.
const INITIAL_STATE: [u32; 5] = [
    0x6745_2301,
    0xefcd_ab89,
    0x98ba_dcfe,
    0x1032_5476,
    0xc3d2_e1f0,
];

/// Streaming SHA-1 hasher.
///
/// Feed input with [`Sha1::update`] in any chunking and finish with
/// [`Sha1::finalize`]; the digest only depends on the concatenated input.
/// Hashing state can be derived from secret input (MTProto hashes auth-key
/// material), so the type does not implement `Debug` and the chaining state
/// and partial block are best-effort zeroized on drop (see
/// `crate::zeroize` for the limits of that guarantee). `Clone` copies the
/// state, which is useful for hashing a shared prefix once; each copy is
/// wiped independently.
///
/// The message length counter wraps modulo 2^64 bits like other byte-oriented
/// implementations; FIPS 180-4 limits SHA-1 inputs to fewer than 2^64 bits,
/// which no in-memory caller can reach.
#[derive(Clone)]
pub struct Sha1 {
    state: [u32; 5],
    buffer: [u8; BLOCK_LEN],
    buffered: usize,
    total_len: u64,
}

impl Default for Sha1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha1 {
    /// Creates a hasher for an empty message.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            buffer: [0; BLOCK_LEN],
            buffered: 0,
            total_len: 0,
        }
    }

    /// Appends `data` to the message. Never fails; any length is accepted.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);

        if self.buffered != 0 {
            let take = (BLOCK_LEN - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered < BLOCK_LEN {
                return;
            }
            compress(&mut self.state, core::slice::from_ref(&self.buffer));
            self.buffered = 0;
        }

        let (blocks, tail) = data.as_chunks::<BLOCK_LEN>();
        if !blocks.is_empty() {
            compress(&mut self.state, blocks);
        }
        self.buffer[..tail.len()].copy_from_slice(tail);
        self.buffered = tail.len();
    }

    /// Finishes the message and returns its 20-byte digest.
    ///
    /// Consumes the hasher; clone it first to continue hashing a prefix.
    #[must_use]
    pub fn finalize(mut self) -> [u8; OUTPUT_LEN] {
        let bit_len = self.total_len.wrapping_mul(8);

        // FIPS 180-4 section 5.1.1: append 0x80, zero-pad to 56 mod 64, then
        // the 64-bit big-endian bit length. The branch depends only on the
        // public message length.
        let mut index = self.buffered;
        self.buffer[index] = 0x80;
        index += 1;
        if index > BLOCK_LEN - 8 {
            self.buffer[index..].fill(0);
            compress(&mut self.state, core::slice::from_ref(&self.buffer));
            index = 0;
        }
        self.buffer[index..BLOCK_LEN - 8].fill(0);
        self.buffer[BLOCK_LEN - 8..].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut self.state, core::slice::from_ref(&self.buffer));

        let mut out = [0u8; OUTPUT_LEN];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl Drop for Sha1 {
    fn drop(&mut self) {
        zeroize::u32s(&mut self.state);
        zeroize::bytes(&mut self.buffer);
        zeroize::usize(&mut self.buffered);
    }
}

impl hash::Sealed for Sha1 {}

/// For HKDF and HMAC where a protocol fixes SHA-1.
impl Hash for Sha1 {
    const BLOCK_LEN: usize = BLOCK_LEN;
    const OUTPUT_LEN: usize = OUTPUT_LEN;

    fn new() -> Self {
        Self::new()
    }

    fn update(&mut self, data: &[u8]) {
        Self::update(self, data);
    }

    fn finish_digest(self) -> Digest {
        let mut out = self.finalize();
        let digest = Digest::from_prefix(&out, OUTPUT_LEN);
        zeroize::bytes(&mut out);
        digest
    }
}

/// Returns the SHA-1 digest of `data` in one call.
#[must_use]
pub fn digest(data: &[u8]) -> [u8; OUTPUT_LEN] {
    let mut hasher = Sha1::new();
    hasher.update(data);
    hasher.finalize()
}

/// Compression dispatch: depends only on the machine, never on data.
#[inline]
fn compress(state: &mut [u32; 5], blocks: &[[u8; BLOCK_LEN]]) {
    #[cfg(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if asm::available() {
        asm::compress(state, blocks);
        return;
    }
    for block in blocks {
        compress_portable(state, block);
    }
}

/// FIPS 180-4 section 6.1.2 compression of one 64-byte block.
///
/// The message schedule is kept in a 16-word ring so `w` stays in registers or
/// one small stack array; it is wiped before returning because it is a direct
/// function of the (possibly secret) block.
fn compress_portable(state: &mut [u32; 5], block: &[u8; BLOCK_LEN]) {
    let mut w = [0u32; 16];
    for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }

    let [mut a, mut b, mut c, mut d, mut e] = *state;
    for t in 0..80 {
        if t >= 16 {
            let s = t & 15;
            w[s] = (w[(t + 13) & 15] ^ w[(t + 8) & 15] ^ w[(t + 2) & 15] ^ w[s]).rotate_left(1);
        }
        // `t` is a public loop index, so selecting the round function by
        // range is not a secret-dependent branch.
        let (f, k) = match t {
            0..=19 => ((b & c) | (!b & d), 0x5a82_7999),
            20..=39 => (b ^ c ^ d, 0x6ed9_eba1),
            40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
            _ => (b ^ c ^ d, 0xca62_c1d6),
        };
        let temp = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(w[t & 15]);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = temp;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    zeroize::u32s(&mut w);
}
