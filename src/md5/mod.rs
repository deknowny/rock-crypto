//! MD5 (RFC 1321), legacy use only.
//!
//! MD5 is broken: collisions cost seconds. It is here because old protocols
//! fix it on the wire, for example to turn a password into a key. Use it only
//! where a protocol leaves no choice, never for signatures or integrity.
//!
//! Portable Rust with fixed 32-bit add/rotate/boolean operations: no
//! secret-indexed tables and no branches on message bytes. Buffering and
//! padding branch only on the public message length.

use crate::hash::{self, Digest, Hash};
use crate::zeroize;

#[cfg(test)]
mod tests;

/// Length in bytes of an MD5 digest.
pub const OUTPUT_LEN: usize = 16;

/// Length in bytes of one MD5 input block.
pub const BLOCK_LEN: usize = 64;

/// The initial chaining value, RFC 1321 section 3.3.
const INITIAL_STATE: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

/// Left rotations, one row per round, RFC 1321 section 3.4.
const ROTATIONS: [[u32; 4]; 4] = [
    [7, 12, 17, 22],
    [5, 9, 14, 20],
    [4, 11, 16, 23],
    [6, 10, 15, 21],
];

/// `floor(2^32 * abs(sin(i + 1)))`, RFC 1321 section 3.4.
const SINES: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

/// Streaming MD5 hasher.
///
/// The input may be secret (a password), so the chaining state and the partial
/// block are best-effort zeroized on drop and there is no `Debug`.
#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    buffer: [u8; BLOCK_LEN],
    buffered: usize,
    total_len: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5 {
    /// Creates a hasher for an empty message.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            buffer: [0; BLOCK_LEN],
            buffered: 0,
            total_len: 0,
        }
    }

    /// Appends `data` to the message. Never fails; any length is accepted (the
    /// length field is modulo 2^64 bits, as RFC 1321 says).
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
            compress(&mut self.state, &self.buffer);
        }
        let (blocks, tail) = data.as_chunks::<BLOCK_LEN>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        self.buffer[..tail.len()].copy_from_slice(tail);
        self.buffered = tail.len();
    }

    /// Finishes the message and returns its 16-byte digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; OUTPUT_LEN] {
        const LENGTH_AT: usize = BLOCK_LEN - 8;
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffered] = 0x80;
        self.buffer[self.buffered + 1..].fill(0);
        if self.buffered >= LENGTH_AT {
            compress(&mut self.state, &self.buffer);
            self.buffer.fill(0);
        }
        self.buffer[LENGTH_AT..].copy_from_slice(&bit_len.to_le_bytes());
        compress(&mut self.state, &self.buffer);

        let mut out = [0; OUTPUT_LEN];
        for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *bytes = word.to_le_bytes();
        }
        out
    }
}

impl Drop for Md5 {
    fn drop(&mut self) {
        zeroize::u32s(&mut self.state);
        zeroize::bytes(&mut self.buffer);
    }
}

impl hash::Sealed for Md5 {}

impl Hash for Md5 {
    const BLOCK_LEN: usize = BLOCK_LEN;
    const OUTPUT_LEN: usize = OUTPUT_LEN;

    fn new() -> Self {
        Self::new()
    }

    fn update(&mut self, data: &[u8]) {
        Self::update(self, data);
    }

    fn finish_digest(self) -> Digest {
        let mut out = self.finish();
        let digest = Digest::from_prefix(&out, OUTPUT_LEN);
        zeroize::bytes(&mut out);
        digest
    }
}

/// Returns the MD5 digest of `data` in one call.
#[must_use]
pub fn md5(data: &[u8]) -> [u8; OUTPUT_LEN] {
    let mut hasher = Md5::new();
    hasher.update(data);
    hasher.finish()
}

/// RFC 1321 section 3.4: four rounds of sixteen steps over one block.
fn compress(state: &mut [u32; 4], block: &[u8; BLOCK_LEN]) {
    let mut words = [0; 16];
    for (word, bytes) in words.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    let [mut a, mut b, mut c, mut d] = *state;
    for step in 0..64 {
        // The step is public, so choosing by it leaks nothing.
        let (mixed, word) = match step / 16 {
            0 => ((b & c) | (!b & d), step),
            1 => ((b & d) | (c & !d), 5 * step + 1),
            2 => (b ^ c ^ d, 3 * step + 5),
            _ => (c ^ (b | !d), 7 * step),
        };
        let sum = a
            .wrapping_add(mixed)
            .wrapping_add(words[word % 16])
            .wrapping_add(SINES[step]);
        (a, d, c) = (d, c, b);
        b = b.wrapping_add(sum.rotate_left(ROTATIONS[step / 16][step % 4]));
    }
    for (word, add) in state.iter_mut().zip([a, b, c, d]) {
        *word = word.wrapping_add(add);
    }
    zeroize::u32s(&mut words);
}
