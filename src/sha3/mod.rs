//! SHA-3 and SHAKE (FIPS 202): the Keccak-f\[1600\] sponge.
//!
//! Provides SHA3-256 and SHA3-512 digests and the SHAKE128/SHAKE256
//! extendable-output functions with incremental absorb and squeeze. ML-KEM
//! (FIPS 203) builds its `H`, `G`, `J`, `PRF` and `XOF` from these.
//!
//! # Constant-Time Scope
//!
//! The permutation uses only fixed rotations, XOR, AND and NOT on 64-bit
//! lanes: no table lookups indexed by state and no data-dependent branches.
//! Input lengths and the boundaries of `absorb`/`squeeze` calls are public.
//!
//! # Key material
//!
//! Sponge states may hold secrets (ML-KEM seeds); they are best-effort
//! zeroized on drop.

use crate::zeroize;

#[cfg(test)]
mod tests;

/// Lanes in the Keccak state.
const LANES: usize = 25;

/// Round constants for Keccak-f\[1600\] (FIPS 202 §3.2.5).
const ROUND_CONSTANTS: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Rotation offsets for the combined rho/pi step, in pi traversal order.
const RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

/// Lane indices visited by pi, starting from lane 1.
const PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// Keccak-f\[1600\] permutation on 25 little-endian lanes.
fn keccak_f1600(state: &mut [u64; LANES]) {
    for &round_constant in &ROUND_CONSTANTS {
        // theta
        let mut columns = [0u64; 5];
        for x in 0..5 {
            columns[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = columns[(x + 4) % 5] ^ columns[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        // rho and pi
        let mut carried = state[1];
        for i in 0..24 {
            let target = PI[i];
            let next = state[target];
            state[target] = carried.rotate_left(RHO[i]);
            carried = next;
        }
        // chi
        for y in 0..5 {
            let row = [
                state[5 * y],
                state[5 * y + 1],
                state[5 * y + 2],
                state[5 * y + 3],
                state[5 * y + 4],
            ];
            for x in 0..5 {
                state[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        // iota
        state[0] ^= round_constant;
    }
}

/// A Keccak sponge with rate `RATE` bytes and domain separation byte `DS`.
///
/// `RATE` is 168 (SHAKE128), 136 (SHA3-256, SHAKE256) or 72 (SHA3-512).
#[derive(Clone)]
struct Sponge<const RATE: usize, const DS: u8> {
    state: [u64; LANES],
    /// Absorb: bytes XORed into the current block. Squeeze: bytes already read
    /// from the current block.
    offset: usize,
    squeezing: bool,
}

impl<const RATE: usize, const DS: u8> Sponge<RATE, DS> {
    const fn new() -> Self {
        Self {
            state: [0; LANES],
            offset: 0,
            squeezing: false,
        }
    }

    fn xor_byte(&mut self, index: usize, byte: u8) {
        self.state[index / 8] ^= u64::from(byte) << (8 * (index % 8));
    }

    fn byte(&self, index: usize) -> u8 {
        (self.state[index / 8] >> (8 * (index % 8))) as u8
    }

    fn absorb(&mut self, mut data: &[u8]) {
        assert!(!self.squeezing, "absorb after squeeze");
        while !data.is_empty() {
            if self.offset == 0 && data.len() >= RATE {
                // Whole blocks: XOR eight bytes per lane.
                let (block, rest) = data.split_at(RATE);
                for (lane, chunk) in self.state.iter_mut().zip(block.as_chunks::<8>().0) {
                    *lane ^= u64::from_le_bytes(*chunk);
                }
                keccak_f1600(&mut self.state);
                data = rest;
                continue;
            }
            let take = (RATE - self.offset).min(data.len());
            for (i, &byte) in data[..take].iter().enumerate() {
                self.xor_byte(self.offset + i, byte);
            }
            self.offset += take;
            data = &data[take..];
            if self.offset == RATE {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
        }
    }

    fn pad(&mut self) {
        self.xor_byte(self.offset, DS);
        self.xor_byte(RATE - 1, 0x80);
        keccak_f1600(&mut self.state);
        self.offset = 0;
        self.squeezing = true;
    }

    fn squeeze(&mut self, out: &mut [u8]) {
        if !self.squeezing {
            self.pad();
        }
        for byte in out {
            if self.offset == RATE {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
            *byte = self.byte(self.offset);
            self.offset += 1;
        }
    }
}

impl<const RATE: usize, const DS: u8> Drop for Sponge<RATE, DS> {
    fn drop(&mut self) {
        zeroize::u64s(&mut self.state);
    }
}

/// SHA3-256 digest length in bytes.
pub const SHA3_256_OUTPUT_LEN: usize = 32;
/// SHA3-512 digest length in bytes.
pub const SHA3_512_OUTPUT_LEN: usize = 64;

/// Streaming SHA3-256 (FIPS 202).
#[derive(Clone)]
pub struct Sha3_256(Sponge<136, 0x06>);

impl Default for Sha3_256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha3_256 {
    /// A context in the initial state.
    #[must_use]
    pub const fn new() -> Self {
        Self(Sponge::new())
    }

    /// Absorbs `data`.
    pub fn update(&mut self, data: &[u8]) {
        self.0.absorb(data);
    }

    /// Returns the digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; SHA3_256_OUTPUT_LEN] {
        let mut out = [0u8; SHA3_256_OUTPUT_LEN];
        self.0.squeeze(&mut out);
        out
    }
}

/// Streaming SHA3-512 (FIPS 202).
#[derive(Clone)]
pub struct Sha3_512(Sponge<72, 0x06>);

impl Default for Sha3_512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha3_512 {
    /// A context in the initial state.
    #[must_use]
    pub const fn new() -> Self {
        Self(Sponge::new())
    }

    /// Absorbs `data`.
    pub fn update(&mut self, data: &[u8]) {
        self.0.absorb(data);
    }

    /// Returns the digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; SHA3_512_OUTPUT_LEN] {
        let mut out = [0u8; SHA3_512_OUTPUT_LEN];
        self.0.squeeze(&mut out);
        out
    }
}

/// One-shot SHA3-256.
#[must_use]
pub fn sha3_256(data: &[u8]) -> [u8; SHA3_256_OUTPUT_LEN] {
    let mut context = Sha3_256::new();
    context.update(data);
    context.finish()
}

/// One-shot SHA3-512.
#[must_use]
pub fn sha3_512(data: &[u8]) -> [u8; SHA3_512_OUTPUT_LEN] {
    let mut context = Sha3_512::new();
    context.update(data);
    context.finish()
}

macro_rules! shake {
    ($name:ident, $rate:literal, $doc:literal) => {
        #[doc = concat!("Incremental ", $doc, " (FIPS 202): absorb any number of times, then squeeze any")]
        /// number of times. Absorbing after the first squeeze panics.
        #[derive(Clone)]
        pub struct $name(Sponge<$rate, 0x1f>);

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// A context in the initial state.
            #[must_use]
            pub const fn new() -> Self {
                Self(Sponge::new())
            }

            /// Absorbs `data`.
            ///
            /// # Panics
            ///
            /// Panics if called after [`Self::squeeze`].
            pub fn absorb(&mut self, data: &[u8]) {
                self.0.absorb(data);
            }

            /// Fills `out` with the next output bytes.
            pub fn squeeze(&mut self, out: &mut [u8]) {
                self.0.squeeze(out);
            }
        }
    };
}

shake!(Shake128, 168, "SHAKE128");
shake!(Shake256, 136, "SHAKE256");
