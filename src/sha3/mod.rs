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

/// Keccak-f\[1600\] permutation on 25 little-endian lanes, `state[x + 5 y]`.
///
/// Each round is written out lane by lane (generated from the FIPS 202 step
/// definitions), so all indices and rotation counts are constants and the
/// state lives in registers for the whole permutation.
#[allow(clippy::too_many_lines)]
fn keccak_f1600(state: &mut [u64; LANES]) {
    let [
        mut a00,
        mut a01,
        mut a02,
        mut a03,
        mut a04,
        mut a05,
        mut a06,
        mut a07,
        mut a08,
        mut a09,
        mut a10,
        mut a11,
        mut a12,
        mut a13,
        mut a14,
        mut a15,
        mut a16,
        mut a17,
        mut a18,
        mut a19,
        mut a20,
        mut a21,
        mut a22,
        mut a23,
        mut a24,
    ] = *state;
    for &round_constant in &ROUND_CONSTANTS {
        // theta
        let c0 = a00 ^ a05 ^ a10 ^ a15 ^ a20;
        let c1 = a01 ^ a06 ^ a11 ^ a16 ^ a21;
        let c2 = a02 ^ a07 ^ a12 ^ a17 ^ a22;
        let c3 = a03 ^ a08 ^ a13 ^ a18 ^ a23;
        let c4 = a04 ^ a09 ^ a14 ^ a19 ^ a24;
        let d0 = c4 ^ c1.rotate_left(1);
        let d1 = c0 ^ c2.rotate_left(1);
        let d2 = c1 ^ c3.rotate_left(1);
        let d3 = c2 ^ c4.rotate_left(1);
        let d4 = c3 ^ c0.rotate_left(1);
        // rho and pi: B[y, 2x + 3y] = rot(A[x, y] ^ D[x], r[x, y])
        let b00 = a00 ^ d0;
        let b16 = (a05 ^ d0).rotate_left(36);
        let b07 = (a10 ^ d0).rotate_left(3);
        let b23 = (a15 ^ d0).rotate_left(41);
        let b14 = (a20 ^ d0).rotate_left(18);
        let b10 = (a01 ^ d1).rotate_left(1);
        let b01 = (a06 ^ d1).rotate_left(44);
        let b17 = (a11 ^ d1).rotate_left(10);
        let b08 = (a16 ^ d1).rotate_left(45);
        let b24 = (a21 ^ d1).rotate_left(2);
        let b20 = (a02 ^ d2).rotate_left(62);
        let b11 = (a07 ^ d2).rotate_left(6);
        let b02 = (a12 ^ d2).rotate_left(43);
        let b18 = (a17 ^ d2).rotate_left(15);
        let b09 = (a22 ^ d2).rotate_left(61);
        let b05 = (a03 ^ d3).rotate_left(28);
        let b21 = (a08 ^ d3).rotate_left(55);
        let b12 = (a13 ^ d3).rotate_left(25);
        let b03 = (a18 ^ d3).rotate_left(21);
        let b19 = (a23 ^ d3).rotate_left(56);
        let b15 = (a04 ^ d4).rotate_left(27);
        let b06 = (a09 ^ d4).rotate_left(20);
        let b22 = (a14 ^ d4).rotate_left(39);
        let b13 = (a19 ^ d4).rotate_left(8);
        let b04 = (a24 ^ d4).rotate_left(14);
        // chi
        a00 = b00 ^ (!b01 & b02);
        a01 = b01 ^ (!b02 & b03);
        a02 = b02 ^ (!b03 & b04);
        a03 = b03 ^ (!b04 & b00);
        a04 = b04 ^ (!b00 & b01);
        a05 = b05 ^ (!b06 & b07);
        a06 = b06 ^ (!b07 & b08);
        a07 = b07 ^ (!b08 & b09);
        a08 = b08 ^ (!b09 & b05);
        a09 = b09 ^ (!b05 & b06);
        a10 = b10 ^ (!b11 & b12);
        a11 = b11 ^ (!b12 & b13);
        a12 = b12 ^ (!b13 & b14);
        a13 = b13 ^ (!b14 & b10);
        a14 = b14 ^ (!b10 & b11);
        a15 = b15 ^ (!b16 & b17);
        a16 = b16 ^ (!b17 & b18);
        a17 = b17 ^ (!b18 & b19);
        a18 = b18 ^ (!b19 & b15);
        a19 = b19 ^ (!b15 & b16);
        a20 = b20 ^ (!b21 & b22);
        a21 = b21 ^ (!b22 & b23);
        a22 = b22 ^ (!b23 & b24);
        a23 = b23 ^ (!b24 & b20);
        a24 = b24 ^ (!b20 & b21);
        // iota
        a00 ^= round_constant;
    }
    *state = [
        a00, a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11, a12, a13, a14, a15, a16, a17,
        a18, a19, a20, a21, a22, a23, a24,
    ];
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

    /// XORs `data` into the rate at byte `offset` (`offset + data.len() <= RATE`).
    /// Whole aligned lanes take one 8-byte XOR each.
    fn xor_bytes(&mut self, mut offset: usize, mut data: &[u8]) {
        while !offset.is_multiple_of(8) && !data.is_empty() {
            self.xor_byte(offset, data[0]);
            offset += 1;
            data = &data[1..];
        }
        let (lanes, rest) = data.as_chunks::<8>();
        for (lane, chunk) in self.state[offset / 8..].iter_mut().zip(lanes) {
            *lane ^= u64::from_le_bytes(*chunk);
        }
        offset += 8 * lanes.len();
        for (index, &byte) in rest.iter().enumerate() {
            self.xor_byte(offset + index, byte);
        }
    }

    /// Copies rate bytes starting at `offset` into `out` (`offset + out.len() <= RATE`).
    fn read_bytes(&self, mut offset: usize, mut out: &mut [u8]) {
        while !out.is_empty() {
            let lane = self.state[offset / 8].to_le_bytes();
            let start = offset % 8;
            let take = (8 - start).min(out.len());
            out[..take].copy_from_slice(&lane[start..start + take]);
            offset += take;
            out = &mut out[take..];
        }
    }

    fn absorb(&mut self, mut data: &[u8]) {
        assert!(!self.squeezing, "absorb after squeeze");
        while !data.is_empty() {
            let take = (RATE - self.offset).min(data.len());
            self.xor_bytes(self.offset, &data[..take]);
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

    fn squeeze(&mut self, mut out: &mut [u8]) {
        if !self.squeezing {
            self.pad();
        }
        while !out.is_empty() {
            if self.offset == RATE {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
            let take = (RATE - self.offset).min(out.len());
            let (head, tail) = out.split_at_mut(take);
            self.read_bytes(self.offset, head);
            self.offset += take;
            out = tail;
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
