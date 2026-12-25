//! Constant-time portable AES: bitsliced over four blocks in eight `u64` planes.
//!
//! # Representation
//!
//! A [`State`] holds four AES blocks as eight bit planes. Plane `b` collects
//! bit `b` (bit 0 = least significant) of all 64 bytes. The byte at AES row
//! `r`, column `c` of block `k` lives at bit index
//!
//! ```text
//! k + 4 * (c + 4 * r)
//! ```
//!
//! so each row is a 16-bit field, each column inside it a 4-bit nibble, and
//! the four blocks are the bits of the nibble. With this layout:
//!
//! - `SubBytes` is a Boolean circuit applied to the eight planes (all 64
//!   bytes at once);
//! - `ShiftRows` rotates each 16-bit row field by `4 * r` bits;
//! - `MixColumns` needs "the same column one row down", which is a rotation of
//!   the whole 64-bit plane by 16 bits;
//! - `AddRoundKey` XORs planes of a round key replicated into all four lanes.
//!
//! The S-box is the 113-gate Boyar-Peralta circuit (J. Boyar, R. Peralta, "A
//! depth-16 circuit for the AES S-box", 2011), written out here from the
//! published gate list and checked exhaustively against an S-box computed by
//! GF(2^8) inversion in the tests. The inverse S-box reuses the forward circuit
//! between two inverse affine maps (`InvSubBytes = A^-1 . SubBytes . A^-1`
//! with `A^-1(x) = L^-1 x ^ 0x05`), which costs 48 extra XORs but keeps one
//! audited nonlinear circuit. `InvMixColumns` is computed as `MixColumns`
//! after the `{05,00,04,00}` circulant pre-multiplication.
//!
//! This is an independent design (not the RustCrypto/BearSSL fixslice
//! layout): it favours a layout whose every step can be checked by reading,
//! at the cost of doing four blocks of work even for one block.
//!
//! # Constant time
//!
//! Every operation is a fixed sequence of `u64` AND/XOR/NOT/shift/rotate on
//! secret data; no memory address or branch depends on key or data bytes.
//! Packing uses public byte positions only. Loops branch only on public block
//! counts. See `audit/aes.md`.

use crate::zeroize;

/// Maximum number of AES rounds (AES-256).
pub(super) const MAX_ROUNDS: usize = 14;

/// Round keys as bytes: `rounds + 1` used entries, the rest zero.
pub(crate) type RoundKeys = [[u8; 16]; MAX_ROUNDS + 1];

/// Four bitsliced blocks; see the module documentation for the layout.
type State = [u64; 8];

/// AES key expansion round constants, FIPS-197 section 5.2.
const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

/// FIPS-197 key expansion into byte round keys.
///
/// `key` must be 16, 24 or 32 bytes and `rounds` the matching 10, 12 or 14;
/// callers construct both from typed keys. `SubWord` goes through the
/// bitsliced S-box circuit, so the expansion has no secret-indexed table
/// either. The word buffer is wiped before returning; `round_keys` belongs to
/// the caller, which must wipe it.
#[inline(never)]
pub(super) fn expand_key(key: &[u8], rounds: usize, round_keys: &mut RoundKeys) {
    let nk = key.len() / 4;
    debug_assert!(matches!((nk, rounds), (4, 10) | (6, 12) | (8, 14)));
    let total_words = 4 * (rounds + 1);

    let mut words = [[0u8; 4]; 4 * (MAX_ROUNDS + 1)];
    for (word, chunk) in words.iter_mut().zip(key.as_chunks::<4>().0) {
        *word = *chunk;
    }
    for index in nk..total_words {
        let mut temp = words[index - 1];
        // `index` is public, so these branches depend only on key size.
        if index % nk == 0 {
            temp.rotate_left(1);
            temp = sub_word(temp);
            temp[0] ^= RCON[index / nk - 1];
        } else if nk > 6 && index % nk == 4 {
            temp = sub_word(temp);
        }
        let mut previous = words[index - nk];
        for (out, (&earlier, &mixed)) in words[index].iter_mut().zip(previous.iter().zip(&temp)) {
            *out = earlier ^ mixed;
        }
        zeroize::bytes(&mut temp);
        zeroize::bytes(&mut previous);
    }

    for (round_key, group) in round_keys
        .iter_mut()
        .zip(words.as_chunks::<4>().0)
        .take(rounds + 1)
    {
        *round_key = group.as_flattened().try_into().expect("four words");
    }
    zeroize::bytes(words.as_flattened_mut());
}

/// Applies the S-box to the four bytes of a key schedule word.
fn sub_word(word: [u8; 4]) -> [u8; 4] {
    // Byte `j` goes to bit `j` of every plane; the circuit is bitwise, so the
    // unused upper bits are harmless and ignored on unpacking.
    let mut planes = [0u64; 8];
    for (bit, plane) in planes.iter_mut().enumerate() {
        for (position, &byte) in word.iter().enumerate() {
            *plane |= u64::from((byte >> bit) & 1) << position;
        }
    }
    sub_bytes(&mut planes);
    let mut out = [0u8; 4];
    for (position, byte) in out.iter_mut().enumerate() {
        for (bit, plane) in planes.iter().enumerate() {
            *byte |= (((plane >> position) & 1) as u8) << bit;
        }
    }
    zeroize::u64s(&mut planes);
    out
}

/// Bitsliced round keys, each replicated into all four block lanes.
///
/// Wiped on drop.
#[derive(Clone)]
pub(super) struct Sliced {
    keys: [State; MAX_ROUNDS + 1],
    rounds: usize,
}

impl Sliced {
    /// Without a key, to be followed by [`Self::fill`].
    pub(super) fn empty(rounds: usize) -> Self {
        Self {
            keys: [[0u64; 8]; MAX_ROUNDS + 1],
            rounds,
        }
    }

    /// Expands `key` and bitslices the round keys. Not inlined: the hardware backends share the
    /// callers, and their frames need no room for this.
    #[inline(never)]
    pub(super) fn fill(&mut self, key: &[u8]) {
        let mut round_keys = [[0u8; 16]; MAX_ROUNDS + 1];
        expand_key(key, self.rounds, &mut round_keys);
        for (sliced, round_key) in self.keys.iter_mut().zip(&round_keys).take(self.rounds + 1) {
            *sliced = pack(&[*round_key; 4]);
        }
        zeroize::bytes(round_keys.as_flattened_mut());
    }

    /// Encrypts any number of blocks in place, four per bitsliced pass.
    pub(super) fn encrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        for group in blocks.chunks_mut(4) {
            let mut lanes = [[0u8; 16]; 4];
            lanes[..group.len()].copy_from_slice(group);
            let mut state = pack(&lanes);
            self.encrypt_state(&mut state);
            unpack(&state, &mut lanes);
            group.copy_from_slice(&lanes[..group.len()]);
            zeroize::u64s(&mut state);
            zeroize::bytes(lanes.as_flattened_mut());
        }
    }

    /// Decrypts any number of blocks in place, four per bitsliced pass.
    pub(super) fn decrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        for group in blocks.chunks_mut(4) {
            let mut lanes = [[0u8; 16]; 4];
            lanes[..group.len()].copy_from_slice(group);
            let mut state = pack(&lanes);
            self.decrypt_state(&mut state);
            unpack(&state, &mut lanes);
            group.copy_from_slice(&lanes[..group.len()]);
            zeroize::u64s(&mut state);
            zeroize::bytes(lanes.as_flattened_mut());
        }
    }

    fn encrypt_state(&self, state: &mut State) {
        add_round_key(state, &self.keys[0]);
        for round_key in &self.keys[1..self.rounds] {
            sub_bytes(state);
            shift_rows(state);
            mix_columns(state);
            add_round_key(state, round_key);
        }
        sub_bytes(state);
        shift_rows(state);
        add_round_key(state, &self.keys[self.rounds]);
    }

    fn decrypt_state(&self, state: &mut State) {
        add_round_key(state, &self.keys[self.rounds]);
        for round_key in self.keys[1..self.rounds].iter().rev() {
            inv_shift_rows(state);
            inv_sub_bytes(state);
            add_round_key(state, round_key);
            inv_mix_columns(state);
        }
        inv_shift_rows(state);
        inv_sub_bytes(state);
        add_round_key(state, &self.keys[0]);
    }
}

impl Drop for Sliced {
    fn drop(&mut self) {
        zeroize::u64s(self.keys.as_flattened_mut());
    }
}

/// Transposes an 8x8 bit matrix stored row-major in a `u64` (byte `i` is row
/// `i`, bit `j` of that byte is column `j`). Three delta swaps exchange 1x1,
/// 2x2 and 4x4 off-diagonal sub-blocks; the transform is an involution.
#[inline(always)]
fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^ t ^ (t << 28)
}

/// Byte offset inside a 16-byte AES block (column-major, FIPS-197 section
/// 3.4) of bitsliced index `index` = `k + 4 * (c + 4 * r)`, plus its block.
#[inline(always)]
const fn source_of(index: usize) -> (usize, usize) {
    let block = index % 4;
    let column = (index / 4) % 4;
    let row = index / 16;
    (block, row + 4 * column)
}

/// Converts four blocks into bit planes.
///
/// The 64 bytes are visited in bitsliced-index order, eight at a time; each
/// group of eight is transposed so byte `b` of the result is the eight bits
/// destined for plane `b`.
#[inline(always)]
fn pack(blocks: &[[u8; 16]; 4]) -> State {
    let mut state = [0u64; 8];
    for word in 0..8 {
        let mut gathered = 0u64;
        for lane in 0..8 {
            let (block, offset) = source_of(8 * word + lane);
            gathered |= u64::from(blocks[block][offset]) << (8 * lane);
        }
        let transposed = transpose8(gathered);
        for (bit, plane) in state.iter_mut().enumerate() {
            *plane |= ((transposed >> (8 * bit)) & 0xff) << (8 * word);
        }
    }
    state
}

/// Inverse of [`pack`].
#[inline(always)]
fn unpack(state: &State, blocks: &mut [[u8; 16]; 4]) {
    for word in 0..8 {
        let mut gathered = 0u64;
        for (bit, plane) in state.iter().enumerate() {
            gathered |= ((plane >> (8 * word)) & 0xff) << (8 * bit);
        }
        let transposed = transpose8(gathered);
        for lane in 0..8 {
            let (block, offset) = source_of(8 * word + lane);
            blocks[block][offset] = (transposed >> (8 * lane)) as u8;
        }
    }
}

#[inline(always)]
fn add_round_key(state: &mut State, key: &State) {
    for (plane, key_plane) in state.iter_mut().zip(key) {
        *plane ^= key_plane;
    }
}

/// `ShiftRows`: row `r` moves column `c + r` into column `c`, i.e. each
/// 16-bit row field rotates right by `4 * r` bits.
#[inline(always)]
fn shift_rows(state: &mut State) {
    for plane in state.iter_mut() {
        let x = *plane;
        *plane = (x & 0x0000_0000_0000_ffff)
            | ((x >> 4) & 0x0000_0000_0fff_0000)
            | ((x << 12) & 0x0000_0000_f000_0000)
            | ((x >> 8) & 0x0000_00ff_0000_0000)
            | ((x << 8) & 0x0000_ff00_0000_0000)
            | ((x >> 12) & 0x000f_0000_0000_0000)
            | ((x << 4) & 0xfff0_0000_0000_0000);
    }
}

/// `InvShiftRows`: each 16-bit row field rotates left by `4 * r` bits.
#[inline(always)]
fn inv_shift_rows(state: &mut State) {
    for plane in state.iter_mut() {
        let x = *plane;
        *plane = (x & 0x0000_0000_0000_ffff)
            | ((x << 4) & 0x0000_0000_fff0_0000)
            | ((x >> 12) & 0x0000_0000_000f_0000)
            | ((x >> 8) & 0x0000_00ff_0000_0000)
            | ((x << 8) & 0x0000_ff00_0000_0000)
            | ((x << 12) & 0xf000_0000_0000_0000)
            | ((x >> 4) & 0x0fff_0000_0000_0000);
    }
}

/// Multiplication by `{02}` in GF(2^8) mod `x^8 + x^4 + x^3 + x + 1`, plane
/// by plane: shift up one bit and fold bit 7 back into bits 0, 1, 3, 4.
#[inline(always)]
fn xtime(a: &State) -> State {
    [
        a[7],
        a[0] ^ a[7],
        a[1],
        a[2] ^ a[7],
        a[3] ^ a[7],
        a[4],
        a[5],
        a[6],
    ]
}

/// `MixColumns`: `out_r = 2 a_r + 3 a_{r+1} + a_{r+2} + a_{r+3}`
/// `= 2 (a_r + a_{r+1}) + a_{r+1} + a_{r+2} + a_{r+3}`. "Row `r + i`" is the
/// plane rotated right by `16 * i` bits.
#[inline(always)]
fn mix_columns(state: &mut State) {
    let mut sum = [0u64; 8];
    for (out, plane) in sum.iter_mut().zip(state.iter()) {
        *out = plane ^ plane.rotate_right(16);
    }
    let doubled = xtime(&sum);
    for (plane, twice) in state.iter_mut().zip(doubled) {
        let x = *plane;
        *plane = twice ^ x.rotate_right(16) ^ x.rotate_right(32) ^ x.rotate_right(48);
    }
}

/// `InvMixColumns` as `MixColumns . circ(05, 00, 04, 00)`: first
/// `a_r += 4 (a_r + a_{r+2})`, then the forward mix.
#[inline(always)]
fn inv_mix_columns(state: &mut State) {
    let mut sum = [0u64; 8];
    for (out, plane) in sum.iter_mut().zip(state.iter()) {
        *out = plane ^ plane.rotate_right(32);
    }
    let quadrupled = xtime(&xtime(&sum));
    for (plane, quad) in state.iter_mut().zip(quadrupled) {
        *plane ^= quad;
    }
    mix_columns(state);
}

/// `A^-1(x) = L^-1 x + 0x05`: output bit `i` is input bits `i+2`, `i+5`,
/// `i+7` (mod 8), with bits 0 and 2 complemented.
#[inline(always)]
fn inv_affine(state: &mut State) {
    let x = *state;
    for (bit, plane) in state.iter_mut().enumerate() {
        *plane = x[(bit + 2) & 7] ^ x[(bit + 5) & 7] ^ x[(bit + 7) & 7];
    }
    state[0] = !state[0];
    state[2] = !state[2];
}

#[inline(always)]
fn inv_sub_bytes(state: &mut State) {
    inv_affine(state);
    sub_bytes(state);
    inv_affine(state);
}

/// `SubBytes` via the Boyar-Peralta circuit: 32 XOR/XNOR (top linear layer),
/// 32 AND + 30 XOR (shared nonlinear middle), 19+ XOR/XNOR (bottom linear).
///
/// The paper numbers bits most-significant first: `U0` is bit 7 of the input
/// byte and `S0` is bit 7 of the output.
#[inline(always)]
fn sub_bytes(state: &mut State) {
    let u0 = state[7];
    let u1 = state[6];
    let u2 = state[5];
    let u3 = state[4];
    let u4 = state[3];
    let u5 = state[2];
    let u6 = state[1];
    let u7 = state[0];

    // Top linear transform.
    let t1 = u0 ^ u3;
    let t2 = u0 ^ u5;
    let t3 = u0 ^ u6;
    let t4 = u3 ^ u5;
    let t5 = u4 ^ u6;
    let t6 = t1 ^ t5;
    let t7 = u1 ^ u2;
    let t8 = u7 ^ t6;
    let t9 = u7 ^ t7;
    let t10 = t6 ^ t7;
    let t11 = u1 ^ u5;
    let t12 = u2 ^ u5;
    let t13 = t3 ^ t4;
    let t14 = t6 ^ t11;
    let t15 = t5 ^ t11;
    let t16 = t5 ^ t12;
    let t17 = t9 ^ t16;
    let t18 = u3 ^ u7;
    let t19 = t7 ^ t18;
    let t20 = t1 ^ t19;
    let t21 = u6 ^ u7;
    let t22 = t7 ^ t21;
    let t23 = t2 ^ t22;
    let t24 = t2 ^ t10;
    let t25 = t20 ^ t17;
    let t26 = t3 ^ t16;
    let t27 = t1 ^ t12;

    // Shared nonlinear middle (GF(2^4) inversion tower).
    let m1 = t13 & t6;
    let m2 = t23 & t8;
    let m3 = t14 ^ m1;
    let m4 = t19 & u7;
    let m5 = m4 ^ m1;
    let m6 = t3 & t16;
    let m7 = t22 & t9;
    let m8 = t26 ^ m6;
    let m9 = t20 & t17;
    let m10 = m9 ^ m6;
    let m11 = t1 & t15;
    let m12 = t4 & t27;
    let m13 = m12 ^ m11;
    let m14 = t2 & t10;
    let m15 = m14 ^ m11;
    let m16 = m3 ^ m2;
    let m17 = m5 ^ t24;
    let m18 = m8 ^ m7;
    let m19 = m10 ^ m15;
    let m20 = m16 ^ m13;
    let m21 = m17 ^ m15;
    let m22 = m18 ^ m13;
    let m23 = m19 ^ t25;
    let m24 = m22 ^ m23;
    let m25 = m22 & m20;
    let m26 = m21 ^ m25;
    let m27 = m20 ^ m21;
    let m28 = m23 ^ m25;
    let m29 = m28 & m27;
    let m30 = m26 & m24;
    let m31 = m20 & m23;
    let m32 = m27 & m31;
    let m33 = m27 ^ m25;
    let m34 = m21 & m22;
    let m35 = m24 & m34;
    let m36 = m24 ^ m25;
    let m37 = m21 ^ m29;
    let m38 = m32 ^ m33;
    let m39 = m23 ^ m30;
    let m40 = m35 ^ m36;
    let m41 = m38 ^ m40;
    let m42 = m37 ^ m39;
    let m43 = m37 ^ m38;
    let m44 = m39 ^ m40;
    let m45 = m42 ^ m41;
    let m46 = m44 & t6;
    let m47 = m40 & t8;
    let m48 = m39 & u7;
    let m49 = m43 & t16;
    let m50 = m38 & t9;
    let m51 = m37 & t17;
    let m52 = m42 & t15;
    let m53 = m45 & t27;
    let m54 = m41 & t10;
    let m55 = m44 & t13;
    let m56 = m40 & t23;
    let m57 = m39 & t19;
    let m58 = m43 & t3;
    let m59 = m38 & t22;
    let m60 = m37 & t20;
    let m61 = m42 & t1;
    let m62 = m45 & t4;
    let m63 = m41 & t2;

    // Bottom linear transform, including the affine constant 0x63 as XNORs.
    let l0 = m61 ^ m62;
    let l1 = m50 ^ m56;
    let l2 = m46 ^ m48;
    let l3 = m47 ^ m55;
    let l4 = m54 ^ m58;
    let l5 = m49 ^ m61;
    let l6 = m62 ^ l5;
    let l7 = m46 ^ l3;
    let l8 = m51 ^ m59;
    let l9 = m52 ^ m53;
    let l10 = m53 ^ l4;
    let l11 = m60 ^ l2;
    let l12 = m48 ^ m51;
    let l13 = m50 ^ l0;
    let l14 = m52 ^ m61;
    let l15 = m55 ^ l1;
    let l16 = m56 ^ l0;
    let l17 = m57 ^ l1;
    let l18 = m58 ^ l8;
    let l19 = m63 ^ l4;
    let l20 = l0 ^ l1;
    let l21 = l1 ^ l7;
    let l22 = l3 ^ l12;
    let l23 = l18 ^ l2;
    let l24 = l15 ^ l9;
    let l25 = l6 ^ l10;
    let l26 = l7 ^ l9;
    let l27 = l8 ^ l10;
    let l28 = l11 ^ l14;
    let l29 = l11 ^ l17;

    state[7] = l6 ^ l24;
    state[6] = !(l16 ^ l26);
    state[5] = !(l19 ^ l28);
    state[4] = l6 ^ l21;
    state[3] = l20 ^ l22;
    state[2] = l25 ^ l29;
    state[1] = !(l13 ^ l27);
    state[0] = !(l6 ^ l23);
}

/// Test hooks into the internal layers.
#[cfg(test)]
pub(super) mod testing {
    /// Runs the bitsliced S-box on one byte.
    pub(crate) fn sbox(byte: u8) -> u8 {
        super::sub_word([byte, 0, 0, 0])[0]
    }

    /// Runs the bitsliced inverse S-box on one byte.
    pub(crate) fn inv_sbox(byte: u8) -> u8 {
        let mut planes = [0u64; 8];
        for (bit, plane) in planes.iter_mut().enumerate() {
            *plane = u64::from((byte >> bit) & 1);
        }
        super::inv_sub_bytes(&mut planes);
        let mut out = 0u8;
        for (bit, plane) in planes.iter().enumerate() {
            out |= ((plane & 1) as u8) << bit;
        }
        out
    }

    /// Packs and unpacks four blocks.
    pub(crate) fn pack_round_trip(blocks: &[[u8; 16]; 4]) -> [[u8; 16]; 4] {
        let mut out = [[0u8; 16]; 4];
        super::unpack(&super::pack(blocks), &mut out);
        out
    }
}
