//! AES on the ARMv8 Cryptographic Extension (`AESE`/`AESMC`/`AESD`/`AESIMC`).
//!
//! The kernels are `#[target_feature(enable = "aes")]` Rust functions over
//! `core::arch::aarch64` intrinsics. A [`Keys`] value can only be built by
//! [`Keys::empty`], which first confirms the CPU has the `aes` feature (at
//! compile time via `cfg(target_feature = "aes")`, which every Apple arm64
//! target has, or at run time when `std` is enabled). Every
//! `unsafe` call below therefore rests on one fact: a `Keys` exists, so the
//! instructions are available. Keys are stored as bytes so they can be wiped,
//! and loaded into vector registers once per call; each kernel is
//! monomorphised over the round count so loops fully unroll and the round
//! keys stay in registers for the whole buffer.
//!
//! Constant time: only AES instructions, vector XORs, fixed lane shuffles and
//! public-count loops. No tables, no secret-dependent branches or addresses.
//! See `audit/aes.md` for scheduling notes and benchmark results.

use core::arch::aarch64::{
    uint8x16_t, uint32x4_t, vaesdq_u8, vaeseq_u8, vaesimcq_u8, vaesmcq_u8, vdupq_laneq_u32,
    vdupq_n_u8, vdupq_n_u32, veorq_u8, veorq_u32, vextq_u32, vld1q_u8, vorrq_u32,
    vreinterpretq_u8_u32, vreinterpretq_u32_u8, vshlq_n_u32, vshrq_n_u32, vst1q_u8,
};

use crate::aes::portable::{MAX_ROUNDS, RoundKeys};
use crate::sha2::asm::compress256_sha2;
use crate::zeroize;

mod ctr;

/// Number of blocks interleaved by the parallel kernels. AESE+AESMC fuse into
/// one macro-op with roughly 3-cycle latency and up to 4 per cycle throughput
/// on Apple cores, so 8 independent blocks keep the pipes busy.
const LANES: usize = 8;

type Vectors = [uint8x16_t; MAX_ROUNDS + 1];

/// Expanded encryption and equivalent-inverse-cipher round keys.
///
/// Holding a value of this type proves the AES instructions are available.
/// Both schedules are wiped on drop.
#[derive(Clone)]
pub(crate) struct Keys {
    enc: RoundKeys,
    dec: RoundKeys,
    rounds: usize,
    /// Set by tests to take the kernel of CTR for the AES instructions alone.
    #[cfg(test)]
    plain_ctr: bool,
}

impl Keys {
    /// Room for the round keys of a key of 16 or 32 bytes, or `None` when the CPU lacks the `aes`
    /// feature. To be followed by [`Self::fill`].
    pub(crate) fn empty(key_len: usize) -> Option<Self> {
        if !crate::cpu::aes() {
            return None;
        }
        Some(Self {
            enc: [[0u8; 16]; MAX_ROUNDS + 1],
            dec: [[0u8; 16]; MAX_ROUNDS + 1],
            rounds: crate::aes::rounds(key_len),
            #[cfg(test)]
            plain_ctr: false,
        })
    }

    /// Turns the kernel of CTR with `EOR3` off and says whether it was on.
    #[cfg(test)]
    pub(crate) fn plain_ctr(&mut self) -> bool {
        self.plain_ctr = true;
        crate::cpu::eor3()
    }

    /// Expands `key` in place with the hardware path.
    #[inline(never)]
    pub(crate) fn fill(&mut self, key: &[u8]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            if self.rounds == 10 {
                expand128(key.try_into().expect("16 bytes"), &mut self.enc);
            } else {
                expand256(key.try_into().expect("32 bytes"), &mut self.enc);
            }
            invert(&self.enc, self.rounds, &mut self.dec);
        }
    }

    /// Byte round keys, for cross-checking against the portable expansion.
    #[cfg(test)]
    pub(crate) fn enc_round_keys(&self) -> &RoundKeys {
        &self.enc
    }

    /// The encryption round keys and the number of rounds.
    pub(crate) fn encryption(&self) -> (&RoundKeys, usize) {
        (&self.enc, self.rounds)
    }

    pub(crate) fn encrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            if let [block] = blocks {
                return match self.rounds {
                    10 => encrypt_one::<10>(&self.enc, block),
                    _ => encrypt_one::<14>(&self.enc, block),
                };
            }
            match self.rounds {
                10 => encrypt_blocks::<10>(&self.enc, blocks),
                _ => encrypt_blocks::<14>(&self.enc, blocks),
            }
        }
    }

    pub(crate) fn decrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            if let [block] = blocks {
                return match self.rounds {
                    10 => decrypt_one::<10>(&self.dec, block),
                    _ => decrypt_one::<14>(&self.dec, block),
                };
            }
            match self.rounds {
                10 => decrypt_blocks::<10>(&self.dec, blocks),
                _ => decrypt_blocks::<14>(&self.dec, blocks),
            }
        }
    }

    pub(crate) fn ige_encrypt(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            match self.rounds {
                10 => ige::<10, true>(&self.enc, iv, blocks),
                _ => ige::<14, true>(&self.enc, iv, blocks),
            }
        }
    }

    pub(crate) fn ige_decrypt(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            match self.rounds {
                10 => ige::<10, false>(&self.dec, iv, blocks),
                _ => ige::<14, false>(&self.dec, iv, blocks),
            }
        }
    }

    /// IGE decryption of whole 64-byte groups together with SHA-256 of the
    /// plaintext. Returns `false`, with nothing done, when the CPU lacks the
    /// SHA-256 instructions.
    pub(crate) fn ige_decrypt_sha256(
        &self,
        iv: &[u8; 32],
        groups: &mut [[u8; 64]],
        state: &mut [u32; 8],
    ) -> bool {
        if !crate::cpu::sha2() {
            return false;
        }
        // SAFETY: a `Keys` value proves the AES instructions and the check
        // above the SHA-256 ones.
        unsafe {
            match self.rounds {
                10 => ige_decrypt_sha256::<10>(&self.dec, iv, groups, state),
                _ => ige_decrypt_sha256::<14>(&self.dec, iv, groups, state),
            }
        }
        true
    }

    pub(crate) fn cbc_encrypt(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            match self.rounds {
                10 => cbc_encrypt::<10>(&self.enc, iv, blocks),
                _ => cbc_encrypt::<14>(&self.enc, iv, blocks),
            }
        }
    }

    pub(crate) fn cbc_decrypt(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves the `aes` feature (see module docs).
        unsafe {
            match self.rounds {
                10 => cbc_decrypt::<10>(&self.dec, iv, blocks),
                _ => cbc_decrypt::<14>(&self.dec, iv, blocks),
            }
        }
    }

    /// XORs CTR keystream into `blocks`, writes the block of keystream after that into `next` and
    /// moves `counter` past them.
    pub(crate) fn ctr_xor(
        &self,
        counter: &mut u128,
        mut blocks: &mut [[u8; 16]],
        next: Option<&mut [u8; 16]>,
    ) {
        // The kernels add to the lower half of the counter alone, so the carry into the upper one
        // is between two calls. Both halves are public.
        let before_carry = (*counter as u64).wrapping_neg();
        let count = blocks.len() as u64 + u64::from(next.is_some());
        if before_carry != 0 && before_carry < count {
            let (first, rest) = blocks.split_at_mut(before_carry as usize);
            self.ctr_xor_without_carry(*counter, first, None);
            *counter = counter.wrapping_add(u128::from(before_carry));
            blocks = rest;
        }
        let count = blocks.len() + usize::from(next.is_some());
        self.ctr_xor_without_carry(*counter, blocks, next);
        *counter = counter.wrapping_add(count as u128);
    }

    fn ctr_xor_without_carry(
        &self,
        counter: u128,
        blocks: &mut [[u8; 16]],
        next: Option<&mut [u8; 16]>,
    ) {
        // Not a field of the key: that made the setup of every key slower, also for other modes.
        let eor3 = blocks.len() >= LANES && crate::cpu::eor3();
        #[cfg(test)]
        let eor3 = eor3 && !self.plain_ctr;
        // SAFETY: a `Keys` value proves the AES instructions (see module docs), `eor3` the rest.
        unsafe {
            match self.rounds {
                10 => ctr::xor::<10>(&self.enc, eor3, counter, blocks, next),
                _ => ctr::xor::<14>(&self.enc, eor3, counter, blocks, next),
            }
        }
    }
}

impl Drop for Keys {
    fn drop(&mut self) {
        zeroize::bytes(self.enc.as_flattened_mut());
        zeroize::bytes(self.dec.as_flattened_mut());
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn load(block: &[u8; 16]) -> uint8x16_t {
    // Not through `u128`: that takes a pair of general registers, of which there are too few for
    // all round keys.
    // SAFETY: `block` is a valid 16-byte reference; `vld1q_u8` has no alignment requirement.
    unsafe { vld1q_u8(block.as_ptr()) }
}

#[inline]
#[target_feature(enable = "aes")]
fn store(block: &mut [u8; 16], value: uint8x16_t) {
    // SAFETY: `block` is a valid 16-byte exclusive reference; `vst1q_u8` has no alignment
    // requirement.
    unsafe { vst1q_u8(block.as_mut_ptr(), value) }
}

#[inline]
#[target_feature(enable = "aes")]
fn load_keys(keys: &RoundKeys) -> Vectors {
    core::array::from_fn(|index| load(&keys[index]))
}

/// `[a, b, c, d] -> [a, a^b, a^b^c, a^b^c^d]`: the running XOR that FIPS-197
/// key expansion applies within each group of four words.
#[inline]
#[target_feature(enable = "aes")]
fn prefix_xor(x: uint32x4_t) -> uint32x4_t {
    let zero = vdupq_n_u32(0);
    let x = veorq_u32(x, vextq_u32::<3>(zero, x));
    veorq_u32(x, vextq_u32::<2>(zero, x))
}

/// `SubWord` of lane 3 broadcast to all lanes. With four equal columns
/// `ShiftRows` is the identity, so `AESE` with a zero key is `SubBytes` alone.
#[inline]
#[target_feature(enable = "aes")]
fn sub_last_word(x: uint32x4_t) -> uint32x4_t {
    vreinterpretq_u32_u8(vaeseq_u8(
        vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(x)),
        vdupq_n_u8(0),
    ))
}

/// `RotWord` on little-endian lanes: bytes `[b0,b1,b2,b3] -> [b1,b2,b3,b0]`.
#[inline]
#[target_feature(enable = "aes")]
fn rot_word(x: uint32x4_t) -> uint32x4_t {
    vorrq_u32(vshrq_n_u32::<8>(x), vshlq_n_u32::<24>(x))
}

const RCON: [u32; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[target_feature(enable = "aes")]
fn expand128(key: &[u8; 16], out: &mut RoundKeys) {
    let mut words = vreinterpretq_u32_u8(load(key));
    store(&mut out[0], vreinterpretq_u8_u32(words));
    for (round_key, &rcon) in out[1..=10].iter_mut().zip(&RCON) {
        let temp = veorq_u32(rot_word(sub_last_word(words)), vdupq_n_u32(rcon));
        words = veorq_u32(prefix_xor(words), temp);
        store(round_key, vreinterpretq_u8_u32(words));
    }
}

#[target_feature(enable = "aes")]
fn expand256(key: &[u8; 32], out: &mut RoundKeys) {
    let (low, high) = key.split_at(16);
    let mut even = vreinterpretq_u32_u8(load(low.try_into().expect("16 bytes")));
    let mut odd = vreinterpretq_u32_u8(load(high.try_into().expect("16 bytes")));
    store(&mut out[0], vreinterpretq_u8_u32(even));
    store(&mut out[1], vreinterpretq_u8_u32(odd));
    for (step, &rcon) in RCON[..7].iter().enumerate() {
        let temp = veorq_u32(rot_word(sub_last_word(odd)), vdupq_n_u32(rcon));
        even = veorq_u32(prefix_xor(even), temp);
        store(&mut out[2 * step + 2], vreinterpretq_u8_u32(even));
        if step < 6 {
            // AES-256 applies SubWord without RotWord/Rcon at word index 4.
            odd = veorq_u32(prefix_xor(odd), sub_last_word(even));
            store(&mut out[2 * step + 3], vreinterpretq_u8_u32(odd));
        }
    }
}

/// Equivalent inverse cipher keys (FIPS-197 section 5.3.5) for `AESD`:
/// reversed order, with `InvMixColumns` applied to the inner round keys.
#[target_feature(enable = "aes")]
fn invert(enc: &RoundKeys, rounds: usize, dec: &mut RoundKeys) {
    for (index, out) in dec.iter_mut().take(rounds + 1).enumerate() {
        let key = load(&enc[rounds - index]);
        let key = if index == 0 || index == rounds {
            key
        } else {
            vaesimcq_u8(key)
        };
        store(out, key);
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn encrypt1<const R: usize>(keys: &Vectors, mut x: uint8x16_t) -> uint8x16_t {
    for key in &keys[..R - 1] {
        x = vaesmcq_u8(vaeseq_u8(x, *key));
    }
    veorq_u8(vaeseq_u8(x, keys[R - 1]), keys[R])
}

#[inline]
#[target_feature(enable = "aes")]
fn decrypt1<const R: usize>(keys: &Vectors, mut x: uint8x16_t) -> uint8x16_t {
    for key in &keys[..R - 1] {
        x = vaesimcq_u8(vaesdq_u8(x, *key));
    }
    veorq_u8(vaesdq_u8(x, keys[R - 1]), keys[R])
}

/// One block. Loads each round key when its round needs it: [`load_keys`] makes an array of them,
/// which stays on the stack in builds that do not unroll its loop.
#[inline(never)]
#[target_feature(enable = "aes")]
fn encrypt_one<const R: usize>(round_keys: &RoundKeys, block: &mut [u8; 16]) {
    let mut x = load(block);
    for key in &round_keys[..R - 1] {
        x = vaesmcq_u8(vaeseq_u8(x, load(key)));
    }
    let x = vaeseq_u8(x, load(&round_keys[R - 1]));
    store(block, veorq_u8(x, load(&round_keys[R])));
}

/// The inverse of [`encrypt_one`], also without keys on the stack.
#[inline(never)]
#[target_feature(enable = "aes")]
fn decrypt_one<const R: usize>(round_keys: &RoundKeys, block: &mut [u8; 16]) {
    let mut x = load(block);
    for key in &round_keys[..R - 1] {
        x = vaesimcq_u8(vaesdq_u8(x, load(key)));
    }
    let x = vaesdq_u8(x, load(&round_keys[R - 1]));
    store(block, veorq_u8(x, load(&round_keys[R])));
}

/// Runs `R` rounds over [`LANES`] independent blocks, round-major so each
/// round's eight instructions are independent of each other.
#[inline]
#[target_feature(enable = "aes")]
fn encrypt8<const R: usize>(keys: &Vectors, x: &mut [uint8x16_t; LANES]) {
    for key in &keys[..R - 1] {
        for block in x.iter_mut() {
            *block = vaesmcq_u8(vaeseq_u8(*block, *key));
        }
    }
    for block in x.iter_mut() {
        *block = veorq_u8(vaeseq_u8(*block, keys[R - 1]), keys[R]);
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn decrypt8<const R: usize>(keys: &Vectors, x: &mut [uint8x16_t; LANES]) {
    for key in &keys[..R - 1] {
        for block in x.iter_mut() {
            *block = vaesimcq_u8(vaesdq_u8(*block, *key));
        }
    }
    for block in x.iter_mut() {
        *block = veorq_u8(vaesdq_u8(*block, keys[R - 1]), keys[R]);
    }
}

#[target_feature(enable = "aes")]
fn encrypt_blocks<const R: usize>(round_keys: &RoundKeys, blocks: &mut [[u8; 16]]) {
    let keys = load_keys(round_keys);
    let (wide, rest) = blocks.as_chunks_mut::<LANES>();
    for group in wide {
        let mut x = core::array::from_fn(|lane| load(&group[lane]));
        encrypt8::<R>(&keys, &mut x);
        for (block, value) in group.iter_mut().zip(x) {
            store(block, value);
        }
    }
    for block in rest {
        store(block, encrypt1::<R>(&keys, load(block)));
    }
}

#[target_feature(enable = "aes")]
fn decrypt_blocks<const R: usize>(round_keys: &RoundKeys, blocks: &mut [[u8; 16]]) {
    let keys = load_keys(round_keys);
    let (wide, rest) = blocks.as_chunks_mut::<LANES>();
    for group in wide {
        let mut x = core::array::from_fn(|lane| load(&group[lane]));
        decrypt8::<R>(&keys, &mut x);
        for (block, value) in group.iter_mut().zip(x) {
            store(block, value);
        }
    }
    for block in rest {
        store(block, decrypt1::<R>(&keys, load(block)));
    }
}

/// IGE in either direction. Encryption: `C_i = E(P_i ^ C_{i-1}) ^ P_{i-1}`;
/// decryption: `P_i = D(C_i ^ P_{i-1}) ^ C_{i-1}`. In both, `iv[..16]` is
/// `C_{-1}` and `iv[16..]` is `P_{-1}` (MTProto/OpenSSL order).
///
/// IGE is inherently sequential, so this is latency-bound. Two XORs are moved
/// off the dependency chain: the first instruction XORs its round key into
/// the state, so `X(in ^ prev_out)` starts as `AESx(t, k0 ^ in ^ pending)`,
/// where `prev_out = t ^ pending`, `t` is the previous block's last
/// `AESE`/`AESD` output and `pending = k_R ^ prev_in` is known early. The
/// chain is then just the `R` AES instructions and `R - 1` mix steps.
#[target_feature(enable = "aes")]
fn ige<const R: usize, const ENCRYPT: bool>(
    round_keys: &RoundKeys,
    iv: &[u8; 32],
    blocks: &mut [[u8; 16]],
) {
    let keys = load_keys(round_keys);
    let (c_iv, p_iv) = iv.split_at(16);
    let (out_iv, in_iv) = if ENCRYPT { (c_iv, p_iv) } else { (p_iv, c_iv) };
    // Previous output == state ^ pending.
    let mut state = load(out_iv.try_into().expect("16 bytes"));
    let mut pending = vdupq_n_u8(0);
    let mut previous_in = load(in_iv.try_into().expect("16 bytes"));
    for block in blocks {
        let input = load(block);
        let first_key = veorq_u8(veorq_u8(keys[0], input), pending);
        let mut t = if ENCRYPT {
            vaesmcq_u8(vaeseq_u8(state, first_key))
        } else {
            vaesimcq_u8(vaesdq_u8(state, first_key))
        };
        for key in &keys[1..R - 1] {
            t = if ENCRYPT {
                vaesmcq_u8(vaeseq_u8(t, *key))
            } else {
                vaesimcq_u8(vaesdq_u8(t, *key))
            };
        }
        t = if ENCRYPT {
            vaeseq_u8(t, keys[R - 1])
        } else {
            vaesdq_u8(t, keys[R - 1])
        };
        pending = veorq_u8(keys[R], previous_in);
        store(block, veorq_u8(t, pending));
        state = t;
        previous_in = input;
    }
}

/// IGE decryption with SHA-256 of the plaintext, one 64-byte group behind.
///
/// Both chains are sequential and limited by instruction latency, not by the
/// number of execution units, so an out-of-order core overlaps the decryption
/// of group `i` with the hashing of group `i - 1`: the pair costs little more
/// than the slower of the two.
#[target_feature(enable = "aes,sha2")]
fn ige_decrypt_sha256<const R: usize>(
    round_keys: &RoundKeys,
    iv: &[u8; 32],
    groups: &mut [[u8; 64]],
    hash: &mut [u32; 8],
) {
    let keys = load_keys(round_keys);
    let (c_iv, p_iv) = iv.split_at(16);
    // The chain of `ige` above: previous output == state ^ pending.
    let mut state = load(p_iv.try_into().expect("16 bytes"));
    let mut pending = vdupq_n_u8(0);
    let mut previous_in = load(c_iv.try_into().expect("16 bytes"));
    for index in 0..groups.len() {
        for block in groups[index].as_chunks_mut::<16>().0 {
            let input = load(block);
            let first_key = veorq_u8(veorq_u8(keys[0], input), pending);
            let mut t = vaesimcq_u8(vaesdq_u8(state, first_key));
            for key in &keys[1..R - 1] {
                t = vaesimcq_u8(vaesdq_u8(t, *key));
            }
            t = vaesdq_u8(t, keys[R - 1]);
            pending = veorq_u8(keys[R], previous_in);
            store(block, veorq_u8(t, pending));
            state = t;
            previous_in = input;
        }
        if index > 0 {
            compress256_sha2(hash, core::slice::from_ref(&groups[index - 1]));
        }
    }
    if let Some(last) = groups.last() {
        compress256_sha2(hash, core::slice::from_ref(last));
    }
}

/// CBC encryption `C_i = E(P_i ^ C_{i-1})`, sequential and latency-bound.
/// The final `k_R` XOR of one block is folded into the next block's first
/// round key (`k0 ^ k_R ^ P_i`), off the dependency chain.
#[target_feature(enable = "aes")]
fn cbc_encrypt<const R: usize>(round_keys: &RoundKeys, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
    let keys = load_keys(round_keys);
    let folded = veorq_u8(keys[0], keys[R]);
    // C_{i-1} == t ^ k_R; start from t = IV ^ k_R.
    let mut t = veorq_u8(load(iv), keys[R]);
    for block in blocks {
        let mut x = vaesmcq_u8(vaeseq_u8(t, veorq_u8(folded, load(block))));
        for key in &keys[1..R - 1] {
            x = vaesmcq_u8(vaeseq_u8(x, *key));
        }
        t = vaeseq_u8(x, keys[R - 1]);
        store(block, veorq_u8(t, keys[R]));
    }
    store(iv, veorq_u8(t, keys[R]));
}

/// CBC decryption `P_i = D(C_i) ^ C_{i-1}`; blocks are independent, so eight
/// run interleaved.
#[target_feature(enable = "aes")]
fn cbc_decrypt<const R: usize>(round_keys: &RoundKeys, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
    let keys = load_keys(round_keys);
    let mut previous = load(iv);
    let (wide, rest) = blocks.as_chunks_mut::<LANES>();
    for group in wide {
        let cipher: [uint8x16_t; LANES] = core::array::from_fn(|lane| load(&group[lane]));
        let mut x = cipher;
        decrypt8::<R>(&keys, &mut x);
        // Chain values: IV/previous group's last block, then cipher[0..7].
        for (block, (plain, chain)) in group
            .iter_mut()
            .zip(x.iter().zip(core::iter::once(&previous).chain(&cipher)))
        {
            store(block, veorq_u8(*plain, *chain));
        }
        previous = cipher[LANES - 1];
    }
    for block in rest {
        let cipher = load(block);
        store(block, veorq_u8(decrypt1::<R>(&keys, cipher), previous));
        previous = cipher;
    }
    store(iv, previous);
}
