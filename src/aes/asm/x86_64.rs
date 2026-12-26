//! AES on AES-NI (`AESENC`/`AESENCLAST`/`AESDEC`/`AESDECLAST`/`AESIMC`).
//!
//! The kernels are `#[target_feature(enable = "aes")]` Rust functions over
//! `core::arch::x86_64` intrinsics, mirroring the AArch64 backend. A [`Keys`]
//! value can only be built by [`Keys::empty`], which first confirms the CPU has
//! AES-NI (together with `PCLMULQDQ` and `SSSE3`, which AES-GCM needs; every
//! AES-NI CPU has them) through `crate::cpu::aes_clmul()`, so every `unsafe`
//! call below rests on one fact: a `Keys` exists.
//!
//! The encryption schedule comes from the portable, constant-time FIPS-197
//! expansion (one time per key); the decryption schedule is the equivalent
//! inverse cipher's (`AESIMC` on the inner keys). Parallel modes interleave
//! eight blocks: `AESENC` has 3-4 cycles latency and 1-2 per cycle throughput
//! on current Intel and AMD cores.
//!
//! Constant time: only AES instructions, XORs and public-count loops; no
//! tables, no secret-dependent branches or addresses. See `audit/aes.md`.

use core::arch::x86_64::{
    __m128i, _mm_aesdec_si128, _mm_aesdeclast_si128, _mm_aesenc_si128, _mm_aesenclast_si128,
    _mm_aesimc_si128, _mm_loadu_si128, _mm_storeu_si128, _mm_xor_si128,
};

use crate::aes::portable::{self, MAX_ROUNDS, RoundKeys};
use crate::sha2::shani::compress256_shani;
use crate::zeroize;

mod ctr;
pub(crate) mod rounds;

const LANES: usize = 8;

type Vectors = [__m128i; MAX_ROUNDS + 1];

/// Expanded encryption and equivalent-inverse-cipher round keys.
///
/// Holding a value of this type proves AES-NI is available. Both schedules
/// are wiped on drop.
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
    /// Room for the round keys of a key of 16 or 32 bytes, or `None` without AES-NI. To be
    /// followed by [`Self::fill`].
    pub(crate) fn empty(key_len: usize) -> Option<Self> {
        if !crate::cpu::aes_clmul() {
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

    /// Turns the kernel of CTR with `VAES` off and says whether it was on.
    #[cfg(test)]
    pub(crate) fn plain_ctr(&mut self) -> bool {
        self.plain_ctr = true;
        crate::cpu::vaes_ctr()
    }

    /// Expands `key` in place.
    #[inline(never)]
    pub(crate) fn fill(&mut self, key: &[u8]) {
        portable::expand_key(key, self.rounds, &mut self.enc);
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
        unsafe { invert(&self.enc, self.rounds, &mut self.dec) };
    }

    /// The encryption round keys and the number of rounds.
    pub(crate) fn encryption(&self) -> (&RoundKeys, usize) {
        (&self.enc, self.rounds)
    }

    pub(crate) fn encrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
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
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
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
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
        unsafe {
            match self.rounds {
                10 => ige::<10, true>(&self.enc, iv, blocks),
                _ => ige::<14, true>(&self.enc, iv, blocks),
            }
        }
    }

    pub(crate) fn ige_decrypt(&self, iv: &[u8; 32], blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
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
        if !crate::cpu::sha_ni() {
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
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
        unsafe {
            match self.rounds {
                10 => cbc_encrypt::<10>(&self.enc, iv, blocks),
                _ => cbc_encrypt::<14>(&self.enc, iv, blocks),
            }
        }
    }

    pub(crate) fn cbc_decrypt(&self, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
        // SAFETY: a `Keys` value proves AES-NI (see module docs).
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
        let vaes = blocks.len() >= 2 * LANES && crate::cpu::vaes_ctr();
        #[cfg(test)]
        let vaes = vaes && !self.plain_ctr;
        // SAFETY: a `Keys` value proves AES-NI with `SSSE3` (see module docs), and `vaes` the rest.
        unsafe {
            match self.rounds {
                10 => ctr::xor::<10>(&self.enc, vaes, counter, blocks, next),
                _ => ctr::xor::<14>(&self.enc, vaes, counter, blocks, next),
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
fn load(block: &[u8; 16]) -> __m128i {
    // SAFETY: `block` is a valid 16-byte reference; unaligned load.
    unsafe { _mm_loadu_si128(block.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "aes")]
fn store(block: &mut [u8; 16], value: __m128i) {
    // SAFETY: `block` is a valid, writable 16-byte reference; unaligned store.
    unsafe { _mm_storeu_si128(block.as_mut_ptr().cast(), value) }
}

#[inline]
#[target_feature(enable = "aes")]
fn load_keys(keys: &RoundKeys) -> Vectors {
    core::array::from_fn(|index| load(&keys[index]))
}

/// Equivalent inverse cipher keys (FIPS-197 §5.3.5) for `AESDEC`: reversed
/// order, `InvMixColumns` applied to the inner round keys.
#[target_feature(enable = "aes")]
fn invert(enc: &RoundKeys, rounds: usize, dec: &mut RoundKeys) {
    for (index, out) in dec.iter_mut().take(rounds + 1).enumerate() {
        let key = load(&enc[rounds - index]);
        let key = if index == 0 || index == rounds {
            key
        } else {
            _mm_aesimc_si128(key)
        };
        store(out, key);
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn encrypt1<const R: usize>(keys: &Vectors, x: __m128i) -> __m128i {
    let mut x = _mm_xor_si128(x, keys[0]);
    for key in &keys[1..R] {
        x = _mm_aesenc_si128(x, *key);
    }
    _mm_aesenclast_si128(x, keys[R])
}

#[inline]
#[target_feature(enable = "aes")]
fn decrypt1<const R: usize>(keys: &Vectors, x: __m128i) -> __m128i {
    let mut x = _mm_xor_si128(x, keys[0]);
    for key in &keys[1..R] {
        x = _mm_aesdec_si128(x, *key);
    }
    _mm_aesdeclast_si128(x, keys[R])
}

/// One block. Loads each round key when its round needs it: [`load_keys`] fills more registers than
/// there are, and the keys that then go to the stack would stay there.
#[inline(never)]
#[target_feature(enable = "aes")]
fn encrypt_one<const R: usize>(round_keys: &RoundKeys, block: &mut [u8; 16]) {
    let mut x = _mm_xor_si128(load(block), load(&round_keys[0]));
    for key in &round_keys[1..R] {
        x = _mm_aesenc_si128(x, load(key));
    }
    store(block, _mm_aesenclast_si128(x, load(&round_keys[R])));
}

/// The inverse of [`encrypt_one`], also without keys on the stack.
#[inline(never)]
#[target_feature(enable = "aes")]
fn decrypt_one<const R: usize>(round_keys: &RoundKeys, block: &mut [u8; 16]) {
    let mut x = _mm_xor_si128(load(block), load(&round_keys[0]));
    for key in &round_keys[1..R] {
        x = _mm_aesdec_si128(x, load(key));
    }
    store(block, _mm_aesdeclast_si128(x, load(&round_keys[R])));
}

/// Round-major over eight independent blocks.
#[inline]
#[target_feature(enable = "aes")]
fn encrypt8<const R: usize>(keys: &Vectors, x: &mut [__m128i; LANES]) {
    for block in x.iter_mut() {
        *block = _mm_xor_si128(*block, keys[0]);
    }
    for key in &keys[1..R] {
        for block in x.iter_mut() {
            *block = _mm_aesenc_si128(*block, *key);
        }
    }
    for block in x.iter_mut() {
        *block = _mm_aesenclast_si128(*block, keys[R]);
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn decrypt8<const R: usize>(keys: &Vectors, x: &mut [__m128i; LANES]) {
    for block in x.iter_mut() {
        *block = _mm_xor_si128(*block, keys[0]);
    }
    for key in &keys[1..R] {
        for block in x.iter_mut() {
            *block = _mm_aesdec_si128(*block, *key);
        }
    }
    for block in x.iter_mut() {
        *block = _mm_aesdeclast_si128(*block, keys[R]);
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

/// IGE in either direction (see the AArch64 backend for the equations);
/// sequential and latency-bound.
#[target_feature(enable = "aes")]
fn ige<const R: usize, const ENCRYPT: bool>(
    round_keys: &RoundKeys,
    iv: &[u8; 32],
    blocks: &mut [[u8; 16]],
) {
    let keys = load_keys(round_keys);
    let (c_iv, p_iv) = iv.split_at(16);
    let (out_iv, in_iv) = if ENCRYPT { (c_iv, p_iv) } else { (p_iv, c_iv) };
    let mut previous_out = load(out_iv.try_into().expect("16 bytes"));
    let mut previous_in = load(in_iv.try_into().expect("16 bytes"));
    for block in blocks {
        let input = load(block);
        let x = _mm_xor_si128(input, previous_out);
        let y = if ENCRYPT {
            encrypt1::<R>(&keys, x)
        } else {
            decrypt1::<R>(&keys, x)
        };
        let output = _mm_xor_si128(y, previous_in);
        store(block, output);
        previous_out = output;
        previous_in = input;
    }
}

/// IGE decryption with SHA-256 of the plaintext, one 64-byte group behind.
///
/// Both chains are sequential and limited by instruction latency, not by the
/// number of execution units, so an out-of-order core overlaps the decryption
/// of group `i` with the hashing of group `i - 1`: the pair costs little more
/// than the slower of the two.
#[target_feature(enable = "aes,sha,ssse3")]
fn ige_decrypt_sha256<const R: usize>(
    round_keys: &RoundKeys,
    iv: &[u8; 32],
    groups: &mut [[u8; 64]],
    hash: &mut [u32; 8],
) {
    let keys = load_keys(round_keys);
    let (c_iv, p_iv) = iv.split_at(16);
    let mut previous_out = load(p_iv.try_into().expect("16 bytes"));
    let mut previous_in = load(c_iv.try_into().expect("16 bytes"));
    for index in 0..groups.len() {
        for block in groups[index].as_chunks_mut::<16>().0 {
            let input = load(block);
            let y = decrypt1::<R>(&keys, _mm_xor_si128(input, previous_out));
            previous_out = _mm_xor_si128(y, previous_in);
            previous_in = input;
            store(block, previous_out);
        }
        if index > 0 {
            compress256_shani(hash, core::slice::from_ref(&groups[index - 1]));
        }
    }
    if let Some(last) = groups.last() {
        compress256_shani(hash, core::slice::from_ref(last));
    }
}

#[target_feature(enable = "aes")]
fn cbc_encrypt<const R: usize>(round_keys: &RoundKeys, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
    let keys = load_keys(round_keys);
    let mut chain = load(iv);
    for block in blocks {
        chain = encrypt1::<R>(&keys, _mm_xor_si128(load(block), chain));
        store(block, chain);
    }
    store(iv, chain);
}

#[target_feature(enable = "aes")]
fn cbc_decrypt<const R: usize>(round_keys: &RoundKeys, iv: &mut [u8; 16], blocks: &mut [[u8; 16]]) {
    let keys = load_keys(round_keys);
    let mut previous = load(iv);
    let (wide, rest) = blocks.as_chunks_mut::<LANES>();
    for group in wide {
        let cipher: [__m128i; LANES] = core::array::from_fn(|lane| load(&group[lane]));
        let mut x = cipher;
        decrypt8::<R>(&keys, &mut x);
        for (block, (plain, chain)) in group
            .iter_mut()
            .zip(x.iter().zip(core::iter::once(&previous).chain(&cipher)))
        {
            store(block, _mm_xor_si128(*plain, *chain));
        }
        previous = cipher[LANES - 1];
    }
    for block in rest {
        let cipher = load(block);
        store(block, _mm_xor_si128(decrypt1::<R>(&keys, cipher), previous));
        previous = cipher;
    }
    store(iv, previous);
}
