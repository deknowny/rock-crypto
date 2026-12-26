//! Legacy AES modes: IGE (MTProto), CTR with a 128-bit big-endian counter,
//! and CBC without padding.
//!
//! None of these modes authenticate. MTProto authenticates IGE through
//! `msg_key`; obfuscated2 and CDN CTR streams rely on outer checks. Callers
//! must verify integrity separately, and never reuse a CTR `(key, iv)` range.
//!
//! All functions work in place. Block modes reject inputs that are not a
//! whole number of 16-byte blocks with [`InvalidLength`] and leave the buffer
//! untouched; they never panic on caller-controlled lengths.

use super::sealed::Schedule;
use super::{BLOCK_LEN, BlockCipher, HARDWARE_CTR_STACK, InvalidLength, WORK_STACK, whole_blocks};
use crate::sha2::Sha256;
use crate::zeroize;

/// Length in bytes of an IGE IV (`C_{-1} || P_{-1}`).
pub const IGE_IV_LEN: usize = 32;

/// AES-IGE encryption in place.
///
/// `C_i = E(P_i ^ C_{i-1}) ^ P_{i-1}` with `iv = C_{-1} || P_{-1}`, the
/// MTProto and OpenSSL `AES_ige_encrypt` convention. An empty buffer is
/// accepted and left empty. Returns [`InvalidLength`] if `data.len()` is not a
/// multiple of 16.
pub fn ige_encrypt<C: BlockCipher>(
    cipher: &C,
    iv: &[u8; IGE_IV_LEN],
    data: &mut [u8],
) -> Result<(), InvalidLength> {
    let blocks = whole_blocks(data)?;
    cipher.schedule().ige_encrypt(iv, blocks);
    Ok(())
}

/// AES-IGE decryption in place; the inverse of [`ige_encrypt`] with the same
/// IV and length rules. `P_i = D(C_i ^ P_{i-1}) ^ C_{i-1}`.
///
/// IGE has no integrity: a wrong key or tampered ciphertext decrypts to
/// garbage without error.
pub fn ige_decrypt<C: BlockCipher>(
    cipher: &C,
    iv: &[u8; IGE_IV_LEN],
    data: &mut [u8],
) -> Result<(), InvalidLength> {
    let blocks = whole_blocks(data)?;
    cipher.schedule().ige_decrypt(iv, blocks);
    Ok(())
}

/// AES-IGE decryption in place that also absorbs the plaintext into `hash`.
///
/// The result is that of [`ige_decrypt`] followed by `hash.update(data)`.
/// MTProto 2.0 needs both for every received message: `msg_key` is a SHA-256
/// over 32 bytes of the authorization key and the plaintext. Where the CPU has
/// AES and SHA-256 instructions the two run at the same time.
///
/// The plaintext is not authenticated until the caller has compared the
/// digest. Returns [`InvalidLength`] like [`ige_decrypt`]; neither `data` nor
/// `hash` change then.
pub fn ige_decrypt_sha256<C: BlockCipher>(
    cipher: &C,
    iv: &[u8; IGE_IV_LEN],
    data: &mut [u8],
    hash: &mut Sha256,
) -> Result<(), InvalidLength> {
    whole_blocks(data)?;
    let _clear = zeroize::ClearStack::<WORK_STACK_WITH_HASH>;
    ige_decrypt_sha256_core(cipher.schedule(), iv, data, hash);
    Ok(())
}

/// The kernel, or in turn the cipher and the hash, below the frame of the function that calls them.
const WORK_STACK_WITH_HASH: usize = 2 * WORK_STACK;

/// [`ige_decrypt_sha256`] for whole blocks.
#[inline(never)]
fn ige_decrypt_sha256_core(
    schedule: &Schedule,
    iv: &[u8; IGE_IV_LEN],
    data: &mut [u8],
    hash: &mut Sha256,
) {
    // The kernel takes whole hash blocks: first complete the buffered one,
    // if that is a whole number of AES blocks.
    let head = hash.bytes_to_block_boundary();
    if head.is_multiple_of(BLOCK_LEN) && data.len() >= head + 64 {
        let mut iv = *iv;
        let (first, rest) = data.split_at_mut(head);
        decrypt_and_hash(schedule, &mut iv, first, hash);
        let (groups, tail) = rest.as_chunks_mut::<64>();
        // The next IV, saved before the ciphertext is overwritten.
        let mut next_iv = [0u8; IGE_IV_LEN];
        let last = groups.len() - 1;
        next_iv[..16].copy_from_slice(&groups[last][48..]);
        let fused = hash.absorb_blocks_with(groups.len(), |state| {
            schedule.ige_decrypt_sha256_core(&iv, groups, state)
        });
        if fused {
            next_iv[16..].copy_from_slice(&groups[last][48..]);
            decrypt_and_hash(schedule, &mut next_iv, tail, hash);
        } else {
            decrypt_and_hash(schedule, &mut iv, rest, hash);
        }
        zeroize::bytes(&mut iv);
        zeroize::bytes(&mut next_iv);
    } else {
        let mut iv = *iv;
        decrypt_and_hash(schedule, &mut iv, data, hash);
        zeroize::bytes(&mut iv);
    }
}

/// Decrypts whole blocks, hashes the plaintext and moves `iv` past them.
fn decrypt_and_hash(
    schedule: &Schedule,
    iv: &mut [u8; IGE_IV_LEN],
    data: &mut [u8],
    hash: &mut Sha256,
) {
    let blocks = data.as_chunks_mut::<BLOCK_LEN>().0;
    let Some(&last_cipher) = blocks.last() else {
        return;
    };
    schedule.ige_decrypt_core(iv, blocks);
    iv[..16].copy_from_slice(&last_cipher);
    iv[16..].copy_from_slice(&blocks[blocks.len() - 1]);
    hash.update(data);
}

/// AES-CBC encryption in place, without padding.
///
/// `C_i = E(P_i ^ C_{i-1})` with `C_{-1} = *iv`. On success `*iv` is set to
/// the last ciphertext block (unchanged for an empty buffer), so consecutive
/// calls continue one CBC stream. Returns [`InvalidLength`] if `data.len()` is
/// not a multiple of 16; neither `data` nor `iv` change then.
pub fn cbc_encrypt<C: BlockCipher>(
    cipher: &C,
    iv: &mut [u8; BLOCK_LEN],
    data: &mut [u8],
) -> Result<(), InvalidLength> {
    let blocks = whole_blocks(data)?;
    cipher.schedule().cbc_encrypt(iv, blocks);
    Ok(())
}

/// AES-CBC decryption in place, without padding; inverse of [`cbc_encrypt`].
///
/// On success `*iv` is set to the last ciphertext block of the input, so
/// consecutive calls continue one stream. Same length rules as
/// [`cbc_encrypt`]. No padding is checked or removed.
pub fn cbc_decrypt<C: BlockCipher>(
    cipher: &C,
    iv: &mut [u8; BLOCK_LEN],
    data: &mut [u8],
) -> Result<(), InvalidLength> {
    let blocks = whole_blocks(data)?;
    cipher.schedule().cbc_decrypt(iv, blocks);
    Ok(())
}

/// AES-CTR stream with a 128-bit big-endian counter (`Ctr128BE`, OpenSSL
/// `aes-*-ctr`).
///
/// Block `i` of the keystream is `E(iv + i mod 2^128)`. The stream can be
/// applied in pieces of any length and repositioned with [`Ctr::seek`] to an
/// arbitrary byte offset, which is what CDN file parts need. Encryption and
/// decryption are the same operation. The counter wraps modulo 2^128, which
/// no realistic stream reaches.
///
/// The partial keystream block is wiped on drop and on seek; the cipher's own
/// schedule is wiped by its own `Drop`. Pass `&Aes256` instead of `Aes256`
/// to keep using the key elsewhere. `Debug` is not implemented.
pub struct Ctr<C: BlockCipher> {
    cipher: C,
    /// Initial counter block as a big-endian integer.
    iv: u128,
    /// Counter of the next keystream block to generate.
    counter: u128,
    /// Keystream of the block before `counter`; bytes from `used` on are
    /// still unused. `used == BLOCK_LEN` means none are buffered.
    stream: [u8; BLOCK_LEN],
    used: usize,
    /// Bytes of keystream consumed since `iv`, modulo 2^64.
    position: u64,
}

impl<C: BlockCipher> Ctr<C> {
    /// Starts a stream at byte offset 0 of counter block `iv`.
    pub fn new(cipher: C, iv: &[u8; BLOCK_LEN]) -> Self {
        let iv = u128::from_be_bytes(*iv);
        Self {
            cipher,
            iv,
            counter: iv,
            stream: [0; BLOCK_LEN],
            used: BLOCK_LEN,
            position: 0,
        }
    }

    /// Starts a stream at byte `offset` of the keystream for `iv`.
    ///
    /// Equivalent to [`Ctr::new`] followed by [`Ctr::seek`].
    pub fn new_at(cipher: C, iv: &[u8; BLOCK_LEN], offset: u64) -> Self {
        let mut ctr = Self::new(cipher, iv);
        ctr.seek(offset);
        ctr
    }

    /// Moves to byte `offset` of the keystream (relative to the initial IV).
    ///
    /// Any offset is valid: the block counter becomes `iv + offset / 16`
    /// (mod 2^128) and the first `offset % 16` bytes of that block are
    /// skipped. Seeking backwards is allowed.
    pub fn seek(&mut self, offset: u64) {
        zeroize::bytes(&mut self.stream);
        self.counter = self.iv.wrapping_add(u128::from(offset / BLOCK_LEN as u64));
        self.position = offset;
        self.used = BLOCK_LEN;
        let skip = (offset % BLOCK_LEN as u64) as usize;
        if skip != 0 {
            if self.cipher.schedule().is_hardware() {
                let _clear = zeroize::ClearStack::<HARDWARE_CTR_STACK>;
                self.refill();
            } else {
                let _clear = zeroize::ClearStack::<WORK_STACK>;
                self.refill();
            }
            self.used = skip;
        }
    }

    /// Current byte offset in the keystream, modulo 2^64.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.position
    }

    /// XORs the next `data.len()` keystream bytes into `data`. Never fails.
    pub fn apply_keystream(&mut self, data: &mut [u8]) {
        self.position = self.position.wrapping_add(data.len() as u64);

        let buffered = (BLOCK_LEN - self.used).min(data.len());
        let (head, data) = data.split_at_mut(buffered);
        for (byte, &key_byte) in head.iter_mut().zip(&self.stream[self.used..]) {
            *byte ^= key_byte;
        }
        self.used += buffered;
        if data.is_empty() {
            return;
        }
        if self.cipher.schedule().is_hardware() {
            let _clear = zeroize::ClearStack::<HARDWARE_CTR_STACK>;
            self.xor_blocks(data);
        } else {
            let _clear = zeroize::ClearStack::<WORK_STACK>;
            self.xor_blocks(data);
        }
    }

    /// The part of [`Self::apply_keystream`] after the buffered keystream.
    #[inline(never)]
    fn xor_blocks(&mut self, data: &mut [u8]) {
        let (blocks, tail) = data.as_chunks_mut::<BLOCK_LEN>();
        // The block of keystream that the tail begins is made together with the last whole blocks.
        let next = (!tail.is_empty()).then_some(&mut self.stream);
        self.cipher
            .schedule()
            .ctr_xor_core(&mut self.counter, blocks, next);
        if !tail.is_empty() {
            for (byte, &key_byte) in tail.iter_mut().zip(&self.stream) {
                *byte ^= key_byte;
            }
            self.used = tail.len();
        }
    }

    /// Generates keystream block `counter` into `stream` and advances. The caller clears the stack.
    #[inline(never)]
    fn refill(&mut self) {
        self.cipher
            .schedule()
            .ctr_xor_core(&mut self.counter, &mut [], Some(&mut self.stream));
        self.used = 0;
    }
}

impl<C: BlockCipher> Drop for Ctr<C> {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.stream);
        zeroize::usize(&mut self.used);
    }
}
