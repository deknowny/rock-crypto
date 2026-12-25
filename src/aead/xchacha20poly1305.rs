//! XChaCha20-Poly1305 (draft-irtf-cfrg-xchacha-03): ChaCha20-Poly1305 with a
//! 192-bit nonce, long enough to be random for every message.
//!
//! HChaCha20 turns the key and the first 16 nonce bytes into a one-message
//! key; the last 8 nonce bytes go into the RFC 8439 nonce. Everything the
//! contract of [`super::chacha20poly1305`] says holds here too.

use super::chacha20poly1305 as inner;
use crate::{chacha20, zeroize};

pub use inner::{Error, KEY_LEN, TAG_LEN, Tag};

/// Nonce length in bytes.
pub const NONCE_LEN: usize = 24;

/// An XChaCha20-Poly1305 256-bit key.
///
/// Secret: no `Debug`, no `Clone`, best-effort zeroized on drop.
pub struct Key([u8; KEY_LEN]);

impl Key {
    /// Creates a key from raw bytes.
    #[must_use]
    pub const fn new(bytes: [u8; KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Copies a key from a slice that must be exactly [`KEY_LEN`] bytes long.
    pub fn copy_from_slice(bytes: &[u8]) -> Result<Self, chacha20::InvalidKeyLength> {
        let key: &[u8; KEY_LEN] = bytes.try_into().map_err(|_| chacha20::InvalidKeyLength)?;
        Ok(Self(*key))
    }

    /// Encrypts `in_out` in place and returns the detached tag.
    pub fn seal_in_place_detached(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        in_out: &mut [u8],
    ) -> Result<Tag, Error> {
        let _clear = zeroize::ClearStack::<1024>;
        self.seal_core(nonce, aad, in_out)
    }

    #[inline(never)]
    fn seal_core(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        in_out: &mut [u8],
    ) -> Result<Tag, Error> {
        let (key, nonce) = self.message_key(nonce);
        key.seal_in_place_detached(nonce, aad, in_out)
    }

    /// Verifies `tag` and decrypts in place; a wrong tag zeroes `in_out`.
    ///
    /// Like [`inner::Key::open_in_place_detached`], this may decrypt a message of more than 256 bytes
    /// in `in_out` before it compares the tag, and a shorter one never.
    pub fn open_in_place_detached(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        in_out: &mut [u8],
        tag: &Tag,
    ) -> Result<(), Error> {
        let _clear = zeroize::ClearStack::<1024>;
        self.open_core(nonce, aad, in_out, tag)
    }

    #[inline(never)]
    fn open_core(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        in_out: &mut [u8],
        tag: &Tag,
    ) -> Result<(), Error> {
        let (key, nonce) = self.message_key(nonce);
        key.open_in_place_detached(nonce, aad, in_out, tag)
    }

    fn message_key(&self, nonce: &[u8; NONCE_LEN]) -> (inner::Key, inner::Nonce) {
        let mut front = [0; 16];
        front.copy_from_slice(&nonce[..16]);
        let mut back = [0; inner::NONCE_LEN];
        back[4..].copy_from_slice(&nonce[16..]);
        let mut key = chacha20::hchacha20_inner(&self.0, &front);
        let out = inner::Key::new(key);
        zeroize::bytes(&mut key);
        (out, inner::Nonce::new(back))
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

#[cfg(test)]
mod tests {
    use chacha20poly1305::aead::{Aead, KeyInit, Payload};

    use super::*;
    use crate::test_util::{TestRng, hex};

    #[test]
    fn hchacha20_draft_vector() {
        // draft-irtf-cfrg-xchacha-03, section 2.2.1.
        let key: [u8; 32] = core::array::from_fn(|index| index as u8);
        let input = hex("000000090000004a0000000031415927");
        assert_eq!(
            chacha20::hchacha20(&key, input[..].try_into().unwrap()).to_vec(),
            hex("82413b4227b27bfed30e42508a877d73a0f9e4d58a74a853c12ec41326d3ecdc")
        );
    }

    /// Both directions against RustCrypto, and a changed bit anywhere is refused.
    #[test]
    fn matches_rustcrypto_and_refuses_changes() {
        let mut rng = TestRng::new(3);
        for len in [0, 1, 15, 16, 17, 63, 64, 65, 255, 1000, 16_383] {
            let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
            let nonce: [u8; 24] = core::array::from_fn(|_| rng.next_u64() as u8);
            let plain: std::vec::Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
            let expected = chacha20poly1305::XChaCha20Poly1305::new(&key.into())
                .encrypt(
                    &nonce.into(),
                    Payload {
                        msg: &plain,
                        aad: b"aad",
                    },
                )
                .unwrap();
            let ours = Key::new(key);
            let mut data = plain.clone();
            let tag = ours
                .seal_in_place_detached(&nonce, b"aad", &mut data)
                .unwrap();
            assert_eq!((&data[..], &tag.as_bytes()[..]), expected.split_at(len));
            let mut opened = data.clone();
            ours.open_in_place_detached(&nonce, b"aad", &mut opened, &tag)
                .unwrap();
            assert_eq!(opened, plain);
            let mut other = nonce;
            other[rng.next_u64() as usize % 24] ^= 1;
            assert!(
                ours.open_in_place_detached(&other, b"aad", &mut data, &tag)
                    .is_err()
            );
            assert!(data.iter().all(|&byte| byte == 0));
        }
    }
}
