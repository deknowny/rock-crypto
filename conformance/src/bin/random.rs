//! Random and boundary inputs against OpenSSL and RustCrypto, which share no code, and for SRP and
//! DH against the formulas in big integers: `random GROUP SECONDS SEED`.
//!
//! Every value is either uniform or a boundary pattern: runs of 00 and ff, a few set bits, or a
//! value next to a modulus. Threads take different streams of the same seed, and a failure prints
//! the thread, the iteration and the input.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use num_bigint::BigUint;
use openssl::bn::{BigNum, BigNumContext};
use openssl::derive::Deriver;
use openssl::ec::{EcGroup, EcKey, EcPoint, PointConversionForm};
use openssl::hash::MessageDigest;
use openssl::nid::Nid;
use openssl::pkey::{Id, PKey};
use openssl::sign::{Signer, Verifier};
use openssl::symm::{self, Cipher};

struct Rng(u64);

impl Rng {
    /// SplitMix64: the inputs have to vary, not to be unpredictable.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out: Vec<u8> = (0..len).map(|_| self.next() as u8).collect();
        match self.below(8) {
            0 => out.fill(0),
            1 => out.fill(0xff),
            2 if len > 0 => {
                out.fill(0);
                for _ in 0..1 + self.below(3) {
                    let bit = self.below(8 * len);
                    out[bit / 8] |= 1 << (bit % 8);
                }
            }
            3 => {
                // Runs of equal limbs: carries and borrows go through several words.
                for word in out.chunks_mut(8) {
                    match self.below(4) {
                        0 => word.fill(0),
                        1 => word.fill(0xff),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        out
    }

    fn array<const N: usize>(&mut self) -> [u8; N] {
        self.bytes(N).try_into().unwrap()
    }

    /// Mostly short lengths, with the block boundaries hit often.
    fn len(&mut self, max: usize) -> usize {
        match self.below(4) {
            0 => self.below(max + 1),
            1 => (16 * self.below(20) + self.below(3))
                .saturating_sub(1)
                .min(max),
            _ => self.below(200).min(max),
        }
    }

    /// A big-endian value next to `modulus` or its multiples, or any value; possibly out of range.
    fn near(&mut self, modulus: &BigUint, len: usize) -> Vec<u8> {
        if self.below(3) != 0 {
            return self.bytes(len);
        }
        let offset = BigUint::from(self.below(5));
        let value = if self.below(2) == 0 {
            modulus + offset
        } else {
            modulus - offset
        };
        let bytes = value.to_bytes_be();
        let mut out = vec![0; len.saturating_sub(bytes.len())];
        out.extend_from_slice(&bytes);
        out
    }
}

fn modulus(hex: &str) -> BigUint {
    BigUint::parse_bytes(hex.as_bytes(), 16).unwrap()
}

fn hashes(rng: &mut Rng) {
    use sha2::Digest;
    let len = rng.len(5000);
    let data = rng.bytes(len);
    let cut = rng.below(len + 1);
    macro_rules! check {
        ($rock:expr, $crypto:ty, $openssl:ident, $finish:ident) => {{
            let mut split = $rock;
            split.update(&data[..cut]);
            split.update(&data[cut..]);
            let ours = split.$finish();
            assert_eq!(ours[..], <$crypto>::digest(&data)[..], "{data:02x?}");
            let theirs = openssl::hash::hash(MessageDigest::$openssl(), &data).unwrap();
            assert_eq!(ours[..], theirs[..], "{data:02x?}");
        }};
    }
    check!(rock::sha1::Sha1::new(), sha1::Sha1, sha1, finalize);
    check!(rock::sha2::Sha256::new(), sha2::Sha256, sha256, finish);
    check!(rock::sha2::Sha384::new(), sha2::Sha384, sha384, finish);
    check!(rock::sha2::Sha512::new(), sha2::Sha512, sha512, finish);
    check!(
        rock::sha3::Sha3_256::new(),
        sha3::Sha3_256,
        sha3_256,
        finish
    );
    check!(
        rock::sha3::Sha3_512::new(),
        sha3::Sha3_512,
        sha3_512,
        finish
    );

    let theirs = openssl::hash::hash(MessageDigest::sha224(), &data).unwrap();
    assert_eq!(rock::sha2::sha224(&data)[..], theirs[..], "{data:02x?}");
    // The output is also read in two parts, on either side of the rate or not.
    let out_len = rng.len(700);
    let out_cut = rng.below(out_len + 1);
    macro_rules! check_xof {
        ($name:ident) => {{
            use sha3::digest::{ExtendableOutput, Update, XofReader};
            let mut shake = rock::sha3::$name::new();
            shake.absorb(&data[..cut]);
            shake.absorb(&data[cut..]);
            let mut ours = vec![0; out_len];
            shake.squeeze(&mut ours[..out_cut]);
            shake.squeeze(&mut ours[out_cut..]);
            let mut theirs = vec![0; out_len];
            let mut other = sha3::$name::default();
            Update::update(&mut other, &data);
            other.finalize_xof().read(&mut theirs);
            assert_eq!(ours, theirs, "{data:02x?}");
        }};
    }
    check_xof!(Shake128);
    check_xof!(Shake256);

    let blake_key: [u8; 32] = rng.array();
    let context = "context ".repeat(rng.below(200));
    // Enough for a tree of several levels.
    let blake_len = rng.len(20_000);
    let blake_data = rng.bytes(blake_len);
    let blake_cut = rng.below(blake_len + 1);
    for (mut ours, mut theirs) in [
        (rock::blake3::Blake3::new(), blake3::Hasher::new()),
        (
            rock::blake3::Blake3::new_keyed(&blake_key),
            blake3::Hasher::new_keyed(&blake_key),
        ),
        (
            rock::blake3::Blake3::new_derive_key(&context),
            blake3::Hasher::new_derive_key(&context),
        ),
    ] {
        ours.update(&blake_data[..blake_cut]);
        ours.update(&blake_data[blake_cut..]);
        theirs.update(&blake_data);
        let (mut out, mut other) = (vec![0; out_len], vec![0; out_len]);
        ours.finish_into(&mut out);
        theirs.finalize_xof().fill(&mut other);
        assert_eq!(out, other, "{blake_len} bytes, cut at {blake_cut}");
    }

    let key_len = rng.len(300);
    let key = rng.bytes(key_len);
    use hmac::Mac;
    let ours = rock::hmac::sign(&rock::hmac::Key::<rock::sha2::Sha384>::new(&key), &data);
    let mut theirs = hmac::Hmac::<sha2::Sha384>::new_from_slice(&key).unwrap();
    theirs.update(&data);
    assert_eq!(ours.as_bytes(), &theirs.finalize().into_bytes()[..]);
    let ours = rock::hmac::sign(&rock::hmac::Key::<rock::sha2::Sha256>::new(&key), &data);
    let mut theirs = hmac::Hmac::<sha2::Sha256>::new_from_slice(&key).unwrap();
    theirs.update(&data);
    assert_eq!(ours.as_bytes(), &theirs.finalize().into_bytes()[..]);
}

fn aead(rng: &mut Rng) {
    use aes_gcm::aead::{AeadInPlace, KeyInit};
    use rock::aead::{aes_gcm as gcm, chacha20poly1305 as chapoly};
    let key: [u8; 32] = rng.array();
    let nonce: [u8; 12] = rng.array();
    let (aad_len, len) = (rng.len(300), rng.len(3000));
    let (aad, message) = (rng.bytes(aad_len), rng.bytes(len));
    // Flips one bit of the ciphertext or of the tag: opening has to fail and wipe the buffer.
    let bit = rng.below(8 * (len + 16));
    macro_rules! check {
        ($ours:expr, $theirs:expr, $cipher:expr, $key:expr, $nonce:expr, $tag:path, $bytes:expr) => {{
            let ours = $ours;
            let mut sealed = message.clone();
            let tag = ours
                .seal_in_place_detached($nonce, &aad, &mut sealed)
                .unwrap();
            let tag: [u8; 16] = $bytes(&tag);
            let mut other = message.clone();
            let other_tag = $theirs
                .encrypt_in_place_detached(&nonce.into(), &aad, &mut other)
                .unwrap();
            assert_eq!((&sealed, &tag[..]), (&other, &other_tag[..]));
            let mut third_tag = [0; 16];
            let third =
                symm::encrypt_aead($cipher, $key, Some(&nonce), &aad, &message, &mut third_tag)
                    .unwrap();
            assert_eq!((&sealed, &tag), (&third, &third_tag));
            let mut opened = sealed.clone();
            ours.open_in_place_detached($nonce, &aad, &mut opened, &$tag(tag))
                .unwrap();
            assert_eq!(opened, message);
            let mut bad = [&sealed[..], &tag[..]].concat();
            bad[bit / 8] ^= 1 << (bit % 8);
            let bad_tag: [u8; 16] = bad.split_off(len).try_into().unwrap();
            assert!(
                ours.open_in_place_detached($nonce, &aad, &mut bad, &$tag(bad_tag))
                    .is_err()
            );
            assert!(bad.iter().all(|&b| b == 0));
        }};
    }
    check!(
        gcm::Aes256Gcm::new(&key),
        aes_gcm::Aes256Gcm::new(&key.into()),
        Cipher::aes_256_gcm(),
        &key,
        &nonce,
        gcm::Tag,
        |tag: &gcm::Tag| tag.0
    );
    let short: [u8; 16] = key[..16].try_into().unwrap();
    check!(
        gcm::Aes128Gcm::new(&short),
        aes_gcm::Aes128Gcm::new(&short.into()),
        Cipher::aes_128_gcm(),
        &short,
        &nonce,
        gcm::Tag,
        |tag: &gcm::Tag| tag.0
    );
    check!(
        chapoly::Key::new(key),
        chacha20poly1305::ChaCha20Poly1305::new(&key.into()),
        Cipher::chacha20_poly1305(),
        &key,
        chapoly::Nonce::new(nonce),
        chapoly::Tag::new,
        |tag: &chapoly::Tag| *tag.as_bytes()
    );

    let nonce: [u8; 24] = rng.array();
    let ours = rock::aead::xchacha20poly1305::Key::new(key);
    let mut sealed = message.clone();
    let tag = ours
        .seal_in_place_detached(&nonce, &aad, &mut sealed)
        .unwrap();
    let mut other = message.clone();
    let other_tag = chacha20poly1305::XChaCha20Poly1305::new(&key.into())
        .encrypt_in_place_detached(&nonce.into(), &aad, &mut other)
        .unwrap();
    assert_eq!((&sealed, &tag.as_bytes()[..]), (&other, &other_tag[..]));
    let mut bad = [&sealed[..], tag.as_bytes()].concat();
    ours.open_in_place_detached(&nonce, &aad, &mut sealed, &tag)
        .unwrap();
    assert_eq!(sealed, message);
    bad[bit / 8] ^= 1 << (bit % 8);
    let bad_tag = chapoly::Tag::new(bad.split_off(len).try_into().unwrap());
    assert!(
        ours.open_in_place_detached(&nonce, &aad, &mut bad, &bad_tag)
            .is_err()
    );
    assert!(bad.iter().all(|&b| b == 0));
}

/// CBC without padding, which the short functions of the `openssl` crate cannot do.
fn openssl_cbc(cipher: Cipher, key: &[u8], iv: &[u8], data: &[u8]) -> Vec<u8> {
    let mut crypter = symm::Crypter::new(cipher, symm::Mode::Encrypt, key, Some(iv)).unwrap();
    crypter.pad(false);
    let mut out = vec![0; data.len() + 16];
    let mut len = crypter.update(data, &mut out).unwrap();
    len += crypter.finalize(&mut out[len..]).unwrap();
    out.truncate(len);
    out
}

fn blocks(rng: &mut Rng) {
    use ctr::cipher::{KeyIvInit, StreamCipher};
    use rock::aes::modes;
    let long: [u8; 32] = rng.array();
    let short: [u8; 16] = long[..16].try_into().unwrap();
    let mut iv: [u8; 16] = rng.array();
    // Often the counter passes 2^64, or 2^128 and starts from zero again.
    match rng.below(4) {
        0 => iv[8..15].fill(0xff),
        1 => iv[..15].fill(0xff),
        _ => {}
    }
    let double: [u8; 32] = rng.array();
    let len = rng.len(3000);
    let message = rng.bytes(len);
    let cut = rng.below(len + 1);
    let whole = &message[..len / 16 * 16];
    let cut_blocks = cut / 16 * 16;
    let prefix = rng.below(130);
    // The same keystream, reached from far before it.
    let far = rng.next() >> (5 + rng.below(50)) << 4;
    let far_iv = u128::from_be_bytes(iv).wrapping_sub(u128::from(far / 16));
    macro_rules! check {
        ($cipher:ident, $key:expr, $ctr:ident, $cbc:ident) => {{
            let key = $key;
            let cipher = rock::aes::$cipher::new(&key);
            let mut ours = message.clone();
            let mut stream = modes::Ctr::new(&cipher, &iv);
            stream.apply_keystream(&mut ours[..cut]);
            stream.apply_keystream(&mut ours[cut..]);
            let mut theirs = message.clone();
            ctr::Ctr128BE::<aes::$cipher>::new(&key.into(), &iv.into())
                .apply_keystream(&mut theirs);
            assert_eq!(ours, theirs);
            let third = symm::encrypt(Cipher::$ctr(), &key, Some(&iv), &message).unwrap();
            assert_eq!(ours, third);
            let mut tail = message[cut..].to_vec();
            modes::Ctr::new_at(&cipher, &iv, cut as u64).apply_keystream(&mut tail);
            assert_eq!(tail, third[cut..], "from {cut}");
            let mut tail = message[cut..].to_vec();
            modes::Ctr::new_at(&cipher, &far_iv.to_be_bytes(), far + cut as u64)
                .apply_keystream(&mut tail);
            assert_eq!(tail, third[cut..], "from {far} + {cut}");

            let mut ours = whole.to_vec();
            let (head, tail) = ours.split_at_mut(cut_blocks);
            let mut chain = iv;
            modes::cbc_encrypt(&cipher, &mut chain, head).unwrap();
            modes::cbc_encrypt(&cipher, &mut chain, tail).unwrap();
            assert_eq!(ours, openssl_cbc(Cipher::$cbc(), &key, &iv, whole));
            let (head, tail) = ours.split_at_mut(cut_blocks);
            let mut chain = iv;
            modes::cbc_decrypt(&cipher, &mut chain, head).unwrap();
            modes::cbc_decrypt(&cipher, &mut chain, tail).unwrap();
            assert_eq!(ours, whole);

            modes::ige_encrypt(&cipher, &double, &mut ours).unwrap();
            let mut theirs = vec![0; whole.len()];
            let schedule = openssl::aes::AesKey::new_encrypt(&key).unwrap();
            openssl::aes::aes_ige(
                whole,
                &mut theirs,
                &schedule,
                &mut double.clone(),
                symm::Mode::Encrypt,
            );
            assert_eq!(ours, theirs);
            modes::ige_decrypt(&cipher, &double, &mut ours).unwrap();
            assert_eq!(ours, whole);
            // Decryption with the hash of the plaintext after `prefix` other bytes.
            let mut hash = rock::sha2::Sha256::new();
            hash.update(&[7; 130][..prefix]);
            modes::ige_decrypt_sha256(&cipher, &double, &mut theirs, &mut hash).unwrap();
            assert_eq!(theirs, whole);
            let hashed = [&[7; 130][..prefix], whole].concat();
            let expected = openssl::hash::hash(MessageDigest::sha256(), &hashed).unwrap();
            assert_eq!(hash.finish()[..], expected[..], "after {prefix} bytes");
        }};
    }
    check!(Aes256, long, aes_256_ctr, aes_256_cbc);
    check!(Aes128, short, aes_128_ctr, aes_128_cbc);

    // ChaCha20 alone, often next to the end of its 32-bit counter, where rock refuses and
    // OpenSSL starts again from zero.
    let nonce: [u8; 12] = rng.array();
    let counter = match rng.below(2) {
        0 => u32::MAX - rng.below(60) as u32,
        _ => rng.next() as u32,
    };
    let mut ours = message.clone();
    let done = rock::chacha20::apply_keystream(long, nonce, counter, &mut ours);
    let fits = u64::from(counter) + len.div_ceil(64) as u64 <= 1 << 32;
    assert_eq!(done.is_ok(), fits, "{len} bytes from block {counter}");
    let expected = if fits {
        let iv = [&counter.to_le_bytes()[..], &nonce].concat();
        symm::encrypt(Cipher::chacha20(), &long, Some(&iv), &message).unwrap()
    } else {
        message.clone()
    };
    assert_eq!(ours, expected, "{len} bytes from block {counter}");
}

fn curve25519(rng: &mut Rng) {
    use ed25519_dalek::Signer as _;
    let p = (BigUint::from(1u8) << 255) - BigUint::from(19u8);
    let private: [u8; 32] = rng.array();
    let mut public: [u8; 32] = rng.near(&p, 32).try_into().unwrap();
    public.reverse();
    let key = rock::x25519::PrivateKey::from_bytes(private);
    let theirs = x25519_dalek::StaticSecret::from(private);
    let their_public = x25519_dalek::PublicKey::from(&theirs);
    assert_eq!(key.public_key().as_bytes(), their_public.as_bytes());
    let shared = theirs.diffie_hellman(&public.into());
    let ours = key.agree(&rock::x25519::PublicKey::from_bytes(public));
    let ours = ours.map_or([0; 32], |shared| *shared.as_bytes());
    assert_eq!(&ours, shared.as_bytes(), "{private:02x?} {public:02x?}");
    let third = PKey::private_key_from_raw_bytes(&private, Id::X25519).unwrap();
    let peer = PKey::public_key_from_raw_bytes(&public, Id::X25519).unwrap();
    let mut deriver = Deriver::new(&third).unwrap();
    deriver.set_peer(&peer).unwrap();
    // OpenSSL refuses the all-zero secret.
    let third = deriver.derive_to_vec().unwrap_or(vec![0; 32]);
    assert_eq!(ours[..], third[..], "{private:02x?} {public:02x?}");

    let len = rng.len(300);
    let message = rng.bytes(len);
    let key = rock::ed25519::SigningKey::from_seed(&private);
    let signature = *key.sign(&message).as_bytes();
    let theirs = ed25519_dalek::SigningKey::from_bytes(&private);
    assert_eq!(signature, theirs.sign(&message).to_bytes());
    let third = PKey::private_key_from_raw_bytes(&private, Id::ED25519).unwrap();
    let mut signer = Signer::new_without_digest(&third).unwrap();
    assert_eq!(
        signature[..],
        signer.sign_oneshot_to_vec(&message).unwrap()[..]
    );
    let public = *key.public_key().as_bytes();
    assert!(rock::ed25519::verify(&public, &message, &signature).is_ok());
    let mut bad = signature;
    let bit = rng.below(512);
    bad[bit / 8] ^= 1 << (bit % 8);
    assert!(rock::ed25519::verify(&public, &message, &bad).is_err());
}

macro_rules! nist {
    ($name:ident, $curve:ident, $len:literal, $nid:expr, $order:literal, $prime:literal, $sign:ident, $verify:ident, $digest:expr) => {
        fn $name(rng: &mut Rng) {
            use rock::ecdh::$curve as ours;
            use $curve::ecdsa::signature::Signer as _;
            use $curve::elliptic_curve::sec1::ToEncodedPoint as _;
            let private = rng.near(&modulus($order), $len);
            let key = ours::PrivateKey::from_slice(&private);
            let theirs = $curve::SecretKey::from_slice(&private);
            assert_eq!(key.is_ok(), theirs.is_ok(), "{private:02x?}");

            // A point given by its x coordinate, valid or not, with either y.
            let mut encoded = vec![2 + rng.below(2) as u8];
            encoded.extend(rng.near(&modulus($prime), $len));
            let point = $curve::PublicKey::from_sec1_bytes(&encoded).ok();
            let peer = match &point {
                Some(point) => point.to_encoded_point(false).as_bytes().to_vec(),
                None => {
                    // Not on the curve: whatever y is.
                    let mut raw = vec![4];
                    raw.extend_from_slice(&encoded[1..]);
                    raw.extend(rng.near(&modulus($prime), $len));
                    raw
                }
            };
            let group = EcGroup::from_curve_name($nid).unwrap();
            let mut context = BigNumContext::new().unwrap();
            let third_peer = EcPoint::from_bytes(&group, &peer, &mut context).ok();
            let our_peer = ours::PublicKey::from_sec1(&peer);
            assert_eq!(our_peer.is_ok(), third_peer.is_some(), "{peer:02x?}");
            assert_eq!(
                our_peer.is_ok(),
                $curve::PublicKey::from_sec1_bytes(&peer).is_ok(),
                "{peer:02x?}"
            );
            let (Ok(key), Ok(theirs)) = (key, theirs) else {
                return;
            };
            let public = *key.public_key().as_bytes();
            let their_public = theirs.public_key().to_encoded_point(false);
            assert_eq!(public[..], their_public.as_bytes()[..], "{private:02x?}");
            let number = BigNum::from_slice(&private).unwrap();
            let mut third_public = EcPoint::new(&group).unwrap();
            third_public
                .mul_generator2(&group, &number, &mut context)
                .unwrap();
            let bytes = third_public
                .to_bytes(&group, PointConversionForm::UNCOMPRESSED, &mut context)
                .unwrap();
            assert_eq!(public[..], bytes[..], "{private:02x?}");
            if let (Ok(peer), Some(point), Some(third_peer)) = (our_peer, point, third_peer) {
                let shared = key.agree(&peer);
                let other =
                    $curve::ecdh::diffie_hellman(theirs.to_nonzero_scalar(), point.as_affine());
                assert_eq!(shared.as_bytes()[..], other.raw_secret_bytes()[..]);
                let mut product = EcPoint::new(&group).unwrap();
                product
                    .mul2(&group, &third_peer, &number, &mut context)
                    .unwrap();
                let bytes = product
                    .to_bytes(&group, PointConversionForm::UNCOMPRESSED, &mut context)
                    .unwrap();
                assert_eq!(shared.as_bytes()[..], bytes[1..1 + $len]);
            }

            let len = rng.len(300);
            let message = rng.bytes(len);
            let signature =
                rock::ecdsa::SigningKey::from_private_key(&rock::ecdsa::$sign, &private)
                    .unwrap()
                    .sign(&message);
            // Both are deterministic (RFC 6979) and must agree to the byte.
            let their_signature: $curve::ecdsa::Signature =
                $curve::ecdsa::SigningKey::from(&theirs).sign(&message);
            assert_eq!(
                signature.as_bytes(),
                their_signature.to_der().as_bytes(),
                "{private:02x?} {message:02x?}"
            );
            let third_key =
                PKey::from_ec_key(EcKey::from_public_key(&group, &third_public).unwrap()).unwrap();
            // A flipped bit anywhere: all three have to agree, accepted encodings included.
            let mut bad = signature.as_bytes().to_vec();
            if rng.below(4) != 0 {
                let bit = rng.below(8 * bad.len());
                bad[bit / 8] ^= 1 << (bit % 8);
            }
            let accepted = rock::ecdsa::$verify.verify(&public, &message, &bad).is_ok();
            let mut verifier = Verifier::new($digest, &third_key).unwrap();
            let third = verifier.verify_oneshot(&bad, &message).unwrap_or(false);
            assert_eq!(accepted, third, "{public:02x?} {message:02x?} {bad:02x?}");
        }
    };
}
nist!(
    nist_p256,
    p256,
    32,
    Nid::X9_62_PRIME256V1,
    "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
    "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",
    ECDSA_P256_SHA256_ASN1_SIGNING,
    ECDSA_P256_SHA256_ASN1,
    MessageDigest::sha256()
);
nist!(
    nist_p384,
    p384,
    48,
    Nid::SECP384R1,
    "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973",
    "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff",
    ECDSA_P384_SHA384_ASN1_SIGNING,
    ECDSA_P384_SHA384_ASN1,
    MessageDigest::sha384()
);

fn mlkem(rng: &mut Rng) {
    use ml_kem::kem::Decapsulate as _;
    use ml_kem::{B32, EncapsulateDeterministic as _, EncodedSizeUser as _, KemCore as _};
    let seed: [u8; 64] = rng.array();
    let m: [u8; 32] = rng.array();
    let (dk, ek) = rock::mlkem::generate(&seed);
    let d = B32::try_from(&seed[..32]).unwrap();
    let z = B32::try_from(&seed[32..]).unwrap();
    let (their_dk, their_ek) = ml_kem::MlKem768::generate_deterministic(&d, &z);
    assert_eq!(ek.as_bytes()[..], their_ek.as_bytes()[..], "{seed:02x?}");
    assert_eq!(dk.as_bytes()[..], their_dk.as_bytes()[..], "{seed:02x?}");
    let (mut ciphertext, shared) = ek.encapsulate(&m);
    let (their_ciphertext, their_shared) =
        their_ek.encapsulate_deterministic(&B32::from(m)).unwrap();
    assert_eq!(ciphertext[..], their_ciphertext[..], "{seed:02x?} {m:02x?}");
    assert_eq!(shared.as_bytes()[..], their_shared[..]);
    assert_eq!(
        dk.decapsulate(&ciphertext).unwrap().as_bytes(),
        shared.as_bytes()
    );
    // Implicit rejection: a flipped bit, or a ciphertext that has nothing to do with the key.
    if rng.below(2) == 0 {
        let bit = rng.below(8 * ciphertext.len());
        ciphertext[bit / 8] ^= 1 << (bit % 8);
    } else {
        ciphertext = rng.array();
    }
    let ours = dk.decapsulate(&ciphertext).unwrap();
    let theirs = their_dk
        .decapsulate(&ciphertext[..].try_into().unwrap())
        .unwrap();
    assert_eq!(ours.as_bytes()[..], theirs[..], "{seed:02x?} rejection");
    assert_ne!(ours.as_bytes(), shared.as_bytes());
}

fn modexp(rng: &mut Rng) {
    use rock::bignum::{Modulus, U2048};
    let mut m: [u8; 256] = rng.array();
    m[0] |= 0x80;
    m[255] |= 1;
    let big = BigUint::from_bytes_be(&m);
    let base = rng.near(&big, 256);
    let exponent_len = 1 + rng.below(256);
    let exponent = rng.bytes(exponent_len);
    let Ok(ours) = Modulus::new(U2048::from_be_bytes(&m).unwrap()) else {
        return;
    };
    let base = &BigUint::from_bytes_be(&base[base.len() - 256..]) % &big;
    let mut bytes = [0; 256];
    let digits = base.to_bytes_be();
    bytes[256 - digits.len()..].copy_from_slice(&digits);
    let power = ours
        .pow_ct(&U2048::from_be_bytes(&bytes).unwrap(), &exponent)
        .unwrap();
    let power = BigUint::from_bytes_be(&power.to_be_array::<256>());
    let theirs = base.modpow(&BigUint::from_bytes_be(&exponent), &big);
    assert_eq!(power, theirs, "{m:02x?} {bytes:02x?} {exponent:02x?}");
    let mut third = BigNum::new().unwrap();
    third
        .mod_exp(
            &BigNum::from_slice(&bytes).unwrap(),
            &BigNum::from_slice(&exponent).unwrap(),
            &BigNum::from_slice(&m).unwrap(),
            &mut BigNumContext::new().unwrap(),
        )
        .unwrap();
    assert_eq!(power, BigUint::from_bytes_be(&third.to_vec()));
}

/// `value` as `N` big-endian bytes.
fn padded<const N: usize>(value: &BigUint) -> [u8; N] {
    let digits = value.to_bytes_be();
    let mut out = [0; N];
    // Zero has the one digit 0.
    out[N - digits.len()..].copy_from_slice(&digits);
    out
}

/// The hashes for SRP. They are not the real ones: PBKDF2 would take all the time (the unit tests
/// have it), and with real hashes `u`, `x` and `k` would never be next to 0 or 2^256. Both sides of
/// the comparison use the same functions, so any function of the input will do.
struct SrpHashes;

impl rock::srp::SrpHash for SrpHashes {
    fn sha256(&self, parts: &[&[u8]]) -> [u8; 32] {
        use sha2::Digest;
        let mut out: [u8; 32] = sha2::Sha256::digest(parts.concat()).into();
        match out[31] % 16 {
            0 => out.fill(0),
            1 => out.fill(0xff),
            2 => out[..24].fill(0xff),
            3 => out[..31].fill(0),
            _ => {}
        }
        out
    }

    fn pbkdf2_hmac_sha512(&self, password: &[u8], salt: &[u8], rounds: u32, out: &mut [u8; 64]) {
        use sha2::Digest;
        let rounds = rounds.to_be_bytes();
        *out = sha2::Sha512::digest([password, salt, &rounds[..]].concat()).into();
    }
}

/// The formulas of the module's documentation, written with `num-bigint`.
struct SrpReference {
    p: BigUint,
    g: BigUint,
    salts: [Vec<u8>; 2],
    x: BigUint,
}

impl SrpReference {
    fn hash(parts: &[&[u8]]) -> [u8; 32] {
        rock::srp::SrpHash::sha256(&SrpHashes, parts)
    }

    fn new(p: &BigUint, g: u32, password: &[u8], salts: [Vec<u8>; 2]) -> Self {
        let salted = |data: &[u8], salt: &[u8]| Self::hash(&[salt, data, salt]);
        let ph1 = salted(&salted(password, &salts[0]), &salts[1]);
        let mut long = [0; 64];
        rock::srp::SrpHash::pbkdf2_hmac_sha512(&SrpHashes, &ph1, &salts[0], 100_000, &mut long);
        let x = BigUint::from_bytes_be(&salted(&long, &salts[1]));
        let (p, g) = (p.clone(), BigUint::from(g));
        Self { p, g, salts, x }
    }

    fn verifier(&self) -> BigUint {
        self.g.modpow(&self.x, &self.p)
    }

    /// k v, the part of B that the client subtracts.
    fn masked_verifier(&self) -> BigUint {
        let k = Self::hash(&[&padded::<256>(&self.p), &padded::<256>(&self.g)]);
        BigUint::from_bytes_be(&k) * self.verifier() % &self.p
    }

    fn proof(&self, b: &BigUint, a: &BigUint) -> Result<([u8; 256], [u8; 32]), rock::srp::Error> {
        use rock::srp::Error;
        let zero = BigUint::from(0u8);
        if *b == zero || *b >= self.p {
            return Err(Error::PublicValueOutOfRange);
        }
        if *a == zero {
            return Err(Error::ZeroPrivateExponent);
        }
        let public = self.g.modpow(a, &self.p);
        if public == zero {
            return Err(Error::DegenerateClientValue);
        }
        let (public, b_bytes) = (padded::<256>(&public), padded::<256>(b));
        let u = BigUint::from_bytes_be(&Self::hash(&[&public, &b_bytes]));
        if u == zero {
            return Err(Error::ZeroScrambler);
        }
        let t = (b + &self.p - self.masked_verifier()) % &self.p;
        if t == zero {
            return Err(Error::DegenerateServerValue);
        }
        let s = t.modpow(&(a + u * &self.x), &self.p);
        let k = Self::hash(&[&padded::<256>(&s)]);
        let mut groups = Self::hash(&[&padded::<256>(&self.p)]);
        for (left, right) in groups
            .iter_mut()
            .zip(Self::hash(&[&padded::<256>(&self.g)]))
        {
            *left ^= right;
        }
        let salts = [Self::hash(&[&self.salts[0]]), Self::hash(&[&self.salts[1]])];
        let proof = Self::hash(&[&groups, &salts[0], &salts[1], &public, &b_bytes, &k]);
        Ok((public, proof))
    }
}

fn srp(rng: &mut Rng) {
    use rock::srp::{Error, Group};
    let telegram = BigUint::from_bytes_be(&rock::dh::TELEGRAM_PRIME);
    let (p, g, group) = if rng.below(2) == 0 {
        let group = rock::dh::Group::telegram(3).unwrap();
        (telegram, 3, Group::from_dh_group(&group))
    } else {
        // Any odd modulus: the formulas do not need a prime.
        let mut bytes: [u8; 256] = rng.array();
        bytes[255] |= 1;
        let p = BigUint::from_bytes_be(&bytes);
        let g = 2 + rng.below(6) as u32;
        if p < BigUint::from(100u8) {
            return;
        }
        let group = Group::new_unvalidated(&bytes, g).unwrap();
        (p, g, group)
    };
    let mut text = || {
        let len = rng.len(200);
        rng.bytes(len)
    };
    let (password, salts) = (text(), [text(), text()]);
    let reference = SrpReference::new(&p, g, &password, salts);
    let [salt1, salt2] = &reference.salts;
    let verifier = rock::srp::password_verifier(&SrpHashes, &group, &password, salt1, salt2);
    assert_eq!(verifier, padded::<256>(&reference.verifier()), "{p:x} {g}");

    let mut b = if rng.below(8) == 0 {
        // The one value that makes the server's part vanish.
        reference.masked_verifier().to_bytes_be()
    } else {
        rng.near(&p, 256)
    };
    if rng.below(4) == 0 {
        // The server may send it without the leading zeros.
        b = BigUint::from_bytes_be(&b).to_bytes_be();
    }
    let a: [u8; 256] = rng.near(&p, 256).try_into().unwrap_or([0xff; 256]);
    let ours = rock::srp::compute_proof(
        &SrpHashes,
        &group,
        &password,
        salt1,
        salt2,
        &b,
        &rock::dh::PrivateExponent::from_bytes(a),
    )
    .map(|proof| (proof.a, proof.m1));
    let expected = if b.len() > 256 {
        Err(Error::InvalidPublicValueLength { got: b.len() })
    } else {
        reference.proof(&BigUint::from_bytes_be(&b), &BigUint::from_bytes_be(&a))
    };
    assert_eq!(
        ours, expected,
        "{p:x} {g} {password:02x?} {b:02x?} {a:02x?}"
    );
}

/// The MTProto key exchange: the DH group with its range checks, and RSA without padding.
fn dh(rng: &mut Rng) {
    let p = BigUint::from_bytes_be(&rock::dh::TELEGRAM_PRIME);
    let g = [3, 4, 7][rng.below(3)];
    let group = rock::dh::Group::telegram(g).unwrap();
    let low = BigUint::from(1u8) << 1984;
    let high = &p - &low;
    let allowed = |value: &BigUint| *value >= low && *value <= high;
    let secret: [u8; 256] = rng.array();
    let exponent = BigUint::from_bytes_be(&secret);
    let key = rock::dh::PrivateExponent::from_bytes(secret);
    let public = BigUint::from(g).modpow(&exponent, &p);
    let expected = allowed(&public).then(|| padded::<256>(&public));
    assert_eq!(group.public_value(&key).ok(), expected, "{secret:02x?}");
    let peer = match rng.below(3) {
        0 => rng.near(&p, 256),
        1 => rng.near(&low, 256),
        _ => rng.near(&high, 256),
    };
    let value = BigUint::from_bytes_be(&peer);
    let shared = group.agree(&key, &peer).ok();
    let expected = allowed(&value).then(|| padded::<256>(&value.modpow(&exponent, &p)));
    assert_eq!(
        shared.map(|shared| *shared.as_bytes()),
        expected,
        "{secret:02x?} {peer:02x?}"
    );

    let mut n: [u8; 256] = rng.array();
    n[0] |= 0x80;
    n[255] |= 1;
    let modulus = BigUint::from_bytes_be(&n);
    let e = match rng.below(3) {
        0 => [3, 5, 17, 65_537, (1 << 33) - 1][rng.below(5)],
        _ => (rng.next() >> (31 + rng.below(30))) | 1,
    };
    let key = rock::rsa_raw::PublicKey::from_be_bytes(&n, &e.to_be_bytes());
    assert_eq!(key.is_ok(), e >= 3, "{e}");
    let Ok(key) = key else {
        return;
    };
    let block = rng.near(&modulus, 256);
    let value = BigUint::from_bytes_be(&block);
    let expected = (block.len() == 256 && value < modulus)
        .then(|| padded::<256>(&value.modpow(&BigUint::from(e), &modulus)));
    assert_eq!(
        key.encrypt_raw(&block).ok(),
        expected,
        "{n:02x?} {e} {block:02x?}"
    );
}

/// Signatures by OpenSSL, for moduli that are not a whole number of bytes or words too: PSS places
/// its first byte by the exact number of bits.
fn rsa(rng: &mut Rng) {
    use openssl::pkey::Private;
    use openssl::rsa::{Padding, Rsa};
    use openssl::sign::RsaPssSaltlen;
    const SIZES: [u32; 14] = [
        2048, 2049, 2050, 2055, 2056, 2057, 2112, 3071, 3072, 3073, 3080, 4032, 4089, 4096,
    ];
    type Keys = [Option<PKey<Private>>; SIZES.len()];
    thread_local! {
        // Generation is slow, so a thread makes one key of each size, when it first needs it.
        static KEYS: std::cell::RefCell<Keys> = const { std::cell::RefCell::new([const { None }; SIZES.len()]) };
    }
    let index = rng.below(SIZES.len());
    let bits = SIZES[index];
    let key = KEYS.with_borrow_mut(|keys| {
        keys[index]
            .get_or_insert_with(|| {
                let e = BigNum::from_u32([3, 17, 257][index % 3]).unwrap();
                PKey::from_rsa(Rsa::generate_with_e(bits, &e).unwrap()).unwrap()
            })
            .clone()
    });
    let parts = key.rsa().unwrap();
    let (n, e) = (parts.n().to_vec(), parts.e().to_vec());
    let ours = rock::rsa::PublicKey::from_be_bytes(&n, &e).unwrap();
    assert_eq!(ours.bits(), bits as usize);
    let (digest, theirs, digest_len) = [
        (rock::rsa::Digest::Sha256, MessageDigest::sha256(), 32),
        (rock::rsa::Digest::Sha384, MessageDigest::sha384(), 48),
        (rock::rsa::Digest::Sha512, MessageDigest::sha512(), 64),
    ][rng.below(3)];
    let len = rng.len(300);
    let message = rng.bytes(len);
    let pss = rng.below(2) == 0;
    let mut signer = Signer::new(theirs, &key).unwrap();
    // rock takes only a salt as long as the digest.
    let salt = match rng.below(3) {
        0 => digest_len + rng.below(5) - 2,
        _ => digest_len,
    };
    if pss {
        signer.set_rsa_padding(Padding::PKCS1_PSS).unwrap();
        signer
            .set_rsa_pss_saltlen(RsaPssSaltlen::custom(salt as i32))
            .unwrap();
    }
    let mut signature = signer.sign_oneshot_to_vec(&message).unwrap();
    // The key is not a function of the seed, so a failure has to print it.
    let input = format!("n {n:02x?} e {e:02x?} m {message:02x?} s {signature:02x?} {digest:?}");
    let verify = |signature: &[u8]| {
        if pss {
            ours.verify_pss(digest, &message, signature).is_ok()
        } else {
            ours.verify_pkcs1v15(digest, &message, signature).is_ok()
        }
    };
    let valid = !pss || salt == digest_len;
    assert_eq!(verify(&signature), valid, "pss {pss}, salt {salt}, {input}");
    let bit = rng.below(8 * signature.len());
    signature[bit / 8] ^= 1 << (bit % 8);
    assert!(!verify(&signature), "pss {pss}, bit {bit}, {input}");
}

fn mldsa(rng: &mut Rng) {
    use ml_dsa::{B32, ExpandedSigningKey, MlDsa65};
    /// Where the hint starts: 55 places and 6 row ends.
    const HINT: usize = rock::mldsa::SIGNATURE_LEN - 61;
    let seed: [u8; 32] = rng.array();
    let key = ExpandedSigningKey::<MlDsa65>::from_seed(&B32::from(seed));
    let public = key.verifying_key().encode();
    let len = rng.len(300);
    let message = rng.bytes(len);
    let context_len = [0, 1, 255, rng.below(256)][rng.below(4)];
    let context = rng.bytes(context_len);
    let signature = key.sign_deterministic(&message, &context).unwrap().encode();
    let ours = rock::mldsa::PublicKey::from_bytes(&public[..]).unwrap();
    let verify = |signature: &[u8]| ours.verify(&message, &context, signature).is_ok();
    assert!(
        verify(&signature[..]),
        "{seed:02x?} {message:02x?} {context:02x?}"
    );

    // Another encoding of the same hint, or any other bit: nothing but the signature passes.
    let mut bad = signature[..].to_vec();
    let ones = usize::from(bad[rock::mldsa::SIGNATURE_LEN - 1]);
    match rng.below(5) {
        0 if ones >= 2 => {
            let first = rng.below(ones - 1);
            bad.swap(HINT + first, HINT + first + 1);
        }
        1 if ones < 55 => bad[HINT + ones + rng.below(55 - ones)] = 1 + rng.below(255) as u8,
        2 => {
            let row = HINT + 55 + rng.below(6);
            bad[row] = bad[row].wrapping_add(if rng.below(2) == 0 { 1 } else { 0xff });
        }
        3 => {
            let bit = rng.below(8 * 61);
            bad[HINT + bit / 8] ^= 1 << (bit % 8);
        }
        _ => {
            let bit = rng.below(8 * bad.len());
            bad[bit / 8] ^= 1 << (bit % 8);
        }
    }
    if bad == signature[..] {
        // Two equal places at the border of two rows.
        return;
    }
    assert!(
        !verify(&bad),
        "{seed:02x?} {message:02x?} {context:02x?} {bad:02x?}"
    );
}

const GROUPS: &[(&str, fn(&mut Rng))] = &[
    ("hashes", hashes),
    ("aead", aead),
    ("blocks", blocks),
    ("curve25519", curve25519),
    ("p256", nist_p256),
    ("p384", nist_p384),
    ("mlkem", mlkem),
    ("modexp", modexp),
    ("srp", srp),
    ("dh", dh),
    ("rsa", rsa),
    ("mldsa", mldsa),
];

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let [_, group, seconds, seed] = &arguments[..] else {
        panic!("random GROUP SECONDS SEED");
    };
    let seed: u64 = seed.parse().unwrap();
    let limit = Duration::from_secs(seconds.parse().unwrap());
    let run = GROUPS
        .iter()
        .find(|(name, _)| name == group)
        .expect("known group")
        .1;
    let threads = std::thread::available_parallelism().unwrap().get() as u64;
    let total = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for thread in 0..threads {
            let total = &total;
            scope.spawn(move || {
                let start = Instant::now();
                let mut iteration = 0u64;
                while start.elapsed() < limit {
                    // Any iteration can be repeated alone from its own seed.
                    let own = seed ^ (thread << 56) ^ iteration;
                    let result = std::panic::catch_unwind(|| run(&mut Rng(own)));
                    if let Err(error) = result {
                        eprintln!("{group}: failed with the seed {own}");
                        std::panic::resume_unwind(error);
                    }
                    iteration += 1;
                }
                total.fetch_add(iteration, Ordering::Relaxed);
            });
        }
    });
    println!("{group}: {} inputs, seed {seed}", total.into_inner());
}
