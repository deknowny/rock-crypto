//! Random and boundary inputs against OpenSSL and RustCrypto, which share no code:
//! `random GROUP SECONDS SEED`.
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
}

fn blocks(rng: &mut Rng) {
    use ctr::cipher::{KeyIvInit, StreamCipher};
    let key: [u8; 32] = rng.array();
    let iv: [u8; 16] = rng.array();
    let len = rng.len(3000);
    let message = rng.bytes(len);
    let cipher = rock::aes::Aes256::new(&key);
    let mut ours = message.clone();
    let cut = rng.below(len + 1);
    let mut stream = rock::aes::modes::Ctr::new(&cipher, &iv);
    stream.apply_keystream(&mut ours[..cut]);
    stream.apply_keystream(&mut ours[cut..]);
    let mut theirs = message.clone();
    ctr::Ctr128BE::<aes::Aes256>::new(&key.into(), &iv.into()).apply_keystream(&mut theirs);
    assert_eq!(ours, theirs);
    let third = symm::encrypt(Cipher::aes_256_ctr(), &key, Some(&iv), &message).unwrap();
    assert_eq!(ours, third);

    let whole = &message[..len / 16 * 16];
    let double: [u8; 32] = rng.array();
    let mut ours = whole.to_vec();
    rock::aes::modes::ige_encrypt(&cipher, &double, &mut ours).unwrap();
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
    rock::aes::modes::ige_decrypt(&cipher, &double, &mut ours).unwrap();
    assert_eq!(ours, whole);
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

const GROUPS: &[(&str, fn(&mut Rng))] = &[
    ("hashes", hashes),
    ("aead", aead),
    ("blocks", blocks),
    ("curve25519", curve25519),
    ("p256", nist_p256),
    ("p384", nist_p384),
    ("mlkem", mlkem),
    ("modexp", modexp),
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
