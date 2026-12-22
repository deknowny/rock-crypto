use std::vec::Vec;

use super::*;
use crate::sha2::{Sha256, Sha384, Sha512};
use crate::test_util::{TestRng, read_data, records};

/// Hash selector for table-driven tests; dispatches to the generic API.
#[derive(Clone, Copy, Debug)]
enum Alg {
    Sha256,
    Sha384,
    Sha512,
}

const ALL: [Alg; 3] = [Alg::Sha256, Alg::Sha384, Alg::Sha512];

impl Alg {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "SHA256" => Some(Self::Sha256),
            "SHA384" => Some(Self::Sha384),
            "SHA512" => Some(Self::Sha512),
            _ => None,
        }
    }

    fn sign(self, key: &[u8], data: &[u8]) -> Vec<u8> {
        fn run<H: Hash>(key: &[u8], data: &[u8]) -> Vec<u8> {
            sign(&Key::<H>::new(key), data).as_bytes().to_vec()
        }
        match self {
            Self::Sha256 => run::<Sha256>(key, data),
            Self::Sha384 => run::<Sha384>(key, data),
            Self::Sha512 => run::<Sha512>(key, data),
        }
    }

    fn verify(self, key: &[u8], data: &[u8], tag: &[u8]) -> Result<(), VerifyError> {
        match self {
            Self::Sha256 => verify(&Key::<Sha256>::new(key), data, tag),
            Self::Sha384 => verify(&Key::<Sha384>::new(key), data, tag),
            Self::Sha512 => verify(&Key::<Sha512>::new(key), data, tag),
        }
    }

    fn sign_chunked(self, key: &[u8], data: &[u8], chunks: &[usize]) -> Vec<u8> {
        fn run<H: Hash>(key: &[u8], data: &[u8], chunks: &[usize]) -> Vec<u8> {
            let key = Key::<H>::new(key);
            let mut context = Context::with_key(&key);
            let mut offset = 0;
            for &len in chunks {
                context.update(&data[offset..offset + len]);
                offset += len;
            }
            context.finish().as_bytes().to_vec()
        }
        match self {
            Self::Sha256 => run::<Sha256>(key, data, chunks),
            Self::Sha384 => run::<Sha384>(key, data, chunks),
            Self::Sha512 => run::<Sha512>(key, data, chunks),
        }
    }

    fn ring(self) -> ring::hmac::Algorithm {
        match self {
            Self::Sha256 => ring::hmac::HMAC_SHA256,
            Self::Sha384 => ring::hmac::HMAC_SHA384,
            Self::Sha512 => ring::hmac::HMAC_SHA512,
        }
    }

    fn output_len(self) -> usize {
        match self {
            Self::Sha256 => 32,
            Self::Sha384 => 48,
            Self::Sha512 => 64,
        }
    }
}

#[test]
fn rfc_4231_vectors() {
    // RFC 4231 §4 cases 1-7 for SHA-256/384/512: short keys, keys shorter
    // than the output, multi-block data, and keys longer than the block
    // (which must be hashed first). Case 5 publishes only a 128-bit
    // truncation, so its prefix is compared and full-length verify of the
    // truncated tag must fail.
    let mut count = 0;
    for record in records(&read_data("rfc4231_hmac_tests.txt")) {
        let alg = Alg::from_name(record.get("Hash").unwrap()).unwrap();
        let key = record.bytes("Key");
        let data = record.bytes("Data");
        let expected = record.bytes("Output");
        let tag = alg.sign(&key, &data);
        if let Some(truncate) = record.get("Truncate") {
            let truncate: usize = truncate.parse().unwrap();
            assert_eq!(&tag[..truncate], &expected[..]);
            assert_eq!(alg.verify(&key, &data, &expected), Err(VerifyError));
        } else {
            assert_eq!(tag, expected, "{alg:?}");
            assert_eq!(alg.verify(&key, &data, &expected), Ok(()));
        }
        count += 1;
    }
    assert_eq!(count, 21);
}

#[test]
fn ring_hmac_test_file() {
    // ring's hmac_tests.txt: NIST key-length classes (keylen <, =, > block)
    // plus OpenSSL regression vectors.
    let mut count = 0;
    for record in records(&read_data("hmac_tests.txt")) {
        let Some(alg) = record.get("HMAC").and_then(Alg::from_name) else {
            continue;
        };
        let key = record.bytes("Key");
        let input = record.bytes("Input");
        let expected = record.bytes("Output");
        assert_eq!(alg.sign(&key, &input), expected, "{alg:?}");
        count += 1;
    }
    assert!(count >= 9, "parsed {count}");
}

#[test]
fn ring_oracle_random_keys_messages_and_partitions() {
    // Key lengths straddle every block-size boundary (0, 63/64/65,
    // 127/128/129, longer) so both the padded and the hashed key paths are
    // compared against ring::hmac, with streamed message partitions.
    let mut rng = TestRng::new(0x686d_6163_6f72_6163);
    for round in 0..200 {
        let key_len = match round % 8 {
            0 => 0,
            1 => 63 + rng.below(3),
            2 => 127 + rng.below(3),
            3 => 200 + rng.below(100),
            _ => rng.below(140),
        };
        let key = rng.bytes(key_len);
        let data = rng.bytes_below(1500);
        let chunks = rng.partition(data.len(), 200);
        for alg in ALL {
            let ring_key = ring::hmac::Key::new(alg.ring(), &key);
            let expected = ring::hmac::sign(&ring_key, &data);
            assert_eq!(alg.sign(&key, &data), expected.as_ref());
            assert_eq!(alg.sign_chunked(&key, &data, &chunks), expected.as_ref());
            assert_eq!(alg.verify(&key, &data, expected.as_ref()), Ok(()));
            let tag = alg.sign(&key, &data);
            assert!(ring::hmac::verify(&ring_key, &data, &tag).is_ok());
        }
    }
}

#[test]
fn verify_rejects_wrong_tags() {
    // Negative tests: every single-bit flip in the tag, a changed message, a
    // different key, and truncated / extended / empty tags must all fail.
    let key = b"rock hmac negative tests";
    let data = b"authenticated message";
    for alg in ALL {
        let tag = alg.sign(key, data);
        assert_eq!(tag.len(), alg.output_len());
        for bit in 0..tag.len() * 8 {
            let mut bad = tag.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(alg.verify(key, data, &bad), Err(VerifyError));
        }
        assert_eq!(
            alg.verify(key, b"authenticated messagf", &tag),
            Err(VerifyError)
        );
        assert_eq!(
            alg.verify(b"rock hmac negative testz", data, &tag),
            Err(VerifyError)
        );
        assert_eq!(
            alg.verify(key, data, &tag[..tag.len() - 1]),
            Err(VerifyError)
        );
        assert_eq!(alg.verify(key, data, &tag[..16]), Err(VerifyError));
        assert_eq!(alg.verify(key, data, &[]), Err(VerifyError));
        let mut extended = tag.clone();
        extended.push(0);
        assert_eq!(alg.verify(key, data, &extended), Err(VerifyError));
    }
}

#[test]
fn empty_key_equals_zero_block_key() {
    // RFC 2104 zero-pads short keys, so an empty key and a block of zeros
    // are the same key. HKDF depends on this for an absent salt.
    for alg in ALL {
        assert_eq!(alg.sign(&[], b"x"), alg.sign(&[0u8; 32], b"x"));
    }
}

#[test]
fn key_is_reusable_and_cloneable() {
    // A precomputed key authenticates many messages; a clone behaves
    // identically.
    let key = Key::<Sha256>::new(b"k");
    let clone = key.clone();
    let first = sign(&key, b"one");
    let second = sign(&key, b"two");
    assert_ne!(first.as_bytes(), second.as_bytes());
    assert_eq!(sign(&clone, b"one").as_bytes(), first.as_bytes());
}
