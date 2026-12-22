use std::{vec, vec::Vec};

use super::*;
use crate::sha2::{Sha256, Sha384, Sha512};
use crate::test_util::{TestRng, read_data, records};

/// ring::hkdf requires a `KeyType` to state the output length.
struct OutputLen(usize);

impl ring::hkdf::KeyType for OutputLen {
    fn len(&self) -> usize {
        self.0
    }
}

fn ring_expand(
    algorithm: ring::hkdf::Algorithm,
    salt: &[u8],
    ikm: &[u8],
    info: &[&[u8]],
    len: usize,
) -> Option<Vec<u8>> {
    let prk = ring::hkdf::Salt::new(algorithm, salt).extract(ikm);
    let okm = prk.expand(info, OutputLen(len)).ok()?;
    let mut out = vec![0u8; len];
    okm.fill(&mut out).ok()?;
    Some(out)
}

fn rock_expand<H: Hash>(
    salt: &[u8],
    ikm: &[u8],
    info: &[&[u8]],
    len: usize,
) -> Result<Vec<u8>, OutputTooLong> {
    let mut out = vec![0u8; len];
    extract::<H>(salt, ikm).expand(info, &mut out)?;
    Ok(out)
}

#[test]
fn rfc_5869_sha256_vectors() {
    // RFC 5869 Appendix A.1-A.3 (SHA-256) plus ring's variants with
    // zero-length and hash-length outputs. The PRK is checked through HMAC
    // directly, because `Prk` deliberately does not expose its bytes.
    let mut count = 0;
    for record in records(&read_data("hkdf_tests.txt")) {
        assert_eq!(record.get("Hash"), Some("SHA256"));
        let ikm = record.bytes("IKM");
        let salt = record.bytes("salt");
        let info = record.bytes("info");
        let prk = record.bytes("PRK");
        let okm = record.bytes("OKM");

        let computed_prk = hmac::sign(&hmac::Key::<Sha256>::new(&salt), &ikm);
        assert_eq!(computed_prk.as_bytes(), &prk[..]);

        assert_eq!(
            rock_expand::<Sha256>(&salt, &ikm, &[info.as_slice()], okm.len()),
            Ok(okm.clone())
        );

        // Expanding from the published PRK must agree with extract+expand.
        let mut out = vec![0u8; okm.len()];
        Prk::<Sha256>::from_secret(&prk)
            .expand(&[info.as_slice()], &mut out)
            .unwrap();
        assert_eq!(out, okm);
        count += 1;
    }
    assert!(count >= 5);
}

#[test]
fn ring_oracle_random_inputs() {
    // Differential test against ring::hkdf for all three hashes with random
    // salt/IKM/info (including empty), split info slices, and output lengths
    // that are not multiples of HashLen.
    let mut rng = TestRng::new(0x686b_6466_6f72_6163);
    for _ in 0..150 {
        let salt = rng.bytes_below(150);
        let ikm = rng.bytes_below(150);
        let info = rng.bytes_below(100);
        let split = rng.below(info.len() + 1);
        let info_parts: [&[u8]; 2] = [&info[..split], &info[split..]];
        let len = rng.below(600);

        assert_eq!(
            rock_expand::<Sha256>(&salt, &ikm, &info_parts, len).ok(),
            ring_expand(ring::hkdf::HKDF_SHA256, &salt, &ikm, &info_parts, len)
        );
        assert_eq!(
            rock_expand::<Sha384>(&salt, &ikm, &info_parts, len).ok(),
            ring_expand(ring::hkdf::HKDF_SHA384, &salt, &ikm, &info_parts, len)
        );
        assert_eq!(
            rock_expand::<Sha512>(&salt, &ikm, &info_parts, len).ok(),
            ring_expand(ring::hkdf::HKDF_SHA512, &salt, &ikm, &info_parts, len)
        );
    }
}

#[test]
fn expand_limit_is_255_hash_lengths() {
    // RFC 5869 §2.3: L <= 255 * HashLen. The maximum is accepted and agrees
    // with ring; one byte more is rejected with a typed error, matching
    // ring's refusal, and the output buffer is left untouched.
    fn check<H: Hash>(algorithm: ring::hkdf::Algorithm) {
        let max = 255 * H::OUTPUT_LEN;
        assert_eq!(Prk::<H>::max_output_len(), max);
        let at_max = rock_expand::<H>(b"salt", b"ikm", &[b"info".as_slice()], max).unwrap();
        assert_eq!(
            Some(at_max),
            ring_expand(algorithm, b"salt", b"ikm", &[b"info".as_slice()], max)
        );

        let mut over = vec![0xa5u8; max + 1];
        let prk = extract::<H>(b"salt", b"ikm");
        assert_eq!(
            prk.expand(&[b"info".as_slice()], &mut over),
            Err(OutputTooLong {
                requested: max + 1,
                max
            })
        );
        assert!(over.iter().all(|&byte| byte == 0xa5));
        assert_eq!(
            ring_expand(algorithm, b"salt", b"ikm", &[b"info".as_slice()], max + 1),
            None
        );
    }
    check::<Sha256>(ring::hkdf::HKDF_SHA256);
    check::<Sha384>(ring::hkdf::HKDF_SHA384);
    check::<Sha512>(ring::hkdf::HKDF_SHA512);
}

#[test]
fn empty_salt_equals_zero_salt_and_outputs_are_prefixes() {
    // RFC 5869: an absent salt is HashLen zeros. Also, HKDF output for a
    // shorter L is a prefix of a longer L with the same inputs.
    let empty = rock_expand::<Sha384>(b"", b"ikm", &[b"ctx".as_slice()], 100).unwrap();
    let zeros = rock_expand::<Sha384>(&[0u8; 48], b"ikm", &[b"ctx".as_slice()], 100).unwrap();
    assert_eq!(empty, zeros);
    let short = rock_expand::<Sha384>(b"", b"ikm", &[b"ctx".as_slice()], 33).unwrap();
    assert_eq!(&empty[..33], &short[..]);
    assert_eq!(
        rock_expand::<Sha384>(b"", b"ikm", &[b"ctx".as_slice()], 0),
        Ok(vec![])
    );
}

#[test]
fn different_info_or_ikm_changes_output() {
    // Negative checks: domain separation through `info` and sensitivity to
    // the IKM.
    let base = rock_expand::<Sha256>(b"s", b"ikm", &[b"a".as_slice()], 42).unwrap();
    assert_ne!(
        base,
        rock_expand::<Sha256>(b"s", b"ikm", &[b"b".as_slice()], 42).unwrap()
    );
    assert_ne!(
        base,
        rock_expand::<Sha256>(b"s", b"ikn", &[b"a".as_slice()], 42).unwrap()
    );
    assert_ne!(
        base,
        rock_expand::<Sha256>(b"t", b"ikm", &[b"a".as_slice()], 42).unwrap()
    );
}

#[test]
fn rfc_5869_sha1() {
    // RFC 5869, test case 4.
    let hex = crate::test_util::hex;
    let prk = super::extract::<crate::sha1::Sha1>(&hex("000102030405060708090a0b0c"), &[0x0b; 11]);
    let mut okm = [0; 42];
    prk.expand(&[&hex("f0f1f2f3f4f5f6f7f8f9")], &mut okm)
        .unwrap();
    assert_eq!(
        okm.to_vec(),
        hex("085a01ea1b10f36933068b56efa5ad81a4f14b822f5b091568a9cdd4f155fda2c22e422478d305f3f896")
    );
}
