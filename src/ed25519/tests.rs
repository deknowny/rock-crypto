use std::{string::String, string::ToString, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data, records};

use ring::signature::{self as ring_sig, KeyPair};

fn ring_verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    ring_sig::UnparsedPublicKey::new(&ring_sig::ED25519, public_key)
        .verify(message, signature)
        .is_ok()
}

fn check_sign(seed: &[u8], public: &[u8], message: &[u8], signature: &[u8]) {
    let key = SigningKey::from_seed_slice(seed).unwrap();
    assert_eq!(key.public_key().as_bytes().as_slice(), public);
    let sig = key.sign(message);
    assert_eq!(sig.as_bytes().as_slice(), signature);
    assert_eq!(key.public_key().verify(message, &sig), Ok(()));
}

#[test]
fn rfc8032_section_7_1_vectors() {
    // RFC 8032 §7.1 TEST 1-3 (empty, 1-byte and 2-byte messages); TEST 1024
    // and TEST SHA(abc) are in ring's ed25519_tests.txt below.
    check_sign(
        &hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
        &hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
        b"",
        &hex(concat!(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )),
    );
    check_sign(
        &hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
        &hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
        &hex("72"),
        &hex(concat!(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da",
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        )),
    );
    check_sign(
        &hex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
        &hex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
        &hex("af82"),
        &hex(concat!(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac",
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        )),
    );
}

#[test]
fn ring_ed25519_tests_file() {
    // ring tests/ed25519_tests.txt: djb's sign.input set (messages of
    // length 0..1023) plus the remaining RFC 8032 vectors.
    let mut count = 0;
    for record in records(&read_data("ed25519_tests.txt")) {
        check_sign(
            &record.bytes("SEED"),
            &record.bytes("PUB"),
            &record.bytes("MESSAGE"),
            &record.bytes("SIG"),
        );
        count += 1;
    }
    assert_eq!(count, 514);
}

#[test]
fn ring_ed25519_verify_tests_file() {
    // ring tests/ed25519_verify_tests.txt: BoringSSL malleability cases
    // (S + L must fail) and S values close to L.
    let mut count = 0;
    for record in records(&read_data("ed25519_verify_tests.txt")) {
        let public = record.bytes("PUB");
        let message = record.bytes("MESSAGE");
        let sig = record.bytes("SIG");
        let expected = match record.get("Result").unwrap() {
            "P" => true,
            "F" => false,
            other => panic!("Result {other}"),
        };
        assert_eq!(verify(&public, &message, &sig).is_ok(), expected);
        assert_eq!(ring_verify(&public, &message, &sig), expected);
        count += 1;
    }
    assert_eq!(count, 5);
}

/// One Wycheproof EdDSA verify case.
struct EddsaCase {
    id: String,
    public: String,
    message: String,
    signature: String,
    result: String,
}

/// Line-oriented reader for the pretty-printed Wycheproof JSON: `pk` is set
/// per test group, `result` ends a test object.
fn eddsa_cases(text: &str) -> Vec<EddsaCase> {
    let mut cases = Vec::new();
    let mut public = String::new();
    let (mut id, mut message, mut signature) = (String::new(), String::new(), String::new());
    for line in text.lines() {
        let line = line.trim().trim_end_matches(',');
        let Some((name, value)) = line.split_once("\": ") else {
            continue;
        };
        let name = name.trim_start_matches('"');
        let value = value.trim_matches('"').to_string();
        match name {
            "pk" => public = value,
            "tcId" => id = value,
            "msg" => message = value,
            "sig" => signature = value,
            "result" => cases.push(EddsaCase {
                id: id.clone(),
                public: public.clone(),
                message: message.clone(),
                signature: signature.clone(),
                result: value,
            }),
            _ => {}
        }
    }
    cases
}

#[test]
fn wycheproof_vectors() {
    // Wycheproof ed25519_test.json (C2SP/wycheproof testvectors_v1,
    // Apache-2.0): malleated S, truncated/extended signatures, small-order
    // and non-canonical points. Valid cases must verify, invalid cases must
    // fail, and every case (including "acceptable" ones, where policies may
    // differ) must agree with ring.
    let cases = eddsa_cases(&read_data("wycheproof_ed25519_test.json"));
    assert_eq!(cases.len(), 210);
    let (mut valid, mut invalid, mut acceptable) = (0, 0, 0);
    for case in &cases {
        let public = hex(&case.public);
        let message = hex(&case.message);
        let sig = hex(&case.signature);
        let ours = verify(&public, &message, &sig).is_ok();
        assert_eq!(
            ours,
            ring_verify(&public, &message, &sig),
            "tcId {}",
            case.id
        );
        match case.result.as_str() {
            "valid" => {
                assert!(ours, "tcId {}", case.id);
                valid += 1;
            }
            "invalid" => {
                assert!(!ours, "tcId {}", case.id);
                invalid += 1;
            }
            "acceptable" => acceptable += 1,
            other => panic!("tcId {}: result {other}", case.id),
        }
    }
    assert_eq!((valid, invalid, acceptable), (117, 64, 29));
}

#[test]
fn ring_oracle_sign_and_verify() {
    // Same seed -> same public key and byte-identical signature as
    // ring::signature::Ed25519KeyPair; each side verifies the other's
    // signatures.
    let mut rng = TestRng::new(0xed_5eed);
    for _ in 0..100 {
        let mut seed = [0u8; 32];
        rng.fill(&mut seed);
        let message = rng.bytes_below(300);
        let ring_key = ring_sig::Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let key = SigningKey::from_seed(&seed);
        assert_eq!(
            key.public_key().as_bytes().as_slice(),
            ring_key.public_key().as_ref()
        );
        let ours = key.sign(&message);
        let theirs = ring_key.sign(&message);
        assert_eq!(ours.as_bytes().as_slice(), theirs.as_ref());
        assert!(ring_verify(
            key.public_key().as_bytes(),
            &message,
            ours.as_bytes()
        ));
        assert_eq!(
            verify(ring_key.public_key().as_ref(), &message, theirs.as_ref()),
            Ok(())
        );
    }
}

#[test]
fn tampering_is_rejected() {
    // Every single-bit flip of the signature, the public key and the message
    // must fail, and ring must agree on each outcome (some public-key flips
    // land on bit 255 or yield non-canonical y; ring's decoding rules decide).
    let key = SigningKey::from_seed(&[0x5a; 32]);
    let public = *key.public_key().as_bytes();
    let message = b"tamper test message".to_vec();
    let sig = *key.sign(&message).as_bytes();
    assert_eq!(verify(&public, &message, &sig), Ok(()));

    for bit in 0..SIGNATURE_LEN * 8 {
        let mut bad = sig;
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_eq!(
            verify(&public, &message, &bad),
            Err(Error::InvalidSignature),
            "sig bit {bit}"
        );
        assert!(!ring_verify(&public, &message, &bad));
    }
    for bit in 0..PUBLIC_KEY_LEN * 8 {
        let mut bad = public;
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(verify(&bad, &message, &sig).is_err(), "key bit {bit}");
        assert!(!ring_verify(&bad, &message, &sig));
    }
    for bit in 0..message.len() * 8 {
        let mut bad = message.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(verify(&public, &bad, &sig).is_err(), "msg bit {bit}");
    }
    // Truncated, extended and empty inputs.
    assert!(verify(&public, &message[..message.len() - 1], &sig).is_err());
    let mut longer = message.clone();
    longer.push(0);
    assert!(verify(&public, &longer, &sig).is_err());
    assert!(verify(&public, &message, &sig[..63]).is_err());
    assert!(verify(&public[..31], &message, &sig).is_err());
    let mut sig_long = sig.to_vec();
    sig_long.push(0);
    assert!(verify(&public, &message, &sig_long).is_err());
    assert!(verify(&public, &message, &[0u8; 64]).is_err());
    // A different key's valid signature does not verify.
    let other = SigningKey::from_seed(&[0x5b; 32]);
    assert!(
        other
            .public_key()
            .verify(&message, &Signature::from_bytes(sig))
            .is_err()
    );
}

#[test]
#[allow(clippy::needless_range_loop)]
fn non_canonical_s_and_encodings_match_ring() {
    let key = SigningKey::from_seed(&[0x11; 32]);
    let public = *key.public_key().as_bytes();
    let message = b"malleability";
    let sig = *key.sign(message).as_bytes();

    // S + L: same group element, rejected because S >= L.
    let l = hex("edd3f55c1a631258d69cf7a2def9de1400000000000000000000000000000010");
    let mut malleated = sig;
    let mut carry = 0u16;
    for i in 0..32 {
        let v = malleated[32 + i] as u16 + l[i] as u16 + carry;
        malleated[32 + i] = v as u8;
        carry = v >> 8;
    }
    assert_eq!(carry, 0);
    assert!(verify(&public, message, &malleated).is_err());
    assert!(!ring_verify(&public, message, &malleated));

    // Public key A = identity (small order): [S]B - [k]A = [S]B, so
    // R = encode(S B) verifies for any message. ring accepts A's canonical
    // encoding, the non-canonical y = 1 + p, and x = "-0"; so must we.
    let s = {
        let mut s = [0u8; 32];
        s[0] = 7;
        s
    };
    let r = edwards::mul_base(&s).encode();
    let mut identity_sig = [0u8; 64];
    identity_sig[..32].copy_from_slice(&r);
    identity_sig[32..].copy_from_slice(&s);
    let mut identity = [0u8; 32];
    identity[0] = 1;
    let mut identity_non_canonical = [0xffu8; 32];
    identity_non_canonical[0] = 0xee;
    identity_non_canonical[31] = 0x7f;
    let mut identity_negative_zero = identity;
    identity_negative_zero[31] |= 0x80;
    for public in [identity, identity_non_canonical, identity_negative_zero] {
        let ours = verify(&public, message, &identity_sig).is_ok();
        assert!(ours);
        assert_eq!(ours, ring_verify(&public, message, &identity_sig));
    }
    // R must be byte-identical to the canonical encoding: with A = identity
    // and S = 0 the recomputed R is the identity; its canonical encoding
    // verifies, while the aliases y = 1 + p and x = "-0" are rejected, as in
    // ring. (Aliases y + p exist only for y < 19.)
    let mut zero_sig = [0u8; 64];
    zero_sig[0] = 1; // R = encode(identity), S = 0
    assert!(verify(&identity, message, &zero_sig).is_ok());
    assert!(ring_verify(&identity, message, &zero_sig));
    let mut alias_sig = zero_sig;
    alias_sig[..32].copy_from_slice(&identity_non_canonical);
    assert!(verify(&identity, message, &alias_sig).is_err());
    assert!(!ring_verify(&identity, message, &alias_sig));
    let mut negative_zero_sig = zero_sig;
    negative_zero_sig[31] |= 0x80;
    assert!(verify(&identity, message, &negative_zero_sig).is_err());
    assert!(!ring_verify(&identity, message, &negative_zero_sig));
}

#[test]
fn slice_constructors_reject_wrong_lengths() {
    assert_eq!(
        SigningKey::from_seed_slice(&[0; 31]).err(),
        Some(Error::InvalidLength)
    );
    assert_eq!(
        PublicKey::from_slice(&[0; 33]).err(),
        Some(Error::InvalidLength)
    );
    assert_eq!(
        Signature::from_slice(&[0; 65]).err(),
        Some(Error::InvalidLength)
    );
    assert!(Signature::from_slice(&[0; 64]).is_ok());
}
