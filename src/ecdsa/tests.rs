use std::{vec, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data, records, wycheproof_cases};
use ring::signature::{self as ring_sig, KeyPair};

/// The rock and ring algorithms for one (curve, digest, format).
fn algorithms(
    curve: &str,
    digest: &str,
    fixed: bool,
) -> (
    &'static VerificationAlgorithm,
    &'static ring_sig::EcdsaVerificationAlgorithm,
) {
    match (curve, digest, fixed) {
        ("P-256", "SHA256", true) => (&ECDSA_P256_SHA256_FIXED, &ring_sig::ECDSA_P256_SHA256_FIXED),
        ("P-256", "SHA256", false) => (&ECDSA_P256_SHA256_ASN1, &ring_sig::ECDSA_P256_SHA256_ASN1),
        ("P-256", "SHA384", false) => (&ECDSA_P256_SHA384_ASN1, &ring_sig::ECDSA_P256_SHA384_ASN1),
        ("P-384", "SHA384", true) => (&ECDSA_P384_SHA384_FIXED, &ring_sig::ECDSA_P384_SHA384_FIXED),
        ("P-384", "SHA384", false) => (&ECDSA_P384_SHA384_ASN1, &ring_sig::ECDSA_P384_SHA384_ASN1),
        ("P-384", "SHA256", false) => (&ECDSA_P384_SHA256_ASN1, &ring_sig::ECDSA_P384_SHA256_ASN1),
        _ => panic!("no ring algorithm for {curve} {digest} fixed={fixed}"),
    }
}

/// Verifies with both libraries and asserts they agree; returns the outcome.
fn verify_both(
    rock: &VerificationAlgorithm,
    ring: &'static ring_sig::EcdsaVerificationAlgorithm,
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
) -> bool {
    let rock_ok = rock.verify(public_key, message, signature).is_ok();
    let ring_ok = ring_sig::UnparsedPublicKey::new(ring, public_key)
        .verify(message, signature)
        .is_ok();
    assert_eq!(
        rock_ok, ring_ok,
        "rock and ring disagree on {signature:02x?}"
    );
    rock_ok
}

fn check_ring_file(file: &str, fixed: bool, expected: usize) {
    // ring's ecdsa_verify_{fixed,asn1}_tests.txt: short-s padding, Maxwell's
    // r + n < p trick (r close to p - n), and NIST message/r/s/Q tamper
    // cases for every curve/digest pair ring supports.
    let text = read_data(file);
    let mut count = 0;
    for record in records(&text) {
        let (rock, ring) = algorithms(
            record.get("Curve").unwrap(),
            record.get("Digest").unwrap(),
            fixed,
        );
        let valid = record.get("Result").unwrap().starts_with('P');
        let outcome = verify_both(
            rock,
            ring,
            &record.bytes("Q"),
            &record.bytes("Msg"),
            &record.bytes("Sig"),
        );
        assert_eq!(outcome, valid, "record {count} of {file}");
        count += 1;
    }
    assert_eq!(count, expected);
}

#[test]
fn ring_verify_fixed_vectors() {
    check_ring_file("ecdsa_verify_fixed_tests.txt", true, 26);
}

#[test]
fn ring_verify_asn1_vectors() {
    check_ring_file("ecdsa_verify_asn1_tests.txt", false, 90);
}

fn check_wycheproof(file: &str, curve: &str, digest: &str, fixed: bool, expected: usize) {
    // Wycheproof ECDSA verification vectors (C2SP testvectors_v1,
    // Apache-2.0): BER/DER malleability, r and s out of range, edge-case
    // public keys, Shamir-trick intermediate identities, arithmetic edge
    // cases. Valid must verify, invalid must fail, and every outcome must
    // equal ring's.
    let cases = wycheproof_cases(&read_data(file), &["uncompressed"], &["msg", "sig"]);
    assert_eq!(cases.len(), expected);
    let (rock, ring) = algorithms(curve, digest, fixed);
    for case in &cases {
        let id = case.get("tcId").unwrap();
        let outcome = verify_both(
            rock,
            ring,
            &case.bytes("uncompressed"),
            &case.bytes("msg"),
            &case.bytes("sig"),
        );
        match case.get("result").unwrap() {
            "valid" => assert!(outcome, "{file} tcId {id}"),
            "invalid" => assert!(!outcome, "{file} tcId {id}"),
            _ => {}
        }
    }
}

#[test]
fn wycheproof_p256_sha256_asn1() {
    check_wycheproof(
        "ecdsa_secp256r1_sha256_test.json",
        "P-256",
        "SHA256",
        false,
        484,
    );
}

#[test]
fn wycheproof_p256_sha256_p1363() {
    check_wycheproof(
        "ecdsa_secp256r1_sha256_p1363_test.json",
        "P-256",
        "SHA256",
        true,
        262,
    );
}

#[test]
fn wycheproof_p384_sha384_asn1() {
    check_wycheproof(
        "ecdsa_secp384r1_sha384_test.json",
        "P-384",
        "SHA384",
        false,
        504,
    );
}

#[test]
fn wycheproof_p384_sha384_p1363() {
    check_wycheproof(
        "ecdsa_secp384r1_sha384_p1363_test.json",
        "P-384",
        "SHA384",
        true,
        280,
    );
}

/// rock signing algorithm, rock verification algorithm and ring
/// verification algorithm for each supported combination and format.
fn signing_matrix() -> Vec<(
    &'static SigningAlgorithm,
    &'static VerificationAlgorithm,
    &'static ring_sig::EcdsaVerificationAlgorithm,
)> {
    vec![
        (
            &ECDSA_P256_SHA256_FIXED_SIGNING,
            &ECDSA_P256_SHA256_FIXED,
            &ring_sig::ECDSA_P256_SHA256_FIXED,
        ),
        (
            &ECDSA_P256_SHA256_ASN1_SIGNING,
            &ECDSA_P256_SHA256_ASN1,
            &ring_sig::ECDSA_P256_SHA256_ASN1,
        ),
        (
            &ECDSA_P256_SHA384_ASN1_SIGNING,
            &ECDSA_P256_SHA384_ASN1,
            &ring_sig::ECDSA_P256_SHA384_ASN1,
        ),
        (
            &ECDSA_P384_SHA384_FIXED_SIGNING,
            &ECDSA_P384_SHA384_FIXED,
            &ring_sig::ECDSA_P384_SHA384_FIXED,
        ),
        (
            &ECDSA_P384_SHA384_ASN1_SIGNING,
            &ECDSA_P384_SHA384_ASN1,
            &ring_sig::ECDSA_P384_SHA384_ASN1,
        ),
        (
            &ECDSA_P384_SHA256_ASN1_SIGNING,
            &ECDSA_P384_SHA256_ASN1,
            &ring_sig::ECDSA_P384_SHA256_ASN1,
        ),
    ]
}

#[test]
fn rfc6979_vectors() {
    // RFC 6979 A.2.5 / A.2.6: public key derivation and exact deterministic
    // signatures, including the truncated (P-256 / SHA-384) and short
    // (P-384 / SHA-256, two DRBG blocks per candidate) digest cases. Every
    // signature also verifies under rock and ring in both formats.
    let text = read_data("rfc6979_ecdsa_tests.txt");
    let mut count = 0;
    for record in records(&text) {
        let curve = record.get("Curve").unwrap();
        let digest = record.get("Digest").unwrap();
        let fixed_alg = match (curve, digest) {
            ("P-256", "SHA256") => &ECDSA_P256_SHA256_FIXED_SIGNING,
            ("P-256", "SHA384") => &ECDSA_P256_SHA384_FIXED_SIGNING,
            ("P-384", "SHA256") => &ECDSA_P384_SHA256_FIXED_SIGNING,
            ("P-384", "SHA384") => &ECDSA_P384_SHA384_FIXED_SIGNING,
            _ => unreachable!(),
        };
        let key = SigningKey::from_private_key(fixed_alg, &record.bytes("X")).unwrap();
        let mut public = vec![0x04];
        public.extend(record.bytes("Ux"));
        public.extend(record.bytes("Uy"));
        assert_eq!(key.public_key(), &public[..]);
        let message = record.bytes("Msg");
        let mut expected = record.bytes("R");
        expected.extend(record.bytes("S"));
        let signature = key.sign(&message);
        assert_eq!(signature.as_bytes(), &expected[..], "{curve} {digest}");

        let (rock, ring) = algorithms(curve, digest, false);
        let asn1_alg = match (curve, digest) {
            ("P-256", "SHA256") => &ECDSA_P256_SHA256_ASN1_SIGNING,
            ("P-256", "SHA384") => &ECDSA_P256_SHA384_ASN1_SIGNING,
            ("P-384", "SHA256") => &ECDSA_P384_SHA256_ASN1_SIGNING,
            _ => &ECDSA_P384_SHA384_ASN1_SIGNING,
        };
        let der = SigningKey::from_private_key(asn1_alg, &record.bytes("X"))
            .unwrap()
            .sign(&message);
        assert!(verify_both(rock, ring, &public, &message, der.as_bytes()));
        count += 1;
    }
    assert_eq!(count, 8);
}

#[test]
fn rock_signatures_verify_under_ring_and_tampering_fails() {
    let mut rng = TestRng::new(0x5349_474e);
    for (signing, verification, ring) in signing_matrix() {
        let len = signing.curve.scalar_len();
        for _ in 0..4 {
            let key = loop {
                if let Ok(key) = SigningKey::from_private_key(signing, &rng.bytes(len)) {
                    break key;
                }
            };
            let message = rng.bytes_below(200);
            let signature = key.sign(&message);
            // Deterministic: signing again gives the same bytes.
            assert_eq!(key.sign(&message), signature);
            let public = key.public_key().to_vec();
            assert!(verify_both(
                verification,
                ring,
                &public,
                &message,
                signature.as_bytes()
            ));

            // Tampered message, signature byte and public key must fail.
            let mut bad_message = message.clone();
            bad_message.push(0);
            assert!(!verify_both(
                verification,
                ring,
                &public,
                &bad_message,
                signature.as_bytes()
            ));
            let sig = signature.as_bytes();
            let mut bad_sig = sig.to_vec();
            let index = rng.below(bad_sig.len());
            bad_sig[index] ^= 1 << rng.below(8);
            assert!(!verify_both(
                verification,
                ring,
                &public,
                &message,
                &bad_sig
            ));
            let mut bad_public = public.clone();
            bad_public[1 + rng.below(2 * len)] ^= 0x10;
            assert!(!verify_both(verification, ring, &bad_public, &message, sig));
        }
    }
}

#[test]
fn ring_signatures_verify_under_rock() {
    // ring signs (randomized nonces); rock must accept, and reject after
    // tampering. ring signs only P-256/SHA-256 and P-384/SHA-384.
    let system_rng = ring::rand::SystemRandom::new();
    let cases: [(
        &'static ring_sig::EcdsaSigningAlgorithm,
        &VerificationAlgorithm,
    ); 4] = [
        (
            &ring_sig::ECDSA_P256_SHA256_FIXED_SIGNING,
            &ECDSA_P256_SHA256_FIXED,
        ),
        (
            &ring_sig::ECDSA_P256_SHA256_ASN1_SIGNING,
            &ECDSA_P256_SHA256_ASN1,
        ),
        (
            &ring_sig::ECDSA_P384_SHA384_FIXED_SIGNING,
            &ECDSA_P384_SHA384_FIXED,
        ),
        (
            &ring_sig::ECDSA_P384_SHA384_ASN1_SIGNING,
            &ECDSA_P384_SHA384_ASN1,
        ),
    ];
    let mut rng = TestRng::new(0x7269_6e67);
    for (ring_alg, rock_alg) in cases {
        let pkcs8 = ring_sig::EcdsaKeyPair::generate_pkcs8(ring_alg, &system_rng).unwrap();
        let pair =
            ring_sig::EcdsaKeyPair::from_pkcs8(ring_alg, pkcs8.as_ref(), &system_rng).unwrap();
        let public = pair.public_key().as_ref().to_vec();
        for _ in 0..8 {
            let message = rng.bytes_below(300);
            let signature = pair.sign(&system_rng, &message).unwrap();
            assert_eq!(
                rock_alg.verify(&public, &message, signature.as_ref()),
                Ok(())
            );
            let mut bad = signature.as_ref().to_vec();
            let last = bad.len() - 1;
            bad[last] ^= 0x01;
            assert_eq!(
                rock_alg.verify(&public, &message, &bad),
                Err(Error::InvalidSignature)
            );
        }
    }
}

#[test]
fn strict_der_rules() {
    // Hand-made encodings around one valid P-256 / SHA-256 signature. Each
    // variant breaks one DER rule ring enforces; ring and rock must both
    // reject, and the original must pass.
    let key = SigningKey::from_private_key(&ECDSA_P256_SHA256_ASN1_SIGNING, &[0x5a; 32]).unwrap();
    let message = b"strict der";
    let good = key.sign(message).as_bytes().to_vec();
    let public = key.public_key().to_vec();
    let (rock, ring) = algorithms("P-256", "SHA256", false);
    assert!(verify_both(rock, ring, &public, message, &good));

    let (r, s) = parse_signature(Format::Asn1, &good, 32).unwrap();
    let int = |prefix: &[u8], value: &[u8]| {
        let mut out = vec![0x02, (prefix.len() + value.len()) as u8];
        out.extend_from_slice(prefix);
        out.extend_from_slice(value);
        out
    };
    let seq = |body: &[u8]| {
        let mut out = vec![0x30, body.len() as u8];
        out.extend_from_slice(body);
        out
    };
    let minimal = |value: &[u8]| {
        let start = value.iter().position(|&b| b != 0).unwrap();
        let magnitude = value[start..].to_vec();
        if magnitude[0] & 0x80 != 0 {
            let mut padded = vec![0];
            padded.extend(magnitude);
            padded
        } else {
            magnitude
        }
    };
    let (r_min, s_min) = (minimal(&r[..32]), minimal(&s[..32]));
    let body = [int(&[], &r_min), int(&[], &s_min)].concat();
    assert_eq!(seq(&body), good);

    // Negative s: sign bit set without the zero pad.
    let mut negative = s_min.clone();
    if negative[0] == 0 {
        negative.remove(0);
    }
    negative[0] |= 0x80;
    let n = hex("00ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
    let variants: Vec<Vec<u8>> = vec![
        // Trailing byte after the sequence, and inside it.
        [good.clone(), vec![0]].concat(),
        seq(&[body.clone(), vec![0x05, 0x00]].concat()),
        // Non-minimal long-form sequence length (0x81 with a length < 128).
        [vec![0x30, 0x81, body.len() as u8], body.clone()].concat(),
        // Extra leading zero on r.
        seq(&[int(&[0], &r_min), int(&[], &s_min)].concat()),
        // Negative s, r = 0, s = n.
        seq(&[int(&[], &r_min), int(&[], &negative)].concat()),
        seq(&[int(&[], &[0]), int(&[], &s_min)].concat()),
        seq(&[int(&[], &r_min), int(&[], &n)].concat()),
        // Empty integer, wrong outer tag, wrong inner tag, truncation.
        seq(&[vec![0x02, 0x00], int(&[], &s_min)].concat()),
        [vec![0x31], good[1..].to_vec()].concat(),
        seq(&[vec![0x03], int(&[], &r_min)[1..].to_vec(), int(&[], &s_min)].concat()),
        good[..good.len() - 1].to_vec(),
        // r and s swapped: a valid encoding of a wrong signature.
        seq(&[int(&[], &s_min), int(&[], &r_min)].concat()),
        // A 33-byte magnitude (too long for P-256) even though minimal.
        seq(&[int(&[], &[1; 33]), int(&[], &s_min)].concat()),
    ];
    for variant in &variants {
        assert!(
            !verify_both(rock, ring, &public, message, variant),
            "{variant:02x?}"
        );
    }
}

#[test]
fn fixed_signature_rules() {
    let key = SigningKey::from_private_key(&ECDSA_P384_SHA384_FIXED_SIGNING, &[0x5a; 48]).unwrap();
    let message = b"fixed";
    let good = key.sign(message).as_bytes().to_vec();
    let public = key.public_key().to_vec();
    let (rock, ring) = algorithms("P-384", "SHA384", true);
    assert!(verify_both(rock, ring, &public, message, &good));
    // Wrong total length, r = 0, s = 0, s = n.
    let n = hex(
        "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973",
    );
    let variants = [
        good[..95].to_vec(),
        [good.clone(), vec![0]].concat(),
        [vec![0; 48], good[48..].to_vec()].concat(),
        [good[..48].to_vec(), vec![0; 48]].concat(),
        [good[..48].to_vec(), n.clone()].concat(),
        [n, good[48..].to_vec()].concat(),
    ];
    for variant in &variants {
        assert!(!verify_both(rock, ring, &public, message, variant));
    }
}

#[test]
fn invalid_keys_are_reported() {
    let key = SigningKey::from_private_key(&ECDSA_P256_SHA256_FIXED_SIGNING, &[7; 32]).unwrap();
    let signature = key.sign(b"m");
    let mut bad_public = key.public_key().to_vec();
    bad_public[0] = 0x02;
    assert_eq!(
        ECDSA_P256_SHA256_FIXED.verify(&bad_public, b"m", signature.as_bytes()),
        Err(Error::InvalidPublicKey)
    );
    // P-384 key with a P-256 algorithm.
    let p384 = SigningKey::from_private_key(&ECDSA_P384_SHA384_FIXED_SIGNING, &[7; 48]).unwrap();
    assert_eq!(
        ECDSA_P256_SHA256_FIXED.verify(p384.public_key(), b"m", signature.as_bytes()),
        Err(Error::InvalidPublicKey)
    );
    let n = hex("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
    for bad in [vec![0u8; 32], n, vec![0xff; 32], vec![1; 31], vec![1; 33]] {
        assert!(matches!(
            SigningKey::from_private_key(&ECDSA_P256_SHA256_FIXED_SIGNING, &bad),
            Err(Error::InvalidPrivateKey)
        ));
    }
}

#[test]
fn der_signatures_have_expected_lengths() {
    // MAX_SIGNATURE_LEN bounds every DER signature; fixed ones are exactly
    // 2 * scalar length.
    let mut rng = TestRng::new(0xde4);
    for (signing, _, _) in signing_matrix() {
        let len = signing.curve.scalar_len();
        let key = SigningKey::from_private_key(signing, &[0x42; 48][..len]).unwrap();
        for _ in 0..4 {
            let sig = key.sign(&rng.bytes(16));
            match signing.format {
                Format::Fixed => assert_eq!(sig.as_bytes().len(), 2 * len),
                Format::Asn1 => assert!(sig.as_bytes().len() <= MAX_SIGNATURE_LEN),
            }
        }
    }
}
