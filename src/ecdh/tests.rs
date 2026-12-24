use std::{vec, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data, records, wycheproof_cases};
use ring::agreement;

/// (private key, peer public key) -> shared secret.
type AgreeFn = fn(&[u8], &[u8]) -> Result<Vec<u8>, Error>;

/// Byte-level view of one curve's API so P-256 and P-384 share the tests.
struct Api {
    name: &'static str,
    len: usize,
    ring: &'static agreement::Algorithm,
    /// Private key bytes -> public key bytes.
    public: fn(&[u8]) -> Result<Vec<u8>, Error>,
    /// (private key, peer public key) -> shared secret.
    agree: AgreeFn,
    /// Peer public key validation alone.
    parse: fn(&[u8]) -> Result<(), Error>,
}

fn p256_api() -> Api {
    Api {
        name: "P-256",
        len: 32,
        ring: &agreement::ECDH_P256,
        public: |d| {
            Ok(p256::PrivateKey::from_slice(d)?
                .public_key()
                .as_bytes()
                .to_vec())
        },
        agree: |d, q| {
            let key = p256::PrivateKey::from_slice(d)?;
            let peer = p256::PublicKey::from_sec1(q)?;
            Ok(key.agree(&peer).as_bytes().to_vec())
        },
        parse: |q| p256::PublicKey::from_sec1(q).map(|_| ()),
    }
}

fn p384_api() -> Api {
    Api {
        name: "P-384",
        len: 48,
        ring: &agreement::ECDH_P384,
        public: |d| {
            Ok(p384::PrivateKey::from_slice(d)?
                .public_key()
                .as_bytes()
                .to_vec())
        },
        agree: |d, q| {
            let key = p384::PrivateKey::from_slice(d)?;
            let peer = p384::PublicKey::from_sec1(q)?;
            Ok(key.agree(&peer).as_bytes().to_vec())
        },
        parse: |q| p384::PublicKey::from_sec1(q).map(|_| ()),
    }
}

/// ring's agreement with a fixed private scalar (ring's test-only fixed
/// "random" source), or `None` if ring rejects the private key or the peer.
#[allow(deprecated)]
fn ring_agree(alg: &'static agreement::Algorithm, d: &[u8], peer: &[u8]) -> Option<Vec<u8>> {
    let rng = ring::test::rand::FixedSliceRandom { bytes: d };
    let key = agreement::EphemeralPrivateKey::generate(alg, &rng).ok()?;
    agreement::agree_ephemeral(
        key,
        &agreement::UnparsedPublicKey::new(alg, peer),
        |secret| secret.to_vec(),
    )
    .ok()
}

#[allow(deprecated)]
fn ring_public(alg: &'static agreement::Algorithm, d: &[u8]) -> Option<Vec<u8>> {
    let rng = ring::test::rand::FixedSliceRandom { bytes: d };
    let key = agreement::EphemeralPrivateKey::generate(alg, &rng).ok()?;
    Some(key.compute_public_key().ok()?.as_ref().to_vec())
}

/// Strips leading zeros (Wycheproof stores private keys as ASN.1 integer
/// magnitudes, sometimes with a sign byte or fewer bytes) and left-pads to
/// `len`.
fn fixed_width(bytes: &[u8], len: usize) -> Vec<u8> {
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    let magnitude = &bytes[start..];
    assert!(magnitude.len() <= len);
    let mut out = vec![0u8; len - magnitude.len()];
    out.extend_from_slice(magnitude);
    out
}

#[test]
fn ring_agreement_vectors() {
    // ring's agreement_tests.txt: RFC 5903 IKE vectors, NIST CAVP KAS ECC
    // CDH primitive vectors (25 per curve), malformed encodings (empty,
    // identity, lone tags, compressed and invalid tags) and NIST KAS
    // validity vectors whose peer key fails public-key validation.
    let text = read_data("agreement_tests.txt");
    let mut positive = [0usize; 2];
    let mut negative = [0usize; 2];
    for record in records(&text) {
        let (api, slot) = match record.get("Curve") {
            Some("P-256") => (p256_api(), 0),
            Some("P-384") => (p384_api(), 1),
            _ => continue, // X25519 is covered in crate::x25519.
        };
        let peer = record.bytes("PeerQ");
        if record.get("Error").is_some() {
            assert_eq!(
                (api.parse)(&peer),
                Err(Error::InvalidPublicKey),
                "{peer:02x?}"
            );
            assert!(ring_agree(api.ring, &vec![1; api.len], &peer).is_none());
            negative[slot] += 1;
        } else {
            let d = record.bytes("D");
            assert_eq!(
                (api.public)(&d).unwrap(),
                record.bytes("MyQ"),
                "{}",
                api.name
            );
            assert_eq!((api.agree)(&d, &peer).unwrap(), record.bytes("Output"));
            positive[slot] += 1;
        }
    }
    assert_eq!(positive, [26, 26]);
    assert_eq!(negative, [29, 25]);
}

fn check_wycheproof(api: &Api, file: &str, expected_cases: usize) {
    // Wycheproof ecdh_*_ecpoint_test.json (C2SP testvectors_v1,
    // Apache-2.0): edge-case shared secrets and scalars, CVE regressions,
    // invalid and compressed public points. Valid cases must produce the
    // expected secret, invalid ones must be rejected, and every outcome
    // (including the "acceptable" compressed point, which ring rejects) must
    // equal ring's.
    let cases = wycheproof_cases(&read_data(file), &[], &["public", "private", "shared"]);
    assert_eq!(cases.len(), expected_cases);
    for case in &cases {
        let id = case.get("tcId").unwrap();
        let d = fixed_width(&case.bytes("private"), api.len);
        let peer = case.bytes("public");
        let rock = (api.agree)(&d, &peer).ok();
        let ring = ring_agree(api.ring, &d, &peer);
        assert_eq!(rock, ring, "{} tcId {id}", api.name);
        match case.get("result").unwrap() {
            "valid" => assert_eq!(rock, Some(case.bytes("shared")), "tcId {id}"),
            "invalid" => assert!(rock.is_none(), "tcId {id}"),
            _ => {}
        }
    }
}

#[test]
fn wycheproof_p256() {
    check_wycheproof(&p256_api(), "ecdh_secp256r1_ecpoint_test.json", 355);
}

#[test]
fn wycheproof_p384() {
    check_wycheproof(&p384_api(), "ecdh_secp384r1_ecpoint_test.json", 790);
}

fn check_ring_oracle(api: &Api, seed: u64) {
    // Random rock keys against fresh ring ephemeral keys: both directions
    // must agree, and ring must derive the same public key from the same
    // scalar.
    let rng = ring::rand::SystemRandom::new();
    let mut test_rng = TestRng::new(seed);
    for _ in 0..24 {
        let d = test_rng.bytes(api.len);
        let Ok(rock_public) = (api.public)(&d) else {
            continue; // out-of-range scalar (probability ~2^-32)
        };
        assert_eq!(Some(rock_public.clone()), ring_public(api.ring, &d));

        let ring_key = agreement::EphemeralPrivateKey::generate(api.ring, &rng).unwrap();
        let ring_key_public = ring_key.compute_public_key().unwrap().as_ref().to_vec();
        let rock_secret = (api.agree)(&d, &ring_key_public).unwrap();
        let ring_secret = agreement::agree_ephemeral(
            ring_key,
            &agreement::UnparsedPublicKey::new(api.ring, &rock_public),
            |secret| secret.to_vec(),
        )
        .unwrap();
        assert_eq!(rock_secret, ring_secret, "{}", api.name);
    }
}

#[test]
fn ring_oracle_both_directions() {
    check_ring_oracle(&p256_api(), 0x5032_3536);
    check_ring_oracle(&p384_api(), 0x5033_3834);
}

/// The digits, tables and formulas of P-256 change at these scalars: few bits set, long runs of
/// ones, both halves of the range, repeated hexadecimal digits.
#[test]
fn p256_edge_scalars_match_ring() {
    let api = p256_api();
    let peer = (api.public)(&[0x5a; 32]).unwrap();
    let mut scalars: Vec<Vec<u8>> = (1..0xffu8).map(|byte| vec![byte; 32]).collect();
    for bit in 0..256 {
        let mut single = vec![0u8; 32];
        single[31 - bit / 8] = 1 << (bit % 8);
        let mut ones = vec![0u8; 32];
        ones[31 - bit / 8..].fill(0xff);
        ones[31 - bit / 8] >>= 7 - bit % 8;
        scalars.extend([single, ones]);
    }
    let n = hex("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");
    let half = hex("7fffffff800000007fffffffffffffffde737d56d38bcf4279dce5617e3192a8");
    for base in [n, half] {
        for offset in 0..20 {
            let mut scalar = base.clone();
            scalar[31] = scalar[31].wrapping_sub(10).wrapping_add(offset);
            scalars.push(scalar);
        }
    }
    for scalar in &scalars {
        let public = (api.public)(scalar).ok();
        assert_eq!(public, ring_public(api.ring, scalar), "{scalar:02x?}");
        let secret = (api.agree)(scalar, &peer).ok();
        assert_eq!(secret, ring_agree(api.ring, scalar, &peer), "{scalar:02x?}");
    }
}

fn check_private_key_range(api: &Api, n_hex: &str) {
    let n = hex(n_hex);
    let mut n_minus_1 = n.clone();
    *n_minus_1.last_mut().unwrap() -= 1;
    let mut n_plus_1 = n.clone();
    *n_plus_1.last_mut().unwrap() += 1;
    // 0, n, n + 1 and 2^(8 len) - 1 are outside [1, n - 1].
    for bad in [vec![0u8; api.len], n.clone(), n_plus_1, vec![0xff; api.len]] {
        assert_eq!(
            (api.public)(&bad),
            Err(Error::InvalidPrivateKey),
            "{}",
            api.name
        );
        assert!(ring_public(api.ring, &bad).is_none());
    }
    // Wrong lengths.
    for len in [0, api.len - 1, api.len + 1] {
        assert_eq!((api.public)(&vec![1; len]), Err(Error::InvalidLength));
    }
    // d = 1 gives G and d = n - 1 gives -G; both agree with ring.
    let mut one = vec![0u8; api.len];
    *one.last_mut().unwrap() = 1;
    for d in [one, n_minus_1] {
        assert_eq!((api.public)(&d).ok(), ring_public(api.ring, &d));
    }
}

#[test]
fn private_key_range_is_enforced() {
    check_private_key_range(
        &p256_api(),
        "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
    );
    check_private_key_range(
        &p384_api(),
        "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973",
    );
}

#[test]
fn rock_to_rock_agreement_is_symmetric() {
    let alice = p384::PrivateKey::from_bytes(&[0x11; 48]).unwrap();
    let bob = p384::PrivateKey::from_bytes(&[0x22; 48]).unwrap();
    assert_eq!(
        alice.agree(&bob.public_key()).as_bytes(),
        bob.agree(&alice.public_key()).as_bytes()
    );
    let alice = p256::PrivateKey::from_bytes(&[0x11; 32]).unwrap();
    let bob = p256::PrivateKey::from_bytes(&[0x22; 32]).unwrap();
    assert_eq!(
        alice.agree(&bob.public_key()).as_bytes(),
        bob.agree(&alice.public_key()).as_bytes()
    );
    // A public key round-trips through from_sec1.
    let public = alice.public_key();
    assert_eq!(p256::PublicKey::from_sec1(public.as_bytes()), Ok(public));
}

#[test]
fn cross_curve_keys_are_rejected() {
    // A P-384 public key is the wrong length for P-256 and vice versa.
    let p384_public = p384::PrivateKey::from_bytes(&[0x33; 48])
        .unwrap()
        .public_key();
    let p256_public = p256::PrivateKey::from_bytes(&[0x33; 32])
        .unwrap()
        .public_key();
    assert_eq!(
        p256::PublicKey::from_sec1(p384_public.as_bytes()),
        Err(Error::InvalidPublicKey)
    );
    assert_eq!(
        p384::PublicKey::from_sec1(p256_public.as_bytes()),
        Err(Error::InvalidPublicKey)
    );
}
