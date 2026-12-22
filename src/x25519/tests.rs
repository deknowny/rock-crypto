use std::{string::String, string::ToString, vec, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data};

fn array(input: &str) -> [u8; 32] {
    hex(input).try_into().expect("32 bytes")
}

/// Raw RFC 7748 X25519 function (clamps, returns zero outputs too).
fn x25519(k: &[u8; 32], u: &[u8; 32]) -> [u8; 32] {
    scalar_mult(&clamp(k), u)
}

#[test]
fn rfc7748_section_5_2_vectors() {
    // RFC 7748 §5.2. The second vector's u has bit 255 set, which must be
    // ignored.
    assert_eq!(
        x25519(
            &array("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
            &array("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"),
        ),
        array("c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552")
    );
    assert_eq!(
        x25519(
            &array("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d"),
            &array("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493"),
        ),
        array("95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957")
    );
}

/// RFC 7748 §5.2 iteration: `k, u = X25519(k, u), k` starting at `k = u = 9`.
fn iterate(n: usize) -> [u8; 32] {
    let mut k = [0u8; 32];
    k[0] = 9;
    let mut u = k;
    for _ in 0..n {
        let next = x25519(&k, &u);
        u = k;
        k = next;
    }
    k
}

#[test]
fn rfc7748_iterations_1_and_1000() {
    assert_eq!(
        iterate(1),
        array("422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079")
    );
    assert_eq!(
        iterate(1000),
        array("684cf59ba83309552800ef566f2f4d3c1c3887c49360e3875f2eb94d99532c51")
    );
}

#[test]
#[ignore = "slow: 1,000,000 ladder iterations (run with --ignored in release)"]
fn rfc7748_iterations_1_000_000() {
    assert_eq!(
        iterate(1_000_000),
        array("7c3911e0ab2586fd864497297e575e6f3bc601c0883c30df5f4dd2d24f665424")
    );
}

#[test]
fn rfc7748_section_6_1_diffie_hellman() {
    let alice = PrivateKey::from_bytes(array(
        "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a",
    ));
    let bob = PrivateKey::from_bytes(array(
        "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb",
    ));
    let alice_public = alice.public_key();
    let bob_public = bob.public_key();
    assert_eq!(
        alice_public.as_bytes(),
        &array("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
    );
    assert_eq!(
        bob_public.as_bytes(),
        &array("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
    );
    let shared = array("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");
    assert_eq!(alice.agree(&bob_public).unwrap().as_bytes(), &shared);
    assert_eq!(bob.agree(&alice_public).unwrap().as_bytes(), &shared);
}

#[test]
fn fixed_base_public_key_matches_ladder() {
    // public_key() uses the Edwards fixed-base path; it must equal the
    // ladder on u = 9 for every private key.
    let mut rng = TestRng::new(0x9);
    let mut nine = [0u8; 32];
    nine[0] = 9;
    for _ in 0..64 {
        let mut k = [0u8; 32];
        rng.fill(&mut k);
        let key = PrivateKey::from_bytes(k);
        assert_eq!(key.public_key().as_bytes(), &x25519(&k, &nine));
    }
}

/// One Wycheproof XDH test case.
struct XdhCase {
    id: String,
    public: String,
    private: String,
    shared: String,
    result: String,
}

/// Line-oriented reader for the pretty-printed Wycheproof JSON (each scalar
/// field on its own line; `result` ends a test object).
fn xdh_cases(text: &str) -> Vec<XdhCase> {
    let mut cases = Vec::new();
    let mut fields: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim().trim_end_matches(',');
        let Some((name, value)) = line.split_once("\": ") else {
            continue;
        };
        let name = name.trim_start_matches('"');
        let value = value.trim_matches('"').to_string();
        match name {
            "tcId" => fields = vec![("tcId".into(), value)],
            "public" | "private" | "shared" => fields.push((name.into(), value)),
            "result" => {
                let get = |key: &str| {
                    fields
                        .iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.clone())
                        .unwrap_or_else(|| panic!("missing {key}"))
                };
                cases.push(XdhCase {
                    id: get("tcId"),
                    public: get("public"),
                    private: get("private"),
                    shared: get("shared"),
                    result: value,
                });
            }
            _ => {}
        }
    }
    cases
}

#[test]
fn wycheproof_vectors() {
    // Wycheproof x25519_test.json (C2SP/wycheproof testvectors_v1,
    // Apache-2.0): twist points, non-canonical u, edge-case arithmetic and
    // small-order inputs. Every case must produce the expected shared secret,
    // except that an all-zero expected secret (small-order public key,
    // marked "acceptable") must be rejected, as ring does.
    let cases = xdh_cases(&read_data("wycheproof_x25519_test.json"));
    assert_eq!(cases.len(), 518);
    let mut rejected_zero = 0;
    for case in &cases {
        assert!(
            case.result == "valid" || case.result == "acceptable",
            "tcId {}",
            case.id
        );
        let private = PrivateKey::from_slice(&hex(&case.private)).unwrap();
        let public = PublicKey::from_slice(&hex(&case.public)).unwrap();
        let expected = hex(&case.shared);
        match private.agree(&public) {
            Ok(shared) => assert_eq!(shared.as_bytes().to_vec(), expected, "tcId {}", case.id),
            Err(error) => {
                assert_eq!(error, Error::SmallOrderPublicKey);
                assert_eq!(expected, [0u8; 32], "tcId {}", case.id);
                rejected_zero += 1;
            }
        }
    }
    assert!(rejected_zero > 0);
}

#[test]
fn small_order_points_are_rejected() {
    // The u-coordinates of points of order 1, 2, 4 and 8 on Curve25519 and
    // its twist (and their non-canonical aliases u + p) yield an all-zero
    // shared secret for every private key.
    let small_order = [
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800",
        "5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    ];
    let key = PrivateKey::from_bytes([0x42; 32]);
    for u in small_order {
        let peer = PublicKey::from_bytes(array(u));
        assert_eq!(
            key.agree(&peer).err(),
            Some(Error::SmallOrderPublicKey),
            "{u}"
        );
    }
}

#[test]
fn ring_oracle_both_directions() {
    // ring cannot import X25519 private bytes, so each round pairs a rock key
    // (random bytes) with a ring ephemeral key and checks that both sides
    // derive the same secret from the other's public key.
    use ring::agreement;
    use ring::rand::SystemRandom;
    let rng = SystemRandom::new();
    let mut test_rng = TestRng::new(0x7269_6e67);
    for _ in 0..100 {
        let mut bytes = [0u8; 32];
        test_rng.fill(&mut bytes);
        let rock_key = PrivateKey::from_bytes(bytes);
        let rock_public = rock_key.public_key();

        let ring_key = agreement::EphemeralPrivateKey::generate(&agreement::X25519, &rng).unwrap();
        let ring_public = ring_key.compute_public_key().unwrap();

        let rock_shared = rock_key
            .agree(&PublicKey::from_slice(ring_public.as_ref()).unwrap())
            .unwrap();
        let ring_shared = agreement::agree_ephemeral(
            ring_key,
            &agreement::UnparsedPublicKey::new(&agreement::X25519, rock_public.as_bytes()),
            |secret| secret.to_vec(),
        )
        .unwrap();
        assert_eq!(rock_shared.as_bytes().to_vec(), ring_shared);
    }
}

#[test]
fn slice_constructors_reject_wrong_lengths() {
    for len in [0, 31, 33, 64] {
        assert_eq!(
            PrivateKey::from_slice(&vec![1; len]).err(),
            Some(Error::InvalidLength)
        );
        assert_eq!(
            PublicKey::from_slice(&vec![1; len]).err(),
            Some(Error::InvalidLength)
        );
    }
}

#[test]
fn clamping_makes_equivalent_keys_agree() {
    // Bits cleared or set by clamping (0..3, 255, 254) do not change the
    // result: a key differing only in those bits derives the same secret.
    let peer = PrivateKey::from_bytes([7; 32]).public_key();
    let base = [0x55u8; 32];
    let mut tweaked = base;
    tweaked[0] ^= 0x07;
    tweaked[31] ^= 0xc0;
    let a = PrivateKey::from_bytes(base).agree(&peer).unwrap();
    let b = PrivateKey::from_bytes(tweaked).agree(&peer).unwrap();
    assert_eq!(a.as_bytes(), b.as_bytes());
    assert_eq!(
        PrivateKey::from_bytes(base).public_key(),
        PrivateKey::from_bytes(tweaked).public_key()
    );
}
