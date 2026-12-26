//! The test vectors of RFC 8439, of the XChaCha draft, and for P-256 and P-384 of RFC 6979 (signatures) and of
//! RFC 5903 and NIST (agreements) through the public functions.
//!
//! The unit tests of the crate need oracles in C, which cannot be built for every target. This
//! program needs nothing, so it also runs for 32-bit, big-endian and WebAssembly targets, under an
//! emulator or an interpreter. It prints the name of each vector that it has checked.

use std::collections::HashMap;

use rock::aead::{chacha20poly1305 as aead, xchacha20poly1305 as xaead};
use rock::{chacha20, ecdh, ecdsa, poly1305};

const VECTORS: &str = include_str!("../../../tests/data/rfc8439_tests.txt");
const SIGNATURES: &str = include_str!("../../../tests/data/rfc6979_ecdsa_tests.txt");
const AGREEMENTS: &str = include_str!("../../../tests/data/agreement_tests.txt");

/// The interpreter needs seconds for each operation on a curve: there one vector of each kind and curve.
const PER_CURVE: usize = if cfg!(miri) { 1 } else { usize::MAX };

fn hex(text: &str) -> Vec<u8> {
    text.as_bytes()
        .chunks(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

struct Case<'a>(HashMap<&'a str, &'a str>);

impl Case<'_> {
    fn bytes(&self, name: &str) -> Vec<u8> {
        hex(self.0[name])
    }

    fn array<const N: usize>(&self, name: &str) -> [u8; N] {
        self.bytes(name).try_into().unwrap()
    }

    fn counter(&self) -> u32 {
        self.0["COUNTER"].parse().unwrap()
    }
}

/// Seals, opens, and opens with a changed tag.
macro_rules! check_aead {
    ($module:ident, $case:ident, $nonce:expr) => {{
        let key = $module::Key::new($case.array("KEY"));
        let (nonce, aad) = ($nonce, $case.bytes("AAD"));
        let mut data = $case.bytes("IN");
        let tag = key.seal_in_place_detached(nonce, &aad, &mut data).unwrap();
        assert_eq!(data, $case.bytes("OUT"));
        assert_eq!(tag.as_bytes(), &$case.array("TAG"));
        let sealed = data.clone();
        key.open_in_place_detached(nonce, &aad, &mut data, &tag)
            .unwrap();
        assert_eq!(data, $case.bytes("IN"));
        let mut wrong = *tag.as_bytes();
        wrong[0] ^= 1;
        data = sealed;
        let wrong = $module::Tag::new(wrong);
        assert!(
            key.open_in_place_detached(nonce, &aad, &mut data, &wrong)
                .is_err()
        );
        assert!(data.iter().all(|&byte| byte == 0));
    }};
}

fn check(case: &Case) {
    match case.0["KIND"] {
        "block" => {
            let nonce: [u8; 12] = case.array("NONCE");
            let key: [u8; 32] = case.array("KEY");
            let block = chacha20::keystream_block(key, case.counter(), nonce);
            assert_eq!(block[..], case.bytes("OUT"));
        }
        "otk" => {
            let (key, nonce): ([u8; 32], [u8; 12]) = (case.array("KEY"), case.array("NONCE"));
            let block = chacha20::keystream_block(key, 0, nonce);
            assert_eq!(block[..32], case.bytes("OUT"));
        }
        "stream" => {
            let (key, nonce): ([u8; 32], [u8; 12]) = (case.array("KEY"), case.array("NONCE"));
            let mut data = case.bytes("IN");
            chacha20::apply_keystream(key, nonce, case.counter(), &mut data).unwrap();
            assert_eq!(data, case.bytes("OUT"));
        }
        "mac" => {
            let key: [u8; 32] = case.array("KEY");
            let message = case.bytes("IN");
            assert_eq!(poly1305::sign(key, &message).as_bytes(), &case.array("TAG"));
            let mut context = poly1305::Context::new(key);
            for piece in message.chunks(7) {
                context.update(piece);
            }
            assert_eq!(context.finish().as_bytes(), &case.array("TAG"));
        }
        "hchacha" => {
            let out = chacha20::hchacha20(&case.array("KEY"), &case.array("NONCE"));
            assert_eq!(out, case.array("OUT"));
        }
        "xstream" => {
            let nonce: [u8; 24] = case.array("NONCE");
            let key = chacha20::hchacha20(&case.array("KEY"), nonce[..16].try_into().unwrap());
            let mut short = [0; 12];
            short[4..].copy_from_slice(&nonce[16..]);
            let mut data = case.bytes("IN");
            chacha20::apply_keystream(key, short, case.counter(), &mut data).unwrap();
            assert_eq!(data, case.bytes("OUT"));
        }
        "aead" => check_aead!(aead, case, aead::Nonce::new(case.array("NONCE"))),
        "xaead" => check_aead!(xaead, case, &case.array("NONCE")),
        kind => panic!("unknown kind {kind}"),
    }
}

/// The records of a file whose fields are `NAME = value`, without its comments.
fn records(text: &str) -> impl Iterator<Item = Case<'_>> {
    text.split("\n\n").filter_map(|record| {
        let fields: HashMap<_, _> = record
            .lines()
            .filter(|line| !line.starts_with('#'))
            .filter_map(|line| line.split_once(" = "))
            .collect();
        (!fields.is_empty()).then_some(Case(fields))
    })
}

/// Signs and verifies, and rejects the signature of another message.
fn check_signatures(
    curve: &str,
    digest: &str,
    signing: &'static ecdsa::SigningAlgorithm,
    verifying: &ecdsa::VerificationAlgorithm,
) -> usize {
    let mut count = 0;
    let wanted = |case: &Case| case.0["Curve"] == curve && case.0["Digest"] == digest;
    for case in records(SIGNATURES).filter(wanted).take(PER_CURVE) {
        let message = case.0["Msg"].trim_matches('"').as_bytes();
        let key = ecdsa::SigningKey::from_private_key(signing, &case.bytes("X")).unwrap();
        let public = [vec![4], case.bytes("Ux"), case.bytes("Uy")].concat();
        assert_eq!(key.public_key(), public);
        let signature = key.sign(message);
        let expected = [case.bytes("R"), case.bytes("S")].concat();
        assert_eq!(signature.as_bytes(), expected);
        verifying.verify(&public, message, &expected).unwrap();
        assert!(verifying.verify(&public, b"other", &expected).is_err());
        println!("ok: {curve} {digest} signature");
        count += 1;
    }
    count
}

macro_rules! check_agreements {
    ($module:ident, $curve:literal) => {{
        let mut count = 0;
        let wanted = |case: &Case| case.0["Curve"] == $curve && case.0.contains_key("Output");
        for case in records(AGREEMENTS).filter(wanted).take(PER_CURVE) {
            let key = ecdh::$module::PrivateKey::from_slice(&case.bytes("D")).unwrap();
            assert_eq!(key.public_key().as_bytes()[..], case.bytes("MyQ"));
            let peer = ecdh::$module::PublicKey::from_sec1(&case.bytes("PeerQ")).unwrap();
            assert_eq!(key.agree(&peer).as_bytes()[..], case.bytes("Output"));
            println!("ok: {} agreement", $curve);
            count += 1;
        }
        count
    }};
}

fn check_curves() {
    let signatures = [
        check_signatures(
            "P-256",
            "SHA256",
            &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING,
            &ecdsa::ECDSA_P256_SHA256_FIXED,
        ),
        check_signatures(
            "P-384",
            "SHA384",
            &ecdsa::ECDSA_P384_SHA384_FIXED_SIGNING,
            &ecdsa::ECDSA_P384_SHA384_FIXED,
        ),
    ];
    let agreements = [
        check_agreements!(p256, "P-256"),
        check_agreements!(p384, "P-384"),
    ];
    assert_eq!(signatures, [PER_CURVE.min(2); 2]);
    assert!(agreements.iter().all(|&count| count >= PER_CURVE.min(25)));
}

fn main() {
    println!(
        "{}, {} bits, {} endian, {}",
        std::env::consts::ARCH,
        usize::BITS,
        if cfg!(target_endian = "big") {
            "big"
        } else {
            "little"
        },
        if cfg!(feature = "portable") {
            "portable"
        } else {
            "default features"
        },
    );
    let mut count = 0;
    for record in VECTORS.split("\n\n").skip(1) {
        let mut lines = record.trim().lines();
        let name = lines.next().unwrap().trim_start_matches("# ");
        let fields = lines.map(|line| {
            let (key, value) = line.split_once('=').unwrap();
            (key.trim(), value.trim())
        });
        let case = Case(fields.collect());
        check(&case);
        println!("ok: {name} ({})", case.0["KIND"]);
        count += 1;
    }
    assert_eq!(count, 32);
    println!("{count} vectors");
    check_curves();
}
