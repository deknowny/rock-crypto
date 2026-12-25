//! The test vectors of RFC 8439 and of the XChaCha draft through the public functions.
//!
//! The unit tests of the crate need oracles in C, which cannot be built for every target. This
//! program needs nothing, so it also runs for 32-bit, big-endian and WebAssembly targets, under an
//! emulator or an interpreter. It prints the name of each vector that it has checked.

use std::collections::HashMap;

use rock::aead::{chacha20poly1305 as aead, xchacha20poly1305 as xaead};
use rock::{chacha20, poly1305};

const VECTORS: &str = include_str!("../../../tests/data/rfc8439_tests.txt");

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
}
