use std::vec;
use std::vec::Vec;

use ring::aead as oracle;

use super::*;
use crate::test_util::{TestRng, read_data, records, wycheproof_cases};

/// Seals and opens one known answer.
fn known_answer(key: &[u8], nonce: &[u8], aad: &[u8], plain: &[u8], sealed: &[u8], tag: &[u8]) {
    let key = Key::copy_from_slice(key).unwrap();
    let nonce = Nonce::new(nonce.try_into().unwrap());
    let mut data = plain.to_vec();
    let made = key.seal_in_place_detached(nonce, aad, &mut data).unwrap();
    assert_eq!((&data[..], &made.0[..]), (sealed, tag));
    key.open_in_place_detached(nonce, aad, &mut data, &made)
        .unwrap();
    assert_eq!(data, plain);
}

#[test]
fn rfc8439_and_xchacha_draft_vectors() {
    let mut seen = 0;
    for case in records(&read_data("rfc8439_tests.txt")) {
        let kind = case.get("KIND").unwrap();
        if kind != "aead" && kind != "xaead" {
            continue;
        }
        seen += 1;
        let (key, nonce, aad) = (case.bytes("KEY"), case.bytes("NONCE"), case.bytes("AAD"));
        let (plain, sealed, tag) = (case.bytes("IN"), case.bytes("OUT"), case.bytes("TAG"));
        if kind == "aead" {
            known_answer(&key, &nonce, &aad, &plain, &sealed, &tag);
        } else {
            let key = crate::aead::xchacha20poly1305::Key::copy_from_slice(&key).unwrap();
            let nonce = nonce.try_into().unwrap();
            let mut data = plain;
            let made = key.seal_in_place_detached(&nonce, &aad, &mut data).unwrap();
            assert_eq!((data, made.0.to_vec()), (sealed, tag));
        }
    }
    assert_eq!(seen, 3);
}

#[test]
fn vectors_of_ring() {
    let cases = records(&read_data("aead_chacha20_poly1305_tests.txt"));
    let mut seen = 0;
    for case in cases {
        if case.get("FAILS").is_some() || case.bytes("NONCE").len() != NONCE_LEN {
            continue;
        }
        seen += 1;
        known_answer(
            &case.bytes("KEY"),
            &case.bytes("NONCE"),
            &case.bytes("AD"),
            &case.bytes("IN"),
            &case.bytes("CT"),
            &case.bytes("TAG"),
        );
    }
    assert!(seen > 20, "{seen}");
}

#[test]
fn wycheproof() {
    let text = read_data("wycheproof_chacha20_poly1305_test.json");
    let cases = wycheproof_cases(&text, &[], &["key", "iv", "aad", "msg", "ct", "tag"]);
    assert_eq!(cases.len(), 325);
    let (mut valid, mut invalid) = (0, 0);
    for case in cases {
        // The type has room for one nonce length only.
        let Ok(nonce) = <[u8; NONCE_LEN]>::try_from(case.bytes("iv")) else {
            assert_eq!(case.get("result"), Some("invalid"));
            continue;
        };
        let (key, aad, sealed) = (case.bytes("key"), case.bytes("aad"), case.bytes("ct"));
        let tag = case.bytes("tag");
        if case.get("result") == Some("valid") {
            valid += 1;
            known_answer(&key, &nonce, &aad, &case.bytes("msg"), &sealed, &tag);
        } else {
            invalid += 1;
            let mut data = sealed;
            let tag = Tag::new(tag.try_into().unwrap());
            assert_eq!(
                Key::copy_from_slice(&key).unwrap().open_in_place_detached(
                    Nonce::new(nonce),
                    &aad,
                    &mut data,
                    &tag
                ),
                Err(Error::AuthenticationFailed),
                "{:?}",
                case.get("tcId")
            );
            assert!(data.iter().all(|&byte| byte == 0));
        }
    }
    assert!(valid > 200 && invalid > 20, "{valid} {invalid}");
}

fn oracle_seal(key: &[u8; 32], nonce: [u8; 12], aad: &[u8], data: &mut [u8]) -> Vec<u8> {
    let key = oracle::UnboundKey::new(&oracle::CHACHA20_POLY1305, key).unwrap();
    let nonce = oracle::Nonce::assume_unique_for_key(nonce);
    oracle::LessSafeKey::new(key)
        .seal_in_place_separate_tag(nonce, oracle::Aad::from(aad), data)
        .unwrap()
        .as_ref()
        .to_vec()
}

type Crypt = fn(bool, &Key, &Nonce, &[u8], &mut [u8]) -> [u8; TAG_LEN];

/// Calls the function for `OPEN = open`.
macro_rules! either {
    ($open:ident, $function:ident [$($generic:tt)*], $($argument:expr),*) => {
        if $open {
            $function::<true $($generic)*>($($argument),*)
        } else {
            $function::<false $($generic)*>($($argument),*)
        }
    };
}

/// Every way through a message on this CPU, also those that the dispatch would not choose.
fn kernels() -> Vec<(&'static str, Crypt)> {
    #[allow(unused_mut, reason = "not every target has a vector kernel")]
    let mut kernels: Vec<(&'static str, Crypt)> = vec![(
        "two passes",
        |open, key, nonce, aad, data| either!(open, two_passes[], key, nonce, aad, data),
    )];
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        use super::fused::message;
        use crate::chacha20::aarch64::{Neon, Sve2};
        if Neon::detect().is_some() {
            kernels.push(("NEON, 4 blocks", |open, key, nonce, aad, data| {
                either!(open, message[, 4, _], Neon::detect().unwrap(), key, nonce, aad, data)
            }));
            kernels.push(("NEON, 5 blocks", |open, key, nonce, aad, data| {
                either!(open, message[, 5, _], Neon::detect().unwrap(), key, nonce, aad, data)
            }));
            kernels.push(("NEON, 8 blocks", |open, key, nonce, aad, data| {
                either!(open, message[, 8, _], Neon::detect().unwrap(), key, nonce, aad, data)
            }));
        }
        if Sve2::detect().is_some() {
            kernels.push(("SVE2", |open, key, nonce, aad, data| {
                either!(open, message[, 4, _], Sve2::detect().unwrap(), key, nonce, aad, data)
            }));
        }
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    {
        use super::fused::{SHORT_LEN, message, short};
        use crate::chacha20::x86_64::{Avx2, Avx512Vl};
        if Avx2::detect().is_some() {
            kernels.push(("AVX2, rows", |open, key, nonce, aad, data| {
                if data.len() > SHORT_LEN {
                    return either!(open, two_passes[], key, nonce, aad, data);
                }
                either!(open, short[, _], Avx2::detect().unwrap(), key, nonce, aad, data)
            }));
            kernels.push(("AVX2", |open, key, nonce, aad, data| {
                either!(open, message[, 8, _], Avx2::detect().unwrap(), key, nonce, aad, data)
            }));
        }
        if Avx512Vl::detect().is_some() {
            kernels.push(("AVX-512VL, rows", |open, key, nonce, aad, data| {
                if data.len() > SHORT_LEN {
                    return either!(open, two_passes[], key, nonce, aad, data);
                }
                either!(open, short[, _], Avx512Vl::detect().unwrap(), key, nonce, aad, data)
            }));
            kernels.push(("AVX-512VL", |open, key, nonce, aad, data| {
                either!(open, message[, 8, _], Avx512Vl::detect().unwrap(), key, nonce, aad, data)
            }));
        }
    }
    kernels
}

/// One message through the oracle, every kernel and the public functions. It starts at
/// `offset` in a longer buffer, whose other bytes must not change.
fn compare(rng: &mut TestRng, len: usize, aad_len: usize, offset: usize) {
    let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
    let nonce: [u8; 12] = core::array::from_fn(|_| rng.next_u64() as u8);
    let (aad, plain) = (rng.bytes(aad_len), rng.bytes(len));
    let what = (len, aad_len, offset);

    let mut expected = plain.clone();
    let expected_tag = oracle_seal(&key, nonce, &aad, &mut expected);
    let (key, nonce) = (Key::new(key), Nonce::new(nonce));

    for (name, crypt) in kernels() {
        let mut data = plain.clone();
        let tag = crypt(false, &key, &nonce, &aad, &mut data);
        assert_eq!(
            (&data, &tag[..]),
            (&expected, &expected_tag[..]),
            "{name}, {what:?}"
        );
        let tag = crypt(true, &key, &nonce, &aad, &mut data);
        assert_eq!(
            (&data, &tag[..]),
            (&plain, &expected_tag[..]),
            "{name}, {what:?}"
        );
    }

    let mut buffer = vec![0xee; offset + len + 65];
    let place = offset..offset + len;
    buffer[place.clone()].copy_from_slice(&plain);
    let tag = key
        .seal_in_place_detached(nonce, &aad, &mut buffer[place.clone()])
        .unwrap();
    assert_eq!(
        (&buffer[place.clone()], &tag.0[..]),
        (&expected[..], &expected_tag[..]),
        "seal {what:?}"
    );
    key.open_in_place_detached(nonce, &aad, &mut buffer[place.clone()], &tag)
        .unwrap();
    assert_eq!(buffer[place.clone()], plain, "open {what:?}");
    buffer[place].fill(0xee);
    assert!(buffer.iter().all(|&byte| byte == 0xee), "outside {what:?}");
}

#[test]
fn every_length_matches_ring_in_every_kernel() {
    for (name, _) in kernels() {
        std::println!("kernel: {name}");
    }
    let mut rng = TestRng::new(31);
    for len in 0..=2200 {
        compare(&mut rng, len, len % 41, len % 67);
    }
    for len in [4095, 4096, 4097, 16_384, 16_385, 70_001] {
        compare(&mut rng, len, 13, 3);
    }
}

#[test]
fn every_aad_length_matches_ring() {
    let mut rng = TestRng::new(32);
    for aad_len in 0..=600 {
        compare(&mut rng, aad_len * 7 % 1500, aad_len, aad_len % 16);
    }
}

/// A changed bit anywhere is refused, and nothing of the message is left.
#[test]
fn every_change_is_refused() {
    let mut rng = TestRng::new(33);
    for len in [
        0, 1, 16, 63, 64, 100, 192, 193, 256, 448, 449, 512, 700, 1350, 2200,
    ] {
        let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
        let nonce: [u8; 12] = core::array::from_fn(|_| rng.next_u64() as u8);
        let (key, aad) = (Key::new(key), rng.bytes(20));
        let mut sealed = rng.bytes(len);
        let tag = key
            .seal_in_place_detached(Nonce::new(nonce), &aad, &mut sealed)
            .unwrap();
        let refused = |nonce: [u8; 12], aad: &[u8], sealed: &[u8], tag: [u8; 16]| {
            let mut data = sealed.to_vec();
            let result =
                key.open_in_place_detached(Nonce::new(nonce), aad, &mut data, &Tag::new(tag));
            assert_eq!(result, Err(Error::AuthenticationFailed));
            assert!(data.iter().all(|&byte| byte == 0), "{len}");
        };
        for bit in 0..128 {
            let mut other = tag.0;
            other[bit / 8] ^= 1 << (bit % 8);
            refused(nonce, &aad, &sealed, other);
        }
        for bit in 0..96 {
            let mut other = nonce;
            other[bit / 8] ^= 1 << (bit % 8);
            refused(other, &aad, &sealed, tag.0);
        }
        for bit in 0..160 {
            let mut other = aad.clone();
            other[bit / 8] ^= 1 << (bit % 8);
            refused(nonce, &other, &sealed, tag.0);
        }
        // One bit of every byte of the ciphertext.
        for at in 0..len {
            let mut other = sealed.clone();
            other[at] ^= 1 << rng.below(8);
            refused(nonce, &aad, &other, tag.0);
        }
        // The same bytes with the border between them moved.
        if len > 0 {
            let mut longer = aad.clone();
            longer.push(sealed[0]);
            refused(nonce, &longer, &sealed[1..], tag.0);
        }
    }
}

#[test]
fn lengths_are_limited_by_the_counter() {
    assert_eq!(MAX_IN_OUT_LEN, 274_877_906_880);
    assert!(Key::copy_from_slice(&[0; 31]).is_err());
}
