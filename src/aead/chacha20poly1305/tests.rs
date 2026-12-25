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
    assert_eq!(seen, 66);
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
    assert_eq!((valid, invalid), (256, 60));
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

type Crypt = fn(bool, &Key, &Nonce, &[u8], &mut [u8], &mut [u8; TAG_LEN]) -> bool;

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

/// The length of the groups in which the kernel that the dispatch chooses decrypts, as
/// `audit/chacha20-rfc.md` promises it.
fn chosen_group() -> usize {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    if let Some(best) = crate::chacha20::aarch64::Best::detect() {
        return match best.name() {
            "neon8" | "xar" => 512,
            "neon5" => 320,
            "sve2" => 256,
            name => panic!("{name}"),
        };
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if crate::chacha20::x86_64::Best::detect().is_some() {
        return 512;
    }
    usize::MAX
}

/// Every way through a message on this CPU, also those that the dispatch would not choose. The number is the
/// length of a group: opening decrypts the last one, or what there is of it, only after the comparison.
fn kernels() -> Vec<(&'static str, usize, Crypt)> {
    #[allow(unused_mut, reason = "not every target has a vector kernel")]
    let mut kernels: Vec<(&'static str, usize, Crypt)> = vec![
        (
            "the chosen one",
            chosen_group(),
            |open, key, nonce, aad, data, tag| either!(open, crypt[], key, nonce, aad, data, tag),
        ),
        (
            "scalar",
            usize::MAX,
            |open, key, nonce, aad, data, tag| either!(open, two_passes[], key, nonce, aad, data, tag),
        ),
    ];
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        use super::fused::{message, short};
        use crate::chacha20::aarch64::{FEW_BLOCKS, Neon, Sve2, XAR_BLOCKS, Xar};
        if Neon::detect().is_some() {
            kernels.push((
                "two blocks",
                usize::MAX,
                |open, key, nonce, aad, data, tag| {
                    if data.len() > fused::SHORT_LEN {
                        return either!(open, two_passes[], key, nonce, aad, data, tag);
                    }
                    either!(open, short[, FEW_BLOCKS, _], Neon::detect().unwrap(), key, nonce, aad, data, tag)
                },
            ));
            kernels.push(("neon4", 4 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 4, FEW_BLOCKS, _, _], (Neon::detect().unwrap(), Neon::detect().unwrap()), key, nonce, aad, data, tag)
            }));
            kernels.push(("neon5", 5 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 5, FEW_BLOCKS, _, _], (Neon::detect().unwrap(), Neon::detect().unwrap()), key, nonce, aad, data, tag)
            }));
            kernels.push(("neon8", 8 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 8, FEW_BLOCKS, _, _], (Neon::detect().unwrap(), Neon::detect().unwrap()), key, nonce, aad, data, tag)
            }));
        }
        if Xar::detect().is_some() {
            kernels.push(("xar", usize::MAX, |open, key, nonce, aad, data, tag| {
                if data.len() > fused::XAR_LEN {
                    return either!(open, two_passes[], key, nonce, aad, data, tag);
                }
                either!(open, short[, XAR_BLOCKS, _], Xar::detect().unwrap(), key, nonce, aad, data, tag)
            }));
            kernels.push(("neon8 after xar", 8 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 8, XAR_BLOCKS, _, _], (Neon::detect().unwrap(), Xar::detect().unwrap()), key, nonce, aad, data, tag)
            }));
        }
        if Sve2::detect().is_some() {
            kernels.push(("sve2", 4 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 4, 0, _, _], (Sve2::detect().unwrap(), Sve2::detect().unwrap()), key, nonce, aad, data, tag)
            }));
        }
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    {
        use super::fused::{message, short};
        use crate::chacha20::x86_64::{Avx2, Avx512Vl, FEW_BLOCKS};
        if Avx2::detect().is_some() {
            kernels.push((
                "avx2, rows",
                usize::MAX,
                |open, key, nonce, aad, data, tag| {
                    if data.len() > fused::SHORT_LEN {
                        return either!(open, two_passes[], key, nonce, aad, data, tag);
                    }
                    either!(open, short[, FEW_BLOCKS, _], Avx2::detect().unwrap(), key, nonce, aad, data, tag)
                },
            ));
            kernels.push(("avx2", 8 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 8, FEW_BLOCKS, _, _], (Avx2::detect().unwrap(), Avx2::detect().unwrap()), key, nonce, aad, data, tag)
            }));
        }
        if Avx512Vl::detect().is_some() {
            kernels.push(("avx512vl, rows", usize::MAX, |open, key, nonce, aad, data, tag| {
                if data.len() > fused::SHORT_LEN {
                    return either!(open, two_passes[], key, nonce, aad, data, tag);
                }
                either!(open, short[, FEW_BLOCKS, _], Avx512Vl::detect().unwrap(), key, nonce, aad, data, tag)
            }));
            kernels.push(("avx512vl", 8 * 64, |open, key, nonce, aad, data, tag| {
                either!(open, message[, 8, FEW_BLOCKS, _, _], (Avx512Vl::detect().unwrap(), Avx512Vl::detect().unwrap()), key, nonce, aad, data, tag)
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

    for (name, group, crypt) in kernels() {
        let mut data = plain.clone();
        let mut tag = [0; TAG_LEN];
        assert!(crypt(false, &key, &nonce, &aad, &mut data, &mut tag));
        assert_eq!(
            (&data, &tag[..]),
            (&expected, &expected_tag[..]),
            "{name}, {what:?}"
        );
        assert!(crypt(true, &key, &nonce, &aad, &mut data, &mut tag));
        assert_eq!(data, plain, "{name}, {what:?}");
        // A wrong tag. Nothing after the whole groups that have others behind them is decrypted, and
        // so nothing at all of a message of one group. The public documentation promises 256 bytes.
        assert!(group >= 256);
        let end = len.saturating_sub(1) / group * group;
        tag[len % 16] ^= 0x40;
        data.copy_from_slice(&expected);
        assert!(!crypt(true, &key, &nonce, &aad, &mut data, &mut tag));
        assert_eq!(data[end..], expected[end..], "{name}, {what:?}");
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

/// Opens with a tag that must be refused.
fn refuse(key: &Key, nonce: [u8; 12], aad: &[u8], sealed: &[u8], tag: [u8; 16], what: &str) {
    let mut data = sealed.to_vec();
    let result = key.open_in_place_detached(Nonce::new(nonce), aad, &mut data, &Tag::new(tag));
    assert_eq!(result, Err(Error::AuthenticationFailed), "{what}");
    assert!(data.iter().all(|&byte| byte == 0), "{what}");
}

#[test]
fn other_messages_and_keys_are_refused() {
    let mut rng = TestRng::new(34);
    let nonce = [3; 12];
    for len in [1, 2, 16, 40, 64, 256, 257, 320, 321, 900] {
        for aad_len in [1, 15, 16, 17] {
            let (key_bytes, aad) = (rng.bytes(32), rng.bytes(aad_len));
            let key = Key::copy_from_slice(&key_bytes).unwrap();
            let mut sealed = rng.bytes(len);
            let tag = key
                .seal_in_place_detached(Nonce::new(nonce), &aad, &mut sealed)
                .unwrap()
                .0;
            for bit in 0..256 {
                let mut other = key_bytes.clone();
                other[bit / 8] ^= 1 << (bit % 8);
                let other = Key::copy_from_slice(&other).unwrap();
                refuse(&other, nonce, &aad, &sealed, tag, "key");
            }
            refuse(&key, nonce, &aad, &sealed, [0; 16], "zero tag");
            refuse(&key, nonce, &aad, &sealed[1..], tag, "start cut");
            refuse(&key, nonce, &aad, &sealed[..len - 1], tag, "end cut");
            refuse(&key, nonce, &aad[1..], &sealed, tag, "start of aad cut");
            refuse(&key, nonce, &aad[..aad_len - 1], &sealed, tag, "aad cut");
            refuse(&key, nonce, &[], &sealed, tag, "no aad");
            // The padding is zeros, so a zero more is the change that only the lengths show.
            for byte in [0, 1] {
                let longer = [&sealed[..], &[byte]].concat();
                refuse(&key, nonce, &aad, &longer, tag, "longer");
                let longer = [&aad[..], &[byte]].concat();
                refuse(&key, nonce, &longer, &sealed, tag, "longer aad");
            }
            // The same bytes in the same order with the border moved, both ways.
            let longer = [&aad[..], &sealed[..1]].concat();
            refuse(&key, nonce, &longer, &sealed[1..], tag, "byte to aad");
            let longer = [&aad[aad_len - 1..], &sealed[..]].concat();
            refuse(&key, nonce, &aad[..aad_len - 1], &longer, tag, "from aad");
        }
    }
}

#[test]
fn every_bit_of_a_short_ciphertext_counts() {
    let key = Key::new([0x21; 32]);
    for len in [1, 16, 33, 100] {
        let mut sealed = vec![0x5c; len];
        let tag = key
            .seal_in_place_detached(Nonce::new([1; 12]), b"aad", &mut sealed)
            .unwrap()
            .0;
        for bit in 0..8 * len {
            let mut other = sealed.clone();
            other[bit / 8] ^= 1 << (bit % 8);
            refuse(&key, [1; 12], b"aad", &other, tag, "bit");
        }
    }
}

#[test]
fn nothing_at_all_is_authenticated_too() {
    let key = Key::new([0x22; 32]);
    let nonce = Nonce::new([2; 12]);
    let tag = key.seal_in_place_detached(nonce, &[], &mut []).unwrap();
    assert_eq!(
        tag.0[..],
        oracle_seal(&[0x22; 32], [2; 12], &[], &mut [])[..]
    );
    assert_eq!(
        key.open_in_place_detached(nonce, &[], &mut [], &tag),
        Ok(())
    );
    for bit in 0..128 {
        let mut other = tag.0;
        other[bit / 8] ^= 1 << (bit % 8);
        refuse(&key, [2; 12], &[], &[], other, "empty");
    }
}

#[test]
fn ring_opens_ours_and_we_open_rings() {
    let mut rng = TestRng::new(35);
    for len in [0, 1, 64, 65, 200, 320, 321, 577, 1100, 1350, 16_384] {
        let (key_bytes, plain, aad) = (rng.bytes(32), rng.bytes(len), rng.bytes(len % 50));
        let nonce: [u8; 12] = core::array::from_fn(|_| rng.next_u64() as u8);
        let key = Key::copy_from_slice(&key_bytes).unwrap();

        let mut ours = plain.clone();
        let tag = key
            .seal_in_place_detached(Nonce::new(nonce), &aad, &mut ours)
            .unwrap();
        ours.extend_from_slice(&tag.0);
        let ring = oracle::UnboundKey::new(&oracle::CHACHA20_POLY1305, &key_bytes).unwrap();
        let opened = oracle::LessSafeKey::new(ring)
            .open_in_place(
                oracle::Nonce::assume_unique_for_key(nonce),
                oracle::Aad::from(&aad),
                &mut ours,
            )
            .unwrap();
        assert_eq!(opened, plain, "{len}");

        let mut theirs = plain.clone();
        let tag = oracle_seal(&key_bytes.try_into().unwrap(), nonce, &aad, &mut theirs);
        let tag = Tag::new(tag.try_into().unwrap());
        key.open_in_place_detached(Nonce::new(nonce), &aad, &mut theirs, &tag)
            .unwrap();
        assert_eq!(theirs, plain, "{len}");
    }
}

#[test]
fn lengths_are_limited_by_the_counter() {
    // The blocks 1 to 2^32 - 1. No test can hold such a message, so it asks the check itself.
    assert_eq!(MAX_IN_OUT_LEN, 274_877_906_880);
    assert_eq!(check_len(0), Ok(()));
    assert_eq!(check_len(MAX_IN_OUT_LEN), Ok(()));
    assert_eq!(check_len(MAX_IN_OUT_LEN + 1), Err(Error::TooLong));
    assert_eq!(check_len(u64::MAX), Err(Error::TooLong));
}

#[test]
fn keys_have_one_length() {
    for len in [0, 31, 33, 64] {
        assert!(Key::copy_from_slice(&vec![0; len]).is_err(), "{len}");
    }
    assert!(Key::copy_from_slice(&[0; 32]).is_ok());
}
