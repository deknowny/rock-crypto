use std::vec;
use std::vec::Vec;

use super::*;
use crate::test_util::{Record, TestRng, read_data, records};

fn cases(kind: &str, count: usize) -> Vec<Record> {
    let cases: Vec<_> = records(&read_data("rfc8439_tests.txt"))
        .into_iter()
        .filter(|case| case.get("KIND") == Some(kind))
        .collect();
    assert_eq!(cases.len(), count, "{kind}");
    cases
}

fn array<const N: usize>(case: &Record, name: &str) -> [u8; N] {
    case.bytes(name).try_into().unwrap()
}

fn counter(case: &Record) -> u32 {
    case.get("COUNTER").unwrap().parse().unwrap()
}

#[test]
fn rfc8439_blocks_and_one_time_keys() {
    for case in cases("block", 6) {
        let block = keystream_block(
            array::<32>(&case, "KEY"),
            counter(&case),
            array::<12>(&case, "NONCE"),
        );
        assert_eq!(block.to_vec(), case.bytes("OUT"));
    }
    for case in cases("otk", 4) {
        let block = keystream_block(array::<32>(&case, "KEY"), 0, array::<12>(&case, "NONCE"));
        assert_eq!(block[..32].to_vec(), case.bytes("OUT"));
    }
}

#[test]
fn rfc8439_streams() {
    for case in cases("stream", 4) {
        let mut data = case.bytes("IN");
        let nonce = array::<12>(&case, "NONCE");
        apply_keystream(array::<32>(&case, "KEY"), nonce, counter(&case), &mut data).unwrap();
        assert_eq!(data, case.bytes("OUT"));
    }
}

#[test]
fn xchacha_draft_vectors() {
    for case in cases("hchacha", 1) {
        let out = hchacha20(&array(&case, "KEY"), &array(&case, "NONCE"));
        assert_eq!(out.to_vec(), case.bytes("OUT"));
    }
    for case in cases("xstream", 2) {
        let nonce: [u8; 24] = array(&case, "NONCE");
        let key = hchacha20(&array(&case, "KEY"), nonce[..16].try_into().unwrap());
        let mut short = [0; 12];
        short[4..].copy_from_slice(&nonce[16..]);
        let mut data = case.bytes("IN");
        apply_keystream(key, short, counter(&case), &mut data).unwrap();
        assert_eq!(data, case.bytes("OUT"));
    }
}

/// `chacha20` of RustCrypto as a black box.
fn oracle(key: [u8; 32], nonce: [u8; 12], counter: u32, data: &mut [u8]) {
    use ::chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
    let mut cipher = ::chacha20::ChaCha20::new(&key.into(), &nonce.into());
    cipher.seek(u64::from(counter) * 64);
    cipher.apply_keystream(data);
}

type Xor = fn(&State, &mut [u8]);

/// Every kernel that this CPU can run, also those that the dispatch would not choose.
fn kernels() -> Vec<(&'static str, Xor)> {
    #[allow(unused_mut, reason = "not every target has a vector kernel")]
    let mut kernels: Vec<(&'static str, Xor)> = vec![("scalar", portable::xor)];
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        use super::aarch64::{Neon, Sve2};
        if Neon::detect().is_some() {
            kernels.push(("neon4", |state, data| {
                kernel::xor::<4>(Neon::detect().unwrap(), &mut { *state }, data);
            }));
            kernels.push(("neon5", |state, data| {
                kernel::xor::<5>(Neon::detect().unwrap(), &mut { *state }, data);
            }));
            kernels.push(("neon8", |state, data| {
                kernel::xor::<8>(Neon::detect().unwrap(), &mut { *state }, data);
            }));
        }
        if Sve2::detect().is_some() {
            kernels.push(("sve2", |state, data| {
                kernel::xor::<4>(Sve2::detect().unwrap(), &mut { *state }, data);
            }));
        }
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    {
        use super::x86_64::{Avx2, Avx512Vl};
        if Avx2::detect().is_some() {
            kernels.push(("avx2", |state, data| {
                kernel::xor(Avx2::detect().unwrap(), &mut { *state }, data);
            }));
        }
        if Avx512Vl::detect().is_some() {
            kernels.push(("avx512vl", |state, data| {
                kernel::xor(Avx512Vl::detect().unwrap(), &mut { *state }, data);
            }));
        }
    }
    kernels
}

/// The kernel that the public functions choose.
fn chosen() -> &'static str {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    let best = aarch64::Best::detect().map(aarch64::Best::name);
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    let best = x86_64::Best::detect().map(x86_64::Best::name);
    #[cfg(not(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    )))]
    let best = None;
    best.unwrap_or("scalar")
}

/// Which kernels the tests compare and which one the public functions use. A passing test shows no
/// output, so `scripts/kernels.py` runs this one by itself and says what it expects.
#[test]
fn kernels_under_test() {
    let names: Vec<_> = kernels().iter().map(|(name, _)| *name).collect();
    let found = std::format!("{} of {}", chosen(), names.join(" "));
    std::println!("kernels under test: {found}");
    if let Ok(expected) = std::env::var("ROCK_EXPECTED_KERNELS") {
        assert_eq!(found, expected);
    }
}

/// Every length for every kernel, at every alignment in turn, with guard bytes on both sides.
#[test]
fn every_length_matches_the_oracle_in_every_kernel() {
    let kernels = kernels();
    let mut rng = TestRng::new(21);
    let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
    let nonce: [u8; 12] = core::array::from_fn(|_| rng.next_u64() as u8);
    let plain = rng.bytes(2300);
    for len in 0..=2200 {
        let start = len % 67;
        let counter = len as u32 * 0x0001_0101;
        let mut expected = plain[..len].to_vec();
        oracle(key, nonce, counter, &mut expected);

        for (name, xor) in &kernels {
            let mut data = plain[..len].to_vec();
            xor(&initial_state(&key, counter, &nonce), &mut data);
            assert_eq!(data, expected, "{name}, {len}");
        }

        let mut data = vec![0xee; start + len + 70];
        data[start..start + len].copy_from_slice(&plain[..len]);
        apply_keystream(key, nonce, counter, &mut data[start..start + len]).unwrap();
        assert_eq!(data[start..start + len], expected, "{len}");
        assert!(data[..start].iter().all(|&byte| byte == 0xee));
        assert!(data[start + len..].iter().all(|&byte| byte == 0xee));
    }
}

/// The counter may reach `u32::MAX` and not wrap to 0, which would repeat the keystream.
#[test]
fn the_counter_ends_at_its_largest_value() {
    let (key, nonce) = ([3; 32], [4; 12]);
    for blocks in 1..=40u32 {
        let first = u32::MAX - (blocks - 1);
        let mut data = vec![0; blocks as usize * 64];
        apply_keystream(key, nonce, first, &mut data).unwrap();
        for (step, block) in data.chunks(64).enumerate() {
            assert_eq!(block, keystream_block(key, first + step as u32, nonce));
        }
        let mut data = vec![9; blocks as usize * 64 + 1];
        assert_eq!(
            apply_keystream(key, nonce, first, &mut data),
            Err(CounterOverflow)
        );
        assert!(data.iter().all(|&byte| byte == 9), "left unchanged");
    }
    assert_eq!(apply_keystream(key, nonce, u32::MAX, &mut []), Ok(()));
}

#[test]
fn keys_have_one_length() {
    assert!(Key::copy_from_slice(&[0; 31]).is_err());
    assert!(Key::try_from(&[0; 33][..]).is_err());
    assert!(Key::copy_from_slice(&[0; 32]).is_ok());
}

/// Every length up to 13 blocks from several counters, the last one of which leaves room for just
/// these blocks, against single blocks.
#[test]
fn a_stream_is_its_blocks_one_after_the_other() {
    let mut rng = TestRng::new(22);
    let (key, nonce) = ([0x5a; 32], [0xc3; 12]);
    let plain = rng.bytes(832);
    for first in [0, 1, 7, 0x7fff_fffb, 0x8000_0000, u32::MAX - 12] {
        let mut expected = plain.clone();
        for (step, chunk) in expected.chunks_mut(64).enumerate() {
            let block = keystream_block(key, first + step as u32, nonce);
            chunk.iter_mut().zip(block).for_each(|(byte, k)| *byte ^= k);
        }
        for len in 0..=832 {
            for (name, xor) in kernels() {
                let mut data = plain[..len].to_vec();
                xor(&initial_state(&key, first, &nonce), &mut data);
                assert!(data == expected[..len], "{name}, {first}, {len}");
            }
            let mut data = plain[..len].to_vec();
            apply_keystream(key, nonce, first, &mut data).unwrap();
            assert!(data == expected[..len], "{first}, {len}");
        }
    }
}

#[test]
fn applying_twice_restores_the_input() {
    let mut rng = TestRng::new(23);
    for len in [0, 16, 63, 64, 65, 320, 511, 1350, 4096, 100_003] {
        let (key, plain) = (rng.bytes(32), rng.bytes(len));
        let nonce: [u8; 12] = core::array::from_fn(|_| rng.next_u64() as u8);
        let counter = rng.next_u64() as u32 >> 1;
        let mut data = plain.clone();
        for round in 0..2 {
            let key = Key::copy_from_slice(&key).unwrap();
            apply_keystream(key, nonce, counter, &mut data).unwrap();
            assert_eq!(data == plain, round == 1 || len == 0, "{len}, {round}");
        }
    }
}

#[test]
fn a_page_matches_the_oracle() {
    let mut data = vec![0x33; 4096];
    let mut expected = data.clone();
    oracle([8; 32], [9; 12], 5, &mut expected);
    apply_keystream([8; 32], [9; 12], 5, &mut data).unwrap();
    assert_eq!(data, expected);
}
