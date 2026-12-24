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
    let mut kernels: Vec<(&'static str, Xor)> = vec![("portable", portable::xor)];
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        use super::aarch64::{Neon, Sve2};
        if Neon::detect().is_some() {
            kernels.push(("NEON, 4 blocks", |state, data| {
                kernel::xor::<4>(Neon::detect().unwrap(), &mut { *state }, data);
            }));
            kernels.push(("NEON, 5 blocks", |state, data| {
                kernel::xor::<5>(Neon::detect().unwrap(), &mut { *state }, data);
            }));
            kernels.push(("NEON, 8 blocks", |state, data| {
                kernel::xor::<8>(Neon::detect().unwrap(), &mut { *state }, data);
            }));
        }
        if Sve2::detect().is_some() {
            kernels.push(("SVE2", |state, data| {
                kernel::xor::<4>(Sve2::detect().unwrap(), &mut { *state }, data);
            }));
        }
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    {
        use super::x86_64::{Avx2, Avx512Vl};
        if Avx2::detect().is_some() {
            kernels.push(("AVX2", |state, data| {
                kernel::xor(Avx2::detect().unwrap(), &mut { *state }, data);
            }));
        }
        if Avx512Vl::detect().is_some() {
            kernels.push(("AVX-512VL", |state, data| {
                kernel::xor(Avx512Vl::detect().unwrap(), &mut { *state }, data);
            }));
        }
    }
    kernels
}

/// Every length for every kernel, at every alignment in turn, with guard bytes on both sides.
#[test]
fn every_length_matches_the_oracle_in_every_kernel() {
    let kernels = kernels();
    for (name, _) in &kernels {
        std::println!("kernel: {name}");
    }
    let mut rng = TestRng::new(21);
    let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
    let nonce: [u8; 12] = core::array::from_fn(|_| rng.next_u64() as u8);
    let plain = rng.bytes(2300);
    for len in 0..=2200 {
        let start = len % 67;
        let counter = len as u32 * 0x0101_0101;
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
