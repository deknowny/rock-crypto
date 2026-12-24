//! AES mode benchmark: rock vs RustCrypto `aes` (modes written over its block
//! API, as the `ctr`/`cbc` crates do) vs OpenSSL through the `openssl` crate.
//!
//! ring exposes no IGE, CTR or CBC API, so it has no row here.
//!
//! `ROCK_BENCH_MIN_MS` (default 200) sets the time per row and
//! `ROCK_BENCH_SIZES` (default `64,1024,16384`) the buffer sizes. Run with
//! `--no-default-features` to measure the portable bitsliced backend.

use std::hint::black_box;
use std::time::{Duration, Instant};

use cipher::{BlockCipherDecrypt, BlockCipherEncrypt, KeyInit};
use rock::aes::Aes256;
use rock::aes::modes::{Ctr, cbc_decrypt, cbc_encrypt, ige_decrypt, ige_encrypt};

/// One benchmark row: operation, implementation, and the work closure.
type Op<'a> = (&'static str, &'static str, Box<dyn FnMut(&mut [u8]) + 'a>);

const KEY: [u8; 32] = [0x42; 32];
const IV32: [u8; 32] = [0x24; 32];
const IV16: [u8; 16] = [0x24; 16];

fn main() {
    let min_time = Duration::from_millis(
        std::env::var("ROCK_BENCH_MIN_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(200),
    );
    let sizes: Vec<usize> = std::env::var("ROCK_BENCH_SIZES")
        .ok()
        .map(|value| {
            value
                .split(',')
                .filter_map(|size| size.trim().parse().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![64, 1024, 16384]);

    let rock = Aes256::new(&KEY);
    let rustcrypto = aes::Aes256::new_from_slice(&KEY).expect("key");
    println!(
        "rock backend: {}",
        if rock.is_hardware_accelerated() {
            "hardware (ARMv8 AES)"
        } else {
            "portable bitsliced"
        }
    );
    println!("op,size,impl,ns_per_byte,gb_per_s");

    for &size in &sizes {
        let mut buffer = vec![0x5au8; size];
        let ops: Vec<Op<'_>> = vec![
            (
                "ige-enc",
                "rock",
                Box::new(|data: &mut [u8]| ige_encrypt(&rock, &IV32, data).expect("len")),
            ),
            (
                "ige-enc",
                "aes",
                Box::new(|data: &mut [u8]| rc_ige(&rustcrypto, data, true)),
            ),
            (
                "ige-enc",
                "openssl",
                Box::new(|data: &mut [u8]| openssl_ige(data, true)),
            ),
            (
                "ige-dec",
                "rock",
                Box::new(|data: &mut [u8]| ige_decrypt(&rock, &IV32, data).expect("len")),
            ),
            (
                "ige-dec",
                "aes",
                Box::new(|data: &mut [u8]| rc_ige(&rustcrypto, data, false)),
            ),
            (
                "ige-dec",
                "openssl",
                Box::new(|data: &mut [u8]| openssl_ige(data, false)),
            ),
            (
                "ctr",
                "rock",
                Box::new(|data: &mut [u8]| Ctr::new(&rock, &IV16).apply_keystream(data)),
            ),
            (
                "ctr",
                "aes",
                Box::new(|data: &mut [u8]| rc_ctr(&rustcrypto, data)),
            ),
            (
                "ctr",
                "openssl",
                Box::new(|data: &mut [u8]| {
                    openssl_symm(openssl::symm::Cipher::aes_256_ctr(), true, data)
                }),
            ),
            (
                "cbc-enc",
                "rock",
                Box::new(|data: &mut [u8]| cbc_encrypt(&rock, &mut { IV16 }, data).expect("len")),
            ),
            (
                "cbc-enc",
                "aes",
                Box::new(|data: &mut [u8]| rc_cbc_encrypt(&rustcrypto, data)),
            ),
            (
                "cbc-enc",
                "openssl",
                Box::new(|data: &mut [u8]| {
                    openssl_symm(openssl::symm::Cipher::aes_256_cbc(), true, data)
                }),
            ),
            (
                "cbc-dec",
                "rock",
                Box::new(|data: &mut [u8]| cbc_decrypt(&rock, &mut { IV16 }, data).expect("len")),
            ),
            (
                "cbc-dec",
                "aes",
                Box::new(|data: &mut [u8]| rc_cbc_decrypt(&rustcrypto, data)),
            ),
            (
                "cbc-dec",
                "openssl",
                Box::new(|data: &mut [u8]| {
                    openssl_symm(openssl::symm::Cipher::aes_256_cbc(), false, data)
                }),
            ),
        ];
        for (op, name, mut run) in ops {
            let ns_per_byte = measure(min_time, size, || run(black_box(&mut buffer)));
            println!(
                "{op},{size},{name},{ns_per_byte:.5},{:.2}",
                1.0 / ns_per_byte
            );
        }
    }

    // Per-message cost in MTProto: one key setup plus a short IGE buffer.
    let key_setup = measure(min_time, 1, || {
        black_box(Aes256::new(black_box(&KEY)));
    });
    let key_setup_aes = measure(min_time, 1, || {
        black_box(aes::Aes256::new_from_slice(black_box(&KEY)).expect("key"));
    });
    println!("key-setup,32,rock,{key_setup:.1} ns/key");
    println!("key-setup,32,aes,{key_setup_aes:.1} ns/key");
}

/// Returns ns per byte (per call when `size` is 1) over at least `min_time`.
fn measure(min_time: Duration, size: usize, mut run: impl FnMut()) -> f64 {
    for _ in 0..10 {
        run();
    }
    let mut iterations = 0u64;
    let start = Instant::now();
    let mut batch = 1u64;
    while start.elapsed() < min_time {
        for _ in 0..batch {
            run();
        }
        iterations += batch;
        batch = (batch * 2).min(1 << 16);
    }
    start.elapsed().as_nanos() as f64 / iterations as f64 / size.max(1) as f64
}

fn xor16(block: &mut [u8], other: &[u8]) {
    for (byte, &mask) in block.iter_mut().zip(other) {
        *byte ^= mask;
    }
}

fn rc_ige(cipher: &aes::Aes256, data: &mut [u8], encrypt: bool) {
    let (first, second) = IV32.split_at(16);
    let (mut prev_out, mut prev_in) = if encrypt {
        (
            <[u8; 16]>::try_from(first).unwrap(),
            <[u8; 16]>::try_from(second).unwrap(),
        )
    } else {
        (
            <[u8; 16]>::try_from(second).unwrap(),
            <[u8; 16]>::try_from(first).unwrap(),
        )
    };
    for chunk in data.as_chunks_mut::<16>().0 {
        let input: [u8; 16] = *chunk;
        let mut block = cipher::Block::<aes::Aes256>::from(input);
        xor16(&mut block, &prev_out);
        if encrypt {
            cipher.encrypt_block(&mut block);
        } else {
            cipher.decrypt_block(&mut block);
        }
        xor16(&mut block, &prev_in);
        chunk.copy_from_slice(&block);
        prev_out.copy_from_slice(&block);
        prev_in = input;
    }
}

fn rc_ctr(cipher: &aes::Aes256, data: &mut [u8]) {
    let mut counter = u128::from_be_bytes(IV16);
    for chunk in data.chunks_mut(128) {
        let mut blocks: [cipher::Block<aes::Aes256>; 8] = core::array::from_fn(|lane| {
            cipher::Block::<aes::Aes256>::from(counter.wrapping_add(lane as u128).to_be_bytes())
        });
        counter = counter.wrapping_add(8);
        cipher.encrypt_blocks(&mut blocks);
        for (byte, &key_byte) in chunk
            .iter_mut()
            .zip(blocks.iter().flat_map(|block| block.iter()))
        {
            *byte ^= key_byte;
        }
    }
}

fn rc_cbc_encrypt(cipher: &aes::Aes256, data: &mut [u8]) {
    let mut previous = IV16;
    for chunk in data.as_chunks_mut::<16>().0 {
        xor16(chunk, &previous);
        let mut block = cipher::Block::<aes::Aes256>::from(*chunk);
        cipher.encrypt_block(&mut block);
        chunk.copy_from_slice(&block);
        previous.copy_from_slice(&block);
    }
}

fn rc_cbc_decrypt(cipher: &aes::Aes256, data: &mut [u8]) {
    let mut previous = IV16;
    for group in data.chunks_mut(128) {
        let saved: Vec<u8> = group.to_vec();
        let mut blocks: Vec<cipher::Block<aes::Aes256>> = group
            .as_chunks::<16>()
            .0
            .iter()
            .map(|chunk| cipher::Block::<aes::Aes256>::from(*chunk))
            .collect();
        cipher.decrypt_blocks(&mut blocks);
        for (index, (chunk, block)) in group
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(&blocks)
            .enumerate()
        {
            chunk.copy_from_slice(block);
            let chain = if index == 0 {
                &previous[..]
            } else {
                &saved[16 * (index - 1)..16 * index]
            };
            xor16(chunk, chain);
        }
        previous.copy_from_slice(&saved[saved.len() - 16..]);
    }
}

fn openssl_ige(data: &mut [u8], encrypt: bool) {
    use openssl::aes::{AesKey, aes_ige};
    use openssl::symm::Mode;
    let input = data.to_vec();
    let mut iv = IV32;
    if encrypt {
        let key = AesKey::new_encrypt(&KEY).unwrap();
        aes_ige(&input, data, &key, &mut iv, Mode::Encrypt);
    } else {
        let key = AesKey::new_decrypt(&KEY).unwrap();
        aes_ige(&input, data, &key, &mut iv, Mode::Decrypt);
    }
}

fn openssl_symm(cipher: openssl::symm::Cipher, encrypt: bool, data: &mut [u8]) {
    use openssl::symm::{Crypter, Mode};
    let mode = if encrypt {
        Mode::Encrypt
    } else {
        Mode::Decrypt
    };
    let mut crypter = Crypter::new(cipher, mode, &KEY, Some(&IV16)).unwrap();
    crypter.pad(false);
    let input = data.to_vec();
    let mut out = vec![0u8; data.len() + 16];
    let written = crypter.update(&input, &mut out).unwrap();
    data.copy_from_slice(&out[..written.min(data.len())]);
}
