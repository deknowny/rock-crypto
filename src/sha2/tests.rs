use std::{vec, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data, records};

fn algorithm_from_name(name: &str) -> Option<Algorithm> {
    match name {
        "SHA256" => Some(Algorithm::Sha256),
        "SHA384" => Some(Algorithm::Sha384),
        "SHA512" => Some(Algorithm::Sha512),
        _ => None,
    }
}

fn ring_algorithm(algorithm: Algorithm) -> &'static ring::digest::Algorithm {
    match algorithm {
        Algorithm::Sha256 => &ring::digest::SHA256,
        Algorithm::Sha384 => &ring::digest::SHA384,
        Algorithm::Sha512 => &ring::digest::SHA512,
    }
}

const ALL: [Algorithm; 3] = [Algorithm::Sha256, Algorithm::Sha384, Algorithm::Sha512];

/// Streams `data` through the context type for `algorithm` in the given chunk
/// lengths.
fn hash_chunked(algorithm: Algorithm, data: &[u8], chunks: &[usize]) -> Vec<u8> {
    fn run<H: Hash>(data: &[u8], chunks: &[usize]) -> Vec<u8> {
        let mut context = H::new();
        let mut offset = 0;
        for &len in chunks {
            context.update(&data[offset..offset + len]);
            offset += len;
        }
        assert_eq!(offset, data.len());
        context.finish_digest().as_bytes().to_vec()
    }
    match algorithm {
        Algorithm::Sha256 => run::<Sha256>(data, chunks),
        Algorithm::Sha384 => run::<Sha384>(data, chunks),
        Algorithm::Sha512 => run::<Sha512>(data, chunks),
    }
}

/// Runs every record of a NIST SHAVS byte-oriented `.rsp` file. `Len` is in
/// bits; the zero-length case carries a placeholder `Msg = 00` that must be
/// ignored.
fn run_shavs(file: &str, algorithm: Algorithm) -> usize {
    let mut count = 0;
    for record in records(&read_data(file)) {
        let bits: usize = record.get("Len").expect("Len").parse().expect("Len");
        assert_eq!(bits % 8, 0, "byte-oriented vectors only");
        let message = &record.bytes("Msg")[..bits / 8];
        let expected = record.bytes("MD");
        assert_eq!(
            hash_to_vec(algorithm, message),
            expected,
            "{file} Len={bits}"
        );
        count += 1;
    }
    count
}

#[test]
fn nist_shavs_short_and_long_messages() {
    // NIST CAVP SHAVS byte-oriented vectors (copied from ring's vendored
    // copy into tests/data/). ShortMsg covers every length 0..=block*8 bits
    // in bytes; LongMsg covers multi-block messages.
    for (file, algorithm, minimum) in [
        ("SHA256ShortMsg.rsp", Algorithm::Sha256, 65),
        ("SHA256LongMsg.rsp", Algorithm::Sha256, 64),
        ("SHA384ShortMsg.rsp", Algorithm::Sha384, 129),
        ("SHA384LongMsg.rsp", Algorithm::Sha384, 128),
        ("SHA512ShortMsg.rsp", Algorithm::Sha512, 129),
        ("SHA512LongMsg.rsp", Algorithm::Sha512, 128),
    ] {
        let count = run_shavs(file, algorithm);
        assert!(count >= minimum, "{file}: only {count} vectors parsed");
    }
}

#[test]
fn ring_digest_vectors_including_repeat() {
    // ring's digest_tests.txt includes FIPS 180-2 examples and repeated-input
    // cases (one million 'a'), which exercise long streaming runs.
    let mut count = 0;
    for record in records(&read_data("digest_tests.txt")) {
        let Some(algorithm) = record.get("Hash").and_then(algorithm_from_name) else {
            continue;
        };
        let input = record.bytes("Input");
        let repeat: usize = record
            .get("Repeat")
            .expect("Repeat")
            .parse()
            .expect("Repeat");
        let expected = record.bytes("Output");
        let chunks = vec![input.len(); repeat];
        let data = input.repeat(repeat);
        assert_eq!(hash_chunked(algorithm, &data, &chunks), expected);
        assert_eq!(hash_to_vec(algorithm, &data), expected);
        count += 1;
    }
    assert!(count >= 6);
}

#[test]
fn fips_180_examples() {
    // FIPS 180-4 / NIST example values for "abc" and the empty string. These
    // pin output byte order and truncation (SHA-384).
    assert_eq!(
        sha256(b"abc").to_vec(),
        hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    );
    assert_eq!(
        sha384(b"abc").to_vec(),
        hex(
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        )
    );
    assert_eq!(
        sha512(b"").to_vec(),
        hex(
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        )
    );
}

#[test]
fn padding_boundaries_match_ring() {
    // Lengths around the point where the length field no longer fits in the
    // final block (55/56 for SHA-256, 111/112 for SHA-512) and block-size
    // multiples are where padding bugs live.
    let mut rng = TestRng::new(0x5ea2_0001);
    let data = rng.bytes(400);
    for len in [
        0usize, 1, 55, 56, 57, 63, 64, 65, 111, 112, 113, 119, 120, 127, 128, 129, 191, 192, 255,
        256, 257, 383, 384,
    ] {
        for algorithm in ALL {
            let expected = ring::digest::digest(ring_algorithm(algorithm), &data[..len]);
            assert_eq!(
                hash_to_vec(algorithm, &data[..len]),
                expected.as_ref(),
                "{algorithm:?} len={len}"
            );
        }
    }
}

#[test]
fn ring_oracle_random_lengths_and_partitions() {
    // Differential test against ring::digest: random lengths 0..4096 with
    // random chunk partitions, so the buffered path, the multi-block fast
    // path, and their interleavings are all exercised.
    let mut rng = TestRng::new(0x7368_6132_6f72_6163);
    for _ in 0..300 {
        let len = rng.below(4096);
        let data = rng.bytes(len);
        let chunks = rng.partition(len, 300);
        for algorithm in ALL {
            let expected = ring::digest::digest(ring_algorithm(algorithm), &data);
            assert_eq!(hash_to_vec(algorithm, &data), expected.as_ref());
            assert_eq!(hash_chunked(algorithm, &data, &chunks), expected.as_ref());
        }
    }
}

#[test]
fn clone_forks_independent_state() {
    // Transcript hashes fork a running context; the fork must not share
    // state with the original.
    let mut original = Sha256::new();
    original.update(b"hello ");
    let mut fork = original.clone();
    fork.update(b"world");
    original.update(b"there");
    assert_eq!(fork.finish(), sha256(b"hello world"));
    assert_eq!(original.finish(), sha256(b"hello there"));
}

#[test]
fn byte_at_a_time_and_empty_updates() {
    // Single-byte and empty updates keep the buffer cursor below the block
    // length at all times.
    let data: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
    let mut context = Sha512::new();
    for byte in &data {
        context.update(&[]);
        context.update(core::slice::from_ref(byte));
    }
    assert_eq!(context.finish(), sha512(&data));
}

#[test]
fn single_bit_changes_change_digest() {
    // Negative check: flipping any bit of a two-block message must change the
    // digest (catches schedule words that are ignored by a backend).
    let mut rng = TestRng::new(0x6269_7466_6c69_7073);
    let data = rng.bytes(200);
    let reference = sha256(&data);
    let reference512 = sha512(&data);
    for bit in (0..data.len() * 8).step_by(7) {
        let mut flipped = data.clone();
        flipped[bit / 8] ^= 1 << (bit % 8);
        assert_ne!(sha256(&flipped), reference);
        assert_ne!(sha512(&flipped), reference512);
    }
}

#[test]
fn hash_trait_reports_lengths() {
    // HMAC and HKDF size their buffers from these constants.
    assert_eq!(<Sha256 as Hash>::BLOCK_LEN, 64);
    assert_eq!(<Sha256 as Hash>::OUTPUT_LEN, 32);
    assert_eq!(<Sha384 as Hash>::BLOCK_LEN, 128);
    assert_eq!(<Sha384 as Hash>::OUTPUT_LEN, 48);
    assert_eq!(<Sha512 as Hash>::BLOCK_LEN, 128);
    assert_eq!(<Sha512 as Hash>::OUTPUT_LEN, 64);
    assert_eq!(Sha384::digest(b"abc").as_bytes(), sha384(b"abc"));
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[test]
fn aarch64_backends_match_portable_compression() {
    // Direct backend parity on random multi-block inputs and random chaining
    // values, independent of buffering. Skips a backend only when the CPU
    // lacks the instructions (the dispatcher then never selects it).
    let mut rng = TestRng::new(0x6161_7263_6836_3421);
    for blocks in [1usize, 2, 3, 7, 16] {
        if asm::sha256_available() {
            let mut data = vec![[0u8; SHA256_BLOCK_LEN]; blocks];
            for block in &mut data {
                rng.fill(block);
            }
            let mut state: [u32; 8] = core::array::from_fn(|_| rng.next_u64() as u32);
            let mut expected = state;
            portable::compress256(&mut expected, &data);
            asm::compress256_for_tests(&mut state, &data);
            assert_eq!(state, expected, "sha256 blocks={blocks}");
        }
        if asm::sha512_available() {
            let mut data = vec![[0u8; SHA512_BLOCK_LEN]; blocks];
            for block in &mut data {
                rng.fill(block);
            }
            let mut state: [u64; 8] = core::array::from_fn(|_| rng.next_u64());
            let mut expected = state;
            portable::compress512(&mut expected, &data);
            asm::compress512_for_tests(&mut state, &data);
            assert_eq!(state, expected, "sha512 blocks={blocks}");
        }
    }
}

#[test]
fn portable_sha256_matches_ring_via_padding() {
    // Run the portable backend through full padding manually so it is checked
    // against ring even on targets where dispatch would pick asm.
    let mut rng = TestRng::new(0x706f_7274_6162_6c65);
    for len in [0usize, 3, 64, 100, 1000] {
        let data = rng.bytes(len);
        let mut state = SHA256_IV;
        let mut buffer = BlockBuffer::<SHA256_BLOCK_LEN>::new();
        buffer.absorb(&data, |blocks| portable::compress256(&mut state, blocks));
        buffer.pad(&((len as u64) * 8).to_be_bytes(), |blocks| {
            portable::compress256(&mut state, blocks)
        });
        let out: Vec<u8> = state.iter().flat_map(|word| word.to_be_bytes()).collect();
        assert_eq!(
            out,
            ring::digest::digest(&ring::digest::SHA256, &data).as_ref()
        );
    }
}

type Kernel512 = fn(&mut [u64; 8], &[[u8; SHA512_BLOCK_LEN]]);

/// Every SHA-512 kernel that this machine can run and that no check hides (`src/cpu.rs`).
fn kernels512() -> Vec<(&'static str, Kernel512)> {
    #[allow(unused_mut)]
    let mut kernels: Vec<(&'static str, Kernel512)> = vec![("portable", portable::compress512)];
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    if asm::sha512_available() {
        kernels.push(("aarch64", asm::compress512_for_tests));
    }
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    if avx2::available() {
        kernels.push(("avx2", avx2::compress512));
    }
    kernels
}

/// SHA-384 or SHA-512 with the given kernel: `chunks` are absorbed one after the other.
fn hash512_with(kernel: Kernel512, iv: [u64; 8], len: usize, chunks: &[&[u8]]) -> Vec<u8> {
    let mut state = iv;
    let mut buffer = BlockBuffer::<SHA512_BLOCK_LEN>::new();
    for chunk in chunks {
        buffer.absorb(chunk, |blocks| kernel(&mut state, blocks));
    }
    buffer.pad(&((len as u128) * 8).to_be_bytes(), |blocks| {
        kernel(&mut state, blocks)
    });
    state.iter().flat_map(|word| word.to_be_bytes()).collect()
}

#[test]
fn every_sha512_kernel_matches_ring_at_every_length() {
    // All lengths up to 1024, at changing alignments, whole and in random pieces, straight to each
    // kernel so that dispatch does not decide what is tested.
    let mut rng = TestRng::new(0x3531_325f_616c_6c21);
    let data = rng.bytes(1024 + 16);
    for (name, kernel) in kernels512() {
        std::println!("SHA-512 kernel under test: {name}");
        for len in 0..=1024 {
            let message = &data[len % 16..][..len];
            let mut pieces = Vec::new();
            let mut rest = message;
            for part in rng.partition(len, 300) {
                let (piece, after) = rest.split_at(part);
                pieces.push(piece);
                rest = after;
            }
            for (algorithm, iv, output_len) in [
                (&ring::digest::SHA384, SHA384_IV, SHA384_OUTPUT_LEN),
                (&ring::digest::SHA512, SHA512_IV, SHA512_OUTPUT_LEN),
            ] {
                let expected = ring::digest::digest(algorithm, message);
                let whole = hash512_with(kernel, iv, len, &[message]);
                assert_eq!(&whole[..output_len], expected.as_ref(), "{name} {len}");
                let in_pieces = hash512_with(kernel, iv, len, &pieces);
                assert_eq!(in_pieces, whole, "{name} {len}");
            }
        }
    }
}

#[test]
fn every_sha512_kernel_matches_portable_compression() {
    // Random chaining values, which no message reaches, and words of only zeros and ones, for which
    // every carry is different.
    let mut rng = TestRng::new(0x3531_325f_7374_6174);
    for (name, kernel) in kernels512() {
        for blocks in [0usize, 1, 2, 3, 7, 16] {
            for round in 0..64 {
                let mut data = vec![[0u8; SHA512_BLOCK_LEN]; blocks];
                for block in &mut data {
                    match round {
                        0 => block.fill(0),
                        1 => block.fill(0xff),
                        _ => rng.fill(block),
                    }
                }
                let mut state: [u64; 8] = match round {
                    0 => [0; 8],
                    1 => [u64::MAX; 8],
                    _ => core::array::from_fn(|_| rng.next_u64()),
                };
                let mut expected = state;
                portable::compress512(&mut expected, &data);
                kernel(&mut state, &data);
                assert_eq!(state, expected, "{name} blocks={blocks} round={round}");
            }
        }
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn sha512_kernel_follows_the_forced_choice() {
    // `scripts/kernels.py` runs all tests with each of these values. Without this check it would
    // still pass if the choice did not reach SHA-512.
    if cfg!(rock_check_only_kernel = "scalar") {
        assert!(!avx2::available());
    }
    if cfg!(any(
        rock_check_only_kernel = "avx2",
        rock_check_only_kernel = "avx512vl"
    )) {
        assert!(avx2::available());
    }
}

#[test]
fn nist_shavs_monte_carlo() {
    // SHAVS section 6.4: each digest is the hash of the three before it. A thousand of them give
    // one checkpoint, which is the seed of the next thousand.
    for (file, algorithm) in [
        ("SHA256Monte.rsp", Algorithm::Sha256),
        ("SHA384Monte.rsp", Algorithm::Sha384),
        ("SHA512Monte.rsp", Algorithm::Sha512),
    ] {
        let vectors = records(&read_data(file));
        let (seed, checkpoints) = vectors.split_first().expect("a seed");
        let mut seed = seed.bytes("Seed");
        assert_eq!(checkpoints.len(), 100, "{file}");
        for checkpoint in checkpoints {
            let len = seed.len();
            let mut last_three = seed.repeat(3);
            for _ in 0..1000 {
                let digest = hash_to_vec(algorithm, &last_three);
                last_three.copy_within(len.., 0);
                last_three[2 * len..].copy_from_slice(&digest);
            }
            seed = last_three[2 * len..].to_vec();
            assert_eq!(
                seed,
                checkpoint.bytes("MD"),
                "{file} COUNT={}",
                checkpoint.get("COUNT").expect("COUNT")
            );
        }
    }
}

#[test]
fn sha224_fips_examples() {
    // FIPS 180-2 change notice 1: one block, two blocks; plus the empty message.
    for (message, digest) in [
        (
            "",
            "d14a028c2a3a2bc9476102bb288234c415a2b01f828ea62ac5b3e42f",
        ),
        (
            "abc",
            "23097d223405d8228642a477bda255b32aadbce4bda0b3f7e36c9da7",
        ),
        (
            "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "75388b16512776cc5dba5da1fd890150b0c6455cb4f58b1952522525",
        ),
    ] {
        assert_eq!(
            super::sha224(message.as_bytes()).to_vec(),
            crate::test_util::hex(digest),
            "{message}"
        );
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn sha_extensions_match_portable_compression() {
    // Random chaining values and extreme words, independent of buffering.
    // CPUs without the extensions never select the kernel.
    if !shani::available() {
        std::eprintln!("SHA extensions are not available: kernel not tested");
        return;
    }
    let mut rng = TestRng::new(0x7836_7368_616e_6921);
    for blocks in [0usize, 1, 2, 3, 7, 16] {
        for round in 0..64 {
            let mut data = vec![[0u8; SHA256_BLOCK_LEN]; blocks];
            for block in &mut data {
                match round {
                    0 => block.fill(0),
                    1 => block.fill(0xff),
                    _ => rng.fill(block),
                }
            }
            let mut state: [u32; 8] = match round {
                0 => [0; 8],
                1 => [u32::MAX; 8],
                _ => core::array::from_fn(|_| rng.next_u64() as u32),
            };
            let mut expected = state;
            portable::compress256(&mut expected, &data);
            shani::compress256(&mut state, &data);
            assert_eq!(state, expected, "blocks={blocks} round={round}");
        }
    }
}
