use std::{vec, vec::Vec};

use super::{BLOCK_LEN, HmacSha1, OUTPUT_LEN, Sha1, VerifyError, digest, hmac_sha1};

fn hex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("hex digit"))
        .collect()
}

/// Deterministic xorshift generator so oracle failures are reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

/// Hashes `data` through randomly sized `update` calls, including empty ones.
fn chunked_digest(data: &[u8], rng: &mut Rng) -> [u8; OUTPUT_LEN] {
    let mut hasher = Sha1::new();
    let mut rest = data;
    while !rest.is_empty() {
        let take = rng.below(rest.len().min(150) + 1);
        hasher.update(&rest[..take]);
        rest = &rest[take..];
    }
    hasher.finalize()
}

#[test]
fn fips_180_examples() {
    // FIPS 180-4 / FIPS 180-2 Appendix A worked examples: one block, two
    // blocks (padding spills into a second block), and one million 'a'.
    assert_eq!(
        digest(b"abc").to_vec(),
        hex("a9993e364706816aba3e25717850c26c9cd0d89d")
    );
    assert_eq!(
        digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq").to_vec(),
        hex("84983e441c3bd26ebaae4aa1f95129e5e54670f1")
    );
    let million = vec![b'a'; 1_000_000];
    assert_eq!(
        digest(&million).to_vec(),
        hex("34aa973cd4c4daa4f61eeb2bdbad27316534016f")
    );
}

#[test]
fn empty_message() {
    // The empty message hashes a single padding-only block.
    assert_eq!(
        digest(b"").to_vec(),
        hex("da39a3ee5e6b4b0d3255bfef95601890afd80709")
    );
    assert_eq!(Sha1::new().finalize(), digest(b""));
}

/// Runs every `Len`/`Msg`/`MD` record of a NIST SHAVS byte-oriented file.
fn run_shavs(file: &str) -> usize {
    let mut count = 0;
    let mut len_bits = None;
    let mut message = None;
    for line in file.lines() {
        let line = line.trim();
        if let Some(value) = line.strip_prefix("Len = ") {
            len_bits = Some(value.parse::<usize>().expect("Len"));
        } else if let Some(value) = line.strip_prefix("Msg = ") {
            message = Some(hex(value));
        } else if let Some(value) = line.strip_prefix("MD = ") {
            let len_bytes = len_bits.take().expect("Len before MD") / 8;
            let mut message = message.take().expect("Msg before MD");
            // SHAVS writes "00" for the empty message; Len is authoritative.
            message.truncate(len_bytes);
            assert_eq!(
                digest(&message).to_vec(),
                hex(value),
                "Len = {}",
                len_bytes * 8
            );
            count += 1;
        }
    }
    count
}

#[test]
fn nist_shavs_short_messages() {
    // CAVS 11.0 SHA1ShortMsg: every length from 0 to 512 bits in bytes,
    // covering all padding boundaries of the first two blocks.
    let count = run_shavs(include_str!("../../tests/data/SHA1ShortMsg.rsp"));
    assert_eq!(count, 65);
}

#[test]
fn nist_shavs_long_messages() {
    // CAVS 11.0 SHA1LongMsg: multi-block messages up to 51,200 bits.
    let count = run_shavs(include_str!("../../tests/data/SHA1LongMsg.rsp"));
    assert_eq!(count, 64);
}

#[test]
fn padding_boundaries_match_ring() {
    // Lengths 55/56 and 63/64/65 select between one and two padding blocks;
    // these are exactly the branches of `finalize`.
    for len in [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129] {
        let data = (0..len).map(|value| value as u8).collect::<Vec<_>>();
        let expected = ring::digest::digest(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY, &data);
        assert_eq!(digest(&data).as_slice(), expected.as_ref(), "len {len}");
    }
}

#[test]
fn ring_oracle_random_lengths_and_chunkings() {
    // Differential test against ring's independent SHA-1 over random lengths
    // 0..2000 with random update partitions, so buffering at every offset is
    // exercised.
    let mut rng = Rng(0x5eed_1234_abcd_0001);
    for _ in 0..600 {
        let len = rng.below(2000);
        let data = rng.bytes(len);
        let expected = ring::digest::digest(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY, &data);
        assert_eq!(digest(&data).as_slice(), expected.as_ref(), "len {len}");
        assert_eq!(
            chunked_digest(&data, &mut rng).as_slice(),
            expected.as_ref(),
            "chunked len {len}"
        );
    }
}

#[test]
fn byte_at_a_time_matches_one_shot() {
    // Single-byte updates walk the partial-block buffer through every fill
    // level, including the exact-block flush.
    let data = (0..3 * BLOCK_LEN + 7)
        .map(|value| (value * 7) as u8)
        .collect::<Vec<_>>();
    let mut hasher = Sha1::new();
    for byte in &data {
        hasher.update(core::slice::from_ref(byte));
    }
    assert_eq!(hasher.finalize(), digest(&data));
}

#[test]
fn clone_continues_shared_prefix() {
    // MTProto hashes several messages sharing a prefix; a cloned hasher must
    // be independent of the original after the split.
    let mut prefix = Sha1::new();
    prefix.update(b"shared prefix ");
    let mut left = prefix.clone();
    left.update(b"left");
    prefix.update(b"right");
    assert_eq!(left.finalize(), digest(b"shared prefix left"));
    assert_eq!(prefix.finalize(), digest(b"shared prefix right"));
}

#[test]
fn single_bit_change_changes_digest() {
    // Negative check: a flipped input bit must not collide with the original.
    let mut data = [0u8; 100];
    let original = digest(&data);
    data[99] ^= 1;
    assert_ne!(digest(&data), original);
}

#[test]
fn rfc_2202_hmac_sha1_vectors() {
    // RFC 2202 section 3 test cases 1, 2, 3, 6 and 7: short key, ASCII key,
    // repeated data, and keys longer than one block (hashed first).
    let cases: [(Vec<u8>, Vec<u8>, &str); 5] = [
        (
            vec![0x0b; 20],
            b"Hi There".to_vec(),
            "b617318655057264e28bc0b6fb378c8ef146be00",
        ),
        (
            b"Jefe".to_vec(),
            b"what do ya want for nothing?".to_vec(),
            "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79",
        ),
        (
            vec![0xaa; 20],
            vec![0xdd; 50],
            "125d7342b9ac11cd91a39af48aa17b4f63f175d3",
        ),
        (
            vec![0xaa; 80],
            b"Test Using Larger Than Block-Size Key - Hash Key First".to_vec(),
            "aa4ae5e15272d00e95705637ce8a3b55ed402112",
        ),
        (
            vec![0xaa; 80],
            b"Test Using Larger Than Block-Size Key and Larger Than One Block-Size Data".to_vec(),
            "e8e99d0f45237d786d6bbaa7965c7808bbff1a91",
        ),
    ];
    for (key, message, expected) in cases {
        assert_eq!(hmac_sha1(&key, &message).to_vec(), hex(expected));
    }
}

#[test]
fn ring_hmac_oracle_random_keys() {
    // Key lengths straddle the 64-byte block (pad vs hash-first) and messages
    // use random chunking through the streaming context.
    let mut rng = Rng(0x00dd_c0ff_ee77);
    for round in 0..300 {
        let key_len = rng.below(150);
        let key = rng.bytes(key_len);
        let message_len = rng.below(700);
        let message = rng.bytes(message_len);
        let ring_key = ring::hmac::Key::new(ring::hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, &key);
        let expected = ring::hmac::sign(&ring_key, &message);

        let mut context = HmacSha1::new(&key);
        let mut rest = message.as_slice();
        while !rest.is_empty() {
            let take = rng.below(rest.len() + 1);
            context.update(&rest[..take]);
            rest = &rest[take..];
        }
        let verifier = context.clone();
        assert_eq!(
            context.finalize().as_slice(),
            expected.as_ref(),
            "round {round}"
        );
        assert_eq!(verifier.verify(expected.as_ref()), Ok(()));
    }
}

#[test]
fn hmac_verify_rejects_wrong_and_truncated_tags() {
    // Tamper checks: a flipped tag bit, a truncated tag, an empty tag, and a
    // different key must all fail verification.
    let tag = hmac_sha1(b"key", b"message");
    let mut flipped = tag;
    flipped[OUTPUT_LEN - 1] ^= 0x80;

    let context = || {
        let mut context = HmacSha1::new(b"key");
        context.update(b"message");
        context
    };
    assert_eq!(context().verify(&tag), Ok(()));
    assert_eq!(context().verify(&flipped), Err(VerifyError));
    assert_eq!(context().verify(&tag[..10]), Err(VerifyError));
    assert_eq!(context().verify(&[]), Err(VerifyError));
    let mut other_key = HmacSha1::new(b"kez");
    other_key.update(b"message");
    assert_eq!(other_key.verify(&tag), Err(VerifyError));
}

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn hardware_matches_portable_compression() {
    use super::{asm, compress_portable};

    // Random chaining values and extreme words, independent of buffering.
    // CPUs without the instructions never select the kernel.
    if !asm::available() {
        std::eprintln!("SHA-1 instructions are not available: kernel not tested");
        return;
    }
    let mut rng = Rng(0x7368_6131_6877_2121);
    for blocks in [0usize, 1, 2, 3, 7, 16] {
        for round in 0..64 {
            let bytes = match round {
                0 => std::vec![0u8; blocks * BLOCK_LEN],
                1 => std::vec![0xffu8; blocks * BLOCK_LEN],
                _ => rng.bytes(blocks * BLOCK_LEN),
            };
            let data = bytes.as_chunks::<BLOCK_LEN>().0;
            let mut state: [u32; 5] = match round {
                0 => [0; 5],
                1 => [u32::MAX; 5],
                _ => core::array::from_fn(|_| rng.next() as u32),
            };
            let mut expected = state;
            for block in data {
                compress_portable(&mut expected, block);
            }
            asm::compress(&mut state, data);
            assert_eq!(state, expected, "blocks={blocks} round={round}");
        }
    }
}
