use std::{vec, vec::Vec};

use super::*;

const P1305: [u64; 3] = [0xffff_ffff_ffff_fffb, 0xffff_ffff_ffff_ffff, 0x3];

// Tests keep small local hex decoders instead of adding a dependency. The
// vectors are static and should fail fast if their encoded lengths drift.
fn hex<const N: usize>(input: &str) -> [u8; N] {
    assert_eq!(input.len(), N * 2);
    let mut out = [0u8; N];
    for (index, chunk) in input.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let hi = (chunk[0] as char).to_digit(16).expect("hex") as u8;
        let lo = (chunk[1] as char).to_digit(16).expect("hex") as u8;
        out[index] = (hi << 4) | lo;
    }
    out
}

fn hex_vec(input: &str) -> Vec<u8> {
    assert_eq!(input.len() % 2, 0);
    let mut out = Vec::with_capacity(input.len() / 2);
    for chunk in input.as_bytes().as_chunks::<2>().0 {
        let hi = (chunk[0] as char).to_digit(16).expect("hex") as u8;
        let lo = (chunk[1] as char).to_digit(16).expect("hex") as u8;
        out.push((hi << 4) | lo);
    }
    out
}

#[test]
fn rfc_8439_test_vector() {
    // RFC 8439 is the interoperability baseline for standalone Poly1305. A
    // failure here points at clamping, padding, multiplication, or serialization.
    let key = hex("85d6be7857556d337f4452fe42d506a8\
         0103808afb0db2fd4abff6af4149f51b");
    let tag = sign(key, b"Cryptographic Forum Research Group");

    assert_eq!(tag.as_bytes(), &hex("a8061dc1305136c6c22b8baf0c0127a9"));
}

#[test]
fn boring_ssl_and_openssl_regression_vectors() {
    // These vectors exercise near-modulus carries, partial final blocks, and
    // final reduction cases covered by mature reference implementations.
    let vectors = [
        (
            "2d773be37adb1e4d683bf0075e79c4ee037918535a7f99ccb7040fb5f5f43aea",
            "89dab80b7717c1db5db437860a3f70218e93e1b8f461fb677f16f35f6f87e2a9\
             1c99bc3a47ace47640cc95c345be5ecca5a3523c35cc01893af0b64a620334\
             270372ec12482d1b1e363561698a578b359803495bb4e2ef1930b17a5190\
             b580f141300df30adbeca28f6427a8bc1a999fd51c554a017d095d8c3e\
             3127daf9f595",
            "c85d15ed44c378d6b00e23064c7bcd51",
        ),
        (
            "0200000000000000000000000000000000000000000000000000000000000000",
            "fdffffffffffffffffffffffffffffff",
            "faffffffffffffffffffffffffffffff",
        ),
        (
            "0100000000000000040000000000000000000000000000000000000000000000",
            "e33594d7505e43b900000000000000003394d7505e4379cd0100000000000000\
             0000000000000000000000000000000001000000000000000000000000000000",
            "14000000000000005500000000000000",
        ),
        (
            "0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c",
            "02fc",
            "06120c0c0c0c0c0c0c0c0c0c0c0c0c0c",
        ),
    ];

    for (key, input, expected) in vectors {
        let key = hex(key);
        let input = hex_vec(&input.replace([' ', '\n'], ""));
        let tag = sign(key, &input);

        assert_eq!(tag.as_bytes(), &hex(expected));
    }
}

#[test]
fn empty_message_uses_pad_as_tag() {
    // With no message blocks, the accumulator stays zero, so the tag is exactly
    // the second half of the one-time key modulo 2^128.
    let key = hex("00000000000000000000000000000000\
         0102030405060708090a0b0c0d0e0f10");
    let tag = sign(key, b"");

    assert_eq!(tag.as_bytes(), &hex("0102030405060708090a0b0c0d0e0f10"));
}

#[test]
fn verify_accepts_matching_tag() {
    // Verification is the supported MAC-checking API. It must use the same
    // signing path but compare tags through the crate constant-time comparison
    // helper instead of relying on `Tag == Tag`.
    let key = hex("1c9240a5eb55d38af333888604f6b5f0\
         473917c1402b80099dca5cbc207075c0");
    let message = b"verified message";
    let tag = sign(key, message);

    assert_eq!(verify(key, message, &tag), Ok(()));
}

#[test]
fn verify_rejects_changed_message() {
    // Failed verification returns a detail-free error. The caller should not be
    // told whether the key, message, or expected tag was responsible.
    let key = [0x11u8; KEY_LEN];
    let tag = sign(key, b"message");

    assert_eq!(verify(key, b"messagf", &tag), Err(VerifyError));
}

#[test]
fn key_can_be_copied_from_exact_length_slice() {
    // Slice construction is the flexible API path for protocol code that keeps
    // key material in byte buffers. It must copy only exact-length keys.
    let bytes = [0xa5u8; KEY_LEN];
    let key = Key::copy_from_slice(&bytes).expect("exactly 32 bytes");

    assert_eq!(key.expose_bytes_for_tests(), &bytes);
}

#[test]
fn key_rejects_wrong_length_slices() {
    // Poly1305 has no variable-length key encoding. Accepting truncated or
    // extended keys would make caller bugs silent.
    assert!(matches!(
        Key::copy_from_slice(&[0u8; KEY_LEN - 1]),
        Err(InvalidKeyLength)
    ));
    assert!(matches!(
        Key::copy_from_slice(&[0u8; KEY_LEN + 1]),
        Err(InvalidKeyLength)
    ));
}

#[test]
fn streaming_matches_one_shot_for_varied_chunking() {
    // Streaming must only partition the same message. Chunk sizes around the
    // 16-byte block size stress buffered partial-block transitions.
    let key = hex("1c9240a5eb55d38af333888604f6b5f0\
         473917c1402b80099dca5cbc207075c0");
    let message = b"'Twas brillig, and the slithy toves\nDid gyre and gimble in the wabe";
    let expected = sign(key, message);

    for chunk_size in 1..33 {
        let mut context = Context::new(key);
        for chunk in message.chunks(chunk_size) {
            context.update(chunk);
        }

        assert_eq!(context.finish().as_bytes(), expected.as_bytes());
    }
}

#[test]
fn streaming_matches_one_shot_for_long_pseudorandom_partitions() {
    // Deterministic pseudorandom partitions exercise public chunk-boundary
    // handling across empty, partial, exact-block, and long messages.
    let mut seed = 0x1319_8a2e_0370_7344u64;

    for message_len in [
        0usize, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
        513, 1023, 1024, 2048,
    ] {
        let mut key = [0u8; KEY_LEN];
        fill_pseudorandom(&mut seed, &mut key);

        let mut message = vec![0u8; message_len];
        fill_pseudorandom(&mut seed, &mut message);

        let expected = sign(key, &message);
        let mut context = Context::new(key);
        let mut offset = 0;

        while offset < message.len() {
            let chunk_len = (next_pseudorandom(&mut seed) as usize % 71) + 1;
            let end = (offset + chunk_len).min(message.len());
            context.update(&message[offset..end]);
            offset = end;
        }

        assert_eq!(
            context.finish().as_bytes(),
            expected.as_bytes(),
            "message_len={message_len}"
        );
    }
}

#[test]
fn differential_against_slow_reference_formula() {
    // The reference below is intentionally slow and structurally different from
    // the production 5x26 backend, so it catches mistakes shared patterns might
    // otherwise hide.
    let mut seed = 0x1234_5678_9abc_def0u64;

    for message_len in (0..=256).chain([511, 512, 513, 1023, 1024, 2048, 2049]) {
        let mut key_bytes = [0u8; KEY_LEN];
        fill_pseudorandom(&mut seed, &mut key_bytes);

        let mut message = vec![0u8; message_len];
        fill_pseudorandom(&mut seed, &mut message);

        assert_eq!(
            sign(key_bytes, &message).as_bytes(),
            &reference_poly1305(&key_bytes, &message),
            "message_len={message_len}"
        );
    }
}

#[test]
fn detects_message_changes() {
    // This is a basic regression guard that message bytes actually feed the
    // authenticator state; it is not a collision-resistance test.
    let key = [9u8; KEY_LEN];

    assert_ne!(
        sign(key, b"message").as_bytes(),
        sign(key, b"messagf").as_bytes()
    );
}

#[test]
fn portable_dispatch_matches_reference_backend() {
    // The public entry point must produce exactly the reference backend result.
    let mut seed = 0xfedc_ba98_7654_3210u64;

    for message_len in (0..=192).chain([255, 256, 257, 511, 512, 1024, 4096]) {
        let mut key = [0u8; KEY_LEN];
        fill_pseudorandom(&mut seed, &mut key);

        let mut message = vec![0u8; message_len];
        fill_pseudorandom(&mut seed, &mut message);

        assert_eq!(
            sign(key, &message).as_bytes(),
            &super::portable::sign(&key, &message),
            "message_len={message_len}"
        );
    }
}

fn fill_pseudorandom(seed: &mut u64, out: &mut [u8]) {
    for byte in out {
        *byte = (next_pseudorandom(seed) >> 56) as u8;
    }
}

fn next_pseudorandom(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn reference_poly1305(key: &[u8; KEY_LEN], message: &[u8]) -> [u8; TAG_LEN] {
    // Use three little-endian 64-bit limbs for the 130-bit field instead of the
    // production 5x26 representation. Independence matters more than speed here.
    let mut r = le_bytes_to_limbs(&key[..16]);
    r[0] &= 0x0fff_fffc_0fff_ffff;
    r[1] &= 0x0fff_fffc_0fff_fffc;
    r[2] &= 0x0000_0000_0fff_fffc;

    let mut acc = [0u64; 3];
    for block in message.chunks(16) {
        let mut n = le_bytes_to_limbs(block);
        set_bit(&mut n, block.len() * 8);
        acc = add_mod(acc, n);
        acc = mul_mod(acc, r);
    }

    let pad = le_bytes_to_limbs(&key[16..32]);
    limbs_to_16(add_128(acc, pad))
}

fn le_bytes_to_limbs(input: &[u8]) -> [u64; 3] {
    let mut out = [0u64; 3];
    for (index, &byte) in input.iter().enumerate() {
        out[index / 8] |= u64::from(byte) << ((index % 8) * 8);
    }
    out
}

fn limbs_to_16(input: [u64; 3]) -> [u8; TAG_LEN] {
    let mut out = [0u8; TAG_LEN];
    for (index, byte) in out.iter_mut().enumerate() {
        *byte = (input[index / 8] >> ((index % 8) * 8)) as u8;
    }
    out
}

fn set_bit(value: &mut [u64; 3], bit: usize) {
    value[bit / 64] |= 1u64 << (bit % 64);
}

fn add_mod(left: [u64; 3], right: [u64; 3]) -> [u64; 3] {
    conditional_sub_p(add(left, right))
}

fn add_128(left: [u64; 3], right: [u64; 3]) -> [u64; 3] {
    let (word0, carry0) = left[0].overflowing_add(right[0]);
    let (word1, carry1) = left[1].overflowing_add(right[1]);
    let (word1, carry2) = word1.overflowing_add(u64::from(carry0));
    [
        word0,
        word1,
        left[2] + right[2] + u64::from(carry1) + u64::from(carry2),
    ]
}

fn add(left: [u64; 3], right: [u64; 3]) -> [u64; 3] {
    let (word0, carry0) = left[0].overflowing_add(right[0]);
    let (word1, carry1) = left[1].overflowing_add(right[1]);
    let (word1, carry2) = word1.overflowing_add(u64::from(carry0));
    let word2 = left[2] + right[2] + u64::from(carry1) + u64::from(carry2);
    [word0, word1, word2]
}

fn mul_mod(left: [u64; 3], right: [u64; 3]) -> [u64; 3] {
    reduce_wide(mul_wide(left, right))
}

fn mul_wide(left: [u64; 3], right: [u64; 3]) -> [u64; 6] {
    // Schoolbook multiplication by scanning bits is deliberately simple. This
    // function runs only in tests, so clarity beats performance.
    let mut out = [0u64; 6];
    for bit in 0..130 {
        if ((right[bit / 64] >> (bit % 64)) & 1) == 1 {
            add_shifted(&mut out, left, bit);
        }
    }
    out
}

fn add_shifted(out: &mut [u64; 6], value: [u64; 3], shift: usize) {
    let word_shift = shift / 64;
    let bit_shift = shift % 64;
    let mut carry = 0u128;

    for (index, &word) in value.iter().enumerate() {
        let shifted = if bit_shift == 0 {
            u128::from(word)
        } else {
            u128::from(word) << bit_shift
        };
        let out_index = word_shift + index;
        let low = shifted & u128::from(u64::MAX);
        let high = shifted >> 64;
        let sum = u128::from(out[out_index]) + low + carry;
        out[out_index] = sum as u64;
        carry = (sum >> 64) + high;
    }

    let mut out_index = word_shift + 3;
    while carry != 0 {
        let sum = u128::from(out[out_index]) + (carry & u128::from(u64::MAX));
        out[out_index] = sum as u64;
        carry = (carry >> 64) + (sum >> 64);
        out_index += 1;
    }
}

fn reduce_wide(input: [u64; 6]) -> [u64; 3] {
    // Bitwise long division keeps reduction independent from the production
    // carry chain and final conditional subtraction.
    let mut remainder = [0u64; 3];
    for bit in (0..384).rev() {
        shift_left_one(&mut remainder);
        if wide_bit(input, bit) {
            remainder[0] |= 1;
        }
        remainder = conditional_sub_p(remainder);
    }
    remainder
}

fn shift_left_one(value: &mut [u64; 3]) {
    let carry0 = value[0] >> 63;
    let carry1 = value[1] >> 63;
    value[0] <<= 1;
    value[1] = (value[1] << 1) | carry0;
    value[2] = ((value[2] << 1) | carry1) & 0x7;
}

fn wide_bit(input: [u64; 6], bit: usize) -> bool {
    ((input[bit / 64] >> (bit % 64)) & 1) == 1
}

fn conditional_sub_p(value: [u64; 3]) -> [u64; 3] {
    match cmp_130(value, P1305) {
        core::cmp::Ordering::Less => value,
        _ => sub(value, P1305),
    }
}

fn cmp_130(left: [u64; 3], right: [u64; 3]) -> core::cmp::Ordering {
    for index in (0..3).rev() {
        let left_word = if index == 2 {
            left[index] & 0x7
        } else {
            left[index]
        };
        let right_word = if index == 2 {
            right[index] & 0x7
        } else {
            right[index]
        };
        match left_word.cmp(&right_word) {
            core::cmp::Ordering::Equal => {}
            ordering => return ordering,
        }
    }
    core::cmp::Ordering::Equal
}

fn sub(left: [u64; 3], right: [u64; 3]) -> [u64; 3] {
    let (word0, borrow0) = left[0].overflowing_sub(right[0]);
    let (word1, borrow1) = left[1].overflowing_sub(right[1]);
    let (word1, borrow2) = word1.overflowing_sub(u64::from(borrow0));
    let word2 = left[2] - right[2] - u64::from(borrow1) - u64::from(borrow2);
    [word0, word1, word2]
}

/// The 64-bit (44-bit limb, two-block) scalar backend against the 5x26 reference on
/// worst-case limb values: an all-ones key (largest clamped `r`, pad forcing the final
/// carry), all-ones and all-zero messages, odd and even block counts (pair loop plus single
/// block) and random update partitions.
#[test]
fn wide_context_matches_reference_on_extreme_values() {
    let mut seed = 0x5eed_u64;
    for key in [[0xffu8; KEY_LEN], [0u8; KEY_LEN], {
        let mut key = [0xffu8; KEY_LEN];
        key[16..].fill(0);
        key
    }] {
        for fill in [0x00u8, 0xff] {
            for message_len in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 64, 65, 1000, 4097] {
                let message = vec![fill; message_len];
                let expected = super::portable::sign(&key, &message);
                let mut context = Context::new(key);
                let mut rest = &message[..];
                while !rest.is_empty() {
                    let mut step = [0u8; 1];
                    fill_pseudorandom(&mut seed, &mut step);
                    let take = (usize::from(step[0]) % 70).min(rest.len());
                    context.update(&rest[..take]);
                    rest = &rest[take..];
                }
                assert_eq!(context.finish().as_bytes(), &expected, "len {message_len}");
                assert_eq!(sign(key, &message).as_bytes(), &expected);
            }
        }
    }
}

/// The state for the AEAD against the 5x26 reference: numbers and pairs, the largest clamped `r`
/// and blocks that carry the most, and accumulators around the modulus `2^130 - 5`.
#[test]
fn aead_blocks_match_reference() {
    let mut seed = 0x0a3a_d5ee_u64;
    let mut keys = vec![[0xffu8; KEY_LEN], [0u8; KEY_LEN]];
    for r in [1u8, 2, 4] {
        for pad in [0u8, 0xff] {
            // With such an `r` the accumulator is what the blocks make it.
            let mut key = [pad; KEY_LEN];
            key[..16].fill(0);
            key[0] = r;
            keys.push(key);
        }
    }
    for _ in 0..8 {
        let mut key = [0u8; KEY_LEN];
        fill_pseudorandom(&mut seed, &mut key);
        keys.push(key);
    }
    for key in keys {
        for round in 0..200usize {
            let mut message = vec![0u8; 16 * (round % 12) + round % 17];
            fill_pseudorandom(&mut seed, &mut message);
            for block in message.chunks_mut(16) {
                // `2^128 - 8 + x` for a small `x`, all ones, all zeros, or random.
                match next_pseudorandom(&mut seed) % 8 {
                    0..3 => {
                        block.fill(0xff);
                        block[0] = 0xf8 | (next_pseudorandom(&mut seed) as u8 & 7);
                    }
                    3 => block.fill(0xff),
                    4 => block.fill(0),
                    _ => {}
                }
            }
            let mut blocks = Blocks::new(&key);
            blocks.absorb(&message);
            // `absorb` pads with zeros to a whole block.
            message.resize(message.len().next_multiple_of(16), 0);
            let expected = super::portable::sign(&key, &message);
            assert_eq!(blocks.finish(), expected, "{key:02x?} {message:02x?}");
        }
    }
}

/// Eight blocks at once against the 5x26 reference, from accumulators that single blocks made.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn eight_lanes_match_reference() {
    if !crate::cpu::avx512_ifma() {
        return;
    }
    let mut seed = 0x1f3a_u64;
    for round in 0..3000usize {
        let mut key = [0u8; KEY_LEN];
        fill_pseudorandom(&mut seed, &mut key);
        match round % 4 {
            0 => key[..16].fill(0xff),
            1 => key[..16].copy_from_slice(&(round as u128 % 5).to_le_bytes()),
            _ => {}
        }
        let single = 16 * (round % 5);
        let mut message = vec![0u8; single + 128 * (1 + round % 9)];
        fill_pseudorandom(&mut seed, &mut message);
        for block in message.chunks_mut(16) {
            match next_pseudorandom(&mut seed) % 5 {
                0..2 => block.fill(0xff),
                2 => {
                    block.fill(0xff);
                    block[0] = 0xf8 | (next_pseudorandom(&mut seed) as u8 & 7);
                }
                3 => block.fill(0),
                _ => {}
            }
        }
        let mut blocks = Blocks::new(&key);
        blocks.absorb(&message[..single]);
        let (first, rest) = message[single..]
            .as_chunks::<128>()
            .0
            .split_first()
            .unwrap();
        // SAFETY: the features were checked above.
        unsafe {
            let mut lanes = EightLanes::start(&blocks, first);
            for part in rest {
                lanes.absorb(part);
            }
            lanes.finish(&mut blocks);
        }
        let expected = super::portable::sign(&key, &message);
        assert_eq!(blocks.finish(), expected, "round {round}");
    }
}
