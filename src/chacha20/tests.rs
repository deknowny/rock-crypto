use std::vec::Vec;

use super::{CounterOverflow, KEY_LEN, NONCE_LEN, Nonce, apply_keystream, keystream_block};

#[test]
fn rfc_8439_block_function_vector() {
    // RFC 8439 section 2.3.2 fixes the key, counter, nonce, and complete
    // 64-byte block output. This catches word-order, endian, and diagonal-round
    // mistakes in both portable and architecture backends.
    let mut key = [0u8; KEY_LEN];
    for (index, byte) in key.iter_mut().enumerate() {
        *byte = index as u8;
    }
    let nonce = [
        0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x4a, 0x00, 0x00, 0x00, 0x00,
    ];

    assert_eq!(
        keystream_block(key, 1, nonce),
        [
            0x10, 0xf1, 0xe7, 0xe4, 0xd1, 0x3b, 0x59, 0x15, 0x50, 0x0f, 0xdd, 0x1f, 0xa3, 0x20,
            0x71, 0xc4, 0xc7, 0xd1, 0xf4, 0xc7, 0x33, 0xc0, 0x68, 0x03, 0x04, 0x22, 0xaa, 0x9a,
            0xc3, 0xd4, 0x6c, 0x4e, 0xd2, 0x82, 0x64, 0x46, 0x07, 0x9f, 0xaa, 0x09, 0x14, 0xc2,
            0xd7, 0x05, 0xd9, 0x8b, 0x02, 0xa2, 0xb5, 0x12, 0x9c, 0xd1, 0xde, 0x16, 0x4e, 0xb9,
            0xcb, 0xd0, 0x83, 0xe8, 0xa2, 0x50, 0x3c, 0x4e,
        ]
    );
}

#[test]
fn rfc_8439_encryption_vector() {
    // RFC 8439 section 2.4.2 exercises streaming across multiple blocks and a
    // non-zero initial counter. The API is in-place, so the expected ciphertext
    // is compared after XORing the plaintext buffer.
    let key = [
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e,
        0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
        0x1e, 0x1f,
    ];
    let nonce = Nonce::new([
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4a, 0x00, 0x00, 0x00, 0x00,
    ]);
    let mut buffer = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.".to_vec();

    apply_keystream(key, nonce, 1, &mut buffer).expect("counter range");

    assert_eq!(
        buffer,
        [
            0x6e, 0x2e, 0x35, 0x9a, 0x25, 0x68, 0xf9, 0x80, 0x41, 0xba, 0x07, 0x28, 0xdd, 0x0d,
            0x69, 0x81, 0xe9, 0x7e, 0x7a, 0xec, 0x1d, 0x43, 0x60, 0xc2, 0x0a, 0x27, 0xaf, 0xcc,
            0xfd, 0x9f, 0xae, 0x0b, 0xf9, 0x1b, 0x65, 0xc5, 0x52, 0x47, 0x33, 0xab, 0x8f, 0x59,
            0x3d, 0xab, 0xcd, 0x62, 0xb3, 0x57, 0x16, 0x39, 0xd6, 0x24, 0xe6, 0x51, 0x52, 0xab,
            0x8f, 0x53, 0x0c, 0x35, 0x9f, 0x08, 0x61, 0xd8, 0x07, 0xca, 0x0d, 0xbf, 0x50, 0x0d,
            0x6a, 0x61, 0x56, 0xa3, 0x8e, 0x08, 0x8a, 0x22, 0xb6, 0x5e, 0x52, 0xbc, 0x51, 0x4d,
            0x16, 0xcc, 0xf8, 0x06, 0x81, 0x8c, 0xe9, 0x1a, 0xb7, 0x79, 0x37, 0x36, 0x5a, 0xf9,
            0x0b, 0xbf, 0x74, 0xa3, 0x5b, 0xe6, 0xb4, 0x0b, 0x8e, 0xed, 0xf2, 0x78, 0x5e, 0x42,
            0x87, 0x4d,
        ]
    );
}

#[test]
fn apply_keystream_is_its_own_inverse() {
    // Stream ciphers decrypt by applying the same keystream again. This covers
    // tail lengths that are not exact multiples of 64 bytes.
    let key = [7u8; KEY_LEN];
    let nonce = [3u8; NONCE_LEN];
    let mut buffer = (0..137).map(|value| value as u8).collect::<Vec<_>>();
    let original = buffer.clone();

    apply_keystream(key, nonce, 9, &mut buffer).expect("first pass");
    assert_ne!(buffer, original);
    apply_keystream(key, nonce, 9, &mut buffer).expect("second pass");

    assert_eq!(buffer, original);
}

#[test]
fn rejects_counter_overflow() {
    // Starting at the final 32-bit counter value permits exactly one block.
    // Anything longer would repeat or wrap the block counter, so it is rejected.
    let key = [0u8; KEY_LEN];
    let nonce = [0u8; NONCE_LEN];
    let mut one_block = [0u8; 64];
    let mut too_long = [0u8; 65];

    assert_eq!(
        apply_keystream(key, nonce, u32::MAX, &mut one_block),
        Ok(())
    );
    assert_eq!(
        apply_keystream(key, nonce, u32::MAX, &mut too_long),
        Err(CounterOverflow)
    );
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[test]
fn aarch64_backend_matches_portable_block() {
    // The public block function dispatches to the AArch64 backend in this cfg.
    // Compare it directly against the portable source-of-truth for varied
    // counters to catch vector lane rotation mistakes.
    let key = [0x42u8; KEY_LEN];
    let nonce = [0x24u8; NONCE_LEN];

    for counter in [0, 1, 7, 256, u32::MAX] {
        assert_eq!(
            super::keystream_block(key, counter, nonce),
            super::portable::block(&key, counter, &nonce)
        );
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[test]
fn aarch64_stream_matches_portable_for_long_lengths() {
    // The block-level test above is not enough for multiblock assembly:
    // long-message dispatch uses separate xor4/xor5 kernels and counter
    // handoff logic. These boundary lengths catch wrong round counts,
    // feed-forward placement, and tail counter mistakes.
    let key = [0x5au8; KEY_LEN];
    let nonce = [0xa5u8; NONCE_LEN];

    for len in [
        192, 256, 320, 384, 511, 512, 513, 576, 640, 704, 960, 1024, 1088, 1216, 1600, 4096,
    ] {
        let mut actual = (0..len).map(|value| value as u8).collect::<Vec<_>>();
        let mut expected = actual.clone();

        super::asm::apply_keystream(&key, &nonce, 17, &mut actual);
        for (block_index, chunk) in expected.chunks_mut(super::BLOCK_LEN).enumerate() {
            let block = super::portable::block(&key, 17 + block_index as u32, &nonce);
            for (byte, key_byte) in chunk.iter_mut().zip(block) {
                *byte ^= key_byte;
            }
        }

        assert_eq!(actual, expected, "length {len}");
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[test]
fn aarch64_xor8_matches_portable_for_long_lengths() {
    // The 512-byte case exercises exactly one 2-scalar-plus-6-NEON group;
    // larger sizes exercise counter advancement across repeated groups.
    let key = [0x33u8; KEY_LEN];
    let nonce = [0xccu8; NONCE_LEN];

    for len in [512, 513, 1024, 1536, 4096] {
        let mut actual = (0..len).map(|value| value as u8).collect::<Vec<_>>();
        let mut expected = actual.clone();

        super::asm::apply_keystream_xor8_for_tests(&key, &nonce, 29, &mut actual);
        for (block_index, chunk) in expected.chunks_mut(super::BLOCK_LEN).enumerate() {
            let block = super::portable::block(&key, 29 + block_index as u32, &nonce);
            for (byte, key_byte) in chunk.iter_mut().zip(block) {
                *byte ^= key_byte;
            }
        }

        assert_eq!(actual, expected, "length {len}");
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn x86_64_backend_matches_portable_block() {
    // x86_64 currently keeps the public one-block function on the portable
    // backend while streaming uses the SSE2 four-block kernel. Keep this direct
    // check anyway so future x86_64 block dispatch changes cannot silently
    // diverge from the source-of-truth block function.
    let key = [0x42u8; KEY_LEN];
    let nonce = [0x24u8; NONCE_LEN];

    for counter in [0, 1, 7, 256, u32::MAX] {
        assert_eq!(
            super::keystream_block(key, counter, nonce),
            super::portable::block(&key, counter, &nonce)
        );
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn x86_64_stream_matches_portable_for_long_lengths() {
    // The x86_64 streaming backend processes complete four-block groups with
    // SSE2 and then falls back to portable tail blocks. These lengths cover
    // exact groups, partial tails, and counter handoff after many groups.
    let key = [0x5au8; KEY_LEN];
    let nonce = [0xa5u8; NONCE_LEN];

    for len in [
        0, 1, 63, 64, 65, 192, 255, 256, 257, 319, 320, 511, 512, 768, 1024, 1600, 4096,
    ] {
        let mut actual = (0..len).map(|value| value as u8).collect::<Vec<_>>();
        let mut expected = actual.clone();

        super::asm::apply_keystream(&key, &nonce, 17, &mut actual);
        for (block_index, chunk) in expected.chunks_mut(super::BLOCK_LEN).enumerate() {
            let block = super::portable::block(&key, 17 + block_index as u32, &nonce);
            for (byte, key_byte) in chunk.iter_mut().zip(block) {
                *byte ^= key_byte;
            }
        }

        assert_eq!(actual, expected, "length {len}");
    }
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn x86_64_xor4_matches_portable_for_long_lengths() {
    // Directly exercise the four-block SSE2 boundary without relying on the
    // production tiler. The 256-byte case is exactly one SIMD group; larger
    // lengths catch repeated groups and portable cleanup of non-group tails.
    let key = [0x33u8; KEY_LEN];
    let nonce = [0xccu8; NONCE_LEN];

    for len in [256, 257, 512, 768, 1024, 1536, 4096] {
        let mut actual = (0..len).map(|value| value as u8).collect::<Vec<_>>();
        let mut expected = actual.clone();

        super::asm::apply_keystream_xor4_for_tests(&key, &nonce, 29, &mut actual);
        for (block_index, chunk) in expected.chunks_mut(super::BLOCK_LEN).enumerate() {
            let block = super::portable::block(&key, 29 + block_index as u32, &nonce);
            for (byte, key_byte) in chunk.iter_mut().zip(block) {
                *byte ^= key_byte;
            }
        }

        assert_eq!(actual, expected, "length {len}");
    }
}

#[test]
fn every_short_length_matches_single_blocks() {
    let key: [u8; KEY_LEN] = core::array::from_fn(|index| 0xc5 ^ (index as u8).wrapping_mul(29));
    let nonce: [u8; NONCE_LEN] = core::array::from_fn(|index| 0x3a ^ index as u8);
    // The last start leaves exactly the 13 blocks that the longest buffer needs, so the kernels
    // run past the end of the counter.
    for start in [0, 1, 0x7fff_fffe, u32::MAX - 12] {
        let expected: Vec<u8> = (0..13)
            .flat_map(|block| super::portable::block(&key, start + block, &nonce))
            .collect();
        for len in 0..=expected.len() {
            let mut actual = std::vec![0u8; len];
            apply_keystream(key, nonce, start, &mut actual).unwrap();
            assert_eq!(actual, expected[..len], "start {start} length {len}");
        }
        assert_eq!(keystream_block(key, start, nonce), expected[..64]);
    }
}

/// A CPU with AVX2 does not run the SSE2 kernel for four blocks, and a test on it would not
/// notice; the SSE2 one has its own test above.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn four_block_kernels_agree() {
    let mut rng = crate::test_util::TestRng::new(0x666f_7572_626c_6b73);
    for round in 0..200u32 {
        let key: [u8; KEY_LEN] = rng.bytes(KEY_LEN).try_into().unwrap();
        let nonce: [u8; NONCE_LEN] = rng.bytes(NONCE_LEN).try_into().unwrap();
        let counter = round.wrapping_sub(2).wrapping_mul(0x0101_0101);
        let mut wide: [u8; 256] = rng.bytes(256).try_into().unwrap();
        let mut narrow = wide;
        super::asm::xor_four(&key, &nonce, counter, &mut wide);
        super::asm::apply_keystream_xor4_for_tests(&key, &nonce, counter, &mut narrow);
        assert_eq!(wide, narrow, "round {round}");
    }
}

/// Batches with any counters, and groups up to the end of the counter, against single blocks.
#[test]
fn aead_kernels_match_single_blocks() {
    let mut rng = crate::test_util::TestRng::new(0x6b65_726e_656c_7331);
    for kernel in super::Kernel::available() {
        let key: [u8; KEY_LEN] = rng.bytes(KEY_LEN).try_into().unwrap();
        let nonce: [u8; NONCE_LEN] = rng.bytes(NONCE_LEN).try_into().unwrap();
        let counters: [u32; super::MOST_BLOCKS_WIDE] =
            core::array::from_fn(|index| match index % 4 {
                0 => u32::MAX - index as u32,
                _ => rng.next_u64() as u32,
            });
        for used in 1..=counters.len() {
            let mut out = [[0u8; 64]; super::MOST_BLOCKS_WIDE];
            kernel.blocks(&key, &nonce, &counters, used, &mut out);
            for (block, &counter) in out.iter().zip(&counters).take(used) {
                let expected = super::portable::block(&key, counter, &nonce);
                assert_eq!(*block, expected, "{kernel:?} used {used}");
            }
        }

        // 48 blocks are whole groups of every kernel. The last start leaves exactly those.
        for start in [1, 0x7fff_fff0, u32::MAX - 47] {
            let plain = rng.bytes(48 * 64);
            let mut expected = plain.clone();
            for (index, block) in expected.chunks_mut(64).enumerate() {
                let keystream = super::portable::block(&key, start + index as u32, &nonce);
                block.iter_mut().zip(keystream).for_each(|(a, b)| *a ^= b);
            }
            let before = rng.bytes(3 * 64);
            let tag_key: [u8; 32] = rng.bytes(32).try_into().unwrap();
            let expected_tag =
                crate::poly1305::sign(tag_key, &[&before[..], &expected[..]].concat());

            let mut data = plain.clone();
            let mut tag = crate::poly1305::Blocks::new(&tag_key);
            kernel.groups_with_tag::<false>(&key, &nonce, start, &before, &mut data, &mut tag);
            assert_eq!(data, expected, "{kernel:?} start {start}");
            assert_eq!(tag.finish(), *expected_tag.as_bytes(), "{kernel:?}");

            let mut tag = crate::poly1305::Blocks::new(&tag_key);
            tag.absorb(&before);
            kernel.groups_with_tag::<true>(&key, &nonce, start, &[], &mut data, &mut tag);
            assert_eq!(data, plain, "{kernel:?} start {start}");
            assert_eq!(tag.finish(), *expected_tag.as_bytes(), "{kernel:?}");
        }
    }
}
