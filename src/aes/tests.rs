use std::{format, string::ToString, vec, vec::Vec};

use super::modes::{Ctr, cbc_decrypt, cbc_encrypt, ige_decrypt, ige_decrypt_sha256, ige_encrypt};
use super::portable::{self, testing};
use super::{Aes128, Aes256, InvalidKeyLength, InvalidLength, Schedule};

fn hex(text: &str) -> Vec<u8> {
    let text = text.replace(' ', "");
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("hex digit"))
        .collect()
}

fn hex16(text: &str) -> [u8; 16] {
    hex(text).try_into().expect("16 bytes")
}

fn hex32(text: &str) -> [u8; 32] {
    hex(text).try_into().expect("32 bytes")
}

/// Deterministic xorshift generator so failures are reproducible.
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

    fn array<const N: usize>(&mut self) -> [u8; N] {
        core::array::from_fn(|_| self.next() as u8)
    }
}

/// Every backend this build can run: the default selection plus the forced
/// portable one. On AArch64 asm builds this is hardware + bitsliced, so each
/// vector test checks both and they are differentially compared. On x86_64 the hardware one comes
/// with every width of registers that this CPU has, for CTR.
fn aes128_all(key: &[u8; 16]) -> Vec<Aes128> {
    let mut all = vec![Aes128::new(key), Aes128::new_portable(key)];
    for limit in narrower() {
        all.push(Aes128::new(key));
        limit(&mut all.last_mut().unwrap().0);
    }
    all
}

fn aes256_all(key: &[u8; 32]) -> Vec<Aes256> {
    let mut all = vec![Aes256::new(key), Aes256::new_portable(key)];
    for limit in narrower() {
        all.push(Aes256::new(key));
        limit(&mut all.last_mut().unwrap().0);
    }
    all
}

/// What restricts a schedule to narrower registers than the CPU has.
fn narrower() -> Vec<fn(&mut Schedule)> {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    {
        use crate::cpu::Width;
        fn limit(schedule: &mut Schedule, width: Width) {
            if let super::Backend::X86(keys) = &mut schedule.backend {
                keys.limit(width);
            }
        }
        let all: [(Width, fn(&mut Schedule)); 2] = [
            (Width::Xmm, |schedule| limit(schedule, Width::Xmm)),
            (Width::Ymm, |schedule| limit(schedule, Width::Ymm)),
        ];
        let widest = Width::widest();
        all.into_iter()
            .filter(|(width, _)| *width < widest)
            .map(|(_, limit)| limit)
            .collect()
    }
    #[cfg(not(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64")))]
    Vec::new()
}

// ---------------------------------------------------------------------------
// Reference GF(2^8) arithmetic, structurally independent of the circuit.

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0u8;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        let carry = a & 0x80;
        a <<= 1;
        if carry != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    product
}

fn reference_sbox(x: u8) -> u8 {
    // x^254 is the multiplicative inverse (0 maps to 0), then the FIPS-197
    // section 5.1.1 affine transform.
    let mut inverse = 1u8;
    for _ in 0..254 {
        inverse = gf_mul(inverse, x);
    }
    inverse
        ^ inverse.rotate_left(1)
        ^ inverse.rotate_left(2)
        ^ inverse.rotate_left(3)
        ^ inverse.rotate_left(4)
        ^ 0x63
}

#[test]
fn bitsliced_sbox_matches_gf_inversion_for_every_byte() {
    // Exhaustive check of the hand-transcribed Boyar-Peralta circuit,
    // including the anchors S(0x00) = 0x63, S(0x01) = 0x7c, S(0x53) = 0xed.
    assert_eq!(reference_sbox(0x00), 0x63);
    assert_eq!(reference_sbox(0x01), 0x7c);
    assert_eq!(reference_sbox(0x53), 0xed);
    for byte in 0..=255u8 {
        assert_eq!(testing::sbox(byte), reference_sbox(byte), "S({byte:#04x})");
    }
}

#[test]
fn bitsliced_inverse_sbox_inverts_every_byte() {
    // The inverse S-box is affine^-1 . S . affine^-1; exhaustively confirm it
    // is the inverse permutation.
    for byte in 0..=255u8 {
        assert_eq!(testing::inv_sbox(reference_sbox(byte)), byte, "{byte:#04x}");
    }
}

#[test]
fn bitslice_pack_round_trips() {
    // The transpose-based packing must be a bijection on four blocks.
    let mut rng = Rng(0xa5a5_0001_dead_beef);
    for _ in 0..100 {
        let blocks: [[u8; 16]; 4] = core::array::from_fn(|_| rng.array());
        assert_eq!(testing::pack_round_trip(&blocks), blocks);
    }
}

fn expand_key(key: &[u8], rounds: usize) -> portable::RoundKeys {
    let mut round_keys = [[0; 16]; portable::MAX_ROUNDS + 1];
    portable::expand_key(key, rounds, &mut round_keys);
    round_keys
}

#[test]
fn fips_197_appendix_a_key_expansion() {
    // FIPS-197 Appendix A.1 and A.3: first and last round keys of the
    // reference expansions (AES-128 w[40..44], AES-256 w[56..60]).
    let round_keys = expand_key(&hex("2b7e151628aed2a6abf7158809cf4f3c"), 10);
    assert_eq!(round_keys[0], hex16("2b7e151628aed2a6abf7158809cf4f3c"));
    assert_eq!(round_keys[1], hex16("a0fafe1788542cb123a339392a6c7605"));
    assert_eq!(round_keys[10], hex16("d014f9a8c9ee2589e13f0cc8b6630ca6"));
    assert_eq!(round_keys[11], [0; 16]);

    let key = hex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4");
    let round_keys = expand_key(&key, 14);
    assert_eq!(round_keys[2], hex16("9ba354118e6925afa51a8b5f2067fcde"));
    assert_eq!(round_keys[14], hex16("fe4890d1e6188d0b046df344706c631e"));
}

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
#[test]
fn hardware_key_expansion_matches_portable() {
    // The AArch64 schedule is computed with AESE-based SubWord; it must agree
    // with the bitsliced FIPS-197 expansion byte for byte.
    use super::asm::aarch64::Keys;
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for _ in 0..200 {
        let key16: [u8; 16] = rng.array();
        let key32: [u8; 32] = rng.array();
        if let Some(mut keys) = Keys::empty(16) {
            keys.fill(&key16);
            assert_eq!(keys.enc_round_keys(), &expand_key(&key16, 10));
        }
        if let Some(mut keys) = Keys::empty(32) {
            keys.fill(&key32);
            assert_eq!(keys.enc_round_keys(), &expand_key(&key32, 14));
        }
    }
}

#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    target_arch = "aarch64",
    target_vendor = "apple"
))]
#[test]
fn apple_arm64_selects_hardware_backend() {
    // Every Apple arm64 CPU has the AES extension; the default constructor
    // must pick it up there.
    assert!(Aes256::new(&[0; 32]).is_hardware_accelerated());
    assert!(!Aes256::new_portable(&[0; 32]).is_hardware_accelerated());
}

/// On x86_64 the default constructor uses AES-NI exactly when the CPU has
/// AES-NI, PCLMULQDQ and SSSE3 (checked through std as an independent oracle).
#[cfg(all(
    feature = "asm",
    feature = "std",
    not(feature = "portable"),
    target_arch = "x86_64"
))]
#[test]
fn x86_64_selects_aes_ni_when_present() {
    let present = std::arch::is_x86_feature_detected!("aes")
        && std::arch::is_x86_feature_detected!("pclmulqdq")
        && std::arch::is_x86_feature_detected!("ssse3");
    assert_eq!(Aes256::new(&[0; 32]).is_hardware_accelerated(), present);
    assert!(!Aes256::new_portable(&[0; 32]).is_hardware_accelerated());
}

#[test]
fn fips_197_block_vectors() {
    // Appendix B (worked example) and Appendix C.1/C.3 example vectors, on
    // every backend, both directions.
    let cases128 = [
        (
            "2b7e151628aed2a6abf7158809cf4f3c",
            "3243f6a8885a308d313198a2e0370734",
            "3925841d02dc09fbdc118597196a0b32",
        ),
        (
            "000102030405060708090a0b0c0d0e0f",
            "00112233445566778899aabbccddeeff",
            "69c4e0d86a7b0430d8cdb78070b4c55a",
        ),
    ];
    for (key, plain, cipher) in cases128 {
        for aes in aes128_all(&hex16(key)) {
            let mut block = hex16(plain);
            aes.encrypt_block(&mut block);
            assert_eq!(block, hex16(cipher));
            aes.decrypt_block(&mut block);
            assert_eq!(block, hex16(plain));
        }
    }

    let key = hex32("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    for aes in aes256_all(&key) {
        let mut block = hex16("00112233445566778899aabbccddeeff");
        aes.encrypt_block(&mut block);
        assert_eq!(block, hex16("8ea2b7ca516745bfeafc49904b496089"));
        aes.decrypt_block(&mut block);
        assert_eq!(block, hex16("00112233445566778899aabbccddeeff"));
    }
}

const SP800_38A_PLAIN: &str = "6bc1bee22e409f96e93d7e117393172a ae2d8a571e03ac9c9eb76fac45af8e51 \
                               30c81c46a35ce411e5fbc1191a0a52ef f69f2445df4f9b17ad2b417be66c3710";
const SP800_38A_KEY128: &str = "2b7e151628aed2a6abf7158809cf4f3c";
const SP800_38A_KEY256: &str = "603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4";

#[test]
fn sp800_38a_ecb_vectors() {
    // NIST SP 800-38A F.1.1 / F.1.5: four-block ECB, which also exercises the
    // multi-block paths (bitsliced four-lane pass, hardware single tail).
    let expected128 = hex(
        "3ad77bb40d7a3660a89ecaf32466ef97 f5d3d58503b9699de785895a96fdbaaf \
                           43b1cd7f598ece23881b00e3ed030688 7b0c785e27e8ad3f8223207104725dd4",
    );
    for aes in aes128_all(&hex16(SP800_38A_KEY128)) {
        let mut data = hex(SP800_38A_PLAIN);
        aes.encrypt_blocks(&mut data).expect("whole blocks");
        assert_eq!(data, expected128);
        aes.decrypt_blocks(&mut data).expect("whole blocks");
        assert_eq!(data, hex(SP800_38A_PLAIN));
    }
    let expected256 = hex(
        "f3eed1bdb5d2a03c064b5a7e3db181f8 591ccb10d410ed26dc5ba74a31362870 \
                           b6ed21b99ca6f4f9f153e7b1beafed1d 23304b7a39f9f3ff067d8d8f9e24ecc7",
    );
    for aes in aes256_all(&hex32(SP800_38A_KEY256)) {
        let mut data = hex(SP800_38A_PLAIN);
        aes.encrypt_blocks(&mut data).expect("whole blocks");
        assert_eq!(data, expected256);
        aes.decrypt_blocks(&mut data).expect("whole blocks");
        assert_eq!(data, hex(SP800_38A_PLAIN));
    }
}

#[test]
fn sp800_38a_cbc_vectors() {
    // NIST SP 800-38A F.2.1 / F.2.5 (CBC, IV 000102..0f), plus the IV
    // update contract: afterwards `iv` holds the last ciphertext block.
    let iv0 = hex16("000102030405060708090a0b0c0d0e0f");
    let expected128 = hex(
        "7649abac8119b246cee98e9b12e9197d 5086cb9b507219ee95db113a917678b2 \
                           73bed6b8e3c1743b7116e69e22229516 3ff1caa1681fac09120eca307586e1a7",
    );
    for aes in aes128_all(&hex16(SP800_38A_KEY128)) {
        let mut data = hex(SP800_38A_PLAIN);
        let mut iv = iv0;
        cbc_encrypt(&aes, &mut iv, &mut data).expect("whole blocks");
        assert_eq!(data, expected128);
        assert_eq!(iv.as_slice(), &expected128[48..]);
        let mut iv = iv0;
        cbc_decrypt(&aes, &mut iv, &mut data).expect("whole blocks");
        assert_eq!(data, hex(SP800_38A_PLAIN));
        assert_eq!(iv.as_slice(), &expected128[48..]);
    }
    let expected256 = hex(
        "f58c4c04d6e5f1ba779eabfb5f7bfbd6 9cfc4e967edb808d679f777bc6702c7d \
                           39f23369a9d9bacfa530e26304231461 b2eb05e2c39be9fcda6c19078c6a9d1b",
    );
    for aes in aes256_all(&hex32(SP800_38A_KEY256)) {
        let mut data = hex(SP800_38A_PLAIN);
        let mut iv = iv0;
        cbc_encrypt(&aes, &mut iv, &mut data).expect("whole blocks");
        assert_eq!(data, expected256);
        let mut iv = iv0;
        cbc_decrypt(&aes, &mut iv, &mut data).expect("whole blocks");
        assert_eq!(data, hex(SP800_38A_PLAIN));
    }
}

#[test]
fn sp800_38a_ctr_vectors() {
    // NIST SP 800-38A F.5.1 / F.5.5 (CTR, initial counter f0f1..ff). The low
    // counter bytes carry into byte 14 after the first block, so this checks
    // big-endian 128-bit increment.
    let iv = hex16("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff");
    let expected128 = hex(
        "874d6191b620e3261bef6864990db6ce 9806f66b7970fdff8617187bb9fffdff \
                           5ae4df3edbd5d35e5b4f09020db03eab 1e031dda2fbe03d1792170a0f3009cee",
    );
    for aes in aes128_all(&hex16(SP800_38A_KEY128)) {
        let mut data = hex(SP800_38A_PLAIN);
        Ctr::new(&aes, &iv).apply_keystream(&mut data);
        assert_eq!(data, expected128);
    }
    let expected256 = hex(
        "601ec313775789a5b7a7f504bbf3d228 f443e3ca4d62b59aca84e990cacaf5c5 \
                           2b0930daa23de94ce87017ba2d84988d dfc9c58db67aada613c2dd08457941a6",
    );
    for aes in aes256_all(&hex32(SP800_38A_KEY256)) {
        let mut data = hex(SP800_38A_PLAIN);
        Ctr::new(&aes, &iv).apply_keystream(&mut data);
        assert_eq!(data, expected256);
    }
}

#[test]
fn aes_crate_oracle_random_keys_and_block_counts() {
    // Differential test against RustCrypto `aes` on random keys and block
    // counts 0..=19, which hits the four-lane bitsliced groups, the
    // eight-lane hardware groups, and every tail size of both.
    use cipher::{BlockCipherDecrypt, BlockCipherEncrypt, KeyInit};
    let mut rng = Rng(0x0bad_cafe_f00d_0001);
    for _ in 0..60 {
        let key16: [u8; 16] = rng.array();
        let key32: [u8; 32] = rng.array();
        let oracle128 = aes::Aes128::new_from_slice(&key16).expect("key");
        let oracle256 = aes::Aes256::new_from_slice(&key32).expect("key");
        let blocks = rng.below(20);
        let data = rng.bytes(16 * blocks);

        let mut expected128 = data.clone();
        let mut expected256 = data.clone();
        for chunk in expected128.as_chunks_mut::<16>().0 {
            let mut block = cipher::Block::<aes::Aes128>::from(*chunk);
            oracle128.encrypt_block(&mut block);
            chunk.copy_from_slice(&block);
        }
        for chunk in expected256.as_chunks_mut::<16>().0 {
            let mut block = cipher::Block::<aes::Aes256>::from(*chunk);
            oracle256.encrypt_block(&mut block);
            chunk.copy_from_slice(&block);
        }

        for aes in aes128_all(&key16) {
            let mut buffer = data.clone();
            aes.encrypt_blocks(&mut buffer).expect("whole blocks");
            assert_eq!(buffer, expected128);
            aes.decrypt_blocks(&mut buffer).expect("whole blocks");
            assert_eq!(buffer, data);
        }
        for aes in aes256_all(&key32) {
            let mut buffer = data.clone();
            aes.encrypt_blocks(&mut buffer).expect("whole blocks");
            assert_eq!(buffer, expected256);
            aes.decrypt_blocks(&mut buffer).expect("whole blocks");
            assert_eq!(buffer, data);
        }

        // Single-block decryption against the oracle on a random block.
        let block: [u8; 16] = rng.array();
        let mut expected = cipher::Block::<aes::Aes256>::from(block);
        oracle256.decrypt_block(&mut expected);
        for aes in aes256_all(&key32) {
            let mut actual = block;
            aes.decrypt_block(&mut actual);
            assert_eq!(actual.as_slice(), expected.as_slice());
        }
    }
}

// ---------------------------------------------------------------------------
// IGE

#[test]
fn openssl_igetest_vectors() {
    // OpenSSL test/igetest.c known-answer vector 1 (AES-128), as carried in
    // the `openssl` crate's `ige_vector_1` test. The other igetest.c vectors
    // are not vendored here (only the first one is reproduced); the
    // random `aes_ige` oracle below covers both directions instead.
    let key = hex16("000102030405060708090a0b0c0d0e0f");
    let iv = hex32("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    let expected = hex("1a8519a6557be652e9da8e43da4ef4453cf456b4ca488aa383c79c98b34797cb");
    for aes in aes128_all(&key) {
        let mut data = [0u8; 32];
        ige_encrypt(&aes, &iv, &mut data).expect("whole blocks");
        assert_eq!(data.as_slice(), expected.as_slice());
        ige_decrypt(&aes, &iv, &mut data).expect("whole blocks");
        assert_eq!(data, [0u8; 32]);
    }
}

fn openssl_ige(key: &[u8], iv: &[u8; 32], data: &[u8], encrypt: bool) -> Vec<u8> {
    use openssl::aes::{AesKey, aes_ige};
    use openssl::symm::Mode;
    let mut iv = *iv;
    let mut out = vec![0u8; data.len()];
    if data.is_empty() {
        return out;
    }
    if encrypt {
        let key = AesKey::new_encrypt(key).expect("key");
        aes_ige(data, &mut out, &key, &mut iv, Mode::Encrypt);
    } else {
        let key = AesKey::new_decrypt(key).expect("key");
        aes_ige(data, &mut out, &key, &mut iv, Mode::Decrypt);
    }
    out
}

#[test]
fn openssl_ige_oracle_random() {
    // Random keys, IVs and lengths 0..=40 blocks, AES-128 and AES-256, both
    // directions, every backend. MTProto uses AES-256-IGE.
    let mut rng = Rng(0x1ce1_1ce1_0000_0042);
    for _ in 0..60 {
        let blocks = rng.below(41);
        let data = rng.bytes(16 * blocks);
        let iv: [u8; 32] = rng.array();
        let key16: [u8; 16] = rng.array();
        let key32: [u8; 32] = rng.array();

        let expected = openssl_ige(&key32, &iv, &data, true);
        for aes in aes256_all(&key32) {
            let mut buffer = data.clone();
            ige_encrypt(&aes, &iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, expected, "AES-256 IGE encrypt, {blocks} blocks");
            ige_decrypt(&aes, &iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, data);
        }
        let expected = openssl_ige(&key32, &iv, &data, false);
        for aes in aes256_all(&key32) {
            let mut buffer = data.clone();
            ige_decrypt(&aes, &iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, expected, "AES-256 IGE decrypt, {blocks} blocks");
        }

        let expected = openssl_ige(&key16, &iv, &data, true);
        for aes in aes128_all(&key16) {
            let mut buffer = data.clone();
            ige_encrypt(&aes, &iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, expected, "AES-128 IGE encrypt");
            ige_decrypt(&aes, &iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, data);
        }
    }
}

#[test]
fn ige_error_propagates_through_all_later_blocks() {
    // IGE's defining property (and why MTProto uses it): flipping one
    // ciphertext bit garbles the matching plaintext block and every block
    // after it. Earlier blocks are unaffected.
    let key = [9u8; 32];
    let iv = [4u8; 32];
    let plain = (0..64u8).collect::<Vec<_>>();
    for aes in aes256_all(&key) {
        let mut data = plain.clone();
        ige_encrypt(&aes, &iv, &mut data).expect("whole blocks");
        data[20] ^= 1;
        ige_decrypt(&aes, &iv, &mut data).expect("whole blocks");
        assert_eq!(data[..16], plain[..16]);
        for block in 1..4 {
            assert_ne!(
                data[16 * block..16 * block + 16],
                plain[16 * block..16 * block + 16]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// CTR

fn openssl_ctr(key: &[u8], iv: &[u8; 16], data: &[u8]) -> Vec<u8> {
    use openssl::symm::{Cipher, Crypter, Mode};
    let cipher = match key.len() {
        16 => Cipher::aes_128_ctr(),
        _ => Cipher::aes_256_ctr(),
    };
    let mut crypter = Crypter::new(cipher, Mode::Encrypt, key, Some(iv)).expect("crypter");
    let mut out = vec![0u8; data.len() + 16];
    let written = crypter.update(data, &mut out).expect("update");
    let finished = crypter.finalize(&mut out[written..]).expect("finalize");
    out.truncate(written + finished);
    out
}

#[test]
fn openssl_ctr_oracle_random_lengths_and_chunking() {
    // Random lengths 0..1500 applied through random chunk sizes; the stream
    // must equal OpenSSL's one-shot CTR over the concatenation.
    let mut rng = Rng(0xc7c7_0000_1111_2222);
    for round in 0..80 {
        let key32: [u8; 32] = rng.array();
        let key16: [u8; 16] = rng.array();
        let iv: [u8; 16] = rng.array();
        let len = rng.below(1500);
        let data = rng.bytes(len);
        let expected256 = openssl_ctr(&key32, &iv, &data);
        let expected128 = openssl_ctr(&key16, &iv, &data);

        for aes in aes256_all(&key32) {
            let mut buffer = data.clone();
            let mut ctr = Ctr::new(&aes, &iv);
            let mut rest = buffer.as_mut_slice();
            while !rest.is_empty() {
                let take = rng.below(rest.len().min(300) + 1);
                let (head, tail) = rest.split_at_mut(take);
                ctr.apply_keystream(head);
                rest = tail;
            }
            assert_eq!(ctr.position(), data.len() as u64);
            assert_eq!(buffer, expected256, "round {round}");
        }
        for aes in aes128_all(&key16) {
            let mut buffer = data.clone();
            Ctr::new(&aes, &iv).apply_keystream(&mut buffer);
            assert_eq!(buffer, expected128, "round {round}");
        }
    }
}

#[test]
fn ctr_seek_matches_stream_slice() {
    // CDN downloads start at arbitrary byte offsets. Seeking (forwards,
    // backwards, mid-block, block-aligned) must equal the corresponding slice
    // of the keystream generated from offset 0.
    let mut rng = Rng(0x5eec_5eec_0000_0001);
    let key: [u8; 32] = rng.array();
    let iv: [u8; 16] = rng.array();
    let stream_len = 4096;
    let mut keystream = vec![0u8; stream_len];
    for aes in aes256_all(&key) {
        keystream.fill(0);
        Ctr::new(&aes, &iv).apply_keystream(&mut keystream);
        assert_eq!(keystream, openssl_ctr(&key, &iv, &vec![0u8; stream_len]));

        let mut ctr = Ctr::new(&aes, &iv);
        for _ in 0..200 {
            let offset = rng.below(stream_len);
            let len = rng.below(stream_len - offset + 1);
            let mut piece = vec![0u8; len];
            if rng.below(2) == 0 {
                ctr.seek(offset as u64);
                ctr.apply_keystream(&mut piece);
            } else {
                Ctr::new_at(&aes, &iv, offset as u64).apply_keystream(&mut piece);
            }
            assert_eq!(piece, keystream[offset..offset + len], "offset {offset}");
        }
    }
}

#[test]
fn ctr_counter_wraps_at_2_pow_128() {
    // The counter is a full 128-bit big-endian integer; ff..ff + 1 wraps to
    // 00..00, as in OpenSSL's CRYPTO_ctr128 and `ctr::Ctr128BE`. Start three
    // blocks before the wrap and run across it on every backend.
    let key = [0x42u8; 32];
    let mut iv = [0xffu8; 16];
    iv[15] = 0xfd;
    let expected = openssl_ctr(&key, &iv, &[0u8; 200]);
    for aes in aes256_all(&key) {
        let mut buffer = [0u8; 200];
        Ctr::new(&aes, &iv).apply_keystream(&mut buffer);
        assert_eq!(buffer.as_slice(), expected.as_slice());

        // Seeking past the wrap point lands on counter 0 + k.
        let mut piece = [0u8; 32];
        Ctr::new_at(&aes, &iv, 3 * 16 + 5).apply_keystream(&mut piece);
        assert_eq!(piece.as_slice(), &expected[53..85]);
    }
}

#[test]
fn ctr_carries_at_every_place_of_every_group() {
    // The kernels add to the lower 64 bits of the counter, and a call that passes 2^64 is cut there.
    // The carry must be right at every block of a wide group, of the narrower ones after it and of
    // the last blocks, with and without a partial block at the end. The expected keystream is the
    // definition, one block at a time.
    let key = [0x42u8; 16];
    let reference = Aes128::new_portable(&key);
    let ciphers = aes128_all(&key);
    for (low, high) in [
        (1u128 << 32, 0x0123_4567u128 << 96),
        (1 << 64, 0x0123_4567 << 96),
        (1 << 64, u128::MAX << 64),
    ] {
        for before in 0..70u128 {
            let iv = high.wrapping_add(low).wrapping_sub(before);
            let mut expected: Vec<_> = (0..75)
                .map(|block| iv.wrapping_add(block).to_be_bytes())
                .collect();
            reference.encrypt_blocks(&mut expected);
            let expected = expected.as_flattened();
            for aes in &ciphers {
                for len in [1200, 1100 + before as usize, before as usize * 16 + 1] {
                    let mut stream = vec![0u8; len];
                    Ctr::new(aes, &iv.to_be_bytes()).apply_keystream(&mut stream);
                    assert_eq!(stream, expected[..len], "{iv:x}, {len}");
                }
            }
        }
    }
}

#[test]
fn ctr_every_length_and_nothing_outside() {
    // Every length up to beyond the first groups of every kernel, at every distance from the
    // alignment of a register in turn, from the start and from the middle of a block. The bytes
    // around the message must stay.
    let mut rng = Rng(0x1e57_0f0e_7e57_1234);
    let key: [u8; 32] = rng.array();
    let iv: [u8; 16] = rng.array();
    let plain = rng.bytes(1300);
    let expected = openssl_ctr(&key, &iv, &plain);
    let ciphers = aes256_all(&key);
    for len in 0..=1200 {
        let start = len % 67;
        let skip = len % 19;
        for aes in &ciphers {
            let mut buffer = vec![0xee; start + len + 70];
            buffer[start..start + len].copy_from_slice(&plain[skip..skip + len]);
            Ctr::new_at(aes, &iv, skip as u64).apply_keystream(&mut buffer[start..start + len]);
            assert_eq!(
                buffer[start..start + len],
                expected[skip..skip + len],
                "{len}"
            );
            assert!(buffer[..start].iter().all(|&byte| byte == 0xee));
            assert!(buffer[start + len..].iter().all(|&byte| byte == 0xee));
        }
    }
}

#[test]
fn ctr_huge_offset_seek() {
    // Offsets near u64::MAX must not panic and must address block
    // iv + offset / 16 (here past the 64-bit boundary of the counter low half).
    let key = [7u8; 16];
    let iv = [0u8; 16];
    let offset = u64::MAX - 7;
    for aes in aes128_all(&key) {
        let mut piece = [0u8; 8];
        Ctr::new_at(&aes, &iv, offset).apply_keystream(&mut piece);

        let mut counter = (u128::from(offset / 16)).to_be_bytes();
        aes.encrypt_block(&mut counter);
        assert_eq!(piece, counter[8..16]);
    }
}

// ---------------------------------------------------------------------------
// CBC

fn openssl_cbc(key: &[u8], iv: &[u8; 16], data: &[u8], encrypt: bool) -> Vec<u8> {
    use openssl::symm::{Cipher, Crypter, Mode};
    let cipher = match key.len() {
        16 => Cipher::aes_128_cbc(),
        _ => Cipher::aes_256_cbc(),
    };
    let mode = if encrypt {
        Mode::Encrypt
    } else {
        Mode::Decrypt
    };
    let mut crypter = Crypter::new(cipher, mode, key, Some(iv)).expect("crypter");
    crypter.pad(false);
    let mut out = vec![0u8; data.len() + 16];
    let written = crypter.update(data, &mut out).expect("update");
    let finished = crypter.finalize(&mut out[written..]).expect("finalize");
    out.truncate(written + finished);
    out
}

#[test]
fn openssl_cbc_oracle_random_and_chained_calls() {
    // Random keys/IVs/lengths 0..=40 blocks. The data is processed as two
    // calls split at a random block boundary to check the IV hand-off.
    let mut rng = Rng(0xcbc0_cbc0_1234_5678);
    for _ in 0..60 {
        let blocks = rng.below(41);
        let split = 16 * rng.below(blocks + 1);
        let data = rng.bytes(16 * blocks);
        let iv0: [u8; 16] = rng.array();
        let key16: [u8; 16] = rng.array();
        let key32: [u8; 32] = rng.array();

        let enc256 = openssl_cbc(&key32, &iv0, &data, true);
        let dec256 = openssl_cbc(&key32, &iv0, &data, false);
        for aes in aes256_all(&key32) {
            let mut buffer = data.clone();
            let mut iv = iv0;
            let (head, tail) = buffer.split_at_mut(split);
            cbc_encrypt(&aes, &mut iv, head).expect("whole blocks");
            cbc_encrypt(&aes, &mut iv, tail).expect("whole blocks");
            assert_eq!(buffer, enc256);

            let mut buffer = data.clone();
            let mut iv = iv0;
            let (head, tail) = buffer.split_at_mut(split);
            cbc_decrypt(&aes, &mut iv, head).expect("whole blocks");
            cbc_decrypt(&aes, &mut iv, tail).expect("whole blocks");
            assert_eq!(buffer, dec256);
        }

        let enc128 = openssl_cbc(&key16, &iv0, &data, true);
        for aes in aes128_all(&key16) {
            let mut buffer = data.clone();
            let mut iv = iv0;
            cbc_encrypt(&aes, &mut iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, enc128);
            let mut iv = iv0;
            cbc_decrypt(&aes, &mut iv, &mut buffer).expect("whole blocks");
            assert_eq!(buffer, data);
        }
    }
}

// ---------------------------------------------------------------------------
// Negative and API-contract tests

#[test]
fn block_modes_reject_partial_blocks_without_touching_data() {
    // Every block mode returns a typed error for non-multiple-of-16 lengths
    // and leaves both data and IV untouched; nothing panics.
    let aes = Aes256::new(&[1u8; 32]);
    for len in [1usize, 15, 17, 31, 33, 100] {
        let original = vec![0x5au8; len];
        let mut data = original.clone();
        let error = InvalidLength { len };

        assert_eq!(ige_encrypt(&aes, &[0; 32], &mut data), Err(error));
        assert_eq!(ige_decrypt(&aes, &[0; 32], &mut data), Err(error));
        let mut iv = [3u8; 16];
        assert_eq!(cbc_encrypt(&aes, &mut iv, &mut data), Err(error));
        assert_eq!(cbc_decrypt(&aes, &mut iv, &mut data), Err(error));
        assert_eq!(iv, [3u8; 16]);
        assert_eq!(aes.encrypt_blocks(&mut data), Err(error));
        assert_eq!(aes.decrypt_blocks(&mut data), Err(error));
        assert_eq!(data, original);
    }
    assert!(InvalidLength { len: 5 }.to_string().contains('5'));
}

#[test]
fn empty_inputs_are_accepted() {
    // Zero blocks is a whole number of blocks; CBC leaves the IV unchanged.
    let aes = Aes128::new(&[2u8; 16]);
    let mut empty: [u8; 0] = [];
    assert_eq!(ige_encrypt(&aes, &[0; 32], &mut empty), Ok(()));
    assert_eq!(ige_decrypt(&aes, &[0; 32], &mut empty), Ok(()));
    let mut iv = [6u8; 16];
    assert_eq!(cbc_encrypt(&aes, &mut iv, &mut empty), Ok(()));
    assert_eq!(cbc_decrypt(&aes, &mut iv, &mut empty), Ok(()));
    assert_eq!(iv, [6u8; 16]);
    assert_eq!(aes.encrypt_blocks(&mut empty), Ok(()));
    let mut ctr = Ctr::new(aes, &[0; 16]);
    ctr.apply_keystream(&mut empty);
    assert_eq!(ctr.position(), 0);
}

#[test]
fn key_slice_constructors_check_length() {
    // Slices of the wrong length are rejected with a typed error; correct
    // slices produce the same cipher as the array constructor.
    assert!(matches!(
        Aes128::from_slice(&[0; 15]),
        Err(InvalidKeyLength)
    ));
    assert!(matches!(
        Aes128::from_slice(&[0; 32]),
        Err(InvalidKeyLength)
    ));
    assert!(matches!(
        Aes256::from_slice(&[0; 16]),
        Err(InvalidKeyLength)
    ));
    assert!(matches!(Aes256::from_slice(&[]), Err(InvalidKeyLength)));
    let mut from_slice = [0u8; 16];
    let mut from_array = [0u8; 16];
    Aes256::from_slice(&[5; 32])
        .expect("32 bytes")
        .encrypt_block(&mut from_slice);
    Aes256::new(&[5; 32]).encrypt_block(&mut from_array);
    assert_eq!(from_slice, from_array);
}

#[test]
fn debug_output_redacts_keys() {
    // Keys must never be printed.
    let text = format!(
        "{:?} {:?}",
        Aes128::new(&[0xab; 16]),
        Aes256::new(&[0xcd; 32])
    );
    assert_eq!(text, "Aes128(<key redacted>) Aes256(<key redacted>)");
}

#[test]
fn cloned_cipher_matches_original() {
    // Clone copies the schedule; both copies must keep working independently
    // (each is wiped on its own drop).
    let original = Aes256::new(&[0x11; 32]);
    let clone = original.clone();
    drop(original);
    let mut block = [0u8; 16];
    clone.encrypt_block(&mut block);
    let mut expected = [0u8; 16];
    Aes256::new_portable(&[0x11; 32]).encrypt_block(&mut expected);
    assert_eq!(block, expected);
}

#[test]
fn ige_decrypt_sha256_equals_the_two_steps() {
    // Oracle: OpenSSL IGE and ring SHA-256. Every prefix that leaves the hash
    // buffer at a different fill, including ones that rule the fused kernel
    // out, and lengths around its 64-byte groups.
    let mut rng = crate::test_util::TestRng::new(0x6967_6573_6861_3235);
    for hardware in [true, false] {
        for prefix_len in [0usize, 1, 16, 32, 40, 48, 63, 64, 96] {
            for blocks in (0..=18).chain([63, 64, 65, 257]) {
                let key: [u8; 32] = rng.bytes(32).try_into().unwrap();
                let iv: [u8; 32] = rng.bytes(32).try_into().unwrap();
                let prefix = rng.bytes(prefix_len);
                let mut data = rng.bytes(16 * blocks);
                let plain = openssl_ige(&key, &iv, &data, false);
                let expected =
                    ring::digest::digest(&ring::digest::SHA256, &[&prefix[..], &plain].concat());
                let mut hash = crate::sha2::Sha256::new();
                hash.update(&prefix);
                let after = rng.bytes(5);
                if hardware {
                    let aes = Aes256::new(&key);
                    ige_decrypt_sha256(&aes, &iv, &mut data, &mut hash).unwrap();
                } else {
                    let aes = Aes256::new_portable(&key);
                    ige_decrypt_sha256(&aes, &iv, &mut data, &mut hash).unwrap();
                }
                assert_eq!(data, plain, "prefix={prefix_len} blocks={blocks}");
                // The context continues normally: length and buffer are right.
                let mut continued = hash.clone();
                assert_eq!(hash.finish(), expected.as_ref());
                continued.update(&after);
                let all = [&prefix[..], &plain, &after].concat();
                assert_eq!(continued.finish(), crate::sha2::sha256(&all));
            }
        }
    }

    // AES-128 takes the other round count; a partial block changes nothing.
    let key: [u8; 16] = rng.bytes(16).try_into().unwrap();
    let iv: [u8; 32] = rng.bytes(32).try_into().unwrap();
    let mut data = rng.bytes(256);
    let plain = openssl_ige(&key, &iv, &data, false);
    let mut hash = crate::sha2::Sha256::new();
    ige_decrypt_sha256(&Aes128::new(&key), &iv, &mut data, &mut hash).unwrap();
    assert_eq!(data, plain);
    assert_eq!(hash.finish(), crate::sha2::sha256(&plain));
    let mut partial = rng.bytes(65);
    let before = partial.clone();
    let mut hash = crate::sha2::Sha256::new();
    assert!(ige_decrypt_sha256(&Aes128::new(&key), &iv, &mut partial, &mut hash).is_err());
    assert_eq!(partial, before);
    assert_eq!(hash.finish(), crate::sha2::sha256(b""));
}
