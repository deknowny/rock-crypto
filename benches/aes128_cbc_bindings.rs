#![feature(test)]
#![allow(missing_docs)]

extern crate test;

use test::Bencher;

const AES_BLOCK_LEN: usize = 16;
const BULK_BLOCKS: usize = 1024;
const BULK_LEN: usize = AES_BLOCK_LEN * BULK_BLOCKS;

// Keep the RustCrypto section identical to the upstream CBC benchmark:
// 1024 AES blocks, with one test using the single-block API in a loop and
// one test using the bulk block-mode API. This makes the output directly
// comparable to RustCrypto/block-modes `cbc/benches/aes128.rs`.
cipher::block_encryptor_bench!(
    KeyIv: cbc::Encryptor<aes::Aes128>,
    rustcrypto_cbc_aes128_encrypt_block,
    rustcrypto_cbc_aes128_encrypt_blocks,
);
cipher::block_decryptor_bench!(
    KeyIv: cbc::Decryptor<aes::Aes128>,
    rustcrypto_cbc_aes128_decrypt_block,
    rustcrypto_cbc_aes128_decrypt_blocks,
);

#[bench]
fn openssl_rs_aes128_cbc_encrypt_blocks(b: &mut Bencher) {
    use openssl::cipher::Cipher;
    use openssl::cipher_ctx::CipherCtx;

    let key = [0u8; 16];
    let iv = [0u8; 16];
    let input = vec![0u8; BULK_LEN];
    let mut output = vec![0u8; BULK_LEN + AES_BLOCK_LEN];

    let mut ctx = CipherCtx::new().unwrap();
    ctx.encrypt_init(Some(Cipher::aes_128_cbc()), Some(&key), Some(&iv))
        .unwrap();
    ctx.set_padding(false);

    b.iter(|| {
        // CBC encryption updates the IV chaining state, so each measured bulk
        // operation resets only the IV while preserving the initialized cipher.
        ctx.encrypt_init(None, None, Some(&iv)).unwrap();
        let len = ctx.cipher_update(&input, Some(&mut output)).unwrap();
        test::black_box(len);
        test::black_box(&output);
    });
    b.bytes = BULK_LEN as u64;
}

#[bench]
fn openssl_rs_aes128_cbc_decrypt_blocks(b: &mut Bencher) {
    use openssl::cipher::Cipher;
    use openssl::cipher_ctx::CipherCtx;

    let key = [0u8; 16];
    let iv = [0u8; 16];
    let input = vec![0u8; BULK_LEN];
    let mut output = vec![0u8; BULK_LEN + AES_BLOCK_LEN];

    let mut ctx = CipherCtx::new().unwrap();
    ctx.decrypt_init(Some(Cipher::aes_128_cbc()), Some(&key), Some(&iv))
        .unwrap();
    ctx.set_padding(false);

    b.iter(|| {
        // CBC decryption also updates the context IV, so reset it for every
        // measured 16 KiB operation while keeping the key schedule alive.
        ctx.decrypt_init(None, None, Some(&iv)).unwrap();
        let len = ctx.cipher_update(&input, Some(&mut output)).unwrap();
        test::black_box(len);
        test::black_box(&output);
    });
    b.bytes = BULK_LEN as u64;
}

#[bench]
fn aws_lc_rs_aes128_cbc_encrypt_blocks(b: &mut Bencher) {
    use aws_lc_rs::cipher::{AES_128, EncryptingKey, EncryptionContext, UnboundCipherKey};
    use aws_lc_rs::iv::FixedLength;

    let key = [0u8; 16];
    let iv = [0u8; 16];
    let unbound = UnboundCipherKey::new(&AES_128, &key).unwrap();
    let encrypting_key = EncryptingKey::cbc(unbound).unwrap();
    let mut in_out = vec![0u8; BULK_LEN];

    b.iter(|| {
        // Keep the IV fixed across iterations to measure the same operation as
        // the OpenSSL CLI speed test: independent 16 KiB CBC operations.
        let context = EncryptionContext::Iv128(FixedLength::from(iv));
        let decrypt_context = encrypting_key
            .less_safe_encrypt(&mut in_out, context)
            .unwrap();
        test::black_box(decrypt_context);
        test::black_box(&in_out);
    });
    b.bytes = BULK_LEN as u64;
}

#[bench]
fn aws_lc_rs_aes128_cbc_decrypt_blocks(b: &mut Bencher) {
    use aws_lc_rs::cipher::{AES_128, DecryptingKey, DecryptionContext, UnboundCipherKey};
    use aws_lc_rs::iv::FixedLength;

    let key = [0u8; 16];
    let iv = [0u8; 16];
    let unbound = UnboundCipherKey::new(&AES_128, &key).unwrap();
    let decrypting_key = DecryptingKey::cbc(unbound).unwrap();
    let mut in_out = vec![0u8; BULK_LEN];

    b.iter(|| {
        // Recreate the public IV context for each independent bulk operation.
        let context = DecryptionContext::Iv128(FixedLength::from(iv));
        let plaintext = decrypting_key.decrypt(&mut in_out, context).unwrap();
        test::black_box(plaintext);
        test::black_box(&in_out);
    });
    b.bytes = BULK_LEN as u64;
}
