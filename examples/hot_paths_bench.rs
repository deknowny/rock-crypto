//! Benchmark of the primitives on the MTProto message path and the TLS hot path (TLS 1.3 record
//! layer and handshake): AEADs, SHA-2/HMAC/HKDF, X25519, ML-KEM-768,
//! SHA-3/SHAKE, ECDH and ECDSA on P-256 and P-384, RSA-2048 verification, modular powers.
//!
//! Prints one CSV row per case: `case,size,ns_per_op,mb_per_s,ops_per_s`.
//! `ROCK_BENCH_MIN_MS` (default 300) sets the time per row, `ROCK_BENCH_ONLY`
//! limits the run to cases whose name contains it or one of several parts separated by
//! commas, `ROCK_BENCH_SIZES` replaces the payload sizes of the AEADs. Run in release
//! mode; compare against `--no-default-features` for the portable paths. On x86_64,
//! `RUSTFLAGS='--cfg rock_gcm_width="xmm"'` (or `"ymm"`) keeps AES-GCM to narrower kernels.

use std::hint::black_box;
use std::time::{Duration, Instant};

use rock::aead::aes_gcm::{Aes128Gcm, Aes256Gcm};
use rock::aead::chacha20poly1305;
use rock::aes::Aes256;
use rock::aes::modes::{Ctr, ige_decrypt, ige_decrypt_sha256, ige_encrypt};
use rock::sha2::{Sha256, Sha384, Sha512};
use rock::{ecdh, ecdsa, ed25519, hkdf, hmac, mlkem, poly1305, rsa, sha2, sha3, x25519};

fn min_time() -> Duration {
    Duration::from_millis(
        std::env::var("ROCK_BENCH_MIN_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(300),
    )
}

/// Runs `op` for at least `min_time` (after a short warm-up) and prints a row.
fn bench(case: &str, size: usize, mut op: impl FnMut()) {
    if std::env::var("ROCK_BENCH_ONLY")
        .is_ok_and(|only| !only.split(',').any(|part| case.contains(part)))
    {
        return;
    }
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(30) {
        op();
    }
    let limit = min_time();
    let mut iterations = 0u64;
    let mut batch = 1u64;
    let start = Instant::now();
    loop {
        for _ in 0..batch {
            op();
        }
        iterations += batch;
        if start.elapsed() >= limit {
            break;
        }
        batch = (batch * 2).min(1 << 16);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let ns_per_op = elapsed * 1e9 / iterations as f64;
    let mb_per_s = if size == 0 {
        0.0
    } else {
        size as f64 * iterations as f64 / elapsed / 1e6
    };
    println!(
        "{case},{size},{ns_per_op:.1},{mb_per_s:.1},{:.0}",
        1e9 / ns_per_op
    );
}

fn main() {
    println!("case,size,ns_per_op,mb_per_s,ops_per_s");
    let sizes: Vec<usize> = match std::env::var("ROCK_BENCH_SIZES") {
        Ok(list) if !list.is_empty() => list
            .split(',')
            .map(|size| size.parse().expect("ROCK_BENCH_SIZES is a list of numbers"))
            .collect(),
        _ => vec![2, 16, 100, 256, 1350, 16384],
    };
    let nonce = [7u8; 12];
    let aad = [0x17u8, 0x03, 0x03, 0x40, 0x11];

    bench("aes256-key", 0, || {
        black_box(&Aes256::new(black_box(&[0x42; 32])));
    });
    let aes = Aes256::new(&[0x42; 32]);
    let mut block = [7u8; 16];
    bench("aes256-encrypt-block", 16, || {
        aes.encrypt_block(black_box(&mut block));
    });
    bench("aes256-decrypt-block", 16, || {
        aes.decrypt_block(black_box(&mut block));
    });
    bench("aes128gcm-key", 0, || {
        black_box(&Aes128Gcm::new(black_box(&[0x42; 16])));
    });
    bench("aes256gcm-key", 0, || {
        black_box(&Aes256Gcm::new(black_box(&[0x42; 32])));
    });

    let gcm128 = Aes128Gcm::new(&[0x42; 16]);
    let gcm256 = Aes256Gcm::new(&[0x42; 32]);
    let chacha = chacha20poly1305::Key::new([0x42; 32]);
    for &size in &sizes {
        let mut buffer = vec![0x5au8; size];
        bench("aes128gcm-seal", size, || {
            black_box(gcm128.seal_in_place_detached(&nonce, &aad, black_box(&mut buffer)))
                .expect("seal");
        });
        let mut sealed = vec![0x5au8; size];
        let tag = gcm128
            .seal_in_place_detached(&nonce, &aad, &mut sealed)
            .expect("seal");
        let mut opened = sealed.clone();
        bench("aes128gcm-open", size, || {
            opened.copy_from_slice(&sealed);
            gcm128
                .open_in_place_detached(&nonce, &aad, black_box(&mut opened), &tag)
                .expect("open");
        });
        bench("aes256gcm-seal", size, || {
            black_box(gcm256.seal_in_place_detached(&nonce, &aad, black_box(&mut buffer)))
                .expect("seal");
        });
        let tag = gcm256
            .seal_in_place_detached(&nonce, &aad, &mut sealed)
            .expect("seal");
        bench("aes256gcm-open", size, || {
            opened.copy_from_slice(&sealed);
            gcm256
                .open_in_place_detached(&nonce, &aad, black_box(&mut opened), &tag)
                .expect("open");
        });
        bench("chacha20poly1305-seal", size, || {
            black_box(chacha.seal_in_place_detached(
                chacha20poly1305::Nonce::new(nonce),
                &aad,
                black_box(&mut buffer),
            ))
            .expect("seal");
        });
        let chacha_nonce = chacha20poly1305::Nonce::new(nonce);
        let tag = chacha
            .seal_in_place_detached(chacha_nonce, &aad, &mut sealed)
            .expect("seal");
        bench("chacha20poly1305-open", size, || {
            opened.copy_from_slice(&sealed);
            chacha
                .open_in_place_detached(chacha_nonce, &aad, black_box(&mut opened), &tag)
                .expect("open");
        });
        bench("poly1305", size, || {
            black_box(poly1305::sign([0x24u8; 32], black_box(&buffer)));
        });
    }

    // ring on the same machine, for the ratios in README.md.
    for (name, algorithm, key) in [
        ("aes128gcm", &ring::aead::AES_128_GCM, &[0x42u8; 32][..16]),
        ("aes256gcm", &ring::aead::AES_256_GCM, &[0x42; 32][..]),
    ] {
        use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey};
        let key = LessSafeKey::new(UnboundKey::new(algorithm, key).expect("key"));
        for &size in &sizes {
            let mut buffer = vec![0x5au8; size];
            bench(&format!("ring {name}-seal"), size, || {
                let nonce = Nonce::assume_unique_for_key(nonce);
                let data = black_box(&mut buffer);
                let tag = key.seal_in_place_separate_tag(nonce, Aad::from(&aad), data);
                black_box(tag.expect("seal").as_ref()[0]);
            });
        }
    }

    for &size in &[64usize, 1024, 16384] {
        let data = vec![0x61u8; size];
        bench("sha256", size, || {
            black_box(sha2::sha256(black_box(&data)));
        });
        bench("sha384", size, || {
            black_box(sha2::sha384(black_box(&data)));
        });
        bench("sha3-256", size, || {
            black_box(sha3::sha3_256(black_box(&data)));
        });
    }
    for &size in &[64usize, 1024, 16384] {
        let data = vec![0x61u8; size];
        bench("sha1", size, || {
            black_box(rock::sha1::digest(black_box(&data)));
        });
    }

    // Through ring as well, because the ratio depends much on the processor.
    for &size in &[64usize, 128, 256, 1024, 16384] {
        let data = vec![0x61u8; size];
        bench("sha512", size, || {
            black_box(sha2::sha512(black_box(&data)));
        });
        bench("ring sha512", size, || {
            black_box(ring::digest::digest(
                &ring::digest::SHA512,
                black_box(&data),
            ));
        });
    }

    // MTProto: 256 B is a small message, 128 KiB a file part. "then" is what
    // receiving costs without the fused kernel.
    let aes = Aes256::new(&[0x42; 32]);
    for &size in &[256usize, 16384, 131_072] {
        let mut data = vec![0x61u8; size];
        bench("aes256-ige-encrypt", size, || {
            ige_encrypt(&aes, &[1; 32], black_box(&mut data)).expect("len");
        });
        bench("aes256-ige-decrypt", size, || {
            ige_decrypt(&aes, &[1; 32], black_box(&mut data)).expect("len");
        });
        bench("aes256-ige-decrypt then sha256", size, || {
            let mut hash = Sha256::new();
            hash.update(&[7; 32]);
            ige_decrypt(&aes, &[1; 32], black_box(&mut data)).expect("len");
            hash.update(&data);
            black_box(hash.finish());
        });
        bench("aes256-ige-decrypt with sha256", size, || {
            let mut hash = Sha256::new();
            hash.update(&[7; 32]);
            ige_decrypt_sha256(&aes, &[1; 32], black_box(&mut data), &mut hash).expect("len");
            black_box(hash.finish());
        });
        bench("aes256-ctr", size, || {
            Ctr::new(&aes, &[1; 16]).apply_keystream(black_box(&mut data));
        });
    }

    let mut shake_out = [0u8; 1344];
    bench("shake128-squeeze", 1344, || {
        let mut xof = sha3::Shake128::new();
        xof.absorb(&[1u8; 34]);
        xof.squeeze(black_box(&mut shake_out));
    });

    let hmac_key = hmac::Key::<Sha256>::new(&[0x0b; 32]);
    bench("hmac-sha256-32B", 32, || {
        black_box(hmac::sign(&hmac_key, black_box(&[0u8; 32])));
    });
    let hmac_key = hmac::Key::<Sha512>::new(&[0x0b; 32]);
    let ring_key = ring::hmac::Key::new(ring::hmac::HMAC_SHA512, &[0x0b; 32]);
    for &size in &[32usize, 1024] {
        let data = vec![0x61u8; size];
        bench("hmac-sha512", size, || {
            black_box(hmac::sign(&hmac_key, black_box(&data)));
        });
        bench("ring hmac-sha512", size, || {
            black_box(ring::hmac::sign(&ring_key, black_box(&data)));
        });
    }
    bench("hmac-sha512-key", 0, || {
        black_box(&hmac::Key::<Sha512>::new(black_box(&[0x0b; 32])));
    });
    // PBKDF2 (RFC 8018) as a caller builds it from HMAC: a hundred iterations for one block.
    bench("pbkdf2-hmac-sha512-100", 0, || {
        let key = hmac::Key::<Sha512>::new(black_box(b"password"));
        let mut block = hmac::sign(&key, b"salt\0\0\0\x01");
        let mut sum = [0u8; 64];
        for _ in 0..100 {
            for (sum, byte) in sum.iter_mut().zip(block.as_bytes()) {
                *sum ^= byte;
            }
            block = hmac::sign(&key, block.as_bytes());
        }
        black_box(sum);
    });
    let mut derived = [0u8; 64];
    bench("ring pbkdf2-hmac-sha512-100", 0, || {
        ring::pbkdf2::derive(
            ring::pbkdf2::PBKDF2_HMAC_SHA512,
            std::num::NonZeroU32::new(100).expect("not zero"),
            b"salt",
            black_box(b"password"),
            &mut derived,
        );
        black_box(&derived);
    });
    let signer = ed25519::SigningKey::from_seed(&[0x55; 32]);
    bench("ed25519-sign", 0, || {
        black_box(signer.sign(black_box(&[0x20; 64])));
    });
    // A TLS 1.3 key-schedule step: extract plus one 32-byte expand.
    bench("hkdf-sha256-extract+expand", 0, || {
        let prk = hkdf::extract::<Sha256>(&[1u8; 32], black_box(&[2u8; 32]));
        let mut out = [0u8; 32];
        prk.expand(&[b"tls13 key".as_slice()], &mut out)
            .expect("len");
        black_box(out);
    });
    bench("hkdf-sha384-extract+expand", 0, || {
        let prk = hkdf::extract::<Sha384>(&[1u8; 48], black_box(&[2u8; 48]));
        let mut out = [0u8; 48];
        prk.expand(&[b"tls13 key".as_slice()], &mut out)
            .expect("len");
        black_box(out);
    });

    let private = x25519::PrivateKey::from_bytes([0x33; 32]);
    let peer = x25519::PrivateKey::from_bytes([0x44; 32]).public_key();
    bench("x25519-public-key", 0, || {
        black_box(black_box(&private).public_key());
    });
    bench("x25519-agree", 0, || {
        black_box(black_box(&private).agree(&peer).expect("agree"));
    });

    let seed = [0x55u8; mlkem::KEY_SEED_LEN];
    bench("mlkem768-keygen", 0, || {
        black_box(mlkem::generate(black_box(&seed)));
    });
    let (dk, ek) = mlkem::generate(&seed);
    bench("mlkem768-load", 0, || {
        black_box(&mlkem::DecapsulationKey::from_bytes(black_box(
            dk.as_bytes(),
        )));
    });
    bench("mlkem768-encaps", 0, || {
        black_box(ek.encapsulate(black_box(&[9u8; 32])));
    });
    let (ciphertext, _) = ek.encapsulate(&[9u8; 32]);
    bench("mlkem768-decaps", 0, || {
        black_box(dk.decapsulate(black_box(&ciphertext)).expect("decaps"));
    });

    let signer =
        ecdsa::SigningKey::from_private_key(&ecdsa::ECDSA_P256_SHA256_ASN1_SIGNING, &[0x11; 32])
            .expect("key");
    let message = [0x20u8; 130];
    let signature = signer.sign(&message);
    let public = signer.public_key().to_vec();
    bench("ecdsa-p256-verify", 0, || {
        ecdsa::ECDSA_P256_SHA256_ASN1
            .verify(&public, black_box(&message), signature.as_bytes())
            .expect("verify");
    });

    bench("ecdsa-p256-sign", 0, || {
        black_box(signer.sign(black_box(&message)));
    });
    let private = ecdh::p256::PrivateKey::from_bytes(&[0x33; 32]).expect("key");
    let peer = ecdh::p256::PrivateKey::from_bytes(&[0x44; 32])
        .expect("key")
        .public_key();
    bench("p256-private-key", 0, || {
        black_box(&ecdh::p256::PrivateKey::from_bytes(black_box(&[0x33; 32])));
    });
    bench("p256-public-key", 0, || {
        black_box(black_box(&private).public_key());
    });
    bench("p256-agree", 0, || {
        black_box(black_box(&private).agree(&peer));
    });

    // ring on the same machine, for the ratios in README.md. Its keys are random and serve one
    // agreement, so making one is a part of both times; the scalar alone is cheap.
    {
        use ring::{agreement, rand::SystemRandom, signature as ring_signature};
        let rng = SystemRandom::new();
        let new_key =
            || agreement::EphemeralPrivateKey::generate(&agreement::ECDH_P256, &rng).expect("key");
        bench("ring p256-public-key", 0, || {
            black_box(new_key().compute_public_key().expect("public key"));
        });
        let peer = agreement::UnparsedPublicKey::new(&agreement::ECDH_P256, *peer.as_bytes());
        bench("ring p256-agree", 0, || {
            agreement::agree_ephemeral(new_key(), &peer, |secret| black_box(secret[0]))
                .expect("agree");
        });
        let algorithm = &ring_signature::ECDSA_P256_SHA256_ASN1_SIGNING;
        let document =
            ring_signature::EcdsaKeyPair::generate_pkcs8(algorithm, &rng).expect("key pair");
        let pair = ring_signature::EcdsaKeyPair::from_pkcs8(algorithm, document.as_ref(), &rng)
            .expect("key pair");
        bench("ring ecdsa-p256-sign", 0, || {
            black_box(pair.sign(&rng, black_box(&message)).expect("sign"));
        });
        let public = ring_signature::UnparsedPublicKey::new(
            &ring_signature::ECDSA_P256_SHA256_ASN1,
            &public,
        );
        bench("ring ecdsa-p256-verify", 0, || {
            public
                .verify(black_box(&message), signature.as_bytes())
                .expect("verify");
        });
    }

    let signer =
        ecdsa::SigningKey::from_private_key(&ecdsa::ECDSA_P384_SHA384_ASN1_SIGNING, &[0x11; 48])
            .expect("key");
    let signature = signer.sign(&message);
    let public = signer.public_key().to_vec();
    bench("ecdsa-p384-verify", 0, || {
        ecdsa::ECDSA_P384_SHA384_ASN1
            .verify(&public, black_box(&message), signature.as_bytes())
            .expect("verify");
    });
    bench("ecdsa-p384-sign", 0, || {
        black_box(signer.sign(black_box(&message)));
    });
    let private = ecdh::p384::PrivateKey::from_bytes(&[0x33; 48]).expect("key");
    let peer = ecdh::p384::PrivateKey::from_bytes(&[0x44; 48])
        .expect("key")
        .public_key();
    bench("p384-private-key", 0, || {
        black_box(&ecdh::p384::PrivateKey::from_bytes(black_box(&[0x33; 48])));
    });
    bench("p384-agree", 0, || {
        black_box(black_box(&private).agree(&peer));
    });

    {
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::rsa::{KeyPair, KeySize};
        use aws_lc_rs::signature::{KeyPair as _, RSA_PSS_SHA256};
        let pair = KeyPair::generate(KeySize::Rsa2048).expect("rsa key");
        let (n, e) = rsa_public_key(pair.public_key().as_ref());
        let key = rsa::PublicKey::from_be_bytes(&n, &e).expect("rsa key");
        let mut rsa_signature = vec![0u8; pair.public_modulus_len()];
        pair.sign(
            &RSA_PSS_SHA256,
            &SystemRandom::new(),
            &message,
            &mut rsa_signature,
        )
        .expect("sign");
        bench("rsa2048-pss-verify", 0, || {
            key.verify_pss(rsa::Digest::Sha256, black_box(&message), &rsa_signature)
                .expect("verify");
        });
        // As in TLS, where a certificate's key checks one signature.
        bench("rsa2048-load-and-pss-verify", 0, || {
            rsa::PublicKey::from_be_bytes(black_box(&n), &e)
                .expect("rsa key")
                .verify_pss(rsa::Digest::Sha256, black_box(&message), &rsa_signature)
                .expect("verify");
        });
    }

    modular_powers::<32>();
    modular_powers::<48>();
    modular_powers::<64>();
}

/// Powers modulo a number of `L` words: the exponent 65537 of RSA and a secret one of full length.
/// OpenSSL, which is only the reference here, keeps what it computed about the modulus for the
/// first one, as `Modulus` does.
fn modular_powers<const L: usize>() {
    use openssl::bn::{BigNum, BigNumContext};
    use openssl::rsa::{Padding, Rsa};
    use rock::bignum::{Modulus, Uint};

    let bits = 64 * L;
    // SplitMix64: any odd modulus does.
    let mut state = 0x5eed_u64;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut integer = || Uint::<L>::from_limbs(std::array::from_fn(|_| next()));
    let bytes = |x: &Uint<L>| {
        let mut out = vec![0u8; 8 * L];
        x.write_be_bytes(&mut out).expect("length");
        out
    };
    let mut limbs = *integer().limbs();
    limbs[0] |= 1;
    limbs[L - 1] |= 1 << 63;
    let n = Uint::from_limbs(limbs);
    let modulus = Modulus::new(n).expect("odd");
    let (base, exponent) = (integer().shr1(), bytes(&integer()));

    let n_openssl = BigNum::from_slice(&bytes(&n)).expect("bn");
    let base_bytes = bytes(&base);
    let e = BigNum::from_u32(65537).expect("bn");
    let key = Rsa::from_public_components(n_openssl.to_owned().expect("bn"), e).expect("key");
    let mut out = vec![0u8; 8 * L];
    bench(&format!("power{bits}-e65537"), 0, || {
        let power = modulus.pow_public_vartime(black_box(&base), &[1, 0, 1]);
        black_box(power.expect("reduced"));
    });
    bench(&format!("openssl power{bits}-e65537"), 0, || {
        key.public_encrypt(black_box(&base_bytes), &mut out, Padding::NONE)
            .expect("power");
        black_box(&out);
    });

    bench(&format!("power{bits}-secret"), 0, || {
        black_box(modulus.pow_ct(black_box(&base), black_box(&exponent))).expect("reduced");
    });
    let mut context = BigNumContext::new().expect("bn");
    let base = BigNum::from_slice(&base_bytes).expect("bn");
    let mut secret = BigNum::from_slice(&exponent).expect("bn");
    secret.set_const_time();
    let mut power = BigNum::new().expect("bn");
    bench(&format!("openssl power{bits}-secret"), 0, || {
        power
            .mod_exp(black_box(&base), &secret, &n_openssl, &mut context)
            .expect("power");
        black_box(&power);
    });
}

/// Splits a DER `RSAPublicKey` into modulus and exponent.
fn rsa_public_key(der: &[u8]) -> (Vec<u8>, Vec<u8>) {
    fn read(der: &[u8], at: &mut usize) -> (u8, Vec<u8>) {
        let tag = der[*at];
        let mut len = der[*at + 1] as usize;
        *at += 2;
        if len & 0x80 != 0 {
            let count = len & 0x7f;
            len = 0;
            for _ in 0..count {
                len = (len << 8) | der[*at] as usize;
                *at += 1;
            }
        }
        let value = der[*at..*at + len].to_vec();
        *at += len;
        (tag, value)
    }
    let mut at = 0;
    let (_, sequence) = read(der, &mut at);
    let mut inner = 0;
    let (_, n) = read(&sequence, &mut inner);
    let (_, e) = read(&sequence, &mut inner);
    (n, e)
}
