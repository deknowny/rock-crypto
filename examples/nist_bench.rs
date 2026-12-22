//! P-256 / P-384 ECDH and ECDSA latency: rock vs ring.
//!
//! `cargo run --release --example nist_bench`. Tune the per-row time budget
//! with `ROCK_BENCH_MIN_MS`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use ring::agreement;
use ring::signature::{self as ring_sig, KeyPair};
use rock::{ecdh, ecdsa};

const DEFAULT_MIN_TIME: Duration = Duration::from_millis(500);

fn main() {
    let min_time = std::env::var("ROCK_BENCH_MIN_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_MIN_TIME);
    let rng = ring::rand::SystemRandom::new();

    println!("operation,implementation,iterations,ns_per_op");

    // ECDH: one variable-base constant-time multiplication per agreement.
    // ring keys are single-use, so ring's agreement rows include key
    // generation; the keygen rows let audit/nist.md subtract it.
    let p256_key = ecdh::p256::PrivateKey::from_bytes(&[0x42; 32]).unwrap();
    let p256_peer = ecdh::p256::PrivateKey::from_bytes(&[0x24; 32])
        .unwrap()
        .public_key();
    row(
        "ecdh-p256-agree",
        "rock",
        bench(min_time, || {
            p256_key.agree(black_box(&p256_peer)).as_bytes()[0]
        }),
    );
    row(
        "ecdh-p256-keygen+agree",
        "ring",
        bench(min_time, || {
            ring_agree(&agreement::ECDH_P256, &rng, p256_peer.as_bytes())
        }),
    );
    row(
        "ecdh-p256-public-key",
        "rock",
        bench(min_time, || p256_key.public_key().as_bytes()[1]),
    );
    row(
        "ecdh-p256-keygen+public-key",
        "ring",
        bench(min_time, || ring_public(&agreement::ECDH_P256, &rng)),
    );

    let p384_key = ecdh::p384::PrivateKey::from_bytes(&[0x42; 48]).unwrap();
    let p384_peer = ecdh::p384::PrivateKey::from_bytes(&[0x24; 48])
        .unwrap()
        .public_key();
    row(
        "ecdh-p384-agree",
        "rock",
        bench(min_time, || {
            p384_key.agree(black_box(&p384_peer)).as_bytes()[0]
        }),
    );
    row(
        "ecdh-p384-keygen+agree",
        "ring",
        bench(min_time, || {
            ring_agree(&agreement::ECDH_P384, &rng, p384_peer.as_bytes())
        }),
    );
    row(
        "ecdh-p384-public-key",
        "rock",
        bench(min_time, || p384_key.public_key().as_bytes()[1]),
    );
    row(
        "ecdh-p384-keygen+public-key",
        "ring",
        bench(min_time, || ring_public(&agreement::ECDH_P384, &rng)),
    );

    // ECDSA on a 64-byte message.
    let message = [0x33u8; 64];
    for (name, rock_sign, rock_verify, ring_sign, ring_verify, len) in [
        (
            "p256-sha256",
            &ecdsa::ECDSA_P256_SHA256_ASN1_SIGNING,
            &ecdsa::ECDSA_P256_SHA256_ASN1,
            &ring_sig::ECDSA_P256_SHA256_ASN1_SIGNING,
            &ring_sig::ECDSA_P256_SHA256_ASN1,
            32,
        ),
        (
            "p384-sha384",
            &ecdsa::ECDSA_P384_SHA384_ASN1_SIGNING,
            &ecdsa::ECDSA_P384_SHA384_ASN1,
            &ring_sig::ECDSA_P384_SHA384_ASN1_SIGNING,
            &ring_sig::ECDSA_P384_SHA384_ASN1,
            48,
        ),
    ] {
        let key = ecdsa::SigningKey::from_private_key(rock_sign, &[0x5a; 48][..len]).unwrap();
        let signature = key.sign(&message);
        let public = key.public_key().to_vec();
        row(
            &format!("ecdsa-{name}-verify"),
            "rock",
            bench(min_time, || {
                rock_verify
                    .verify(&public, black_box(&message), signature.as_bytes())
                    .is_ok() as u8
            }),
        );
        let ring_public = ring_sig::UnparsedPublicKey::new(ring_verify, public.clone());
        row(
            &format!("ecdsa-{name}-verify"),
            "ring",
            bench(min_time, || {
                ring_public
                    .verify(black_box(&message), signature.as_bytes())
                    .is_ok() as u8
            }),
        );
        row(
            &format!("ecdsa-{name}-sign"),
            "rock",
            bench(min_time, || key.sign(black_box(&message)).as_bytes()[4]),
        );
        let pkcs8 = ring_sig::EcdsaKeyPair::generate_pkcs8(ring_sign, &rng).unwrap();
        let pair = ring_sig::EcdsaKeyPair::from_pkcs8(ring_sign, pkcs8.as_ref(), &rng).unwrap();
        black_box(pair.public_key());
        row(
            &format!("ecdsa-{name}-sign"),
            "ring",
            bench(min_time, || {
                pair.sign(&rng, black_box(&message)).unwrap().as_ref()[4]
            }),
        );
    }
}

fn ring_agree(
    alg: &'static agreement::Algorithm,
    rng: &ring::rand::SystemRandom,
    peer: &[u8],
) -> u8 {
    let key = agreement::EphemeralPrivateKey::generate(alg, rng).unwrap();
    agreement::agree_ephemeral(
        key,
        &agreement::UnparsedPublicKey::new(alg, peer),
        |secret| secret[0],
    )
    .unwrap()
}

fn ring_public(alg: &'static agreement::Algorithm, rng: &ring::rand::SystemRandom) -> u8 {
    let key = agreement::EphemeralPrivateKey::generate(alg, rng).unwrap();
    key.compute_public_key().unwrap().as_ref()[1]
}

/// Runs `f` for at least `min_time` (after a 20 ms warm-up) and returns
/// `(iterations, elapsed)`; outputs are folded into a checksum.
fn bench(min_time: Duration, mut f: impl FnMut() -> u8) -> (u64, Duration) {
    let mut checksum = 0u8;
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(20) {
        checksum ^= f();
    }
    let mut iterations = 0u64;
    let start = Instant::now();
    while start.elapsed() < min_time {
        for _ in 0..4 {
            checksum ^= f();
        }
        iterations += 4;
    }
    let elapsed = start.elapsed();
    black_box(checksum);
    (iterations, elapsed)
}

fn row(operation: &str, implementation: &str, (iterations, elapsed): (u64, Duration)) {
    let ns = elapsed.as_nanos() as f64 / iterations as f64;
    println!("{operation},{implementation},{iterations},{ns:.0}");
}
