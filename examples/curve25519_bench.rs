//! X25519 and Ed25519 latency: rock vs ring.
//!
//! `cargo run --release --example curve25519_bench`. Tune the per-row time
//! budget with `ROCK_BENCH_MIN_MS`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use ring::signature::KeyPair;

const DEFAULT_MIN_TIME: Duration = Duration::from_millis(500);

fn main() {
    let min_time = std::env::var("ROCK_BENCH_MIN_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_MIN_TIME);
    let rng = ring::rand::SystemRandom::new();

    println!("operation,implementation,iterations,ns_per_op");

    // X25519: one agreement (variable-base ladder) per call.
    let rock_key = rock::x25519::PrivateKey::from_bytes([0x42; 32]);
    let peer = rock::x25519::PrivateKey::from_bytes([0x24; 32]).public_key();
    row(
        "x25519-agree",
        "rock",
        bench(min_time, || {
            rock_key.agree(black_box(&peer)).unwrap().as_bytes()[0]
        }),
    );
    let peer_bytes = *peer.as_bytes();
    row(
        "x25519-agree",
        "ring",
        bench(min_time, || {
            // ring keys are single-use, so generation is timed as well; it is
            // reported separately below and subtracted in audit/curve25519.md.
            let key =
                ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::X25519, &rng)
                    .unwrap();
            ring::agreement::agree_ephemeral(
                key,
                &ring::agreement::UnparsedPublicKey::new(&ring::agreement::X25519, &peer_bytes),
                |secret| secret[0],
            )
            .unwrap()
        }),
    );
    row(
        "x25519-keygen",
        "rock",
        bench(min_time, || rock_key.public_key().as_bytes()[0]),
    );
    row(
        "x25519-keygen+public",
        "ring",
        bench(min_time, || {
            let key =
                ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::X25519, &rng)
                    .unwrap();
            key.compute_public_key().unwrap().as_ref()[0]
        }),
    );
    row(
        "x25519-keygen-only",
        "ring",
        bench(min_time, || {
            let key =
                ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::X25519, &rng)
                    .unwrap();
            black_box(&key);
            0
        }),
    );

    // Ed25519 on a 64-byte message.
    let seed = [0x5a; 32];
    let message = [0x33u8; 64];
    let rock_signer = rock::ed25519::SigningKey::from_seed(&seed);
    let ring_signer = ring::signature::Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
    row(
        "ed25519-sign",
        "rock",
        bench(min_time, || {
            rock_signer.sign(black_box(&message)).as_bytes()[0]
        }),
    );
    row(
        "ed25519-sign",
        "ring",
        bench(min_time, || {
            ring_signer.sign(black_box(&message)).as_ref()[0]
        }),
    );
    let signature = rock_signer.sign(&message);
    let public = rock_signer.public_key();
    row(
        "ed25519-verify",
        "rock",
        bench(min_time, || {
            public.verify(black_box(&message), &signature).is_ok() as u8
        }),
    );
    let ring_public = ring::signature::UnparsedPublicKey::new(
        &ring::signature::ED25519,
        ring_signer.public_key().as_ref().to_vec(),
    );
    row(
        "ed25519-verify",
        "ring",
        bench(min_time, || {
            ring_public
                .verify(black_box(&message), signature.as_bytes())
                .is_ok() as u8
        }),
    );
    row(
        "ed25519-keygen",
        "rock",
        bench(min_time, || {
            rock::ed25519::SigningKey::from_seed(black_box(&seed))
                .public_key()
                .as_bytes()[0]
        }),
    );
    row(
        "ed25519-keygen",
        "ring",
        bench(min_time, || {
            ring::signature::Ed25519KeyPair::from_seed_unchecked(black_box(&seed))
                .unwrap()
                .public_key()
                .as_ref()[0]
        }),
    );
}

/// Runs `f` for at least `min_time` (after a 50 ms warm-up) and returns
/// `(iterations, elapsed)`; outputs are folded into a checksum.
fn bench(min_time: Duration, mut f: impl FnMut() -> u8) -> (u64, Duration) {
    let mut checksum = 0u8;
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(50) {
        checksum ^= f();
    }
    let mut iterations = 0u64;
    let start = Instant::now();
    while start.elapsed() < min_time {
        for _ in 0..16 {
            checksum ^= f();
        }
        iterations += 16;
    }
    let elapsed = start.elapsed();
    black_box(checksum);
    (iterations, elapsed)
}

fn row(operation: &str, implementation: &str, (iterations, elapsed): (u64, Duration)) {
    let ns = elapsed.as_nanos() as f64 / iterations as f64;
    println!("{operation},{implementation},{iterations},{ns:.0}");
}
