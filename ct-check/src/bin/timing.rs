//! Two-class timing comparison with controls, for the secret-key operations and the tag checks.
//!
//! Unlike a plain fixed-versus-random run, both classes do the same preparation: a random value is
//! drawn for every sample, the class's value is written to one shared buffer and the key is built
//! there, all outside the timed region. The classes therefore do not differ in the address or the
//! cache state of the secret, only in its value. Every operation is measured in three scenarios:
//!
//! - `null`: both classes are random. Any signal here is noise of the machine or of the harness;
//! - `low`: the value 1 (or zero bytes) against random values;
//! - `fixed`: one fixed random value against random values.
//!
//! For the tag checks the classes are the position of the wrong byte: first or last.
//!
//! `cargo run --release --bin timing -- [GROUP]`, where GROUP is `p256`, `p384`, `other` or
//! absent for all. `ROCK_DUDECT_SAMPLES` scales the number of samples in percent (default 100).

use std::hint::black_box;
use std::time::Instant;

use rock::aead::chacha20poly1305 as aead;
use rock::sha2::Sha256;
use rock::{ecdh, ecdsa, ed25519, hmac, mlkem, x25519};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Random bytes below every group order used here (the top bit is clear).
    fn fill(&mut self, out: &mut [u8]) {
        for byte in out.iter_mut() {
            *byte = (self.next() >> 32) as u8;
        }
        out[0] &= 0x7f;
    }
}

macro_rules! timed {
    ($operation:expr) => {{
        let start = Instant::now();
        let result = $operation;
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(result);
        elapsed
    }};
}

fn main() {
    let group = std::env::args().nth(1).unwrap_or_default();
    let percent = std::env::var("ROCK_DUDECT_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(100);
    let scaled = |samples: usize| samples * percent / 100;
    let wanted = |name: &str| group.is_empty() || group == name;

    if wanted("p256") {
        let peer = ecdh::p256::PrivateKey::from_bytes(&[0x77; 32])
            .unwrap()
            .public_key();
        secret("p256-agree", scaled(20_000), 32, |bytes| {
            let key = ecdh::p256::PrivateKey::from_slice(bytes).unwrap();
            timed!(key.agree(black_box(&peer)))
        });
        secret("p256-public-key", scaled(20_000), 32, |bytes| {
            let key = ecdh::p256::PrivateKey::from_slice(bytes).unwrap();
            timed!(key.public_key())
        });
        secret("p256-sign", scaled(20_000), 32, |bytes| {
            let algorithm = &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING;
            let key = ecdsa::SigningKey::from_private_key(algorithm, bytes).unwrap();
            timed!(key.sign(black_box(&[0x4d; 64])))
        });
    }
    if wanted("p384") {
        let peer = ecdh::p384::PrivateKey::from_bytes(&[0x77; 48])
            .unwrap()
            .public_key();
        secret("p384-agree", scaled(10_000), 48, |bytes| {
            let key = ecdh::p384::PrivateKey::from_slice(bytes).unwrap();
            timed!(key.agree(black_box(&peer)))
        });
        secret("p384-public-key", scaled(10_000), 48, |bytes| {
            let key = ecdh::p384::PrivateKey::from_slice(bytes).unwrap();
            timed!(key.public_key())
        });
    }
    if wanted("other") {
        let peer = x25519::PrivateKey::from_bytes([0x77; 32]).public_key();
        secret("x25519-agree", scaled(50_000), 32, |bytes| {
            let key = x25519::PrivateKey::from_slice(bytes).unwrap();
            timed!(key.agree(black_box(&peer)).is_ok())
        });
        secret("x25519-public-key", scaled(50_000), 32, |bytes| {
            let key = x25519::PrivateKey::from_slice(bytes).unwrap();
            timed!(key.public_key())
        });
        secret("ed25519-sign", scaled(50_000), 32, |bytes| {
            let key = ed25519::SigningKey::from_seed_slice(bytes).unwrap();
            timed!(key.sign(black_box(&[0x4d; 64])))
        });
        // The public key stays the same, because sampling the matrix from it takes a time that
        // depends on it. Only the 1152 bytes of the secret vector change, so the ciphertext is
        // rejected (implicitly) in both classes.
        let (dk, ek) = mlkem::generate(&[0x77; 64]);
        let (ciphertext, _) = ek.encapsulate(&[0x4d; 32]);
        let mut expanded = *dk.as_bytes();
        secret("mlkem768-decapsulate", scaled(20_000), 1152, |bytes| {
            // Clearing the top bit of both 12-bit coefficients in 3 bytes keeps them below q.
            for (out, chunk) in expanded.chunks_mut(3).zip(bytes.chunks(3)) {
                out.copy_from_slice(&[chunk[0], chunk[1] & 0xf7, chunk[2] & 0x7f]);
            }
            let dk = mlkem::DecapsulationKey::from_bytes(&expanded).unwrap();
            timed!(dk.decapsulate(black_box(&ciphertext)).is_ok())
        });

        let message = [0x5a; 64];
        let key = hmac::Key::<Sha256>::new(b"timing check key");
        let good = hmac::sign(&key, &message);
        wrong_byte(
            "hmac-sha256-verify",
            scaled(400_000),
            good.as_bytes(),
            |tag| timed!(hmac::verify(&key, black_box(&message), black_box(tag)).is_err()),
        );
        let key = aead::Key::new([0x24; 32]);
        let nonce = aead::Nonce::new([7; 12]);
        let mut ciphertext = message;
        let good = key
            .seal_in_place_detached(nonce, b"aad", &mut ciphertext)
            .unwrap();
        wrong_byte(
            "chacha20poly1305-open",
            scaled(400_000),
            good.as_bytes(),
            |tag| {
                let mut buffer = ciphertext;
                let tag = aead::Tag::new(tag.try_into().unwrap());
                timed!(
                    key.open_in_place_detached(nonce, b"aad", black_box(&mut buffer), &tag)
                        .is_err()
                )
            },
        );
    }
}

/// Compares secret values: random against random, a low value, and one fixed random value.
fn secret(name: &str, samples: usize, len: usize, mut run: impl FnMut(&[u8]) -> f64) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut low = vec![0u8; len];
    low[len - 1] = 1;
    let mut fixed = vec![0u8; len];
    rng.fill(&mut fixed);
    let mut slot = vec![0u8; len];
    let mut random = vec![0u8; len];
    for (scenario, value) in [("null", None), ("low", Some(low)), ("fixed", Some(fixed))] {
        measure(name, scenario, samples, |class_a| {
            rng.fill(&mut random);
            let source = match &value {
                Some(value) if class_a => value,
                _ => &random,
            };
            slot.copy_from_slice(source);
            run(black_box(&slot))
        });
    }
}

/// Compares the position of the wrong byte of a tag.
fn wrong_byte(name: &str, samples: usize, good: &[u8], mut run: impl FnMut(&[u8]) -> f64) {
    let mut slot = good.to_vec();
    let last = good.len() - 1;
    for (scenario, a, b) in [("null", 0, 0), ("position", 0, last), ("swapped", last, 0)] {
        measure(name, scenario, samples, |class_a| {
            slot.copy_from_slice(good);
            slot[black_box(if class_a { a } else { b })] ^= 1;
            run(black_box(&slot))
        });
    }
}

/// Interleaves the classes pseudorandomly and prints Welch's t for the fastest 50% and 95% of the
/// samples: a real difference shows in both, interrupts mostly in the second.
fn measure(name: &str, scenario: &str, samples: usize, mut run: impl FnMut(bool) -> f64) {
    let mut order = Rng(0x6374_7469_6d69_6e67);
    let mut classes = [Vec::new(), Vec::new()];
    for i in 0..samples + samples / 50 {
        let class_a = (order.next() >> 40) & 1 == 0;
        let elapsed = run(class_a);
        // The first samples warm up caches and the clock.
        if i >= samples / 50 {
            classes[usize::from(!class_a)].push(elapsed);
        }
    }
    let [mut a, mut b] = classes;
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    let (t50, _) = welch(&a, &b, 50);
    let (t95, difference) = welch(&a, &b, 95);
    println!(
        "{name:24} {scenario:9} median_a={:<9} median_b={:<9} difference_ns={difference:<9.2} t50={t50:<8.2} t95={t95:.2}",
        a[a.len() / 2],
        b[b.len() / 2],
    );
}

/// Welch's t and the difference of means over the fastest `percent` of each sorted class.
fn welch(a: &[f64], b: &[f64], percent: usize) -> (f64, f64) {
    let stats = |values: &[f64]| {
        let kept = &values[..values.len() * percent / 100];
        let count = kept.len() as f64;
        let mean = kept.iter().sum::<f64>() / count;
        let variance = kept.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0);
        (mean, variance / count)
    };
    let ((mean_a, error_a), (mean_b, error_b)) = (stats(a), stats(b));
    let difference = mean_a - mean_b;
    (
        difference / (error_a + error_b).sqrt().max(1e-9),
        difference,
    )
}
