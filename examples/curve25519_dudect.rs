//! Dudect-style fixed-vs-random timing check for X25519 and Ed25519 secret
//! key operations.
//!
//! For each operation, class A always uses one fixed secret and class B
//! uses a secret drawn from a pool of random secrets (all prepared outside
//! the timed region; the public inputs are identical in both classes):
//!
//! - `x25519-agree`: ladder with the fixed private key bytes `00..00`
//!   (clamped scalar `2^254`, a single set bit) vs random keys;
//! - `x25519-public-key`: fixed-base multiplication, same keys;
//! - `ed25519-sign`: signing a fixed 64-byte message with the key from seed
//!   `00..00` vs random seeds (this varies the secret scalar and the nonce);
//! - `ed25519-from-seed`: key expansion and public key computation.
//!
//! Secret-dependent timing shows up as a large Welch |t|; constant-time code
//! stays well below 4.5 on an idle machine. Classes are interleaved
//! pseudorandomly. `cargo run --release --example curve25519_dudect`
//! (`ROCK_DUDECT_SAMPLES` overrides the per-operation sample count).

use std::hint::black_box;
use std::time::Instant;

use rock::{ed25519, x25519};

const SAMPLES: usize = 40_000;
const POOL: usize = 256;

fn main() {
    let samples = std::env::var("ROCK_DUDECT_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SAMPLES);

    // Random secrets from a xorshift stream: the harness needs varied
    // secrets, not unpredictable ones.
    let mut state = 0x6375_7276_6532_3535u64;
    let mut random_bytes = || {
        let mut out = [0u8; 32];
        for byte in &mut out {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        out
    };
    let pool_bytes: Vec<[u8; 32]> = (0..POOL).map(|_| random_bytes()).collect();

    let fixed_x = x25519::PrivateKey::from_bytes([0u8; 32]);
    let pool_x: Vec<x25519::PrivateKey> = pool_bytes
        .iter()
        .map(|bytes| x25519::PrivateKey::from_bytes(*bytes))
        .collect();
    let peer = x25519::PrivateKey::from_bytes([0x77; 32]).public_key();
    let mut index = 0usize;
    let result = measure(samples, 0x7832_3535_3139_6167, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool_x[index] } else { &fixed_x };
        let start = Instant::now();
        let shared = key.agree(black_box(&peer));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(shared.is_ok());
        elapsed
    });
    report("x25519-agree", &result);

    let result = measure(samples, 0x7832_3535_3139_7062, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool_x[index] } else { &fixed_x };
        let start = Instant::now();
        let public = key.public_key();
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(public);
        elapsed
    });
    report("x25519-public-key", &result);

    let message = [0x4du8; 64];
    let fixed_ed = ed25519::SigningKey::from_seed(&[0u8; 32]);
    let pool_ed: Vec<ed25519::SigningKey> = pool_bytes
        .iter()
        .map(ed25519::SigningKey::from_seed)
        .collect();
    let result = measure(samples, 0x6564_3235_3531_3973, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool_ed[index] } else { &fixed_ed };
        let start = Instant::now();
        let signature = key.sign(black_box(&message));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(signature);
        elapsed
    });
    report("ed25519-sign", &result);

    let fixed_seed = [0u8; 32];
    let result = measure(samples, 0x6564_3235_3531_3966, |class_b| {
        index = (index + 1) % POOL;
        let seed = if class_b {
            &pool_bytes[index]
        } else {
            &fixed_seed
        };
        let start = Instant::now();
        let key = ed25519::SigningKey::from_seed(black_box(seed));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(key.public_key());
        elapsed
    });
    report("ed25519-from-seed", &result);

    println!("note=dudect-style triage; |t| > 4.5 on an idle machine warrants investigation");
}

struct Measurement {
    a: TimingClass,
    b: TimingClass,
}

/// Collects `samples` timings, choosing the class per sample with a
/// xorshift generator. The top 5% of samples per class are cropped as
/// interrupt/scheduling outliers, as in the dudect paper's percentile
/// pre-processing.
fn measure(samples: usize, seed: u64, mut run: impl FnMut(bool) -> f64) -> Measurement {
    let mut state = seed;
    let mut raw_a = Vec::with_capacity(samples / 2 + 1);
    let mut raw_b = Vec::with_capacity(samples / 2 + 1);
    for _ in 0..1000 {
        black_box(run(false));
    }
    for _ in 0..samples {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let class_b = state & 1 == 1;
        let elapsed = run(class_b);
        if class_b {
            raw_b.push(elapsed);
        } else {
            raw_a.push(elapsed);
        }
    }
    Measurement {
        a: TimingClass::cropped(raw_a),
        b: TimingClass::cropped(raw_b),
    }
}

fn report(name: &str, result: &Measurement) {
    let t = welch_t(&result.a, &result.b);
    println!(
        "{name}: samples_a={} samples_b={} mean_a_ns={:.2} mean_b_ns={:.2} welch_t={t:.3}",
        result.a.count, result.b.count, result.a.mean, result.b.mean
    );
}

#[derive(Default)]
struct TimingClass {
    count: usize,
    mean: f64,
    m2: f64,
}

impl TimingClass {
    fn cropped(mut values: Vec<f64>) -> Self {
        values.sort_by(f64::total_cmp);
        values.truncate(values.len() * 95 / 100);
        let mut class = Self::default();
        for value in values {
            class.push(value);
        }
        class
    }

    /// Welford's online mean/variance update.
    fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn variance(&self) -> f64 {
        self.m2 / (self.count.saturating_sub(1).max(1) as f64)
    }
}

fn welch_t(left: &TimingClass, right: &TimingClass) -> f64 {
    let numerator = left.mean - right.mean;
    let denominator =
        (left.variance() / left.count as f64 + right.variance() / right.count as f64).sqrt();
    numerator / denominator
}
