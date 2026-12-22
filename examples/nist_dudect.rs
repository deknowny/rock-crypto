//! Dudect-style fixed-vs-random timing check for the P-256 / P-384 secret
//! scalar operations.
//!
//! For each operation, class A always uses one fixed secret and class B a
//! secret drawn from a pool of random secrets (all prepared outside the
//! timed region; public inputs are identical in both classes):
//!
//! - `p256-agree`, `p384-agree`: variable-base constant-time multiplication
//!   (ECDH) with the fixed scalar `1` (a single set bit: the most extreme
//!   window pattern) vs random scalars;
//! - `p256-public-key`, `p384-public-key`: fixed-base multiplication, same
//!   keys;
//! - `p256-sign`: ECDSA P-256 / SHA-256 signing of a fixed message with the
//!   key `1` vs random keys (varies the private key and the RFC 6979
//!   nonce).
//!
//! `ROCK_DUDECT_FIXED=random` replaces the fixed scalar `1` with one fixed
//! random scalar (separates "low-weight scalar" effects from noise).
//!
//! Secret-dependent timing shows up as a large Welch |t|; constant-time code
//! stays well below 4.5 on an idle machine. Classes are interleaved
//! pseudorandomly. `cargo run --release --example nist_dudect`
//! (`ROCK_DUDECT_SAMPLES` overrides the per-operation sample count).

use std::hint::black_box;
use std::time::Instant;

use rock::{ecdh, ecdsa};

const SAMPLES: usize = 20_000;
const POOL: usize = 64;

fn main() {
    let samples = std::env::var("ROCK_DUDECT_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SAMPLES);

    // Random secrets from a xorshift stream: the harness needs varied
    // secrets, not unpredictable ones. The top byte is masked so every
    // value is below n.
    let mut state = 0x6e69_7374_7032_3536u64;
    let mut random_bytes = |len: usize| {
        let mut out = vec![0u8; len];
        for byte in &mut out {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        out[0] &= 0x7f;
        out
    };
    let pool_256: Vec<Vec<u8>> = (0..POOL).map(|_| random_bytes(32)).collect();
    let pool_384: Vec<Vec<u8>> = (0..POOL).map(|_| random_bytes(48)).collect();
    let fixed_random = std::env::var("ROCK_DUDECT_FIXED").is_ok_and(|value| value == "random");
    let (one_256, one_384) = if fixed_random {
        (random_bytes(32), random_bytes(48))
    } else {
        let mut one_256 = vec![0u8; 32];
        one_256[31] = 1;
        let mut one_384 = vec![0u8; 48];
        one_384[47] = 1;
        (one_256, one_384)
    };
    println!(
        "fixed_class={}",
        if fixed_random { "random" } else { "one" }
    );

    let fixed = ecdh::p256::PrivateKey::from_slice(&one_256).unwrap();
    let pool: Vec<_> = pool_256
        .iter()
        .map(|bytes| ecdh::p256::PrivateKey::from_slice(bytes).unwrap())
        .collect();
    let peer = ecdh::p256::PrivateKey::from_bytes(&[0x77; 32])
        .unwrap()
        .public_key();
    let mut index = 0usize;
    let result = measure(samples, 0x7032_3536_6167, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool[index] } else { &fixed };
        let start = Instant::now();
        let shared = key.agree(black_box(&peer));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(shared.as_bytes()[0]);
        elapsed
    });
    report("p256-agree", &result);
    let result = measure(samples, 0x7032_3536_7062, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool[index] } else { &fixed };
        let start = Instant::now();
        let public = key.public_key();
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(public);
        elapsed
    });
    report("p256-public-key", &result);

    let fixed = ecdh::p384::PrivateKey::from_slice(&one_384).unwrap();
    let pool: Vec<_> = pool_384
        .iter()
        .map(|bytes| ecdh::p384::PrivateKey::from_slice(bytes).unwrap())
        .collect();
    let peer = ecdh::p384::PrivateKey::from_bytes(&[0x77; 48])
        .unwrap()
        .public_key();
    let result = measure(samples, 0x7033_3834_6167, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool[index] } else { &fixed };
        let start = Instant::now();
        let shared = key.agree(black_box(&peer));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(shared.as_bytes()[0]);
        elapsed
    });
    report("p384-agree", &result);
    let result = measure(samples, 0x7033_3834_7062, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool[index] } else { &fixed };
        let start = Instant::now();
        let public = key.public_key();
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(public);
        elapsed
    });
    report("p384-public-key", &result);

    let alg = &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING;
    let fixed = ecdsa::SigningKey::from_private_key(alg, &one_256).unwrap();
    let pool: Vec<_> = pool_256
        .iter()
        .map(|bytes| ecdsa::SigningKey::from_private_key(alg, bytes).unwrap())
        .collect();
    let message = [0x4du8; 64];
    let result = measure(samples, 0x7032_3536_7367, |class_b| {
        index = (index + 1) % POOL;
        let key = if class_b { &pool[index] } else { &fixed };
        let start = Instant::now();
        let signature = key.sign(black_box(&message));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(signature);
        elapsed
    });
    report("p256-sign", &result);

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
    for _ in 0..100 {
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
