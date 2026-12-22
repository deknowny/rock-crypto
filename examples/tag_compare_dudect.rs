//! Dudect-style timing check for tag comparison in HMAC verify and
//! ChaCha20-Poly1305 open.
//!
//! Both classes present an *invalid* tag for the same key and message:
//!
//! - class A: the correct tag with its **first** byte flipped;
//! - class B: the correct tag with its **last** byte flipped.
//!
//! A short-circuiting comparison returns measurably earlier for class A.
//! A constant-time comparison shows no statistically meaningful difference
//! (|t| well below 4.5). Classes are interleaved pseudorandomly so drift
//! affects both equally. Run on an idle machine:
//! `cargo run --release --example tag_compare_dudect`.

use std::hint::black_box;
use std::time::Instant;

use rock::aead::chacha20poly1305 as aead;
use rock::hmac;
use rock::sha2::Sha256;

const SAMPLES: usize = 200_000;
const MESSAGE_LEN: usize = 64;

fn main() {
    let samples = std::env::var("ROCK_DUDECT_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SAMPLES);
    let message = [0x5au8; MESSAGE_LEN];

    // HMAC-SHA256 verify.
    let key = hmac::Key::<Sha256>::new(b"dudect hmac key");
    let good = hmac::sign(&key, &message);
    let mut first = good.as_bytes().to_vec();
    first[0] ^= 1;
    let mut last = good.as_bytes().to_vec();
    last[31] ^= 1;
    let result = measure(samples, 0x6864_7564_6563_7431, |class_b| {
        let tag = if class_b { &last } else { &first };
        let start = Instant::now();
        let outcome = hmac::verify(&key, black_box(&message), black_box(tag));
        let elapsed = start.elapsed().as_nanos() as f64;
        assert!(black_box(outcome).is_err());
        elapsed
    });
    report("hmac-sha256-verify", &result);

    // ChaCha20-Poly1305 open. The buffer is restored outside the timed
    // region, because a failed open zeroes it.
    let aead_key = aead::Key::new([0x24u8; 32]);
    let nonce = aead::Nonce::new([7u8; 12]);
    let mut ciphertext = message.to_vec();
    let tag = aead_key
        .seal_in_place_detached(nonce, b"aad", &mut ciphertext)
        .expect("seal");
    let mut first = *tag.as_bytes();
    first[0] ^= 1;
    let mut last = *tag.as_bytes();
    last[15] ^= 1;
    let (first, last) = (aead::Tag::new(first), aead::Tag::new(last));
    let mut buffer = ciphertext.clone();
    let result = measure(samples, 0x6165_6164_6475_6463, |class_b| {
        buffer.copy_from_slice(&ciphertext);
        let tag = if class_b { &last } else { &first };
        let start = Instant::now();
        let outcome = aead_key.open_in_place_detached(nonce, b"aad", black_box(&mut buffer), tag);
        let elapsed = start.elapsed().as_nanos() as f64;
        assert!(black_box(outcome).is_err());
        elapsed
    });
    report("chacha20poly1305-open", &result);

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
