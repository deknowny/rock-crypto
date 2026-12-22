//! Dudect-style timing check for the constant-time 2048-bit modexp.
//!
//! Class A uses a fixed all-zero exponent (every window selects table entry 0,
//! the case a leaky implementation would speed up); class B uses fresh random
//! exponents. Base and modulus (Telegram's DH prime) are the same for both
//! classes. Classes are interleaved pseudo-randomly so drift affects both.
//!
//! Set `ROCK_DUDECT_SAMPLES` to change the sample count (default 4000).

use std::hint::black_box;
use std::time::Instant;

use rock::bignum::{Modulus, U2048};
use rock::dh::TELEGRAM_PRIME;

fn main() {
    let samples: usize = std::env::var("ROCK_DUDECT_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4000);
    let modulus = Modulus::new(U2048::from_be_bytes(&TELEGRAM_PRIME).unwrap()).unwrap();
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut base_bytes = [0u8; 256];
    fill_pseudorandom(&mut seed, &mut base_bytes);
    base_bytes[0] &= 0x7f;
    let base = U2048::from_be_bytes(&base_bytes).unwrap();

    let mut class_a = TimingClass::default();
    let mut class_b = TimingClass::default();
    let mut exponent = [0u8; 256];

    // Warm up caches and frequency scaling.
    for _ in 0..50 {
        black_box(modulus.pow_ct(&base, &exponent).unwrap());
    }

    for _ in 0..samples {
        let fixed_class = (next_u64(&mut seed) & 1) == 0;
        if fixed_class {
            exponent.fill(0);
        } else {
            fill_pseudorandom(&mut seed, &mut exponent);
        }
        let start = Instant::now();
        let result = modulus.pow_ct(black_box(&base), black_box(&exponent));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(result.unwrap());
        if fixed_class {
            class_a.push(elapsed);
        } else {
            class_b.push(elapsed);
        }
    }

    println!("samples_a={}", class_a.count);
    println!("samples_b={}", class_b.count);
    println!("mean_a_ns={:.2}", class_a.mean);
    println!("mean_b_ns={:.2}", class_b.mean);
    println!("welch_t={:.3}", welch_t(&class_a, &class_b));
    println!(
        "note=exploratory dudect-style harness; |t| > 4.5 warrants investigation on an idle pinned machine"
    );
}

#[derive(Default)]
struct TimingClass {
    count: usize,
    mean: f64,
    m2: f64,
}

impl TimingClass {
    /// Adds one timing sample using Welford's online variance algorithm.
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

/// Welch's t-statistic between the two timing classes.
fn welch_t(left: &TimingClass, right: &TimingClass) -> f64 {
    (left.mean - right.mean)
        / (left.variance() / left.count as f64 + right.variance() / right.count as f64).sqrt()
}

fn fill_pseudorandom(seed: &mut u64, out: &mut [u8]) {
    for byte in out {
        *byte = next_u64(seed) as u8;
    }
}

fn next_u64(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}
