use std::hint::black_box;
use std::time::Instant;

use rock::poly1305::sign;

// This is intentionally small enough to run as a smoke test in normal
// development. Serious leakage testing should raise the sample count and run on
// an idle, frequency-pinned machine.
const SAMPLES: usize = 20_000;
const MESSAGE_LEN: usize = 256;

fn main() {
    let fixed_key = [7u8; 32];
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut class_a = TimingClass::default();
    let mut class_b = TimingClass::default();

    for index in 0..SAMPLES {
        // Dudect separates timings into two classes. Class A uses fixed inputs;
        // class B uses changing pseudorandom inputs. A constant-time function
        // should not show a statistically meaningful timing difference between
        // these classes once noise is controlled.
        let fixed_class = (next_u64(&mut seed) & 1) == 0;
        let mut key_bytes = [0u8; 32];
        let mut message = [0u8; MESSAGE_LEN];

        if fixed_class {
            message.fill(0x42);
        } else {
            fill_pseudorandom(&mut seed, &mut key_bytes);
            fill_pseudorandom(&mut seed, &mut message);
        }

        let key_bytes = if fixed_class { fixed_key } else { key_bytes };

        let start = Instant::now();
        // `black_box` keeps LLVM from deleting the computation or specializing
        // it around compile-time-known input values.
        let tag = sign(black_box(key_bytes), black_box(&message));
        let elapsed = start.elapsed().as_nanos() as f64;
        black_box(tag);

        if fixed_class {
            class_a.push(elapsed);
        } else {
            class_b.push(elapsed);
        }

        if index % 1024 == 0 {
            spin_noise();
        }
    }

    let t = welch_t(&class_a, &class_b);
    println!("samples_a={}", class_a.count);
    println!("samples_b={}", class_b.count);
    println!("mean_a_ns={:.2}", class_a.mean);
    println!("mean_b_ns={:.2}", class_b.mean);
    println!("welch_t={t:.3}");
    println!(
        "note=exploratory dudect-style harness; run on an idle pinned machine before trusting it"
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
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    /// Returns the sample variance for this timing class.
    fn variance(&self) -> f64 {
        self.m2 / (self.count.saturating_sub(1).max(1) as f64)
    }
}

/// Computes Welch's t-statistic for the two timing classes.
///
/// Large absolute values are a warning sign, not a proof by themselves. Use this
/// harness as a triage tool and confirm suspicious results with a real dudect
/// setup.
fn welch_t(left: &TimingClass, right: &TimingClass) -> f64 {
    let numerator = left.mean - right.mean;
    let denominator =
        (left.variance() / left.count as f64 + right.variance() / right.count as f64).sqrt();
    numerator / denominator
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

fn spin_noise() {
    let mut value = 0u64;
    for _ in 0..128 {
        value = value.wrapping_mul(1664525).wrapping_add(1013904223);
    }
    black_box(value);
}
