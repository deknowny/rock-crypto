//! Dudect-style timing triage for AES block encryption and key expansion.
//!
//! Run with `--no-default-features` (or `--features portable`) to test the
//! portable bitsliced backend, which is the one whose constant-time property
//! rests on our own code; default builds on AArch64 measure the hardware AES
//! path. Three experiments, each with a fixed class and a random class:
//!
//! 1. `block`: fixed key, fixed plaintext vs random plaintext.
//! 2. `block-zero`: fixed key, all-zero plaintext vs random plaintext (a
//!    classic trigger for table-based and early-exit implementations).
//! 3. `key`: key expansion plus one block, fixed key vs random key.
//!
//! |t| above roughly 4.5 is the usual dudect alarm threshold. This is a
//! triage tool: confirm alarms on an idle, frequency-pinned machine.

use std::hint::black_box;
use std::time::Instant;

use rock::aes::Aes256;

const SAMPLES: usize = 200_000;

fn main() {
    let samples = std::env::var("ROCK_DUDECT_SAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(SAMPLES);
    let fixed_key = [0x3cu8; 32];
    let cipher = Aes256::new(&fixed_key);
    println!(
        "backend={}",
        if cipher.is_hardware_accelerated() {
            "hardware"
        } else {
            "portable-bitsliced"
        }
    );

    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let fixed_block = [0x42u8; 16];
    let block = run(samples, &mut seed, |fixed, seed| {
        let mut data = if fixed { fixed_block } else { random(seed) };
        let start = Instant::now();
        cipher.encrypt_block(black_box(&mut data));
        let elapsed = start.elapsed();
        black_box(data);
        elapsed.as_nanos() as f64
    });
    report("block", &block);

    let block_zero = run(samples, &mut seed, |fixed, seed| {
        let mut data = if fixed { [0u8; 16] } else { random(seed) };
        let start = Instant::now();
        cipher.encrypt_block(black_box(&mut data));
        let elapsed = start.elapsed();
        black_box(data);
        elapsed.as_nanos() as f64
    });
    report("block-zero", &block_zero);

    let key = run(samples / 4, &mut seed, |fixed, seed| {
        let key: [u8; 32] = if fixed {
            fixed_key
        } else {
            let low: [u8; 16] = random(seed);
            let high: [u8; 16] = random(seed);
            let mut key = [0u8; 32];
            key[..16].copy_from_slice(&low);
            key[16..].copy_from_slice(&high);
            key
        };
        let mut data = fixed_block;
        let start = Instant::now();
        let expanded = Aes256::new(black_box(&key));
        expanded.encrypt_block(&mut data);
        let elapsed = start.elapsed();
        black_box((expanded, data));
        elapsed.as_nanos() as f64
    });
    report("key", &key);
    println!("note=exploratory dudect-style harness; |t| > 4.5 warrants investigation");
}

/// Interleaves the two classes pseudo-randomly and returns their statistics.
fn run(
    samples: usize,
    seed: &mut u64,
    mut measure: impl FnMut(bool, &mut u64) -> f64,
) -> [TimingClass; 2] {
    let mut classes = [TimingClass::default(), TimingClass::default()];
    for index in 0..samples {
        let fixed = next_u64(seed) & 1 == 0;
        let elapsed = measure(fixed, seed);
        // Drop the slowest outliers (interrupts, migrations) with a crude
        // cap, as dudect's percentile cropping does.
        if index > 1000 && elapsed > 50.0 * classes[0].mean.max(1.0) {
            continue;
        }
        classes[usize::from(!fixed)].push(elapsed);
    }
    classes
}

fn report(name: &str, classes: &[TimingClass; 2]) {
    let [fixed, random] = classes;
    println!(
        "{name}: samples={}/{} mean_fixed_ns={:.2} mean_random_ns={:.2} welch_t={:.3}",
        fixed.count,
        random.count,
        fixed.mean,
        random.mean,
        welch_t(fixed, random)
    );
}

fn random<const N: usize>(seed: &mut u64) -> [u8; N] {
    core::array::from_fn(|_| next_u64(seed) as u8)
}

#[derive(Default)]
struct TimingClass {
    count: usize,
    mean: f64,
    m2: f64,
}

impl TimingClass {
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

/// Welch's t-statistic between the two classes.
fn welch_t(left: &TimingClass, right: &TimingClass) -> f64 {
    (left.mean - right.mean)
        / (left.variance() / left.count as f64 + right.variance() / right.count as f64).sqrt()
}

fn next_u64(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}
