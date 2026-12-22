//! SHA-256 / SHA-512 throughput: rock vs ring.
//!
//! `cargo run --release --example sha2_bench`. Tune with `ROCK_BENCH_SIZES`
//! (comma-separated byte counts) and `ROCK_BENCH_MIN_MS`.

use std::hint::black_box;
use std::time::{Duration, Instant};

const DEFAULT_SIZES: &[usize] = &[64, 1024, 16 * 1024];
const DEFAULT_MIN_TIME: Duration = Duration::from_millis(300);

fn main() {
    let min_time = std::env::var("ROCK_BENCH_MIN_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_MIN_TIME);
    let sizes = std::env::var("ROCK_BENCH_SIZES")
        .ok()
        .and_then(|value| {
            value
                .split(',')
                .map(|size| size.trim().parse::<usize>())
                .collect::<Result<Vec<_>, _>>()
                .ok()
        })
        .unwrap_or_else(|| DEFAULT_SIZES.to_vec());

    println!("implementation,size,iterations,ns_per_call,ns_per_byte,mib_per_s");
    for size in sizes {
        let message: Vec<u8> = (0..size).map(|index| (index * 31 + 7) as u8).collect();
        row(
            "rock-sha256",
            size,
            bench(&message, min_time, |m| rock::sha2::sha256(m)[0]),
        );
        row(
            "ring-sha256",
            size,
            bench(&message, min_time, |m| {
                ring::digest::digest(&ring::digest::SHA256, m).as_ref()[0]
            }),
        );
        row(
            "rock-sha512",
            size,
            bench(&message, min_time, |m| rock::sha2::sha512(m)[0]),
        );
        row(
            "ring-sha512",
            size,
            bench(&message, min_time, |m| {
                ring::digest::digest(&ring::digest::SHA512, m).as_ref()[0]
            }),
        );
    }
}

/// Runs `f` repeatedly for at least `min_time` and returns
/// `(iterations, elapsed)`. The first output byte is folded into a checksum
/// so the computation cannot be removed.
fn bench(message: &[u8], min_time: Duration, f: impl Fn(&[u8]) -> u8) -> (u64, Duration) {
    let mut checksum = 0u8;
    // Warm-up, and calibrate a batch size that takes roughly 1 ms.
    let mut batch = 1u64;
    loop {
        let start = Instant::now();
        for _ in 0..batch {
            checksum ^= f(black_box(message));
        }
        if start.elapsed() > Duration::from_millis(1) {
            break;
        }
        batch *= 2;
    }
    let mut iterations = 0u64;
    let start = Instant::now();
    while start.elapsed() < min_time {
        for _ in 0..batch {
            checksum ^= f(black_box(message));
        }
        iterations += batch;
    }
    let elapsed = start.elapsed();
    black_box(checksum);
    (iterations, elapsed)
}

fn row(name: &str, size: usize, (iterations, elapsed): (u64, Duration)) {
    let ns_per_call = elapsed.as_nanos() as f64 / iterations as f64;
    let ns_per_byte = ns_per_call / size.max(1) as f64;
    let mib_per_s = (size as f64 * iterations as f64) / elapsed.as_secs_f64() / (1024.0 * 1024.0);
    println!("{name},{size},{iterations},{ns_per_call:.1},{ns_per_byte:.3},{mib_per_s:.0}");
}
