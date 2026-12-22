use std::hint::black_box;
use std::time::{Duration, Instant};

use rock::poly1305::sign;

const SIZES: &[usize] = &[
    0,
    1,
    2,
    15,
    16,
    17,
    31,
    32,
    33,
    64,
    128,
    256,
    1024,
    4 * 1024,
    16 * 1024,
    64 * 1024,
    1024 * 1024,
];
const MIN_TIME: Duration = Duration::from_millis(250);

fn main() {
    println!("size,iterations,total_ns,ns_per_call,ns_per_byte");

    for &size in SIZES {
        let message = deterministic_message(size);
        let result = bench_portable_dispatch(&message);

        println!(
            "{size},{},{},{:.3},{}",
            result.iterations,
            result.total_ns,
            result.ns_per_call,
            format_optional(result.ns_per_byte)
        );
    }

    print_backend_note();
}

struct BenchResult {
    iterations: u64,
    total_ns: u128,
    ns_per_call: f64,
    ns_per_byte: Option<f64>,
}

fn bench_portable_dispatch(message: &[u8]) -> BenchResult {
    // Use a fixed key so the benchmark is deterministic. Poly1305 keys are
    // one-time in protocols, but repeated use in a local microbenchmark is not
    // modeling protocol security; it is only timing the implementation path.
    let key = [0x42u8; 32];
    let start = Instant::now();
    let mut iterations = 0u64;

    while start.elapsed() < MIN_TIME {
        black_box(sign(black_box(key), black_box(message)));
        iterations += 1;
    }

    let total_ns = start.elapsed().as_nanos();
    let ns_per_call = total_ns as f64 / iterations as f64;
    let ns_per_byte = if message.is_empty() {
        None
    } else {
        Some(ns_per_call / message.len() as f64)
    };

    BenchResult {
        iterations,
        total_ns,
        ns_per_call,
        ns_per_byte,
    }
}

fn deterministic_message(size: usize) -> Vec<u8> {
    // Xorshift is enough here because the benchmark only needs stable non-zero
    // bytes that prevent accidental special-case measurements.
    let mut seed = 0x6a09_e667_f3bc_c909u64;
    let mut out = vec![0u8; size];

    for byte in &mut out {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *byte = seed as u8;
    }

    out
}

fn format_optional(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.3}"),
        None => "n/a".to_owned(),
    }
}

fn print_backend_note() {
    #[cfg(all(target_arch = "x86_64", feature = "asm"))]
    eprintln!(
        "note: this measures rock::poly1305::sign public dispatch through the x86_64 asm backend."
    );

    #[cfg(not(all(target_arch = "x86_64", feature = "asm")))]
    eprintln!(
        "note: this measures rock::poly1305::sign public dispatch through portable fallback."
    );
}
