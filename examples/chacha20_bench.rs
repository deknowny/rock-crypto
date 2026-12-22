use std::hint::black_box;
use std::time::{Duration, Instant};

use chacha20::ChaCha20;
use chacha20::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use rock::chacha20::{KEY_LEN, NONCE_LEN, apply_keystream};

const DEFAULT_SIZES: &[usize] = &[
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
    4 * 1024 * 1024,
];
const DEFAULT_MIN_TIME: Duration = Duration::from_millis(250);
const TARGET_BYTES: usize = 128 * 1024 * 1024;

fn main() {
    let min_time = std::env::var("ROCK_BENCH_MIN_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_MIN_TIME);
    let sizes = benchmark_sizes();

    println!("implementation,size,iterations,total_ns,ns_per_call,ns_per_byte,checksum");
    for size in sizes {
        let buffer = deterministic_message(size);
        print_row(
            rock_implementation_name(),
            size,
            bench_rock(&buffer, min_time),
        );
        print_row(
            "rustcrypto-chacha20",
            size,
            bench_rustcrypto(&buffer, min_time),
        );
        print_row(
            "aws-lc-sys-chacha20",
            size,
            bench_aws_lc_sys(&buffer, min_time),
        );
        print_row(
            "openssl-rs-chacha20",
            size,
            bench_openssl_rs(&buffer, min_time),
        );
        print_row(
            "ring-chacha20-poly1305-seal",
            size,
            bench_ring_aead(&buffer, min_time),
        );
        print_row(
            "aws-lc-rs-chacha20-poly1305-seal",
            size,
            bench_aws_lc_rs_aead(&buffer, min_time),
        );
    }

    print_backend_note();
}

struct BenchResult {
    iterations: usize,
    total_ns: u128,
    ns_per_call: f64,
    ns_per_byte: Option<f64>,
    checksum: u64,
}

fn bench_rock(input: &[u8], min_time: Duration) -> BenchResult {
    let key = [0x42u8; KEY_LEN];
    let nonce = [0x24u8; NONCE_LEN];
    bench_iterations(input, min_time, |buffer, counter| {
        apply_keystream(
            black_box(key),
            black_box(nonce),
            black_box(counter),
            black_box(buffer),
        )
        .expect("benchmark sizes stay within the ChaCha20 counter space");
    })
}

fn bench_rustcrypto(input: &[u8], min_time: Duration) -> BenchResult {
    let key = [0x42u8; KEY_LEN];
    let nonce = [0x24u8; NONCE_LEN];
    bench_iterations(input, min_time, |buffer, counter| {
        let mut cipher = ChaCha20::new(black_box(&key.into()), black_box(&nonce.into()));
        cipher.seek(u64::from(black_box(counter)) * rock::chacha20::BLOCK_LEN as u64);
        cipher.apply_keystream(black_box(buffer));
    })
}

fn bench_aws_lc_sys(input: &[u8], min_time: Duration) -> BenchResult {
    let key = [0x42u8; KEY_LEN];
    let nonce = [0x24u8; NONCE_LEN];
    bench_iterations(input, min_time, |buffer, counter| {
        // SAFETY: `buffer` is valid for reads and writes of `buffer.len()`
        // bytes. AWS-LC explicitly permits `in == out` for this function. Key
        // and nonce have the RFC 8439 lengths required by the C ABI.
        unsafe {
            aws_lc_sys::CRYPTO_chacha_20(
                buffer.as_mut_ptr(),
                buffer.as_ptr(),
                buffer.len(),
                key.as_ptr(),
                nonce.as_ptr(),
                counter,
            );
        }
    })
}

fn bench_openssl_rs(input: &[u8], min_time: Duration) -> BenchResult {
    let key = [0x42u8; KEY_LEN];
    let nonce = [0x24u8; NONCE_LEN];
    bench_iterations_with_scratch(input, min_time, |buffer, scratch, counter| {
        let iv = openssl_chacha20_iv(counter, nonce);
        let mut crypter = openssl::symm::Crypter::new(
            openssl::symm::Cipher::chacha20(),
            openssl::symm::Mode::Encrypt,
            &key,
            Some(&iv),
        )
        .expect("OpenSSL ChaCha20 crypter");
        crypter.pad(false);
        let written = crypter
            .update(buffer, scratch)
            .expect("OpenSSL ChaCha20 update");
        let finalized = crypter
            .finalize(&mut scratch[written..])
            .expect("OpenSSL ChaCha20 finalize");
        buffer.copy_from_slice(&scratch[..written + finalized]);
    })
}

fn bench_ring_aead(input: &[u8], min_time: Duration) -> BenchResult {
    let key = ring::aead::LessSafeKey::new(
        ring::aead::UnboundKey::new(&ring::aead::CHACHA20_POLY1305, &[0x42u8; KEY_LEN])
            .expect("valid ring ChaCha20-Poly1305 key"),
    );

    bench_aead_iterations(input, min_time, |buffer, counter| {
        let message_len = buffer.len();
        key.seal_in_place_append_tag(
            ring::aead::Nonce::assume_unique_for_key(nonce_from_counter(counter)),
            ring::aead::Aad::empty(),
            buffer,
        )
        .expect("ring ChaCha20-Poly1305 seal");
        buffer.truncate(message_len);
    })
}

fn bench_aws_lc_rs_aead(input: &[u8], min_time: Duration) -> BenchResult {
    let key = aws_lc_rs::aead::LessSafeKey::new(
        aws_lc_rs::aead::UnboundKey::new(&aws_lc_rs::aead::CHACHA20_POLY1305, &[0x42u8; KEY_LEN])
            .expect("valid AWS-LC ChaCha20-Poly1305 key"),
    );

    bench_aead_iterations(input, min_time, |buffer, counter| {
        let message_len = buffer.len();
        key.seal_in_place_append_tag(
            aws_lc_rs::aead::Nonce::assume_unique_for_key(nonce_from_counter(counter)),
            aws_lc_rs::aead::Aad::empty(),
            buffer,
        )
        .expect("AWS-LC ChaCha20-Poly1305 seal");
        buffer.truncate(message_len);
    })
}

fn bench_iterations<F>(input: &[u8], min_time: Duration, mut apply: F) -> BenchResult
where
    F: FnMut(&mut [u8], u32),
{
    let iterations = iteration_count(input.len(), min_time);
    let mut buffer = input.to_vec();
    let start = Instant::now();
    let mut checksum = 0u64;

    for iteration in 0..iterations {
        // Use a changing public starting counter so repeated iterations do not
        // benchmark only one identical keystream prefix. Counter choice is
        // public and does not affect constant-time expectations.
        let counter = iteration as u32;
        apply(black_box(&mut buffer), counter);

        checksum = checksum
            .wrapping_add(checksum_bytes(&buffer))
            .rotate_left(1);
    }

    let total_ns = start.elapsed().as_nanos();
    let ns_per_call = total_ns as f64 / iterations as f64;
    let ns_per_byte = if input.is_empty() {
        None
    } else {
        Some(total_ns as f64 / (iterations * input.len()) as f64)
    };

    BenchResult {
        iterations,
        total_ns,
        ns_per_call,
        ns_per_byte,
        checksum,
    }
}

fn bench_aead_iterations<F>(input: &[u8], min_time: Duration, mut seal: F) -> BenchResult
where
    F: FnMut(&mut Vec<u8>, u32),
{
    let iterations = iteration_count(input.len(), min_time);
    let mut buffer = Vec::with_capacity(input.len() + 16);
    buffer.extend_from_slice(input);
    let start = Instant::now();
    let mut checksum = 0u64;

    for iteration in 0..iterations {
        if buffer.len() != input.len() {
            buffer.truncate(input.len());
        }
        let counter = iteration as u32;
        seal(black_box(&mut buffer), counter);

        checksum = checksum
            .wrapping_add(checksum_bytes(&buffer))
            .rotate_left(1);
    }

    let total_ns = start.elapsed().as_nanos();
    let ns_per_call = total_ns as f64 / iterations as f64;
    let ns_per_byte = if input.is_empty() {
        None
    } else {
        Some(total_ns as f64 / (iterations * input.len()) as f64)
    };

    BenchResult {
        iterations,
        total_ns,
        ns_per_call,
        ns_per_byte,
        checksum,
    }
}

fn bench_iterations_with_scratch<F>(input: &[u8], min_time: Duration, mut apply: F) -> BenchResult
where
    F: FnMut(&mut [u8], &mut [u8], u32),
{
    let iterations = iteration_count(input.len(), min_time);
    let mut buffer = input.to_vec();
    let mut scratch = vec![0u8; input.len() + 64];
    let start = Instant::now();
    let mut checksum = 0u64;

    for iteration in 0..iterations {
        let counter = iteration as u32;
        apply(black_box(&mut buffer), black_box(&mut scratch), counter);

        checksum = checksum
            .wrapping_add(checksum_bytes(&buffer))
            .rotate_left(1);
    }

    let total_ns = start.elapsed().as_nanos();
    let ns_per_call = total_ns as f64 / iterations as f64;
    let ns_per_byte = if input.is_empty() {
        None
    } else {
        Some(total_ns as f64 / (iterations * input.len()) as f64)
    };

    BenchResult {
        iterations,
        total_ns,
        ns_per_call,
        ns_per_byte,
        checksum,
    }
}

fn openssl_chacha20_iv(counter: u32, nonce: [u8; NONCE_LEN]) -> [u8; 16] {
    // OpenSSL's raw ChaCha20 EVP takes a 128-bit IV. For the benchmark, encode
    // the RFC 8439 32-bit block counter followed by the 96-bit nonce so each
    // implementation advances through the same public counter sequence.
    let mut iv = [0u8; 16];
    iv[..4].copy_from_slice(&counter.to_le_bytes());
    iv[4..].copy_from_slice(&nonce);
    iv
}

fn nonce_from_counter(counter: u32) -> [u8; NONCE_LEN] {
    let mut nonce = [0x24u8; NONCE_LEN];
    nonce[..4].copy_from_slice(&counter.to_le_bytes());
    nonce
}

fn print_row(implementation: &str, size: usize, result: BenchResult) {
    println!(
        "{implementation},{size},{},{},{:.3},{},{:016x}",
        result.iterations,
        result.total_ns,
        result.ns_per_call,
        format_optional(result.ns_per_byte),
        result.checksum
    );
}

fn benchmark_sizes() -> Vec<usize> {
    std::env::var("ROCK_BENCH_SIZES")
        .ok()
        .and_then(|value| {
            let sizes = value
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()
                .ok()?;
            (!sizes.is_empty()).then_some(sizes)
        })
        .unwrap_or_else(|| DEFAULT_SIZES.to_vec())
}

fn iteration_count(message_len: usize, min_time: Duration) -> usize {
    let bytes_based = TARGET_BYTES / message_len.max(1);
    let time_floor = (min_time.as_millis() as usize).saturating_mul(16);
    bytes_based.max(time_floor).clamp(64, 2_000_000)
}

fn deterministic_message(size: usize) -> Vec<u8> {
    // Xorshift is sufficient for stable benchmark input. It is deliberately
    // not used for keys, nonces, or any security boundary.
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut out = vec![0u8; size];

    for byte in &mut out {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *byte = (seed >> 56) as u8;
    }

    out
}

fn checksum_bytes(buffer: &[u8]) -> u64 {
    let mut checksum = buffer.len() as u64;
    if buffer.is_empty() {
        return checksum;
    }

    for &index in sample_indexes(buffer.len()).iter() {
        checksum = checksum
            .wrapping_add(u64::from(buffer[index]))
            .rotate_left(7);
    }
    checksum
}

fn sample_indexes(len: usize) -> [usize; 4] {
    let last = len.saturating_sub(1);
    [0, (len / 3).min(last), (len / 2).min(last), last]
}

fn format_optional(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.3}"),
        None => "n/a".to_owned(),
    }
}

fn rock_implementation_name() -> &'static str {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    {
        "rock-chacha20-aarch64-neon"
    }

    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    {
        "rock-chacha20-x86_64-avx2"
    }

    #[cfg(not(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    )))]
    {
        "rock-chacha20-portable"
    }
}

fn print_backend_note() {
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    eprintln!(
        "note: this measures rock::chacha20::apply_keystream through the AArch64 NEON block backend."
    );

    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    eprintln!(
        "note: this measures rock::chacha20::apply_keystream through the x86_64 AVX2 block backend when available."
    );

    #[cfg(not(all(
        feature = "asm",
        not(feature = "portable"),
        any(target_arch = "aarch64", target_arch = "x86_64")
    )))]
    eprintln!("note: this measures rock::chacha20::apply_keystream through portable fallback.");
}
