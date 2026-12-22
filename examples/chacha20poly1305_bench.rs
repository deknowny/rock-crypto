use std::hint::black_box;
use std::time::{Duration, Instant};

use chacha20poly1305::aead::{AeadInPlace, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce};

const DEFAULT_SIZES: &[usize] = &[16, 64, 256, 1024, 8192, 16 * 1024, 64 * 1024];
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
        let message = deterministic_message(size);
        print_row(
            "rock-chacha20poly1305-seal",
            size,
            bench_rock_seal(&message, min_time),
        );
        print_row(
            "ring-chacha20poly1305-seal",
            size,
            bench_ring_seal(&message, min_time),
        );
        print_row(
            "rustcrypto-chacha20poly1305-seal",
            size,
            bench_rustcrypto_seal(&message, min_time),
        );
        print_row(
            "openssl-rs-chacha20poly1305-seal",
            size,
            bench_openssl_rs_seal(&message, min_time),
        );
    }
}

struct BenchResult {
    iterations: usize,
    total_ns: u128,
    ns_per_call: f64,
    ns_per_byte: f64,
    checksum: u64,
}

fn bench_rock_seal(input: &[u8], min_time: Duration) -> BenchResult {
    let key = rock::aead::chacha20poly1305::Key::new([0x42u8; 32]);
    let aad = [0xabu8; 13];

    bench_iterations(input, min_time, |buffer, counter| {
        let nonce = rock::aead::chacha20poly1305::Nonce::new(nonce_from_counter(counter));
        let tag = key
            .seal_in_place_detached(black_box(nonce), black_box(&aad), black_box(buffer))
            .expect("rock ChaCha20-Poly1305 seal");
        checksum_bytes(tag.as_bytes())
    })
}

fn bench_ring_seal(input: &[u8], min_time: Duration) -> BenchResult {
    use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce as RingNonce, UnboundKey};
    let key = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, &[0x42u8; 32]).expect("key"));
    let aad = [0xabu8; 13];

    bench_iterations(input, min_time, |buffer, counter| {
        let nonce = RingNonce::assume_unique_for_key(nonce_from_counter(counter));
        let tag = key
            .seal_in_place_separate_tag(
                black_box(nonce),
                Aad::from(black_box(&aad)),
                black_box(buffer),
            )
            .expect("ring ChaCha20-Poly1305 seal");
        checksum_bytes(tag.as_ref())
    })
}

fn bench_rustcrypto_seal(input: &[u8], min_time: Duration) -> BenchResult {
    let key = Key::from_slice(&[0x42u8; 32]);
    let cipher = ChaCha20Poly1305::new(key);
    let aad = [0xabu8; 13];

    bench_iterations(input, min_time, |buffer, counter| {
        let nonce_bytes = nonce_from_counter(counter);
        let nonce = Nonce::from_slice(&nonce_bytes);
        let tag = cipher
            .encrypt_in_place_detached(black_box(nonce), black_box(&aad), black_box(buffer))
            .expect("RustCrypto ChaCha20-Poly1305 seal");
        checksum_bytes(&tag)
    })
}

fn bench_openssl_rs_seal(input: &[u8], min_time: Duration) -> BenchResult {
    let key = [0x42u8; 32];
    let aad = [0xabu8; 13];

    bench_iterations_with_scratch(input, min_time, |buffer, scratch, counter| {
        let nonce = nonce_from_counter(counter);
        let mut crypter = openssl::symm::Crypter::new(
            openssl::symm::Cipher::chacha20_poly1305(),
            openssl::symm::Mode::Encrypt,
            &key,
            Some(&nonce),
        )
        .expect("OpenSSL ChaCha20-Poly1305 crypter");
        crypter.pad(false);
        crypter.aad_update(black_box(&aad)).expect("OpenSSL AAD");
        let written = crypter
            .update(black_box(buffer), black_box(scratch))
            .expect("OpenSSL ChaCha20-Poly1305 update");
        let finalized = crypter
            .finalize(&mut scratch[written..])
            .expect("OpenSSL ChaCha20-Poly1305 finalize");
        let total = written + finalized;
        buffer.copy_from_slice(&scratch[..total]);

        let mut tag = [0u8; 16];
        crypter.get_tag(&mut tag).expect("OpenSSL tag");
        checksum_bytes(&tag)
    })
}

fn bench_iterations<F>(input: &[u8], min_time: Duration, mut seal: F) -> BenchResult
where
    F: FnMut(&mut [u8], u32) -> u64,
{
    let iterations = iteration_count(input.len(), min_time);
    let mut buffer = input.to_vec();
    let start = Instant::now();
    let mut checksum = 0u64;

    for iteration in 0..iterations {
        buffer.copy_from_slice(input);
        let counter = iteration as u32;
        let tag_checksum = seal(black_box(&mut buffer), black_box(counter));
        checksum = checksum
            .wrapping_add(checksum_bytes(&buffer))
            .wrapping_add(tag_checksum)
            .rotate_left(1);
    }

    bench_result(
        input.len(),
        iterations,
        start.elapsed().as_nanos(),
        checksum,
    )
}

fn bench_iterations_with_scratch<F>(input: &[u8], min_time: Duration, mut seal: F) -> BenchResult
where
    F: FnMut(&mut [u8], &mut [u8], u32) -> u64,
{
    let iterations = iteration_count(input.len(), min_time);
    let mut buffer = input.to_vec();
    let mut scratch = vec![0u8; input.len() + 16];
    let start = Instant::now();
    let mut checksum = 0u64;

    for iteration in 0..iterations {
        buffer.copy_from_slice(input);
        let counter = iteration as u32;
        let tag_checksum = seal(
            black_box(&mut buffer),
            black_box(&mut scratch),
            black_box(counter),
        );
        checksum = checksum
            .wrapping_add(checksum_bytes(&buffer))
            .wrapping_add(tag_checksum)
            .rotate_left(1);
    }

    bench_result(
        input.len(),
        iterations,
        start.elapsed().as_nanos(),
        checksum,
    )
}

fn bench_result(input_len: usize, iterations: usize, total_ns: u128, checksum: u64) -> BenchResult {
    BenchResult {
        iterations,
        total_ns,
        ns_per_call: total_ns as f64 / iterations as f64,
        ns_per_byte: total_ns as f64 / (iterations * input_len) as f64,
        checksum,
    }
}

fn iteration_count(size: usize, min_time: Duration) -> usize {
    let bytes = size.max(1);
    let target_iterations = (TARGET_BYTES / bytes).max(1);
    let min_iterations = (min_time.as_millis() as usize).saturating_mul(1_000);
    target_iterations.max(min_iterations).min(2_000_000)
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

fn deterministic_message(size: usize) -> Vec<u8> {
    (0..size)
        .map(|index| {
            (index as u8)
                .wrapping_mul(37)
                .wrapping_add((index >> 8) as u8)
        })
        .collect()
}

fn nonce_from_counter(counter: u32) -> [u8; 12] {
    let mut nonce = [0x24u8; 12];
    nonce[..4].copy_from_slice(&counter.to_le_bytes());
    nonce
}

fn checksum_bytes(bytes: &[u8]) -> u64 {
    let mut checksum = 0u64;
    for &byte in bytes {
        checksum = checksum.wrapping_mul(131).wrapping_add(u64::from(byte));
    }
    checksum
}

fn print_row(name: &str, size: usize, result: BenchResult) {
    println!(
        "{name},{size},{},{},{:.3},{:.3},{:016x}",
        result.iterations, result.total_ns, result.ns_per_call, result.ns_per_byte, result.checksum
    );
}
