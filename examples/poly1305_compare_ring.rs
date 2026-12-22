use std::hint::black_box;
use std::time::{Duration, Instant};

use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};
use rock::poly1305::sign;

const SIZES: &[usize] = &[64, 256, 1024, 4096, 16 * 1024];
const MIN_TIME: Duration = Duration::from_millis(250);

fn main() {
    println!("size,rock_poly1305_ns_per_byte,ring_chacha20_poly1305_seal_ns_per_byte");
    for &size in SIZES {
        let message = deterministic_message(size);
        let rock_key = [9u8; 32];
        let ring_key = LessSafeKey::new(
            UnboundKey::new(&CHACHA20_POLY1305, &[7u8; 32]).expect("valid ring key"),
        );

        let rock = bench_rock(rock_key, &message);
        let ring = bench_ring(&ring_key, &message);

        println!("{size},{:.3},{:.3}", rock.ns_per_byte, ring.ns_per_byte);
    }

    eprintln!(
        "note: ring does not expose standalone Poly1305; the ring column measures public ChaCha20-Poly1305 seal, which includes stream encryption and AEAD framing."
    );
}

struct BenchResult {
    ns_per_byte: f64,
}

fn bench_rock(key: [u8; 32], message: &[u8]) -> BenchResult {
    let mut iterations = 0u64;
    let start = Instant::now();

    while start.elapsed() < MIN_TIME {
        black_box(sign(black_box(key), black_box(message)));
        iterations += 1;
    }

    BenchResult {
        ns_per_byte: start.elapsed().as_nanos() as f64 / iterations as f64 / message.len() as f64,
    }
}

fn bench_ring(key: &LessSafeKey, message: &[u8]) -> BenchResult {
    let mut iterations = 0u64;
    let mut buffer = vec![0u8; message.len() + CHACHA20_POLY1305.tag_len()];
    let start = Instant::now();

    while start.elapsed() < MIN_TIME {
        buffer[..message.len()].copy_from_slice(message);
        buffer.truncate(message.len());
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key([0u8; 12]),
            Aad::empty(),
            black_box(&mut buffer),
        )
        .expect("ring seal succeeds");
        black_box(&buffer);
        iterations += 1;
    }

    BenchResult {
        ns_per_byte: start.elapsed().as_nanos() as f64 / iterations as f64 / message.len() as f64,
    }
}

fn deterministic_message(size: usize) -> Vec<u8> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut out = vec![0u8; size];
    for byte in &mut out {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *byte = seed as u8;
    }
    out
}
