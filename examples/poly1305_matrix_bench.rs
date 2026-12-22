use std::hint::black_box;
use std::time::{Duration, Instant};

use rock::poly1305::{TAG_LEN, sign};

const DEFAULT_SIZES: &[usize] = &[
    16,
    64,
    256,
    1024,
    2048,
    4096,
    8192,
    16 * 1024,
    32 * 1024,
    64 * 1024,
    256 * 1024,
    1024 * 1024,
    4 * 1024 * 1024,
];
const TARGET_BYTES: usize = 128 * 1024 * 1024;

fn main() {
    let min_time = std::env::var("ROCK_BENCH_MIN_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_millis(250));

    let sizes = benchmark_sizes();

    println!("kind,implementation,size,iterations,total_ns,ns_per_byte,checksum");
    for size in sizes {
        let message = deterministic_message(size);
        run_standalone_rows(&message, min_time);
        run_aead_rows(&message, min_time);
    }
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

fn run_standalone_rows(message: &[u8], min_time: Duration) {
    let key = [0x42u8; 32];

    print_row(
        "standalone",
        "rock",
        message.len(),
        bench_fixed_iterations(message.len(), min_time, || {
            *sign(black_box(key), black_box(message)).as_bytes()
        }),
    );

    let openssl_key = openssl_rs_poly1305_key(key);
    print_row(
        "standalone",
        "openssl-rs",
        message.len(),
        bench_fixed_iterations(message.len(), min_time, || {
            openssl_rs_poly1305(&openssl_key, message)
        }),
    );

    print_row(
        "standalone",
        "aws-lc-sys",
        message.len(),
        bench_fixed_iterations(message.len(), min_time, || {
            aws_lc_sys_poly1305(key, message)
        }),
    );
}

fn run_aead_rows(message: &[u8], min_time: Duration) {
    let ring_key = ring_chacha20_poly1305_key();
    print_row(
        "aead",
        "ring-chacha20-poly1305",
        message.len(),
        bench_aead_iterations(message, min_time, |buffer| {
            ring_chacha20_poly1305_seal(&ring_key, buffer)
        }),
    );

    let aws_lc_key = aws_lc_rs_chacha20_poly1305_key();
    print_row(
        "aead",
        "aws-lc-rs-chacha20-poly1305",
        message.len(),
        bench_aead_iterations(message, min_time, |buffer| {
            aws_lc_rs_chacha20_poly1305_seal(&aws_lc_key, buffer)
        }),
    );
}

struct BenchResult {
    iterations: usize,
    total_ns: u128,
    ns_per_byte: f64,
    checksum: u64,
}

fn bench_fixed_iterations<F>(message_len: usize, min_time: Duration, mut f: F) -> BenchResult
where
    F: FnMut() -> [u8; TAG_LEN],
{
    let iterations = iteration_count(message_len, min_time);
    let start = Instant::now();
    let mut checksum = 0u64;

    for _ in 0..iterations {
        let tag = f();
        checksum = checksum
            .wrapping_add(u64::from_le_bytes(tag[..8].try_into().expect("tag word")))
            .rotate_left(1);
    }

    let total_ns = start.elapsed().as_nanos();
    BenchResult {
        iterations,
        total_ns,
        ns_per_byte: total_ns as f64 / (iterations * message_len) as f64,
        checksum,
    }
}

fn bench_aead_iterations<F>(message: &[u8], min_time: Duration, mut seal: F) -> BenchResult
where
    F: FnMut(&mut Vec<u8>) -> [u8; TAG_LEN],
{
    let iterations = iteration_count(message.len(), min_time);
    let mut buffer = Vec::with_capacity(message.len() + TAG_LEN);
    let start = Instant::now();
    let mut checksum = 0u64;

    for _ in 0..iterations {
        buffer.clear();
        buffer.extend_from_slice(message);
        let tag = seal(&mut buffer);
        checksum = checksum
            .wrapping_add(u64::from_le_bytes(tag[..8].try_into().expect("tag word")))
            .rotate_left(1);
    }

    let total_ns = start.elapsed().as_nanos();
    BenchResult {
        iterations,
        total_ns,
        ns_per_byte: total_ns as f64 / (iterations * message.len()) as f64,
        checksum,
    }
}

fn iteration_count(message_len: usize, min_time: Duration) -> usize {
    let bytes_based = TARGET_BYTES / message_len.max(1);
    let time_floor = (min_time.as_millis() as usize).saturating_mul(16);
    bytes_based.max(time_floor).clamp(64, 2_000_000)
}

fn print_row(kind: &str, implementation: &str, size: usize, result: BenchResult) {
    println!(
        "{kind},{implementation},{size},{},{},{:.3},{:016x}",
        result.iterations, result.total_ns, result.ns_per_byte, result.checksum
    );
}

fn deterministic_message(size: usize) -> Vec<u8> {
    let mut seed = 0x8664_a7e2_cafe_babeu64;
    let mut out = vec![0u8; size];
    for byte in &mut out {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *byte = (seed >> 56) as u8;
    }
    out
}

fn openssl_rs_poly1305_key(key: [u8; 32]) -> openssl::pkey::PKey<openssl::pkey::Private> {
    use openssl::pkey::{Id, PKey};

    PKey::private_key_from_raw_bytes(&key, Id::POLY1305).expect("valid Poly1305 key")
}

fn openssl_rs_poly1305(
    pkey: &openssl::pkey::PKey<openssl::pkey::Private>,
    message: &[u8],
) -> [u8; TAG_LEN] {
    use openssl::sign::Signer;

    let mut signer = Signer::new_without_digest(pkey).expect("Poly1305 signer");
    signer.update(message).expect("Poly1305 update");
    let tag = signer.sign_to_vec().expect("Poly1305 final");
    tag.try_into().expect("Poly1305 tag length")
}

fn aws_lc_sys_poly1305(key: [u8; 32], message: &[u8]) -> [u8; TAG_LEN] {
    #[repr(align(64))]
    struct AlignedState(aws_lc_sys::poly1305_state);

    let mut state = AlignedState([0u8; 512]);
    let mut tag = [0u8; TAG_LEN];

    unsafe {
        aws_lc_sys::CRYPTO_poly1305_init(&mut state.0, key.as_ptr());
        aws_lc_sys::CRYPTO_poly1305_update(&mut state.0, message.as_ptr(), message.len());
        aws_lc_sys::CRYPTO_poly1305_finish(&mut state.0, tag.as_mut_ptr());
    }

    tag
}

fn ring_chacha20_poly1305_key() -> ring::aead::LessSafeKey {
    use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};

    let _ = (Aad::empty(), Nonce::assume_unique_for_key([0u8; 12]));
    LessSafeKey::new(
        UnboundKey::new(&CHACHA20_POLY1305, &[0x24u8; 32]).expect("valid ring AEAD key"),
    )
}

fn ring_chacha20_poly1305_seal(
    key: &ring::aead::LessSafeKey,
    buffer: &mut Vec<u8>,
) -> [u8; TAG_LEN] {
    use ring::aead::{Aad, Nonce};

    let message_len = buffer.len();
    key.seal_in_place_append_tag(
        Nonce::assume_unique_for_key([0u8; 12]),
        Aad::empty(),
        buffer,
    )
    .expect("ring seal");

    buffer[message_len..].try_into().expect("ring tag length")
}

fn aws_lc_rs_chacha20_poly1305_key() -> aws_lc_rs::aead::LessSafeKey {
    use aws_lc_rs::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};

    let _ = (Aad::empty(), Nonce::assume_unique_for_key([0u8; 12]));
    LessSafeKey::new(
        UnboundKey::new(&CHACHA20_POLY1305, &[0x24u8; 32]).expect("valid AWS-LC AEAD key"),
    )
}

fn aws_lc_rs_chacha20_poly1305_seal(
    key: &aws_lc_rs::aead::LessSafeKey,
    buffer: &mut Vec<u8>,
) -> [u8; TAG_LEN] {
    use aws_lc_rs::aead::{Aad, Nonce};

    let message_len = buffer.len();
    key.seal_in_place_append_tag(
        Nonce::assume_unique_for_key([0u8; 12]),
        Aad::empty(),
        buffer,
    )
    .expect("AWS-LC seal");

    buffer[message_len..].try_into().expect("AWS-LC tag length")
}
