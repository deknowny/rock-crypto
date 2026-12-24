//! ChaCha20-Poly1305 here and in `ring`, in turn on the same machine.
//!
//! Prints the shortest time of many short runs for each: a shared machine only ever adds time.
//! `ROCK_BENCH_SIZES` replaces the payload sizes. Opening includes a copy of the ciphertext in both.
//! With `--no-default-features --features asm` an AArch64 build does not use SVE2, and here an x86_64
//! build does not use AVX-512.

use std::hint::black_box;
use std::time::Instant;

use ring::aead::{self, Aad, LessSafeKey, UnboundKey};
use rock::aead::chacha20poly1305::{Key, Nonce};

const AAD: [u8; 13] = [0x17; 13];
const NONCE: [u8; 12] = [7; 12];

/// Nanoseconds of one call in the fastest of the runs, for each operation.
fn fastest<const N: usize>(size: usize, mut operations: [&mut dyn FnMut(); N]) -> [f64; N] {
    let calls = (200_000 / (size + 400)).max(4);
    let mut best = [f64::MAX; N];
    for _ in 0..400 {
        for (best, operation) in best.iter_mut().zip(&mut operations) {
            let start = Instant::now();
            for _ in 0..calls {
                operation();
            }
            *best = best.min(start.elapsed().as_secs_f64() * 1e9 / calls as f64);
        }
    }
    best
}

fn main() {
    #[cfg(all(
        target_arch = "x86_64",
        feature = "asm",
        not(any(feature = "std", feature = "portable"))
    ))]
    rock::backend::configure(rock::backend::Backend::Avx2).expect("the CPU has AVX2");
    let sizes: Vec<usize> = match std::env::var("ROCK_BENCH_SIZES") {
        Ok(list) if !list.is_empty() => list
            .split(',')
            .map(|size| size.parse().expect("ROCK_BENCH_SIZES is a list of numbers"))
            .collect(),
        _ => vec![
            16, 64, 128, 192, 256, 320, 512, 1024, 1350, 4096, 16_384, 65_536,
        ],
    };
    let ours = Key::new([0x42; 32]);
    let theirs = LessSafeKey::new(UnboundKey::new(&aead::CHACHA20_POLY1305, &[0x42; 32]).unwrap());
    let ring_nonce = || aead::Nonce::assume_unique_for_key(NONCE);
    println!("size | seal: rock ns, ring ns, ratio | open: rock ns, ring ns, ratio");
    for size in sizes {
        let mut a = vec![0x5a; size];
        let mut b = a.clone();
        let mut sealed = a.clone();
        let tag = ours
            .seal_in_place_detached(Nonce::new(NONCE), &AAD, &mut sealed)
            .unwrap();
        let ring_tag = aead::Tag::from(*tag.as_bytes());
        let (mut c, mut d) = (sealed.clone(), sealed.clone());
        let times = fastest(
            size,
            [
                &mut || {
                    let _ = black_box(
                        ours.seal_in_place_detached(Nonce::new(NONCE), &AAD, black_box(&mut a))
                            .unwrap(),
                    );
                },
                &mut || {
                    let _ = black_box(
                        theirs
                            .seal_in_place_separate_tag(
                                ring_nonce(),
                                Aad::from(AAD),
                                black_box(&mut b),
                            )
                            .unwrap(),
                    );
                },
                &mut || {
                    c.copy_from_slice(&sealed);
                    ours.open_in_place_detached(Nonce::new(NONCE), &AAD, black_box(&mut c), &tag)
                        .unwrap();
                },
                &mut || {
                    d.copy_from_slice(&sealed);
                    let _ = black_box(
                        theirs
                            .open_in_place_separate_tag(
                                ring_nonce(),
                                Aad::from(AAD),
                                ring_tag,
                                black_box(&mut d),
                                0..,
                            )
                            .unwrap(),
                    );
                },
            ],
        );
        let [seal, ring_seal, open, ring_open] = times;
        println!(
            "{size:5} | {seal:8.1} {ring_seal:8.1} {:5.2} | {open:8.1} {ring_open:8.1} {:5.2}",
            seal / ring_seal,
            open / ring_open,
        );
    }
}
