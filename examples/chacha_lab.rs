//! Temporary: checks and times the candidates of `chacha20poly1305::lab` next to ring.
use std::hint::black_box;
use std::time::{Duration, Instant};

use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};
use rock::aead::chacha20poly1305::{self as current, lab::VARIANTS};

const SIZES: [usize; 7] = [16, 64, 256, 1024, 1350, 4096, 16384];
const KEY: [u8; 32] = [0x42; 32];
const NONCE: [u8; 12] = [7; 12];
const AAD: [u8; 5] = [0x17, 3, 3, 0x40, 0x11];

fn time(best: &mut f64, mut op: impl FnMut()) {
    let start = Instant::now();
    let mut count = 0u32;
    while start.elapsed() < Duration::from_millis(12) {
        for _ in 0..32 {
            op();
        }
        count += 32;
    }
    *best = best.min(start.elapsed().as_secs_f64() * 1e9 / f64::from(count));
}

fn check(
    name: &str,
    seal: rock::aead::chacha20poly1305::lab::Crypt,
    open: rock::aead::chacha20poly1305::lab::Crypt,
) {
    let lengths = (0..=2100).chain([4096, 4097, 5000, 16384, 16385, 20000, 70001]);
    for len in lengths {
        let key: [u8; 32] = std::array::from_fn(|i| (i * 7 + len) as u8);
        let ring_key = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, &key).unwrap());
        let aad = vec![0x3c; len % 41];
        let plain: Vec<u8> = (0..len)
            .map(|i| {
                if len % 5 == 0 {
                    0xff
                } else {
                    (i * i + 3 * i) as u8
                }
            })
            .collect();
        let mut expected = plain.clone();
        let nonce = Nonce::assume_unique_for_key(NONCE);
        let tag = ring_key
            .seal_in_place_separate_tag(nonce, Aad::from(&aad), &mut expected)
            .unwrap();
        let mut data = plain.clone();
        let ours = seal(&key, &NONCE, &aad, &mut data, &[0; 16]);
        assert!(data == expected, "{name}: ciphertext of {len}");
        assert_eq!(ours, tag.as_ref(), "{name}: tag of {len}");
        open(&key, &NONCE, &aad, &mut data, &ours);
        assert!(data == plain, "{name}: opened {len}");
    }
}

fn main() {
    let variants: Vec<_> = VARIANTS.iter().filter(|v| runs(v.name)).collect();
    for v in variants.iter().filter(|v| !v.name.starts_with("only")) {
        check(v.name, v.seal, v.open);
    }
    println!("lab checked {} variants", variants.len());
    let chacha = current::Key::new(KEY);
    let ring_key = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, &KEY).unwrap());
    let rows = 2 + variants.len();
    let mut best = vec![[[f64::INFINITY; SIZES.len()]; 2]; rows];
    for _ in 0..6 {
        for (column, &size) in SIZES.iter().enumerate() {
            let mut data = vec![0x5a; size];
            let mut opened = vec![0; size];
            let nonce = || Nonce::assume_unique_for_key(NONCE);
            time(&mut best[0][0][column], || {
                black_box(
                    ring_key
                        .seal_in_place_separate_tag(nonce(), Aad::from(&AAD), black_box(&mut data))
                        .unwrap(),
                );
            });
            let tag = ring_key
                .seal_in_place_separate_tag(nonce(), Aad::from(&AAD), &mut data)
                .unwrap();
            let tag: [u8; 16] = tag.as_ref().try_into().unwrap();
            time(&mut best[0][1][column], || {
                opened.copy_from_slice(&data);
                black_box(
                    ring_key
                        .open_in_place_separate_tag(
                            nonce(),
                            Aad::from(&AAD),
                            tag.into(),
                            black_box(&mut opened),
                            0..,
                        )
                        .unwrap(),
                );
            });
            let sealed = data.clone();
            time(&mut best[1][0][column], || {
                black_box(
                    chacha
                        .seal_in_place_detached(
                            current::Nonce::new(NONCE),
                            &AAD,
                            black_box(&mut data),
                        )
                        .unwrap(),
                );
            });
            time(&mut best[1][1][column], || {
                opened.copy_from_slice(&sealed);
                chacha
                    .open_in_place_detached(
                        current::Nonce::new(NONCE),
                        &AAD,
                        black_box(&mut opened),
                        &current::Tag::new(tag),
                    )
                    .unwrap();
            });
            for (v, row) in variants.iter().zip(&mut best[2..]) {
                time(&mut row[0][column], || {
                    black_box((v.seal)(
                        black_box(&KEY),
                        &NONCE,
                        &AAD,
                        black_box(&mut data),
                        &tag,
                    ));
                });
                time(&mut row[1][column], || {
                    opened.copy_from_slice(&sealed);
                    black_box((v.open)(
                        black_box(&KEY),
                        &NONCE,
                        &AAD,
                        black_box(&mut opened),
                        &tag,
                    ));
                });
            }
        }
    }
    let names = ["ring", "current"]
        .into_iter()
        .chain(variants.iter().map(|v| v.name));
    println!("lab {:24} {SIZES:?}", "");
    for (name, row) in names.zip(&best) {
        for (op, times) in ["seal", "open"].iter().zip(row) {
            let times: Vec<String> = times.iter().map(|t| format!("{t:8.0}")).collect();
            println!("lab {op} {name:20} {}", times.join(" "));
        }
    }
}

fn runs(name: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    if name.contains("512") {
        return is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl");
    }
    #[cfg(target_arch = "aarch64")]
    if name.contains("sve2") {
        return std::arch::is_aarch64_feature_detected!("sve2");
    }
    let _ = name;
    true
}
