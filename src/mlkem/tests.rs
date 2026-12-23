//! ML-KEM-768 against the NIST ACVP-Server FIPS 203 vectors (tests/data/mlkem768_acvp.txt):
//! keyGen (KeyGen_internal), encapsulation (Encaps_internal), decapsulation (including
//! implicit rejection), and the encapsulation/decapsulation key checks.

use std::string::String;
use std::vec;
use std::vec::Vec;

use super::*;

const VECTORS: &str = include_str!("../../tests/data/mlkem768_acvp.txt");

fn hex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("hex digit"))
        .collect()
}

struct Record {
    section: String,
    fields: Vec<(String, String)>,
}

impl Record {
    fn get(&self, name: &str) -> Vec<u8> {
        hex(self.text(name))
    }

    fn text(&self, name: &str) -> &str {
        self.fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
            .unwrap_or_else(|| panic!("{} has no {name}", self.section))
    }

    fn passed(&self) -> bool {
        self.text("passed") == "1"
    }
}

fn records() -> Vec<Record> {
    let mut out = Vec::new();
    let mut current: Option<Record> = None;
    for line in VECTORS.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(section) = line
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
        {
            if let Some(record) = current.take() {
                out.push(record);
            }
            current = Some(Record {
                section: section.into(),
                fields: Vec::new(),
            });
            continue;
        }
        let (key, value) = line.split_once(" = ").expect("key = value");
        current
            .as_mut()
            .expect("field before a section")
            .fields
            .push((key.into(), value.into()));
    }
    out.extend(current);
    out
}

#[test]
fn key_generation_matches_acvp() {
    let mut count = 0;
    for record in records().iter().filter(|record| record.section == "keyGen") {
        let mut seed = [0u8; KEY_SEED_LEN];
        seed[..32].copy_from_slice(&record.get("d"));
        seed[32..].copy_from_slice(&record.get("z"));
        let (dk, ek) = generate(&seed);
        assert_eq!(
            ek.as_bytes().to_vec(),
            record.get("ek"),
            "tcId {}",
            record.text("tcId")
        );
        assert_eq!(
            dk.as_bytes().to_vec(),
            record.get("dk"),
            "tcId {}",
            record.text("tcId")
        );
        count += 1;
    }
    assert_eq!(count, 25);
}

#[test]
fn encapsulation_matches_acvp() {
    let mut count = 0;
    for record in records()
        .iter()
        .filter(|record| record.section == "encapsulation")
    {
        let ek = EncapsulationKey::from_bytes(&record.get("ek")).expect("valid ek");
        let m: [u8; 32] = record.get("m").try_into().unwrap();
        let (ciphertext, key) = ek.encapsulate(&m);
        assert_eq!(
            ciphertext.to_vec(),
            record.get("c"),
            "tcId {}",
            record.text("tcId")
        );
        assert_eq!(
            key.as_bytes().to_vec(),
            record.get("k"),
            "tcId {}",
            record.text("tcId")
        );
        // The decapsulation key from the same group recovers it.
        let dk = DecapsulationKey::from_bytes(&record.get("dk")).expect("valid dk");
        let recovered = dk.decapsulate(&ciphertext).unwrap();
        assert_eq!(recovered.as_bytes(), key.as_bytes());
        count += 1;
    }
    assert_eq!(count, 25);
}

#[test]
fn decapsulation_matches_acvp_including_implicit_rejection() {
    let mut count = 0;
    for record in records()
        .iter()
        .filter(|record| record.section == "decapsulation")
    {
        let dk = DecapsulationKey::from_bytes(&record.get("dk")).expect("valid dk");
        let key = dk.decapsulate(&record.get("c")).unwrap();
        assert_eq!(
            key.as_bytes().to_vec(),
            record.get("k"),
            "tcId {}",
            record.text("tcId")
        );
        count += 1;
    }
    assert_eq!(count, 10);
}

#[test]
fn key_checks_match_acvp() {
    let mut count = 0;
    for record in records() {
        match record.section.as_str() {
            "encapsulationKeyCheck" => {
                let accepted = EncapsulationKey::from_bytes(&record.get("ek")).is_ok();
                assert_eq!(accepted, record.passed(), "tcId {}", record.text("tcId"));
                count += 1;
            }
            "decapsulationKeyCheck" => {
                let accepted = DecapsulationKey::from_bytes(&record.get("dk")).is_ok();
                assert_eq!(accepted, record.passed(), "tcId {}", record.text("tcId"));
                count += 1;
            }
            _ => {}
        }
    }
    assert_eq!(count, 20);
}

#[test]
fn round_trip_and_tamper() {
    let (dk, ek) = generate(&[0x42; KEY_SEED_LEN]);
    let (mut ciphertext, key) = ek.encapsulate(&[7; MESSAGE_LEN]);
    assert_eq!(
        dk.decapsulate(&ciphertext).unwrap().as_bytes(),
        key.as_bytes()
    );
    assert_eq!(dk.encapsulation_key().as_bytes(), ek.as_bytes());
    ciphertext[5] ^= 1;
    let rejected = dk.decapsulate(&ciphertext).unwrap();
    assert_ne!(rejected.as_bytes(), key.as_bytes());
    assert_eq!(
        dk.decapsulate(&ciphertext[..CIPHERTEXT_LEN - 1])
            .unwrap_err(),
        Error::InvalidCiphertext
    );
}

/// Compress/Decompress against the exact rational definitions for every coefficient.
#[test]
fn compress_matches_definition() {
    for d in [1usize, 4, 10, 11] {
        for x in 0..Q as u16 {
            // round(2^d x / q) mod 2^d with exact integer rounding (q odd: no ties).
            let exact =
                ((((u64::from(x) << d) * 2 + u64::from(Q)) / (2 * u64::from(Q))) % (1 << d)) as u16;
            assert_eq!(compress(x, d), exact, "compress d={d} x={x}");
        }
        for y in 0..(1u16 << d) {
            let exact = ((u64::from(y) * u64::from(Q) * 2 + (1 << d)) / (2 << d)) as u16;
            assert_eq!(decompress(y, d), exact, "decompress d={d} y={y}");
        }
    }
}

#[test]
fn ntt_round_trip() {
    let mut poly = Poly::ZERO;
    for (index, coefficient) in poly.0.iter_mut().enumerate() {
        *coefficient = ((index * 1009 + 17) % Q as usize) as u16;
    }
    let original = poly;
    ntt(&mut poly);
    ntt_inverse(&mut poly);
    assert_eq!(poly.0, original.0);
}

/// FIPS 203 Algorithm 9 written directly with `% q` arithmetic: the oracle for the
/// Montgomery-form [`ntt`].
fn reference_ntt(f: &mut [u16; N]) {
    let q = Q as u64;
    let mut k = 1;
    let mut len = 128;
    while len >= 2 {
        let mut start = 0;
        while start < N {
            let zeta = u64::from(ZETAS[k]);
            k += 1;
            for j in start..start + len {
                let t = zeta * u64::from(f[j + len]) % q;
                f[j + len] = ((u64::from(f[j]) + q - t) % q) as u16;
                f[j] = ((u64::from(f[j]) + t) % q) as u16;
            }
            start += 2 * len;
        }
        len /= 2;
    }
}

/// FIPS 203 Algorithm 10 with `% q` arithmetic.
fn reference_ntt_inverse(f: &mut [u16; N]) {
    let q = Q as u64;
    let mut k = 127;
    let mut len = 2;
    while len <= 128 {
        let mut start = 0;
        while start < N {
            let zeta = u64::from(ZETAS[k]);
            k -= 1;
            for j in start..start + len {
                let t = u64::from(f[j]);
                f[j] = ((t + u64::from(f[j + len])) % q) as u16;
                f[j + len] = (zeta * ((u64::from(f[j + len]) + q - t) % q) % q) as u16;
            }
            start += 2 * len;
        }
        len *= 2;
    }
    for coefficient in f.iter_mut() {
        *coefficient = (u64::from(*coefficient) * 3303 % q) as u16;
    }
}

/// The Montgomery NTT and its inverse match the textbook definitions on random inputs and
/// on the extremes (all zero, all `q - 1`, alternating), where lazy reduction is closest to
/// its `8q < 2^15` bound.
#[test]
fn ntt_matches_reference_definition() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut inputs: Vec<[u16; N]> = vec![
        [0; N],
        [(Q - 1) as u16; N],
        core::array::from_fn(|i| if i % 2 == 0 { (Q - 1) as u16 } else { 0 }),
    ];
    for _ in 0..200 {
        inputs.push(core::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % u64::from(Q)) as u16
        }));
    }
    for input in inputs {
        let mut fast = Poly(input);
        let mut expected = input;
        ntt(&mut fast);
        reference_ntt(&mut expected);
        assert_eq!(fast.0, expected);

        let mut fast = Poly(input);
        let mut expected = input;
        ntt_inverse(&mut fast);
        reference_ntt_inverse(&mut expected);
        assert_eq!(fast.0, expected);
    }
}

/// The scalar reductions over their whole domains. `barrett` never decreases its quotient
/// estimate, so the two ends of every interval `[k q, k q + q)` cover all 2^32 inputs, and
/// `montgomery_reduce` picks its multiple of `q` from the low 16 bits only.
#[test]
fn reductions_over_the_whole_domain() {
    let q = i64::from(Q);
    for k in 0..=u32::MAX / Q {
        let start = k * Q;
        assert_eq!(barrett(start), 0);
        let end = start.saturating_add(Q - 1);
        assert_eq!(u32::from(barrett(end)), end - start);
    }
    for r in 0..2 * Q {
        assert_eq!(csub(r), r % Q);
    }
    for a in 0..Q as u16 {
        for b in 0..Q as u16 {
            let (x, y) = (u32::from(a), u32::from(b));
            assert_eq!(u32::from(add(a, b)), (x + y) % Q);
            assert_eq!(u32::from(sub(a, b)), (x + Q - y) % Q);
        }
    }
    for a in i16::MIN..=i16::MAX {
        let r = i64::from(barrett_reduce(a));
        assert_eq!((r - i64::from(a)) % q, 0);
        assert!(r.abs() <= (q - 1) / 2);
        if i64::from(a).abs() < q {
            assert_eq!(i64::from(to_canonical(a)), i64::from(a).rem_euclid(q));
        }
    }
    let limit = (Q as i32) << 15;
    for low in 0..1i32 << 16 {
        for a in [
            low,
            low - (1 << 16),
            low + ((limit - 1) & !0xffff) - (1 << 16),
            low - ((limit - 1) & !0xffff),
        ] {
            let r = i64::from(montgomery_reduce(a));
            assert_eq!(((r << 16) - i64::from(a)) % q, 0);
            assert!(r.abs() < q);
        }
    }
}
