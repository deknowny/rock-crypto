//! ML-DSA-65 verification against Wycheproof, and the arithmetic against its definitions.

use std::{string::String, string::ToString, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data};

/// One Wycheproof verification case.
#[derive(Clone, Default)]
struct Case {
    id: String,
    public: Vec<u8>,
    message: Vec<u8>,
    context: Vec<u8>,
    signature: Vec<u8>,
    valid: bool,
}

impl Case {
    fn verify(&self) -> Result<(), Error> {
        PublicKey::from_bytes(&self.public)?.verify(&self.message, &self.context, &self.signature)
    }
}

/// Reads the pretty-printed JSON line by line: the key comes with the group, the context only
/// where there is one, and `result` ends a case.
fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut case = Case::default();
    for line in read_data("wycheproof_mldsa_65_verify_test.json").lines() {
        let line = line.trim().trim_end_matches(',');
        let Some((name, value)) = line.split_once("\": ") else {
            continue;
        };
        let value = value.trim_matches('"');
        match name.trim_start_matches('"') {
            "publicKey" => case.public = hex(value),
            "tcId" => {
                case.id = value.to_string();
                case.context.clear();
            }
            "msg" => case.message = hex(value),
            "ctx" => case.context = hex(value),
            "sig" => case.signature = hex(value),
            "result" => {
                case.valid = match value {
                    "valid" => true,
                    "invalid" => false,
                    other => panic!("tcId {}: result {other}", case.id),
                };
                cases.push(case.clone());
            }
            _ => {}
        }
    }
    cases
}

#[test]
fn wycheproof_vectors() {
    // Norms at their bound, hints out of order or with something after the last one, zero keys,
    // contexts of 255 and 256 bytes, wrong lengths, many rounds of rejection.
    let cases = cases();
    assert_eq!(cases.len(), 210);
    assert_eq!(cases.iter().filter(|case| case.valid).count(), 79);
    for case in &cases {
        assert_eq!(case.verify().is_ok(), case.valid, "tcId {}", case.id);
    }
}

#[test]
fn every_part_of_a_signature_counts() {
    // One bit anywhere in the signature, the key, the message or the context spoils it.
    let case = cases()
        .into_iter()
        .find(|case| case.valid && !case.context.is_empty() && !case.message.is_empty())
        .expect("a valid case with a message and a context");
    assert_eq!(case.verify(), Ok(()));
    let mut rng = TestRng::new(0x6d6c_6473);
    let mut spoil = |part: fn(&mut Case) -> &mut Vec<u8>, times: usize| {
        for _ in 0..times {
            let mut spoiled = case.clone();
            let bytes = part(&mut spoiled);
            let bit = rng.next_u64() as usize % (bytes.len() * 8);
            bytes[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(spoiled.verify(), Err(Error::InvalidSignature), "bit {bit}");
        }
    };
    spoil(|case| &mut case.signature, 200);
    spoil(|case| &mut case.public, 50);
    spoil(|case| &mut case.message, 20);
    spoil(|case| &mut case.context, 20);
}

#[test]
fn lengths_are_exact() {
    let case = cases().into_iter().find(|case| case.valid).unwrap();
    for length in [0, PUBLIC_KEY_LEN - 1, PUBLIC_KEY_LEN + 1] {
        let mut key = case.public.clone();
        key.resize(length, 0);
        assert_eq!(PublicKey::from_bytes(&key), Err(Error::InvalidPublicKey));
    }
    for length in [0, CHALLENGE_LEN, SIGNATURE_LEN - 1, SIGNATURE_LEN + 1] {
        let mut case = case.clone();
        case.signature.resize(length, 0);
        assert_eq!(case.verify(), Err(Error::InvalidSignature));
    }
    let mut case = case;
    case.context = [0; MAX_CONTEXT_LEN + 1].to_vec();
    assert_eq!(case.verify(), Err(Error::InvalidContext));
}

fn random_poly(rng: &mut TestRng) -> Poly {
    Poly(core::array::from_fn(|_| {
        (rng.next_u64() % u64::from(Q)) as u32
    }))
}

#[test]
fn the_transform_multiplies_polynomials() {
    // The definition: multiply term by term, with X^256 = -1.
    let mut rng = TestRng::new(0x4e54_5421);
    for _ in 0..4 {
        let (a, b) = (random_poly(&mut rng), random_poly(&mut rng));
        let mut slow = Poly::ZERO;
        for (i, &a) in a.0.iter().enumerate() {
            for (j, &b) in b.0.iter().enumerate() {
                let place = &mut slow.0[(i + j) % N];
                let product = multiply(a, b);
                *place = if i + j < N {
                    add(*place, product)
                } else {
                    subtract(*place, product)
                };
            }
        }
        assert_eq!(a.transform().restore().0, a.0);
        let mut fast = Poly::ZERO;
        fast.add_product(&a.transform(), &b.transform());
        assert_eq!(fast.restore().0, slow.0);
        fast.subtract_product(&a.transform(), &b.transform());
        assert_eq!(fast.0, Poly::ZERO.0);
    }
}

#[test]
fn high_bits_follow_the_definition() {
    // Decompose and UseHint as FIPS 204 writes them, with a centred remainder. Every value near
    // a border of a step, and a stride through the rest.
    let step = i64::from(2 * GAMMA2);
    let defined = |value: u32, hinted: bool| {
        let value = i64::from(value);
        let mut low = value.rem_euclid(step);
        if low > step / 2 {
            low -= step;
        }
        let high = if value - low == i64::from(Q) - 1 {
            low -= 1;
            0
        } else {
            (value - low) / step
        };
        let moved = match (hinted, low > 0) {
            (false, _) => high,
            (true, true) => high + 1,
            (true, false) => high - 1,
        };
        moved.rem_euclid(16) as u32
    };
    let near = (0..=32_u32).flat_map(|half| {
        let border = half * GAMMA2;
        border.saturating_sub(3)..(border + 4).min(Q)
    });
    for value in near.chain((0..Q).step_by(997)) {
        for hinted in [false, true] {
            assert_eq!(high_bits(value, hinted), defined(value, hinted), "{value}");
        }
    }
}
