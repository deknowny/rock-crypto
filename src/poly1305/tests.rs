use std::vec::Vec;

use num_bigint::BigUint;

use super::*;
use crate::test_util::{TestRng, read_data, records};

/// Section 2.5.1 of RFC 8439 word for word, with big integers instead of limbs.
fn reference(key: &[u8; 32], message: &[u8]) -> [u8; 16] {
    let p = (BigUint::from(1u8) << 130) - 5u8;
    let clamp = 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffffu128;
    let r = BigUint::from_bytes_le(&key[..16]) & BigUint::from(clamp);
    let mut sum = BigUint::ZERO;
    for block in message.chunks(16) {
        let mut block = block.to_vec();
        block.push(1);
        sum = (sum + BigUint::from_bytes_le(&block)) * &r % &p;
    }
    low_bytes(sum + BigUint::from_bytes_le(&key[16..]))
}

fn low_bytes(value: BigUint) -> [u8; 16] {
    let mut bytes = value.to_bytes_le();
    bytes.resize(17.max(bytes.len()), 0);
    bytes[..16].try_into().unwrap()
}

#[test]
fn rfc8439_vectors() {
    let text = read_data("rfc8439_tests.txt");
    let cases: Vec<_> = records(&text)
        .into_iter()
        .filter(|case| case.get("KIND") == Some("mac"))
        .collect();
    assert_eq!(cases.len(), 12);
    for case in cases {
        let key: [u8; 32] = case.bytes("KEY").try_into().unwrap();
        let message = case.bytes("IN");
        assert_eq!(
            sign(key, &message).as_bytes().to_vec(),
            case.bytes("TAG"),
            "{message:02x?}"
        );
        assert_eq!(reference(&key, &message).to_vec(), case.bytes("TAG"));
    }
}

/// A message of whole blocks and one of two bytes.
#[test]
fn regression_vectors_of_boringssl_and_openssl() {
    let text = read_data("poly1305_regression_tests.txt");
    let cases = records(&text);
    assert_eq!(cases.len(), 2);
    for case in cases {
        let key: [u8; 32] = case.bytes("KEY").try_into().unwrap();
        let (message, tag) = (case.bytes("IN"), case.bytes("TAG"));
        assert_eq!(sign(key, &message).as_bytes()[..], tag, "{message:02x?}");
        let mut context = Context::new(key);
        for byte in &message {
            context.update(core::slice::from_ref(byte));
        }
        assert_eq!(context.finish().as_bytes()[..], tag, "{message:02x?}");
        let tag = Tag(tag.try_into().unwrap());
        assert_eq!(verify(key, &message, &tag), Ok(()));
    }
}

/// Bytes that are often 0x00 or 0xff, which gives long carries.
fn edgy(rng: &mut TestRng, out: &mut [u8]) {
    for chunk in out.chunks_mut(4) {
        match rng.below(4) {
            0 => chunk.fill(0),
            1 | 2 => chunk.fill(0xff),
            _ => rng.fill(chunk),
        }
    }
}

#[test]
fn every_length_matches_the_reference() {
    let mut rng = TestRng::new(11);
    for len in (0..=300).chain([1023, 1024, 1025, 2200]) {
        let (mut key, mut message) = ([0; 32], std::vec![0; len]);
        rng.fill(&mut key);
        rng.fill(&mut message);
        assert_eq!(sign(key, &message).0, reference(&key, &message), "{len}");
        edgy(&mut rng, &mut key);
        edgy(&mut rng, &mut message);
        assert_eq!(sign(key, &message).0, reference(&key, &message), "{len}");
    }
    // Everything at its largest value.
    assert_eq!(
        sign([0xff; 32], &[0xff; 1600]).0,
        reference(&[0xff; 32], &[0xff; 1600])
    );
}

/// Every pair of cuts of short messages and random cuts of longer ones.
#[test]
fn any_split_gives_the_same_tag() {
    let mut rng = TestRng::new(12);
    let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
    let message = rng.bytes(2200);
    for len in [0, 1, 15, 16, 17, 31, 32, 33, 50, 67] {
        let expected = sign(key, &message[..len]).0;
        for first in 0..=len {
            for second in first..=len {
                let mut context = Context::new(key);
                context.update(&message[..first]);
                context.update(&message[first..second]);
                context.update(&message[second..len]);
                assert_eq!(context.finish().0, expected, "{len}: {first}, {second}");
            }
        }
    }
    let expected = sign(key, &message).0;
    for max_chunk in [1, 5, 16, 33, 100, 1000] {
        let mut context = Context::new(key);
        let mut at = 0;
        for take in rng.partition(message.len(), max_chunk) {
            context.update(&message[at..at + take]);
            at += take;
        }
        assert_eq!(context.finish().0, expected, "{max_chunk}");
    }
}

/// Runs the same check on both representations, whatever the width of the target.
macro_rules! arithmetic_tests {
    ($module:ident, $word:ty, $words:literal) => {
        mod $module {
            use super::super::$module::{FULL_BLOCK, Multiplier, Sum, tag};
            use super::*;

            fn value(sum: Sum) -> BigUint {
                sum.iter().rev().fold(BigUint::ZERO, |value, &word| {
                    (value << <$word>::BITS) + word
                })
            }

            fn sum_of(value: &BigUint) -> Sum {
                let mask = BigUint::from(<$word>::MAX);
                core::array::from_fn(|i| {
                    let word = (value >> (i * <$word>::BITS as usize)) & &mask;
                    word.try_into().unwrap()
                })
            }

            /// The accumulator at every bound that the comments in the module name.
            #[test]
            fn one_block_is_right_from_any_accumulator() {
                let p = (BigUint::from(1u8) << 130) - 5u8;
                let mut rng = TestRng::new(13);
                for round in 0..20_000 {
                    let (mut r, mut block, mut low) = ([0xff; 16], [0xff; 16], [0xff; 16]);
                    let mut high = 4;
                    let mut top = FULL_BLOCK;
                    if round > 0 {
                        edgy(&mut rng, &mut r);
                        edgy(&mut rng, &mut block);
                        edgy(&mut rng, &mut low);
                        high = rng.below(5) as u8;
                        top = rng.below(2) as $word;
                    }
                    let start = BigUint::from_bytes_le(&low) + (BigUint::from(high) << 128);
                    let end = Multiplier::new(&r).absorb(sum_of(&start), &block, top);
                    assert!(end[$words] <= 4);

                    let clamp = 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffffu128;
                    let r = u128::from_le_bytes(r) & clamp;
                    let block = BigUint::from_bytes_le(&block) + (BigUint::from(top) << 128);
                    assert_eq!(value(end) % &p, (start + block) * r % &p);
                }
            }

            /// The accumulator around 0, p, 2^130 and the largest value it can have.
            #[test]
            fn the_last_reduction_is_complete() {
                let p = (BigUint::from(1u8) << 130) - 5u8;
                let largest = (BigUint::from(5u8) << 128) - 1u8;
                let mut values = std::vec![];
                for offset in 0..20u8 {
                    values.push(BigUint::from(offset));
                    values.push(&p - offset);
                    values.push(&p + offset);
                    values.push((BigUint::from(1u8) << 128) - 10u8 + offset);
                    values.push(&largest - offset);
                }
                for start in values {
                    for pad in [0, 1, 5, u128::MAX, 1 << 127] {
                        assert_eq!(
                            tag(sum_of(&start), &pad.to_le_bytes()),
                            low_bytes(&start % &p + pad),
                            "{start}"
                        );
                    }
                }
            }
        }
    };
}
arithmetic_tests!(wide, u64, 2);
arithmetic_tests!(narrow, u32, 4);

#[test]
fn verify_refuses_every_changed_bit() {
    let (key, message) = ([0x42; 32], [7; 50]);
    let tag = sign(key, &message);
    assert_eq!(verify(key, &message, &tag), Ok(()));
    for bit in 0..128 {
        let mut wrong = tag;
        wrong.0[bit / 8] ^= 1 << (bit % 8);
        assert_eq!(verify(key, &message, &wrong), Err(VerifyError));
    }
    assert_eq!(verify(key, &message[1..], &tag), Err(VerifyError));
    assert_eq!(verify([0x43; 32], &message, &tag), Err(VerifyError));
}

#[test]
fn keys_have_one_length() {
    assert!(Key::copy_from_slice(&[0; 31]).is_err());
    assert!(Key::try_from(&[0; 33][..]).is_err());
    let key = Key::copy_from_slice(&[5; 32]).unwrap();
    assert_eq!(key.expose_bytes_for_tests(), &[5; 32]);
}

/// Without a block the sum is zero, and the tag is the second half of the key.
#[test]
fn an_empty_message_has_the_tag_s() {
    let mut rng = TestRng::new(14);
    for _ in 0..100 {
        let key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
        assert_eq!(sign(key, &[]).0, key[16..]);
        assert_eq!(Context::new(key).finish().0, key[16..]);
    }
}

#[test]
fn long_messages_match_the_reference_whole_and_in_pieces() {
    let mut rng = TestRng::new(15);
    for round in 0..12 {
        let mut key: [u8; 32] = core::array::from_fn(|_| rng.next_u64() as u8);
        let len = 4096 + rng.below(30_000);
        let mut message = rng.bytes(len);
        match round % 4 {
            0 => {}
            1 => edgy(&mut rng, &mut message),
            2 => {
                edgy(&mut rng, &mut key);
                edgy(&mut rng, &mut message);
            }
            _ => {
                key.fill(0xff);
                message.fill(0xff);
            }
        }
        let expected = reference(&key, &message);
        assert_eq!(sign(key, &message).0, expected, "{round}");
        for max_chunk in [3, 40, 700, 20_000] {
            let mut context = Context::new(key);
            let mut rest = &message[..];
            for take in rng.partition(message.len(), max_chunk) {
                let (piece, later) = rest.split_at(take);
                context.update(piece);
                context.update(&[]);
                rest = later;
            }
            assert!(rest.is_empty());
            assert_eq!(context.finish().0, expected, "{round}, {max_chunk}");
        }
    }
}
