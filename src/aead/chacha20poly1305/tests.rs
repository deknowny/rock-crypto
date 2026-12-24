use std::{string::String, string::ToString, vec::Vec};

use super::*;
use crate::test_util::{TestRng, hex, read_data, records};

fn seal(key: &[u8], nonce: &[u8], aad: &[u8], plaintext: &[u8]) -> (Vec<u8>, [u8; TAG_LEN]) {
    let key = Key::copy_from_slice(key).unwrap();
    let nonce = Nonce::new(nonce.try_into().unwrap());
    let mut buffer = plaintext.to_vec();
    let tag = key.seal_in_place_detached(nonce, aad, &mut buffer).unwrap();
    (buffer, tag.into())
}

fn open(
    key: &[u8],
    nonce: &[u8],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8],
) -> (Result<(), Error>, Vec<u8>) {
    let key = Key::copy_from_slice(key).unwrap();
    let nonce = Nonce::new(nonce.try_into().unwrap());
    let tag = Tag::new(tag.try_into().unwrap());
    let mut buffer = ciphertext.to_vec();
    let result = key.open_in_place_detached(nonce, aad, &mut buffer, &tag);
    (result, buffer)
}

/// Asserts that opening fails and that the caller's buffer was zeroed, i.e.
/// neither plaintext nor unauthenticated ciphertext is released.
fn assert_rejected(key: &[u8], nonce: &[u8], aad: &[u8], ciphertext: &[u8], tag: &[u8]) {
    let (result, buffer) = open(key, nonce, aad, ciphertext, tag);
    assert_eq!(result, Err(Error::AuthenticationFailed));
    assert!(buffer.iter().all(|&byte| byte == 0), "buffer not zeroed");
}

#[test]
fn rfc_8439_section_2_8_2_vector() {
    // The AEAD example from RFC 8439 §2.8.2: checks key derivation from
    // block 0, encryption from counter 1, and the padded MAC layout.
    let key = hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
    let nonce = hex("070000004041424344454647");
    let aad = hex("50515253c0c1c2c3c4c5c6c7");
    let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    let ciphertext = hex(concat!(
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6",
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36",
        "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc",
        "3ff4def08e4b7a9de576d26586cec64b6116"
    ));
    let tag = hex("1ae10b594f09e26a7e902ecbd0600691");

    let (sealed, sealed_tag) = seal(&key, &nonce, &aad, plaintext);
    assert_eq!(sealed, ciphertext);
    assert_eq!(sealed_tag.to_vec(), tag);

    let (result, opened) = open(&key, &nonce, &aad, &ciphertext, &tag);
    assert_eq!(result, Ok(()));
    assert_eq!(opened, plaintext);
}

#[test]
fn ring_aead_test_file() {
    // ring's aead_chacha20_poly1305_tests.txt: RFC vectors, AD/IN padding
    // edge cases, maximal nonce, and BoringSSL regressions. Records with a
    // non-96-bit nonce are expected failures that this API rules out by type.
    let mut count = 0;
    for record in records(&read_data("aead_chacha20_poly1305_tests.txt")) {
        let nonce = record.bytes("NONCE");
        if nonce.len() != NONCE_LEN {
            assert_eq!(record.get("FAILS"), Some("WRONG_NONCE_LENGTH"));
            continue;
        }
        assert_eq!(record.get("FAILS"), None);
        let key = record.bytes("KEY");
        let plaintext = record.bytes("IN");
        let aad = record.bytes("AD");
        let ciphertext = record.bytes("CT");
        let tag = record.bytes("TAG");

        let (sealed, sealed_tag) = seal(&key, &nonce, &aad, &plaintext);
        assert_eq!(sealed, ciphertext);
        assert_eq!(sealed_tag.to_vec(), tag);
        let (result, opened) = open(&key, &nonce, &aad, &ciphertext, &tag);
        assert_eq!(result, Ok(()));
        assert_eq!(opened, plaintext);
        count += 1;
    }
    assert!(count >= 60, "parsed {count}");
}

/// One Wycheproof AEAD test case.
#[derive(Default)]
struct WycheproofCase {
    id: String,
    iv_bits: usize,
    fields: Vec<(String, String)>,
}

impl WycheproofCase {
    fn get(&self, name: &str) -> &str {
        self.fields
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
            .unwrap_or_else(|| panic!("tcId {} missing {name}", self.id))
    }
}

/// Minimal line-oriented reader for the pretty-printed Wycheproof JSON: every
/// scalar field sits on its own `"name": value` line and `result` is the last
/// field of each test object.
fn wycheproof_cases(text: &str) -> Vec<WycheproofCase> {
    let mut cases = Vec::new();
    let mut iv_bits = 0;
    let mut current: Option<WycheproofCase> = None;
    for line in text.lines() {
        let line = line.trim().trim_end_matches(',');
        let Some((name, value)) = line.split_once("\": ") else {
            continue;
        };
        let name = name.trim_start_matches('"');
        let value = value.trim_matches('"');
        match name {
            "ivSize" => iv_bits = value.parse().unwrap(),
            "tcId" => {
                current = Some(WycheproofCase {
                    id: value.to_string(),
                    iv_bits,
                    fields: Vec::new(),
                });
            }
            "key" | "iv" | "aad" | "msg" | "ct" | "tag" | "result" => {
                if let Some(case) = current.as_mut() {
                    case.fields.push((name.to_string(), value.to_string()));
                    if name == "result" {
                        cases.push(current.take().unwrap());
                    }
                }
            }
            _ => {}
        }
    }
    cases
}

#[test]
fn wycheproof_vectors() {
    // Wycheproof chacha20_poly1305_test.json (C2SP/wycheproof testvectors_v1,
    // Apache-2.0): Poly1305 edge cases, special ciphertexts, and modified
    // tags. Valid cases must seal and open exactly; invalid cases must be
    // rejected with a zeroed buffer. Non-96-bit nonces are unrepresentable
    // in this API and are counted as rejected by construction.
    let cases = wycheproof_cases(&read_data("wycheproof_chacha20_poly1305_test.json"));
    assert_eq!(cases.len(), 325);
    let (mut valid, mut invalid, mut wrong_nonce) = (0, 0, 0);
    for case in &cases {
        if case.iv_bits != 96 {
            assert_eq!(case.get("result"), "invalid");
            wrong_nonce += 1;
            continue;
        }
        let key = hex(case.get("key"));
        let nonce = hex(case.get("iv"));
        let aad = hex(case.get("aad"));
        let msg = hex(case.get("msg"));
        let ct = hex(case.get("ct"));
        let tag = hex(case.get("tag"));
        match case.get("result") {
            "valid" => {
                let (sealed, sealed_tag) = seal(&key, &nonce, &aad, &msg);
                assert_eq!(sealed, ct, "tcId {}", case.id);
                assert_eq!(sealed_tag.to_vec(), tag, "tcId {}", case.id);
                let (result, opened) = open(&key, &nonce, &aad, &ct, &tag);
                assert_eq!(result, Ok(()), "tcId {}", case.id);
                assert_eq!(opened, msg);
                valid += 1;
            }
            "invalid" => {
                assert_rejected(&key, &nonce, &aad, &ct, &tag);
                invalid += 1;
            }
            other => panic!("tcId {}: unexpected result {other}", case.id),
        }
    }
    assert_eq!(valid, 256);
    assert!(invalid > 0 && wrong_nonce > 0);
    assert_eq!(valid + invalid + wrong_nonce, 325);
}

#[test]
fn ring_oracle_round_trips_both_directions() {
    // rock seal -> ring open and ring seal -> rock open on random keys,
    // nonces, AAD and payload lengths (including empty and non-block-aligned
    // lengths that hit the 16-byte padding cases).
    use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce as RingNonce, UnboundKey};
    let mut rng = TestRng::new(0x6165_6164_6f72_6163);
    for _ in 0..300 {
        let mut key = [0u8; KEY_LEN];
        rng.fill(&mut key);
        let mut nonce = [0u8; NONCE_LEN];
        rng.fill(&mut nonce);
        let aad = rng.bytes_below(80);
        let plaintext = rng.bytes_below(1200);
        let ring_key = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, &key).unwrap());

        let (ciphertext, tag) = seal(&key, &nonce, &aad, &plaintext);
        let mut ring_buffer = ciphertext.clone();
        ring_buffer.extend_from_slice(&tag);
        let opened = ring_key
            .open_in_place(
                RingNonce::assume_unique_for_key(nonce),
                Aad::from(&aad),
                &mut ring_buffer,
            )
            .expect("ring opens rock ciphertext");
        assert_eq!(opened, &plaintext[..]);

        let mut ring_sealed = plaintext.clone();
        let ring_tag = ring_key
            .seal_in_place_separate_tag(
                RingNonce::assume_unique_for_key(nonce),
                Aad::from(&aad),
                &mut ring_sealed,
            )
            .unwrap();
        assert_eq!(ring_sealed, ciphertext);
        assert_eq!(ring_tag.as_ref(), &tag[..]);
        let (result, opened) = open(&key, &nonce, &aad, &ring_sealed, ring_tag.as_ref());
        assert_eq!(result, Ok(()));
        assert_eq!(opened, plaintext);
    }
}

#[test]
fn tampering_is_rejected_and_buffer_zeroed() {
    // Flip single bits in the ciphertext, the tag, the AAD and the nonce;
    // also truncate and extend the AAD and ciphertext. Every variant must
    // fail authentication and zero the buffer.
    let mut rng = TestRng::new(0x7461_6d70_6572_2121);
    let mut key = [0u8; KEY_LEN];
    rng.fill(&mut key);
    let nonce = rng.bytes(NONCE_LEN);
    let aad = rng.bytes(21);
    let plaintext = rng.bytes(77);
    let (ct, tag) = seal(&key, &nonce, &aad, &plaintext);

    for bit in 0..ct.len() * 8 {
        let mut bad = ct.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_rejected(&key, &nonce, &aad, &bad, &tag);
    }
    for bit in 0..TAG_LEN * 8 {
        let mut bad = tag;
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_rejected(&key, &nonce, &aad, &ct, &bad);
    }
    for bit in 0..aad.len() * 8 {
        let mut bad = aad.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_rejected(&key, &nonce, &bad, &ct, &tag);
    }
    for bit in 0..NONCE_LEN * 8 {
        let mut bad = nonce.clone();
        bad[bit / 8] ^= 1 << (bit % 8);
        assert_rejected(&key, &bad, &aad, &ct, &tag);
    }
    let mut wrong_key = key;
    wrong_key[31] ^= 0x80;
    assert_rejected(&wrong_key, &nonce, &aad, &ct, &tag);
    assert_rejected(&key, &nonce, &aad[..20], &ct, &tag);
    assert_rejected(&key, &nonce, &[aad.as_slice(), &[0]].concat(), &ct, &tag);
    assert_rejected(&key, &nonce, &aad, &ct[..76], &tag);
    assert_rejected(&key, &nonce, &aad, &[ct.as_slice(), &[0]].concat(), &tag);
    // Moving bytes between AAD and ciphertext changes the MAC layout.
    assert_rejected(&key, &nonce, &[], &[aad.as_slice(), &ct].concat(), &tag);
    assert_rejected(&key, &nonce, &aad, &ct, &[0u8; TAG_LEN]);
}

#[test]
fn empty_payload_and_empty_aad() {
    // Zero-length payloads still produce a tag binding the AAD; an all-empty
    // message is authenticated too.
    let key = [0x11u8; KEY_LEN];
    let nonce = [0x22u8; NONCE_LEN];
    let (ct, tag) = seal(&key, &nonce, b"header", b"");
    assert!(ct.is_empty());
    assert_eq!(open(&key, &nonce, b"header", &ct, &tag).0, Ok(()));
    assert_rejected(&key, &nonce, b"headex", &ct, &tag);
    let (_, empty_tag) = seal(&key, &nonce, b"", b"");
    assert_eq!(open(&key, &nonce, b"", b"", &empty_tag).0, Ok(()));
    assert_rejected(&key, &nonce, b"", b"", &tag);
}

#[test]
fn length_limit() {
    // 2^32 - 1 blocks of 64 bytes is the most counter 1.. can cover. The
    // check is exercised through the length rule directly, since a real
    // buffer of that size cannot be allocated in tests.
    assert_eq!(MAX_IN_OUT_LEN, 274_877_906_880);
    assert_eq!(check_len_value(0), Ok(()));
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(check_len_value(MAX_IN_OUT_LEN as usize), Ok(()));
        assert_eq!(
            check_len_value(MAX_IN_OUT_LEN as usize + 1),
            Err(Error::TooLong)
        );
    }
}

#[test]
fn key_slice_constructor_rejects_wrong_lengths() {
    assert!(Key::copy_from_slice(&[0u8; 31]).is_err());
    assert!(Key::copy_from_slice(&[0u8; 33]).is_err());
    assert!(Key::copy_from_slice(&[0u8; 32]).is_ok());
}

/// Every kernel of this CPU, the portable one among them, at every length up to several groups and
/// around the borders of the longest groups.
#[test]
fn every_kernel_matches_ring_at_every_length() {
    use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce as RingNonce, UnboundKey};

    let mut rng = crate::test_util::TestRng::new(0x6669_7273_7434_626c);
    let borders = (2048..=8192)
        .step_by(256)
        .flat_map(|border| [border - 1, border, border + 1, border + 64, border + 65]);
    for len in (0..=2200).chain(borders).chain([16384, 16385, 65553]) {
        let key: [u8; 32] = rng.bytes(32).try_into().unwrap();
        let nonce: [u8; 12] = rng.bytes(12).try_into().unwrap();
        let aad = rng.bytes(len % 41);
        let plain = match len % 3 {
            0 => std::vec![0xff; len],
            _ => rng.bytes(len),
        };
        let oracle = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, &key).unwrap());
        let mut expected = plain.clone();
        let expected_tag = oracle
            .seal_in_place_separate_tag(
                RingNonce::assume_unique_for_key(nonce),
                Aad::from(&aad),
                &mut expected,
            )
            .unwrap();
        let nonce = Nonce::new(nonce);
        for kernel in Kernel::available() {
            let mut data = plain.clone();
            let tag = super::crypt(kernel, &key, &nonce, &aad, &mut data, None).unwrap();
            assert_eq!(data, expected, "{kernel:?} len={len}");
            assert_eq!(
                tag.as_bytes(),
                expected_tag.as_ref(),
                "{kernel:?} len={len}"
            );
            super::crypt(kernel, &key, &nonce, &aad, &mut data, Some(&tag)).unwrap();
            assert_eq!(data, plain, "{kernel:?} len={len}");
        }
    }
}

/// A changed bit in any block of the ciphertext, in the additional data or in the tag is refused
/// by every kernel and leaves zeros.
#[test]
fn every_kernel_refuses_a_change_in_any_block() {
    let mut rng = crate::test_util::TestRng::new(0x7461_6d70_6572_3634);
    for len in [1, 64, 191, 256, 257, 320, 1000, 1024, 1350, 2112, 3001] {
        let key: [u8; 32] = rng.bytes(32).try_into().unwrap();
        let nonce = Nonce::new(rng.bytes(12).try_into().unwrap());
        let mut aad = rng.bytes(23);
        for kernel in Kernel::available() {
            let mut sealed = rng.bytes(len);
            let tag = super::crypt(kernel, &key, &nonce, &aad, &mut sealed, None).unwrap();
            let refused = |aad: &[u8], mut data: Vec<u8>, tag: &Tag| {
                let result = super::crypt(kernel, &key, &nonce, aad, &mut data, Some(tag));
                assert_eq!(result.unwrap_err(), Error::AuthenticationFailed);
                assert!(data.iter().all(|&byte| byte == 0), "{kernel:?} len={len}");
            };
            for block in 0..len.div_ceil(16) {
                let mut forged = sealed.clone();
                let at = (16 * block + rng.next_u64() as usize % 16).min(len - 1);
                forged[at] ^= 1 << (rng.next_u64() % 8);
                refused(&aad, forged, &tag);
            }
            for at in 0..aad.len() {
                aad[at] ^= 0x80;
                refused(&aad, sealed.clone(), &tag);
                aad[at] ^= 0x80;
            }
            for bit in 0..128 {
                let mut forged = *tag.as_bytes();
                forged[bit / 8] ^= 1 << (bit % 8);
                refused(&aad, sealed.clone(), &Tag::new(forged));
            }
        }
    }
}
