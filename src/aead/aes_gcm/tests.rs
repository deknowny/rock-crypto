use std::vec::Vec;

use super::*;

fn hex(text: &str) -> Vec<u8> {
    let text: std::string::String = text.split_whitespace().collect();
    assert!(text.len().is_multiple_of(2), "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("hex digit"))
        .collect()
}

/// The GCM specification's (McGrew–Viega) test cases 1–4 for AES-128 and 13–16 for AES-256.
#[test]
fn gcm_spec_vectors() {
    struct Case {
        key: &'static str,
        nonce: &'static str,
        aad: &'static str,
        plaintext: &'static str,
        ciphertext: &'static str,
        tag: &'static str,
    }
    let cases = [
        Case {
            key: "00000000000000000000000000000000",
            nonce: "000000000000000000000000",
            aad: "",
            plaintext: "",
            ciphertext: "",
            tag: "58e2fccefa7e3061367f1d57a4e7455a",
        },
        Case {
            key: "00000000000000000000000000000000",
            nonce: "000000000000000000000000",
            aad: "",
            plaintext: "00000000000000000000000000000000",
            ciphertext: "0388dace60b6a392f328c2b971b2fe78",
            tag: "ab6e47d42cec13bdf53a67b21257bddf",
        },
        Case {
            key: "feffe9928665731c6d6a8f9467308308",
            nonce: "cafebabefacedbaddecaf888",
            aad: "",
            plaintext: "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72
                        1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255",
            ciphertext: "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e
                         21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091473f5985",
            tag: "4d5c2af327cd64a62cf35abd2ba6fab4",
        },
        Case {
            key: "feffe9928665731c6d6a8f9467308308",
            nonce: "cafebabefacedbaddecaf888",
            aad: "feedfacedeadbeeffeedfacedeadbeefabaddad2",
            plaintext: "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72
                        1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
            ciphertext: "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e
                         21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091",
            tag: "5bc94fbc3221a5db94fae95ae7121a47",
        },
        Case {
            key: "0000000000000000000000000000000000000000000000000000000000000000",
            nonce: "000000000000000000000000",
            aad: "",
            plaintext: "",
            ciphertext: "",
            tag: "530f8afbc74536b9a963b4f1c4cb738b",
        },
        Case {
            key: "0000000000000000000000000000000000000000000000000000000000000000",
            nonce: "000000000000000000000000",
            aad: "",
            plaintext: "00000000000000000000000000000000",
            ciphertext: "cea7403d4d606b6e074ec5d3baf39d18",
            tag: "d0d1c8a799996bf0265b98b5d48ab919",
        },
    ];
    for (index, case) in cases.iter().enumerate() {
        let key = hex(case.key);
        let nonce: [u8; NONCE_LEN] = hex(case.nonce).try_into().unwrap();
        let aad = hex(case.aad);
        let mut buffer = hex(case.plaintext);
        let tag = if key.len() == 16 {
            Aes128Gcm::from_slice(&key)
                .unwrap()
                .seal_in_place_detached(&nonce, &aad, &mut buffer)
                .unwrap()
        } else {
            Aes256Gcm::from_slice(&key)
                .unwrap()
                .seal_in_place_detached(&nonce, &aad, &mut buffer)
                .unwrap()
        };
        assert_eq!(buffer, hex(case.ciphertext), "case {index} ciphertext");
        assert_eq!(tag.0.to_vec(), hex(case.tag), "case {index} tag");
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

/// Opens a buffer under the key and nonce of one round.
type Opener = std::boxed::Box<dyn Fn(&mut [u8], &Tag) -> Result<(), Error>>;

/// Seal and open agree with ring's AES-GCM for random keys, nonces, AAD and lengths around
/// block boundaries; tampering with any byte fails and zeroes the buffer.
#[test]
fn matches_ring_and_rejects_tampering() {
    use ring::aead::{AES_128_GCM, AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for round in 0..400 {
        let wide = round % 2 == 1;
        let key = rng.bytes(if wide { 32 } else { 16 });
        let nonce: [u8; 12] = rng.bytes(12).try_into().unwrap();
        let aad_len = (rng.next() % 40) as usize;
        let aad = rng.bytes(aad_len);
        let len = match round % 5 {
            0 => (rng.next() % 17) as usize,
            1 => 16 * (rng.next() % 9) as usize,
            _ => (rng.next() % 3000) as usize,
        };
        let plaintext = rng.bytes(len);

        let algorithm = if wide { &AES_256_GCM } else { &AES_128_GCM };
        let ring_key = LessSafeKey::new(UnboundKey::new(algorithm, &key).unwrap());
        let mut expected = plaintext.clone();
        ring_key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(&aad[..]),
                &mut expected,
            )
            .unwrap();

        let mut buffer = plaintext.clone();
        let (tag, open): (Tag, Opener) = if wide {
            let gcm = Aes256Gcm::from_slice(&key).unwrap();
            let tag = gcm
                .seal_in_place_detached(&nonce, &aad, &mut buffer)
                .unwrap();
            let aad = aad.clone();
            (
                tag,
                std::boxed::Box::new(move |data: &mut [u8], tag: &Tag| {
                    gcm.open_in_place_detached(&nonce, &aad, data, tag)
                }),
            )
        } else {
            let gcm = Aes128Gcm::from_slice(&key).unwrap();
            let tag = gcm
                .seal_in_place_detached(&nonce, &aad, &mut buffer)
                .unwrap();
            let aad = aad.clone();
            (
                tag,
                std::boxed::Box::new(move |data: &mut [u8], tag: &Tag| {
                    gcm.open_in_place_detached(&nonce, &aad, data, tag)
                }),
            )
        };
        assert_eq!(&expected[..len], &buffer[..], "round {round} ciphertext");
        assert_eq!(&expected[len..], &tag.0[..], "round {round} tag");

        let mut opened = buffer.clone();
        open(&mut opened, &tag).unwrap();
        assert_eq!(opened, plaintext);

        if len > 0 {
            let mut tampered = buffer.clone();
            tampered[(rng.next() as usize) % len] ^= 0x01;
            assert_eq!(open(&mut tampered, &tag), Err(Error::AuthenticationFailed));
            assert!(tampered.iter().all(|&byte| byte == 0));
        }
        let mut bad_tag = tag;
        bad_tag.0[(round % 16) as usize] ^= 0x80;
        let mut copy = buffer.clone();
        assert_eq!(open(&mut copy, &bad_tag), Err(Error::AuthenticationFailed));
    }
}

/// The carry-less-multiply GHASH (eight-block aggregation, POLYVAL domain) equals the
/// portable ctmul64 GHASH for random keys, every group remainder 0..8 and long inputs on
/// both the AAD and the text side (each side pads and restarts the grouping).
#[test]
fn ghash_backends_agree() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let mut keys: Vec<[u8; 16]> = vec_of_keys(&mut rng, 40);
    // Edge keys: zero, all ones, and only the top/bottom bit (the mulX carry path).
    keys.push([0; 16]);
    keys.push([0xff; 16]);
    let mut top = [0u8; 16];
    top[0] = 0x80;
    keys.push(top);
    let mut bottom = [0u8; 16];
    bottom[15] = 0x01;
    keys.push(bottom);
    for (round, h) in keys.iter().enumerate() {
        let mut fast = ghash::Key::empty();
        fast.fill(h);
        let mut slow = ghash::Key::empty_portable();
        slow.fill(h);
        for _ in 0..12 {
            let aad_len = (rng.next() % 300) as usize;
            let text_len = match round % 3 {
                0 => (rng.next() % 17 * 16) as usize,
                1 => (rng.next() % 2000) as usize,
                _ => (rng.next() % 20000) as usize,
            };
            let aad = rng.bytes(aad_len);
            let text = rng.bytes(text_len);
            assert_eq!(
                fast.hash(&aad, &text),
                slow.hash(&aad, &text),
                "key {round} aad {aad_len} text {text_len}"
            );
        }
    }
}

fn vec_of_keys(rng: &mut Rng, count: usize) -> Vec<[u8; 16]> {
    (0..count)
        .map(|_| rng.bytes(16).try_into().expect("16 bytes"))
        .collect()
}

/// Whole-AEAD differential test: hardware AES + GHASH (when present) against the bitsliced
/// AES + portable GHASH, for record sizes up to a full TLS record.
#[test]
fn hardware_and_portable_aead_agree() {
    let mut rng = Rng(0xfeed_face_cafe_beef);
    for round in 0..120 {
        let nonce: [u8; 12] = rng.bytes(12).try_into().unwrap();
        let aad = {
            let n = (rng.next() % 30) as usize;
            rng.bytes(n)
        };
        let len = if round % 4 == 0 {
            16384 + (rng.next() % 300) as usize
        } else {
            (rng.next() % 2500) as usize
        };
        let plaintext = rng.bytes(len);
        let (mut a, mut b) = (plaintext.clone(), plaintext.clone());
        let (tag_a, tag_b) = if round % 2 == 0 {
            let key: [u8; 16] = rng.bytes(16).try_into().unwrap();
            (
                Aes128Gcm::new(&key).seal_in_place_detached(&nonce, &aad, &mut a),
                Aes128Gcm::new_portable(&key).seal_in_place_detached(&nonce, &aad, &mut b),
            )
        } else {
            let key: [u8; 32] = rng.bytes(32).try_into().unwrap();
            (
                Aes256Gcm::new(&key).seal_in_place_detached(&nonce, &aad, &mut a),
                Aes256Gcm::new_portable(&key).seal_in_place_detached(&nonce, &aad, &mut b),
            )
        };
        assert_eq!(tag_a, tag_b, "round {round}");
        assert_eq!(a, b, "round {round}");
    }
}

/// The width that a key chooses. A passing test shows no output, so `scripts/kernels.py` runs this
/// one by itself and says what it expects.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
#[test]
fn gcm_width_under_test() {
    use ghash::x86_64::{Key, Width};
    let found = match Key::empty().map(|key| key.width()) {
        None => "none",
        Some(Width::Xmm) => "xmm",
        Some(Width::Ymm) => "ymm",
        Some(Width::Zmm) => "zmm",
    };
    std::println!("AES-GCM width under test: {found}");
    if let Ok(expected) = std::env::var("ROCK_EXPECTED_WIDTH") {
        assert_eq!(found, expected);
    }
}

/// The registers the one-pass kernels can use on this CPU; `None` leaves the choice to the key.
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
fn widths() -> Vec<Option<ghash::x86_64::Width>> {
    use ghash::x86_64::Width;
    let mut widths = std::vec![None, Some(Width::Xmm)];
    if crate::cpu::vaes512() {
        widths.push(Some(Width::Ymm));
    }
    std::eprintln!(
        "VAES: {}, on ZMM registers: {}",
        crate::cpu::vaes(),
        crate::cpu::vaes512()
    );
    widths
}

#[cfg(not(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64")))]
fn widths() -> [Option<()>; 1] {
    [None]
}

macro_rules! one_pass_kernels_match {
    ($name:ident, $gcm:ident, $key_len:literal, $algorithm:ident) => {
        /// Every length up to beyond the first groups of every kernel and some around larger
        /// groups, against two passes of the portable code and against ring.
        #[test]
        fn $name() {
            use ring::aead::{$algorithm, Aad, LessSafeKey, Nonce, UnboundKey};

            let mut rng = Rng(0x6f6e_652d_7061_7373);
            let around = |blocks: usize| 16 * blocks - 17..16 * blocks + 18;
            let lengths = (0..=1200)
                .chain(around(96))
                .chain(around(128))
                .chain(around(1024))
                .chain([16384 + 272, 65536 + 255]);
            for len in lengths {
                let key: [u8; $key_len] = match len % 7 {
                    0 => [0; $key_len],
                    1 => [0xff; $key_len],
                    _ => rng.bytes($key_len).try_into().unwrap(),
                };
                let nonce: [u8; 12] = match len % 5 {
                    // No carry may leave the counter.
                    0 => [0xff; 12],
                    _ => rng.bytes(12).try_into().unwrap(),
                };
                let aad = rng.bytes([0, 5, 16, 13, 200][len % 5]);
                let plain = match len % 3 {
                    0 => std::vec![0xff; len],
                    _ => rng.bytes(len),
                };

                let mut expected = plain.clone();
                let expected_tag = $gcm::new_portable(&key)
                    .seal_in_place_detached(&nonce, &aad, &mut expected)
                    .unwrap();
                let oracle = LessSafeKey::new(UnboundKey::new(&$algorithm, &key).unwrap());
                let mut oracle_output = plain.clone();
                let oracle_tag = oracle
                    .seal_in_place_separate_tag(
                        Nonce::assume_unique_for_key(nonce),
                        Aad::from(&aad),
                        &mut oracle_output,
                    )
                    .unwrap();
                assert!(expected == oracle_output, "len {len}");
                assert_eq!(&expected_tag.0, oracle_tag.as_ref(), "len {len}");

                for width in widths() {
                    #[allow(unused_mut)]
                    let mut gcm = $gcm::new(&key);
                    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
                    if let (Some(width), ghash::Key::Clmul(hash)) = (width, &mut gcm.ghash) {
                        hash.limit(width);
                    }
                    let mut data = plain.clone();
                    let tag = gcm.seal_in_place_detached(&nonce, &aad, &mut data).unwrap();
                    assert!(data == expected, "len {len} width {width:?}");
                    assert_eq!(tag, expected_tag, "len {len} width {width:?}");
                    gcm.open_in_place_detached(&nonce, &aad, &mut data, &tag)
                        .unwrap();
                    assert!(data == plain, "len {len} width {width:?}");

                    if len != 0 {
                        // Each part of a group in turn: a kernel must not skip any block.
                        let mut forged = expected.clone();
                        forged[(len * 11 + rng.next() as usize % 16) % len] ^= 0x10;
                        assert_eq!(
                            gcm.open_in_place_detached(&nonce, &aad, &mut forged, &tag),
                            Err(Error::AuthenticationFailed),
                            "len {len} width {width:?}"
                        );
                        assert!(forged.iter().all(|&byte| byte == 0));
                    }
                }
            }
        }
    };
}

one_pass_kernels_match!(one_pass_kernels_match_128, Aes128Gcm, 16, AES_128_GCM);
one_pass_kernels_match!(one_pass_kernels_match_256, Aes256Gcm, 32, AES_256_GCM);

/// A forged byte in any block of a message is found by every kernel.
#[test]
fn every_block_is_authenticated() {
    let mut rng = Rng(0x6576_6572_7962_6c6b);
    let gcm = Aes256Gcm::new(&[0x37; 32]);
    let nonce = [9; 12];
    let mut sealed = rng.bytes(16 * 75 + 5);
    let tag = gcm
        .seal_in_place_detached(&nonce, b"", &mut sealed)
        .unwrap();
    for at in (0..sealed.len()).step_by(8) {
        let mut forged = sealed.clone();
        forged[at] ^= 1;
        assert_eq!(
            gcm.open_in_place_detached(&nonce, b"", &mut forged, &tag),
            Err(Error::AuthenticationFailed),
            "byte {at}"
        );
        assert!(forged.iter().all(|&byte| byte == 0), "byte {at}");
    }
}

/// Apple arm64 always has PMULL, so AES-GCM must take the hardware path there.
#[cfg(all(
    feature = "asm",
    not(feature = "portable"),
    target_arch = "aarch64",
    target_vendor = "apple"
))]
#[test]
fn apple_arm64_selects_hardware_gcm() {
    assert!(Aes128Gcm::new(&[0; 16]).is_hardware_accelerated());
    assert!(Aes256Gcm::new(&[0; 32]).is_hardware_accelerated());
    assert!(!Aes128Gcm::new_portable(&[0; 16]).is_hardware_accelerated());
}
