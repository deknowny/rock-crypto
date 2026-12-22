use std::vec::Vec;

use super::{Sha3_256, Sha3_512, Shake128, Shake256, sha3_256, sha3_512};

fn hex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "odd hex length");
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("hex digit"))
        .collect()
}

const ABC448: &[u8] = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";

/// FIPS 202 example values (NIST CSRC "Examples with Intermediate Values").
#[test]
fn sha3_256_known_answers() {
    assert_eq!(
        sha3_256(b"").to_vec(),
        hex("a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a")
    );
    assert_eq!(
        sha3_256(b"abc").to_vec(),
        hex("3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532")
    );
    assert_eq!(
        sha3_256(ABC448).to_vec(),
        hex("41c0dba2a9d6240849100376a8235e2c82e1b9998a999e21db32dd97496d3376")
    );
}

#[test]
fn sha3_512_known_answers() {
    assert_eq!(
        sha3_512(b"").to_vec(),
        hex(
            "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6\
             15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26"
        )
    );
    assert_eq!(
        sha3_512(b"abc").to_vec(),
        hex(
            "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e\
             10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0"
        )
    );
}

#[test]
fn shake_known_answers() {
    let mut out = [0u8; 32];
    let mut shake = Shake128::new();
    shake.squeeze(&mut out);
    assert_eq!(
        out.to_vec(),
        hex("7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26")
    );

    let mut out = [0u8; 64];
    let mut shake = Shake256::new();
    shake.squeeze(&mut out);
    assert_eq!(
        out.to_vec(),
        hex(
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f\
             d75dc4ddd8c0f200cb05019d67b592f6fc821c49479ab48640292eacb3b7c4be"
        )
    );
}

/// Incremental absorb at every split point and squeeze in odd pieces give the one-shot output.
#[test]
fn incremental_matches_one_shot() {
    let data: Vec<u8> = (0..700u32).map(|index| (index * 31 + 7) as u8).collect();
    for split in [0usize, 1, 71, 72, 73, 135, 136, 137, 168, 169, 400, 700] {
        let mut context = Sha3_256::new();
        context.update(&data[..split]);
        context.update(&data[split..]);
        assert_eq!(context.finish(), sha3_256(&data), "sha3-256 split {split}");

        let mut context = Sha3_512::new();
        context.update(&data[..split]);
        context.update(&data[split..]);
        assert_eq!(context.finish(), sha3_512(&data), "sha3-512 split {split}");
    }

    let mut whole = [0u8; 600];
    let mut shake = Shake128::new();
    shake.absorb(&data);
    shake.squeeze(&mut whole);
    for pieces in [[1usize, 167, 432], [168, 168, 264], [3, 3, 594]] {
        let mut shake = Shake128::new();
        shake.absorb(&data[..100]);
        shake.absorb(&data[100..]);
        let mut out = Vec::new();
        for piece in pieces {
            let mut part = std::vec![0u8; piece];
            shake.squeeze(&mut part);
            out.extend_from_slice(&part);
        }
        assert_eq!(out, whole.to_vec());
    }
}
