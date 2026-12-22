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

/// FIPS 202 §3.3 step mappings written as loops over (x, y), independent of the unrolled
/// production permutation.
fn reference_keccak(state: &mut [u64; 25]) {
    const R: [[u32; 5]; 5] = [
        [0, 36, 3, 41, 18],
        [1, 44, 10, 45, 2],
        [62, 6, 43, 15, 61],
        [28, 55, 25, 21, 56],
        [27, 20, 39, 8, 14],
    ];
    for round in 0..24 {
        let mut c = [0u64; 5];
        for x in 0..5 {
            for y in 0..5 {
                c[x] ^= state[x + 5 * y];
            }
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        let mut b = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                b[y + 5 * ((2 * x + 3 * y) % 5)] = state[x + 5 * y].rotate_left(R[x][y]);
            }
        }
        for x in 0..5 {
            for y in 0..5 {
                state[x + 5 * y] =
                    b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
            }
        }
        // iota: the round constant from the rc(t) LFSR (FIPS 202 Algorithm 5/6).
        let mut rc = 0u64;
        for j in 0..7 {
            let t = j + 7 * round;
            let mut r = 1u8;
            for _ in 0..t % 255 {
                let carry = r & 0x80 != 0;
                r <<= 1;
                if carry {
                    r ^= 0x71;
                }
            }
            if r & 1 != 0 {
                rc |= 1 << ((1 << j) - 1);
            }
        }
        state[0] ^= rc;
    }
}

/// The unrolled permutation equals the loop-form definition on random states.
#[test]
fn permutation_matches_reference() {
    let mut seed = 0x0bad_c0de_u64;
    for _ in 0..64 {
        let mut state = [0u64; 25];
        for lane in &mut state {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *lane = seed;
        }
        let mut expected = state;
        reference_keccak(&mut expected);
        super::keccak_f1600(&mut state);
        assert_eq!(state, expected);
    }
}
