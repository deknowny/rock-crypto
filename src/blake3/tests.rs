use std::{string::String, vec::Vec};

use super::{Blake3, hash};
use crate::test_util::{TestRng, hex};

const KEY: &[u8; 32] = b"whats the Elvish word for friend";
const CONTEXT: &str = "BLAKE3 2019-12-27 16:29:52 test vectors context";

fn finish(mut hasher: Blake3, input: &[u8], rng: &mut TestRng, len: usize) -> Vec<u8> {
    let mut rest = input;
    while !rest.is_empty() {
        let (part, after) = rest.split_at(1 + rng.next_u64() as usize % rest.len());
        hasher.update(part);
        rest = after;
    }
    let mut out = std::vec![0; len];
    hasher.finish_into(&mut out);
    out
}

/// The designers' vectors: lengths on both sides of every block, chunk and
/// subtree border, all three modes, long output. Input in random pieces.
#[test]
fn official_vectors() {
    let text = include_str!("../../tests/data/blake3_test_vectors.json");
    let field = |line: &str| -> String { line.split('"').nth(3).unwrap().into() };
    let mut rng = TestRng::new(7);
    let mut input = Vec::new();
    let mut cases = 0;
    for line in text.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("\"input_len\": ") {
            let len: usize = rest.trim_end_matches(',').parse().unwrap();
            input = (0..len).map(|index| (index % 251) as u8).collect();
            continue;
        }
        let hasher = if line.starts_with("\"hash\"") {
            Blake3::new()
        } else if line.starts_with("\"keyed_hash\"") {
            Blake3::new_keyed(KEY)
        } else if line.starts_with("\"derive_key\"") {
            Blake3::new_derive_key(CONTEXT)
        } else {
            continue;
        };
        let expected = hex(&field(line));
        let got = finish(hasher, &input, &mut rng, expected.len());
        assert_eq!(got, expected, "{} bytes, {line}", input.len());
        cases += 1;
    }
    assert_eq!(cases, 35 * 3);
}

#[test]
fn short_output_is_a_prefix_of_long() {
    let mut long = [0; 200];
    let mut hasher = Blake3::new();
    hasher.update(b"abc");
    hasher.finish_into(&mut long);
    assert_eq!(hash(b"abc")[..], long[..32]);
}

/// `drop` wipes the subtrees in use only, so one that was joined with its neighbour must not stay
/// in the array: it is derived from input that may be key material.
#[test]
fn joined_subtrees_are_wiped() {
    let mut hasher = Blake3::new_keyed(KEY);
    // The byte after a full chunk closes it. The fourth chunk joins two entries, the eighth three.
    hasher.update(&[0x5a]);
    for chunks in 1..=8u64 {
        let depth = chunks.count_ones() as usize;
        hasher.update(&[0x5a; super::CHUNK_LEN]);
        assert_eq!((hasher.chunks, hasher.depth), (chunks, depth));
        let (used, unused) = hasher.subtrees.split_at(depth);
        assert!(used.iter().all(|subtree| *subtree != [0; 8]));
        assert!(unused.iter().all(|subtree| *subtree == [0; 8]), "{chunks}");
    }
}
