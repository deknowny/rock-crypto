//! Shared helpers for unit tests: hex decoding, deterministic pseudorandom
//! bytes, and a reader for the `key = value` vector files in `tests/data/`
//! (NIST CAVP `.rsp` files and ring's `*_tests.txt` files share the format).

use std::{string::String, string::ToString, vec, vec::Vec};

/// Decodes a hex string (either case). Panics on malformed input so vector
/// typos fail loudly.
pub(crate) fn hex(input: &str) -> Vec<u8> {
    assert_eq!(input.len() % 2, 0, "odd-length hex: {input}");
    input
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            ((hi << 4) | lo) as u8
        })
        .collect()
}

/// Xorshift64 generator: deterministic, seedable, and dependency-free. Not a
/// CSPRNG; used only to drive differential and partition tests.
pub(crate) struct TestRng(u64);

impl TestRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Returns a value in `0..bound` (`bound > 0`).
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    pub(crate) fn fill(&mut self, out: &mut [u8]) {
        for byte in out {
            *byte = self.next_u64() as u8;
        }
    }

    pub(crate) fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        self.fill(&mut out);
        out
    }

    /// Returns `0..bound` random bytes of random length.
    pub(crate) fn bytes_below(&mut self, bound: usize) -> Vec<u8> {
        let len = self.below(bound);
        self.bytes(len)
    }

    /// Splits `0..len` into random contiguous chunk lengths (including
    /// occasional zero-length chunks) for streaming-API tests.
    pub(crate) fn partition(&mut self, len: usize, max_chunk: usize) -> Vec<usize> {
        let mut chunks = Vec::new();
        let mut remaining = len;
        while remaining > 0 {
            let take = self.below(max_chunk + 1).min(remaining);
            chunks.push(take);
            remaining -= take;
        }
        chunks
    }
}

/// Reads a file from `tests/data/`.
pub(crate) fn read_data(name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// One blank-line-separated record of `key = value` attributes.
pub(crate) struct Record {
    pub(crate) attributes: Vec<(String, String)>,
}

impl Record {
    pub(crate) fn get(&self, key: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    }

    /// Decodes attribute `key`: `"quoted"` values are raw bytes, anything
    /// else is hex.
    pub(crate) fn bytes(&self, key: &str) -> Vec<u8> {
        let value = self
            .get(key)
            .unwrap_or_else(|| panic!("missing attribute {key}"));
        decode_value(value)
    }
}

pub(crate) fn decode_value(value: &str) -> Vec<u8> {
    if let Some(quoted) = value.strip_prefix('"') {
        quoted
            .strip_suffix('"')
            .expect("closing quote")
            .as_bytes()
            .to_vec()
    } else {
        hex(value)
    }
}

/// Parses a vector file into records. `#` comments and `[section]` headers
/// are skipped.
pub(crate) fn records(text: &str) -> Vec<Record> {
    let mut out = Vec::new();
    let mut current = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            if !current.is_empty() {
                out.push(Record {
                    attributes: core::mem::take(&mut current),
                });
            }
            continue;
        }
        if line.starts_with('#') || line.starts_with('[') {
            continue;
        }
        let (key, value) = line.split_once('=').expect("key = value line");
        current.push((key.trim().to_string(), value.trim().to_string()));
    }
    if !current.is_empty() {
        out.push(Record {
            attributes: current,
        });
    }
    out
}

/// Line-oriented reader for pretty-printed Wycheproof JSON (each scalar
/// field on its own line, as in the C2SP `testvectors_v1` files).
///
/// Every test object becomes one [`Record`] holding `tcId`, the requested
/// `case_keys` and `result`, plus the most recent value of each `group_keys`
/// field seen before it (for example the group's public key). Values are
/// stored without quotes, so [`Record::bytes`] decodes them as hex.
pub(crate) fn wycheproof_cases(text: &str, group_keys: &[&str], case_keys: &[&str]) -> Vec<Record> {
    let mut cases = Vec::new();
    let mut group: Vec<(String, String)> = Vec::new();
    let mut current: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim().trim_end_matches(',');
        let Some((name, value)) = line.split_once("\": ") else {
            continue;
        };
        let name = name.trim_start_matches('"');
        let value = value.trim_matches('"').to_string();
        if group_keys.contains(&name) {
            group.retain(|(key, _)| key != name);
            group.push((name.to_string(), value));
        } else if name == "tcId" {
            current = group.clone();
            current.push((name.to_string(), value));
        } else if case_keys.contains(&name) {
            current.push((name.to_string(), value));
        } else if name == "result" {
            current.push((name.to_string(), value));
            cases.push(Record {
                attributes: core::mem::take(&mut current),
            });
        }
    }
    cases
}
