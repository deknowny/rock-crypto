//! Runs the ACVP vectors of NIST for what no other file here covers with standard vectors:
//! `acvp PATH_TO/gen-val/json-files`, a folder of <https://github.com/usnistgov/ACVP-Server>.
//!
//! These are SHA-3, SHAKE and SHA-224, the length counters of the hashes on long messages, AES in
//! CTR mode, and the signatures of ML-DSA-65. The Monte Carlo cases feed each output into the next input,
//! 100,000 times, so one wrong bit anywhere spoils the rest. Messages that are not a whole number
//! of bytes are skipped: rock takes bytes.

use std::path::Path;
use std::process::ExitCode;

use openssl::hash::{Hasher, MessageDigest};
use rock::aes::{Aes128, Aes256, modes::Ctr};
use rock::{md5, mldsa, sha1, sha2, sha3};
use serde_json::Value;

#[derive(Default)]
struct Tally {
    checked: usize,
    skipped: usize,
    wrong: usize,
}

impl Tally {
    fn check(&mut self, name: &str, case: &Value, right: bool) {
        self.checked += 1;
        if !right {
            self.wrong += 1;
            println!("{name} tcId {}: wrong", case["tcId"]);
        }
    }
}

fn number(value: &Value, name: &str) -> usize {
    value[name].as_u64().unwrap_or_else(|| panic!("no {name}")) as usize
}

fn hex(value: &Value, name: &str) -> Vec<u8> {
    let text = value[name].as_str().unwrap_or_else(|| panic!("no {name}"));
    assert!(text.len() % 2 == 0, "odd hex");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
        .collect()
}

fn list<'a>(value: &'a Value, name: &str) -> &'a [Value] {
    value[name]
        .as_array()
        .unwrap_or_else(|| panic!("no {name}"))
}

/// The message, if it is a whole number of bytes.
fn message(case: &Value) -> Option<Vec<u8>> {
    let bits = number(case, "len");
    let mut message = hex(case, "msg");
    // An empty message is given as one zero byte.
    message.truncate(bits / 8);
    bits.is_multiple_of(8).then_some(message)
}

struct Function {
    name: &'static str,
    digest: fn(&[u8]) -> Vec<u8>,
    /// SHA-2 hashes the last three digests in the Monte Carlo test, SHA-3 the last one.
    chained: usize,
    /// Which length of the long messages to take, in bytes, and how to hash it.
    long: Option<(usize, fn(&[u8], usize) -> Vec<u8>)>,
}

/// `piece` over and over, `len` bytes in all, without the memory for them.
macro_rules! repeat {
    ($hash:ty) => {
        |piece, len| {
            let buffer = piece.repeat((1 << 20) / piece.len());
            let mut hash = <$hash>::new();
            for _ in 0..len / buffer.len() {
                hash.update(&buffer);
            }
            hash.finish().to_vec()
        }
    };
}

const FUNCTIONS: &[Function] = &[
    Function {
        name: "SHA2-224-1.0",
        digest: |data| sha2::sha224(data).to_vec(),
        chained: 3,
        // rock has no context for SHA-224, so all of it has to be in memory.
        long: Some((1 << 30, |piece, len| {
            sha2::sha224(&piece.repeat(len / piece.len())).to_vec()
        })),
    },
    Function {
        name: "SHA2-256-1.0",
        digest: |data| sha2::sha256(data).to_vec(),
        chained: 3,
        long: Some((1 << 32, repeat!(sha2::Sha256))),
    },
    Function {
        name: "SHA2-512-1.0",
        digest: |data| sha2::sha512(data).to_vec(),
        chained: 3,
        long: Some((1 << 32, repeat!(sha2::Sha512))),
    },
    Function {
        name: "SHA3-256-2.0",
        digest: |data| sha3::sha3_256(data).to_vec(),
        chained: 1,
        // No counter of the length in SHA-3.
        long: None,
    },
    Function {
        name: "SHA3-512-2.0",
        digest: |data| sha3::sha3_512(data).to_vec(),
        chained: 1,
        long: None,
    },
];

fn hash(function: &Function, file: &Value, tally: &mut Tally) {
    let name = function.name;
    let mut long = 0;
    for group in list(file, "testGroups") {
        for case in list(group, "tests") {
            match group["testType"].as_str().unwrap() {
                "AFT" => match message(case) {
                    Some(message) => {
                        let right = (function.digest)(&message) == hex(case, "md");
                        tally.check(name, case, right);
                    }
                    None => tally.skipped += 1,
                },
                "MCT" => {
                    let mut seed = hex(case, "msg");
                    // In this variant each message has the length of the first one.
                    let fixed = (group["mctVersion"] == "alternate").then_some(seed.len());
                    for expected in list(case, "resultsArray") {
                        let mut last = vec![seed; function.chained];
                        for _ in 0..1000 {
                            let mut message = last.concat();
                            message.resize(fixed.unwrap_or(message.len()), 0);
                            let next = (function.digest)(&message);
                            last.remove(0);
                            last.push(next);
                        }
                        seed = last.pop().unwrap();
                        tally.check(name, case, seed == hex(expected, "md"));
                    }
                }
                "LDT" => {
                    let large = &case["largeMsg"];
                    let len = number(large, "fullLength") / 8;
                    match function.long {
                        Some((wanted, run)) if wanted == len => {
                            let actual = run(&hex(large, "content"), len);
                            tally.check(name, case, actual == hex(case, "md"));
                            long += 1;
                        }
                        _ => tally.skipped += 1,
                    }
                }
                other => panic!("{name}: type {other}"),
            }
        }
    }
    assert_eq!(long > 0, function.long.is_some(), "{name}: long message");
}

fn shake(name: &str, squeeze: fn(&[u8], &mut [u8]), file: &Value, tally: &mut Tally) {
    for group in list(file, "testGroups") {
        for case in list(group, "tests") {
            if group["testType"] == "MCT" {
                let (min, max) = (
                    number(group, "minOutLen").div_ceil(8),
                    number(group, "maxOutLen") / 8,
                );
                let mut out = hex(case, "msg");
                let mut len = max;
                for expected in list(case, "resultsArray") {
                    for _ in 0..1000 {
                        // The first 16 bytes of an output are the next message, its last two
                        // choose the next length.
                        out.resize(out.len().max(16), 0);
                        let message: [u8; 16] = out[..16].try_into().unwrap();
                        out = vec![0; len];
                        squeeze(&message, &mut out);
                        let end = usize::from(u16::from_be_bytes([out[len - 2], out[len - 1]]));
                        len = min + end % (max - min + 1);
                    }
                    tally.check(name, case, out == hex(expected, "md"));
                }
                continue;
            }
            let Some(message) = message(case) else {
                tally.skipped += 1;
                continue;
            };
            // Of an output that ends inside a byte, the whole bytes.
            let mut out = vec![0; number(case, "outLen") / 8];
            squeeze(&message, &mut out);
            tally.check(name, case, out[..] == hex(case, "md")[..out.len()]);
        }
    }
}

fn mldsa(name: &str, file: &Value, tally: &mut Tally) {
    for group in list(file, "testGroups") {
        // The other groups are for functions that rock does not offer: other sizes, the pre-hash
        // variant, and the internal interface without a context.
        let ours = group["parameterSet"] == "ML-DSA-65"
            && group["signatureInterface"] == "external"
            && group["preHash"] == "pure";
        for case in list(group, "tests") {
            if !ours {
                tally.skipped += 1;
                continue;
            }
            let accepted = mldsa::PublicKey::from_bytes(&hex(case, "pk")).and_then(|key| {
                key.verify(
                    &hex(case, "message"),
                    &hex(case, "context"),
                    &hex(case, "signature"),
                )
            });
            let expected = case["testPassed"].as_bool().unwrap();
            tally.check(name, case, accepted.is_ok() == expected);
        }
    }
}

/// NIST has no such vectors for SHA-1 and MD5, so OpenSSL gives the answer: 4 GiB and 1 MiB, more
/// than a 32-bit counter of bytes holds.
fn long_messages(tally: &mut Tally) {
    let buffer: Vec<u8> = (0..1u32 << 20).map(|i| (i % 251) as u8).collect();
    let mut ours = (sha1::Sha1::new(), md5::Md5::new());
    let mut theirs = (
        Hasher::new(MessageDigest::sha1()).unwrap(),
        Hasher::new(MessageDigest::md5()).unwrap(),
    );
    std::thread::scope(|scope| {
        scope.spawn(|| (0..4097).for_each(|_| ours.0.update(&buffer)));
        scope.spawn(|| (0..4097).for_each(|_| ours.1.update(&buffer)));
        scope.spawn(|| (0..4097).for_each(|_| theirs.0.update(&buffer).unwrap()));
        scope.spawn(|| (0..4097).for_each(|_| theirs.1.update(&buffer).unwrap()));
    });
    let sha1 = ours.0.finalize()[..] == theirs.0.finish().unwrap()[..];
    tally.check("SHA-1, a long message", &Value::Null, sha1);
    let md5 = ours.1.finish()[..] == theirs.1.finish().unwrap()[..];
    tally.check("MD5, a long message", &Value::Null, md5);
}

/// Encryption and decryption are the same operation, also in two pieces and from the second on.
fn aes_ctr(name: &str, file: &Value, tally: &mut Tally) {
    for group in list(file, "testGroups") {
        let (input, output) = match group["direction"].as_str() {
            Some("encrypt") => ("pt", "ct"),
            Some("decrypt") => ("ct", "pt"),
            other => panic!("direction {other:?}"),
        };
        for case in list(group, "tests") {
            if !number(case, "payloadLen").is_multiple_of(8) {
                tally.skipped += 1;
                continue;
            }
            let (key, iv) = (hex(case, "key"), hex(case, "iv"));
            let iv: [u8; 16] = iv.try_into().expect("16 bytes");
            let (input, output) = (hex(case, input), hex(case, output));
            let cut = input.len() / 3;
            macro_rules! right {
                ($aes:ty) => {{
                    let cipher = <$aes>::from_slice(&key).expect("key");
                    let mut whole = input.clone();
                    Ctr::new(&cipher, &iv).apply_keystream(&mut whole);
                    let mut pieces = input.clone();
                    let mut stream = Ctr::new(&cipher, &iv);
                    stream.apply_keystream(&mut pieces[..cut]);
                    stream.apply_keystream(&mut pieces[cut..]);
                    let mut end = input[cut..].to_vec();
                    Ctr::new_at(&cipher, &iv, cut as u64).apply_keystream(&mut end);
                    whole == output && pieces == output && end == output[cut..]
                }};
            }
            match key.len() {
                16 => tally.check(name, case, right!(Aes128)),
                32 => tally.check(name, case, right!(Aes256)),
                // There is no AES-192 here.
                _ => tally.skipped += 1,
            }
        }
    }
}

fn main() -> ExitCode {
    let folder = std::env::args().nth(1).expect("folder with the vectors");
    let read = |name: &str| -> Value {
        let path = Path::new(&folder)
            .join(name)
            .join("internalProjection.json");
        let content = std::fs::read(&path).unwrap_or_else(|error| panic!("{path:?}: {error}"));
        serde_json::from_slice(&content).expect("json")
    };
    let (mut total, mut failures) = (0, 0);
    let mut finish = |name: &str, tally: Tally| {
        println!(
            "{name}: {} checked, {} skipped, {} wrong",
            tally.checked, tally.skipped, tally.wrong
        );
        total += tally.checked;
        // A file whose format has changed must not pass as one without errors.
        failures += tally.wrong + usize::from(tally.checked == 0);
    };
    for function in FUNCTIONS {
        let mut tally = Tally::default();
        hash(function, &read(function.name), &mut tally);
        finish(function.name, tally);
    }
    let shakes: [(&str, fn(&[u8], &mut [u8])); 2] = [
        ("SHAKE-128-1.0", |message, out| {
            let mut shake = sha3::Shake128::new();
            shake.absorb(message);
            shake.squeeze(out);
        }),
        ("SHAKE-256-1.0", |message, out| {
            let mut shake = sha3::Shake256::new();
            shake.absorb(message);
            shake.squeeze(out);
        }),
    ];
    for (name, squeeze) in shakes {
        let mut tally = Tally::default();
        shake(name, squeeze, &read(name), &mut tally);
        finish(name, tally);
    }
    let name = "ACVP-AES-CTR-1.0";
    let mut tally = Tally::default();
    aes_ctr(name, &read(name), &mut tally);
    finish(name, tally);
    let name = "ML-DSA-sigVer-FIPS204";
    let mut tally = Tally::default();
    mldsa(name, &read(name), &mut tally);
    finish(name, tally);
    let mut tally = Tally::default();
    long_messages(&mut tally);
    finish("long messages", tally);
    println!("{total} cases checked, {failures} failures");
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
