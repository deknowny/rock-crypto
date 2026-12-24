//! Runs every applicable Wycheproof file: `wycheproof PATH_TO/testvectors_v1`.
//!
//! A case is skipped only for a parameter that rock does not have (an AES-192 key, a 16-byte GCM
//! nonce, an 8192-bit RSA key). Cases with the result "acceptable" must be rejected, except the
//! Ed25519 public keys of small and mixed order: rock documents that it accepts them.

use std::path::Path;
use std::process::ExitCode;

use rock::aead::{aes_gcm, chacha20poly1305 as chapoly, xchacha20poly1305 as xchapoly};
use rock::hash::Hash;
use rock::sha1::Sha1;
use rock::sha2::{Sha256, Sha384, Sha512};
use rock::{aes, chacha20, ecdh, ecdsa, ed25519, hkdf, hmac, mldsa, mlkem, rsa, sha1, x25519};
use serde_json::Value;

/// `None`: the parameters are not supported. Otherwise whether rock accepted the input and, when
/// it did, produced exactly the expected output.
type Outcome = Option<bool>;
type Runner = fn(&Value, &Value) -> Outcome;

fn text<'a>(value: &'a Value, name: &str) -> &'a str {
    value[name].as_str().unwrap_or_else(|| panic!("no {name}"))
}

fn number(value: &Value, name: &str) -> usize {
    value[name].as_u64().unwrap_or_else(|| panic!("no {name}")) as usize
}

fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0, "odd hex");
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex"))
        .collect()
}

fn hex(value: &Value, name: &str) -> Vec<u8> {
    unhex(text(value, name))
}

fn aes_gcm(group: &Value, case: &Value) -> Outcome {
    if number(group, "ivSize") != 96 || number(group, "tagSize") != 128 {
        return None;
    }
    let (key, iv, aad) = (hex(case, "key"), hex(case, "iv"), hex(case, "aad"));
    let (message, ciphertext) = (hex(case, "msg"), hex(case, "ct"));
    let iv: [u8; 12] = iv.try_into().unwrap();
    let tag = aes_gcm::Tag(hex(case, "tag").try_into().unwrap());
    macro_rules! run {
        ($cipher:ident) => {{
            let key = aes_gcm::$cipher::from_slice(&key).unwrap();
            let mut data = ciphertext.clone();
            let opened = key.open_in_place_detached(&iv, &aad, &mut data, &tag);
            if opened.is_err() {
                assert!(data.iter().all(|&b| b == 0), "plaintext after a failure");
                return Some(false);
            }
            let mut sealed = message.clone();
            let made = key.seal_in_place_detached(&iv, &aad, &mut sealed).unwrap();
            Some(data == message && sealed == ciphertext && made.0 == tag.0)
        }};
    }
    match key.len() {
        16 => run!(Aes128Gcm),
        32 => run!(Aes256Gcm),
        _ => None,
    }
}

fn chacha20_poly1305(group: &Value, case: &Value) -> Outcome {
    if number(group, "ivSize") != 96 {
        // The format has no parameter for a wrong nonce length: the type does not allow it.
        return None;
    }
    let key = chapoly::Key::copy_from_slice(&hex(case, "key")).unwrap();
    let nonce = chapoly::Nonce::new(hex(case, "iv").try_into().unwrap());
    let (aad, message, ciphertext) = (hex(case, "aad"), hex(case, "msg"), hex(case, "ct"));
    let tag = chapoly::Tag::new(hex(case, "tag").try_into().unwrap());
    let mut data = ciphertext.clone();
    if key
        .open_in_place_detached(nonce, &aad, &mut data, &tag)
        .is_err()
    {
        assert!(data.iter().all(|&b| b == 0), "plaintext after a failure");
        return Some(false);
    }
    let mut sealed = message.clone();
    let made = key
        .seal_in_place_detached(nonce, &aad, &mut sealed)
        .unwrap();
    Some(data == message && sealed == ciphertext && made.as_bytes() == tag.as_bytes())
}

fn xchacha20_poly1305(group: &Value, case: &Value) -> Outcome {
    if number(group, "ivSize") != 192 {
        // The type does not allow a wrong nonce length.
        return None;
    }
    let key = xchapoly::Key::new(hex(case, "key").try_into().unwrap());
    let nonce: [u8; 24] = hex(case, "iv").try_into().unwrap();
    let (aad, message, ciphertext) = (hex(case, "aad"), hex(case, "msg"), hex(case, "ct"));
    let tag = xchapoly::Tag::new(hex(case, "tag").try_into().unwrap());
    let mut data = ciphertext.clone();
    if key
        .open_in_place_detached(&nonce, &aad, &mut data, &tag)
        .is_err()
    {
        assert!(data.iter().all(|&b| b == 0), "plaintext after a failure");
        return Some(false);
    }
    let mut sealed = message.clone();
    let made = key
        .seal_in_place_detached(&nonce, &aad, &mut sealed)
        .unwrap();
    Some(data == message && sealed == ciphertext && made.as_bytes() == tag.as_bytes())
}

/// The last blocks before the 32-bit counter ends, and messages that would go past it.
fn chacha20_counter(group: &Value, case: &Value) -> Outcome {
    if text(group, "algorithm") != "ChaCha20-IETF" {
        // XChaCha20 with a 64-bit counter.
        return None;
    }
    let key: [u8; 32] = hex(case, "key").try_into().unwrap();
    let nonce: [u8; 12] = hex(case, "iv").try_into().unwrap();
    let counter = u32::from_le_bytes(hex(case, "initialCounter").try_into().unwrap());
    let mut data = hex(case, "msg");
    let done = chacha20::apply_keystream(key, nonce, counter, &mut data);
    // Only a case that has to be refused comes without a ciphertext.
    let expected = case["ct"].as_str();
    assert!(expected.is_some() || text(case, "result") == "invalid");
    Some(done.is_ok() && expected.is_none_or(|ct| data == unhex(ct)))
}

/// rock has no padding of its own: this adds and removes PKCS #7 around its CBC.
fn aes_cbc(_: &Value, case: &Value) -> Outcome {
    let (key, iv) = (hex(case, "key"), hex(case, "iv"));
    let (message, ciphertext) = (hex(case, "msg"), hex(case, "ct"));
    let iv: [u8; 16] = iv.try_into().unwrap();
    let pad = 16 - message.len() % 16;
    let mut padded = message.clone();
    padded.resize(message.len() + pad, pad as u8);
    let valid_padding = |data: &[u8]| {
        let Some(&last) = data.last() else {
            return false;
        };
        let last = usize::from(last);
        (1..=16).contains(&last) && data[data.len() - last..].iter().all(|&b| b == last as u8)
    };
    macro_rules! run {
        ($cipher:ident) => {{
            let cipher = aes::$cipher::from_slice(&key).unwrap();
            let mut data = ciphertext.clone();
            if aes::modes::cbc_decrypt(&cipher, &mut iv.clone(), &mut data).is_err()
                || !valid_padding(&data)
            {
                return Some(false);
            }
            let mut sealed = padded.clone();
            aes::modes::cbc_encrypt(&cipher, &mut iv.clone(), &mut sealed).unwrap();
            Some(data == padded && sealed == ciphertext)
        }};
    }
    match key.len() {
        16 => run!(Aes128),
        32 => run!(Aes256),
        _ => None,
    }
}

fn hmac_generic<H: Hash>(group: &Value, case: &Value) -> Outcome {
    let (key, message, tag) = (hex(case, "key"), hex(case, "msg"), hex(case, "tag"));
    let key = hmac::Key::<H>::new(&key);
    let accepted = if number(group, "tagSize") == 8 * H::OUTPUT_LEN {
        hmac::verify(&key, &message, &tag).is_ok()
    } else {
        // Truncated tags are not verified by rock, but their bytes must be right.
        hmac::sign(&key, &message).as_bytes().starts_with(&tag)
    };
    Some(accepted)
}

fn hmac_sha1(group: &Value, case: &Value) -> Outcome {
    let (key, message, tag) = (hex(case, "key"), hex(case, "msg"), hex(case, "tag"));
    let actual = sha1::hmac_sha1(&key, &message);
    Some(actual[..number(group, "tagSize") / 8] == tag)
}

fn hkdf_generic<H: Hash>(_: &Value, case: &Value) -> Outcome {
    let mut out = vec![0u8; number(case, "size")];
    let prk = hkdf::extract::<H>(&hex(case, "salt"), &hex(case, "ikm"));
    match prk.expand(&[&hex(case, "info")], &mut out) {
        Ok(()) => Some(out == hex(case, "okm")),
        Err(_) => Some(false),
    }
}

fn x25519_agree(_: &Value, case: &Value) -> Outcome {
    let private = x25519::PrivateKey::from_slice(&hex(case, "private")).unwrap();
    let public = x25519::PublicKey::from_slice(&hex(case, "public")).unwrap();
    let shared = hex(case, "shared");
    let zero = shared.iter().all(|&b| b == 0);
    match private.agree(&public) {
        // RFC 7748 allows rejecting the all-zero secret, and nothing else may be rejected.
        Err(_) => {
            assert!(zero, "rejected a non-zero secret");
            assert_eq!(text(case, "result"), "acceptable");
            Some(false)
        }
        Ok(actual) => {
            assert_eq!(actual.as_bytes()[..], shared[..], "wrong secret");
            // Non-canonical and twist points are "acceptable" and give this exact secret.
            Some(text(case, "result") == "valid")
        }
    }
}

fn eddsa(group: &Value, case: &Value) -> Outcome {
    let key = hex(&group["publicKey"], "pk");
    Some(ed25519::verify(&key, &hex(case, "msg"), &hex(case, "sig")).is_ok())
}

/// A big-endian ASN.1 integer as exactly `len` bytes, or `None` if it does not fit.
fn fixed(integer: &[u8], len: usize) -> Option<Vec<u8>> {
    let zeros = integer.iter().take_while(|&&b| b == 0).count();
    let digits = &integer[zeros..];
    let mut out = vec![0; len.checked_sub(digits.len())?];
    out.extend_from_slice(digits);
    Some(out)
}

macro_rules! ecdh {
    ($name:ident, $curve:ident) => {
        fn $name(_: &Value, case: &Value) -> Outcome {
            use ecdh::$curve::{PRIVATE_KEY_LEN, PrivateKey, PublicKey};
            let private = fixed(&hex(case, "private"), PRIVATE_KEY_LEN)
                .and_then(|bytes| PrivateKey::from_slice(&bytes).ok());
            let public = PublicKey::from_sec1(&hex(case, "public"));
            match (private, public) {
                (Some(private), Ok(public)) => {
                    Some(private.agree(&public).as_bytes()[..] == hex(case, "shared"))
                }
                _ => Some(false),
            }
        }
    };
}
ecdh!(ecdh_p256, p256);
ecdh!(ecdh_p384, p384);

fn ecdsa_verify(group: &Value, case: &Value) -> Outcome {
    let der = text(group, "type") == "EcdsaVerify";
    let curve = text(&group["publicKey"], "curve");
    let algorithm = match (curve, text(group, "sha"), der) {
        ("secp256r1", "SHA-256", true) => &ecdsa::ECDSA_P256_SHA256_ASN1,
        ("secp256r1", "SHA-256", false) => &ecdsa::ECDSA_P256_SHA256_FIXED,
        ("secp384r1", "SHA-384", true) => &ecdsa::ECDSA_P384_SHA384_ASN1,
        ("secp384r1", "SHA-384", false) => &ecdsa::ECDSA_P384_SHA384_FIXED,
        ("secp384r1", "SHA-256", true) => &ecdsa::ECDSA_P384_SHA256_ASN1,
        _ => return None,
    };
    let key = hex(&group["publicKey"], "uncompressed");
    Some(
        algorithm
            .verify(&key, &hex(case, "msg"), &hex(case, "sig"))
            .is_ok(),
    )
}

fn rsa_verify(group: &Value, case: &Value) -> Outcome {
    let pss = text(group, "type") == "RsassaPssVerify";
    let digest = match text(group, "sha") {
        "SHA-256" => rsa::Digest::Sha256,
        "SHA-384" => rsa::Digest::Sha384,
        "SHA-512" => rsa::Digest::Sha512,
        _ => return None,
    };
    let salts = [("SHA-256", 32), ("SHA-384", 48), ("SHA-512", 64)];
    if pss
        && (text(group, "mgf") != "MGF1"
            || text(group, "mgfSha") != text(group, "sha")
            || !salts.contains(&(text(group, "sha"), number(group, "sLen"))))
    {
        return None;
    }
    let key = &group["publicKey"];
    let Ok(key) = rsa::PublicKey::from_be_bytes(&hex(key, "modulus"), &hex(key, "publicExponent"))
    else {
        let size = number(group, "keySize");
        assert!(!(2048..=4096).contains(&size), "{size}-bit key rejected");
        return None;
    };
    let (message, signature) = (hex(case, "msg"), hex(case, "sig"));
    Some(if pss {
        key.verify_pss(digest, &message, &signature).is_ok()
    } else {
        key.verify_pkcs1v15(digest, &message, &signature).is_ok()
    })
}

fn mldsa_verify(group: &Value, case: &Value) -> Outcome {
    let context = case.get("ctx").map_or_else(Vec::new, |_| hex(case, "ctx"));
    let accepted = mldsa::PublicKey::from_bytes(&hex(group, "publicKey"))
        .and_then(|key| key.verify(&hex(case, "msg"), &context, &hex(case, "sig")));
    Some(accepted.is_ok())
}

/// The files for signers: rock does not sign, but it has to accept every signature in them. They
/// were chosen for rare paths, such as a hint with the largest number of ones.
fn mldsa_signed(group: &Value, case: &Value) -> Outcome {
    if group["publicKey"].is_null() || case.get("msg").is_none() {
        // A broken private key, or a case that gives only the hash of the message.
        return None;
    }
    mldsa_verify(group, case)
}

fn mlkem_decaps_seed(_: &Value, case: &Value) -> Outcome {
    let Ok(seed) = hex(case, "seed").try_into() else {
        return Some(false);
    };
    let (dk, ek) = mlkem::generate(&seed);
    if !text(case, "ek").is_empty() {
        assert_eq!(ek.as_bytes()[..], hex(case, "ek"), "encapsulation key");
    }
    match dk.decapsulate(&hex(case, "c")) {
        Ok(shared) => Some(shared.as_bytes()[..] == hex(case, "K")),
        Err(_) => Some(false),
    }
}

fn mlkem_encaps(_: &Value, case: &Value) -> Outcome {
    let Ok(ek) = mlkem::EncapsulationKey::from_bytes(&hex(case, "ek")) else {
        return Some(false);
    };
    let Ok(m) = hex(case, "m").try_into() else {
        return Some(false);
    };
    let (ciphertext, shared) = ek.encapsulate(&m);
    Some(ciphertext[..] == hex(case, "c") && shared.as_bytes()[..] == hex(case, "K"))
}

fn mlkem_keygen(_: &Value, case: &Value) -> Outcome {
    let Ok(seed) = hex(case, "seed").try_into() else {
        return Some(false);
    };
    let (dk, ek) = mlkem::generate(&seed);
    Some(ek.as_bytes()[..] == hex(case, "ek") && dk.as_bytes()[..] == hex(case, "dk"))
}

fn mlkem_decaps_expanded(_: &Value, case: &Value) -> Outcome {
    let Ok(dk) = mlkem::DecapsulationKey::from_bytes(&hex(case, "dk")) else {
        return Some(false);
    };
    match dk.decapsulate(&hex(case, "c")) {
        Ok(shared) => Some(shared.as_bytes()[..] == hex(case, "K")),
        Err(_) => Some(false),
    }
}

fn expected(group: &Value, case: &Value) -> bool {
    match text(case, "result") {
        "valid" => true,
        "invalid" => false,
        "acceptable" => {
            let flags = case["flags"].as_array().unwrap();
            text(group, "type") == "EddsaVerify"
                && flags
                    .iter()
                    .all(|flag| flag == "SmallOrderPublicKey" || flag == "MixedOrderPublicKey")
        }
        other => panic!("result {other}"),
    }
}

/// Files by the beginning and the end of the name; the first match wins.
const FILES: &[(&str, &str, Runner)] = &[
    ("aes_gcm_test", "", aes_gcm),
    ("aes_cbc_pkcs5_test", "", aes_cbc),
    ("chacha20_poly1305_test", "", chacha20_poly1305),
    ("xchacha20_poly1305_test", "", xchacha20_poly1305),
    ("chacha20_counter_test", "", chacha20_counter),
    ("hmac_sha1_test", "", hmac_sha1),
    ("hmac_sha256_test", "", hmac_generic::<Sha256>),
    ("hmac_sha384_test", "", hmac_generic::<Sha384>),
    ("hmac_sha512_test", "", hmac_generic::<Sha512>),
    ("hkdf_sha1_test", "", hkdf_generic::<Sha1>),
    ("hkdf_sha256_test", "", hkdf_generic::<Sha256>),
    ("hkdf_sha384_test", "", hkdf_generic::<Sha384>),
    ("hkdf_sha512_test", "", hkdf_generic::<Sha512>),
    ("x25519_test", "", x25519_agree),
    ("ed25519_test", "", eddsa),
    ("ecdh_secp256r1_ecpoint_test", "", ecdh_p256),
    ("ecdh_secp384r1_ecpoint_test", "", ecdh_p384),
    ("ecdsa_secp256r1_sha256", "", ecdsa_verify),
    ("ecdsa_secp384r1_sha256", "", ecdsa_verify),
    ("ecdsa_secp384r1_sha384", "", ecdsa_verify),
    // The files with explicit PSS parameters repeat the others with another key encoding.
    ("rsa_pss_", "_params_test", |_, _| None),
    ("rsa_pss_", "", rsa_verify),
    ("rsa_signature_", "", rsa_verify),
    ("mldsa_65_verify_test", "", mldsa_verify),
    ("mldsa_65_sign_", "", mldsa_signed),
    ("mlkem_768_test", "", mlkem_decaps_seed),
    ("mlkem_768_encaps_test", "", mlkem_encaps),
    ("mlkem_768_keygen_seed_test", "", mlkem_keygen),
    (
        "mlkem_768_semi_expanded_decaps_test",
        "",
        mlkem_decaps_expanded,
    ),
];

fn main() -> ExitCode {
    let folder = std::env::args().nth(1).expect("folder with the vectors");
    let mut names: Vec<_> = std::fs::read_dir(Path::new(&folder))
        .expect("folder")
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    let mut used = vec![0usize; FILES.len()];
    let (mut total, mut failures) = (0, 0);
    for name in names {
        let Some(stem) = name.strip_suffix(".json") else {
            continue;
        };
        let Some(index) = FILES
            .iter()
            .position(|(start, end, _)| stem.starts_with(start) && stem.ends_with(end))
        else {
            continue;
        };
        let run = FILES[index].2;
        let content = std::fs::read(Path::new(&folder).join(&name)).unwrap();
        let file: Value = serde_json::from_slice(&content).expect("json");
        let (mut checked, mut skipped, mut wrong) = (0, 0, 0);
        for group in file["testGroups"].as_array().unwrap() {
            for case in group["tests"].as_array().unwrap() {
                match run(group, case) {
                    None => skipped += 1,
                    Some(accepted) => {
                        checked += 1;
                        if accepted != expected(group, case) {
                            wrong += 1;
                            println!("{stem} tcId {}: accepted={accepted}", case["tcId"]);
                        }
                    }
                }
            }
        }
        println!("{stem}: {checked} checked, {skipped} skipped, {wrong} wrong");
        used[index] += checked;
        total += checked;
        failures += wrong;
    }
    for ((start, end, _), count) in FILES.iter().zip(&used) {
        if *count == 0 && end.is_empty() {
            println!("{start}: no cases");
            failures += 1;
        }
    }
    println!("{total} cases checked, {failures} failures");
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
