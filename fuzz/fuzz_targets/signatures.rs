//! The encodings inside signatures: the DER of ECDSA, the padding of RSA and the hint of ML-DSA.
//!
//! Random bytes are never a valid signature, so a parser that accepts too much would stay unseen.
//! Here the rest is made valid first: a public key is recovered for the integers in the DER, the
//! RSA padding is signed with the private key, and a correct ML-DSA signature is changed. Then rock
//! has to accept exactly one encoding.
#![no_main]

use std::sync::OnceLock;

use ecdsa::RecoveryId;
use libfuzzer_sys::fuzz_target;
use ml_dsa::{B32, ExpandedSigningKey, MlDsa65};
use openssl::ecdsa::EcdsaSig;
use openssl::pkey::Private;
use openssl::rsa::{Padding, Rsa};
use p256::ecdsa::{Signature, VerifyingKey};

const MESSAGE: &[u8] = b"message";
/// DigestInfo of SHA-256 (RFC 8017, section 9.2).
const DIGEST_INFO: [u8; 19] = [
    0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05,
    0x00, 0x04, 0x20,
];

fn ecdsa(der: &[u8]) {
    let digest = rock::sha2::sha256(MESSAGE);
    // OpenSSL reads more encodings than DER allows, which is what is needed here.
    let Ok(parsed) = EcdsaSig::from_der(der) else {
        return;
    };
    let (Ok(r), Ok(s)) = (parsed.r().to_vec_padded(32), parsed.s().to_vec_padded(32)) else {
        return;
    };
    let canonical = parsed.to_der().unwrap();
    let fixed = [r, s].concat();
    let Ok(signature) = Signature::from_slice(&fixed) else {
        return;
    };
    for id in 0..2 {
        let id = RecoveryId::from_byte(id).unwrap();
        let Ok(key) = VerifyingKey::recover_from_prehash(&digest, &signature, id) else {
            continue;
        };
        let key = key.to_encoded_point(false);
        let verify = |algorithm: &rock::ecdsa::VerificationAlgorithm, signature: &[u8]| {
            algorithm.verify(key.as_bytes(), MESSAGE, signature).is_ok()
        };
        assert!(verify(&rock::ecdsa::ECDSA_P256_SHA256_FIXED, &fixed));
        assert!(verify(&rock::ecdsa::ECDSA_P256_SHA256_ASN1, &canonical));
        assert_eq!(
            verify(&rock::ecdsa::ECDSA_P256_SHA256_ASN1, der),
            der == canonical
        );
    }
}

fn rsa(block: &[u8]) {
    static KEY: OnceLock<(Rsa<Private>, rock::rsa::PublicKey)> = OnceLock::new();
    let (private, public) = KEY.get_or_init(|| {
        let key = Rsa::generate(2048).unwrap();
        let public = rock::rsa::PublicKey::from_be_bytes(&key.n().to_vec(), &key.e().to_vec());
        (key, public.unwrap())
    });
    // The fuzzer changes the correct block: each 2 bytes are a position and a value.
    let digest = rock::sha2::sha256(MESSAGE);
    let mut correct = vec![0xff; 256];
    correct[..2].copy_from_slice(&[0, 1]);
    correct[204] = 0;
    correct[205..224].copy_from_slice(&DIGEST_INFO);
    correct[224..].copy_from_slice(&digest);
    let mut changed = correct.clone();
    for change in block.chunks_exact(2) {
        changed[usize::from(change[0])] = change[1];
    }
    let mut signature = vec![0; 256];
    if private
        .private_encrypt(&changed, &mut signature, Padding::NONE)
        .is_err()
    {
        // Not below the modulus.
        return;
    }
    let accepted = public.verify_pkcs1v15(rock::rsa::Digest::Sha256, MESSAGE, &signature);
    assert_eq!(accepted.is_ok(), changed == correct);
    let _ = public.verify_pss(rock::rsa::Digest::Sha256, MESSAGE, &signature);
}

fn mldsa(changes: &[u8]) {
    static SIGNED: OnceLock<(rock::mldsa::PublicKey, Vec<u8>)> = OnceLock::new();
    let (public, correct) = SIGNED.get_or_init(|| {
        let key = ExpandedSigningKey::<MlDsa65>::from_seed(&B32::from([7; 32]));
        let public = key.verifying_key().encode();
        let signature = key.sign_deterministic(MESSAGE, b"").unwrap().encode();
        let public = rock::mldsa::PublicKey::from_bytes(&public[..]).unwrap();
        (public, signature[..].to_vec())
    });
    // Each 3 bytes are a position and a value. Half of the positions are in the hint, the last 61
    // bytes, which has rules about its order and its unused places.
    let hint = correct.len() - 61;
    let mut changed = correct.clone();
    for change in changes.chunks_exact(3) {
        let position = usize::from(u16::from_le_bytes([change[0], change[1]]));
        let at = match position % 2 {
            0 => hint + position / 2 % 61,
            _ => position / 2 % changed.len(),
        };
        changed[at] = change[2];
    }
    let accepted = public.verify(MESSAGE, b"", &changed).is_ok();
    assert_eq!(accepted, changed == *correct);
}

fuzz_target!(|data: &[u8]| {
    match data.split_first() {
        // Rare, because each one takes a private RSA operation.
        Some((0, rest)) => rsa(rest),
        Some((2, rest)) => mldsa(rest),
        Some((_, rest)) => ecdsa(rest),
        None => {}
    }
});
