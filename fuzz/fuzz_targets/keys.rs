//! Everything that is read from the other side: public keys, ciphertexts, signatures.
#![no_main]

use libfuzzer_sys::fuzz_target;
use openssl::bn::BigNumContext;
use openssl::ec::{EcGroup, EcPoint};
use openssl::nid::Nid;

fn on_curve(curve: Nid, point: &[u8]) -> bool {
    let group = EcGroup::from_curve_name(curve).unwrap();
    let mut context = BigNumContext::new().unwrap();
    // OpenSSL checks the equation while decoding.
    EcPoint::from_bytes(&group, point, &mut context).is_ok()
}

fuzz_target!(|data: &[u8]| {
    let Some((&kind, data)) = data.split_first() else {
        return;
    };
    match kind % 8 {
        0 => {
            let ours = rock::ecdh::p256::PublicKey::from_sec1(data).is_ok();
            // Only the uncompressed form is supported.
            let uncompressed = data.len() == 65 && data[0] == 4;
            assert_eq!(ours, uncompressed && on_curve(Nid::X9_62_PRIME256V1, data));
        }
        1 => {
            let ours = rock::ecdh::p384::PublicKey::from_sec1(data).is_ok();
            let uncompressed = data.len() == 97 && data[0] == 4;
            assert_eq!(ours, uncompressed && on_curve(Nid::SECP384R1, data));
        }
        2 => {
            // A modulus and an exponent of any length, and a signature of the right one.
            let split = data.len().min(256);
            let (modulus, exponent) = data.split_at(split);
            if let Ok(key) = rock::rsa::PublicKey::from_be_bytes(modulus, exponent) {
                let digest = rock::rsa::Digest::Sha256;
                assert!(key.verify_pkcs1v15(digest, b"message", modulus).is_err());
                let _ = key.verify_pss(digest, b"message", &[1; 256]);
            }
        }
        3 => {
            if let Ok(key) = rock::mlkem::EncapsulationKey::from_bytes(data) {
                assert_eq!(key.as_bytes()[..], *data);
                key.encapsulate(&[7; 32]);
            }
        }
        4 => {
            let (key, _) = rock::mlkem::generate(&[7; 64]);
            assert_eq!(key.decapsulate(data).is_ok(), data.len() == 1088);
        }
        5 => {
            if data.len() >= 96 {
                let (key, rest) = data.split_at(32);
                let (signature, message) = rest.split_at(64);
                let _ = rock::ed25519::verify(key, message, signature);
            }
            let _ = rock::ed25519::verify(data, b"message", data);
        }
        6 => {
            // A key, then a signature; the message is fixed.
            if let Some((key, signature)) = data.split_at_checked(rock::mldsa::PUBLIC_KEY_LEN) {
                let key = rock::mldsa::PublicKey::from_bytes(key).unwrap();
                let _ = key.verify(b"message", b"", signature);
            }
        }
        _ => {
            for algorithm in [
                &rock::ecdsa::ECDSA_P256_SHA256_ASN1,
                &rock::ecdsa::ECDSA_P256_SHA256_FIXED,
                &rock::ecdsa::ECDSA_P384_SHA384_ASN1,
                &rock::ecdsa::ECDSA_P384_SHA384_FIXED,
            ] {
                assert!(algorithm.verify(data, b"message", data).is_err());
            }
        }
    }
});
