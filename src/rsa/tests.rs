//! RSA verification against signatures made by aws-lc (independent implementation) for
//! 2048/3072/4096-bit keys, every digest, both paddings; plus rejection of tampered inputs and
//! cross-padding confusion.

use std::vec;
use std::vec::Vec;

use super::*;

/// (n, e) from a DER `RSAPublicKey` (SEQUENCE { INTEGER n, INTEGER e }).
fn parse_rsa_public_key(der: &[u8]) -> (Vec<u8>, Vec<u8>) {
    fn read(der: &[u8], at: &mut usize) -> (u8, Vec<u8>) {
        let tag = der[*at];
        *at += 1;
        let mut len = usize::from(der[*at]);
        *at += 1;
        if len & 0x80 != 0 {
            let count = len & 0x7f;
            len = 0;
            for _ in 0..count {
                len = (len << 8) | usize::from(der[*at]);
                *at += 1;
            }
        }
        let value = der[*at..*at + len].to_vec();
        *at += len;
        (tag, value)
    }
    let mut at = 0;
    let (tag, sequence) = read(der, &mut at);
    assert_eq!(tag, 0x30);
    let mut inner = 0;
    let (tag, n) = read(&sequence, &mut inner);
    assert_eq!(tag, 0x02);
    let (tag, e) = read(&sequence, &mut inner);
    assert_eq!(tag, 0x02);
    (n, e)
}

#[test]
fn verifies_aws_lc_signatures() {
    use aws_lc_rs::rand::SystemRandom;
    use aws_lc_rs::rsa::{KeyPair, KeySize};
    use aws_lc_rs::signature::{
        KeyPair as _, RSA_PKCS1_SHA256, RSA_PKCS1_SHA384, RSA_PKCS1_SHA512, RSA_PSS_SHA256,
        RSA_PSS_SHA384, RSA_PSS_SHA512,
    };

    let rng = SystemRandom::new();
    let message = b"TLS 1.3, server CertificateVerify\x00 rock rsa test";
    for size in [KeySize::Rsa2048, KeySize::Rsa3072, KeySize::Rsa4096] {
        let pair = KeyPair::generate(size).expect("aws-lc generates the key");
        let (n, e) = parse_rsa_public_key(pair.public_key().as_ref());
        let key = PublicKey::from_be_bytes(&n, &e).expect("valid key");
        assert!(matches!(key.bits(), 2048 | 3072 | 4096));
        let schemes: [(&'static dyn aws_lc_rs::signature::RsaEncoding, Digest, bool); 6] = [
            (&RSA_PKCS1_SHA256, Digest::Sha256, false),
            (&RSA_PKCS1_SHA384, Digest::Sha384, false),
            (&RSA_PKCS1_SHA512, Digest::Sha512, false),
            (&RSA_PSS_SHA256, Digest::Sha256, true),
            (&RSA_PSS_SHA384, Digest::Sha384, true),
            (&RSA_PSS_SHA512, Digest::Sha512, true),
        ];
        for (encoding, digest, pss) in schemes {
            let mut signature = vec![0u8; pair.public_modulus_len()];
            pair.sign(encoding, &rng, message, &mut signature)
                .expect("aws-lc signs");
            let verify = |message: &[u8], signature: &[u8]| {
                if pss {
                    key.verify_pss(digest, message, signature)
                } else {
                    key.verify_pkcs1v15(digest, message, signature)
                }
            };
            assert_eq!(verify(message, &signature), Ok(()), "{digest:?} pss={pss}");
            assert!(verify(b"another message", &signature).is_err());
            let mut tampered = signature.clone();
            tampered[signature.len() / 2] ^= 1;
            assert!(verify(message, &tampered).is_err());
            assert!(verify(message, &signature[1..]).is_err());
            // The other padding never accepts it.
            let confused = if pss {
                key.verify_pkcs1v15(digest, message, &signature)
            } else {
                key.verify_pss(digest, message, &signature)
            };
            assert!(confused.is_err());
        }
    }
}

#[test]
fn rejects_bad_keys() {
    let mut n = vec![0xffu8; 256];
    assert_eq!(PublicKey::from_be_bytes(&n, &[1, 0, 1]).map(|_| ()), Ok(()));
    n[255] = 0xfe;
    assert_eq!(
        PublicKey::from_be_bytes(&n, &[1, 0, 1]).unwrap_err(),
        Error::InvalidModulus
    );
    assert_eq!(
        PublicKey::from_be_bytes(&[0xff; 128], &[1, 0, 1]).unwrap_err(),
        Error::InvalidModulus
    );
    assert_eq!(
        PublicKey::from_be_bytes(&[0xff; 513], &[1, 0, 1]).unwrap_err(),
        Error::InvalidModulus
    );
    assert_eq!(
        PublicKey::from_be_bytes(&[0xff; 256], &[2]).unwrap_err(),
        Error::InvalidExponent
    );
}
