use std::{vec, vec::Vec};

use num_bigint::BigUint;
use openssl::bn::BigNum;
use openssl::rsa::{Padding, Rsa};

use super::*;

/// Telegram production server key (first entry of the published key list,
/// fingerprint used by MTProto clients), e = 65537.
const TELEGRAM_N_HEX: &str = "\
AEEC36C8FFC109CB099624685B97815415657BD76D8C9C3E398103D7AD16C9BBA6F525ED0412D7AE2C2DE2B44E77D72C\
BF4B7438709A4E646A05C43427C7F184DEBF72947519680E651500890C6832796DD11F772C25FF8F576755AFE055B0A3\
752C696EB7D8DA0D8BE1FAF38C9BDD97CE0A77D3916230C4032167100EDD0F9E7A3A9B602D04367B689536AF0D64B6\
13CCBA7962939D3B57682BEB6DAE5B608130B2E52ACA78BA023CF6CE806B1DC49C72CF928A7199D22E3D7AC84E47BC\
9427D0236945D10DBD15177BAB413FBF0EDFDA09F014C7A7DA088DDE9759702CA760AF2B8E4E97CC055C617BD74C3D\
97008635B98DC4D621B4891DA9FB0473047927";

fn telegram_n() -> Vec<u8> {
    BigUint::parse_bytes(TELEGRAM_N_HEX.as_bytes(), 16)
        .unwrap()
        .to_bytes_be()
}

fn telegram_key() -> PublicKey {
    PublicKey::from_be_bytes(&telegram_n(), &[0x01, 0x00, 0x01]).unwrap()
}

/// Deterministic block below the modulus: leading 0x00 like MTProto's
/// `0x00 || RSA_PAD` layout, then a counter pattern.
fn fixed_block() -> [u8; 256] {
    let mut block = [0u8; 256];
    for (index, byte) in block.iter_mut().enumerate().skip(1) {
        *byte = (index as u8).wrapping_mul(37).wrapping_add(11);
    }
    block
}

fn openssl_encrypt(n: &[u8], e: u64, block: &[u8]) -> Vec<u8> {
    let rsa = Rsa::from_public_components(
        BigNum::from_slice(n).unwrap(),
        BigNum::from_slice(&e.to_be_bytes()).unwrap(),
    )
    .unwrap();
    let mut out = vec![0u8; rsa.size() as usize];
    let len = rsa.public_encrypt(block, &mut out, Padding::NONE).unwrap();
    out.truncate(len);
    out
}

#[test]
fn telegram_key_fixed_block_matches_num_bigint_and_openssl() {
    let key = telegram_key();
    let block = fixed_block();
    let c = key.encrypt_raw(&block).unwrap();

    let n = telegram_n();
    let expected = BigUint::from_bytes_be(&block)
        .modpow(&BigUint::from(65537u32), &BigUint::from_bytes_be(&n));
    assert_eq!(BigUint::from_bytes_be(&c), expected);
    assert_eq!(c.to_vec(), openssl_encrypt(&n, 65537, &block));
}

#[test]
fn random_blocks_match_openssl() {
    let key = telegram_key();
    let n = telegram_n();
    let mut rng = crate::bignum::tests::TestRng::new(0x5a);
    for _ in 0..64 {
        let mut block = [0u8; 256];
        rng.fill(&mut block);
        // Keep the block below n, as MTProto does with its retry loop.
        block[0] &= 0x7f;
        assert_eq!(
            key.encrypt_raw(&block).unwrap().to_vec(),
            openssl_encrypt(&n, 65537, &block)
        );
    }
}

#[test]
fn edge_messages() {
    let key = telegram_key();
    let n = telegram_n();
    // 0 and 1 are fixed points of x^e.
    assert_eq!(key.encrypt_raw(&[0u8; 256]).unwrap(), [0u8; 256]);
    let mut one = [0u8; 256];
    one[255] = 1;
    assert_eq!(key.encrypt_raw(&one).unwrap(), one);
    // n - 1 = -1 and e is odd, so (n-1)^e = n-1.
    let mut n_minus_1 = [0u8; 256];
    n_minus_1.copy_from_slice(&n);
    n_minus_1[255] -= 1;
    assert_eq!(key.encrypt_raw(&n_minus_1).unwrap(), n_minus_1);
}

#[test]
fn other_exponents_match_openssl() {
    let n = telegram_n();
    for e in [3u64, 17, MAX_PUBLIC_EXPONENT] {
        let key = PublicKey::from_be_bytes(&n, &e.to_be_bytes()).unwrap();
        assert_eq!(key.exponent(), e);
        let block = fixed_block();
        assert_eq!(
            key.encrypt_raw(&block).unwrap().to_vec(),
            openssl_encrypt(&n, e, &block)
        );
    }
}

#[test]
fn rejects_out_of_range_and_wrong_length_blocks() {
    let key = telegram_key();
    let n = telegram_n();
    let mut equal = [0u8; 256];
    equal.copy_from_slice(&n);
    assert_eq!(key.encrypt_raw(&equal), Err(Error::MessageOutOfRange));
    assert_eq!(key.encrypt_raw(&[0xff; 256]), Err(Error::MessageOutOfRange));
    // A 255-byte block is a length error, not silently left-padded: the
    // MTProto caller must build the full 256-byte block itself.
    assert_eq!(
        key.encrypt_raw(&[0u8; 255]),
        Err(Error::InvalidMessageLength { got: 255 })
    );
    assert_eq!(
        key.encrypt_raw(&[0u8; 257]),
        Err(Error::InvalidMessageLength { got: 257 })
    );
}

#[test]
fn rejects_bad_keys() {
    let n = telegram_n();
    let e = [0x01, 0x00, 0x01];
    // A DER-style leading sign byte is accepted.
    let mut signed = vec![0u8];
    signed.extend_from_slice(&n);
    assert!(PublicKey::from_be_bytes(&signed, &e).is_ok());

    assert_eq!(
        PublicKey::from_be_bytes(&n[1..], &e).unwrap_err(),
        Error::InvalidModulusSize { bits: 2040 }
    );
    let mut small_top = n.clone();
    small_top[0] = 0x01;
    assert_eq!(
        PublicKey::from_be_bytes(&small_top, &e).unwrap_err(),
        Error::InvalidModulusSize { bits: 2041 }
    );
    let mut longer = n.clone();
    longer.push(0x01);
    assert!(matches!(
        PublicKey::from_be_bytes(&longer, &e),
        Err(Error::InvalidModulusSize { .. })
    ));
    assert_eq!(
        PublicKey::from_be_bytes(&[], &e).unwrap_err(),
        Error::InvalidModulusSize { bits: 0 }
    );
    let mut even = n.clone();
    even[255] &= 0xfe;
    assert_eq!(
        PublicKey::from_be_bytes(&even, &e).unwrap_err(),
        Error::ModulusEven
    );
    for bad_e in [
        &[][..],
        &[1][..],
        &[2][..],
        &[0x01, 0x00, 0x00][..],
        &(MAX_PUBLIC_EXPONENT + 2).to_be_bytes()[..],
        &[1, 0, 0, 0, 0, 0, 0, 0, 1][..],
    ] {
        assert_eq!(
            PublicKey::from_be_bytes(&n, bad_e).unwrap_err(),
            Error::InvalidExponent
        );
    }
}
