use std::vec;

use super::{Md5, md5};
use crate::test_util::{TestRng, hex};

#[test]
fn rfc_1321_test_suite() {
    // RFC 1321, appendix A.5.
    for (message, digest) in [
        ("", "d41d8cd98f00b204e9800998ecf8427e"),
        ("a", "0cc175b9c0f1b6a831c399e269772661"),
        ("abc", "900150983cd24fb0d6963f7d28e17f72"),
        ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
        (
            "abcdefghijklmnopqrstuvwxyz",
            "c3fcd3d76192e4007dfb496cca67e13b",
        ),
        (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            "d174ab98d277d9f5a5611c2c9f419d9f",
        ),
        (
            "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
            "57edf4a22be3c955ac49da2e2107b67a",
        ),
    ] {
        assert_eq!(md5(message.as_bytes()).to_vec(), hex(digest), "{message}");
    }
}

/// Every length around the padding borders, in random pieces, against OpenSSL.
#[test]
fn matches_openssl_for_every_length_and_split() {
    let mut rng = TestRng::new(1);
    for len in 0..300 {
        let mut data = vec![0; len];
        data.fill_with(|| rng.next_u64() as u8);
        let expected = openssl::hash::hash(openssl::hash::MessageDigest::md5(), &data).unwrap();
        let mut hasher = Md5::new();
        let mut rest = &data[..];
        while !rest.is_empty() {
            let (part, after) = rest.split_at(1 + rng.next_u64() as usize % rest.len());
            hasher.update(part);
            rest = after;
        }
        assert_eq!(hasher.finish()[..], expected[..], "{len}");
    }
}
