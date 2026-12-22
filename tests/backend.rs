#![cfg(all(
    feature = "asm",
    not(any(feature = "portable", feature = "std")),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]

use rock::backend::{Backend, ConfigureError, configure};
use rock::{aes, poly1305, sha2};

#[test]
fn portable_dispatch_matches_reference_primitives() {
    // This test binary has its own global policy. Select portable before doing
    // any cryptography, leaving the unit-test binary's auto dispatch intact.
    configure(Backend::Portable).unwrap();
    assert!(!aes::Aes128::new(&[0x42; 16]).is_hardware_accelerated());
    assert_eq!(
        sha2::sha256(b"abc").as_slice(),
        ring::digest::digest(&ring::digest::SHA256, b"abc").as_ref()
    );
    assert_eq!(
        sha2::sha512(b"abc").as_slice(),
        ring::digest::digest(&ring::digest::SHA512, b"abc").as_ref()
    );

    // Large enough to enter vector dispatch if it were enabled.
    let mut buffer = [0x42; 4096];
    let mut expected = buffer;
    let mut cipher = <chacha20::ChaCha20 as chacha20::cipher::KeyIvInit>::new(
        &[0x42; 32].into(),
        &[0x24; 12].into(),
    );
    chacha20::cipher::StreamCipher::apply_keystream(&mut cipher, &mut expected);
    rock::chacha20::apply_keystream([0x42; 32], [0x24; 12], 0, &mut buffer).unwrap();
    assert_eq!(buffer, expected);

    let mut streaming = poly1305::Context::new([0x42; 32]);
    streaming.update(&buffer);
    assert_eq!(
        poly1305::sign([0x42; 32], &buffer).as_bytes(),
        streaming.finish().as_bytes()
    );
    assert_eq!(
        configure(Backend::Baseline),
        Err(ConfigureError::AlreadyConfigured)
    );
}
