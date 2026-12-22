//! Constant-time check of the compiled code under Valgrind's memcheck.
//!
//! Secrets are marked as undefined memory, so memcheck reports every conditional jump and every
//! memory address that depends on them, in the machine code that really runs. Linux only:
//!
//! `cargo build --release --example ct_memcheck && valgrind target/release/examples/ct_memcheck`
//!
//! Without Valgrind the program only runs the operations.

use std::hint::black_box;

use rock::aead::{aes_gcm, chacha20poly1305 as aead};
use rock::aes::Aes256;
use rock::sha2::Sha256;
use rock::{dh, ecdh, ecdsa, ed25519, hkdf, hmac, mlkem, x25519};

/// Valgrind's client request: a sequence of instructions without effect on a real processor.
#[allow(unused_variables)]
fn request(code: u64, address: *const u8, len: usize) -> u64 {
    let arguments = [code, address as u64, len as u64, 0, 0, 0];
    #[allow(unused_mut)]
    let mut result = 0u64;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    // SAFETY: the rotations add up to 128 bits and the exchange is of a register with itself.
    // Under Valgrind the request reads `arguments` and changes only its own shadow memory.
    unsafe {
        std::arch::asm!(
            "rol rdi, 3", "rol rdi, 13", "rol rdi, 61", "rol rdi, 51", "xchg rbx, rbx",
            in("rax") arguments.as_ptr(), inout("rdx") result, out("rdi") _,
        );
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    // SAFETY: as above.
    unsafe {
        std::arch::asm!(
            "ror x12, x12, #3", "ror x12, x12, #13", "ror x12, x12, #51", "ror x12, x12, #61",
            "orr x10, x10, x10",
            in("x4") arguments.as_ptr(), inout("x3") result, out("x12") _,
        );
    }
    result
}

fn hide<T: ?Sized>(value: &T) {
    request(0x4d43_0001, (value as *const T).cast(), size_of_val(value));
}

fn reveal<T: ?Sized>(value: &T) {
    request(0x4d43_0002, (value as *const T).cast(), size_of_val(value));
}

fn errors() -> u64 {
    request(0x1201, std::ptr::null(), 0)
}

/// Runs one operation on `N` secret bytes and prints how many times it was reported.
fn check<const N: usize, T>(name: &str, value: u8, operation: impl Fn(&[u8; N]) -> T) {
    let secret = black_box([value; N]);
    let before = errors();
    hide(&secret);
    let result = operation(&secret);
    reveal(&result);
    let found = errors() - before;
    println!("{name}: {found}");
}

fn main() {
    // The check itself must work: a branch on a secret has to be reported.
    check("self-test", 1, |s: &[u8; 1]| {
        if black_box(s[0]) == 1 {
            println!("branch taken");
        }
    });

    check("constant_time_eq", 3, |s: &[u8; 32]| {
        rock::constant_time_eq(s, black_box(&[3; 32]))
    });
    check("p256 agree", 0x42, |s| {
        let peer = ecdh::p256::PrivateKey::from_bytes(&[0x77; 32]).unwrap();
        let shared = ecdh::p256::PrivateKey::from_bytes(s)
            .unwrap()
            .agree(&peer.public_key());
        *shared.as_bytes()
    });
    check("p256 public", 0x42, |s| {
        ecdh::p256::PrivateKey::from_bytes(s).unwrap().public_key()
    });
    check("p384 agree", 0x42, |s| {
        let peer = ecdh::p384::PrivateKey::from_bytes(&[0x77; 48]).unwrap();
        let shared = ecdh::p384::PrivateKey::from_bytes(s)
            .unwrap()
            .agree(&peer.public_key());
        *shared.as_bytes()
    });
    check("p384 public", 0x42, |s| {
        ecdh::p384::PrivateKey::from_bytes(s).unwrap().public_key()
    });
    check("p256 sign", 0x42, |s: &[u8; 32]| {
        let algorithm = &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING;
        ecdsa::SigningKey::from_private_key(algorithm, s)
            .unwrap()
            .sign(b"message")
    });
    check("p384 sign", 0x42, |s: &[u8; 48]| {
        let algorithm = &ecdsa::ECDSA_P384_SHA384_FIXED_SIGNING;
        ecdsa::SigningKey::from_private_key(algorithm, s)
            .unwrap()
            .sign(b"message")
    });
    check("x25519 agree", 0x42, |s| {
        let peer = x25519::PrivateKey::from_bytes([0x77; 32]).public_key();
        x25519::PrivateKey::from_bytes(*s)
            .agree(&peer)
            .map(|shared| *shared.as_bytes())
    });
    check("x25519 public", 0x42, |s| {
        x25519::PrivateKey::from_bytes(*s).public_key()
    });
    check("ed25519 sign", 0x42, |s| {
        ed25519::SigningKey::from_seed(s).sign(b"message")
    });
    check("mlkem generate", 0x42, |s| {
        let (dk, ek) = mlkem::generate(s);
        (*dk.as_bytes(), *ek.as_bytes())
    });
    let (dk, ek) = mlkem::generate(&[0x42; 64]);
    check("mlkem encapsulate", 0x42, |s| {
        let (ciphertext, shared) = ek.encapsulate(s);
        (ciphertext, *shared.as_bytes())
    });
    let ciphertext = ek.encapsulate(&[0x24; 32]).0;
    let dk_bytes: [u8; mlkem::DECAPSULATION_KEY_LEN] = *dk.as_bytes();
    let secret = black_box(dk_bytes);
    let before = errors();
    // The encapsulation key and its hash in the middle of the key are public.
    hide(&secret[..1152]);
    hide(&secret[mlkem::DECAPSULATION_KEY_LEN - 32..]);
    let shared = mlkem::DecapsulationKey::from_bytes(&secret)
        .unwrap()
        .decapsulate(&ciphertext);
    reveal(&shared);
    println!("mlkem decapsulate: {}", errors() - before);
    black_box(shared.is_ok());
    let group = dh::Group::telegram(3).unwrap();
    let peer = group
        .public_value(&dh::PrivateExponent::from_bytes([0x77; 256]))
        .unwrap();
    check("dh public", 0x42, |s| {
        group.public_value(&dh::PrivateExponent::from_bytes(*s))
    });
    check("dh agree", 0x42, |s| {
        group
            .agree(&dh::PrivateExponent::from_bytes(*s), &peer)
            .map(|shared| *shared.as_bytes())
    });
    check("hmac sign", 0x42, |s: &[u8; 32]| {
        hmac::sign(&hmac::Key::<Sha256>::new(s), b"message")
    });
    check("hmac verify", 0x42, |s: &[u8; 32]| {
        hmac::verify(&hmac::Key::<Sha256>::new(s), b"message", &[0; 32])
    });
    check("hkdf", 0x42, |s: &[u8; 32]| {
        let mut out = [0u8; 64];
        let result = hkdf::extract::<Sha256>(b"salt", s).expand(&[b"info"], &mut out);
        (out, result)
    });
    check("aes256 block", 0x42, |s| {
        let cipher = Aes256::new(s);
        let mut block = [7u8; 16];
        cipher.encrypt_block(&mut block);
        cipher.decrypt_block(&mut block);
        block
    });
    check("aes256gcm", 0x42, |s| {
        let key = aes_gcm::Aes256Gcm::new(s);
        let mut data = [7u8; 100];
        let tag = key.seal_in_place_detached(&[1; 12], b"aad", &mut data);
        let opened = key.open_in_place_detached(&[1; 12], b"aad", &mut data, &tag.unwrap());
        (data, opened)
    });
    check("chacha20poly1305", 0x42, |s| {
        let key = aead::Key::new(*s);
        let nonce = aead::Nonce::new([1; 12]);
        let mut data = [7u8; 300];
        let tag = key.seal_in_place_detached(nonce, b"aad", &mut data);
        let opened = key.open_in_place_detached(nonce, b"aad", &mut data, &tag.unwrap());
        (data, opened)
    });
}
