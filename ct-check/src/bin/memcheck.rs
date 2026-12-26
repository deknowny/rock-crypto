//! Constant-time check of the compiled code under Valgrind's memcheck.
//!
//! Secrets are marked as undefined memory, so memcheck reports every conditional jump and every
//! memory address that depends on them, in the machine code that really runs. Linux only:
//!
//! ```sh
//! cargo build --release --bin memcheck
//! valgrind --suppressions=public-values.supp target/release/memcheck
//! ```
//!
//! With the argument `kernels` only ChaCha20, Poly1305 and modular powers are checked.
//!
//! Some outcomes are public by design: a key is out of range, a tag is wrong, a shared secret is
//! zero. Each operation states how many such jumps it makes, and any other number is a failure: a
//! tag comparison that is one jump must not become a chain of them.

use std::hint::black_box;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use rock::aead::{aes_gcm, chacha20poly1305 as aead, xchacha20poly1305 as xaead};
use rock::aes::{Aes256, modes};
use rock::sha2::{Sha256, Sha384, Sha512};
use rock::{
    blake3, chacha20, dh, ecdh, ecdsa, ed25519, hkdf, hmac, mlkem, poly1305, rsa_raw, srp, x25519,
};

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

static FAILED: AtomicBool = AtomicBool::new(false);

/// Runs one operation on `N` secret bytes; `public` is its number of jumps on public outcomes.
fn check<const N: usize, T>(name: &str, public: u64, operation: impl FnMut(&[u8; N]) -> T) {
    check_between(name, public..=public, operation);
}

/// [`check`] when the number of public jumps depends on the compiler.
fn check_between<const N: usize, T>(
    name: &str,
    public: std::ops::RangeInclusive<u64>,
    mut operation: impl FnMut(&[u8; N]) -> T,
) {
    if skipped(name) {
        return;
    }
    let secret = black_box([0x42; N]);
    let before = errors();
    hide(&secret);
    let result = operation(&secret);
    reveal(&result);
    judge_between(name, public, errors() - before);
}

fn skipped(name: &str) -> bool {
    let only_kernels = std::env::args()
        .nth(1)
        .is_some_and(|only| only == "kernels");
    only_kernels
        && !["chacha", "poly1305", "dh ", "srp ", "rsa_raw "]
            .iter()
            .any(|part| name.contains(part))
}

fn judge(name: &str, public: u64, found: u64) {
    judge_between(name, public..=public, found);
}

fn judge_between(name: &str, public: std::ops::RangeInclusive<u64>, found: u64) {
    let good = public.contains(&found);
    let verdict = if good { "ok" } else { "FAILED" };
    let (least, most) = (public.start(), public.end());
    if least == most {
        println!("{name}: {found} reported, {least} expected: {verdict}");
    } else {
        println!("{name}: {found} reported, {least} to {most} expected: {verdict}");
    }
    if !good {
        FAILED.store(true, Ordering::Relaxed);
    }
}

/// The hashes that `srp` leaves to its caller. One round of PBKDF2 instead of 100,000: the rounds
/// are the same code again, and Valgrind is slow.
struct SrpHashes;

impl srp::SrpHash for SrpHashes {
    fn sha256(&self, parts: &[&[u8]]) -> [u8; 32] {
        let mut hash = Sha256::new();
        for part in parts {
            hash.update(part);
        }
        let out = hash.finish();
        if let [a, b] = parts
            && a.len() == srp::PRIME_LEN
            && b.len() == srp::PRIME_LEN
        {
            // u = H(A | B): both values go over the network. Only A comes from a secret, and
            // H(p | g) has the same shape and is public anyway.
            reveal(&out);
        }
        out
    }

    fn pbkdf2_hmac_sha512(&self, password: &[u8], salt: &[u8], _: u32, out: &mut [u8; 64]) {
        let mut context = hmac::Context::with_key(&hmac::Key::<Sha512>::new(password));
        context.update(salt);
        context.update(&[0, 0, 0, 1]);
        out.copy_from_slice(context.finish().as_bytes());
    }
}

fn main() -> ExitCode {
    if request(0x1001, std::ptr::null(), 0) == 0 {
        eprintln!("run this program under valgrind");
        return ExitCode::FAILURE;
    }
    // Valgrind emulates only some instructions, and the kernels that need others are not checked.
    #[cfg(target_arch = "x86_64")]
    println!(
        "seen by the library: aes {}, pclmulqdq {}, ssse3 {}, avx2 {}, sha {}, bmi1 {}, bmi2 {}",
        std::arch::is_x86_feature_detected!("aes"),
        std::arch::is_x86_feature_detected!("pclmulqdq"),
        std::arch::is_x86_feature_detected!("ssse3"),
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("sha"),
        std::arch::is_x86_feature_detected!("bmi1"),
        std::arch::is_x86_feature_detected!("bmi2"),
    );
    #[cfg(target_arch = "aarch64")]
    println!(
        "seen by the library: aes {}, sha2 {}, sha3 {}",
        std::arch::is_aarch64_feature_detected!("aes"),
        std::arch::is_aarch64_feature_detected!("sha2"),
        std::arch::is_aarch64_feature_detected!("sha3"),
    );
    // The check itself must work: a branch on a secret has to be reported.
    check("self-test", 1, |s: &[u8; 1]| {
        if black_box(s[0]) == 0x42 {
            println!("branch taken");
        }
    });

    check("constant_time_eq", 0, |s: &[u8; 32]| {
        rock::constant_time_eq(s, black_box(&[0x42; 32]))
    });
    check("p256 agree", 1, |s| {
        let peer = ecdh::p256::PrivateKey::from_bytes(&[0x77; 32]).unwrap();
        let shared = ecdh::p256::PrivateKey::from_bytes(s)
            .unwrap()
            .agree(&peer.public_key());
        *shared.as_bytes()
    });
    check("p256 public", 1, |s| {
        ecdh::p256::PrivateKey::from_bytes(s).unwrap().public_key()
    });
    check("p384 agree", 1, |s| {
        let peer = ecdh::p384::PrivateKey::from_bytes(&[0x77; 48]).unwrap();
        let shared = ecdh::p384::PrivateKey::from_bytes(s)
            .unwrap()
            .agree(&peer.public_key());
        *shared.as_bytes()
    });
    check("p384 public", 1, |s| {
        ecdh::p384::PrivateKey::from_bytes(s).unwrap().public_key()
    });
    check("p256 sign", 4, |s: &[u8; 32]| {
        let algorithm = &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING;
        ecdsa::SigningKey::from_private_key(algorithm, s)
            .unwrap()
            .sign(b"message")
    });
    check("p384 sign", 4, |s: &[u8; 48]| {
        let algorithm = &ecdsa::ECDSA_P384_SHA384_FIXED_SIGNING;
        ecdsa::SigningKey::from_private_key(algorithm, s)
            .unwrap()
            .sign(b"message")
    });
    check("x25519 agree", 1, |s| {
        let peer = x25519::PrivateKey::from_bytes([0x77; 32]).public_key();
        x25519::PrivateKey::from_bytes(*s)
            .agree(&peer)
            .map(|shared| *shared.as_bytes())
    });
    check("x25519 public", 0, |s| {
        x25519::PrivateKey::from_bytes(*s).public_key()
    });
    check("ed25519 sign", 0, |s| {
        ed25519::SigningKey::from_seed(s).sign(b"message")
    });
    check("mlkem generate", 0, |s| {
        let (dk, ek) = mlkem::generate(s);
        (*dk.as_bytes(), *ek.as_bytes())
    });
    let (dk, ek) = mlkem::generate(&[0x42; 64]);
    check("mlkem encapsulate", 0, |s| {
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
    judge("mlkem decapsulate", 0, errors() - before);
    black_box(shared.is_ok());
    let group = dh::Group::telegram(3).unwrap();
    let peer = group
        .public_value(&dh::PrivateExponent::from_bytes([0x77; 256]))
        .unwrap();
    check("dh public", 1, |s| {
        group.public_value(&dh::PrivateExponent::from_bytes(*s))
    });
    check("dh agree", 0, |s| {
        group
            .agree(&dh::PrivateExponent::from_bytes(*s), &peer)
            .map(|shared| *shared.as_bytes())
    });
    let srp_group = srp::Group::from_dh_group(&group);
    // Six jumps, each on an outcome that ends the login or cannot happen: a = 0, A = 0,
    // B = k v, and three times whether a value is below p, which it is by construction. At level 1 two of
    // these last outcomes are returned to the caller, which asks again.
    check_between("srp proof", 6..=8, |s: &[u8; 272]| {
        let (a, password) = s.split_at(256);
        let a = dh::PrivateExponent::from_bytes(a.try_into().unwrap());
        srp::compute_proof(
            &SrpHashes,
            &srp_group,
            password,
            b"salt 1",
            b"salt 2",
            &[0x11; 256],
            &a,
        )
    });
    check("srp verifier", 0, |s: &[u8; 16]| {
        srp::password_verifier(&SrpHashes, &srp_group, s, b"salt 1", b"salt 2")
    });
    let rsa_key = rsa_raw::PublicKey::from_be_bytes(&dh::TELEGRAM_PRIME, &[1, 0, 1]).unwrap();
    // The block is secret; whether it is below the modulus is not.
    check("rsa_raw encrypt", 1, |s: &[u8; 256]| rsa_key.encrypt_raw(s));
    check("hmac sign", 0, |s: &[u8; 32]| {
        hmac::sign(&hmac::Key::<Sha256>::new(s), b"message")
    });
    check("hmac verify", 0, |s: &[u8; 32]| {
        hmac::verify(&hmac::Key::<Sha256>::new(s), b"message", &[0; 32])
    });
    check("hmac of the other hashes", 0, |s: &[u8; 200]| {
        // A key longer than a block is hashed first.
        let mut tag = [0u8; 48];
        tag.copy_from_slice(hmac::sign(&hmac::Key::<Sha384>::new(s), b"message").as_bytes());
        let blake = {
            let mut hash = blake3::Blake3::new_keyed(s[..32].try_into().unwrap());
            hash.update(s);
            hash.finish()
        };
        let mut derived = [0u8; 100];
        blake3::derive_key("context", s, &mut derived);
        (tag, rock::sha1::hmac_sha1(s, b"message"), blake, derived)
    });
    check("hkdf", 0, |s: &[u8; 32]| {
        let mut out = [0u8; 64];
        let result = hkdf::extract::<Sha256>(b"salt", s).expand(&[b"info"], &mut out);
        (out, result)
    });
    check("aes256 block", 0, |s| {
        let cipher = Aes256::new(s);
        let mut block = [7u8; 16];
        cipher.encrypt_block(&mut block);
        cipher.decrypt_block(&mut block);
        block
    });
    check("aes256gcm", 1, |s| {
        let key = aes_gcm::Aes256Gcm::new(s);
        // Long enough for every wide loop, and with a tail.
        let mut data = [7u8; 700];
        let tag = key.seal_in_place_detached(&[1; 12], &[3; 300], &mut data);
        let opened = key.open_in_place_detached(&[1; 12], &[3; 300], &mut data, &tag.unwrap());
        (data, opened)
    });
    check("aes256 modes", 0, |s| {
        let cipher = Aes256::new(s);
        let mut data = [7u8; 688];
        modes::Ctr::new(&cipher, &[1; 16]).apply_keystream(&mut data);
        let results = [
            modes::ige_encrypt(&cipher, &[2; 32], &mut data).is_ok(),
            modes::ige_decrypt(&cipher, &[2; 32], &mut data).is_ok(),
            modes::cbc_encrypt(&cipher, &mut [3; 16], &mut data).is_ok(),
            modes::cbc_decrypt(&cipher, &mut [3; 16], &mut data).is_ok(),
        ];
        (data, results)
    });
    check("aes256 ctr", 0, |s| {
        let cipher = Aes256::new(s);
        let mut data = [7u8; 700];
        // Every kernel and every kind of rest, from the start and from the middle of a block.
        for len in [1, 16, 40, 64, 100, 256, 600, 700] {
            modes::Ctr::new(&cipher, &[1; 16]).apply_keystream(&mut data[..len]);
            modes::Ctr::new_at(&cipher, &[0xff; 16], 5).apply_keystream(&mut data[..len]);
        }
        data
    });
    check("aes256 ige with sha256", 0, |s| {
        let cipher = Aes256::new(s);
        let mut data = [7u8; 688];
        let mut hash = Sha256::new();
        hash.update(&s[..]);
        let result = modes::ige_decrypt_sha256(&cipher, &[2; 32], &mut data, &mut hash).is_ok();
        (data, hash.finish(), result)
    });
    check("hashes", 0, |s: &[u8; 700]| {
        (
            rock::sha1::digest(s),
            rock::sha2::sha256(s),
            rock::sha2::sha512(s),
            rock::sha3::sha3_256(s),
        )
    });
    // Every way through the kernels: one block, the rows of x86_64 and the length after them, whole
    // groups, and what is left of one. The message is secret as well.
    for len in [0, 16, 64, 65, 200, 256, 257, 320, 321, 577, 1100, 1500] {
        let nonce = aead::Nonce::new([1; 12]);
        let mut tag = aead::Tag::new([0; 16]);
        let mut sealed = [0; 1500];
        check(
            &format!("chacha20poly1305 seal {len}"),
            0,
            |s: &[u8; 1532]| {
                let (key, message) = s.split_first_chunk::<32>().unwrap();
                sealed = message.try_into().unwrap();
                let done =
                    aead::Key::new(*key).seal_in_place_detached(nonce, b"aad", &mut sealed[..len]);
                reveal(&done);
                tag = done.unwrap();
            },
        );
        // The ciphertext and the tag are public. So is whether the tag is right, and a short message
        // needs it twice: to decrypt, and for the result. A compiler can join the two. The portable
        // code does this at every length.
        reveal(&sealed);
        reveal(&tag);
        for (name, tag) in [("open", tag), ("refuse", aead::Tag::new([0; 16]))] {
            let name = format!("chacha20poly1305 {name} {len}");
            check_between(&name, 1..=2, |s: &[u8; 32]| {
                let mut data = sealed;
                let key = aead::Key::new(*s);
                let opened = key.open_in_place_detached(nonce, b"aad", &mut data[..len], &tag);
                (data, opened)
            });
        }
        check(&format!("chacha20 {len}"), 0, |s: &[u8; 1532]| {
            let (key, message) = s.split_first_chunk::<32>().unwrap();
            let mut data: [u8; 1500] = message.try_into().unwrap();
            let done = chacha20::apply_keystream(*key, [1; 12], 1, &mut data[..len]);
            (data, done)
        });
        check(&format!("poly1305 {len}"), 0, |s: &[u8; 1532]| {
            let (key, message) = s.split_first_chunk::<32>().unwrap();
            let mut context = poly1305::Context::new(*key);
            context.update(&message[..len / 3]);
            context.update(&message[len / 3..len]);
            (
                *poly1305::sign(*key, &message[..len]).as_bytes(),
                *context.finish().as_bytes(),
            )
        });
    }
    check("chacha20 block and hchacha20", 0, |s: &[u8; 32]| {
        (
            chacha20::keystream_block(*s, 1, [1; 12]),
            chacha20::hchacha20(s, &[1; 16]),
        )
    });
    check_between("xchacha20poly1305", 1..=2, |s: &[u8; 32]| {
        let key = xaead::Key::new(*s);
        let mut data = [7u8; 200];
        let tag = key.seal_in_place_detached(&[1; 24], b"aad", &mut data);
        let opened = key.open_in_place_detached(&[1; 24], b"aad", &mut data, &tag.unwrap());
        (data, opened)
    });
    if FAILED.load(Ordering::Relaxed) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
