//! Memory accesses of the bulk code, over every length around the block sizes.
//!
//! `memory` puts each buffer right before and right after an inaccessible page, so that one byte
//! read or written outside of it is a crash, in assembly too. Under Miri, which has no pages and
//! checks each access itself, the buffers are ordinary allocations and the lengths are fewer.

use rock::aead::{aes_gcm, chacha20poly1305 as chapoly};
use rock::aes::{Aes128, Aes256, modes};
use rock::{chacha20, sha1, sha2, sha3};

#[path = "../width.rs"]
mod width;

#[cfg(all(unix, not(miri)))]
mod guarded {
    /// Accessible memory with an inaccessible page on both sides.
    pub struct Buffer {
        start: *mut u8,
        size: usize,
    }

    impl Buffer {
        pub fn new() -> Self {
            // Every page size in use divides 64 KiB.
            let size = 1 << 16;
            // SAFETY: a new anonymous mapping; the protection covers only its middle third.
            unsafe {
                let base = libc::mmap(
                    std::ptr::null_mut(),
                    3 * size,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                );
                assert_ne!(base, libc::MAP_FAILED);
                let start = base.cast::<u8>().add(size);
                let access = libc::PROT_READ | libc::PROT_WRITE;
                assert_eq!(libc::mprotect(start.cast(), size, access), 0);
                Self { start, size }
            }
        }

        /// `len` bytes that touch the inaccessible page after them, or the one before them.
        pub fn slice(&mut self, len: usize, at_end: bool) -> &mut [u8] {
            assert!(len <= self.size);
            let offset = if at_end { self.size - len } else { 0 };
            // SAFETY: inside the accessible part, which `self` borrows exclusively.
            unsafe { std::slice::from_raw_parts_mut(self.start.add(offset), len) }
        }
    }
}

#[cfg(any(not(unix), miri))]
mod guarded {
    pub struct Buffer(Vec<u8>);

    impl Buffer {
        pub fn new() -> Self {
            Self(Vec::new())
        }

        pub fn slice(&mut self, len: usize, _: bool) -> &mut [u8] {
            // A new allocation of the exact size.
            self.0 = Vec::with_capacity(len);
            self.0.resize(len, 0);
            &mut self.0
        }
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 7 + i / 251) as u8).collect()
}

fn main() {
    width::check();
    let lengths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 15, 16, 17, 63, 64, 65, 129, 257, 513, 700]
    } else {
        (0..2200).collect()
    };
    let (mut data, mut extra) = (guarded::Buffer::new(), guarded::Buffer::new());
    for &len in &lengths {
        for at_end in [false, true] {
            let message = pattern(len);
            let input = data.slice(len, at_end);
            input.copy_from_slice(&message);
            hashes(input, &message);
            let aad = extra.slice(len % 67, at_end);
            aad.fill(5);
            encryption(input, aad, &message);
        }
    }
    println!("{} lengths, both ends: ok", lengths.len());
}

fn hashes(input: &[u8], copy: &[u8]) {
    // The same message in two parts from ordinary memory has to give the same digest.
    let (head, tail) = copy.split_at(copy.len() / 3);
    macro_rules! check {
        ($hash:ty, $finish:ident) => {{
            let mut whole = <$hash>::new();
            whole.update(input);
            let mut parts = <$hash>::new();
            parts.update(head);
            parts.update(tail);
            assert_eq!(whole.$finish(), parts.$finish(), "{}", input.len());
        }};
    }
    check!(sha1::Sha1, finalize);
    check!(sha2::Sha256, finish);
    check!(sha2::Sha512, finish);
    check!(sha3::Sha3_256, finish);
}

fn encryption(data: &mut [u8], aad: &[u8], message: &[u8]) {
    let (key, nonce) = ([3u8; 32], [4u8; 12]);
    // Byte by byte from ordinary memory, the slowest path, as the expected keystream result.
    let cipher = Aes256::new(&key);
    let mut expected = message.to_vec();
    let mut stream = modes::Ctr::new(&cipher, &[9; 16]);
    for byte in expected.chunks_mut(1) {
        stream.apply_keystream(byte);
    }
    modes::Ctr::new(&cipher, &[9; 16]).apply_keystream(data);
    assert_eq!(data, expected);
    modes::Ctr::new(&cipher, &[9; 16]).apply_keystream(data);
    assert_eq!(data, message);

    let whole = data.len() / 16 * 16;
    // Keeps the guarded end of the buffer when the length is not a whole number of blocks.
    let start = data.len() - whole;
    let blocks = &mut data[start..];
    let short = Aes128::new(&[6; 16]);
    modes::cbc_encrypt(&short, &mut [1; 16], blocks).unwrap();
    modes::cbc_decrypt(&short, &mut [1; 16], blocks).unwrap();
    assert_eq!(blocks, &message[start..]);
    modes::ige_encrypt(&cipher, &[2; 32], blocks).unwrap();
    modes::ige_decrypt(&cipher, &[2; 32], blocks).unwrap();
    assert_eq!(blocks, &message[start..]);
    // Decryption and hashing in one pass is a kernel of its own; the hash starts empty and with
    // 32 bytes in its buffer, as MTProto does.
    // Miri takes minutes for AES without instructions, and the kernel does not run there.
    let kernels = !cfg!(miri) || cfg!(target_feature = "aes");
    for prefix in [0, 32].into_iter().filter(|_| kernels) {
        let mut hash = sha2::Sha256::new();
        hash.update(&[8; 32][..prefix]);
        let mut expected = hash.clone();
        expected.update(&message[start..]);
        modes::ige_encrypt(&cipher, &[2; 32], blocks).unwrap();
        modes::ige_decrypt_sha256(&cipher, &[2; 32], blocks, &mut hash).unwrap();
        assert_eq!(blocks, &message[start..]);
        assert_eq!(hash.finish(), expected.finish());
    }

    let chacha = || (chacha20::Key::new(key), chacha20::Nonce::new(nonce));
    let (k, n) = chacha();
    chacha20::apply_keystream(k, n, 1, data).unwrap();
    let (k, n) = chacha();
    chacha20::apply_keystream(k, n, 1, data).unwrap();
    assert_eq!(data, message);

    let gcm = aes_gcm::Aes256Gcm::new(&key);
    let tag = gcm.seal_in_place_detached(&nonce, aad, data).unwrap();
    gcm.open_in_place_detached(&nonce, aad, data, &tag).unwrap();
    assert_eq!(data, message);
    if kernels {
        let gcm = aes_gcm::Aes128Gcm::new(&[6; 16]);
        let tag = gcm.seal_in_place_detached(&nonce, aad, data).unwrap();
        gcm.open_in_place_detached(&nonce, aad, data, &tag).unwrap();
        assert_eq!(data, message);
    }
    let poly = chapoly::Key::new(key);
    let nonce = chapoly::Nonce::new(nonce);
    let tag = poly.seal_in_place_detached(nonce, aad, data).unwrap();
    poly.open_in_place_detached(nonce, aad, data, &tag).unwrap();
    assert_eq!(data, message);
}
