# Changelog

All notable changes to this crate. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow semantic versioning:
before 1.0 a new minor version may change the interface.

## Unreleased

- ChaCha20-Poly1305 takes less time on x86_64, most of all for short messages, and with NEON for messages of up to 64 bytes.
  On a virtual Apple M1 messages of 65 to 256 bytes take 24 to 30 % less time.
  Opening is faster for some longer sizes too, because it makes the keystream for the end of a message first.
- X25519 and Ed25519 are faster on all measured processors (x86_64 and AArch64), verification of signatures most of all. 32-bit targets,
  WebAssembly and s390x were not measured. AArch64 has assembly kernels for their field.
- SHA-384 and SHA-512 take 32 to 50 % less time on x86_64 processors with AVX2, BMI1 and BMI2, and with them HMAC and HKDF.
- P-256 is faster on all measured processors (x86_64 and AArch64). On x86_64 with BMI2 an agreement takes 25 to 31 % and a
  verification 31 to 34 % less time. The table of the generator grows from 16 to 52 KiB. 32-bit targets, WebAssembly and s390x were not measured.
- P-384 is faster on all measured processors under Linux (x86_64 and AArch64): an agreement takes 43 to 48 % and a verification
  30 to 35 % less time, a public key about an eighth of the time. On a virtual Apple M1, whose measurements are noisy, about 40 and 25 % less. It has a table of the generator now, 62 KiB. 32-bit
  targets, WebAssembly and s390x were not measured.

## 0.1.0 (2026-12-25)

The first version. **Not audited: do not use it in production, or for money or keys of value.** It is a
tag in this repository and not on crates.io. The numbers against other libraries, better and worse, are
in the README; they depend much on the processor.

### Primitives

- Hashes: SHA-224, SHA-256, SHA-384, SHA-512, SHA3-256, SHA3-512, SHAKE128, SHAKE256, BLAKE3 (also keyed,
  and key derivation); SHA-1 and MD5 for old protocols. HMAC and HKDF over them.
- Authenticated encryption: AES-128-GCM, AES-256-GCM, ChaCha20-Poly1305, XChaCha20-Poly1305. Opening zeroes the
  buffer when the tag does not match.
- AES-128 and AES-256 as a block cipher, and in the modes CTR (with seeking), CBC and IGE;
  `aes::modes::ige_decrypt_sha256` decrypts IGE and hashes the plaintext in one pass. ChaCha20, HChaCha20 and
  Poly1305 on their own.
- Curves: X25519, Ed25519, ECDH and ECDSA on P-256 and P-384 (signing with RFC 6979 nonces).
- Post-quantum: ML-KEM-768, and verification of ML-DSA-65 signatures.
- RSA signature verification and the raw public operation, modular exponentiation with 2048 and 4096 bits, and
  Diffie-Hellman and SRP as MTProto uses them.

### Processors

- Kernels chosen at run time, each with a portable twin: AES, SHA-1, SHA-224, SHA-256, GHASH, ChaCha20 and the multiplication for
  P-256 and RSA on AArch64 and x86_64, SHA-384 and SHA-512 on AArch64. The rest is portable. AES-GCM uses registers of up to 512 bits, ChaCha20 also AVX-512VL and SVE2.
- `portable` is safe Rust only. `no_std` works. A default build for big-endian AArch64 stops with an error: use `portable` there.
- Rust 1.89 or newer. No dependencies and no C.

### Secrets

- Tags are compared in constant time, and secrets are meant to choose no jumps and no addresses. `ct-check` tests the compiled
  code for that on Linux, not every case: see the README. Keys wipe themselves on drop, and the main operations clear the stack that they used.
- Not covered: registers are not cleared, and a value that you move leaves a copy behind.

### Checks

- NIST CAVP and ACVP, RFC and Wycheproof vectors; random and boundary inputs against OpenSSL, ring and RustCrypto;
  Miri, AddressSanitizer, inaccessible pages around buffers, fuzzing.

### If you used this repository before the first version

- The time of P-256 and P-384 operations depended on the secret scalar in optimized builds, and copies of keys and
  shared secrets stayed on the stack after many operations. Both are fixed: take 0.1.0 instead of an older commit.
- A program with two versions of this crate did not link on AArch64 Linux. Fixed.
- The kernels and the arithmetic of ChaCha20, HChaCha20, Poly1305 and ChaCha20-Poly1305 are written anew from RFC 8439 and the
  XChaCha draft, without a look at other implementations; for the former ones other libraries had been studied. The public
  interface and XChaCha20-Poly1305 on top of it stay. See `THIRD_PARTY.md`.

Licence: MIT OR Apache-2.0.
