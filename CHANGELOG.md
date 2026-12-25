# Changelog

All notable changes to this crate. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
semantic versioning once a release is made.

## Unreleased

Not audited; not published. Licensed under MIT OR Apache-2.0.

### Added

- ML-DSA-65 signature verification (FIPS 204).
- SHA-256/384/512 with AArch64 SHA-2/SHA-512 instruction kernels; HMAC and HKDF
  over a sealed `hash::Hash` trait.
- ChaCha20-Poly1305 AEAD (RFC 8439) composed from the existing ChaCha20 and
  Poly1305 backends.
- X25519 (RFC 7748) and Ed25519 (RFC 8032) on shared curve25519 arithmetic.
- ECDH on P-256/P-384, ECDSA verification (fixed and strict DER) and RFC 6979
  signing, on a const-generic Montgomery implementation with complete formulas.
- SHA-1 and HMAC-SHA1 (legacy); SHA-1 implements `hash::Hash`, so HKDF works over it.
- MD5 (legacy), SHA-224, BLAKE3 (hash, keyed hash, key derivation),
  XChaCha20-Poly1305 and HChaCha20.
- AES-128/256: bitsliced constant-time portable backend and AArch64 AES
  instruction backend; IGE, seekable CTR and CBC modes.
- Constant-time fixed-width bignum (2048/4096-bit) with Montgomery modexp; raw
  RSA public operation, MTProto DH-2048 with parameter checks, MTProto SRP.
- Wycheproof, NIST CAVP, RFC and ring vectors in `tests/data/`; oracle tests
  against ring, OpenSSL and RustCrypto.
- dudect-style harnesses and benchmarks for every primitive (`examples/`).
- x86_64 kernels: AES-NI, PCLMULQDQ GHASH, SHA-256 and SHA-1 on the SHA extensions. AArch64 kernels:
  PMULL GHASH, SHA-1.
- ChaCha20-Poly1305 in one pass on AArch64 (NEON) and x86_64 (AVX2); a faster
  AVX2 ChaCha20. Opening a long message now decrypts while it authenticates and
  still zeroes the buffer when the tag does not match.
- AES-GCM in one pass on AArch64 and x86_64, and in registers of 256 and 512 bits on x86_64
  CPUs with `VAES` and `VPCLMULQDQ`. Opening now decrypts while it authenticates and still
  zeroes the buffer when the tag does not match. The MSRV is 1.89 for these intrinsics.
- ChaCha20 messages and tails shorter than four blocks run on vector code, and
  ChaCha20-Poly1305 encrypts the start of a message with the blocks it computes for the key of
  the tag.
- Faster P-256: a precomputed table of the generator (18 KiB), Jacobian formulas, and field
  arithmetic of its own with assembly kernels on AArch64 and x86_64 (BMI2).
- `aes::modes::ige_decrypt_sha256`: AES-IGE decryption and SHA-256 of the plaintext in one pass.
- Faster Poly1305 on 64-bit targets, ML-KEM transform, Keccak and ECDSA verification; SHA-256 on
  AArch64 level with ring.
- Checks of the compiled code for jumps and addresses that depend on secrets (`ct-check`), all
  applicable Wycheproof files and random inputs against OpenSSL and RustCrypto (`conformance`),
  memory-access checks, Miri and fuzzing.
- GitHub Actions: rustfmt, clippy, tests in default / no-default-features /
  portable modes on x86_64 Linux, AArch64 Linux and AArch64 macOS (macos-latest); compile
  checks for s390x (big-endian), i686 and wasm32; MSRV build; docs;
  cargo-deny (advisories, bans, licences, sources); manual bench/dudect
  workflow.
- The timing check prepares both classes with the same memory operations, and compares two fixed
  secrets with each other in both orders.
- Fixed: a program with two versions of this crate did not link on AArch64 Linux, because the
  ChaCha20 kernels had global names. They are naked functions with mangled names now.
- Fixed: copies of keys and shared secrets stayed on the stack after many operations.
- The stack is also cleared after signing, public key derivation, DH, SRP and standalone ChaCha20,
  HChaCha20, Poly1305, HMAC and HKDF.
- Keys of AES, AES-GCM and ML-KEM are made in place, loading a private key of ML-KEM, P-256 or P-384
  clears the stack, and the wipes of the portable build end in `black_box`. The check for secrets on
  the stack runs in up to 16 compiler settings.
- The kernels and the arithmetic of ChaCha20, HChaCha20, Poly1305 and ChaCha20-Poly1305 are written anew from RFC 8439 and
  the XChaCha draft, without a look at other implementations; the former ones, for which other libraries had been studied, are
  removed, also where the entries above mention them. The public interface and XChaCha20-Poly1305 on top of it stay. New are kernels
  for AVX-512VL and SVE2. Up to 256 bytes the tag is compared before anything is decrypted.
- ChaCha20-Poly1305 takes less time for messages of up to about 1.5 KB, most of all with AVX2, for one block with NEON, and for
  opening. Opening makes the keystream for the end of a message first.
- A default build for big-endian AArch64 stops with an error: use the `portable` feature there.
- Fixed: the time of P-256 and P-384 operations depended on the secret scalar in optimized builds.
- Dual licence MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE).
- `rust-toolchain.toml` pinned to the latest stable Rust.

### Earlier work (before the changelog)

- ChaCha20 (portable, AArch64 NEON, x86_64 SIMD) and Poly1305 (portable) with audit notes.
- Volatile-store zeroization helpers.
