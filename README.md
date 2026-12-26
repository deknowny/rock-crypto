# rock

[![CI](https://github.com/deknowny/rock-crypto/actions/workflows/ci.yml/badge.svg)](https://github.com/deknowny/rock-crypto/actions/workflows/ci.yml)

`rock` is a cryptography crate in the role `ring` plays in Rust, with a stricter
implementation boundary:

- **`no_std`, zero dependencies**: the library has no Cargo dependencies and
  uses no heap allocation. Test oracles and benchmarks are dev-only.
- **no C**: portable code paths are Rust; hot kernels are Rust inline assembly or
  intrinsics, each with a portable fallback (`--features portable` builds safe
  Rust only, with `forbid(unsafe_code)`);
- constant-time handling of secrets by default, checked in the compiled code and by
  timing (see «Constant time»);
- first-class AArch64 (Apple Silicon) and x86_64 backends;
- every primitive is tested against standard vectors (NIST CAVP, RFCs,
  Wycheproof), negative cases, and `ring` (or OpenSSL/RustCrypto where `ring`
  has no equivalent) as an oracle.

## Why no C

C crypto (ring's C and perlasm, OpenSSL, AWS-LC) needs a C toolchain for every
target, makes cross-compilation and reproducible builds harder, and puts code
outside Rust's checks into the trusted base. `rock` keeps the trusted base to
Rust plus small, documented assembly kernels that can be read next to their
portable twin. C libraries are used only as **test oracles** (dev-dependencies). One routine, the
GHASH multiplication, is a Rust adaptation of BearSSL code: see [THIRD_PARTY.md](THIRD_PARTY.md).

## Status

> **Not audited. Do not use in production, and never for money or keys of
> value, until an external audit is done.** APIs may change with every 0.x version.

Known limits: the constant-time checks do not cover everything (see «Constant time»), and wiping of
secrets is best effort. CI searches the stack for secrets after the main operations of an optimized
build, but registers are not cleared, and a value that you move (`unwrap` and `?` move) leaves a copy
in its old place, which only your code can overwrite. Notes per
primitive are in `audit/*.md`.

## Primitives

| Module | Primitive | Backends | Notes |
| --- | --- | --- | --- |
| `sha1` | SHA-1, HMAC-SHA1 | portable, AArch64 SHA1 instructions, x86_64 SHA extensions | legacy (MTProto, TURN) |
| `md5` | MD5 (RFC 1321) | portable | broken, only where an old protocol fixes it |
| `blake3` | BLAKE3: hash, keyed hash, key derivation | portable | for short inputs; the designers' vectors |
| `sha2` | SHA-224, SHA-256, SHA-384, SHA-512 | portable, AArch64 SHA2/SHA512 instructions, x86_64 SHA extensions (SHA-224/256), x86_64 AVX2 with BMI1 and BMI2 (SHA-384/512) | |
| `hmac`, `hkdf` | HMAC, HKDF (RFC 2104, RFC 5869) | generic over `hash::Hash` | constant-time tag check |
| `chacha20` | ChaCha20 (RFC 8439) | portable, AArch64 NEON and SVE2, x86_64 AVX2 and AVX-512VL | |
| `poly1305` | Poly1305 (RFC 8439) | portable | |
| `aead` | ChaCha20-Poly1305, XChaCha20-Poly1305, AES-128/256-GCM | composes the above; GHASH on AArch64 PMULL and x86_64 PCLMULQDQ, else constant-time portable (BearSSL ctmul64 construction) | zeroes output on failure |
| `aes` | AES-128/256 block, IGE, CTR (seekable), CBC | bitsliced constant-time portable, AArch64 AES instructions, x86_64 AES-NI | IGE decryption can hash the plaintext with SHA-256 in the same pass |
| `x25519` | X25519 (RFC 7748) | portable; field also on AArch64 | rejects all-zero shared secret |
| `ed25519` | Ed25519 sign/verify (RFC 8032) | as `x25519` | verification accepts exactly what ring 0.17 accepts |
| `ecdh` | ECDH P-256, P-384 | portable; P-256 field also on AArch64 and x86_64 (BMI2) | constant-time scalar mult |
| `ecdsa` | ECDSA P-256/P-384 verify (fixed and DER), RFC 6979 signing | as `ecdh` | |
| `bignum` | fixed-width integers (2048/4096), constant-time Montgomery modexp | portable; Montgomery multiplication and squaring also on AArch64 and x86_64 (BMI2) | |
| `sha3` | SHA3-256, SHA3-512, SHAKE128, SHAKE256 (FIPS 202) | portable | incremental absorb/squeeze |
| `mlkem` | ML-KEM-768 (FIPS 203): key generation, encapsulation, decapsulation with implicit rejection, key checks | portable, on `sha3` | no division on secrets (KyberSlash); NIST ACVP vectors |
| `mldsa` | ML-DSA-65 signature verification (FIPS 204), pure variant with a context | portable, on `sha3` | public inputs only, no signing; Wycheproof vectors |
| `rsa` | RSA signature verification, PKCS#1 v1.5 and PSS (SHA-256/384/512), 2048–4096-bit keys | on `bignum` | for X.509 and TLS 1.3 CertificateVerify |
| `rsa_raw`, `dh`, `srp` | MTProto RSA public op, DH-2048 with checks, SRP 2FA | on `bignum` | |

Not yet: a system RNG and the `rustls` `CryptoProvider`.

## Features

| Feature | Default | Meaning |
| --- | --- | --- |
| `asm` | yes | architecture backends with portable fallbacks |
| `std` | yes | use `std::arch` for runtime CPU detection with `asm` |
| `portable` | no | safe Rust only; overrides `asm`; `forbid(unsafe_code)` |
| `nightly-bench` | no | nightly-only libtest benches in `benches/` |

For a `no_std` application with architecture backends, disable default features
and enable `asm` in your dependency declaration.

```toml
rock = { git = "https://github.com/deknowny/rock-crypto.git", tag = "v0.1.0", default-features = false, features = ["asm"] }
```

With `asm` alone, x86 dispatch caches CPUID and XCR0 results. The 32-bit x86
target currently uses portable kernels. AArch64 dispatch uses compile-time
target features (`neon`, `aes`, `sha2`, `sha3`). Choose a target CPU or
set target features only when the deployment environment guarantees them and
enables the needed SIMD state. Targets such as `thumbv7em-none-eabi` and
`wasm32-unknown-unknown` use the portable kernels.

On x86 and AArch64, applications can call
`rock::backend::configure(rock::backend::Backend::Portable)` during startup to
select portable kernels. The same API can restrict dispatch to baseline or
specific supported hardware capabilities. Call it before any dispatch in
`rock`. On x86, use `Portable` or `Baseline` in environments where CPUID
probing or use of extended registers is unavailable. See `audit/backend.md`.

To enable standard-library CPU detection, keep the default features or
explicitly enable both `asm` and `std`. To compile without assembly backends,
omit `asm` or enable `portable`.

## Layout

- `src/<primitive>/` — public module: `mod.rs` (API), `portable.rs`, `asm/<arch>`, `tests.rs`
- `tests/data/` — third-party vectors with sources and licences (`tests/data/README.md`)
- `examples/` — benchmarks and dudect harnesses (run manually; noisy on shared machines)
- `audit/` — per-primitive engineering notes: assembly review, constant-time and benchmark results
- `ct-check/` — constant-time and memory-access checks of the compiled library
- `conformance/` — Wycheproof, NIST ACVP, and random inputs against OpenSSL and RustCrypto
- `fuzz/` — fuzzing of keys, ciphertexts and signatures, and of the assembly against portable code
- `scripts/` — generators and checkers for constants and vectors

## Performance

Each number is **rock time / reference time**: below 1 rock is faster, above 1 it is slower. The
reference is `ring` 0.17.14 where it has the primitive. For AES-CTR and AES-IGE, which `ring` lacks, it
is the `aes` crate 0.9.3, with CTR from the `ctr` crate 0.10.1 and IGE written over the block API of
`aes`, and OpenSSL (the `openssl` crate); for modexp it is OpenSSL. HMAC is not measured separately:
it is SHA-256 of the message and of up to three blocks more.

<!-- benchmarks: written by scripts/bench-table.py -->
Measured on 2026-12-26: the library as of commit `aada7d0`, Rust 1.100.1, median of 3 passes,
run [51924896871](https://github.com/deknowny/rock-crypto/actions/runs/51924896871).

| Primitive | vs | x86_64 Linux, AVX-512 (INTEL(R) XEON(R) PLATINUM 8573C) | x86_64 Linux, AVX2 (AMD EPYC 7763 64-Core Processor) | AArch64 Linux (Neoverse-N2) | Apple Silicon (Apple M1 (Virtual)) |
| --- | --- | ---: | ---: | ---: | ---: |
| AES-128-GCM seal, 16 KiB | ring | 0.78× | 0.93× | 0.87× | 0.94× |
| AES-256-GCM seal, 16 KiB | ring | 0.74× | 0.95× | 0.90× | 0.87× |
| AES-256-CTR, 16 KiB | `aes`, `ctr` | 0.84× | 0.64× | 0.62× | 0.67× |
| AES-256-IGE decrypt, 16 KiB | `aes` | 0.30× | 0.76× | 0.58× | 0.55× |
| AES-256-IGE encrypt, 16 KiB | `aes` | 0.30× | 0.76× | 0.58× | 0.61× |
| SHA-256, 16 KiB | ring | 1.00× | 1.00× | 1.02× | 1.06× |
| SHA-512, 16 KiB | ring | 0.97× | 0.75× | 1.02× | 0.97× |
| ChaCha20-Poly1305 seal, 64 B | ring | 0.77× | 0.94× | 0.91× | 0.91× |
| ChaCha20-Poly1305 seal, 16 KiB | ring | 0.87× | 0.96× | 0.75× | 0.83× |
| AES-256-CTR, 16 KiB | OpenSSL | 1.21× | 1.45× | 0.96× | 1.06× |
| AES-256-IGE decrypt, 16 KiB | OpenSSL | 0.06× | 0.09× | 0.14× | 0.20× |
| AES-256-IGE encrypt, 16 KiB | OpenSSL | 0.10× | 0.13× | 0.13× | 0.22× |
| X25519 agree | ring | 0.92× | 0.96× | 0.88× | 0.82× |
| Ed25519 sign | ring | 0.85× | 0.82× | 0.68× | 0.78× |
| Ed25519 verify | ring | 0.88× | 0.91× | 0.76× | 0.70× |
| P-256 ECDH agree | ring | 1.04× | 1.33× | 1.05× | 1.09× |
| P-256 public key | ring | 1.23× | 1.52× | 1.24× | 1.11× |
| ECDSA P-256 sign | ring | 1.29× | 1.49× | 1.24× | 1.14× |
| ECDSA P-256 verify | ring | 0.97× | 1.21× | 0.94× | 0.97× |
| P-384 ECDH agree | ring | 1.38× | 1.07× | 1.20× | 1.16× |
| ECDSA P-384 verify | ring | 0.59× | 0.45× | 0.51× | 0.51× |
| modexp 2048, secret exponent (DH/SRP) | OpenSSL | 1.17× | 1.34× | 1.12× | 1.10× |
| modexp 2048, e=65537 (RSA public) | OpenSSL | 0.93× | 1.10× | 0.99× | 0.78× |

The highest of the passes was above the lowest by this much, in the order of the columns:
typically 0%, 0%, 0%, 10%; at most 3%, 2%, 2%, 56%.

The same in absolute numbers, 16 KiB:

| Operation | x86_64 Linux, AVX-512 | x86_64 Linux, AVX2 | AArch64 Linux | Apple Silicon |
| --- | ---: | ---: | ---: | ---: |
| AES-128-GCM seal | 12.0 GB/s | 8.5 GB/s | 4.0 GB/s | 6.1 GB/s |
| AES-256-GCM seal | 10.5 GB/s | 7.4 GB/s | 3.4 GB/s | 5.0 GB/s |
| AES-256-IGE decrypt, then SHA-256 | 27.6 µs | 29.2 µs | 17.2 µs | 25.3 µs |
| the same in one pass (`ige_decrypt_sha256`) | 17.1 µs | 22.5 µs | 11.7 µs | 18.6 µs |
<!-- end of benchmarks -->

How to read it:

- On x86_64 much depends on the processor, so there are two columns: one with AVX-512, whose model changes from
  run to run, and one without. Many older ones also lack the 256-bit AES instructions that the second one has.
- These are shared GitHub runners, so a few percent mean nothing. The Apple machine is a virtual one and much noisier than the others: take
  that column as approximate. The three passes of every number are in `audit/benchmarks.json`; earlier
  figures are in `audit/benchmarks.md`.
- Clearing the stack after an operation is part of the time of rock. AES keys are set up before the
  measured time, on both sides.
- The keys of `ring` for ECDH serve one agreement, so its times for the P-256 and P-384 agreement, the
  P-256 public key and X25519 include making a key.
- The large gap to `aes` in IGE is in part a matter of its version: on some processors 0.9.3 is slower
  than 0.9.1 when it gets one block at a time, as IGE must. Against 0.9.1 (2026-12-25), IGE of 16 KiB
  took 0.84× its time and CTR 0.64× on a Xeon 6975P-C, 0.70× and 0.94× on AArch64 Linux. On an
  older x86_64 processor, without VAES, both versions take the same time for IGE, and rock 0.6× of it.
- OpenSSL's IGE does not use the AES instructions, so that gap says more about OpenSSL than about rock.
- For modexp OpenSSL uses a constant-time exponent in the first row, as rock does, and a prepared
  modulus in the second; the modulus of rock is prepared in both.
- Rock signs ECDSA with a deterministic nonce (RFC 6979), `ring` with a random one.

### Constant time

Two checks, both in `ct-check/`:

- **The compiled code** (`memcheck`): the secret-key operations run under Valgrind with the secrets
  marked as undefined memory, so every jump and every address that depends on a secret is reported.
  The only jumps allowed are on outcomes that are public anyway: a key out of range, a wrong tag, an
  all-zero shared secret, an SRP value that is zero. CI repeats this on x86_64 and AArch64 Linux at `opt-level` 3, `s` and `z`,
  with one codegen unit, with fat LTO, without assembly, and for x86-64-v3. It does not cover
  other operating systems, or the instructions that Valgrind does not emulate (the x86 SHA
  extensions, the AArch64 SHA-3 instructions), nor variable-time instructions.
- **The time** (`timing`): Welch's t between two classes of secrets, in the manual `bench.yml`
  workflow: few bits set against random, one fixed value against random, two fixed values against
  each other; for tags, a wrong first byte against a wrong last one. Next to each runs a control with
  two equal classes. |t| above 4.5 is a signal to investigate, unless the control shows it too.

These are tests, not a proof: they do not exclude small differences. Arm, and Intel since Ice Lake
and Gracemont, promise data-independent timing only for a list of instructions and only in a mode of the processor
(`PSTATE.DIT`, `DOITM`). This crate sets neither, so constant time also rests on how the processor behaves.

The largest |t| over these tests, and that of the control in brackets, 2026-12-23, for P-256
2026-12-24, for ChaCha20-Poly1305 2026-12-25. The rows for P-256 and P-384 are of the code before the changes of 2026-12-26:

| operation | x86_64 Linux | AArch64 Linux | Apple Silicon |
| --- | ---: | ---: | ---: |
| P-256 agree | 6.9 (2.5) | 2.5 (1.8) | 2.5 (1.7) |
| P-256 public key | 2.3 (0.9) | 1.8 (0.3) | 2.8 (0.9) |
| P-256 sign | 1.9 (1.9) | 2.3 (1.8) | 2.2 (1.4) |
| P-384 agree | 1.6 (1.2) | 2.3 (1.4) | 1.6 (1.3) |
| P-384 public key | 1.4 (3.0) | 4.5 (3.8) | 3.4 (3.1) |
| X25519 agree | 4.7 (2.9) | 3.9 (4.8) | 2.4 (1.0) |
| X25519 public key | 3.6 (0.6) | 1.9 (0.4) | 3.2 (1.3) |
| Ed25519 sign | 5.1 (0.7) | 1.6 (1.0) | 4.4 (1.0) |
| ML-KEM-768 decapsulate | 1.3 (1.6) | 0.8 (1.1) | 4.3 (1.8) |
| HMAC-SHA-256 verify | 2.2 (1.1) | 1.9 (1.1) | 0.9 (0.7) |
| ChaCha20-Poly1305 open | 0.7 (0.9) | 3.4 (2.8) | 0.3 (1.4) |

Three of the values of 2026-12-23 reached 4.5: Ed25519 and X25519 on x86_64, the P-384 public key on AArch64. Each was
measured again with other secrets and another order, in five rounds of twice as many samples, and did
not repeat. In those rounds the comparison of two fixed values leaned to one side for P-384 and X25519
(5 to 7 over all rounds together); in eight more rounds, which also exchanged the two values, that was
gone (1 or less). An earlier signal in X25519 and Ed25519 on AArch64 came from the harness, which
prepared the two classes with different memory operations.

The rows for X25519 and Ed25519 are of the code before the faster field and ladder. The present code, 2026-12-26 (run 51863821780),
in the order of the columns: X25519 agree 3.2 (3.6), 0.8 (1.3) and 2.5 (6.4), X25519 public key 2.5 (1.0), 1.2 (0.6) and 4.5 (2.2),
Ed25519 sign 3.6 (0.9), 2.6 (0.8) and 4.8 (1.1). The 4.8 is a signal by the rule above. Ten repeats compared with each other showed no
dependence on the secret for any of the three on any of the machines (runs 51864784358, 51864781522 and 51864778341, see
`audit/curve25519.md`).

The row for ChaCha20-Poly1305 compares wrong tags, on the code before the changes for short messages of that day. The present code was tested with
classes of keys and messages, sealing and opening 64 to 4096 bytes: 3.8 (4.2) on x86_64, 2.4 (2.1) on AArch64 Linux and 4.2 (2.3) on Apple Silicon
(runs 51794340116, 51794343109 and 51843943457). Repeats on Apple Silicon with more samples reached 7.6 for sealing 320 bytes and,
in another run, 11.7 for two equal inputs. Ten repeats compared with each other showed no dependence on the input for that length
(run 51852712422, see `audit/chacha20-rfc.md`).

The 6.9 of the P-256 agreement on x86_64 came with one order of two fixed values and did not repeat in
two more runs (2.2 or less with the same values). With five other seeds and four times as many
samples on each Linux machine, tests of the agreement reached 6.7 and the control itself 6.0. The signs
changed between seeds, and on AArch64 no difference was above 7 ns of 49 µs. So there is no repeatable
signal, and this test cannot exclude one of that size.

The runners are shared machines and the noise on Apple Silicon is much larger than on the others, so
this is no proof. Earlier versions had a dependence of the time of P-256 and P-384 on the secret scalar
(|t| up to 175 with this harness); masks in the field arithmetic had been compiled into jumps.

## Backends

### Poly1305

Portable safe Rust with the accumulator in the words of the machine: two of 64 bits (`src/poly1305/wide.rs`) or four of
32 bits (`src/poly1305/narrow.rs`). There is no assembly backend: next to the vector kernels of ChaCha20 it runs on the integer
units, which are free. See `audit/poly1305-rfc.md`.

### ChaCha20

A portable kernel, and vector kernels in Rust intrinsics for AVX2, AVX-512VL, NEON and SVE2, chosen at run time. On
x86_64 without AVX2 the portable code runs. See `audit/chacha20-rfc.md`.

### SHA-2, HMAC, HKDF, ChaCha20-Poly1305

`sha2` provides SHA-256/384/512 with a portable backend and, with default `asm`, kernels using the ARMv8
SHA-256 and SHA-512 instructions on AArch64, and the SHA extensions (SHA-256) and AVX2 (SHA-384 and SHA-512)
on x86_64.
Dispatch uses runtime detection with `std` and target features without it.
`hmac` and `hkdf` are generic over the
sealed `hash::Hash` trait. `aead::chacha20poly1305` (RFC 8439)
verifies tags in constant time and zeroes the buffer on authentication failure. Long messages are encrypted and
authenticated in one pass.

See `audit/sha2.md`, `audit/hmac.md`, and `audit/aead.md`. Third-party test
vectors and their licences are listed in `tests/data/README.md`.

### X25519 and Ed25519

`x25519` (RFC 7748) and `ed25519` (RFC 8032) share GF(2^255 - 19) (portable, and
assembly kernels for AArch64), scalar-mod-L and edwards25519 arithmetic in `src/curve25519/`. Secret-key
paths (Montgomery ladder, fixed-base multiplication, signing) are constant
time; Ed25519 verification is variable time and accepts exactly what ring
0.17 accepts (documented in `src/ed25519/mod.rs`). Constants and the
fixed-base tables are generated by `scripts/gen_curve25519_tables.py`.

See `audit/curve25519.md`.

### NIST P-256 / P-384: ECDH and ECDSA

`ecdh::{p256, p384}` (SP 800-56A ECC CDH, shared secret = affine `x`) and
`ecdsa` (verification for P-256/P-384 with SHA-256/SHA-384 in fixed `r || s`
and strict DER form; RFC 6979 deterministic signing) are in `src/nist/`. One
const-generic implementation serves both curves: Montgomery arithmetic over `N` 64-bit limbs, inversion by
division steps, Jacobian formulas with a proof that no exceptional case occurs, and a table of
multiples of the generator for each curve, 54 KiB for P-256 and 62 KiB for P-384
(`scripts/gen_nist_tables.py`). Multiplication and squaring use the form of the moduli of P-256 and of the
prime of P-384; P-256 also has assembly kernels. Secret-scalar paths
(ECDH, public-key derivation, signing) use fixed windows with masked scans of
all entries that a digit can select; verification is variable time. Accepted
inputs match ring 0.17 on ring's, NIST CAVP's and Wycheproof's vectors. Constants are checked by `scripts/gen_nist_vectors.py`.

See `audit/nist.md`.

### SHA-1 and AES

`sha1` is SHA-1 (FIPS 180-4) and HMAC-SHA1, kept for legacy protocols. `aes`
provides AES-128/256 with a bitsliced portable backend (no secret-indexed
tables) and, on AArch64 with `asm`, the ARMv8 AES instructions; on top of the
block cipher: IGE (MTProto), CTR with a 128-bit big-endian counter and seek to
any byte offset, and CBC without padding.

See `audit/sha1.md` and `audit/aes.md`.

### MTProto Public-Key Set

`bignum` provides fixed-width integers (`U2048`, `U4096`) with constant-time
Montgomery arithmetic and a fixed-window constant-time modexp; a separately
named variable-time path exists only for public exponents. On top of it:
`rsa_raw` (textbook RSA public operation for the MTProto handshake), `dh`
(MTProto DH-2048 with the documented parameter and range checks) and `srp`
(MTProto 2FA proof; hashes come from a pluggable `SrpHash` backend that the
caller supplies). For 2048, 3072 and 4096 bits Montgomery multiplication and squaring run on small
assembly kernels on AArch64 and on x86_64 with BMI2; everything else, and all of it in `portable`
builds, is safe Rust.

See `audit/bignum.md`.

## Development

MSRV is Rust 1.89, the first version with stable `VAES` and `VPCLMULQDQ`
intrinsics. `core::error::Error`
is used for error types and is compatible with this MSRV.

The toolchain is pinned in `rust-toolchain.toml` (latest stable); `rustup`
installs it on first use.

Checks that CI runs (`.github/workflows/ci.yml`):

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --no-default-features
cargo test --features portable
cargo doc --no-deps
```

Benchmarks and dudect (also available as the manual `bench.yml` workflow):

```sh
cargo run --release --example chacha20_bench
cargo run --release --example poly1305_matrix_bench
cargo run --release --example poly1305_dudect
cargo run --release --example sha2_bench
cargo run --release --example tag_compare_dudect
cargo run --release --example curve25519_bench
cargo run --release --example curve25519_dudect
cargo run --release --example nist_bench
cargo run --release --example nist_dudect
cargo run --release --example bignum_bench
cargo run --release --example bignum_dudect
cargo run --release --example aes_bench
cargo run --release --example aes_dudect
```

For focused ChaCha20 runs, tune the benchmark matrix with environment
variables:

```sh
ROCK_BENCH_SIZES=64,1024,16384 ROCK_BENCH_MIN_MS=500 cargo run --release --example chacha20_bench
```

Assembly backends must also include architecture-specific tests and should be
reviewed for constant-time behavior before becoming default paths.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in this crate
shall be dual licensed as above, without any additional terms or conditions.

`THIRD_PARTY.md` lists code adapted from other projects. Test vectors in `tests/data/` are third-party data and keep their own licences
(Wycheproof: Apache-2.0; ring/BoringSSL files: ISC-style; NIST: public domain;
RFC excerpts: IETF Trust), listed per file in `tests/data/README.md`. They are
used by tests only; the dual licence above does not cover them.
