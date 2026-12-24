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
> value, until an external audit is done.** APIs may change without notice.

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
| `sha2` | SHA-224, SHA-256, SHA-384, SHA-512 | portable, AArch64 SHA2/SHA512 instructions, x86_64 SHA extensions (SHA-224/256) | |
| `hmac`, `hkdf` | HMAC, HKDF (RFC 2104, RFC 5869) | generic over `hash::Hash` | constant-time tag check |
| `chacha20` | ChaCha20 (RFC 8439) | portable, AArch64 NEON and SVE2, x86_64 SSE2, AVX2 and AVX-512 | |
| `poly1305` | Poly1305 (RFC 8439) | portable; AVX-512 IFMA in the AEAD | |
| `aead` | ChaCha20-Poly1305, XChaCha20-Poly1305, AES-128/256-GCM | composes the above; GHASH on AArch64 PMULL and x86_64 PCLMULQDQ, else constant-time portable (BearSSL ctmul64 construction) | zeroes output on failure |
| `aes` | AES-128/256 block, IGE, CTR (seekable), CBC | bitsliced constant-time portable, AArch64 AES instructions, x86_64 AES-NI | IGE decryption can hash the plaintext with SHA-256 in the same pass |
| `x25519` | X25519 (RFC 7748) | portable | rejects all-zero shared secret |
| `ed25519` | Ed25519 sign/verify (RFC 8032) | portable | verification accepts exactly what ring 0.17 accepts |
| `ecdh` | ECDH P-256, P-384 | portable; P-256 field also on AArch64 and x86_64 (BMI2) | constant-time scalar mult |
| `ecdsa` | ECDSA P-256/P-384 verify (fixed and DER), RFC 6979 signing | as `ecdh` | |
| `bignum` | fixed-width integers (2048/4096), constant-time Montgomery modexp | portable | |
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
rock = { git = "https://github.com/deknowny/rock-crypto.git", default-features = false, features = ["asm"] }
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

Measured by the `bench.yml` workflow on GitHub runners (Rust 1.100.1, `--release`): x86_64 — `ubuntu-latest`,
AArch64 Linux — `ubuntu-24.04-arm`, Apple Silicon — `macos-latest` (macos-26-arm64). The Linux columns
show 2026-12-13 → 2026-12-23, the P-256 and ChaCha20-Poly1305 rows 2026-12-13 → 2026-12-24. The Apple Silicon column is from 2026-12-13, before the hardware
kernels of 2026-12-23, except for the second numbers of the P-256 rows. The x86_64 runners of the two dates had different CPUs, so a small change in
that column means nothing.

Each number is **rock time / reference time** (below 1 — rock is faster, above
1 — slower). Reference: `ring` 0.17.14 where it has the primitive; OpenSSL (the
`openssl` crate) for AES-IGE/CTR and modexp, which `ring` lacks. HMAC is not
measured separately: its cost is the cost of SHA-256 over the same length. Raw
CSVs are in the `bench.yml` run logs.

| Primitive | vs | x86_64 (ubuntu-latest) | AArch64 Linux (ubuntu-24.04-arm) | Apple Silicon (macos-latest) |
| --- | --- | ---: | ---: | ---: |
| SHA-256, 16 KiB | ring | 7.37× → 1.00× | 1.30× → 1.02× | 1.14× |
| SHA-512, 16 KiB | ring | 1.49× → 1.37× | 1.02× → 1.03× | 0.99× |
| ChaCha20-Poly1305 seal, 64 B | ring | 1.29× → 1.13× | 1.82× → 0.94× | — |
| ChaCha20-Poly1305 seal, 16 KiB | ring | 1.57× → 0.96× | 1.39× → 0.73× | — |
| AES-256-CTR, 16 KiB | OpenSSL | 44.06× → 0.84× | 0.73× → 0.66× | 0.72× |
| AES-256-IGE decrypt, 16 KiB | OpenSSL | 3.19× → 0.06× | 0.16× → 0.13× | 0.18× |
| AES-256-IGE encrypt, 16 KiB | OpenSSL | 4.02× → 0.10× | 0.15× → 0.13× | 0.20× |
| X25519 agree | ring | 1.12× → 1.00× | 1.26× → 1.19× | 0.98× |
| Ed25519 sign | ring | 1.01× → 0.96× | 0.86× → 0.91× | 1.01× |
| Ed25519 verify | ring | 1.25× → 1.23× | 1.26× → 1.23× | 1.11× |
| P-256 ECDH agree | ring | 2.49× → 1.34× | 2.47× → 1.03× | 2.34× → 1.17× |
| P-256 public key (base mult) | ring | 10.01× → 1.51× | 9.05× → 1.25× | 8.67× → 1.10× |
| ECDSA P-256 sign | ring | 7.47× → 1.47× | 6.42× → 1.24× | 6.36× → 1.20× |
| ECDSA P-256 verify | ring | 2.69× → 1.19× | 2.61× → 0.92× | 2.65× → 0.95× |
| P-384 ECDH agree | ring | 1.17× → 1.43× | 1.18× → 1.18× | 1.26× |
| ECDSA P-384 verify | ring | 0.74× → 0.64× | 0.76× → 0.50× | 0.82× |
| modexp 2048, secret exponent (DH/SRP) | OpenSSL | 2.46× → 1.90× | 2.08× → 2.01× | 2.16× |
| modexp 2048, e=65537 (RSA public) | OpenSSL | 1.72× → 1.32× | 1.32× → 1.31× | 1.47× |

Without a reference in the same run, 16 KiB, 2026-12-23:

| Operation | x86_64 (Xeon 6975P-C) | AArch64 Linux |
| --- | ---: | ---: |
| AES-128-GCM seal | 5.6 GB/s | 3.7 GB/s |
| AES-256-GCM seal | 4.7 GB/s | 3.2 GB/s |
| AES-256-IGE decrypt, then SHA-256 | 21.3 µs | 17.2 µs |
| the same in one pass (`ige_decrypt_sha256`) | 13.3 µs | 11.6 µs |

Takeaways:

- AES and SHA-256 run on CPU instructions on both architectures; SHA-256 is level with ring.
- The IGE gap says more about OpenSSL than about rock: OpenSSL's IGE does not use the AES
  instructions. The `aes` crate, which does, is 1.2–1.4× slower than rock on the same runners.
- P-256 on x86_64 was measured on an EPYC 7763; on another CPU (EPYC 9V74) the ratios were 1.30×, 1.46×,
  1.43× and 1.19×, in the order of the table. Against the version before in the same runs, the public key
  is 7–8.5× faster, signing 5–6×, agreement 2.0–2.5× and verification 1.5–2.0×.
- Keeping the masks of the field arithmetic out of the optimizer's sight, which closed the leak
  described below, costs 5% in P-384 agreement (Apple Silicon, both versions in one program). It cost
  16–19% in P-256 agreement before the assembly kernels, which need no such barrier.
- Clearing the stack after an operation is part of these times. In one program on one x86_64 machine
  (Xeon 6975P-C), before and after: a new AES-256 key 0.83 → 0.94 µs, a new
  AES-256-GCM key 0.91 → 1.06 µs, X25519, P-256, P-384 and ML-KEM within 1%. ChaCha20-Poly1305 of
  64 B did not change by more than 1% there either.
- ChaCha20-Poly1305 depends on the CPU, see the next table; the x86_64 figure above is for a CPU
  without AVX-512. The figures for it before 2026-12-23 were wrong: the benchmark also timed a copy
  and a checksum of the whole buffer.

ChaCha20-Poly1305, rock time / ring time in the same run, 2026-12-24, seal and open:

| CPU | Kernel | 16 B | 64 B | 256 B | 1 KiB | 1350 B | 4 KiB | 16 KiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EPYC 7763 | AVX2 | 1.15, 1.15 | 1.13, 1.14 | 1.32, 1.32 | 1.19, 1.05 | 1.02, 1.02 | 1.02, 0.97 | 0.96, 0.95 |
| Xeon 6975P-C | AVX-512 IFMA | 0.82, 0.87 | 0.84, 0.85 | 1.06, 1.07 | 0.75, 0.79 | 0.76, 0.85 | 0.57, 0.58 | 0.50, 0.51 |
| EPYC 9V74 | AVX-512 IFMA | 0.98, 1.00 | 0.94, 1.02 | 1.02, 1.05 | 0.95, 1.00 | 0.87, 0.96 | 0.77, 0.79 | 0.70, 0.72 |
| Neoverse N2 | SVE2 | 0.91, 0.92 | 0.91, 0.93 | 0.77, 0.64 | 0.81, 0.72 | 0.77, 0.70 | 0.78, 0.74 | 0.73, 0.73 |
| Neoverse N2, SVE2 not used | NEON | 0.95, 0.95 | 0.95, 0.95 | 0.91, 0.75 | 1.01, 0.91 | 0.99, 0.92 | 1.01, 0.97 | 0.97, 0.97 |
| Neoverse V3 | SVE2 | 0.65, 0.66 | 0.67, 0.69 | 0.63, 0.54 | 0.64, 0.54 | 0.61, 0.53 | 0.60, 0.57 | 0.57, 0.56 |
| Apple M1 (virtual machine) | NEON | 1.19, 1.36 | 0.99, 1.17 | 1.15, 0.92 | 1.29, 1.04 | 1.25, 0.96 | 1.24, 1.00 | 1.16, 0.98 |

The EPYC 7763 row was measured before two later changes, which the other rows include: less stack to
clear for each length, and a kernel for two blocks. Times on the Apple machine vary by 10 to 20%
between runs.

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

The largest |t| over these tests, and that of the control in brackets, 2026-12-23, for P-256
2026-12-24:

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
| ChaCha20-Poly1305 open | 1.1 (1.6) | 2.8 (2.0) | 1.4 (0.6) |

Three of the values of 2026-12-23 reached 4.5: Ed25519 and X25519 on x86_64, the P-384 public key on AArch64. Each was
measured again with other secrets and another order, in five rounds of twice as many samples, and did
not repeat. In those rounds the comparison of two fixed values leaned to one side for P-384 and X25519
(5 to 7 over all rounds together); in eight more rounds, which also exchanged the two values, that was
gone (1 or less). An earlier signal in X25519 and Ed25519 on AArch64 came from the harness, which
prepared the two classes with different memory operations.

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

Portable safe Rust: 44-bit limbs on 64-bit targets (`src/poly1305/wide.rs`), 26-bit limbs elsewhere
(`src/poly1305/portable.rs`). ChaCha20-Poly1305 has a state of its own in two 64-bit words
(`src/poly1305/words.rs`), and on CPUs with AVX-512 IFMA absorbs eight blocks at once
(`src/poly1305/ifma.rs`).

See `audit/poly1305.md`.

### ChaCha20 Backend Policy

ChaCha20 has a portable implementation of RFC 8439 and, with the default `asm`, vector kernels: 16
blocks at once with AVX-512 IFMA, eight with AVX-512VL or AVX2, four with SSE2 or SVE2, and four to
eight with NEON (naked functions). Rust owns counter overflow checks, tail handling, and key
zeroization. Portable-only builds use the safe Rust backend.

See `audit/chacha20.md`.

### SHA-2, HMAC, HKDF, ChaCha20-Poly1305

`sha2` provides SHA-256/384/512 with a portable backend and, on AArch64 with
default `asm`, kernels using the ARMv8 SHA-256 and SHA-512 instructions.
Dispatch uses runtime detection with `std` and target features without it.
`hmac` and `hkdf` are generic over the
sealed `hash::Hash` trait. `aead::chacha20poly1305` composes the existing
ChaCha20 and Poly1305 primitives (RFC 8439), verifies tags in constant time and
zeroes the buffer on authentication failure. On AArch64 and x86_64 with AVX2 or AVX-512
one kernel computes both for whole groups of blocks, and one batch makes all other blocks.

See `audit/sha2.md`, `audit/hmac.md`, and `audit/aead.md`. Third-party test
vectors and their licences are listed in `tests/data/README.md`.

### X25519 and Ed25519

`x25519` (RFC 7748) and `ed25519` (RFC 8032) share portable GF(2^255 - 19),
scalar-mod-L and edwards25519 arithmetic in `src/curve25519/`. Secret-key
paths (Montgomery ladder, fixed-base multiplication, signing) are constant
time; Ed25519 verification is variable time and accepts exactly what ring
0.17 accepts (documented in `src/ed25519/mod.rs`). Constants and the
fixed-base table are generated by `scripts/gen_curve25519_tables.py`.

See `audit/curve25519.md`.

### NIST P-256 / P-384: ECDH and ECDSA

`ecdh::{p256, p384}` (SP 800-56A ECC CDH, shared secret = affine `x`) and
`ecdsa` (verification for P-256/P-384 with SHA-256/SHA-384 in fixed `r || s`
and strict DER form; RFC 6979 deterministic signing) are in `src/nist/`. The
const-generic implementation, which P-384 uses, has Montgomery field and scalar
arithmetic over `N` 64-bit limbs and the complete Renes-Costello-Batina
group law. P-256 has its own field arithmetic, with assembly kernels, Jacobian
formulas with a proof that no exceptional case occurs, and an 18 KiB table of
multiples of the generator (`scripts/gen_p256_tables.py`). Secret-scalar paths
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
(MTProto 2FA proof; hashes come from a pluggable `SrpHash` backend until rock
has SHA-2). These modules are portable safe Rust in every build mode.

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
