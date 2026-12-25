# For an external reviewer

This page collects what a reviewer needs to plan the work: the scope, the claims to test, what
automated checks already cover, and where we ourselves are least sure. No external review has taken
place yet.

## Scope and size

About 17,000 non-blank, non-comment lines without tests, of which 6,700 are in `curve25519`, mostly
precomputed tables. There are no Cargo dependencies and no C. `unsafe` is confined to the CPU
backends of `aes`, `sha1`, `sha2`, `chacha20` and GHASH, CPU selection in `backend`, and the
volatile stores of `zeroize`. With `--features portable` the crate is `forbid(unsafe_code)`.

Suggested order, by risk:

1. `nist`, `ecdh`, `ecdsa`: own Montgomery arithmetic and complete formulas; signing with RFC 6979.
2. `mlkem`: decapsulation, implicit rejection, the bounds of the lazy reductions.
3. `curve25519`, `x25519`, `ed25519`: limb bounds, decoding rules, table lookups.
4. `aead` and `aes`: hardware and portable paths, the tail handling, `open` on a wrong tag.
5. The assembly and intrinsics of `chacha20`, `aes`, `sha1`, `sha2`, GHASH: bounds and registers.
6. `bignum`, `dh`, `srp`, `rsa`, `rsa_raw`.

## Claims

- Results match the standards; malformed keys, points and signatures are rejected.
- Secret keys, nonces, shared secrets and plaintexts do not influence jumps or memory addresses.
  Public by design: lengths, messages to be signed, and outcomes such as «wrong tag», «key out of
  range» and «all-zero shared secret».
- A failed `open` leaves no plaintext in the buffer.
- The bulk code touches no memory outside its arguments.
- Types that own secrets wipe their memory on drop.

Not claimed: protection against power, electromagnetic or fault attacks, or against speculative
execution; constant-time multiplication on CPUs where the instruction itself is not; wiping of
registers, and of the old place after the caller moves a value (`unwrap` and `?` move).

## What is checked automatically

| Check | Where | Covers | Does not cover |
| --- | --- | --- | --- |
| Known answers: NIST CAVP, ACVP, RFC | `cargo test`, `tests/data` | every primitive | |
| Wycheproof | `conformance/src/bin/wycheproof.rs` | all applicable files | RSA above 4096 bits |
| More of NIST ACVP | `conformance/src/bin/acvp.rs` | SHA-224, SHA-3 and SHAKE with the Monte Carlo cases, ML-DSA-65 signatures, long messages (SHA-224 of 1 GiB, SHA-256 and SHA-512 of 4 GiB) | messages that end inside a byte |
| Random and boundary inputs against OpenSSL and RustCrypto | `conformance/src/bin/random.rs` | hashes, MACs, AEADs, AES modes, ChaCha20, curves, ML-KEM, ML-DSA, RSA signatures, modexp, DH; SRP against its formulas on `num-bigint` | SRP against another complete implementation |
| Field arithmetic at boundary values against `num-bigint` | unit tests | P-256, P-384, Curve25519 and its scalars; the ML-KEM reductions over their whole domains | a formal proof |
| Jumps and addresses that depend on secrets | `ct-check/src/bin/memcheck.rs` | compiled code, 13 builds on Linux | the caller's own SRP hash backend, other systems, instructions that Valgrind does not know, variable-time instructions |
| Timing | `ct-check/src/bin/timing.rs`, by hand | Linux x86_64 and AArch64, Apple Silicon | a proof: the machines are shared, Apple Silicon is very noisy |
| Memory accesses: inaccessible pages, AddressSanitizer, Miri | `ct-check/src/bin/memory.rs` | the bulk code | Miri does not run the assembly: none on AArch64, and intrinsics instead for the AES-GCM rounds on x86_64 |
| Secrets left on the stack | `ct-check/src/bin/residue.rs` | keys and results of the main operations, up to 16 compiler settings on Linux x86_64 and AArch64 (`scripts/residue.py`) | registers, derived values such as nonces and round keys |
| Fuzzing | `fuzz/` | parsing of keys, ciphertexts and signatures; AEADs, hashes, MACs and stream modes, cut at any places, against the portable backend | the AArch64 backends: it runs on x86_64 |

`.github/workflows/deep.yml` and `ci.yml` have the exact commands.

## Known weak points

- `black_box` keeps LLVM from turning masks into jumps. It is a hint without a guarantee; the
  compiled code has to be checked again after every compiler update, which CI does for the pinned
  version.
- With `--features portable` or without `asm`, wiping uses ordinary stores, and the compiler may
  remove them.
- `srp` calls the hash backend of the caller, so its constant time is also up to that backend.
- `md5` and `sha1` are broken hashes, kept for old protocols; `rsa_raw` has no padding.

## Where to start

`src/lib.rs` lists the modules. The other files of this directory have notes per primitive, and
`THIRD_PARTY.md` names the code and ideas taken from others. Please report vulnerabilities as
`SECURITY.md` describes.
