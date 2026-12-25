# AGENTS.md

## Project Direction

`rock` is intended to become a `lib.rs`/`ring`-style cryptography crate with
pure Rust portable implementations and carefully reviewed assembly for
architecture-specific acceleration. The crate must not depend on C
implementation code for cryptographic primitives.

Primary goals:

- constant-time behavior for secret-dependent operations;
- stable, reviewable assembly kernels for performance-critical primitives;
- first-class support for modern x86_64, AArch64, and Apple Silicon targets;
- clear public APIs with safe defaults;
- compatibility testing against `ring` where equivalent primitives exist.

## Repository Layout

- `src/` contains the `rock` crate.
- `tests/data/` contains third-party vectors with their licences.
- `audit/` contains engineering notes per primitive.

## Code Style

- Every public item must have a Rust doc comment explaining its security
  contract, inputs, outputs, and failure behavior.
- Non-trivial internal code must include comments that explain invariants,
  constant-time assumptions, and architecture-specific constraints.
- Tests must also include comments when the reason for a case is not obvious.
  Explain the security property, edge case, reference vector, regression, or API
  contract being protected. Do not add comments that merely restate assertions.
- Keep APIs small and typed. Avoid accepting loosely structured byte slices when
  a newtype can encode length, algorithm, or usage constraints.
- Do not introduce unsafe code without a local safety comment and tests covering
  the boundary.
- Unsafe code is allowed only at explicit low-level boundaries: volatile
  zeroization in `crate::zeroize` and assembly or architecture dispatch when
  `asm` is enabled and `portable` is not. Every unsafe block must have a local
  safety comment.
- Do not introduce C code for primitive implementations. Assembly is allowed only
  when it is isolated, documented, tested, and has a portable Rust fallback.
- Do not copy or translate code, comments or assembly from other libraries. Write from the
  standards and papers; use other libraries as test oracles. If code is adapted anyway, its licence
  must allow it and the notice goes to `THIRD_PARTY.md` in the same change.
- The repository is public: no private hosts, addresses, names, paths or personal data in code,
  notes, benchmarks or commit messages.
  A pushed branch is public at once: run `python3 -I scripts/check-public.py` before pushing. CI
  requires it too, but only sees the branch when it is already published.

## Cryptography Rules

- Treat secret-dependent branches, table lookups, and memory access patterns as
  security bugs unless they are proved public or constant-time.
- Prefer fixed-size arrays and typed wrappers for keys, nonces, tags, and scalar
  values.
- Zeroization requirements must be documented at the type level before key
  material is stored in long-lived objects.
- Zeroization helpers must be `no_std`-friendly and avoid third-party crates.
  Use volatile stores plus compiler fences for memory that must not be optimized
  away in `Drop`. Document that this remains best-effort and cannot erase
  register copies, stack spills, moved temporaries, or caller-owned key material.
- When local copies of sensitive state are made for processing, either wipe them
  explicitly or document why they are public/non-secret for the current
  primitive.
- Assembly must declare supported targets explicitly and must have fallback tests
  that exercise the same public behavior.
- Any architecture dispatch must be deterministic, tested, and safe under
  cross-compilation.
- The Cargo `asm` feature is enabled by default and means architecture backend
  code is available and may be used by dispatch on supported targets. The
  explicit `portable` feature, or `--no-default-features`, disables asm
  dispatch. Portable builds must compile with `forbid(unsafe_code)`.
- The main primitive implementation should call asm only behind target/feature
  `cfg`s where that asm symbol exists. Do not model unsupported asm with
  `Option<[u8; 16]>` on the production signing path; let unsupported targets
  compile only the portable fallback.
- Do not use inline assembly for single ordinary operations that LLVM already
  emits well, such as scalar `u64 * u64`, unless there is measured evidence and
  an audit note explaining why the inline boundary helps. Real assembly backends
  should control a full hot loop, multiply/reduce kernel, vectorized multi-block
  path, special instruction sequence, or combined primitive.
- Do not duplicate a portable backend into an architecture module unless the
  architecture module contains a materially different kernel. Otherwise bug
  fixes, zeroization changes, and constant-time fixes can drift between copies.
- Architecture backends should keep correctness tests, differential tests,
  produced-assembly review, constant-time notes, zeroize notes, and portable
  fallback behavior recorded. Benchmarks are useful for prioritization, but do
  not create a hard gate by themselves.
- Produced assembly for constant-time-sensitive code must be inspected for hot
  paths, bounds-check panic edges, secret-dependent branches, and unintended
  removal of zeroization stores. Record longer audit observations in
  `audit/<related-filename>.md`; keep Rust doc comments focused on public
  contracts, invariants, and links to the audit file.

## Testing Requirements

- Every primitive requires positive test vectors, negative tests, and edge-case
  coverage.
- When `ring` supports the same primitive, add compatibility tests that compare
  outputs or verify round trips through `ring`.
- AEAD, signature, KDF, and agreement APIs must include round-trip tests and
  tamper/failure tests.
- Bug fixes must include regression tests.
- Run `cargo fmt --check`, `cargo test`, `cargo test --no-default-features`,
  `cargo test --features portable`, and `cargo clippy --all-targets -- -D
  warnings` before considering work complete. Also run target-specific asm
  checks when the change touches feature-gated code or shared primitive
  infrastructure.
- A change of the code measured in the benchmark table of `README.md` needs the
  table measured again in the same pull request: `scripts/bench-table.py` tells
  how, and CI fails until then; for a fork a maintainer measures. Its numbers may be worse; they must be current.
- For constant-time-sensitive changes, run the relevant dudect-style harnesses
  such as `cargo run --release --example poly1305_dudect` on an idle machine and
  inspect the generated assembly for the target architecture.
- Differential tests should prefer structurally independent reference formulas,
  not a copy of the production representation. For Poly1305, keep coverage for
  long deterministic lengths, randomized chunk partitions, and selected
  BoringSSL/OpenSSL/ring-derived vectors.

## Audit Notes

- Use `audit/` for longer engineering notes that would make Rust docstrings too
  noisy: produced assembly reviews, reference-implementation comparisons,
  constant-time caveats, benchmark caveats, and historical findings.
- Name audit files after the related module or primitive, for example
  `audit/sha2.md` for `src/sha2/`. `audit/chacha20.md` and `audit/poly1305.md` describe
  code that was removed: whoever works on the present one should not read them, nor that code in the history, so that it stays
  independent.
- Rust docstrings should link or point to the audit file when the longer context
  matters, but they should not duplicate the full audit narrative.
