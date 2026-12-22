# SHA-2 audit notes

Covers `src/sha2/` (SHA-256, SHA-384, SHA-512; FIPS 180-4) and the shared
`crate::hash::Hash` trait in `src/hash.rs`.

## Structure

- `mod.rs`: contexts (`Sha256`, `Sha384`, `Sha512`), one-shot functions,
  the shared `BlockBuffer<N>` (buffering + FIPS padding), and compression
  dispatch. SHA-384 and SHA-512 share `Engine512` (different IV, truncated
  output).
- `portable.rs`: safe-Rust compression functions with a 16-word rolling
  message schedule. Only wrapping add, rotate, shift and boolean ops.
- `asm/mod.rs` (AArch64, `asm` and not `portable`): kernels written with
  `core::arch::aarch64` crypto intrinsics, the same boundary style as the
  x86_64 ChaCha20 backend. Each kernel owns the whole multi-block loop.
  - SHA-256: `SHA256H/H2/SU0/SU1` (`target_feature = "sha2"`). State in
    natural (a,b,c,d)/(e,f,g,h) order, 16 quad-rounds, schedule updated in a
    4-vector ring.
  - SHA-512: `SHA512H/H2/SU0/SU1` (FEAT_SHA512 is under Rust's `sha3`
    feature). Two rounds per step; instead of moving registers, the roles of
    the four state pairs rotate with period 4 (`sha512_round2`), following
    the operand pattern from the Arm ARM pseudocode / Linux `sha512-ce`.
  - All round loops are fully unrolled by macros so every vector index is a
    literal.

## Dispatch

`std::arch::is_aarch64_feature_detected!("sha2" | "sha3")` is checked per
compression call. It depends only on the CPU; on `aarch64-apple-darwin` both
features are in the target baseline and the checks fold to constants. Without
the feature, the portable function runs. x86_64 currently has no SHA-NI
backend (portable only).

On x86_64 with `asm`, SHA-256 uses the SHA extensions (`src/sha2/shani.rs`)
when CPUID reports `SHA` and `SSSE3`. The kernel follows the instruction
definitions in the Intel SDM. `sha_extensions_match_portable_compression`
checks it against the portable code; SHA-512 stays portable on x86_64.

## Unsafe boundary

Unsafe appears only in `asm/mod.rs`: calls into the `#[target_feature]`
kernels (guarded by detection; `debug_assert!` re-checks), and `vld1q`/`vst1q`
loads/stores from references of exactly 16 bytes / 4 words / 2 words. Each
block has a SAFETY comment. Portable builds compile the module out and the
crate is `forbid(unsafe_code)`.

## Constant time

No data-dependent branches, indices or tables in either backend; round
constants are loaded at fixed offsets. The ARMv8 SHA instructions are in Arm's
DIT (data-independent timing) instruction list. Message length and `update`
boundaries are public (buffering/padding branch on them).

## Zeroization

Contexts wipe chaining values (`zeroize::u32s`, newly added, and `u64s`) and
the block buffer on drop; the portable kernel wipes its local schedule each
block. `Digest` wipes its buffer on drop. Vector registers holding state in
the asm kernels are not wiped (same caveat as other backends).

## Length limits

SHA-256 panics if the total input reaches 2^61 bytes (2^64 bits), SHA-512 if
the u64 byte counter would overflow. Neither is reachable with addressable
memory; panicking is preferred over silently wrong digests.

## Tests

- NIST CAVP SHAVS ShortMsg + LongMsg for all three (tests/data, from ring's
  vendored copy).
- ring `digest_tests.txt` including one-million-`a` repeat vectors, streamed.
- ring::digest oracle: 300 random lengths 0..4096 with random chunk
  partitions (including empty chunks); padding-boundary lengths
  (55/56/63/64, 111/112/127/128, ...).
- Direct AArch64 kernel vs portable kernel parity on random chaining values
  and 1-16 blocks; portable kernel checked against ring through manual
  padding so it is covered even where dispatch picks asm.
- Negative: single-bit message flips change the digest; clone independence.

## Performance (Apple M-series, default `asm`, heavy lane, not idle)

`cargo run --release --example sha2_bench`, 2026-12-13:

| algorithm | size | rock ns | ring ns | rock / ring |
| --- | ---: | ---: | ---: | ---: |
| SHA-256 | 64 B | 66.7 | 54.0 | 1.24x |
| SHA-256 | 1 KiB | 465 | 381 | 1.22x |
| SHA-256 | 16 KiB | 7172 | 5840 | 1.23x |
| SHA-512 | 64 B | 140 | 103 | 1.35x |
| SHA-512 | 1 KiB | 746 | 689 | 1.08x |
| SHA-512 | 16 KiB | 10025 | 10146 | 0.99x |

SHA-512 bulk throughput matches ring. SHA-256 bulk is ~20% slower: the gap
is in the block kernel (it persists at 16 KiB) and was not closed by full
unrolling. Likely causes to investigate with produced-assembly review:
instruction scheduling of `SU0/SU1` relative to the `H/H2` dependency chain
(OpenSSL/ring interleave the next `W+K` add and schedule ahead of the
current round pair) and register allocation of the 16 round-constant
vectors. Small-message overhead (64 B) also includes the volatile wipe of
state and buffer on drop, which ring does not do.
