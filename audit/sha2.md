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
the feature, the portable function runs.

On x86_64 with `asm`, SHA-256 uses the SHA extensions (`src/sha2/shani.rs`)
when CPUID reports `SHA` and `SSSE3`. The kernel follows the instruction
definitions in the Intel SDM. `sha_extensions_match_portable_compression`
checks it against the portable code.

SHA-384 and SHA-512 use `src/sha2/avx2.rs` on x86_64 with `asm` when CPUID reports AVX2,
BMI1 and BMI2 and the operating system saves the YMM state (checked by the standard library, or by
`src/backend/x86.rs` without it). Everything else on x86_64 runs the portable code.

## SHA-512 on x86_64

The portable code spent its time on three things: the schedule on general registers (about 15 of
some 40 operations of a round), rotations of the sixteen-word ring and of the eight working variables
in a loop of single rounds, and values that did not fit in the registers and went to the stack.

The kernel (`compress512_avx2`):

- The schedule is computed on XMM registers, two words at a time, sixteen words ahead of the rounds.
  `W[t]` needs sigma 1 of `W[t - 2]`, so two is the most that needs no second step. On AMD these
  instructions do not take the ports of the rounds at all.
- The 80 rounds are unrolled by 16 with the working variables renamed instead of moved. A round has 24
  instructions: three `RORX` for each big sigma, `ANDN` for one half of Ch. The halves of Ch have no bit in
  common and are added separately. Maj uses `b ^ c`, which is `a ^ b` of the round before.
- The rounds are `asm!` blocks of one round, with registers chosen by the compiler. The same operations in Rust
  took 4 to 15 % longer: the compiler reorders the additions and spills working variables.
  Miri, and x86_64 with 32-bit pointers, use the operations in Rust.

Candidates for one block of a 16 KiB message, in ns, fastest of 30 passes in turn on one machine per column
(runs 51873824252 and 51874547966):

| | Xeon 8573C | Xeon 6973P | EPYC 7763 | EPYC 9V74 | EPYC 9V45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| portable | 324 | 227 | 356 | 306 | 201 |
| scalar schedule, `RORX` and `ANDN`, unrolled | 226 | | 254 | 220 | |
| XMM schedule, rounds in Rust | 216 | 171 | 196 | 171 | 118 |
| XMM schedule, rounds in `asm!` with an address per word | 197 | 156 | 181 | 157 | 104 |
| **the same with constant offsets (the kernel)** | | 164 | 176 | 152 | 103 |
| YMM schedule, four words in two steps | | 165 | 173 | 152 | 103 |
| YMM schedule for two blocks at a time | 191 | 154 | 183 | 160 | 108 |
| XMM schedule with AVX-512VL | | 149 | not present | 148 | 103 |

On the Xeon 6973P the kernel measured 5 % slower than the variant with an address per word at 16 KiB, but equal
or faster at one to eight blocks; at 16 KiB it is the faster one on the EPYC 7763 and 9V74, and equal on the 9V45.

Not taken, and why:

- Two blocks at a time: slower for two and three blocks on every AMD processor measured, and it keeps 1280
  bytes of message words on the stack instead of 128.
- Four words at a time: 6 to 9 % faster for two and three blocks on the EPYC 7763 and within 2 % elsewhere on AMD,
  but 5 to 7 % slower for one to eight blocks on the Xeon 6973P.
- AVX-512VL (`VPRORQ`, `VPTERNLOGQ`): up to 9 % on Intel and 3 % on AMD. It would be a second kernel that
  Valgrind cannot check.
- An order of additions in the assembly that makes the new `e` one step earlier: no gain, one more instruction.
- The SHA-512 instructions (`VSHA512RNDS2`, `VSHA512MSG1`, `VSHA512MSG2`): no machine of the CI has them, so
  a kernel could not be tested.

Whole operations before and after, and ring 0.17.14, in ns (fastest of 12 rounds in turn, one machine per
column; run 51875224574):

| | Xeon 8573C | EPYC 7763 | EPYC 9V45 |
| --- | ---: | ---: | ---: |
| SHA-512, 64 B | 398 → 262 (ring 272) | 426 → 239 (283) | 245 → 150 (167) |
| SHA-512, 128 B | 790 → 484 (497) | 785 → 428 (536) | 443 → 250 (312) |
| SHA-512, 256 B | 1097 → 695 (714) | 1153 → 620 (773) | 664 → 359 (450) |
| SHA-512, 1 KiB | 3186 → 1960 (2025) | 3314 → 1686 (2196) | 1852 → 987 (1268) |
| SHA-512, 16 KiB | 45053 → 27206 (28147) | 46411 → 23004 (30580) | 25594 → 13374 (17607) |
| HMAC-SHA-512, 32 B | 865 → 513 (538) | 845 → 479 (572) | 482 → 274 (336) |
| PBKDF2-HMAC-SHA-512, 100 iterations | 83919 → 52463 (55071) | 86020 → 48597 (58851) | 48340 → 28470 (34639) |
| Ed25519 signature, 64 B | 14995 → 14512 | 15708 → 15141 | 9553 → 9362 |

On the Xeon 8370C of the same run ring is still about 2 % faster for short inputs: it takes 263 ns against 268 here for
64 bytes, 524 against 535 for HMAC of 32 bytes, 53646 against 54626 for PBKDF2.

Sources: FIPS 180-4 for the algorithm; the Intel SDM, volume 2, for `RORX`, `ANDN`, `PALIGNR`, `PSHUFB`, the
shifts and the CPUID bits (leaf 7, EBX: BMI1 is bit 3, AVX2 bit 5, BMI2 bit 8); Intel's list of instructions with
data operand independent timing. No other implementation was read; ring was only run.

## Unsafe boundary

Unsafe appears only in `asm/mod.rs`, `shani.rs` and `avx2.rs`: calls into the `#[target_feature]`
kernels (guarded by detection; `debug_assert!` re-checks), and `vld1q`/`vst1q`
loads/stores from references of exactly 16 bytes / 4 words / 2 words. Each
block has a SAFETY comment. In `avx2.rs` these are the 16-byte loads and stores and the `asm!`
block of a round, which reads one word of a local array at a constant offset. Portable builds compile the module out and the
crate is `forbid(unsafe_code)`.

## Constant time

No data-dependent branches, indices or tables in either backend; round
constants are loaded at fixed offsets. The ARMv8 SHA instructions are in Arm's
DIT (data-independent timing) instruction list, and Intel lists every instruction of the x86_64 SHA-512
kernel that handles data as having data operand independent timing; both promise it only in a mode of the processor
that this crate does not set (README.md). `ct-check` runs that kernel under Valgrind. Message length and `update`
boundaries are public (buffering/padding branch on them).

## Zeroization

Contexts wipe chaining values (`zeroize::u32s`, newly added, and `u64s`) and
the block buffer on drop; the portable kernel wipes its local schedule each
block. The x86_64 SHA-512 kernel wipes its sums of words and constants, once per call, and
reads the chaining value again from the context instead of keeping a copy on the stack. `Digest` wipes its buffer on drop. Vector registers holding state in
the asm kernels are not wiped (same caveat as other backends).

## Length limits

SHA-256 panics if the total input reaches 2^61 bytes (2^64 bits), SHA-512 if
the u64 byte counter would overflow. Neither is reachable with addressable
memory; panicking is preferred over silently wrong digests.

## Tests

- NIST CAVP SHAVS ShortMsg + LongMsg for all three (tests/data, from ring's
  vendored copy).
- NIST CAVP SHAVS Monte Carlo for all three, 100,000 chained digests each.
- Every SHA-512 kernel that the machine has, called directly: SHA-384 and SHA-512 against ring at all
  lengths 0..=1024, whole and in random pieces, at changing alignments; and against the portable code on random
  chaining values. `scripts/kernels.py` also runs all tests with AVX2 hidden and with AVX-512 hidden, and
  a test checks that this choice reaches SHA-512.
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

SHA-512 bulk throughput matches ring there. SHA-256 bulk was
~20% slower when this table was made: LLVM copied the operand of `SHA256H`,
which put a register copy into the dependency chain of the rounds. The kernel
now copies the value needed only by `SHA256H2` (`four_rounds`), and on the
AArch64 Linux runner 16 KiB went from 0.603 to 0.474 ns/B (ring: 0.465).
Small-message overhead (64 B) also includes the volatile wipe of
state and buffer on drop, which ring does not do.
