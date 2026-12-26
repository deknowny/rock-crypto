# AES Audit Notes

## Scope

`src/aes` implements the AES-128 and AES-256 block cipher (FIPS-197) and, in
`src/aes/modes.rs`, the unauthenticated legacy modes needed by MTProto and its
neighbours:

- IGE (MTProto 2.0 messages, the auth-key handshake, RSA_PAD), with the
  MTProto/OpenSSL IV order `iv = C_{-1} || P_{-1}`;
- CTR with a 128-bit big-endian counter (`Ctr128BE`, OpenSSL `aes-*-ctr`),
  streaming at any byte granularity plus `seek`/`new_at` to an arbitrary byte
  offset (obfuscated2 transport, CDN file parts);
- CBC without padding, with the IV updated to the last ciphertext block so a
  stream can continue across calls (MTProxy middle-proxy framing);
- ECB over whole blocks (`encrypt_blocks`/`decrypt_blocks`) and single blocks.

AES-192 is not exposed; no current user needs it (the portable key expansion
supports it internally).

ring has no public IGE, CTR or CBC API (only AES-GCM and the QUIC header mask),
so ring comparisons are N/A for this module. Oracles are RustCrypto `aes`
(block cipher) and OpenSSL via the `openssl` crate (IGE, CTR, CBC).

## Portable backend

`src/aes/portable.rs` is an independent bitsliced design (not the
BearSSL/RustCrypto fixslice layout): four blocks in eight `u64` bit planes, byte
(row `r`, column `c`, block `k`) at bit `k + 4 (c + 4 r)`. Each AES row is a
16-bit field, so `ShiftRows` is a per-field rotation by `4 r` bits (seven masked
shifts per plane) and `MixColumns` gets "next row" as a 16-bit rotation of the
whole plane. Packing gathers bytes from public offsets into eight 64-bit words
and transposes each as an 8x8 bit matrix (three delta swaps).

`SubBytes` is the 113-gate Boyar-Peralta circuit, transcribed from the
published gate list (top linear layer, shared GF(2^4) nonlinear middle, bottom
linear layer with the 0x63 constant as XNORs). It is checked exhaustively
against an S-box computed by GF(2^8) exponentiation (`x^254`) plus the affine
map in the tests, and indirectly by every vector. `InvSubBytes` is
`A^-1 . SubBytes . A^-1` where `A^-1(x) = L^-1 x ^ 0x05`, which reuses the one
audited nonlinear circuit at the cost of 48 XORs. `InvMixColumns` is
`MixColumns` after the `circ(05, 00, 04, 00)` pre-multiplication.

Decryption uses the direct inverse cipher with the same round keys, so there is
no separate decryption schedule in portable mode.

Key expansion (FIPS-197 section 5.2) runs on bytes with `SubWord` through the
same bitsliced circuit, so it has no table either. The byte schedule is wiped
after bitslicing; the bitsliced schedule (`Sliced`) is wiped on drop.

Cost model: one bitsliced pass always processes four blocks. Sequential modes
(IGE both directions, CBC encryption, single blocks) use one lane and pay the
full four-block cost per block; CTR, CBC decryption and ECB fill all lanes.

### Constant-time notes (portable)

- All secret-data operations are `u64` AND/XOR/NOT/shift/rotate with constant
  shift amounts. No table lookups, no secret-indexed memory, no secret-dependent
  branches.
- Loops and `chunks_mut(4)` branch on public block counts only; the
  `group.len()` slicing for a partial final group depends on public length.
- `source_of` computes byte offsets from public loop indices only.
- CTR counters are public.

## AArch64 backend

`src/aes/asm/aarch64.rs` uses `core::arch::aarch64` intrinsics
(`vaeseq_u8`, `vaesmcq_u8`, `vaesdq_u8`, `vaesimcq_u8`) inside
`#[target_feature(enable = "aes")]` functions. Intrinsics were chosen over
`global_asm!` because LLVM already schedules `AESE`+`AESMC` pairs adjacently
(so Apple/Cortex cores fuse them) and keeps all round keys in `v` registers
once the kernel is monomorphised on the round count. The one exception is CTR
with AES-256, see "CTR kernels" below.

Dispatch: `Keys::empty` returns `None` unless
`cfg!(target_feature = "aes") || is_aarch64_feature_detected!("aes")`. A `Keys`
value is therefore a proof of availability and every `unsafe` call into a
`target_feature` function, as in `Keys::fill`, relies on that (one SAFETY comment
per call site).
Selection happens once per key from public CPU features. Portable-only builds
(`--no-default-features`, `--features portable`) do not compile the module.

Kernels:

- key expansion with `AESE(dup(w3), 0)` as `SubWord` (four equal columns make
  `ShiftRows` the identity), cross-checked against the portable expansion;
- equivalent-inverse-cipher keys via `AESIMC` for `AESD`;
- ECB and CBC decryption: 8 blocks interleaved round-major
  (`LANES = 8`), single-block tail;
- CTR: see "CTR kernels" below;
- IGE (both directions) and CBC encryption: sequential and latency bound. The
  chaining XORs are folded into the first round key (`k0 ^ input ^ pending`),
  so the dependency chain per block is only the `R` AES instructions and
  `R - 1` mix steps. IGE decryption cannot be pipelined across blocks
  (`P_i` depends on `P_{i-1}` before the cipher), so the "multi-block IGE
  decrypt" idea does not apply; the only parallelism available is across
  independent messages, which is a caller-level concern.

Constant time: AES instructions are data-independent in latency on ARMv8
cores; everything else is vector XOR, fixed lane moves and loads/stores at
public offsets.

## Zeroization

- `Sliced` (portable) and `asm::aarch64::Keys` wipe their schedules on drop
  with `zeroize::u64s` / `zeroize::bytes`.
- The portable key expansion wipes its word buffer, `SubWord` temporaries and
  the intermediate byte schedule.
- Portable block processing wipes the bitsliced state and lane copies after
  each four-block group; portable CTR wipes its keystream group; IGE wipes the
  previous-plaintext copy.
- `modes::Ctr` wipes its buffered keystream on drop and on `seek`.
- Key setup: `Schedule::empty` chooses the backend and holds no secret; `fill` then expands
  the key through a reference. Copies made while the value goes through constructors are
  copies of zeros, only the finished key is moved to the caller, and that inside the
  frames that are overwritten afterwards (`KEY_STACK`). AES-GCM does the same with the
  GHASH key and overwrites once for both. How large these frames are depends on what the
  compiler inlines, so `residue` also checks, for `new` and `from_slice`, that nothing
  below the overwritten part was used. The version before used about 3.5 KiB in `new` on
  AArch64 and overwrote 2560 bytes; now it is 4096 for both functions.
- The stack is overwritten after every operation on more than one block; `ct-check`
  (`residue`) looks for the key there after each mode.
- Not wiped: vector registers, the stack after a single block, values moved by the compiler or the
  caller, and caller-owned keys/IVs/data. The hardware kernels for a single block (`encrypt_one`,
  `decrypt_one`) load each round key when its round needs it, so none is on the stack, and
  `residue` finds none there.

## Tests

`src/aes/tests.rs`, run against both the default backend and the forced
portable backend (`new_portable`), so on AArch64 asm builds every vector is a
hardware-vs-bitsliced differential test as well.

- S-box and inverse S-box exhaustively against GF(2^8) inversion; bitslice
  pack/unpack round trip.
- FIPS-197 Appendix A.1/A.3 key expansion words; hardware expansion equals
  portable expansion for 200 random keys of each size.
- FIPS-197 Appendix B and C.1/C.3 block vectors (both directions).
- SP 800-38A F.1.1/F.1.5 (ECB), F.2.1/F.2.5 (CBC, incl. IV hand-off),
  F.5.1/F.5.5 (CTR, carry into byte 14).
- ACVP `ACVP-AES-CTR-1.0` (AES-128 and AES-256, the 65 cases with whole bytes, up to 240 of them), whole, in two pieces
  and from an offset: `conformance/src/bin/acvp.rs`, not in the unit tests.
- RustCrypto `aes` oracle: random keys, 0..=19 blocks (all lane/tail shapes),
  single-block decryption.
- OpenSSL `igetest.c` vector 1 (as carried in the `openssl` crate) and
  an `openssl::aes::aes_ige` oracle for random keys/IVs, 0..=40 blocks,
  AES-128/256, both directions; IGE error propagation property.
- OpenSSL CTR oracle with random lengths and random chunking; `seek` and
  `new_at` against slices of a 4 KiB keystream; 128-bit counter wrap
  (vs OpenSSL); offsets near `u64::MAX`.
- CTR where the counter passes 2^32, 2^64 and 2^128, with the carry at each of 70 consecutive blocks,
  and every length up to 1200 bytes at changing alignments, with guard bytes around the message.
  With `VAES` or `EOR3` all tests of CTR also run on the kernel without it.
- OpenSSL CBC (no padding) oracle with a random split into two calls.
- Negative: partial-block lengths return `InvalidLength { len }` and leave data
  and IV untouched in every block mode; wrong key-slice lengths return
  `InvalidKeyLength`; empty inputs are accepted; `Debug` is redacted.

AESAVS KAT/MCT files are not in this repository, so the
NIST coverage is FIPS-197, SP 800-38A and ACVP for CTR; the oracles cover the rest.

## Benchmarks (2026-12-13, Apple Silicon Mac under heavy shared load)

`cargo run --release --example aes_bench` with `ROCK_BENCH_MIN_MS=60`,
AES-256, ns per byte (lower is better). The Mac was running other build jobs,
so treat the numbers as rough; re-run on an idle machine before quoting them.
The `aes` rows build the modes over RustCrypto `aes` 0.9's block API (which
uses ARMv8 AES via its own detection in both builds). The `openssl` rows go
through the `openssl` crate and include `Crypter`/`AesKey` setup plus one
buffer copy per call, which dominates at 64 B. ring: N/A (no IGE/CTR/CBC API).

Hardware backend (default build):

| op | 1 KiB rock | 1 KiB aes | 1 KiB openssl | 16 KiB rock | 16 KiB aes | 16 KiB openssl |
| --- | --- | --- | --- | --- | --- | --- |
| IGE encrypt | 0.540 | 0.613 | 3.554 | 0.630 | 0.697 | 3.402 |
| IGE decrypt | 0.556 | 0.609 | 3.734 | 0.712 | 0.708 | 3.591 |
| CTR | 0.094 | 0.502 | 0.372 | 0.089 | 0.485 | 0.127 |
| CBC encrypt | 0.547 | 0.572 | 0.922 | 0.596 | 0.650 | 0.660 |
| CBC decrypt | 0.071 | 0.306 | 0.358 | 0.068 | 0.285 | 0.159 |

Key setup (AES-256): rock hardware 179 ns, `aes` 104 ns. The hardware
expansion stores both encryption and `AESIMC` decryption schedules as bytes
for wiping, which costs more than `aes`'s. This is a follow-up if per-message
MTProto key setup shows up in profiles.

IGE and CBC encryption are latency bound (about 0.6 ns/B means about 9.6 ns per
14-round block). That is at parity with the `aes` crate and about 5x faster
than OpenSSL's generic C IGE. CTR and CBC decryption use the 8-block
interleave and run at about 11-15 GB/s, ahead of OpenSSL's assembly CTR at
16 KiB on this loaded machine.

Portable backend (`--no-default-features`), rock rows only (16 KiB):
IGE encrypt 22.9, IGE decrypt 26.0, CBC encrypt 23.0, CTR 5.73, CBC decrypt
6.80 ns/B. Key setup is 1006 ns. Sequential modes pay for four lanes per
block. A fixsliced 2-block layout, or an x86_64 AES-NI backend, would be the
next step if portable throughput matters on servers.

## dudect-style results (2026-12-13, same loaded Mac, 60k samples)

`ROCK_DUDECT_SAMPLES=60000 cargo run --release --example aes_dudect`:

| backend | experiment | mean fixed ns | mean random ns | Welch t |
| --- | --- | --- | --- | --- |
| portable | block (fixed vs random plaintext) | 366.73 | 367.60 | -2.35 |
| portable | block-zero (zero vs random plaintext) | 368.61 | 368.78 | -0.56 |
| portable | key (expansion + block, fixed vs random key) | 1367.31 | 1366.03 | 1.38 |
| hardware | block | 16.65 | 16.50 | 0.90 |
| hardware | block-zero | 16.60 | 16.48 | 0.71 |
| hardware | key | 49.17 | 47.39 | 7.12 |

The portable backend stays under the 4.5 threshold in all three experiments.
The hardware key-setup experiment exceeds it: the fixed key is about 1.8 ns
*slower*. The expansion is `AESE`/XOR/shift only, with no data-dependent
branch or address. A fixed-class slowdown of that size on a loaded machine
looks like a measurement or allocation-pattern artifact rather than a key
dependence, but it is open. Re-run with a large sample count on an idle,
pinned machine and inspect the produced assembly of `Keys::fill` before
treating it as cleared.

## IGE decryption fused with SHA-256

`modes::ige_decrypt_sha256` equals `ige_decrypt` followed by hashing the
plaintext. Both chains are limited by instruction latency, so hashing one
64-byte group behind the decryption lets an out-of-order core run them at the
same time. Only decryption can be fused: when sending, the key itself depends
on the hash. The kernel takes whole hash blocks; the head, the tail, other
buffer fills and CPUs without both instruction sets take the two steps.
`ige_decrypt_sha256_equals_the_two_steps` compares with OpenSSL IGE and ring
SHA-256 for every kind of buffer fill.

## x86_64 backend (AES-NI, 2026-12-16)

`src/aes/asm/x86_64.rs` mirrors the AArch64 backend with
`AESENC`/`AESDEC`/`AESIMC` intrinsics: eight-block interleaving for ECB
and CBC decryption, sequential IGE and CBC encryption. Selected when
`aes`, `pclmulqdq` and `ssse3` are all present (one capability, since
AES-GCM needs all three; `backend::AES_CLMUL` without std). The encryption
schedule comes from the portable constant-time expansion, so no
`AESKEYGENASSIST` immediates are needed; decryption keys are `AESIMC` of the
inner keys. Every existing AES test runs on both backends
(`aes128_all`/`aes256_all`), and `x86_64_selects_aes_ni_when_present`
checks the selection against std detection.

## CTR kernels (2026-12-26)

`src/aes/asm/x86_64/ctr.rs` and `src/aes/asm/aarch64/ctr.rs`. Sources: SP 800-38A, FIPS 197, the
descriptions of the instructions by Intel, AMD and Arm, and for the number of blocks in flight the
latencies in <https://dougallj.github.io/applecpu/firestorm-simd.html>. The rounds for x86_64 are
those of the AES-GCM kernels (`src/aes/asm/x86_64/rounds.rs`).

What took time before, found by reading the compiled loops and by adding one change after the other:

- x86_64 used XMM registers alone, also where `VAES` does two blocks per instruction.
- From intrinsics the compiler carried one register after the other through all rounds and moved
  round keys and blocks to the stack and back: 51 accesses in one pass of the AES-256 loop. The rounds are
  one `asm!` block each now. Miri does not run assembly, and with 32-bit pointers the operands do not
  fit, so both use the same rounds from intrinsics.
- Blocks after the last whole group were encrypted one at a time, and then one more for a partial
  block. Now they are one batch of one, four or eight blocks.
- Every call overwrote 2 KiB of stack. The kernels need little of it, so it is 1024 bytes for CTR with
  the AES instructions. `residue` checks for 19 lengths, with both key sizes, and at the
  optimization levels 1, 2, 3, s and z that nothing below was used.
  With 512 bytes the deepest use was 182 bytes below them on x86_64 (level z) and 48 on AArch64
  (level z with fat LTO), and two pieces of the key were found on x86_64 (level z with fat LTO). So the
  kernels need up to about 700 bytes with this compiler, and the rest, about 320, is the margin
  for others. That was measured with AES-256, on AArch64 with `EOR3`.
- Counter blocks were made in general registers. They are made in vector registers now, with
  additions to the lower 64 bits only. A call in which these 64 bits overflow is split there, so the
  kernels never see the carry. That is a branch on the counter, which is public.
- On AArch64 `EOR3` of the SHA-3 extension XORs the last round key, the block and the keystream at
  once: 5 to 7 % at 16 KiB on Neoverse N2, nothing on Apple M1, measured with the compiler's order of
  the rounds. The loop is compiled twice, with and without it.
- The compiler made a function for the rounds, with the blocks passed in memory, when the loop and
  the code for the end both used it. They are a macro on AArch64.
- On AArch64 the rounds of AES-256 for eight blocks are `asm!` blocks, one per round, that load the
  round key and then take the registers in turn, each `AESE` with its `AESMC`. With the compiler's
  order 16 KiB took 2150 ns on Apple M1, with this one 1764. Why is not explained: both loops have
  the same AES instructions and keep the blocks in registers. For AES-128 the compiler's order was
  equal on M1 and 4 % faster on Neoverse N2, so it stays. The order for AES-256 costs 2 % on
  Neoverse N2 at 16 KiB, 2671 to 2729 ns. Miri and targets with 32-bit pointers use
  the intrinsics for both.

Nanoseconds before / after / OpenSSL, by message length in bytes, on virtual machines of GitHub Actions; the
minimum of five alternating runs of each program. OpenSSL is 3.5.5 on x86_64, 3.0.13 on Neoverse
N2 and 4.1.1 on the Mac. The Xeon changed its clock during the run, so its numbers are less certain.
These are from before the CPU was asked in the call (see below). After that the times for 16 bytes changed by less than
3 ns and those for 16 KiB by less than 4 %; 64 bytes from the middle of a block took 4 to 5.5 ns more on an EPYC 9V74,
still less than before this kernel.

| Processor | Key | 16 | 64 | 256 | 1024 | 4096 | 16384 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EPYC 7763 | 128 | 44 / 28 / 27 | 47 / 31 / 32 | 69 / 35 / 53 | 175 / 75 / 142 | 588 / 242 / 498 | 2234 / 912 / 1931 |
| EPYC 7763 | 256 | 48 / 33 / 30 | 52 / 36 / 36 | 90 / 40 / 60 | 245 / 96 / 166 | 858 / 319 / 588 | 3313 / 1223 / 2286 |
| Xeon 8573C | 128 | 24 / 19 / 23 | 29 / 20 / 27 | 50 / 24 / 49 | 160 / 75 / 134 | 578 / 207 / 476 | 2253 / 833 / 1850 |
| Xeon 8573C | 256 | 26 / 19 / 24 | 28 / 22 / 26 | 68 / 32 / 56 | 204 / 89 / 169 | 755 / 300 / 570 | 2707 / 1146 / 2444 |
| EPYC 9V74 | 128 | 39 / 27 / 22 | 43 / 31 / 27 | 62 / 32 / 46 | 155 / 68 / 125 | 518 / 215 / 443 | 1968 / 798 / 1716 |
| EPYC 9V74 | 256 | 43 / 32 / 24 | 45 / 33 / 28 | 79 / 36 / 51 | 212 / 85 / 142 | 744 / 282 / 506 | 2859 / 1074 / 1962 |
| Neoverse N2 | 128 | 29 / 24 / 28 | 34 / 27 / 36 | 59 / 52 / 63 | 169 / 147 / 176 | 607 / 529 / 630 | 2359 / 2054 / 2438 |
| Neoverse N2 | 256 | 33 / 26 / 29 | 40 / 30 / 38 | 68 / 62 / 75 | 206 / 189 / 216 | 754 / 697 / 788 | 2952 / 2729 / 3075 |
| Apple M1 | 128 | 35 / 26 / 37 | 38 / 25 / 23 | 56 / 41 / 39 | 125 / 102 / 102 | 402 / 345 / 356 | 1505 / 1320 / 1360 |
| Apple M1 | 256 | 40 / 30 / 19 | 44 / 28 / 25 | 70 / 49 / 53 | 176 / 130 / 131 | 597 / 456 / 478 | 2281 / 1764 / 1845 |

Tried and not used:

- ZMM registers, on a Xeon 8370C and a Xeon 6975P-C. At 16 KiB they gained at most 3 % over YMM registers. On the
  second one messages of 1024 and 4096 bytes from the start of a block took 20 % and 8 % less time, but
  about 1000 bytes with a partial block at an end took 20 % more; on the first 1024 bytes took 7 % more.
- Twelve and 16 blocks in flight on AArch64: not faster on Neoverse N2 or Apple M1.

Whether the CPU has `VAES` or `EOR3` is asked in the call (`cpu::vaes_ctr`, `cpu::eor3`), and only when
there is a whole group for them, with the CPU features and the registers that the operating system
saves. A field in `Keys` was tried first. With it the compiler no longer inlined `Keys::empty`, and
`expand` copied the 496 bytes of the empty key once more, for the other modes too. Now the instructions that
`expand` runs are those from before this change. Creating a key in ns, before, with the field, now (2026-12-26, minimum of
five alternating runs; AES-128, then AES-256):

| CPU | before | field | now | before | field | now |
|---|---|---|---|---|---|---|
| Xeon 8573C | 821 | 871 | 797 | 998 | 1090 | 1004 |
| Xeon 6975P-C | 672 | 716 | 671 | 864 | 895 | 851 |
| EPYC 9V74 | 729 | 761 | 740 | 890 | 913 | 881 |

In a second program, with other cases, the version with the field was at most 1.5 % slower on x86_64
(up to 4 % on the Neoverse N2 and 3 % on the M1). There the present one took, for
AES and AES-GCM keys, from 0.9 % less to 2.3 % more than before in seven runs on EPYC processors, up to
4.2 % more in an eighth, and up to 4.7 % more on the Xeon 8573C. With all functions aligned to 64 bytes the same versions became up to 6 % slower or faster,
so differences of this size also come from the place of the code.

For checks `--cfg rock_gcm_width="xmm"` turns `VAES` off and `--cfg rock_check_only_kernel="neon5"` or
`"neon8"` turns `EOR3` off; the unit tests also turn both off in a key. Valgrind knows neither, so
`ct-check` proves the constant time of the kernels without them; the others have the same structure.

The other modes were measured in the same runs. The loops of IGE, CBC and AES-GCM have the same machine code
before and after, but the times differ, and the cause is not known:

- Xeon 8573C: up to 11.7 % more for AES-128-GCM open of 16 KiB and 9.4 % more for CBC. Its clock may have changed
  during the run: in a later one on this model the differences were from -2.5 to 0.8 %.
- Neoverse N2: 9 to 11 % more for IGE decryption of 16 bytes with AES-256, up to 6 % for other short messages.
- EPYC 7763, 9V74 and 9V45: up to 5.7 % more in single runs, for AES-256-GCM, not in others.
- Apple M1: from 11 % less to 7.5 % more. CBC encryption of 256 bytes with AES-256 took 7 % more in
  every run of that program. In another program, which encrypts 256 bytes with the key at twelve places in memory,
  CBC took the same time before and after.
