# ChaCha20 Audit Notes

## Scope

`src/chacha20` implements RFC 8439 ChaCha20 with a 256-bit key, 96-bit nonce,
and 32-bit block counter. The public API exposes a one-block keystream helper
and an in-place stream XOR helper.

The portable backend is the source-of-truth backend. AArch64 default `asm`
builds have naked functions for one block and for streams of several blocks
(`asm/aarch64/*.s`). The AEAD, and streams on x86_64 and on AArch64 with SVE2,
use the kernels in `lanes.rs`, see "Kernels of the AEAD" below. Rust owns key
parsing, counter overflow checks, public-length tail selection, and key
zeroization.

## Constant-Time Notes

The portable block function uses fixed add/xor/rotate operations over 32-bit
words. It has no secret-indexed tables and no branches on key, nonce, counter,
or message bytes. The stream interface branches only on public buffer length
and rejects counter wrap before generating keystream.

The AArch64 one-block backend uses row-vector NEON arithmetic for the same
ChaCha20 column/diagonal schedule. Its vector lane rotations are fixed
immediate permutations, not data-dependent indexing.

The AArch64 stream backend processes five complete blocks per main group: four
blocks in NEON lanes and one block in scalar integer registers. Each NEON
register holds one ChaCha state word across four consecutive public counters,
while the scalar block uses the preceding counter. This follows the medium-size
vendor scheduling idea where NEON and IALU work are interleaved so both
execution domains can make progress. Branches depend only on public buffer
length and public group count. Output transposition uses `zip1`/`zip2` plus
packed vector XOR/stores for the NEON blocks; the scalar block is XORed with
fixed-offset word loads/stores.

The x86_64 stream backend branches only on public message length and CPU
features. Its AVX-512, AVX2 and SSE2 kernels use fixed-lane add/xor/shift operations and
fixed output stores. They do not branch on key, nonce, counter, or message
bytes. The x86_64 one-block public helper remains portable because single-block
SIMD setup did not show a useful win.

This is a code-review statement, not a formal proof. Future codegen reviews
should inspect produced AArch64 assembly for the block function and confirm the
hot loop remains add/eor/rotate-or-shift/permutation operations with no
secret-dependent memory access.

## Zeroization Notes

`Key` owns copied key bytes and wipes them on drop through `crate::zeroize`.
For public-length tails, `apply_keystream` wipes each temporary 64-byte
keystream block after XORing it into the caller buffer. Full AArch64 asm groups
keep keystream in SIMD/GPR registers and XOR directly into the caller buffer,
so there is no Rust-owned keystream array to wipe. Wiping remains
best-effort: volatile zeroization in asm builds prevents ordinary dead-store
removal, but it cannot erase register copies, stack spills, moved temporaries,
or caller-owned key material.

`Nonce` is not treated as secret, but nonce uniqueness is part of the API
contract. Reusing the same `(key, nonce, counter block)` repeats keystream and
breaks confidentiality.

## Tests

Current tests cover:

- RFC 8439 section 2.3.2 block-function vector.
- RFC 8439 section 2.4.2 encryption vector.
- In-place stream XOR round trip over a non-block-aligned message.
- Counter overflow rejection at the `u32::MAX` boundary.
- AArch64 differential check comparing dispatched NEON block output against the
  portable backend for several counters when that backend is compiled.
- x86_64 differential checks comparing dispatched streaming output and the
  direct SSE2 four-block boundary against portable output when that backend is
  compiled.

## Vendor Study

Reviewed files:

- `openssl: crypto/chacha/asm/chacha-armv8.pl`
- `aws-lc: crypto/chacha/asm/chacha-armv8.pl`
- `boringssl: crypto/chacha/asm/chacha-armv8.pl`
- `ring: crypto/chacha/asm/chacha-armv8.pl`
- `ring: src/aead/chacha.rs`
- `aws-lc: crypto/chacha/chacha.c`
- `boringssl: crypto/chacha/chacha.cc`

The AArch64 raw ChaCha20 implementations in OpenSSL, AWS-LC, BoringSSL, and
ring are all from the CRYPTOGAMS-family ARMv8 design. The important difference
from `rock` is not just that vendors use NEON. They use different kernels for
different public lengths and deliberately mix scalar integer work with vector
work.

Vendor dispatch:

- ring uses the AArch64 NEON FFI path only for `len >= 193` bytes
  (`NEON_MIN_LEN = 192 + 1`). Shorter messages use the no-hardware scalar path.
- AWS-LC and BoringSSL call `ChaCha20_ctr32_neon_capable(in_len)` before the
  NEON path, then fall back to `ChaCha20_ctr32_nohw`.
- OpenSSL's ARMv8 dispatcher also avoids NEON for short input and has a
  separate SVE path when available.

Vendor kernel structure:

- For medium buffers, OpenSSL's `ChaCha20_neon` is a `4xNEON + 1xIALU` design.
  It computes several vector blocks while also computing one scalar block in
  general-purpose registers. This keeps both NEON and integer execution
  resources busy.
- For large buffers, OpenSSL's `ChaCha20_512_neon` uses a `6xNEON + 2xIALU`
  design over 512-byte chunks. The source comments record this as a deliberate
  tradeoff: `4xNEON + 1xIALU` wins on many client cores, while `6xNEON + 2xIALU`
  helps some server cores enough to keep both paths.
- The vendor loops keep invariant key/counter vectors live or spilled in a
  compact stack area once, then update the vector counters by group. `rock`
  currently rebuilds all broadcast key words and constants for each 4-block
  group.
- Vendor code interleaves round work from multiple independent blocks. `rock`
  runs one 4-lane vector state, which leaves less independent work to hide
  rotate/add/eor latency.
- Vendor rotation by 8 bits uses a byte-table instruction (`tbl`) with a
  preloaded `.Lrot24` table in the NEON paths, while 16-bit rotation uses
  `rev32` and 12/7 use `ushr` + `sli`. `rock` uses `rev32` for 16 and
  `shl`/`ushr`/`orr` for 12/8/7; replacing rotate-8 with table rotation is a
  concrete experiment.

Output/XOR/store schedule:

- OpenSSL transposes vector lanes with `zip1`, `zip2`, and `zip*.64`, then uses
  packed vector loads/stores (`ld1`/`st1`) for most vector blocks.
- OpenSSL scalar blocks use `ldp`/`stp` pairs and pack two 32-bit words into
  one 64-bit register before XOR/store.
- `rock` currently extracts every output word with `umov`, then does scalar
  `ldr/eor/str`. For four blocks this is 64 lane extractions plus 64 scalar
  memory operations per group. That is the clearest reason the current kernel
  trails vendor raw ChaCha20 on long buffers.

Tail handling:

- Vendors keep tail handling inside the assembly function. They store a
  generated partial block to stack and XOR byte-by-byte only for the final
  public-length remainder.
- `rock` returns from asm after complete 4-block groups and handles 0..3 full
  blocks plus partial tail in Rust portable code. This is simpler and safer,
  but costs extra calls/setup for non-multiple-of-256 inputs.

What this implies for `rock`:

1. Replace the `umov` scalar store schedule with a vendor-style transpose and
   vector XOR/store schedule. Done: `xor4.s` now uses
   `zip1`/`zip2` plus vector `ld1/eor/st1` for complete 4-block groups.
2. Use a vendor-style byte table for rotate-by-8 instead of three
   `shl/ushr/orr` instructions. Done: the AArch64 asm now loads a fixed
   `[3,0,1,2,...]` permutation table and uses `tbl` in the round macro.
3. Preserve ABI-required SIMD state. Done: the stream kernel now saves/restores
   `d8..d15`, matching the AArch64 calling convention. This is required even
   though it costs a little prologue/epilogue work.
4. Add a public-length threshold similar to ring (`>=193` or `>=256`) so small
   buffers stay on the best short-message path. Not done yet; the current
   public API still routes through the asm-enabled wrapper and pays default
   zeroization costs.
5. Avoid rebuilding constants and broadcast key words for every 4-block group.
   Not done yet; vendor code keeps invariant vectors live or offloaded once and
   only advances counters.
6. Implement a real `4xNEON + 1xIALU` kernel before a larger `6xNEON + 2xIALU`
   kernel. Done for the medium path: `xor5.s` processes
   counter `c` in scalar GPRs and counters `c+1..c+4` in NEON lanes. The scalar
   and vector quarter-rounds are paired inside each double-round, which is the
   key scheduling property missing from the previous pure 4-block NEON kernel.
7. Treat `6xNEON + 2xIALU` and SVE as CPU-selected work. The accepted long path
   now has a rock-native `xor8.s` 512-byte boundary: six
   horizontal NEON blocks plus two scalar IALU blocks. The first sequential
   version was slower; the accepted version follows the vendor half-schedule:
   five NEON double-rounds are interleaved with a complete scalar block, that
   scalar block is stored, then the remaining five NEON double-rounds are
   interleaved with the second scalar block. This keeps the 512-byte ABI
   boundary under rock's control while reproducing the important vendor
   scheduling idea.
8. Avoid leaving complete 64-byte blocks on the portable tail when an asm group
   can consume them. Done for the most visible `5n + 3` case: the dispatcher
   trades one 5-block group for two 4-block groups, so 512-byte inputs no
   longer become `5 asm blocks + 3 portable blocks`. Broader greedy
   minimization was tested, but routing 1024-byte inputs to four pure `xor4`
   groups was slower than the mixed 4+1 path plus one portable block on this
   Apple Silicon sample.
9. A direct OpenSSL/CRYPTOGAMS generated-asm import was rejected. Pulling the
   generated label graph into `global_asm!` is too risky for this crate's ABI
   boundary: the upstream function shares stack layout, tail labels, platform
   feature dispatch, and generated preprocessor assumptions. The accepted path
   must be rock-native assembly with a narrow Rust-owned API and explicit tests.
   Vendor code remains a design reference only.
10. A first rock-native `6xNEON + 2xIALU` sketch was rejected before commit.
    The attempted 512-byte grouping exposed two hazards that now have explicit
    coverage: half-round accounting is easy to get wrong, and seemingly faster
    feed-forward/transposition changes can still produce incorrect long-stream
    output. `src/chacha20/tests.rs` now has an AArch64 long-stream differential
    test covering `192, 256, 320, 384, 511, 512, 513, 1024, 4096` bytes against
    the portable backend. Future 512-byte work must pass that test before any
    benchmark result is considered meaningful.
11. Dispatching the earlier source-only horizontal `xor6` kernel for long
    messages was re-tested and rejected. It remained correct, but measured
    around `0.47-0.48 ns/B` for long buffers on the local Apple Silicon sample,
    slower than the mixed path. Routing long messages through pure `xor4`
    groups was also slower, around `0.52 ns/B`. The production dispatcher now
    uses `xor8` for complete 512-byte groups, then falls back to the proven
    `xor5`/`xor4` tiling plus portable tail for the remainder.
12. `xor5` now hoists the four constant broadcast vectors out of the per-group
    loop. This is a narrow version of vendor setup amortization: it does not
    change the round schedule, but it removes repeated constant construction
    from every 320-byte group. Local long-buffer measurements improved from the
    previous `~0.438-0.446 ns/B` range to about `0.429-0.433 ns/B`.
13. The `xor8` 512-byte path has one rejected and one accepted form. The
    rejected form grouped two scalar blocks plus six NEON blocks, but ran the
    scalar work mostly outside the NEON latency window; it measured around
    `0.54-0.56 ns/B`. The accepted form splits the NEON work into upper/lower
    five-double-round halves and interleaves each half with a full scalar
    block. Local long-buffer measurements improved to about `0.337-0.343 ns/B`,
    which is competitive with raw AWS-LC/OpenSSL on this Apple Silicon sample.
14. A follow-up vendor comparison found two additional useful changes. First,
    `xor8` now keeps feed-forward sigma/key/nonce vectors live across the
    512-byte outer loop instead of rebuilding them for each of the six NEON
    blocks. Second, the Rust dispatcher no longer greedily consumes every
    possible 8-block group when that would strand 2, 3, 6, or 7 blocks on
    a slower tail; it gives one 8-block group back to the `xor5`/`xor4` tiler
    so combinations such as `5+5`, `5+5+4`, and `5+5+5` can cover more
    complete blocks in asm. One-block tails after an `xor8` group are now
    handled inside the same `xor8` assembly frame, mirroring the AWS-LC pattern
    where the 512-byte loop falls through to an in-frame scalar/NEON tail
    instead of returning to the caller for a fresh setup. A two-register
    `ld1/st1` store experiment was also tested and rejected: it needed
    clobbering/restoring the `v27` rotate table and did not beat the simpler
    one-register store path.
15. Tail smoothing experiments after that rejected two more ideas and accepted
    one narrow one. Disabling `xor8` below 1024 bytes made 512, 768, and 1024
    bytes worse. Routing single full tail blocks through the one-block asm
    function was also worse than the portable block because of call and
    temporary-keystream overhead. Reusing the existing horizontal `xor6` kernel
    only when the post-`xor8` remainder is at least 11 blocks and congruent to
    `1 mod 5` is useful: it turns `11 = 6+5` and `19 = 8+6+5` style tails into
    all-asm coverage without using the slower standalone `xor6` for a lone
    384-byte group. A direct greedy `xor8 + portable one-block tail` split was
    also rejected for `rem == 1`: it was slower than the previous non-greedy
    tiler. The accepted AWS-inspired fix is different: keep `rem == 1` inside
    `xor8` and run one scalar block before returning. On the local Apple
    Silicon sample this changes 1088 bytes from roughly `0.420 ns/B` to
    `0.379 ns/B`, essentially matching the raw AWS-LC row in the same run.
16. Rests of two or three blocks, which no kernel above takes, go through the
    four-block kernel and a temporary buffer: it takes about as long as two
    scalar blocks. A single block stays scalar.

## x86_64 Backend Notes

The x86_64 code uses Rust `core::arch` intrinsics. Streaming dispatch is:

- groups of 1024 bytes on CPUs with AVX-512 IFMA (16 blocks), groups of 512
  bytes with AVX-512VL or AVX2 (eight): a register per state word;
- groups of 256 bytes and any shorter rest: four blocks. With AVX2 a register
  holds a row of the state of two blocks (`rows!` in `lanes.rs`), without it a
  state word of four blocks (SSE2).

There is no scalar path: with the dependencies between the rounds four blocks in
rows take about as long as one, so a rest of any length costs one call into a
temporary 256-byte buffer, wiped afterwards. The counter may wrap in blocks past
the end of the message, which are not used.

SSE2 is baseline on x86_64; the others are checked at run time.

Before the four-block kernel in rows, on a Ryzen 9 9950X with
`RUSTFLAGS="-C target-cpu=native"`, ns/byte:

| bytes | rock x86_64 | RustCrypto | AWS-LC sys | OpenSSL-rs |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 2.179 | 1.791 | 1.119 | 4.410 |
| 256 | 1.900 | 0.545 | 0.614 | 2.176 |
| 512 | 0.276 | 0.490 | 0.310 | 1.330 |
| 1,024 | 0.273 | 0.473 | 0.307 | 0.579 |
| 4,096 | 0.271 | 0.463 | 0.303 | 0.258 |
| 65,536 | 0.263 | 0.449 | 0.305 | 0.155 |

## Local AArch64 Benchmarks

Local Apple Silicon sample, `ROCK_BENCH_MIN_MS=150`, release build. The
`rock zip/tbl` column is the previous pure 4-block NEON kernel; `rock current`
uses the 512-byte 6+2 half-schedule for complete 8-block groups, then the
mixed 4+1, selected 6-block tail smoothing, and 4-block kernels for tails, with
the non-greedy tiling described above. Raw ChaCha20 rows are directly
comparable by checksum. AEAD rows include ChaCha20-Poly1305 seal overhead and
are kept as practical context, not as raw stream-cipher equivalents.

| bytes | rock zip/tbl | rock current | RustCrypto | AWS-LC raw | OpenSSL-rs raw | ring AEAD seal | aws-lc-rs AEAD seal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.332 | 1.378 | 3.095 | 1.072 | 4.697 | 2.304 | 2.531 |
| 128 | n/a | 1.266 | 3.072 | 1.032 | 2.894 | 1.236 | 1.353 |
| 192 | n/a | 1.208 | 3.037 | 0.738 | 1.906 | 0.904 | 0.991 |
| 256 | n/a | 0.609 | 3.046 | 0.557 | 1.464 | 0.740 | 0.808 |
| 320 | n/a | 0.449 | 3.040 | 0.879 | 1.156 | 0.940 | 0.990 |
| 448 | n/a | 0.630 | 3.017 | 0.634 | 1.129 | 0.731 | 0.760 |
| 512 | n/a | 0.356 | 3.022 | 0.353 | 0.807 | 0.655 | 0.708 |
| 640 | n/a | 0.446 | 3.018 | 0.467 | 0.837 | 0.696 | 0.722 |
| 704 | n/a | 0.471 | 3.027 | 0.460 | 0.784 | 0.660 | 0.676 |
| 768 | n/a | 0.416 | 3.021 | 0.430 | 0.728 | 0.631 | 0.644 |
| 960 | n/a | 0.445 | 3.028 | 0.496 | 0.712 | 0.625 | 0.648 |
| 1,024 | 0.528 | 0.348 | 3.015 | 0.359 | 0.579 | 0.599 | 0.611 |
| 1,088 | n/a | 0.379 | 3.021 | 0.380 | 0.594 | 0.572 | 0.593 |
| 1,216 | n/a | 0.417 | 3.044 | 0.423 | 0.597 | 0.535 | 0.554 |
| 1,536 | n/a | 0.344 | 3.015 | 0.359 | 0.501 | 0.526 | 0.525 |
| 2,048 | n/a | 0.342 | 3.018 | 0.357 | 0.463 | 0.519 | 0.538 |
| 4,096 | n/a | 0.342 | 3.023 | 0.357 | 0.401 | 0.485 | 0.489 |
| 8,192 | n/a | 0.342 | 3.034 | 0.344 | 0.363 | 0.472 | 0.464 |
| 16,384 | 0.523 | 0.339 | 3.003 | 0.349 | 0.350 | 0.465 | 0.466 |
| 65,536 | 0.536 | 0.341 | 3.032 | 0.357 | 0.350 | 0.469 | 0.464 |
| 1,048,576 | 0.529 | 0.336 | 3.007 | 0.350 | 0.339 | 0.458 | 0.458 |

The mixed 4+1 kernel gave the first clear long-message improvement over the
pure 4-block NEON kernel, roughly `0.53 ns/B` to `0.44 ns/B`. The 512-byte 6+2
half-schedule lowered long buffers to roughly `0.34 ns/B`, and feed-forward
caching plus non-greedy tiling keeps long buffers around `0.33-0.35 ns/B` on
this machine. The selected `xor6` tail smoother reduces the worst `11/19`
block steps, but it does not remove every step: sizes that cannot be represented
cheaply by `8/6/5/4` still pay for a small tail. Rock is close to the raw vendor
ChaCha20 rows for 512-byte and larger inputs; small inputs are still dominated
by call/setup/tail policy and are not the target of the 512-byte kernel. AEAD
rows are slower because they include authentication and are listed only for
practical context.

Future AEAD work should add ChaCha20-Poly1305 round trips against `ring`,
OpenSSL, AWS-LC, or BoringSSL, plus tamper/failure tests once authentication is
wired in.

## Kernels of the AEAD

Written from RFC 8439 and the instruction references. `src/chacha20/kernel.rs`
chooses them by CPU and length; `asm/vertical.rs` holds what does not depend on
the registers, `asm/*/lanes.rs` the operations on them.

| CPU | group | rounds |
| --- | ---: | --- |
| AVX-512 IFMA | 16 blocks | ZMM, `VPROLD` |
| AVX-512VL | 8 | YMM, `VPROLD`, 32 registers |
| AVX2 | 8 | YMM, registers assigned by hand in `asm!` |
| SVE2 | 4 | `XAR` on the low 128 bits, whatever the vector length |
| NEON | 4 | `REV32`, `TBL`, `SHL` and `SRI` |
| other | 4 | SSE2 or portable code, not interleaved |

A register holds a state word of all blocks of a group. Between the double
rounds the kernel absorbs a part of the ciphertext with Poly1305, which uses the
integer multiplier (with IFMA: the vector one). Sealing hashes the group before,
opening the current one before it is decrypted.

The blocks that fill no group come from one batch, together with block 0 for the
key of the tag and the keystream for a partial block at the end: `[0, 1, ...,
n mod g, n + 1]`. The kernels for a batch take any counters. A batch is computed
whole; blocks past those used are never read.

- Every message block has the counter of its position plus one, in the batch or
  in a group. `check_len` keeps that below 2^32; counters of unused blocks may
  wrap.
- On x86_64 a batch of up to six blocks has a row of two blocks in a register
  instead: two, four and six blocks take 100, 128 and 143 ns on an EPYC 7763, eight
  with a word in a register 161 ns.
- State indices are constants. With indices taken from arrays LLVM kept the
  state in memory, and the kernel was slower than two passes.
- On AArch64 the shift and insert is written with `asm!`, because LLVM turns
  the intrinsic into a shift and accumulate. On x86_64 the shuffles that rotate
  are, because LLVM replaced one of them with two.
- No branch or address depends on the key, the keystream or the data.
- Tried and dropped: hashing two groups behind when sealing; groups of five, six
  and eight blocks on AArch64 (NEON with general registers, two sets of NEON
  registers, and SVE2 with general registers). Eight blocks with NEON were about
  15% slower than four on Neoverse V3. On an Apple M1 they may be faster for
  long messages, but the machine was too noisy to tell, and they needed more
  stack than is cleared.
- `aead_kernels_match_single_blocks`, `every_kernel_matches_ring_at_every_length`
  and `every_kernel_refuses_a_change_in_any_block` run every kernel the CPU has.
