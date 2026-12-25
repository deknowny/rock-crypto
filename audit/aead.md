# AEAD audit notes

Covers `src/aead/`.

## ChaCha20-Poly1305 (`src/aead/chacha20poly1305/`)

Written from RFC 8439 §2.8. How it works, its speed, stack use and sources: [chacha20-rfc.md](chacha20-rfc.md) and
[poly1305-rfc.md](poly1305-rfc.md). For callers:

- The length limit, `(2^32 - 1) * 64` bytes, is checked before anything is written.
- `open_in_place_detached` compares the tag before it decrypts for up to 256 bytes. A longer message is decrypted
  while it is authenticated, so the plaintext is in the caller's buffer before the comparison. On a mismatch the whole
  buffer is zeroed and `Error::AuthenticationFailed` returned. The buffer is borrowed exclusively until then, so the
  caller sees neither that plaintext nor the ciphertext of a forged message. The outcome itself is public.
- `Key` has no `Clone`/`Debug` and wipes on drop. `Tag` has no `PartialEq`.

### Tests

- RFC 8439 §2.8.2 explicit vector.
- ring `aead_chacha20_poly1305_tests.txt` (66 usable records: AD/IN padding
  edge cases, maximal nonce, BoringSSL regressions; the one 64-bit-nonce
  record is an expected failure that the `[u8; 12]` nonce type rules out).
- Wycheproof `chacha20_poly1305_test.json` (C2SP testvectors_v1, Apache-2.0):
  all 325 cases. 256 valid cases seal and open exactly; invalid 96-bit-nonce
  cases are rejected with a zeroed buffer; the remaining invalid cases use
  nonce sizes other than 96 bits and are unrepresentable in the API.
- ring oracle (`ring::aead::CHACHA20_POLY1305`): rock seal -> ring open and
  ring seal -> rock open on 300 random inputs.
- Tampering: every bit of ciphertext, tag, AAD and nonce; wrong key;
  truncated/extended AAD and ciphertext; bytes moved between AAD and
  ciphertext; all-zero tag. Every case fails and leaves a zeroed buffer.
- Length limit via `check_len_value` (a 256 GiB buffer cannot be allocated).

## Constant-time check (dudect)

`cargo run --release --example tag_compare_dudect`: both classes present an
invalid tag; class A differs in the first byte, class B in the last byte, so a
short-circuiting compare would make class A faster. 200 000 interleaved
samples, top 5% cropped, on an Apple M-series machine shared with other jobs, 2026-12-13, so the
`chacha20poly1305` row is of the former implementation:

| harness | mean A (ns) | mean B (ns) | Welch t |
| --- | ---: | ---: | ---: |
| `hmac::verify` (HMAC-SHA256, 64 B) | 249.43 | 249.33 | 0.343 |
| `chacha20poly1305` open (64 B) | 268.79 | 268.73 | 0.628 |

|t| is far below the 4.5 threshold. This is triage, not proof: rerun on an
idle, frequency-stable machine before relying on it, and inspect release
assembly of `constant_time_eq` for early exits when the compiler changes.

## AES-GCM GHASH backends (2026-12-16)

`src/aead/aes_gcm/ghash.rs` picks per key: `PMULL` (AArch64, Rust feature
`aes`), `PCLMULQDQ` + `SSSE3` (x86_64), else the portable ctmul64 code.

- Domain: RFC 8452 Appendix A. `H' = mulX_POLYVAL(ByteReverse(H))`, blocks
  are byte-reversed into little-endian polynomials; the running value is
  converted in and out of the GHASH byte order per call, which is exact
  because the identity holds for every prefix.
- Products: three-multiply Karatsuba, eight blocks (times `H^8..H^1`; sixteen
  with `VAES`) summed unreduced, then two 64-bit Montgomery folds with `0xc2 << 56`
  (`T + T0 p` cancels `T0` because `p = 1 mod x^64`). Powers are computed
  with the same `dot`, so `x^-128` factors line up.
- Constant time: only carry-less multiplies, XORs and fixed lane moves; the
  `mulX` carry is a mask. Key powers are wiped on drop.
- Tests: `ghash_backends_agree` (random and edge keys, every group remainder,
  inputs to 20 KB on both sides), `hardware_and_portable_aead_agree`, the
  McGrew-Viega vectors and the ring oracle. CI runs them on x86_64 and AArch64.

## AES-GCM in one pass (2026-12-24)

`src/aead/aes_gcm/fused.rs`: one call handles a whole message when both the AES
key and the GHASH key are for hardware instructions. Two passes remain for the
portable code, and the tests compare the two.

- Group: the AES rounds of eight registers of counter blocks, with one register
  of ciphertext multiplied in each of the rounds 1 to 8 and then the reduction: in
  round 9 on AArch64, before the last round in XMM and YMM registers, in round 5 and before
  the last round in ZMM registers. Both parts are written in turn, so also a CPU with a short
  reordering window runs them at the same time.
- Order: opening hashes the group it is about to decrypt, sealing the group
  before. The remaining blocks (at most seven and a partial one) share a batch
  with the mask of the tag, and the reduction with the length block.
- Counter: blocks 2 and up. `MAX_IN_OUT_LEN` keeps the 32-bit counter from
  wrapping onto a used block; the additions are on 32-bit lanes, so no carry
  reaches the nonce. Lanes beyond the end of the message are computed and not
  used.
- Partial block: copied to a zeroed 16-byte block. When sealing, the bytes past
  the end are set to zero again before the block is hashed.
- Widths on x86_64: XMM (`AES-NI`, `PCLMULQDQ`, `SSSE3`), YMM (`VAES`,
  `VPCLMULQDQ`, `AVX2`), ZMM (also `AVX512F`, `AVX512BW`). The key records the
  widest one that `crate::cpu` found, including that the system saves the
  registers; this is the safety argument for the `unsafe` calls. A message goes
  through 32 blocks per group in ZMM, 16 in YMM, then eight in XMM registers.
- Rounds on x86_64 (2026-12-25): each middle round of the eight registers of a group is one `asm!`
  block, with the instructions of one GHASH product between the fourth and the fifth register. From
  intrinsics the compiler took one register after the other through all rounds and kept the rest
  on the stack: 46 to 106 stack accesses per group, against 2 to 4 now. The products are in the
  rounds 1 to 8 for both key sizes; spreading them over the 13 rounds of AES-256 measured the same.
  `--cfg rock_gcm_width="xmm"` or `"ymm"` keeps the kernels narrower than the CPU allows, for checks
  and measurements; `scripts/kernels.py` tests that it does.
- Cycle count of a group on Zen 3, with the figures of uops.info: an AES round is one operation on
  pipe 0 or 1, two per cycle; `PCLMULQDQ`, also on YMM, is four operations, one instruction every
  two cycles, and one of them on pipe 1. A group of AES-128 in XMM registers has 80 rounds, 40
  cycles, and 26 carry-less multiplications, 52 cycles. All its operations on the four pipes take
  at least 67 cycles; measured are about 87, and 96 for the group of twice the size in YMM
  registers. With AES-256 it is 18 more in XMM registers, for 32 rounds more. The rest of the
  distance to the bound is not explained.
- The `asm!` blocks are for 64-bit pointers alone: with 32-bit ones (x32) the upper half of a
  register with a pointer is undefined, and the addresses use all of it. There, and under Miri, which
  does not run assembly, the rounds are intrinsics with the same accesses, so Miri checks those and
  not the `asm!` blocks. The blocks are covered by the tests at every width
  and by the inaccessible pages next to the message in `ct-check` (`memory`), which `deep.yml` runs
  for each width. AddressSanitizer sees the code around the blocks, not the accesses inside; their
  offsets into the round keys and the powers are constants below the length of the arrays.
- Key powers: a table with the highest power first, `H^16..H^1`, of which the
  last eight are computed without `VAES`. Consecutive blocks take consecutive
  entries at any width. The Karatsuba middle operands are precomputed.
- Constant time: AES and carry-less multiplications, XORs, additions of the
  public counter and fixed shuffles. Branches and addresses depend on lengths
  only. `ct-check` proves that for the XMM and AArch64 kernels on the compiled
  code; Valgrind does not know `VAES` and AVX-512, so for the wide kernels it
  rests on the source, which has the same structure.
- Memory: secrets that the compiler keeps on the stack are overwritten by
  `ClearStack` after the call. The wide kernels use up to
  2.9 KiB, depending on the compiler, so 3200 bytes are cleared, and 1664 below 256
  bytes, where those kernels do not run. On AArch64 short messages, below 128 bytes to seal and up to 256
  to open, have a kernel of their own with a small frame, for which 1088 bytes
  are enough; longer ones clear 1216. The end of a message is a function of its own,
  so that its buffers are not on the stack together with those of the groups. For a short message clearing costs as much
  as the encryption, so AArch64 zeroes whole cache lines with `DC ZVA` where
  `DCZID_EL0` permits it for 64 bytes, else and on Apple systems it uses plain
  stores, not `memset`. That code starts right at the caller's stack pointer: a compiled
  function may leave a gap of 8 bytes next to the register that it saves.
  `ct-check` (`residue`) looks for the key after sealing and opening at twelve
  lengths that reach every kernel.
- Unauthenticated plaintext: opening decrypts in the caller's buffer before the
  comparison, as ChaCha20-Poly1305 does. The buffer is borrowed exclusively
  until the function returns and is zeroed on failure.
- AArch64 products use `asm!` for `PMULL` and `PMULL2`: with the intrinsics LLVM
  splits the operands and moves key powers through general registers. The blocks
  only touch registers.
- Speed against two passes on shared CI runners, AES-256-GCM seal of 16 KiB:
  4324 to 1281 ns on an EPYC 9V45 (ZMM), 5511 to 2931 ns on an EPYC 7763 (YMM),
  5047 to 4504 ns on a Neoverse N2; 1350 bytes: 424 to 184, 565 to 328 and
  504 to 434 ns. Rough values; `bench.yml` with `compare` repeats them. With the rounds in
  `asm!` blocks, 16 KiB on the EPYC 7763, AES-256: sealing 3211 to 2182 ns in YMM and 6171 to 4139
  in XMM registers, opening 3702 to 2415 and 6481 to 4375; AES-128: sealing 2198 to 1902 and 4753
  to 3426, opening 2639 to 2133 and 4168 to 3781 (run 51724650078 of `bench.yml`).
- Sources for the schedule: the measurements of uops.info for `AESENC`, `VAESENC`, `PCLMULQDQ`,
  `VPCLMULQDQ`, `PSHUFB`, `PXOR`, `VBROADCASTI128` and `VMOVDQU` on Zen 2 to 4, Skylake and Ice
  Lake; AMD's Software Optimization Guide for Family 19h (56665, rev. 3.00), section 2.11, and for
  Family 17h models 30h and later (56305, rev. 3.00), on the pipes of the floating-point unit.
- Tests: all lengths to 1200 bytes and around larger groups, for both key sizes
  and each width the CPU has, against the portable code and ring, sealed and
  opened; a forged byte in every block; Wycheproof and random inputs against
  OpenSSL in `conformance`.
