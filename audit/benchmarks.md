# Benchmarks: earlier figures

The current table is in `README.md`; its data, with every pass, is in `audit/benchmarks.json`.
`scripts/bench-table.py` writes both from one run of `bench.yml` (`what=table`), and CI fails when
the measured code has changed since.

What follows is the section of `README.md` as it was until 2026-12-25. Its columns come from
different days, versions and processors, so they show the course of the work and are not a
comparison with the current table. The leak it mentions is described in `README.md`, under constant
time. Its ratios for AES-CTR are too good: every call of OpenSSL was timed with a new context and
copies of the data.

Measured by the `bench.yml` workflow on GitHub runners (Rust 1.100.1, `--release`): x86_64 — `ubuntu-latest`,
AArch64 Linux — `ubuntu-24.04-arm`, Apple Silicon — `macos-latest` (macos-26-arm64). The Linux columns
show 2026-12-13 → 2026-12-23, the P-256 rows 2026-12-13 → 2026-12-24. The Apple Silicon column is from 2026-12-13, before the hardware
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
| ChaCha20-Poly1305 seal, 64 B | ring | 1.29× → 1.85× | 1.82× → 1.74× | — |
| ChaCha20-Poly1305 seal, 16 KiB | ring | 1.57× → 1.36× | 1.39× → 1.09× | — |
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
| modexp 2048, secret exponent (DH/SRP) | OpenSSL | 1.83× → 1.20× | 1.83× → 1.11× | 2.35× → 1.07× |
| modexp 2048, e=65537 (RSA public) | OpenSSL | 1.60× → 0.96× | 1.79× → 0.94× | 1.99× → 1.02× |

Without a reference in the same run, 16 KiB, 2026-12-23:

| Operation | x86_64 (Xeon 6975P-C) | AArch64 Linux |
| --- | ---: | ---: |
| AES-128-GCM seal | 5.6 GB/s | 3.7 GB/s |
| AES-256-GCM seal | 4.7 GB/s | 3.2 GB/s |
| AES-256-IGE decrypt, then SHA-256 | 21.3 µs | 17.2 µs |
| the same in one pass (`ige_decrypt_sha256`) | 13.3 µs | 11.6 µs |

Takeaways:

- The modexp rows are the code before and after the assembly kernels of `bignum` in one run (2026-12-24;
  Xeon 6975P-C, Neoverse V3, Apple M1), against OpenSSL with a constant-time exponent for the first
  row and with a prepared modulus for the second. Both ratios use the time of OpenSSL next to the new
  code; next to the old code OpenSSL was slower on the M1, which makes that 1.88× and not 2.35×. Earlier figures here used neither and are not
  comparable. The secret exponent took 1.35× the time of OpenSSL on an EPYC 7763 and 1.05× on an
  EPYC 9V45. 3072 and 4096 bits are in `audit/bignum.md`.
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
  64 B did not change by more than 1% there either, so the larger ratio in the table is probably
  due to the other CPU of that run.
- ChaCha20-Poly1305 computes both parts in one pass on messages of 512 bytes (AArch64) or 1 KiB
  (x86_64, AVX2) and more. The earlier figures for it here were wrong: the benchmark also timed a
  copy and a checksum of the whole buffer. The table has the corrected ones; Apple Silicon was not
  measured again.

## ChaCha20-Poly1305 before and after it was written anew (2026-12-25)

Time against `ring`, from the runs [51722215206](https://github.com/deknowny/rock-crypto/actions/runs/51722215206) (former code)
and [51727624467](https://github.com/deknowny/rock-crypto/actions/runs/51727624467). Only the EPYC 7763 and the M1 are the same
processors in both.

| Seal | x86_64, AVX-512 | EPYC 7763, AVX2 | AArch64 Linux | Apple M1 (virtual) |
| --- | --- | --- | --- | --- |
| 64 B, former | 1.25 (EPYC 9V74) | 1.42 | 1.41 (Neoverse N2) | 1.30 |
| 64 B, new | 0.95 (EPYC 9V45) | 1.04 | 0.77 (Neoverse V3) | 1.44 |
| 16 KiB, former | 1.59 | 1.72 | 1.15 | 1.25 |
| 16 KiB, new | 0.90 | 1.00 | 0.58 | 0.85 |

On the M1 64 B did not get faster. The passes there spread widely (1.36 to 1.51 for the new code).
The later changes for short messages did that: 1.28 before and 0.89 after in one run (51792333294).
