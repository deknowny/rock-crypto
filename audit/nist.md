# NIST P-256 / P-384 audit notes

Covers `src/nist/` (field, point, curve constants), `src/ecdh/` and
`src/ecdsa/`. Both curves share the code of the multiplications and of the inversion. P-384 is portable
Rust only. P-256 has assembly for its fields on AArch64 and x86_64 and for its points on x86_64. Zeroization goes through `crate::zeroize`.

Provenance: the arithmetic is textbook (word-serial Montgomery CIOS), the inversion is by the division steps of
Bernstein and Yang (2019), the multiplications use the usual Jacobian formulas (Cohen, Miyaji and Ono, 1998), and the
complete formulas that the tests compare them with are Renes-Costello-Batina 2016 Algorithms 4 and 6
(`a = -3`), transcribed from the paper and first checked in Python against
affine arithmetic. ECDSA follows SEC 1 §4.1 / FIPS 186-5 and nonce
generation RFC 6979 §3.2. No code was taken from ring, BoringSSL, graviola,
s2n-bignum or RustCrypto; ring and BoringSSL were read only for the
accepted-input rules (SEC 1 point decoding, DER strictness, private key
range). Curve constants are the FIPS 186-5 values; `scripts/gen_nist_vectors.py`
checks `G` on the curve, `n G = O` and the modulus shapes and prints the limbs.

## Multiplications and P-256 (`jacobian.rs`, `divsteps.rs`, `p256/`)

This section has the numbers of P-256; the next one says what is different for P-384. The tests compare the
multiplications with the complete formulas and the arithmetic of the special moduli with the generic
Montgomery code, which share neither formulas nor tables with them.

**Generator table.** `BASE_TABLE[i][j] = (j + 1) 32^i G`, 52 rows of 16 affine
points, 53,248 bytes. The scalar becomes 52 signed digits in `[-16, 16]`, one for each row:
52 mixed additions and no doubling. The size is a choice. The code allows digits of 4 to 6
bits and fewer rows with doublings between them; the time of the public key against the
earlier 16 KiB (4 bits, 32 rows, 64 additions, 4 doublings), both with the earlier inversion modulo `p`:

| digits, rows, size | EPYC 7763 | Neoverse N2 |
| --- | ---: | ---: |
| 5 bits, 26 rows, 26 KiB | 0.88 | 0.88 |
| 6 bits, 22 rows, 44 KiB | 0.84 | 0.87 |
| 5 bits, 52 rows, 52 KiB | 0.83 | 0.84 |

The last row has only one point that a digit can select, but keeps its 16. Every scan reads
all points of its row. Verification has 2 KiB more, `ODD_TABLE[i] = (2 i + 1) G` for 32 values of `i`.
`scripts/gen_nist_tables.py` makes both from the curve definition with Python
integers, and a test computes every entry again with the complete formulas.

**Exceptional cases.** Secret scalars use Jacobian coordinates and the textbook
additions, which fail for equal and for opposite operands and for the identity.
`src/nist/jacobian.rs` has the proof, for both curves, that the first two never occur: such a case
needs the order `n` to divide a number `sum c[i] 2^(w i)` with `|c[i]| <= 2^(w - 1)` and
not all `c[i] = 0`; this number is not 0, by its lowest non-zero digit, and is
below `0.77 * 2^256 < n`. It holds for every order of the
additions, so for the generator (`w = 5`) and for other points (`w = 4`) alike. The scalar is first
reduced mod `n`, and `n - k` is used for `k >= 2^255`, or the last digit could be too large. The identity (only zero digits so far) and a zero digit do occur:
the sum is always computed and then replaced under a mask. The formulas are the
usual ones for `y^2 = x^3 - 3x + b` (Cohen, Miyaji and Ono, "Efficient elliptic
curve exponentiation using mixed coordinates", ASIACRYPT 1998): doubling 4M + 4S,
addition 12M + 4S, mixed addition 8M + 3S. The doubling computes `Z3 = Y Z` instead of `2 Y Z`, which
divides `X3` by 4 and `Y3` by 8: the same point with fewer additions, but one halving. The table of
multiples of a point keeps `Z^2` and `Z^3` with each, so an addition from it takes 11M + 3S.

**Verification** handles public data: width-7 digits for the generator, width 5
for the key, and branches for the exceptional cases, which is acceptable because every input is
public. The final check compares `X == x Z` for `x = r` and, when `r + n < p`, `x = r + n`, so it needs no inversion.

**Field.** The reduction works on the finished 8-word product, a word at a
time. Since `-p^-1 mod 2^64 = 1`, the multiple of `p` to add is the lowest word
itself, and adding it takes shifts, one subtraction and one carry chain. For `n`,
only its two lower words need multiplications. The bounds are in
`src/nist/p256/arith.rs`.

**Inversion** (`src/nist/divsteps.rs`), modulo `p` and modulo `n`, for secret values: the division
steps of Bernstein and Yang, "Fast constant-time gcd computation and modular inversion" (2019).
Theorem 11.2 there bounds the number of steps for 256-bit inputs by
`floor((49 * 256 + 57) / 17) = 741`; the code always runs 744, as 12 batches of 62. A batch looks at the
lowest words only and gives a matrix of four signed words, which is then applied to the whole numbers. The
bounds of all intermediate values are in the module. No carry chain or wide register is needed, so it is safe Rust on
all targets. The tests compare every batch with single steps of the definition on big integers, and
the inverses with Fermat's method. LLVM keeps the selections of the steps free of jumps: they
use masks made by arithmetic, without `black_box`, and `ct-check` looks at the result as for the
other code.

**Assembly** (`arith/aarch64.rs`, `arith/x86_64.rs`): whole operations, that is
multiplication and squaring with their reduction modulo `p` and `n`, and addition and
subtraction modulo `p`. They have no jump and no address other than those of the arguments. Corrections
use `CSEL`, `CMOVcc` or a mask, out of the compiler's sight. This matters for
speed too: `black_box`, which the Rust code needs around its masks, goes through
memory. AArch64 needs base instructions only. The x86_64 multiplications need
`MULX` (BMI2), checked at run time; without it the Rust code runs. They do without
`ADCX` and `ADOX`: the products of the even and of the odd words of a row need one carry
chain each, and Valgrind, which does not report ADX, runs these kernels too, so `ct-check`
covers them. Arm lists `MADD`, `UMULH`, `ADCS`, `SBCS`, `CSEL`, `CSINV` and `UBFM` among
the instructions with data-independent timing (field `DIT` of `PSTATE`), and Intel
lists `MULX`, `ADC`, `SBB` and `CMOVNB` in its guidance on
data operand independent timing.

**Points on x86_64** (`mul/x86_64.rs`): with BMI2 the doubling, the mixed addition and the addition are one
kernel each, made of the multiplication and squaring above. All values stay in one array
of 77 words, `State`, and the kernels have one address, that of the array, and constant offsets from it.
Compared with the Rust code this leaves out the check of the processor in every multiplication and copies of
intermediate values: a doubling has 160 loads and 44 stores of 8 bytes, where the compiled Rust code had 237 and
98. `Z3`, which the next doubling needs first, is not computed last. The
additions replace the sum by `CMOVcc` themselves if it is the identity or the digit is 0; these
instructions always read both values. The kernels are methods of `Bmi2`, a type that only the check of the
processor makes, and take `&mut State`, so safe code cannot call them wrongly. Digits, tables and the order of the
additions are those of the Rust code, and with them the proof above. Verification finds equal
points after the addition: `Z3 = 0` and `R = 0`. The tests compare each kernel with the Rust code on
values at the edges and random ones, with the identity and with skipped additions. Other processors run the code they
ran before; on AArch64 Linux the machine code is as before these kernels, byte for byte.

## P-384 (`src/nist/p384/`)

The multiplications and the inversion are the code of P-256 with `N = 6`:

- **Generator table**: digits of 5 bits and two digits for each row, `BASE_TABLE[i][j] = (j + 1) 2^(10 i) G`, 39 rows of 16 points,
  59,904 bytes: 77 mixed additions and 5 doublings. One row for each digit would take 116 KiB. With the 3 KiB of
  `ODD_TABLE` the tables take 61.5 KiB.
- **Other points**: 96 signed digits of 4 bits, 380 doublings and 96 additions. The proof is that of P-256: it needs
  digits of at least 4 bits and an order above `0.77 * 2^(64 N)`, and `n` of P-384 is above `2^384 - 2^190`.
- **Inversion**: the theorem gives `floor((49 * 384 + 57) / 17) = 1110` steps; the code always runs 1116, as 18
  batches of 62, on 7 limbs.
- **Field** (`arith.rs`): for `p = 2^384 - 2^128 - 2^96 + 2^32 - 1` the multiple of `p` to add is
  `u = r0 + 2^32 r0 mod 2^64`, and adding it takes shifts, additions and subtractions, no multiplication. A multiplication
  does so after every row of products, a squaring (21 products in place of 36) at the end. The bounds are in the module. The scalar field
  has the generic code: few multiplications are modulo `n`.

`ct-check` runs an agreement, a public key and a signature of P-384 under Valgrind like those of P-256.

## Field and scalar arithmetic (`field.rs`)

- One implementation for four moduli (P-256 `p`, `n`; P-384 `p`, `n`):
  `Elem<F, N>` with `N` little-endian `u64` limbs in Montgomery form, always
  fully reduced (`< m`). Marker types (`p256::Base`, `p256::Scalar`, ...)
  keep field and scalar elements apart at the type level.
- Montgomery constants (`-m^-1 mod 2^64` by Newton iteration, `R mod m =
  2^(64N) - m`, `R^2 mod m` by doubling) and the Montgomery forms of `b`,
  `Gx`, `Gy` are evaluated by `const fn`s at compile time from the modulus
  limbs, so no derived constant is pasted by hand.
- `mont_mul` (CIOS): accumulator of `N + 2` words, `t < 2m` after every
  round, one masked final subtraction (`reduce_once`, selection by
  `borrow & !carry` mask). `add`/`sub` correct with one masked
  subtraction/addition. All selects are bitwise; no data-dependent
  branches or indices.
- Inversion is by division steps, see above. The tests compare it with `x^(m-2)`. The inverse of zero is zero.
- Decoding: `from_be_bytes_ct` returns the element and a canonical mask
  (borrow of `value - m`), zeroing the element when non-canonical;
  `from_be_bytes` branches only on that public accept/reject bit;
  `from_be_bytes_reduced` does one masked subtraction (valid because
  `2^(64N) < 2m` for all four moduli, used for digests and `x(R) mod n`).
- The generic multiplication serves the scalar field of P-384 and the tests of the others.

## Group law (`point.rs`)

- Homogeneous projective `(X : Y : Z)`, identity `(0 : 1 : 0)`. Complete
  formulas: addition 12M + 2 mul-by-b, doubling 8M + 3S + 2 mul-by-b. No
  input is exceptional (identity, `P = Q`, `P = -Q`), which the tests check
  directly along with `n G = O` and Shamir intermediates that cancel. Only the tests use these formulas.
- SEC 1 decoding: exact length `1 + 2L`, tag `0x04`, both coordinates
  canonical, `y^2 = x^3 - 3x + b`. The identity (`00`), compressed points
  (`02`/`03`, also in Wycheproof marked "acceptable") and hybrid tags are
  rejected, as in ring. Cofactor 1 means every accepted point has order `n`.
- `mul_ct_complete` (tests): table `[0..15] P` by complete additions, then
  for each of the `16N` nibbles from the top: 4 doublings, a masked scan of
  all 16 entries and one complete addition.

## ECDH (`src/ecdh/`)

- `PrivateKey::from_bytes` requires `1 <= d < n` (constant-time range check,
  only the outcome is branched on), matching ring's private key check.
- `PublicKey::from_sec1` validates fully, so `agree` is infallible: `d Q`
  with `d in [1, n-1]` and `Q` of order `n` is never the identity (asserted
  in debug builds).
- Shared secret = canonical big-endian affine `x` (SP 800-56A `Z`).
  Private key, shared secret, scalar limb copies and intermediate points
  are wiped (best effort). The stack below is overwritten after the check of a new
  private key too, not only after the scalar multiplications.
- Vectors: ring `agreement_tests.txt` (RFC 5903, NIST CAVP KAS ECC CDH 25
  per curve, malformed encodings, NIST KAS validity failures), Wycheproof
  `ecdh_secp{256,384}r1_ecpoint_test.json` (355 / 790 cases, every outcome
  equal to ring with the same scalar via ring's fixed test RNG), ring
  oracle on random keys in both directions, key-range edges (`0`, `n`,
  `n + 1`, all-ones, `1`, `n - 1`).

## ECDSA (`src/ecdsa/`)

- Verification: `r, s in [1, n-1]`, `e` = leftmost `8L` bytes of the digest
  (or the shorter digest right-aligned) reduced mod `n`, `w = s^-1`,
  `R = u1 G + u2 Q` with the variable-time double multiplication, reject the
  identity, accept iff `x(R) mod n = r` (one conditional subtraction since
  `p < 2n`). This is the plain comparison; Maxwell's `r + n` shortcut is not
  needed because `x(R)` is converted to affine.
- DER: tag, minimal short/`0x81`/`0x82` length rules and the INTEGER rules
  mirror ring's `io::der` (`nonnegative_integer` + `Positive`): no empty
  integer, no unnecessary leading zero, no negative value, zero rejected,
  no trailing data inside or after the sequence; magnitudes longer than the
  scalar length are rejected. Fixed format: exactly `2L` bytes.
- Signing (RFC 6979): HMAC-DRBG over the message hash function (`K`, `V`
  init, `T` filled to `L` bytes, `bits2int` = leftmost `L` bytes since
  `qlen = 8L`), candidate rejected if `0` or `>= n` (masked range check,
  branch on the public rejection outcome only, probability `< 2^-32`),
  `r = x(kG) mod n`, `s = k^-1 (e + r d)` with constant-time multiplication
  and inversion, restart on `r = 0` or `s = 0`. DRBG state, nonce,
  nonce inverse, `r d` and scalar copies are wiped. No additional
  randomness (hedging) is mixed in: signatures are exactly RFC 6979, which
  ring does not produce (ring randomizes nonces), so cross-checks verify
  each other's signatures instead of comparing bytes.
- Vectors: ring `ecdsa_verify_{fixed,asn1}_tests.txt` (26 / 90), Wycheproof
  `ecdsa_secp256r1_sha256{,_p1363}` and `ecdsa_secp384r1_sha384{,_p1363}`
  (484 / 262 / 504 / 280 cases), every outcome equal to ring; RFC 6979
  A.2.5/A.2.6 SHA-256/SHA-384 (8, including P-256/SHA-384 truncation and
  P-384/SHA-256 two-block DRBG output); rock-signed messages verified by ring
  and tampered (message, signature bit, public key); ring-signed messages
  verified by rock; hand-made DER violations.

## Benchmarks

P-384, 2026-12-26: four versions in turn on one machine, `examples/nist_bench.rs`, median of 12 passes, in µs: the
version before; with the inversion by division steps; with the multiplications of P-256 and the generator table too; and
with the field code for `p`, which is this version. ring 0.17.14, whose keys are single-use, includes making a key.

| operation | Xeon 8573C | EPYC 9V45 | EPYC 9V74 | Neoverse N2 |
| --- | ---: | ---: | ---: | ---: |
| agree, before | 430.8 | 302.7 | 415.1 | 435.8 |
| agree, inversion | 410.2 | 292.3 | 394.7 | 413.1 |
| agree, points | 259.0 | 175.1 | 256.3 | 262.0 |
| agree, field | 233.8 | 159.8 | 233.5 | 246.6 |
| agree, ring | 310.0 | 231.4 | 372.2 | 361.6 |
| public key: before, this version, ring | 430.1, 53.0, 309.7 | 303.0, 35.0, 230.9 | 414.9, 51.3, 371.8 | 435.5, 55.7, 361.1 |
| sign: before, this version, ring | 462.8, 63.5, 335.1 | 323.1, 41.6, 248.9 | 444.1, 59.8, 400.6 | 467.4, 62.9, 389.3 |
| verify: before, this version, ring | 353.0, 239.0, 600.5 | 247.2, 162.0, 446.5 | 348.2, 237.7, 722.0 | 360.4, 251.4, 700.0 |

Runs 51949708962, 51949705894, 51949712138 and 51949721464, in the order of the columns. P-256 stayed within 1% in all four. On a virtual Apple M1
(run 51953687837, fastest of 24 passes, since the medians there differ by up to 7% between two copies of the same version) the agreement went
from 396 to 241 µs, ring 343, and the verification from 328 to 248 µs, ring 661; P-256 stayed within 1%. Measured and
not taken, each of them under 5% of the agreement or not on two kinds of processor:

- 5-bit digits for points other than the generator, with a table of 16: 0 to 2% faster (Xeon 8573C, run 51946815712;
  EPYC 7763, 51946818759 and 51946822841; Neoverse V3, 51946826594);
- multiplication and squaring inlined into the formulas: 5% faster on the Neoverse V3, 3% slower on the Xeon 8573C,
  1% slower on the EPYC 7763 (the same runs);
- `Z3` before the rest in the doubling: 0.5 to 2% faster (Neoverse N2, run 51948892144; Xeon 6975P-C, 51948895207;
  EPYC 7763, 51948897657; EPYC 9V45, 51948900243).

The multiplication reduces after every row. Against a reduction of the finished product the agreement takes 3 to 5% less on
the Xeon 6975P-C, the EPYC 7763 and an EPYC 9V74 (run 51948541572), and up to 1% more on the Neoverse N2 and the EPYC 9V45.

P-256 on x86_64, 2026-12-26: one kernel for each operation on points. Four versions in turn on one machine,
`examples/hot_paths_bench.rs`, fastest of 12 passes, in µs: the version of the next table; "order", the Rust code with one
check of the processor for each scalar multiplication and the new order of the steps, but without new kernels;
the kernels; and ring 0.17.14 (its keys are single-use, so its times include making one).

| operation | Xeon 6975P-C | Xeon 8370C | EPYC 9V45 | EPYC 9V74 | EPYC 7763 |
| --- | ---: | ---: | ---: | ---: | ---: |
| agree, before | 44.5 | 59.4 | 33.4 | 54.4 | 64.2 |
| agree, order | 40.2 | 53.7 | 31.3 | 47.5 | 54.8 |
| agree, kernels | 34.1 | 44.8 | 26.1 | 41.4 | 48.6 |
| agree, ring | 45.9 | 50.8 | 29.1 | 45.2 | 51.3 |
| public key: before, order, kernels, ring | 10.5, 10.6, 10.1, 11.1 | 14.5, 14.4, 13.1, 12.6 | 8.2, 8.4, 7.4, 7.3 | 12.4, 12.1, 11.2, 11.2 | 14.3, 13.8, 13.1, 12.7 |
| sign: before, order, kernels, ring | 14.5, 14.6, 14.1, 16.6 | 19.6, 19.5, 18.3, 19.1 | 11.8, 12.0, 11.0, 11.6 | 16.3, 16.0, 15.1, 17.0 | 18.8, 18.3, 17.6, 19.4 |
| verify: before, order, kernels, ring | 44.6, 39.8, 34.0, 52.8 | 58.1, 53.1, 43.8, 58.7 | 33.0, 30.8, 25.1, 34.2 | 54.8, 47.0, 40.7, 52.2 | 62.9, 53.5, 46.9, 59.6 |

Runs 51940648015, 51940651282, 51939163599, 51939158292 and 51939160851, in the order of the columns. The kernels take 11 to
17% less than "order" for an agreement, which is why they are here in spite of the assembly. On an EPYC 9V74 a doubling
takes 93 ns instead of 141, a mixed addition 142 instead of 175, an addition 176 instead of 206 (run 51939166275).

P-256, 2026-12-26, before those kernels: division steps, the larger table and fewer field operations for each point, against main at
`0303784`. Both versions and ring 0.17.14 in turn on one machine, fastest of 12 passes, in µs. The EPYC 7763 is
from `bench.yml` with `compare`, median of its passes (run 51926943803); the Xeon 8370C is run 51926925540 and the Neoverse N2 run 51926930703. macOS is not
listed: the runs there were too noisy to compare.

| operation | Xeon 6975P-C | Xeon 8370C | EPYC 9V74 | EPYC 7763 | Neoverse N2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| public key | 13.7 → 10.5, ring 11.1 | 19.7 → 14.7 | 16.3 → 12.5, ring 11.2 | 19.1 → 14.4, ring 12.8 | 15.1 → 11.6, ring 12.2 |
| agree | 47.7 → 44.2, ring 45.6 | 64.5 → 59.6 | 59.1 → 54.8, ring 45.4 | 68.2 → 64.5, ring 51.4 | 50.4 → 47.9, ring 48.1 |
| sign | 21.2 → 14.4, ring 16.5 | 29.6 → 19.8, ring 19.0 | 24.3 → 16.4, ring 17.0 | 28.5 → 18.9, ring 19.4 | 21.7 → 15.2, ring 17.6 |
| verify | 51.1 → 45.0, ring 52.2 | 67.2 → 59.2, ring 58.3 | 63.2 → 55.8, ring 52.1 | 70.7 → 62.3, ring 59.7 | 52.0 → 47.5, ring 55.2 |

P-384 stayed within 1% on all of them. An agreement is 252 doublings and 64 additions, over 90% of its
time, so it gains least. Measured and not taken:

- reduction with `MULX` by `2^32` instead of two shifts, on x86_64: agreement 2% slower on a Xeon 8370C;
- halving without a mask in the doubling: 2% of the agreement on a Neoverse N2, nothing on x86_64;
- division steps that stop when `g` is 0, for the public `s` of a verification: 1% of the verification faster
  on x86_64, 1% slower on AArch64;
- 6-bit digits for the generator, see the table there.

P-256, 2026-12-24, `examples/hot_paths_bench.rs` in the `bench.yml` workflow, in µs: the version
before (complete formulas, no generator table, generic field code), this one, and ring 0.17.14 on
the same machine. ring's keys are single-use, so its public key and agreement include making a key.

| operation | EPYC 7763 | Neoverse (part 0xd49) |
| --- | ---: | ---: |
| public key | 137.4 → 19.2, ring 12.7 | 125.5 → 15.2, ring 12.2 |
| agree | 137.7 → 68.8, ring 51.4 | 125.8 → 49.6, ring 48.1 |
| sign | 148.8 → 28.6, ring 19.4 | 136.2 → 21.9, ring 17.6 |
| verify | 106.5 → 71.1, ring 59.7 | 100.7 → 51.1, ring 55.4 |

The field code in Rust that uses the form of the moduli gave little by itself: on the same
AArch64 part the public key took 24.5 µs with the generic field code and 23.4 µs with it, in
different runs. The assembly made the difference. Kernels with `ADCX` and `ADOX` were 3 to 6%
faster on an EPYC 9V74 than those here, which `ct-check` can run.

Both curves as they were on 2026-12-13: `ROCK_BENCH_MIN_MS=200 cargo run --release --example nist_bench`, Apple
Silicon, machine heavily loaded by other jobs (treat
as rough). ring 0.17.14 uses its nistz256 assembly with a precomputed
generator table for P-256 and generic C/Rust for P-384; this crate had no table then. ring keys are
single-use, so ring's ECDH rows include `EphemeralPrivateKey::generate`
(random scalar only, no point multiplication).

| operation | rock ns | ring ns | rock / ring |
| --- | ---: | ---: | ---: |
| ECDH P-256 agree | 76 454 | 35 681 (incl. keygen) | 2.1x slower |
| ECDH P-256 public key | 77 147 | 8 713 (incl. keygen) | 8.9x slower |
| ECDH P-384 agree | 271 893 | 223 514 (incl. keygen) | 1.2x slower |
| ECDH P-384 public key | 273 079 | 231 052 (incl. keygen) | 1.2x slower |
| ECDSA P-256/SHA-256 verify | 93 569 | 34 854 | 2.7x slower |
| ECDSA P-256/SHA-256 sign | 83 966 | 13 112 | 6.4x slower |
| ECDSA P-384/SHA-384 verify | 340 651 | 429 139 | 1.26x faster |
| ECDSA P-384/SHA-384 sign | 293 796 | 241 369 | 1.2x slower |

## Constant time

`reduce_once` and `sub_mod` select with a mask, but LLVM sees that the mask has only two values and
used to compile the selection into a jump, mainly where the functions were inlined into `invert`,
`to_affine` and the conversions. The masks now pass through `black_box`. That is a hint and not a
guarantee, so `ct-check` looks at the result: no jump or address depends on a secret scalar in any of
the checked builds, except for the public outcomes of the range checks. README.md lists the builds
and the timing results.

The barrier has a cost for P-384: the mask of every addition and subtraction modulo `p` goes through memory. The assembly kernels of P-256 do without it.

## Open items

- Timing results on an idle machine, and on Apple Silicon.
- Compressed point decoding is intentionally absent (ring rejects it too).
