# NIST P-256 / P-384 audit notes

Covers `src/nist/` (field, point, curve constants), `src/ecdh/` and
`src/ecdsa/`. Portable Rust only; there is no assembly backend, so `asm`,
`--no-default-features` and `portable` builds compile the same arithmetic.
No `unsafe` code is added; zeroization goes through `crate::zeroize`.

Provenance: the arithmetic is textbook (word-serial Montgomery CIOS, Fermat
inversion), the group law is Renes-Costello-Batina 2016 Algorithms 4 and 6
(`a = -3`) transcribed from the paper and first checked in Python against
affine arithmetic, ECDSA follows SEC 1 §4.1 / FIPS 186-5 and nonce
generation RFC 6979 §3.2. No code was taken from ring, BoringSSL, graviola,
s2n-bignum or RustCrypto; ring and BoringSSL were read only for the
accepted-input rules (SEC 1 point decoding, DER strictness, private key
range). Curve constants are the FIPS 186-5 values; `scripts/gen_nist_vectors.py`
checks `G` on the curve, `n G = O` and the modulus shapes and prints the limbs.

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
- Inversion: `x^(m-2)`, fixed 4-bit window over the public exponent (16-entry
  table indexed by exponent nibbles only, 64N squarings + 16N
  multiplications). Inverse of zero is zero.
- Decoding: `from_be_bytes_ct` returns the element and a canonical mask
  (borrow of `value - m`), zeroing the element when non-canonical;
  `from_be_bytes` branches only on that public accept/reject bit;
  `from_be_bytes_reduced` does one masked subtraction (valid because
  `2^(64N) < 2m` for all four moduli, used for digests and `x(R) mod n`).
- Performance note: generic CIOS with `N`-limb loops, no special-form
  reduction for the Solinas primes and no dedicated squaring. These are the
  obvious next optimizations (see benchmarks).

## Group law (`point.rs`)

- Homogeneous projective `(X : Y : Z)`, identity `(0 : 1 : 0)`. Complete
  formulas: addition 12M + 2 mul-by-b, doubling 8M + 3S + 2 mul-by-b. No
  input is exceptional (identity, `P = Q`, `P = -Q`), which the tests check
  directly along with `n G = O` and Shamir intermediates that cancel.
- SEC 1 decoding: exact length `1 + 2L`, tag `0x04`, both coordinates
  canonical, `y^2 = x^3 - 3x + b`. The identity (`00`), compressed points
  (`02`/`03`, also in Wycheproof marked "acceptable") and hybrid tags are
  rejected, as in ring. Cofactor 1 means every accepted point has order `n`.
- `mul_ct` (secret scalars): table `[0..15] P` by complete additions, then
  for each of the `16N` nibbles from the top: 4 doublings, a masked scan of
  all 16 entries (`Mask::eq_u64(i, nibble)`), one complete addition (the
  identity entry for a zero nibble goes through the same formula). Nibble
  extraction uses shifts by public amounts. Table, selected entry and the
  accumulator copies are wiped. `Mask` is shared with `curve25519::field`
  (`black_box` barrier on mask creation).
- `double_mul_vartime` (verification only): interleaved 4-bit windows over
  `u1` (generator table) and `u2` (key table), skipping zero nibbles and
  leading doublings. Public inputs only.

## ECDH (`src/ecdh/`)

- `PrivateKey::from_bytes` requires `1 <= d < n` (constant-time range check,
  only the outcome is branched on), matching ring's private key check.
- `PublicKey::from_sec1` validates fully, so `agree` is infallible: `d Q`
  with `d in [1, n-1]` and `Q` of order `n` is never the identity (asserted
  in debug builds).
- Shared secret = canonical big-endian affine `x` (SP 800-56A `Z`).
  Private key, shared secret, scalar limb copies and intermediate points
  are wiped (best effort).
- Vectors: ring `agreement_tests.txt` (RFC 5903, NIST CAVP KAS ECC CDH 25
  per curve, malformed encodings, NIST KAS validity failures), Wycheproof
  `ecdh_secp{256,384}r1_ecpoint_test.json` (355 / 790 cases, every outcome
  equal to ring with the same scalar via ring's fixed test RNG), ring
  oracle on random keys in both directions, key-range edges (`0`, `n`,
  `n + 1`, all-ones, `1`, `n - 1`).

## ECDSA (`src/ecdsa/`)

- Verification: `r, s in [1, n-1]`, `e` = leftmost `8L` bytes of the digest
  (or the shorter digest right-aligned) reduced mod `n`, `w = s^-1` (Fermat),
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
  and Fermat inversion, restart on `r = 0` or `s = 0`. DRBG state, nonce,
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

`ROCK_BENCH_MIN_MS=200 cargo run --release --example nist_bench`, Apple
Silicon (Mac Home), 2026-12-13, machine heavily loaded by other jobs (treat
as rough). ring 0.17.14 uses its nistz256 assembly with a precomputed
generator table for P-256 and generic C/Rust for P-384. ring keys are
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

The fixed-base paths (public key, signing) have no precomputed table yet,
so they cost the same as a variable-base multiplication; that and the
generic CIOS reduction explain the P-256 gap to ring's assembly.

## Dudect

`ROCK_DUDECT_SAMPLES=5000 cargo run --release --example nist_dudect`, same
loaded machine, three runs (|t| per operation; class A fixed, class B a
64-key pool):

| operation | run 1 (fixed = 1) | run 2 (fixed = 1) | run 3 (fixed = one random scalar) |
| --- | ---: | ---: | ---: |
| p256-agree | -5.37 | -5.78 | -4.23 |
| p256-public-key | -1.90 | 1.65 | -6.01 |
| p384-agree | -10.48 | -4.60 | -1.64 |
| p384-public-key | -3.03 | -3.81 | -1.39 |
| p256-sign | -2.21 | -1.81 | -5.96 |

Mean differences are 0.03-0.1 % of the operation time, class A is almost
always the faster one, and a fixed *random* scalar shows the same size of
effect as the extreme scalar `1` while the large values move between
operations from run to run. That pattern points to the harness (one hot
key object vs a pool of 64, on a machine running other heavy jobs) rather
than a scalar dependence. The produced AArch64 assembly (release,
`--emit asm`) supports this: `Point::add` and `Point::double` for P-256
have no conditional branches (700 / 568 `csel`-family instructions); for
P-384 the only branches are fixed-count limb-loop counters (`cmp x, #48 /
b.ne`); `mul_ct` branches only on its window and table-scan counters and
the 16-entry scan is masked `bit`/`bsl` vector selects keyed by the
`black_box`ed mask. Rerun on an idle machine with more samples (and a
fixed object pool for class A) before treating this as cleared.

## Open items

- Speed: special-form reduction for `p` (both are Solinas primes),
  dedicated squaring, a precomputed generator table for `mul_base_ct` and
  verification, wNAF for verification, and an AArch64 multiply kernel.
- Idle-machine dudect rerun with more samples (see above); a fuller
  produced-assembly review of `invert` and the decoding helpers (the
  group-law and `mul_ct` review is summarised above; `mont_mul` and
  `reduce_once` are inlined into it).
- Compressed point decoding is intentionally absent (ring rejects it too).

## Variable-time verification path (2026-12-16)

`Point::double_mul_vartime` (ECDSA verify only, public inputs) now runs on
Jacobian coordinates with dbl-2001-b and add-2007-bl (EFD, `a = -3`) and an
interleaved width-5 wNAF of both scalars. Exceptional cases (identity, equal
operands, opposite operands) are handled by branches, which is acceptable
because every input is public; the constant-time `mul_ct` path keeps the
complete formulas. The final check compares `X == x Z` for `x = r` and, when
`r + n < p`, `x = r + n`, so no field inversion is needed. Tests:
`double_mul_matches_constant_time_path` (random scalars and points, `q = G`
with equal scalars, `q = -G`), the existing point vectors and group-law
edges, and the Wycheproof/RFC 6979 ECDSA suites. P-256 verify: 92.9 -> 61.7 us.
