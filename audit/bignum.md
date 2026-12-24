# bignum / rsa_raw / dh / srp audit notes

Scope: `src/bignum` (fixed-width integers, Montgomery arithmetic, modexp) and
its MTProto users `src/rsa_raw`, `src/dh`, `src/srp`.

## Design

- `Uint<L>`: `L` little-endian `u64` limbs, `u128` products. Aliases
  `U2048 = Uint<32>`, `U4096 = Uint<64>`. Every operation loops over all `L`
  limbs; there is no normalisation or length tracking, so numerically small
  values cost the same as full-width ones.
- `Modulus<L>`: odd modulus (zero, one, even rejected with typed errors),
  `m0inv = -m^-1 mod 2^64` by Newton iteration, `R^2 mod m`, then
  `R mod m` (variable time; the modulus is public by contract). `R^2` takes
  modular doublings from the top bit of `m` to `R·2^k`, `k = 64·(odd part of
  L)`, and `log2(L / odd part)` Montgomery squarings, each of which doubles
  `k`: about 65 doublings and 5 squarings for a 2048-bit modulus.
- Montgomery multiplication is fused CIOS: per limb `a_i`, one pass adds
  `a_i·b` and `u_i·m` (with `u_i = (t_0 + a_i b_0)·(−m^−1) mod 2^64`) and
  shifts by one limb. With `a < R`, `b < m` the running value stays `< 2m`,
  i.e. `L` limbs plus one carry bit; a masked final subtraction (selected by
  `high | !borrow`) gives `[0, m)`. The same bound makes `Modulus::reduce(x)`
  (any `x < R`, computed as `REDC(REDC(x·R^2))`) correct.
- Squaring delegates to the multiplier. A dedicated squaring (off-diagonal
  products once, doubling, diagonal squares, separate word-by-word reduction)
  was implemented and measured at 1.2 µs vs 1.0 µs for the fused multiplier
  on 2048-bit operands (Apple Silicon, portable Rust), so it was removed; the
  extra pass over a `2L`-limb buffer costs more than the saved products.
- `pow_ct`: fixed 5-bit window, 32-entry Montgomery table, left to right.
  For an exponent of `n` bytes the schedule is always
  `ceil(8n/5)` windows × (5 squarings, except the first window) + one
  multiplication per window, including the multiplication by `table[0] = R`
  for zero windows. Table entries are selected by `ct_lookup`, which reads all
  32 entries and ORs them under `ct_eq_u64` masks. The exponent byte length is
  public (SRP passes a 264-byte `a + u·x`; DH and SRP pass 256 bytes).
- `pow_public_vartime`: plain left-to-right square-and-multiply, skipping
  leading zero bits. Used only for RSA `e` (≤ 2^33−1) and Miller–Rabin on
  public DH primes.
- Table, accumulator and selected entry are wiped after `pow_ct`. The
  per-call Montgomery scratch (`t`, `L` limbs on the stack) is not wiped per
  operation; later calls overwrite it. Wiping it with volatile stores on every
  multiplication was measurable and gives no stronger guarantee than the
  documented stack-spill caveat.

No assembly and no `unsafe` in these modules; they compile identically in
`portable` mode under `forbid(unsafe_code)`. s2n-bignum/graviola were read as
a design reference only; no code was copied or ported (rock
does not use graviola).

## Constant-time notes

- Masks are produced by `ct_eq_u64` (`(x | -x) >> 63`) and
  `Choice::from_bit(0 - bit)`, both passed through `core::hint::black_box`
  as an optimisation barrier. `black_box` is documented as best effort; the
  dudect run below and future produced-assembly review are the evidence.
- `Choice::declassify` is the only bool conversion; it is used for range
  checks on public protocol values (`B`, `g_a`, RSA block `< n`), for
  `t == 0` in SRP (degenerate server value, rejection is visible anyway) and
  for our own `g_b` range check (the retry is visible in the protocol).
- Bounds checks in the hot loops index with public loop counters only.
- Not yet done: produced-assembly inspection of `mont_mul`/`mont_sqr`/
  `ct_lookup` on aarch64 and x86_64 for branches introduced by LLVM.

## MTProto specifics

- `rsa_raw::PublicKey`: exactly 2048-bit modulus (top bit set after stripping
  leading zero bytes), odd; `e` odd in `3..=2^33−1`. `encrypt_raw` takes a
  full 256-byte block and rejects `block >= n` (`MessageOutOfRange`) so the
  caller redraws `RSA_PAD`.
- `dh::Group`: `2^2047 < p < 2^2048`, odd, `g ∈ 2..=7` with the MTProto
  `p mod 4g` quadratic-residue conditions. Telegram's prime is accepted by
  byte equality; other primes go through trial division, Miller–Rabin on
  `q = (p−1)/2` with 24 fixed small-prime bases, then Pocklington
  (`2^(p−1) ≡ 1 mod p` with `q` prime ⇒ `p` prime). Fixed bases are a
  heuristic against adversarial `q`; callers should require the known prime.
  Public values: `1 < x < p−1` and `2^1984 ≤ x ≤ p − 2^1984`.
- `srp`: math on bignum, hashes through `SrpHash` (SHA-256,
  PBKDF2-HMAC-SHA512). `k` is reduced mod `p` before `k·v` (matters only for
  tiny test primes). Rejects `B ∉ (0, p)`, `u = 0`, `a = 0`, `A = 0`,
  `B − k·v ≡ 0`. `Group::new_unvalidated` exists for test vectors; production
  should use `Group::from_dh_group(&dh::Group::telegram(g)?)`.

## Tests

- Oracle vs `num-bigint`: mul/add/sub/reduce/sqr on 4500 random cases at
  64–256 bits, 1000 at 2048 and 100 at 4096 bits; `pow_ct` and
  `pow_public_vartime` on 9000 random cases at 64–256 bits (exponent lengths
  0..40 bytes), 48 at 2048 bits (exponents of 1, 33, 256, 264 bytes), 4 at
  4096 bits. Random values are edge-shaped (all-ones limbs, zero limbs, single
  bits) with random bit lengths, so short moduli in wide types are covered.
- Edge values: base 0, 1, m−1; exponent empty, 0, 1, all-ones; `0^0 = 1`.
- RFC 3526 group 14: `2^(p−1) = 1`, `2^q = 1`, exact `2^k` for `k < 2048`,
  `2^2048 mod p` checked against Python.
- RSA: Telegram server key, fixed block and 64 random blocks vs `num-bigint`
  and OpenSSL `Rsa::public_encrypt(Padding::NONE)`; e = 3, 17, 2^33−1.
- DH: round trip A↔B, vs `num-bigint`; inclusive range boundaries; every
  generator; RFC 3526 prime through the full safe-prime path; non-safe prime
  (generated offline), composite, short/long/even/small primes rejected.
- SRP: grammers vectors (p = 47 and Telegram prime), verifier vector computed
  with Python, random cases vs an independent `num-bigint` reference written
  from the documentation formulas, rejection of every bad `B`, `u = 0`
  (stub hash), `a = 0`, `t = 0`, bad groups.

## Measurements (2026-12-13, Apple Silicon Mac, release, portable Rust)

The Mac was heavily loaded (shared build host); treat numbers as indicative.

`cargo run --release --example bignum_bench` (ROCK_BENCH_ITERS=50):

| operation | rock | num-bigint 0.4 | OpenSSL BN |
|---|---|---|---|
| 2048-bit modexp, 2048-bit secret exponent | 2637 µs (`pow_ct`, CT) | 2666 µs (`modpow`, not CT) | 1180 µs (`BN_mod_exp`, asm) |
| 2048-bit modexp, e = 65537 | 20.6 µs (`pow_public_vartime`) | 96.9 µs | 15.8 µs |
| one 2048-bit Montgomery multiplication | 1.0 µs | – | – |

`ring` has no public modexp/raw RSA/DH API: N/A. An earlier run with the
schoolbook-product + separate-reduction kernel measured 3148 µs for `pow_ct`;
fused CIOS brought it to num-bigint parity. Closing the ~2.2× gap to OpenSSL
needs a reviewed aarch64/x86_64 multiply-reduce kernel (future work).

`cargo run --release --example bignum_dudect` (class A: all-zero 256-byte
exponent; class B: random exponents; same base and Telegram prime):

| run | samples A/B | mean A (ns) | mean B (ns) | Welch t |
|---|---|---|---|---|
| 4000 samples, schoolbook kernel | 2077/1923 | 3 150 035 | 3 155 062 | −0.750 |
| 4000 samples, fused CIOS | 2077/1923 | 2 895 505 | 2 892 919 | 0.667 |
| 2000 samples, final code | 1052/948 | 3 030 516 | 3 025 038 | 0.336 |

No leak signal (|t| far below 4.5). These are short smoke runs on a busy
machine; a long run (10^5+ samples) on an idle, frequency-pinned machine and
produced-assembly review are still open.
