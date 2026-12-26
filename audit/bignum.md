# bignum / rsa_raw / dh / srp audit notes

Scope: `src/bignum` (fixed-width integers, Montgomery arithmetic, modexp) and
its MTProto users `src/rsa_raw`, `src/dh`, `src/srp`.

## Design

- `Uint<L>`: `L` little-endian `u64` limbs, `u128` products. Aliases
  `U2048 = Uint<32>`, `U4096 = Uint<64>`. Every operation loops over all `L`
  limbs; there is no normalisation or length tracking, so numerically small
  values cost the same as full-width ones.
- `Modulus<L>`: odd modulus (zero, one, even rejected with typed errors),
  `-m^-1 mod 2^64` by Newton iteration and three more words of `-m^-1 mod 2^256`
  by long division (for the blocks below), `R^2 mod m`, then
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
- In portable Rust squaring delegates to the multiplier. A dedicated squaring (off-diagonal
  products once, doubling, diagonal squares, separate word-by-word reduction)
  was implemented and measured at 1.2 µs vs 1.0 µs for the fused multiplier
  on 2048-bit operands (Apple Silicon, portable Rust), so it was removed there; the
  extra pass over a `2L`-limb buffer costs more than the saved products. With the
  assembly kernels below it pays.
- `pow_ct`: fixed 5-bit window, 32-entry Montgomery table, left to right.
  For an exponent of `n` bytes the schedule is always
  `ceil(8n/5)` windows × (5 squarings, except the first window) + one
  multiplication per window, including the multiplication by `table[0] = R`
  for zero windows. Table entries are selected by `ct_lookup`, which reads all
  32 entries and ORs them under `ct_eq_u64` masks. The exponent byte length is
  public (SRP passes a 264-byte `a + u·x`; DH and SRP pass 256 bytes).
- `pow_public_vartime`: plain left-to-right square-and-multiply. It starts from the base at
  the top bit instead of multiplying one by it, and for an odd exponent the last
  multiplication takes the plain base, which leaves Montgomery form at once: for 65537,
  16 squarings and 1 multiplication instead of 16 + 2 and one more reduction. Used only for RSA `e` (≤ 2^33−1) and Miller–Rabin on
  public DH primes.
- Table, accumulator and selected entry are wiped after `pow_ct`. The
  per-call Montgomery scratch (`t`, `L` limbs on the stack) is not wiped per
  operation; later calls overwrite it. Wiping it with volatile stores on every
  multiplication was measurable and gives no stronger guarantee than the
  documented stack-spill caveat.

## Blocks of four words on assembly kernels (`src/bignum/blocks.rs`)

With `asm` and not `portable`, on AArch64 and on x86_64 with BMI2, and for widths that are a
multiple of four words (2048, 3072 and 4096 bits), multiplication, squaring and the reduction out
of Montgomery form go through `blocks`; otherwise, and as the reference in the tests, the fused
CIOS above runs. Everything rests on three loops in assembly per architecture:

- `row`: `t <- t + r + x·b` for `x`, `r` of four words and `t`, `b` of `n` words (a multiple of
  four); four words come out above `t`. Bound: `(2^64n − 1) + (2^256 − 1) + (2^256 − 1)(2^64n − 1)
  = 2^(64(n+4)) − 1`, so nothing is lost. Inside, each word `j` adds `t_j + r + x·b_j` with `r < 2^256`:
  at most `2^320 − 1`, five words, so the last addition of each step has no carry out. On x86_64
  `MULX` and `MOV` leave the flags alone, so the products with the words 0 and 2 of `x` take one
  carry chain and those with 1 and 3 another (their halves lie side by side). The high half of a
  64×64 product is at most `2^64 − 2`, so adding a carry or `t_j`'s carry to it cannot overflow.
- `double_and_add_squares`: `t <- 2t + Σ a_i² 2^(128 i)`, used when `t` holds the products
  `a_j a_k`, `j < k`: the result is `a²`, which fits `2L` words. AArch64 doubles with `EXTR`
  (63 bits of a word and the top bit of the one below), so the carry flag belongs to the addition
  alone. x86_64 keeps the two carries (doubling, addition) as 0 or −1 between the chains (`SBB r, r`)
  and puts them back into the flag with `ADD r, r`.
- `sub`: `out <- a − b` with the borrow, for the final subtraction; the selection is the masked
  `ct_select` with `Choice::from_bit`, whose `black_box` stays.

Multiplication makes the whole product `a·b` (`L/4` rows, or `L/8` of eight words), squaring the products `a_j a_k`
(after the block at `i` the sum is below `2^(64(i+4+L))`, so the words above are still zero and the
row of each block starts at its own diagonal), and then `double_and_add_squares`. Reduction is the
separated operand scanning of Koç, Acar and Kaliski ("Analyzing and Comparing Montgomery
Multiplication Algorithms", IEEE Micro 16(3), 1996) with 256-bit digits: per block,
`u = t_block · (−m^−1) mod 2^256` (10 products in Rust, 4 of them low halves only), then one `row`
adds `u·m` and clears the block. Each round adds less than `m·2^(64(i+4))`, all of them less
than `R·m`, so for `T < R·m` the sum stays below `2R·m`: above the `2L` words there is at most one
bit, carried in `high`, and the upper half with it is below `2m`. One masked subtraction
(selected by `high | !borrow`) then gives `[0, m)`. Products of `a < R` and `b < m` and the
reduction out of Montgomery form (`T = a < R`) satisfy `T < R·m`.

Squaring takes about `3L²/2` single products against `2L²` for multiplication. Building the
table of `pow_ct`, even entries are squares of the entry at half the index.

Constant time: the only jumps close the loops over the public length, all addresses depend on it
alone, and there is no `CMOV`/`CSEL` on secrets: the one selection is the masked one in Rust.
All instructions used are in Intel's list of data operand independent timing
instructions (`MOV`, `MULX`, `IMUL`, `ADD`, `ADC`, `ADCX`, `ADOX`, `SUB`, `SBB`, `XOR`, `LEA`, `DEC`) and in Arm's list for
`PSTATE.DIT` (`LDP`/`STP`, `MUL`/`MADD`, `UMULH`, `ADDS`, `ADCS`, `ADC`, `SBCS`, `SUB`, `EXTR`,
`CSET` (an alias of `CSINC`), `CMN`, `CMP`); `DEC` leaves the carry flag alone, and so do `MULX`,
`MOV` and `LEA` (Intel SDM). Before the Rust code for four words was written, its instruction text was
run on a Python model of registers, flags and memory against plain integers (all-ones words,
moduli just below `2^(64L)`, on both sides of `2^(64L−1)`, at `L` = 4, 8, 32, 48, 64).

Zeroization: the scratch `t` (`2L` words) lives on the stack and is not wiped per operation, as
before; DH and SRP clear their stack afterwards with `ClearStack`, and `residue` searches
there for the exponent, the password hash and the shared secret, but not for intermediate powers.

## Blocks of eight words (`blocks/adx.rs`, `blocks/aarch64_wide.rs`)

For widths that are a multiple of eight words, on AArch64 and on x86_64 with ADX, the same three
operations take eight words at a time. The reasons differ from the four-word kernels only in the bounds with `2^512`
in place of `2^256`: `row` adds at most `2^576 − 1` per step.

- x86_64: `ADCX` adds the low halves of the products and `ADOX` the high ones, in one pass. The steps need 15
  registers; `rbx` and `rbp`, which inline assembly may not name, are kept in vector registers meanwhile.
- AArch64: a step has two chains one after the other, 18 additions for eight products; two steps of four words have 38. Measured on
  Neoverse N2 (run 51965740572), it starts two `MUL` or `UMULH` per cycle but fewer than three `ADDS`/`ADCS`, so the additions were
  the limit.
- The first eight words of a reduction round are cleared word by word (`reduce_block`), which needs only one word of
  `−m^−1`. On AArch64 the low half of `u·m_0` is not computed: it is minus the lowest word, so the carry is 1 unless that is 0.
- `square_block` makes the 28 products inside a block.

## Powers with small digits (`src/bignum/avx2.rs`, `src/bignum/ifma.rs`)

`pow_ct` and `pow_ct_uint` for 2048, 3072 and 4096 bits, on x86_64. The window, the schedule and the table with
32 entries are those of the code for words; only the numbers inside are different. Everything else, and the public exponent, uses the blocks.

Common to both: a number has digits of fewer bits than its lanes, so products are added up without carries. `R` is more than
four times the modulus. For factors below `2m` the result of a Montgomery multiplication is below
`(4m² + Rm)/R < 2m`, so there is no subtraction until the end of the power. Source of the
digits and of that bound: Gueron and Krasnov, "Software Implementation of Modular Exponentiation, Using
Advanced Vector Instructions Architectures", WAIFI 2012, by the description of the method. The arrangement by blocks below was
worked out here; no other library's source was read.

Both take the second factor by blocks of four digits. The four lowest columns are summed in general registers, which gives
the four digits of the multiple of the modulus one after another. All other columns get the products of the four digits of both in one
pass over the vector registers. The operands are stored beforehand moved by 0 to 4 digits, so that all loads are aligned
and nothing is shuffled in the loop. The sum moves down by four digits per block.

| | AVX2, `VPMULUDQ` | AVX-512 IFMA, `VPMADD52LUQ`/`VPMADD52HUQ` |
| --- | --- | --- |
| bits of a digit | 28, for 4096 bits 27 | 52 |
| registers for 2048, 3072, 4096 bits | 19, 28, 39 | 5, 8, 10 |
| `R` | 2^2128, 2^3136, 2^4212 | 2^2080, 2^3120, 2^4160 |
| modulus | `M = k m`, `k < 2^W`, with `M = −1 mod 2^W` | `m` |
| largest sum in a lane | `2 D (2^W + 2^10)² + 2^40 < 2^64`, asserted | `16 B 2^52 + 2^12 < 2^61` |
| digits of a result | below `2^W + 2^10`, two passes of carries | below `2^52`, exact |
| squaring | its own function | the multiplication |

`D` is the number of digits that are not zero in values below `2M`, `B` the number of blocks. With `M = −1 mod 2^W` (Orup, "Simplifying
Quotient Determination in High-Radix Modular Multiplication", ARITH 1995, describes such multiples) the lowest digit `t` of a
column is itself the digit of the multiple, and the carry after it is `(t + t(2^W − 1))/2^W = t`: no multiplications. `k` is
`−1/m mod 2^W`. A result modulo `M` goes back to the form with `2^(64L)` by one multiplication, and `blocks::reduce` makes it a
residue modulo `m`: its input is below `2M`, less than `m 2^(64L)`.

The exact digits of IFMA: after one pass of carries a digit is below `2^52 + 2^12`, so what is left is one bit per digit.
A comparison gives a bit for each digit above `2^52 − 1` and one for each equal to it; the addition `(above·2 + equal) ⊕ equal` of these two numbers
passes the bits on. There is no loop until nothing changes.

`R² mod m` is made from the `2^(128L) mod m` of the modulus with a square and a product with a power of two.

Constant time: no jump and no address depends on more than the lengths. The table is read whole for each window. In a build at level
3 all conditional jumps of these functions were read for 2048 bits (run 51968672487, x86_64 and AArch64): they compare loop counters with
constants or with the length of the exponent, or ask for the features of the processor. The vector instructions are in Intel's list too:
`VPMADD52LUQ`, `VPMADD52HUQ`, `VPMULUDQ`, `VPADDQ`, `VPSUBQ`, `VPSRLQ`, `VALIGNQ`, `VPTERNLOGQ`, `VPCMPUQ`, `KMOVB`, `VPERMQ`, `VPERM2I128`, `VPALIGNR`,
`VPBLENDD`, `VPBROADCASTQ`. AMD publishes no such list that was found.

Valgrind knows AVX2, runs `ADCX` and `ADOX` but does not report them, and has no AVX-512. So `deep.yml` runs DH, SRP and `rsa_raw` at four levels
each with `--cfg rock_check_only_kernel="scalar"` (words, no ADX), `"avx2"` with `--cfg rock_check_only_assume_adx`, and
`--cfg rock_check_only_portable_ifma`, where the code for IFMA runs with portable Rust for its instructions. That last one checks the
Rust code, not the machine code with IFMA; for this there is the reading above. Miri runs none of these kernels.

Stack: the code for AVX2 uses the most, up to 47 KiB at level `z` with fat LTO, 37 KiB at level 3. DH and SRP clear 56 KiB on x86_64 and
24 KiB elsewhere, and `residue` fails if an operation goes deeper. The table and the powers are wiped by the power itself.

Outside `blocks`, `avx2` and `ifma` there is no assembly and no `unsafe` in these modules; with `portable` they
compile under `forbid(unsafe_code)`. s2n-bignum/graviola were read as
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
- `ct_lookup` reads all 32 entries for every selection, one after another under a mask.
- `ct-check` `memcheck` runs DH, SRP and `rsa_raw` under Valgrind with secrets undefined at all
  compiler settings in `deep.yml`, on x86_64 and AArch64, with the kernels; it is the check for
  branches LLVM might introduce in the Rust around them.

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
- Montgomery multiplication, squaring and reduction at boundary values against `num-bigint` and,
  with the kernels in use, against the word-by-word Rust code (which nothing else runs then):
  moduli `2^(64L) − 1`, `2^(64L) − 189`, all-ones top word with zeros in the middle,
  `2^(64L−1) ± 1`, 3, and random ones of any length and with the top bit set; operands 0, 1,
  `m − 1`, all-ones words below `m`, random, and all-ones words of full width as the left factor;
  at `L` = 3, 4, 8, 12, 32, 48, 64. Squaring against multiplication. The words of `−m^−1 mod 2^256`.
  `pow_ct` and `pow_public_vartime` at 3072 bits as well.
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

- Powers with every kernel of the processor, the code for words, and the code for IFMA with portable Rust: against `num-bigint`
  at the same moduli, bases 0, 1, `m − 1` and random, exponents 0, 1, 2, all ones and random, at 2048, 3072 and 4096 bits.
  The AVX2 multiplication and squaring with the largest digits that can occur in every place. The last carries of IFMA over runs of
  digits `2^52 − 1`.

## Measurements (2026-12-26, eight words and small digits)

GitHub runners, main (6892aa6), this version and OpenSSL 3.5.5 in turn (3.0.13 on Neoverse N2, 4.1.1 on the M1), the fastest of five rounds, microseconds.
Run 51968672487, and 51969127722 for EPYC 9V45. In the second one, and on Neoverse N2 there, all other rows of `hot_paths_bench` stay within 3 %; their code is the same.

| 2048 bits | secret: before | after | OpenSSL | 65537: before | after | OpenSSL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EPYC 7763 (no IFMA) | 2967 | 1737 | 2208 | 20.3 | 14.9 | 18.5 |
| EPYC 9V74, IFMA | 2570 | 755 | 1930 | 17.7 | 13.0 | 16.0 |
| EPYC 9V74, AVX2 | 2570 | 1476 | 1930 | 17.7 | 13.0 | 16.0 |
| EPYC 9V45, IFMA | 1451 | 473 | 1390 | 10.2 | 8.6 | 11.7 |
| Xeon 8573C, IFMA | 2475 | 682 | 2128 | 17.1 | 14.6 | 18.4 |
| Xeon 8573C, AVX2 | 2475 | 1977 | 2128 | 17.1 | 14.6 | 18.4 |
| Neoverse N2 | 2709 | 2244 | 2452 | 18.8 | 15.5 | 19.0 |
| Apple M1 (virtual) | 1954 | 1676 | 1809 | 13.6 | 11.7 | 14.8 |

| secret exponent | 3072: before | after | OpenSSL | 4096: before | after | OpenSSL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EPYC 7763 | 9492 | 5049 | 7123 | 21960 | 12320 | 16520 |
| EPYC 9V74, IFMA | 8311 | 2591 | 6246 | 19209 | 5675 | 14516 |
| EPYC 9V45, IFMA | 4576 | 1406 | 4523 | 10522 | 3078 | 10498 |
| Xeon 8573C, IFMA | 7927 | 2144 | 7033 | 18423 | 4419 | 16538 |
| Neoverse N2 | 8716 | 7273 | 7753 | 20189 | 16874 | 17764 |
| Apple M1 (virtual) | 6440 | 5442 | 5727 | 14975 | 12886 | 13644 |

Of the runners seen, EPYC 9V74 (most machines) and 9V45, Xeon 8370C, 8573C, 6973P-C and 6975P-C have IFMA; EPYC 7763 and some 9V74 machines do not
report it.

On EPYC 7763 before the change (run 51959805795) a square took 1088 ns and a product 1389 ns, of which the reduction about 770 ns; a table lookup
about 290 ns, and everything except squares and products about 4 % of the power.

Steps on the way, 2048 bits and a secret exponent:

- `ADCX`/`ADOX` alone: 2200 µs on EPYC 7763 and 1900 on 9V74, the time of OpenSSL (run 51960928169). It stays for the public exponent, for `Modulus::new`
  and for processors without AVX2.
- AVX2 with one inverse per digit instead of the multiple `M`, loops by the compiler: 1970 µs on 7763 without a function for squares and 3030 with it,
  because the compiler put jumps and stores into the loop (run 51962701840). With `M` and the loop in assembly 1740 (run 51964067416). The
  function for squares takes 9 % off there.
- IFMA digit by digit: 1090 µs on 9V74 and 836 on 9V45; its loop waits for the latency of `VPMADD52`, 4 cycles. By blocks of four digits: 750 on 9V74.

Tried or computed, and not taken:

- AArch64: products of eight words from three of four (Karatsuba). 4.5 % less time on Neoverse N2 (2586 µs, run 51964940196), because it saves multiplications, not
  additions; rows of eight words give 17 %.
- A window of six bits for IFMA: at most 1.4 % by counting operations, for a table twice as large. Not measured.
- A squaring of its own for IFMA: not written.

Not measured: processors with AVX2 where `VPMULUDQ` starts once per cycle and not twice (AMD Zen 2 by uops.info), and Intel processors without AVX-512.
On such the gain over OpenSSL can be smaller or none. For an exponent of one or two bytes the AVX2 code is slower than the code for words: it has more to prepare.

## Measurements (2026-12-24, with the kernels)

GitHub runners, `bench.yml` with `what=compare`, run 51657421104: microseconds for one power, the
fastest of five rounds; main before the kernels, with them, and OpenSSL in the same run (for the
secret exponent with `BN_FLG_CONSTTIME`, for 65537 through an RSA key that keeps its Montgomery
constants). Shared machines: differences of a few percent mean nothing. On the M1 the time of
OpenSSL itself for the secret 2048-bit exponent was 2397 µs next to the old code and 1913 µs next
to the new code.

| bits, exponent | Xeon 6975P-C: before | after | OpenSSL | Neoverse V3: before | after | OpenSSL | Apple M1: before | after | OpenSSL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048, 65537 | 23.9 | 14.2 | 14.9 | 25.9 | 13.6 | 14.5 | 31.7 | 16.3 | 15.9 |
| 2048, secret | 3117 | 2041 | 1705 | 3328 | 2018 | 1818 | 4496 | 2049 | 1913 |
| 3072, 65537 | 56.7 | 30.1 | 32.2 | 58.5 | 29.4 | 30.8 | 73.1 | 38.5 | 39.2 |
| 3072, secret | 10464 | 6413 | 5638 | 11092 | 6404 | 5676 | 15466 | 7599 | 6174 |
| 4096, 65537 | 96.8 | 52.0 | 56.0 | 106.0 | 51.3 | 53.6 | 131.3 | 61.3 | 60.6 |
| 4096, secret | 24160 | 14675 | 13250 | 26855 | 14750 | 12950 | 34675 | 15836 | 14330 |

RSA-2048 PSS verification went from 25.2 to 15.4, 27.0 to 14.6 and 32.4 to 15.4 µs. In run
51654150477, before, after and OpenSSL for 2048 bits: EPYC 7763 39.2, 20.8, 18.7 (65537) and 4946,
2986, 2216 (secret); Neoverse N2 33.9, 18.8, 19.1 and 4322, 2739, 2454.

Tried and dropped: a table scan that keeps eight words of all entries in registers. It took 1% less
time for the whole power, while OpenSSL in the same run differed by up to 2% (run 51655474826).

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
fused CIOS brought it to num-bigint parity. The kernels above came later.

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
