# Poly1305

Notes to `src/poly1305`. The code was written from RFC 8439; the list of sources is at the end.

## Representation

The message is evaluated modulo `p = 2^130 - 5` with the accumulator in the natural words of the machine:
two words of 64 bits (`wide.rs`) or four of 32 bits (`narrow.rs`), and a small top word. Let `w` be the
word size, `n` the number of words, `n w = 128`, and `X = 2^w`.

The clamping of RFC 8439, section 2.5, clears the top four bits of every 32-bit word of `r` and the low two
bits of all but the first. So for either word size

- every word of `r` is below `2^(w-4)`: a sum of a few products of a word by a word of `r` fits into `2 w` bits;
- every word `r_j` with `j > 0` is a multiple of 4, and `X^n r_j = 2^130 (r_j / 4) = 5 r_j / 4 (mod p)`.

`s_j = 5 r_j / 4` is an integer below `1.25 * 2^(w-4)`, computed once per key as `r_j + (r_j >> 2)`. Column `k < n` of
the product `h r` is `sum(h_i r_(k-i), i <= k) + sum(h_i s_(k+n-i), i > k)`, where `i` runs up to `n`, and the top
column is `h_n r_0`.

For `w = 64` a block costs four multiplications with a double-width result and two with a single-width one. Limbs
of 26 or 44 bits, which leave more room for delayed carries, would need 25 or 9 products. Carries are cheap on the
integer units, products and registers are not, and the vector units are busy with ChaCha20.

## Bounds

Invariant between blocks: the lower words are arbitrary, the top word is at most 4.

1. Adding a block and its bit `2^128`: the top word is at most `4 + 1 + 1 = 6`.
2. Columns, in units of `2^(2w-4)`, largest first:

   | | column 0 | 1 | 2 | 3 | top, in units of `2^(w-4)` |
   | --- | --- | --- | --- | --- | --- |
   | `w = 64` | 2.25 | 2.00 | | | 8.0 |
   | `w = 32` | 4.75 | 4.50 | 4.25 | 4.00 | 10.0 |

   A double word holds 16 units, and the top column with its carry fits into one word.
3. The top column is `d = 4 q + t`. `d X^n = 2^130 q + t X^n = 5 q + t X^n (mod p)`, and `5 q = (d & ~3) + (d >> 2)` is
   at most 12.5 units, so it fits into a word as well.
4. Adding `5 q` gives at most one carry into `t <= 3`: the top word is at most 4 again.

`wide.rs` does steps 2 to 4 with one carry less in the chain. It splits the two products into halves,
`d0 + X high0` and `d1 + X high1`, and adds the terms with `h2` and the high halves:

- `e1 = high0 + h2 s1`, below 9.75 units of `2^60`, belongs to `X` like `d1`;
- `d2 = high1 + h2 r0`, below 8 units, belongs to `X^2`. The carry out of `d1 + e1` would be part of it. It is left out, so `d2` and `5 q`,
  at most 10 units, do not wait for that sum.

Then `(d0 + d1 X) + (5 q + e1 X)` is one sum of two numbers below `2^128`. Its carry has the weight `X^2` and goes to `t`, which gives at
most 4. The carry that was left out is in it.

`5 q` is `(d2 >> 2) * 5` there, a shift and an addition with a shifted operand. From `(d2 & ~3) + (d2 >> 2)` LLVM made two separate
additions to `d0` and lost the carry flag: 24 instructions per block after the message is added and not 20. On a Neoverse N2, where a
fifth block of ChaCha20 runs on the same units, long messages took 5 % longer with that.

By the latencies of a multiplication, 3 cycles for the low half and 4 for the high one, and one of everything else, the chain from
`h0` to the next `h0` had 13 cycles, and it was 14 to 15 in the code that LLVM made; now it has 11. That is the time per block where nothing
else limits it. Next to the rounds of ChaCha20 the gain is in the instructions that are saved.

Two blocks per step with `r^2`, `(h + m) r^2 + m' r`, were tried and dropped. `r^2` is not clamped: the sums need more than 128 bits,
and the code had 115 instructions for two blocks, no faster than the short chain on an EPYC 9V45.

A rest of 1 to 15 bytes is loaded with two loads that overlap. Before, it was copied into a zeroed buffer: calls of `memset` and `memcpy`,
and then loads of words that several stores had written, for which the CPU waits until these stores are done. With the same fault at the
last row of the ChaCha20 state that took 20 to 23 ns of a message of the AEAD on an EPYC 9V74 and a 9V45.

`scripts/poly1305_bounds.py` follows the same steps with exact integers and the largest inputs. It checks every
value against its type, and then the formulas against the definition for random and extreme inputs. The unit tests
do the same with the compiled code; debug builds also check each addition for overflow.

## The end

`h < 5 * 2^128 < 2 p`, so at most one `p` has to be subtracted. With `q = (h + 5) >> 130`, which is 1 exactly if
`h >= p`, the tag is `h - p q + s = h + 5 q + s (mod 2^128)`: there is no selection between two values and thus nothing
that a compiler could turn into a branch.

## Constant time and memory

No branch and no index depends on the key, the message or the accumulator; lengths are public. Multiplication
instructions of the supported CPUs take the same time for all operands (some small 32-bit cores have an early exit;
the crate makes no promise there). `ct-check` runs the compiled code under Memcheck with the key marked as undefined.

`Context` wipes itself when it is dropped, and every public function overwrites the stack that it has used.
`ct-check/src/bin/residue.rs` looks for the key, the clamped `r`, `5 r1 / 4` and other forms of `r` there.

## Tests

- all vectors of RFC 8439, sections 2.5.2 and A.3 (also on 32-bit, big-endian and WebAssembly targets);
- one step from arbitrary accumulators, and the last reduction around 0, `p` and `2^130`, for both word sizes against
  big integers;
- messages of 0 to 300 bytes and some longer ones, random and with many bytes 0x00 and 0xff, against big integers;
- the tag of an empty message is `s`;
- messages of 4 to 34 KiB, random and with extreme keys and bytes, whole and in pieces of many sizes, against big integers;
- every pair of cuts of short messages and random cuts of long ones.

## Sources

Opened on 2026-12-24:

- RFC 8439, <https://www.rfc-editor.org/rfc/rfc8439.txt>
- D. J. Bernstein, The Poly1305-AES message-authentication code, <https://cr.yp.to/mac/poly1305-20050329.pdf>
- Arm Neoverse N2 Software Optimization Guide, <https://documentation-service.arm.com/static/66880d189082ad344b14c342>
- uops.info, `MULX`, <https://uops.info/html-instr/MULX_R64_R64_R64.html>

No source code of another implementation of Poly1305 was opened while this one was written, neither from other
projects nor an earlier one from this repository. RFC 8439 itself quotes a short C function for the clamping; only the
mask is used. `ring` and `num-bigint` serve the tests through their public functions.
