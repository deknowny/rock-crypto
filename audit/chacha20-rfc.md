# ChaCha20 and ChaCha20-Poly1305

Notes to `src/chacha20` and `src/aead/chacha20poly1305`. The code was written from RFC 8439 and the XChaCha draft; the
list of sources is at the end.

## Counting

A round is four independent quarter rounds, each a serial chain of 4 additions, 4 XORs and 4 rotations.

**Layout.** With word `i` of several blocks in register `i`, a round needs no moves between lanes, only one
transposition at the end, and 16 registers. With a row of one block in a register, every round needs three moves per
block. The kernels use the first layout.

**AArch64.** A rotation by 16 or 8 is one instruction (`REV32`, `TBL`), by 12 or 7 two (`SHL`, `SRI`). For four blocks this is
16 + 16 + 24 = 56 instructions per round, and the chain takes 28 cycles with a latency of 2. On a core with two vector
units both limits are 28 cycles, so one group of four blocks is enough; a core with four units needs two groups.
The two groups together have more values than there are registers, so some go through memory.

The integer units have time left next to a group of four blocks. A round of one block is 48 instructions there (each
rotated word goes into an addition next, and `ADD` cannot rotate its operand), and a block of the authenticator is
about 20. Four integer units can do 112 in the 28 cycles of a round. The kernel for two vector units therefore
computes a fifth block of the message on them.

`XAR` of SVE2 is an XOR and a rotation in one instruction: 32 instructions per round and a chain of 16 cycles. On a
Neoverse N2 `XAR` has one unit and the additions take the other: again both limits are the same, 16 cycles.

A message of up to 64 bytes needs two blocks, and with NEON they are computed on the integer units, where a round is a chain
of 12 cycles. One block uses 4 units of an Apple M1, which has 6: 48 instructions in 12 cycles. One after the other, two
blocks take 24 cycles per round, and a round of each in turn 16. The 32 words do not fit into the registers. LLVM adds
some 20 loads and stores to the 192 instructions of a double round, which go to other units.

From 65 to 256 bytes an Apple M1 had to run the eight blocks, of which it needs at most four, and the chain of 28 cycles. It
has no SVE2, but `XAR` of the SHA-3 extension, with a latency of 2 and four per cycle. That one rotates words of 64 bits. If a word of the state
is in both halves of them, both halves come out as the word rotated by the same distance. A register then has a word of two blocks instead of four,
so four blocks take 64 instructions per round, and all 32 registers. The chain is 16 cycles, in which four units have time for exactly these
64. The block with the one-time key runs on the integer units beside them. That is all of a message of up to 256 bytes, in 320 cycles for the
rounds instead of 560, by this count. For whole groups there is no gain: eight blocks would take 32 cycles per round instead of 28. A Neoverse N2 executes one of
these `XAR` per cycle. There it is not used, see `PREFER_XAR`.

**x86_64.** Eight blocks per group. AVX2 needs a byte shuffle for the rotations by 16 and 8 and three instructions for the
others, 64 per round. The 16 words and a temporary do not fit into 16 registers; with two quarter rounds after the other
two, fewer words go through memory than with all four side by side. AVX-512VL has 32 registers and a rotation instruction, 48 per round, on registers of 256 bits.

Eight blocks are too many for a short message. For up to 320 bytes, which with the one-time key are six blocks, there is
a kernel with a row of two blocks in a register. A round of one register set is a chain of 12 cycles with AVX-512VL and 14
with AVX2; up to three sets run side by side in about the time of one. Three moves turn columns into diagonals. The row that stays is
the second one, `b`: a round computes it last, and the next one needs it first. With any other choice the chain is one cycle
per round longer. The kernel has no transposition and a smaller stack, and it is not run beside the authenticator, which has
no key until it is done.

The compiler must not know the constants of the two byte shuffles. LLVM replaced the rotation by 16 by two shuffles of
16-bit halves, and moved the shuffle of the rotation by 8 from the result of an XOR to its two arguments: 72 instructions
per round instead of 64, the additional 8 all on the shuffle unit. The kernel now has the instruction in inline assembly
with the constant in memory.

A CPU without AVX2 and BMI2, or a build that may only use the baseline of x86_64, computes one block at a time with the
portable code. A kernel of four blocks with SSSE3 was tried and left out: on a Xeon 6975P-C it took 15 % less time than
the portable code for 4 KiB and more, but 37 % more for 128 bytes, for some 280 lines. No older CPU was measured.

**The authenticator** has a chain of about 11 cycles per block of 16 bytes on the integer units and only 6
multiplications (see `poly1305-rfc.md`). Four blocks of ChaCha20 are 16 of its blocks, eight are 32. That is less than
the 20 rounds take in all kernels, so it runs between the rounds, one or two blocks after each, until all are done.
Nothing is gained by vectors for Poly1305 while this holds. It would not hold for registers of 512 bits, therefore the
AVX-512 kernel uses 256.

**The one-time key** is the block with counter 0. In the first group the integer units have no message to
authenticate yet, because the key does not exist. They compute this block instead, and the vector kernel starts at counter 1.

## Order of the work

- Opening authenticates a group between the rounds that make its keystream, then decrypts it.
- Sealing authenticates the group before, since the ciphertext of the current one does not exist yet.
- The ciphertext of the first blocks has nothing beside it when opening, because these blocks bring the one-time key, and
  that of the last ones when sealing. The keystream need not be made in the order of the message, though: opening begins with the
  keystream for its end. Then all groups before the end are authenticated beside their own keystream, and only the end alone, which is a
  rest of a group. For 1350 bytes and groups of 512 that is 326 bytes and not 512.
- If the number of blocks is a multiple of a group and up to 5 more on x86_64, or one more with NEON, these few come
  from the kernel for short messages together with the one-time key. That is less work than one more group. With `XAR` on Apple
  opening does this for 2 to 4 more too. Sealing does not: it makes a whole group first and authenticates it beside the end,
  and with the end first nothing would be left to run beside the authenticator of the last group.
- The rest of a message that is not a whole group uses the keystream of a whole group from a buffer.

Opening compares the tag before it decrypts the end of a message, and so all of a message that is not longer than a group: 512 bytes
on x86_64 and with 8 NEON blocks at a time, 320 with 5 and 256 with SVE2. The portable code always does. Of a longer message everything
before the end is decrypted while it is authenticated, so that plaintext is in the caller's buffer before the comparison. A wrong tag zeroes the
buffer in every case. The public documentation promises the comparison first for up to 256 bytes. A test opens every length up to
2200 bytes with a wrong tag and checks that the end is still encrypted, for every kernel with its own group, and for the one that is
chosen with the lengths above.

## Measurements

`examples/aead_ring_bench.rs` on the shared machines of GitHub, 2026-12-25: time of this crate divided by that of ring
0.17.14 on the same machine, sealing / opening, with 13 bytes of AAD. Below 1 this crate is faster.

| | 64 B | 256 B | 1350 B | 16 KiB |
| --- | --- | --- | --- | --- |
| Neoverse V3, SVE2 (draft) | 0.75 / 0.76 | 0.70 / 0.59 | 0.59 / 0.55 | 0.57 / 0.57 |
| Neoverse V3, NEON only (draft) | 0.70 / 0.73 | 0.95 / 0.79 | 0.94 / 0.87 | 0.93 / 0.91 |
| Neoverse N2, SVE2 | 0.94 / 0.96 | 0.78 / 0.65 | 0.74 / 0.72 | 0.74 / 0.74 |
| Neoverse N2, NEON only | 0.92 / 0.94 | 0.98 / 0.81 | 0.98 / 0.94 | 0.98 / 0.96 |
| Apple M1 (virtual), NEON and `XAR` | 0.83 to 0.89 / 0.93 | 1.04 / 0.83 | 0.92 / 0.81 | 0.80 / 0.80 |
| Xeon 8370C, AVX-512VL | 0.81 / 0.83 | 0.90 / 0.91 | 0.95 / 1.00 | 0.95 / 0.95 |
| EPYC 9V45, AVX-512VL | 0.83 / 0.82 | 0.88 / 0.85 | 0.81 / 0.77 | 0.83 / 0.82 |
| EPYC 7763, AVX2 | 0.98 / 0.98 | 1.01 / 1.02 | 0.97 / 1.02 | 0.97 / 0.96 |
| Apple M1 (virtual), NEON, before | 1.28 / 1.24 | 1.44 / 1.11 | 0.92 / 0.88 | 0.80 / 0.79 |
| Xeon 6975P-C, AVX-512VL, before | 1.04 / 1.03 | 1.19 / 1.16 | 0.95 / 1.05 | 0.96 / 0.95 |
| Xeon 8370C, AVX-512VL, before | 1.02 / 1.02 | 1.08 / 1.08 | 1.05 / 1.14 | 1.02 / 1.02 |
| EPYC 9V45, AVX-512VL, before | 0.98 / 0.98 | 1.02 / 1.03 | 0.94 / 0.92 | 0.91 / 0.90 |
| EPYC 7763, AVX2, before | 1.14 / 1.15 | 1.17 / 1.20 | 1.03 / 1.17 | 1.02 / 1.01 |

The sizes that are weakest against ring:

| | 128 B | 576 B |
| --- | --- | --- |
| Neoverse N2, NEON only | 1.20 / 1.23 | 0.99 / 0.86 |
| Apple M1 (virtual), NEON and `XAR` | 1.03 / 1.08 | 1.34 / 0.88 |
| EPYC 7763, AVX2 | 1.04 / 1.04 | 1.22 / 1.09 |

The draft had four instructions more per block in the authenticator. The rows marked "before" are from the code before the changes of that
day for short messages. Of the Xeon 6975P-C only sealing was measured after them: 0.79 for 64 bytes and 0.91 for 16 KiB (run 51791871004). The changes are:

- Rows of the state that a kernel loads whole are no longer written word by word before, and neither is a partial block of the
  authenticator: the CPU cannot forward several stores to one load and waits until they are done. On an EPYC 9V74 this was 10 to
  15 % of a message of up to 320 bytes.
- Another choice of the row that stays, see above: 2 to 3 % up to 192 bytes with AVX2.
- The shorter chain of the authenticator: 3 % for short messages and up to 6 % for long ones.
- Opening starts with the end: 5 to 10 % of 1350 bytes. If the rest is one block, 576 bytes take 28 % less with AVX2.
- With NEON, two blocks on the integer units in turn and a smaller cleared area for up to 64 bytes.

Clearing 3072 bytes takes 25 ns and 5120 bytes 40 ns on an EPYC 9V74, about 32 bytes per cycle, of 150 to 400 ns for messages of
16 to 512 bytes. Only a smaller area would be faster. The other known reason why some sizes are still slower than ring on x86_64
is that up to 320 bytes the authenticator runs after the keystream and not beside it. The comparison before the decryption costs opening 64 to 256 bytes 4 to 6 % on a Neoverse V3 and about 2 % on a Xeon.

The changes for up to 64 bytes let messages of 16 and 64 bytes on a virtual Apple M1 take 25 to 33 % less time.

The kernel with `XAR` on a virtual Apple M1 (run [51843943457](https://github.com/deknowny/rock-crypto/actions/runs/51843943457)), time divided by that of the code
before it, sealing / opening. The other sizes measured, 16 bytes to 16 KiB, are within 0.4 %. That includes 64 bytes, which this kernel does not
change: the two values against ring in the table above are both from this run, 0.89 for the code before.

| | 65 B | 128 B | 192 B | 256 B | 576 B | 640 B | 704 B | 768 B | 1088 B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| as it is | 0.70 / 0.71 | 0.71 / 0.73 | 0.73 / 0.74 | 0.74 / 0.76 | 1.00 / 1.00 | 1.00 / 0.89 | 1.00 / 0.90 | 1.00 / 0.90 | 1.00 / 1.00 |
| with `XAR` for every end of 1 to 4 blocks | 0.70 / 0.71 | 0.71 / 0.73 | 0.73 / 0.74 | 0.74 / 0.76 | 1.05 / 1.06 | 1.10 / 0.89 | 1.06 / 0.90 | 1.02 / 0.90 | 1.04 / 1.05 |

There this crate is still slower than ring from 65 to 256 bytes when sealing (2 to 4 %), at 65 and 128 bytes when opening (8 to 9 %), and 16 (5 %), at 320 bytes
(1.04 / 1.15) and when sealing 512 to 768 and 1088 bytes, most of all 576 (1.34).

## Constant time and memory

Additions, XORs, rotations by constants and fixed permutations only. Branches and addresses depend on lengths, which
are public, and on whether the tag is right.

The compiler spills words of the state, and the kernels keep a group of keystream on the stack. Every public
function overwrites the stack below it. `ct-check/src/bin/residue.rs` looks there for the key, the one-time key, the forms
of `r` and the keystream, and checks that the cleared part reaches as deep as the used one. Registers keep their content.

The most stack that an operation used, in bytes, over the lengths of `residue.rs`. The frames of the calling program are
included, so the crate itself uses less. "X" is XChaCha20-Poly1305, which has the ChaCha20-Poly1305 below it.

| Optimization level | 1 | 3 | s | z | cleared |
| --- | --- | --- | --- | --- | --- |
| X, up to 320 bytes, x86_64, AVX2 or AVX-512VL | 2288 | 1144 | 2368 | 2480 | 3072 |
| X, longer, AVX2 | 3928 | 3216 | 4160 | 4216 | 5120 |
| X, longer, AVX-512VL | 3608 | 2472 | 3952 | 4200 | 5120 |
| X, any length, portable on x86_64 | 964 | 932 | 1092 | 1128 | 3072 or 5120 |
| X, up to 64 bytes, NEON | 1472 | 1040 | 1304 | 1528 | 2048 |
| X, 65 to 256 bytes, NEON with `XAR` | 2504 | 1528 | 2408 | 2504 | 3328 |
| X, NEON, 5 blocks | 2188 | 2488 | 2880 | 3320 | 5120 |
| X, NEON, 8 blocks, also after `XAR` | 3384 | 3032 | 4088 | 4200 | 5120 |
| X, up to 64 bytes, Apple M1 | 1440 | 1076 | 1272 | 1528 | 2048 |
| X, 65 to 256 bytes, `XAR`, Apple M1 | 2488 | 1576 | 2360 | 2504 | 3328 |
| X, longer, Apple M1 | 3336 | 3128 | 4008 | 4200 | 5120 |
| X, any length, SVE2 | 1688 | 1768 | 2600 | 2888 | 5120 |
| ChaCha20, AVX2, the most of all kernels | 2984 | 1608 | 2900 | 3160 | 4096 |
| Poly1305, x86_64 or AArch64, the greater | 360 | 288 | 360 | 432 | 768 |

The other rows for NEON, `XAR` and SVE2 are from Linux on a Neoverse V3 (run [51843946729](https://github.com/deknowny/rock-crypto/actions/runs/51843946729)),
those of the Apple M1 from macOS (run [51843943457](https://github.com/deknowny/rock-crypto/actions/runs/51843943457)).

With fat LTO or Rust 1.89 the longer messages take up to 4600 bytes (Apple; 4424 on Linux), those of up to 64 bytes with NEON up to 1576 (1552), and those of up to 256
bytes with `XAR` up to 2696 on both. The
smallest margins are therefore 520 bytes for the AEADs, 592 for their short messages on x86_64, 472 on AArch64, 632 with `XAR`, 824 for ChaCha20 and 336 for
Poly1305. Another compiler can need more, which the check would show. Every public operation clears once: an area inside
another one would start and end deeper. If the clearing is switched off for a test, the same search finds the key and
nearly all of the keystream of a short message, for example 36 of 39 pieces for 200 bytes.

A machine only runs the best kernel that it has. `--cfg rock_check_only_kernel="..."` (see `src/cpu.rs`) hides the better ones
from a build of the checks. What proves what:

| Kernel | Unit tests with it as the chosen one | Memcheck, key and message undefined | Stack, levels 1, 3, s, z | Timing test |
| --- | --- | --- | --- | --- |
| portable, x86_64 | every run | every run | every run | |
| AVX2 | every run | every run | every run | |
| AVX-512VL | where the machine has it | not possible | where the machine has it | by hand |
| NEON, 5 blocks | every run | every run | every run | |
| NEON, 8 blocks | every run | every run | every run | |
| NEON with `XAR` for up to 256 bytes | where the machine has it, and on macOS | every run, with an XOR and shifts for `XAR` | where the machine has it, and on macOS | by hand |
| SVE2 | where the machine has it | not possible | where the machine has it | by hand |

Valgrind can run neither AVX-512 nor SVE2 nor `XAR` of the SHA-3 extension (3.22 stops at it). For Memcheck the kernel with the latter is built with an
XOR and two shifts in place of each `XAR`, and without the extension, so that the compiler cannot put it back
(`--cfg rock_check_only_no_xar`). That checks the same source code but for this instruction. It is not the same machine code: without `XAR` the compiler
assigns the registers and the stack in another way. With a jump on a word of the key put into
`few_xar`, Memcheck reported it at every level. For all three there is the statistical timing test `timing -- chacha` in the manual
workflow: random keys and messages against fixed ones, at 64, 200, 320, 1350 and 4096 bytes. On 2026-12-25, over all but the slowest 5 % of the samples:

| | Largest difference of the means | Largest \|t\| | Largest \|t\| for two equal inputs |
| --- | --- | --- | --- |
| AVX-512VL, EPYC 9V45, run [51756025596](https://github.com/deknowny/rock-crypto/actions/runs/51756025596) | 0.41 ns (opening 4096 bytes, \|t\| 2.36) | 3.24 (sealing 64, 0.04 ns), 3.13 (sealing 1350, 0.22 ns) | 1.98 |
| SVE2, Neoverse N2, run [51757016062](https://github.com/deknowny/rock-crypto/actions/runs/51757016062) | 0.08 ns (opening 320) | 2.14 (sealing 4096, 0.07 ns) | 2.09 |
| NEON with `XAR`, Neoverse V3, run [51829331871](https://github.com/deknowny/rock-crypto/actions/runs/51829331871) | 0.11 ns (sealing 4096) | 2.36 (sealing 4096), at 200 bytes 1.75 (0.04 ns) | 3.16 (sealing 200, 0.06 ns) |

The first two runs were without 200 bytes. On an Apple M1 (run [51843943457](https://github.com/deknowny/rock-crypto/actions/runs/51843943457)) the largest |t| was 3.33 (sealing 200 bytes, 0.72 ns)
and 2.16 for two equal inputs, over the faster half of the samples 4.15 (sealing 320 bytes) and 2.26. The largest difference of
the means was 24.64 ns (sealing 4096 bytes, |t| 2.99), and up to 16.30 ns for two equal inputs (opening 4096). The two values of |t| came from comparing two
fixed inputs in one order, and with the other order there was nothing (0.94 and 0.31).

Sealing 200 and 320 bytes was therefore repeated on a virtual Apple M1 with four times as many samples (run
[51851308763](https://github.com/deknowny/rock-crypto/actions/runs/51851308763)): with three new seeds, each of which gives other fixed inputs, and three times with
the inputs of the first run. Before the run it was laid down what counts as a dependence on the input: in all three repeats the
same sign for the two fixed inputs, the opposite one after they are exchanged, and |t| of 4.5 or more at least once. The values are t over the
faster half / over 95 % of the samples, and the difference of the means:

| | Seed | Two fixed inputs | The same, exchanged | Two equal inputs |
| --- | --- | --- | --- | --- |
| 200 B | 101 | -0.91 / -0.02 (-0.01 ns) | 0.46 / 0.61 (0.08 ns) | 0.54 / -0.90 (-0.26 ns) |
| 200 B | 102 | 3.46 / 0.86 (0.46 ns) | 1.57 / 0.19 (0.10 ns) | 0.88 / 0.69 (0.35 ns) |
| 200 B | 103 | -2.06 / 0.23 (0.13 ns) | 1.42 / 0.85 (0.50 ns) | 0.56 / 1.00 (0.35 ns) |
| 200 B | first run's, 1 | 0.80 / -0.28 (-0.16 ns) | 1.12 / 1.51 (0.92 ns) | 1.66 / 1.43 (0.56 ns) |
| 200 B | first run's, 2 | -0.40 / -0.58 (-0.26 ns) | 0.08 / 0.47 (0.21 ns) | -0.81 / 1.81 (0.66 ns) |
| 200 B | first run's, 3 | -2.10 / 0.66 (0.20 ns) | -0.88 / -0.74 (-0.25 ns) | -0.66 / 0.01 (0.01 ns) |
| 320 B | 101 | -7.56 / -2.66 (-3.18 ns) | -1.00 / -0.03 (-0.03 ns) | -1.20 / -0.59 (-0.42 ns) |
| 320 B | 102 | 1.50 / 1.72 (1.67 ns) | -2.63 / -0.49 (-0.40 ns) | -3.55 / -1.67 (-1.71 ns) |
| 320 B | 103 | 0.33 / -0.78 (-0.68 ns) | -1.40 / -1.53 (-1.61 ns) | -1.18 / -2.89 (-1.71 ns) |
| 320 B | first run's, 1 | 3.28 / 3.23 (1.27 ns) | -0.70 / -0.75 (-0.53 ns) | -0.63 / 0.17 (0.19 ns) |
| 320 B | first run's, 2 | 4.37 / 2.04 (1.94 ns) | -0.65 / -0.85 (-0.88 ns) | -1.08 / -1.02 (-0.98 ns) |
| 320 B | first run's, 3 | 0.58 / -0.68 (-0.38 ns) | 0.20 / 0.30 (0.19 ns) | -0.92 / -1.14 (-1.20 ns) |

By that rule no dependence was found, but the rule was weak: another seed gives other inputs, so the signs of different seeds say
nothing about each other. And one value is far above 4.5: -7.56 for 320 bytes with seed 101, though a dependence on these inputs would have
shown with the opposite sign and about the same size after the exchange, where t was -1.00.

Sealing 320 bytes was therefore measured once more, with the spread between repeats and not inside one, since bursts on a shared machine
make t inside a repeat too large (run [51852712422](https://github.com/deknowny/rock-crypto/actions/runs/51852712422)). Ten repeats of 3.2 million samples each, with the
order of the samples drawn anew in each, and the groups in turn. For every repeat, d is half of the difference between the result for two fixed inputs and
that after their exchange: a dependence on the input stays in it, and what comes from the place or the order cancels out. The rule,
again from before the run: t of the ten d (9 degrees of freedom) above 4.8 in either view is a dependence, below 2.3 in both is none found, and
two equal inputs, treated the same way, must stay below 2.3. The last column is the largest |t| inside a single repeat, for fixed / equal inputs.

| Sealing 320 bytes | t, faster half | d, 95 % interval | t, 95 % of the samples | d, 95 % interval | t for equal inputs | Inside a repeat |
| --- | --- | --- | --- | --- | --- | --- |
| this code, seed 101 | -0.66 | -0.027 to 0.015 ns | -0.29 | -0.148 to 0.114 ns | -0.38, -0.86 | 3.24 / 3.44 |
| this code, inputs of the first run | 0.23 | -0.029 to 0.036 ns | 0.80 | -0.043 to 0.090 ns | -1.62, -0.63 | 5.94 / 3.96 |
| the code before `XAR`, seed 101 | 0.53 | -0.015 to 0.024 ns | -0.71 | -0.132 to 0.069 ns | -0.09, -0.28 | 4.92 / 11.74 |

No dependence was found. For these two pairs of inputs a difference of more than 0.04 ns in the faster half, or 0.15 ns over 95 % of the samples,
is outside the intervals. Equal inputs reached 11.74 inside a repeat, so on this machine a value like 7.56 is no sign of a dependence by
itself. Other inputs and lengths were not measured this way.

Over the faster half of the samples the largest |t| was 3.81 with AVX-512VL (opening 64 bytes, 0.04 ns) and 3.13 for two equal inputs in
the runs on Linux in the first of these tables; on a Xeon 8370C two equal inputs reached 4.24 (run 51794340116).
That is weaker than Memcheck. What
supports it: the kernels with AVX-512VL and SVE2 are the same Rust code as their neighbours, `keystream` and the loops around it, and differ only in
the rotation, `VPROLD` or `XAR`, by a constant. The one with `XAR` of the SHA-3 extension, `few_xar`, was read as machine code from its first instruction to its last, as
built for Apple at level 3: the only branch is that of the loop over the rounds, on its counter, and every
address is the stack pointer, an argument or a constant, plus a fixed offset.

Arm lists `XAR` as an instruction with data-independent timing, but promises that only while the bit `PSTATE.DIT` is set; without it the architecture makes no statement about the time of any instruction. This crate does not set the bit. For all code
on AArch64, then, constant time rests on how the processors behave, not on a guarantee of the architecture.

`scripts/kernels.py` runs the unit tests with every kernel of the machine in turn and fails if the set that the tests of the
keystream saw is not the expected one. The tests of the AEAD call the public functions, which use the chosen kernel. If a machine lacks AVX-512VL, SVE2 or the SHA-3 extension, it says that the kernel was not tested. On
macOS the workflow asks for the kernel with `XAR` by name, so another choice there fails.

## Unsafe code

- Loads and stores of the vector kernels, each through a reference to an array of the right length.
- Calls of functions with target features. A value of `Neon`, `Xar`, `Sve2`, `Avx2` or `Avx512Vl` is made only by the
  detection, and a kernel cannot be called without one.
- One assembly block per round for `XAR`, on the low 128 bits of the SVE registers, so it is correct for every vector
  length. It has no memory operands and does not touch the stack or the flags.

- One instruction of inline assembly, `VPSHUFB` with a constant from memory, see above. Miri uses the intrinsic instead.

## Tests

- all vectors of RFC 8439, sections 2.3 to 2.8 and appendix A, and of the XChaCha draft, sections 2.2.1 and A. The program
  `ct-check/src/bin/vectors.rs` repeats them on x86_64, AArch64, 32-bit x86, big-endian s390x and WebAssembly;
- the vector files of ring and Wycheproof;
- every length from 0 to 832 bytes of ChaCha20 against single blocks, from six counters up to the last possible one;
- a wrong key in each bit, a shorter or longer ciphertext or AAD, a byte moved between the two, a tag of zeros, and
  every bit of short ciphertexts;
- messages sealed here and opened by ring, and the other way round;
- every length from 0 to 2200 bytes for every kernel that the CPU has, at changing alignments, against ring and
  RustCrypto; bytes around the message must not change;
- the counter up to `u32::MAX`, and the refusal to go beyond;
- a changed bit in the tag, the nonce, the AAD and every byte of the ciphertext, and the zeroed buffer after that.

## Sources

Opened on 2026-12-24:

- RFC 8439, <https://www.rfc-editor.org/rfc/rfc8439.txt>
- draft-irtf-cfrg-xchacha-03, <https://www.ietf.org/archive/id/draft-irtf-cfrg-xchacha-03.txt>
- D. J. Bernstein, ChaCha, a variant of Salsa20, <https://cr.yp.to/chacha/chacha-20080128.pdf>
- Arm Neoverse N2 Software Optimization Guide, <https://documentation-service.arm.com/static/66880d189082ad344b14c342>
- D. Johnson, Apple M1 Firestorm instruction tables, <https://dougallj.github.io/applecpu/firestorm-simd.html>
- uops.info, `VPROLD` and `VPSHUFB`, <https://uops.info/html-instr/VPROLD_YMM_YMM_I8.html>,
  <https://uops.info/html-instr/VPSHUFB_YMM_YMM_YMM.html>
- Rust documentation of `core::arch`, <https://doc.rust-lang.org/nightly/core/arch/aarch64/fn.vsriq_n_u32.html>

Opened on 2026-12-25 for the short messages:

- D. Johnson, Apple M1 Firestorm instruction tables, <https://dougallj.github.io/applecpu/firestorm-int.html> and
  <https://dougallj.github.io/applecpu/firestorm-simd.html>
- Arm, description of `XAR` (Advanced SIMD), <https://www.scs.stanford.edu/~zyedidia/arm64/xar_advsimd.html>
- Arm, description of the register `DIT`, <https://arm.jonpalmisc.com/latest_sysreg/AArch64-dit>
- Rust documentation of `vxarq_u64`, <https://doc.rust-lang.org/core/arch/aarch64/fn.vxarq_u64.html>

No source code of another implementation of ChaCha20 or of this AEAD was opened while this one was written, neither from
other projects nor an earlier one from this repository. `ring` and RustCrypto serve the tests through their public
functions.
