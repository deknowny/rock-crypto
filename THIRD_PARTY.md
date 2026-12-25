# Third-party code and data

## GHASH multiplication (`src/aead/aes_gcm/ghash.rs`)

`bmul64` and the block function are a Rust adaptation of the constant-time `ghash_ctmul64` from
[BearSSL](https://bearssl.org/):

> Copyright (c) 2016 Thomas Pornin <pornin@bolet.org>
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
> NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
> OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## ML-KEM number-theoretic transform (`src/mlkem/mod.rs`)

`montgomery_reduce`, `fqmul`, `barrett_reduce` and the lazy reduction plan of the two transforms
follow the Kyber reference implementation, [pq-crystals/kyber](https://github.com/pq-crystals/kyber),
which its authors offer under CC0 1.0 or Apache-2.0, at the user's choice. rock uses it under CC0.

## Test vectors

Files in `tests/data/` keep their own licences, listed in `tests/data/README.md`.

## Code in the history of this repository

The kernels and the arithmetic of ChaCha20, HChaCha20, Poly1305 and ChaCha20-Poly1305 were written anew on 2026-12-24 and
2026-12-25 from RFC 8439 and the XChaCha draft, without a look at other implementations or at the former code; `audit/chacha20-rfc.md` and `audit/poly1305-rfc.md`
list the sources. The present code therefore takes nothing from the projects
below. Kept from before are the public interface with its documentation and the short module that makes XChaCha20-Poly1305 out of
HChaCha20 and ChaCha20-Poly1305. The former code was never part of a
release, but it is in the history of this repository up to that change, and these notes belong to it.

### Former ChaCha20 (`src/chacha20/`)

Its AArch64 kernels, `src/chacha20/asm/aarch64/*.s`, were written for rock after and while studying other
implementations, so they are not an independent design. Taken from them as ideas: one or two scalar blocks
interleaved with four or six NEON blocks, the 512-byte loop of `xor8.s` with six NEON and two scalar blocks and an
in-frame tail block, rotation by 8 bits with `tbl`, constants kept in registers between groups, and the transposition
before the output is stored. `audit/chacha20.md` describes the comparison. The portable
code and the first one-block kernel were committed shortly before the notes of that study; whether the files had been
read by then is not recorded. The x86_64 code came after it, with its results at hand.

Files studied, at the versions used:

| Project, commit | File | Copyright and licence stated in the file |
| --- | --- | --- |
| [OpenSSL](https://github.com/openssl/openssl) `83ef5622a64d` | `crypto/chacha/asm/chacha-armv8.pl` | Copyright 2016-2025 The OpenSSL Project Authors; Apache-2.0 |
| [AWS-LC](https://github.com/aws/aws-lc) `44766fa7daa8` | `crypto/chacha/asm/chacha-armv8.pl` | Copyright 2016 The OpenSSL Project Authors; Apache-2.0 |
| | `crypto/chacha/chacha.c` | Copyright (c) 2014, Google Inc.; ISC |
| [BoringSSL](https://github.com/google/boringssl) `956bac6e4db9` | `crypto/chacha/asm/chacha-armv8.pl` | Copyright 2016 The OpenSSL Project Authors; Apache-2.0 |
| | `crypto/chacha/chacha.cc` | Copyright 2014 The BoringSSL Authors; Apache-2.0 |
| [ring](https://github.com/briansmith/ring) `2723abbca9e8` | `crypto/chacha/asm/chacha-armv8.pl` | Copyright 2016 The OpenSSL Project Authors; Apache-2.0 |
| | `src/aead/chacha.rs` | Copyright 2016 Brian Smith, portions Copyright (c) 2016, Google Inc.; ISC |

The four `chacha-armv8.pl` come from [CRYPTOGAMS](https://github.com/dot-asm/cryptogams) by Andy Polyakov and are
dual-licensed there; the copies studied were the ones above, under the Apache License 2.0. The two C files say that
they are adapted from public domain eSTREAM code by D. J. Bernstein.

A mechanical comparison of the AArch64 kernels, with macros expanded, against the assembly generated from the
OpenSSL file finds no common run of more than two identical instructions, and none of more than nine when registers
are ignored. It says that lines were not copied, not that the design is independent.

The Apache License 2.0 is in [LICENSE-APACHE](LICENSE-APACHE). AWS-LC has a `NOTICE` file:

> AWS-LC
> Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

The ISC licence of `src/aead/chacha.rs` (ring) and `crypto/chacha/chacha.c` (AWS-LC):

> Copyright 2016 Brian Smith.
> Portions Copyright (c) 2016, Google Inc.
>
> Copyright (c) 2014, Google Inc.
>
> Permission to use, copy, modify, and/or distribute this software for any
> purpose with or without fee is hereby granted, provided that the above
> copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
> WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
> MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY
> SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
> WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION
> OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN
> CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

### Former Poly1305 (`src/poly1305/portable.rs`, `src/poly1305/wide.rs`)

The five 26-bit limbs, the order of loads and the final reduction follow
[poly1305-donna](https://github.com/floodyberry/poly1305-donna) by Andrew Moon, which its author
placed in the public domain (or MIT, at the user's choice). `audit/poly1305.md` lists what is shared.
The 44/44/42-bit limb split of `wide.rs` is the one of its 64-bit version; the two-block step with
`r^2` is written for rock.

Copies of that code in other libraries were read as well, at the commits named under ChaCha20:
`crypto/poly1305/poly1305.c` of ring and AWS-LC (Copyright (c) 2014, Google Inc.; ISC, text above),
`crypto/poly1305/poly1305.cc` of BoringSSL (Copyright 2014 The BoringSSL Authors; Apache-2.0) and
`crypto/poly1305/poly1305.c` of OpenSSL (Copyright 2015-2025 The OpenSSL Project Authors; Apache-2.0).
