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

## Poly1305 (`src/poly1305/portable.rs`, `src/poly1305/wide.rs`)

The five 26-bit limbs, the order of loads and the final reduction follow
[poly1305-donna](https://github.com/floodyberry/poly1305-donna) by Andrew Moon, which its author
placed in the public domain (or MIT, at the user's choice). `audit/poly1305.md` lists what is shared.
The 44/44/42-bit limb split of `wide.rs` is the one of its 64-bit version; the two-block step with
`r^2` is written for rock.

## ML-KEM number-theoretic transform (`src/mlkem/mod.rs`)

`montgomery_reduce`, `fqmul`, `barrett_reduce` and the lazy reduction plan of the two transforms
follow the Kyber reference implementation, [pq-crystals/kyber](https://github.com/pq-crystals/kyber),
which its authors offer under CC0 1.0 or Apache-2.0, at the user's choice. rock uses it under CC0.

## ChaCha20 on AArch64 (`src/chacha20/asm/aarch64/*.s`)

The code is written for rock. The plan of its 512-byte loop (`xor8.s`, with `macros.s`), six NEON blocks
interleaved with two scalar blocks, is known from the CRYPTOGAMS implementation used by OpenSSL, AWS-LC, BoringSSL and
ring, which was studied while writing it. `audit/chacha20.md` describes the comparison.

## Test vectors

Files in `tests/data/` keep their own licences, listed in `tests/data/README.md`.
