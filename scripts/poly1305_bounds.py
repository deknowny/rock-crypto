#!/usr/bin/env python3
"""Bounds of every variable in src/poly1305/wide.rs and narrow.rs, with exact integers.

    python3 -I scripts/poly1305_bounds.py

All terms are sums of products of non-negative numbers, so each variable is largest when all inputs
are. The script follows the code with the largest inputs, checks that nothing exceeds its type and that
the accumulator comes back to the range it started from. Then it runs the code on random and extreme
values and compares with the definition.
"""
import random

P = 2**130 - 5
CLAMP = 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF


def bounds(width, words):
    """The code with upper bounds instead of values; `words` is the number of words below 2^128."""
    word, double = 2**width - 1, 2 ** (2 * width) - 1
    r = [CLAMP >> width * i & word for i in range(words)]
    s = [0] + [x // 4 * 5 for x in r[1:]]
    assert all(x % 4 == 0 for x in r[1:]) and max(s) <= word
    top = 4
    x = [word] * words + [top + 1 + 1]
    carry = 0
    for k in range(words):
        column = sum(x[i] * r[k - i] for i in range(k + 1))
        column += sum(x[i] * s[k + words - i] for i in range(k + 1, words + 1))
        if words == 2:
            # wide.rs adds these two in one word.
            assert x[words] * s[k] + carry <= word
        print(f"  column {k}: {column / 2 ** (2 * width - 4):.4f} * 2^{2 * width - 4}")
        assert column + carry <= double
        carry = (column + carry) >> width
    d = x[words] * r[0] + carry
    print(f"  top column: {d / 2 ** (width - 4):.4f} * 2^{width - 4}")
    assert d <= word and d // 4 * 5 <= word
    # Whatever d is, its lowest two bits and one carry are left.
    assert 3 + 1 <= top
    # The last step subtracts p at most once.
    assert (top + 1) * 2**128 <= 2 * P


def absorb(width, words, h, r, block, bit):
    mask = 2**width - 1
    r = [r >> width * i & mask for i in range(words)]
    s = [0] + [x // 4 * 5 for x in r[1:]]
    low = (h & (2**128 - 1)) + block
    x = [low >> width * i & mask for i in range(words)] + [(h >> 128) + (low >> 128) + bit]
    total = 0
    for k in range(words):
        total += sum(x[i] * r[k - i] for i in range(k + 1)) << width * k
        total += sum(x[i] * s[k + words - i] for i in range(k + 1, words + 1)) << width * k
    top = (total >> 128) + x[words] * r[0]
    return (total & (2**128 - 1)) + (top // 4) * 5 + ((top % 4) << 128)


def tag(h, pad):
    q = (h + 5) >> 130
    return (h + 5 * q + pad) % 2**128


def edge(bits):
    kind = random.randrange(4)
    if kind == 0:
        return 2**bits - 1 - random.randrange(8)
    if kind == 1:
        return random.randrange(8)
    return random.getrandbits(bits)


random.seed(1)
for width, words in ((64, 2), (32, 4)):
    print(f"{width}-bit words")
    bounds(width, words)
    for _ in range(50000):
        h, block, bit = edge(128) + (random.randrange(5) << 128), edge(128), random.randrange(2)
        r = edge(128) & CLAMP
        after = absorb(width, words, h, r, block, bit)
        assert after < 5 * 2**128 and after % P == (h + block + (bit << 128)) * r % P
for start in (0, P, 2**130, 5 * 2**128 - 40):
    for h in range(max(0, start - 40), start + 40):
        for pad in (0, 1, 2**128 - 1):
            assert tag(h, pad) == (h % P + pad) % 2**128
print("all bounds hold")
