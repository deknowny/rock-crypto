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


def bounds_wide():
    """wide.rs with upper bounds instead of values."""
    word, unit = 2**64 - 1, 2**60
    r0, r1 = CLAMP & word, CLAMP >> 64
    s1 = r1 // 4 * 5
    assert r1 % 4 == 0 and s1 <= word
    top = 4
    h0, h1, h2 = word, word, top + 1 + 1
    first, second = h0 * r0 + h1 * s1, h0 * r1 + h1 * r0
    e1, d2 = (first >> 64) + h2 * s1, (second >> 64) + h2 * r0
    five_q = d2 // 4 * 4 + d2 // 4
    print(f"  products: {first / 2**124:.4f} and {second / 2**124:.4f} * 2^124")
    print(f"  e1, d2, 5 q: {e1 / unit:.4f}, {d2 / unit:.4f}, {five_q / unit:.4f} * 2^60")
    assert max(first, second) < 2**128 and max(e1, d2, five_q) <= word
    # One sum of two numbers below 2^128: whatever they are, d2 leaves two bits and the sum one carry.
    assert 3 + 1 <= top


def bounds_narrow():
    """narrow.rs with upper bounds instead of values."""
    width, words = 32, 4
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
        print(f"  column {k}: {column / 2 ** (2 * width - 4):.4f} * 2^{2 * width - 4}")
        assert column + carry <= double
        carry = (column + carry) >> width
    d = x[words] * r[0] + carry
    print(f"  top column: {d / 2 ** (width - 4):.4f} * 2^{width - 4}")
    assert d <= word and d // 4 * 5 <= word
    # Whatever d is, its lowest two bits and one carry are left.
    assert 3 + 1 <= top


def absorb_wide(h, r, block, bit):
    word = 2**64 - 1
    r0, r1 = r & word, r >> 64
    s1 = r1 + (r1 >> 2)
    low = (h & (2**128 - 1)) + block
    h0, h1, h2 = low & word, low >> 64 & word, (h >> 128) + (low >> 128) + bit
    first, second = h0 * r0 + h1 * s1, h0 * r1 + h1 * r0
    e1, d2 = (first >> 64) + h2 * s1, (second >> 64) + h2 * r0
    five_q = (d2 & ~3) + (d2 >> 2)
    total = ((first & word) | (second & word) << 64) + (five_q | e1 << 64)
    return total + ((d2 & 3) << 128)


def absorb_narrow(h, r, block, bit):
    width, words = 32, 4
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
# The last step subtracts p at most once.
assert 5 * 2**128 <= 2 * P
for name, bounds, absorb in (("wide.rs", bounds_wide, absorb_wide), ("narrow.rs", bounds_narrow, absorb_narrow)):
    print(name)
    bounds()
    for _ in range(50000):
        h, block, bit = edge(128) + (random.randrange(5) << 128), edge(128), random.randrange(2)
        r = edge(128) & CLAMP
        after = absorb(h, r, block, bit)
        assert after < 5 * 2**128 and after % P == (h + block + (bit << 128)) * r % P
for start in (0, P, 2**130, 5 * 2**128 - 40):
    for h in range(max(0, start - 40), start + 40):
        for pad in (0, 1, 2**128 - 1):
            assert tag(h, pad) == (h % P + pad) % 2**128
print("all bounds hold")
