//! Kernels for AArch64 by blocks of eight words, with three products of four by four words for one of eight by
//! eight: the subtractive form of the method of Karatsuba and Ofman (1962). With `B = 2^256`,
//!
//! `(x0 + x1 B) (b0 + b1 B) = x0 b0 + (x0 b0 + x1 b1 + (x0 - x1) (b1 - b0)) B + x1 b1 B^2`.
//!
//! That is 48 multiplications of words and not 64, for more additions: many processors have more units for
//! these. Base instructions on general registers only. The signs of the differences are masks:
//! there are no jumps, and all addresses depend on the public length alone.

use super::super::mac;

/// One more row of [`product`]: `r <- r + x $b 2^(64 j)`, for the words `j` to `j + 4` of `r`, of which the last one
/// is new.
macro_rules! add_row {
    ($b:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal, $r4:literal) => {
        concat!(
            "mul {l0}, {x0}, {", $b, "}\n",
            "umulh {h0}, {x0}, {", $b, "}\n",
            "mul {l1}, {x1}, {", $b, "}\n",
            "umulh {h1}, {x1}, {", $b, "}\n",
            "mul {l2}, {x2}, {", $b, "}\n",
            "umulh {h2}, {x2}, {", $b, "}\n",
            "mul {l3}, {x3}, {", $b, "}\n",
            "umulh {", $r4, "}, {x3}, {", $b, "}\n",
            "adds {", $r0, "}, {", $r0, "}, {l0}\n",
            "adcs {", $r1, "}, {", $r1, "}, {l1}\n",
            "adcs {", $r2, "}, {", $r2, "}, {l2}\n",
            "adcs {", $r3, "}, {", $r3, "}, {l3}\n",
            "adc {", $r4, "}, {", $r4, "}, xzr\n",
            "adds {", $r1, "}, {", $r1, "}, {h0}\n",
            "adcs {", $r2, "}, {", $r2, "}, {h1}\n",
            "adcs {", $r3, "}, {", $r3, "}, {h2}\n",
            "adc {", $r4, "}, {", $r4, "}, xzr",
        )
    };
}

/// `x b`.
#[inline(always)]
fn product(x: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let (r0, r1, r2, r3): (u64, u64, u64, u64);
    let (r4, r5, r6, r7): (u64, u64, u64, u64);
    // SAFETY: no access to memory; the registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            "mul {r0}, {x0}, {b0}",
            "umulh {h0}, {x0}, {b0}",
            "mul {l1}, {x1}, {b0}",
            "umulh {h1}, {x1}, {b0}",
            "mul {l2}, {x2}, {b0}",
            "umulh {h2}, {x2}, {b0}",
            "mul {l3}, {x3}, {b0}",
            "umulh {r4}, {x3}, {b0}",
            "adds {r1}, {h0}, {l1}",
            "adcs {r2}, {h1}, {l2}",
            "adcs {r3}, {h2}, {l3}",
            "adc {r4}, {r4}, xzr",
            add_row!("b1", "r1", "r2", "r3", "r4", "r5"),
            add_row!("b2", "r2", "r3", "r4", "r5", "r6"),
            add_row!("b3", "r3", "r4", "r5", "r6", "r7"),
            x0 = in(reg) x[0], x1 = in(reg) x[1], x2 = in(reg) x[2], x3 = in(reg) x[3],
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            r0 = out(reg) r0, r1 = out(reg) r1, r2 = out(reg) r2, r3 = out(reg) r3,
            r4 = out(reg) r4, r5 = out(reg) r5, r6 = out(reg) r6, r7 = out(reg) r7,
            l0 = out(reg) _, l1 = out(reg) _, l2 = out(reg) _, l3 = out(reg) _,
            h0 = out(reg) _, h1 = out(reg) _, h2 = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [r0, r1, r2, r3, r4, r5, r6, r7]
}

/// `|a - b|`, and all ones if `a < b`, else 0.
#[inline(always)]
fn difference(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], u64) {
    let [mut d0, mut d1, mut d2, mut d3] = *a;
    let negative;
    // SAFETY: no access to memory; the registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            "subs {d0}, {d0}, {b0}",
            "sbcs {d1}, {d1}, {b1}",
            "sbcs {d2}, {d2}, {b2}",
            "sbcs {d3}, {d3}, {b3}",
            "csetm {negative}, cc",
            "eor {d0}, {d0}, {negative}",
            "eor {d1}, {d1}, {negative}",
            "eor {d2}, {d2}, {negative}",
            "eor {d3}, {d3}, {negative}",
            "subs {d0}, {d0}, {negative}",
            "sbcs {d1}, {d1}, {negative}",
            "sbcs {d2}, {d2}, {negative}",
            "sbc {d3}, {d3}, {negative}",
            d0 = inout(reg) d0, d1 = inout(reg) d1, d2 = inout(reg) d2, d3 = inout(reg) d3,
            b0 = in(reg) b[0], b1 = in(reg) b[1], b2 = in(reg) b[2], b3 = in(reg) b[3],
            negative = out(reg) negative,
            options(pure, nomem, nostack),
        );
    }
    ([d0, d1, d2, d3], negative)
}

/// `(r, t) <- t + r + p0 + (p0 + p1 + s p2) B + p1 B^2` for the three products, where `s` is -1 if `negative` is all
/// ones and 1 if it is 0. The caller knows that the result fits, so sums modulo `2^1024` are enough.
#[inline(always)]
fn combine(t: &mut [u64; 8], r: &mut [u64; 8], products: &[[u64; 8]; 3], negative: u64) {
    // SAFETY: reads the 24 words of `products` and changes the eight of `t` and of `r`. The registers and
    // flags that change are declared.
    unsafe {
        core::arch::asm!(
            // t + r, with the carry in `k`.
            "ldp {s0}, {s1}, [{t}]",
            "ldp {s2}, {s3}, [{r}]",
            "ldp {s4}, {s5}, [{t}, #16]",
            "ldp {s6}, {s7}, [{r}, #16]",
            "adds {s0}, {s0}, {s2}",
            "adcs {s1}, {s1}, {s3}",
            "adcs {s4}, {s4}, {s6}",
            "adcs {s5}, {s5}, {s7}",
            "stp {s0}, {s1}, [{t}]",
            "stp {s4}, {s5}, [{t}, #16]",
            "ldp {s0}, {s1}, [{t}, #32]",
            "ldp {s2}, {s3}, [{r}, #32]",
            "ldp {s4}, {s5}, [{t}, #48]",
            "ldp {s6}, {s7}, [{r}, #48]",
            "adcs {s0}, {s0}, {s2}",
            "adcs {s1}, {s1}, {s3}",
            "adcs {s4}, {s4}, {s6}",
            "adcs {s5}, {s5}, {s7}",
            "adc {k}, xzr, xzr",
            "stp {s0}, {s1}, [{t}, #32]",
            "stp {s4}, {s5}, [{t}, #48]",
            // p0 in s0..s3 and w0..w3, and p1 in s4..s7 and s12..s15.
            "ldp {s0}, {s1}, [{p}]",
            "ldp {s2}, {s3}, [{p}, #16]",
            "ldp {w0}, {w1}, [{p}, #32]",
            "ldp {w2}, {w3}, [{p}, #48]",
            "ldp {s4}, {s5}, [{p}, #64]",
            "ldp {s6}, {s7}, [{p}, #80]",
            "ldp {s12}, {s13}, [{p}, #96]",
            "ldp {s14}, {s15}, [{p}, #112]",
            // The upper half of p0 and the lower one of p1, which are needed twice.
            "adds {w0}, {w0}, {s4}",
            "adcs {w1}, {w1}, {s5}",
            "adcs {w2}, {w2}, {s6}",
            "adcs {w3}, {w3}, {s7}",
            "adc {c}, xzr, xzr",
            "adds {s4}, {w0}, {s0}",
            "adcs {s5}, {w1}, {s1}",
            "adcs {s6}, {w2}, {s2}",
            "adcs {s7}, {w3}, {s3}",
            // For the word 8.
            "adc {k}, {k}, {c}",
            "adds {w0}, {w0}, {s12}",
            "adcs {w1}, {w1}, {s13}",
            "adcs {w2}, {w2}, {s14}",
            "adcs {w3}, {w3}, {s15}",
            "adcs {s12}, {s12}, {c}",
            "adcs {s13}, {s13}, xzr",
            "adcs {s14}, {s14}, xzr",
            "adc {s15}, {s15}, xzr",
            // Plus p2, or plus its complement and one.
            "ldp {c}, {d}, [{p}, #128]",
            "eor {c}, {c}, {negative}",
            "eor {d}, {d}, {negative}",
            "cmn {negative}, {negative}",
            "adcs {s4}, {s4}, {c}",
            "adcs {s5}, {s5}, {d}",
            "ldp {c}, {d}, [{p}, #144]",
            "eor {c}, {c}, {negative}",
            "eor {d}, {d}, {negative}",
            "adcs {s6}, {s6}, {c}",
            "adcs {s7}, {s7}, {d}",
            "ldp {c}, {d}, [{p}, #160]",
            "eor {c}, {c}, {negative}",
            "eor {d}, {d}, {negative}",
            "adcs {w0}, {w0}, {c}",
            "adcs {w1}, {w1}, {d}",
            "ldp {c}, {d}, [{p}, #176]",
            "eor {c}, {c}, {negative}",
            "eor {d}, {d}, {negative}",
            "adcs {w2}, {w2}, {c}",
            "adcs {w3}, {w3}, {d}",
            "adcs {s12}, {s12}, {negative}",
            "adcs {s13}, {s13}, {negative}",
            "adcs {s14}, {s14}, {negative}",
            "adc {s15}, {s15}, {negative}",
            // Plus t + r.
            "ldp {c}, {d}, [{t}]",
            "adds {s0}, {s0}, {c}",
            "adcs {s1}, {s1}, {d}",
            "ldp {c}, {d}, [{t}, #16]",
            "adcs {s2}, {s2}, {c}",
            "adcs {s3}, {s3}, {d}",
            "ldp {c}, {d}, [{t}, #32]",
            "adcs {s4}, {s4}, {c}",
            "adcs {s5}, {s5}, {d}",
            "ldp {c}, {d}, [{t}, #48]",
            "adcs {s6}, {s6}, {c}",
            "adcs {s7}, {s7}, {d}",
            "adcs {w0}, {w0}, {k}",
            "adcs {w1}, {w1}, xzr",
            "adcs {w2}, {w2}, xzr",
            "adcs {w3}, {w3}, xzr",
            "adcs {s12}, {s12}, xzr",
            "adcs {s13}, {s13}, xzr",
            "adcs {s14}, {s14}, xzr",
            "adc {s15}, {s15}, xzr",
            "stp {s0}, {s1}, [{t}]",
            "stp {s2}, {s3}, [{t}, #16]",
            "stp {s4}, {s5}, [{t}, #32]",
            "stp {s6}, {s7}, [{t}, #48]",
            "stp {w0}, {w1}, [{r}]",
            "stp {w2}, {w3}, [{r}, #16]",
            "stp {s12}, {s13}, [{r}, #32]",
            "stp {s14}, {s15}, [{r}, #48]",
            t = in(reg) t.as_mut_ptr(),
            r = in(reg) r.as_mut_ptr(),
            p = in(reg) products.as_ptr(),
            negative = in(reg) negative,
            s0 = out(reg) _, s1 = out(reg) _, s2 = out(reg) _, s3 = out(reg) _,
            s4 = out(reg) _, s5 = out(reg) _, s6 = out(reg) _, s7 = out(reg) _,
            w0 = out(reg) _, w1 = out(reg) _, w2 = out(reg) _, w3 = out(reg) _,
            s12 = out(reg) _, s13 = out(reg) _, s14 = out(reg) _, s15 = out(reg) _,
            k = out(reg) _, c = out(reg) _, d = out(reg) _,
            options(nostack),
        );
    }
}

/// The lower and the upper four words.
#[inline(always)]
fn halves(x: &[u64; 8]) -> [&[u64; 4]; 2] {
    let (low, high) = x.split_at(4);
    [low, high].map(|half| half.first_chunk().expect("four words"))
}

/// `t <- t + r + x b`. The eight words above `t` go to `r`.
#[inline(always)]
pub(super) fn row(t: &mut [u64], x: &[u64; 8], b: &[u64], r: &mut [u64; 8]) {
    assert!(t.len() == b.len() && !b.is_empty() && b.len().is_multiple_of(8));
    let [x0, x1] = halves(x);
    let (x_difference, x_negative) = difference(x0, x1);
    for (t, b) in t.as_chunks_mut::<8>().0.iter_mut().zip(b.as_chunks::<8>().0) {
        let [b0, b1] = halves(b);
        let (b_difference, b_negative) = difference(b1, b0);
        let products = [product(x0, b0), product(x1, b1), product(&x_difference, &b_difference)];
        combine(t, r, &products, x_negative ^ b_negative);
    }
}

/// `r <- (r + u m) / 2^64` for the lowest eight words of `m`, with the `u` that makes the lowest word of the sum
/// zero. The names rotate: the new words are `$r1..$r7, $r0`.
///
/// `u m[0]` has the low half `-$r0`, so there is a carry unless that is 0: no multiplication for it.
macro_rules! reduction {
    ($at:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal, $r4:literal, $r5:literal, $r6:literal, $r7:literal) => {
        concat!(
            "mul {u}, {", $r0, "}, {inverse}\n",
            "str {u}, [{t}, #", $at, "]\n",
            "cmp {", $r0, "}, #1\n",
            "mul {p}, {m1}, {u}\n",
            "mul {q}, {m2}, {u}\n",
            "adcs {", $r1, "}, {", $r1, "}, {p}\n",
            "mul {p}, {m3}, {u}\n",
            "adcs {", $r2, "}, {", $r2, "}, {q}\n",
            "mul {q}, {m4}, {u}\n",
            "adcs {", $r3, "}, {", $r3, "}, {p}\n",
            "mul {p}, {m5}, {u}\n",
            "adcs {", $r4, "}, {", $r4, "}, {q}\n",
            "mul {q}, {m6}, {u}\n",
            "adcs {", $r5, "}, {", $r5, "}, {p}\n",
            "mul {p}, {m7}, {u}\n",
            "adcs {", $r6, "}, {", $r6, "}, {q}\n",
            "umulh {q}, {m0}, {u}\n",
            "adcs {", $r7, "}, {", $r7, "}, {p}\n",
            "umulh {p}, {m1}, {u}\n",
            "adc {", $r0, "}, xzr, xzr\n",
            "adds {", $r1, "}, {", $r1, "}, {q}\n",
            "umulh {q}, {m2}, {u}\n",
            "adcs {", $r2, "}, {", $r2, "}, {p}\n",
            "umulh {p}, {m3}, {u}\n",
            "adcs {", $r3, "}, {", $r3, "}, {q}\n",
            "umulh {q}, {m4}, {u}\n",
            "adcs {", $r4, "}, {", $r4, "}, {p}\n",
            "umulh {p}, {m5}, {u}\n",
            "adcs {", $r5, "}, {", $r5, "}, {q}\n",
            "umulh {q}, {m6}, {u}\n",
            "adcs {", $r6, "}, {", $r6, "}, {p}\n",
            "umulh {p}, {m7}, {u}\n",
            "adcs {", $r7, "}, {", $r7, "}, {q}\n",
            "adc {", $r0, "}, {", $r0, "}, {p}",
        )
    };
}

/// The first round of a reduction: `(t + u m) / 2^512` for the lowest eight words `m` of the modulus, with the
/// `u < 2^512` that makes the division exact. `u` replaces `t`. `inverse` is `-1 / m mod 2^64`.
#[inline(always)]
pub(super) fn reduce_block(t: &mut [u64; 8], m: &[u64; 8], inverse: u64) -> [u64; 8] {
    let [mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7] = *t;
    // SAFETY: writes the words of `t`. The registers and flags that change are declared.
    unsafe {
        core::arch::asm!(
            reduction!("0", "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"),
            reduction!("8", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r0"),
            reduction!("16", "r2", "r3", "r4", "r5", "r6", "r7", "r0", "r1"),
            reduction!("24", "r3", "r4", "r5", "r6", "r7", "r0", "r1", "r2"),
            reduction!("32", "r4", "r5", "r6", "r7", "r0", "r1", "r2", "r3"),
            reduction!("40", "r5", "r6", "r7", "r0", "r1", "r2", "r3", "r4"),
            reduction!("48", "r6", "r7", "r0", "r1", "r2", "r3", "r4", "r5"),
            reduction!("56", "r7", "r0", "r1", "r2", "r3", "r4", "r5", "r6"),
            t = in(reg) t.as_mut_ptr(),
            inverse = in(reg) inverse,
            m0 = in(reg) m[0], m1 = in(reg) m[1], m2 = in(reg) m[2], m3 = in(reg) m[3],
            m4 = in(reg) m[4], m5 = in(reg) m[5], m6 = in(reg) m[6], m7 = in(reg) m[7],
            r0 = inout(reg) r0, r1 = inout(reg) r1, r2 = inout(reg) r2, r3 = inout(reg) r3,
            r4 = inout(reg) r4, r5 = inout(reg) r5, r6 = inout(reg) r6, r7 = inout(reg) r7,
            u = out(reg) _, p = out(reg) _, q = out(reg) _,
            options(nostack),
        );
    }
    [r0, r1, r2, r3, r4, r5, r6, r7]
}

/// `t <- t + (the sum of x[j] x[k] 2^(64 (j + k)) for j < k)` for four words `x`, for the words 1 to 3 of `t`; the
/// words 4 to 6 were 0. No `mac` overflows.
#[inline(always)]
fn inner_products(t: &mut [u64; 4], x: &[u64; 4]) -> [u64; 4] {
    let (t1, c) = mac(t[1], x[0], x[1], 0);
    let (t2, c) = mac(t[2], x[0], x[2], c);
    let (t3, r0) = mac(t[3], x[0], x[3], c);
    let (t3, c) = mac(t3, x[1], x[2], 0);
    let (r0, r1) = mac(r0, x[1], x[3], c);
    let (r1, r2) = mac(r1, x[2], x[3], 0);
    t[1..].copy_from_slice(&[t1, t2, t3]);
    [r0, r1, r2, 0]
}

/// Adds the products `x[j] x[k] 2^(64 (j + k))` with `j < k` to `t`, whose first word it leaves alone. Returns the
/// eight words above `t`.
#[inline(always)]
pub(super) fn square_block(t: &mut [u64; 8], x: &[u64; 8]) -> [u64; 8] {
    let [x0, x1] = halves(x);
    let (low, high) = t.split_at_mut(4);
    let above = inner_products(low.first_chunk_mut().expect("four words"), x0);
    let mut low = super::aarch64::row(high, x0, x1, above);
    let high = inner_products(&mut low, x1);
    let mut out = [0; 8];
    out[..4].copy_from_slice(&low);
    out[4..].copy_from_slice(&high);
    out
}

pub(super) use super::aarch64::double_and_add_squares;
