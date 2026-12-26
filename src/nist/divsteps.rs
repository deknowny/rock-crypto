//! Inversion modulo a prime of 256 or 384 bits by division steps (Bernstein and Yang, "Fast
//! constant-time gcd computation and modular inversion", 2019, Theorem 11.2 and section 12).
//!
//! A division step maps `(delta, f, g)`, `f` odd, to `(1 - delta, g, (g - f) / 2)` if `delta > 0`
//! and `g` is odd, and to `(1 + delta, f, (g + (g mod 2) f) / 2)` otherwise. From `(1, m, x)` with
//! `|m|, |x| < 2^b`, Theorem 11.2 gives `g = 0` and `f = +-gcd(m, x)` after
//! `floor((49 b + 57) / 17)` steps, 741 for `b = 256` and 1110 for `b = 384`, and further steps
//! change neither. Here there are 12 batches of 62 = 744, or 18 = 1116. The decisions of 62 steps depend only on the lowest 62 bits of `f` and
//! `g`, so each batch runs on single words and gives a matrix with
//! `2^62 (f', g') = (u f + v g, q f + r g)`, which is then applied to the whole numbers.
//!
//! Alongside, `d` and `e` keep `f = d x / c` and `g = e x / c (mod m)`, starting from `d = 0` and
//! `e = c`: the same matrix applies to them, divided by `2^62` modulo `m`. At the end
//! `+-1 = d x / c`, so the inverse of `x` times `c` is `+-d`. With `c = R^2 mod m` and the
//! Montgomery form `x = a R` this is the Montgomery form of `1 / a`, without a multiplication.
//! The inverse of 0 is 0, as with Fermat's method: `f` stays `m` and `d` stays 0.
//!
//! Numbers of `N` words are `L = N + 1` signed limbs of 62 bits, `sum of l[i] 2^(62 i)`, with all but
//! the top one in `[0, 2^62)`; products go through `i128`. All batches always run, and
//! selections use masks made by arithmetic.

use super::field::{Elem, FieldParams};
use crate::zeroize;

const BITS: u32 = 62;
const LOW: i64 = (1 << BITS) - 1;

/// Batches for numbers of `n` words: enough for the bound of the theorem.
const fn batches(n: usize) -> usize {
    ((49 * 64 * n + 57) / 17).div_ceil(BITS as usize)
}
const _: () = assert!(batches(4) == 12 && batches(6) == 18);

/// Words below `2^(64 N)` as `L = N + 1` limbs.
#[inline(always)]
const fn from_words<const N: usize, const L: usize>(w: &[u64; N]) -> [i64; L] {
    const { assert!(L == N + 1 && 2 * N < BITS as usize) };
    let mut out = [0; L];
    out[0] = (w[0] & LOW as u64) as i64;
    let mut i = 1;
    while i < N {
        out[i] = (((w[i - 1] >> (64 - 2 * i)) | (w[i] << (2 * i))) & LOW as u64) as i64;
        i += 1;
    }
    out[N] = (w[N - 1] >> (64 - 2 * N)) as i64;
    out
}

/// Limbs of a value in `[0, 2^(64 N))` as words.
#[inline(always)]
fn to_words<const N: usize, const L: usize>(l: &[i64; L]) -> [u64; N] {
    core::array::from_fn(|i| (l[i] as u64 >> (2 * i)) | ((l[i + 1] as u64) << (62 - 2 * i)))
}

/// The modulus as limbs, `-1 / m mod 2^62` and `R^2 mod m` as limbs.
struct Constants<const L: usize> {
    m: [i64; L],
    minv: u64,
    r2: [i64; L],
}

impl<const L: usize> Constants<L> {
    const fn of<F: FieldParams<N>, const N: usize>() -> Self {
        Self {
            m: from_words(&F::MODULUS.m),
            minv: F::MODULUS.n0 & LOW as u64,
            r2: from_words(&F::MODULUS.r2),
        }
    }
}

/// 62 division steps on the lowest words of `f` and `g`, which are correct for as many steps as
/// they have bits. Takes and returns `zeta = -delta`, and returns `[u, v, q, r]`.
///
/// After `i` steps `2^i (f_i, g_i) = (u f + v g, q f + r g)`: a step doubles one row and adds or
/// subtracts the two rows for the other, so `|u| + |v|` and `|q| + |r|` stay at most `2^i`.
/// Constant time.
#[inline(always)]
fn steps(mut zeta: i64, mut f: u64, mut g: u64) -> (i64, [i64; 4]) {
    let (mut u, mut v, mut q, mut r) = (1i64, 0i64, 0i64, 1i64);
    for _ in 0..BITS {
        // All ones if g is odd, and if also delta > 0. In the second case f becomes g and g
        // becomes (g - f) / 2, else g becomes (g + f) / 2 or g / 2. The rows follow.
        let odd = ((g & 1) as i64).wrapping_neg();
        let swap = odd & (zeta >> 63);
        let addend = (f ^ swap as u64).wrapping_sub(swap as u64) & odd as u64;
        f ^= (f ^ g) & swap as u64;
        g = g.wrapping_add(addend) >> 1;
        let (minus_u, minus_v) = ((u ^ swap) - swap, (v ^ swap) - swap);
        let (new_u, new_v) = (u ^ ((u ^ q) & swap), v ^ ((v ^ r) & swap));
        q += minus_u & odd;
        r += minus_v & odd;
        u = new_u << 1;
        v = new_v << 1;
        // delta becomes 1 - delta or 1 + delta.
        zeta = ((zeta ^ swap) - swap) - 1;
    }
    (zeta, [u, v, q, r])
}

/// `(a x + b y) / 2^62`, which the caller knows to be an integer.
#[inline(always)]
fn combine<const L: usize>(a: i64, x: &[i64; L], b: i64, y: &[i64; L]) -> [i64; L] {
    let (a, b) = (i128::from(a), i128::from(b));
    let mut sum = a * i128::from(x[0]) + b * i128::from(y[0]);
    debug_assert_eq!(sum as i64 & LOW, 0);
    sum >>= BITS;
    let mut out = [0; L];
    for i in 1..L {
        sum += a * i128::from(x[i]) + b * i128::from(y[i]);
        out[i - 1] = sum as i64 & LOW;
        sum >>= BITS;
    }
    out[L - 1] = sum as i64;
    out
}

/// `(a x + b y) / 2^62 mod m` in `(-2m, m)`, for `|x|, |y| < m` and `|a| + |b| <= 2^62`.
///
/// `k` in `[-2^62, 0)` makes `a x + b y + k m` a multiple of `2^62`. That sum lies in
/// `(-2^62 m - 2^62 m, 2^62 m)`. The products stay below `2^124` and the sums below `2^126`.
#[inline(always)]
fn combine_mod<const L: usize>(
    a: i64,
    x: &[i64; L],
    b: i64,
    y: &[i64; L],
    c: &Constants<L>,
) -> [i64; L] {
    let (a, b) = (i128::from(a), i128::from(b));
    let mut sum = a * i128::from(x[0]) + b * i128::from(y[0]);
    let k = i128::from(((sum as u64).wrapping_mul(c.minv) & LOW as u64) as i64 - (1 << BITS));
    sum += k * i128::from(c.m[0]);
    debug_assert_eq!(sum as i64 & LOW, 0);
    sum >>= BITS;
    let mut out = [0; L];
    for i in 1..L {
        sum += a * i128::from(x[i]) + b * i128::from(y[i]) + k * i128::from(c.m[i]);
        out[i - 1] = sum as i64 & LOW;
        sum >>= BITS;
    }
    out[L - 1] = sum as i64;
    out
}

/// `x + m` if `x < 0`: from `(-2m, m)` into `(-m, m)`. Each sum of limbs stays below `2^63`.
#[inline(always)]
fn add_m_if_negative<const L: usize>(x: &mut [i64; L], m: &[i64; L]) {
    let negative = x[L - 1] >> 63;
    let mut carry = 0;
    for i in 0..L - 1 {
        let sum = x[i] + (m[i] & negative) + carry;
        x[i] = sum & LOW;
        carry = sum >> BITS;
    }
    x[L - 1] += (m[L - 1] & negative) + carry;
}

/// `-x` if `mask` is all ones, `x` if it is 0.
#[inline(always)]
fn negate_if<const L: usize>(x: &mut [i64; L], mask: i64) {
    let mut carry = 0;
    for limb in x.iter_mut().take(L - 1) {
        let value = ((*limb ^ mask) - mask) + carry;
        *limb = value & LOW;
        carry = value >> BITS;
    }
    x[L - 1] = ((x[L - 1] ^ mask) - mask) + carry;
}

/// `1 / x` in Montgomery form, or 0 for 0. Constant time.
pub(super) fn invert<F: FieldParams<N>, const N: usize, const L: usize>(
    x: &Elem<F, N>,
) -> Elem<F, N> {
    let c = const { Constants::<L>::of::<F, N>() };
    let (mut f, mut g) = (c.m, from_words(&x.mont_limbs()));
    let (mut d, mut e) = ([0; L], c.r2);
    let mut zeta = -1;
    let mut matrix = [0; 4];
    for _ in 0..batches(N) {
        let low = |l: &[i64; L]| l[0] as u64 | ((l[1] as u64) << BITS);
        (zeta, matrix) = steps(zeta, low(&f), low(&g));
        let [u, v, q, r] = matrix;
        (f, g) = (combine(u, &f, v, &g), combine(q, &f, r, &g));
        add_m_if_negative(&mut d, &c.m);
        add_m_if_negative(&mut e, &c.m);
        (d, e) = (combine_mod(u, &d, v, &e, &c), combine_mod(q, &d, r, &e, &c));
    }
    debug_assert_eq!(g, [0; L]);
    // f is m for x = 0, else 1 or -1.
    add_m_if_negative(&mut d, &c.m);
    negate_if(&mut d, f[L - 1] >> 63);
    add_m_if_negative(&mut d, &c.m);
    let out = Elem::from_mont_limbs(to_words(&d));
    for limbs in [&mut f, &mut g, &mut d, &mut e] {
        zeroize::i64s(limbs);
    }
    zeroize::i64s(&mut matrix);
    out
}

#[cfg(test)]
mod tests;
