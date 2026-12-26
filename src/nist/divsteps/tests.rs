//! Division steps against their definition on big integers, and the inverses against Fermat's
//! method.

use num_bigint::BigInt;

use super::*;
use crate::nist::field::reduce_once;
use crate::nist::{p256, p384};
use crate::test_util::TestRng;

fn big(l: &[i64]) -> BigInt {
    l.iter()
        .rev()
        .fold(BigInt::ZERO, |sum, limb| (sum << 62usize) + *limb)
}

/// One division step as the paper defines it.
fn divstep(delta: &mut i64, f: &mut BigInt, g: &mut BigInt) {
    let odd = g.bit(0);
    if *delta > 0 && odd {
        (*delta, *f, *g) = (1 - *delta, g.clone(), (&*g - &*f) >> 1usize);
    } else {
        *delta += 1;
        if odd {
            *g += &*f;
        }
        *g >>= 1usize;
    }
}

fn values<F: FieldParams<N>, const N: usize>(rng: &mut TestRng) -> std::vec::Vec<[u64; N]> {
    let m = F::MODULUS.m;
    let mut out = std::vec![[0; N], [0; N], [0; N], m, [u64::MAX; N]];
    out[1][0] = 1;
    out[2][0] = 2;
    out[3][0] -= 1;
    let mut minus_two = m;
    minus_two[0] -= 2;
    out.push(minus_two);
    for bit in 0..64 * N {
        let mut power = [0; N];
        power[bit / 64] = 1 << (bit % 64);
        out.push(power);
    }
    for _ in 0..2000 {
        out.push(core::array::from_fn(|_| match rng.below(4) {
            0 => 0,
            1 => u64::MAX,
            _ => rng.next_u64(),
        }));
    }
    out.iter().map(|value| reduce_once(value, 0, &m)).collect()
}

/// Each batch gives what 62 single steps give, and all together end with g = 0 and f = +-1.
fn check_batches<F: FieldParams<N>, const N: usize, const L: usize>(seed: u64) {
    let c = Constants::<L>::of::<F, N>();
    let mut rng = TestRng::new(seed);
    for x in values::<F, N>(&mut rng).iter().take(400) {
        let (mut f, mut g) = (c.m, from_words(x));
        let (mut big_f, mut big_g) = (big(&f), big(&g));
        let (mut zeta, mut big_delta) = (-1, 1);
        for _ in 0..batches(N) {
            let low = |l: &[i64; L]| l[0] as u64 | ((l[1] as u64) << BITS);
            let matrix;
            (zeta, matrix) = steps(zeta, low(&f), low(&g));
            let [u, v, q, r] = matrix;
            assert!(u.unsigned_abs() + v.unsigned_abs() <= 1 << 62);
            assert!(q.unsigned_abs() + r.unsigned_abs() <= 1 << 62);
            (f, g) = (combine(u, &f, v, &g), combine(q, &f, r, &g));
            for _ in 0..BITS {
                divstep(&mut big_delta, &mut big_f, &mut big_g);
            }
            assert_eq!(
                (-zeta, big(&f), big(&g)),
                (big_delta, big_f.clone(), big_g.clone())
            );
            assert!(
                f[..N]
                    .iter()
                    .chain(&g[..N])
                    .all(|limb| (0..=LOW).contains(limb))
            );
        }
        assert_eq!(g, [0; L]);
        let expected = if *x == [0; N] {
            big(&c.m)
        } else {
            BigInt::from(1)
        };
        assert_eq!(big(&f).magnitude(), expected.magnitude());
    }
}

#[test]
fn batches_match_single_steps() {
    check_batches::<p256::Base, 4, 5>(0xd1);
    check_batches::<p256::Scalar, 4, 5>(0xd2);
    check_batches::<p384::Base, 6, 7>(0xd3);
    check_batches::<p384::Scalar, 6, 7>(0xd4);
}

fn check_inverses<F: FieldParams<N>, const N: usize, const L: usize>(seed: u64) {
    let mut rng = TestRng::new(seed);
    for x in values::<F, N>(&mut rng) {
        let x = Elem::<F, N>::from_mont_limbs(x);
        assert_eq!(
            invert::<F, N, L>(&x).mont_limbs(),
            x.invert_by_windows().mont_limbs(),
            "{:x?}",
            x.mont_limbs()
        );
    }
}

#[test]
fn inverses_match_fermat() {
    check_inverses::<p256::Base, 4, 5>(0x1b);
    check_inverses::<p256::Scalar, 4, 5>(0x1c);
    check_inverses::<p384::Base, 6, 7>(0x1d);
    check_inverses::<p384::Scalar, 6, 7>(0x1e);
}

#[test]
fn limbs_and_words() {
    let mut rng = TestRng::new(0x11);
    for _ in 0..1000 {
        let words = core::array::from_fn(|_| rng.next_u64());
        assert_eq!(to_words(&from_words::<4, 5>(&words)), words);
        let words = core::array::from_fn(|_| rng.next_u64());
        assert_eq!(to_words(&from_words::<6, 7>(&words)), words);
    }
}
