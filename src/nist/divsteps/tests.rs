//! Division steps against their definition on big integers, and the inverses against Fermat's
//! method.

use num_bigint::BigInt;

use super::*;
use crate::nist::field::reduce_once;
use crate::nist::p256::{Base, Scalar};
use crate::test_util::TestRng;

fn big(l: &Limbs) -> BigInt {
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

fn values<F: FieldParams<4>>(rng: &mut TestRng) -> std::vec::Vec<[u64; 4]> {
    let m = F::MODULUS.m;
    let mut out = std::vec![[0; 4], [1, 0, 0, 0], [2, 0, 0, 0], m, [u64::MAX; 4]];
    out[3][0] -= 1;
    let mut minus_two = m;
    minus_two[0] -= 2;
    out.push(minus_two);
    for bit in 0..256 {
        let mut power = [0; 4];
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

/// Each batch gives what 62 single steps give, and 744 steps end with g = 0 and f = +-1.
fn check_batches<F: FieldParams<4>>(seed: u64) {
    let c = Constants::of::<F>();
    let mut rng = TestRng::new(seed);
    for x in values::<F>(&mut rng).iter().take(400) {
        let (mut f, mut g) = (c.m, from_words(x));
        let (mut big_f, mut big_g) = (big(&f), big(&g));
        let (mut delta, mut big_delta) = (1, 1);
        for _ in 0..BATCHES {
            let low = |l: &Limbs| l[0] as u64 | ((l[1] as u64) << BITS);
            let matrix;
            (delta, matrix) = steps(delta, low(&f), low(&g));
            let [u, v, q, r] = matrix;
            assert!(u.unsigned_abs() + v.unsigned_abs() <= 1 << 62);
            assert!(q.unsigned_abs() + r.unsigned_abs() <= 1 << 62);
            (f, g) = (combine(u, &f, v, &g), combine(q, &f, r, &g));
            for _ in 0..BITS {
                divstep(&mut big_delta, &mut big_f, &mut big_g);
            }
            assert_eq!(
                (delta, big(&f), big(&g)),
                (big_delta, big_f.clone(), big_g.clone())
            );
            assert!(
                f[..4]
                    .iter()
                    .chain(&g[..4])
                    .all(|limb| (0..=LOW).contains(limb))
            );
        }
        assert_eq!(g, [0; 5]);
        let expected = if *x == [0; 4] {
            big(&c.m)
        } else {
            BigInt::from(1)
        };
        assert_eq!(big(&f).magnitude(), expected.magnitude());
    }
}

#[test]
fn batches_match_single_steps() {
    check_batches::<Base>(0xd1);
    check_batches::<Scalar>(0xd2);
}

fn check_inverses<F: FieldParams<4>>(seed: u64) {
    let mut rng = TestRng::new(seed);
    for x in values::<F>(&mut rng) {
        let x = Elem::<F, 4>::from_mont_limbs(x);
        let expected = x.invert_by_windows().mont_limbs();
        assert_eq!(
            invert::<F, false>(&x).mont_limbs(),
            expected,
            "{:x?}",
            x.mont_limbs()
        );
        assert_eq!(
            invert::<F, true>(&x).mont_limbs(),
            expected,
            "{:x?}",
            x.mont_limbs()
        );
    }
}

#[test]
fn inverses_match_fermat() {
    check_inverses::<Base>(0x1b);
    check_inverses::<Scalar>(0x1c);
}

#[test]
fn limbs_and_words() {
    let mut rng = TestRng::new(0x11);
    for _ in 0..1000 {
        let words = core::array::from_fn(|_| rng.next_u64());
        assert_eq!(to_words(&from_words(&words)), words);
    }
}
