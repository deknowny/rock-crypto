use num_bigint::BigUint;
use std::vec::Vec;

use super::*;
use crate::test_util::TestRng;

fn p() -> BigUint {
    (BigUint::from(1u8) << 255) - 19u8
}

fn value(x: &Fe) -> BigUint {
    x.0.iter()
        .rev()
        .fold(BigUint::ZERO, |sum, &word| (sum << 64) + word)
}

fn element(value: &BigUint) -> Fe {
    let mut words = value.to_u64_digits();
    words.resize(4, 0);
    Fe(words.try_into().expect("four words"))
}

/// The first value that is not tight.
fn tight_end() -> BigUint {
    (BigUint::from(1u8) << 255) + (1u32 << 26)
}

/// Compares every kernel with `num-bigint` and checks that tight results are tight.
fn check(a: &Fe, b: &Fe) {
    let p = &p();
    let (x, y) = (&value(a), &value(b));
    let tight = |result: Fe, expected: BigUint, name: &str| {
        assert_eq!(value(&result) % p, expected % p, "{name} {a:x?} {b:x?}");
        assert!(value(&result) < tight_end(), "{name} {a:x?} {b:x?}");
        assert_eq!(
            BigUint::from_bytes_le(&result.to_bytes()),
            value(&result) % p
        );
    };
    tight(a.mul(b), x * y, "mul");
    tight(a.square(), x * x, "square");
    for c in [0, 1, 121_665, (1 << 20) - 1] {
        tight(a.mul_small(c), x * c, "mul_small");
    }
    tight(a.reduce(), x.clone(), "reduce");
    tight(a.neg(), p * 3u8 - x, "neg");
    assert_eq!(BigUint::from_bytes_le(&a.to_bytes()), x % p);
    if *y < tight_end() {
        assert_eq!(value(&a.add(b)) % p, (x + y) % p, "add {a:x?} {b:x?}");
        assert_eq!(
            value(&a.sub(b)) % p,
            (x + p * 3u8 - y) % p,
            "sub {a:x?} {b:x?}"
        );
    }
}

/// Values at every bound: around 0, `p`, `2^255`, the end of the tight ones, `2 p` and `2^256`,
/// and words of zeros and ones, for long carries.
#[test]
fn boundary_values_match_bigint() {
    let one = || BigUint::from(1u8);
    let mut values = Vec::new();
    for center in [
        BigUint::from(40u8),
        p(),
        one() << 255,
        tight_end(),
        p() << 1,
        (one() << 256) - 41u8,
    ] {
        for offset in [0u8, 1, 2, 18, 19, 20, 37, 38, 39, 40] {
            let above = &center + offset;
            if above.bits() <= 256 {
                values.push(element(&above));
            }
            values.push(element(&(&center - offset)));
        }
    }
    let patterns = [0, 1, u64::MAX - 1, u64::MAX, 1 << 63];
    for index in 0..patterns.len().pow(4) {
        values.push(Fe(core::array::from_fn(|i| {
            patterns[index / patterns.len().pow(i as u32) % patterns.len()]
        })));
    }
    for (i, a) in values.iter().enumerate() {
        for b in values.iter().skip(i % 7).step_by(7) {
            check(a, b);
        }
    }
}

#[test]
fn random_values_match_bigint() {
    let mut rng = TestRng::new(0x64);
    let mut random = || {
        Fe(core::array::from_fn(|_| match rng.below(4) {
            0 => 0,
            1 => u64::MAX,
            _ => rng.next_u64(),
        }))
    };
    for _ in 0..20_000 {
        let (a, b) = (random(), random());
        check(&a, &b);
        check(&a, &b.reduce());
    }
}

/// Two loose operands can carry twice, which the kernel does not do. The callers must not get there.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the second operand is not tight")]
fn loose_second_summand() {
    let _ = Fe([u64::MAX; 4]).add(&Fe([u64::MAX; 4]));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the second operand is not tight")]
fn loose_subtrahend() {
    let _ = Fe::ZERO.sub(&element(&tight_end()));
}

/// The constants are written as limbs of 51 bits.
#[test]
fn limbs_of_51_bits() {
    let mut rng = TestRng::new(0x51);
    for _ in 0..1000 {
        let limbs = [(); 5].map(|()| rng.next_u64() >> 13);
        let expected = limbs
            .iter()
            .rev()
            .fold(BigUint::ZERO, |sum, &limb| (sum << 51) + limb);
        assert_eq!(value(&Fe::from_limbs51(limbs)), expected);
    }
}
