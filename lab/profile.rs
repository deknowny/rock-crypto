//! Lab only: the time of the parts of P-384, in ns.

use std::hint::black_box;
use std::println;
use std::time::Instant;

use super::*;
use crate::nist::point::Point;

fn time(name: &str, count: u32, each: f64, mut f: impl FnMut()) {
    let mut best = f64::MAX;
    for _ in 0..25 {
        let start = Instant::now();
        for _ in 0..count {
            f();
        }
        best = best.min(start.elapsed().as_nanos() as f64 / f64::from(count));
    }
    println!("PART {name:32} {:10.1}", best / each);
}

#[test]
#[ignore]
fn profile() {
    let x = [0x1234_5678_9abc_def1, 2, 3, 4, 5, 6];
    let y = [5, 6, 0xfedc_ba98_7654_3210, 8, 9, 10];
    let (a, b) = (Elem::<Base, 6>::from_canonical_limbs(x), Elem::<Base, 6>::from_canonical_limbs(y));
    let s = Elem::<Scalar, 6>::from_canonical_limbs(y);
    macro_rules! chain {
        ($name:literal, $v:ident, $start:expr, $op:expr) => {
            time($name, 1000, 100.0, || {
                let mut $v = black_box($start);
                for _ in 0..100 { $v = $op; }
                black_box($v);
            });
        };
    }
    chain!("mul mod p", v, a, v.mul(&b));
    chain!("square mod p", v, a, v.square());
    chain!("mul mod n", v, s, v.mul(&s));
    chain!("add mod p", v, a, v.add(&b));
    chain!("sub mod p", v, a, v.sub(&b));
    chain!("half mod p", v, a, v.half());
    time("inversion mod p", 100, 1.0, || { black_box(black_box(&a).invert()); });
    time("inversion mod n", 100, 1.0, || { black_box(black_box(&s).invert()); });
    let g = Point::<P384, 6>::generator();
    let q = g.double().add(&g);
    chain!("complete doubling", v, q, v.double());
    chain!("complete addition", v, q, v.add(&g));
    let (k, l) = (black_box([x[0], y[2], x[0], y[2], x[0], 0x7654_3210_0123_4567]), [y[2], x[0], y[2], x[0], y[2], 77]);
    time("secret point", 10, 1.0, || { black_box(black_box(&q).mul_ct(&k)); });
    time("secret generator", 10, 1.0, || { black_box(Point::<P384, 6>::mul_base_ct(black_box(&k))); });
    time("public double", 10, 1.0, || { black_box(Point::<P384, 6>::double_mul_vartime(black_box(&k), &l, &q)); });
}
