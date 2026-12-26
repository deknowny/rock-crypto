//! Lab only: the time of the parts of P-256, in ns.

use std::hint::black_box;
use std::println;
use std::time::Instant;

use super::*;
use crate::nist::p256::arith;

fn time(name: &str, count: u32, mut f: impl FnMut()) {
    for _ in 0..count {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..15 {
        let start = Instant::now();
        for _ in 0..count {
            f();
        }
        best = best.min(start.elapsed().as_nanos() as f64 / f64::from(count));
    }
    println!("PROFILE {name:32} {best:10.1}");
}

#[test]
#[ignore]
fn profile() {
    let x = [0x1234_5678_9abc_def1, 2, 3, 4];
    let y = [5, 6, 0xfedc_ba98_7654_3210, 8];
    time("mul_base x100 chain", 2000, || {
        let mut v = black_box(x);
        for _ in 0..100 {
            v = arith::mul_base(&v, &y);
        }
        black_box(v);
    });
    time("square_base x100 chain", 2000, || {
        let mut v = black_box(x);
        for _ in 0..100 {
            v = arith::square_base(&v);
        }
        black_box(v);
    });
    time("mul_base x100 four chains", 1000, || {
        let mut v = black_box([x, y, x, y]);
        for _ in 0..100 {
            for w in &mut v {
                *w = arith::mul_base(w, &y);
            }
        }
        black_box(v);
    });
    time("add_base x100 chain", 2000, || {
        let mut v = black_box(x);
        for _ in 0..100 {
            v = arith::add_base(&v, &y);
        }
        black_box(v);
    });
    time("sub_base x100 chain", 2000, || {
        let mut v = black_box(x);
        for _ in 0..100 {
            v = arith::sub_base(&v, &y);
        }
        black_box(v);
    });
    time("mul_scalar x100 chain", 2000, || {
        let mut v = black_box(x);
        for _ in 0..100 {
            v = arith::mul_scalar(&v, &y);
        }
        black_box(v);
    });
    time("square_scalar x100 chain", 2000, || {
        let mut v = black_box(x);
        for _ in 0..100 {
            v = arith::square_scalar(&v);
        }
        black_box(v);
    });
    let fe = Fe::from_canonical_limbs(x);
    time("invert_base (field)", 300, || {
        black_box(black_box(&fe).invert());
    });
    time("invert_base windows", 300, || {
        black_box(black_box(&fe).invert_by_windows());
    });
    let scalar = Elem::<Scalar, 4>::from_canonical_limbs(y);
    time("invert_scalar (field)", 300, || {
        black_box(black_box(&scalar).invert());
    });
    time("invert_scalar windows", 300, || {
        black_box(black_box(&scalar).invert_by_windows());
    });
    time("divsteps scalar vartime", 300, || {
        black_box(black_box(&scalar).invert_vartime());
    });
    time("divsteps base", 300, || {
        black_box(crate::nist::divsteps::invert::<Base, false>(black_box(&fe)));
    });
    time("divsteps base vartime", 300, || {
        black_box(crate::nist::divsteps::invert::<Base, true>(black_box(&fe)));
    });
    time("to_canonical_limbs (generic)", 3000, || {
        black_box(black_box(fe).to_canonical_limbs());
    });
    time("half", 3000, || {
        black_box(black_box(fe).half());
    });

    let g = Point::<P256, 4>::generator();
    let k = [
        0x0123_4567_89ab_cdef,
        0x1122_3344_5566_7788,
        0x99aa_bbcc_ddee_ff00,
        0x7654_3210_0123_4567,
    ];
    let j = Jacobian::from_point(&g.double().add(&g));
    let affine = Affine::from_table(&BASE_TABLE[3][5]);
    time("jacobian double x100", 300, || {
        let mut v = black_box(j);
        for _ in 0..100 {
            v = v.double();
        }
        black_box(v.x);
    });
    time("jacobian add_affine x100", 300, || {
        let mut v = black_box(j);
        for _ in 0..100 {
            v = v.add_affine(&affine);
        }
        black_box(v.x);
    });
    time("jacobian add x100", 300, || {
        let mut v = black_box(j);
        for _ in 0..100 {
            v = v.add(&j);
        }
        black_box(v.x);
    });
    time("add_from_row x100", 300, || {
        let mut v = black_box(j);
        for i in 0..100 {
            v = add_from_row(&v, &BASE_TABLE[i % BASE_TABLE.len()], (i % 17) as i8 - 8);
        }
        black_box(v.x);
    });
    time("signed_digits", 3000, || {
        let mut digits = [0i8; 64];
        black_box(signed_digits::<4, 64>(black_box(&k), &mut digits));
        black_box(digits);
    });
    time("base_core", 300, || {
        black_box(base_core(black_box(&k)));
    });
    time("base (with ClearStack 4096)", 300, || {
        black_box(base(black_box(&k)));
    });
    let q = base_core(&k);
    time("point", 100, || {
        black_box(point(black_box(&q), black_box(&k)));
    });
    time("double_vartime", 100, || {
        black_box(double_vartime(black_box(&k), black_box(&y), black_box(&q)));
    });
    time("to_point + to_affine", 300, || {
        black_box(black_box(j).to_point().to_affine());
    });
    time("write_uncompressed", 300, || {
        let mut out = [0u8; 65];
        black_box(q).write_uncompressed(&mut out);
        black_box(out);
    });
    time("ClearStack 4096", 3000, || {
        let _clear = black_box(crate::zeroize::ClearStack::<4096>);
    });
    time("ClearStack 8192", 3000, || {
        let _clear = black_box(crate::zeroize::ClearStack::<8192>);
    });

    let private = crate::ecdh::p256::PrivateKey::from_bytes(&[0x33; 32]).expect("key");
    let peer = crate::ecdh::p256::PrivateKey::from_bytes(&[0x44; 32])
        .expect("key")
        .public_key();
    time("api ecdh public key", 300, || {
        black_box(black_box(&private).public_key());
    });
    time("api ecdh agree", 100, || {
        black_box(black_box(&private).agree(&peer));
    });
    time("api ecdh private key", 3000, || {
        black_box(crate::ecdh::p256::PrivateKey::from_bytes(black_box(&[0x33; 32])).expect("key"));
    });
    let signer = crate::ecdsa::SigningKey::from_private_key(
        &crate::ecdsa::ECDSA_P256_SHA256_ASN1_SIGNING,
        &[0x11; 32],
    )
    .expect("key");
    let message = [0x20u8; 130];
    let signature = signer.sign(&message);
    let public = signer.public_key().to_vec();
    time("api ecdsa sign", 300, || {
        black_box(signer.sign(black_box(&message)));
    });
    time("api ecdsa verify", 100, || {
        crate::ecdsa::ECDSA_P256_SHA256_ASN1
            .verify(&public, black_box(&message), signature.as_bytes())
            .expect("verify");
    });
    time("sha256 of 130 bytes", 3000, || {
        black_box(crate::sha2::sha256(black_box(&message)));
    });
}
