//! 2048-bit modular exponentiation benchmark: rock vs num-bigint vs OpenSSL BN.
//!
//! Measures a full 2048-bit secret exponent (rock `pow_ct`, OpenSSL
//! `mod_exp` which uses its constant-time path for odd moduli, num-bigint
//! `modpow` which is variable time) and the RSA public exponent 65537
//! (rock `pow_public_vartime`). `ring` has no public modexp API, so it is not
//! compared. Set `ROCK_BENCH_ITERS` to change the iteration count.

use std::hint::black_box;
use std::time::Instant;

use num_bigint::BigUint;
use openssl::bn::{BigNum, BigNumContext};
use rock::bignum::{Modulus, U2048};
use rock::dh::TELEGRAM_PRIME;

fn main() {
    let iters: u32 = std::env::var("ROCK_BENCH_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(200);

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut base_bytes = [0u8; 256];
    let mut exp_bytes = [0u8; 256];
    fill(&mut seed, &mut base_bytes);
    fill(&mut seed, &mut exp_bytes);
    base_bytes[0] &= 0x7f;
    let public_exp = 65537u64.to_be_bytes();

    let modulus = Modulus::new(U2048::from_be_bytes(&TELEGRAM_PRIME).unwrap()).unwrap();
    let base = U2048::from_be_bytes(&base_bytes).unwrap();

    let p_big = BigUint::from_bytes_be(&TELEGRAM_PRIME);
    let base_big = BigUint::from_bytes_be(&base_bytes);
    let exp_big = BigUint::from_bytes_be(&exp_bytes);
    let pub_big = BigUint::from(65537u32);

    let p_bn = BigNum::from_slice(&TELEGRAM_PRIME).unwrap();
    let base_bn = BigNum::from_slice(&base_bytes).unwrap();
    let exp_bn = BigNum::from_slice(&exp_bytes).unwrap();
    let pub_bn = BigNum::from_u32(65537).unwrap();
    let mut ctx = BigNumContext::new().unwrap();
    let mut out_bn = BigNum::new().unwrap();

    // Cross-check once so the benchmark compares equal computations.
    let rock_result = modulus.pow_ct(&base, &exp_bytes).unwrap();
    let rock_bytes: [u8; 256] = rock_result.to_be_array();
    assert_eq!(
        BigUint::from_bytes_be(&rock_bytes),
        base_big.modpow(&exp_big, &p_big)
    );
    out_bn.mod_exp(&base_bn, &exp_bn, &p_bn, &mut ctx).unwrap();
    assert_eq!(out_bn.to_vec_padded(256).unwrap(), rock_bytes.to_vec());

    println!("op,impl,iters,us_per_op");
    report("modexp2048_secret", "rock_pow_ct", iters, || {
        black_box(
            modulus
                .pow_ct(black_box(&base), black_box(&exp_bytes))
                .unwrap(),
        );
    });
    report("modexp2048_secret", "num_bigint_modpow", iters, || {
        black_box(black_box(&base_big).modpow(black_box(&exp_big), &p_big));
    });
    report("modexp2048_secret", "openssl_bn_mod_exp", iters, || {
        out_bn
            .mod_exp(black_box(&base_bn), black_box(&exp_bn), &p_bn, &mut ctx)
            .unwrap();
        black_box(&out_bn);
    });
    // Single Montgomery multiplication, the kernel that dominates modexp.
    report("montgomery2048", "rock_mont_mul", iters * 2000, || {
        black_box(modulus.mont_mul(black_box(&base), black_box(&base)));
    });
    let pub_iters = iters * 20;
    report(
        "modexp2048_e65537",
        "rock_pow_public_vartime",
        pub_iters,
        || {
            black_box(
                modulus
                    .pow_public_vartime(black_box(&base), &public_exp)
                    .unwrap(),
            );
        },
    );
    report("modexp2048_e65537", "num_bigint_modpow", pub_iters, || {
        black_box(black_box(&base_big).modpow(&pub_big, &p_big));
    });
    report("modexp2048_e65537", "openssl_bn_mod_exp", pub_iters, || {
        out_bn
            .mod_exp(black_box(&base_bn), &pub_bn, &p_bn, &mut ctx)
            .unwrap();
        black_box(&out_bn);
    });
}

fn report(op: &str, name: &str, iters: u32, mut f: impl FnMut()) {
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
    println!("{op},{name},{iters},{us:.1}");
}

fn fill(seed: &mut u64, out: &mut [u8]) {
    for byte in out {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *byte = *seed as u8;
    }
}
