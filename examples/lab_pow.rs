use rock::bignum::{Modulus, Uint};
use std::hint::black_box;
use std::time::Instant;

fn bench(case: &str, size: usize, mut op: impl FnMut()) {
    let start = Instant::now();
    let mut n = 0u32;
    while start.elapsed().as_micros() < 2000 {
        op();
        n += 1;
    }
    let n = (n / 8).max(1);
    let mut best = f64::MAX;
    let start = Instant::now();
    while start.elapsed().as_millis() < 60 {
        let start = Instant::now();
        for _ in 0..n {
            op();
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / f64::from(n));
    }
    println!("{case},{size},{best:.2}");
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uint<const L: usize>(&mut self) -> Uint<L> {
        Uint::from_limbs(std::array::from_fn(|_| self.next()))
    }
}

fn bytes<const L: usize>(x: &Uint<L>) -> Vec<u8> {
    let mut out = vec![0u8; 8 * L];
    x.write_be_bytes(&mut out).unwrap();
    out
}

fn width<const L: usize>(openssl: bool) {
    let mut rng = Rng(0x5eed);
    let mut limbs = *rng.uint::<L>().limbs();
    limbs[0] |= 1;
    limbs[L - 1] |= 1 << 63;
    let n = Uint::from_limbs(limbs);
    let (base, exponent) = (rng.uint::<L>().shr1(), bytes(&rng.uint::<L>()));
    let bits = 64 * L;
    if openssl {
        use openssl::bn::{BigNum, BigNumContext};
        use openssl::rsa::{Padding, Rsa};
        let n = BigNum::from_slice(&bytes(&n)).unwrap();
        let key = Rsa::from_public_components(n.to_owned().unwrap(), BigNum::from_u32(65537).unwrap()).unwrap();
        let base_bytes = bytes(&base);
        let mut out = vec![0u8; 8 * L];
        bench("e65537", bits, || {
            key.public_encrypt(black_box(&base_bytes), &mut out, Padding::NONE).unwrap();
        });
        let mut context = BigNumContext::new().unwrap();
        let base = BigNum::from_slice(&base_bytes).unwrap();
        let mut secret = BigNum::from_slice(&exponent).unwrap();
        secret.set_const_time();
        let mut power = BigNum::new().unwrap();
        bench("secret", bits, || {
            power.mod_exp(black_box(&base), &secret, &n, &mut context).unwrap();
        });
        return;
    }
    let modulus = Modulus::new(n).unwrap();
    let mut x = base;
    bench("mul", bits, || x = modulus.mont_mul(black_box(&x), black_box(&base)));
    bench("sqr", bits, || x = modulus.mont_sqr(black_box(&x)));
    bench("mul+out", bits, || {
        black_box(modulus.pow_public_vartime(black_box(&base), &[1]).unwrap());
    });
    bench("new", bits, || {
        black_box(Modulus::new(black_box(n)).unwrap());
    });
    bench("e65537", bits, || {
        black_box(modulus.pow_public_vartime(black_box(&base), &[1, 0, 1]).unwrap());
    });
    for len in [1usize, 32] {
        bench("secret short", bits + len, || {
            black_box(modulus.pow_ct(black_box(&base), black_box(&exponent[..len])).unwrap());
        });
    }
    bench("secret", bits, || {
        black_box(modulus.pow_ct(black_box(&base), black_box(&exponent)).unwrap());
    });
}

fn main() {
    let openssl = std::env::args().nth(1).as_deref() == Some("openssl");
    if openssl {
        println!("# {}", openssl::version::version());
    } else {
        // 1000 dependent steps of one cycle each.
        bench("1000 cycles", 0, || {
            let mut x = black_box(1u64);
            for _ in 0..125 {
                x = black_box_free(x);
            }
            black_box(x);
        });
    }
    width::<32>(openssl);
    if std::env::args().nth(1).as_deref() != Some("short") {
        width::<48>(openssl);
        width::<64>(openssl);
    }
}

#[inline(always)]
fn black_box_free(mut x: u64) -> u64 {
    // SAFETY: only changes the register.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!("rol {x}, 1", "rol {x}, 1", "rol {x}, 1", "rol {x}, 1", "rol {x}, 1", "rol {x}, 1", "rol {x}, 1", "rol {x}, 1", x = inout(reg) x);
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("eor {x}, {x}, #1", "eor {x}, {x}, #1", "eor {x}, {x}, #1", "eor {x}, {x}, #1", "eor {x}, {x}, #1", "eor {x}, {x}, #1", "eor {x}, {x}, #1", "eor {x}, {x}, #1", x = inout(reg) x);
    }
    x
}
