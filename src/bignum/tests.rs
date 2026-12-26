use std::{vec, vec::Vec};

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};

use super::*;

/// RFC 3526 group 14 (2048-bit MODP) prime, generator 2.
pub(crate) const RFC3526_GROUP14_P_HEX: &str = "\
FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DD\
EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED\
EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F\
83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B\
E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF6955817183995497CEA956AE515D2261898FA0510\
15728E5A8AACAA68FFFFFFFFFFFFFFFF";

/// Deterministic SplitMix64 generator so oracle failures are reproducible.
pub(crate) struct TestRng(u64);

impl TestRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn fill(&mut self, out: &mut [u8]) {
        for byte in out {
            *byte = self.next_u64() as u8;
        }
    }

    /// Random value with a random bit length, biased towards edge shapes
    /// (all-ones limbs, zero limbs, single bits) that stress carry chains.
    pub(crate) fn uint<const L: usize>(&mut self) -> Uint<L> {
        let mut limbs = [0u64; L];
        let shape = self.next_u64() % 8;
        for limb in &mut limbs {
            *limb = match shape {
                0 => u64::MAX,
                1 => {
                    if self.next_u64() & 1 == 0 {
                        0
                    } else {
                        u64::MAX
                    }
                }
                2 => 1 << (self.next_u64() % 64),
                _ => self.next_u64(),
            };
        }
        // Truncate to a random bit length.
        let bits = (self.next_u64() as usize) % (L * 64) + 1;
        for (index, limb) in limbs.iter_mut().enumerate() {
            let low = index * 64;
            if low >= bits {
                *limb = 0;
            } else if bits - low < 64 {
                *limb &= (1u64 << (bits - low)) - 1;
            }
        }
        Uint::from_limbs(limbs)
    }

    /// Random odd modulus >= 3.
    pub(crate) fn odd_modulus<const L: usize>(&mut self) -> Uint<L> {
        loop {
            let mut m = self.uint::<L>();
            m.limbs[0] |= 1;
            if m.bit_len_vartime() >= 2 {
                return m;
            }
        }
    }
}

pub(crate) fn big<const L: usize>(x: &Uint<L>) -> BigUint {
    let mut bytes = vec![0u8; Uint::<L>::BYTES];
    x.write_be_bytes(&mut bytes).unwrap();
    BigUint::from_bytes_be(&bytes)
}

pub(crate) fn from_big<const L: usize>(x: &BigUint) -> Uint<L> {
    Uint::from_be_bytes_padded(&x.to_bytes_be()).unwrap()
}

fn hex_uint<const L: usize>(hex: &str) -> Uint<L> {
    from_big(&BigUint::parse_bytes(hex.as_bytes(), 16).unwrap())
}

/// Random residue below `m`.
fn below<const L: usize>(rng: &mut TestRng, m: &Uint<L>) -> Uint<L> {
    let x = rng.uint::<L>();
    from_big(&(big(&x) % big(m)))
}

fn check_ops<const L: usize>(rng: &mut TestRng, m: &Uint<L>) {
    let modulus = Modulus::new(*m).unwrap();
    let a = below(rng, m);
    let b = below(rng, m);
    let (ba, bb, bm) = (big(&a), big(&b), big(m));
    assert_eq!(big(&modulus.mul(&a, &b).unwrap()), (&ba * &bb) % &bm);
    assert_eq!(big(&modulus.add(&a, &b).unwrap()), (&ba + &bb) % &bm);
    assert_eq!(big(&modulus.sub(&a, &b).unwrap()), (&ba + &bm - &bb) % &bm);
    // Montgomery squaring must agree with Montgomery multiplication.
    assert_eq!(modulus.mont_sqr(&a), modulus.mont_mul(&a, &a));
    // Full-width reduction accepts any value, not only residues.
    let wide = rng.uint::<L>();
    assert_eq!(big(&modulus.reduce(&wide)), big(&wide) % &bm);
}

fn check_pow<const L: usize>(rng: &mut TestRng, m: &Uint<L>, exp_len: usize) {
    let modulus = Modulus::new(*m).unwrap();
    let base = below(rng, m);
    let mut exp = vec![0u8; exp_len];
    rng.fill(&mut exp);
    let expected = big(&base).modpow(&BigUint::from_bytes_be(&exp), &big(m));
    assert_eq!(big(&modulus.pow_ct(&base, &exp).unwrap()), expected);
    assert_eq!(
        big(&modulus.pow_public_vartime(&base, &exp).unwrap()),
        expected
    );
}

/// `R^2` and `R` mod m against num-bigint and against plain doubling, the way they were computed
/// before.
fn check_setup<const L: usize>(m: &Uint<L>) {
    let modulus = Modulus::new(*m).unwrap();
    let bm = big(m);
    assert_eq!(big(&modulus.r2), (BigUint::one() << (128 * L)) % &bm);
    assert_eq!(big(&modulus.one), (BigUint::one() << (64 * L)) % &bm);
    let mut doubled = Uint::ONE;
    for _ in 0..2 * Uint::<L>::BITS {
        doubled = modulus.add_reduced(&doubled, &doubled);
    }
    assert_eq!(modulus.r2, doubled);
}

#[test]
fn setup_matches_num_bigint_and_doubling() {
    fn width<const L: usize>(rng: &mut TestRng, rounds: usize) {
        let from = |value: BigUint| from_big::<L>(&value);
        let top = || BigUint::one() << (64 * L - 1);
        // The smallest modulus, the largest one, and both sides of the top bit.
        check_setup(&Uint::<L>::from_u64(3));
        check_setup(&Uint::<L>::from_u64(5));
        check_setup(&Uint::<L>::from_limbs([u64::MAX; L]));
        check_setup(&from(top() + 1u32));
        check_setup(&from(top() - 1u32));
        // Around a limb boundary.
        if L > 1 {
            check_setup(&from((BigUint::one() << 64) + 1u32));
            check_setup(&from((BigUint::one() << 64) - 1u32));
        }
        for _ in 0..rounds {
            // Of any length, then of the full one with the top bit set and clear.
            let mut m = rng.odd_modulus::<L>();
            check_setup(&m);
            m.limbs[L - 1] |= 1 << 63;
            check_setup(&m);
            m.limbs[L - 1] = (m.limbs[L - 1] & !(1 << 63)) | (1 << 62);
            check_setup(&m);
        }
    }
    let mut rng = TestRng::new(0x5e70);
    width::<1>(&mut rng, 200);
    width::<2>(&mut rng, 200);
    width::<3>(&mut rng, 200);
    width::<4>(&mut rng, 200);
    width::<5>(&mut rng, 100);
    width::<6>(&mut rng, 100);
    width::<32>(&mut rng, 20);
    width::<48>(&mut rng, 10);
    width::<64>(&mut rng, 10);
}

#[test]
fn modular_ops_match_num_bigint_small_widths() {
    // Thousands of random cases at small widths keep the debug-mode test fast
    // while still covering random bit lengths, edge-shaped limbs, and moduli
    // that do not fill the width.
    let mut rng = TestRng::new(1);
    for _ in 0..1500 {
        let m = rng.odd_modulus::<1>();
        check_ops(&mut rng, &m);
        let m = rng.odd_modulus::<2>();
        check_ops(&mut rng, &m);
        let m = rng.odd_modulus::<4>();
        check_ops(&mut rng, &m);
    }
}

#[test]
fn modular_ops_match_num_bigint_2048_and_4096() {
    let mut rng = TestRng::new(2);
    for _ in 0..1000 {
        let m = rng.odd_modulus::<32>();
        check_ops(&mut rng, &m);
    }
    for _ in 0..100 {
        let m = rng.odd_modulus::<64>();
        check_ops(&mut rng, &m);
    }
}

/// Montgomery multiplication, squaring and reduction at the values where carries go furthest:
/// against num-bigint, and the kernels against the Rust code, which nothing else runs with them.
#[test]
fn montgomery_operations_at_boundary_values() {
    fn check<const L: usize>(m: &Uint<L>, a: &Uint<L>, b: &Uint<L>, wide: &Uint<L>) {
        let modulus = Modulus::new(*m).unwrap();
        let bm = big(m);
        let times_r = |x: &Uint<L>| (big(x) << (64 * L)) % &bm;
        for (x, y) in [(a, b), (b, a), (a, a), (wide, a), (wide, b)] {
            let product = modulus.mont_mul(x, y);
            assert!(product.ct_lt(m).declassify());
            assert_eq!(times_r(&product), big(x) * big(y) % &bm);
            assert_eq!(product, modulus.mont_mul_portable(x, y));
        }
        for x in [a, b] {
            assert_eq!(modulus.mont_sqr(x), modulus.mont_mul_portable(x, x));
        }
        for x in [a, b, wide] {
            let reduced = modulus.mont_reduce(x);
            assert!(reduced.ct_lt(m).declassify());
            assert_eq!(times_r(&reduced), big(x) % &bm);
        }
    }
    fn width<const L: usize>(rng: &mut TestRng, rounds: usize) {
        let full = Uint::from_limbs([u64::MAX; L]);
        let mut top = Uint::<L>::ZERO;
        top.limbs[L - 1] = 1 << 63;
        let mut zeros_in_the_middle = Uint::<L>::ONE;
        zeros_in_the_middle.limbs[L - 1] = u64::MAX;
        let mut moduli = vec![
            // Just below 2^(64 L), then on both sides of 2^(64 L - 1).
            full,
            full.sub_borrow(&Uint::from_u64(188)).0,
            zeros_in_the_middle,
            top.add_carry(&Uint::ONE).0,
            top.sub_borrow(&Uint::ONE).0,
            Uint::from_u64(3),
        ];
        for _ in 0..rounds {
            let mut m = rng.odd_modulus::<L>();
            moduli.push(m);
            m.limbs[L - 1] |= 1 << 63;
            moduli.push(m);
        }
        for m in &moduli {
            let last = m.sub_borrow(&Uint::ONE).0;
            // All ones in the lower words, as many as fit below m.
            let mut ones = full;
            ones.limbs[L - 1] = m.limbs[L - 1].wrapping_sub(1) & (m.limbs[L - 1] >> 1);
            let ones = from_big(&(big(&ones) % big(m)));
            for a in [Uint::ZERO, Uint::ONE, last, ones, below(rng, m)] {
                for b in [last, below(rng, m)] {
                    check(m, &a, &b, &full);
                    check(m, &a, &b, &rng.uint());
                }
            }
        }
    }
    let mut rng = TestRng::new(0xb10c);
    width::<3>(&mut rng, 20);
    width::<4>(&mut rng, 200);
    width::<8>(&mut rng, 50);
    width::<12>(&mut rng, 50);
    width::<32>(&mut rng, 10);
    width::<48>(&mut rng, 5);
    width::<64>(&mut rng, 5);
}

/// The words of `-1 / m` that the blocks use, and the first one that the Rust code uses.
#[test]
fn negated_inverse_of_the_modulus() {
    fn check<const L: usize>(rng: &mut TestRng) {
        let m = rng.odd_modulus::<L>();
        let inverse = big(&Uint::from_limbs(Modulus::new(m).unwrap().m_inv));
        let words = L.min(4);
        let r = BigUint::one() << (64 * words);
        assert!(inverse < r);
        assert_eq!((inverse * big(&m) + 1u32) % r, BigUint::zero());
    }
    let mut rng = TestRng::new(0x1417);
    for _ in 0..200 {
        check::<1>(&mut rng);
        check::<3>(&mut rng);
        check::<4>(&mut rng);
        check::<32>(&mut rng);
    }
}

#[test]
fn pow_matches_num_bigint_small_widths() {
    let mut rng = TestRng::new(3);
    for case in 0..3000 {
        // Exponent lengths include 0 (empty) and lengths that are not
        // multiples of the 5-bit window.
        let exp_len = case % 41;
        let m = rng.odd_modulus::<1>();
        check_pow(&mut rng, &m, exp_len % 9);
        let m = rng.odd_modulus::<2>();
        check_pow(&mut rng, &m, exp_len % 17);
        let m = rng.odd_modulus::<4>();
        check_pow(&mut rng, &m, exp_len);
    }
}

#[test]
fn pow_matches_num_bigint_2048() {
    let mut rng = TestRng::new(4);
    for case in 0..48 {
        let m = rng.odd_modulus::<32>();
        // Full-width exponents, an oversized SRP-style 264-byte exponent, and
        // short ones.
        let exp_len = [256, 264, 1, 33][case % 4];
        check_pow(&mut rng, &m, exp_len);
    }
}

#[test]
fn pow_matches_num_bigint_3072_and_4096() {
    let mut rng = TestRng::new(5);
    for exp_len in [384, 3, 1] {
        let mut m = rng.odd_modulus::<48>();
        m.limbs[47] |= 1 << 63;
        check_pow(&mut rng, &m, exp_len);
    }
    for _ in 0..4 {
        let mut m = rng.odd_modulus::<64>();
        m.limbs[63] |= 1 << 63;
        check_pow(&mut rng, &m, 512);
    }
}

#[test]
fn pow_edge_values() {
    let mut rng = TestRng::new(6);
    for _ in 0..20 {
        let mut m = rng.odd_modulus::<32>();
        m.limbs[31] |= 1 << 63;
        let modulus = Modulus::new(m).unwrap();
        let m_minus_1 = m.sub_borrow(&Uint::ONE).0;
        let all_ones = [0xffu8; 256];
        let bm = big(&m);
        for base in [Uint::ZERO, Uint::ONE, m_minus_1, below(&mut rng, &m)] {
            for exp in [
                &[][..],
                &[0][..],
                &[1][..],
                &[0, 0, 0, 1][..],
                &all_ones[..],
            ] {
                let expected = big(&base).modpow(&BigUint::from_bytes_be(exp), &bm);
                assert_eq!(big(&modulus.pow_ct(&base, exp).unwrap()), expected);
                assert_eq!(
                    big(&modulus.pow_public_vartime(&base, exp).unwrap()),
                    expected
                );
            }
        }
        // Exponent 0 gives 1 even for base 0 (num-bigint convention).
        assert_eq!(modulus.pow_ct(&Uint::ZERO, &[0; 256]).unwrap(), Uint::ONE);
        // (m-1)^odd = m-1 and (m-1)^even = 1.
        assert_eq!(modulus.pow_ct(&m_minus_1, &[3]).unwrap(), m_minus_1);
        assert_eq!(modulus.pow_ct(&m_minus_1, &[4]).unwrap(), Uint::ONE);
    }
}

/// Every kernel for powers that this processor has, and the code for words of 64 bits, at the moduli and
/// bases where carries go furthest. The public function takes only the best one.
#[test]
fn every_power_kernel_at_boundary_values() {
    fn check<const L: usize>(m: &Uint<L>, base: &Uint<L>, exponent: &[u8]) {
        let modulus = Modulus::new(*m).unwrap();
        let expected = big(base).modpow(&BigUint::from_bytes_be(exponent), &big(m));
        let bit = |i: usize| match exponent.iter().rev().nth(i / 8) {
            Some(byte) => u64::from(byte >> (i % 8)) & 1,
            None => 0,
        };
        let window =
            |i: usize| (0..WINDOW_BITS).fold(0, |sum, j| sum | (bit(WINDOW_BITS * i + j) << j));
        let windows = (8 * exponent.len()).div_ceil(WINDOW_BITS);
        assert_eq!(big(&modulus.pow_ct(base, exponent).unwrap()), expected);
        assert_eq!(big(&modulus.pow_by_words(base, windows, window)), expected);
        #[cfg(all(feature = "asm", not(any(feature = "portable", miri))))]
        {
            let power = ifma::power_emulated(&modulus, base, windows, window).unwrap();
            assert_eq!(big(&power), expected);
            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            for power in [
                ifma::power(&modulus, base, windows, window),
                avx2::power(&modulus, base, windows, window),
            ] {
                assert!(power.is_none_or(|power| big(&power) == expected));
            }
        }
    }
    fn width<const L: usize>(rng: &mut TestRng) {
        let full = Uint::from_limbs([u64::MAX; L]);
        let top = Uint::power_of_two(64 * L - 1).unwrap();
        let mut zeros_in_the_middle = Uint::<L>::ONE;
        zeros_in_the_middle.limbs[L - 1] = u64::MAX;
        let mut short = Uint::<L>::ZERO;
        short.limbs[0] = u64::MAX;
        let mut moduli = vec![
            full,
            full.sub_borrow(&Uint::from_u64(188)).0,
            zeros_in_the_middle,
            top.add_carry(&Uint::ONE).0,
            top.sub_borrow(&Uint::ONE).0,
            short,
            Uint::from_u64(3),
        ];
        for _ in 0..3 {
            let mut m = rng.odd_modulus::<L>();
            moduli.push(m);
            m.limbs[L - 1] |= 1 << 63;
            moduli.push(m);
        }
        for m in &moduli {
            let last = m.sub_borrow(&Uint::ONE).0;
            let mut long = vec![0; 8 * L + 1];
            rng.fill(&mut long);
            for base in [Uint::ZERO, Uint::ONE, last, below(rng, m)] {
                for exponent in [&[0][..], &[1], &[2], &[0xff, 0xff, 0xff], &long[..9]] {
                    check(m, &base, exponent);
                }
            }
            check(m, &below(rng, m), &long);
        }
    }
    let mut rng = TestRng::new(0x90e5);
    width::<32>(&mut rng);
    width::<48>(&mut rng);
    width::<64>(&mut rng);
}

#[test]
fn pow_ct_uint_matches_byte_exponent() {
    let mut rng = TestRng::new(7);
    for _ in 0..8 {
        let m = rng.odd_modulus::<32>();
        let modulus = Modulus::new(m).unwrap();
        let base = below(&mut rng, &m);
        let exp = rng.uint::<32>();
        let exp_bytes: [u8; 256] = exp.to_be_array();
        assert_eq!(
            modulus.pow_ct_uint(&base, &exp).unwrap(),
            modulus.pow_ct(&base, &exp_bytes).unwrap()
        );
    }
}

#[test]
fn rfc3526_group14_known_values() {
    let p: U2048 = hex_uint(RFC3526_GROUP14_P_HEX);
    let modulus = Modulus::new(p).unwrap();
    let g = U2048::from_u64(2);
    let p_minus_1 = p.sub_borrow(&Uint::ONE).0;
    let q = p_minus_1.shr1();

    // Fermat: g^(p-1) = 1 for the prime p.
    assert_eq!(modulus.pow_ct_uint(&g, &p_minus_1).unwrap(), Uint::ONE);
    // p = 7 mod 8, so 2 is a quadratic residue and has order q = (p-1)/2.
    assert_eq!(modulus.pow_ct_uint(&g, &q).unwrap(), Uint::ONE);
    // 2^k for k < 2048 is the exact power of two (no reduction happens).
    for k in [0usize, 1, 63, 64, 1000, 2046, 2047] {
        let mut exp = [0u8; 2];
        exp.copy_from_slice(&(k as u16).to_be_bytes());
        // 2^2047 < p as well, because p > 2^2047 + 2^2046.
        let expected = U2048::power_of_two(k).unwrap();
        assert_eq!(modulus.pow_ct(&g, &exp).unwrap(), expected);
    }
    // 2^2048 mod p = 2^2048 - p, since p < 2^2048 < 2p.
    let r = modulus.pow_ct(&g, &[0x08, 0x00]).unwrap();
    assert_eq!(
        big(&r),
        (BigUint::one() << 2048usize) - big(&p),
        "2^2048 mod p"
    );
}

#[test]
fn modulus_rejects_zero_even_and_one() {
    assert_eq!(Modulus::new(U2048::ZERO).unwrap_err(), Error::ModulusZero);
    assert_eq!(
        Modulus::new(U2048::from_u64(10)).unwrap_err(),
        Error::ModulusEven
    );
    assert_eq!(Modulus::new(U2048::ONE).unwrap_err(), Error::ModulusOne);
    // An even full-width modulus (all ones except the low bit) is rejected too.
    let mut even = U2048::from_limbs([u64::MAX; 32]);
    even.limbs[0] &= !1;
    assert_eq!(Modulus::new(even).unwrap_err(), Error::ModulusEven);
    // The smallest valid modulus works.
    let three = Modulus::new(U2048::from_u64(3)).unwrap();
    assert_eq!(
        three.pow_ct(&U2048::from_u64(2), &[5]).unwrap(),
        U2048::from_u64(2)
    );
}

#[test]
fn operations_reject_unreduced_inputs() {
    let m = U2048::from_u64(1_000_003);
    let modulus = Modulus::new(m).unwrap();
    let ok = U2048::from_u64(5);
    for bad in [
        m,
        m.add_carry(&Uint::ONE).0,
        U2048::from_limbs([u64::MAX; 32]),
    ] {
        assert_eq!(modulus.check_reduced(&bad), Err(Error::InputNotReduced));
        assert_eq!(modulus.pow_ct(&bad, &[1]), Err(Error::InputNotReduced));
        assert_eq!(modulus.pow_ct_uint(&bad, &ok), Err(Error::InputNotReduced));
        assert_eq!(
            modulus.pow_public_vartime(&bad, &[1]),
            Err(Error::InputNotReduced)
        );
        assert_eq!(modulus.mul(&bad, &ok), Err(Error::InputNotReduced));
        assert_eq!(modulus.mul(&ok, &bad), Err(Error::InputNotReduced));
        assert_eq!(modulus.add(&bad, &ok), Err(Error::InputNotReduced));
        assert_eq!(modulus.sub(&ok, &bad), Err(Error::InputNotReduced));
    }
    // m - 1 is the largest accepted operand.
    let m_minus_1 = m.sub_borrow(&Uint::ONE).0;
    assert!(modulus.check_reduced(&m_minus_1).is_ok());
}

#[test]
fn byte_conversions_and_length_errors() {
    let mut rng = TestRng::new(8);
    let mut bytes = [0u8; 256];
    rng.fill(&mut bytes);
    let x = U2048::from_be_bytes(&bytes).unwrap();
    assert_eq!(x.to_be_array::<256>(), bytes);
    assert_eq!(big(&x), BigUint::from_bytes_be(&bytes));

    assert_eq!(
        U2048::from_be_bytes(&bytes[1..]),
        Err(Error::InvalidLength {
            expected: 256,
            got: 255
        })
    );
    // Oversized padded input is rejected even when the extra byte is zero.
    let mut long = vec![0u8];
    long.extend_from_slice(&bytes);
    assert_eq!(
        U2048::from_be_bytes_padded(&long),
        Err(Error::InvalidLength {
            expected: 256,
            got: 257
        })
    );
    // Short inputs are left-padded.
    assert_eq!(
        U2048::from_be_bytes_padded(&[1, 2]).unwrap(),
        U2048::from_u64(0x0102)
    );
    assert_eq!(U2048::from_be_bytes_padded(&[]).unwrap(), U2048::ZERO);

    let mut out = [0u8; 255];
    assert_eq!(
        x.write_be_bytes(&mut out),
        Err(Error::InvalidLength {
            expected: 256,
            got: 255
        })
    );
    assert_eq!(out, [0u8; 255], "failed write must not touch the buffer");
    assert!(U2048::power_of_two(2048).is_err());
}

#[test]
fn constant_time_helpers() {
    let mut rng = TestRng::new(9);
    for _ in 0..2000 {
        let a = rng.uint::<4>();
        let b = if rng.next_u64() & 1 == 0 {
            a
        } else {
            rng.uint::<4>()
        };
        assert_eq!(a.ct_eq(&b).declassify(), a == b);
        assert_eq!(a.ct_lt(&b).declassify(), big(&a) < big(&b));
        assert_eq!(a.ct_is_zero().declassify(), big(&a).is_zero());
        assert_eq!(Uint::ct_select(&a, &b, Choice::TRUE), a);
        assert_eq!(Uint::ct_select(&a, &b, Choice::FALSE), b);
        let (sum, carry) = a.add_carry(&b);
        assert_eq!(
            big(&sum) + (BigUint::from(carry) << 256usize),
            big(&a) + big(&b)
        );
        assert_eq!(big(&a.shr1()), big(&a) >> 1usize);
        assert_eq!(a.rem_u64(24), (big(&a) % 24u32).to_u64().unwrap());
    }
    assert!(Choice::TRUE.and(Choice::FALSE.not()).declassify());
    assert!(!Choice::FALSE.or(Choice::FALSE).declassify());
}

#[test]
fn add_product_matches_num_bigint() {
    let mut rng = TestRng::new(10);
    for _ in 0..500 {
        let a = rng.uint::<8>();
        let x = rng.uint::<2>();
        let y = rng.uint::<3>();
        let mut acc = [0u64; 9];
        acc[..8].copy_from_slice(a.limbs());
        let carry = add_product(&mut acc, x.limbs(), y.limbs());
        assert_eq!(carry, 0);
        let mut acc_bytes = Vec::new();
        for limb in acc.iter().rev() {
            acc_bytes.extend_from_slice(&limb.to_be_bytes());
        }
        assert_eq!(
            BigUint::from_bytes_be(&acc_bytes),
            big(&a) + big(&x) * big(&y)
        );
    }
}
