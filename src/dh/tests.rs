use std::vec;

use num_bigint::BigUint;
use num_traits::One;

use super::*;
use crate::bignum::tests::{RFC3526_GROUP14_P_HEX, TestRng};

/// A random 2048-bit prime with `p = 2 (mod 3)` whose `(p-1)/2` is composite,
/// generated offline with Python (random.seed(12345), 30-round Miller–Rabin).
/// It passes the range and g = 3 checks but must fail the safe-prime check.
const NON_SAFE_PRIME_HEX: &str = "\
b65170379a11472942fff8587b7c519e9da0396aacb5499715038caed130e40ea366589d81f9154f077d44d12bfc1126\
75a1ff4f6bfc64cbe17d248f22d377bd7e2e7534f16439a6fdf2b5c8dbac9168aac33d52cba426ded2c5cc2c151d24b2\
4777f74e57d24d7af847b62ceca6dbf33537ac566f8f5eddd90a6ce666a71931a937cef9fb064a80c6d158ecd6ef443b\
58cf7f70dfb30cc5c4fd18bf9812435ebebbfe7a0eacc1845f6794d43443cd3b48bff0330527282ca75acb7cec7d2ec0\
15df7d8d279d4489a526d63d01e42dec9bc2177cdcb51a48d3b00e955090df5ee750ca169d366e2bda6003d0f206e1aa\
304c19e2740a2f160ca7ac1b0efef2e3";

fn hex256(hex: &str) -> [u8; 256] {
    let value = BigUint::parse_bytes(hex.as_bytes(), 16)
        .unwrap()
        .to_bytes_be();
    let mut out = [0u8; 256];
    out[256 - value.len()..].copy_from_slice(&value);
    out
}

fn random_exponent(rng: &mut TestRng) -> PrivateExponent {
    let mut bytes = [0u8; 256];
    rng.fill(&mut bytes);
    PrivateExponent::from_bytes(bytes)
}

fn p_big() -> BigUint {
    BigUint::from_bytes_be(&TELEGRAM_PRIME)
}

fn be256(value: &BigUint) -> [u8; 256] {
    let bytes = value.to_bytes_be();
    let mut out = [0u8; 256];
    out[256 - bytes.len()..].copy_from_slice(&bytes);
    out
}

#[test]
fn round_trip_shared_secret_matches_num_bigint() {
    let group = Group::telegram(3).unwrap();
    let mut rng = TestRng::new(0xd4);
    for _ in 0..8 {
        let a = random_exponent(&mut rng);
        let b = random_exponent(&mut rng);
        let (Ok(g_a), Ok(g_b)) = (group.public_value(&a), group.public_value(&b)) else {
            // Out-of-range values have probability ~2^-63; MTProto retries.
            continue;
        };
        let alice = group.agree(&a, &g_b).unwrap();
        let bob = group.agree(&b, &g_a).unwrap();
        assert_eq!(alice.as_bytes(), bob.as_bytes());

        let p = p_big();
        let expected_g_b = BigUint::from(3u32).modpow(&BigUint::from_bytes_be(b.expose()), &p);
        assert_eq!(g_b, be256(&expected_g_b));
        let expected_shared =
            BigUint::from_bytes_be(&g_a).modpow(&BigUint::from_bytes_be(b.expose()), &p);
        assert_eq!(bob.as_bytes(), &be256(&expected_shared));
    }
}

#[test]
fn accepts_minimal_length_peer_value() {
    // MTProto may send g_a without leading zero bytes; 2^1984 + 1 is the
    // smallest-but-one allowed value and encodes in 249 bytes.
    let group = Group::telegram(3).unwrap();
    let value: BigUint = (BigUint::one() << 1984usize) + 1u32;
    let minimal = value.to_bytes_be();
    assert_eq!(minimal.len(), 249);
    let secret = PrivateExponent::from_bytes([7u8; 256]);
    let short = group.agree(&secret, &minimal).unwrap();
    let padded = group.agree(&secret, &be256(&value)).unwrap();
    assert_eq!(short.as_bytes(), padded.as_bytes());
}

#[test]
fn public_value_range_boundaries() {
    let group = Group::telegram(3).unwrap();
    let p = p_big();
    let low = BigUint::one() << 1984usize;
    let high = &p - &low;
    // Inclusive bounds as in the MTProto documentation.
    for ok in [low.clone(), &low + 1u32, &high - 1u32, high.clone()] {
        assert!(group.check_public_value(&be256(&ok)).is_ok());
    }
    for bad in [
        BigUint::from(0u32),
        BigUint::from(1u32),
        BigUint::from(2u32),
        &low - 1u32,
        &high + 1u32,
        &p - 2u32,
        &p - 1u32,
        p.clone(),
        (BigUint::one() << 2048usize) - 1u32,
    ] {
        assert_eq!(
            group.check_public_value(&be256(&bad)),
            Err(Error::PublicValueOutOfRange)
        );
        let secret = PrivateExponent::from_bytes([1u8; 256]);
        assert!(matches!(
            group.agree(&secret, &be256(&bad)),
            Err(Error::PublicValueOutOfRange)
        ));
    }
    assert_eq!(
        group.check_public_value(&[1u8; 257]),
        Err(Error::InvalidPublicValueLength { got: 257 })
    );
}

#[test]
fn generated_value_out_of_range_is_reported() {
    // b = 1 gives g_b = 3, far below 2^1984: the caller must retry.
    let group = Group::telegram(3).unwrap();
    let mut one = [0u8; 256];
    one[255] = 1;
    assert_eq!(
        group.public_value(&PrivateExponent::from_bytes(one)),
        Err(Error::GeneratedValueOutOfRange)
    );
    // b = 0 gives g_b = 1.
    assert_eq!(
        group.public_value(&PrivateExponent::from_bytes([0u8; 256])),
        Err(Error::GeneratedValueOutOfRange)
    );
}

#[test]
fn telegram_prime_generator_conditions() {
    // Telegram's prime: p mod 8 = 3, p mod 3 = 2, p mod 5 = 3, p mod 24 = 11,
    // p mod 7 = 6. So g = 3, 4, 7 are allowed and 2, 5, 6 are not.
    for g in [3, 4, 7] {
        assert_eq!(Group::telegram(g).unwrap().generator(), g);
    }
    for g in [2, 5, 6] {
        assert_eq!(
            Group::telegram(g).unwrap_err(),
            Error::GeneratorNotQuadraticResidue { g }
        );
    }
    for g in [0, 1, 8, 65537] {
        assert_eq!(
            Group::telegram(g).unwrap_err(),
            Error::InvalidGenerator { g }
        );
    }
}

#[test]
fn rfc3526_safe_prime_passes_full_check() {
    // RFC 3526 group 14 is a safe prime with p = 7 (mod 8), exercising the
    // Miller–Rabin + Pocklington path and the g = 2 condition.
    let p = hex256(RFC3526_GROUP14_P_HEX);
    let group = Group::new(&p, 2).unwrap();
    assert_eq!(group.prime().to_be_array::<256>(), p);
    // p mod 3 = 2, so g = 3 satisfies its condition as well; p mod 8 = 7 is
    // the one that rejects g = 2 for Telegram's prime above.
    assert_eq!(Group::new(&p, 3).unwrap().generator(), 3);
}

#[test]
fn rejects_bad_primes() {
    assert_eq!(
        Group::new(&TELEGRAM_PRIME[1..], 3).unwrap_err(),
        Error::InvalidPrimeLength { got: 255 }
    );
    let mut long = vec![0u8];
    long.extend_from_slice(&TELEGRAM_PRIME);
    assert_eq!(
        Group::new(&long, 3).unwrap_err(),
        Error::InvalidPrimeLength { got: 257 }
    );
    // Top bit clear: p < 2^2047.
    let mut small = TELEGRAM_PRIME;
    small[0] &= 0x7f;
    assert_eq!(Group::new(&small, 4).unwrap_err(), Error::PrimeOutOfRange);
    // Even.
    let mut even = TELEGRAM_PRIME;
    even[255] &= 0xfe;
    assert_eq!(Group::new(&even, 4).unwrap_err(), Error::PrimeOutOfRange);
    // A prime that is not safe.
    let non_safe = hex256(NON_SAFE_PRIME_HEX);
    assert_eq!(Group::new(&non_safe, 3).unwrap_err(), Error::PrimeNotSafe);
    // An odd number next to the Telegram prime; p - 6 keeps p mod 3 = 2 so
    // the g = 3 check passes and the safe-prime test must reject it.
    let composite = be256(&(p_big() - 6u32));
    assert_eq!(Group::new(&composite, 3).unwrap_err(), Error::PrimeNotSafe);
    // 2^2048 - 1 is odd, full width, divisible by 3.
    assert_eq!(
        Group::new(&[0xff; 256], 4).unwrap_err(),
        Error::PrimeNotSafe
    );
}

#[test]
fn telegram_prime_also_passes_the_generic_safe_prime_test() {
    // Cross-check: the fast path for the known prime agrees with the full
    // probabilistic test.
    let modulus = Modulus::new(U2048::from_be_bytes(&TELEGRAM_PRIME).unwrap()).unwrap();
    assert!(is_safe_prime_vartime(&modulus));
}
