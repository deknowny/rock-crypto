use std::{format, string::String, vec, vec::Vec};

use num_bigint::BigUint;
use num_traits::Zero;
use sha2::{Digest, Sha256, Sha512};

use super::*;
use crate::bignum::tests::TestRng;

/// Test hash backend built on the RustCrypto `sha2` and `pbkdf2` crates.
struct RustCryptoHash;

impl SrpHash for RustCryptoHash {
    fn sha256(&self, parts: &[&[u8]]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        for part in parts {
            hasher.update(part);
        }
        hasher.finalize().into()
    }

    fn pbkdf2_hmac_sha512(
        &self,
        password: &[u8],
        salt: &[u8],
        iterations: u32,
        out: &mut [u8; 64],
    ) {
        pbkdf2::pbkdf2_hmac::<Sha512>(password, salt, iterations, out);
    }
}

fn pad256(data: &[u8]) -> [u8; 256] {
    let mut out = [0u8; 256];
    out[256 - data.len()..].copy_from_slice(data);
    out
}

fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// Independent reference written directly from the Telegram documentation
/// formulas with `num-bigint` (no shared code with the implementation).
fn reference_proof(
    p: &[u8],
    g: u32,
    password: &[u8],
    salt1: &[u8],
    salt2: &[u8],
    srp_b: &[u8],
    a: &[u8],
) -> ([u8; 256], [u8; 32]) {
    let sh = |data: &[u8], salt: &[u8]| sha256(&[salt, data, salt].concat());
    let ph1 = sh(&sh(password, salt1), salt2);
    let mut pbkdf = [0u8; 64];
    pbkdf2::pbkdf2_hmac::<Sha512>(&ph1, salt1, 100_000, &mut pbkdf);
    let x = BigUint::from_bytes_be(&sh(&pbkdf, salt2));

    let p_big = BigUint::from_bytes_be(p);
    let g_big = BigUint::from(g);
    let g_pad = pad256(&g_big.to_bytes_be());
    let a_big = BigUint::from_bytes_be(a);
    let b_big = BigUint::from_bytes_be(srp_b);
    let b_pad = pad256(&b_big.to_bytes_be());

    let big_a = g_big.modpow(&a_big, &p_big);
    let a_pad = pad256(&big_a.to_bytes_be());
    let k = BigUint::from_bytes_be(&sha256(&[p, &g_pad].concat()));
    let u = BigUint::from_bytes_be(&sha256(&[a_pad, b_pad].concat()));
    let v = g_big.modpow(&x, &p_big);
    let kv = (k * v) % &p_big;
    let t = (&b_big + &p_big - kv) % &p_big;
    let s = t.modpow(&(a_big + u * x), &p_big);
    let k_a = sha256(&pad256(&s.to_bytes_be()));

    let h_p = sha256(p);
    let h_g = sha256(&g_pad);
    let h_pg: Vec<u8> = h_p.iter().zip(&h_g).map(|(l, r)| l ^ r).collect();
    let m1 = sha256(
        &[
            &h_pg[..],
            &sha256(salt1),
            &sha256(salt2),
            &a_pad,
            &b_pad,
            &k_a,
        ]
        .concat(),
    );
    (a_pad, m1)
}

#[test]
fn small_prime_vector_from_grammers() {
    // Vector from the grammers MTProto client test suite: p = 47, g = 3, a = 6, B = 5, password = the single byte 0x07.
    let p = pad256(&[47]);
    let group = Group::new_unvalidated(&p, 3).unwrap();
    let proof = compute_proof(
        &RustCryptoHash,
        &group,
        &[7],
        &[1],
        &[2],
        &pad256(&[5]),
        &PrivateExponent::from_bytes(pad256(&[6])),
    )
    .unwrap();
    assert_eq!(proof.a, pad256(&[24]));
    assert_eq!(
        proof.m1,
        [
            157, 131, 196, 103, 0, 184, 116, 232, 7, 196, 85, 231, 17, 36, 30, 222, 158, 234, 98,
            88, 59, 56, 71, 215, 183, 123, 122, 50, 19, 32, 54, 206,
        ]
    );
    // A minimal-length B encoding gives the same result.
    let minimal = compute_proof(
        &RustCryptoHash,
        &group,
        &[7],
        &[1],
        &[2],
        &[5],
        &PrivateExponent::from_bytes(pad256(&[6])),
    )
    .unwrap();
    assert_eq!(minimal, proof);
}

#[test]
fn telegram_prime_vector_from_grammers() {
    // grammers "check_calculations_2" vector on Telegram's real prime, g = 3.
    let salt1: [u8; 40] = [
        0x5f, 0x48, 0x3c, 0x38, 0xbd, 0x9, 0x86, 0xe7, 0xcd, 0xc9, 0x5a, 0xe1, 0x38, 0xef, 0x4f,
        0x49, 0xb9, 0x51, 0xc1, 0xf8, 0x1c, 0x71, 0x3f, 0xec, 0xde, 0xf3, 0xaf, 0x69, 0x2c, 0xec,
        0x4b, 0x47, 0x16, 0xac, 0x9b, 0x77, 0xa, 0x19, 0x5e, 0xbe,
    ];
    let salt2: [u8; 16] = [
        0xb6, 0x16, 0xfc, 0x6b, 0xbe, 0xdf, 0x51, 0x11, 0x19, 0xc5, 0xed, 0x34, 0x62, 0x95, 0x27,
        0xf1,
    ];
    let srp_b = hex::<256>(
        "93f70ebd50f6426aca2568769599f91f24d01284cc51a449e62dcc1527dfe50126b2aa44238e4fb2331419ed\
         4aebf1a0ae15e03abd18bfc52ca6baec564c13b5a1d2e357799897757bb736fdc2ceb1b56aacf19ab3548d6d\
         922a522f0b51f40124c3bc9936aff3e1dcfbea39ac9ad2addc6af0ad30783278bbb84cab0ed8464b0ffeb2b0\
         c93a39a5d97dba0105672ca5475373d8d23e54a6ac9bed9519e8bef4f00719f5ad56151be5537648df2f8e3e\
         7265cb57fb94a054ce2a82b8cc664ad060e0d6c6df1879345440eb977fa0f2d36f31a253d8917732f133d400\
         33a34b6152969b600d59cdabfea2ab2393ad659e56d66e13605b1f61e48e3cd65c0f58ac",
    );
    let a = hex::<256>(
        "bf31574f34fce1e53891c59b7f62468a0ca682da8585df8de0a18873359755fbb1818878a9ee919bb1e94d20\
         c5f0607e02a33176199bf3220256c9ea1a69f395a515d20539d88cda750a5252fb864f573f2b032f3b467d08\
         b34fd9c89d1c5d06278e113e51d4e893c1c027455af4653f096607a4156d94fb8e1dc7cee5bfe32850982f94\
         1ae4414e83bf22df56270b43b7ccc44c26d40886464da8e344a8540795b8f69b8f508552a723cd6931e1d692\
         04e8e9dc056f0a2a10a0d7951e355f3edef5a5e18a9091295a51eb9db10b8b0d30489c8d29bc0cd86e97781f\
         5e30c5b6bfe7caf4aae81b282e653ac48aa1a8fde789722bc04f4320cd9f86849fe05ca4",
    );
    let expected_a = hex::<256>(
        "0fa12bc655b1187a28296a69ae565d682782e0ceb05a089c0c41c1dce983dc7f4a53434ea78e065d9e1cb60e\
         427b4468a4780609feba2f55654ee2efe0aeb72edafde2652e26ed5b4d4baad9d2a381806af63416bf6263df\
         45a43d85be5401bc223ebfac09421caddd7e260bd6b86542133c048d6cd54b38d8e2ccdf6b550e875b1353a4\
         acfe3292ffb56a0f58b2a39027c9bfdd91fd4c531d23c77d6e8f7d583eaeea316dedded69935296ce7ea34e9\
         be6ef2fbd829eac4c9bd646dc1563e47f77b91431ca002cf79fc149d968272835c15ca1c6b2c5e03712a2e1b\
         5d52f5e4faa1c16cb177fafd96a6aa5b4b3f4c649915644b63855cfb38561ff17fedfb8a",
    );
    let group = Group::from_dh_group(&dh::Group::telegram(3).unwrap());
    let proof = compute_proof(
        &RustCryptoHash,
        &group,
        b"234567",
        &salt1,
        &salt2,
        &srp_b,
        &PrivateExponent::from_bytes(a),
    )
    .unwrap();
    assert_eq!(
        proof.m1,
        [
            77, 122, 244, 18, 197, 162, 231, 177, 84, 103, 55, 107, 209, 24, 184, 83, 96, 78, 104,
            123, 49, 245, 28, 73, 128, 196, 215, 193, 135, 102, 19, 227,
        ]
    );
    assert_eq!(proof.a, expected_a);
    let (ref_a, ref_m1) = reference_proof(
        &dh::TELEGRAM_PRIME,
        3,
        b"234567",
        &salt1,
        &salt2,
        &srp_b,
        &a,
    );
    assert_eq!(proof.a, ref_a);
    assert_eq!(proof.m1, ref_m1);
}

#[test]
fn random_cases_match_num_bigint_reference() {
    let group = Group::from_dh_group(&dh::Group::telegram(3).unwrap());
    let mut rng = TestRng::new(0x5e7);
    let p_big = BigUint::from_bytes_be(&dh::TELEGRAM_PRIME);
    for case in 0..3 {
        let mut a = [0u8; 256];
        rng.fill(&mut a);
        let mut b = [0u8; 256];
        rng.fill(&mut b);
        let b = pad256(&(BigUint::from_bytes_be(&b) % &p_big).to_bytes_be());
        let mut salt1 = vec![0u8; 8 + case * 16];
        rng.fill(&mut salt1);
        let mut salt2 = vec![0u8; 16];
        rng.fill(&mut salt2);
        let password = format!("pässwörd-{case}");
        let proof = compute_proof(
            &RustCryptoHash,
            &group,
            password.as_bytes(),
            &salt1,
            &salt2,
            &b,
            &PrivateExponent::from_bytes(a),
        )
        .unwrap();
        let (ref_a, ref_m1) = reference_proof(
            &dh::TELEGRAM_PRIME,
            3,
            password.as_bytes(),
            &salt1,
            &salt2,
            &b,
            &a,
        );
        assert_eq!(proof.a, ref_a);
        assert_eq!(proof.m1, ref_m1);
    }
}

#[test]
fn password_verifier_vector() {
    // Computed independently with Python: pow(3, int(PH2("rock-test-2fa", s1, s2)), p)
    let salt1: Vec<u8> = (0u8..8).chain(100u8..132).collect();
    let salt2: Vec<u8> = (8u8..24).collect();
    let mut p = [0x1cu8; 256];
    p[0] = 0xc7;
    p[255] = 0xeb;
    let group = Group::new_unvalidated(&p, 3).unwrap();
    let v = password_verifier(&RustCryptoHash, &group, b"rock-test-2fa", &salt1, &salt2);
    assert_eq!(
        v,
        hex::<256>(
            "c53c9c3567e63357fde1b147ae07fbfa6da5a2d4f10e52c6eed980878f6b2053462d6675461ebdd2c11ad0\
             95c654b0b0f83906a9ddca66a8bf8cb84743140429d6be00666594aab5d402607e578d272acbe3587a47af\
             41ca3aa5a84b0463bbcdd4db4087158a40aeabb976586750f42235e3ac9c1d6ad380fca8d3a35aba8e8f7e\
             69413c6d92213cc2906be6b33203cf10cf5b668562af25160093958ec9bd125f25aa149e3243f866014122\
             5c7b7426bbdec039d1058739a0d30d35513838d39ee4ecc6028448561ad17f5f91e6810c0d25e71c331da5\
             4ca78c338507817c28b13e111f74c0ef94a61d8014c13baffafd4176453b37526c7f35a2af9833ebd4"
        )
    );
}

#[test]
fn rejects_bad_server_value() {
    let p = pad256(&[47]);
    let group = Group::new_unvalidated(&p, 3).unwrap();
    let a = PrivateExponent::from_bytes(pad256(&[6]));
    let run = |b: &[u8]| compute_proof(&RustCryptoHash, &group, b"7", &[1], &[2], b, &a);
    assert_eq!(run(&[0]), Err(Error::PublicValueOutOfRange));
    assert_eq!(run(&[]), Err(Error::PublicValueOutOfRange));
    assert_eq!(run(&[47]), Err(Error::PublicValueOutOfRange));
    assert_eq!(run(&[48]), Err(Error::PublicValueOutOfRange));
    assert_eq!(run(&[0xff; 256]), Err(Error::PublicValueOutOfRange));
    assert_eq!(
        run(&[1u8; 257]),
        Err(Error::InvalidPublicValueLength { got: 257 })
    );
    // B = p - 1 is the largest accepted value.
    assert!(run(&[46]).is_ok());
}

#[test]
fn rejects_degenerate_inputs() {
    let p = pad256(&[47]);
    let group = Group::new_unvalidated(&p, 3).unwrap();
    assert_eq!(
        compute_proof(
            &RustCryptoHash,
            &group,
            b"7",
            &[1],
            &[2],
            &[5],
            &PrivateExponent::from_bytes([0u8; 256]),
        ),
        Err(Error::ZeroPrivateExponent)
    );

    // B = k v mod p makes t = 0. Compute k v with the reference formulas.
    let x = {
        let sh = |data: &[u8], salt: &[u8]| sha256(&[salt, data, salt].concat());
        let ph1 = sh(&sh(b"7", &[1]), &[2]);
        let mut out = [0u8; 64];
        pbkdf2::pbkdf2_hmac::<Sha512>(&ph1, &[1], 100_000, &mut out);
        BigUint::from_bytes_be(&sh(&out, &[2]))
    };
    let p_big = BigUint::from(47u32);
    let k = BigUint::from_bytes_be(&sha256(&[&p[..], &pad256(&[3])].concat()));
    let kv = (k * BigUint::from(3u32).modpow(&x, &p_big)) % &p_big;
    if !kv.is_zero() {
        assert_eq!(
            compute_proof(
                &RustCryptoHash,
                &group,
                b"7",
                &[1],
                &[2],
                &kv.to_bytes_be(),
                &PrivateExponent::from_bytes(pad256(&[6])),
            ),
            Err(Error::DegenerateServerValue)
        );
    }
}

/// Backend whose SHA-256 returns zero for the `u = H(A | B)` input shape
/// (two 256-byte parts), to exercise the `u == 0` rejection.
struct ZeroUHash;

impl SrpHash for ZeroUHash {
    fn sha256(&self, parts: &[&[u8]]) -> [u8; 32] {
        if parts.len() == 2 && parts[0].len() == 256 && parts[1].len() == 256 && parts[0][255] == 24
        {
            return [0u8; 32];
        }
        RustCryptoHash.sha256(parts)
    }

    fn pbkdf2_hmac_sha512(
        &self,
        password: &[u8],
        salt: &[u8],
        iterations: u32,
        out: &mut [u8; 64],
    ) {
        RustCryptoHash.pbkdf2_hmac_sha512(password, salt, iterations, out);
    }
}

#[test]
fn rejects_zero_scrambler() {
    let group = Group::new_unvalidated(&pad256(&[47]), 3).unwrap();
    assert_eq!(
        compute_proof(
            &ZeroUHash,
            &group,
            b"7",
            &[1],
            &[2],
            &[5],
            &PrivateExponent::from_bytes(pad256(&[6])),
        ),
        Err(Error::ZeroScrambler)
    );
}

#[test]
fn rejects_bad_groups() {
    assert_eq!(
        Group::new_unvalidated(&[47], 3).unwrap_err(),
        Error::InvalidPrimeLength { got: 1 }
    );
    assert_eq!(
        Group::new_unvalidated(&pad256(&[46]), 3).unwrap_err(),
        Error::InvalidPrime
    );
    assert_eq!(
        Group::new_unvalidated(&pad256(&[0]), 3).unwrap_err(),
        Error::InvalidPrime
    );
    assert_eq!(
        Group::new_unvalidated(&pad256(&[1]), 3).unwrap_err(),
        Error::InvalidPrime
    );
    for g in [0, 1, 8] {
        assert_eq!(
            Group::new_unvalidated(&pad256(&[47]), g).unwrap_err(),
            Error::InvalidGenerator { g }
        );
    }
}

fn hex<const N: usize>(text: &str) -> [u8; N] {
    let clean: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = BigUint::parse_bytes(clean.as_bytes(), 16)
        .unwrap()
        .to_bytes_be();
    let mut out = [0u8; N];
    out[N - bytes.len()..].copy_from_slice(&bytes);
    out
}
