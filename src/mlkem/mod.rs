//! ML-KEM-768 (FIPS 203), the post-quantum half of TLS's `X25519MLKEM768` group.
//!
//! The crate has no random number generator, so the randomized algorithms take their seeds
//! from the caller: [`generate`] the 64 bytes `d || z` of `ML-KEM.KeyGen` and
//! [`EncapsulationKey::encapsulate`] the 32-byte message `m` of `ML-KEM.Encaps`, both drawn from
//! a CSPRNG (FIPS 203 §3.3). With fixed seeds they are `KeyGen_internal` and `Encaps_internal`,
//! which is what the ACVP vectors in the tests exercise.
//!
//! The input checks of FIPS 203 §7.2 and §7.3 run on construction: an encapsulation key must
//! encode coefficients below `q` ([`EncapsulationKey::from_bytes`]); a decapsulation key must
//! carry the hash of its encapsulation key ([`DecapsulationKey::from_bytes`]).
//!
//! # Constant-Time Scope
//!
//! Arithmetic on secret coefficients uses Barrett reduction and multiplications only: no
//! division (`Compress` included, the KyberSlash class of leaks), no secret-dependent branches
//! or table indices. Rejection sampling in `SampleNTT` branches on public matrix bytes. The
//! implicit-rejection choice in decapsulation is a masked select.
//!
//! # Key material
//!
//! Decapsulation keys, shared secrets and intermediate secret polynomials are best-effort
//! zeroized.

use core::fmt;

use crate::sha3::{Sha3_256, Sha3_512, Shake128, Shake256};
use crate::zeroize;

#[cfg(test)]
mod tests;

/// The modulus q.
const Q: u32 = 3329;
/// Coefficients per polynomial.
const N: usize = 256;
/// Module rank for ML-KEM-768.
const K: usize = 3;
/// CBD parameter for the secret and the encryption noise y.
const ETA1: usize = 2;
/// CBD parameter for e1 and e2.
const ETA2: usize = 2;
/// Compression width of u.
const DU: usize = 10;
/// Compression width of v.
const DV: usize = 4;

/// Bytes of one 12-bit encoded polynomial.
const POLY_BYTES: usize = 384;

/// Length of an encapsulation key in bytes.
pub const ENCAPSULATION_KEY_LEN: usize = POLY_BYTES * K + 32;
/// Length of a decapsulation key in bytes.
pub const DECAPSULATION_KEY_LEN: usize = 2 * POLY_BYTES * K + 96;
/// Length of a ciphertext in bytes.
pub const CIPHERTEXT_LEN: usize = 32 * (DU * K + DV);
/// Length of the shared secret in bytes.
pub const SHARED_SECRET_LEN: usize = 32;
/// Length of the key generation seed `d || z`.
pub const KEY_SEED_LEN: usize = 64;
/// Length of the encapsulation randomness `m`.
pub const MESSAGE_LEN: usize = 32;

/// Errors from key and ciphertext handling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The encapsulation key has the wrong length or a coefficient that is not below q.
    InvalidEncapsulationKey,
    /// The decapsulation key has the wrong length or does not carry the hash of its
    /// encapsulation key.
    InvalidDecapsulationKey,
    /// The ciphertext is not [`CIPHERTEXT_LEN`] bytes.
    InvalidCiphertext,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidEncapsulationKey => "invalid ML-KEM-768 encapsulation key",
            Self::InvalidDecapsulationKey => "invalid ML-KEM-768 decapsulation key",
            Self::InvalidCiphertext => "invalid ML-KEM-768 ciphertext length",
        })
    }
}

impl core::error::Error for Error {}

/// A polynomial with coefficients in `[0, q)`.
#[derive(Clone, Copy)]
struct Poly([u16; N]);

impl Poly {
    const ZERO: Self = Self([0; N]);

    fn wipe(&mut self) {
        zeroize::u16s(&mut self.0);
    }
}

/// `x mod q` for any `x < 2^32`, without division.
#[inline(always)]
fn barrett(x: u32) -> u16 {
    // 1290167 = floor(2^32 / q); the quotient estimate is low by at most one.
    let quotient = ((u64::from(x) * 1_290_167) >> 32) as u32;
    csub(x - quotient * Q) as u16
}

/// `r - q` if `r >= q`, for `r < 2q`, in constant time.
#[inline(always)]
fn csub(r: u32) -> u32 {
    let t = r.wrapping_sub(Q);
    t.wrapping_add(Q & 0u32.wrapping_sub(t >> 31))
}

#[inline(always)]
fn add(a: u16, b: u16) -> u16 {
    csub(u32::from(a) + u32::from(b)) as u16
}

#[inline(always)]
fn sub(a: u16, b: u16) -> u16 {
    csub(u32::from(a) + Q - u32::from(b)) as u16
}

#[inline(always)]
fn mul(a: u16, b: u16) -> u16 {
    barrett(u32::from(a) * u32::from(b))
}

/// `17^BitRev7(i) mod q` for i in 0..128 (FIPS 203 Appendix A).
const ZETAS: [u16; 128] = zetas();

/// `17^(2 BitRev7(i) + 1) mod q` for i in 0..128, the base case multiplication's gammas.
const GAMMAS: [u16; 128] = gammas();

const fn pow17(mut exponent: u32) -> u16 {
    let mut result: u32 = 1;
    let mut base: u32 = 17;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result * base % Q;
        }
        base = base * base % Q;
        exponent >>= 1;
    }
    result as u16
}

const fn bitrev7(i: u32) -> u32 {
    let mut out = 0;
    let mut bit = 0;
    while bit < 7 {
        out |= ((i >> bit) & 1) << (6 - bit);
        bit += 1;
    }
    out
}

const fn zetas() -> [u16; 128] {
    let mut out = [0u16; 128];
    let mut i = 0;
    while i < 128 {
        out[i] = pow17(bitrev7(i as u32));
        i += 1;
    }
    out
}

const fn gammas() -> [u16; 128] {
    let mut out = [0u16; 128];
    let mut i = 0;
    while i < 128 {
        out[i] = pow17(2 * bitrev7(i as u32) + 1);
        i += 1;
    }
    out
}

/// Algorithm 9, NTT.
fn ntt(f: &mut Poly) {
    let mut i = 1;
    let mut len = 128;
    while len >= 2 {
        let mut start = 0;
        while start < N {
            let zeta = ZETAS[i];
            i += 1;
            for j in start..start + len {
                let t = mul(zeta, f.0[j + len]);
                f.0[j + len] = sub(f.0[j], t);
                f.0[j] = add(f.0[j], t);
            }
            start += 2 * len;
        }
        len /= 2;
    }
}

/// Algorithm 10, NTT^-1.
fn ntt_inverse(f: &mut Poly) {
    let mut i = 127;
    let mut len = 2;
    while len <= 128 {
        let mut start = 0;
        while start < N {
            let zeta = ZETAS[i];
            i -= 1;
            for j in start..start + len {
                let t = f.0[j];
                f.0[j] = add(t, f.0[j + len]);
                f.0[j + len] = mul(zeta, sub(f.0[j + len], t));
            }
            start += 2 * len;
        }
        len *= 2;
    }
    // 3303 = 128^-1 mod q.
    for coefficient in &mut f.0 {
        *coefficient = mul(*coefficient, 3303);
    }
}

/// Algorithms 11 and 12: `h += f * g` in the NTT domain.
fn multiply_ntts_accumulate(h: &mut Poly, f: &Poly, g: &Poly) {
    for i in 0..128 {
        let (a0, a1) = (u32::from(f.0[2 * i]), u32::from(f.0[2 * i + 1]));
        let (b0, b1) = (u32::from(g.0[2 * i]), u32::from(g.0[2 * i + 1]));
        let a1b1 = u32::from(barrett(a1 * b1));
        let c0 = barrett(a0 * b0 + a1b1 * u32::from(GAMMAS[i]));
        let c1 = barrett(a0 * b1 + a1 * b0);
        h.0[2 * i] = add(h.0[2 * i], c0);
        h.0[2 * i + 1] = add(h.0[2 * i + 1], c1);
    }
}

fn poly_add(a: &mut Poly, b: &Poly) {
    for (x, y) in a.0.iter_mut().zip(&b.0) {
        *x = add(*x, *y);
    }
}

/// Algorithm 7, SampleNTT: rejection sampling from SHAKE128(rho || j || i). The rate (168
/// bytes) holds 56 whole triples, so blocks are read one at a time.
fn sample_ntt(rho: &[u8; 32], j: u8, i: u8) -> Poly {
    let mut xof = Shake128::new();
    xof.absorb(rho);
    xof.absorb(&[j, i]);
    let mut out = Poly::ZERO;
    let mut count = 0;
    let mut block = [0u8; 168];
    while count < N {
        xof.squeeze(&mut block);
        for triple in block.as_chunks::<3>().0 {
            if count == N {
                break;
            }
            take_two(triple, &mut out, &mut count);
        }
    }
    out
}

#[inline(always)]
fn take_two(bytes: &[u8; 3], out: &mut Poly, count: &mut usize) {
    let d1 = u16::from(bytes[0]) | (u16::from(bytes[1] & 0x0f) << 8);
    let d2 = u16::from(bytes[1] >> 4) | (u16::from(bytes[2]) << 4);
    if u32::from(d1) < Q {
        out.0[*count] = d1;
        *count += 1;
    }
    if u32::from(d2) < Q && *count < N {
        out.0[*count] = d2;
        *count += 1;
    }
}

/// Algorithm 8, SamplePolyCBD for eta = 2 from PRF(s, b) = SHAKE256(s || b, 128).
fn sample_cbd2(seed: &[u8; 32], nonce: u8) -> Poly {
    const { assert!(ETA1 == 2 && ETA2 == 2) };
    let mut prf = Shake256::new();
    prf.absorb(seed);
    prf.absorb(&[nonce]);
    let mut bytes = [0u8; 64 * 2];
    prf.squeeze(&mut bytes);
    let mut out = Poly::ZERO;
    for (index, &byte) in bytes.iter().enumerate() {
        // Each byte holds two coefficients: bits (x0 x1 y0 y1) per nibble.
        for half in 0..2 {
            let nibble = u32::from(byte >> (4 * half));
            let x = (nibble & 1) + ((nibble >> 1) & 1);
            let y = ((nibble >> 2) & 1) + ((nibble >> 3) & 1);
            out.0[2 * index + half] = csub(x + Q - y) as u16;
        }
    }
    zeroize::bytes(&mut bytes);
    out
}

/// Algorithm 5, ByteEncode_d for d < 12 or d = 12, into `out` (32 d bytes).
fn byte_encode(f: &Poly, d: usize, out: &mut [u8]) {
    debug_assert_eq!(out.len(), 32 * d);
    let mut accumulator: u32 = 0;
    let mut bits = 0;
    let mut position = 0;
    for &coefficient in &f.0 {
        accumulator |= u32::from(coefficient) << bits;
        bits += d;
        while bits >= 8 {
            out[position] = accumulator as u8;
            position += 1;
            accumulator >>= 8;
            bits -= 8;
        }
    }
}

/// Algorithm 6, ByteDecode_d without the final reduction (values are `< 2^d`).
fn byte_decode_raw(bytes: &[u8], d: usize) -> Poly {
    debug_assert_eq!(bytes.len(), 32 * d);
    let mut out = Poly::ZERO;
    let mut accumulator: u32 = 0;
    let mut bits = 0;
    let mut index = 0;
    let mask = (1u32 << d) - 1;
    for &byte in bytes {
        accumulator |= u32::from(byte) << bits;
        bits += 8;
        while bits >= d && index < N {
            out.0[index] = (accumulator & mask) as u16;
            index += 1;
            accumulator >>= d;
            bits -= d;
        }
    }
    out
}

/// ByteDecode_12 with reduction modulo q (FIPS 203: integers mod q).
fn byte_decode12(bytes: &[u8]) -> Poly {
    let mut out = byte_decode_raw(bytes, 12);
    for coefficient in &mut out.0 {
        *coefficient = csub(u32::from(*coefficient)) as u16;
    }
    out
}

/// Compress_d (§4.2.1): round(2^d / q * x) mod 2^d, without division.
#[inline(always)]
fn compress(x: u16, d: usize) -> u16 {
    let numerator = (u32::from(x) << d) + Q / 2;
    let mut quotient = ((u64::from(numerator) * 1_290_167) >> 32) as u32;
    let remainder = numerator - quotient * Q;
    // The estimate is low by at most one: add one when the remainder reaches q.
    quotient += 1 & !(remainder.wrapping_sub(Q) >> 31);
    (quotient & ((1 << d) - 1)) as u16
}

/// Decompress_d (§4.2.1): round(q / 2^d * y).
#[inline(always)]
fn decompress(y: u16, d: usize) -> u16 {
    ((u32::from(y) * Q + (1 << (d - 1))) >> d) as u16
}

fn compress_poly(f: &Poly, d: usize) -> Poly {
    let mut out = Poly::ZERO;
    for (y, &x) in out.0.iter_mut().zip(&f.0) {
        *y = compress(x, d);
    }
    out
}

fn decompress_poly(f: &Poly, d: usize) -> Poly {
    let mut out = Poly::ZERO;
    for (x, &y) in out.0.iter_mut().zip(&f.0) {
        *x = decompress(y, d);
    }
    out
}

/// G(c) = SHA3-512(c) split into two 32-byte halves.
fn g(parts: &[&[u8]], first: &mut [u8; 32], second: &mut [u8; 32]) {
    let mut context = Sha3_512::new();
    for part in parts {
        context.update(part);
    }
    let mut digest = context.finish();
    first.copy_from_slice(&digest[..32]);
    second.copy_from_slice(&digest[32..]);
    zeroize::bytes(&mut digest);
}

/// H(s) = SHA3-256(s).
fn h(data: &[u8]) -> [u8; 32] {
    let mut context = Sha3_256::new();
    context.update(data);
    context.finish()
}

/// The matrix Â (or its transpose) from rho.
fn matrix(rho: &[u8; 32], transpose: bool) -> [[Poly; K]; K] {
    let mut a = [[Poly::ZERO; K]; K];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            // Â[i][j] = SampleNTT(rho || j || i); the transpose swaps the roles.
            *entry = if transpose {
                sample_ntt(rho, i as u8, j as u8)
            } else {
                sample_ntt(rho, j as u8, i as u8)
            };
        }
    }
    a
}

/// Algorithm 13, K-PKE.KeyGen: writes ek_pke and dk_pke.
fn pke_keygen(d: &[u8; 32], ek: &mut [u8; ENCAPSULATION_KEY_LEN], dk_pke: &mut [u8]) {
    let (mut rho, mut sigma) = ([0u8; 32], [0u8; 32]);
    g(&[d, &[K as u8]], &mut rho, &mut sigma);
    let a = matrix(&rho, false);
    let mut nonce = 0u8;
    let mut s = [Poly::ZERO; K];
    for poly in &mut s {
        *poly = sample_cbd2(&sigma, nonce);
        nonce += 1;
        ntt(poly);
    }
    let mut e = [Poly::ZERO; K];
    for poly in &mut e {
        *poly = sample_cbd2(&sigma, nonce);
        nonce += 1;
        ntt(poly);
    }
    for i in 0..K {
        let mut t = e[i];
        for j in 0..K {
            multiply_ntts_accumulate(&mut t, &a[i][j], &s[j]);
        }
        byte_encode(&t, 12, &mut ek[i * POLY_BYTES..(i + 1) * POLY_BYTES]);
        byte_encode(&s[i], 12, &mut dk_pke[i * POLY_BYTES..(i + 1) * POLY_BYTES]);
    }
    ek[K * POLY_BYTES..].copy_from_slice(&rho);
    for poly in s.iter_mut().chain(e.iter_mut()) {
        poly.wipe();
    }
    zeroize::bytes(&mut sigma);
}

/// Algorithm 14, K-PKE.Encrypt.
fn pke_encrypt(
    ek: &[u8; ENCAPSULATION_KEY_LEN],
    m: &[u8; 32],
    r: &[u8; 32],
) -> [u8; CIPHERTEXT_LEN] {
    let mut t = [Poly::ZERO; K];
    for (i, poly) in t.iter_mut().enumerate() {
        *poly = byte_decode12(&ek[i * POLY_BYTES..(i + 1) * POLY_BYTES]);
    }
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&ek[K * POLY_BYTES..]);
    let a_transpose = matrix(&rho, true);

    let mut nonce = 0u8;
    let mut y = [Poly::ZERO; K];
    for poly in &mut y {
        *poly = sample_cbd2(r, nonce);
        nonce += 1;
        ntt(poly);
    }
    let mut e1 = [Poly::ZERO; K];
    for poly in &mut e1 {
        *poly = sample_cbd2(r, nonce);
        nonce += 1;
    }
    let mut e2 = sample_cbd2(r, nonce);

    let mut ciphertext = [0u8; CIPHERTEXT_LEN];
    for i in 0..K {
        let mut u = Poly::ZERO;
        for j in 0..K {
            multiply_ntts_accumulate(&mut u, &a_transpose[i][j], &y[j]);
        }
        ntt_inverse(&mut u);
        poly_add(&mut u, &e1[i]);
        let compressed = compress_poly(&u, DU);
        byte_encode(
            &compressed,
            DU,
            &mut ciphertext[i * 32 * DU..(i + 1) * 32 * DU],
        );
        u.wipe();
    }
    let mut v = Poly::ZERO;
    for j in 0..K {
        multiply_ntts_accumulate(&mut v, &t[j], &y[j]);
    }
    ntt_inverse(&mut v);
    poly_add(&mut v, &e2);
    let mut mu = decompress_poly(&byte_decode_raw(m, 1), 1);
    poly_add(&mut v, &mu);
    let compressed = compress_poly(&v, DV);
    byte_encode(&compressed, DV, &mut ciphertext[K * 32 * DU..]);

    for poly in y.iter_mut().chain(e1.iter_mut()) {
        poly.wipe();
    }
    e2.wipe();
    v.wipe();
    mu.wipe();
    ciphertext
}

/// Algorithm 15, K-PKE.Decrypt.
fn pke_decrypt(dk_pke: &[u8], ciphertext: &[u8; CIPHERTEXT_LEN], m: &mut [u8; 32]) {
    let mut w = decompress_poly(&byte_decode_raw(&ciphertext[K * 32 * DU..], DV), DV);
    let mut product = Poly::ZERO;
    for i in 0..K {
        let mut u = decompress_poly(
            &byte_decode_raw(&ciphertext[i * 32 * DU..(i + 1) * 32 * DU], DU),
            DU,
        );
        ntt(&mut u);
        let mut s = byte_decode12(&dk_pke[i * POLY_BYTES..(i + 1) * POLY_BYTES]);
        multiply_ntts_accumulate(&mut product, &s, &u);
        s.wipe();
    }
    ntt_inverse(&mut product);
    for (x, &y) in w.0.iter_mut().zip(&product.0) {
        *x = sub(*x, y);
    }
    let mut bits = compress_poly(&w, 1);
    byte_encode(&bits, 1, m);
    w.wipe();
    product.wipe();
    bits.wipe();
}

/// An ML-KEM-768 encapsulation key that passed the modulus check.
#[derive(Clone)]
pub struct EncapsulationKey([u8; ENCAPSULATION_KEY_LEN]);

impl fmt::Debug for EncapsulationKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("mlkem768::EncapsulationKey")
    }
}

impl EncapsulationKey {
    /// Loads a key, running the FIPS 203 §7.2 modulus check: every 12-bit coefficient is
    /// below q, so re-encoding gives the same bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let bytes: [u8; ENCAPSULATION_KEY_LEN] = bytes
            .try_into()
            .map_err(|_| Error::InvalidEncapsulationKey)?;
        for i in 0..K {
            let poly = byte_decode_raw(&bytes[i * POLY_BYTES..(i + 1) * POLY_BYTES], 12);
            // Public data: a short-circuiting check is fine.
            if poly
                .0
                .iter()
                .any(|&coefficient| u32::from(coefficient) >= Q)
            {
                return Err(Error::InvalidEncapsulationKey);
            }
        }
        Ok(Self(bytes))
    }

    /// The key bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; ENCAPSULATION_KEY_LEN] {
        &self.0
    }

    /// Algorithm 17, ML-KEM.Encaps_internal, with the 32 random bytes `m` from the caller's
    /// CSPRNG: the ciphertext and the shared secret.
    #[must_use]
    pub fn encapsulate(&self, m: &[u8; MESSAGE_LEN]) -> ([u8; CIPHERTEXT_LEN], SharedSecret) {
        let mut shared = SharedSecret([0; SHARED_SECRET_LEN]);
        let mut r = [0u8; 32];
        g(&[m, &h(&self.0)], &mut shared.0, &mut r);
        let ciphertext = pke_encrypt(&self.0, m, &r);
        zeroize::bytes(&mut r);
        (ciphertext, shared)
    }
}

/// An ML-KEM-768 decapsulation key `dk_pke || ek || H(ek) || z`.
pub struct DecapsulationKey([u8; DECAPSULATION_KEY_LEN]);

impl fmt::Debug for DecapsulationKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("mlkem768::DecapsulationKey(<redacted>)")
    }
}

impl Drop for DecapsulationKey {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}

const EK_OFFSET: usize = POLY_BYTES * K;
const HASH_OFFSET: usize = EK_OFFSET + ENCAPSULATION_KEY_LEN;
const Z_OFFSET: usize = HASH_OFFSET + 32;

impl DecapsulationKey {
    /// Loads a key, running the FIPS 203 §7.3 hash check: `H(ek)` stored in the key matches
    /// its encapsulation key.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let bytes: &[u8; DECAPSULATION_KEY_LEN] = bytes
            .try_into()
            .map_err(|_| Error::InvalidDecapsulationKey)?;
        let hash = h(&bytes[EK_OFFSET..HASH_OFFSET]);
        if !crate::constant_time_eq(&hash, &bytes[HASH_OFFSET..Z_OFFSET]) {
            return Err(Error::InvalidDecapsulationKey);
        }
        Ok(Self(*bytes))
    }

    /// The key bytes (secret).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; DECAPSULATION_KEY_LEN] {
        &self.0
    }

    /// The matching encapsulation key.
    #[must_use]
    pub fn encapsulation_key(&self) -> EncapsulationKey {
        let mut ek = [0u8; ENCAPSULATION_KEY_LEN];
        ek.copy_from_slice(&self.0[EK_OFFSET..HASH_OFFSET]);
        EncapsulationKey(ek)
    }

    /// Algorithm 18, ML-KEM.Decaps_internal: the shared secret, or the implicit-rejection
    /// value `J(z || c)` for a ciphertext that does not re-encrypt to itself.
    pub fn decapsulate(&self, ciphertext: &[u8]) -> Result<SharedSecret, Error> {
        let ciphertext: &[u8; CIPHERTEXT_LEN] = ciphertext
            .try_into()
            .map_err(|_| Error::InvalidCiphertext)?;
        let dk_pke = &self.0[..EK_OFFSET];
        let mut ek = [0u8; ENCAPSULATION_KEY_LEN];
        ek.copy_from_slice(&self.0[EK_OFFSET..HASH_OFFSET]);
        let hash = &self.0[HASH_OFFSET..Z_OFFSET];
        let z = &self.0[Z_OFFSET..];

        let mut m = [0u8; 32];
        pke_decrypt(dk_pke, ciphertext, &mut m);
        let mut shared = SharedSecret([0; SHARED_SECRET_LEN]);
        let mut r = [0u8; 32];
        g(&[&m, hash], &mut shared.0, &mut r);
        let mut rejection = [0u8; 32];
        let mut j = Shake256::new();
        j.absorb(z);
        j.absorb(ciphertext);
        j.squeeze(&mut rejection);
        let reencrypted = pke_encrypt(&ek, &m, &r);
        let equal = ciphertext
            .iter()
            .zip(&reencrypted)
            .fold(0u8, |diff, (a, b)| diff | (a ^ b));
        // mask = 0xff when the ciphertexts differ.
        let differ = core::hint::black_box(((u16::from(equal) + 0xff) >> 8) as u8);
        let mask = 0u8.wrapping_sub(differ);
        for (k, rejected) in shared.0.iter_mut().zip(&rejection) {
            *k = (*k & !mask) | (rejected & mask);
        }
        zeroize::bytes(&mut m);
        zeroize::bytes(&mut r);
        zeroize::bytes(&mut rejection);
        Ok(shared)
    }
}

/// Algorithm 16, ML-KEM.KeyGen_internal from the 64-byte seed `d || z` (both from the
/// caller's CSPRNG): the decapsulation key and its encapsulation key.
#[must_use]
pub fn generate(seed: &[u8; KEY_SEED_LEN]) -> (DecapsulationKey, EncapsulationKey) {
    let mut d = [0u8; 32];
    d.copy_from_slice(&seed[..32]);
    let mut ek = [0u8; ENCAPSULATION_KEY_LEN];
    let mut key = DecapsulationKey([0u8; DECAPSULATION_KEY_LEN]);
    let dk = &mut key.0;
    pke_keygen(&d, &mut ek, &mut dk[..EK_OFFSET]);
    dk[EK_OFFSET..HASH_OFFSET].copy_from_slice(&ek);
    dk[HASH_OFFSET..Z_OFFSET].copy_from_slice(&h(&ek));
    dk[Z_OFFSET..].copy_from_slice(&seed[32..]);
    zeroize::bytes(&mut d);
    (key, EncapsulationKey(ek))
}

/// A 32-byte ML-KEM shared secret, wiped on drop.
pub struct SharedSecret([u8; SHARED_SECRET_LEN]);

impl SharedSecret {
    /// The secret bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; SHARED_SECRET_LEN] {
        &self.0
    }
}

impl fmt::Debug for SharedSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("mlkem768::SharedSecret(<redacted>)")
    }
}

impl Drop for SharedSecret {
    fn drop(&mut self) {
        zeroize::bytes(&mut self.0);
    }
}
