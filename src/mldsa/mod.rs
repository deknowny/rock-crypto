//! ML-DSA-65 (FIPS 204) signature verification.
//!
//! Only verification is here, so every input is public: the key, the message, the context and
//! the signature. Nothing in this module needs constant time, and it makes no such promise.
//!
//! [`PublicKey::verify`] is `ML-DSA.Verify` (algorithm 3), the "pure" variant with a context
//! string; the pre-hash variant is not offered. The key and the signature are checked for their
//! exact lengths, the response for its norm, and the hint for its one allowed encoding
//! (algorithm 21), so a signature cannot be rewritten into another that also passes.

use core::fmt;

use crate::sha3::{Shake128, Shake256};

#[cfg(test)]
mod tests;

/// The modulus q = 2^23 - 2^13 + 1.
const Q: u32 = 8_380_417;
/// Coefficients per polynomial.
const N: usize = 256;
/// Rows of the matrix A.
const K: usize = 6;
/// Columns of the matrix A.
const L: usize = 5;
/// Bits dropped from t.
const D: u32 = 13;
/// Nonzero coefficients of the challenge.
const TAU: usize = 49;
/// The response is encoded as an offset from this.
const GAMMA1: u32 = 1 << 19;
/// Half the width of a high-bits step.
const GAMMA2: u32 = (Q - 1) / 32;
/// How many high-bits values there are.
const HIGH_VALUES: u32 = (Q - 1) / (2 * GAMMA2);
/// TAU times the largest secret coefficient (4).
const BETA: u32 = 196;
/// The most ones a hint may have.
const OMEGA: usize = 55;

/// Bytes of the challenge hash, lambda / 4.
const CHALLENGE_LEN: usize = 48;
/// Bytes of one polynomial of t1, 10 bits each.
const T1_BYTES: usize = 320;
/// Bytes of one polynomial of z, 20 bits each.
const Z_BYTES: usize = 640;
/// Bytes of one polynomial of w1, 4 bits each.
const W1_BYTES: usize = 128;

/// Length of a public key in bytes.
pub const PUBLIC_KEY_LEN: usize = 32 + K * T1_BYTES;
/// Length of a signature in bytes.
pub const SIGNATURE_LEN: usize = CHALLENGE_LEN + L * Z_BYTES + OMEGA + K;
/// The longest context string.
pub const MAX_CONTEXT_LEN: usize = 255;

/// Errors from loading a key and checking a signature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The public key is not [`PUBLIC_KEY_LEN`] bytes.
    InvalidPublicKey,
    /// The context string is longer than [`MAX_CONTEXT_LEN`] bytes.
    InvalidContext,
    /// The signature is malformed or was not made for this key, message and context.
    InvalidSignature,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidPublicKey => "not an ML-DSA-65 public key",
            Self::InvalidContext => "the ML-DSA context is longer than 255 bytes",
            Self::InvalidSignature => "the ML-DSA-65 signature does not match",
        })
    }
}

impl core::error::Error for Error {}

/// `a * b mod q`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "a remainder of q has 23 bits"
)]
const fn multiply(a: u32, b: u32) -> u32 {
    ((a as u64 * b as u64) % Q as u64) as u32
}

/// `a + b mod q` for reduced inputs.
const fn add(a: u32, b: u32) -> u32 {
    let sum = a + b;
    if sum >= Q { sum - Q } else { sum }
}

/// `a - b mod q` for reduced inputs.
const fn subtract(a: u32, b: u32) -> u32 {
    if a >= b { a - b } else { a + Q - b }
}

/// `1753^brv8(i) mod q` (FIPS 204, appendix B): 1753 is a 512th root of unity.
const ZETAS: [u32; N] = {
    let mut zetas = [0; N];
    let mut power = 1;
    let mut exponent = 0_u8;
    loop {
        zetas[exponent.reverse_bits() as usize] = power;
        if exponent == u8::MAX {
            break zetas;
        }
        power = multiply(power, 1753);
        exponent += 1;
    }
};

/// `256^-1 mod q`.
const INVERSE_OF_N: u32 = 8_347_681;
const _: () = assert!(multiply(INVERSE_OF_N, 256) == 1);

/// A polynomial, or its transform; coefficients are always below q.
#[derive(Clone, Copy)]
struct Poly([u32; N]);

impl Poly {
    const ZERO: Self = Self([0; N]);

    /// `NTT` (algorithm 41).
    fn transform(mut self) -> Self {
        let mut zeta = 0;
        let mut length = 128;
        while length >= 1 {
            for block in self.0.chunks_exact_mut(2 * length) {
                zeta += 1;
                let (low, high) = block.split_at_mut(length);
                for (a, b) in low.iter_mut().zip(high) {
                    let turned = multiply(ZETAS[zeta], *b);
                    *b = subtract(*a, turned);
                    *a = add(*a, turned);
                }
            }
            length /= 2;
        }
        self
    }

    /// `NTT^-1` (algorithm 42).
    fn restore(mut self) -> Self {
        let mut zeta = N;
        let mut length = 1;
        while length < N {
            for block in self.0.chunks_exact_mut(2 * length) {
                zeta -= 1;
                let (low, high) = block.split_at_mut(length);
                for (a, b) in low.iter_mut().zip(high) {
                    // Times minus zeta: the difference is taken the other way round.
                    let difference = subtract(*b, *a);
                    *a = add(*a, *b);
                    *b = multiply(ZETAS[zeta], difference);
                }
            }
            length *= 2;
        }
        for coefficient in &mut self.0 {
            *coefficient = multiply(*coefficient, INVERSE_OF_N);
        }
        self
    }

    /// Adds the product of two transforms.
    fn add_product(&mut self, a: &Self, b: &Self) {
        for ((sum, &a), &b) in self.0.iter_mut().zip(&a.0).zip(&b.0) {
            *sum = add(*sum, multiply(a, b));
        }
    }

    /// Takes the product of two transforms away.
    fn subtract_product(&mut self, a: &Self, b: &Self) {
        for ((sum, &a), &b) in self.0.iter_mut().zip(&a.0).zip(&b.0) {
            *sum = subtract(*sum, multiply(a, b));
        }
    }

    /// Entry (`row`, `column`) of A, already transformed: `RejNTTPoly` (algorithm 30) as
    /// `ExpandA` (algorithm 32) calls it. The seed takes the column first.
    fn of_matrix(rho: &[u8], row: u8, column: u8) -> Self {
        let mut stream = Shake128::new();
        stream.absorb(rho);
        stream.absorb(&[column, row]);
        let mut out = Self::ZERO;
        let mut filled = 0;
        // One block of SHAKE128, which is a whole number of 3-byte candidates.
        let mut block = [0; 168];
        while filled < N {
            stream.squeeze(&mut block);
            for bytes in block.as_chunks::<3>().0 {
                let candidate = u32::from_le_bytes([bytes[0], bytes[1], bytes[2] & 0x7f, 0]);
                if candidate < Q && filled < N {
                    out.0[filled] = candidate;
                    filled += 1;
                }
            }
        }
        out
    }

    /// `SampleInBall` (algorithm 29): TAU coefficients of 1 or -1, the rest zero.
    fn challenge(seed: &[u8]) -> Self {
        let mut stream = Shake256::new();
        stream.absorb(seed);
        let mut signs = [0; 8];
        stream.squeeze(&mut signs);
        let mut signs = u64::from_le_bytes(signs);
        let mut out = Self::ZERO;
        for last in N - TAU..N {
            let place = loop {
                let mut byte = [0];
                stream.squeeze(&mut byte);
                let place = usize::from(byte[0]);
                if place <= last {
                    break place;
                }
            };
            out.0[last] = out.0[place];
            out.0[place] = if signs & 1 == 0 { 1 } else { Q - 1 };
            signs >>= 1;
        }
        out
    }

    /// `t1 * 2^D` from its 10-bit encoding (`SimpleBitUnpack`, algorithm 18). Any bytes are
    /// valid: 1023 * 2^13 is below q.
    fn of_key(bytes: &[u8]) -> Self {
        let mut out = Self::ZERO;
        for (four, bytes) in out
            .0
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(bytes.as_chunks::<5>().0)
        {
            let bits =
                u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], 0, 0, 0]);
            for (index, coefficient) in four.iter_mut().enumerate() {
                *coefficient = low_bits(bits >> (10 * index), 10) << D;
            }
        }
        out
    }

    /// One polynomial of the response (`BitUnpack`, algorithm 19), if its norm is below
    /// `GAMMA1 - BETA`.
    fn of_response(bytes: &[u8]) -> Option<Self> {
        let mut out = Self::ZERO;
        for (two, bytes) in out
            .0
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(bytes.as_chunks::<5>().0)
        {
            let bits =
                u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], 0, 0, 0]);
            for (index, coefficient) in two.iter_mut().enumerate() {
                let encoded = low_bits(bits >> (20 * index), 20);
                if encoded.abs_diff(GAMMA1) >= GAMMA1 - BETA {
                    return None;
                }
                *coefficient = subtract(GAMMA1, encoded);
            }
        }
        Some(out)
    }
}

/// The lowest `count` bits.
#[allow(clippy::cast_possible_truncation, reason = "count is at most 20")]
const fn low_bits(bits: u64, count: u32) -> u32 {
    (bits & ((1 << count) - 1)) as u32
}

/// Which coefficients of w1 the signer moved by one.
type Hint = [[bool; N]; K];

/// `HintBitUnpack` (algorithm 21): the places of each row in rising order, then where each row
/// ends; what is left over is zero. Anything else is refused.
fn unpack_hint(bytes: &[u8]) -> Option<Hint> {
    let (places, ends) = bytes.split_at_checked(OMEGA)?;
    let mut hint = [[false; N]; K];
    let mut start = 0;
    for (row, &end) in hint.iter_mut().zip(ends) {
        let end = usize::from(end);
        // Also refuses an end before the start or past OMEGA.
        let places = places.get(start..end)?;
        if !places.is_sorted_by(|a, b| a < b) {
            return None;
        }
        for &place in places {
            row[usize::from(place)] = true;
        }
        start = end;
    }
    places[start..]
        .iter()
        .all(|&unused| unused == 0)
        .then_some(hint)
}

/// `UseHint` (algorithm 40): the high bits of `value`, moved to the neighbour if `hinted`.
fn high_bits(value: u32, hinted: bool) -> u32 {
    // Decompose (algorithm 36): value = high * 2 * GAMMA2 + low, -GAMMA2 < low <= GAMMA2.
    let step = 2 * GAMMA2;
    let nearest = (value + GAMMA2 - 1) / step;
    // The last step wraps to zero, and its low part is below zero.
    let (high, low_is_positive) = if nearest == HIGH_VALUES {
        (0, false)
    } else {
        (nearest, value > nearest * step)
    };
    match (hinted, low_is_positive) {
        (false, _) => high,
        (true, true) => (high + 1) % HIGH_VALUES,
        (true, false) => (high + HIGH_VALUES - 1) % HIGH_VALUES,
    }
}

/// An ML-DSA-65 public key.
///
/// Loading checks the length only: every string of that length is a key (FIPS 204, algorithm
/// 23). A key says nothing of whose it is; that is up to the caller.
#[derive(Clone, Eq, PartialEq)]
pub struct PublicKey([u8; PUBLIC_KEY_LEN]);

impl fmt::Debug for PublicKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("mldsa65::PublicKey")
    }
}

impl PublicKey {
    /// Loads a key.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidPublicKey`] unless `bytes` is [`PUBLIC_KEY_LEN`] long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        bytes
            .try_into()
            .map(Self)
            .map_err(|_| Error::InvalidPublicKey)
    }

    /// The key bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; PUBLIC_KEY_LEN] {
        &self.0
    }

    /// Checks that `signature` was made with this key over `message` and `context`. Most
    /// protocols leave the context empty.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidContext`] for a context over [`MAX_CONTEXT_LEN`] bytes;
    /// [`Error::InvalidSignature`] for everything else that does not verify.
    pub fn verify(&self, message: &[u8], context: &[u8], signature: &[u8]) -> Result<(), Error> {
        let context_len = u8::try_from(context.len()).map_err(|_| Error::InvalidContext)?;
        if signature.len() != SIGNATURE_LEN {
            return Err(Error::InvalidSignature);
        }
        let (seed, rest) = signature.split_at(CHALLENGE_LEN);
        let (response, hint) = rest.split_at(L * Z_BYTES);
        let hint = unpack_hint(hint).ok_or(Error::InvalidSignature)?;
        let mut z = [Poly::ZERO; L];
        for (z, bytes) in z.iter_mut().zip(response.as_chunks::<Z_BYTES>().0) {
            *z = Poly::of_response(bytes)
                .ok_or(Error::InvalidSignature)?
                .transform();
        }

        let mut digest = [0; 64];
        let mut hash = Shake256::new();
        hash.absorb(&self.0);
        hash.squeeze(&mut digest);
        hash = Shake256::new();
        hash.absorb(&digest);
        hash.absorb(&[0, context_len]);
        hash.absorb(context);
        hash.absorb(message);
        hash.squeeze(&mut digest);

        // The challenge that this response answers: the hash of the high bits of
        // A * z - c * t1 * 2^D, corrected by the hint.
        let mut expected = Shake256::new();
        expected.absorb(&digest);
        let challenge = Poly::challenge(seed).transform();
        let (rho, t1) = self.0.split_at(32);
        for ((row, t1), hint) in (0..).zip(t1.as_chunks::<T1_BYTES>().0).zip(&hint) {
            let mut w = Poly::ZERO;
            for (column, z) in (0..).zip(&z) {
                w.add_product(&Poly::of_matrix(rho, row, column), z);
            }
            w.subtract_product(&challenge, &Poly::of_key(t1).transform());
            expected.absorb(&encode_high_bits(&w.restore(), hint));
        }
        let mut found = [0; CHALLENGE_LEN];
        expected.squeeze(&mut found);
        if found == seed {
            Ok(())
        } else {
            Err(Error::InvalidSignature)
        }
    }
}

/// `w1Encode` (algorithm 28) of one row: 4 bits for each coefficient.
#[allow(clippy::cast_possible_truncation, reason = "high bits are below 16")]
fn encode_high_bits(w: &Poly, hint: &[bool; N]) -> [u8; W1_BYTES] {
    let mut out = [0; W1_BYTES];
    for (index, (&value, &hinted)) in w.0.iter().zip(hint).enumerate() {
        out[index / 2] |= (high_bits(value, hinted) as u8) << (4 * (index % 2));
    }
    out
}
