//! GHASH on `PCLMULQDQ` (with `SSSE3` for the byte reversal).
//!
//! Same algorithm as the AArch64 backend (`aarch64.rs`): POLYVAL domain, eight
//! Karatsuba products summed per reduction, two Montgomery folds. A [`Key`]
//! exists only after `crate::cpu::aes_clmul()` confirmed `aes`, `pclmulqdq`
//! and `ssse3`, which is the safety argument for every `unsafe` call.
//! Constant time: `PCLMULQDQ` has data-independent latency on every
//! implementation that has it; no secret-dependent branches or addresses.
//! See `audit/aead.md`.

use core::arch::x86_64::{
    __m128i, _mm_clmulepi64_si128, _mm_loadu_si128, _mm_set_epi8, _mm_set_epi64x,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_slli_si128, _mm_srli_si128,
    _mm_storeu_si128, _mm_xor_si128,
};

use crate::zeroize;

const WIDTH: usize = 8;
const FOLD: i64 = 0xc200_0000_0000_0000_u64 as i64;

/// Powers `H^1..H^8` of the POLYVAL key, little-endian bytes. Wiped on drop.
#[derive(Clone)]
pub(crate) struct Key {
    powers: [[u8; 16]; WIDTH],
}

impl Key {
    /// Precomputes the powers, or returns `None` without `PCLMULQDQ`/`SSSE3`.
    pub(crate) fn new(h: &[u8; 16]) -> Option<Self> {
        if !crate::cpu::aes_clmul() {
            return None;
        }
        let mut h1 = super::polyval_key(h).to_le_bytes();
        let mut powers = [[0u8; 16]; WIDTH];
        // SAFETY: the required features were confirmed above.
        unsafe { compute_powers(&h1, &mut powers) };
        zeroize::bytes(&mut h1);
        Some(Self { powers })
    }

    pub(crate) fn blocks(&self, y: &mut [u8; 16], blocks: &[[u8; 16]]) {
        // SAFETY: a `Key` exists only after the feature check in `new`.
        unsafe { update(&self.powers, y, blocks) }
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        zeroize::bytes(self.powers.as_flattened_mut());
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn load(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: `bytes` is a valid 16-byte reference; unaligned load.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn store(bytes: &mut [u8; 16], value: __m128i) {
    // SAFETY: `bytes` is a valid, writable 16-byte reference; unaligned store.
    unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), value) }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn reverse(value: __m128i) -> __m128i {
    _mm_shuffle_epi8(
        value,
        _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    )
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn swap(value: __m128i) -> __m128i {
    _mm_shuffle_epi32::<0x4e>(value)
}

struct Acc {
    lo: __m128i,
    mid: __m128i,
    hi: __m128i,
}

impl Acc {
    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    fn new() -> Self {
        Self {
            lo: _mm_setzero_si128(),
            mid: _mm_setzero_si128(),
            hi: _mm_setzero_si128(),
        }
    }

    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    fn mul_add(&mut self, x: __m128i, h: __m128i, h_fold: __m128i) {
        self.lo = _mm_xor_si128(self.lo, _mm_clmulepi64_si128::<0x00>(x, h));
        self.hi = _mm_xor_si128(self.hi, _mm_clmulepi64_si128::<0x11>(x, h));
        self.mid = _mm_xor_si128(
            self.mid,
            _mm_clmulepi64_si128::<0x00>(_mm_xor_si128(x, swap(x)), h_fold),
        );
    }

    #[inline]
    #[target_feature(enable = "pclmulqdq,ssse3")]
    fn reduce(self) -> __m128i {
        let mid = _mm_xor_si128(self.mid, _mm_xor_si128(self.lo, self.hi));
        let low = _mm_xor_si128(self.lo, _mm_slli_si128::<8>(mid));
        let high = _mm_xor_si128(self.hi, _mm_srli_si128::<8>(mid));
        let fold = _mm_set_epi64x(0, FOLD);
        let u = _mm_xor_si128(swap(low), _mm_clmulepi64_si128::<0x00>(low, fold));
        let v = _mm_xor_si128(swap(u), _mm_clmulepi64_si128::<0x00>(u, fold));
        _mm_xor_si128(v, high)
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn fold_key(h: __m128i) -> __m128i {
    _mm_xor_si128(h, swap(h))
}

#[inline]
#[target_feature(enable = "pclmulqdq,ssse3")]
fn dot(a: __m128i, b: __m128i) -> __m128i {
    let mut acc = Acc::new();
    acc.mul_add(a, b, fold_key(b));
    acc.reduce()
}

#[target_feature(enable = "pclmulqdq,ssse3")]
fn compute_powers(h1: &[u8; 16], powers: &mut [[u8; 16]; WIDTH]) {
    let h = load(h1);
    let mut power = h;
    store(&mut powers[0], h);
    for slot in powers.iter_mut().skip(1) {
        power = dot(power, h);
        store(slot, power);
    }
}

#[target_feature(enable = "pclmulqdq,ssse3")]
fn update(powers: &[[u8; 16]; WIDTH], y_bytes: &mut [u8; 16], blocks: &[[u8; 16]]) {
    let h: [__m128i; WIDTH] = core::array::from_fn(|index| load(&powers[index]));
    let h_fold: [__m128i; WIDTH] = core::array::from_fn(|index| fold_key(h[index]));
    let mut y = reverse(load(y_bytes));

    let (groups, rest) = blocks.as_chunks::<WIDTH>();
    for group in groups {
        let mut acc = Acc::new();
        for (index, block) in group.iter().enumerate() {
            let mut x = reverse(load(block));
            if index == 0 {
                x = _mm_xor_si128(x, y);
            }
            acc.mul_add(x, h[WIDTH - 1 - index], h_fold[WIDTH - 1 - index]);
        }
        y = acc.reduce();
    }
    if !rest.is_empty() {
        let count = rest.len();
        let mut acc = Acc::new();
        for (index, block) in rest.iter().enumerate() {
            let mut x = reverse(load(block));
            if index == 0 {
                x = _mm_xor_si128(x, y);
            }
            acc.mul_add(x, h[count - 1 - index], h_fold[count - 1 - index]);
        }
        y = acc.reduce();
    }
    store(y_bytes, reverse(y));
}
