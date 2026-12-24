//! Temporary: candidates for the kernels, side by side.
#![allow(missing_docs, dead_code)]

use crate::chacha20;
use crate::poly1305::{Limbs, Mac, Words};
use crate::zeroize;

pub type Crypt = fn(&[u8; 32], &[u8; 12], &[u8], &mut [u8], &[u8; 16]) -> [u8; 16];

pub struct Variant {
    pub name: &'static str,
    pub seal: Crypt,
    pub open: Crypt,
}

trait Kernel {
    const LEN: usize;
    fn two(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 4], out: &mut [u8; 256]) {
        Self::four(key, nonce, counters, out);
    }
    fn four(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 4], out: &mut [u8; 256]);
    fn first(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 8], out: &mut [u8; 512]);
    fn groups<M: Mac, const OPEN: bool>(
        key: &[u8; 32],
        nonce: &[u8; 12],
        counter: u32,
        before: &[u8],
        body: &mut [u8],
        mac: &mut M,
    ) -> usize;
}

macro_rules! kernel {
    ($name:ident, $module:ident, $four:path, $lag:literal) => {
        struct $name;
        impl Kernel for $name {
            const LEN: usize = lanes::$module::GROUP_LEN;
            fn four(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 4], out: &mut [u8; 256]) {
                // SAFETY: the lab runs on CPUs with the features.
                unsafe { $four(key, nonce, counters, out) }
            }
            fn first(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 8], out: &mut [u8; 512]) {
                let counters = counters.first_chunk().unwrap();
                // SAFETY: as above.
                unsafe {
                    lanes::$module::some_blocks(
                        key,
                        nonce,
                        counters,
                        out.first_chunk_mut().unwrap(),
                    )
                }
            }
            fn groups<M: Mac, const OPEN: bool>(
                key: &[u8; 32],
                nonce: &[u8; 12],
                counter: u32,
                before: &[u8],
                body: &mut [u8],
                mac: &mut M,
            ) -> usize {
                let groups = body.as_chunks_mut().0;
                // SAFETY: as above.
                unsafe {
                    lanes::$module::groups::<M, OPEN, $lag>(
                        key, nonce, counter, before, groups, mac,
                    )
                }
            }
        }
    };
}

fn absorb<M: Mac>(mac: &mut M, bytes: &[u8]) {
    let (pairs, rest) = bytes.as_chunks::<32>();
    for pair in pairs {
        mac.pair(pair);
    }
    let (block, rest) = rest.as_chunks::<16>();
    for block in block {
        mac.number(u128::from_le_bytes(*block));
    }
    if !rest.is_empty() {
        mac.number(partial(rest));
    }
}

/// Fewer than 16 bytes as a number, by overlapping loads.
fn partial(bytes: &[u8]) -> u128 {
    let len = bytes.len();
    if let (Some(low), Some(high)) = (bytes.first_chunk(), bytes.last_chunk()) {
        let high = u128::from(u64::from_le_bytes(*high));
        return u128::from(u64::from_le_bytes(*low)) | high << (8 * (len - 8));
    }
    if let (Some(low), Some(high)) = (bytes.first_chunk(), bytes.last_chunk()) {
        let high = u64::from(u32::from_le_bytes(*high));
        return u128::from(u64::from(u32::from_le_bytes(*low)) | high << (8 * (len - 4)));
    }
    let mut number = 0;
    for &byte in bytes.iter().rev() {
        number = number << 8 | u128::from(byte);
    }
    number
}

fn xor(bytes: &mut [u8], keystream: &[u8]) {
    for (byte, &key_byte) in bytes.iter_mut().zip(keystream) {
        *byte ^= key_byte;
    }
}

fn entry<K: Kernel, M: Mac, const OPEN: bool>(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &[u8; 16],
) -> [u8; 16] {
    if in_out.len() <= 192 {
        let _clear = zeroize::ClearStack::<{ super::SHORT_WORK_STACK }>;
        return crypt::<K, M, OPEN>(key, nonce, aad, in_out, tag);
    }
    let _clear = zeroize::ClearStack::<3072>;
    crypt::<K, M, OPEN>(key, nonce, aad, in_out, tag)
}

#[inline(never)]
fn crypt<K: Kernel, M: Mac, const OPEN: bool>(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &[u8; 16],
) -> [u8; 16] {
    let len = in_out.len();
    let lanes = K::LEN / 64;
    let blocks = len / 64;
    let start_blocks = blocks % lanes;
    let used = 1 + start_blocks + usize::from(!len.is_multiple_of(64));
    let mut counters = [0u32; 8];
    for (index, counter) in counters.iter_mut().enumerate() {
        *counter = if index <= start_blocks {
            index as u32
        } else {
            (blocks + index - start_blocks) as u32
        };
    }
    let mut first = [0u8; 512];
    let four = counters.first_chunk().unwrap();
    if used <= 2 {
        K::two(key, nonce, four, first.first_chunk_mut().unwrap());
    } else if used <= 4 {
        K::four(key, nonce, four, first.first_chunk_mut().unwrap());
    } else {
        K::first(key, nonce, &counters, &mut first);
    }
    if used > lanes {
        let last = chacha20::one_block(key, blocks as u32 + 1, nonce);
        // `used` is `lanes + 1`: the buffer has room unless the kernel is for eight blocks.
        if let Some(place) = first.get_mut(64 * lanes..64 * lanes + 64) {
            place.copy_from_slice(&last);
        } else {
            return crypt_tail::<K, M, OPEN>(key, nonce, aad, in_out, tag, &first, &last);
        }
    }
    finish_with::<K, M, OPEN>(
        key,
        nonce,
        aad,
        in_out,
        tag,
        &first,
        &first[64 * (1 + start_blocks)..],
    )
}

#[inline(never)]
fn crypt_tail<K: Kernel, M: Mac, const OPEN: bool>(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &[u8; 16],
    first: &[u8; 512],
    last: &[u8; 64],
) -> [u8; 16] {
    finish_with::<K, M, OPEN>(key, nonce, aad, in_out, tag, first, last)
}

#[inline(always)]
fn finish_with<K: Kernel, M: Mac, const OPEN: bool>(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    in_out: &mut [u8],
    tag: &[u8; 16],
    first: &[u8; 512],
    end_stream: &[u8],
) -> [u8; 16] {
    let len = in_out.len();
    let whole = len / 64 * 64;
    let start_len = whole % K::LEN;
    let mut mac = M::new(first.first_chunk().unwrap());
    absorb(&mut mac, aad);
    let lengths = aad.len() as u128 | (len as u128) << 64;
    let counter = 1 + (start_len / 64) as u32;
    let (body, end) = in_out.split_at_mut(whole);
    if OPEN {
        let (start, groups) = body.split_at_mut(start_len);
        absorb(&mut mac, start);
        if !groups.is_empty() {
            K::groups::<M, true>(key, nonce, counter, &[], groups, &mut mac);
        }
        absorb(&mut mac, end);
        mac.number(lengths);
        let expected = mac.finish();
        if !crate::constant_time_eq(&expected, tag) {
            in_out.fill(0);
            return expected;
        }
        xor(start, &first[64..]);
        xor(end, end_stream);
        return expected;
    }
    let (start, groups) = body.split_at_mut(start_len);
    xor(start, &first[64..]);
    xor(end, end_stream);
    let mut absorbed = 0;
    if !groups.is_empty() {
        absorbed = K::groups::<M, false>(key, nonce, counter, start, groups, &mut mac);
    }
    absorb(&mut mac, &body[absorbed..]);
    absorb(&mut mac, end);
    mac.number(lengths);
    mac.finish()
}

/// Absorbs nothing, to time the cipher alone.
#[derive(Clone, Copy)]
struct Nothing;
impl Mac for Nothing {
    #[inline(always)]
    fn new(_: &[u8; 32]) -> Self {
        Self
    }
    #[inline(always)]
    fn pair(&mut self, _: &[u8; 32]) {}
    #[inline(always)]
    fn number(&mut self, _: u128) {}
    fn finish(self) -> [u8; 16] {
        [0; 16]
    }
}

/// Encrypts nothing, to time the tag alone.
struct Silent;
impl Kernel for Silent {
    const LEN: usize = 512;
    fn four(_: &[u8; 32], _: &[u8; 12], _: &[u32; 4], _: &mut [u8; 256]) {}
    fn first(_: &[u8; 32], _: &[u8; 12], _: &[u32; 8], _: &mut [u8; 512]) {}
    fn groups<M: Mac, const OPEN: bool>(
        _: &[u8; 32],
        _: &[u8; 12],
        _: u32,
        _: &[u8],
        body: &mut [u8],
        mac: &mut M,
    ) -> usize {
        let mut live = *mac;
        absorb(&mut live, body);
        *mac = live;
        body.len()
    }
}

macro_rules! variant {
    ($name:literal, $kernel:ident, $mac:ident) => {
        Variant {
            name: $name,
            seal: entry::<$kernel, $mac, false>,
            open: entry::<$kernel, $mac, true>,
        }
    };
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::*;
    use crate::chacha20::asm::aarch64::lanes;

    kernel!(Four, four, lanes::four::some_blocks, 1);
    kernel!(FourLate, four, lanes::four::some_blocks, 2);
    kernel!(Five, five, lanes::four::some_blocks, 1);
    kernel!(Six, six, lanes::four::some_blocks, 1);
    kernel!(Eight, eight, lanes::four::some_blocks, 1);

    kernel!(Xar, xar, lanes::xar::some_blocks, 1);

    /// Five, with two blocks in general registers for one block of message.
    struct Scalar;
    impl Kernel for Scalar {
        const LEN: usize = 320;
        fn two(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 4], out: &mut [u8; 256]) {
            // SAFETY: NEON is a part of the target.
            unsafe {
                lanes::two::some_blocks(
                    key,
                    nonce,
                    counters.first_chunk().unwrap(),
                    out.first_chunk_mut().unwrap(),
                )
            }
        }
        fn four(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 4], out: &mut [u8; 256]) {
            Five::four(key, nonce, counters, out)
        }
        fn first(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 8], out: &mut [u8; 512]) {
            Five::first(key, nonce, counters, out)
        }
        fn groups<M: Mac, const OPEN: bool>(
            key: &[u8; 32],
            nonce: &[u8; 12],
            counter: u32,
            before: &[u8],
            body: &mut [u8],
            mac: &mut M,
        ) -> usize {
            Five::groups::<M, OPEN>(key, nonce, counter, before, body, mac)
        }
    }

    pub static VARIANTS: &[Variant] = &[
        variant!("only limbs", Silent, Limbs),
        variant!("only words", Silent, Words),
        variant!("only sve2", Xar, Nothing),
        variant!("sve2 limbs", Xar, Limbs),
        variant!("sve2 words", Xar, Words),
        variant!("only four", Four, Nothing),
        variant!("only five", Five, Nothing),
        variant!("only eight", Eight, Nothing),
        variant!("four limbs", Four, Limbs),
        variant!("four words", Four, Words),
        variant!("four words late", FourLate, Words),
        variant!("five limbs", Five, Limbs),
        variant!("five words", Five, Words),
        variant!("five words scalar", Scalar, Words),
        variant!("six words", Six, Words),
        variant!("eight limbs", Eight, Limbs),
        variant!("eight words", Eight, Words),
    ];
}

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::*;
    use crate::chacha20::asm::x86_64::lanes;

    kernel!(Avx2, avx2, lanes::avx2::four_blocks, 1);
    kernel!(Avx2Asm, avx2_asm, lanes::avx2::four_blocks, 1);
    kernel!(Avx2Late, avx2, lanes::avx2::four_blocks, 2);
    kernel!(Vl, avx512vl, lanes::avx512vl::four_blocks, 1);

    /// Sixteen blocks, then eight.
    struct Zmm;
    impl Kernel for Zmm {
        const LEN: usize = 512;
        fn four(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 4], out: &mut [u8; 256]) {
            Vl::four(key, nonce, counters, out)
        }
        fn first(key: &[u8; 32], nonce: &[u8; 12], counters: &[u32; 8], out: &mut [u8; 512]) {
            Vl::first(key, nonce, counters, out)
        }
        fn groups<M: Mac, const OPEN: bool>(
            key: &[u8; 32],
            nonce: &[u8; 12],
            counter: u32,
            before: &[u8],
            body: &mut [u8],
            mac: &mut M,
        ) -> usize {
            let (large, small) = body.as_chunks_mut::<1024>();
            let mut absorbed = 0;
            let mut before = before;
            if !large.is_empty() {
                // SAFETY: the lab runs on CPUs with the features.
                absorbed = unsafe {
                    lanes::avx512::groups::<M, OPEN, 1>(key, nonce, counter, before, large, mac)
                };
                before = if OPEN { &[] } else { &large[large.len() - 1] };
            }
            if !small.is_empty() {
                let counter = counter.wrapping_add(16 * large.len() as u32);
                absorbed += Vl::groups::<M, OPEN>(key, nonce, counter, before, small, mac);
            }
            absorbed
        }
    }

    pub static VARIANTS: &[Variant] = &[
        variant!("only limbs", Silent, Limbs),
        variant!("only words", Silent, Words),
        variant!("only avx2", Avx2, Nothing),
        variant!("only avx2 asm", Avx2Asm, Nothing),
        variant!("avx2 asm limbs", Avx2Asm, Limbs),
        variant!("avx2 asm words", Avx2Asm, Words),
        variant!("only avx512vl", Vl, Nothing),
        variant!("only avx512", Zmm, Nothing),
        variant!("avx2 limbs", Avx2, Limbs),
        variant!("avx2 words", Avx2, Words),
        variant!("avx2 words late", Avx2Late, Words),
        variant!("avx512vl limbs", Vl, Limbs),
        variant!("avx512vl words", Vl, Words),
        variant!("avx512 limbs", Zmm, Limbs),
        variant!("avx512 words", Zmm, Words),
    ];
}

pub use arch::VARIANTS;
