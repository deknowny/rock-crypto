//! AArch64 ChaCha20 block backend.
//!
//! The hot block transform is implemented in the `.s` files as naked functions, whose names are
//! mangled: two versions of this crate can be linked into one program.
//! Rust owns the public API, counter checks, streaming, tail handling, and
//! key zeroization; assembly receives only valid pointers to one output block,
//! the 32-byte key, the public block counter, and the 12-byte nonce.

pub(crate) mod lanes;

use core::arch::naked_asm;

use crate::chacha20::{BLOCK_LEN, KEY_LEN, NONCE_LEN, portable};

pub(super) fn block(key: &[u8; KEY_LEN], counter: u32, nonce: &[u8; NONCE_LEN]) -> [u8; BLOCK_LEN] {
    let mut out = [0u8; BLOCK_LEN];

    // SAFETY: `out`, `key`, and `nonce` are valid non-null references with the
    // exact lengths required by the assembly ABI. The assembly function writes
    // exactly one 64-byte block to `out`, reads exactly 32 key bytes and 12
    // nonce bytes, and does not retain pointers after returning.
    unsafe {
        block_kernel(out.as_mut_ptr(), key.as_ptr(), counter, nonce.as_ptr());
    }

    out
}

pub(super) fn apply_keystream(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    mut counter: u32,
    mut buffer: &mut [u8],
) {
    if buffer.len() >= lanes::xar::GROUP_LEN && crate::cpu::sve2() {
        let (groups, rest) = buffer.as_chunks_mut::<{ lanes::xar::GROUP_LEN }>();
        // SAFETY: SVE2 was checked above.
        unsafe { lanes::xar::groups(key, nonce, counter, groups) };
        counter = counter.wrapping_add((groups.as_flattened().len() / BLOCK_LEN) as u32);
        buffer = rest;
    }

    let full_blocks = buffer.len() / BLOCK_LEN;
    let mut groups8 = full_blocks / 8;
    let trailing_blocks = full_blocks % 8;
    let xor8_tail1 = usize::from(groups8 != 0 && trailing_blocks == 1);
    if groups8 != 0 && matches!(trailing_blocks, 2 | 3 | 6 | 7) {
        // A greedy 8-block split can strand 2, 3, 6, or 7 blocks on slower
        // tails. Giving one 512-byte group back to the 5/4-block tiler often
        // lets the asm backend consume those blocks as `5+5`, `5+5+4`, or
        // `5+5+5` instead. One-block tails are handled inside `xor8`, following
        // the same single-frame tail idea used by AWS-LC. The branch is only
        // on public message length.
        groups8 -= 1;
    }
    if groups8 != 0 {
        // SAFETY: `buffer` covers at least `groups8 * 512` bytes and the
        // assembly only mutates those complete 8-block groups.
        unsafe {
            xor8_kernel(
                buffer.as_mut_ptr(),
                key.as_ptr(),
                counter,
                nonce.as_ptr(),
                groups8,
                xor8_tail1,
            );
        }
    }

    let processed_blocks = groups8 * 8 + xor8_tail1;
    let buffer = &mut buffer[processed_blocks * BLOCK_LEN..];
    let counter = counter.wrapping_add(processed_blocks as u32);
    let mut full_blocks = buffer.len() / BLOCK_LEN;
    let groups6 = usize::from(full_blocks % 5 == 1 && full_blocks >= 11);
    if groups6 != 0 {
        // SAFETY: the remainder covers at least one complete 6-block group.
        // This path is intentionally used only as a tail smoother; the mixed
        // 6+2 `xor8` kernel remains faster for long streams.
        unsafe {
            xor6_kernel(
                buffer.as_mut_ptr(),
                key.as_ptr(),
                counter,
                nonce.as_ptr(),
                groups6,
            );
        }
        full_blocks -= 6;
    }

    let processed_blocks = groups6 * 6;
    let buffer = &mut buffer[processed_blocks * BLOCK_LEN..];
    let counter = counter.wrapping_add(processed_blocks as u32);
    let mut groups5 = full_blocks / 5;
    let groups4 = match full_blocks % 5 {
        0 => 0,
        3 if groups5 >= 1 => {
            groups5 -= 1;
            2
        }
        4 => 1,
        _ => 0,
    };

    if groups5 != 0 {
        // SAFETY: `buffer` covers at least `groups5 * 320` bytes, and the
        // caller has already checked that the 32-bit ChaCha20 counter range is
        // sufficient. The assembly only mutates those complete 5-block groups.
        unsafe {
            xor5_kernel(
                buffer.as_mut_ptr(),
                key.as_ptr(),
                counter,
                nonce.as_ptr(),
                groups5,
            );
        }
    }

    let processed_blocks = groups5 * 5;
    let processed_bytes = processed_blocks * BLOCK_LEN;
    let remainder = &mut buffer[processed_bytes..];
    if groups4 != 0 {
        // SAFETY: the remainder slice covers at least `groups4 * 256` bytes,
        // starting at the already-advanced public counter.
        unsafe {
            xor4_kernel(
                remainder.as_mut_ptr(),
                key.as_ptr(),
                counter.wrapping_add(processed_blocks as u32),
                nonce.as_ptr(),
                groups4,
            );
        }
    }

    let processed_blocks = processed_blocks + groups4 * 4;
    let tail = &mut buffer[processed_blocks * BLOCK_LEN..];
    let counter = counter.wrapping_add(processed_blocks as u32);
    if tail.len() > BLOCK_LEN {
        // Four blocks at once cost no more than two of scalar code.
        let mut keystream = [0u8; 4 * BLOCK_LEN];
        xor_four(key, nonce, counter, &mut keystream);
        xor_bytes(tail, &keystream);
        crate::zeroize::bytes(&mut keystream);
    } else if !tail.is_empty() {
        let mut keystream = portable::block(key, counter, nonce);
        xor_bytes(tail, &keystream);
        crate::zeroize::bytes(&mut keystream);
    }
}

fn xor_bytes(bytes: &mut [u8], keystream: &[u8]) {
    for (byte, &key_byte) in bytes.iter_mut().zip(keystream) {
        *byte ^= key_byte;
    }
}

/// XORs four keystream blocks into `blocks`. The counter may wrap: the caller does not use the
/// blocks after that.
pub(super) fn xor_four(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    blocks: &mut [u8; 4 * BLOCK_LEN],
) {
    // SAFETY: `blocks` is one complete group, and the other pointers are valid references.
    unsafe {
        xor4_kernel(
            blocks.as_mut_ptr(),
            key.as_ptr(),
            counter,
            nonce.as_ptr(),
            1,
        );
    }
}

#[cfg(test)]
pub(super) fn apply_keystream_xor8_for_tests(
    key: &[u8; KEY_LEN],
    nonce: &[u8; NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    let groups8 = buffer.len() / (8 * BLOCK_LEN);
    if groups8 != 0 {
        // SAFETY: the test-only direct entry receives the same valid
        // references as production asm and only processes complete 8-block
        // groups.
        unsafe {
            xor8_kernel(
                buffer.as_mut_ptr(),
                key.as_ptr(),
                counter,
                nonce.as_ptr(),
                groups8,
                0,
            );
        }
    }

    let processed_blocks = groups8 * 8;
    for (block_index, chunk) in buffer[processed_blocks * BLOCK_LEN..]
        .chunks_mut(BLOCK_LEN)
        .enumerate()
    {
        let counter = counter.wrapping_add((processed_blocks + block_index) as u32);
        let mut keystream = portable::block(key, counter, nonce);
        for (byte, &key_byte) in chunk.iter_mut().zip(keystream.iter()) {
            *byte ^= key_byte;
        }
        crate::zeroize::bytes(&mut keystream);
    }
}

/// The body of a kernel. The macros are assembler-global, so each function removes them again.
macro_rules! kernel {
    ($file:literal) => {
        naked_asm!(
            concat!(
                include_str!("macros.s"),
                include_str!($file),
                include_str!("purge.s")
            ),
            options(raw)
        )
    };
}

/// # Safety
///
/// The pointers must be valid for the lengths given in `block.s`.
#[unsafe(naked)]
unsafe extern "C" fn block_kernel(out: *mut u8, key: *const u8, counter: u32, nonce: *const u8) {
    kernel!("block.s")
}

/// # Safety
///
/// The pointers must be valid for the lengths given in `xor4.s`.
#[unsafe(naked)]
unsafe extern "C" fn xor4_kernel(
    buffer: *mut u8,
    key: *const u8,
    counter: u32,
    nonce: *const u8,
    groups: usize,
) {
    kernel!("xor4.s")
}

/// # Safety
///
/// The pointers must be valid for the lengths given in `xor5.s`.
#[unsafe(naked)]
unsafe extern "C" fn xor5_kernel(
    buffer: *mut u8,
    key: *const u8,
    counter: u32,
    nonce: *const u8,
    groups: usize,
) {
    kernel!("xor5.s")
}

/// # Safety
///
/// The pointers must be valid for the lengths given in `xor6.s`.
#[unsafe(naked)]
unsafe extern "C" fn xor6_kernel(
    buffer: *mut u8,
    key: *const u8,
    counter: u32,
    nonce: *const u8,
    groups: usize,
) {
    kernel!("xor6.s")
}

/// # Safety
///
/// The pointers must be valid for the lengths given in `xor8.s`.
#[unsafe(naked)]
unsafe extern "C" fn xor8_kernel(
    buffer: *mut u8,
    key: *const u8,
    counter: u32,
    nonce: *const u8,
    groups: usize,
    tail1: usize,
) {
    kernel!("xor8.s")
}
