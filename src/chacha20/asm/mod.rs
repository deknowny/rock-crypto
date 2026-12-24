//! Architecture-specific ChaCha20 backend boundary.

#[macro_use]
mod vertical;

#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_64;

#[cfg(all(target_arch = "aarch64", target_pointer_width = "64"))]
pub(super) use aarch64::fused::xor_and_authenticate;
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
pub(super) use x86_64::wide::xor_and_authenticate;

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn block(
    key: &[u8; super::KEY_LEN],
    counter: u32,
    nonce: &[u8; super::NONCE_LEN],
) -> [u8; super::BLOCK_LEN] {
    aarch64::block(key, counter, nonce)
}

/// XORs four keystream blocks into `blocks`.
#[inline]
pub(super) fn xor_four(
    key: &[u8; super::KEY_LEN],
    nonce: &[u8; super::NONCE_LEN],
    counter: u32,
    blocks: &mut [u8; 4 * super::BLOCK_LEN],
) {
    #[cfg(target_arch = "aarch64")]
    aarch64::xor_four(key, nonce, counter, blocks);
    #[cfg(target_arch = "x86_64")]
    x86_64::xor_four(key, nonce, counter, blocks);
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn apply_keystream(
    key: &[u8; super::KEY_LEN],
    nonce: &[u8; super::NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    aarch64::apply_keystream(key, nonce, counter, buffer);
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn apply_keystream(
    key: &[u8; super::KEY_LEN],
    nonce: &[u8; super::NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    x86_64::apply_keystream(key, nonce, counter, buffer);
}

#[cfg(all(test, target_arch = "aarch64"))]
#[inline]
pub(super) fn apply_keystream_xor8_for_tests(
    key: &[u8; super::KEY_LEN],
    nonce: &[u8; super::NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    aarch64::apply_keystream_xor8_for_tests(key, nonce, counter, buffer);
}

#[cfg(all(test, target_arch = "x86_64"))]
#[inline]
pub(super) fn apply_keystream_xor4_for_tests(
    key: &[u8; super::KEY_LEN],
    nonce: &[u8; super::NONCE_LEN],
    counter: u32,
    buffer: &mut [u8],
) {
    x86_64::apply_keystream_xor4_for_tests(key, nonce, counter, buffer);
}
