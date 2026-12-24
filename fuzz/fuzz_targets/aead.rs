//! Every AEAD: the backend of this CPU against the portable one, in one process.
//!
//! The input chooses the lengths, the place of the buffer and the bit to flip, and its bytes are
//! repeated up to the lengths, so that a short input reaches the kernels for long messages.
#![no_main]

use libfuzzer_sys::fuzz_target;

fn repeated(data: &[u8], from: usize, len: usize) -> Vec<u8> {
    if data.is_empty() {
        return vec![0; len];
    }
    data.iter()
        .cycle()
        .skip(from % data.len())
        .take(len)
        .copied()
        .collect()
}

fuzz_target!(|data: &[u8]| {
    let Some((&[kind, low, high, aad_len, place, bit_low, bit_high], data)) =
        data.split_first_chunk::<7>()
    else {
        return;
    };
    let len = usize::from(u16::from_le_bytes([low, high])) % 5000;
    let place = usize::from(place % 64);
    let key: [u8; 32] = repeated(data, 0, 32).try_into().unwrap();
    let nonce: [u8; 24] = repeated(data, 32, 24).try_into().unwrap();
    let short: [u8; 12] = nonce[..12].try_into().unwrap();
    let mut aad = repeated(data, 56, usize::from(aad_len));
    let message = repeated(data, 60, len);
    let bit = usize::from(u16::from_le_bytes([bit_low, bit_high])) % (8 * (len + 16 + aad.len()));

    macro_rules! check {
        ($module:ident, $key:ident, $bytes:expr, $nonce:expr, $portable_nonce:expr, $tag:expr, $portable_tag:expr) => {{
            let fast = rock::aead::$module::$key::new($bytes);
            let portable = rock_portable::aead::$module::$key::new($bytes);
            // The buffer starts at any distance from a cache line.
            let mut memory = vec![0xaa; place + len + 16];
            memory[place..place + len].copy_from_slice(&message);
            let sealed = &mut memory[place..place + len];
            let tag = fast.seal_in_place_detached($nonce, &aad, sealed).unwrap();
            let tag = *tag.as_bytes();
            let mut expected = message.clone();
            let expected_tag = portable
                .seal_in_place_detached($portable_nonce, &aad, &mut expected)
                .unwrap();
            assert_eq!(
                (&sealed[..], &tag),
                (&expected[..], expected_tag.as_bytes())
            );
            fast.open_in_place_detached($nonce, &aad, sealed, &$tag(tag))
                .unwrap();
            assert_eq!(sealed, message);
            // Nothing outside of the buffer has changed.
            assert!(memory[..place].iter().all(|&byte| byte == 0xaa));
            assert!(memory[place + len..].iter().all(|&byte| byte == 0xaa));

            let (mut ciphertext, mut bad_tag) = (expected, tag);
            let flip = 1 << (bit % 8);
            match bit / 8 {
                at if at < len => ciphertext[at] ^= flip,
                at if at < len + 16 => bad_tag[at - len] ^= flip,
                at => aad[at - len - 16] ^= flip,
            }
            let mut other = ciphertext.clone();
            let opened = fast.open_in_place_detached($nonce, &aad, &mut ciphertext, &$tag(bad_tag));
            assert!(opened.is_err());
            assert!(ciphertext.iter().all(|&byte| byte == 0));
            let opened = portable.open_in_place_detached(
                $portable_nonce,
                &aad,
                &mut other,
                &$portable_tag(bad_tag),
            );
            assert!(opened.is_err());
            assert!(other.iter().all(|&byte| byte == 0));
        }};
    }
    use rock::aead as ours;
    use rock_portable::aead as theirs;
    match kind % 4 {
        0 => check!(
            aes_gcm,
            Aes256Gcm,
            &key,
            &short,
            &short,
            ours::aes_gcm::Tag,
            theirs::aes_gcm::Tag
        ),
        1 => check!(
            aes_gcm,
            Aes128Gcm,
            key[..16].try_into().unwrap(),
            &short,
            &short,
            ours::aes_gcm::Tag,
            theirs::aes_gcm::Tag
        ),
        2 => check!(
            chacha20poly1305,
            Key,
            key,
            ours::chacha20poly1305::Nonce::new(short),
            theirs::chacha20poly1305::Nonce::new(short),
            ours::chacha20poly1305::Tag::new,
            theirs::chacha20poly1305::Tag::new
        ),
        _ => check!(
            xchacha20poly1305,
            Key,
            key,
            &nonce,
            &nonce,
            ours::chacha20poly1305::Tag::new,
            theirs::chacha20poly1305::Tag::new
        ),
    }
});
