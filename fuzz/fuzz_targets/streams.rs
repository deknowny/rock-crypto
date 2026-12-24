//! Everything that takes a message in pieces: hashes, MACs and stream ciphers, cut at any places,
//! against the portable backend, which gets the whole message at once.
#![no_main]

use libfuzzer_sys::fuzz_target;

/// The pieces of `data`: the lengths come from `cuts`, and the rest is the last piece.
fn pieces<'a>(cuts: &[u8], mut data: &'a [u8]) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    for &cut in cuts {
        // Short pieces, and now and then one of several blocks.
        let len = match usize::from(cut) {
            long @ 200.. => (long - 199) * 16,
            short => short,
        };
        let (piece, rest) = data.split_at(len.min(data.len()));
        out.push(piece);
        data = rest;
    }
    out.push(data);
    out
}

fn hashes(kind: u8, cuts: &[u8], key: &[u8; 32], data: &[u8]) {
    macro_rules! hash {
        ($module:ident, $name:ident, $finish:ident) => {{
            let mut ours = rock::$module::$name::new();
            for piece in pieces(cuts, data) {
                ours.update(piece);
            }
            let mut whole = rock_portable::$module::$name::new();
            whole.update(data);
            assert_eq!(ours.$finish(), whole.$finish());
        }};
    }
    macro_rules! hmac {
        ($module:ident, $name:ident) => {{
            type Ours = rock::hmac::Key<rock::$module::$name>;
            type Whole = rock_portable::hmac::Key<rock_portable::$module::$name>;
            let mut ours = rock::hmac::Context::with_key(&Ours::new(key));
            for piece in pieces(cuts, data) {
                ours.update(piece);
            }
            let whole = rock_portable::hmac::sign(&Whole::new(key), data);
            assert_eq!(ours.finish().as_bytes(), whole.as_bytes());
        }};
    }
    macro_rules! shake {
        ($name:ident) => {{
            let mut ours = rock::sha3::$name::new();
            for piece in pieces(cuts, data) {
                ours.absorb(piece);
            }
            // The output in the same pieces, in the opposite order.
            let mut out = vec![0; data.len()];
            let mut rest = &mut out[..];
            for piece in pieces(cuts, data).iter().rev() {
                let (now, later) = rest.split_at_mut(piece.len());
                ours.squeeze(now);
                rest = later;
            }
            let mut expected = vec![0; data.len()];
            let mut whole = rock_portable::sha3::$name::new();
            whole.absorb(data);
            whole.squeeze(&mut expected);
            assert_eq!(out, expected);
        }};
    }
    macro_rules! blake3 {
        ($new:ident $(, $argument:expr)?) => {{
            let mut ours = rock::blake3::Blake3::$new($($argument)?);
            for piece in pieces(cuts, data) {
                ours.update(piece);
            }
            let mut whole = rock_portable::blake3::Blake3::$new($($argument)?);
            whole.update(data);
            assert_eq!(ours.finish(), whole.finish());
        }};
    }
    match kind % 15 {
        0 => hash!(sha1, Sha1, finalize),
        1 => hash!(sha2, Sha256, finish),
        2 => hash!(sha2, Sha384, finish),
        3 => hash!(sha2, Sha512, finish),
        4 => hash!(sha3, Sha3_256, finish),
        5 => hash!(sha3, Sha3_512, finish),
        6 => hash!(md5, Md5, finish),
        7 => hmac!(sha2, Sha256),
        8 => hmac!(sha2, Sha512),
        9 => {
            let mut ours = rock::sha1::HmacSha1::new(key);
            for piece in pieces(cuts, data) {
                ours.update(piece);
            }
            let whole = rock_portable::sha1::hmac_sha1(key, data);
            assert_eq!(ours.finalize(), whole);
        }
        10 => shake!(Shake128),
        11 => shake!(Shake256),
        12 => blake3!(new),
        13 => blake3!(new_keyed, key),
        _ => {
            let mut ours = rock::poly1305::Context::new(*key);
            for piece in pieces(cuts, data) {
                ours.update(piece);
            }
            let whole = rock_portable::poly1305::sign(*key, data);
            assert_eq!(ours.finish().as_bytes(), whole.as_bytes());
        }
    }
}

/// CTR in pieces from any offset, with jumps between them. The expected keystream is made block by
/// block from the definition, not by the other CTR.
fn ctr(cuts: &[u8], key: &[u8; 32], iv: &[u8; 16], offset: u64, data: &[u8]) {
    let cipher = rock::aes::Aes256::new(key);
    let reference = rock_portable::aes::Aes256::new(key);
    let mut stream = rock::aes::modes::Ctr::new(&cipher, iv);
    let mut position = 0u64;
    for (index, piece) in pieces(cuts, data).into_iter().enumerate() {
        // Every third piece is somewhere else: far ahead, or back near the start.
        match index % 6 {
            1 => position = offset,
            4 => position = offset % 100,
            _ => {}
        }
        if index % 3 == 1 {
            stream.seek(position);
        }
        assert_eq!(stream.position(), position);
        let mut ours = piece.to_vec();
        stream.apply_keystream(&mut ours);
        let mut expected = piece.to_vec();
        let mut block = [0; 16];
        for (at, byte) in expected.iter_mut().enumerate() {
            // The position itself is modulo 2^64, but a running stream carries into the next
            // block all the same.
            let place = u128::from(position) + at as u128;
            if at == 0 || place % 16 == 0 {
                block = u128::from_be_bytes(*iv)
                    .wrapping_add(place / 16)
                    .to_be_bytes();
                reference.encrypt_block(&mut block);
            }
            *byte ^= block[(place % 16) as usize];
        }
        assert_eq!(ours, expected, "from {position}");
        let Some(next) = position.checked_add(piece.len() as u64) else {
            return;
        };
        position = next;
    }
}

/// The block modes in pieces of whole blocks, and IGE with the hash in the same pass.
fn blocks(cuts: &[u8], key: &[u8; 32], iv: &[u8; 32], prefix: &[u8], data: &[u8]) {
    use rock::aes::modes;
    use rock_portable::aes::modes as portable;
    let cipher = rock::aes::Aes256::new(key);
    let reference = rock_portable::aes::Aes256::new(key);
    let data = &data[..data.len() / 16 * 16];
    let short: [u8; 16] = iv[..16].try_into().unwrap();
    let in_pieces = |data: &mut [u8], run: &mut dyn FnMut(&mut [u8])| {
        let mut rest = data;
        for &cut in cuts {
            let len = (usize::from(cut) * 16).min(rest.len());
            let (now, later) = rest.split_at_mut(len);
            run(now);
            rest = later;
        }
        run(rest);
    };
    for decrypt in [false, true] {
        let (mut ours, mut expected) = (data.to_vec(), data.to_vec());
        let (mut chain, mut whole) = (short, short);
        if decrypt {
            in_pieces(&mut ours, &mut |piece| {
                modes::cbc_decrypt(&cipher, &mut chain, piece).unwrap();
            });
            portable::cbc_decrypt(&reference, &mut whole, &mut expected).unwrap();
        } else {
            in_pieces(&mut ours, &mut |piece| {
                modes::cbc_encrypt(&cipher, &mut chain, piece).unwrap();
            });
            portable::cbc_encrypt(&reference, &mut whole, &mut expected).unwrap();
        }
        assert_eq!((&ours, chain), (&expected, whole));
    }
    let (mut ours, mut expected) = (data.to_vec(), data.to_vec());
    modes::ige_encrypt(&cipher, iv, &mut ours).unwrap();
    portable::ige_encrypt(&reference, iv, &mut expected).unwrap();
    assert_eq!(ours, expected);
    let (mut ours, mut expected) = (data.to_vec(), data.to_vec());
    let mut hash = rock::sha2::Sha256::new();
    hash.update(prefix);
    modes::ige_decrypt_sha256(&cipher, iv, &mut ours, &mut hash).unwrap();
    portable::ige_decrypt(&reference, iv, &mut expected).unwrap();
    assert_eq!(ours, expected);
    let hashed = [prefix, &expected].concat();
    assert_eq!(hash.finish(), rock_portable::sha2::sha256(&hashed));
}

fn chacha20(key: &[u8; 32], nonce: &[u8; 12], counter: u32, data: &[u8]) {
    let mut ours = data.to_vec();
    let done = rock::chacha20::apply_keystream(*key, *nonce, counter, &mut ours);
    let mut expected = data.to_vec();
    for (index, chunk) in expected.chunks_mut(64).enumerate() {
        let Some(counter) = counter.checked_add(index as u32) else {
            // Refused as a whole, before anything is encrypted.
            assert!(done.is_err());
            assert_eq!(ours, data);
            return;
        };
        let block = rock_portable::chacha20::keystream_block(*key, counter, *nonce);
        for (byte, mask) in chunk.iter_mut().zip(block) {
            *byte ^= mask;
        }
    }
    assert!(done.is_ok());
    assert_eq!(ours, expected);
}

fuzz_target!(|data: &[u8]| {
    let Some((&[kind, low, high, count], data)) = data.split_first_chunk::<4>() else {
        return;
    };
    let Some((seed, data)) = data.split_first_chunk::<32>() else {
        return;
    };
    let (cuts, data) = data.split_at(usize::from(count % 32).min(data.len()));
    // The bytes are repeated, so that a short input makes a long message.
    let len = usize::from(u16::from_le_bytes([low, high])) % 6000;
    let message: Vec<u8> = seed.iter().chain(data).cycle().take(len).copied().collect();
    let mut iv = *seed;
    iv.reverse();
    let word = u64::from_le_bytes(seed[..8].try_into().unwrap());
    match kind {
        0..150 => hashes(kind, cuts, seed, &message),
        150..180 => {
            // Close to the end of the offsets, or anywhere.
            let offset = if kind % 2 == 0 { word } else { !(word % 5000) };
            ctr(cuts, seed, iv[..16].try_into().unwrap(), offset, &message);
        }
        180..220 => blocks(
            cuts,
            seed,
            &iv,
            &iv[..usize::from(kind - 180) % 33],
            &message,
        ),
        _ => {
            let near_end = u32::MAX - word as u32 % 100;
            let counter = if kind % 2 == 0 { word as u32 } else { near_end };
            chacha20(seed, iv[..12].try_into().unwrap(), counter, &message);
        }
    }
});
