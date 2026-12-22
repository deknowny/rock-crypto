use super::*;

#[test]
fn constant_time_eq_handles_equal_and_different_inputs() {
    // Equal-length comparisons must scan every byte. Length mismatch may return
    // early because protocol lengths are public in this crate.
    let equal_left = b"fixed-size-auth-tag";
    let equal_right = b"fixed-size-auth-tag";
    let different = b"fixed-size-auth-tah";

    assert!(constant_time_eq(equal_left, equal_right));
    assert!(!constant_time_eq(equal_left, different));
    assert!(!constant_time_eq(equal_left, b"short"));
}

#[test]
fn ring_aead_round_trip_oracle_is_available() {
    // Keep the `ring` dev dependency exercised so primitive-specific
    // compatibility tests can rely on it as an available reference oracle.
    use ring::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};

    let key_bytes = [7u8; 32];
    let nonce_bytes = [3u8; 12];
    let aad = Aad::from(b"rock-aead-test");
    let mut buffer = b"plaintext payload".to_vec();

    let unbound_key = UnboundKey::new(&AES_256_GCM, &key_bytes).expect("valid AES-256 key");
    let key = LessSafeKey::new(unbound_key);
    key.seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce_bytes), aad, &mut buffer)
        .expect("ring seal succeeds");

    let unbound_key = UnboundKey::new(&AES_256_GCM, &key_bytes).expect("valid AES-256 key");
    let key = LessSafeKey::new(unbound_key);
    let plaintext = key
        .open_in_place(
            Nonce::assume_unique_for_key(nonce_bytes),
            Aad::from(b"rock-aead-test"),
            &mut buffer,
        )
        .expect("ring open succeeds");

    assert_eq!(plaintext, b"plaintext payload");
}
