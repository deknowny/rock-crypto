# SHA-1 Audit Notes

## Scope

`src/sha1` implements SHA-1 (FIPS 180-4) as a streaming hasher (`Sha1`) and a
one-shot `digest`, plus generic RFC 2104 HMAC over it (`HmacSha1`,
`hmac_sha1`). It exists only for legacy wire formats: MTProto auth-key ids,
the handshake `new_nonce`/`server_nonce` key derivation, MTProto 1.0
`msg_key`, and RSA_PAD. SHA-1 is collision-broken; the module docs say so and
no new construction should pick it.

## Backend

The compression function is selected per call from public CPU features: the
ARMv8 SHA-1 instructions (`armv8.rs`), the x86 SHA extensions (`shani.rs`), or
portable Rust. The kernels are written from the instruction definitions and keep
the four schedule vectors in registers. The portable compression stays the
oracle: `hardware_matches_portable_compression` compares both on random and
extreme states and blocks, and the NIST and ring tests run through the
dispatcher.

## Constant-Time Notes

The compression function uses only 32-bit add/rotate/xor/and/or/not. The
round-function selection branches on the public round index. `update` and
`finalize` branch only on the public buffered length and total length. There
are no tables.

## Zeroization

`Sha1` wipes its chaining state, partial block, and buffered length on drop
(`zeroize::u32s` was added for the state). The 16-word message schedule is
wiped at the end of each compression. `HmacSha1::new` wipes the padded key
block, the ipad/opad block, and the hashed key (for long keys); `finalize`
wipes the inner digest. The returned digest/tag is caller-owned. The usual
limits apply: register copies, spills and moved temporaries are not erased.

## Tests

- FIPS 180 worked examples (`abc`, the two-block 448-bit message, one million
  `a`) and the empty message.
- NIST CAVP SHAVS `SHA1ShortMsg.rsp` (65 records) and `SHA1LongMsg.rsp`
  (64 records), copied from `ring: cavp/third_party/NIST/SHAVS/` into
  `tests/data/` (see `tests/data/README.md`).
- Padding boundaries 55/56/57/63/64/65/119/120/127/128/129 against
  `ring::digest::SHA1_FOR_LEGACY_USE_ONLY`.
- ring oracle on 600 random lengths in `0..2000`, both one-shot and random
  update partitions; byte-at-a-time updates; clone-after-prefix.
- HMAC: RFC 2202 cases 1, 2, 3, 6, 7; ring
  `HMAC_SHA1_FOR_LEGACY_USE_ONLY` oracle on random keys of 0..150 bytes
  (both sides of the 64-byte block) with random chunking; verify rejects a
  flipped bit, a truncated tag, an empty tag, and the wrong key.
