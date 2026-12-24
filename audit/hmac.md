# HMAC and HKDF audit notes

Covers `src/hmac/` and `src/hkdf/`.

## Construction

- `hmac::Key<H>` precomputes the inner and outer hash states after absorbing
  `K ^ ipad` / `K ^ opad` (RFC 2104). The raw key is never stored; the
  zero-padded key block is wiped with `zeroize::bytes` before `Key::new`
  returns. Keys longer than `H::BLOCK_LEN` are hashed first; the branch is on
  the public key length only.
- `hmac::verify` recomputes the full tag and compares with
  `crate::constant_time_eq` (OR-accumulated XOR over every byte). A tag whose
  length differs from `H::OUTPUT_LEN` is rejected before comparison: tag
  length is public protocol data, and accepting truncated tags silently would
  weaken the MAC to whatever length an attacker supplies.
- `hkdf::Prk<H>` wraps an `hmac::Key<H>`; `expand` checks
  `L <= 255 * HashLen` before writing any output and returns the typed
  `OutputTooLong { requested, max }`. Intermediate `T(i)` blocks live in a
  local buffer that is wiped, and in `hmac::Tag` (`hash::Digest`, wiped on
  drop).

## Zeroization

Hash contexts (`Sha256`, `Engine512`) wipe chaining values and buffered input
on drop; `Digest` wipes its buffer. The usual caveats from `src/zeroize`
apply: register copies, moves in the caller, and caller-owned key bytes are not
covered. `Key::new`, `sign`, `Context::finish` and the HKDF functions also
overwrite the stack they used; `Context::update`, `Context::with_key` and
`Key::clone` do not. Moving a context into `finish` may leave a copy of the
hash states in the caller's frame; `sign` does not. `ct-check`
(`residue`) looks there for the key, also combined with the pads, but not for
the hash states.

## Tests

- RFC 4231 cases 1-7 for SHA-256/384/512 (`tests/data/rfc4231_hmac_tests.txt`);
  case 5 (128-bit truncation) checks the prefix and that full-length verify of
  the truncated tag fails.
- ring `hmac_tests.txt` (NIST key-length classes, OpenSSL regressions).
- ring::hmac oracle with key lengths straddling 64/128-byte block boundaries,
  random streamed partitions, and cross-verification both ways.
- Negative: every single-bit tag flip, changed message, changed key,
  truncated/extended/empty tags.
- HKDF: RFC 5869 A.1-A.3 plus ring variants, ring::hkdf oracle for all three
  hashes with split `info`, the exact 255*HashLen limit (accepted, equal to
  ring) and limit+1 (typed error, buffer untouched, ring also refuses).

## Constant time

`examples/tag_compare_dudect.rs` times `hmac::verify` with an invalid tag that
differs in the first byte vs the last byte. See `audit/aead.md` for the
recorded run (both harnesses are in the same example).
