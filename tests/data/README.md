# Test vector data

Files in this directory are third-party test vectors used by unit tests
(`crate::test_util::read_data`). They are data only; no code is copied. Each
file keeps the licence of its source listed below; the crate's own
MIT OR Apache-2.0 licence does not apply to them.

| File | Source | Licence |
| --- | --- | --- |
| `SHA256ShortMsg.rsp`, `SHA256LongMsg.rsp`, `SHA384ShortMsg.rsp`, `SHA384LongMsg.rsp`, `SHA512ShortMsg.rsp`, `SHA512LongMsg.rsp` | NIST CAVP SHAVS byte-oriented vectors, as vendored by ring at `cavp/third_party/NIST/SHAVS/` (ring commit `2723abbca9e83347d82b056d5b239c6604f786df`) | US Government work (public domain) |
| `SHA256Monte.rsp`, `SHA384Monte.rsp`, `SHA512Monte.rsp` | NIST CAVP SHAVS Monte Carlo vectors for byte-oriented implementations (CAVS 11.1), from [`shabytetestvectors.zip`](https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Algorithm-Validation-Program/documents/shs/shabytetestvectors.zip), fetched 2026-12-26 | US Government work (public domain) |
| `digest_tests.txt`, `hmac_tests.txt`, `hkdf_tests.txt`, `aead_chacha20_poly1305_tests.txt` | ring `tests/` at the same commit (contents originate from FIPS 180, NIST, RFC 5869, RFC 8439, BoringSSL) | ISC-style ring/BoringSSL licence, see `RING-LICENSE` |
| `rfc8439_tests.txt` | Extracted from RFC 8439 §2.3.2 to §2.8.2 and appendix A (<https://www.rfc-editor.org/rfc/rfc8439.txt>) and from draft-irtf-cfrg-xchacha-03 §2.2.1 and appendix A (<https://www.ietf.org/archive/id/draft-irtf-cfrg-xchacha-03.txt>), fetched 2026-12-24; checked with Python integers | IETF Trust (code components under the Simplified BSD licence) |
| `poly1305_regression_tests.txt` | Two Poly1305 regression vectors from the tests of BoringSSL and OpenSSL, moved here from the unit tests of this crate (commit `f7890ef`); checked with Python integers | Apache-2.0, see `RING-LICENSE-BoringSSL` |
| `rfc4231_hmac_tests.txt` | Extracted from RFC 4231 §4 (<https://www.rfc-editor.org/rfc/rfc4231.txt>); HMAC-SHA-224 lines omitted | IETF Trust (code components under the Simplified BSD licence) |
| `wycheproof_chacha20_poly1305_test.json` | C2SP/wycheproof `testvectors_v1/chacha20_poly1305_test.json`, fetched 2026-12-13 from `main` | Apache-2.0, see `WYCHEPROOF-LICENSE` |
| `ed25519_tests.txt`, `ed25519_verify_tests.txt` | ring `tests/` at commit `2723abbca9e83347d82b056d5b239c6604f786df` (djb's Ed25519 `sign.input`, RFC 8032 §7.1, BoringSSL malleability cases) | ISC-style ring/BoringSSL licence, see `RING-LICENSE`; `sign.input` is public domain |
| `wycheproof_x25519_test.json`, `wycheproof_ed25519_test.json` | C2SP/wycheproof `testvectors_v1/x25519_test.json` and `ed25519_test.json`, fetched 2026-12-13 from `main` | Apache-2.0, see `WYCHEPROOF-LICENSE` |
| `curve25519_field_tests.txt`, `curve25519_scalar_tests.txt` | Generated in this repository by `scripts/gen_curve25519_field_vectors.py` and `scripts/gen_curve25519_scalar_vectors.py` (Python big integers) | MIT (this crate) |
| `agreement_tests.txt`, `ecdsa_verify_fixed_tests.txt`, `ecdsa_verify_asn1_tests.txt` | ring `tests/` at commit `2723abbca9e83347d82b056d5b239c6604f786df` (RFC 5903, NIST CAVP KAS ECC CDH primitive and KAS validity vectors, NIST/Maxwell ECDSA cases); X25519 records in `agreement_tests.txt` are skipped by the NIST tests | ISC-style ring/BoringSSL licence, see `RING-LICENSE`; NIST vectors are US Government work |
| `ecdh_secp256r1_ecpoint_test.json`, `ecdh_secp384r1_ecpoint_test.json`, `ecdsa_secp256r1_sha256_test.json`, `ecdsa_secp256r1_sha256_p1363_test.json`, `ecdsa_secp384r1_sha384_test.json`, `ecdsa_secp384r1_sha384_p1363_test.json` | C2SP/wycheproof `testvectors_v1/`, fetched 2026-12-13 from `main` | Apache-2.0, see `WYCHEPROOF-LICENSE` |
| `rfc6979_ecdsa_tests.txt` | RFC 6979 Appendix A.2.5 and A.2.6, SHA-256 and SHA-384 cases (transcribed; checked with Python big integers) | IETF Trust (code components under the Simplified BSD licence) |
| `nist_field_tests.txt`, `nist_point_tests.txt` | Generated in this repository by `scripts/gen_nist_vectors.py` (Python big integers) | MIT (this crate) |
| `SHA1ShortMsg.rsp`, `SHA1LongMsg.rsp` | NIST CAVP SHAVS byte-oriented SHA-1 vectors (CAVS 11.0), as vendored by ring at `cavp/third_party/NIST/SHAVS/` (pinned commit) | US Government work (public domain) |
| `mlkem768_acvp.txt` | NIST ACVP-Server `gen-val/json-files/ML-KEM-keyGen-FIPS203` and `ML-KEM-encapDecap-FIPS203` `internalProjection.json` (master, fetched 2026-12-15), ML-KEM-768 groups only, converted by `scripts/acvp_mlkem_to_txt.py` | US Government work (public domain) |
| `blake3_test_vectors.json` | BLAKE3-team/BLAKE3 `test_vectors/test_vectors.json`, fetched 2026-12-23 from `master` | CC0-1.0, or Apache-2.0 at the user's choice |
| `wycheproof_mldsa_65_verify_test.json` | C2SP/wycheproof `testvectors_v1/mldsa_65_verify_test.json`, fetched 2026-12-23 from `main` | Apache-2.0, see `WYCHEPROOF-LICENSE` |
