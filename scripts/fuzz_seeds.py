"""Writes the starting inputs of the fuzz targets, most of them from the Wycheproof files.

usage: fuzz_seeds.py WYCHEPROOF_FOLDER FUZZ_FOLDER
"""

import hashlib
import json
import pathlib
import sys


def cases(folder, name):
    for group in json.loads((folder / name).read_text())["testGroups"]:
        for case in group["tests"]:
            yield group, case


def main():
    source, target = map(pathlib.Path, sys.argv[1:])
    seeds = {
        "signatures": [b"\0", b"\0\xff\0", b"\2", b"\2\0\0\1"],
        "keys": [],
        "aead": [],
        "streams": [],
    }
    key = bytes(range(1, 33))
    # One length for every kernel and every kind of rest.
    for length in (0, 1, 16, 63, 64, 255, 256, 511, 512, 1024, 1300, 4999):
        size = length.to_bytes(2, "little")
        for kind in range(4):
            seeds["aead"].append(bytes([kind]) + size + bytes([20, 1, 9, 0]) + key)
        for kind in (*range(15), 150, 151, 180, 212, 220, 221):
            seeds["streams"].append(bytes([kind]) + size + bytes([3]) + key + bytes([1, 64, 201]))
    for _, case in cases(source, "ecdsa_secp256r1_sha256_test.json"):
        seeds["signatures"].append(b"\1" + bytes.fromhex(case["sig"]))
    for kind, curve in enumerate(["secp256r1", "secp384r1"]):
        for _, case in cases(source, f"ecdh_{curve}_ecpoint_test.json"):
            seeds["keys"].append(bytes([kind]) + bytes.fromhex(case["public"]))
    for group, _ in cases(source, "rsa_signature_2048_sha256_test.json"):
        modulus = bytes.fromhex(group["publicKey"]["modulus"]).lstrip(b"\0")
        seeds["keys"].append(b"\2" + modulus + b"\1\0\1")
    for _, case in cases(source, "mlkem_768_encaps_test.json"):
        seeds["keys"].append(b"\3" + bytes.fromhex(case["ek"]))
    seeds["keys"].append(b"\4" + bytes(1088))
    for group, case in cases(source, "ed25519_test.json"):
        parts = group["publicKey"]["pk"] + case["sig"] + case["msg"]
        seeds["keys"].append(b"\5" + bytes.fromhex(parts))
    for group, case in cases(source, "mldsa_65_verify_test.json"):
        seeds["keys"].append(b"\6" + bytes.fromhex(group["publicKey"] + case["sig"]))
    for name, inputs in seeds.items():
        folder = target / "corpus" / name
        folder.mkdir(parents=True, exist_ok=True)
        for data in set(inputs):
            (folder / hashlib.sha256(data).hexdigest()[:16]).write_bytes(data)
        print(name, len(set(inputs)))


main()
