#!/usr/bin/env python3
"""Runs the unit tests once with every ChaCha20 kernel that this machine has as the best one, see
src/cpu.rs, and asserts that these kernels and no others were tested. On x86_64 also those of AES-GCM
with every width of registers, see `Key::empty` in src/aead/aes_gcm/ghash/x86_64.rs.

    python3 -I scripts/kernels.py [NAME...]
"""
import os, pathlib, platform, subprocess, sys


def features():
    """What the CPU has, by the names of Linux; on macOS only the one that a kernel of ChaCha20 needs."""
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "hw.optional.arm.FEAT_SHA3"]
        shown = subprocess.run(command, capture_output=True, text=True).stdout
        return ["sha3"] if shown.strip() == "1" else []
    return pathlib.Path("/proc/cpuinfo").read_text().split()


FEATURES = features()
# For each value of `rock_check_only_kernel`: the CPU features that it needs, and what the test
# `kernels_under_test` has to find, the kernel that is used and all that are compared.
# For each value of `rock_gcm_width` the same with `gcm_width_under_test`.
if platform.machine() == "x86_64":
    KERNELS = {
        "scalar": ([], "scalar of scalar"),
        "avx2": (["avx2", "bmi1", "bmi2"], "avx2 of scalar avx2"),
        "avx512vl": (["avx2", "bmi1", "bmi2", "avx512f", "avx512vl"], "avx512vl of scalar avx2 avx512vl"),
    }
    WIDTHS = {
        "xmm": (["aes", "pclmulqdq", "ssse3"], "xmm"),
        "ymm": (["avx2", "vaes", "vpclmulqdq"], "ymm"),
    }
else:
    KERNELS = {
        "neon5": ([], "neon5 of scalar neon4 neon5 neon8"),
        "neon8": ([], "neon8 of scalar neon4 neon5 neon8"),
        "xar": (["sha3"], "xar of scalar neon4 neon5 neon8"),
        "sve2": (["sve2"], "sve2 of scalar neon4 neon5 neon8 sve2"),
    }
    WIDTHS = {}

names = sys.argv[1:] or [*KERNELS, *WIDTHS]
if unknown := [name for name in names if name not in KERNELS and name not in WIDTHS]:
    sys.exit(f"unknown: {' '.join(unknown)}")
summary = []
failed = False
for name in names:
    needed, expected = KERNELS.get(name) or WIDTHS[name]
    if name in KERNELS:
        cfg, variable, tests = "rock_check_only_kernel", "ROCK_EXPECTED_KERNELS", []
        first, line = "kernels_under_test", f"kernels under test: {expected}"
    else:
        cfg, variable, tests = "rock_gcm_width", "ROCK_EXPECTED_WIDTH", ["aes_gcm"]
        first, line = "gcm_width_under_test", f"AES-GCM width under test: {expected}"
    if not set(needed) <= set(FEATURES):
        summary.append(f"{name}: NOT TESTED, this CPU has only some of {' '.join(needed)}")
        print(f"::warning::{summary[-1]}", flush=True)
        continue
    print(f"== {name}", flush=True)
    flags = os.environ.get("RUSTFLAGS", "") + f' --cfg {cfg}="{name}"'
    env = os.environ | {"RUSTFLAGS": flags.strip(), variable: expected}
    test = ["cargo", "test", "--locked", "--lib"]
    # By itself first: its output shows the kernels, and a wrong name of the test must not pass.
    shown = subprocess.run([*test, first, "--", "--nocapture"], env=env, stdout=subprocess.PIPE, text=True)
    print(shown.stdout, flush=True)
    good = shown.returncode == 0 and line in shown.stdout
    good = good and subprocess.run([*test, *tests], env=env).returncode == 0
    summary.append(f"{name}: {'passed' if good else 'FAILED'}, {expected}")
    failed = failed or not good
print("\n".join(["== summary", *summary]))
sys.exit(failed)
