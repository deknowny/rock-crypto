#!/usr/bin/env python3
"""Runs the unit tests once with every ChaCha20 kernel that this machine has as the best one, see
src/cpu.rs, and asserts that these kernels and no others were tested.

    python3 -I scripts/kernels.py
"""
import os, pathlib, platform, subprocess, sys

FEATURES = pathlib.Path("/proc/cpuinfo").read_text().split()
# For each value of `rock_check_only_kernel`: the CPU features that it needs, and what the test
# `kernels_under_test` has to find, the kernel that is used and all that are compared.
if platform.machine() == "x86_64":
    KERNELS = {
        "scalar": ([], "scalar of scalar"),
        "avx2": (["avx2", "bmi2"], "avx2 of scalar avx2"),
        "avx512vl": (["avx2", "bmi2", "avx512f", "avx512vl"], "avx512vl of scalar avx2 avx512vl"),
    }
else:
    KERNELS = {
        "neon5": ([], "neon5 of scalar neon4 neon5 neon8"),
        "neon8": ([], "neon8 of scalar neon4 neon5 neon8"),
        "sve2": (["sve2"], "sve2 of scalar neon4 neon5 neon8 sve2"),
    }

summary = []
failed = False
for name, (needed, expected) in KERNELS.items():
    if not set(needed) <= set(FEATURES):
        summary.append(f"{name}: NOT TESTED, this CPU has only some of {' '.join(needed)}")
        print(f"::warning::{summary[-1]}", flush=True)
        continue
    print(f"== {name}", flush=True)
    flags = os.environ.get("RUSTFLAGS", "") + f' --cfg rock_check_only_kernel="{name}"'
    env = os.environ | {"RUSTFLAGS": flags.strip(), "ROCK_EXPECTED_KERNELS": expected}
    test = ["cargo", "test", "--locked", "--lib"]
    # By itself first: its output shows the kernels, and a wrong name of the test must not pass.
    shown = subprocess.run([*test, "kernels_under_test", "--", "--nocapture"], env=env, stdout=subprocess.PIPE, text=True)
    print(shown.stdout, flush=True)
    good = shown.returncode == 0 and f"kernels under test: {expected}" in shown.stdout
    good = good and subprocess.run(test, env=env).returncode == 0
    summary.append(f"{name}: {'passed' if good else 'FAILED'}, {expected}")
    failed = failed or not good
print("\n".join(["== summary", *summary]))
sys.exit(failed)
