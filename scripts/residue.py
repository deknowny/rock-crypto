#!/usr/bin/env python3
"""Runs ct-check's `residue` for every compiler setting: which secrets an operation leaves on the stack
depends on what the compiler inlines and copies.

    python3 -I scripts/residue.py [SETTING...]

The builds run side by side, each in a target directory of its own and at most `BUILDS` at once, so
that a small machine has enough memory. The programs then run one after the other. All settings are
reported, also when one fails.
"""
import concurrent.futures, os, pathlib, subprocess, sys

CRATE = pathlib.Path(__file__).resolve().parent.parent / "ct-check"
BUILDS = 3
PORTABLE = ["--no-default-features", "--features", "portable"]
# Name, optimization level, codegen units, link-time optimization, options.
SETTINGS = [
    ("default", "3", "16", "false", []),
    ("one unit", "3", "1", "false", []),
    ("256 units", "3", "256", "false", []),
    ("fat LTO", "3", "1", "fat", []),
    ("size", "s", "16", "false", []),
    ("portable", "3", "16", "false", PORTABLE),
    ("portable, fat LTO", "3", "1", "fat", PORTABLE),
]


def target(name):
    return CRATE / "target" / "residue" / name.replace(",", "").replace(" ", "-")


def build(setting):
    name, level, units, lto, options = setting
    profile = {"OPT_LEVEL": level, "CODEGEN_UNITS": units, "LTO": lto}
    env = os.environ | {f"CARGO_PROFILE_RELEASE_{key}": value for key, value in profile.items()}
    command = ["cargo", "build", "--quiet", "--release", "--jobs", "2", "--bin", "residue"]
    command += ["--target-dir", str(target(name)), *options]
    return subprocess.run(command, cwd=CRATE, env=env, capture_output=True, text=True)


def main():
    settings = [setting for setting in SETTINGS if setting[0] in sys.argv[1:] or len(sys.argv) == 1]
    if not settings:
        sys.exit(f"settings: {'; '.join(name for name, *_ in SETTINGS)}")
    # Installs the toolchain where it is missing, which several builds must not do at once.
    subprocess.run(["cargo", "--version"], cwd=CRATE, check=True)
    with concurrent.futures.ThreadPoolExecutor(BUILDS) as pool:
        builds = list(pool.map(build, settings))
    failed = []
    for (name, *_), built in zip(settings, builds):
        print(f"== {name}", flush=True)
        if built.returncode != 0:
            print(built.stderr)
            failed.append(name)
            continue
        code = subprocess.run([target(name) / "release" / "residue"], stderr=subprocess.STDOUT).returncode
        print(f"exit code {code}")
        if code != 0:
            failed.append(name)
    print(f"failed: {'; '.join(failed) or 'none'}")
    sys.exit(bool(failed))


main()
