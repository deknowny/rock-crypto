#!/usr/bin/env python3
"""Runs ct-check's `residue` for every compiler setting: which secrets an operation leaves on the stack
depends on what the compiler inlines and copies.

    python3 -I scripts/residue.py [SETTING...]

`kernels` stands for all settings with a kernel of ChaCha20.

The builds run side by side, each in a target directory of its own and at most `BUILDS` at once, so
that a small machine has enough memory. The programs then run one after the other. All settings are
reported, also when one fails.

The kernels of ChaCha20 have settings of their own: a machine would only run the best that it has.
They check ChaCha20, Poly1305, AES-CTR and modular powers alone; `neon5` and `neon8` also turn off `EOR3` in CTR.
"""
import concurrent.futures, os, pathlib, platform, subprocess, sys

CRATE = pathlib.Path(__file__).resolve().parent.parent / "ct-check"
BUILDS = 3
PORTABLE = ["--no-default-features", "--features", "portable"]
# For processors with AVX-512: the compiler uses it everywhere.
V4 = ["--config", 'build.rustflags=["-Ctarget-cpu=x86-64-v4"]']
V4_FLAGS = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}
KERNEL_FLAGS = {"avx512f", "avx512bw", "vaes", "vpclmulqdq"}
# Name, optimization level, codegen units, link-time optimization, options (or `--cfg` and a kernel,
# or `--width` and the registers of AES-GCM).
SETTINGS = [
    ("default", "3", "16", "false", []),
    ("one unit", "3", "1", "false", []),
    ("256 units", "3", "256", "false", []),
    ("fat LTO", "3", "1", "fat", []),
    ("size", "s", "16", "false", []),
    ("portable", "3", "16", "false", PORTABLE),
    ("portable, fat LTO", "3", "1", "fat", PORTABLE),
    ("level 1", "1", "16", "false", []),
    ("level 2", "2", "16", "false", []),
    ("level z", "z", "16", "false", []),
    ("level z, fat LTO", "z", "1", "fat", []),
    ("v4", "3", "16", "false", V4),
    ("v4, size", "s", "16", "false", V4),
    ("portable, level 1", "1", "16", "false", PORTABLE),
    ("portable, size", "s", "16", "false", PORTABLE),
    ("portable, level z", "z", "16", "false", PORTABLE),
]
if platform.machine() == "x86_64":
    # A machine with wider registers gives the narrower AES-GCM kernels one group at most, and sealing
    # hashes from the second one on.
    for width in ("xmm", "ymm"):
        options = ["--width", width]
        SETTINGS += [(width, "3", "16", "false", options), (f"{width}, level z", "z", "16", "false", options)]
# The values of `rock_check_only_kernel` (src/cpu.rs) and what the CPU needs for them.
if platform.machine() == "x86_64":
    KERNELS = {"scalar": "", "avx2": "avx2", "avx512vl": "avx512vl"}
else:
    KERNELS = {"neon5": "", "neon8": "", "xar": "sha3", "sve2": "sve2"}


def features():
    """What the CPU has, by the names of Linux; on macOS only the one that a kernel of ChaCha20 needs."""
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "hw.optional.arm.FEAT_SHA3"]
        shown = subprocess.run(command, capture_output=True, text=True).stdout
        return ["sha3"] if shown.strip() == "1" else []
    return pathlib.Path("/proc/cpuinfo").read_text().split()


FEATURES = features()
for kernel, feature in KERNELS.items():
    if feature and feature not in FEATURES:
        print(f"::warning::residue: this CPU has no {feature}, the kernel is not checked", flush=True)
        continue
    for level in "13sz":
        SETTINGS.append((f"{kernel}, level {level}", level, "16", "false", ["--cfg", kernel]))
    # The deepest frames of all.
    SETTINGS.append((f"{kernel}, level z, fat LTO", "z", "1", "fat", ["--cfg", kernel]))


def target(name):
    return CRATE / "target" / "residue" / name.replace(",", "").replace(" ", "-")


def build(setting):
    name, level, units, lto, options = setting
    profile = {"OPT_LEVEL": level, "CODEGEN_UNITS": units, "LTO": lto}
    env = os.environ | {f"CARGO_PROFILE_RELEASE_{key}": value for key, value in profile.items()}
    if options[:1] == ["--cfg"]:
        env["RUSTFLAGS"] = f'--cfg rock_check_only_kernel="{options[1]}"'
        options = []
    if options[:1] == ["--width"]:
        env["RUSTFLAGS"] = f'--cfg rock_gcm_width="{options[1]}"'
        options = []
    command = ["cargo", "build", "--quiet", "--release", "--jobs", "2", "--bin", "residue"]
    command += ["--target-dir", str(target(name)), *options]
    return subprocess.run(command, cwd=CRATE, env=env, capture_output=True, text=True)


def cpu_flags():
    """The features of an x86_64 processor on Linux, else an empty set."""
    info = pathlib.Path("/proc/cpuinfo")
    lines = info.read_text().splitlines() if info.exists() else []
    return next((set(line.split()) for line in lines if line.startswith("flags")), set())


def main():
    names = [name for name, *_ in SETTINGS]
    if unknown := [name for name in sys.argv[1:] if name not in [*names, "kernels"]]:
        sys.exit(f"unknown: {'; '.join(unknown)}\nsettings: {'; '.join(names)}")
    settings = [setting for setting in SETTINGS if setting[0] in sys.argv[1:] or len(sys.argv) == 1]
    if "kernels" in sys.argv[1:]:
        settings += [setting for setting in SETTINGS if setting[4][:1] == ["--cfg"] and setting not in settings]
    flags = cpu_flags()
    if flags and not KERNEL_FLAGS <= flags:
        # The first word makes it an annotation of the run on GitHub.
        print("::warning title=residue::This processor has no AVX-512: its kernels were not checked")
    if not V4_FLAGS <= flags:
        skipped = [name for name, *_, options in settings if options is V4]
        settings = [setting for setting in settings if setting[4] is not V4]
        print(f"skipped, the processor cannot run them: {'; '.join(skipped) or 'none'}")
    # Installs the toolchain where it is missing, which several builds must not do at once.
    subprocess.run(["cargo", "--version"], cwd=CRATE, check=True)
    with concurrent.futures.ThreadPoolExecutor(BUILDS) as pool:
        builds = list(pool.map(build, settings))
    failed = []
    for (name, *_, options), built in zip(settings, builds):
        print(f"== {name}", flush=True)
        if built.returncode != 0:
            print(built.stderr)
            failed.append(name)
            continue
        only = ["kernels"] if options[:1] == ["--cfg"] else []
        # The program fails if it was built for another width.
        env = os.environ | ({"ROCK_EXPECTED_WIDTH": options[1]} if options[:1] == ["--width"] else {})
        program = [target(name) / "release" / "residue", *only]
        code = subprocess.run(program, env=env, stderr=subprocess.STDOUT).returncode
        print(f"exit code {code}")
        if code != 0:
            failed.append(name)
    print(f"failed: {'; '.join(failed) or 'none'}")
    sys.exit(bool(failed))


main()
