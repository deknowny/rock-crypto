#!/usr/bin/env python3
"""Runs examples/hot_paths_bench.rs of this checkout against two versions of the library in turn.

    python3 -I scripts/bench-compare.py CHECKOUT_OF_THE_OLD_VERSION [ROUNDS]

Prints a Markdown table with the fastest of the rounds for every case: noise only adds time.
"""
import os, pathlib, platform, shutil, subprocess, sys

NEW = pathlib.Path(__file__).resolve().parent.parent
OLD = pathlib.Path(sys.argv[1]).resolve()
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
EXAMPLE = "examples/hot_paths_bench.rs"


def cpu():
    if platform.system() == "Darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    info = pathlib.Path("/proc/cpuinfo").read_text()
    lines = dict(line.split(":", 1) for line in reversed(info.splitlines()) if ":" in line)
    lines = {name.strip(): value.strip() for name, value in lines.items()}
    flags = [flag for flag in ("avx2", "vaes", "vpclmulqdq", "avx512bw") if flag in lines.get("flags", "").split()]
    return f"{lines.get('model name') or lines.get('CPU part', '?')} {' '.join(flags)}"


def measure(binary, best):
    out = subprocess.run([binary], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines()[1:]:
        case, size, nanoseconds, *_ = line.split(",")
        best[case, size] = min(float(nanoseconds), best.get((case, size), float("inf")))


shutil.copy(NEW / EXAMPLE, OLD / EXAMPLE)
binaries = []
for tree in (OLD, NEW):
    target = NEW / "target" / ("compare-old" if tree == OLD else "compare-new")
    command = ["cargo", "build", "--locked", "--release", "--example", "hot_paths_bench", "--target-dir", str(target)]
    subprocess.run(command, cwd=tree, check=True)
    binaries.append((target / "release/examples/hot_paths_bench", {}))
os.environ.setdefault("ROCK_BENCH_MIN_MS", "60")
for _ in range(ROUNDS):
    for binary, best in binaries:
        measure(binary, best)
(_, old), (_, new) = binaries
print(f"\n{platform.machine()}: {cpu()}\n\n| case | bytes | old, ns | new, ns | times |\n| --- | ---: | ---: | ---: | ---: |")
for (case, size), before in old.items():
    after = new[case, size]
    print(f"| {case} | {size} | {before:.1f} | {after:.1f} | {before / after:.2f} |")
print("\nSize of the program (text, data and others):\n")
for binary, _ in binaries:
    print(subprocess.run(["size", binary], capture_output=True, text=True).stdout)
