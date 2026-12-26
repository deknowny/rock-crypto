"""Laboratory: one example (EXAMPLE, default nist_bench) of several commits in turn on one machine."""
import os, pathlib, platform, statistics, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
VARIANTS = [line.split(None, 2) for line in (ROOT / "lab/variants.txt").read_text().splitlines() if line.strip() and line[0] != "#"]
ROUNDS = int(os.environ.get("ROUNDS", "80"))
EXAMPLE = os.environ.get("EXAMPLE", "nist_bench")
X86 = platform.machine() == "x86_64"


def run(*command, **options):
    print("+", *command, flush=True)
    return subprocess.run(command, check=True, **options)


if platform.system() == "Darwin":
    run("sysctl", "-n", "machdep.cpu.brand_string")
else:
    subprocess.run("lscpu | grep -E 'Model name|Vendor'", shell=True)
bins, times = {}, {}
example = (ROOT / f"examples/{EXAMPLE}.rs").read_text()
for name, commit, *flags in VARIANTS:
    flags = flags[0] if flags else ""
    if flags and not X86:
        continue
    tree = ROOT / "target/trees" / name
    run("git", "worktree", "add", "-f", "--detach", str(tree), commit, cwd=ROOT)
    (tree / f"examples/{EXAMPLE}.rs").write_text(example)
    target = ROOT / "target" / ("lab" + "".join(c for c in flags if c.isalnum()))
    env = dict(os.environ, RUSTFLAGS=flags)
    run("cargo", "build", "--quiet", "--locked", "--release", "--example", EXAMPLE, "--target-dir", str(target), cwd=tree, env=env)
    bins[name] = ROOT / "target" / f"bin-{name}"
    bins[name].write_bytes((target / f"release/examples/{EXAMPLE}").read_bytes())
    bins[name].chmod(0o755)
os.environ["ROCK_BENCH_MIN_MS"] = os.environ.get("MIN_MS", "8")
for turn in range(ROUNDS):
    order = list(bins)
    for name in order[turn % len(order):] + order[:turn % len(order)]:
        out = subprocess.run([bins[name]], check=True, capture_output=True, text=True).stdout
        for line in out.splitlines()[1:]:
            operation, implementation, _, ns = line.split(",")
            times.setdefault((operation, implementation), {}).setdefault(name, []).append(float(ns))
names = list(bins)
print("\nmedian and quartiles of the ratio to the first version in the same round")
print("| paired | " + " | ".join(names[1:]) + " |\n|" + " --- |" * len(names))
for (operation, implementation), row in times.items():
    cells = []
    for n in names[1:]:
        low, middle, high = statistics.quantiles([a / b for a, b in zip(row[n], row[names[0]])], n=4)
        cells.append(f"{middle:.3f} ({low:.3f} {high:.3f})")
    print(f"| {operation} {implementation} | " + " | ".join(cells) + " |")
for title, f in (("fastest", min), ("median", statistics.median)):
    print(f"\n{title} of {ROUNDS}, ns (and against {names[0]})")
    print("| case | " + " | ".join(names) + " |\n|" + " --- |" * (len(names) + 1))
    for (operation, implementation), row in times.items():
        base = f(row[names[0]])
        print(f"| {operation} {implementation} | " + " | ".join(f"{f(row[n]):.0f} ({f(row[n]) / base:.3f})" for n in names) + " |")
