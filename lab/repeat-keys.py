"""Third test of the time of p256-sign on Neoverse N2: does it depend on which key it is?

repeat-sign.py (run 51927443337) found one fixed key 0.22 ns slower than random ones (t = 2.85), and no difference
between two fixed keys. Laid down before the run: sixty pairs of keys, each measured twice with independent orders of
the samples, for the final code and for main in turn; 95 % of the samples.

- Dependence on the key: the two measurements of (pair - swapped) / 2 of the same keys are correlated. Reported when
  r reaches 0.30 (1 %, one side, 58 degrees of freedom).
- An effect of repeating a key, whichever it is: the mean of fixed over the sixty keys. Reported when |t| reaches
  2.66 (1 %, 59 degrees of freedom).
"""
import os, pathlib, platform, re, statistics, subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
subprocess.run("lscpu | grep 'Model name'", shell=True)
bins = {}
for line in (ROOT / "lab/variants.txt").read_text().splitlines():
    name, commit = line.split()[:2]
    tree = ROOT / "target/trees" / name
    subprocess.run(["git", "worktree", "add", "-f", "--detach", str(tree), commit], cwd=ROOT, check=True)
    source = tree / "ct-check/src/bin/timing.rs"
    text = source.read_text()
    for before, after in (
        ('rng(&format!("{name} {scenario}"))', 'rng(&format!("{name} {scenario} {}", std::env::var("LAB_REPEAT").unwrap()))'),
        ("let (t50, _) = welch(&a, &b, 50);", 'let (t50, half) = welch(&a, &b, 50);\n    println!("LAB {name} {scenario} {half} {}", welch(&a, &b, 95).1);'),
    ):
        assert text.count(before) == 1
        text = text.replace(before, after)
    source.write_text(text)
    subprocess.run(["cargo", "build", "--quiet", "--release", "--manifest-path", str(tree / "ct-check/Cargo.toml"), "--bin", "timing"], check=True)
    bins[name] = tree / "ct-check/target/release/timing"
found = {}
for key in range(60):
    for turn in range(2):
        for name in list(bins) if (key + turn) % 2 else list(bins)[::-1]:
            env = {**os.environ, "ROCK_DUDECT_SAMPLES": "100", "ROCK_DUDECT_ONLY": "p256-sign", "LAB_REPEAT": f"third {turn}", "ROCK_DUDECT_SEED": f"key {key}"}
            out = subprocess.run([bins[name], "p256"], env=env, check=True, capture_output=True, text=True).stdout
            for line in out.splitlines():
                if line.startswith("LAB "):
                    _, _, scenario, half, most = line.split()
                    found.setdefault(name, {}).setdefault(scenario, []).append((float(half), float(most)))
for name, rows in found.items():
    for part, title in enumerate(("faster half", "95 %")):
        def keys(values):
            return [values[::2], values[1::2]]
        t = lambda v: statistics.mean(v) / (statistics.stdev(v) / len(v) ** 0.5)
        pair = keys([(a[part] - b[part]) / 2 for a, b in zip(rows["pair"], rows["swapped"])])
        print(f"RESULT {name:5} {title:12} pair: r={statistics.correlation(*pair):.3f}, spread {statistics.stdev(pair[0]):.2f} ns", end="")
        for s in ("null", "low", "fixed"):
            first, second = keys([v[part] for v in rows[s]])
            both = [(a + b) / 2 for a, b in zip(first, second)]
            print(f"  {s}: d={statistics.mean(both):.2f} ns t={t(both):.2f} r={statistics.correlation(first, second):.3f}", end="")
        print()
