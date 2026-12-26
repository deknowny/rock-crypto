"""Follow-up of repeat.py on Neoverse N2 (run 51926938489), where p256-sign against one fixed key gave
d = 0.47 ns, t = 3.65 for 95 % of the samples: a report by the criterion there.

Laid down before the run. Thirty new repeats with other orders of the samples, for the final code and for main in
turn, with the same key values ("same") and with other ones ("other"). d is as in repeat.py. The report is
confirmed for a version when |t| of fixed reaches 2.76 (1 % for 29 degrees of freedom) in the 95 % of the samples
with the same values and the sign of the first run, or when |t| of pair does in either half with any values. If it is
confirmed, the two versions are compared.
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
for repeat in range(30):
    for values in ("same", "other"):
        for name in list(bins) if repeat % 2 else list(bins)[::-1]:
            env = {**os.environ, "ROCK_DUDECT_SAMPLES": "100", "ROCK_DUDECT_ONLY": "p256-sign", "LAB_REPEAT": f"second {repeat}"}
            if values == "other":
                env["ROCK_DUDECT_SEED"] = "follow-up"
            out = subprocess.run([bins[name], "p256"], env=env, check=True, capture_output=True, text=True).stdout
            for line in out.splitlines():
                if line.startswith("LAB "):
                    _, _, scenario, half, most = line.split()
                    found.setdefault((name, values), {}).setdefault(scenario, []).append((float(half), float(most)))
for (name, values), rows in found.items():
    for part, title in enumerate(("faster half", "95 %")):
        d = {s: [v[part] for v in rows[s]] for s in ("null", "low", "fixed")}
        d["pair"] = [(a[part] - b[part]) / 2 for a, b in zip(rows["pair"], rows["swapped"])]
        t = lambda v: statistics.mean(v) / (statistics.stdev(v) / len(v) ** 0.5)
        print(f"RESULT {name:5} {values:6} {title:12}", "  ".join(f"{k}: d={statistics.mean(v):.2f} ns t={t(v):.2f}" for k, v in d.items()))
