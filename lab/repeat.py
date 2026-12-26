"""Ten repeats of the timing test for the secrets of P-256, with the values of the first run and
the order of the samples drawn anew each time.

Laid down before the run. d is, for every repeat, half of (pair - swapped): what depends on the class and
not on the value cancels out. For low and fixed, d is the difference itself, and null is the control with
equal inputs. t is that of the ten d. A dependence on the secret is reported when |t| of pair reaches
3.25 (1 % for 9 degrees of freedom) for the faster half or for 95 % of the samples, or when that of low or
fixed does while that of null stays below 2.3.
"""
import os, pathlib, platform, re, statistics, subprocess

if platform.system() == "Darwin":
    subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True)
source = pathlib.Path("ct-check/src/bin/timing.rs")
text = source.read_text()


def change(before, after):
    global text
    assert text.count(before) == 1, before
    text = text.replace(before, after)


change('rng(&format!("{name} {scenario}"))', 'rng(&format!("{name} {scenario} {}", std::env::var("LAB_REPEAT").unwrap()))')
change("let (t50, _) = welch(&a, &b, 50);", 'let (t50, half) = welch(&a, &b, 50);\n    println!("LAB {name} {scenario} {half} {}", welch(&a, &b, 95).1);')
source.write_text(text)
subprocess.run(["cargo", "build", "--quiet", "--release", "--manifest-path", "ct-check/Cargo.toml", "--bin", "timing"], check=True)
found, inside = {}, {}
for repeat in range(10):
    for name in ("p256-agree", "p256-public-key", "p256-sign"):
        env = {**os.environ, "ROCK_DUDECT_SAMPLES": "200", "ROCK_DUDECT_ONLY": name, "LAB_REPEAT": str(repeat)}
        out = subprocess.run(["ct-check/target/release/timing", "p256"], env=env, check=True, capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("LAB "):
                _, operation, scenario, half, most = line.split()
                found.setdefault((operation, scenario), []).append((float(half), float(most)))
            elif match := re.match(r"(\S+) +(\S+) .*t50=(\S+) +t95=(\S+)", line):
                inside.setdefault(match[1], {}).setdefault(match[2] == "null", []).extend([abs(float(match[3])), abs(float(match[4]))])


def t(values):
    return statistics.mean(values) / (statistics.stdev(values) / len(values) ** 0.5)


for operation in dict.fromkeys(name for name, _ in found):
    for part, title in enumerate(("faster half", "95 %")):
        d = {scenario: [value[part] for value in found[operation, scenario]] for scenario in ("null", "low", "fixed")}
        d["pair"] = [(a[part] - b[part]) / 2 for a, b in zip(found[operation, "pair"], found[operation, "swapped"])]
        print(f"RESULT {operation:18} {title:12}", "  ".join(f"{k}: d={statistics.mean(v):.2f} ns t={t(v):.2f}" for k, v in d.items()))
    print(f"RESULT {operation:18} largest |t| inside a repeat: {max(inside[operation][False])} secrets, {max(inside[operation][True])} equal")
