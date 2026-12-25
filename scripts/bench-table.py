#!/usr/bin/env python3
"""The benchmark table of README.md: measures it, writes it and checks that it is fresh.

    python3 -I scripts/bench-table.py measure       # on a runner, by bench.yml with what=table
    python3 -I scripts/bench-table.py write RUN...  # takes the numbers from the logs of these runs
    python3 -I scripts/bench-table.py check         # in CI

The numbers are kept in audit/benchmarks.json with a fingerprint of the sources they belong to.
After a change of the measured code `check` fails until the table is measured again.

x86_64 has two columns, because the results differ a lot between processors with and without AVX-512. GitHub
does not let us choose, so a run measures on several machines, and `write` asks for one more run if
none of them was of the missing kind.
"""
import hashlib, json, os, pathlib, platform, re, statistics, subprocess, sys, tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "audit/benchmarks.json"
README = ROOT / "README.md"
BEGIN, END = "<!-- benchmarks: written by scripts/bench-table.py -->", "<!-- end of benchmarks -->"
PASSES = 3
# The processor without AVX-512 that GitHub has; all its other x86_64 machines have it.
OLDER = "AMD EPYC 7763"
# Column, runner, whether a processor belongs there.
MACHINES = [
    ("x86_64 Linux, AVX-512", "ubuntu-latest", lambda cpu: not cpu.startswith(OLDER)),
    ("x86_64 Linux, AVX2", "ubuntu-latest", lambda cpu: cpu.startswith(OLDER)),
    ("AArch64 Linux", "ubuntu-24.04-arm", lambda cpu: True),
    ("Apple Silicon", "macos-latest", lambda cpu: True),
]
# What the measured operations are made of. Primitives without a row are not here.
MEASURED = """aead aes bignum chacha20 cpu.rs curve25519 ecdh ecdsa ed25519 hash.rs hmac nist poly1305
    sha2 x25519 zeroize""".split()

REFERENCES = "aes cipher cpufeatures ctr openssl openssl-sys ring".split()

# Every program with the environment that leaves only the cases of the table.
PROGRAMS = {
    "sha2_bench": {"ROCK_BENCH_SIZES": "16384"},
    "chacha20poly1305_bench": {"ROCK_BENCH_SIZES": "64,16384"},
    "aes_bench": {"ROCK_BENCH_SIZES": "16384"},
    "curve25519_bench": {},
    "nist_bench": {},
    "hot_paths_bench": {
        "ROCK_BENCH_SIZES": "16384",
        "ROCK_BENCH_ONLY": "aes128gcm-seal,aes256gcm-seal,aes256-ige-decrypt ,power2048",
    },
}
# Row, reference, case of rock, case of the reference.
RATIOS = [
    ("AES-128-GCM seal, 16 KiB", "ring", "aes128gcm-seal,16384", "ring aes128gcm-seal,16384"),
    ("AES-256-GCM seal, 16 KiB", "ring", "aes256gcm-seal,16384", "ring aes256gcm-seal,16384"),
    ("AES-256-CTR, 16 KiB", "`aes`, `ctr`", "ctr,16384,rock", "ctr,16384,aes"),
    ("AES-256-IGE decrypt, 16 KiB", "`aes`", "ige-dec,16384,rock", "ige-dec,16384,aes"),
    ("AES-256-IGE encrypt, 16 KiB", "`aes`", "ige-enc,16384,rock", "ige-enc,16384,aes"),
    ("SHA-256, 16 KiB", "ring", "rock-sha256,16384", "ring-sha256,16384"),
    ("SHA-512, 16 KiB", "ring", "rock-sha512,16384", "ring-sha512,16384"),
    ("ChaCha20-Poly1305 seal, 64 B", "ring", "rock-chacha20poly1305-seal,64", "ring-chacha20poly1305-seal,64"),
    ("ChaCha20-Poly1305 seal, 16 KiB", "ring", "rock-chacha20poly1305-seal,16384", "ring-chacha20poly1305-seal,16384"),
    ("AES-256-CTR, 16 KiB", "OpenSSL", "ctr,16384,rock", "ctr,16384,openssl"),
    ("AES-256-IGE decrypt, 16 KiB", "OpenSSL", "ige-dec,16384,rock", "ige-dec,16384,openssl"),
    ("AES-256-IGE encrypt, 16 KiB", "OpenSSL", "ige-enc,16384,rock", "ige-enc,16384,openssl"),
    ("X25519 agree", "ring", "x25519-agree,rock", "x25519-agree,ring"),
    ("Ed25519 sign", "ring", "ed25519-sign,rock", "ed25519-sign,ring"),
    ("Ed25519 verify", "ring", "ed25519-verify,rock", "ed25519-verify,ring"),
    ("P-256 ECDH agree", "ring", "ecdh-p256-agree,rock", "ecdh-p256-keygen+agree,ring"),
    ("P-256 public key", "ring", "ecdh-p256-public-key,rock", "ecdh-p256-keygen+public-key,ring"),
    ("ECDSA P-256 sign", "ring", "ecdsa-p256-sha256-sign,rock", "ecdsa-p256-sha256-sign,ring"),
    ("ECDSA P-256 verify", "ring", "ecdsa-p256-sha256-verify,rock", "ecdsa-p256-sha256-verify,ring"),
    ("P-384 ECDH agree", "ring", "ecdh-p384-agree,rock", "ecdh-p384-keygen+agree,ring"),
    ("ECDSA P-384 verify", "ring", "ecdsa-p384-sha384-verify,rock", "ecdsa-p384-sha384-verify,ring"),
    ("modexp 2048, secret exponent (DH/SRP)", "OpenSSL", "power2048-secret,0", "openssl power2048-secret,0"),
    ("modexp 2048, e=65537 (RSA public)", "OpenSSL", "power2048-e65537,0", "openssl power2048-e65537,0"),
]
TIMES = [
    ("AES-128-GCM seal", "aes128gcm-seal,16384"),
    ("AES-256-GCM seal", "aes256gcm-seal,16384"),
    ("AES-256-IGE decrypt, then SHA-256", "aes256-ige-decrypt then sha256,16384"),
    ("the same in one pass (`ige_decrypt_sha256`)", "aes256-ige-decrypt with sha256,16384"),
]


def settings():
    """What else decides the numbers: the compiler, features, profiles and versions of the references."""
    toolchain, cargo, lock = (
        tomllib.loads((ROOT / name).read_text()) for name in ("rust-toolchain.toml", "Cargo.toml", "Cargo.lock")
    )
    versions = sorted((p["name"], p["version"]) for p in lock["package"] if p["name"] in REFERENCES)
    return json.dumps([toolchain, cargo["features"], cargo.get("profile"), versions], sort_keys=True)


def fingerprint():
    """Of the measured code, the programs and the settings. Files of tests, blank lines and comments
    on lines of their own do not count."""
    files = [ROOT / "examples" / f"{name}.rs" for name in PROGRAMS]
    for name in MEASURED:
        path = ROOT / "src" / name
        assert path.exists(), f"src/{name} is gone: correct MEASURED"
        files += [path] if path.is_file() else [file for file in path.rglob("*") if file.is_file()]
    digest = hashlib.sha256(settings().encode())
    for file in sorted(files):
        if file.name == "tests.rs":
            continue
        lines = [line.strip() for line in file.read_text().splitlines()]
        lines = [line for line in lines if line and not line.startswith("//")]
        digest.update("\n".join([str(file.relative_to(ROOT)), *lines, ""]).encode())
    return digest.hexdigest()


def output(*command, **options):
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, **options).stdout.strip()


def cpu():
    if platform.system() == "Darwin":
        return output("sysctl", "-n", "machdep.cpu.brand_string")
    names = re.findall(r"^Model name:\s*(.+)$", output("lscpu"), re.MULTILINE)
    return " ".join(names[0].split()) if names else "unknown CPU"


def times(program, environment):
    """Nanoseconds by case; every program names its columns in the line before the numbers."""
    binary = ROOT / "target/release/examples" / program
    text = output(binary, env={**os.environ, "ROCK_BENCH_MIN_MS": "300", **environment})
    found, column = {}, None
    for line in text.splitlines():
        print(line)
        cells = line.split(",")
        named = [name for name in ("ns_per_op", "ns_per_call", "ns_per_byte") if name in cells]
        if named:
            column, names = cells.index(named[0]), cells
        elif column is not None and len(cells) == len(names):
            keys = ("implementation", "operation", "case", "op", "size", "impl")
            case = ",".join(cell for name, cell in zip(names, cells) if name in keys)
            found[case] = float(cells[column])
    return found


def measure():
    build = ["cargo", "build", "--locked", "--release"]
    subprocess.run(build + [word for name in PROGRAMS for word in ("--example", name)], cwd=ROOT, check=True)
    passes = []
    for number in range(PASSES):
        print(f"== pass {number + 1}", flush=True)
        passes.append({})
        for program, environment in PROGRAMS.items():
            passes[-1].update(times(program, environment))
    result = {
        "cpu": cpu(),
        "date": output("date", "-u", "+%Y-%m-%d"),
        "commit": output("git", "log", "-1", "--format=%h", "--abbrev=7", "--", "src", cwd=ROOT),
        "rustc": output("rustc", "--version", cwd=ROOT).split()[1],
        "sources": fingerprint(),
        # The two sides of a ratio come from one pass, a moment apart.
        "ratios": {
            f"{name} / {reference}": [round(one[rock] / one[other], 3) for one in passes]
            for name, reference, rock, other in RATIOS
        },
        "ns": {name: [one[case] for one in passes] for name, case in TIMES},
    }
    print("TABLE " + json.dumps(result))


def write(*runs):
    repository = "deknowny/rock-crypto"
    measured = []
    for run in runs:
        for job in json.loads(output("gh", "run", "view", run, "-R", repository, "--json", "jobs"))["jobs"]:
            if job["name"].startswith("table on ") and job["conclusion"] == "success":
                path = f"repos/{repository}/actions/jobs/{job['databaseId']}/logs"
                log = output("gh", "api", "--allow-escape-sequences", path)
                result = json.loads(re.findall(r"TABLE (\{.*\})", log)[-1])
                measured.append((job["name"].split()[2], {"run": int(run), **result}))
    machines = {}
    for title, runner, belongs in MACHINES:
        # The first one that fits, not the best one.
        fitting = [result for name, result in measured if name == runner and belongs(result["cpu"])]
        if not fitting:
            found = "; ".join(result["cpu"] for _, result in measured) or "nothing"
            sys.exit(f"no result for {title}, only {found}: run bench.yml again and name both runs")
        machines[title] = fitting[0]
    common = {}
    for key in ("date", "commit", "rustc", "sources"):
        values = {machine.pop(key) for machine in machines.values()}
        assert len(values) == 1 or key == "date", f"the machines differ in {key}: {values}"
        common[key] = max(values)
    DATA.write_text(json.dumps({**common, "machines": machines}, indent=1) + "\n")
    before, _, after = split()
    README.write_text(before + render() + after)


def split():
    before, rest = README.read_text().split(BEGIN)
    block, after = rest.split(END)
    return before, BEGIN + block + END, after


def render():
    data = json.loads(DATA.read_text())
    titles = [title for title, *_ in MACHINES]
    machines = [data["machines"][title] for title in titles]
    head = [f"{title} ({machine['cpu']})" for title, machine in zip(titles, machines)]
    links = [
        f"[{run}](https://github.com/deknowny/rock-crypto/actions/runs/{run})"
        for run in sorted({machine["run"] for machine in machines})
    ]
    lines = [
        BEGIN,
        f"Measured on {data['date']}: the library as of commit `{data['commit']}`, Rust {data['rustc']}, median of {PASSES} passes,",
        f"{'run' if len(links) == 1 else 'runs'} {', '.join(links)}.",
        "",
        f"| Primitive | vs | {' | '.join(head)} |",
        "| --- | --- |" + " ---: |" * len(machines),
    ]
    for name, reference, *_ in RATIOS:
        cells = [f"{statistics.median(machine['ratios'][f'{name} / {reference}']):.2f}×" for machine in machines]
        lines.append(f"| {name} | {reference} | {' | '.join(cells)} |")
    spreads = [[max(ratios) / min(ratios) for ratios in machine["ratios"].values()] for machine in machines]
    typical = [f"{100 * (statistics.median(spread) - 1):.0f}%" for spread in spreads]
    largest = [f"{100 * (max(spread) - 1):.0f}%" for spread in spreads]
    lines += [
        "",
        "The highest of the passes was above the lowest by this much, in the order of the columns:",
        f"typically {', '.join(typical)}; at most {', '.join(largest)}.",
    ]
    lines += ["", "The same in absolute numbers, 16 KiB:", "", f"| Operation | {' | '.join(titles)} |"]
    lines.append("| --- |" + " ---: |" * len(machines))
    for name, _ in TIMES:
        medians = [statistics.median(machine["ns"][name]) for machine in machines]
        cells = [f"{16384 / ns:.1f} GB/s" if "GCM" in name else f"{ns / 1000:.1f} µs" for ns in medians]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join([*lines, END])


def check():
    if split()[1] != render():
        sys.exit("The table in README.md is not the one of audit/benchmarks.json: do not edit it by hand.")
    if json.loads(DATA.read_text())["sources"] != fingerprint():
        sys.exit(
            "The measured code, a benchmark or its settings have changed since the table was made. Measure again:\n"
            "  gh workflow run bench.yml --ref BRANCH -f what=table\n"
            "  python3 -I scripts/bench-table.py write RUN...\n"
            "and commit README.md and audit/benchmarks.json."
        )
    print("The benchmark table belongs to this code.")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:] or ["check"]
    {"measure": measure, "write": write, "check": check}[command](*arguments)
