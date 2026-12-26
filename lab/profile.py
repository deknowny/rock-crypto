"""Where the time of P-384 goes: lab/profile.rs as a test inside the crate, in release mode, for each variant."""
import pathlib, platform, subprocess

if platform.system() == "Darwin":
    subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True)
else:
    subprocess.run("lscpu | grep -E 'Model name'", shell=True)
root = pathlib.Path.cwd()
for line in (root / "lab/variants.txt").read_text().splitlines():
    name, commit = line.split()[:2]
    tree = root / "target/profile-trees" / name
    subprocess.run(["git", "worktree", "add", "-f", "--detach", str(tree), commit], check=True)
    home = tree / "src/nist/p384.rs"
    home.write_text(home.read_text() + "\n#[cfg(test)]\nmod profile;\n")
    (tree / "src/nist/p384").mkdir(exist_ok=True)
    (tree / "src/nist/p384/profile.rs").write_text((root / "lab/profile.rs").read_text())
    print("PART ==", name, flush=True)
    subprocess.run(["cargo", "test", "--quiet", "--locked", "--release", "--lib", "p384::profile", "--target-dir", str(root / "target/profile"), "--", "--ignored", "--nocapture", "--test-threads", "1"], cwd=tree, check=True)
