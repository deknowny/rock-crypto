"""Whether two commits give the same machine code here: `.text` of an example, built at the same path."""
import hashlib, pathlib, platform, shutil, subprocess

variants = dict(line.split()[:2] for line in pathlib.Path("lab/variants.txt").read_text().splitlines())
tree, seen = pathlib.Path("target/tree").resolve(), {}
for name in ("now", "kernels"):
    subprocess.run(["git", "worktree", "add", "-f", "--detach", str(tree), variants[name]], check=True)
    for features in ("", "portable"):
        subprocess.run(["cargo", "build", "--quiet", "--locked", "--release", "--example", "nist_bench", "--features", features], cwd=tree, check=True)
        subprocess.run(["objcopy", "-O", "binary", "-j", ".text", "target/release/examples/nist_bench", "text"], cwd=tree, check=True)
        text = (tree / "text").read_bytes()
        seen.setdefault(features, []).append(hashlib.sha256(text).hexdigest())
        print(platform.machine(), name, features or "default", len(text), seen[features][-1])
    subprocess.run(["git", "worktree", "remove", "--force", str(tree)], check=True)
for features, (a, b) in seen.items():
    print(features or "default", "SAME" if a == b else "DIFFERENT")
