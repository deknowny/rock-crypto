"""Sizes of the functions of the curves and what each one calls, for each variant."""
import collections, pathlib, re, subprocess

for line in pathlib.Path("lab/variants.txt").read_text().splitlines():
    name, commit = line.split()[:2]
    tree = pathlib.Path("target/symbol-trees").resolve() / name
    subprocess.run(["git", "worktree", "add", "-f", "--detach", str(tree), commit], check=True)
    subprocess.run(["cargo", "build", "--quiet", "--locked", "--release", "--example", "nist_bench"], cwd=tree, check=True)
    dump = subprocess.run(["objdump", "-dC", "--no-show-raw-insn", "target/release/examples/nist_bench"], cwd=tree, check=True, capture_output=True, text=True).stdout
    count, calls, here = collections.Counter(), {}, None
    for row in dump.splitlines():
        if head := re.match(r"[0-9a-f]+ <(.*)>:$", row):
            here = head[1]
        elif here and "nist" in here and "rock" in here and row.startswith(" "):
            count[here] += 1
            if call := re.search(r"\t(?:bl|call)\s+[0-9a-f]+ <(.*)>", row):
                calls.setdefault(here, collections.Counter())[call[1]] += 1
    print("SYMBOLS ==", name)
    for function, size in sorted(count.items()):
        print("SYMBOL", size, function)
        for target, times in calls.get(function, {}).items():
            print("SYMBOL        ", times, target)
