"""Laboratory: compares the machine code of functions of SHA-2 in two trees, addresses removed."""
import pathlib, re, subprocess, sys
objdump, target, *trees = sys.argv[1:]
def functions(tree):
    subprocess.run(["cargo", "build", "--locked", "--release", "--lib", "--target", target, "--target-dir", "target/lab"], cwd=tree, check=True)
    lib = pathlib.Path(tree, "target/lab", target, "release/librock.rlib")
    text = subprocess.run([objdump, "-d", "-r", "--no-show-raw-insn", str(lib)], capture_output=True, text=True, check=True).stdout
    out, name = {}, None
    for line in text.splitlines():
        if m := re.match(r"^[0-9a-f]+ <(.*)>:", line):
            name = re.sub(r"17h[0-9a-f]{16}E|Cs[0-9A-Za-z]+_4rock|[.]llvm[.][0-9]+", "", m[1]); out[name] = []
        elif name and line.strip():
            line = re.sub(r"^\s*[0-9a-f]+:\s*", "", line)
            line = re.sub(r"17h[0-9a-f]{16}E|Cs[0-9A-Za-z]+_4rock|[.]llvm[.][0-9]+|anon[.][0-9a-f.]+", "", line)
            out[name].append(re.sub(r"0x[0-9a-f]+ <", "<", line))
    return {k: v for k, v in out.items() if "sha2" in k or "Engine512" in k}
old, new = map(functions, trees)
print("ASM", target, len(old), "functions of sha2 before,", len(new), "after")
for name in sorted(old.keys() | new.keys()):
    same = old.get(name) == new.get(name)
    print("ASM", "same" if same else "DIFFERENT", len(old.get(name, [])), len(new.get(name, [])), name)
    if not same:
        for a, b in zip(old.get(name, []), new.get(name, [])):
            if a != b: print("ASM   -", a, "\nASM   +", b)
