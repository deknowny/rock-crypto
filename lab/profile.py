"""Where the time of P-256 goes: lab/profile.rs as a test inside the crate, in release mode."""
import pathlib, platform, subprocess

if platform.system() == "Darwin":
    subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True)
else:
    subprocess.run("lscpu | grep -E 'Model name|Flags' | cut -c1-200", shell=True)
pathlib.Path("src/nist/p256/mul/profile.rs").write_text(pathlib.Path("lab/profile.rs").read_text())
mul = pathlib.Path("src/nist/p256/mul.rs")
mul.write_text(mul.read_text() + "\n#[cfg(test)]\nmod profile;\n")
for features in ([], ["--features", "portable"]):
    print("== features", features, flush=True)
    subprocess.run(["cargo", "test", "--quiet", "--locked", "--release", "--lib", *features, "profile", "--", "--ignored", "--nocapture", "--test-threads", "1"], check=True)
