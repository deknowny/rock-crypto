#!/bin/sh
# Runs every benchmark and/or dudect example in release mode and prints a
# header with the machine so results can be compared across hosts.
# Usage: scripts/bench-all.sh [all|bench|dudect]
set -eu
what=${1:-all}
: "${ROCK_BENCH_MIN_MS:=200}"
export ROCK_BENCH_MIN_MS
echo "== host: $(uname -srm)"
if [ "$(uname -s)" = Darwin ]; then
  echo "== cpu: $(sysctl -n machdep.cpu.brand_string) ($(sysctl -n hw.ncpu) cores)"
  pmset -g batt 2>/dev/null | head -2 || true
else
  echo "== cpu: $(grep -m1 -E '^(model name|Model)' /proc/cpuinfo 2>/dev/null | cut -d: -f2) ($(nproc) cores)"
fi
echo "== rustc: $(rustc --version)"
cargo build --locked --release --examples
if [ "$what" != dudect ]; then
  for ex in hot_paths_bench sha2_bench chacha20_bench chacha20poly1305_bench poly1305_matrix_bench aes_bench curve25519_bench nist_bench bignum_bench; do
    echo "::group::$ex"
    cargo run --locked --release --example "$ex"
    echo "::endgroup::"
  done
fi
if [ "$what" != bench ]; then
  for ex in poly1305_dudect tag_compare_dudect aes_dudect curve25519_dudect nist_dudect bignum_dudect; do
    echo "::group::$ex"
    cargo run --locked --release --example "$ex"
    echo "::endgroup::"
  done
fi
