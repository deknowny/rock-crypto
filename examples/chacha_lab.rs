//! Temporary.
#[cfg(target_arch = "x86_64")]
fn main() {
    rock::chacha20::lab::run();
}
#[cfg(not(target_arch = "x86_64"))]
fn main() {}
