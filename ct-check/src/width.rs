/// Fails unless the build has the `--cfg rock_gcm_width` that `ROCK_EXPECTED_WIDTH` names, or none
/// without it: the compiler accepts a misspelt value, and other `RUSTFLAGS` can replace it. That the
/// value selects the kernels is tested by `scripts/kernels.py`.
pub fn check() {
    let built = if cfg!(rock_gcm_width = "xmm") {
        "xmm"
    } else if cfg!(rock_gcm_width = "ymm") {
        "ymm"
    } else {
        "widest"
    };
    let expected = std::env::var("ROCK_EXPECTED_WIDTH");
    assert_eq!(built, expected.as_deref().unwrap_or("widest"));
    println!("AES-GCM kernels built for: {built}");
    #[cfg(target_arch = "x86_64")]
    if built == "ymm"
        && !(is_x86_feature_detected!("vaes") && is_x86_feature_detected!("vpclmulqdq"))
    {
        println!("::warning::this CPU has no VAES: the 256-bit AES-GCM kernel was not checked");
    }
}
