use super::*;

#[test]
fn selection_is_one_time() {
    let cache = AtomicU8::new(0);
    // The initialized bit distinguishes a portable decision from an empty
    // cache, even when automatic detection would find accelerated kernels.
    assert_eq!(configure_inner(&cache, Backend::Portable), Ok(()));
    assert_eq!(features(&cache), INITIALIZED);
    assert_eq!(
        configure_inner(&cache, Backend::Baseline),
        Err(ConfigureError::AlreadyConfigured)
    );

    let cache = AtomicU8::new(0);
    assert_eq!(features(&cache), INITIALIZED | detect());
    assert_eq!(
        configure_inner(&cache, Backend::Portable),
        Err(ConfigureError::AlreadyConfigured)
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn vector_dispatch_requires_cpu_bits_and_os_state() {
    use x86::{AVX_STATE, AVX2_BIT, AVX512_BITS, AVX512_STATE, IFMA_BIT, vector_features};

    let all = AVX2_BIT | AVX512_BITS | IFMA_BIT;
    // CPUID alone is insufficient when the environment doesn't save YMM,
    // opmask or ZMM registers.
    assert_eq!(vector_features(all, 0), 0);
    assert_eq!(vector_features(all, AVX_STATE), AVX2);
    for bit in [1, 2, 5, 6, 7] {
        assert_eq!(
            vector_features(all, AVX512_STATE & !(1 << bit)),
            if bit <= 2 { 0 } else { AVX2 }
        );
    }

    // IFMA cannot select its kernel unless all its companion flags are set.
    for bit in [16, 17, 31] {
        assert_eq!(vector_features(all & !(1 << bit), AVX512_STATE), AVX2);
    }
    assert_eq!(vector_features(all ^ IFMA_BIT, AVX512_STATE), AVX2 | AVX512);
    assert_eq!(vector_features(all, AVX512_STATE), AVX2 | AVX512 | IFMA);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn detected_vector_features_match_std() {
    // Test code uses std as an oracle while the library uses its CPUID path.
    let avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl");
    assert_eq!(has(AVX2), std::arch::is_x86_feature_detected!("avx2"));
    assert_eq!(has(AVX512), avx512);
    assert_eq!(
        has(IFMA),
        avx512 && std::arch::is_x86_feature_detected!("avx512ifma")
    );
    assert_eq!(
        has(AES_CLMUL),
        std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("ssse3")
    );
    assert_eq!(
        has(SHA_NI),
        std::arch::is_x86_feature_detected!("sha") && std::arch::is_x86_feature_detected!("ssse3")
    );
}
