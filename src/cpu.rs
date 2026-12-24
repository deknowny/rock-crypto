//! Public CPU capabilities used to enter architecture-specific kernels.

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn neon() -> bool {
    #[cfg(feature = "std")]
    {
        true // NEON is enabled by the supported hosted AArch64 ABIs.
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::BASELINE)
    }
}

/// Whether kernels on the SSE2 registers every x86_64 CPU has may be used: only a
/// [`crate::backend`] policy can forbid them.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn vector_baseline() -> bool {
    #[cfg(feature = "std")]
    {
        true
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::BASELINE)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::AVX2)
    }
}

/// AVX-512 F and VL, on top of [`avx2`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512() -> bool {
    if option_env!("ROCK_LAB").is_some() {
        return false;
    }
    #[cfg(feature = "std")]
    {
        avx2()
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::AVX512 | crate::backend::AVX2)
    }
}

/// The 52-bit multiplier of AVX-512, on top of [`avx512`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_ifma() -> bool {
    if option_env!("ROCK_LAB").is_some() {
        return false;
    }
    #[cfg(feature = "std")]
    {
        avx512() && std::arch::is_x86_feature_detected!("avx512ifma")
    }
    #[cfg(not(feature = "std"))]
    {
        avx512() && crate::backend::has(crate::backend::IFMA)
    }
}

/// SVE2. No [`crate::backend`] policy permits it, so without `std` this is false.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn sve2() -> bool {
    if option_env!("ROCK_LAB").is_some() {
        return false;
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sve2")
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn aes() -> bool {
    #[cfg(feature = "std")]
    {
        cfg!(target_feature = "aes") || std::arch::is_aarch64_feature_detected!("aes")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::AES)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn sha2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::SHA2)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn sha3() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::SHA3)
    }
}

/// AES-NI, `PCLMULQDQ` and `SSSE3` together: what the AES and AES-GCM
/// kernels use. Every CPU with AES-NI also has the other two, so they are
/// checked as one capability.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn aes_clmul() -> bool {
    #[cfg(feature = "std")]
    {
        (cfg!(all(
            target_feature = "aes",
            target_feature = "pclmulqdq",
            target_feature = "ssse3"
        ))) || (std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("ssse3"))
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::AES_CLMUL)
    }
}

/// `VAES` and `VPCLMULQDQ` on YMM registers, on top of [`aes_clmul`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn vaes() -> bool {
    #[cfg(feature = "std")]
    {
        aes_clmul()
            && avx2()
            && std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("vpclmulqdq")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::VAES)
    }
}

/// [`vaes`] on ZMM registers.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn vaes512() -> bool {
    #[cfg(feature = "std")]
    {
        vaes()
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::VAES512)
    }
}

/// `MULX` (BMI2), on general registers.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn bmi2() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::BMI2)
    }
}

/// The x86 SHA extensions with `SSSE3` (byte reversal and word alignment).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn sha_ni() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("sha") && std::arch::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::SHA_NI)
    }
}
