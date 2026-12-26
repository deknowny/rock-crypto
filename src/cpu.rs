//! Public CPU capabilities used to enter architecture-specific kernels.
//!
//! # A switch for the checks
//!
//! A machine runs the best kernel that it has, so the checks would never see the others.
//! `RUSTFLAGS='--cfg rock_check_only_kernel="NAME"'` hides what is better than `NAME`. It is no feature,
//! which any crate of a program could turn on, and no variable that the library reads when it runs:
//! only who builds the whole program can set it. A name of AArch64 does not compile for x86_64 and the other way
//! round, but a misspelt one hides nothing and gives no warning: `scripts/kernels.py` and `scripts/residue.py` know the names.
//!
//! - `scalar`: no AVX2 and nothing that builds on it, the code for a baseline x86_64 CPU; no ADX either;
//! - `avx2`: no AVX-512;
//! - `neon5`, `neon8`: no SVE2, no `XAR`, and that number of ChaCha20 blocks at a time; AES-CTR
//!   without `EOR3`;
//! - `xar`: no SVE2, but `XAR` of the SHA-3 extension as on the CPUs of Apple;
//! - `avx512vl`, `sve2`: hide nothing, but the tests fail if the kernel is not used.
//!
//! `--cfg rock_check_only_no_xar` replaces `XAR` of the SHA-3 extension in ChaCha20 by an XOR and two shifts, and builds
//! that kernel without the extension, so that the compiler cannot put the instruction back. Valgrind does not know it.
//!
//! For powers modulo an odd number, `--cfg rock_check_only_assume_adx` uses `ADCX` and `ADOX` without asking the
//! CPU: Valgrind runs them but does not report them. `--cfg rock_check_only_portable_ifma` takes the code for
//! AVX-512 IFMA on every x86_64 CPU, with portable Rust for the instructions, which Valgrind does not know.
//!
//! `--cfg rock_check_only_stack_use` makes ChaCha20 and Poly1305 clear almost no stack, so that a check can
//! see how much it uses.

#[cfg(all(
    not(target_arch = "x86_64"),
    any(
        rock_check_only_kernel = "scalar",
        rock_check_only_kernel = "avx2",
        rock_check_only_kernel = "avx512vl"
    )
))]
compile_error!("this value of rock_check_only_kernel is for x86_64");
#[cfg(all(
    not(target_arch = "aarch64"),
    any(
        rock_check_only_kernel = "neon5",
        rock_check_only_kernel = "neon8",
        rock_check_only_kernel = "xar",
        rock_check_only_kernel = "sve2"
    )
))]
compile_error!("this value of rock_check_only_kernel is for AArch64");

/// Whether a check hides AVX2, and with it AVX-512.
#[cfg(target_arch = "x86_64")]
const HIDE_AVX2: bool = cfg!(rock_check_only_kernel = "scalar");
/// Whether a check hides AVX-512.
#[cfg(target_arch = "x86_64")]
const HIDE_AVX512: bool = HIDE_AVX2 || cfg!(rock_check_only_kernel = "avx2");
/// Whether a check hides SVE2.
#[cfg(target_arch = "aarch64")]
const HIDE_SVE2: bool = cfg!(any(
    rock_check_only_kernel = "neon5",
    rock_check_only_kernel = "neon8",
    rock_check_only_kernel = "xar"
));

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

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2() -> bool {
    if HIDE_AVX2 {
        return false;
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::AVX2)
    }
}

/// AVX-512 F and VL, which has the new instructions on YMM registers. The policy of
/// [`crate::backend`] asks for DQ too.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512vl() -> bool {
    if HIDE_AVX512 {
        return false;
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::AVX512)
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

/// `EOR3` of the SHA-3 extension, for AES-CTR.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn eor3() -> bool {
    const HIDDEN: bool = cfg!(any(
        rock_check_only_kernel = "neon5",
        rock_check_only_kernel = "neon8"
    ));
    !HIDDEN && sha3()
}

/// SVE2, of which the kernels use `XAR` on the NEON registers. Without `std` only a target that
/// guarantees it counts.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn sve2() -> bool {
    if HIDE_SVE2 {
        return false;
    }
    #[cfg(feature = "std")]
    {
        cfg!(target_feature = "sve2") || std::arch::is_aarch64_feature_detected!("sve2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sve2") && crate::backend::has(crate::backend::BASELINE)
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
    if HIDE_AVX2 {
        return false;
    }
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
    if HIDE_AVX512 {
        return false;
    }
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

/// [`vaes`] for AES-CTR, whose kernels are for XMM and YMM registers. `--cfg rock_gcm_width="xmm"`
/// turns it off, see [`Width::widest`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn vaes_ctr() -> bool {
    !cfg!(rock_gcm_width = "xmm") && vaes()
}

/// The widest registers that the kernels of AES-GCM may use.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, PartialOrd)]
pub(crate) enum Width {
    Xmm,
    /// What [`vaes`] stands for.
    Ymm,
    /// What [`vaes512`] stands for.
    Zmm,
}

#[cfg(target_arch = "x86_64")]
impl Width {
    /// The widest that the CPU and the system have; [`Width::Xmm`] says nothing about the CPU.
    ///
    /// `--cfg rock_gcm_width="xmm"` or `"ymm"` keeps the kernels narrower, to check and measure them on
    /// a machine with wider registers. Nothing sets it otherwise. A misspelt value changes nothing and
    /// gives no error, so `scripts/kernels.py` compares the width with the one it expects.
    pub(crate) fn widest() -> Self {
        if cfg!(rock_gcm_width = "xmm") {
            Self::Xmm
        } else if vaes512() && !cfg!(rock_gcm_width = "ymm") {
            Self::Zmm
        } else if vaes() {
            Self::Ymm
        } else {
            Self::Xmm
        }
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

/// `ADCX` and `ADOX`, on general registers, with [`bmi2`].
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
#[inline]
pub(crate) fn adx() -> bool {
    if HIDE_AVX2 {
        return false;
    }
    if cfg!(rock_check_only_assume_adx) {
        return bmi2();
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("adx") && bmi2()
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::ADX)
    }
}

/// AVX-512 F and IFMA, on ZMM registers. The policy of [`crate::backend`] asks for DQ and VL too.
#[cfg(all(target_arch = "x86_64", target_pointer_width = "64", not(miri)))]
#[cfg_attr(rock_check_only_portable_ifma, allow(dead_code))]
#[inline]
pub(crate) fn ifma() -> bool {
    if HIDE_AVX512 {
        return false;
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512ifma")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::IFMA)
    }
}

/// `ANDN` (BMI1), on general registers.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn bmi1() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("bmi1")
    }
    #[cfg(not(feature = "std"))]
    {
        crate::backend::has(crate::backend::BMI1)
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
