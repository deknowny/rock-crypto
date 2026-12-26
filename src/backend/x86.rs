//! CPUID/XCR0 dispatch for x86 targets without the standard library.

#[cfg(target_arch = "x86")]
use core::arch::x86::{__cpuid, __cpuid_count, _xgetbv};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

use super::{ADX, AES_CLMUL, AVX2, AVX512, BMI1, BMI2, IFMA, SHA_NI, VAES, VAES512};

// Leaf 1 ECX: PCLMULQDQ, SSSE3, AES-NI.
pub(super) const AES_CLMUL_BITS: u32 = (1 << 1) | (1 << 9) | (1 << 25);
// Leaf 1 ECX: SSSE3; leaf 7 subleaf 0 EBX: SHA.
pub(super) const SSSE3_BIT: u32 = 1 << 9;
pub(super) const SHA_BIT: u32 = 1 << 29;
// Leaf 7 subleaf 0 EBX: BMI1, BMI2.
pub(super) const BMI1_BIT: u32 = 1 << 3;
pub(super) const BMI2_BITS: u32 = 1 << 8;
// Leaf 7 subleaf 0 EBX: ADX.
pub(super) const ADX_BIT: u32 = 1 << 19;
// Leaf 1 ECX: XSAVE, OSXSAVE, AVX.
pub(super) const AVX_PREREQUISITES: u32 = (1 << 26) | (1 << 27) | (1 << 28);
// Leaf 7 subleaf 0 EBX: AVX2, AVX-512 F/DQ/VL, AVX-512 IFMA.
pub(super) const AVX2_BIT: u32 = 1 << 5;
pub(super) const AVX512_BITS: u32 = (1 << 16) | (1 << 17) | (1 << 31);
pub(super) const IFMA_BIT: u32 = 1 << 21;
// Leaf 7 subleaf 0 ECX: VAES, VPCLMULQDQ; EBX: AVX-512 BW.
pub(super) const VAES_BITS: u32 = (1 << 9) | (1 << 10);
pub(super) const AVX512BW_BIT: u32 = 1 << 30;
// XCR0 enables saving XMM/YMM, then opmask and the full ZMM register file.
pub(super) const AVX_STATE: u64 = (1 << 1) | (1 << 2);
pub(super) const AVX512_STATE: u64 = AVX_STATE | (1 << 5) | (1 << 6) | (1 << 7);

/// Probes only leaves the CPU implements and reads XCR0 only with OSXSAVE.
pub(super) fn detect() -> u16 {
    // SAFETY: Rust's supported x86 and x86_64 CPUs implement CPUID. Leaf 0
    // bounds the requested leaves, and the OSXSAVE bit confirms that XGETBV
    // can read XCR0 (index 0). CPUID intrinsics require unsafe on our MSRV.
    unsafe {
        let max_leaf = __cpuid(0).eax;
        let ecx = __cpuid(1).ecx;
        let mut features = if ecx & AES_CLMUL_BITS == AES_CLMUL_BITS {
            AES_CLMUL
        } else {
            0
        };
        if max_leaf < 7 {
            return features;
        }
        let leaf7 = __cpuid_count(7, 0);
        let ebx = leaf7.ebx;
        if ebx & SHA_BIT != 0 && ecx & SSSE3_BIT != 0 {
            features |= SHA_NI;
        }
        if ebx & BMI1_BIT != 0 {
            features |= BMI1;
        }
        if ebx & BMI2_BITS != 0 {
            features |= BMI2;
            if ebx & ADX_BIT != 0 {
                features |= ADX;
            }
        }
        if ecx & AVX_PREREQUISITES == AVX_PREREQUISITES {
            features |= vector_features(ebx, _xgetbv(0));
            features |= vaes_features(features, ebx, leaf7.ecx);
        }
        features
    }
}

pub(super) fn vector_features(ebx: u32, xcr0: u64) -> u16 {
    let mut features = 0;
    if xcr0 & AVX_STATE == AVX_STATE && ebx & AVX2_BIT != 0 {
        features |= AVX2;
    }
    if xcr0 & AVX512_STATE == AVX512_STATE && ebx & AVX512_BITS == AVX512_BITS {
        features |= AVX512;
        if ebx & IFMA_BIT != 0 {
            features |= IFMA;
        }
    }
    features
}

/// The wide AES kernels, given the other features. They also run the XMM code for the rest of a
/// message, hence `AES_CLMUL`.
pub(super) fn vaes_features(features: u16, ebx: u32, ecx: u32) -> u16 {
    const NEEDED: u16 = AES_CLMUL | AVX2;
    if ecx & VAES_BITS != VAES_BITS || features & NEEDED != NEEDED {
        0
    } else if features & AVX512 != 0 && ebx & AVX512BW_BIT != 0 {
        VAES | VAES512
    } else {
        VAES
    }
}
