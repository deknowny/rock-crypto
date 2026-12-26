//! Manual backend selection for builds with `asm` and without `std` or `portable`.
//!
//! Call [`configure`] during platform startup, before using cryptographic
//! primitives. Every option uses public CPU capabilities and buffer lengths.
//! The choice applies to the whole crate instance. See `audit/backend.md`
//! for the detection and assembly review.

use core::sync::atomic::{AtomicU16, Ordering::Relaxed};

#[cfg(test)]
mod tests;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

const INITIALIZED: u16 = 1 << 15;
pub(crate) const BASELINE: u16 = 1;
#[cfg(target_arch = "aarch64")]
pub(crate) const AES: u16 = 1 << 1;
#[cfg(target_arch = "aarch64")]
pub(crate) const SHA2: u16 = 1 << 2;
#[cfg(target_arch = "aarch64")]
pub(crate) const SHA3: u16 = 1 << 3;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const AVX2: u16 = 1 << 1;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const AVX512: u16 = 1 << 2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const IFMA: u16 = 1 << 3;
/// AES-NI with `PCLMULQDQ` and `SSSE3` (XMM state only, so no XCR0 check
/// beyond the baseline SSE state every x86_64 OS saves).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const AES_CLMUL: u16 = 1 << 4;
/// The SHA extensions with `SSSE3`; XMM state only, like [`AES_CLMUL`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const SHA_NI: u16 = 1 << 5;
/// `VAES` and `VPCLMULQDQ` on YMM registers, with AVX2 and [`AES_CLMUL`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const VAES: u16 = 1 << 6;
/// The same on ZMM registers: [`VAES`] with AVX-512 F and BW.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const VAES512: u16 = 1 << 7;
/// BMI2: general registers only, so no XCR0 check either.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const BMI2: u16 = 1 << 8;
/// BMI1, like [`BMI2`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const BMI1: u16 = 1 << 9;
/// ADX with [`BMI2`].
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) const ADX: u16 = 1 << 10;

// The cache holds the complete decision, including an initialized portable
// result. Relaxed ordering suffices because the bits publish no other data.
static FEATURES: AtomicU16 = AtomicU16::new(0);

/// Instruction sets to permit when dispatching cryptographic operations.
///
/// The crate also checks whether the primitive has a kernel for the target
/// and whether the public input length meets the kernel's minimum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Backend {
    /// Use portable Rust implementations and skip runtime CPU detection. The exceptions
    /// are P-256, Curve25519 and modular arithmetic kernels of base instructions on general registers.
    Portable,
    /// Permit baseline kernels (NEON when enabled for the AArch64 target,
    /// or SSE2 and scalar kernels on x86_64, plus the AES-NI/`PCLMULQDQ`
    /// AES and AES-GCM, the SHA extension and the BMI2 P-256 and modular arithmetic kernels
    /// when CPUID reports them).
    /// ChaCha20 and ChaCha20-Poly1305 have no baseline kernel on x86_64: they use portable code there.
    Baseline,
    /// Permit AVX2 and baseline kernels, and `VAES` with `VPCLMULQDQ` on YMM
    /// registers when present. SHA-384 and SHA-512 have a kernel from here on, for CPUs
    /// that also have BMI1 and BMI2.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    /// Permit AVX-512 (F, DQ and VL), `VAES` with `VPCLMULQDQ` on ZMM registers
    /// and AVX2 when present, and baseline kernels.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512,
    /// Also permit kernels that require AVX-512 IFMA (none in this version).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512Ifma,
    /// Permit NEON and selected cryptographic extensions guaranteed by the target.
    #[cfg(target_arch = "aarch64")]
    Aarch64 {
        /// Permit ARMv8 AES instructions.
        aes: bool,
        /// Permit ARMv8 SHA-256 instructions.
        sha2: bool,
        /// Permit ARMv8.2 SHA-512 instructions and, for ChaCha20 on Apple, `XAR` of the SHA-3 extension
        /// (both in Rust's `sha3` target feature).
        sha3: bool,
    },
}

/// Failure to configure the crate's backend policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ConfigureError {
    /// Automatic dispatch or another call already initialized the policy.
    AlreadyConfigured,
    /// The target, CPU or execution environment lacks a requested feature.
    Unsupported,
}

/// Sets the dispatch policy once for the crate instance.
///
/// Returns [`ConfigureError::Unsupported`] if any requested capability is
/// unavailable, leaving initialization open. AArch64 checks compile-time
/// target features. On x86, optional vector backends check CPUID and XCR0.
/// Returns [`ConfigureError::AlreadyConfigured`] if dispatch has already
/// initialized the policy or another call has configured it. Call during
/// startup to avoid racing the first use of a backend.
pub fn configure(backend: Backend) -> Result<(), ConfigureError> {
    configure_inner(&FEATURES, backend)
}

fn configure_inner(cache: &AtomicU16, backend: Backend) -> Result<(), ConfigureError> {
    if cache.load(Relaxed) != 0 {
        return Err(ConfigureError::AlreadyConfigured);
    }

    let features = match backend {
        Backend::Portable => 0,
        Backend::Baseline => baseline() | (detect() & always_allowed()),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx2 => checked_features(AVX2, AVX2 | VAES)?,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx512 => checked_features(AVX512, AVX512 | AVX2 | VAES | VAES512)?,
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx512Ifma => {
            checked_features(AVX512 | IFMA, AVX512 | IFMA | AVX2 | VAES | VAES512)?
        }
        #[cfg(target_arch = "aarch64")]
        Backend::Aarch64 { aes, sha2, sha3 } => {
            let requested =
                (u16::from(aes) * AES) | (u16::from(sha2) * SHA2) | (u16::from(sha3) * SHA3);
            checked_features(requested, requested)?
        }
    };

    cache
        .compare_exchange(0, INITIALIZED | features, Relaxed, Relaxed)
        .map(|_| ())
        .map_err(|_| ConfigureError::AlreadyConfigured)
}

fn checked_features(required: u16, allowed: u16) -> Result<u16, ConfigureError> {
    let available = detect();
    if available & required != required {
        return Err(ConfigureError::Unsupported);
    }
    Ok(available & (BASELINE | always_allowed() | allowed))
}

/// Extensions every non-portable policy permits when the CPU has them.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const fn always_allowed() -> u16 {
    AES_CLMUL | SHA_NI | BMI1 | BMI2 | ADX
}

#[cfg(target_arch = "aarch64")]
const fn always_allowed() -> u16 {
    0
}

#[inline]
#[cfg(any(test, target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn has(feature: u16) -> bool {
    features(&FEATURES) & feature != 0
}

#[inline]
#[cfg(any(test, target_arch = "aarch64", target_arch = "x86_64"))]
fn features(cache: &AtomicU16) -> u16 {
    let cached = cache.load(Relaxed);
    if cached != 0 {
        cached
    } else {
        initialize(cache)
    }
}

#[cold]
#[cfg(any(test, target_arch = "aarch64", target_arch = "x86_64"))]
fn initialize(cache: &AtomicU16) -> u16 {
    let detected = INITIALIZED | detect();
    // If initialization races, all callers use the installed decision.
    match cache.compare_exchange(0, detected, Relaxed, Relaxed) {
        Ok(_) => detected,
        Err(installed) => installed,
    }
}

#[cfg(target_arch = "aarch64")]
const fn baseline() -> u16 {
    (cfg!(target_feature = "neon") as u16) * BASELINE
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const fn baseline() -> u16 {
    BASELINE
}

#[cfg(target_arch = "aarch64")]
fn detect() -> u16 {
    let extensions = ((cfg!(target_feature = "aes") as u16) * AES)
        | ((cfg!(target_feature = "sha2") as u16) * SHA2)
        | ((cfg!(target_feature = "sha3") as u16) * SHA3);
    if baseline() != 0 {
        BASELINE | extensions
    } else {
        0
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect() -> u16 {
    baseline() | x86::detect()
}
