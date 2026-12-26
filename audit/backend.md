# CPU dispatch without std

The dispatch cache contains public capabilities and an initialized bit. A
compare-exchange installs either the automatically detected capabilities or a
startup policy. If the first dispatch races with configuration, both paths
honor the installed value. Relaxed ordering is sufficient because the bits
carry the entire result and publish no other data.

On x86, leaf 0 bounds the basic CPUID leaves read. Leaf 1 must expose XSAVE,
OSXSAVE and AVX before XGETBV reads XCR0. An AVX2 kernel requires enabled XMM and
YMM state and the AVX2 CPUID bit. AVX-512 kernels additionally require enabled
opmask and both parts of ZMM state, plus the F, DQ and VL CPUID bits. The IFMA
kernel also requires its own CPUID bit. The wide AES-GCM kernels need the VAES and
VPCLMULQDQ bits (leaf 7, ECX) on top of AVX2, and AVX-512 F and BW for ZMM registers. The execution environment must keep
those capabilities and state enables valid on every CPU where the crate
instance can run. This matters for bare-metal initialization and task migration.
The P-256 multiplications need the BMI2 bit (leaf 7, EBX) and only general
registers, so no saved state; so do those of `bignum` on x86_64. The SHA-512 kernel needs AVX2, and the BMI1 and BMI2 bits. Other P-256 kernels, all on
AArch64 and the additions on x86_64, and those of `bignum` on AArch64 use base instructions on
general registers and ignore the policy.
Portable and baseline policies can be installed before dispatch without CPUID.
AArch64 uses the compiler's target features to establish instruction
availability. NEON must be enabled before dispatch can use SIMD or crypto kernels.

The dispatch code neither reads secret inputs nor buffers secret state.
The only other dispatch input is public length. The existing per-kernel
zeroization and constant-time analysis applies independently of the feature
source. See [AES](aes.md), [ChaCha20](chacha20-rfc.md), [Poly1305](poly1305-rfc.md)
and [SHA-2](sha2.md).

## Optimized code review

Reviewed Rust 1.100.1 release output with `--no-default-features --features asm`
on Linux x86_64 and AArch64. On x86_64 the hot path reads the cached word; its
zero case enters the cold probe. In the probe, the leaf bound and leaf 1 mask
guard XGETBV, followed by leaf 7 and the XCR0 masks. The final
`lock cmpxchg` publishes the result.

On generic AArch64 Linux the compiler emits the initialized NEON-only mask as
an immediate. AES, SHA-256, SHA-512 and ChaCha20 select their paths by
testing the cached word. The dispatch checks introduce no bounds-check
panic edges on either architecture. The slice and tail edges in the inspected
paths use public lengths. Explicit zero stores remain in the byte wipe loops
on both targets, with the compiler barriers retained.
