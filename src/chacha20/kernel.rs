//! ChaCha20 for the AEAD: single blocks of the keystream in one batch, and whole groups of blocks
//! together with Poly1305. The choice between the kernels depends on the CPU and on lengths.

use super::{BLOCK_LEN, KEY_LEN, NONCE_LEN, portable};
use crate::poly1305::Blocks;

#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
use super::asm::aarch64::lanes;
#[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
use super::asm::x86_64::{lanes, xor_blocks_sse2};

/// The most blocks that [`Kernel::blocks`] is asked for, unless [`Kernel::is_wide`].
pub(crate) const MOST_BLOCKS: usize = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
{
    9
} else {
    5
};
/// The same for any kernel and length.
pub(crate) const MOST_BLOCKS_WIDE: usize = if cfg!(target_arch = "x86_64") {
    17
} else {
    MOST_BLOCKS
};

/// The kernels for one CPU. The variants for vector instructions exist only if the CPU has them:
/// [`Kernel::best`] and [`Kernel::available`] check that.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kernel {
    Portable,
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    Neon,
    /// Eight blocks at once with NEON, on Apple's cores.
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    NeonEight,
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
    Sve2,
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    Sse2,
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    Avx2,
    /// Eight blocks at once with AVX-512VL.
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    Avx512Vl,
    /// Sixteen, and eight blocks at once in Poly1305 with AVX-512 IFMA.
    #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
    Avx512,
}

impl Kernel {
    #[inline]
    pub(crate) fn best() -> Self {
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
        {
            if crate::cpu::sve2() {
                return Self::Sve2;
            }
            if crate::cpu::neon() {
                return if match option_env!("ROCK_LAB") {
                    Some(lab) => lab.len() == 5,
                    None => cfg!(target_vendor = "apple"),
                } {
                    Self::NeonEight
                } else {
                    Self::Neon
                };
            }
        }
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
        {
            if crate::cpu::avx512() {
                return if crate::cpu::avx512_ifma() {
                    Self::Avx512
                } else {
                    Self::Avx512Vl
                };
            }
            if crate::cpu::avx2() {
                return Self::Avx2;
            }
            if crate::cpu::vector_baseline() {
                return Self::Sse2;
            }
        }
        Self::Portable
    }

    /// Every kernel that this CPU can run.
    #[cfg(test)]
    pub(crate) fn available() -> std::vec::Vec<Self> {
        #[cfg_attr(
            any(
                not(feature = "asm"),
                feature = "portable",
                not(any(target_arch = "aarch64", target_arch = "x86_64"))
            ),
            allow(unused_mut)
        )]
        let mut out = std::vec![Self::Portable];
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
        {
            if crate::cpu::neon() {
                out.push(Self::Neon);
                out.push(Self::NeonEight);
            }
            if crate::cpu::sve2() {
                out.push(Self::Sve2);
            }
        }
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
        {
            if crate::cpu::vector_baseline() {
                out.push(Self::Sse2);
            }
            if crate::cpu::avx2() {
                out.push(Self::Avx2);
            }
            if crate::cpu::avx512() {
                out.push(Self::Avx512Vl);
            }
            if crate::cpu::avx512_ifma() {
                out.push(Self::Avx512);
            }
        }
        out
    }

    /// How many of the `whole` blocks of a message to handle outside the groups. The others are
    /// whole groups. With block 0 and, if there is one, the `partial` block at the end, they fit
    /// in one call of [`Self::blocks`].
    #[inline]
    pub(crate) fn blocks_before_groups(self, whole: usize, partial: bool) -> usize {
        let (at_once, group) = match self {
            Self::Portable => (4, 4),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Neon | Self::Sve2 => (5, 4),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::NeonEight => (8, 8),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Sse2 => (4, 4),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx2 | Self::Avx512Vl => (8, 8),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512 => (16, 16),
        };
        if 1 + whole + usize::from(partial) <= at_once {
            whole
        } else {
            whole % group
        }
    }

    /// Whether a message of `len` bytes needs the 16-block kernels, which need more room for
    /// keystream and more stack than the others.
    #[inline]
    pub(crate) fn is_wide(self, len: usize) -> bool {
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
        if matches!(self, Self::Avx512) {
            // Up to here, block 0 and the message are eight blocks.
            return len > 7 * BLOCK_LEN;
        }
        let _ = len;
        false
    }

    /// The keystream blocks with the first `used` of the counters. `out` is zero before; after it
    /// other blocks than these may hold keystream as well, which nobody may use.
    #[inline]
    pub(crate) fn blocks<const BLOCKS: usize>(
        self,
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counters: &[u32; BLOCKS],
        used: usize,
        out: &mut [[u8; BLOCK_LEN]; BLOCKS],
    ) {
        // Runs a kernel if there is room for all its blocks. Returns how many it has done.
        #[cfg(all(
            feature = "asm",
            not(feature = "portable"),
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        macro_rules! run {
            ($($kernel:ident)::+) => {
                match (counters.first_chunk(), out.as_flattened_mut().first_chunk_mut()) {
                    (Some(counters), Some(out)) => {
                        // SAFETY: the CPU has the features, or `self` would be another variant.
                        unsafe { $($kernel)::+(key, nonce, counters, out) };
                        counters.len()
                    }
                    _ => 0,
                }
            };
        }
        let done = match self {
            Self::Portable => 0,
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Neon | Self::NeonEight if used <= 2 => run!(lanes::two::some_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::NeonEight if used > 5 => run!(lanes::eight::some_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Neon | Self::NeonEight => run!(lanes::five::some_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Sve2 => run!(lanes::xar_five::some_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Sse2 => run!(xor_blocks_sse2),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx2 if used <= 2 => run!(lanes::avx2::two_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx2 if used <= 4 => run!(lanes::avx2::four_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx2 if used <= 6 => run!(lanes::avx2::six_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx2 => run!(lanes::avx2::some_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512Vl | Self::Avx512 if used <= 2 => run!(lanes::avx512vl::two_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512Vl | Self::Avx512 if used <= 4 => run!(lanes::avx512vl::four_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512Vl | Self::Avx512 if used <= 6 => run!(lanes::avx512vl::six_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512 if used > 8 => run!(lanes::avx512::some_blocks),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512Vl | Self::Avx512 => run!(lanes::avx512vl::some_blocks),
        };
        for (block, &counter) in out.iter_mut().zip(counters).take(used).skip(done) {
            *block = portable::block(key, counter, nonce);
        }
    }

    /// XORs the keystream from block `counter` on into `groups`, a multiple of the group length,
    /// and absorbs the ciphertext: when sealing `before`, whole blocks of ciphertext in front of
    /// the groups, and the groups after encryption, when `OPEN` the groups before decryption.
    #[inline]
    pub(crate) fn groups_with_tag<const OPEN: bool>(
        self,
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counter: u32,
        before: &[u8],
        groups: &mut [u8],
        tag: &mut Blocks,
    ) {
        if groups.is_empty() {
            // The kernels would prepare their state all the same, in time and stack that a short
            // message does not have.
            return tag.absorb(before);
        }
        // Runs a kernel. When sealing it leaves the last group, or `before` if there are no
        // groups, to be absorbed.
        #[cfg(all(
            feature = "asm",
            not(feature = "portable"),
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        macro_rules! run {
            ($kernel:ident) => {{
                let (groups, rest) = groups.as_chunks_mut::<{ lanes::$kernel::GROUP_LEN }>();
                debug_assert!(rest.is_empty());
                // SAFETY: the CPU has the features, or `self` would be another variant.
                unsafe {
                    lanes::$kernel::groups_with_tag::<OPEN>(
                        key, nonce, counter, before, groups, tag,
                    );
                }
                if !OPEN {
                    tag.absorb(groups.last().map_or(before, |group| group));
                }
            }};
        }
        match self {
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Neon => run!(four),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::NeonEight => run!(eight),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "aarch64"))]
            Self::Sve2 => run!(xar),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx2 => run!(avx2),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512Vl => run!(avx512vl),
            #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
            Self::Avx512 => {
                let groups = groups.as_chunks_mut().0;
                // SAFETY: the CPU has the features, or `self` would be another variant.
                unsafe {
                    lanes::avx512::groups_with_tag::<OPEN>(
                        key, nonce, counter, before, groups, tag,
                    );
                }
            }
            // One after the other, a group at a time so that it stays in the first cache.
            _ => {
                tag.absorb(before);
                for (index, group) in groups.chunks_mut(4 * BLOCK_LEN).enumerate() {
                    if OPEN {
                        tag.absorb(group);
                    }
                    self.xor_four(key, nonce, counter.wrapping_add(4 * index as u32), group);
                    if !OPEN {
                        tag.absorb(group);
                    }
                }
            }
        }
    }

    /// Four consecutive blocks without interleaving.
    fn xor_four(
        self,
        key: &[u8; KEY_LEN],
        nonce: &[u8; NONCE_LEN],
        counter: u32,
        group: &mut [u8],
    ) {
        #[cfg(all(feature = "asm", not(feature = "portable"), target_arch = "x86_64"))]
        if let (Self::Sse2, Some(group)) = (self, group.first_chunk_mut()) {
            let counters = super::asm::vertical::counters_from(counter);
            // SAFETY: every x86_64 CPU has SSE2.
            return unsafe { xor_blocks_sse2(key, nonce, &counters, group) };
        }
        super::apply_keystream_portable(key, nonce, counter, group);
    }
}
