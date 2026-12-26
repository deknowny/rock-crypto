//! Architecture-specific AES backend boundary.
//!
//! Only compiled with the `asm` feature, without `portable`, on AArch64 and x86_64.

#[cfg(target_arch = "aarch64")]
pub(super) mod aarch64;
#[cfg(target_arch = "x86_64")]
pub(super) mod x86_64;

/// Runs `$body` for each middle round, with its number in the constant `$round`. Written out
/// so that every round has only its own share of other work, such as GHASH, and no loop around it.
macro_rules! middle_rounds {
    ($rounds:expr, $round:ident, $body:block) => {
        middle_rounds!(@ $round, $body, 1, 2, 3, 4, 5, 6, 7, 8, 9);
        if $rounds == 14 {
            middle_rounds!(@ $round, $body, 10, 11, 12, 13);
        }
    };
    (@ $round:ident, $body:block, $($number:literal),*) => {
        $({
            const $round: usize = $number;
            $body
        })*
    };
}
pub(crate) use middle_rounds;
