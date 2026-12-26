//! Looks for secrets that an operation leaves on the stack and in the vector registers.
//!
//! The stack below the caller is painted, the operation runs there, and then the same stack is
//! searched for any 8 consecutive bytes of the known secrets. The secrets themselves live on the
//! heap, and results are used by reference: taking a value out of a `Result` (`unwrap`, `?`) moves it,
//! and the old place keeps a copy that only the caller could wipe.
//!
//! Anything on the stack is a failure. Registers are only printed: the crate does not clear them.

use std::hint::black_box;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rock::aead::{aes_gcm, chacha20poly1305 as chapoly, xchacha20poly1305 as xchapoly};
use rock::aes::modes;
use rock::sha2::{Sha256, Sha512};
use rock::{
    aes, chacha20, dh, ecdh, ecdsa, ed25519, hkdf, hmac, mlkem, poly1305, sha1, srp, x25519,
};

#[path = "../width.rs"]
mod width;

const DEPTH: usize = 256 * 1024;
/// The far end of the stack that is looked at, where the search for the deepest used byte does not begin:
/// [`copy_stack`] itself writes there when it makes its frame, more with Rust 1.89 on AArch64 than with others.
const FAR_END: usize = 4096;
const REGISTERS: usize = 32 * 16;

static FAILED: AtomicBool = AtomicBool::new(false);

const LENGTHS: [usize; 20] = [
    0, 16, 40, 64, 65, 100, 127, 128, 200, 255, 256, 300, 320, 321, 511, 512, 577, 1100, 1350, 3001,
];
/// The length for the operation, which cannot capture it.
static LEN: AtomicUsize = AtomicUsize::new(0);

#[inline(never)]
fn paint() {
    // A little deeper than what is copied, because the two frames differ.
    let mut area = [MaybeUninit::<u8>::uninit(); DEPTH + FAR_END];
    for byte in &mut area {
        // SAFETY: a valid place of the array.
        unsafe { std::ptr::write_volatile(byte.as_mut_ptr(), 0xa5) };
    }
    black_box(&mut area);
}

/// Copies the stack that the operation used; `out` is allocated before the operation.
#[inline(never)]
fn copy_stack(out: &mut [u8]) {
    let mut area = [MaybeUninit::<u8>::uninit(); DEPTH];
    let start: *const u8 = black_box(&mut area).as_ptr().cast();
    for (i, byte) in out.iter_mut().enumerate() {
        // SAFETY: inside the array. Its bytes were written by `paint` or by the operation; the
        // compiler does not know that, so the read is volatile and its address is opaque.
        *byte = unsafe { std::ptr::read_volatile(start.add(i)) };
    }
}

#[inline(always)]
fn copy_registers(out: &mut [u8; REGISTERS]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: writes 16 registers of 16 bytes into the 512-byte array.
    unsafe {
        std::arch::asm!(
            "movups [{0}], xmm0", "movups [{0} + 16], xmm1", "movups [{0} + 32], xmm2",
            "movups [{0} + 48], xmm3", "movups [{0} + 64], xmm4", "movups [{0} + 80], xmm5",
            "movups [{0} + 96], xmm6", "movups [{0} + 112], xmm7", "movups [{0} + 128], xmm8",
            "movups [{0} + 144], xmm9", "movups [{0} + 160], xmm10", "movups [{0} + 176], xmm11",
            "movups [{0} + 192], xmm12", "movups [{0} + 208], xmm13", "movups [{0} + 224], xmm14",
            "movups [{0} + 240], xmm15", in(reg) out.as_mut_ptr(), options(nostack),
        );
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: writes 32 registers of 16 bytes into the 512-byte array.
    unsafe {
        std::arch::asm!(
            "stp q0, q1, [{0}]", "stp q2, q3, [{0}, #32]", "stp q4, q5, [{0}, #64]",
            "stp q6, q7, [{0}, #96]", "stp q8, q9, [{0}, #128]", "stp q10, q11, [{0}, #160]",
            "stp q12, q13, [{0}, #192]", "stp q14, q15, [{0}, #224]", "stp q16, q17, [{0}, #256]",
            "stp q18, q19, [{0}, #288]", "stp q20, q21, [{0}, #320]", "stp q22, q23, [{0}, #352]",
            "stp q24, q25, [{0}, #384]", "stp q26, q27, [{0}, #416]", "stp q28, q29, [{0}, #448]",
            "stp q30, q31, [{0}, #480]", in(reg) out.as_mut_ptr(), options(nostack),
        );
    }
}

/// Whether 8 bytes of memory are the piece, in either byte order of 64-bit or 32-bit words (hash
/// functions read big-endian words), or one of its 32-bit words twice, which is how vector code
/// spreads a key over the lanes. Words below 2^16 are too common for the last rule.
fn holds(window: &[u8], piece: &[u8]) -> bool {
    let (low, high) = window.split_at(4);
    window == piece
        || window.iter().eq(piece.iter().rev())
        || low.iter().eq(piece[..4].iter().rev()) && high.iter().eq(piece[4..].iter().rev())
        || low == high && low[2..] != [0, 0] && (low == &piece[..4] || low == &piece[4..])
}

/// How many 8-byte pieces of `secret` are present in `memory`.
fn pieces(memory: &[u8], secret: &[u8]) -> usize {
    // Most of the stack still has the paint, and the keystream of a message is a long secret.
    let written = |window: &&[u8]| window.iter().any(|&byte| byte != 0xa5);
    let windows: Vec<&[u8]> = memory.windows(8).filter(written).collect();
    secret
        .chunks_exact(8)
        .filter(|piece| windows.iter().any(|window| holds(window, piece)))
        .count()
}

/// With `RESIDUE_OFFSETS` set, prints how far below the caller's frame each piece lies, to find the
/// function that left it.
fn offsets(what: &str, stack: &[u8], secret: &[u8]) {
    if std::env::var_os("RESIDUE_OFFSETS").is_none() {
        return;
    }
    for (index, piece) in secret.chunks_exact(8).enumerate().take(16) {
        let found: Vec<usize> = (0..stack.len() - 7)
            .filter(|&at| holds(&stack[at..at + 8], piece))
            .map(|at| DEPTH - at)
            .collect();
        println!("    {what} piece {index}: {found:?}");
    }
}

/// Runs the operation below 512 unused bytes. [`copy_stack`] saves registers where the frame of the
/// operation would start otherwise, and a copy of a secret there would not be found: with a direct call
/// the search in `main` misses its own probe on x86_64 at `opt-level` 1, `s` and `z`. The saved registers
/// take up to 56 bytes there and 160 on AArch64; the rest is a margin.
#[inline(never)]
fn run(operation: fn(&[u8], &mut Vec<u8>), input: &[u8], result: &mut Vec<u8>) {
    let mut gap = [0u8; 512];
    black_box(&mut gap);
    operation(input, result);
    black_box(&mut gap);
}

/// With the argument `kernels` only the operations are checked that have kernels which
/// `rock_check_only_kernel` chooses: ChaCha20, Poly1305, AES-CTR and modular powers.
fn skipped(name: &str) -> bool {
    let only_kernels = std::env::args()
        .nth(1)
        .is_some_and(|only| only == "kernels");
    only_kernels
        && !["chacha", "poly1305", "ctr", "dh ", "srp "]
            .iter()
            .any(|part| name.contains(part))
}

/// `operation` gets the secret and the place for its result, both on the heap.
fn check(name: &str, secret: &[u8], operation: fn(&[u8], &mut Vec<u8>)) {
    check_part(name, secret, secret, operation);
}

/// The same when only `part` of the operation's input is secret.
fn check_part(name: &str, input: &[u8], part: &[u8], operation: fn(&[u8], &mut Vec<u8>)) {
    if skipped(name) {
        return;
    }
    let operation = black_box(operation);
    let mut stack = vec![0u8; DEPTH];
    let mut registers = Box::new([0u8; REGISTERS]);
    let mut result = Vec::with_capacity(4096);
    paint();
    run(operation, input, &mut result);
    copy_registers(&mut registers);
    copy_stack(&mut stack);
    let total = part.len() / 8;
    let (secrets, results) = (pieces(&stack, part), pieces(&stack, &result));
    println!(
        "{name}: secret {secrets}/{total} on the stack, {}/{total} in registers; result {results}/{} on the stack",
        pieces(&registers[..], part),
        result.len() / 8,
    );
    if secrets + results > 0 {
        FAILED.store(true, Ordering::Relaxed);
    }
    offsets("secret", &stack, part);
    offsets("result", &stack, &result);
}

/// What the clearing itself needs below its area: at most the return address of its call of `memset`.
const RETURN_ADDRESS: usize = 8;

/// Whether the stack that `operation` leaves overwritten reaches as deep as what it used: below a run
/// of `cleared` zeros there may only be what the clearing itself needs. Unlike the search for secrets
/// this does not depend on what the frames of one build happen to hold.
///
/// What it does not see:
/// - The [`RETURN_ADDRESS`] directly below the zeros passes, whatever it holds.
/// - Stack counts as used only from 16 consecutive bytes without the paint, 0xa5. Shorter writes
///   below that are missed.
/// - `cleared` is less than what the crate clears, because dropping a key writes to the upper end of
///   the area again: by 1 KiB for ML-KEM, key setups and P-256 and P-384, by 512 bytes for loading a
///   P-256 or P-384 key. Sealing and opening have areas of 1 to 3 KiB, of which 512 bytes are asked
///   for. A constant in the crate could shrink by the difference unnoticed, as long as it still covers
///   what this build uses.
fn check_depth(name: &str, input: &[u8], cleared: usize, operation: fn(&[u8], &mut Vec<u8>)) {
    if skipped(name) {
        return;
    }
    let operation = black_box(operation);
    let mut stack = vec![0u8; DEPTH];
    // The input is also the message of the operations that work in place.
    let mut result = Vec::with_capacity(8192);
    result.extend_from_slice(input);
    paint();
    run(operation, input, &mut result);
    copy_stack(&mut stack);
    // The deepest byte comes first. On x86_64 functions with large frames, as here for the copy,
    // write eight zeros to every page, which do not count.
    let used = stack[FAR_END..]
        .windows(16)
        .position(|bytes| !bytes.contains(&0xa5));
    let used = used.map_or(DEPTH, |used| FAR_END + used);
    let mut at = None;
    let mut zeros = 0;
    for (index, &byte) in stack.iter().enumerate().skip(used) {
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        if zeros == cleared {
            at = Some(index + 1 - zeros);
            break;
        }
    }
    let total = DEPTH - used;
    let below = at.map(|at| at - used);
    match below {
        Some(below) => println!("{name}: {total} bytes of stack, {below} below the cleared ones"),
        None => println!("{name}: {total} bytes of stack, no cleared run of {cleared} bytes"),
    }
    if below.is_none_or(|below| below > RETURN_ADDRESS) {
        FAILED.store(true, Ordering::Relaxed);
    }
}

/// The code that runs, and with it the stack that is used, depends on the CPU.
fn print_cpu() {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let line = |start: &str| info.lines().find(|line| line.starts_with(start));
    if let Some(name) = line("model name").or(line("CPU part")) {
        println!("{name}");
    }
    #[cfg(target_arch = "x86_64")]
    println!(
        "avx2 {}, vaes {}, avx512vl {}, avx512bw {}, avx512ifma {}",
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("vaes"),
        is_x86_feature_detected!("avx512vl"),
        is_x86_feature_detected!("avx512bw"),
        is_x86_feature_detected!("avx512ifma"),
    );
    width::check();
}

/// Distinct bytes everywhere, so that a match is not a coincidence.
fn secret(len: usize) -> Vec<u8> {
    let mut state = 0x1234_5678_9abc_def1u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8 & 0x7f
        })
        .collect()
}

#[inline(never)]
fn leaves_a_copy(secret: &[u8], _: &mut Vec<u8>) {
    let copy: [u8; 32] = secret.try_into().unwrap();
    black_box(&copy);
}

/// `srp` gets the password hash from its hash function. This one takes it from the heap, so that
/// only `srp` can have left what is found.
struct FixedHashes;
static PASSWORD_HASH: OnceLock<Vec<u8>> = OnceLock::new();

impl srp::SrpHash for FixedHashes {
    fn sha256(&self, parts: &[&[u8]]) -> [u8; 32] {
        // The last step of PH2 is the only call with 64 bytes between two salts.
        if parts.len() == 3 && parts[1].len() == 64 {
            return PASSWORD_HASH.get().unwrap()[..].try_into().unwrap();
        }
        [0x5c; 32]
    }

    fn pbkdf2_hmac_sha512(&self, _: &[u8], _: &[u8], _: u32, out: &mut [u8; 64]) {
        out.fill(0x3a);
    }
}

/// The key on the heap. `chacha20` takes it by value: an array would be a copy of the caller.
struct HeapKey<'a>(&'a [u8]);

impl From<HeapKey<'_>> for chacha20::Key {
    #[inline(never)]
    fn from(key: HeapKey<'_>) -> Self {
        Self::new(key.0.try_into().unwrap())
    }
}

impl From<HeapKey<'_>> for poly1305::Key {
    #[inline(never)]
    fn from(key: HeapKey<'_>) -> Self {
        Self::new(key.0.try_into().unwrap())
    }
}

/// The key, and the key combined with the two pads of HMAC.
fn with_pads(key: &[u8]) -> Vec<u8> {
    [0, 0x36, 0x5c]
        .iter()
        .flat_map(|pad| key.iter().map(move |byte| byte ^ pad))
        .collect()
}

/// The key of Poly1305, and what the code computes from its first half: the clamped `r` in two words
/// `r0` and `r1` of 64 bits, `5 r1 / 4`, and `r` in limbs of 44 bits, a common form.
fn with_limbs(key: &[u8]) -> Vec<u8> {
    let r = u128::from_le_bytes(key[..16].try_into().unwrap());
    let r = r & 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffff;
    let mut out = key.to_vec();
    out.extend_from_slice(&r.to_le_bytes());
    let r1 = (r >> 64) as u64;
    out.extend_from_slice(&(r1 / 4 * 5).to_le_bytes());
    for limb in [r, r >> 44, r >> 88] {
        out.extend_from_slice(&(limb as u64 & 0xfff_ffff_ffff).to_le_bytes());
    }
    out
}

/// The key of AES-GCM with what follows from it: `H`, as it is and in the form that GHASH stores
/// (multiplied by `x` in the field of RFC 8452), and the mask of the tag for the nonce `[1; 12]`.
/// The higher powers of `H` and the later round keys are not searched for.
fn with_hash_key(key: &[u8]) -> Vec<u8> {
    let cipher = aes::Aes256::from_slice(key).unwrap();
    let mut h = [0; 16];
    cipher.encrypt_block(&mut h);
    let mut mask = [1; 16];
    mask[12..].copy_from_slice(&1u32.to_be_bytes());
    cipher.encrypt_block(&mut mask);
    let value = u128::from_be_bytes(h);
    let reduction = (0b11 << 126) | (1 << 121) | 1;
    let stored = (value << 1) ^ if value >> 127 == 1 { reduction } else { 0 };
    [key, &h, &stored.to_le_bytes(), &mask].concat()
}

/// The key of XChaCha20-Poly1305, the key for the nonce `[1; 24]`, and that of Poly1305 there.
fn with_message_key(key: &[u8]) -> Vec<u8> {
    let message_key = chacha20::hchacha20(key.try_into().unwrap(), &[1; 16]);
    let mut nonce = [1; 12];
    nonce[..4].fill(0);
    let block = chacha20::keystream_block(HeapKey(&message_key), 0, nonce);
    [key, &message_key, &with_limbs(&block[..32])].concat()
}

/// The keystream for `len` bytes from the counter 1 on. One byte of plaintext reveals as much of it, so it
/// is as secret as the message.
fn keystream(key: &[u8], nonce: [u8; 12], len: usize) -> Vec<u8> {
    let blocks = 1..=len.div_ceil(64) as u32;
    let mut out: Vec<u8> = blocks
        .flat_map(|counter| chacha20::keystream_block(HeapKey(key), counter, nonce))
        .collect();
    out.truncate(len);
    out
}

/// What ChaCha20 and Poly1305 clear, less a KiB for what comes after the clearing, see [`check_depth`].
/// Poly1305 clears only 768 bytes.
const CHACHA_CLEARED: usize = 3072;
const POLY_CLEARED: usize = 512;
/// The same for the AEADs, up to `SHORT_LEN` bytes and above. An AArch64 CPU with SVE2 clears more.
const X86_64: bool = cfg!(target_arch = "x86_64");
const SHORT_LEN: usize = if X86_64 { 320 } else { 64 };
const SHORT_CLEARED: usize = if X86_64 { 2048 } else { 1024 };
/// Up to 256 bytes if [`xar`].
const XAR_CLEARED: usize = 2304;
const LONG_CLEARED: usize = 3584;

/// Whether the library takes its kernel with `XAR` of the SHA-3 extension: the same choice as that of `Best` in
/// `src/chacha20/aarch64.rs`.
#[cfg(target_arch = "aarch64")]
fn xar() -> bool {
    let forced = cfg!(rock_check_only_kernel = "xar");
    let hidden = cfg!(any(
        feature = "portable",
        rock_check_only_kernel = "neon5",
        rock_check_only_kernel = "neon8"
    ));
    let preferred =
        cfg!(target_vendor = "apple") && !std::arch::is_aarch64_feature_detected!("sve2");
    !hidden && (forced || preferred) && std::arch::is_aarch64_feature_detected!("sha3")
}

#[cfg(not(target_arch = "aarch64"))]
fn xar() -> bool {
    false
}

type Operation = fn(&[u8], &mut Vec<u8>);

/// Operations of ChaCha20-Poly1305 on the message in `out`. The keys of [`HeapKey`] are not used up here.
const AEAD: [(&str, Operation); 4] = [
    ("chacha20poly1305 seal", |s, out| {
        let key = chapoly::Key::copy_from_slice(&s[..32]);
        let nonce = chapoly::Nonce::new([1; 12]);
        let _ = black_box(
            &key.as_ref()
                .unwrap()
                .seal_in_place_detached(nonce, b"aad", out),
        );
    }),
    ("chacha20poly1305 open", |s, out| {
        let key = chapoly::Key::copy_from_slice(&s[..32]);
        let nonce = chapoly::Nonce::new([1; 12]);
        let tag = chapoly::Tag::new([0; 16]);
        let _ = black_box(
            &key.as_ref()
                .unwrap()
                .open_in_place_detached(nonce, b"aad", out, &tag),
        );
    }),
    ("xchacha20poly1305 seal", |s, out| {
        let key = xchapoly::Key::copy_from_slice(&s[..32]);
        let _ = black_box(
            &key.as_ref()
                .unwrap()
                .seal_in_place_detached(&[1; 24], b"aad", out),
        );
    }),
    ("xchacha20poly1305 open", |s, out| {
        let key = xchapoly::Key::copy_from_slice(&s[..32]);
        let tag = xchapoly::Tag::new([0; 16]);
        let key = key.as_ref().unwrap();
        let _ = black_box(&key.open_in_place_detached(&[1; 24], b"aad", out, &tag));
    }),
];

/// How deep ChaCha20 and Poly1305 clear. The message has 32 bytes for the key at its start.
fn chacha_depths() {
    for len in LENGTHS.into_iter().filter(|&len| len >= 32) {
        let message = secret(len);
        let cleared = if len <= SHORT_LEN {
            SHORT_CLEARED
        } else if len <= 256 && xar() {
            XAR_CLEARED
        } else {
            LONG_CLEARED
        };
        for (name, operation) in AEAD {
            check_depth(&format!("{name} {len}"), &message, cleared, operation);
        }
        check_depth(
            &format!("chacha20 {len}"),
            &message,
            CHACHA_CLEARED,
            |s, out| {
                let done = chacha20::apply_keystream(HeapKey(&s[..32]), [1; 12], 1, out);
                let _ = black_box(&done);
            },
        );
        check_depth(
            &format!("poly1305 sign {len}"),
            &message,
            POLY_CLEARED,
            |s, _| {
                black_box(poly1305::sign(HeapKey(&s[..32]), s));
            },
        );
    }
    check_depth(
        "chacha20 keystream block",
        &secret(32),
        CHACHA_CLEARED,
        |s, _| {
            black_box(&chacha20::keystream_block(HeapKey(s), 1, [1; 12]));
        },
    );
    check_depth("hchacha20", &secret(32), CHACHA_CLEARED, |s, _| {
        black_box(&chacha20::hchacha20(s.try_into().unwrap(), &[1; 16]));
    });
}

fn main() {
    print_cpu();
    if std::env::var_os("RESIDUE_STACK_USE").is_some() {
        // For a build that clears almost nothing, `--cfg rock_check_only_stack_use`: the first number is
        // what the operation itself used, with 512 bytes for `run`. This judges nothing.
        chacha_depths();
        return;
    }
    // The search itself has to work.
    let probe = secret(32);
    let mut stack = vec![0u8; DEPTH];
    paint();
    run(black_box(leaves_a_copy), &probe, &mut Vec::new());
    copy_stack(&mut stack);
    assert_eq!(pieces(&stack, &probe), 4, "the search finds nothing");

    check("x25519 agree", &secret(32), |s, out| {
        let key = x25519::PrivateKey::from_slice(s);
        let peer = x25519::PublicKey::from_bytes([9; 32]);
        let shared = key.as_ref().unwrap().agree(&peer);
        out.extend_from_slice(shared.as_ref().unwrap().as_bytes());
    });
    check("p256 agree", &secret(32), |s, out| {
        let peer = ecdh::p256::PrivateKey::from_bytes(&[0x77; 32]).unwrap();
        let key = ecdh::p256::PrivateKey::from_slice(s);
        out.extend_from_slice(key.as_ref().unwrap().agree(&peer.public_key()).as_bytes());
    });
    check("p384 agree", &secret(48), |s, out| {
        let peer = ecdh::p384::PrivateKey::from_bytes(&[0x77; 48]).unwrap();
        let key = ecdh::p384::PrivateKey::from_slice(s);
        out.extend_from_slice(key.as_ref().unwrap().agree(&peer.public_key()).as_bytes());
    });
    check("x25519 public key", &secret(32), |s, _| {
        let key = x25519::PrivateKey::from_slice(s);
        black_box(key.as_ref().unwrap().public_key());
    });
    check("p256 public key", &secret(32), |s, _| {
        let key = ecdh::p256::PrivateKey::from_slice(s);
        black_box(key.as_ref().unwrap().public_key());
    });
    check("p384 public key", &secret(48), |s, _| {
        let key = ecdh::p384::PrivateKey::from_slice(s);
        black_box(key.as_ref().unwrap().public_key());
    });
    // Without a signature, whose stack use would hide what is left by the construction.
    check("p256 signing key", &secret(32), |s, _| {
        let algorithm = &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING;
        black_box(&ecdsa::SigningKey::from_private_key(algorithm, s));
    });
    check("p384 signing key", &secret(48), |s, _| {
        let algorithm = &ecdsa::ECDSA_P384_SHA384_FIXED_SIGNING;
        black_box(&ecdsa::SigningKey::from_private_key(algorithm, s));
    });
    // A key made from bytes, alone: the scalar multiplication could overwrite what that leaves.
    macro_rules! nist {
        ($curve:ident, $len:literal, $algorithm:ident) => {{
            static PEER: OnceLock<ecdh::$curve::PublicKey> = OnceLock::new();
            PEER.get_or_init(|| {
                let key = ecdh::$curve::PrivateKey::from_bytes(&[0x77; $len]);
                key.unwrap().public_key()
            });
            let load: fn(&[u8], &mut Vec<u8>) = |s, _| {
                black_box(&ecdh::$curve::PrivateKey::from_slice(s));
            };
            let name = concat!(stringify!($curve), " load");
            check(name, &secret($len), load);
            check_depth(name, &secret($len), 512, load);
            let operations: [(&str, fn(&[u8], &mut Vec<u8>)); 3] = [
                (concat!(stringify!($curve), " public key"), |s, _| {
                    let key = ecdh::$curve::PrivateKey::from_slice(s);
                    black_box(key.as_ref().unwrap().public_key());
                }),
                (concat!(stringify!($curve), " agree"), |s, _| {
                    let key = ecdh::$curve::PrivateKey::from_slice(s);
                    black_box(&key.as_ref().unwrap().agree(PEER.get().unwrap()));
                }),
                (concat!(stringify!($curve), " signing key"), |s, _| {
                    let algorithm = &ecdsa::$algorithm;
                    black_box(&ecdsa::SigningKey::from_private_key(algorithm, s));
                }),
            ];
            for (name, operation) in operations {
                check_depth(name, &secret($len), 7 * 1024, operation);
            }
        }};
    }
    nist!(p256, 32, ECDSA_P256_SHA256_FIXED_SIGNING);
    nist!(p384, 48, ECDSA_P384_SHA384_FIXED_SIGNING);
    // The key is the hash of the seed: the scalar, of which the ends are changed, and the prefix.
    let seed = secret(32);
    let mut hash = Sha512::new();
    hash.update(&seed);
    let hash = hash.finish();
    let part = [&seed[..], &hash[8..24], &hash[32..]].concat();
    check_part("ed25519 signing key", &seed, &part, |s, _| {
        black_box(&ed25519::SigningKey::from_seed_slice(s));
    });
    check_part("ed25519 signing key and signature", &seed, &part, |s, _| {
        let key = ed25519::SigningKey::from_seed(s.try_into().unwrap());
        black_box(key.sign(b"message"));
    });
    check("p256 sign", &secret(32), |s, _| {
        let algorithm = &ecdsa::ECDSA_P256_SHA256_FIXED_SIGNING;
        let key = ecdsa::SigningKey::from_private_key(algorithm, s);
        black_box(key.as_ref().unwrap().sign(b"message"));
    });
    check("ed25519 sign", &secret(32), |s, _| {
        let key = ed25519::SigningKey::from_seed_slice(s);
        black_box(key.as_ref().unwrap().sign(b"message"));
    });
    check("mlkem generate", &secret(64), |s, _| {
        let keys = mlkem::generate(s.try_into().unwrap());
        black_box(&keys);
    });
    let (dk, ek) = mlkem::generate(&[0x42; 64]);
    let expanded = dk.as_bytes().to_vec();
    static CIPHERTEXT: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    CIPHERTEXT.get_or_init(|| ek.encapsulate(&[0x24; 32]).0.to_vec());
    // The encapsulation key and its hash in the middle are public.
    let part = [&expanded[..1152], &expanded[expanded.len() - 32..]].concat();
    check_part("mlkem decapsulate", &expanded, &part, |s, out| {
        let key = mlkem::DecapsulationKey::from_bytes(s);
        let shared = key.as_ref().unwrap().decapsulate(CIPHERTEXT.get().unwrap());
        out.extend_from_slice(shared.as_ref().unwrap().as_bytes());
    });
    // The message is as secret as what follows from it.
    static ENCAPSULATION_KEY: OnceLock<mlkem::EncapsulationKey> = OnceLock::new();
    ENCAPSULATION_KEY.get_or_init(|| ek);
    fn encapsulate(m: &[u8], out: &mut Vec<u8>) {
        let key = ENCAPSULATION_KEY.get().unwrap();
        let result = key.encapsulate(m.try_into().unwrap());
        out.extend_from_slice(result.1.as_bytes());
    }
    check("mlkem encapsulate", &secret(32), encapsulate);
    // Alone: decapsulation could overwrite what loading leaves.
    fn load(s: &[u8], _: &mut Vec<u8>) {
        black_box(&mlkem::DecapsulationKey::from_bytes(s));
    }
    check_part("mlkem load", &expanded, &part, load);
    check_depth("mlkem load", &expanded, 15 * 1024, load);
    check_depth("mlkem encapsulate", &secret(32), 15 * 1024, encapsulate);
    check_depth("mlkem generate", &secret(64), 15 * 1024, |s, _| {
        black_box(&mlkem::generate(s.try_into().unwrap()));
    });
    check_depth("mlkem decapsulate", &expanded, 15 * 1024, |s, out| {
        let key = mlkem::DecapsulationKey::from_bytes(s);
        let shared = key.as_ref().unwrap().decapsulate(CIPHERTEXT.get().unwrap());
        out.extend_from_slice(shared.as_ref().unwrap().as_bytes());
    });
    // These two are made before the stack is painted: the exponent is passed by value.
    static GROUP: OnceLock<dh::Group> = OnceLock::new();
    static EXPONENT: OnceLock<dh::PrivateExponent> = OnceLock::new();
    let exponent = secret(256 + 32);
    let (exponent, password_hash) = exponent.split_at(256);
    GROUP.get_or_init(|| dh::Group::telegram(3).unwrap());
    EXPONENT.get_or_init(|| dh::PrivateExponent::from_bytes(exponent.try_into().unwrap()));
    PASSWORD_HASH.get_or_init(|| password_hash.to_vec());
    // Only the exponent: the intermediate powers are not known here.
    check("dh public value", exponent, |_, _| {
        let value = GROUP.get().unwrap().public_value(EXPONENT.get().unwrap());
        assert!(black_box(&value).is_ok());
    });
    fn agree(_: &[u8], out: &mut Vec<u8>) {
        let group = GROUP.get().unwrap();
        let shared = group.agree(EXPONENT.get().unwrap(), &[0x11; 256]);
        out.extend_from_slice(shared.as_ref().unwrap().as_bytes());
    }
    check("dh agree", exponent, agree);
    // The cleared area has 56 or 24 KiB.
    let cleared = if X86_64 { 55 * 1024 } else { 23 * 1024 };
    check_depth("dh agree", exponent, cleared, agree);
    static SRP_GROUP: OnceLock<srp::Group> = OnceLock::new();
    SRP_GROUP.get_or_init(|| srp::Group::from_dh_group(GROUP.get().unwrap()));
    check("srp verifier", password_hash, |_, _| {
        let group = SRP_GROUP.get().unwrap();
        black_box(srp::password_verifier(
            &FixedHashes,
            group,
            b"password",
            b"1",
            b"2",
        ));
    });
    check("srp proof", &[exponent, password_hash].concat(), |_, _| {
        let group = SRP_GROUP.get().unwrap();
        let a = EXPONENT.get().unwrap();
        let b = [0x11; 256];
        let proof = srp::compute_proof(&FixedHashes, group, b"password", b"1", b"2", &b, a);
        assert!(black_box(&proof).is_ok());
    });
    check("chacha20 keystream block", &secret(32), |s, _| {
        black_box(chacha20::keystream_block(HeapKey(s), 1, [1; 12]));
    });
    check("hchacha20", &secret(32), |s, _| {
        black_box(chacha20::hchacha20(s.try_into().unwrap(), &[1; 16]));
    });
    let key = secret(32);
    chacha_depths();
    // The tag of an empty message is the second half of the key, so it would be found as a result.
    for len in [1, 16, 100, 1000] {
        LEN.store(len, Ordering::Relaxed);
        let name = format!("poly1305 sign {len}");
        check_part(&name, &key, &with_limbs(&key), |s, _| {
            let message = &[7; 1000][..LEN.load(Ordering::Relaxed)];
            black_box(poly1305::sign(HeapKey(s), message));
        });
    }
    check_part(
        "poly1305 context dropped",
        &key,
        &with_limbs(&key),
        |s, _| {
            let mut context = poly1305::Context::new(HeapKey(s));
            context.update(&[7; 100]);
            black_box(&context);
        },
    );
    // `finish` takes the context by value, so its old place keeps a copy, which only the caller can
    // wipe. This does so: what is found now was left by the crate.
    check_part(
        "poly1305 context finished",
        &key,
        &with_limbs(&key),
        |s, _| {
            let mut context = ManuallyDrop::new(poly1305::Context::new(HeapKey(s)));
            context.update(&[7; 100]);
            // SAFETY: the context is not used again.
            let tag = unsafe { ManuallyDrop::take(&mut context) }.finish();
            black_box(tag);
            let place = (&raw mut context).cast::<u8>();
            for i in 0..size_of_val(&context) {
                // SAFETY: a byte of `context`, whose value was taken out.
                unsafe { place.add(i).write_volatile(0) };
            }
            black_box(place);
        },
    );
    check_part("hmac key sha256", &key, &with_pads(&key), |s, _| {
        black_box(&hmac::Key::<Sha256>::new(s));
    });
    check_part("hmac key sha512", &key, &with_pads(&key), |s, _| {
        black_box(&hmac::Key::<Sha512>::new(s));
    });
    // The schedule adds a constant to every word of the padded key, here the first four (FIPS 180-4,
    // section 4.2.3).
    let mut part = with_pads(&key);
    let constants = [
        0x428a_2f98_d728_ae22u64,
        0x7137_4491_23ef_65cd,
        0xb5c0_fbcf_ec4d_3b2f,
        0xe9b5_dba5_8189_dbbc,
    ];
    for pad in [0x36, 0x5c] {
        for (word, constant) in key.as_chunks::<8>().0.iter().zip(constants) {
            let word = u64::from_be_bytes(word.map(|byte| byte ^ pad));
            part.extend_from_slice(&word.wrapping_add(constant).to_be_bytes());
        }
    }
    check_part("hmac sign sha512", &key, &part, |s, _| {
        black_box(hmac::sign(&hmac::Key::<Sha512>::new(s), b"message"));
    });
    check("hmac sign", &key, |s, _| {
        black_box(hmac::sign(&hmac::Key::<Sha256>::new(s), b"message"));
    });
    check_part("hmac sha1", &key, &with_pads(&key), |s, _| {
        black_box(sha1::hmac_sha1(s, b"message"));
    });
    let prk = hmac::sign(&hmac::Key::<Sha256>::new(b"salt"), &key);
    let part = [&key[..], &with_pads(prk.as_bytes())[..]].concat();
    check_part("hkdf extract", &key, &part, |s, _| {
        black_box(&hkdf::extract::<Sha256>(b"salt", s));
    });
    check_part("hkdf expand", &key, &with_pads(&key), |s, out| {
        out.resize(64, 0);
        let prk = hkdf::Prk::<Sha256>::from_secret(s);
        prk.expand(&[b"info"], out).unwrap();
    });
    // Only the key setup: a longer operation could overwrite what it leaves.
    macro_rules! key_setup {
        ($key:ty, $len:literal, $cleared:expr, $secrets:expr) => {
            let operations: [(&str, fn(&[u8], &mut Vec<u8>)); 2] = [
                ("new", |s, _| {
                    black_box(&<$key>::new(s.try_into().unwrap()));
                }),
                ("from_slice", |s, _| {
                    black_box(&<$key>::from_slice(s));
                }),
            ];
            let key = secret($len);
            for (name, operation) in operations {
                let name = format!("{}::{name}", stringify!($key));
                check_part(&name, &key, &$secrets(&key), operation);
                check_depth(&name, &key, $cleared, operation);
            }
        };
    }
    key_setup!(aes::Aes128, 16, 3072, <[u8]>::to_vec);
    key_setup!(aes::Aes256, 32, 3072, <[u8]>::to_vec);
    key_setup!(aes_gcm::Aes128Gcm, 16, 5120, <[u8]>::to_vec);
    key_setup!(aes_gcm::Aes256Gcm, 32, 5120, with_hash_key);
    check("aes256 key and block", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut block = [7u8; 16];
        cipher.as_ref().unwrap().encrypt_block(&mut block);
        black_box(block);
    });
    // Eight blocks and one more take the wide and the narrow loop.
    // Each operation has a case of its own: the next one would clear what is left.
    check("aes256 decrypt block", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 16];
        cipher.as_ref().unwrap().decrypt_block(&mut data);
        black_box(data);
    });
    check("aes256 encrypt blocks", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 9 * 16];
        cipher.as_ref().unwrap().encrypt_blocks(&mut data).unwrap();
        black_box(data);
    });
    check("aes256 decrypt blocks", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 9 * 16];
        cipher.as_ref().unwrap().decrypt_blocks(&mut data).unwrap();
        black_box(data);
    });
    // 21 blocks: the widest loops, the single blocks after them, and for the last case a SHA-256
    // block that is not complete.
    check("aes256 ige encrypt", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 21 * 16];
        modes::ige_encrypt(cipher.as_ref().unwrap(), &[1; 32], &mut data).unwrap();
        black_box(data);
    });
    check("aes256 ige decrypt", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 21 * 16];
        modes::ige_decrypt(cipher.as_ref().unwrap(), &[1; 32], &mut data).unwrap();
        black_box(data);
    });
    check("aes256 ige decrypt and sha256", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 21 * 16];
        let mut hash = Sha256::new();
        modes::ige_decrypt_sha256(cipher.as_ref().unwrap(), &[1; 32], &mut data, &mut hash)
            .unwrap();
        black_box((data, hash.finish()));
    });
    check("aes256 cbc encrypt", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 21 * 16];
        modes::cbc_encrypt(cipher.as_ref().unwrap(), &mut [1; 16], &mut data).unwrap();
        black_box(data);
    });
    check("aes256 cbc decrypt", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 21 * 16];
        modes::cbc_decrypt(cipher.as_ref().unwrap(), &mut [1; 16], &mut data).unwrap();
        black_box(data);
    });
    check("aes256 ctr", &secret(32), |s, _| {
        let cipher = aes::Aes256::from_slice(s);
        let mut data = [7u8; 21 * 16 + 5];
        modes::Ctr::new(cipher.as_ref().unwrap(), &[1; 16]).apply_keystream(&mut data);
        black_box(data);
    });
    // The round keys start with the key. The lengths reach every kernel and every kind of rest.
    // The one-time key of Poly1305 is as secret as the key.
    let key = secret(32);
    let block = chacha20::keystream_block(HeapKey(&key), 0, [1; 12]);
    let both = [&key[..], &with_limbs(&block[..32])[..]].concat();
    let with_hash_key = with_hash_key(&key);
    let with_message_key = with_message_key(&key);
    // The key is made before the stack is painted, because its setup uses and clears more than the
    // operations. Nothing runs after the clearing here.
    static GCM: OnceLock<aes_gcm::Aes256Gcm> = OnceLock::new();
    GCM.get_or_init(|| aes_gcm::Aes256Gcm::from_slice(&key).unwrap());
    // The state is not dropped, because that would write to the cleared stack again. Seeking is by
    // itself: two calls that clear at different depths leave a return address between their zeros.
    macro_rules! ctr {
        ($aes:ident, $name:literal, $key:expr) => {{
            static CTR: OnceLock<aes::$aes> = OnceLock::new();
            let key = $key;
            CTR.get_or_init(|| aes::$aes::from_slice(key).unwrap());
            check_depth(concat!($name, "ctr seek"), &[], 512, |_, _| {
                let ctr = modes::Ctr::new_at(CTR.get().unwrap(), &[1; 16], 5);
                black_box(&ManuallyDrop::new(ctr));
            });
            for len in LENGTHS.into_iter().filter(|&len| len > 0) {
                LEN.store(len, Ordering::Relaxed);
                let name = format!(concat!($name, "ctr {}"), len);
                check_depth(&name, &[7; 4096][..len], 512, |_, out| {
                    let mut ctr = ManuallyDrop::new(modes::Ctr::new(CTR.get().unwrap(), &[1; 16]));
                    ctr.apply_keystream(out);
                });
                let mut stream = vec![0; len];
                modes::Ctr::new(CTR.get().unwrap(), &[1; 16]).apply_keystream(&mut stream);
                check_part(&name, key, &[key, &stream].concat(), |_, out| {
                    out.resize(LEN.load(Ordering::Relaxed), 7);
                    modes::Ctr::new(CTR.get().unwrap(), &[1; 16]).apply_keystream(out);
                    out.clear();
                });
            }
        }};
    }
    ctr!(Aes128, "aes128", &key[..16]);
    ctr!(Aes256, "aes256", &key[..]);
    for len in LENGTHS {
        LEN.store(len, Ordering::Relaxed);
        let seal: fn(&[u8], &mut Vec<u8>) = |_, out| {
            let gcm = GCM.get().unwrap();
            let _ = black_box(&gcm.seal_in_place_detached(&[1; 12], b"aad", out));
        };
        let open: fn(&[u8], &mut Vec<u8>) = |_, out| {
            let tag = aes_gcm::Tag([0; 16]);
            let gcm = GCM.get().unwrap();
            let _ = black_box(&gcm.open_in_place_detached(&[1; 12], b"aad", out, &tag));
        };
        for (name, operation) in [("seal", seal), ("open", open)] {
            check_depth(
                &format!("aes256gcm {name} {len}"),
                &[7; 4096][..len],
                512,
                operation,
            );
        }
        check_part(
            &format!("aes256gcm seal {len}"),
            &key,
            &with_hash_key,
            |s, out| {
                out.resize(LEN.load(Ordering::Relaxed), 7);
                let key = aes_gcm::Aes256Gcm::from_slice(s);
                let key = key.as_ref().unwrap();
                black_box(key.seal_in_place_detached(&[1; 12], b"aad", out).unwrap());
                out.clear();
            },
        );
        // The nonce of XChaCha20 leaves `[0, 0, 0, 0, 1, ...]` for the inner cipher.
        let mut inner_nonce = [1; 12];
        inner_nonce[..4].fill(0);
        let stream = keystream(&key, [1; 12], len);
        let both = [&both[..], &stream].concat();
        let inner_stream = keystream(&with_message_key[32..64], inner_nonce, len);
        let with_message_key = [&with_message_key[..], &inner_stream].concat();
        let with_stream = [&key[..], &stream].concat();
        check_part(&format!("chacha20 {len}"), &key, &with_stream, |s, out| {
            out.resize(LEN.load(Ordering::Relaxed), 7);
            chacha20::apply_keystream(HeapKey(s), [1; 12], 1, out).unwrap();
            out.clear();
        });
        check_part(
            &format!("xchacha20poly1305 seal {len}"),
            &key,
            &with_message_key,
            |s, out| {
                out.resize(LEN.load(Ordering::Relaxed), 7);
                let key = xchapoly::Key::copy_from_slice(s);
                let key = key.as_ref().unwrap();
                black_box(key.seal_in_place_detached(&[1; 24], b"aad", out).unwrap());
                out.clear();
            },
        );
        check_part(
            &format!("xchacha20poly1305 open {len}"),
            &key,
            &with_message_key,
            |s, out| {
                out.resize(LEN.load(Ordering::Relaxed), 7);
                let key = xchapoly::Key::copy_from_slice(s);
                let key = key.as_ref().unwrap();
                let tag = xchapoly::Tag::new([0; 16]);
                assert!(
                    key.open_in_place_detached(&[1; 24], b"aad", out, &tag)
                        .is_err()
                );
                out.clear();
            },
        );
        // A wrong tag: the message is decrypted all the same.
        check_part(
            &format!("aes256gcm open {len}"),
            &key,
            &with_hash_key,
            |s, out| {
                out.resize(LEN.load(Ordering::Relaxed), 7);
                let key = aes_gcm::Aes256Gcm::from_slice(s);
                let key = key.as_ref().unwrap();
                let tag = aes_gcm::Tag([0; 16]);
                assert!(
                    key.open_in_place_detached(&[1; 12], b"aad", out, &tag)
                        .is_err()
                );
                out.clear();
            },
        );
        check_part(
            &format!("chacha20poly1305 seal {len}"),
            &key,
            &both,
            |s, out| {
                out.resize(LEN.load(Ordering::Relaxed), 7);
                let key = chapoly::Key::copy_from_slice(s);
                let key = key.as_ref().unwrap();
                let nonce = chapoly::Nonce::new([1; 12]);
                black_box(key.seal_in_place_detached(nonce, b"aad", out).unwrap());
                out.clear();
            },
        );
        check_part(
            &format!("chacha20poly1305 open {len}"),
            &key,
            &both,
            |s, out| {
                out.resize(LEN.load(Ordering::Relaxed), 7);
                let key = chapoly::Key::copy_from_slice(s);
                let key = key.as_ref().unwrap();
                let nonce = chapoly::Nonce::new([1; 12]);
                let tag = chapoly::Tag::new([0; 16]);
                assert!(
                    key.open_in_place_detached(nonce, b"aad", out, &tag)
                        .is_err()
                );
                out.clear();
            },
        );
    }

    assert!(
        !FAILED.load(Ordering::Relaxed),
        "secrets are left on the stack, or it is not cleared as deep as it was used: see above"
    );
}
