//! BLAKE3 (the BLAKE3 paper, "BLAKE3: one function, fast everywhere"): hash,
//! keyed hash and key derivation, with output of any length.
//!
//! The input is cut into chunks of 1024 bytes, the chunks' chaining values are
//! the leaves of a binary tree, and the root is compressed again for every 64
//! bytes of output.
//!
//! Portable Rust, one chunk at a time: meant for deriving keys from short
//! inputs, not for hashing files. Only add/rotate/xor on 32-bit words, so
//! timing depends on the public input and output lengths alone. Key words,
//! chaining values and buffered input are best-effort zeroized on drop.

use crate::zeroize;

#[cfg(test)]
mod tests;

/// Default output length in bytes.
pub const OUTPUT_LEN: usize = 32;
/// Key length of the keyed mode in bytes.
pub const KEY_LEN: usize = 32;
/// Input block length in bytes.
pub const BLOCK_LEN: usize = 64;
/// Length of a leaf of the tree in bytes.
pub const CHUNK_LEN: usize = 1024;

/// 2^64 bytes of input are 2^54 chunks: the tree is never deeper.
const MAX_DEPTH: usize = 54;

const IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// How the message words move between two rounds (table 2 of the paper).
const PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

// Domain separation flags (table 3 of the paper).
const CHUNK_START: u32 = 1;
const CHUNK_END: u32 = 2;
const PARENT: u32 = 4;
const ROOT: u32 = 8;
const KEYED_HASH: u32 = 16;
const DERIVE_KEY_CONTEXT: u32 = 32;
const DERIVE_KEY_MATERIAL: u32 = 64;

/// The input of one compression. The last one of a tree is kept until it is
/// known whether it is the root.
struct Node {
    chaining: [u32; 8],
    block: [u32; 16],
    counter: u64,
    len: u32,
    flags: u32,
}

impl Node {
    /// Two children become one node.
    fn parent(left: &[u32; 8], right: &[u32; 8], key: &[u32; 8], flags: u32) -> Self {
        let mut block = [0; 16];
        block[..8].copy_from_slice(left);
        block[8..].copy_from_slice(right);
        Self {
            chaining: *key,
            block,
            counter: 0,
            len: BLOCK_LEN as u32,
            flags: flags | PARENT,
        }
    }

    /// The compression function: seven rounds over a 4x4 state.
    fn compress(&self, counter: u64, flags: u32) -> [u32; 16] {
        let mut state = [0; 16];
        state[..8].copy_from_slice(&self.chaining);
        state[8..12].copy_from_slice(&IV[..4]);
        state[12] = counter as u32;
        state[13] = (counter >> 32) as u32;
        state[14] = self.len;
        state[15] = flags;
        let mut words = self.block;
        for round in 0..7 {
            if round > 0 {
                words = PERMUTATION.map(|from| words[from]);
            }
            for column in 0..4 {
                let at = [column, 4 + column, 8 + column, 12 + column];
                mix(&mut state, at, words[2 * column], words[2 * column + 1]);
            }
            for diagonal in 0..4 {
                let at = [
                    diagonal,
                    4 + (diagonal + 1) % 4,
                    8 + (diagonal + 2) % 4,
                    12 + (diagonal + 3) % 4,
                ];
                let word = 8 + 2 * diagonal;
                mix(&mut state, at, words[word], words[word + 1]);
            }
        }
        for index in 0..8 {
            state[index] ^= state[index + 8];
            state[index + 8] ^= self.chaining[index];
        }
        zeroize::u32s(&mut words);
        state
    }

    fn chaining_value(&self) -> [u32; 8] {
        let mut state = self.compress(self.counter, self.flags);
        let mut out = [0; 8];
        out.copy_from_slice(&state[..8]);
        zeroize::u32s(&mut state);
        out
    }

    /// The output of any length: the root again with a running block number.
    fn root_output(&self, out: &mut [u8]) {
        for (number, chunk) in out.chunks_mut(BLOCK_LEN).enumerate() {
            let mut state = self.compress(number as u64, self.flags | ROOT);
            for (bytes, word) in chunk.chunks_mut(4).zip(state) {
                bytes.copy_from_slice(&word.to_le_bytes()[..bytes.len()]);
            }
            zeroize::u32s(&mut state);
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        zeroize::u32s(&mut self.chaining);
        zeroize::u32s(&mut self.block);
    }
}

/// The quarter round, with the rotations 16, 12, 8 and 7.
#[inline(always)]
fn mix(state: &mut [u32; 16], [a, b, c, d]: [usize; 4], first: u32, second: u32) {
    for (word, by_d, by_b) in [(first, 16, 12), (second, 8, 7)] {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(word);
        state[d] = (state[d] ^ state[a]).rotate_right(by_d);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(by_b);
    }
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    let mut out = [0; N];
    for (word, bytes) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    out
}

/// Streaming BLAKE3 in one of its three modes.
///
/// No `Debug`: the state may come from a secret.
#[derive(Clone)]
pub struct Blake3 {
    /// The mode's starting value: the IV, the key, or the context's hash.
    key: [u32; 8],
    flags: u32,
    /// Chaining value inside the current chunk.
    chaining: [u32; 8],
    block: [u8; BLOCK_LEN],
    block_len: usize,
    /// Whole blocks of the current chunk already compressed.
    blocks: usize,
    /// Whole chunks before the current one.
    chunks: u64,
    /// Finished subtrees, the largest first: one for every set bit of `chunks`.
    subtrees: [[u32; 8]; MAX_DEPTH],
    depth: usize,
}

impl Default for Blake3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3 {
    const fn with(key: [u32; 8], flags: u32) -> Self {
        Self {
            key,
            flags,
            chaining: key,
            block: [0; BLOCK_LEN],
            block_len: 0,
            blocks: 0,
            chunks: 0,
            subtrees: [[0; 8]; MAX_DEPTH],
            depth: 0,
        }
    }

    /// The plain hash.
    #[must_use]
    pub const fn new() -> Self {
        Self::with(IV, 0)
    }

    /// The keyed hash: a MAC and a pseudorandom function.
    #[must_use]
    pub fn new_keyed(key: &[u8; KEY_LEN]) -> Self {
        Self::with(words(key), KEYED_HASH)
    }

    /// Key derivation: feed the key material with [`Self::update`].
    ///
    /// `context` must be a constant of the application, never input. The paper asks for text;
    /// any bytes are taken, for protocols that put something else there.
    #[must_use]
    pub fn new_derive_key(context: impl AsRef<[u8]>) -> Self {
        let mut hasher = Self::with(IV, DERIVE_KEY_CONTEXT);
        hasher.update(context.as_ref());
        let mut key = [0; KEY_LEN];
        hasher.finish_into(&mut key);
        let out = Self::with(words(&key), DERIVE_KEY_MATERIAL);
        zeroize::bytes(&mut key);
        out
    }

    /// Appends `data`; the pieces do not matter, only their concatenation.
    pub fn update(&mut self, mut data: &[u8]) {
        // A full block waits for more input: the last one gets other flags.
        while !data.is_empty() {
            if self.block_len == BLOCK_LEN {
                if self.blocks + 1 == CHUNK_LEN / BLOCK_LEN {
                    self.end_chunk();
                } else {
                    self.chaining = self.node(0).chaining_value();
                    self.blocks += 1;
                    self.block_len = 0;
                }
            }
            let (now, later) = data.split_at((BLOCK_LEN - self.block_len).min(data.len()));
            self.block[self.block_len..self.block_len + now.len()].copy_from_slice(now);
            self.block_len += now.len();
            data = later;
        }
    }

    /// Fills `out` with the first `out.len()` bytes of the output. A longer
    /// output starts with a shorter one.
    pub fn finish_into(self, out: &mut [u8]) {
        let mut node = self.node(CHUNK_END);
        for left in self.subtrees[..self.depth].iter().rev() {
            let mut right = node.chaining_value();
            node = Node::parent(left, &right, &self.key, self.flags);
            zeroize::u32s(&mut right);
        }
        node.root_output(out);
    }

    /// The default 32 bytes of output.
    #[must_use]
    pub fn finish(self) -> [u8; OUTPUT_LEN] {
        let mut out = [0; OUTPUT_LEN];
        self.finish_into(&mut out);
        out
    }

    /// The buffered block as a node of the current chunk.
    fn node(&self, flags: u32) -> Node {
        let mut block = self.block;
        block[self.block_len..].fill(0);
        let start = if self.blocks == 0 { CHUNK_START } else { 0 };
        let node = Node {
            chaining: self.chaining,
            block: words(&block),
            counter: self.chunks,
            len: self.block_len as u32,
            flags: self.flags | start | flags,
        };
        zeroize::bytes(&mut block);
        node
    }

    /// Closes a full chunk and joins it with every finished subtree of its size.
    fn end_chunk(&mut self) {
        let mut value = self.node(CHUNK_END).chaining_value();
        self.chunks += 1;
        for _ in 0..self.chunks.trailing_zeros() {
            self.depth -= 1;
            // `drop` wipes the entries in use only, so an entry is wiped as it is taken off.
            let left = &mut self.subtrees[self.depth];
            value = Node::parent(left, &value, &self.key, self.flags).chaining_value();
            zeroize::u32s(left);
        }
        self.subtrees[self.depth] = value;
        zeroize::u32s(&mut value);
        self.depth += 1;
        self.chaining = self.key;
        self.blocks = 0;
        self.block_len = 0;
    }
}

impl Drop for Blake3 {
    fn drop(&mut self) {
        zeroize::u32s(&mut self.key);
        zeroize::u32s(&mut self.chaining);
        zeroize::bytes(&mut self.block);
        for subtree in &mut self.subtrees[..self.depth] {
            zeroize::u32s(subtree);
        }
    }
}

/// The 32-byte hash of `data`.
#[must_use]
pub fn hash(data: &[u8]) -> [u8; OUTPUT_LEN] {
    let mut hasher = Blake3::new();
    hasher.update(data);
    hasher.finish()
}

/// Fills `out` with a key derived from `material` for `context`.
pub fn derive_key(context: impl AsRef<[u8]>, material: &[u8], out: &mut [u8]) {
    let mut hasher = Blake3::new_derive_key(context);
    hasher.update(material);
    hasher.finish_into(out);
}
