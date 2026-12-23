use super::*;

#[test]
fn bytes_clears_entire_slice() {
    // This checks the visible semantic result. The stronger "not optimized away
    // in Drop" property is verified by release assembly inspection.
    let mut value = [0x5au8; 37];

    bytes(&mut value);

    assert_eq!(value, [0u8; 37]);
}

#[test]
fn u64_clears_scalar() {
    // Scalar fields need a dedicated helper because ordinary Drop assignments
    // can be removed as dead stores to a dying object.
    let mut value = 0xdead_beef_cafe_babeu64;

    u64(&mut value);

    assert_eq!(value, 0);
}

#[test]
fn u64s_clears_entire_slice() {
    // Vector key tables should be wiped with one slice-level helper rather than
    // one fence per limb. The visible result is the same; assembly inspection
    // covers the volatile-store property in asm builds.
    let mut value = [
        0x1111_2222_3333_4444u64,
        0x5555_6666_7777_8888u64,
        0x9999_aaaa_bbbb_ccccu64,
    ];

    u64s(&mut value);

    assert_eq!(value, [0u64; 3]);
}

#[test]
fn usize_clears_scalar() {
    // Public-length cursors use the same volatile boundary so teardown remains
    // uniform and auditable.
    let mut value = usize::MAX;

    usize(&mut value);

    assert_eq!(value, 0);
}

#[test]
fn u32s_clears_entire_slice() {
    // SHA-256 chaining values are 32-bit words; the slice helper must clear
    // every word, not just the first.
    let mut value = [0x1234_5678u32, 0x9abc_def0, 0xffff_ffff];

    u32s(&mut value);

    assert_eq!(value, [0u32; 3]);
}

#[test]
fn bytes_clears_exactly_the_slice_at_any_alignment() {
    for start in 0..9 {
        for end in start..=32 {
            let mut buffer = [0xa5u8; 40];
            bytes(&mut buffer[start..end]);
            for (i, &byte) in buffer.iter().enumerate() {
                let inside = (start..end).contains(&i);
                assert_eq!(byte, if inside { 0 } else { 0xa5 }, "{start}..{end} at {i}");
            }
        }
    }
}
