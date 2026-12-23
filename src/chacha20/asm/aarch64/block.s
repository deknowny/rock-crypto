    // ABI:
    //   x0 = out[64]
    //   x1 = key[32]
    //   w2 = block counter
    //   x3 = nonce[12]
    //
    // This is a one-block ChaCha20 NEON kernel. It keeps the 4x4 ChaCha state
    // as rows in v0..v3, runs 10 column/diagonal double-rounds, adds the
    // original state from v4..v7, and stores the 64-byte little-endian block.
    // Only caller-saved GPRs and SIMD registers are clobbered.
    movz    w4, #0x0003
    movk    w4, #0x0201, lsl #16
    ins     v17.s[0], w4
    movz    w4, #0x0407
    movk    w4, #0x0605, lsl #16
    ins     v17.s[1], w4
    movz    w4, #0x080b
    movk    w4, #0x0a09, lsl #16
    ins     v17.s[2], w4
    movz    w4, #0x0c0f
    movk    w4, #0x0e0d, lsl #16
    ins     v17.s[3], w4

    // v0 = "expand 32-byte k" constants.
    movz    w4, #0x7865
    movk    w4, #0x6170, lsl #16
    ins     v0.s[0], w4
    movz    w4, #0x646e
    movk    w4, #0x3320, lsl #16
    ins     v0.s[1], w4
    movz    w4, #0x2d32
    movk    w4, #0x7962, lsl #16
    ins     v0.s[2], w4
    movz    w4, #0x6574
    movk    w4, #0x6b20, lsl #16
    ins     v0.s[3], w4

    // v1/v2 = eight little-endian key words. AArch64 Rust targets are
    // little-endian in this crate's supported target set, so raw vector loads
    // match RFC 8439 serialization.
    ld1     {v1.4s}, [x1], #16
    ld1     {v2.4s}, [x1]

    // v3 = counter || nonce[0..12].
    ins     v3.s[0], w2
    ldr     w4, [x3]
    ins     v3.s[1], w4
    ldr     w4, [x3, #4]
    ins     v3.s[2], w4
    ldr     w4, [x3, #8]
    ins     v3.s[3], w4

    // Keep the original state for ChaCha feed-forward after 20 rounds.
    mov     v4.16b, v0.16b
    mov     v5.16b, v1.16b
    mov     v6.16b, v2.16b
    mov     v7.16b, v3.16b

    mov     w4, #10

0:
    // Column round: quarter_round(v0, v1, v2, v3).
    add     v0.4s, v0.4s, v1.4s
    eor     v3.16b, v3.16b, v0.16b
    rev32   v3.8h, v3.8h

    add     v2.4s, v2.4s, v3.4s
    eor     v1.16b, v1.16b, v2.16b
    shl     v16.4s, v1.4s, #12
    ushr    v1.4s, v1.4s, #20
    orr     v1.16b, v1.16b, v16.16b

    add     v0.4s, v0.4s, v1.4s
    eor     v3.16b, v3.16b, v0.16b
    tbl     v3.16b, {v3.16b}, v17.16b

    add     v2.4s, v2.4s, v3.4s
    eor     v1.16b, v1.16b, v2.16b
    shl     v16.4s, v1.4s, #7
    ushr    v1.4s, v1.4s, #25
    orr     v1.16b, v1.16b, v16.16b

    // Diagonal round. Fixed row rotations turn the diagonal quarter-rounds
    // into the same lane-wise vector quarter-round, then restore row order.
    ext     v1.16b, v1.16b, v1.16b, #4
    ext     v2.16b, v2.16b, v2.16b, #8
    ext     v3.16b, v3.16b, v3.16b, #12

    add     v0.4s, v0.4s, v1.4s
    eor     v3.16b, v3.16b, v0.16b
    rev32   v3.8h, v3.8h

    add     v2.4s, v2.4s, v3.4s
    eor     v1.16b, v1.16b, v2.16b
    shl     v16.4s, v1.4s, #12
    ushr    v1.4s, v1.4s, #20
    orr     v1.16b, v1.16b, v16.16b

    add     v0.4s, v0.4s, v1.4s
    eor     v3.16b, v3.16b, v0.16b
    tbl     v3.16b, {v3.16b}, v17.16b

    add     v2.4s, v2.4s, v3.4s
    eor     v1.16b, v1.16b, v2.16b
    shl     v16.4s, v1.4s, #7
    ushr    v1.4s, v1.4s, #25
    orr     v1.16b, v1.16b, v16.16b

    ext     v1.16b, v1.16b, v1.16b, #12
    ext     v2.16b, v2.16b, v2.16b, #8
    ext     v3.16b, v3.16b, v3.16b, #4

    subs    w4, w4, #1
    b.ne    0b

    add     v0.4s, v0.4s, v4.4s
    add     v1.4s, v1.4s, v5.4s
    add     v2.4s, v2.4s, v6.4s
    add     v3.4s, v3.4s, v7.4s

    st1     {v0.4s}, [x0], #16
    st1     {v1.4s}, [x0], #16
    st1     {v2.4s}, [x0], #16
    st1     {v3.4s}, [x0]
    ret
