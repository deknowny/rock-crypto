    .text
    .p2align 2
    .globl rock_chacha20_block_aarch64
    .globl _rock_chacha20_block_aarch64
rock_chacha20_block_aarch64:
_rock_chacha20_block_aarch64:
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

    .macro QR a, b, c, d
    add     \a\().4s, \a\().4s, \b\().4s
    eor     \d\().16b, \d\().16b, \a\().16b
    rev32   \d\().8h, \d\().8h
    add     \c\().4s, \c\().4s, \d\().4s
    eor     v16.16b, \b\().16b, \c\().16b
    ushr    \b\().4s, v16.4s, #20
    sli     \b\().4s, v16.4s, #12
    add     \a\().4s, \a\().4s, \b\().4s
    eor     v16.16b, \d\().16b, \a\().16b
    tbl     \d\().16b, {v16.16b}, v17.16b
    add     \c\().4s, \c\().4s, \d\().4s
    eor     v16.16b, \b\().16b, \c\().16b
    ushr    \b\().4s, v16.4s, #25
    sli     \b\().4s, v16.4s, #7
    .endm

    .macro DUP_WORD dst, ptr, offset
    ldr     w5, [\ptr, #\offset]
    dup     \dst\().4s, w5
    .endm

    .macro ADD_WORD vec, ptr, offset
    ldr     w5, [\ptr, #\offset]
    dup     v16.4s, w5
    add     \vec\().4s, \vec\().4s, v16.4s
    .endm

    .macro TRANSPOSE4 a, b, c, d
    zip1    v24.4s, \a\().4s, \b\().4s
    zip1    v25.4s, \c\().4s, \d\().4s
    zip2    v26.4s, \a\().4s, \b\().4s
    zip2    v27.4s, \c\().4s, \d\().4s
    zip1    v28.2d, v24.2d, v25.2d
    zip2    v29.2d, v24.2d, v25.2d
    zip1    v30.2d, v26.2d, v27.2d
    zip2    v31.2d, v26.2d, v27.2d
    .endm

    .macro XOR_STORE4
    ld1     {v24.16b}, [x10]
    eor     v28.16b, v28.16b, v24.16b
    st1     {v28.16b}, [x10], #16
    ld1     {v24.16b}, [x11]
    eor     v29.16b, v29.16b, v24.16b
    st1     {v29.16b}, [x11], #16
    ld1     {v24.16b}, [x12]
    eor     v30.16b, v30.16b, v24.16b
    st1     {v30.16b}, [x12], #16
    ld1     {v24.16b}, [x13]
    eor     v31.16b, v31.16b, v24.16b
    st1     {v31.16b}, [x13], #16
    .endm

    .macro XOR_STORE_BLOCK a, b, c, d, ptr
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [\ptr]
    eor     v24.16b, v24.16b, \a\().16b
    eor     v25.16b, v25.16b, \b\().16b
    eor     v26.16b, v26.16b, \c\().16b
    eor     v27.16b, v27.16b, \d\().16b
    st1     {v24.16b, v25.16b, v26.16b, v27.16b}, [\ptr]
    .endm

    .macro SQR a, b, c, d
    add     \a, \a, \b
    eor     \d, \d, \a
    ror     \d, \d, #16
    add     \c, \c, \d
    eor     \b, \b, \c
    ror     \b, \b, #20
    add     \a, \a, \b
    eor     \d, \d, \a
    ror     \d, \d, #24
    add     \c, \c, \d
    eor     \b, \b, \c
    ror     \b, \b, #25
    .endm

    .macro QRM va, vb, vc, vd, sa, sb, sc, sd
    add     \va\().4s, \va\().4s, \vb\().4s
    add     \sa, \sa, \sb
    eor     \vd\().16b, \vd\().16b, \va\().16b
    eor     \sd, \sd, \sa
    rev32   \vd\().8h, \vd\().8h
    ror     \sd, \sd, #16
    add     \vc\().4s, \vc\().4s, \vd\().4s
    add     \sc, \sc, \sd
    eor     v16.16b, \vb\().16b, \vc\().16b
    eor     \sb, \sb, \sc
    ushr    \vb\().4s, v16.4s, #20
    ror     \sb, \sb, #20
    sli     \vb\().4s, v16.4s, #12
    add     \va\().4s, \va\().4s, \vb\().4s
    add     \sa, \sa, \sb
    eor     v16.16b, \vd\().16b, \va\().16b
    eor     \sd, \sd, \sa
    tbl     \vd\().16b, {v16.16b}, v17.16b
    ror     \sd, \sd, #24
    add     \vc\().4s, \vc\().4s, \vd\().4s
    add     \sc, \sc, \sd
    eor     v16.16b, \vb\().16b, \vc\().16b
    eor     \sb, \sb, \sc
    ushr    \vb\().4s, v16.4s, #25
    ror     \sb, \sb, #25
    sli     \vb\().4s, v16.4s, #7
    .endm

    .macro XOR_STORE_WORD reg, offset
    ldr     w22, [x0, #\offset]
    eor     w22, w22, \reg
    str     w22, [x0, #\offset]
    .endm

    .macro QRH a, b, c, d
    add     \a\().4s, \a\().4s, \b\().4s
    eor     \d\().16b, \d\().16b, \a\().16b
    rev32   \d\().8h, \d\().8h
    add     \c\().4s, \c\().4s, \d\().4s
    eor     v26.16b, \b\().16b, \c\().16b
    ushr    \b\().4s, v26.4s, #20
    sli     \b\().4s, v26.4s, #12
    add     \a\().4s, \a\().4s, \b\().4s
    eor     v26.16b, \d\().16b, \a\().16b
    tbl     \d\().16b, {v26.16b}, v27.16b
    add     \c\().4s, \c\().4s, \d\().4s
    eor     v26.16b, \b\().16b, \c\().16b
    ushr    \b\().4s, v26.4s, #25
    sli     \b\().4s, v26.4s, #7
    .endm

    .macro HROUND0 a, b, c, d
    QRH     \a, \b, \c, \d
    ext     \b\().16b, \b\().16b, \b\().16b, #4
    ext     \c\().16b, \c\().16b, \c\().16b, #8
    ext     \d\().16b, \d\().16b, \d\().16b, #12
    .endm

    .macro HROUND1 a, b, c, d
    QRH     \a, \b, \c, \d
    ext     \b\().16b, \b\().16b, \b\().16b, #12
    ext     \c\().16b, \c\().16b, \c\().16b, #8
    ext     \d\().16b, \d\().16b, \d\().16b, #4
    .endm

    .macro DOUBLEH a, b, c, d
    HROUND0 \a, \b, \c, \d
    HROUND1 \a, \b, \c, \d
    .endm

    .macro INIT_HBLOCK a, b, c, d, ctr_offset
    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    ins     \a\().s[0], w5
    movz    w5, #0x646e
    movk    w5, #0x3320, lsl #16
    ins     \a\().s[1], w5
    movz    w5, #0x2d32
    movk    w5, #0x7962, lsl #16
    ins     \a\().s[2], w5
    movz    w5, #0x6574
    movk    w5, #0x6b20, lsl #16
    ins     \a\().s[3], w5
    ld1     {\b\().4s}, [x1]
    ld1     {\c\().4s}, [x6]
    add     w5, w2, #\ctr_offset
    ins     \d\().s[0], w5
    ldr     w5, [x3, #0]
    ins     \d\().s[1], w5
    ldr     w5, [x3, #4]
    ins     \d\().s[2], w5
    ldr     w5, [x3, #8]
    ins     \d\().s[3], w5
    .endm

    .macro ADD_STORE_HBLOCK a, b, c, d, ctr_offset, byte_offset
    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    ins     v28.s[0], w5
    movz    w5, #0x646e
    movk    w5, #0x3320, lsl #16
    ins     v28.s[1], w5
    movz    w5, #0x2d32
    movk    w5, #0x7962, lsl #16
    ins     v28.s[2], w5
    movz    w5, #0x6574
    movk    w5, #0x6b20, lsl #16
    ins     v28.s[3], w5
    add     \a\().4s, \a\().4s, v28.4s
    ld1     {v28.4s}, [x1]
    add     \b\().4s, \b\().4s, v28.4s
    ld1     {v28.4s}, [x6]
    add     \c\().4s, \c\().4s, v28.4s
    add     w5, w2, #\ctr_offset
    ins     v28.s[0], w5
    ldr     w5, [x3, #0]
    ins     v28.s[1], w5
    ldr     w5, [x3, #4]
    ins     v28.s[2], w5
    ldr     w5, [x3, #8]
    ins     v28.s[3], w5
    add     \d\().4s, \d\().4s, v28.4s
    add     x10, x0, #\byte_offset
    ld1     {v28.16b}, [x10]
    eor     \a\().16b, \a\().16b, v28.16b
    st1     {\a\().16b}, [x10], #16
    ld1     {v28.16b}, [x10]
    eor     \b\().16b, \b\().16b, v28.16b
    st1     {\b\().16b}, [x10], #16
    ld1     {v28.16b}, [x10]
    eor     \c\().16b, \c\().16b, v28.16b
    st1     {\c\().16b}, [x10], #16
    ld1     {v28.16b}, [x10]
    eor     \d\().16b, \d\().16b, v28.16b
    st1     {\d\().16b}, [x10]
    .endm

    .macro ADD_STORE_HBLOCK_CACHED a, b, c, d, ctr_offset, byte_offset
    add     \a\().4s, \a\().4s, v28.4s
    add     \b\().4s, \b\().4s, v29.4s
    add     \c\().4s, \c\().4s, v30.4s
    mov     v26.16b, v31.16b
    add     w5, w2, #\ctr_offset
    ins     v26.s[0], w5
    add     \d\().4s, \d\().4s, v26.4s
    add     x10, x0, #\byte_offset
    ld1     {v26.16b}, [x10]
    eor     \a\().16b, \a\().16b, v26.16b
    st1     {\a\().16b}, [x10], #16
    ld1     {v26.16b}, [x10]
    eor     \b\().16b, \b\().16b, v26.16b
    st1     {\b\().16b}, [x10], #16
    ld1     {v26.16b}, [x10]
    eor     \c\().16b, \c\().16b, v26.16b
    st1     {\c\().16b}, [x10], #16
    ld1     {v26.16b}, [x10]
    eor     \d\().16b, \d\().16b, v26.16b
    st1     {\d\().16b}, [x10]
    .endm

    .macro INIT_SCALAR ctr_offset
    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    movz    w6, #0x646e
    movk    w6, #0x3320, lsl #16
    movz    w7, #0x2d32
    movk    w7, #0x7962, lsl #16
    movz    w8, #0x6574
    movk    w8, #0x6b20, lsl #16
    ldr     w9, [x1, #0]
    ldr     w10, [x1, #4]
    ldr     w11, [x1, #8]
    ldr     w12, [x1, #12]
    ldr     w13, [x1, #16]
    ldr     w14, [x1, #20]
    ldr     w15, [x1, #24]
    ldr     w16, [x1, #28]
    add     w17, w2, #\ctr_offset
    ldr     w19, [x3, #0]
    ldr     w20, [x3, #4]
    ldr     w21, [x3, #8]
    .endm

    .macro STORE_SCALAR ctr_offset, byte_offset
    movz    w23, #0x7865
    movk    w23, #0x6170, lsl #16
    add     w5, w5, w23
    movz    w23, #0x646e
    movk    w23, #0x3320, lsl #16
    add     w6, w6, w23
    movz    w23, #0x2d32
    movk    w23, #0x7962, lsl #16
    add     w7, w7, w23
    movz    w23, #0x6574
    movk    w23, #0x6b20, lsl #16
    add     w8, w8, w23
    ldr     w23, [x1, #0]
    add     w9, w9, w23
    ldr     w23, [x1, #4]
    add     w10, w10, w23
    ldr     w23, [x1, #8]
    add     w11, w11, w23
    ldr     w23, [x1, #12]
    add     w12, w12, w23
    ldr     w23, [x1, #16]
    add     w13, w13, w23
    ldr     w23, [x1, #20]
    add     w14, w14, w23
    ldr     w23, [x1, #24]
    add     w15, w15, w23
    ldr     w23, [x1, #28]
    add     w16, w16, w23
    add     w23, w2, #\ctr_offset
    add     w17, w17, w23
    ldr     w23, [x3, #0]
    add     w19, w19, w23
    ldr     w23, [x3, #4]
    add     w20, w20, w23
    ldr     w23, [x3, #8]
    add     w21, w21, w23

    add     x24, x0, #\byte_offset
    mov     w23, w5
    orr     x23, x23, x6, lsl #32
    ldr     x5, [x24, #0]
    eor     x23, x23, x5
    str     x23, [x24, #0]
    mov     w23, w7
    orr     x23, x23, x8, lsl #32
    ldr     x7, [x24, #8]
    eor     x23, x23, x7
    str     x23, [x24, #8]
    mov     w23, w9
    orr     x23, x23, x10, lsl #32
    ldr     x9, [x24, #16]
    eor     x23, x23, x9
    str     x23, [x24, #16]
    mov     w23, w11
    orr     x23, x23, x12, lsl #32
    ldr     x11, [x24, #24]
    eor     x23, x23, x11
    str     x23, [x24, #24]
    mov     w23, w13
    orr     x23, x23, x14, lsl #32
    ldr     x13, [x24, #32]
    eor     x23, x23, x13
    str     x23, [x24, #32]
    mov     w23, w15
    orr     x23, x23, x16, lsl #32
    ldr     x15, [x24, #40]
    eor     x23, x23, x15
    str     x23, [x24, #40]
    mov     w23, w17
    orr     x23, x23, x19, lsl #32
    ldr     x17, [x24, #48]
    eor     x23, x23, x17
    str     x23, [x24, #48]
    mov     w23, w20
    orr     x23, x23, x21, lsl #32
    ldr     x20, [x24, #56]
    eor     x23, x23, x20
    str     x23, [x24, #56]
    .endm

    .p2align 2
    .globl rock_chacha20_xor4_aarch64
    .globl _rock_chacha20_xor4_aarch64
rock_chacha20_xor4_aarch64:
_rock_chacha20_xor4_aarch64:
    // ABI:
    //   x0 = mutable buffer
    //   x1 = key[32]
    //   w2 = starting counter
    //   x3 = nonce[12]
    //   x4 = number of 4-block groups
    //
    // Multiblock shape: each vector
    // register holds the same ChaCha state word for four consecutive counters.
    // That lets the 20 rounds run four blocks in parallel. Output is
    // transposed with zip instructions and XORed/stored as vectors; this avoids
    // the earlier lane-extraction store schedule.
    cbz     x4, 9f
    sub     sp, sp, #64
    stp     d8, d9, [sp, #0]
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    movz    w6, #0x0003
    movk    w6, #0x0201, lsl #16
    ins     v17.s[0], w6
    movz    w6, #0x0407
    movk    w6, #0x0605, lsl #16
    ins     v17.s[1], w6
    movz    w6, #0x080b
    movk    w6, #0x0a09, lsl #16
    ins     v17.s[2], w6
    movz    w6, #0x0c0f
    movk    w6, #0x0e0d, lsl #16
    ins     v17.s[3], w6

1:
    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    dup     v0.4s, w5
    movz    w5, #0x646e
    movk    w5, #0x3320, lsl #16
    dup     v1.4s, w5
    movz    w5, #0x2d32
    movk    w5, #0x7962, lsl #16
    dup     v2.4s, w5
    movz    w5, #0x6574
    movk    w5, #0x6b20, lsl #16
    dup     v3.4s, w5

    DUP_WORD v4,  x1, 0
    DUP_WORD v5,  x1, 4
    DUP_WORD v6,  x1, 8
    DUP_WORD v7,  x1, 12
    DUP_WORD v8,  x1, 16
    DUP_WORD v9,  x1, 20
    DUP_WORD v10, x1, 24
    DUP_WORD v11, x1, 28

    ins     v12.s[0], w2
    add     w5, w2, #1
    ins     v12.s[1], w5
    add     w5, w2, #2
    ins     v12.s[2], w5
    add     w5, w2, #3
    ins     v12.s[3], w5

    DUP_WORD v13, x3, 0
    DUP_WORD v14, x3, 4
    DUP_WORD v15, x3, 8

    mov     w7, #10

2:
    QR      v0, v4, v8,  v12
    QR      v1, v5, v9,  v13
    QR      v2, v6, v10, v14
    QR      v3, v7, v11, v15
    QR      v0, v5, v10, v15
    QR      v1, v6, v11, v12
    QR      v2, v7, v8,  v13
    QR      v3, v4, v9,  v14

    subs    w7, w7, #1
    b.ne    2b

    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    dup     v16.4s, w5
    add     v0.4s, v0.4s, v16.4s
    movz    w5, #0x646e
    movk    w5, #0x3320, lsl #16
    dup     v16.4s, w5
    add     v1.4s, v1.4s, v16.4s
    movz    w5, #0x2d32
    movk    w5, #0x7962, lsl #16
    dup     v16.4s, w5
    add     v2.4s, v2.4s, v16.4s
    movz    w5, #0x6574
    movk    w5, #0x6b20, lsl #16
    dup     v16.4s, w5
    add     v3.4s, v3.4s, v16.4s

    ADD_WORD v4,  x1, 0
    ADD_WORD v5,  x1, 4
    ADD_WORD v6,  x1, 8
    ADD_WORD v7,  x1, 12
    ADD_WORD v8,  x1, 16
    ADD_WORD v9,  x1, 20
    ADD_WORD v10, x1, 24
    ADD_WORD v11, x1, 28

    ins     v16.s[0], w2
    add     w5, w2, #1
    ins     v16.s[1], w5
    add     w5, w2, #2
    ins     v16.s[2], w5
    add     w5, w2, #3
    ins     v16.s[3], w5
    add     v12.4s, v12.4s, v16.4s

    ADD_WORD v13, x3, 0
    ADD_WORD v14, x3, 4
    ADD_WORD v15, x3, 8

    mov     x10, x0
    add     x11, x0, #64
    add     x12, x0, #128
    add     x13, x0, #192

    TRANSPOSE4 v0, v1, v2, v3
    XOR_STORE4
    TRANSPOSE4 v4, v5, v6, v7
    XOR_STORE4
    TRANSPOSE4 v8, v9, v10, v11
    XOR_STORE4
    TRANSPOSE4 v12, v13, v14, v15
    XOR_STORE4

    add     x0, x0, #256
    add     w2, w2, #4
    subs    x4, x4, #1
    b.ne    1b

    ldp     d8, d9, [sp, #0]
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    add     sp, sp, #64
9:
    ret

    .p2align 2
    .globl rock_chacha20_xor5_aarch64
    .globl _rock_chacha20_xor5_aarch64
rock_chacha20_xor5_aarch64:
_rock_chacha20_xor5_aarch64:
    // ABI:
    //   x0 = mutable buffer
    //   x1 = key[32]
    //   w2 = starting counter
    //   x3 = nonce[12]
    //   x4 = number of 5-block groups
    //
    // Mixed-domain stream kernel. Each group
    // computes one block in scalar integer registers and four following blocks
    // in NEON lanes. This shape helps because ChaCha20 has
    // enough independent work to keep both IALU and NEON pipes occupied. The
    // Rust wrapper still handles all public-length tail cases outside asm.
    cbz     x4, 19f
    sub     sp, sp, #96
    stp     d8, d9, [sp, #0]
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    stp     x19, x20, [sp, #64]
    stp     x21, x22, [sp, #80]
    movz    w6, #0x0003
    movk    w6, #0x0201, lsl #16
    ins     v17.s[0], w6
    movz    w6, #0x0407
    movk    w6, #0x0605, lsl #16
    ins     v17.s[1], w6
    movz    w6, #0x080b
    movk    w6, #0x0a09, lsl #16
    ins     v17.s[2], w6
    movz    w6, #0x0c0f
    movk    w6, #0x0e0d, lsl #16
    ins     v17.s[3], w6

    // These four vectors are invariant for every 5-block group. Keeping them
    // live avoids rebuilding the ChaCha constants both for the initial vector
    // state and for feed-forward after every group. v18..v21 are caller-saved
    // SIMD registers and are otherwise unused by the accepted xor5 path.
    movz    w6, #0x7865
    movk    w6, #0x6170, lsl #16
    dup     v18.4s, w6
    movz    w6, #0x646e
    movk    w6, #0x3320, lsl #16
    dup     v19.4s, w6
    movz    w6, #0x2d32
    movk    w6, #0x7962, lsl #16
    dup     v20.4s, w6
    movz    w6, #0x6574
    movk    w6, #0x6b20, lsl #16
    dup     v21.4s, w6

10:
    // Vector state for counters c+1..c+4. The scalar state below uses c.
    mov     v0.16b, v18.16b
    mov     v1.16b, v19.16b
    mov     v2.16b, v20.16b
    mov     v3.16b, v21.16b

    DUP_WORD v4,  x1, 0
    DUP_WORD v5,  x1, 4
    DUP_WORD v6,  x1, 8
    DUP_WORD v7,  x1, 12
    DUP_WORD v8,  x1, 16
    DUP_WORD v9,  x1, 20
    DUP_WORD v10, x1, 24
    DUP_WORD v11, x1, 28

    add     w5, w2, #1
    ins     v12.s[0], w5
    add     w5, w2, #2
    ins     v12.s[1], w5
    add     w5, w2, #3
    ins     v12.s[2], w5
    add     w5, w2, #4
    ins     v12.s[3], w5

    DUP_WORD v13, x3, 0
    DUP_WORD v14, x3, 4
    DUP_WORD v15, x3, 8

    // Scalar block state for counter c. The mapping follows RFC 8439 word
    // order. x19..x21 are callee-saved because they carry nonce words through
    // the round loop; x22 is a scratch register used for feed-forward/stores.
    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    movz    w6, #0x646e
    movk    w6, #0x3320, lsl #16
    movz    w7, #0x2d32
    movk    w7, #0x7962, lsl #16
    movz    w8, #0x6574
    movk    w8, #0x6b20, lsl #16
    ldr     w9, [x1, #0]
    ldr     w10, [x1, #4]
    ldr     w11, [x1, #8]
    ldr     w12, [x1, #12]
    ldr     w13, [x1, #16]
    ldr     w14, [x1, #20]
    ldr     w15, [x1, #24]
    ldr     w16, [x1, #28]
    mov     w17, w2
    ldr     w19, [x3, #0]
    ldr     w20, [x3, #4]
    ldr     w21, [x3, #8]

    mov     w22, #10

11:
    // Column double-round. NEON and scalar quarter rounds are intentionally
    // paired so the CPU can overlap vector and integer execution resources.
    QRM     v0, v4, v8,  v12, w5, w9,  w13, w17
    QRM     v1, v5, v9,  v13, w6, w10, w14, w19
    QRM     v2, v6, v10, v14, w7, w11, w15, w20
    QRM     v3, v7, v11, v15, w8, w12, w16, w21

    // Diagonal double-round.
    QRM     v0, v5, v10, v15, w5, w10, w15, w21
    QRM     v1, v6, v11, v12, w6, w11, w16, w17
    QRM     v2, v7, v8,  v13, w7, w12, w13, w19
    QRM     v3, v4, v9,  v14, w8, w9,  w14, w20

    subs    w22, w22, #1
    b.ne    11b

    // Feed-forward and store the scalar block before clobbering scalar state
    // registers for vector feed-forward. This keeps the vector store macro's
    // x10..x13 pointer use separate from scalar ChaCha words.
    movz    w22, #0x7865
    movk    w22, #0x6170, lsl #16
    add     w5, w5, w22
    movz    w22, #0x646e
    movk    w22, #0x3320, lsl #16
    add     w6, w6, w22
    movz    w22, #0x2d32
    movk    w22, #0x7962, lsl #16
    add     w7, w7, w22
    movz    w22, #0x6574
    movk    w22, #0x6b20, lsl #16
    add     w8, w8, w22
    ldr     w22, [x1, #0]
    add     w9, w9, w22
    ldr     w22, [x1, #4]
    add     w10, w10, w22
    ldr     w22, [x1, #8]
    add     w11, w11, w22
    ldr     w22, [x1, #12]
    add     w12, w12, w22
    ldr     w22, [x1, #16]
    add     w13, w13, w22
    ldr     w22, [x1, #20]
    add     w14, w14, w22
    ldr     w22, [x1, #24]
    add     w15, w15, w22
    ldr     w22, [x1, #28]
    add     w16, w16, w22
    add     w17, w17, w2
    ldr     w22, [x3, #0]
    add     w19, w19, w22
    ldr     w22, [x3, #4]
    add     w20, w20, w22
    ldr     w22, [x3, #8]
    add     w21, w21, w22

    // Pack scalar words into 64-bit pairs before XOR/store. This mirrors the
    // vendor scalar store strategy and cuts the scalar block memory operations
    // in half compared with fixed-offset 32-bit word stores.
    mov     w22, w5
    orr     x22, x22, x6, lsl #32
    ldr     x5, [x0, #0]
    eor     x22, x22, x5
    str     x22, [x0, #0]
    mov     w22, w7
    orr     x22, x22, x8, lsl #32
    ldr     x7, [x0, #8]
    eor     x22, x22, x7
    str     x22, [x0, #8]
    mov     w22, w9
    orr     x22, x22, x10, lsl #32
    ldr     x9, [x0, #16]
    eor     x22, x22, x9
    str     x22, [x0, #16]
    mov     w22, w11
    orr     x22, x22, x12, lsl #32
    ldr     x11, [x0, #24]
    eor     x22, x22, x11
    str     x22, [x0, #24]
    mov     w22, w13
    orr     x22, x22, x14, lsl #32
    ldr     x13, [x0, #32]
    eor     x22, x22, x13
    str     x22, [x0, #32]
    mov     w22, w15
    orr     x22, x22, x16, lsl #32
    ldr     x15, [x0, #40]
    eor     x22, x22, x15
    str     x22, [x0, #40]
    mov     w22, w17
    orr     x22, x22, x19, lsl #32
    ldr     x17, [x0, #48]
    eor     x22, x22, x17
    str     x22, [x0, #48]
    mov     w22, w20
    orr     x22, x22, x21, lsl #32
    ldr     x20, [x0, #56]
    eor     x22, x22, x20
    str     x22, [x0, #56]

    add     v0.4s, v0.4s, v18.4s
    add     v1.4s, v1.4s, v19.4s
    add     v2.4s, v2.4s, v20.4s
    add     v3.4s, v3.4s, v21.4s

    ADD_WORD v4,  x1, 0
    ADD_WORD v5,  x1, 4
    ADD_WORD v6,  x1, 8
    ADD_WORD v7,  x1, 12
    ADD_WORD v8,  x1, 16
    ADD_WORD v9,  x1, 20
    ADD_WORD v10, x1, 24
    ADD_WORD v11, x1, 28

    add     w5, w2, #1
    ins     v16.s[0], w5
    add     w5, w2, #2
    ins     v16.s[1], w5
    add     w5, w2, #3
    ins     v16.s[2], w5
    add     w5, w2, #4
    ins     v16.s[3], w5
    add     v12.4s, v12.4s, v16.4s

    ADD_WORD v13, x3, 0
    ADD_WORD v14, x3, 4
    ADD_WORD v15, x3, 8

    // Convert the four-lane word-major vectors into block-major registers.
    // The old path stored one 16-byte row into each block at a time, causing
    // sixteen small vector load/store groups. Vendors transpose all rows first
    // and then XOR/store each 64-byte block contiguously; this follows that
    // shape for the four NEON blocks after the scalar block.
    TRANSPOSE4 v0, v1, v2, v3
    mov     v0.16b, v28.16b
    mov     v1.16b, v29.16b
    mov     v2.16b, v30.16b
    mov     v3.16b, v31.16b
    TRANSPOSE4 v4, v5, v6, v7
    mov     v4.16b, v28.16b
    mov     v5.16b, v29.16b
    mov     v6.16b, v30.16b
    mov     v7.16b, v31.16b
    TRANSPOSE4 v8, v9, v10, v11
    mov     v8.16b, v28.16b
    mov     v9.16b, v29.16b
    mov     v10.16b, v30.16b
    mov     v11.16b, v31.16b
    TRANSPOSE4 v12, v13, v14, v15
    mov     v12.16b, v28.16b
    mov     v13.16b, v29.16b
    mov     v14.16b, v30.16b
    mov     v15.16b, v31.16b

    add     x10, x0, #64
    add     x11, x0, #128
    add     x12, x0, #192
    add     x13, x0, #256
    XOR_STORE_BLOCK v0, v4, v8,  v12, x10
    XOR_STORE_BLOCK v1, v5, v9,  v13, x11
    XOR_STORE_BLOCK v2, v6, v10, v14, x12
    XOR_STORE_BLOCK v3, v7, v11, v15, x13

    add     x0, x0, #320
    add     w2, w2, #5
    subs    x4, x4, #1
    b.ne    10b

    ldp     x21, x22, [sp, #80]
    ldp     x19, x20, [sp, #64]
    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8, d9, [sp, #0]
    add     sp, sp, #96
19:
    ret

    .p2align 2
    .globl rock_chacha20_xor6_aarch64
    .globl _rock_chacha20_xor6_aarch64
rock_chacha20_xor6_aarch64:
_rock_chacha20_xor6_aarch64:
    // ABI:
    //   x0 = mutable buffer
    //   x1 = key[32]
    //   w2 = starting counter
    //   x3 = nonce[12]
    //   x4 = number of 6-block groups
    //
    // Large-buffer kernel:
    // instead of the 4-lane vertical layout used by xor4/xor5, this keeps six
    // independent ChaCha blocks as horizontal NEON states. That removes the
    // final transpose and exposes more independent NEON work to the scheduler.
    // It is intentionally separate from xor5 so benchmarks can choose the best
    // public-length path without disturbing the proven medium kernel.
    cbz     x4, 29f
    sub     sp, sp, #48
    stp     d10, d11, [sp, #0]
    stp     d12, d13, [sp, #16]
    stp     d14, d15, [sp, #32]
    add     x6, x1, #16
    movz    w7, #0x0003
    movk    w7, #0x0201, lsl #16
    ins     v27.s[0], w7
    movz    w7, #0x0407
    movk    w7, #0x0605, lsl #16
    ins     v27.s[1], w7
    movz    w7, #0x080b
    movk    w7, #0x0a09, lsl #16
    ins     v27.s[2], w7
    movz    w7, #0x0c0f
    movk    w7, #0x0e0d, lsl #16
    ins     v27.s[3], w7

20:
    INIT_HBLOCK v0,  v1,  v2,  v3,  0
    INIT_HBLOCK v4,  v5,  v6,  v7,  1
    INIT_HBLOCK v10, v11, v12, v13, 2
    INIT_HBLOCK v14, v15, v16, v17, 3
    INIT_HBLOCK v18, v19, v20, v21, 4
    INIT_HBLOCK v22, v23, v24, v25, 5

    mov     w7, #10

21:
    DOUBLEH v0,  v1,  v2,  v3
    DOUBLEH v4,  v5,  v6,  v7
    DOUBLEH v10, v11, v12, v13
    DOUBLEH v14, v15, v16, v17
    DOUBLEH v18, v19, v20, v21
    DOUBLEH v22, v23, v24, v25

    subs    w7, w7, #1
    b.ne    21b

    ADD_STORE_HBLOCK v0,  v1,  v2,  v3,  0, 0
    ADD_STORE_HBLOCK v4,  v5,  v6,  v7,  1, 64
    ADD_STORE_HBLOCK v10, v11, v12, v13, 2, 128
    ADD_STORE_HBLOCK v14, v15, v16, v17, 3, 192
    ADD_STORE_HBLOCK v18, v19, v20, v21, 4, 256
    ADD_STORE_HBLOCK v22, v23, v24, v25, 5, 320

    add     x0, x0, #384
    add     w2, w2, #6
    subs    x4, x4, #1
    b.ne    20b

    ldp     d14, d15, [sp, #32]
    ldp     d12, d13, [sp, #16]
    ldp     d10, d11, [sp, #0]
    add     sp, sp, #48
29:
    ret

    .p2align 2
    .globl rock_chacha20_xor8_aarch64
    .globl _rock_chacha20_xor8_aarch64
rock_chacha20_xor8_aarch64:
_rock_chacha20_xor8_aarch64:
    // ABI:
    //   x0 = mutable buffer
    //   x1 = key[32]
    //   w2 = starting counter
    //   x3 = nonce[12]
    //   x4 = number of 8-block groups
    //   x5 = optional one-block tail flag
    //
    // Production 512-byte boundary for rock's long AArch64 path. It keeps six
    // horizontal NEON blocks live for the whole group and uses the same high
    // level schedule as the CRYPTOGAMS family: five NEON double-rounds are
    // interleaved with a complete scalar block, that scalar block is stored,
    // and the remaining five NEON double-rounds are interleaved with the next
    // scalar block. This lets two IALU blocks share the latency window of one
    // six-block NEON group ; the code here is written for rock, only the idea is shared.
    cbz     x4, 49f
    sub     sp, sp, #112
    stp     d10, d11, [sp, #0]
    stp     d12, d13, [sp, #16]
    stp     d14, d15, [sp, #32]
    stp     x19, x20, [sp, #48]
    stp     x21, x22, [sp, #64]
    stp     x23, x24, [sp, #80]
    str     x5, [sp, #96]
    add     x6, x1, #16
    movz    w7, #0x0003
    movk    w7, #0x0201, lsl #16
    ins     v27.s[0], w7
    movz    w7, #0x0407
    movk    w7, #0x0605, lsl #16
    ins     v27.s[1], w7
    movz    w7, #0x080b
    movk    w7, #0x0a09, lsl #16
    ins     v27.s[2], w7
    movz    w7, #0x0c0f
    movk    w7, #0x0e0d, lsl #16
    ins     v27.s[3], w7

    // Feed-forward cache for the six NEON blocks. v28 holds sigma, v29/v30
    // hold the two key halves, and v31 holds nonce lanes with lane 0 patched
    // per block with the public counter. These values are invariant across
    // every 512-byte group for a single key/nonce invocation.
    movz    w5, #0x7865
    movk    w5, #0x6170, lsl #16
    ins     v28.s[0], w5
    movz    w5, #0x646e
    movk    w5, #0x3320, lsl #16
    ins     v28.s[1], w5
    movz    w5, #0x2d32
    movk    w5, #0x7962, lsl #16
    ins     v28.s[2], w5
    movz    w5, #0x6574
    movk    w5, #0x6b20, lsl #16
    ins     v28.s[3], w5
    ld1     {v29.4s}, [x1]
    ld1     {v30.4s}, [x6]
    movi    v31.4s, #0
    ldr     w5, [x3, #0]
    ins     v31.s[1], w5
    ldr     w5, [x3, #4]
    ins     v31.s[2], w5
    ldr     w5, [x3, #8]
    ins     v31.s[3], w5

40:
    INIT_HBLOCK v0,  v1,  v2,  v3,  2
    INIT_HBLOCK v4,  v5,  v6,  v7,  3
    INIT_HBLOCK v10, v11, v12, v13, 4
    INIT_HBLOCK v14, v15, v16, v17, 5
    INIT_HBLOCK v18, v19, v20, v21, 6
    INIT_HBLOCK v22, v23, v24, v25, 7

    // Upper half: NEON blocks c+2..c+7 advance by five double-rounds while
    // scalar block c completes all ten double-rounds. Each loop iteration runs
    // one NEON column/diagonal pair but two scalar column/diagonal pairs, which
    // gives the 6xNEON+2xIALU split.
    INIT_SCALAR 0
    mov     w22, #5

41:
    HROUND0 v0,  v1,  v2,  v3
    SQR     w5, w9,  w13, w17
    HROUND0 v4,  v5,  v6,  v7
    SQR     w6, w10, w14, w19
    HROUND0 v10, v11, v12, v13
    SQR     w7, w11, w15, w20
    HROUND0 v14, v15, v16, v17
    SQR     w8, w12, w16, w21
    HROUND0 v18, v19, v20, v21
    SQR     w5, w10, w15, w21
    HROUND0 v22, v23, v24, v25
    SQR     w6, w11, w16, w17
    SQR     w7, w12, w13, w19
    SQR     w8, w9,  w14, w20

    HROUND1 v0,  v1,  v2,  v3
    SQR     w5, w9,  w13, w17
    HROUND1 v4,  v5,  v6,  v7
    SQR     w6, w10, w14, w19
    HROUND1 v10, v11, v12, v13
    SQR     w7, w11, w15, w20
    HROUND1 v14, v15, v16, v17
    SQR     w8, w12, w16, w21
    HROUND1 v18, v19, v20, v21
    SQR     w5, w10, w15, w21
    SQR     w6, w11, w16, w17
    HROUND1 v22, v23, v24, v25
    SQR     w7, w12, w13, w19
    SQR     w8, w9,  w14, w20
    subs    w22, w22, #1
    b.ne    41b

    STORE_SCALAR 0, 0

    // Lower half: keep the six NEON states live and finish their remaining
    // five double-rounds while scalar block c+1 completes all ten.
    INIT_SCALAR 1
    mov     w22, #5

42:
    HROUND0 v0,  v1,  v2,  v3
    SQR     w5, w9,  w13, w17
    HROUND0 v4,  v5,  v6,  v7
    SQR     w6, w10, w14, w19
    HROUND0 v10, v11, v12, v13
    SQR     w7, w11, w15, w20
    HROUND0 v14, v15, v16, v17
    SQR     w8, w12, w16, w21
    HROUND0 v18, v19, v20, v21
    SQR     w5, w10, w15, w21
    HROUND0 v22, v23, v24, v25
    SQR     w6, w11, w16, w17
    SQR     w7, w12, w13, w19
    SQR     w8, w9,  w14, w20

    HROUND1 v0,  v1,  v2,  v3
    SQR     w5, w9,  w13, w17
    HROUND1 v4,  v5,  v6,  v7
    SQR     w6, w10, w14, w19
    HROUND1 v10, v11, v12, v13
    SQR     w7, w11, w15, w20
    HROUND1 v14, v15, v16, v17
    SQR     w8, w12, w16, w21
    HROUND1 v18, v19, v20, v21
    SQR     w5, w10, w15, w21
    SQR     w6, w11, w16, w17
    HROUND1 v22, v23, v24, v25
    SQR     w7, w12, w13, w19
    SQR     w8, w9,  w14, w20
    subs    w22, w22, #1
    b.ne    42b

    STORE_SCALAR 1, 64

    // The scalar rounds use w6 as a ChaCha state word, which clobbers the
    // x6 key-half pointer used by INIT_HBLOCK/ADD_STORE_HBLOCK. Recreate it
    // before storing the NEON half of this 512-byte group.
    add     x6, x1, #16

    ADD_STORE_HBLOCK_CACHED v0,  v1,  v2,  v3,  2, 128
    ADD_STORE_HBLOCK_CACHED v4,  v5,  v6,  v7,  3, 192
    ADD_STORE_HBLOCK_CACHED v10, v11, v12, v13, 4, 256
    ADD_STORE_HBLOCK_CACHED v14, v15, v16, v17, 5, 320
    ADD_STORE_HBLOCK_CACHED v18, v19, v20, v21, 6, 384
    ADD_STORE_HBLOCK_CACHED v22, v23, v24, v25, 7, 448

    add     x0, x0, #512
    add     w2, w2, #8
    subs    x4, x4, #1
    b.ne    40b

    // AWS-LC keeps short tails inside the same assembly frame after the
    // 512-byte loop. The common rock case is a public one-block tail after
    // one or more xor8 groups, for example 1088 bytes = 2*512 + 64. Handling
    // that block here avoids returning to Rust and entering a separate
    // medium/tail kernel with a fresh setup.
    ldr     x24, [sp, #96]
    cbz     x24, 48f
    INIT_SCALAR 0
    mov     w22, #10

43:
    SQR     w5, w9,  w13, w17
    SQR     w6, w10, w14, w19
    SQR     w7, w11, w15, w20
    SQR     w8, w12, w16, w21
    SQR     w5, w10, w15, w21
    SQR     w6, w11, w16, w17
    SQR     w7, w12, w13, w19
    SQR     w8, w9,  w14, w20
    subs    w22, w22, #1
    b.ne    43b

    STORE_SCALAR 0, 0

48:
    ldp     x23, x24, [sp, #80]
    ldp     x21, x22, [sp, #64]
    ldp     x19, x20, [sp, #48]
    ldp     d14, d15, [sp, #32]
    ldp     d12, d13, [sp, #16]
    ldp     d10, d11, [sp, #0]
    add     sp, sp, #112
49:
    ret
