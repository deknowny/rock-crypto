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
