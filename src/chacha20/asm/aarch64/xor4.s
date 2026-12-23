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
