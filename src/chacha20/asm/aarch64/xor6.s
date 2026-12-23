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
