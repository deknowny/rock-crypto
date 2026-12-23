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
