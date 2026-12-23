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
