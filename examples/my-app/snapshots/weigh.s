# weigh(gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   WEIGHTS: vbroadcastf128 w, [WEIGHTS]: 16 bytes, may cross a line
#   x: vmulps v, w, [x]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   x: vmovups [x], v: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   x: vmulps v, w, [x]: 16 bytes, may cross a line
#   x: vmovups [x], v: 16 bytes, may cross a line
#   x: vmovss v, [x + i * 4]: 4 bytes each time round, 4 on, may cross a line, every byte of each line used
#   WEIGHTS: vmulss v, v, [weights + i * 4]: 4 bytes each time round, 4 on, every byte of each line used
#   x: vmovss [x + i * 4], v: 4 bytes each time round, 4 on, may cross a line, every byte of each line used
#   x: not told how many times a byte is read, as its loads are in different loops, which kernite does not compare
# frame: 0 bytes aligned to 0, saves []
# x=rdi n=rsi w=ymm0 v=ymm1 weights=rax i=rcx
    .p2align 6
    vbroadcastf128 ymm0, xmmword ptr [rip + {WEIGHTS}]
    cmp rsi, 8
    jb 3f
    .p2align 5
2:
    vmulps ymm1, ymm0, ymmword ptr [rdi]
    vmovups ymmword ptr [rdi], ymm1
    add rdi, 32
    sub rsi, 8
    cmp rsi, 8
    jae 2b
3:
    cmp rsi, 4
    jb 4f
    vmulps xmm1, xmm0, xmmword ptr [rdi]
    vmovups xmmword ptr [rdi], xmm1
    add rdi, 16
    sub rsi, 4
4:
    test rsi, rsi
    jz 6f
    # the weights' address, for an index
    lea rax, [rip + {WEIGHTS}]
    xor ecx, ecx
    .p2align 5
5:
    vmovss xmm1, dword ptr [rdi + rcx*4]
    vmulss xmm1, xmm1, dword ptr [rax + rcx*4]
    vmovss dword ptr [rdi + rcx*4], xmm1
    inc rcx
    cmp rcx, rsi
    jnz 5b
6:
    vzeroupper
    ret
