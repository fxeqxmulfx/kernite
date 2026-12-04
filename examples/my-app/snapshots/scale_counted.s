# scale_counted(gpr, gpr, vec) -> ()
# needs: avx, avx2
# frame: 0 bytes aligned to 0, saves []
# xs=rdi n=rsi s=ymm0 i=rax o=rcx v=ymm1
# k=ymm0
    .p2align 6
    vbroadcastss ymm0, xmm0
    xor eax, eax
    .p2align 5
2:
    cmp rax, rsi
    jae 3f
    lea rcx, [rax*8]
    vmovaps ymm1, ymmword ptr [rdi + rcx*4]
    vmulps ymm1, ymm1, ymm0
    vmovaps ymmword ptr [rdi + rcx*4], ymm1
    inc rax
    jmp 2b
3:
    vzeroupper
    ret
