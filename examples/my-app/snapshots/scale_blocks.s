# scale_blocks(gpr, gpr, vec, gpr) -> ()
# needs: avx, avx2
# frame: 0 bytes aligned to 0, saves []
# x=rdi n=rsi s=ymm0 i=rax end=rcx next=rdx
# w=ymm0 v=ymm1 grid=rdx
    .p2align 6
    vbroadcastss ymm0, xmm0
    # the block's floats, from the first of its chunk to its last, or the last of x
    mov rax, qword ptr [rdx + 24]
    shl rax, 10
    lea rcx, [rax + 1024]
    cmp rcx, rsi
    cmova rcx, rsi
    .p2align 5
2:
    lea rdx, [rax + 8]
    cmp rdx, rcx
    ja 3f
    vmulps ymm1, ymm0, ymmword ptr [rdi + rax*4]
    vmovups ymmword ptr [rdi + rax*4], ymm1
    mov rax, rdx
    jmp 2b
    .p2align 5
3:
    cmp rax, rcx
    jae 4f
    vmulss xmm1, xmm0, dword ptr [rdi + rax*4]
    vmovss dword ptr [rdi + rax*4], xmm1
    inc rax
    jmp 3b
4:
    vzeroupper
    ret
