# sum_blocks(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   x: vaddss s, s, [x + i * 4]: 4 bytes each time round, `4 * ntid.x` bytes on
#   parts: vmovss [parts + part * 4], s: 4 bytes, 16 threads of a block may write one line, not told whether two blocks write one line, as it moves with `tid.x`
#   parts: vaddss s, s, [parts + part * 4]: 4 bytes each time round, 4 on, every byte of each line used
#   sums: vmovss [sums + b * 4], s: 4 bytes, every thread of a block may write one line, 16 blocks may write one line
#   x: not told how many times a byte is read, as it moves by a step kernite does not know
#   parts: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x=rdi parts=rsi sums=rdx n=rcx b=rax i=r9
# end=r10 part=rcx s=ymm0 grid=r8 meet=rdi count=r9
# line=r10
    .p2align 6
    mov rax, qword ptr [r8]
    mov r9, rax
    shl r9, 10
    lea r10, [r9 + 1024]
    cmp r10, rcx
    cmova r10, rcx
    add r9, qword ptr [r8 + 48]
    vxorps xmm0, xmm0, xmm0
    .p2align 5
2:
    cmp r9, r10
    jae 3f
    vaddss xmm0, xmm0, dword ptr [rdi + r9*4]
    add r9, qword ptr [r8 + 72]
    jmp 2b
3:
    mov rcx, rax
    imul rcx, qword ptr [r8 + 72]
    add rcx, qword ptr [r8 + 48]
    vmovss dword ptr [rsi + rcx*4], xmm0
    # bar.sync(0)
    mov rdi, qword ptr [r8 + 112]
    mov r9, qword ptr [rdi]
    inc r9
    mov qword ptr [rdi], r9
    add rdi, 8
    .p2align 5
4:
    mov r10, qword ptr [rdi]
    test r10, r10
    jz 7f
    mov qword ptr [r10], r9
    mov r10, qword ptr [rdi + 8]
    .p2align 5
5:
    cmp qword ptr [r10], r9
    jae 6f
    pause
    jmp 5b
6:
    add rdi, 16
    jmp 4b
7:
    cmp qword ptr [r8 + 48], 0
    jnz 9f
    vxorps xmm0, xmm0, xmm0
    xor r9d, r9d
    .p2align 5
8:
    vaddss xmm0, xmm0, dword ptr [rsi + rcx*4]
    inc rcx
    inc r9
    cmp r9, qword ptr [r8 + 72]
    jb 8b
    vmovss dword ptr [rdx + rax*4], xmm0
9:
    ret
