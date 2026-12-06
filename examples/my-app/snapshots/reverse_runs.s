# reverse_runs(gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   x: vmovss v, [x + i * 4]: 4 bytes
#   run: vmovss [run + t * 4], v: 4 bytes, 16 threads of a block may write one line
#   run: vmovss v, [run + j * 4]: 4 bytes
#   x: vmovss [x + i * 4], v: 4 bytes, 16 threads of a block may write one line, not told whether two blocks write one line, as it moves with `tid.x`
#   x: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x=rdi i=rcx j=rsi t=rdx v=ymm0 grid=rsi
# meet=r8 count=r9 line=r10 launched=rax
    .p2align 6
    mov rax, qword ptr [rsi + 104]
    mov rcx, qword ptr [rsi]
    imul rcx, qword ptr [rsi + 72]
    add rcx, qword ptr [rsi + 48]
    mov rdx, qword ptr [rsi + 48]
    vmovss xmm0, dword ptr [rdi + rcx*4]
    vmovss dword ptr [rax + rdx*4], xmm0
    # bar.sync(0)
    mov r8, qword ptr [rsi + 112]
    mov r9, qword ptr [r8]
    inc r9
    mov qword ptr [r8], r9
    add r8, 8
    .p2align 5
2:
    mov r10, qword ptr [r8]
    test r10, r10
    jz 5f
    mov qword ptr [r10], r9
    mov r10, qword ptr [r8 + 8]
    .p2align 5
3:
    cmp qword ptr [r10], r9
    jae 4f
    pause
    jmp 3b
4:
    add r8, 16
    jmp 2b
5:
    mov rsi, qword ptr [rsi + 72]
    sub rsi, rdx
    dec rsi
    vmovss xmm0, dword ptr [rax + rsi*4]
    vmovss dword ptr [rdi + rcx*4], xmm0
    ret
