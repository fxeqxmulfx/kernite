# scale_volume(gpr, gpr, gpr, gpr, vec, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   y: vmulss v, a, [y + i * 4]: 4 bytes
#   y: vmovss [y + i * 4], v: 4 bytes, not told whether two threads of a block write one line, as it moves with `tid.z`, not told whether two blocks write one line, as it moves with `ctaid.z`
#   y: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# y=rdi y.len=rsi rows=rdx cols=rcx a=ymm0 i=r10
# row=r9 col=rax v=ymm0 grid=r8
    mov rax, qword ptr [r8 + 24]
    imul rax, qword ptr [r8 + 96]
    add rax, qword ptr [r8 + 72]
    cmp rax, rcx
    jae 2f
    mov r9, qword ptr [r8 + 32]
    imul r9, qword ptr [r8 + 104]
    add r9, qword ptr [r8 + 80]
    cmp r9, rdx
    jae 2f
    mov r10, qword ptr [r8 + 40]
    imul r10, qword ptr [r8 + 112]
    add r10, qword ptr [r8 + 88]
    imul r10, rdx
    add r10, r9
    imul r10, rcx
    add r10, rax
    cmp r10, rsi
    jae 2f
    vmulss xmm0, xmm0, dword ptr [rdi + r10*4]
    vmovss dword ptr [rdi + r10*4], xmm0
2:
    ret
