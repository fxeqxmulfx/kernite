# add_matrix(gpr, gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   y: vmovss v, [y + i * 4]: 4 bytes
#   x: vaddss v, v, [x + i * 4]: 4 bytes
#   y: vmovss [y + i * 4], v: 4 bytes, not told whether two threads of a block write one line, as it moves with `tid.y`, not told whether two blocks write one line, as it moves with `ctaid.y`
#   x: each byte is read at most once
#   y: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x=rdi x.len=rsi y=rdx y.len=rcx cols=r8 i=rsi
# col=rax v=ymm0 grid=r9
    mov rax, qword ptr [r9 + 24]
    imul rax, qword ptr [r9 + 96]
    add rax, qword ptr [r9 + 72]
    cmp rax, r8
    jae 2f
    mov rsi, qword ptr [r9 + 32]
    imul rsi, qword ptr [r9 + 104]
    add rsi, qword ptr [r9 + 80]
    imul rsi, r8
    add rsi, rax
    cmp rsi, rcx
    jae 2f
    vmovss xmm0, dword ptr [rdx + rsi*4]
    vaddss xmm0, xmm0, dword ptr [rdi + rsi*4]
    vmovss dword ptr [rdx + rsi*4], xmm0
2:
    ret
