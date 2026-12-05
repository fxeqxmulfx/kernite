# saxpy(gpr, gpr, gpr, gpr, vec, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   x: vmulss v, a, [x + i * 4]: 4 bytes
#   y: vaddss v, v, [y + i * 4]: 4 bytes
#   y: vmovss [y + i * 4], v: 4 bytes, 16 threads of a block may write one line, not told whether two blocks write one line, as it moves with `tid.x`
#   x: each byte is read at most once
#   y: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x=rdi x.len=rsi y=rdx y.len=rcx a=ymm0 i=rax
# v=ymm0 grid=r8
    mov rax, qword ptr [r8 + 24]
    imul rax, qword ptr [r8 + 96]
    add rax, qword ptr [r8 + 72]
    cmp rax, rcx
    jae 2f
    vmulss xmm0, xmm0, dword ptr [rdi + rax*4]
    vaddss xmm0, xmm0, dword ptr [rdx + rax*4]
    vmovss dword ptr [rdx + rax*4], xmm0
2:
    ret
