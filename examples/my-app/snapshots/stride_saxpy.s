# stride_saxpy(gpr, gpr, gpr, gpr, vec, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   x: vmulss v, a, [x + i * 4]: 4 bytes each time round, `4 * nctaid.x * ntid.x` bytes on
#   y: vaddss v, v, [y + i * 4]: 4 bytes each time round, `4 * nctaid.x * ntid.x` bytes on
#   y: vmovss [y + i * 4], v: 4 bytes each time round, `4 * nctaid.x * ntid.x` bytes on, 16 threads of a block may write one line, not told whether two blocks write one line, as it moves with `tid.x`
#   x: not told how many times a byte is read, as it moves by a step kernite does not know
#   y: not told how many times a byte is read, as it moves by a step kernite does not know
# frame: 0 bytes aligned to 0, saves []
# x=rdi x.len=rsi y=rdx y.len=rcx a=ymm0 i=rax
# step=rsi v=ymm1 grid=r8
    .p2align 6
    mov rax, qword ptr [r8 + 24]
    imul rax, qword ptr [r8 + 96]
    add rax, qword ptr [r8 + 72]
    mov rsi, qword ptr [r8 + 48]
    imul rsi, qword ptr [r8 + 96]
    .p2align 5
2:
    cmp rax, rcx
    jae 3f
    vmulss xmm1, xmm0, dword ptr [rdi + rax*4]
    vaddss xmm1, xmm1, dword ptr [rdx + rax*4]
    vmovss dword ptr [rdx + rax*4], xmm1
    add rax, rsi
    jmp 2b
3:
    ret
