# embed(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   tokens: mov tok, [tokens + t0 * 4]: 4 bytes each time round, 4 on, every byte of each line used
#   p: vmovups x, [p + tok]: 32 bytes each time round, at an address not followed, as `tok` is a value loaded from memory
#   p: vaddps x, x, [p + at + 1728]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   x0: vmovups [x0 + at], x: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   p: vmovups x, [p + tok + 32]: 32 bytes each time round, at an address not followed, as `tok` is a value loaded from memory
#   p: vaddps x, x, [p + at + 1760]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   x0: vmovups [x0 + at + 32], x: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   p: not told how many times a byte is read, as a load of it is not followed
#   tokens: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x0=rdi p=rsi tokens=rdx t0=rcx n=r8 tok=rax
# at=r9 x=ymm0
    .p2align 6
    cmp rcx, r8
    jae 3f
    .p2align 5
2:
    mov eax, dword ptr [rdx + rcx*4]
    shl rax, 6
    mov r9, rcx
    shl r9, 6
    vmovups ymm0, ymmword ptr [rsi + rax*1]
    vaddps ymm0, ymm0, ymmword ptr [rsi + r9*1 + 1728]
    vmovups ymmword ptr [rdi + r9*1], ymm0
    vmovups ymm0, ymmword ptr [rsi + rax*1 + 32]
    vaddps ymm0, ymm0, ymmword ptr [rsi + r9*1 + 1760]
    vmovups ymmword ptr [rdi + r9*1 + 32], ymm0
    inc rcx
    cmp rcx, r8
    jb 2b
3:
    vzeroupper
    ret
