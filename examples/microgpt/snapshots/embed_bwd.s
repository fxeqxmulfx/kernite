# embed_bwd(gpr, gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   tokens: mov tok, [tokens]: 4 bytes each time round, 4 on, every byte of each line used
#   dx0: vmovups d, [dx0]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: vaddps s, d, [g + tok]: 32 bytes each time round, at an address not followed, as `tok` is a value loaded from memory
#   g: vmovups [g + tok], s: 32 bytes each time round, at an address not followed, as `tok` is a value loaded from memory
#   g: vaddps s, d, [at]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: vmovups [at], s: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dx0: vmovups d, [dx0 + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: vaddps s, d, [g + tok + 32]: 32 bytes each time round, at an address not followed, as `tok` is a value loaded from memory
#   g: vmovups [g + tok + 32], s: 32 bytes each time round, at an address not followed, as `tok` is a value loaded from memory
#   g: vaddps s, d, [at + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: vmovups [at + 32], s: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: not told how many times a byte is read, as a load of it is not followed
#   dx0: each byte is read at most once
#   tokens: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# g=rdi dx0=rsi tokens=rdx n=rcx at=rax tok=r8
# d=ymm0 s=ymm1
    .p2align 6
    test rcx, rcx
    jz 3f
    lea rax, [rdi + 1728]
    .p2align 5
2:
    mov r8d, dword ptr [rdx]
    shl r8, 6
    vmovups ymm0, ymmword ptr [rsi]
    vaddps ymm1, ymm0, ymmword ptr [rdi + r8*1]
    vmovups ymmword ptr [rdi + r8*1], ymm1
    vaddps ymm1, ymm0, ymmword ptr [rax]
    vmovups ymmword ptr [rax], ymm1
    vmovups ymm0, ymmword ptr [rsi + 32]
    vaddps ymm1, ymm0, ymmword ptr [rdi + r8*1 + 32]
    vmovups ymmword ptr [rdi + r8*1 + 32], ymm1
    vaddps ymm1, ymm0, ymmword ptr [rax + 32]
    vmovups ymmword ptr [rax + 32], ymm1
    add rdx, 4
    add rsi, 64
    add rax, 64
    dec rcx
    jnz 2b
3:
    vzeroupper
    ret
