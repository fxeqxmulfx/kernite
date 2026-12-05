# xent(gpr, gpr, gpr, vec, gpr) -> ()
# needs: avx, avx2
# A thread moves, in lines of 64 bytes:
#   probs: vmulps g, inv_n, [probs]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   d: vmovups [d], g: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   probs: vmulps g, inv_n, [probs + 32]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   d: vmovups [d + 32], g: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   probs: vmulps g, inv_n, [probs + 64]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   d: vmovups [d + 64], g: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   probs: vmulps g, inv_n, [probs + 96]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   d: vmovups [d + 96], g: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   targets: mov j, [targets]: 4 bytes each time round, 4 on, every byte of each line used
#   probs: vmovss g, [probs + j * 4]: 4 bytes each time round, at an address not followed, as `j` is a value loaded from memory
#   d: vmovss [d + j * 4], g: 4 bytes each time round, at an address not followed, as `j` is a value loaded from memory
#   probs: not told how many times a byte is read, as a load of it is not followed
#   targets: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# d=rdi probs=rsi targets=rdx inv_n=ymm0 n=rcx g=ymm1
# j=rax
    .p2align 6
    test rcx, rcx
    jz 3f
    vbroadcastss ymm0, xmm0
    .p2align 5
2:
    vmulps ymm1, ymm0, ymmword ptr [rsi]
    vmovups ymmword ptr [rdi], ymm1
    vmulps ymm1, ymm0, ymmword ptr [rsi + 32]
    vmovups ymmword ptr [rdi + 32], ymm1
    vmulps ymm1, ymm0, ymmword ptr [rsi + 64]
    vmovups ymmword ptr [rdi + 64], ymm1
    vmulps ymm1, ymm0, ymmword ptr [rsi + 96]
    vmovups ymmword ptr [rdi + 96], ymm1
    # the target's
    mov eax, dword ptr [rdx]
    vmovss xmm1, dword ptr [rsi + rax*4]
    vsubss xmm1, xmm1, dword ptr [rip + {c0}]
    vmulss xmm1, xmm1, xmm0
    vmovss dword ptr [rdi + rax*4], xmm1
    add rdi, 128
    add rsi, 128
    add rdx, 4
    dec rcx
    jnz 2b
3:
    vzeroupper
    ret
# c0, aligned to 4:
#   00 00 80 3f
