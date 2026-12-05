# rmsnorm_bwd(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx, avx2, fma
# A thread moves, in lines of 64 bytes:
#   dy: vmovss v, [dy]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 4]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 4]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 8]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 8]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 12]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 12]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 16]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 16]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 20]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 20]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 24]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 24]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 28]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 28]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 32]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 32]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 36]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 36]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 40]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 40]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 44]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 44]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 48]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 48]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 52]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 52]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 56]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 56]: 4 bytes each time round, 64 on, every byte of each line used
#   dy: vmovss v, [dy + 60]: 4 bytes each time round, 64 on, every byte of each line used
#   x: vfmadd231ss dot, v, [x + 60]: 4 bytes each time round, 64 on, every byte of each line used
#   r: vmovss s, [r]: 4 bytes each time round, 4 on, every byte of each line used
#   dy: vmulps g, s, [dy]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   x: vfnmadd231ps g, c, [x]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dx: vaddps g, g, [dx]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dx: vmovups [dx], g: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dy: vmulps g, s, [dy + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   x: vfnmadd231ps g, c, [x + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dx: vaddps g, g, [dx + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dx: vmovups [dx + 32], g: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   dx: each byte is read at most once
#   dy: each byte is read at most twice
#   x: each byte is read at most twice
#   r: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# dx=rdi dy=rsi x=rdx r=rcx n=r8 dot=ymm0
# v=ymm1 s=ymm1 c=ymm2 g=ymm0
    .p2align 6
    test r8, r8
    jz 3f
    .p2align 5
2:
    vxorps xmm0, xmm0, xmm0
    vmovss xmm1, dword ptr [rsi]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx]
    vmovss xmm1, dword ptr [rsi + 4]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 4]
    vmovss xmm1, dword ptr [rsi + 8]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 8]
    vmovss xmm1, dword ptr [rsi + 12]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 12]
    vmovss xmm1, dword ptr [rsi + 16]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 16]
    vmovss xmm1, dword ptr [rsi + 20]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 20]
    vmovss xmm1, dword ptr [rsi + 24]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 24]
    vmovss xmm1, dword ptr [rsi + 28]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 28]
    vmovss xmm1, dword ptr [rsi + 32]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 32]
    vmovss xmm1, dword ptr [rsi + 36]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 36]
    vmovss xmm1, dword ptr [rsi + 40]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 40]
    vmovss xmm1, dword ptr [rsi + 44]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 44]
    vmovss xmm1, dword ptr [rsi + 48]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 48]
    vmovss xmm1, dword ptr [rsi + 52]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 52]
    vmovss xmm1, dword ptr [rsi + 56]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 56]
    vmovss xmm1, dword ptr [rsi + 60]
    vfmadd231ss xmm0, xmm1, dword ptr [rdx + 60]
    # c = dot r^3 / E
    vmovss xmm1, dword ptr [rcx]
    vmulss xmm2, xmm1, xmm1
    vmulss xmm2, xmm2, xmm1
    vmulss xmm2, xmm0, xmm2
    vmulss xmm2, xmm2, dword ptr [rip + {c0}]
    vbroadcastss ymm2, xmm2
    vbroadcastss ymm1, xmm1
    # dx += dy r - c x
    vmulps ymm0, ymm1, ymmword ptr [rsi]
    vfnmadd231ps ymm0, ymm2, ymmword ptr [rdx]
    vaddps ymm0, ymm0, ymmword ptr [rdi]
    vmovups ymmword ptr [rdi], ymm0
    vmulps ymm0, ymm1, ymmword ptr [rsi + 32]
    vfnmadd231ps ymm0, ymm2, ymmword ptr [rdx + 32]
    vaddps ymm0, ymm0, ymmword ptr [rdi + 32]
    vmovups ymmword ptr [rdi + 32], ymm0
    add rdi, 64
    add rsi, 64
    add rdx, 64
    add rcx, 4
    dec r8
    jnz 2b
3:
    vzeroupper
    ret
# c0, aligned to 4:
#   00 00 80 3d
