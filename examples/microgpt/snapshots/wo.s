# wo(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   x: vbroadcastss b, [x]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 32]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 4]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 64]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 96]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 8]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 128]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 160]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 12]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 192]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 224]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 16]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 256]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 288]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 20]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 320]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 352]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 24]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 384]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 416]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 28]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 448]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 480]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 32]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 512]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 544]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 36]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 576]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 608]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 40]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 640]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 672]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 44]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 704]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 736]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 48]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 768]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 800]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 52]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 832]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 864]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 56]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 896]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 928]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 60]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 960]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 992]: 32 bytes, the same each time round, may cross a line
#   res: vaddps acc0, acc0, [res]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   y: vmovups [y], acc0: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   res: vaddps acc1, acc1, [res + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   y: vmovups [y + 32], acc1: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   x: each byte is read at most once
#   w: not told how many times a byte is read, as a loop reads it again each time round
#   res: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# y=rdi x=rsi w=rdx res=rcx n=r8 acc0=ymm0
# acc1=ymm1 b=ymm2
    .p2align 6
    test r8, r8
    jz 3f
    .p2align 5
2:
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vbroadcastss ymm2, dword ptr [rsi]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 32]
    vbroadcastss ymm2, dword ptr [rsi + 4]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 64]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 96]
    vbroadcastss ymm2, dword ptr [rsi + 8]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 128]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 160]
    vbroadcastss ymm2, dword ptr [rsi + 12]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 192]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 224]
    vbroadcastss ymm2, dword ptr [rsi + 16]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 256]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 288]
    vbroadcastss ymm2, dword ptr [rsi + 20]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 320]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 352]
    vbroadcastss ymm2, dword ptr [rsi + 24]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 384]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 416]
    vbroadcastss ymm2, dword ptr [rsi + 28]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 448]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 480]
    vbroadcastss ymm2, dword ptr [rsi + 32]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 512]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 544]
    vbroadcastss ymm2, dword ptr [rsi + 36]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 576]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 608]
    vbroadcastss ymm2, dword ptr [rsi + 40]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 640]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 672]
    vbroadcastss ymm2, dword ptr [rsi + 44]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 704]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 736]
    vbroadcastss ymm2, dword ptr [rsi + 48]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 768]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 800]
    vbroadcastss ymm2, dword ptr [rsi + 52]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 832]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 864]
    vbroadcastss ymm2, dword ptr [rsi + 56]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 896]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 928]
    vbroadcastss ymm2, dword ptr [rsi + 60]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 960]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 992]
    vaddps ymm0, ymm0, ymmword ptr [rcx]
    vmovups ymmword ptr [rdi], ymm0
    vaddps ymm1, ymm1, ymmword ptr [rcx + 32]
    vmovups ymmword ptr [rdi + 32], ymm1
    add rsi, 64
    add rdi, 64
    add rcx, 64
    dec r8
    jnz 2b
3:
    vzeroupper
    ret
