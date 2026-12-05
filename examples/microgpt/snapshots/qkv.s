# qkv(gpr, gpr, gpr, gpr) -> ()
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   x: vbroadcastss b, [x]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 32]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 64]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 96]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 128]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 160]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 4]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 192]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 224]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 256]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 288]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 320]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 352]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 8]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 384]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 416]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 448]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 480]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 512]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 544]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 12]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 576]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 608]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 640]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 672]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 704]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 736]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 16]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 768]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 800]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 832]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 864]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 896]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 928]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 20]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 960]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 992]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 1024]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 1056]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 1088]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 1120]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 24]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1152]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1184]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 1216]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 1248]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 1280]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 1312]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 28]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1344]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1376]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 1408]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 1440]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 1472]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 1504]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 32]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1536]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1568]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 1600]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 1632]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 1664]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 1696]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 36]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1728]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1760]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 1792]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 1824]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 1856]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 1888]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 40]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1920]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1952]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 1984]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 2016]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 2048]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 2080]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 44]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2112]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2144]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 2176]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 2208]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 2240]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 2272]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 48]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2304]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2336]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 2368]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 2400]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 2432]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 2464]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 52]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2496]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2528]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 2560]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 2592]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 2624]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 2656]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 56]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2688]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2720]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 2752]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 2784]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 2816]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 2848]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 60]: 4 bytes each time round, 64 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2880]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2912]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc2, b, [w + 2944]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc3, b, [w + 2976]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc4, b, [w + 3008]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc5, b, [w + 3040]: 32 bytes, the same each time round, may cross a line
#   y: vmovups [y], acc0: 32 bytes each time round, 192 on, may cross a line, every byte of each line used
#   y: vmovups [y + 32], acc1: 32 bytes each time round, 192 on, may cross a line, every byte of each line used
#   y: vmovups [y + 64], acc2: 32 bytes each time round, 192 on, may cross a line, every byte of each line used
#   y: vmovups [y + 96], acc3: 32 bytes each time round, 192 on, may cross a line, every byte of each line used
#   y: vmovups [y + 128], acc4: 32 bytes each time round, 192 on, may cross a line, every byte of each line used
#   y: vmovups [y + 160], acc5: 32 bytes each time round, 192 on, may cross a line, every byte of each line used
#   x: each byte is read at most once
#   w: not told how many times a byte is read, as a loop reads it again each time round
# frame: 0 bytes aligned to 0, saves []
# y=rdi x=rsi w=rdx n=rcx acc0=ymm0 acc1=ymm1
# acc2=ymm2 acc3=ymm3 acc4=ymm4 acc5=ymm5 b=ymm6
    .p2align 6
    test rcx, rcx
    jz 3f
    .p2align 5
2:
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    vxorps xmm4, xmm4, xmm4
    vxorps xmm5, xmm5, xmm5
    vbroadcastss ymm6, dword ptr [rsi]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 32]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 64]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 96]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 128]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 160]
    vbroadcastss ymm6, dword ptr [rsi + 4]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 192]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 224]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 256]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 288]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 320]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 352]
    vbroadcastss ymm6, dword ptr [rsi + 8]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 384]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 416]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 448]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 480]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 512]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 544]
    vbroadcastss ymm6, dword ptr [rsi + 12]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 576]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 608]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 640]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 672]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 704]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 736]
    vbroadcastss ymm6, dword ptr [rsi + 16]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 768]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 800]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 832]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 864]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 896]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 928]
    vbroadcastss ymm6, dword ptr [rsi + 20]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 960]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 992]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 1024]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 1056]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 1088]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 1120]
    vbroadcastss ymm6, dword ptr [rsi + 24]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 1152]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 1184]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 1216]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 1248]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 1280]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 1312]
    vbroadcastss ymm6, dword ptr [rsi + 28]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 1344]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 1376]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 1408]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 1440]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 1472]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 1504]
    vbroadcastss ymm6, dword ptr [rsi + 32]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 1536]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 1568]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 1600]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 1632]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 1664]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 1696]
    vbroadcastss ymm6, dword ptr [rsi + 36]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 1728]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 1760]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 1792]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 1824]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 1856]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 1888]
    vbroadcastss ymm6, dword ptr [rsi + 40]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 1920]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 1952]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 1984]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 2016]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 2048]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 2080]
    vbroadcastss ymm6, dword ptr [rsi + 44]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 2112]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 2144]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 2176]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 2208]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 2240]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 2272]
    vbroadcastss ymm6, dword ptr [rsi + 48]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 2304]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 2336]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 2368]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 2400]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 2432]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 2464]
    vbroadcastss ymm6, dword ptr [rsi + 52]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 2496]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 2528]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 2560]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 2592]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 2624]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 2656]
    vbroadcastss ymm6, dword ptr [rsi + 56]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 2688]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 2720]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 2752]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 2784]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 2816]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 2848]
    vbroadcastss ymm6, dword ptr [rsi + 60]
    vfmadd231ps ymm0, ymm6, ymmword ptr [rdx + 2880]
    vfmadd231ps ymm1, ymm6, ymmword ptr [rdx + 2912]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + 2944]
    vfmadd231ps ymm3, ymm6, ymmword ptr [rdx + 2976]
    vfmadd231ps ymm4, ymm6, ymmword ptr [rdx + 3008]
    vfmadd231ps ymm5, ymm6, ymmword ptr [rdx + 3040]
    vmovups ymmword ptr [rdi], ymm0
    vmovups ymmword ptr [rdi + 32], ymm1
    vmovups ymmword ptr [rdi + 64], ymm2
    vmovups ymmword ptr [rdi + 96], ymm3
    vmovups ymmword ptr [rdi + 128], ymm4
    vmovups ymmword ptr [rdi + 160], ymm5
    add rsi, 64
    add rdi, 192
    dec rcx
    jnz 2b
3:
    vzeroupper
    ret
