# fc2(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   x: vbroadcastss b, [x]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 32]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 4]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 64]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 96]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 8]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 128]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 160]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 12]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 192]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 224]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 16]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 256]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 288]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 20]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 320]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 352]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 24]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 384]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 416]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 28]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 448]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 480]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 32]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 512]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 544]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 36]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 576]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 608]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 40]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 640]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 672]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 44]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 704]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 736]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 48]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 768]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 800]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 52]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 832]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 864]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 56]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 896]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 928]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 60]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 960]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 992]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 64]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1024]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1056]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 68]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1088]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1120]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 72]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1152]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1184]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 76]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1216]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1248]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 80]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1280]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1312]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 84]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1344]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1376]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 88]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1408]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1440]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 92]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1472]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1504]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 96]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1536]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1568]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 100]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1600]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1632]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 104]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1664]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1696]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 108]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1728]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1760]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 112]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1792]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1824]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 116]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1856]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1888]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 120]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1920]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 1952]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 124]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 1984]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2016]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 128]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2048]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2080]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 132]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2112]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2144]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 136]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2176]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2208]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 140]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2240]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2272]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 144]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2304]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2336]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 148]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2368]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2400]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 152]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2432]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2464]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 156]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2496]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2528]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 160]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2560]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2592]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 164]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2624]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2656]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 168]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2688]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2720]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 172]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2752]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2784]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 176]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2816]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2848]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 180]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2880]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2912]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 184]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 2944]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 2976]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 188]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3008]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3040]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 192]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3072]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3104]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 196]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3136]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3168]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 200]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3200]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3232]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 204]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3264]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3296]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 208]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3328]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3360]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 212]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3392]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3424]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 216]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3456]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3488]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 220]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3520]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3552]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 224]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3584]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3616]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 228]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3648]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3680]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 232]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3712]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3744]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 236]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3776]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3808]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 240]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3840]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3872]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 244]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3904]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 3936]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 248]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 3968]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 4000]: 32 bytes, the same each time round, may cross a line
#   x: vbroadcastss b, [x + 252]: 4 bytes each time round, 256 on, every byte of each line used
#   w: vfmadd231ps acc0, b, [w + 4032]: 32 bytes, the same each time round, may cross a line
#   w: vfmadd231ps acc1, b, [w + 4064]: 32 bytes, the same each time round, may cross a line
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
    vbroadcastss ymm2, dword ptr [rsi + 64]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1024]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1056]
    vbroadcastss ymm2, dword ptr [rsi + 68]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1088]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1120]
    vbroadcastss ymm2, dword ptr [rsi + 72]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1152]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1184]
    vbroadcastss ymm2, dword ptr [rsi + 76]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1216]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1248]
    vbroadcastss ymm2, dword ptr [rsi + 80]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1280]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1312]
    vbroadcastss ymm2, dword ptr [rsi + 84]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1344]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1376]
    vbroadcastss ymm2, dword ptr [rsi + 88]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1408]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1440]
    vbroadcastss ymm2, dword ptr [rsi + 92]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1472]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1504]
    vbroadcastss ymm2, dword ptr [rsi + 96]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1536]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1568]
    vbroadcastss ymm2, dword ptr [rsi + 100]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1600]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1632]
    vbroadcastss ymm2, dword ptr [rsi + 104]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1664]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1696]
    vbroadcastss ymm2, dword ptr [rsi + 108]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1728]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1760]
    vbroadcastss ymm2, dword ptr [rsi + 112]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1792]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1824]
    vbroadcastss ymm2, dword ptr [rsi + 116]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1856]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1888]
    vbroadcastss ymm2, dword ptr [rsi + 120]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1920]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 1952]
    vbroadcastss ymm2, dword ptr [rsi + 124]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 1984]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2016]
    vbroadcastss ymm2, dword ptr [rsi + 128]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2048]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2080]
    vbroadcastss ymm2, dword ptr [rsi + 132]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2112]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2144]
    vbroadcastss ymm2, dword ptr [rsi + 136]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2176]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2208]
    vbroadcastss ymm2, dword ptr [rsi + 140]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2240]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2272]
    vbroadcastss ymm2, dword ptr [rsi + 144]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2304]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2336]
    vbroadcastss ymm2, dword ptr [rsi + 148]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2368]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2400]
    vbroadcastss ymm2, dword ptr [rsi + 152]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2432]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2464]
    vbroadcastss ymm2, dword ptr [rsi + 156]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2496]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2528]
    vbroadcastss ymm2, dword ptr [rsi + 160]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2560]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2592]
    vbroadcastss ymm2, dword ptr [rsi + 164]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2624]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2656]
    vbroadcastss ymm2, dword ptr [rsi + 168]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2688]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2720]
    vbroadcastss ymm2, dword ptr [rsi + 172]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2752]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2784]
    vbroadcastss ymm2, dword ptr [rsi + 176]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2816]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2848]
    vbroadcastss ymm2, dword ptr [rsi + 180]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2880]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2912]
    vbroadcastss ymm2, dword ptr [rsi + 184]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 2944]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 2976]
    vbroadcastss ymm2, dword ptr [rsi + 188]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3008]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3040]
    vbroadcastss ymm2, dword ptr [rsi + 192]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3072]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3104]
    vbroadcastss ymm2, dword ptr [rsi + 196]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3136]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3168]
    vbroadcastss ymm2, dword ptr [rsi + 200]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3200]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3232]
    vbroadcastss ymm2, dword ptr [rsi + 204]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3264]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3296]
    vbroadcastss ymm2, dword ptr [rsi + 208]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3328]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3360]
    vbroadcastss ymm2, dword ptr [rsi + 212]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3392]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3424]
    vbroadcastss ymm2, dword ptr [rsi + 216]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3456]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3488]
    vbroadcastss ymm2, dword ptr [rsi + 220]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3520]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3552]
    vbroadcastss ymm2, dword ptr [rsi + 224]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3584]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3616]
    vbroadcastss ymm2, dword ptr [rsi + 228]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3648]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3680]
    vbroadcastss ymm2, dword ptr [rsi + 232]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3712]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3744]
    vbroadcastss ymm2, dword ptr [rsi + 236]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3776]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3808]
    vbroadcastss ymm2, dword ptr [rsi + 240]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3840]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3872]
    vbroadcastss ymm2, dword ptr [rsi + 244]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3904]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 3936]
    vbroadcastss ymm2, dword ptr [rsi + 248]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 3968]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 4000]
    vbroadcastss ymm2, dword ptr [rsi + 252]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rdx + 4032]
    vfmadd231ps ymm1, ymm2, ymmword ptr [rdx + 4064]
    vaddps ymm0, ymm0, ymmword ptr [rcx]
    vmovups ymmword ptr [rdi], ymm0
    vaddps ymm1, ymm1, ymmword ptr [rcx + 32]
    vmovups ymmword ptr [rdi + 32], ymm1
    add rsi, 256
    add rdi, 64
    add rcx, 64
    dec r8
    jnz 2b
3:
    vzeroupper
    ret
