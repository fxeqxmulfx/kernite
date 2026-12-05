# dot::<1>(gpr, gpr, gpr) -> vec
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   x: vmovups xs, [x]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc0, xs, [y]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   x: each byte is read at most once
#   y: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x=rdi y=rsi n=rdx acc0=ymm0 xs=ymm1 sum=ymm0
# high=ymm1 pair=ymm1 zero=ymm0
    .p2align 6
    test rdx, rdx
    jz 3f
    vxorps xmm0, xmm0, xmm0
    .p2align 5
2:
    vmovups ymm1, ymmword ptr [rdi]
    vfmadd231ps ymm0, ymm1, ymmword ptr [rsi]
    add rdi, 32
    add rsi, 32
    sub rdx, 8
    jnz 2b
    # the accumulators, in order
    # the lanes
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    vzeroupper
    ret
3:
    vxorps xmm0, xmm0, xmm0
    ret
