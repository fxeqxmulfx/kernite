# dot::<16>(gpr, gpr, gpr) -> vec
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   x: vmovups xs, [x]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc0, xs, [y]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 32]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc1, xs, [y + 32]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 64]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc2, xs, [y + 64]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 96]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc3, xs, [y + 96]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 128]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc4, xs, [y + 128]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 160]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc5, xs, [y + 160]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 192]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc6, xs, [y + 192]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 224]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc7, xs, [y + 224]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 256]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc8, xs, [y + 256]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 288]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc9, xs, [y + 288]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 320]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc10, xs, [y + 320]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 352]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc11, xs, [y + 352]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 384]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc12, xs, [y + 384]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 416]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc13, xs, [y + 416]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 448]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc14, xs, [y + 448]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 480]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc15, xs, [y + 480]: 32 bytes each time round, 512 on, may cross a line, every byte of each line used
#   x: each byte is read at most once
#   y: each byte is read at most once
# frame: 64 bytes aligned to 32, saves []
# acc15, spilled: 32 bytes at rsp
# acc14, spilled: 32 bytes at rsp + 32
# x=rdi y=rsi n=rdx acc0=ymm0 acc1=ymm1 acc2=ymm2
# acc3=ymm3 acc4=ymm4 acc5=ymm5 acc6=ymm6 acc7=ymm7 acc8=ymm8
# acc9=ymm9 acc10=ymm10 acc11=ymm11 acc12=ymm12 acc13=ymm13 xs=ymm14
# sum=ymm0 high=ymm1 pair=ymm1 zero=ymm0 acc15=ymm14,ymm15 acc14=ymm14,ymm15,ymm1
    .p2align 6
    push rbp
    mov rbp, rsp
    sub rsp, 64
    and rsp, -32
    test rdx, rdx
    jz 3f
    vxorps xmm0, xmm0, xmm0
    vxorps xmm1, xmm1, xmm1
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    vxorps xmm4, xmm4, xmm4
    vxorps xmm5, xmm5, xmm5
    vxorps xmm6, xmm6, xmm6
    vxorps xmm7, xmm7, xmm7
    vxorps xmm8, xmm8, xmm8
    vxorps xmm9, xmm9, xmm9
    vxorps xmm10, xmm10, xmm10
    vxorps xmm11, xmm11, xmm11
    vxorps xmm12, xmm12, xmm12
    vxorps xmm13, xmm13, xmm13
    vxorps xmm14, xmm14, xmm14
    # acc14 spilled
    vmovups ymmword ptr [rsp + 32], ymm14
    vxorps xmm14, xmm14, xmm14
    # acc15 spilled
    vmovups ymmword ptr [rsp], ymm14
    .p2align 5
2:
    vmovups ymm14, ymmword ptr [rdi]
    vfmadd231ps ymm0, ymm14, ymmword ptr [rsi]
    vmovups ymm14, ymmword ptr [rdi + 32]
    vfmadd231ps ymm1, ymm14, ymmword ptr [rsi + 32]
    vmovups ymm14, ymmword ptr [rdi + 64]
    vfmadd231ps ymm2, ymm14, ymmword ptr [rsi + 64]
    vmovups ymm14, ymmword ptr [rdi + 96]
    vfmadd231ps ymm3, ymm14, ymmword ptr [rsi + 96]
    vmovups ymm14, ymmword ptr [rdi + 128]
    vfmadd231ps ymm4, ymm14, ymmword ptr [rsi + 128]
    vmovups ymm14, ymmword ptr [rdi + 160]
    vfmadd231ps ymm5, ymm14, ymmword ptr [rsi + 160]
    vmovups ymm14, ymmword ptr [rdi + 192]
    vfmadd231ps ymm6, ymm14, ymmword ptr [rsi + 192]
    vmovups ymm14, ymmword ptr [rdi + 224]
    vfmadd231ps ymm7, ymm14, ymmword ptr [rsi + 224]
    vmovups ymm14, ymmword ptr [rdi + 256]
    vfmadd231ps ymm8, ymm14, ymmword ptr [rsi + 256]
    vmovups ymm14, ymmword ptr [rdi + 288]
    vfmadd231ps ymm9, ymm14, ymmword ptr [rsi + 288]
    vmovups ymm14, ymmword ptr [rdi + 320]
    vfmadd231ps ymm10, ymm14, ymmword ptr [rsi + 320]
    vmovups ymm14, ymmword ptr [rdi + 352]
    vfmadd231ps ymm11, ymm14, ymmword ptr [rsi + 352]
    vmovups ymm14, ymmword ptr [rdi + 384]
    vfmadd231ps ymm12, ymm14, ymmword ptr [rsi + 384]
    vmovups ymm14, ymmword ptr [rdi + 416]
    vfmadd231ps ymm13, ymm14, ymmword ptr [rsi + 416]
    vmovups ymm14, ymmword ptr [rdi + 448]
    # acc14 reloaded
    vmovups ymm15, ymmword ptr [rsp + 32]
    vfmadd231ps ymm15, ymm14, ymmword ptr [rsi + 448]
    # acc14 spilled
    vmovups ymmword ptr [rsp + 32], ymm15
    vmovups ymm14, ymmword ptr [rdi + 480]
    # acc15 reloaded
    vmovups ymm15, ymmword ptr [rsp]
    vfmadd231ps ymm15, ymm14, ymmword ptr [rsi + 480]
    # acc15 spilled
    vmovups ymmword ptr [rsp], ymm15
    add rdi, 512
    add rsi, 512
    sub rdx, 128
    jnz 2b
    # the accumulators, in order
    vaddps ymm0, ymm0, ymm1
    vaddps ymm0, ymm0, ymm2
    vaddps ymm0, ymm0, ymm3
    vaddps ymm0, ymm0, ymm4
    vaddps ymm0, ymm0, ymm5
    vaddps ymm0, ymm0, ymm6
    vaddps ymm0, ymm0, ymm7
    vaddps ymm0, ymm0, ymm8
    vaddps ymm0, ymm0, ymm9
    vaddps ymm0, ymm0, ymm10
    vaddps ymm0, ymm0, ymm11
    vaddps ymm0, ymm0, ymm12
    vaddps ymm0, ymm0, ymm13
    # acc14 reloaded
    vmovups ymm1, ymmword ptr [rsp + 32]
    vaddps ymm0, ymm0, ymm1
    vaddps ymm0, ymm0, ymm15
    # the lanes
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    mov rsp, rbp
    pop rbp
    vzeroupper
    ret
3:
    vxorps xmm0, xmm0, xmm0
    mov rsp, rbp
    pop rbp
    ret
