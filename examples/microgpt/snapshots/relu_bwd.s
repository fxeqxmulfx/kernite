# relu_bwd(gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   h: vcmpps keep, z, [h], 17: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   dh: vandps keep, keep, [dh]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   dh: vmovups [dh], keep: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   dh: each byte is read at most once
#   h: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# dh=rdi h=rsi n=rdx z=ymm0 keep=ymm1
    .p2align 6
    test rdx, rdx
    jz 3f
    vxorps xmm0, xmm0, xmm0
    .p2align 5
2:
    # 0 < h, which no NaN is
    vcmpps ymm1, ymm0, ymmword ptr [rsi], 0x11
    vandps ymm1, ymm1, ymmword ptr [rdi]
    vmovups ymmword ptr [rdi], ymm1
    add rsi, 32
    add rdi, 32
    dec rdx
    jnz 2b
3:
    vzeroupper
    ret
