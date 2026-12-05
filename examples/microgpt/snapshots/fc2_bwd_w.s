# fc2_bwd_w(gpr, gpr, gpr, gpr) -> ()
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   g: vmovups acc0, [g]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: vmovups acc1, [g + 32]: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   x: vbroadcastss b, [xt]: 4 bytes each time round, 256 on, 4 on round the loop around it, a sixteenth of each line used
#   dy: vfmadd231ps acc0, b, [dyt]: 32 bytes each time round, 64 on, the same round the loop around it, may cross a line, every byte of each line used
#   dy: vfmadd231ps acc1, b, [dyt + 32]: 32 bytes each time round, 64 on, the same round the loop around it, may cross a line, every byte of each line used
#   g: vmovups [g], acc0: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: vmovups [g + 32], acc1: 32 bytes each time round, 64 on, may cross a line, every byte of each line used
#   g: each byte is read at most once
#   x: not told how many times a byte is read, as it is read in a loop in a loop, which kernite does not count
#   dy: not told how many times a byte is read, as a loop reads it again each time round
# frame: 0 bytes aligned to 0, saves []
# g=rdi x=rsi dy=rdx n=rcx i=rax acc0=ymm0
# acc1=ymm1 xt=r8 dyt=r9 left=r10 b=ymm2
    .p2align 6
    test rcx, rcx
    jz 4f
    mov rax, 64
    .p2align 5
2:
    vmovups ymm0, ymmword ptr [rdi]
    vmovups ymm1, ymmword ptr [rdi + 32]
    mov r8, rsi
    mov r9, rdx
    mov r10, rcx
    .p2align 5
3:
    vbroadcastss ymm2, dword ptr [r8]
    vfmadd231ps ymm0, ymm2, ymmword ptr [r9]
    vfmadd231ps ymm1, ymm2, ymmword ptr [r9 + 32]
    add r8, 256
    add r9, 64
    dec r10
    jnz 3b
    vmovups ymmword ptr [rdi], ymm0
    vmovups ymmword ptr [rdi + 32], ymm1
    add rdi, 64
    add rsi, 4
    dec rax
    jnz 2b
4:
    vzeroupper
    ret
