# block_sums::<1024>(gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   x: vmovss v, [x + at * 4]: 4 bytes each time round, `4 * ntid.x` bytes on
#   tile: vmovss [tile + i * 4], v: 4 bytes each time round, `4 * ntid.x` bytes on, 16 threads of a block may write one line
#   tile: vmovss v, [tile + i * 4]: 4 bytes each time round, `4 * ntid.x` bytes on, the same round the loop around it
#   tile: vaddss v, v, [tile + at * 4]: 4 bytes each time round, `4 * ntid.x` bytes on, not followed round the loop around it, as `half` is what `shr` works out, may cross a line
#   tile: vmovss [tile + i * 4], v: 4 bytes each time round, `4 * ntid.x` bytes on, the same round the loop around it, 16 threads of a block may write one line
#   tile: vmovss v, [tile]: 4 bytes
#   sums: vmovss [sums + i * 4], v: 4 bytes, every thread of a block may write one line, 16 blocks may write one line
#   x: not told how many times a byte is read, as it moves by a step kernite does not know
# frame: 0 bytes aligned to 0, saves []
# x=rdi sums=rsi from=rcx i=r8 at=r9 half=rcx
# v=ymm0 grid=rdx meet=rdi count=r8 line=r9 shared=rax
    .p2align 6
    mov rax, qword ptr [rdx + 96]
    imul rcx, qword ptr [rdx], 1024
    mov r8, qword ptr [rdx + 48]
    .p2align 5
2:
    cmp r8, 1024
    jae 3f
    lea r9, [rcx + r8*1]
    vmovss xmm0, dword ptr [rdi + r9*4]
    vmovss dword ptr [rax + r8*4], xmm0
    add r8, qword ptr [rdx + 72]
    jmp 2b
3:
    mov rcx, 512
    .p2align 5
4:
    # bar.sync(0)
    mov rdi, qword ptr [rdx + 112]
    mov r8, qword ptr [rdi]
    inc r8
    mov qword ptr [rdi], r8
    add rdi, 8
    .p2align 5
5:
    mov r9, qword ptr [rdi]
    test r9, r9
    jz 8f
    mov qword ptr [r9], r8
    mov r9, qword ptr [rdi + 8]
    .p2align 5
6:
    cmp qword ptr [r9], r8
    jae 7f
    pause
    jmp 6b
7:
    add rdi, 16
    jmp 5b
8:
    mov r8, qword ptr [rdx + 48]
    .p2align 5
9:
    cmp r8, rcx
    jae 12f
    lea r9, [r8 + rcx*1]
    vmovss xmm0, dword ptr [rax + r8*4]
    vaddss xmm0, xmm0, dword ptr [rax + r9*4]
    vmovss dword ptr [rax + r8*4], xmm0
    add r8, qword ptr [rdx + 72]
    jmp 9b
12:
    shr rcx, 1
    jnz 4b
    # the last level is thread 0's, which has the sum
    cmp qword ptr [rdx + 48], 0
    jnz 13f
    mov r8, qword ptr [rdx]
    vmovss xmm0, dword ptr [rax]
    vmovss dword ptr [rsi + r8*4], xmm0
13:
    ret
