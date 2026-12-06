# diffuse(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: avx
# A thread moves, in lines of 64 bytes:
#   vmovups v, [from + i * 4]: 32 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovups l, [from + i * 4 - 4]: 32 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovups r, [from + i * 4 + 4]: 32 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovups [to + i * 4], v: 32 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovss v, [from + i * 4]: 4 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovss l, [from + i * 4 - 4]: 4 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovss r, [from + i * 4 + 4]: 4 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovss [to + i * 4], v: 4 bytes some times round, at an address not followed, as `i` is a number that does not change by one step each time round a loop
#   vmovss v, [from + i * 4]: 4 bytes each time round, 4 on, `4096 * ntid.x` bytes on round the loop around it, may cross a line, every byte of each line used
#   x: vmovss [x + i * 4], v: 4 bytes each time round, 4 on, `4096 * ntid.x` bytes on round the loop around it, every byte of each line used
#   x: not told how many times a byte is read, as a load of it may be of another pointer
#   y: not told how many times a byte is read, as a load of it may be of another pointer
# frame: 0 bytes aligned to 0, saves [rbx]
# x=rdi y=rsi n=rdx steps=rcx from=rax to=rsi
# c=r9 i=r10 end=r11 j=rbx quarter=ymm0 grid=r8
# v=ymm1 l=ymm2 r=ymm3 meet=r9 count=r10 line=r11
    .p2align 6
    push rbx
    mov rax, rdi
    vbroadcastss ymm0, dword ptr [rip + {c0}]
    test rcx, rcx
    jz 18f
    .p2align 5
2:
    mov r9, qword ptr [r8 + 48]
    .p2align 5
3:
    mov r10, r9
    shl r10, 10
    cmp r10, rdx
    jae 9f
    lea r11, [r10 + 1024]
    cmp r11, rdx
    jbe 4f
    mov r11, rdx
    .p2align 5
4:
    cmp r10, r11
    jz 8f
    # eight floats at once, if their neighbours are all there
    test r10, r10
    jz 5f
    lea rbx, [r10 + 9]
    cmp rbx, rdx
    ja 5f
    lea rbx, [r10 + 8]
    cmp rbx, r11
    ja 5f
    vmovups ymm1, ymmword ptr [rax + r10*4]
    vmovups ymm2, ymmword ptr [rax + r10*4 - 4]
    vmovups ymm3, ymmword ptr [rax + r10*4 + 4]
    vsubps ymm2, ymm2, ymm1
    vmulps ymm2, ymm2, ymm0
    vsubps ymm3, ymm3, ymm1
    vmulps ymm3, ymm3, ymm0
    vaddps ymm1, ymm1, ymm2
    vaddps ymm1, ymm1, ymm3
    vmovups ymmword ptr [rsi + r10*4], ymm1
    add r10, 8
    jmp 4b
5:
    # one float, an end's missing neighbour the end itself
    vmovss xmm1, dword ptr [rax + r10*4]
    vmovaps xmm2, xmm1
    vmovaps xmm3, xmm1
    test r10, r10
    jz 6f
    vmovss xmm2, dword ptr [rax + r10*4 - 4]
6:
    lea rbx, [r10 + 1]
    cmp rbx, rdx
    jz 7f
    vmovss xmm3, dword ptr [rax + r10*4 + 4]
7:
    vsubss xmm2, xmm2, xmm1
    vmulss xmm2, xmm2, xmm0
    vsubss xmm3, xmm3, xmm1
    vmulss xmm3, xmm3, xmm0
    vaddss xmm1, xmm1, xmm2
    vaddss xmm1, xmm1, xmm3
    vmovss dword ptr [rsi + r10*4], xmm1
    inc r10
    jmp 4b
8:
    add r9, qword ptr [r8 + 72]
    jmp 3b
9:
    # bar.sync(0)
    mov r9, qword ptr [r8 + 112]
    mov r10, qword ptr [r9]
    inc r10
    mov qword ptr [r9], r10
    add r9, 8
    .p2align 5
12:
    mov r11, qword ptr [r9]
    test r11, r11
    jz 15f
    mov qword ptr [r11], r10
    mov r11, qword ptr [r9 + 8]
    .p2align 5
13:
    cmp qword ptr [r11], r10
    jae 14f
    pause
    jmp 13b
14:
    add r9, 16
    jmp 12b
15:
    mov rbx, rax
    mov rax, rsi
    mov rsi, rbx
    dec rcx
    jnz 2b
    # after an odd number of steps, the thread's chunks back to `x`
    cmp rax, rdi
    jz 18f
    mov r9, qword ptr [r8 + 48]
    .p2align 5
16:
    mov r10, r9
    shl r10, 10
    cmp r10, rdx
    jae 18f
    lea r11, [r10 + 1024]
    cmp r11, rdx
    jbe 17f
    mov r11, rdx
    .p2align 5
17:
    vmovss xmm1, dword ptr [rax + r10*4]
    vmovss dword ptr [rdi + r10*4], xmm1
    inc r10
    cmp r10, r11
    jnz 17b
    add r9, qword ptr [r8 + 72]
    jmp 16b
18:
    pop rbx
    vzeroupper
    ret
# c0, aligned to 4:
#   00 00 80 3e
