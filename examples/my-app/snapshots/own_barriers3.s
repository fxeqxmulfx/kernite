# own_barriers::<3>(gpr, gpr, gpr, gpr) -> ()
# A thread moves, in lines of 64 bytes:
#   bars: mov [bars], 0: 8 bytes, every thread of a block may write one line
#   bars: mov [bars + 64], 0: 8 bytes, every thread of a block may write one line
#   bars: mov [bars + 72], 0: 8 bytes, every thread of a block may write one line
#   bars: mov [bars + 192], 0: 8 bytes, every thread of a block may write one line
#   bars: mov [bars + 200], 0: 8 bytes, every thread of a block may write one line
#   bars: mov [bars + 128], t: 8 bytes, every thread of a block may write one line
#   words: mov [words + at * 8], w: 8 bytes each time round, at an address not followed, as `first` is what `and` works out
#   bars: lock xadd [b], t: 8 bytes, the same each time round, every thread of a block may write one line
#   bars: lock add [b + 64], 1: 8 bytes some times round, the same each time, every thread of a block may write one line
#   bars: cmp [b + 64], t: 8 bytes, the same each time round, the same round the loop around it
#   words: cmp [words + at * 8], w: 8 bytes each time round, 8 on, not followed round the loop around it, as `first` is what `and` works out, may cross a line, every byte of each line used
#   wrong: lock inc [wrong]: 8 bytes some times round, the same each time, the same round the loop around it, every thread of a block may write one line, every block may write one line
#   bars: lock xadd [b], t: 8 bytes, the same each time round, every thread of a block may write one line
#   bars: lock add [b + 64], 1: 8 bytes some times round, the same each time, every thread of a block may write one line
#   bars: cmp [b + 64], t: 8 bytes, the same each time round, the same round the loop around it
#   bars: mov d, [b + 64]: 8 bytes, the same each time round
#   bars: lock xadd [b], t: 8 bytes, the same each time round, every thread of a block may write one line
#   bars: mov [b + 72], next: 8 bytes some times round, the same each time, every thread of a block may write one line
#   bars: mov [b], 0: 8 bytes some times round, the same each time, every thread of a block may write one line
#   bars: mov [b + 64], d: 8 bytes some times round, the same each time, every thread of a block may write one line
#   bars: cmp [b + 64], d: 8 bytes, the same each time round, the same round the loop around it
#   bars: mov d, [b + 72]: 8 bytes some times round, the same each time
#   bars: cmp [bars + 128], 0: 8 bytes
#   wrong: lock inc [wrong]: 8 bytes, every thread of a block may write one line, every block may write one line
#   out: mov [out + at * 8], sum: 8 bytes, 8 threads of a block may write one line, not told whether two blocks write one line, as it moves with `tid.x`
#   wrong: not told how many times a byte is read, as its loads are in different loops, which kernite does not compare
# frame: 0 bytes aligned to 0, saves [rbx, r12, r13]
# out=rdi wrong=rsi rounds=rdx round=r10 first=r11 j=r13
# at=r8 w=rbx b=r12 t=r8,r11 p=r11 d=r8
# sum=r9 grid=rcx meet=r8 count=r9 line=r10 next=rbx,r11,r13
# shared=rax
    .p2align 6
    push rbx
    push r12
    push r13
    mov rax, qword ptr [rcx + 96]
    # two barriers: the one of arrive's at bars, from 0, popc's two lines past it, its count 16 short of 2^32
    cmp qword ptr [rcx + 48], 0
    jnz 2f
    mov qword ptr [rax + 128], 0
    mov qword ptr [rax + 192], 0
    mov qword ptr [rax + 200], 0
    mov qword ptr [rax + 320], 0
    mov qword ptr [rax + 328], 0
    mov r8, 4294967280
    mov qword ptr [rax + 256], r8
2:
    # bar.sync(0)
    mov r8, qword ptr [rcx + 112]
    mov r9, qword ptr [r8]
    inc r9
    mov qword ptr [r8], r9
    add r8, 8
    .p2align 5
3:
    mov r10, qword ptr [r8]
    test r10, r10
    jz 6f
    mov qword ptr [r10], r9
    mov r10, qword ptr [r8 + 8]
    .p2align 5
4:
    cmp qword ptr [r10], r9
    jae 5f
    pause
    jmp 4b
5:
    add r8, 16
    jmp 3b
6:
    xor r9d, r9d
    xor r10d, r10d
    cmp r10, rdx
    jae 20f
    .p2align 5
7:
    # the words of this round's parity, so that no thread writes one that another has still to read
    mov r11, r10
    and r11, 1
    shl r11, 3
    mov r8, r11
    add r8, qword ptr [rcx + 48]
    mov rbx, r10
    add rbx, qword ptr [rcx + 48]
    mov qword ptr [rax + r8*8], rbx
    lea r12, [rax + 128]
    mov r8, 1
    lock xadd qword ptr [r12], r8
    lea rbx, [r8 + 1]
    shr r8, 3
    test rbx, 7
    jnz 8f
    lock add qword ptr [r12 + 64], 1
8:
    .p2align 5
9:
    cmp qword ptr [r12 + 64], r8
    ja 12f
    pause
    jmp 9b
12:
    xor r13d, r13d
    .p2align 5
13:
    mov rbx, r10
    add rbx, r13
    lea r8, [r11 + r13*1]
    cmp qword ptr [rax + r8*8], rbx
    jz 14f
    lock inc qword ptr [rsi]
14:
    inc r13
    cmp r13, qword ptr [rcx + 72]
    jb 13b
    mov r8, 1
    lock xadd qword ptr [r12], r8
    lea r11, [r8 + 1]
    shr r8, 3
    test r11, 7
    jnz 15f
    lock add qword ptr [r12 + 64], 1
15:
    mov r11, qword ptr [rcx + 48]
    inc r11
    mov rbx, r10
    inc rbx
    imul r11, rbx
    shr r11, 2
    and r11, 1
    .p2align 5
16:
    cmp qword ptr [r12 + 64], r8
    ja 17f
    pause
    jmp 16b
17:
    lea r12, [rax + 256]
    mov r8, qword ptr [r12 + 64]
    shl r11, 32
    inc r11
    mov r13, r11
    lock xadd qword ptr [r12], r11
    add r13, r11
    test r13d, 7
    jnz 18f
    shr r13, 32
    mov qword ptr [r12 + 72], r13
    mov qword ptr [r12], 0
    inc r8
    mov qword ptr [r12 + 64], r8
    mov r8, r13
    jmp 19f
    .p2align 5
18:
    pause
    cmp qword ptr [r12 + 64], r8
    jz 18b
    mov r8, qword ptr [r12 + 72]
19:
    imul r8, rbx
    add r9, r8
    inc r10
    cmp r10, rdx
    jb 7b
20:
    # popc's count of arrivals is 0 again after each round, so it was short of 2^32 in the first alone
    cmp qword ptr [rax + 256], 0
    jz 21f
    lock inc qword ptr [rsi]
21:
    mov r8, qword ptr [rcx]
    imul r8, qword ptr [rcx + 72]
    add r8, qword ptr [rcx + 48]
    mov qword ptr [rdi + r8*8], r9
    pop r13
    pop r12
    pop rbx
    ret
