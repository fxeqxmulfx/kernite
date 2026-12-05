# histogram(gpr, gpr) -> ()
# A thread moves, in lines of 64 bytes:
#   x: mov bin, [x]: 4 bytes each time round, 4 on, every byte of each line used
#   COUNTS: mov count, [bins + bin * 4]: 4 bytes each time round, at an address not followed, as `bin` is what `shr` works out
#   COUNTS: mov [bins + bin * 4], count: 4 bytes each time round, at an address not followed, as `bin` is what `shr` works out
#   x: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# x=rdi n=rsi bins=rax bin=rcx count=rdx
    .p2align 6
    test rsi, rsi
    jz 3f
    # the bins' address, for an index
    lea rax, [rip + {COUNTS}]
    .p2align 5
2:
    mov ecx, dword ptr [rdi]
    shr rcx, 28
    mov edx, dword ptr [rax + rcx*4]
    inc rdx
    mov dword ptr [rax + rcx*4], edx
    add rdi, 4
    dec rsi
    jnz 2b
3:
    ret
