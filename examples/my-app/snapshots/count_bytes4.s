# count_bytes::<4>(gpr, gpr, gpr) -> ()
# needs: avx, avx2
# A thread moves, in lines of 64 bytes:
#   tables: vmovaps [tables + i], z: 32 bytes each time round, 128 on, every byte of each line used
#   tables: vmovaps [tables + i + 32], z: 32 bytes each time round, 128 on, every byte of each line used
#   tables: vmovaps [tables + i + 64], z: 32 bytes each time round, 128 on, every byte of each line used
#   tables: vmovaps [tables + i + 96], z: 32 bytes each time round, 128 on, every byte of each line used
#   bytes: movzx b, [bytes]: 1 byte each time round, 4 on, every byte of each line used
#   tables: mov count, [tables + b * 4]: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   tables: mov [tables + b * 4], count: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   bytes: movzx b, [bytes + 1]: 1 byte each time round, 4 on, every byte of each line used
#   tables: mov count, [tables + b * 4 + 1024]: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   tables: mov [tables + b * 4 + 1024], count: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   bytes: movzx b, [bytes + 2]: 1 byte each time round, 4 on, every byte of each line used
#   tables: mov count, [tables + b * 4 + 2048]: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   tables: mov [tables + b * 4 + 2048], count: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   bytes: movzx b, [bytes + 3]: 1 byte each time round, 4 on, every byte of each line used
#   tables: mov count, [tables + b * 4 + 3072]: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   tables: mov [tables + b * 4 + 3072], count: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   bytes: movzx b, [bytes]: 1 byte each time round, 1 on, every byte of each line used
#   tables: mov count, [tables + b * 4]: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   tables: mov [tables + b * 4], count: 4 bytes each time round, at an address not followed, as `b` is a value loaded from memory
#   tables: vmovdqa s, [tables + i]: 32 bytes each time round, 32 on, every byte of each line used
#   tables: vpaddd s, s, [tables + i + 1024]: 32 bytes each time round, 32 on, every byte of each line used
#   tables: vpaddd s, s, [tables + i + 2048]: 32 bytes each time round, 32 on, every byte of each line used
#   tables: vpaddd s, s, [tables + i + 3072]: 32 bytes each time round, 32 on, every byte of each line used
#   counts: vpaddd s, s, [counts + i]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   counts: vmovdqu [counts + i], s: 32 bytes each time round, 32 on, may cross a line, every byte of each line used
#   bytes: not told how many times a byte is read, as its loads are in different loops, which kernite does not compare
#   counts: each byte is read at most once
# frame: 4096 bytes aligned to 32, saves []
# tables: 4096 bytes at rsp
# bytes=rdi n=rsi counts=rdx z=ymm0 i=rax b=rax
# count=rcx s=ymm0
    .p2align 6
    push rbp
    mov rbp, rsp
    # the frame a page at a time, each touched, so that an overflow faults
    sub rsp, 4096
    or qword ptr [rsp], 0
    and rsp, -32
    # the tables cleared
    vxorps xmm0, xmm0, xmm0
    xor eax, eax
    .p2align 5
2:
    vmovaps ymmword ptr [rsp + rax*1], ymm0
    vmovaps ymmword ptr [rsp + rax*1 + 32], ymm0
    vmovaps ymmword ptr [rsp + rax*1 + 64], ymm0
    vmovaps ymmword ptr [rsp + rax*1 + 96], ymm0
    add rax, 128
    cmp rax, 4096
    jnz 2b
    # a byte to each table in turn
    cmp rsi, 4
    jb 4f
    .p2align 5
3:
    movzx eax, byte ptr [rdi]
    mov ecx, dword ptr [rsp + rax*4]
    inc rcx
    mov dword ptr [rsp + rax*4], ecx
    movzx eax, byte ptr [rdi + 1]
    mov ecx, dword ptr [rsp + rax*4 + 1024]
    inc rcx
    mov dword ptr [rsp + rax*4 + 1024], ecx
    movzx eax, byte ptr [rdi + 2]
    mov ecx, dword ptr [rsp + rax*4 + 2048]
    inc rcx
    mov dword ptr [rsp + rax*4 + 2048], ecx
    movzx eax, byte ptr [rdi + 3]
    mov ecx, dword ptr [rsp + rax*4 + 3072]
    inc rcx
    mov dword ptr [rsp + rax*4 + 3072], ecx
    add rdi, 4
    sub rsi, 4
    cmp rsi, 4
    jae 3b
4:
    test rsi, rsi
    jz 6f
    .p2align 5
5:
    movzx eax, byte ptr [rdi]
    mov ecx, dword ptr [rsp + rax*4]
    inc rcx
    mov dword ptr [rsp + rax*4], ecx
    inc rdi
    dec rsi
    jnz 5b
6:
    # the tables added to the counts
    xor eax, eax
    .p2align 5
7:
    vmovdqa ymm0, ymmword ptr [rsp + rax*1]
    vpaddd ymm0, ymm0, ymmword ptr [rsp + rax*1 + 1024]
    vpaddd ymm0, ymm0, ymmword ptr [rsp + rax*1 + 2048]
    vpaddd ymm0, ymm0, ymmword ptr [rsp + rax*1 + 3072]
    vpaddd ymm0, ymm0, ymmword ptr [rdx + rax*1]
    vmovdqu ymmword ptr [rdx + rax*1], ymm0
    add rax, 32
    cmp rax, 1024
    jnz 7b
    mov rsp, rbp
    pop rbp
    vzeroupper
    ret
