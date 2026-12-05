# add_pairs(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: adx
# A thread moves, in lines of 64 bytes:
#   a: mov x, [a]: 8 bytes
#   b: adcx x, [b]: 8 bytes
#   sums: mov [sums], x: 8 bytes
#   c: mov y, [c]: 8 bytes
#   d: adox y, [d]: 8 bytes
#   sums: mov [sums + 40], y: 8 bytes
#   a: mov x, [a + 8]: 8 bytes
#   b: adcx x, [b + 8]: 8 bytes
#   sums: mov [sums + 8], x: 8 bytes
#   c: mov y, [c + 8]: 8 bytes
#   d: adox y, [d + 8]: 8 bytes
#   sums: mov [sums + 48], y: 8 bytes
#   a: mov x, [a + 16]: 8 bytes
#   b: adcx x, [b + 16]: 8 bytes
#   sums: mov [sums + 16], x: 8 bytes
#   c: mov y, [c + 16]: 8 bytes
#   d: adox y, [d + 16]: 8 bytes
#   sums: mov [sums + 56], y: 8 bytes
#   a: mov x, [a + 24]: 8 bytes
#   b: adcx x, [b + 24]: 8 bytes
#   sums: mov [sums + 24], x: 8 bytes
#   c: mov y, [c + 24]: 8 bytes
#   d: adox y, [d + 24]: 8 bytes
#   sums: mov [sums + 64], y: 8 bytes
#   sums: mov [sums + 32], carry: 8 bytes
#   sums: mov [sums + 72], overflow: 8 bytes
#   a: each byte is read at most once
#   b: each byte is read at most once
#   c: each byte is read at most once
#   d: each byte is read at most once
# frame: 0 bytes aligned to 0, saves []
# a=rdi b=rsi c=rdx d=rcx sums=r8 x=r10
# y=r10 carry=rax overflow=r9
    # each carry out 0, and neither flag set, as `xor` leaves them
    xor eax, eax
    xor r9d, r9d
    mov r10, qword ptr [rdi]
    adcx r10, qword ptr [rsi]
    mov qword ptr [r8], r10
    mov r10, qword ptr [rdx]
    adox r10, qword ptr [rcx]
    mov qword ptr [r8 + 40], r10
    mov r10, qword ptr [rdi + 8]
    adcx r10, qword ptr [rsi + 8]
    mov qword ptr [r8 + 8], r10
    mov r10, qword ptr [rdx + 8]
    adox r10, qword ptr [rcx + 8]
    mov qword ptr [r8 + 48], r10
    mov r10, qword ptr [rdi + 16]
    adcx r10, qword ptr [rsi + 16]
    mov qword ptr [r8 + 16], r10
    mov r10, qword ptr [rdx + 16]
    adox r10, qword ptr [rcx + 16]
    mov qword ptr [r8 + 56], r10
    mov r10, qword ptr [rdi + 24]
    adcx r10, qword ptr [rsi + 24]
    mov qword ptr [r8 + 24], r10
    mov r10, qword ptr [rdx + 24]
    adox r10, qword ptr [rcx + 24]
    mov qword ptr [r8 + 64], r10
    # 0 and 0 and the flag are the carry out
    adcx rax, rax
    adox r9, r9
    mov qword ptr [r8 + 32], rax
    mov qword ptr [r8 + 72], r9
    ret
