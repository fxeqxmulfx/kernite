# add_pairs(gpr, gpr, gpr, gpr, gpr) -> ()
# needs: adx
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
