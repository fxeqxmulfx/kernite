# product_by_mul(gpr, gpr) -> ()
# A thread moves, in lines of 64 bytes:
#   x: mov word, [x + 32]: 8 bytes, may cross a line
#   x: mov r0, [x]: 8 bytes, may cross a line
#   x: mov low, [x + 8]: 8 bytes, may cross a line
#   x: mov low, [x + 16]: 8 bytes, may cross a line
#   x: mov low, [x + 24]: 8 bytes, may cross a line
#   out: mov [out], r0: 8 bytes, may cross a line
#   x: mov word, [x + 40]: 8 bytes, may cross a line
#   x: mov low, [x]: 8 bytes, may cross a line
#   x: mov low, [x + 8]: 8 bytes, may cross a line
#   x: mov low, [x + 16]: 8 bytes, may cross a line
#   x: mov low, [x + 24]: 8 bytes, may cross a line
#   out: mov [out + 8], r1: 8 bytes, may cross a line
#   x: mov word, [x + 48]: 8 bytes, may cross a line
#   x: mov low, [x]: 8 bytes, may cross a line
#   x: mov low, [x + 8]: 8 bytes, may cross a line
#   x: mov low, [x + 16]: 8 bytes, may cross a line
#   x: mov low, [x + 24]: 8 bytes, may cross a line
#   out: mov [out + 16], r2: 8 bytes, may cross a line
#   x: mov word, [x + 56]: 8 bytes, may cross a line
#   x: mov low, [x]: 8 bytes, may cross a line
#   x: mov low, [x + 8]: 8 bytes, may cross a line
#   x: mov low, [x + 16]: 8 bytes, may cross a line
#   x: mov low, [x + 24]: 8 bytes, may cross a line
#   out: mov [out + 24], r3: 8 bytes, may cross a line
#   out: mov [out + 32], r4: 8 bytes, may cross a line
#   out: mov [out + 40], r5: 8 bytes, may cross a line
#   out: mov [out + 48], r6: 8 bytes, may cross a line
#   out: mov [out + 56], r7: 8 bytes, may cross a line
#   x: each byte is read at most 4 times
# frame: 0 bytes aligned to 0, saves [rbx, r12, r13]
# x=rdi out=rsi r0=r8,rax r1=r9,rdx r2=r10,rdx r3=r11,rdx
# r4=rbx,rdx r5=r13,rdx r6=r9,rdx r7=rdx high0=r8,rdx high1=r12,rdx
# high2=r8,rdx word=rcx low=rax
    push rbx
    push r12
    push r13
    mov rcx, qword ptr [rdi + 32]
    mov r8, qword ptr [rdi]
    mov rax, r8
    mul rcx
    mov r9, rdx
    mov r8, rax
    mov rax, qword ptr [rdi + 8]
    mul rcx
    mov r10, rdx
    add r9, rax
    adc r10, 0
    mov rax, qword ptr [rdi + 16]
    mul rcx
    mov r11, rdx
    add r10, rax
    adc r11, 0
    mov rax, qword ptr [rdi + 24]
    mul rcx
    mov rbx, rdx
    add r11, rax
    adc rbx, 0
    mov qword ptr [rsi], r8
    mov rcx, qword ptr [rdi + 40]
    mov rax, qword ptr [rdi]
    mul rcx
    mov r8, rdx
    add r9, rax
    adc r8, 0
    mov rax, qword ptr [rdi + 8]
    mul rcx
    mov r12, rdx
    add rax, r8
    adc r12, 0
    add r10, rax
    adc r12, 0
    mov rax, qword ptr [rdi + 16]
    mul rcx
    mov r8, rdx
    add rax, r12
    adc r8, 0
    add r11, rax
    adc r8, 0
    mov rax, qword ptr [rdi + 24]
    mul rcx
    mov r13, rdx
    add rax, r8
    adc r13, 0
    add rbx, rax
    adc r13, 0
    mov qword ptr [rsi + 8], r9
    mov rcx, qword ptr [rdi + 48]
    mov rax, qword ptr [rdi]
    mul rcx
    mov r8, rdx
    add r10, rax
    adc r8, 0
    mov rax, qword ptr [rdi + 8]
    mul rcx
    mov r12, rdx
    add rax, r8
    adc r12, 0
    add r11, rax
    adc r12, 0
    mov rax, qword ptr [rdi + 16]
    mul rcx
    mov r8, rdx
    add rax, r12
    adc r8, 0
    add rbx, rax
    adc r8, 0
    mov rax, qword ptr [rdi + 24]
    mul rcx
    mov r9, rdx
    add rax, r8
    adc r9, 0
    add r13, rax
    adc r9, 0
    mov qword ptr [rsi + 16], r10
    mov rcx, qword ptr [rdi + 56]
    mov rax, qword ptr [rdi]
    mul rcx
    mov r8, rdx
    add r11, rax
    adc r8, 0
    mov rax, qword ptr [rdi + 8]
    mul rcx
    mov r12, rdx
    add rax, r8
    adc r12, 0
    add rbx, rax
    adc r12, 0
    mov rax, qword ptr [rdi + 16]
    mul rcx
    mov r8, rdx
    add rax, r12
    adc r8, 0
    add r13, rax
    adc r8, 0
    mov rax, qword ptr [rdi + 24]
    mul rcx
    add rax, r8
    adc rdx, 0
    add r9, rax
    adc rdx, 0
    mov qword ptr [rsi + 24], r11
    mov qword ptr [rsi + 32], rbx
    mov qword ptr [rsi + 40], r13
    mov qword ptr [rsi + 48], r9
    mov qword ptr [rsi + 56], rdx
    pop r13
    pop r12
    pop rbx
    ret
