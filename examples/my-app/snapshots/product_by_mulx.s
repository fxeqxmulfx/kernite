# product_by_mulx(gpr, gpr) -> ()
# needs: bmi2
# A thread moves, in lines of 64 bytes:
#   x: mov word, [x + 32]: 8 bytes, may cross a line
#   x: mulx r1, r0, [x]: 8 bytes, may cross a line
#   x: mulx r2, low0, [x + 8]: 8 bytes, may cross a line
#   x: mulx r3, low1, [x + 16]: 8 bytes, may cross a line
#   x: mulx r4, low2, [x + 24]: 8 bytes, may cross a line
#   out: mov [out], r0: 8 bytes, may cross a line
#   x: mov word, [x + 40]: 8 bytes, may cross a line
#   x: mulx high0, low0, [x]: 8 bytes, may cross a line
#   x: mulx high1, low1, [x + 8]: 8 bytes, may cross a line
#   x: mulx high2, low2, [x + 16]: 8 bytes, may cross a line
#   x: mulx r5, low3, [x + 24]: 8 bytes, may cross a line
#   out: mov [out + 8], r1: 8 bytes, may cross a line
#   x: mov word, [x + 48]: 8 bytes, may cross a line
#   x: mulx high0, low0, [x]: 8 bytes, may cross a line
#   x: mulx high1, low1, [x + 8]: 8 bytes, may cross a line
#   x: mulx high2, low2, [x + 16]: 8 bytes, may cross a line
#   x: mulx r6, low3, [x + 24]: 8 bytes, may cross a line
#   out: mov [out + 16], r2: 8 bytes, may cross a line
#   x: mov word, [x + 56]: 8 bytes, may cross a line
#   x: mulx high0, low0, [x]: 8 bytes, may cross a line
#   x: mulx high1, low1, [x + 8]: 8 bytes, may cross a line
#   x: mulx high2, low2, [x + 16]: 8 bytes, may cross a line
#   x: mulx r7, low3, [x + 24]: 8 bytes, may cross a line
#   out: mov [out + 24], r3: 8 bytes, may cross a line
#   out: mov [out + 32], r4: 8 bytes, may cross a line
#   out: mov [out + 40], r5: 8 bytes, may cross a line
#   out: mov [out + 48], r6: 8 bytes, may cross a line
#   out: mov [out + 56], r7: 8 bytes, may cross a line
#   x: each byte is read at most 4 times
# frame: 0 bytes aligned to 0, saves [rbx, r12, r13, r14]
# x=rdi out=rsi r0=rax r1=rcx r2=r8 r3=r10
# r4=rbx r5=r14 r6=rcx r7=rdi low0=r9 low1=r11
# low2=r12 low3=rdx high0=rax high1=r13 high2=rax word=rdx
    push rbx
    push r12
    push r13
    push r14
    mov rdx, qword ptr [rdi + 32]
    mulx rcx, rax, qword ptr [rdi]
    mulx r8, r9, qword ptr [rdi + 8]
    add rcx, r9
    mulx r10, r11, qword ptr [rdi + 16]
    adc r8, r11
    mulx rbx, r12, qword ptr [rdi + 24]
    adc r10, r12
    adc rbx, 0
    mov qword ptr [rsi], rax
    mov rdx, qword ptr [rdi + 40]
    mulx rax, r9, qword ptr [rdi]
    mulx r13, r11, qword ptr [rdi + 8]
    add r11, rax
    mulx rax, r12, qword ptr [rdi + 16]
    adc r12, r13
    mulx r14, rdx, qword ptr [rdi + 24]
    adc rdx, rax
    adc r14, 0
    add rcx, r9
    adc r8, r11
    adc r10, r12
    adc rbx, rdx
    adc r14, 0
    mov qword ptr [rsi + 8], rcx
    mov rdx, qword ptr [rdi + 48]
    mulx rax, r9, qword ptr [rdi]
    mulx r13, r11, qword ptr [rdi + 8]
    add r11, rax
    mulx rax, r12, qword ptr [rdi + 16]
    adc r12, r13
    mulx rcx, rdx, qword ptr [rdi + 24]
    adc rdx, rax
    adc rcx, 0
    add r8, r9
    adc r10, r11
    adc rbx, r12
    adc r14, rdx
    adc rcx, 0
    mov qword ptr [rsi + 16], r8
    mov rdx, qword ptr [rdi + 56]
    mulx rax, r9, qword ptr [rdi]
    mulx r13, r11, qword ptr [rdi + 8]
    add r11, rax
    mulx rax, r12, qword ptr [rdi + 16]
    adc r12, r13
    mulx rdi, rdx, qword ptr [rdi + 24]
    adc rdx, rax
    adc rdi, 0
    add r10, r9
    adc rbx, r11
    adc r14, r12
    adc rcx, rdx
    adc rdi, 0
    mov qword ptr [rsi + 24], r10
    mov qword ptr [rsi + 32], rbx
    mov qword ptr [rsi + 40], r14
    mov qword ptr [rsi + 48], rcx
    mov qword ptr [rsi + 56], rdi
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
