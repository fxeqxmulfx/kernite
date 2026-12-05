# fc1_bwd_x(gpr, gpr, gpr, gpr) -> ()
# needs: avx, fma
# A thread moves, in lines of 64 bytes:
#   dx: vmovss acc0, [xi]: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: vmovss acc1, [xi + 4]: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: vmovss acc2, [xi + 8]: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: vmovss acc3, [xi + 12]: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dy: vmovss g, [dy]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 256]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 512]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 768]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 4]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 4]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 260]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 516]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 772]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 8]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 8]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 264]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 520]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 776]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 12]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 12]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 268]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 524]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 780]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 16]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 16]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 272]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 528]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 784]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 20]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 20]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 276]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 532]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 788]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 24]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 24]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 280]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 536]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 792]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 28]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 28]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 284]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 540]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 796]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 32]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 32]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 288]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 544]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 800]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 36]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 36]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 292]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 548]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 804]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 40]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 40]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 296]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 552]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 808]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 44]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 44]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 300]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 556]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 812]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 48]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 48]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 304]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 560]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 816]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 52]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 52]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 308]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 564]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 820]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 56]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 56]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 312]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 568]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 824]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 60]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 60]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 316]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 572]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 828]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 64]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 64]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 320]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 576]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 832]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 68]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 68]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 324]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 580]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 836]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 72]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 72]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 328]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 584]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 840]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 76]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 76]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 332]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 588]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 844]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 80]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 80]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 336]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 592]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 848]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 84]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 84]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 340]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 596]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 852]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 88]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 88]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 344]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 600]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 856]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 92]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 92]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 348]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 604]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 860]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 96]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 96]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 352]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 608]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 864]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 100]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 100]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 356]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 612]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 868]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 104]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 104]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 360]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 616]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 872]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 108]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 108]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 364]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 620]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 876]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 112]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 112]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 368]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 624]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 880]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 116]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 116]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 372]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 628]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 884]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 120]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 120]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 376]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 632]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 888]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 124]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 124]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 380]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 636]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 892]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 128]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 128]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 384]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 640]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 896]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 132]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 132]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 388]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 644]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 900]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 136]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 136]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 392]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 648]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 904]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 140]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 140]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 396]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 652]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 908]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 144]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 144]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 400]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 656]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 912]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 148]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 148]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 404]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 660]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 916]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 152]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 152]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 408]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 664]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 920]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 156]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 156]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 412]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 668]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 924]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 160]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 160]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 416]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 672]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 928]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 164]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 164]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 420]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 676]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 932]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 168]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 168]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 424]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 680]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 936]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 172]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 172]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 428]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 684]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 940]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 176]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 176]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 432]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 688]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 944]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 180]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 180]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 436]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 692]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 948]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 184]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 184]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 440]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 696]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 952]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 188]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 188]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 444]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 700]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 956]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 192]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 192]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 448]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 704]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 960]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 196]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 196]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 452]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 708]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 964]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 200]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 200]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 456]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 712]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 968]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 204]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 204]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 460]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 716]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 972]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 208]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 208]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 464]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 720]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 976]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 212]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 212]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 468]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 724]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 980]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 216]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 216]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 472]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 728]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 984]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 220]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 220]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 476]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 732]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 988]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 224]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 224]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 480]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 736]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 992]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 228]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 228]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 484]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 740]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 996]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 232]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 232]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 488]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 744]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 1000]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 236]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 236]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 492]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 748]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 1004]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 240]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 240]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 496]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 752]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 1008]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 244]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 244]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 500]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 756]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 1012]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 248]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 248]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 504]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 760]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 1016]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dy: vmovss g, [dy + 252]: 4 bytes, the same each time round, 256 on round the loop around it
#   w: vfmadd231ss acc0, g, [wi + 252]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc1, g, [wi + 508]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc2, g, [wi + 764]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   w: vfmadd231ss acc3, g, [wi + 1020]: 4 bytes each time round, 1024 on, the same round the loop around it, every byte of each line used
#   dx: vmovss [xi], acc0: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: vmovss [xi + 4], acc1: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: vmovss [xi + 8], acc2: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: vmovss [xi + 12], acc3: 4 bytes each time round, 16 on, 64 on round the loop around it, every byte of each line used
#   dx: not told how many times a byte is read, as it is read in a loop in a loop, which kernite does not count
#   dy: not told how many times a byte is read, as a loop reads it again each time round
#   w: not told how many times a byte is read, as a loop reads it again each time round
# frame: 0 bytes aligned to 0, saves []
# dx=rdi dy=rsi w=rdx n=rcx wi=rax xi=r8
# left=r9 acc0=ymm0 acc1=ymm1 acc2=ymm2 acc3=ymm3 g=ymm4
    .p2align 6
    test rcx, rcx
    jz 4f
    .p2align 5
2:
    mov rax, rdx
    mov r8, rdi
    mov r9, 4
    .p2align 5
3:
    vmovss xmm0, dword ptr [r8]
    vmovss xmm1, dword ptr [r8 + 4]
    vmovss xmm2, dword ptr [r8 + 8]
    vmovss xmm3, dword ptr [r8 + 12]
    vmovss xmm4, dword ptr [rsi]
    vfmadd231ss xmm0, xmm4, dword ptr [rax]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 256]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 512]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 768]
    vmovss xmm4, dword ptr [rsi + 4]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 4]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 260]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 516]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 772]
    vmovss xmm4, dword ptr [rsi + 8]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 8]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 264]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 520]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 776]
    vmovss xmm4, dword ptr [rsi + 12]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 12]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 268]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 524]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 780]
    vmovss xmm4, dword ptr [rsi + 16]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 16]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 272]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 528]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 784]
    vmovss xmm4, dword ptr [rsi + 20]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 20]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 276]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 532]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 788]
    vmovss xmm4, dword ptr [rsi + 24]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 24]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 280]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 536]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 792]
    vmovss xmm4, dword ptr [rsi + 28]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 28]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 284]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 540]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 796]
    vmovss xmm4, dword ptr [rsi + 32]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 32]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 288]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 544]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 800]
    vmovss xmm4, dword ptr [rsi + 36]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 36]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 292]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 548]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 804]
    vmovss xmm4, dword ptr [rsi + 40]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 40]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 296]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 552]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 808]
    vmovss xmm4, dword ptr [rsi + 44]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 44]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 300]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 556]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 812]
    vmovss xmm4, dword ptr [rsi + 48]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 48]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 304]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 560]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 816]
    vmovss xmm4, dword ptr [rsi + 52]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 52]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 308]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 564]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 820]
    vmovss xmm4, dword ptr [rsi + 56]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 56]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 312]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 568]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 824]
    vmovss xmm4, dword ptr [rsi + 60]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 60]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 316]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 572]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 828]
    vmovss xmm4, dword ptr [rsi + 64]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 64]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 320]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 576]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 832]
    vmovss xmm4, dword ptr [rsi + 68]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 68]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 324]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 580]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 836]
    vmovss xmm4, dword ptr [rsi + 72]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 72]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 328]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 584]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 840]
    vmovss xmm4, dword ptr [rsi + 76]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 76]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 332]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 588]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 844]
    vmovss xmm4, dword ptr [rsi + 80]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 80]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 336]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 592]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 848]
    vmovss xmm4, dword ptr [rsi + 84]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 84]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 340]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 596]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 852]
    vmovss xmm4, dword ptr [rsi + 88]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 88]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 344]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 600]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 856]
    vmovss xmm4, dword ptr [rsi + 92]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 92]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 348]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 604]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 860]
    vmovss xmm4, dword ptr [rsi + 96]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 96]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 352]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 608]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 864]
    vmovss xmm4, dword ptr [rsi + 100]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 100]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 356]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 612]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 868]
    vmovss xmm4, dword ptr [rsi + 104]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 104]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 360]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 616]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 872]
    vmovss xmm4, dword ptr [rsi + 108]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 108]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 364]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 620]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 876]
    vmovss xmm4, dword ptr [rsi + 112]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 112]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 368]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 624]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 880]
    vmovss xmm4, dword ptr [rsi + 116]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 116]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 372]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 628]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 884]
    vmovss xmm4, dword ptr [rsi + 120]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 120]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 376]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 632]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 888]
    vmovss xmm4, dword ptr [rsi + 124]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 124]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 380]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 636]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 892]
    vmovss xmm4, dword ptr [rsi + 128]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 128]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 384]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 640]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 896]
    vmovss xmm4, dword ptr [rsi + 132]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 132]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 388]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 644]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 900]
    vmovss xmm4, dword ptr [rsi + 136]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 136]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 392]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 648]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 904]
    vmovss xmm4, dword ptr [rsi + 140]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 140]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 396]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 652]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 908]
    vmovss xmm4, dword ptr [rsi + 144]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 144]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 400]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 656]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 912]
    vmovss xmm4, dword ptr [rsi + 148]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 148]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 404]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 660]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 916]
    vmovss xmm4, dword ptr [rsi + 152]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 152]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 408]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 664]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 920]
    vmovss xmm4, dword ptr [rsi + 156]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 156]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 412]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 668]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 924]
    vmovss xmm4, dword ptr [rsi + 160]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 160]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 416]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 672]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 928]
    vmovss xmm4, dword ptr [rsi + 164]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 164]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 420]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 676]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 932]
    vmovss xmm4, dword ptr [rsi + 168]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 168]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 424]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 680]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 936]
    vmovss xmm4, dword ptr [rsi + 172]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 172]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 428]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 684]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 940]
    vmovss xmm4, dword ptr [rsi + 176]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 176]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 432]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 688]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 944]
    vmovss xmm4, dword ptr [rsi + 180]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 180]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 436]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 692]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 948]
    vmovss xmm4, dword ptr [rsi + 184]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 184]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 440]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 696]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 952]
    vmovss xmm4, dword ptr [rsi + 188]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 188]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 444]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 700]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 956]
    vmovss xmm4, dword ptr [rsi + 192]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 192]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 448]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 704]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 960]
    vmovss xmm4, dword ptr [rsi + 196]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 196]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 452]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 708]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 964]
    vmovss xmm4, dword ptr [rsi + 200]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 200]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 456]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 712]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 968]
    vmovss xmm4, dword ptr [rsi + 204]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 204]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 460]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 716]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 972]
    vmovss xmm4, dword ptr [rsi + 208]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 208]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 464]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 720]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 976]
    vmovss xmm4, dword ptr [rsi + 212]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 212]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 468]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 724]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 980]
    vmovss xmm4, dword ptr [rsi + 216]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 216]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 472]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 728]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 984]
    vmovss xmm4, dword ptr [rsi + 220]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 220]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 476]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 732]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 988]
    vmovss xmm4, dword ptr [rsi + 224]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 224]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 480]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 736]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 992]
    vmovss xmm4, dword ptr [rsi + 228]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 228]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 484]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 740]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 996]
    vmovss xmm4, dword ptr [rsi + 232]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 232]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 488]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 744]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 1000]
    vmovss xmm4, dword ptr [rsi + 236]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 236]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 492]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 748]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 1004]
    vmovss xmm4, dword ptr [rsi + 240]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 240]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 496]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 752]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 1008]
    vmovss xmm4, dword ptr [rsi + 244]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 244]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 500]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 756]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 1012]
    vmovss xmm4, dword ptr [rsi + 248]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 248]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 504]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 760]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 1016]
    vmovss xmm4, dword ptr [rsi + 252]
    vfmadd231ss xmm0, xmm4, dword ptr [rax + 252]
    vfmadd231ss xmm1, xmm4, dword ptr [rax + 508]
    vfmadd231ss xmm2, xmm4, dword ptr [rax + 764]
    vfmadd231ss xmm3, xmm4, dword ptr [rax + 1020]
    vmovss dword ptr [r8], xmm0
    vmovss dword ptr [r8 + 4], xmm1
    vmovss dword ptr [r8 + 8], xmm2
    vmovss dword ptr [r8 + 12], xmm3
    add rax, 1024
    add r8, 16
    dec r9
    jnz 3b
    add rdi, 64
    add rsi, 256
    dec rcx
    jnz 2b
4:
    ret
