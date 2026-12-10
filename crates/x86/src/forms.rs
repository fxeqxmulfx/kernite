//! The instructions of x86-64-v3 and ADX that kernite knows, each in every form `llvm-mc`
//! takes for it, which assembles Rust's `naked_asm!`, but those only AVX-512 encodes: one
//! [`Form`] each, with the CPU feature it needs. They are x86-64's own on integers, SSE's to
//! SSE4.2's as AVX writes them, `vaddps` and not `addps`, and those of AVX, AVX2, FMA, F16C,
//! BMI1, BMI2, LZCNT, POPCNT, MOVBE, XSAVE and ADX, which is past x86-64-v3; not the stack's,
//! which is the frame's, nor the strings', `loop`, x87's, MMX's or the system's, nor
//! `vzeroupper` and `vzeroall`, which clear registers whatever variables are in them. Those with
//! registers of their own are among them: a kernel gives a variable for each register an
//! instruction names, and an address where it reaches memory at `rdi`, and kernite places each
//! there, [`Kind::Fixed`], [`Kind::Cl`] and [`Kind::AtRdi`].
//!
//! A form is a line of the table. [`of`] gives an instruction's forms, by the name the language
//! calls it.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use kernite_core::Access::{self, Ignored, Read, ReadWrite, Write};
use kernite_core::Width::{self, W8, W16, W32, W64, W128, W256};
use kernite_core::{Arg, Class, Operand, PReg, Register};

use crate::op::Op;

/// The forms, a line for each set of them.
///
/// A line names instructions, then after ` : ` their forms, apart by ` ; `, each its operands
/// in Intel's order, apart by `, `. In a name, `{a,b}` is each of `a` and `b`, `$cc` each of
/// x86's conditions, as `cmov$cc` is `cmova` to `cmovz`, and `$pred` each of the predicates
/// `vcmpps` names, as `vcmpltps` is `vcmpps` with the predicate 1; and `lock.` is the lock
/// prefix. `[8 16 32 64]` after the names gives the forms once at each width, which `N` in an
/// operand stands for; `@avx` is the CPU feature they need, past x86-64's own, and
/// `[128@avx 256@avx2]` a width's own.
///
/// An operand is a general register, `r8` to `r64`, which the language sees as `g.r8`, `g.r16`,
/// `g.r32` and `g`; a vector, `xmm` or `ymm`, `vN` the one of `N` bits, or, of less than 128, an xmm that the
/// instruction reads the low `N` bits of as data and no more, as `vaddss` reads `v32`, or writes the low `N` bits of
/// and passes the rest of its first source on to, as `vaddss` writes `=v32`, whose first source passes the rest from
/// its `N`th bit on: as `xmm` it is not read at all, as `vsqrtss` has it, `=v32, xmm, v32/m32`; memory of so many bits,
/// `m8` to `m256`, and `aN` such memory at a multiple of its size, or `m`, an address the instruction reaches nothing
/// at; or memory at a vector of indices: `vm32x` elements of 32 bits at an xmm's, `vm64y` of 64 at a ymm's. `iN` is an
/// integer for an operation of `N` bits, as x86 encodes one: of `N` bits, of either sign, but at 64 of 32,
/// sign-extended; and `imm64` one of 64 bits, as `mov` puts in a register. `#0-31` is an integer from 0 to 31, and
/// `#0x1f` a control byte of no bits but those of 0x1f, which a listing shows in hex: x86 reads no more of either.
/// `lab` is a label. A register's own name, `eax`, `xmm0` or `cl`, is a register the instruction names, which a kernel
/// gives a variable for; and `[rdi]` is 16 bytes of memory at the address in `rdi`, which a kernel gives an address
/// for. `a/b` is either; `=` before an operand marks one the instruction writes, `+` one it reads and writes, and `~`
/// one it reads nothing of; it reads the rest. `()` is no operands.
pub(crate) const TABLE: &str = r#"
$cc = {a,ae,b,be,c,e,g,ge,l,le,na,nae,nb,nbe,nc,ne,ng,nge,nl,nle,no,np,ns,nz,o,p,pe,po,s,z}
$pred = {eq,lt,le,unord,neq,nlt,nle,ord,eq_uq,nge,ngt,false,neq_oq,ge,gt,true,eq_os,lt_oq,le_oq,unord_s,neq_us,nlt_uq,nle_uq,ord_s,eq_us,nge_uq,ngt_uq,false_os,neq_os,ge_oq,gt_oq,true_us}

# Moves. A write to a gpr's r16 or r8 keeps the rest of it, as one to its r32 does not.
mov [8 16 32] : =rN/mN, rN ; =rN, mN ; =rN/mN, iN
mov [64] : =rN/mN, rN ; =rN, mN ; =mN, iN ; =rN, imm64
movzx movsx : =r16, r8/m8 ; =r32/r64, r8/m8/r16/m16
movsxd : =r64, r32/m32
movbe [16 32 64] @movbe : =rN, mN ; =mN, rN
movnti [32 64] : =mN, rN
lea : =r16/r32/r64, m
xchg [8 16 32 64] : +rN/mN, +rN ; +rN, +mN
xadd [8 16 32 64] : +rN/mN, +rN
# `cmpxchg` compares the accumulator, which a kernel names as the last operand, with the first operand: where they
# are equal it writes the second to the first, and where not it writes the first to the accumulator. Where not, of a
# gpr's r32 as the first operand, Intel's manual writes it back, which clears the rest of the gpr, and AMD's CPUs
# leave the gpr as it was.
cmpxchg : +r8/m8, r8, +al ; +r16/m16, r16, +ax ; +r32/m32, r32, +eax ; +r64/m64, r64, +rax
# `cmpxchg8b` and `cmpxchg16b` compare `edx:eax` or `rdx:rax` with memory: where they are equal they write `ecx:ebx`
# or `rcx:rbx` to it, and where not they load it into `edx:eax` or `rdx:rax`. A kernel names the high half of each
# pair first, as Intel writes it. `cmpxchg16b` faults unless the memory is at a multiple of 16, and needs CX16.
cmpxchg8b : +m64, ecx, ebx, +edx, +eax
cmpxchg16b @cmpxchg16b : +a128, rcx, rbx, +rdx, +rax
bswap [32 64] : +rN
cmov$cc [16 32 64] : +rN, rN/mN
set$cc : =r8/m8

# Arithmetic and logic.
add adc sub sbb and or xor [8 16 32 64] : +rN/mN, rN ; +rN, mN ; +rN/mN, iN
cmp [8 16 32 64] : rN/mN, rN ; rN, mN ; rN/mN, iN
test [8 16 32 64] : rN/mN, rN ; rN, mN ; rN/mN, iN
inc dec neg not [8 16 32 64] : +rN/mN
imul [16 32 64] : +rN, rN/mN ; =rN, rN/mN, iN ; +rN, iN
# A shift or a rotation by 1, or by a count of which x86 reads 5 bits, and 6 at 64: known now, or in `cl`, which a
# kernel names as the last operand.
shl sal shr sar rol ror rcl rcr [8 16 32] : +rN/mN ; +rN/mN, #0-31 ; +rN/mN, cl
shl sal shr sar rol ror rcl rcr [64] : +rN/mN ; +rN/mN, #0-63 ; +rN/mN, cl
# x86 leaves a 16-bit `shld` or `shrd` by more than 16 undefined: a count known now is no more, and one in `cl` that is
# gives a result that is undefined.
shld shrd [16] : +rN/mN, rN, #0-16 ; +rN/mN, rN, cl
shld shrd [32] : +rN/mN, rN, #0-31 ; +rN/mN, rN, cl
shld shrd [64] : +rN/mN, rN, #0-63 ; +rN/mN, rN, cl
# `mul` and `imul` of one operand multiply the accumulator by it, and `div` and `idiv` divide by it: of 8 bits, `ax`
# is what is multiplied, `al`, and what is divided, and gives the product or the quotient and the rest, and of more
# the pair `dx:ax`, `edx:eax` or `rdx:rax`. A kernel names the high half of a pair first, as Intel writes it. The
# widening moves, `cbw` to `cqo`, copy the sign of the accumulator into the half above it.
mul imul : r8/m8, +ax ; r16/m16, =dx, +ax ; r32/m32, =edx, +eax ; r64/m64, =rdx, +rax
div idiv : r8/m8, +ax ; r16/m16, +dx, +ax ; r32/m32, +edx, +eax ; r64/m64, +rdx, +rax
cbw : +ax
cwde : +eax
cdqe : +rax
cwd : =dx, ax
cdq : =edx, eax
cqo : =rdx, rax
# `cpuid` reads the leaf in `eax` and the subleaf in `ecx`, and writes what the CPU says of it to `eax`, `ebx`, `ecx`
# and `edx`. `rdtsc` reads the time stamp into `edx:eax`, and `xgetbv` the extended control register that `ecx` names,
# which faults where the CPU has none. A kernel names the high half of a pair first, as Intel writes it.
cpuid : +eax, =ebx, +ecx, =edx
rdtsc : =edx, =eax
xgetbv @xsave : =edx, =eax, ecx
# `lahf` writes the flags SF, ZF, AF, PF and CF to `ah`, and `sahf` writes them from `ah`. A kernel names `ax`, whose
# high byte `ah` is.
lahf @lahfsahf : +ax
sahf @lahfsahf : ax
# A bit at a register's offset may be past memory of the operand's size, in the bytes after.
bt [16] : rN/mN, rN ; rN/mN, #0-15
bt [32] : rN/mN, rN ; rN/mN, #0-31
bt [64] : rN/mN, rN ; rN/mN, #0-63
btc btr bts [16] : +rN/mN, rN ; +rN/mN, #0-15
btc btr bts [32] : +rN/mN, rN ; +rN/mN, #0-31
btc btr bts [64] : +rN/mN, rN ; +rN/mN, #0-63
# Of 0, `bsf` and `bsr` leave the result as it was, as AMD has it and Intel's CPUs do; Intel's
# manual leaves it undefined.
bsf bsr [16 32 64] : +rN, rN/mN
popcnt [16 32 64] @popcnt : =rN, rN/mN
lzcnt [16 32 64] @lzcnt : =rN, rN/mN
tzcnt [16 32 64] @bmi1 : =rN, rN/mN
crc32 @sse4.2 : +r32, r8/m8/r16/m16/r32/m32 ; +r64, r8/m8/r64/m64
andn [32 64] @bmi1 : =rN, rN, rN/mN
bextr [32 64] @bmi1 : =rN, rN/mN, rN
blsi blsmsk blsr [32 64] @bmi1 : =rN, rN/mN
bzhi [32 64] @bmi2 : =rN, rN/mN, rN
pdep pext [32 64] @bmi2 : =rN, rN, rN/mN
rorx [32] @bmi2 : =rN, rN/mN, #0-31
rorx [64] @bmi2 : =rN, rN/mN, #0-63
sarx shlx shrx [32 64] @bmi2 : =rN, rN/mN, rN
adcx adox [32 64] @adx : +rN, rN/mN
# `mulx` multiplies its third operand by `edx` or `rdx`, which a kernel names as the last, and writes the high half of
# the product to the first and the low to the second: the high half, where the two are one.
mulx @bmi2 : =r32, =r32, r32/m32, edx ; =r64, =r64, r64/m64, rdx

# The rest of the general instructions.
nop : () ; ~r16/r32/r64 ; ~m16/m32/m64
pause lfence mfence sfence clc stc cmc int3 ud2 : ()
clflush : m8
# A prefetch takes an address, which it reaches no memory at: x86 faults at no address it is given.
prefetcht0 prefetcht1 prefetcht2 prefetchnta : m
lock.add lock.adc lock.sub lock.sbb lock.and lock.or lock.xor [8 16 32 64] : +mN, rN ; +mN, iN
lock.inc lock.dec lock.neg lock.not [8 16 32 64] : +mN
lock.btc lock.btr lock.bts [16] : +mN, rN ; +mN, #0-15
lock.btc lock.btr lock.bts [32] : +mN, rN ; +mN, #0-31
lock.btc lock.btr lock.bts [64] : +mN, rN ; +mN, #0-63
lock.xadd [8 16 32 64] : +mN, +rN
lock.cmpxchg : +m8, r8, +al ; +m16, r16, +ax ; +m32, r32, +eax ; +m64, r64, +rax
lock.cmpxchg8b : +m64, ecx, ebx, +edx, +eax
lock.cmpxchg16b @cmpxchg16b : +a128, rcx, rbx, +rdx, +rax
lock.xchg [8 16 32 64] : +mN, +rN ; +rN, +mN
jmp j$cc : lab

# Floats.
vaddps vaddpd vsubps vsubpd vmulps vmulpd vdivps vdivpd vmaxps vmaxpd vminps vminpd [128 256] @avx : =vN, vN, vN/mN
vandps vandpd vandnps vandnpd vorps vorpd vxorps vxorpd [128 256] @avx : =vN, vN, vN/mN
vaddsubps vaddsubpd vhaddps vhaddpd vhsubps vhsubpd [128 256] @avx : =vN, vN, vN/mN
vunpcklps vunpcklpd [128] @avx : =xmm, v64, v64/m128
vunpcklps vunpcklpd [256] @avx : =ymm, ymm, ymm/m256
vunpckhps vunpckhpd [128 256] @avx : =vN, vN, vN/mN
vsqrtps vsqrtpd vrcpps vrsqrtps [128 256] @avx : =vN, vN/mN
vaddss vsubss vmulss vdivss vmaxss vminss @avx : =v32, v32, v32/m32
vsqrtss vrcpss vrsqrtss @avx : =v32, xmm, v32/m32
vaddsd vsubsd vmulsd vdivsd vmaxsd vminsd @avx : =v64, v64, v64/m64
vsqrtsd @avx : =v64, xmm, v64/m64
vcmpps vcmppd [128 256] @avx : =vN, vN, vN/mN, #0x1f
vcmp$predps vcmp$predpd [128 256] @avx : =vN, vN, vN/mN
vcmpss @avx : =v32, v32, v32/m32, #0x1f
vcmpsd @avx : =v64, v64, v64/m64, #0x1f
vcmp$predss @avx : =v32, v32, v32/m32
vcmp$predsd @avx : =v64, v64, v64/m64
vcomiss vucomiss @avx : v32, v32/m32
vcomisd vucomisd @avx : v64, v64/m64
vroundps vroundpd [128 256] @avx : =vN, vN/mN, #0x0f
vroundss @avx : =v32, xmm, v32/m32, #0x0f
vroundsd @avx : =v64, xmm, v64/m64, #0x0f
vdpps [128 256] @avx : =vN, vN, vN/mN, #0xff
vdppd @avx : =xmm, xmm, xmm/m128, #0x33
vblendps [128] @avx : =vN, vN, vN/mN, #0x0f
vblendps [256] @avx : =vN, vN, vN/mN, #0xff
vblendpd [128] @avx : =vN, vN, vN/mN, #0x03
vblendpd [256] @avx : =vN, vN, vN/mN, #0x0f
vblendvps vblendvpd [128 256] @avx : =vN, vN, vN/mN, vN
vshufps [128 256] @avx : =vN, vN, vN/mN, #0xff
vshufpd [128] @avx : =vN, vN, vN/mN, #0x03
vshufpd [256] @avx : =vN, vN, vN/mN, #0x0f
vpermilps [128 256] @avx : =vN, vN, vN/mN ; =vN, vN/mN, #0xff
vpermilpd [128] @avx : =vN, vN, vN/mN ; =vN, vN/mN, #0x03
vpermilpd [256] @avx : =vN, vN, vN/mN ; =vN, vN/mN, #0x0f
vperm2f128 @avx : =ymm, ymm, ymm/m256, #0xbb
vinsertps @avx : =xmm, xmm, xmm/m32, #0xff
vextractps @avx : =r32/r64/m32, xmm, #0-3
vmovhlps @avx : =xmm, xmm, xmm
vmovlhps @avx : =xmm, v64, v64
vmovhps vmovhpd @avx : =xmm, v64, m64 ; =m64, xmm
vmovlps vmovlpd @avx : =xmm, xmm, m64 ; =m64, v64
vmovddup @avx : =xmm, v64/m64 ; =ymm, ymm/m256
vmovshdup vmovsldup [128 256] @avx : =vN, vN/mN
vtestps vtestpd vptest [128 256] @avx : vN, vN/mN

# Integers in vectors.
vpaddb vpaddw vpaddd vpaddq vpaddsb vpaddsw vpaddusb vpaddusw [128@avx 256@avx2] : =vN, vN, vN/mN
vpsubb vpsubw vpsubd vpsubq vpsubsb vpsubsw vpsubusb vpsubusw [128@avx 256@avx2] : =vN, vN, vN/mN
vpmullw vpmulld vpmulhw vpmulhuw vpmulhrsw vpmuludq vpmuldq vpmaddwd vpmaddubsw [128@avx 256@avx2] : =vN, vN, vN/mN
vpavgb vpavgw vpsadbw vpsignb vpsignw vpsignd [128@avx 256@avx2] : =vN, vN, vN/mN
vpmaxsb vpmaxsw vpmaxsd vpmaxub vpmaxuw vpmaxud [128@avx 256@avx2] : =vN, vN, vN/mN
vpminsb vpminsw vpminsd vpminub vpminuw vpminud [128@avx 256@avx2] : =vN, vN, vN/mN
vpand vpandn vpor vpxor [128@avx 256@avx2] : =vN, vN, vN/mN
vpcmpeqb vpcmpeqw vpcmpeqd vpcmpeqq vpcmpgtb vpcmpgtw vpcmpgtd vpcmpgtq [128@avx 256@avx2] : =vN, vN, vN/mN
vphaddw vphaddd vphaddsw vphsubw vphsubd vphsubsw [128@avx 256@avx2] : =vN, vN, vN/mN
vpacksswb vpackssdw vpackuswb vpackusdw [128@avx 256@avx2] : =vN, vN, vN/mN
vpunpcklbw vpunpcklwd vpunpckldq vpunpcklqdq [128] @avx : =xmm, v64, v64/m128
vpunpcklbw vpunpcklwd vpunpckldq vpunpcklqdq [256] @avx2 : =ymm, ymm, ymm/m256
vpunpckhbw vpunpckhwd vpunpckhdq vpunpckhqdq [128@avx 256@avx2] : =vN, vN, vN/mN
vpshufb [128@avx 256@avx2] : =vN, vN, vN/mN
vpabsb vpabsw vpabsd [128@avx 256@avx2] : =vN, vN/mN
vphminposuw @avx : =xmm, xmm/m128
vpshufd vpshufhw vpshuflw [128@avx 256@avx2] : =vN, vN/mN, #0xff
vpalignr [128@avx 256@avx2] : =vN, vN, vN/mN, #0-255
vpblendw [128@avx 256@avx2] : =vN, vN, vN/mN, #0xff
vpblendvb [128@avx 256@avx2] : =vN, vN, vN/mN, vN
vpblendd [128] @avx2 : =vN, vN, vN/mN, #0x0f
vpblendd [256] @avx2 : =vN, vN, vN/mN, #0xff
vmpsadbw [128] @avx : =vN, vN, vN/mN, #0x07
vmpsadbw [256] @avx2 : =vN, vN, vN/mN, #0x3f
# A vector's lanes are shifted by a byte, which empties them past their bits.
vpsllw vpslld vpsllq vpsrlw vpsrld vpsrlq vpsraw vpsrad [128@avx 256@avx2] : =vN, vN, v64/m128 ; =vN, vN, #0-255
vpslldq vpsrldq [128@avx 256@avx2] : =vN, vN, #0-255
vpsllvd vpsllvq vpsrlvd vpsrlvq vpsravd [128 256] @avx2 : =vN, vN, vN/mN
vperm2i128 @avx2 : =ymm, ymm, ymm/m256, #0xbb
vpermd vpermps @avx2 : =ymm, ymm, ymm/m256
vpermq vpermpd @avx2 : =ymm, ymm/m256, #0xff
vpmovsxbw vpmovzxbw vpmovsxwd vpmovzxwd vpmovsxdq vpmovzxdq @avx : =xmm, v64/m64
vpmovsxbw vpmovzxbw vpmovsxwd vpmovzxwd vpmovsxdq vpmovzxdq @avx2 : =ymm, xmm/m128
vpmovsxbd vpmovzxbd vpmovsxwq vpmovzxwq @avx : =xmm, v32/m32
vpmovsxbd vpmovzxbd vpmovsxwq vpmovzxwq @avx2 : =ymm, v64/m64
vpmovsxbq vpmovzxbq @avx : =xmm, v16/m16
vpmovsxbq vpmovzxbq @avx2 : =ymm, v32/m32

# Conversions.
vcvtdq2ps vcvtps2dq vcvttps2dq [128 256] @avx : =vN, vN/mN
vcvtdq2pd vcvtps2pd @avx : =xmm, v64/m64 ; =ymm, xmm/m128
vcvtpd2ps vcvtpd2dq vcvttpd2dq @avx : =xmm, xmm/m128 ; =xmm, ymm/m256
vcvtss2sd @avx : =v64, xmm, v32/m32
vcvtsd2ss @avx : =v32, xmm, v64/m64
vcvtsi2ss @avx : =v32, xmm, r32/m32/r64/m64
vcvtsi2sd @avx : =v64, xmm, r32/m32/r64/m64
vcvtss2si vcvttss2si @avx : =r32/r64, v32/m32
vcvtsd2si vcvttsd2si @avx : =r32/r64, v64/m64
vcvtph2ps @f16c : =xmm, v64/m64 ; =ymm, xmm/m128
vcvtps2ph @f16c : =xmm/m64, xmm, #0x07 ; =xmm/m128, ymm, #0x07

# Moves of vectors.
vmovups vmovupd vmovdqu [128 256] @avx : =vN, vN/mN ; =mN, vN
vmovaps vmovapd vmovdqa [128 256] @avx : =vN, vN/aN ; =aN, vN
vmovntps vmovntpd vmovntdq [128 256] @avx : =aN, vN
vmovntdqa [128@avx 256@avx2] : =vN, aN
vlddqu [128 256] @avx : =vN, mN
vmovss @avx : =xmm, m32 ; =m32, v32 ; =v32, xmm, v32
vmovsd @avx : =xmm, m64 ; =m64, v64 ; =v64, xmm, v64
vmovd @avx : =xmm, r32/m32/r64 ; =r32/m32, v32 ; =r64, v64
vmovq @avx : =xmm, v64/m64/r64 ; =m64/r64, v64
vmovmskps vmovmskpd [128 256] @avx : =r32/r64, vN
vpmovmskb [128@avx 256@avx2] : =r32/r64, vN
vmaskmovps vmaskmovpd [128 256] @avx : =vN, vN, mN ; =mN, vN, vN
vpmaskmovd vpmaskmovq [128 256] @avx2 : =vN, vN, mN ; =mN, vN, vN
vbroadcastss @avx : =xmm/ymm, m32
vbroadcastss @avx2 : =xmm/ymm, v32
vbroadcastsd @avx : =ymm, m64
vbroadcastsd @avx2 : =ymm, v64
vbroadcastf128 @avx : =ymm, m128
vbroadcasti128 @avx2 : =ymm, m128
vpbroadcastb [128 256] @avx2 : =vN, v8/m8
vpbroadcastw [128 256] @avx2 : =vN, v16/m16
vpbroadcastd [128 256] @avx2 : =vN, v32/m32
vpbroadcastq [128 256] @avx2 : =vN, v64/m64
vinsertf128 @avx : =ymm, ymm, xmm/m128, #0-1
vinserti128 @avx2 : =ymm, ymm, xmm/m128, #0-1
vextractf128 @avx : =xmm/m128, ymm, #0-1
vextracti128 @avx2 : =xmm/m128, ymm, #0-1
vpextrb @avx : =r32/r64/m8, xmm, #0-15
vpextrw @avx : =r32/r64/m16, xmm, #0-7
vpextrd @avx : =r32/m32, xmm, #0-3
vpextrq @avx : =r64/m64, xmm, #0-1
vpinsrb @avx : =xmm, xmm, r32/r64/m8, #0-15
vpinsrw @avx : =xmm, xmm, r32/r64/m16, #0-7
vpinsrd @avx : =xmm, xmm, r32/m32, #0-3
vpinsrq @avx : =xmm, xmm, r64/m64, #0-1

# Fused multiplies and adds.
vf{madd,msub,nmadd,nmsub,maddsub,msubadd}{132,213,231}{ps,pd} [128 256] @fma : +vN, vN, vN/mN
vf{madd,msub,nmadd,nmsub}{132,213,231}ss @fma : +v32, v32, v32/m32
vf{madd,msub,nmadd,nmsub}{132,213,231}sd @fma : +v64, v64, v64/m64

# Gathers, which fault unless their result, indices and mask are three registers. Each clears
# its mask as it reads, and leaves the lanes of its result the mask leaves out.
vgatherdps vpgatherdd @avx2 : +xmm, vm32x, +xmm ; +ymm, vm32y, +ymm
vgatherqps vpgatherqd @avx2 : +xmm, vm32x, +xmm ; +xmm, vm32y, +xmm
vgatherdpd vpgatherdq @avx2 : +xmm, vm64x, +xmm ; +ymm, vm64x, +ymm
vgatherqpd vpgatherqq @avx2 : +xmm, vm64x, +xmm ; +ymm, vm64y, +ymm

# The string compares: the strings in the first two operands, of which the second may be memory, compared as the
# control byte says, whose bit 7 is reserved. Those of `e` take the strings' lengths in `eax` and `edx`, and the others
# end each at its first zero. They give an index in `ecx`, or a mask in `xmm0`, which a kernel names after the rest.
vpcmpistri @avx : xmm, xmm/m128, #0x7f, =ecx
vpcmpistrm @avx : xmm, xmm/m128, #0x7f, =xmm0
vpcmpestri @avx : xmm, xmm/m128, #0x7f, =ecx, eax, edx
vpcmpestrm @avx : xmm, xmm/m128, #0x7f, =xmm0, eax, edx
# `vmaskmovdqu` stores each byte of its first operand whose byte in the second has its high bit set, at the address in
# `rdi`, which a kernel names last. It is a non-temporal store.
vmaskmovdqu @avx : xmm, xmm, =[rdi]

# The control and status of floats, which a kernel that writes it restores before it returns.
vldmxcsr @avx : m32
vstmxcsr @avx : =m32
"#;

/// A CPU feature past x86-64's own that an instruction needs, as Rust's `target_feature`
/// names it; each after those it builds on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Feature {
    /// `lahfsahf`, CPUID's LAHF-SAHF: `lahf` and `sahf` in 64-bit mode. Stable Rust has no such target feature.
    Lahfsahf,
    /// `cmpxchg16b`, CPUID's CX16: `cmpxchg16b` and `lock.cmpxchg16b`.
    Cmpxchg16b,
    /// `popcnt`.
    Popcnt,
    /// `lzcnt`.
    Lzcnt,
    /// `movbe`.
    Movbe,
    /// BMI1: `andn`, `bextr`, `blsi`, `blsmsk`, `blsr` and `tzcnt`.
    Bmi1,
    /// BMI2: `bzhi`, `pdep`, `pext`, `rorx`, `sarx`, `shlx` and `shrx`.
    Bmi2,
    /// SSE4.2, of which kernite writes `crc32`, the rest being AVX's.
    Sse42,
    /// XSAVE: `xgetbv`.
    Xsave,
    /// AVX: vectors of 256 bits, and every vector instruction kernite writes.
    Avx,
    /// F16C: `vcvtph2ps` and `vcvtps2ph`.
    F16c,
    /// FMA: the fused multiplies and adds.
    Fma,
    /// AVX2: the integers in vectors of 256 bits, the gathers, and the rest it adds.
    Avx2,
    /// ADX, past x86-64-v3: `adcx` and `adox`.
    Adx,
}

impl Feature {
    /// Every feature, each after those it builds on.
    pub const ALL: [Feature; 14] = [
        Feature::Lahfsahf,
        Feature::Cmpxchg16b,
        Feature::Popcnt,
        Feature::Lzcnt,
        Feature::Movbe,
        Feature::Bmi1,
        Feature::Bmi2,
        Feature::Sse42,
        Feature::Xsave,
        Feature::Avx,
        Feature::F16c,
        Feature::Fma,
        Feature::Avx2,
        Feature::Adx,
    ];

    /// Its name, as Rust's `target_feature` and `is_x86_feature_detected!` write it.
    pub fn name(self) -> &'static str {
        match self {
            Feature::Lahfsahf => "lahfsahf",
            Feature::Cmpxchg16b => "cmpxchg16b",
            Feature::Popcnt => "popcnt",
            Feature::Lzcnt => "lzcnt",
            Feature::Movbe => "movbe",
            Feature::Bmi1 => "bmi1",
            Feature::Bmi2 => "bmi2",
            Feature::Sse42 => "sse4.2",
            Feature::Xsave => "xsave",
            Feature::Avx => "avx",
            Feature::F16c => "f16c",
            Feature::Fma => "fma",
            Feature::Avx2 => "avx2",
            Feature::Adx => "adx",
        }
    }
}

/// The registers a form may name, `rax`, `rcx`, `rdx` and `rbx` at each width and `xmm0`, by the name the table writes
/// them, each with its number in the encoding: those of 128 bits are vector registers.
const FIXED: [(&str, u8, Width); 16] = [
    ("al", 0, W8),
    ("ax", 0, W16),
    ("eax", 0, W32),
    ("rax", 0, W64),
    ("cx", 1, W16),
    ("ecx", 1, W32),
    ("rcx", 1, W64),
    ("dl", 2, W8),
    ("dx", 2, W16),
    ("edx", 2, W32),
    ("rdx", 2, W64),
    ("bl", 3, W8),
    ("bx", 3, W16),
    ("ebx", 3, W32),
    ("rbx", 3, W64),
    ("xmm0", 0, W128),
];

/// What an operand of a form may be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A general register at this width.
    Gpr(Width),
    /// A register that the instruction names, at this width, `eax` or `xmm0` say, which the listing does not name: a
    /// kernel gives a variable of that width where the form has it, and kernite places that in the register, as it
    /// places a call's argument.
    Fixed(PReg, Width),
    /// The count of a shift or a rotation, which a kernel gives in a gpr's r8: kernite places it in `rcx`, and the
    /// listing names it, `cl`.
    Cl,
    /// A vector register at this width. At less than 128 bits, an xmm of which the instruction reads the low so many
    /// bits as data, and no more, or, if it writes it, writes the low so many bits, and passes the rest of its first
    /// source on. The first source of such an instruction is an `xmm` where it reads none of it, as `vsqrtss` reads
    /// none of its first.
    Vec(Width),
    /// Memory of this width.
    Mem(Width),
    /// Memory of this width at an address that is a multiple of it.
    Aligned(Width),
    /// An address, which the instruction reaches nothing at: `lea`'s.
    Addr,
    /// 16 bytes of memory at the address in `rdi`, which the listing does not name: a kernel gives an address, and
    /// kernite puts it in `rdi`.
    AtRdi,
    /// Memory at a vector of indices: elements of the first width, at indices in a vector of
    /// the second.
    Vsib(Width, Width),
    /// An integer for an operation of this width: of so many bits, of either sign, but at 64
    /// of 32, sign-extended.
    Imm(Width),
    /// An integer of 64 bits, of either sign.
    Imm64,
    /// An integer in this range.
    Range(i64, i64),
    /// A control byte of no bits but these, which a listing shows in hex.
    Control(u8),
    /// A label.
    Label,
}

impl Kind {
    /// The bytes of memory it reaches, if it is memory that does: an element's at a vector of
    /// indices.
    pub(crate) fn size(self) -> Option<Width> {
        match self {
            Kind::Mem(w) | Kind::Aligned(w) | Kind::Vsib(w, _) => Some(w),
            Kind::AtRdi => Some(W128),
            _ => None,
        }
    }

    /// Whether `operand` of an instruction is of this kind, `implicit` being the operands it
    /// does not write out, among which is the vector of indices of memory at one, at its width.
    fn takes<R: Register>(self, operand: &Operand<R>, implicit: &[Arg<R>]) -> bool {
        let vector_index = |m: &kernite_core::Mem<R>| match m.index {
            Some((r, _)) if r.class() == Class::Vec => implicit.iter().find_map(|a| match a.operand {
                Operand::Reg(i, w) if i == r => Some(w),
                _ => None,
            }),
            _ => None,
        };
        let int = |x: i64| self.fits(Shape::Int(x.into()));
        match (self, operand) {
            (Kind::Gpr(w), Operand::Reg(r, v)) => r.class() == Class::Gpr && w == *v,
            (Kind::Cl, Operand::Reg(r, v)) => r.class() == Class::Gpr && *v == W8,
            (Kind::Vec(w), Operand::Reg(r, v)) => r.class() == Class::Vec && w.max(W128) == *v,
            (Kind::Mem(w) | Kind::Aligned(w), Operand::Mem(m)) => m.width == w && vector_index(m).is_none(),
            (Kind::Addr, Operand::Mem(m)) => vector_index(m).is_none(),
            (Kind::Vsib(elem, index), Operand::Mem(m)) => m.width == elem && vector_index(m) == Some(index),
            (Kind::Imm(_) | Kind::Imm64 | Kind::Range(..) | Kind::Control(_), Operand::Imm(imm)) => int(imm.value),
            (Kind::Label, Operand::Label(_)) => true,
            _ => false,
        }
    }

    /// Whether the language's operand `shape` fits it.
    pub(crate) fn fits(self, shape: Shape) -> bool {
        match (self, shape) {
            (Kind::Gpr(w), Shape::Gpr(v)) => w == v,
            (Kind::Fixed(_, w), Shape::Gpr(v) | Shape::Vec(v)) => w == v,
            (Kind::Cl, Shape::Gpr(v)) => v == W8,
            (Kind::Vec(w), Shape::Vec(v)) => w.max(W128) == v,
            (Kind::Mem(w) | Kind::Aligned(w), Shape::Mem { size, vsib: None, .. }) => size.is_none_or(|s| s == w),
            (Kind::Addr, Shape::Mem { size: None, vsib: None, .. }) => true,
            (Kind::AtRdi, Shape::Mem { size, vsib: None, .. }) => size.is_none_or(|s| s == W128),
            (Kind::Vsib(elem, index), Shape::Mem { size, data: None, vsib: Some(i) }) => {
                i == index && size.is_none_or(|s| s == elem)
            }
            (Kind::Control(mask), Shape::Int(x)) => (0..=255).contains(&x) && x & !i128::from(mask) == 0,
            (kind, Shape::Int(x)) => kind.ints().is_some_and(|(lo, hi)| (lo..=hi).contains(&x)),
            (Kind::Label, Shape::Label) => true,
            _ => false,
        }
    }

    /// The least and the most integer it takes, if it is an integer: for an operation of `N`
    /// bits, the least of `N` bits, signed, and the most, unsigned, but at 64, 32 bits, signed;
    /// for a control byte, 0 and every bit it reads.
    pub fn ints(self) -> Option<(i128, i128)> {
        match self {
            Kind::Imm(W64) => Some((i32::MIN.into(), i32::MAX.into())),
            Kind::Imm(w) => {
                let bits = w.bytes() * 8;
                Some((-(1 << (bits - 1)), (1 << bits) - 1))
            }
            Kind::Imm64 => Some((i64::MIN.into(), u64::MAX.into())),
            Kind::Range(lo, hi) => Some((lo.into(), hi.into())),
            Kind::Control(mask) => Some((0, mask.into())),
            _ => None,
        }
    }

    /// What the table writes for it, as [`kind_of`] reads it: `r32`, `eax`, `ymm`, `v64`, `m128`, `a256`, `m`,
    /// `[rdi]`, `vm32x`, `i8`, `imm64`, `#0-31`, `#0x1f`, `lab`.
    pub(crate) fn text(self) -> String {
        let bits = |w: Width| w.bytes() * 8;
        match self {
            Kind::Gpr(w) => format!("r{}", bits(w)),
            Kind::Fixed(r, w) => {
                FIXED.iter().find(|&&(_, hw, v)| hw == r.hw && v == w).map_or("", |&(name, ..)| name).into()
            }
            Kind::Cl => "cl".into(),
            Kind::Vec(W128) => "xmm".into(),
            Kind::Vec(W256) => "ymm".into(),
            Kind::Vec(w) => format!("v{}", bits(w)),
            Kind::Mem(w) => format!("m{}", bits(w)),
            Kind::Aligned(w) => format!("a{}", bits(w)),
            Kind::Addr => "m".into(),
            Kind::AtRdi => "[rdi]".into(),
            Kind::Vsib(elem, index) => format!("vm{}{}", bits(elem), if index == W256 { 'y' } else { 'x' }),
            Kind::Imm(w) => format!("i{}", bits(w)),
            Kind::Imm64 => "imm64".into(),
            Kind::Range(lo, hi) => format!("#{lo}-{hi}"),
            Kind::Control(mask) => format!("#{mask:#04x}"),
            Kind::Label => "lab".into(),
        }
    }

    /// What it is, as a message names it: `a gpr's r32`, `4 bytes of memory`.
    fn noun(self) -> String {
        match self {
            Kind::Gpr(W64) | Kind::Fixed(_, W64) => "a gpr".into(),
            Kind::Fixed(_, W128) => "an xmm".into(),
            Kind::Gpr(w) | Kind::Fixed(_, w) => format!("a gpr's r{}", w.bytes() * 8),
            Kind::Cl => "a gpr's r8".into(),
            Kind::Vec(W256) => "a ymm".into(),
            Kind::Vec(_) => "an xmm".into(),
            Kind::Mem(w) | Kind::Aligned(w) => format!("{} of memory", crate::bytes(w.bytes().into())),
            Kind::Addr => "memory".into(),
            Kind::AtRdi => "16 bytes of memory".into(),
            Kind::Vsib(elem, index) => {
                let at = if index == W256 { "a ymm" } else { "an xmm" };
                format!("{} of memory at {at} of indices", crate::bytes(elem.bytes().into()))
            }
            Kind::Imm(W64) => "an integer of 32 bits, signed".into(),
            Kind::Imm(w) => format!("an integer of {} bits", w.bytes() * 8),
            Kind::Imm64 => "an integer of 64 bits".into(),
            Kind::Range(lo, hi) => format!("an integer, {lo} to {hi}"),
            Kind::Control(mask) if (u16::from(mask) + 1).is_power_of_two() => format!("a control byte, 0 to {mask}"),
            Kind::Control(mask) => format!("a control byte of no bits but those of {mask:#04x}"),
            Kind::Label => "a label".into(),
        }
    }

    /// What it is of: a register, memory, an integer or a label.
    fn sort(self) -> u8 {
        match self {
            Kind::Gpr(_) | Kind::Fixed(..) | Kind::Cl | Kind::Vec(_) => 0,
            Kind::Mem(_) | Kind::Aligned(_) | Kind::Addr | Kind::AtRdi | Kind::Vsib(..) => 1,
            Kind::Imm(_) | Kind::Imm64 | Kind::Range(..) | Kind::Control(_) => 2,
            Kind::Label => 3,
        }
    }
}

/// An operand of a form: what it may be, and how the instruction reaches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec {
    /// What it may be.
    pub kind: Kind,
    /// Whether the instruction reads it, writes it, or both.
    pub access: Access,
}

/// A form of an instruction: the operands it takes, and what it needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Form {
    /// The instruction.
    pub op: Op,
    /// Its operands, in Intel's order.
    pub operands: Vec<Spec>,
    /// The CPU feature it needs past x86-64's own, if any.
    pub feature: Option<Feature>,
    /// The line of the table it is of.
    pub line: &'static str,
}

/// What the language gives an instruction in a place, as its forms tell them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// A general register, at the width the language sees it.
    Gpr(Width),
    /// A vector register, at the width the language sees it.
    Vec(Width),
    /// Memory: how much of it, if the language names that, as `dword[x]` does; how many bytes
    /// it holds, if it holds data; and the width of the vector of indices it is at, if it is.
    Mem {
        /// How much of it, as the language names it.
        size: Option<Width>,
        /// The bytes of data it holds.
        data: Option<usize>,
        /// The width of the vector of indices it is at.
        vsib: Option<Width>,
    },
    /// An integer known now.
    Int(i128),
    /// A label.
    Label,
}

impl Shape {
    /// What it is of, as [`Kind::sort`] says.
    fn sort(self) -> u8 {
        match self {
            Shape::Gpr(_) | Shape::Vec(_) => 0,
            Shape::Mem { .. } => 1,
            Shape::Int(_) => 2,
            Shape::Label => 3,
        }
    }
}

/// Why no form of an instruction fits the operands it is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// It takes so many operands, each number once, and none of them as many as it is given.
    Count(Vec<usize>),
    /// The operand at `at` fits none of the forms that fit furthest, which take `wants` there.
    Wants {
        /// Where.
        at: usize,
        /// What is there.
        shape: Shape,
        /// What those forms take there, each once.
        wants: Vec<Kind>,
    },
    /// Memory at `at`, of no size, fits forms that reach each of `sizes` of it.
    Size {
        /// Where.
        at: usize,
        /// The sizes, from the least.
        sizes: Vec<Width>,
    },
}

/// Of `forms`, the one the operands `shapes` fit; else why none does. Where memory of no size
/// fits forms that reach different sizes of it, the one that reaches as much as the data it
/// holds, if it holds data, or none.
pub(crate) fn choose(forms: &'static [Form], shapes: &[Shape]) -> Result<&'static Form, Miss> {
    let mut fit: Vec<&'static Form> = vec![];
    let mut furthest: Option<(usize, Shape, Vec<Kind>)> = None;
    for form in forms.iter().filter(|f| f.operands.len() == shapes.len()) {
        let misfit = form.operands.iter().zip(shapes).enumerate().find(|(_, (s, shape))| !s.kind.fits(**shape));
        let Some((at, (spec, &shape))) = misfit else {
            fit.push(form);
            continue;
        };
        let kind = spec.kind;
        match &mut furthest {
            Some((far, _, wants)) if *far == at => {
                if !wants.contains(&kind) {
                    wants.push(kind);
                }
            }
            Some((far, ..)) if *far > at => {}
            _ => furthest = Some((at, shape, vec![kind])),
        }
    }
    let size_at = |f: &Form, at: usize| f.operands.get(at).and_then(|s| s.kind.size());
    for (at, &shape) in shapes.iter().enumerate() {
        let Shape::Mem { size: None, data, .. } = shape else { continue };
        let mut sizes: Vec<Width> = fit.iter().filter_map(|f| size_at(f, at)).collect();
        sizes.sort();
        sizes.dedup();
        if sizes.len() < 2 {
            continue;
        }
        match data.and_then(|n| sizes.iter().copied().find(|w| w.bytes() as usize == n)) {
            Some(w) => fit.retain(|f| size_at(f, at) == Some(w)),
            None => return Err(Miss::Size { at, sizes }),
        }
    }
    fit.first().copied().ok_or_else(|| match furthest {
        Some((at, shape, wants)) => Miss::Wants { at, shape, wants },
        None => {
            let mut counts: Vec<usize> = forms.iter().map(|f| f.operands.len()).collect();
            counts.sort();
            counts.dedup();
            Miss::Count(counts)
        }
    })
}

/// What `wants`, kinds of operand forms take in a place, are, for a message about `given`,
/// which none of them fits: those of them of what `given` is of, if any are, a register, memory
/// or an integer, else all.
pub(crate) fn wanted(wants: &[Kind], given: Shape) -> String {
    let alike: Vec<Kind> = wants.iter().copied().filter(|k| k.sort() == given.sort()).collect();
    let wants = if alike.is_empty() { wants.to_vec() } else { alike };
    let mut parts: Vec<String> = vec![];
    let mut gprs: Vec<Width> =
        wants.iter().filter_map(|k| if let Kind::Gpr(w) = k { Some(*w) } else { None }).collect();
    gprs.sort_by(|a, b| b.cmp(a));
    gprs.dedup();
    let names = |ws: &[Width]| list(&ws.iter().map(|w| format!("r{}", w.bytes() * 8)).collect::<Vec<_>>());
    // A gpr seen more ways than one: `whole or as r32` alone, `(whole or as r32)` beside other parts.
    let views = match gprs.as_slice() {
        [] => None,
        [w] => {
            parts.push(Kind::Gpr(*w).noun());
            None
        }
        [W64, rest @ ..] => {
            Some((format!("a gpr, whole or as {}", names(rest)), format!("whole or as {}", names(rest))))
        }
        views => Some((format!("a gpr's {}", names(views)), format!("as {}", names(views)))),
    };
    if views.is_some() {
        parts.push(String::new());
    }
    for w in [W256, W128] {
        if wants.iter().any(|&k| matches!(k, Kind::Vec(v) if v.max(W128) == w)) {
            parts.push(Kind::Vec(w).noun());
        }
    }
    let mut sizes: Vec<Width> =
        wants.iter().filter_map(|k| matches!(k, Kind::Mem(_) | Kind::Aligned(_)).then(|| k.size()).flatten()).collect();
    sizes.sort();
    sizes.dedup();
    match sizes.as_slice() {
        [] => {}
        [w] => parts.push(Kind::Mem(*w).noun()),
        sizes => {
            let n: Vec<String> = sizes.iter().map(|w| w.bytes().to_string()).collect();
            parts.push(format!("memory of {} bytes", list(&n)));
        }
    }
    for k in &wants {
        let noun = match k {
            Kind::Gpr(_) | Kind::Vec(_) | Kind::Mem(_) | Kind::Aligned(_) => continue,
            k => k.noun(),
        };
        if !parts.contains(&noun) {
            parts.push(noun);
        }
    }
    let count = parts.len();
    if let (Some((alone, beside)), [first, ..]) = (views, parts.as_mut_slice()) {
        *first = if count == 1 { alone } else { format!("a gpr ({beside})") };
    }
    list(&parts)
}

/// `a`, `a or b`, `a, b or c`.
pub(crate) fn list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

/// Intel's word for memory of width `w`, which the language writes before brackets.
pub fn word(w: Width) -> &'static str {
    match w {
        W8 => "byte",
        W16 => "word",
        W32 => "dword",
        W64 => "qword",
        W128 => "xmmword",
        W256 => "ymmword",
    }
}

/// The width Intel's word `word` names: `dword` 32 bits.
pub(crate) fn width_of(word: &str) -> Option<Width> {
    [W8, W16, W32, W64, W128, W256].into_iter().find(|&w| self::word(w) == word)
}

/// The forms of the instruction the language calls `name`, if kernite knows it.
pub fn of(name: &str) -> Option<&'static [Form]> {
    forms().get(name).map(Vec::as_slice)
}

/// The names of the instructions kernite knows, in order.
pub fn names() -> impl Iterator<Item = &'static str> {
    forms().keys().copied()
}

/// The form of an instruction kernite wrote that its operands fit: `None` for one the table does
/// not have, as `ret`, and for one it has in no form its operands fit, which [`feature`] says.
pub(crate) fn form<R: Register>(op: Op, args: &[Arg<R>], implicit: &[Arg<R>]) -> Option<&'static Form> {
    of(op.name())?.iter().find(|f| {
        // A register the form names is not written out.
        let written: Vec<&Spec> =
            f.operands.iter().filter(|s| !matches!(s.kind, Kind::Fixed(..) | Kind::AtRdi)).collect();
        written.len() == args.len() && written.iter().zip(args).all(|(s, a)| s.kind.takes(&a.operand, implicit))
    })
}

/// The CPU feature an instruction kernite wrote needs past x86-64's own, if any: none for one the
/// table does not have, as `ret`. An instruction the table has, in no form its operands fit, is an
/// error: whoever built it wrote operands that x86 has no form for.
pub(crate) fn feature<R: Register>(op: Op, args: &[Arg<R>], implicit: &[Arg<R>]) -> Result<Option<Feature>, String> {
    match (of(op.name()), form(op, args, implicit)) {
        (None, _) => Ok(None),
        (Some(_), Some(form)) => Ok(form.feature),
        (Some(_), None) => Err(format!("`{}` in no form x86 has: {args:?}", op.name())),
    }
}

/// Every form, parsed from [`TABLE`] once, by name. A table that does not parse has none: a test
/// of the crate parses it and says which line is wrong.
fn forms() -> &'static BTreeMap<&'static str, Vec<Form>> {
    static FORMS: OnceLock<BTreeMap<&'static str, Vec<Form>>> = OnceLock::new();
    FORMS.get_or_init(|| parse(TABLE).unwrap_or_default())
}

/// The forms of `text`, by name, or the first line that is no form, and why.
fn parse(text: &'static str) -> Result<BTreeMap<&'static str, Vec<Form>>, String> {
    let mut macros: Vec<(&str, &str)> = vec![];
    let mut out: BTreeMap<&'static str, Vec<Form>> = BTreeMap::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(def) = line.strip_prefix('$') {
            let (name, value) = def.split_once(" = ").ok_or_else(|| format!("`{line}` defines `$name = {{..}}`"))?;
            macros.push((name, value));
            continue;
        }
        let (written, widths, feature, body) = pieces(line)?;
        let mut names: Vec<&'static str> = vec![];
        for n in written {
            let n = macros.iter().fold(n.to_string(), |n, (m, value)| n.replace(&format!("${m}"), value));
            names.extend(expand(&n)?.into_iter().map(|n| &*Box::leak(n.into_boxed_str())));
        }
        for &(n, own) in &widths {
            let feature = own.or(feature);
            for form in body.split(" ; ") {
                for operands in operands_of(form, n, line)? {
                    for &name in &names {
                        let form = Form { op: Op(name), operands: operands.clone(), feature, line };
                        out.entry(name).or_default().push(form);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The widths a line gives its forms at, each with its own feature if it has one.
type Widths = Vec<(u32, Option<Feature>)>;

/// A line of the table taken apart: the names it writes, the widths it gives its forms at, the feature they need, and
/// its forms, apart by ` ; `.
pub(crate) type Pieces = (Vec<&'static str>, Widths, Option<Feature>, &'static str);

/// `line` taken apart.
pub(crate) fn pieces(line: &'static str) -> Result<Pieces, String> {
    let (head, body) = line.split_once(" : ").ok_or_else(|| format!("`{line}` has no ` : `"))?;
    let (written, widths, feature) = head_of(head, line)?;
    Ok((written, widths, feature, body))
}

/// A line's names, its widths, and its feature: one width, 0, if it gives none.
fn head_of(head: &'static str, line: &str) -> Result<(Vec<&'static str>, Widths, Option<Feature>), String> {
    let (names, widths, rest) = match head.split_once('[') {
        Some((names, rest)) => {
            let (widths, rest) = rest.split_once(']').ok_or_else(|| format!("`{line}` has no `]`"))?;
            let mut parsed = vec![];
            for w in widths.split_whitespace() {
                let (w, own) = match w.split_once('@') {
                    Some((w, f)) => (w, Some(feature_of(f, line)?)),
                    None => (w, None),
                };
                parsed.push((w.parse::<u32>().map_err(|_| format!("`{line}`: no width `{w}`"))?, own));
            }
            (names, parsed, rest)
        }
        None => match head.find('@').and_then(|at| head.split_at_checked(at)) {
            Some((names, rest)) => (names, vec![(0, None)], rest),
            None => (head, vec![(0, None)], ""),
        },
    };
    let feature = rest.trim().strip_prefix('@').map(|f| feature_of(f, line)).transpose()?;
    Ok((names.split_whitespace().collect(), widths, feature))
}

fn feature_of(name: &str, line: &str) -> Result<Feature, String> {
    Feature::ALL.into_iter().find(|f| f.name() == name).ok_or_else(|| format!("`{line}`: no feature `{name}`"))
}

/// `name` with each of its `{a,b}` written out: every name it stands for.
fn expand(name: &str) -> Result<Vec<String>, String> {
    let Some((before, after)) = name.split_once('{') else { return Ok(vec![name.to_string()]) };
    let (alts, after) = after.split_once('}').ok_or_else(|| format!("`{name}` has no `}}`"))?;
    let rest = expand(after)?;
    Ok(alts.split(',').flat_map(|alt| rest.iter().map(move |r| format!("{before}{alt}{r}"))).collect())
}

/// The operands of each form `form` stands for, at width `n`: one for each of its operands'
/// alternatives.
pub(crate) fn operands_of(form: &str, n: u32, line: &str) -> Result<Vec<Vec<Spec>>, String> {
    if form == "()" {
        return Ok(vec![vec![]]);
    }
    let mut out: Vec<Vec<Spec>> = vec![vec![]];
    for operand in form.split(", ") {
        let (access, alts) = [('=', Write), ('+', ReadWrite), ('~', Ignored)]
            .into_iter()
            .find_map(|(mark, access)| Some((access, operand.strip_prefix(mark)?)))
            .unwrap_or((Read, operand));
        let mut specs: Vec<Spec> = vec![];
        for alt in alts.split('/') {
            specs.push(Spec { kind: kind_of(alt, n, line)?, access });
        }
        out = out.iter().flat_map(|head| specs.iter().map(move |s| [head.as_slice(), &[*s]].concat())).collect();
    }
    Ok(out)
}

/// The kind the token `t` names at width `n`, which `N` stands for.
fn kind_of(t: &str, n: u32, line: &str) -> Result<Kind, String> {
    let t = match t.strip_suffix('N') {
        Some(stem) if n == 0 => return Err(format!("`{line}` has `N` and no widths: `{stem}N`")),
        Some(stem) => format!("{stem}{n}"),
        None => t.to_string(),
    };
    let width = |bits: &str| match bits {
        "8" => Ok(W8),
        "16" => Ok(W16),
        "32" => Ok(W32),
        "64" => Ok(W64),
        "128" => Ok(W128),
        "256" => Ok(W256),
        _ => Err(format!("`{line}`: no width `{bits}` in `{t}`")),
    };
    if let Some(c) = t.strip_prefix("#0x") {
        return u8::from_str_radix(c, 16).map(Kind::Control).map_err(|_| format!("`{line}`: no byte `{t}`"));
    }
    if let Some(r) = t.strip_prefix('#') {
        let (lo, hi) = r.split_once('-').ok_or_else(|| format!("`{line}`: no range `{t}`"))?;
        let parse = |x: &str| x.parse::<i64>().map_err(|_| format!("`{line}`: no range `{t}`"));
        return Ok(Kind::Range(parse(lo)?, parse(hi)?));
    }
    if t == "cl" {
        return Ok(Kind::Cl);
    }
    if let Some(&(_, hw, w)) = FIXED.iter().find(|&&(name, ..)| name == t) {
        let class = if w == W128 { Class::Vec } else { Class::Gpr };
        return Ok(Kind::Fixed(PReg { class, hw }, w));
    }
    match t.as_str() {
        "xmm" => return Ok(Kind::Vec(W128)),
        "ymm" => return Ok(Kind::Vec(W256)),
        "m" => return Ok(Kind::Addr),
        "[rdi]" => return Ok(Kind::AtRdi),
        "imm64" => return Ok(Kind::Imm64),
        "lab" => return Ok(Kind::Label),
        "vm32x" => return Ok(Kind::Vsib(W32, W128)),
        "vm32y" => return Ok(Kind::Vsib(W32, W256)),
        "vm64x" => return Ok(Kind::Vsib(W64, W128)),
        "vm64y" => return Ok(Kind::Vsib(W64, W256)),
        _ => {}
    }
    let (letter, bits) = t.split_at_checked(1).ok_or_else(|| format!("`{line}`: no operand `{t}`"))?;
    Ok(match letter {
        "r" => Kind::Gpr(width(bits)?),
        "v" => Kind::Vec(width(bits)?),
        "m" => Kind::Mem(width(bits)?),
        "a" => Kind::Aligned(width(bits)?),
        "i" => Kind::Imm(width(bits)?),
        _ => return Err(format!("`{line}`: no operand `{t}`")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    #[test]
    fn the_table_parses_and_names_each_instruction_once_per_form() -> Result {
        let all: usize = parse(TABLE)?.values().map(Vec::len).sum();
        assert!(all > 2500, "{all} forms");
        for (name, forms) in forms() {
            for (i, a) in forms.iter().enumerate() {
                for b in &forms[..i] {
                    let kinds = |f: &Form| f.operands.iter().map(|s| s.kind).collect::<Vec<_>>();
                    assert_ne!(kinds(a), kinds(b), "`{name}` twice: `{}` and `{}`", a.line, b.line);
                }
            }
        }
        assert_eq!(of("cmovnle").map(<[Form]>::len), Some(6));
        assert_eq!(of("vcmpngt_uqps").map(<[Form]>::len), Some(4));
        assert_eq!(of("vfnmsub231pd").map(<[Form]>::len), Some(4));
        assert!(of("lock.xadd").is_some() && of("vzeroupper").is_none());
        Ok(())
    }

    #[test]
    fn a_name_expands_to_every_name_it_stands_for() -> Result {
        assert_eq!(expand("vf{madd,msub}{132,231}ps")?, ["vfmadd132ps", "vfmadd231ps", "vfmsub132ps", "vfmsub231ps"]);
        assert_eq!(expand("pause")?, ["pause"]);
        Ok(())
    }

    /// A line of the table that is no form is the first error, and says what is wrong with it.
    #[test]
    fn a_table_that_is_no_table_says_which_line_and_why() {
        let wrong = |text: &'static str| parse(text).err();
        assert_eq!(wrong("add r32"), Some("`add r32` has no ` : `".into()));
        assert_eq!(wrong("$m"), Some("`$m` defines `$name = {..}`".into()));
        assert_eq!(wrong("add[8 x] : r8"), Some("`add[8 x] : r8`: no width `x`".into()));
        assert_eq!(wrong("add[8 : r8"), Some("`add[8 : r8` has no `]`".into()));
        assert_eq!(wrong("add@sse9 : r8"), Some("`add@sse9 : r8`: no feature `sse9`".into()));
        assert_eq!(wrong("a{b : r8"), Some("`a{b` has no `}`".into()));
        assert_eq!(wrong("add : rN"), Some("`add : rN` has `N` and no widths: `rN`".into()));
        assert_eq!(wrong("add[8] : r9"), Some("`add[8] : r9`: no width `9` in `r9`".into()));
        assert_eq!(wrong("add : #0xzz"), Some("`add : #0xzz`: no byte `#0xzz`".into()));
        assert_eq!(wrong("add : #1"), Some("`add : #1`: no range `#1`".into()));
        assert_eq!(wrong("add : #1-x"), Some("`add : #1-x`: no range `#1-x`".into()));
        assert_eq!(wrong("add : q8"), Some("`add : q8`: no operand `q8`".into()));
        assert_eq!(wrong("add : r8, "), Some("`add : r8,`: no width `8,` in `r8,`".into()));
        assert_eq!(wrong("add : r8, , r8"), Some("`add : r8, , r8`: no operand ``".into()));
        assert_eq!(wrong("# a comment\n\nnop : ()"), None);
    }

    /// Forms that operands may fit at once differ only in how much memory they reach, which
    /// [`choose`] asks for, or in an immediate, which prints the same.
    #[test]
    fn forms_that_fit_the_same_operands_print_them_the_same() {
        let overlap = |a: Kind, b: Kind| match (a, b) {
            (Kind::Gpr(x), Kind::Gpr(y)) => x == y,
            (Kind::Vec(x), Kind::Vec(y)) => x.max(W128) == y.max(W128),
            (Kind::Mem(_) | Kind::Aligned(_) | Kind::Addr, Kind::Mem(_) | Kind::Aligned(_) | Kind::Addr) => true,
            (Kind::Vsib(_, x), Kind::Vsib(_, y)) => x == y,
            (a, b) => a.sort() == 2 && b.sort() == 2 || a == b,
        };
        for (name, forms) in forms() {
            for (i, a) in forms.iter().enumerate() {
                for b in &forms[..i] {
                    let both = a.operands.len() == b.operands.len()
                        && a.operands.iter().zip(&b.operands).all(|(x, y)| overlap(x.kind, y.kind));
                    if !both {
                        continue;
                    }
                    let differ = a.operands.iter().zip(&b.operands).any(|(x, y)| x.kind.size() != y.kind.size());
                    assert!(
                        differ
                            || (a.feature == b.feature
                                && a.operands.iter().zip(&b.operands).all(|(x, y)| x.access == y.access)),
                        "`{name}`: `{}` and `{}` fit the same operands",
                        a.line,
                        b.line
                    );
                }
            }
        }
    }

    #[test]
    fn memory_of_no_size_is_the_datas_or_named() -> Result {
        let movzx = of("movzx").ok_or("of gave None")?;
        let mem = |data| Shape::Mem { size: None, data, vsib: None };
        let r32 = Shape::Gpr(W32);
        assert_eq!(choose(movzx, &[r32, mem(None)]), Err(Miss::Size { at: 1, sizes: vec![W8, W16] }));
        let f = choose(movzx, &[r32, mem(Some(2))]).map_err(|e| format!("{e:?}"))?;
        assert_eq!(f.operands[1].kind, Kind::Mem(W16));
        let sized = Shape::Mem { size: Some(W8), data: None, vsib: None };
        assert_eq!(choose(movzx, &[r32, sized]).map_err(|e| format!("{e:?}"))?.operands[1].kind, Kind::Mem(W8));
        Ok(())
    }

    #[test]
    fn a_miss_names_what_the_forms_that_fit_furthest_want() -> Result {
        let vaddps = of("vaddps").ok_or("of gave None")?;
        let (y, x) = (Shape::Vec(W256), Shape::Vec(W128));
        let miss = choose(vaddps, &[y, x, y]).err().ok_or("choose gave Ok")?;
        assert_eq!(miss, Miss::Wants { at: 1, shape: x, wants: vec![Kind::Vec(W256)] });
        assert_eq!(choose(vaddps, &[y, y]).err().ok_or("choose gave Ok")?, Miss::Count(vec![3]));
        let Miss::Wants { wants, .. } = choose(of("add").ok_or("of gave None")?, &[Shape::Vec(W128), Shape::Int(1)])
            .err()
            .ok_or("choose gave Ok")?
        else {
            return Err("choose gave no Wants".into());
        };
        assert_eq!(wanted(&wants, Shape::Vec(W128)), "a gpr, whole or as r32, r16 or r8");
        assert_eq!(wanted(&wants, Shape::Int(1)), "a gpr (whole or as r32, r16 or r8) or memory of 1, 2, 4 or 8 bytes");
        let Miss::Wants { wants, .. } =
            choose(of("vmovd").ok_or("of gave None")?, &[Shape::Gpr(W16), Shape::Vec(W128)])
                .err()
                .ok_or("choose gave Ok")?
        else {
            return Err("choose gave no Wants".into());
        };
        assert_eq!(wanted(&wants, Shape::Gpr(W16)), "a gpr (whole or as r32) or an xmm");
        // An operand of which the instruction reads part of an xmm, `v32`, is an xmm.
        let Miss::Wants { wants, .. } = choose(of("vmovd").ok_or("of gave None")?, &[Shape::Gpr(W32), Shape::Int(1)])
            .err()
            .ok_or("choose gave Ok")?
        else {
            return Err("choose gave no Wants".into());
        };
        assert_eq!(wants, [Kind::Vec(W32)]);
        assert_eq!(wanted(&wants, Shape::Int(1)), "an xmm");
        let Miss::Wants { wants, .. } = choose(of("movzx").ok_or("of gave None")?, &[Shape::Gpr(W32), Shape::Int(1)])
            .err()
            .ok_or("choose gave Ok")?
        else {
            return Err("choose gave no Wants".into());
        };
        assert_eq!(wanted(&wants, Shape::Int(1)), "a gpr (as r16 or r8) or memory of 1 or 2 bytes");
        let shl = of("shl").ok_or("of gave None")?;
        let Miss::Wants { at: 1, wants, .. } =
            choose(shl, &[Shape::Gpr(W64), Shape::Int(64)]).err().ok_or("choose gave Ok")?
        else {
            return Err("choose gave no Wants".into());
        };
        assert_eq!(wanted(&wants, Shape::Int(64)), "an integer, 0 to 63");
        assert_eq!(Kind::Control(0xbb).noun(), "a control byte of no bits but those of 0xbb");
        Ok(())
    }
}
