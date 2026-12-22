//! The instructions of PTX that kernite knows: those the GPUs from Fermi, `sm_20`, to Ampere,
//! `sm_86`, run, and those of the GPUs after it to Blackwell's `sm_121` but what [`NEWER`]
//! lists, written as the PTX ISA writes them, one [`Form`] each, and the special registers
//! they read; all but `call`, whose operands are what the function it calls takes, which
//! [`crate::lang`] checks against its prototype.
//!
//! A form is a line of [`TABLE`]: the words of an instruction's name, some to choose from
//! and some to leave out, its operands, and the version of PTX and the GPU it and each of
//! its words need. [`find`] gives the forms a name is of, or why it is of none.

use std::fmt;
use std::sync::OnceLock;

use kernite_core::Access;
use kernite_lang::with_article;

use crate::{GPUS, Kind, Needs, OWN, Ty};

/// The forms, a line each.
///
/// A form's name is PTX's, its words in PTX's order: `.w` is a word it has, `{.a|.b}` one it
/// may have, `(.a|.b)` one of these it has, and `$m` the elements a line `$m = ..` stands for.
/// A word, or a choice of words, that is a type is one of the instruction's types, which its
/// operands name by place: `T` is the first, then `U`, `V` and `W`. `@7.8` after a word or a
/// form is the version of PTX it needs, as ptxas takes it, which every form says: `@1.0` is
/// any. `@sm80` is the GPU, for one newer than Fermi, `sm_20`. Each address is in the state
/// space the name gives in its place, the first in the first, as `cp.async.ca.shared.global`
/// writes shared memory and reads global; one in none, a generic address, needs PTX 2.0
/// besides. `~round`, `~half` and `~cmp` say what leaving an element out leaves unsaid, and
/// `~sync` that it is `.sync`, which PTX deprecated leaving out.
///
/// After ` : ` are the operands. One is a type, `T` or `u32`, with `=` before it for one the
/// instruction writes, `%` for one that must be a variable, `^` for registers taken together
/// among which values known now may be only beside a variable, `_` for one `_` may stand
/// for, `!` for one it may read inverted where it is a predicate, `-` for one it may negate,
/// `$` for one a special register may be, `~` for one that takes no `f16x2` for an integer,
/// which ptxas 13.5 takes for most, and of bits, a variable of bits alone, as a `b16` and not a
/// `u16`, and `&` for memory the kernel declares, which stands
/// for its address; `=_` alone is a result it gives back to `_` alone, which `mbarrier.arrive` does of another
/// CTA's mbarrier; and after it `*2` for so many taken together, `u32+T*3` for four
/// of which the first is a `u32` that takes no `f16x2`, and `~` is of the other three, `u32$+T*3` four of which
/// the first alone may be a special register,
/// `*v` for as many as `.v2` or `.v4` say, of which `_`
/// stands, and a special register is, only a register of a vector, and `{.bh}` for one that
/// may be a part of a variable, as a video instruction selects it: `.bh` a byte or a half,
/// `r.b0` or `r.h1`; `.hxy` two of the halves of two sources together, `r.h32`, and `.bxyzw`
/// four of their bytes, `r.b7654`; `.hmask` the halves of a result it writes, `r.h10`, and
/// `.bmask` its bytes, `r.b310`. `a|b` is two written at once, and `a[|b]` one or two.
/// `u32[0,15]` is one from 0 to 15, if it is one known now, `u32/32` a multiple of 32, and
/// `u32[0,1024]/32` both; `u32&0x1f1f` is one with no bits but those of 0x1f1f. `f32(0,1]`
/// is a fraction, more than 0 and at most 1, and `f32(0,1]/16` one of sixteenths. `[R]`, `[W]`
/// and `[X]` are memory read, written, or both, `[X:shared]` in shared memory whatever the name says, and `[%u64,T*2]` a texture or a surface by
/// its handle, or a tensor by the address of its tensor-map, in brackets with the coordinates in it; `lab` is a label, `labs` labels
/// taken together, `fn` a function of the module or a kernel, whose address it takes, and
/// `lanes` a mask of lanes, a `u32` from 1, whose bits are the lanes of a warp that take part;
/// `#` is an integer known now, `#8` one of 8 bits, `#=4|8|16` one of those, and `#^23` a
/// power of two to 2^23. `{w}` before an operand has it only with the word `w`, `@4.3` after
/// it is what it needs where it is there, and `?` lets it be left out; `$m`, of no type, is
/// the operands a line `$m : ..` stands for.
/// Last, `+wide` lets a register outside brackets be wider than the instruction's type, as
/// `ld`, `st` and `cvt` do; `+vec` holds a vector to 128 bits, or to 256 of `ld` and `st` in
/// global memory on sm_100 and newer; `+cvt` holds a conversion to PTX's rules for rounding
/// and saturating, and gives `.ftz` the version it needs there;
/// `+b128sys` gives `.sys` with `.b128` the version it needs; `+neg` negates the product of
/// the first two operands it may negate, as negating one of them does, or the third, not
/// both, as `vmad`; `+tex` has a texture return four, `.v4`, but two of `.f16x2`, `.v2`; and
/// `+addr32` lets an address in a state space of 64-bit addresses be in a 32-bit variable,
/// which the GPU extends with zeros, as PTX's ISA says of addresses, where ptxas takes it;
/// and `+params=mask,cnt:has1` names the parameters of the function that ptxas 13.5 makes of the
/// instruction, which a kernel or a function of the module may not be named: `cnt` only where
/// operand 1 is there, `arg0:var0` where operand 0 is a variable, `x:no-aligned` where the
/// name has no `.aligned`, and `x:with-row.col` where it has `.row.col`.
pub const TABLE: &str = r#"
$int = (.u16|.u32|.u64|.s16|.s32|.s64)
$bits = (.b16|.b32|.b64)
$num = (.b16|.b32|.b64|.u16|.u32|.u64|.s16|.s32|.s64|.f32|.f64)
$rnd = (.rn|.rz|.rm|.rp)~round
$cmpb = (.eq|.ne)~cmp
$cmps = (.lt|.eq|.ne|.le|.gt|.ge)~cmp
$cmpu = (.lt|.eq|.ne|.le|.gt|.ge|.lo|.ls|.hi|.hs)~cmp
$cmpf = (.lt|.eq|.ne|.le|.gt|.ge|.equ|.neu|.ltu|.leu|.gtu|.geu|.num|.nan)~cmp
$bool = (.and|.or|.xor)
$cc = (.u32|.s32|.u64@4.3|.s64@4.3)
$space = (.const@3.1|.global|.local|.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90|.param@7.7@sm70|.param::entry@8.3@sm70)
$ldss = (.const|.local|.param|.param::entry@8.3|.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90)
$shared = (.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90)
$cop = {.ca@2.0|.cg@2.0|.cs@2.0|.lu@2.0|.cv@2.0}
$scop = {.wb@2.0|.cg@2.0|.cs@2.0|.wt@2.0}
$l1 = {.L1::evict_normal@7.4@sm70|.L1::evict_unchanged@7.4@sm70|.L1::evict_first@7.4@sm70|.L1::evict_last@7.4@sm70|.L1::no_allocate@7.4@sm70}
$hint = {.L2::cache_hint@7.4@sm80}
$size = {.L2::64B@7.4@sm75|.L2::128B@7.4@sm75|.L2::256B@7.4@sm80}
$vec = {.v2|.v4}
# The ISA has `.v8` of 32 bits alone, 256 at once, which `ptxas` takes from sm_100 on, in global memory: the vector
# check says so. `ptxas` 13.5 takes `.v8` of 8 and 16 bits too, of any version and on any GPU, which the ISA has none
# of, and crashes on some loads of them, as a kernel that loads eight halves into registers it reads no more: kernite
# takes none.
$vec8 = {.v2|.v4|.v8}
$l2 = {.L2::evict_normal@8.8@sm100|.L2::evict_first@8.8@sm100|.L2::evict_last@8.8@sm100}
$ty = (.b8|.b16|.b32|.b64|.b128@8.3@sm70|.u8|.u16|.u32|.u64|.s8|.s16|.s32|.s64|.f32|.f64)
$ty64 = (.b8|.b16|.b32|.b64|.u8|.u16|.u32|.u64|.s8|.s16|.s32|.s64|.f32|.f64)
$scope = (.cta|.cluster@7.8@sm90|.gpu|.sys)
$sem = {.relaxed@6.0@sm70|.acquire@6.0@sm70|.release@6.0@sm70|.acq_rel@6.0@sm70}
$rsem = {.relaxed@6.0@sm70|.release@6.0@sm70}
$ascope = {.cta@5.0@sm60|.cluster@7.8@sm90|.gpu@5.0@sm60|.sys@5.0@sm60}
$cvty = (.u8|.u16|.u32|.u64|.s8|.s16|.s32|.s64|.f16|.f32|.f64)
$cvti = (.u8|.u16|.u32|.u64|.s8|.s16|.s32|.s64)
$cvtf = (.f16|.f32|.f64)
$cvtr = {.rni|.rzi|.rmi|.rpi|.rn|.rz|.rm|.rp}{.ftz@1.4}{.sat}
$prio = (.L2::evict_last|.L2::evict_normal|.L2::evict_first|.L2::evict_unchanged)
$prio2 = {.L2::evict_first|.L2::evict_unchanged}
$cta = {.cta@7.8}
$shfl = (.up|.down|.bfly|.idx)
$gsh = {.global|.shared|.shared::cta@7.8}
$fshape = (.m16n16k16|.m8n32k16|.m32n8k16)
$lay = (.row|.col)
$vty = (.u32|.s32)(.u32|.s32)(.u32|.s32)
$vop = (.add|.min|.max)
$bty = (.b8|.b16|.b32|.b64)
$sucop = {.ca|.cg|.cs|.cv}
$arel = {.release.cta@8.0|.release.cluster@8.0@sm90|.relaxed.cta@8.6@sm90|.relaxed.cluster@8.6@sm90}
$await = {.acquire.cta@8.0|.acquire.cluster@8.0@sm90|.relaxed.cta@8.6@sm90|.relaxed.cluster@8.6@sm90}
$rbulk = {.relaxed.cta@9.3|.relaxed.cluster@9.3|.relaxed.gpu@9.3|.relaxed.sys@9.3}
$f8 = (.e4m3|.e5m2)
$f8x2 = (.e4m3x2|.e5m2x2)
$f6x2 = (.e2m3x2|.e3m2x2)
$f864 = (.e4m3|.e5m2|.e3m2|.e2m3|.e2m1)
$f64 = (.e3m2|.e2m3|.e2m1)
$clamp = (.trap|.clamp|.zero)
$tdt = (.u32|.s32|.f16@4.2@sm53|.f32|.f16x2@4.2@sm53)
$texd : {v4}=_T*4[|=pred@7.1@sm60], {v2}=T*2[|=pred@7.1@sm60]
$bytes : =T{.bmask}, %U{.bxyzw}, %V{.bxyzw}
$mmld = {.weak|.relaxed.cta|.relaxed.cluster|.relaxed.gpu|.relaxed.sys|.acquire.cta|.acquire.cluster|.acquire.gpu|.acquire.sys}
$mmst = {.weak|.relaxed.cta|.relaxed.cluster|.relaxed.gpu|.relaxed.sys|.release.cta|.release.cluster|.release.gpu|.release.sys}
$mmred = {.relaxed.cta|.relaxed.cluster|.relaxed.gpu|.relaxed.sys|.release.cta|.release.cluster|.release.gpu|.release.sys}

# Integers.
add$int : =T, T, T @1.0
add.sat.s32 : =T, T, T @1.0
sub$int : =T, T, T @1.0
sub.sat.s32 : =T, T, T @1.0
mul(.hi|.lo)~half$int : =T, T, T @1.0
mul.wide~half.u16 : =u32, T, T @1.0
mul.wide~half.u32 : =u64, T, T @1.0
mul.wide~half.s16 : =s32, T, T @1.0
mul.wide~half.s32 : =s64, T, T @1.0
mad(.hi|.lo)~half$int : =T, T, T, T @1.0
mad.hi.sat.s32 : =T, T, T, T @1.0
mad.wide~half.u16 : =u32, T, T, u32 @1.0
mad.wide~half.u32 : =u64, T, T, u64 @1.0
mad.wide~half.s16 : =s32, T, T, s32 @1.0
mad.wide~half.s32 : =s64, T, T, s64 @1.0
clmad(.hi|.lo).u64 : =T, T, T, T @9.3 @sm80
# `mul24` and `mad24` multiply the low 24 bits of `a` and `b`, as the ISA has it: ptxas 13.5
# takes more known now, and keeps those bits, so that 2^24 + 1 is 1, and 2^23 is -2^23 in an
# `s32`.
mul24(.hi|.lo).u32 : =T, T[0,16777215], T[0,16777215] @1.0
mul24(.hi|.lo).s32 : =T, T[-8388608,8388607], T[-8388608,8388607] @1.0
mad24(.hi|.lo).u32 : =T, T[0,16777215], T[0,16777215], T @1.0
mad24(.hi|.lo).s32 : =T, T[-8388608,8388607], T[-8388608,8388607], T @1.0
mad24.hi.sat.s32 : =T, T[-8388608,8388607], T[-8388608,8388607], T @1.0
sad$int : =T, T, T, T @1.0
div$int : =T, T, T @1.0
rem$int : =T, T, T @1.0
abs(.s16|.s32|.s64) : =T, T @1.0
neg(.s16|.s32|.s64) : =T, T @1.0
min$int : =T, T, T @1.0
max$int : =T, T, T @1.0
min.relu.s32 : =T, T, T @8.0 @sm90
max.relu.s32 : =T, T, T @8.0 @sm90
# Integers packed in a `b32`, two of 16 bits, or four of 8: ptxas takes their operands as variables of bits alone.
add(.u16x2|.s16x2) : =~b32, %~b32, %~b32 @8.0 @sm90
min.u16x2 : =~b32, %~b32, %~b32 @8.0 @sm90
min{.relu}.s16x2 : =~b32, %~b32, %~b32 @8.0 @sm90
max.u16x2 : =~b32, %~b32, %~b32 @8.0 @sm90
max{.relu}.s16x2 : =~b32, %~b32, %~b32 @8.0 @sm90
add.sat(.u16x2|.s16x2) : =~b32, %~b32, %~b32 @9.2 @sm107f+120f
add.sat.u32 : =T, T, T @9.2 @sm107f+120f
add{.sat}(.u8x4|.s8x4) : =~b32, %~b32, %~b32 @9.2 @sm107f+120f
min.u8x4 : =~b32, %~b32, %~b32 @9.2 @sm107f+120f
min{.relu}.s8x4 : =~b32, %~b32, %~b32 @9.2 @sm107f+120f
max.u8x4 : =~b32, %~b32, %~b32 @9.2 @sm107f+120f
max{.relu}.s8x4 : =~b32, %~b32, %~b32 @9.2 @sm107f+120f
popc(.b32|.b64) : =~u32, T @2.0
clz(.b32|.b64) : =~u32, T @2.0
bfind{.shiftamt}(.u32|.u64|.s32|.s64) : =~u32, T @2.0
# `fns` finds from a bit 0 to 31, as the ISA has it, which leaves it undefined past them, where
# ptxas 13.5 finds none. `bfe` and `bfi` take a field's start and length 0 to 255, as the ISA
# and ptxas 13.5 have it.
fns.b32 : =T, T, T[0,31], s32 @6.0 @sm30
brev(.b32|.b64) : =T, T @2.0
bfe(.u32|.u64|.s32|.s64) : =T, T, ~u32[0,255], ~u32[0,255] @2.0
bfi(.b32|.b64) : =T, T, T, ~u32[0,255], ~u32[0,255] @2.0
szext(.clamp|.wrap)(.u32|.s32) : =T, T, ~u32 @7.6 @sm70
bmsk(.clamp|.wrap).b32 : =T, ~u32, ~u32 @7.6 @sm70
dp4a.u32.u32 : =~u32, T, U, ~u32 @5.0 @sm61
dp4a.u32.s32 : =~s32, T, U, ~s32 @5.0 @sm61
dp4a.s32.u32 : =~s32, T, U, ~s32 @5.0 @sm61
dp4a.s32.s32 : =~s32, T, U, ~s32 @5.0 @sm61
dp2a(.lo|.hi).u32.u32 : =~u32, T, U, ~u32 @5.0 @sm61
dp2a(.lo|.hi).u32.s32 : =~s32, T, U, ~s32 @5.0 @sm61
dp2a(.lo|.hi).s32.u32 : =~s32, T, U, ~s32 @5.0 @sm61
dp2a(.lo|.hi).s32.s32 : =~s32, T, U, ~s32 @5.0 @sm61
add.cc$cc : =T, T, T @1.2
addc(.u32|.s32|.u64|.s64) : =T, T, T @1.2
addc.cc$cc : =T, T, T @1.2
sub.cc$cc : =T, T, T @1.3
subc(.u32|.s32|.u64|.s64) : =T, T, T @1.3
subc.cc$cc : =T, T, T @1.3
mad(.hi|.lo).cc$cc : =T, T, T, T @3.0
madc(.hi|.lo)(.u32|.s32|.u64|.s64) : =T, T, T, T @3.0
madc(.hi|.lo).cc$cc : =T, T, T, T @3.0

# Floats.
testp(.finite|.infinite|.number|.notanumber|.normal|.subnormal)(.f32|.f64) : =pred, T @2.0
copysign(.f32|.f64) : =T, T, T @2.0
add(.rn|.rz|.rm@2.0|.rp@2.0)~round{.ftz@1.4}{.sat}.f32 : =T, T, T @1.0
add(.rn|.rz|.rm@1.2|.rp@1.2)~round.f64 : =T, T, T @1.0
sub(.rn|.rz|.rm@2.0|.rp@2.0)~round{.ftz@1.4}{.sat}.f32 : =T, T, T @1.0
sub(.rn|.rz|.rm@1.2|.rp@1.2)~round.f64 : =T, T, T @1.0
mul(.rn|.rz|.rm@2.0|.rp@2.0)~round{.ftz@1.4}{.sat}.f32 : =T, T, T @1.0
mul(.rn|.rz|.rm@1.2|.rp@1.2)~round.f64 : =T, T, T @1.0
fma$rnd{.ftz}{.sat}.f32 : =T, T, T, T @2.0
fma$rnd.f64 : =T, T, T, T @1.4
# Two `f32` at once, in the halves of 64 bits, the first in the low half.
add$rnd{.ftz}.f32x2 : =~b64, %~b64, %~b64 @8.6 @sm100
sub$rnd{.ftz}.f32x2 : =~b64, %~b64, %~b64 @8.6 @sm100
mul$rnd{.ftz}.f32x2 : =~b64, %~b64, %~b64 @8.6 @sm100
fma$rnd{.ftz}.f32x2 : =~b64, %~b64, %~b64, %~b64 @8.6 @sm100
mad$rnd{.ftz}{.sat}.f32 : =T, T, T, T @2.0
mad(.rn|.rz|.rm@1.2|.rp@1.2)~round.f64 : =T, T, T, T @1.0
div.approx{.ftz}.f32 : =T, T, T @1.4
div.full{.ftz}.f32 : =T, T, T @1.4
div$rnd{.ftz}.f32 : =T, T, T @2.0
div(.rn|.rz@2.0|.rm@2.0|.rp@2.0)~round.f64 : =T, T, T @1.0
abs{.ftz@1.4}.f32 : =T, T @1.0
abs.f64 : =T, T @1.0
neg{.ftz@1.4}.f32 : =T, T @1.0
neg.f64 : =T, T @1.0
min{.ftz@1.4}{.NaN@7.0@sm80}{.xorsign.abs@7.2@sm86}.f32 : =T, T, T @1.0
min.f64 : =T, T, T @1.0
max{.ftz@1.4}{.NaN@7.0@sm80}{.xorsign.abs@7.2@sm86}.f32 : =T, T, T @1.0
max.f64 : =T, T, T @1.0
rcp.approx{.ftz}.f32 : =T, T @1.4
rcp$rnd{.ftz}.f32 : =T, T @2.0
rcp(.rn|.rz@2.0|.rm@2.0|.rp@2.0)~round.f64 : =T, T @1.4
rcp.approx.ftz.f64 : =T, T @2.1
sqrt.approx{.ftz}.f32 : =T, T @1.4
sqrt$rnd{.ftz}.f32 : =T, T @2.0
sqrt(.rn|.rz@2.0|.rm@2.0|.rp@2.0)~round.f64 : =T, T @1.0
rsqrt.approx{.ftz}.f32 : =T, T @1.4
rsqrt.approx.f64 : =T, T @1.4
rsqrt.approx.ftz.f64 : =T, T @4.0
sin.approx{.ftz}.f32 : =T, T @1.4
cos.approx{.ftz}.f32 : =T, T @1.4
lg2.approx{.ftz}.f32 : =T, T @1.4
ex2.approx{.ftz}.f32 : =T, T @1.4
tanh.approx.f32 : =T, T @7.0 @sm75

# Floats of 16 bits.
add.rn~round{.ftz}{.sat}(.f16|.f16x2) : =T, T, T @4.2 @sm53
sub.rn~round{.ftz}{.sat}(.f16|.f16x2) : =T, T, T @4.2 @sm53
mul.rn~round{.ftz}{.sat}(.f16|.f16x2) : =T, T, T @4.2 @sm53
fma.rn~round{.ftz}{.sat}(.f16|.f16x2) : =T, T, T, T @4.2 @sm53
fma.rn~round{.ftz}.relu(.f16|.f16x2) : =T, T, T, T @7.0 @sm80
fma.rn~round{.relu}(.bf16|.bf16x2) : =T, T, T, T @7.0 @sm80
neg{.ftz}(.f16|.f16x2) : =T, T @6.0 @sm53
neg(.bf16|.bf16x2) : =T, T @7.0 @sm80
abs{.ftz}(.f16|.f16x2) : =T, T @6.5 @sm53
abs(.bf16|.bf16x2) : =T, T @7.0 @sm80
min{.ftz}{.NaN}{.xorsign.abs@7.2@sm86}(.f16|.f16x2) : =T, T, T @7.0 @sm80
min{.NaN}{.xorsign.abs@7.2@sm86}(.bf16|.bf16x2) : =T, T, T @7.0 @sm80
max{.ftz}{.NaN}{.xorsign.abs@7.2@sm86}(.f16|.f16x2) : =T, T, T @7.0 @sm80
max{.NaN}{.xorsign.abs@7.2@sm86}(.bf16|.bf16x2) : =T, T, T @7.0 @sm80
tanh.approx(.f16|.f16x2) : =T, T @7.0 @sm75
ex2.approx(.f16|.f16x2) : =T, T @7.0 @sm75
add.rn~round(.bf16|.bf16x2) : =T, T, T @7.8 @sm90
sub.rn~round(.bf16|.bf16x2) : =T, T, T @7.8 @sm90
mul.rn~round(.bf16|.bf16x2) : =T, T, T @7.8 @sm90
fma.rn~round.oob{.relu}(.f16|.f16x2|.bf16|.bf16x2) : =T, T, T, T @8.1 @sm90
tanh.approx(.bf16|.bf16x2) : =T, T @7.8 @sm90
ex2.approx.ftz(.bf16|.bf16x2) : =T, T @7.8 @sm90

# Comparisons and selection.
setp$cmpb$bits : =_pred[|=_pred], T, T @1.0
setp$cmpb$bool$bits : =_pred[|=_pred], T, T, !pred @1.0
setp$cmpu(.u16|.u32|.u64) : =_pred[|=_pred], T, T @1.0
setp$cmpu$bool(.u16|.u32|.u64) : =_pred[|=_pred], T, T, !pred @1.0
setp$cmps(.s16|.s32|.s64) : =_pred[|=_pred], T, T @1.0
setp$cmps$bool(.s16|.s32|.s64) : =_pred[|=_pred], T, T, !pred @1.0
setp$cmpf{.ftz@1.4}.f32 : =_pred[|=_pred], T, T @1.0
setp$cmpf$bool{.ftz@1.4}.f32 : =_pred[|=_pred], T, T, !pred @1.0
setp$cmpf.f64 : =_pred[|=_pred], T, T @1.0
setp$cmpf$bool.f64 : =_pred[|=_pred], T, T, !pred @1.0
setp$cmpf{.ftz}.f16 : =_pred, T, T @4.2 @sm53
setp$cmpf$bool{.ftz}.f16 : =_pred, T, T, !pred @4.2 @sm53
setp$cmpf{.ftz}.f16x2 : =_pred|=_pred, T, T @4.2 @sm53
setp$cmpf$bool{.ftz}.f16x2 : =_pred|=_pred, T, T, !pred @4.2 @sm53
setp$cmpf.bf16 : =_pred, %T, %T @7.8 @sm90
setp$cmpf$bool.bf16 : =_pred, %T, %T, %!pred @7.8 @sm90
setp$cmpf.bf16x2 : =_pred|=_pred, %T, %T @7.8 @sm90
setp$cmpf$bool.bf16x2 : =_pred|=_pred, %T, %T, %!pred @7.8 @sm90
set$cmpb(.u32|.s32|.f32)$bits : =T, U, U @1.0
set$cmpb$bool(.u32|.s32|.f32)$bits : =T, U, U, !pred @1.0
set$cmpu(.u32|.s32|.f32)(.u16|.u32|.u64) : =T, U, U @1.0
set$cmpu$bool(.u32|.s32|.f32)(.u16|.u32|.u64) : =T, U, U, !pred @1.0
set$cmps(.u32|.s32|.f32)(.s16|.s32|.s64) : =T, U, U @1.0
set$cmps$bool(.u32|.s32|.f32)(.s16|.s32|.s64) : =T, U, U, !pred @1.0
set$cmpf{.ftz@1.4}(.u32|.s32|.f32).f32 : =T, U, U @1.0
set$cmpf$bool{.ftz@1.4}(.u32|.s32|.f32).f32 : =T, U, U, !pred @1.0
set$cmpf(.u32|.s32|.f32).f64 : =T, U, U @1.0
set$cmpf$bool(.u32|.s32|.f32).f64 : =T, U, U, !pred @1.0
set$cmpb.f16$bits : =T, U, U @4.2 @sm53
set$cmpb$bool.f16$bits : =T, U, U, !pred @4.2 @sm53
set$cmpu.f16(.u16|.u32|.u64) : =T, U, U @4.2 @sm53
set$cmpu$bool.f16(.u16|.u32|.u64) : =T, U, U, !pred @4.2 @sm53
set$cmps.f16(.s16|.s32|.s64) : =T, U, U @4.2 @sm53
set$cmps$bool.f16(.s16|.s32|.s64) : =T, U, U, !pred @4.2 @sm53
set$cmpf{.ftz}.f16(.f16|.f32) : =T, U, U @4.2 @sm53
set$cmpf$bool{.ftz}.f16(.f16|.f32) : =T, U, U, !pred @4.2 @sm53
set$cmpf.f16.f64 : =T, U, U @4.2 @sm53
set$cmpf$bool.f16.f64 : =T, U, U, !pred @4.2 @sm53
set$cmpf{.ftz}(.u16|.s16|.u32|.s32).f16 : =T, U, U @6.5 @sm53
set$cmpf$bool{.ftz}(.u16|.s16|.u32|.s32).f16 : =T, U, U, !pred @6.5 @sm53
set$cmpf{.ftz}(.f16x2|.u32@6.5|.s32@6.5).f16x2 : =T, U, U @4.2 @sm53
set$cmpf$bool{.ftz}(.f16x2|.u32@6.5|.s32@6.5).f16x2 : =T, U, U, !pred @4.2 @sm53
set$cmpb.bf16$bits : =T, U, U @7.8 @sm90
set$cmpb$bool.bf16$bits : =T, U, U, %!pred @7.8 @sm90
set$cmpu.bf16(.u16|.u32|.u64) : =T, U, U @7.8 @sm90
set$cmpu$bool.bf16(.u16|.u32|.u64) : =T, U, U, %!pred @7.8 @sm90
set$cmps.bf16(.s16|.s32|.s64) : =T, U, U @7.8 @sm90
set$cmps$bool.bf16(.s16|.s32|.s64) : =T, U, U, %!pred @7.8 @sm90
set$cmpf.bf16(.f16|.bf16|.f32|.f64) : =T, %U, %U @7.8 @sm90
set$cmpf$bool.bf16(.f16|.bf16|.f32|.f64) : =T, %U, %U, %!pred @7.8 @sm90
set$cmpf(.u16|.s16|.u32|.s32).bf16 : =T, %U, %U @7.8 @sm90
set$cmpf$bool(.u16|.s16|.u32|.s32).bf16 : =T, %U, %U, %!pred @7.8 @sm90
set$cmpf(.bf16x2|.u32|.s32).bf16x2 : =T, %U, %U @7.8 @sm90
set$cmpf$bool(.bf16x2|.u32|.s32).bf16x2 : =T, %U, %U, %!pred @7.8 @sm90
selp$num : =T, T, T, !pred @1.0
slct$num.s32 : =T, T, T, U @1.0
slct{.ftz@1.4}$num.f32 : =T, T, T, U @1.0

# Logic and shifts. `lop3`'s table is of 8 bits, 0 to 255, as the ISA has it: ptxas 13.5
# takes any, and keeps its low 8 bits.
and(.pred|.b16|.b32|.b64) : =T, !T, !T @1.0
or(.pred|.b16|.b32|.b64) : =T, !T, !T @1.0
xor(.pred|.b16|.b32|.b64) : =T, !T, !T @1.0
not(.pred|.b16|.b32|.b64) : =T, !T @1.0
cnot$bits : =T, T @1.0
lop3.b32 : =_T, T, T, T, #8 @4.3 @sm50
lop3(.or|.and).b32 : =_T|=pred, T, T, T, #8, !pred @8.2 @sm70
shf(.l|.r)(.clamp|.wrap).b32 : =T, T, T, ~u32 @3.1 @sm32
shl$bits : =T, T, ~u32 @1.0
shr(.b16|.b32|.b64|.u16|.u32|.u64|.s16|.s32|.s64) : =T, T, ~u32 @1.0

# Video: arithmetic on bytes and halves of 32-bit variables. A source may be a part of one,
# `a.b0`, which it extends as its type says. A scalar one works the last operand in, `.add`,
# or writes a part of its result, `d.h1`, and the rest from the last operand; or all of it,
# `d`, and reads the last operand for nothing, as PTX's ISA has it, where ptxas 13.5 takes
# `d.b01` too, and writes all of `d`. A SIMD one selects what it works on from the halves or
# bytes of its two sources together, `a.h32` being two of the second, and adds the last
# operand, `.add`, or writes those of its result that `d.h1` says and the rest from the
# last; and takes no value known now.
vadd$vty{.sat} : =T, U{.bh}, V{.bh} @2.0
vadd$vty{.sat}$vop : =T, U{.bh}, V{.bh}, T @2.0
vadd$vty{.sat} : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vsub$vty{.sat} : =T, U{.bh}, V{.bh} @2.0
vsub$vty{.sat}$vop : =T, U{.bh}, V{.bh}, T @2.0
vsub$vty{.sat} : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vabsdiff$vty{.sat} : =T, U{.bh}, V{.bh} @2.0
vabsdiff$vty{.sat}$vop : =T, U{.bh}, V{.bh}, T @2.0
vabsdiff$vty{.sat} : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vmin$vty{.sat} : =T, U{.bh}, V{.bh} @2.0
vmin$vty{.sat}$vop : =T, U{.bh}, V{.bh}, T @2.0
vmin$vty{.sat} : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vmax$vty{.sat} : =T, U{.bh}, V{.bh} @2.0
vmax$vty{.sat}$vop : =T, U{.bh}, V{.bh}, T @2.0
vmax$vty{.sat} : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vshl(.u32|.s32)(.u32|.s32).u32{.sat}(.clamp|.wrap) : =T, U{.bh}, V{.bh} @2.0
vshl(.u32|.s32)(.u32|.s32).u32{.sat}(.clamp|.wrap)$vop : =T, U{.bh}, V{.bh}, T @2.0
vshl(.u32|.s32)(.u32|.s32).u32{.sat}(.clamp|.wrap) : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vshr(.u32|.s32)(.u32|.s32).u32{.sat}(.clamp|.wrap) : =T, U{.bh}, V{.bh} @2.0
vshr(.u32|.s32)(.u32|.s32).u32{.sat}(.clamp|.wrap)$vop : =T, U{.bh}, V{.bh}, T @2.0
vshr(.u32|.s32)(.u32|.s32).u32{.sat}(.clamp|.wrap) : =T{.bh}, U{.bh}, V{.bh}, T @2.0
vmad$vty{.sat}{.shr7|.shr15} : =T, -U{.bh}, -V{.bh}, -T @2.0 +neg
vmad$vty.po{.sat}{.shr7|.shr15} : =T, U{.bh}, V{.bh}, T @2.0
vset(.u32|.s32)(.u32|.s32)$cmps : =~u32, T{.bh}, U{.bh} @2.0
vset(.u32|.s32)(.u32|.s32)$cmps$vop : =~u32, T{.bh}, U{.bh}, ~u32 @2.0
vset(.u32|.s32)(.u32|.s32)$cmps : =~u32{.bh}, T{.bh}, U{.bh}, ~u32 @2.0
vadd2$vty{.sat|.add} : =T{.hmask}, %U{.hxy}, %V{.hxy}, %T @3.0 @sm30
vsub2$vty{.sat|.add} : =T{.hmask}, %U{.hxy}, %V{.hxy}, %T @3.0 @sm30
vavrg2$vty{.sat|.add} : =T{.hmask}, %U{.hxy}, %V{.hxy}, %T @3.0 @sm30
vabsdiff2$vty{.sat|.add} : =T{.hmask}, %U{.hxy}, %V{.hxy}, %T @3.0 @sm30
vmin2$vty{.sat|.add} : =T{.hmask}, %U{.hxy}, %V{.hxy}, %T @3.0 @sm30
vmax2$vty{.sat|.add} : =T{.hmask}, %U{.hxy}, %V{.hxy}, %T @3.0 @sm30
vset2(.u32|.s32)(.u32|.s32)$cmps{.add} : =~u32{.hmask}, %T{.hxy}, %U{.hxy}, %~u32 @3.0 @sm30
# ptxas 13.5 makes `dp4a` of `vadd4.u32.u32.u32.add` and `vsub4.u32.u32.u32.add`, which takes no `f16x2` for the
# last operand: `vadd4.u32.u32.u32.add %r1, %r2, %r3, %h1;` is "Arguments mismatch for instruction 'dp4a'". The
# other names of the two take one.
vadd4$vty{.sat} : $bytes, %T @3.0 @sm30
vadd4.u32.u32.u32.add : $bytes, ~%T @3.0 @sm30
vadd4.s32(.u32|.s32)(.u32|.s32).add : $bytes, %T @3.0 @sm30
vadd4.u32.s32(.u32|.s32).add : $bytes, %T @3.0 @sm30
vadd4.u32.u32.s32.add : $bytes, %T @3.0 @sm30
vsub4$vty{.sat} : $bytes, %T @3.0 @sm30
vsub4.u32.u32.u32.add : $bytes, ~%T @3.0 @sm30
vsub4.s32(.u32|.s32)(.u32|.s32).add : $bytes, %T @3.0 @sm30
vsub4.u32.s32(.u32|.s32).add : $bytes, %T @3.0 @sm30
vsub4.u32.u32.s32.add : $bytes, %T @3.0 @sm30
vavrg4$vty{.sat|.add} : $bytes, %T @3.0 @sm30
vabsdiff4$vty{.sat|.add} : $bytes, %T @3.0 @sm30
vmin4$vty{.sat|.add} : $bytes, %T @3.0 @sm30
vmax4$vty{.sat|.add} : $bytes, %T @3.0 @sm30
vset4(.u32|.s32)(.u32|.s32)$cmps{.add} : =~u32{.bmask}, %T{.bxyzw}, %U{.bxyzw}, %~u32 @3.0 @sm30

# Moving data, and converting it. `mov` packs no `_`, as the ISA has it, where ptxas 13.5
# takes one and packs zeros: `mov.b32 d, {_, h}`.
mov(.pred|.b16|.b32|.b64|.u16|.u32|.u64|.s16|.s32|.s64) : =T, !$T @1.0
# ptxas 13.5 refuses a special register in a `mov` of a float, of the float's size or not: "Special register argument
# not allowed for instruction 'mov'", or "Arguments mismatch" where the sizes differ, but for `gridid` in a `mov.f32`.
mov(.f32|.f64) : =T, !T @1.0
# A variable's address, which the ISA puts in a `u32` or a `u64`, and ptxas 13.5 in a `b` or
# an `s` type of their sizes as well, as the same bits.
mov(.u32|.u64|.b32|.b64|.s32|.s64) : =T, &T @1.0
mov(.u32|.u64|.b32|.b64) : =T, fn @2.1
mov.b128 : =T, T @8.3 @sm70
mov.b16 : =T, b8*2 @1.0
mov.b32 : =T, b16*2 @1.0
mov.b32 : =T, b8*4 @1.0
mov.b64 : =T, $b32*2 @1.0
mov.b64 : =T, b16*4 @1.0
mov.b128 : =T, $b64*2 @8.3 @sm70
mov.b128 : =T, $b32*4 @8.3 @sm70
mov.b16 : =_b8*2, T @1.0
mov.b32 : =_b16*2, $T @1.0
mov.b32 : =_b8*4, $T @1.0
mov.b64 : =_b32*2, $T @1.0
mov.b64 : =_b16*4, $T @1.0
mov.b128 : =_b64*2, %T @8.3 @sm70
mov.b128 : =_b32*4, %T @8.3 @sm70
# `shfl` reads a lane in the low 5 bits of `b`, and a clamp and a segment mask in the bits
# 0x1f1f of `c`; `prmt` its selector in the low 16 bits of `c`, or, with a mode, the low 2;
# as the ISA has it: ptxas 13.5 takes more known now, and the GPU reads no more. As
# `vote.sync`'s below, `shfl.sync`'s mask of lanes is its last operand, `lanes`. PTX deprecated
# `shfl` and `vote` without `.sync` in 6.0, and ptxas 13.5 refuses them for `sm_70` and newer from
# 6.4: kernite has no form of them, and `~sync` says why.
# ptxas 13.5, and the driver's own compiler, that of CUDA 13.5, make a function of their own of `shfl.sync`,
# `vote.sync`, `match.any.sync`, `match.all.sync` and `bar.warp.sync`, of some `barrier` and of some `mma`, and call it.
# Its parameters have names, which `+params=` lists, and they crash, a segfault, on a module that has a kernel or a
# function of one of them, where the order of the kernels is such, as `clashes` in `entry.rs` says:
# `.visible .entry mask() { bar.warp.sync 0xffffffff; ret; } .visible .entry b() { ret; }` for `sm_86`. kernite refuses
# the module there.
shfl.sync~sync$shfl.b32 : =T[|=_pred], T, u32[0,31], u32&0x1f1f, lanes @6.0 @sm30 +params=arg0,arg1,arg2,mask
prmt.b32 : =T, T, T, T[0,65535] @2.0
prmt.b32(.f4e|.b4e|.rc8|.ecl|.ecr|.rc16) : =T, T, T, T[0,3] @2.0
ld{.weak@6.0@sm70}{.global}$cop$hint$size$vec8$ty : =_T*v, [R], {L2::cache_hint}b64 @1.0 +wide +vec
ld{.weak@6.0@sm70}{.global}$l1$l2$hint$size$vec8$ty : =_T*v, [R], {L2::cache_hint}b64 @1.0 +wide +vec
ld{.weak@6.0@sm70}$ldss$cop$vec$ty : =_T*v, [R] @1.0 +wide +vec
ld.volatile{.global}$size$vec8$ty : =_T*v, [R] @1.1 +wide +vec
ld.volatile(.local@9.1|.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90)$vec$ty : =_T*v, [R] @1.1 +wide +vec
ld(.relaxed|.acquire)$scope{.global}$l1$l2$hint$size$vec8$ty : =_T*v, [R], {L2::cache_hint}b64 @6.0 @sm70 +wide +vec +b128sys
ld(.relaxed|.acquire)$scope$shared$vec$ty : =_T*v, [R] @6.0 @sm70 +wide +vec +b128sys
ld.mmio.relaxed.sys{.global}$ty64 : =T, [R] @8.2 @sm70 +wide
ld.mmio.acquire.sys{.global}$ty64 : =T, [R] @9.3 @sm70 +wide
ld.global{.ca|.cg|.cs}.nc$hint$size$vec8$ty : =_T*v, [R], {L2::cache_hint}b64 @3.1 @sm32 +wide +vec
ld.global.nc$l1$l2$hint$size$vec8$ty : =_T*v, [R], {L2::cache_hint}b64 @3.1 @sm32 +wide +vec
ldu{.global}$vec$ty : =_T*v, [R] @2.0 +wide +vec
# A load by the read-only proxy, of memory no write reaches while the kernel runs.
ld{.global}$ty64.proxy::readonly : =T, [R] @9.4 @sm90 +wide
# ptxas 13.5 and the driver's own compiler, that of CUDA 13.5, crash, a segfault, rather than refusing a variable of an
# integer type, or of bits, before an integer known now in a vector of floats: `st.global.v2.f32 [%x], {%i, 1};` with
# `%i` a `u32`, in a module of PTX 9.5 for `sm_86`. They crash on `{%j, 1}` of an `s32`, `{%b, 1}` of a `b32`,
# `st.global.v4.f32 [%x], {%i, %i, %i, 1};`, `st.global.v2.f64 [%x], {%u, 1};` of a `u64`, and `st.shared` and `st` with
# no state space too. Both take `{1, %i}` and `{%i, %i}`; ptxas refuses `{%f, 1}`, `{1, 1}` and `{%i, 0f3F800000}`.
# kernite never writes it: it refuses an integer variable in a vector of floats, and writes a value known now there as a
# float, `0f3F800000`, which both take beside a `b32`.
st{.weak@6.0@sm70}{.global}$scop$hint$vec8$ty : [W], $T*v, {L2::cache_hint}b64 @1.0 +wide +vec
st{.weak@6.0@sm70}{.global}$l1$l2$hint$vec8$ty : [W], $T*v, {L2::cache_hint}b64 @1.0 +wide +vec
st{.weak@6.0@sm70}(.local|.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90)$scop$vec$ty : [W], $T*v @1.0 +wide +vec
st.volatile{.global|.local@9.1|.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90}$vec8$ty : [W], $T*v @1.1 +wide +vec
st(.relaxed|.release)$scope{.global}$l1$l2$hint$vec8$ty : [W], $T*v, {L2::cache_hint}b64 @6.0 @sm70 +wide +vec +b128sys
st(.relaxed|.release)$scope$shared$vec$ty : [W], $T*v @6.0 @sm70 +wide +vec +b128sys
st.mmio.relaxed.sys{.global}$ty64 : [W], T @8.2 @sm70 +wide
st.mmio.release.sys{.global}$ty64 : [W], T @9.3 @sm70 +wide
# Stores that go on while the thread does: into the shared memory of a CTA of the cluster, counting their bytes at
# its mbarrier at the last address; and into global memory, as a release.
st.async{.weak}{.shared::cluster}.mbarrier::complete_tx::bytes{.v2|.v4}(.b32|.u32|.s32|.f32) : [W], T*v, [X] @8.1 @sm90
st.async{.weak}{.shared::cluster}.mbarrier::complete_tx::bytes{.v2}(.b64|.u64|.s64|.f64) : [W], T*v, [X] @8.1 @sm90
st.async{.weak}{.shared::cluster}.mbarrier::complete_tx::bytes.b128 : [W], T, [X] @9.2 @sm90
st.async.release(.gpu|.sys){.global}(.b16|.b32|.b64|.u16|.u32|.u64|.s16|.s32|.s64|.f32|.f64) : [W], T @8.7 @sm100
st.async.mmio.release.sys{.global}(.b16|.b32|.b64|.u16|.u32|.u64|.s16|.s32|.s64|.f32|.f64) : [W], T @8.7 @sm100
# Zeros to `size` bytes of shared memory, a multiple of 8, from a generic address that is a multiple of 8. ptxas 13.5
# takes `.shared::cta` too, but not of a variable's address: `st.bulk.shared::cta [s+8], 64, 0` is "Argument 1 of
# instruction 'add': must be register".
st.bulk{.weak} : [W], u64[0,16777216]/8, #=0 @8.6 @sm100
prefetch{.global|.local}(.L1|.L2) : [R] @2.0
prefetch.global(.L2::evict_last|.L2::evict_normal) : [R] @7.4 @sm80
prefetch{.global}.L1::32B.valid_addr : [R] @9.4 @sm90
prefetch{.const|.param}.tensormap : [R] @8.0 @sm90
prefetchu.L1 : [R] @2.0
applypriority{.global}.L2::evict_normal : [R], #=128 @7.4 @sm80
discard{.global}.L2 : [W], #=128 @7.4 @sm80
# A policy's primary size is part of its total, as the ISA has it, and ptxas 13.5 refuses more
# known now; its fraction is of sixteenths, as ptxas 13.5 rounds any up to a sixteenth.
createpolicy.range{.global}$prio$prio2.b64 : =T, [R], ~u32, ~u32 @7.4 @sm80 +addr32
createpolicy.fractional$prio$prio2.b64 : =T, f32(0,1]/16? @7.4 @sm80
createpolicy.cvt.L2.b64 : =T, b64 @7.4 @sm80
isspacep$space : =pred, u64 @2.0
isspacep$space : =pred, %~u32 @2.0
cvta$space.u64 : =T, T @2.0
cvta(.const@3.1|.global|.local|.shared|.shared::cta@7.8|.shared::cluster@7.8@sm90).u64 : =T, &T @2.0
cvta.to$space.u64 : =T, T @2.0
mapa{.shared::cluster}(.u32|.u64) : =T, T, ~u32 @7.8 @sm90
mapa.shared::cluster(.u32|.u64) : =T, &T, ~u32 @7.8 @sm90
getctarank{.shared::cluster}(.u32|.u64) : =~u32, T @7.8 @sm90
getctarank.shared::cluster(.u32|.u64) : =~u32, &T @7.8 @sm90
# ptxas 13.5 takes a special register in a `cvt` of an integer to an integer, and in none to a float or from one,
# whatever its bits, `envreg0`, a `b32`, from an `f32` say: "Special register argument not allowed for instruction
# 'cvt'".
cvt$cvtr$cvti$cvti : =T, $U @1.0 +wide +cvt
cvt$cvtr$cvty$cvtf : =T, U @1.0 +wide +cvt
cvt$cvtr$cvtf$cvti : =T, U @1.0 +wide +cvt
cvt(.rn|.rz)~round{.relu@7.0@sm80}{.satfinite@8.1@sm70}(.f16|.bf16@7.0@sm80).f32 : =T, U @1.0 +wide
cvt(.rn|.rz)~round{.relu}{.satfinite@8.1}(.f16x2|.bf16x2).f32 : =T, U, U @7.0 @sm80 +wide
cvt.rna{.satfinite@8.1}.tf32.f32 : =T, U @7.0 @sm80
cvt{.ftz@7.8@sm90}.f32.bf16 : =T, U @7.1 @sm80
cvt.pack.sat(.u16|.s16).s32 : =u32, s32, s32 @6.5 @sm72 +wide
# A float of 8 bits or fewer is packed two to a `b16`, or for `e2m1` to a `b8`, the second operand's in the high bits,
# and ptxas 13.5 takes a variable of bits alone for one, not a `u16`.
cvt.rn.satfinite{.relu}$f8x2.f32 : =~b16, f32, f32 @8.1 @sm89
cvt.rn.satfinite{.relu}$f8x2.f16x2 : =~b16, %f16x2 @8.1 @sm89
cvt.rn{.relu}.f16x2$f8x2 : =f16x2, %~b16 @8.1 @sm89
cvt.rn.satfinite{.relu}(.e4m3x2|.e5m2x2|.e2m3x2|.e3m2x2).bf16x2 : =~b16, %bf16x2 @9.1 @sm100f+110f+120f
cvt.rn.satfinite{.relu}$f6x2.f16x2 : =~b16, %f16x2 @9.1 @sm100f+110f+120f
cvt.rn.satfinite{.relu}.e2m1x2(.f16x2|.bf16x2) : =~b8, %T @9.1 @sm100f+110f+120f
cvt.rn.satfinite{.relu}.e2m1x2.f32 : =~b8, f32, f32 @8.8 @sm100f+110f+120f
cvt.rn.satfinite{.relu}$f6x2.f32 : =~b16, f32, f32 @8.8 @sm100f+110f+120f
cvt.rn{.relu}.f16x2.e2m1x2 : =f16x2, %~b8 @8.8 @sm100f+110f+120f
cvt.rn{.relu}.f16x2$f6x2 : =f16x2, %~b16 @8.8 @sm100f+110f+120f
cvt.rn{.relu}{.satfinite}.bf16x2(.e4m3x2|.e5m2x2|.e2m3x2|.e3m2x2) : =bf16x2, %~b16 @9.2 @sm100f+110f+120f
cvt.rn{.relu}{.satfinite}.bf16x2.e2m1x2 : =bf16x2, %~b8 @9.2 @sm100f+110f+120f
cvt(.rz|.rp){.satfinite}.ue8m0x2.f32 : =~b16, f32, f32 @8.8 @sm100f+110f+120f
cvt(.rz|.rp){.satfinite}.ue8m0x2.bf16x2 : =~b16, %bf16x2 @8.8 @sm100f+110f+120f
cvt.rn.bf16x2.ue8m0x2 : =bf16x2, %~b16 @8.8 @sm100f+110f+120f
# `cvt.pack` fills the bits above the two it packs with the low bits of `c`, as the ISA has
# it: ptxas 13.5 takes more known now, and keeps no more.
cvt.pack.sat(.u8|.s8).s32.b32 : =u32, s32, s32, b32[0,65535] @6.5 @sm72 +wide
cvt.pack.sat(.u4|.s4).s32.b32 : =u32, s32, s32, b32[0,16777215] @6.5 @sm75 +wide
cvt.pack.sat(.u2|.s2).s32.b32 : =u32, s32, s32, b32[0,268435455] @6.5 @sm75 +wide

# Textures, each by its handle, the `u64` of a CUDA texture object, which holds its sampler
# too, in brackets with the coordinates in it, as for surfaces, though some are floats. A
# texture returns four, but two of `f16x2`; ptxas 13.5 takes `_` for one of four, and not
# of two, saying that `mov` may not discard its result. The level of detail of `.level`, or
# the gradients of `.grad`, follow the brackets, then an offset of each coordinate, and a
# depth to compare with, for `f32` coordinates, which without the offset is a line of its
# own. There are no `.texref` and `.samplerref` variables, and so no sampler apart from its
# texture, nor its `force_unnormalized_coords`. An offset is -8 to 7, as the ISA has it:
# ptxas 13.5 takes any, and keeps its low 4 bits, so that 8 is -8. With float coordinates ptxas 13.5 and the driver's
# own compiler crash on a `u32` before an integer known now too, as they do in the data of `st`, and kernite never
# writes it: `tex.2d.v4.f32.f32 {%r0, %r1, %r2, %r3}, [%s, {%i, 1}];`, and the same of `tld4.r.2d.v4.f32.f32`.
tex{.base}.1d(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*1], $~s32*1[-8,7]@4.3@sm30? @3.1 +tex
tex{.base}.1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*1], $~s32*1[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex{.base}.1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*1], f32@4.3@sm30 @3.1 +tex
tex{.base}.2d(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*2], $~s32*2[-8,7]@4.3@sm30? @3.1 +tex
tex{.base}.2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*2], $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex{.base}.2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*2], f32@4.3@sm30 @3.1 +tex
tex{.base}.a1d(.v4|.v2)$tdt.s32 : $texd, [%u64,$u32+U*1], $~s32*1[-8,7]@4.3@sm30? @3.1 +tex
tex{.base}.a1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*1], $~s32*1[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex{.base}.a1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*1], f32@4.3@sm30 @3.1 +tex
tex{.base}.a2d(.v4|.v2)$tdt.s32 : $texd, [%u64,$u32+U*3], $~s32*2[-8,7]@4.3@sm30? @3.1 +tex
tex{.base}.a2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*3], $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex{.base}.a2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*3], f32@4.3@sm30 @3.1 +tex
tex{.base}.3d(.v4|.v2)$tdt(.s32|.f32) : $texd, [%u64,$U*4], $~s32*4[-8,7]@4.3@sm30? @3.1 +tex
tex{.base}.cube(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*4], f32@4.3@sm30? @3.1 +tex
tex{.base}.acube(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*3], f32@4.3@sm30? @3.1 +tex
tex{.base}.2dms(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*4], $~s32*2[-8,7]@4.3@sm30? @3.2 @sm30 +tex
# ptxas 13.5 checks no type of the first register of `tex.a2dms`, the sample: `tex.a2dms.v4.s32.s32 {%r2, %r3,
# %r4, %r5}, [%rd2, {%p1, %r1, %r1, %r1}];` assembles with a predicate there, and with an `f32` or an `f16x2`,
# and it takes `f32`s for x and y, `{%r1, %r1, %f1, %f1}`. `tex.2dms` refuses each. It looks like a bug of
# ptxas, and kernite takes no `f16x2` in the vector.
tex{.base}.a2dms(.v4|.v2)$tdt.s32 : $texd, [%u64,$~U*4], $~s32*2[-8,7]@4.3@sm30? @3.2 @sm30 +tex
tex.level.1d(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*1], U, $~s32*1[-8,7]@4.3@sm30? @3.1 +tex
tex.level.1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*1], U, $~s32*1[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.level.1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*1], U, f32@4.3@sm30 @3.1 +tex
tex.level.2d(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*2], U, $~s32*2[-8,7]@4.3@sm30? @3.1 +tex
tex.level.2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*2], U, $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.level.2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*2], U, f32@4.3@sm30 @3.1 +tex
tex.level.a1d(.v4|.v2)$tdt.s32 : $texd, [%u64,$u32+U*1], U, $~s32*1[-8,7]@4.3@sm30? @3.1 +tex
tex.level.a1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*1], U, $~s32*1[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.level.a1d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*1], U, f32@4.3@sm30 @3.1 +tex
tex.level.a2d(.v4|.v2)$tdt.s32 : $texd, [%u64,$u32+U*3], U, $~s32*2[-8,7]@4.3@sm30? @3.1 +tex
tex.level.a2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*3], U, $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.level.a2d(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*3], U, f32@4.3@sm30 @3.1 +tex
tex.level.3d(.v4|.v2)$tdt(.s32|.f32) : $texd, [%u64,$U*4], U, $~s32*4[-8,7]@4.3@sm30? @3.1 +tex
tex.level.cube(.v4|.v2)$tdt.f32 : $texd, [%u64,$U*4], U, f32@4.3@sm30? @3.1 +tex
tex.level.acube(.v4|.v2)$tdt.f32 : $texd, [%u64,$u32+U*3], U, f32@4.3@sm30? @3.1 +tex
tex.grad.1d(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*1], f32*1, f32*1, $~s32*1[-8,7]@4.3@sm30? @3.1 +tex
# ptxas 13.5 refuses a special register among the coordinates of `tex.grad` for `sm_90` and newer, "Special register
# argument not allowed for instruction 'mov'", where it compares depth or takes gradients of four, though it takes it
# for older GPUs and in the other forms: `tex.grad.2d.v4.f32.f32 {%a, %b, %c, %d}, [%t, {%tid.x, %f}], {%g, %h}, {%i,
# %j}, {%s, %s}, %k;` say. The driver compiles a module for the GPU it runs on, so kernite refuses it there for every
# GPU.
tex.grad.1d(.v4|.v2)$tdt.f32 : $texd, [%u64,U*1], f32*1, f32*1, $~s32*1[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.grad.1d(.v4|.v2)$tdt.f32 : $texd, [%u64,U*1], f32*1, f32*1, f32@4.3@sm30 @3.1 +tex
tex.grad.2d(.v4|.v2)$tdt.s32 : $texd, [%u64,$U*2], f32*2, f32*2, $~s32*2[-8,7]@4.3@sm30? @3.1 +tex
tex.grad.2d(.v4|.v2)$tdt.f32 : $texd, [%u64,U*2], f32*2, f32*2, $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.grad.2d(.v4|.v2)$tdt.f32 : $texd, [%u64,U*2], f32*2, f32*2, f32@4.3@sm30 @3.1 +tex
tex.grad.a1d(.v4|.v2)$tdt.s32 : $texd, [%u64,$u32+U*1], f32*1, f32*1, $~s32*1[-8,7]@4.3@sm30? @3.1 +tex
tex.grad.a1d(.v4|.v2)$tdt.f32 : $texd, [%u64,u32$+U*1], f32*1, f32*1, $~s32*1[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.grad.a1d(.v4|.v2)$tdt.f32 : $texd, [%u64,u32$+U*1], f32*1, f32*1, f32@4.3@sm30 @3.1 +tex
tex.grad.a2d(.v4|.v2)$tdt.s32 : $texd, [%u64,$u32+U*3], f32*2, f32*2, $~s32*2[-8,7]@4.3@sm30? @3.1 +tex
tex.grad.a2d(.v4|.v2)$tdt.f32 : $texd, [%u64,u32$+U*3], f32*2, f32*2, $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1 +tex
tex.grad.a2d(.v4|.v2)$tdt.f32 : $texd, [%u64,u32$+U*3], f32*2, f32*2, f32@4.3@sm30 @3.1 +tex
tex.grad.3d(.v4|.v2)$tdt(.s32|.f32) : $texd, [%u64,U*4], f32*4, f32*4, $~s32*4[-8,7]@4.3@sm30? @3.1 +tex
tex.grad.cube(.v4|.v2)$tdt.f32 : $texd, [%u64,U*4], f32*4, f32*4, f32@4.3@sm30? @4.3 +tex
tex.grad.acube(.v4|.v2)$tdt.f32 : $texd, [%u64,u32$+U*3], f32*4, f32*4, f32@4.3@sm30? @4.3 +tex
tld4(.r|.g|.b|.a).2d.v4(.u32|.s32|.f32).f32 : =_T*4[|=pred@7.1@sm60], [%u64,$U*2], $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @3.1
tld4(.r|.g|.b|.a).2d.v4(.u32|.s32|.f32).f32 : =_T*4[|=pred@7.1@sm60], [%u64,$U*2], f32@4.3@sm30 @3.1
tld4(.r|.g|.b|.a).a2d.v4(.u32|.s32|.f32).f32 : =_T*4[|=pred@7.1@sm60], [%u64,$u32+U*3], $~s32*2[-8,7]@4.3@sm30?, f32@4.3@sm30? @4.3 @sm30
tld4(.r|.g|.b|.a).a2d.v4(.u32|.s32|.f32).f32 : =_T*4[|=pred@7.1@sm60], [%u64,$u32+U*3], f32@4.3@sm30 @4.3 @sm30
tld4(.r|.g|.b|.a).cube.v4(.u32|.s32|.f32).f32 : =_T*4[|=pred@7.1@sm60], [%u64,$U*4], f32@4.3@sm30? @4.3 @sm30
tld4(.r|.g|.b|.a).acube.v4(.u32|.s32|.f32).f32 : =_T*4[|=pred@7.1@sm60], [%u64,$u32+U*3], f32@4.3@sm30? @4.3 @sm30
txq(.width|.height|.depth|.channel_data_type|.channel_order|.normalized_coords).b32 : =T, [%u64] @3.1
txq(.array_size|.num_mipmap_levels|.num_samples@sm30).b32 : =T, [%u64] @4.1
txq(.filter_mode|.addr_mode_0|.addr_mode_1|.addr_mode_2).b32 : =T, [%u64] @3.1
txq.level(.width|.height|.depth).b32 : =T, [%u64], ~u32 @4.3 @sm30
istypep(.texref|.samplerref|.surfref) : =pred, u64 @4.0 @sm30

# Surfaces, each by its handle, the `u64` of a CUDA surface object, in brackets with the
# coordinates in it: an array's layer first, then four where there would be three, the last
# ignored; the lowest in bytes, but in samples for `sust.p` and `sured.p`. `sured` has no
# `.xor`, on which ptxas 13.5 and the driver's own compiler, that of CUDA 13.5, crash, a
# segfault, rather than refusing it: `sured.b.xor.1d.b32.trap [%rd0, {%r0}], %r1`. `sust.p`
# takes a cache operation, and arrays from 4.1 and `sm_30`, as `sust.b` does, where the ISA has
# neither but ptxas takes both; and a store takes a special register only as one of a
# vector's, where ptxas 13.5 takes it, and none alone.
suld.b.1d$sucop$vec$bty$clamp : =_T*v, [%u64,$~s32*1] @3.1 +wide +vec
suld.b.2d$sucop$vec$bty$clamp : =_T*v, [%u64,$~s32*2] @3.1 +wide +vec
suld.b.3d$sucop$vec$bty$clamp : =_T*v, [%u64,$~s32*4] @3.1 +wide +vec
suld.b.a1d$sucop$vec$bty$clamp : =_T*v, [%u64,$~u32+s32*1] @3.1 +wide +vec
suld.b.a2d$sucop$vec$bty$clamp : =_T*v, [%u64,$~u32+s32*3] @3.1 +wide +vec
sust.b.1d$scop$vec$bty$clamp : [%u64,$~s32*1], $T*v @3.1 +wide +vec
sust.b.2d$scop$vec$bty$clamp : [%u64,$~s32*2], $T*v @3.1 +wide +vec
sust.b.3d$scop$vec$bty$clamp : [%u64,$~s32*4], $T*v @3.1 +wide +vec
sust.b.a1d$scop$vec$bty$clamp : [%u64,$~u32+s32*1], $T*v @3.1 +wide +vec
sust.b.a2d$scop$vec$bty$clamp : [%u64,$~u32+s32*3], $T*v @3.1 +wide +vec
sust.p.1d$scop$vec.b32$clamp : [%u64,$~s32*1], $T*v @3.1 +wide
sust.p.2d$scop$vec.b32$clamp : [%u64,$~s32*2], $T*v @3.1 +wide
sust.p.3d$scop$vec.b32$clamp : [%u64,$~s32*4], $T*v @3.1 +wide
sust.p.a1d$scop$vec.b32$clamp : [%u64,$~u32+s32*1], $T*v @4.1 @sm30 +wide
sust.p.a2d$scop$vec.b32$clamp : [%u64,$~u32+s32*3], $T*v @4.1 @sm30 +wide
sured.b.add.1d(.u32|.s32|.u64)$clamp : [%u64,$~s32*1], T @3.1 +wide
sured.b.add.2d(.u32|.s32|.u64)$clamp : [%u64,$~s32*2], T @3.1 +wide
sured.b.add.3d(.u32|.s32|.u64)$clamp : [%u64,$~s32*4], T @3.1 +wide
sured.b(.min|.max).1d(.u32|.s32|.u64@8.1@sm50|.s64@8.1@sm50)$clamp : [%u64,$~s32*1], T @3.1 +wide
sured.b(.min|.max).2d(.u32|.s32|.u64@8.1@sm50|.s64@8.1@sm50)$clamp : [%u64,$~s32*2], T @3.1 +wide
sured.b(.min|.max).3d(.u32|.s32|.u64@8.1@sm50|.s64@8.1@sm50)$clamp : [%u64,$~s32*4], T @3.1 +wide
sured.b(.and|.or).1d.b32$clamp : [%u64,$~s32*1], T @3.1 +wide
sured.b(.and|.or).2d.b32$clamp : [%u64,$~s32*2], T @3.1 +wide
sured.b(.and|.or).3d.b32$clamp : [%u64,$~s32*4], T @3.1 +wide
sured.p(.add|.min|.max|.and|.or).1d.b32$clamp : [%u64,$~s32*1], T @3.1 +wide
sured.p(.add|.min|.max|.and|.or).2d.b32$clamp : [%u64,$~s32*2], T @3.1 +wide
sured.p(.add|.min|.max|.and|.or).3d.b32$clamp : [%u64,$~s32*4], T @3.1 +wide
sured.p(.min|.max).1d.b64$clamp : [%u64,$~s32*1], T @8.1 @sm50 +wide
sured.p(.min|.max).2d.b64$clamp : [%u64,$~s32*2], T @8.1 @sm50 +wide
sured.p(.min|.max).3d.b64$clamp : [%u64,$~s32*4], T @8.1 @sm50 +wide
suq(.width|.height|.depth|.channel_data_type|.channel_order|.array_size@4.1|.memory_layout@4.2).b32 : =T, [%u64] @3.1

# Control.
bra{.uni} : lab @1.0
# ptxas 13.5 takes no `f16x2` for the index of `brx.idx`, where it takes one for most: `brx.idx %h1, $T0;` is
# "Arguments mismatch for instruction 'brx.idx'".
brx.idx{.uni} : ~u32, labs @6.0 @sm30
ret{.uni} @1.0
exit @1.0

# Barriers, fences and atomics. A barrier's count of threads is a multiple of 32, as the ISA
# has it, to 1024, the most threads a CTA has, past which it would wait for ever: ptxas 13.5
# takes any, and keeps its low 12 bits, so that 4096 is 0, which it reads as every thread.
# ptxas 13.5 makes a function of a `barrier` that has no `.aligned`, where its id is a variable, or it has a count of
# threads, or is a `.red`: of `barrier.sync 0;` it makes none. It makes none of `bar`.
barrier$cta.sync{.aligned} : ~u32[0,15], ~u32[0,1024]/32? @6.0 @sm30 +params=arg0:var0:no-aligned,cnt:has1:no-aligned
barrier$cta.arrive{.aligned} : ~u32[0,15], ~u32[32,1024]/32 @6.0 @sm30 +params=arg0:var0:no-aligned,cnt:no-aligned
barrier$cta.red.popc{.aligned}.u32 : =T, ~u32[0,15], !pred @6.0 @sm30 +params=arg0:no-aligned
barrier$cta.red.popc{.aligned}.u32 : =T, ~u32[0,15], ~u32[0,1024]/32, !pred @6.0 @sm30 +params=arg0:no-aligned,cnt:no-aligned
barrier$cta.red(.and|.or){.aligned}.pred : =T, ~u32[0,15], !pred @6.0 @sm30 +params=arg0:no-aligned
barrier$cta.red(.and|.or){.aligned}.pred : =T, ~u32[0,15], ~u32[0,1024]/32, !pred @6.0 @sm30 +params=arg0:no-aligned,cnt:no-aligned
bar$cta.sync : ~u32[0,15], ~u32[0,1024]/32? @1.0
bar$cta.arrive : ~u32[0,15], ~u32[32,1024]/32 @2.0
bar$cta.red.popc.u32 : =T, ~u32[0,15], !pred @2.0
bar$cta.red.popc.u32 : =T, ~u32[0,15], ~u32[0,1024]/32, !pred @2.0
bar$cta.red(.and|.or).pred : =T, ~u32[0,15], !pred @2.0
bar$cta.red(.and|.or).pred : =T, ~u32[0,15], ~u32[0,1024]/32, !pred @2.0
membar(.cta|.gl|.sys@2.0) @1.4
membar.proxy.alias @7.5 @sm60
fence{.sc|.acq_rel}$scope @6.0 @sm70
fence(.acquire|.release)$scope @8.6 @sm90
fence.acquire.sync_restrict::shared::cluster.cluster @8.6 @sm90
fence.release.sync_restrict::shared::cta.cluster @8.6 @sm90
fence.mbarrier_init.release.cluster @8.0 @sm90
fence.proxy.alias @7.5 @sm70
fence.proxy.alias(.acquire|.release).sys @9.4 @sm90
fence.proxy(.generic::fabric|.fabric::generic|.fabric::fabric).alias(.acquire|.release).sys @9.3 @sm100
fence.alias.sync_restrict::read.release.sys @9.5 @sm90
fence.proxy.async{.global|.shared::cta|.shared::cluster} @8.0 @sm90
membar.proxy.async @8.0 @sm90
fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster @8.6 @sm90
fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster @8.6 @sm90
fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster @9.4 @sm90
fence.proxy.tensormap::generic.release$scope @8.3 @sm90
fence.proxy.tensormap::generic.acquire$scope : [R], #=128 @8.3 @sm90 +addr32
# The fields of a tensor-map of 128 bytes, in global or shared memory: a field of each dimension at the ordinal
# before the value, and a field of a kind at the number of the kind, known now.
tensormap.replace.tile.rank{.global|.shared::cta}.b1024.b32 : [X], u32 @8.8 @sm100f+110f+120f
tensormap.replace.tile(.box_dim|.global_dim|.element_stride){.global|.shared::cta}.b1024.b32 : [X], #=0|1|2|3|4, u32 @8.8 @sm100f+110f+120f
tensormap.replace.tile.global_stride{.global|.shared::cta}.b1024.b64 : [X], #=0|1|2|3|4, ~u64 @8.8 @sm100f+110f+120f
tensormap.replace.tile.elemtype{.global|.shared::cta}.b1024.b32 : [X], #=0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15 @8.8 @sm100f+110f+120f
tensormap.replace.tile.interleave_layout{.global|.shared::cta}.b1024.b32 : [X], #=0|1|2 @8.8 @sm100f+110f+120f
tensormap.replace.tile(.swizzle_mode|.swizzle_atomicity){.global|.shared::cta}.b1024.b32 : [X], #=0|1|2|3 @8.8 @sm100f+110f+120f
tensormap.replace.tile.fill_mode{.global|.shared::cta}.b1024.b32 : [X], #=0|1 @8.8 @sm100f+110f+120f
tensormap.replace.tile.global_address{.alloc_small@9.5|.alloc_large@9.5|.alloc_same@9.5}{.global|.shared::cta}.b1024.b64 : [X], ~u64 @8.8 @sm100f+110f+120f
tensormap.replace.tile(.alloc_small|.alloc_large){.global|.shared::cta}.b1024 : [X] @9.5 @sm100f+110f+120f
atom$sem$ascope{.global}(.and|.or|.xor)$hint(.b32|.b64@3.1@sm32) : =_T, [X], T, {L2::cache_hint}b64 @1.0
atom$sem$ascope$shared(.and|.or|.xor)(.b32|.b64@3.1@sm32) : =_T, [X], T @1.2
atom$sem$ascope{.global}(.add|.inc|.dec|.min|.max)$hint.u32 : =_T, [X], T, {L2::cache_hint}b64 @1.0
atom$sem$ascope$shared(.add|.inc|.dec|.min|.max).u32 : =_T, [X], T @1.2
atom$sem$ascope{.global}(.add|.min|.max)$hint.s32 : =_T, [X], T, {L2::cache_hint}b64 @1.0
atom$sem$ascope{.global}.add$hint.u64 : =_T, [X], T, {L2::cache_hint}b64 @1.2
atom$sem$ascope$shared(.add|.min|.max).s32 : =_T, [X], T @1.2
atom$sem$ascope$shared.add.u64 : =_T, [X], T @2.0
atom$sem$ascope{.global}(.min|.max)$hint(.u64|.s64) : =_T, [X], T, {L2::cache_hint}b64 @3.1 @sm32
atom$sem$ascope$shared(.min|.max)(.u64|.s64) : =_T, [X], T @3.1 @sm32
atom$sem$ascope{.global}.add$hint(.f32|.f64@5.0@sm60) : =_T, [X], T, {L2::cache_hint}b64 @2.0
atom$sem$ascope$shared.add(.f32|.f64@5.0@sm60) : =_T, [X], T @2.0
atom$sem$ascope{.global}.exch$hint(.b32|.b64@1.2) : =_T, [X], T, {L2::cache_hint}b64 @1.0
atom$sem$ascope$shared.exch(.b32|.b64@2.0) : =_T, [X], T @1.2
atom$sem$ascope{.global}.cas(.b32|.b64@1.2) : =_T, [X], T, T @1.0
atom$sem$ascope$shared.cas(.b32|.b64@2.0) : =_T, [X], T, T @1.2
atom$sem$ascope{.global}.cas.b16 : =_T, [X], T, T @6.3 @sm70
atom$sem$ascope$shared.cas.b16 : =_T, [X], T, T @6.3 @sm70
atom$sem$ascope{.global}.add.noftz$hint.f16 : =_T, [X], T, {L2::cache_hint}b64 @6.3 @sm70
atom$sem$ascope$shared.add.noftz.f16 : =_T, [X], T @6.3 @sm70
atom$sem$ascope{.global}.add.noftz$hint.f16x2 : =_T, [X], T, {L2::cache_hint}b64 @6.2 @sm60
atom$sem$ascope$shared.add.noftz.f16x2 : =_T, [X], T @6.2 @sm60
atom$sem$ascope{.global}.add.noftz$hint(.bf16|.bf16x2|.f32@9.4) : =_T, [X], T, {L2::cache_hint}b64 @7.8 @sm90
atom$sem$ascope$shared.add.noftz(.bf16|.bf16x2|.f32@9.4) : =_T, [X], T @7.8 @sm90
atom$sem$ascope{.global}.exch$hint.b128 : =_T, [X], T, {L2::cache_hint}b64 @8.3 @sm90 +b128sys
atom$sem$ascope$shared.exch.b128 : =_T, [X], T @8.3 @sm90 +b128sys
atom$sem$ascope{.global}.cas.b128 : =_T, [X], T, T @8.3 @sm90 +b128sys
atom$sem$ascope$shared.cas.b128 : =_T, [X], T, T @8.3 @sm90 +b128sys
# Vectors, in global memory alone: each value changes as one step of its own.
atom$sem$ascope{.global}.add{.noftz@9.4}$hint(.v2|.v4).f32 : =_T*v, [X], T*v, {L2::cache_hint}b64 @8.1 @sm90
atom$sem$ascope{.global}(.add|.min|.max).noftz$hint(.v2|.v4|.v8)(.f16|.bf16) : =_T*v, [X], T*v, {L2::cache_hint}b64 @8.1 @sm90
atom$sem$ascope{.global}(.add|.min|.max).noftz$hint(.v2|.v4)(.f16x2|.bf16x2) : =_T*v, [X], T*v, {L2::cache_hint}b64 @8.1 @sm90
red$rsem$ascope{.global}(.and|.or|.xor)$hint(.b32|.b64@3.1@sm32) : [X], T, {L2::cache_hint}b64 @1.2
red$rsem$ascope$shared(.and|.or|.xor)(.b32|.b64@3.1@sm32) : [X], T @1.2
red$rsem$ascope{.global}(.add|.inc|.dec|.min|.max)$hint.u32 : [X], T, {L2::cache_hint}b64 @1.2
red$rsem$ascope$shared(.add|.inc|.dec|.min|.max).u32 : [X], T @1.2
red$rsem$ascope{.global}(.add|.min|.max)$hint.s32 : [X], T, {L2::cache_hint}b64 @1.2
red$rsem$ascope{.global}.add$hint.u64 : [X], T, {L2::cache_hint}b64 @1.2
red$rsem$ascope$shared(.add|.min|.max).s32 : [X], T @1.2
red$rsem$ascope$shared.add.u64 : [X], T @2.0
red$rsem$ascope{.global}(.min|.max)$hint(.u64|.s64) : [X], T, {L2::cache_hint}b64 @3.1 @sm32
red$rsem$ascope$shared(.min|.max)(.u64|.s64) : [X], T @3.1 @sm32
red$rsem$ascope{.global}.add$hint(.f32|.f64@5.0@sm60) : [X], T, {L2::cache_hint}b64 @2.0
red$rsem$ascope$shared.add(.f32|.f64@5.0@sm60) : [X], T @2.0
red$rsem$ascope{.global}.add.noftz$hint.f16 : [X], T, {L2::cache_hint}b64 @6.3 @sm70
red$rsem$ascope$shared.add.noftz.f16 : [X], T @6.3 @sm70
red$rsem$ascope{.global}.add.noftz$hint.f16x2 : [X], T, {L2::cache_hint}b64 @6.2 @sm60
red$rsem$ascope$shared.add.noftz.f16x2 : [X], T @6.2 @sm60
red$rsem$ascope{.global}.add.noftz$hint(.bf16|.bf16x2|.f32@9.4) : [X], T, {L2::cache_hint}b64 @7.8 @sm90
red$rsem$ascope$shared.add.noftz(.bf16|.bf16x2|.f32@9.4) : [X], T @7.8 @sm90
# Reductions that go on while the thread does, as `st.async` stores.
red.async.relaxed.cluster{.shared::cluster}.mbarrier::complete_tx::bytes(.inc|.dec).u32 : [X], T, [X] @8.1 @sm90
red.async.relaxed.cluster{.shared::cluster}.mbarrier::complete_tx::bytes(.min|.max)(.u32|.s32) : [X], T, [X] @8.1 @sm90
red.async.relaxed.cluster{.shared::cluster}.mbarrier::complete_tx::bytes(.and|.or|.xor).b32 : [X], T, [X] @8.1 @sm90
red.async.relaxed.cluster{.shared::cluster}.mbarrier::complete_tx::bytes.add(.u32|.s32|.u64) : [X], T, [X] @8.1 @sm90
red.async.release(.gpu|.sys){.global}.add(.u32|.s32|.u64|.s64) : [X], T @8.7 @sm100
red.async.mmio.release.sys{.global}.add(.u32|.s32|.u64|.s64) : [X], T @8.7 @sm100
# The memory a multimem address stands for, a copy on each GPU bound to it: loaded from each and combined, stored to
# each, and changed in each. A vector of floats is of 32 bits, 64 or 128.
multimem.ld_reduce$mmld{.global}.add(.u32|.s32|.u64) : =T, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}(.min|.max)(.u32|.s32|.u64|.s64) : =T, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}(.and|.or|.xor)(.b32|.b64) : =T, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}.add(.f32|.f64) : =T, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}(.min|.max)(.f16x2|.bf16x2) : =T, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}(.min|.max)(.v2|.v4)(.f16|.f16x2|.bf16|.bf16x2) : =T*v, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}(.min|.max).v8(.f16|.bf16) : =T*v, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}.add{.acc::f32@8.2}(.f16x2|.bf16x2) : =T, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}.add{.acc::f32@8.2}(.v2|.v4)(.f16|.f16x2|.bf16|.bf16x2) : =T*v, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}.add{.acc::f32@8.2}.v8(.f16|.bf16) : =T*v, [R] @8.1 @sm90
multimem.ld_reduce$mmld{.global}.add(.v2|.v4).f32 : =T*v, [R] @8.1 @sm90
multimem.st$mmst{.global}(.b32|.u32|.s32|.b64|.u64|.s64|.f16x2|.bf16x2|.f32|.f64) : [W], T @8.1 @sm90
multimem.st$mmst{.global}(.v2|.v4)(.f16|.f16x2|.bf16|.bf16x2|.f32) : [W], T*v @8.1 @sm90
multimem.st$mmst{.global}.v8(.f16|.bf16) : [W], T*v @8.1 @sm90
multimem.red$mmred{.global}.add(.u32|.s32|.u64) : [X], T @8.1 @sm90
multimem.red$mmred{.global}(.min|.max)(.u32|.s32|.u64|.s64) : [X], T @8.1 @sm90
multimem.red$mmred{.global}(.and|.or|.xor)(.b32|.b64) : [X], T @8.1 @sm90
multimem.red$mmred{.global}.add(.f16x2|.bf16x2|.f32|.f64) : [X], T @8.1 @sm90
multimem.red$mmred{.global}.add(.v2|.v4)(.f16|.f16x2|.bf16|.bf16x2|.f32) : [X], T*v @8.1 @sm90
multimem.red$mmred{.global}.add.v8(.f16|.bf16) : [X], T*v @8.1 @sm90
red$rsem$ascope{.global}.add{.noftz@9.4}$hint(.v2|.v4).f32 : [X], T*v, {L2::cache_hint}b64 @8.1 @sm90
red$rsem$ascope{.global}(.add|.min|.max).noftz$hint(.v2|.v4|.v8)(.f16|.bf16) : [X], T*v, {L2::cache_hint}b64 @8.1 @sm90
red$rsem$ascope{.global}(.add|.min|.max).noftz$hint(.v2|.v4)(.f16x2|.bf16x2) : [X], T*v, {L2::cache_hint}b64 @8.1 @sm90

# Copies that go on while the thread does, and the barriers in shared memory that count
# what arrives. ptxas takes `cp.async.ca.shared::cta` from 7.0, though the ISA says 7.8.
# After the bytes a copy moves may come how many of them it reads, the rest zeros, or, from
# 7.5, a predicate that has it read none; that is a variable, as the ISA has it, so that a
# value known now is how many. `cp.async.wait_group` waits till 0 to 63 groups are left:
# ptxas 13.5 takes more, and waits till 63 are, as its SASS holds no more. An `mbarrier`'s
# count is 1 to 2^20 - 1, as the ISA has it: ptxas checks it for `init` alone, and adds a
# bigger one for `arrive` past the 20 bits it is counted in.
# ptxas 13.5 crashes, "Internal compiler error", on `cp.async` with `.L2::cache_hint` whose global address is in a
# 32-bit variable, for `sm_90` and newer: `cp.async.ca.shared.global.L2::cache_hint [%a], [%n], 4, %h;` with `%n` a
# `u32`. It takes it for older GPUs, and the address in 64 bits, or the 32 bits without the hint, for every GPU. The
# driver compiles a module for the GPU it runs on, so kernite takes no global address of 32 bits beside the hint.
cp.async.ca(.shared|.shared::cta).global$size : [W], [R], #=4|8|16 @7.0 @sm80 +addr32
cp.async.ca(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=4|8|16, b64 @7.0 @sm80
cp.async.ca(.shared|.shared::cta).global$size : [W], [R], #=4, ~u32[0,4] @7.0 @sm80 +addr32
cp.async.ca(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=4, ~u32[0,4], b64 @7.0 @sm80
cp.async.ca(.shared|.shared::cta).global$size : [W], [R], #=8, ~u32[0,8] @7.0 @sm80 +addr32
cp.async.ca(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=8, ~u32[0,8], b64 @7.0 @sm80
cp.async.ca(.shared|.shared::cta).global$size : [W], [R], #=16, ~u32[0,16] @7.0 @sm80 +addr32
cp.async.ca(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=16, ~u32[0,16], b64 @7.0 @sm80
cp.async.ca(.shared|.shared::cta).global$size : [W], [R], #=4|8|16, %!pred @7.5 @sm80 +addr32
cp.async.ca(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=4|8|16, %!pred, b64 @7.5 @sm80
cp.async.cg(.shared|.shared::cta).global$size : [W], [R], #=16 @7.0 @sm80 +addr32
cp.async.cg(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=16, b64 @7.0 @sm80
cp.async.cg(.shared|.shared::cta).global$size : [W], [R], #=16, ~u32[0,16] @7.0 @sm80 +addr32
cp.async.cg(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=16, ~u32[0,16], b64 @7.0 @sm80
cp.async.cg(.shared|.shared::cta).global$size : [W], [R], #=16, %!pred @7.5 @sm80 +addr32
cp.async.cg(.shared|.shared::cta).global.L2::cache_hint@7.4@sm80$size : [W], [R], #=16, %!pred, b64 @7.5 @sm80
cp.async.commit_group @7.0 @sm80
# Bulk copies, by the async proxy: `size` bytes, a multiple of 16, between addresses that are multiples of 16. A copy
# into shared memory completes on the mbarrier of the last address, in shared memory, by its bytes, and a copy out of
# it by its bulk async-group. ptxas takes `.weak`, and `.relaxed` with a scope and `.b128`, on any GPU from sm_90,
# though the ISA has them on sm_90a and the families of sm_100 and sm_110 alone.
cp.async.bulk{.weak@9.3}.shared::cluster.global.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [R], ~u32[0,1048560]/16, [X:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk{.weak@9.3}.shared::cta.global.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [R], ~u32[0,1048560]/16, [X:shared], {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.relaxed$scope.shared::cta.global.mbarrier::complete_tx::bytes{.L2::cache_hint}.b128 : [W], [R], ~u32[0,1048560]/16, [X:shared], {L2::cache_hint}b64 @9.3 @sm90
cp.async.bulk{.weak@9.3}.shared::cta.global.mbarrier::complete_tx::bytes{.L2::cache_hint}.ignore_oob : [W], [R], ~u32[0,1048560]/16, ~u32[0,15], ~u32[0,15], [X:shared], {L2::cache_hint}b64 @9.2 @sm90
cp.async.bulk{.weak@9.3}.shared::cluster.shared::cta.mbarrier::complete_tx::bytes : [W], [R], ~u32[0,1048560]/16, [X:shared] @8.0 @sm90
cp.async.bulk.relaxed(.cta|.cluster).shared::cluster.shared::cta.mbarrier::complete_tx::bytes.b128 : [W], [R], ~u32[0,1048560]/16, [X:shared] @9.3 @sm90
cp.async.bulk{.weak@9.3}.global.shared::cta.bulk_group{.L2::cache_hint} : [W], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.relaxed$scope.global.shared::cta.bulk_group{.L2::cache_hint}.b128 : [W], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @9.3 @sm90
cp.async.bulk{.weak@9.3}.global.shared::cta.bulk_group{.L2::cache_hint}.cp_mask : [W], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64, u16 @8.6 @sm100
cp.async.bulk.commit_group @8.0 @sm90
cp.async.bulk.wait_group{.read} : #6 @8.0 @sm90
cp.async.bulk.prefetch.L2.global{.L2::cache_hint} : [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
# Bulk reductions of the elements at the second address into those at the first, as `red` does each.
cp.reduce.async.bulk{.relaxed.cta@9.3|.relaxed.cluster@9.3}.shared::cluster.shared::cta.mbarrier::complete_tx::bytes.add(.u32|.s32|.u64) : [X], [R], ~u32[0,1048560]/16, [X:shared] @8.0 @sm90
cp.reduce.async.bulk{.relaxed.cta@9.3|.relaxed.cluster@9.3}.shared::cluster.shared::cta.mbarrier::complete_tx::bytes(.min|.max)(.u32|.s32) : [X], [R], ~u32[0,1048560]/16, [X:shared] @8.0 @sm90
cp.reduce.async.bulk{.relaxed.cta@9.3|.relaxed.cluster@9.3}.shared::cluster.shared::cta.mbarrier::complete_tx::bytes(.inc|.dec).u32 : [X], [R], ~u32[0,1048560]/16, [X:shared] @8.0 @sm90
cp.reduce.async.bulk{.relaxed.cta@9.3|.relaxed.cluster@9.3}.shared::cluster.shared::cta.mbarrier::complete_tx::bytes(.and|.or|.xor).b32 : [X], [R], ~u32[0,1048560]/16, [X:shared] @8.0 @sm90
cp.reduce.async.bulk$rbulk.global.shared::cta.bulk_group{.L2::cache_hint}.add(.u32|.s32|.u64|.f32|.f64) : [X], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk$rbulk.global.shared::cta.bulk_group{.L2::cache_hint}.add.noftz(.f16|.bf16|.f32@9.4) : [X], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk$rbulk.global.shared::cta.bulk_group{.L2::cache_hint}(.min|.max)(.u32|.s32|.u64|.s64|.f16|.bf16) : [X], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk$rbulk.global.shared::cta.bulk_group{.L2::cache_hint}(.inc|.dec).u32 : [X], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk$rbulk.global.shared::cta.bulk_group{.L2::cache_hint}(.and|.or|.xor)(.b32|.b64) : [X], [R], ~u32[0,1048560]/16, {L2::cache_hint}b64 @8.0 @sm90
# Tensor copies, by the async proxy, of a box of a tensor that a tensor-map of 128 bytes describes, at the generic
# address that is the first operand in the brackets, at the coordinates after it, one for each dimension the name
# says: into shared memory, completing on the mbarrier as a bulk copy does; out of it, in the bulk async-group; and
# into the L2 cache alone. `.im2col` takes the offsets of its window after the mbarrier, a `u16` for each dimension
# after the second, and `.im2col::w` two, the window's halo and its offset.
cp.async.bulk.tensor.1d.shared::cluster.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*1], [X:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.1d.shared::cta.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*1], [X:shared], {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.2d.shared::cluster.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*2], [X:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.2d.shared::cta.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*2], [X:shared], {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.3d.shared::cluster.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*3], [X:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.3d.shared::cta.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*3], [X:shared], {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.4d.shared::cluster.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*4], [X:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.4d.shared::cta.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*4], [X:shared], {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.5d.shared::cluster.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*5], [X:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.5d.shared::cta.global{.tile}.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*5], [X:shared], {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.3d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*3], [X:shared], ~u16*1, {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.3d.shared::cta.global.im2col.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*3], [X:shared], ~u16*1, {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.3d.shared::cta.global.im2col::w.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*3], [X:shared], ~u16*2, {L2::cache_hint}b64 @8.6 @sm100
cp.async.bulk.tensor.4d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*4], [X:shared], ~u16*2, {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*4], [X:shared], ~u16*2, {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.4d.shared::cta.global.im2col::w.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*4], [X:shared], ~u16*2, {L2::cache_hint}b64 @8.6 @sm100
cp.async.bulk.tensor.5d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*5], [X:shared], ~u16*3, {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.5d.shared::cta.global.im2col.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*5], [X:shared], ~u16*3, {L2::cache_hint}b64 @8.6 @sm90
cp.async.bulk.tensor.5d.shared::cta.global.im2col::w.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*5], [X:shared], ~u16*2, {L2::cache_hint}b64 @8.6 @sm100
# `.tile::gather4` copies four rows of a tensor of two dimensions: the column, then the four rows.
cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes{.L2::cache_hint} : [W], [%u64,~s32*5], [X:shared], {L2::cache_hint}b64 @8.6 @sm100
cp.async.bulk.tensor.1d.global.shared::cta{.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*1], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.2d.global.shared::cta{.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*2], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.3d.global.shared::cta{.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*3], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.4d.global.shared::cta{.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*4], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.5d.global.shared::cta{.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*5], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.3d.global.shared::cta.im2col_no_offs.bulk_group{.L2::cache_hint} : [%u64,~s32*3], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.4d.global.shared::cta.im2col_no_offs.bulk_group{.L2::cache_hint} : [%u64,~s32*4], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.tensor.5d.global.shared::cta.im2col_no_offs.bulk_group{.L2::cache_hint} : [%u64,~s32*5], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.1d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor){.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*1], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.2d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor){.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*2], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.3d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor){.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*3], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.4d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor){.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*4], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.5d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor){.tile}.bulk_group{.L2::cache_hint} : [%u64,~s32*5], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.3d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor).im2col_no_offs.bulk_group{.L2::cache_hint} : [%u64,~s32*3], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.4d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor).im2col_no_offs.bulk_group{.L2::cache_hint} : [%u64,~s32*4], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.reduce.async.bulk.tensor.5d.global.shared::cta(.add|.min|.max|.inc|.dec|.and|.or|.xor).im2col_no_offs.bulk_group{.L2::cache_hint} : [%u64,~s32*5], [R:shared], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.1d.L2.global{.tile}{.L2::cache_hint} : [%u64,~s32*1], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.2d.L2.global{.tile}{.L2::cache_hint} : [%u64,~s32*2], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.3d.L2.global{.tile}{.L2::cache_hint} : [%u64,~s32*3], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.4d.L2.global{.tile}{.L2::cache_hint} : [%u64,~s32*4], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.5d.L2.global{.tile}{.L2::cache_hint} : [%u64,~s32*5], {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.3d.L2.global.im2col{.L2::cache_hint} : [%u64,~s32*3], ~u16*1, {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.4d.L2.global.im2col{.L2::cache_hint} : [%u64,~s32*4], ~u16*2, {L2::cache_hint}b64 @8.0 @sm90
cp.async.bulk.prefetch.tensor.5d.L2.global.im2col{.L2::cache_hint} : [%u64,~s32*5], ~u16*3, {L2::cache_hint}b64 @8.0 @sm90
cp.async.wait_group : #6 @7.0 @sm80
cp.async.wait_all @7.0 @sm80
cp.async.mbarrier.arrive{.noinc}{.shared|.shared::cta@7.8}.b64 : [X] @7.0 @sm80 +addr32
mbarrier.init{.shared|.shared::cta@7.8}.b64 : [W], ~u32[1,1048575] @7.0 @sm80
mbarrier.init.layout::v0{.shared|.shared::cta}.b64 : [W], ~u32[1,1048575] @9.3 @sm90
mbarrier.init.layout::v1{.shared|.shared::cta}.b64 : [W], ~u32[1,511] @9.3 @sm90
mbarrier.inval{.shared|.shared::cta@7.8}.b64 : [W] @7.0 @sm80
mbarrier.arrive$arel{.shared|.shared::cta@7.8}.b64 : =u64, [X] @7.0 @sm80
mbarrier.arrive$arel{.shared|.shared::cta@7.8}.b64 : =_u64, [X] @7.1 @sm80
mbarrier.arrive$arel{.shared|.shared::cta}.b64 : =_u64, [X], ~u32[1,1048575] @7.8 @sm90
mbarrier.arrive.noComplete{.release.cta@8.0}{.shared|.shared::cta@7.8}.b64 : =u64, [X], ~u32[1,1048575] @7.0 @sm80
mbarrier.arrive.noComplete{.release.cta@8.0}{.shared|.shared::cta@7.8}.b64 : =_u64, [X], ~u32[1,1048575] @7.1 @sm80
mbarrier.arrive.expect_tx$arel{.shared|.shared::cta}.b64 : =_u64, [X], ~u32[0,1048575] @8.0 @sm90
mbarrier.arrive_drop$arel{.shared|.shared::cta@7.8}.b64 : =_u64, [X] @7.0 @sm80
mbarrier.arrive_drop$arel{.shared|.shared::cta}.b64 : =_u64, [X], ~u32[1,1048575] @7.8 @sm90
mbarrier.arrive_drop.noComplete{.release.cta@8.0}{.shared|.shared::cta@7.8}.b64 : =_u64, [X], ~u32[1,1048575] @7.0 @sm80
mbarrier.arrive_drop.expect_tx$arel{.shared|.shared::cta}.b64 : =_u64, [X], ~u32[0,1048575] @8.0 @sm90
# An arrive at the mbarrier of a CTA of the cluster, by its address in `.shared::cluster`, gives back no state.
mbarrier.arrive$arel.shared::cluster.b64 : =_, [X], ~u32[1,1048575]? @8.0 @sm90
mbarrier.arrive.expect_tx$arel.shared::cluster.b64 : =_, [X], ~u32[0,1048575] @8.0 @sm90
mbarrier.arrive_drop$arel.shared::cluster.b64 : =_, [X], ~u32[1,1048575]? @8.0 @sm90
mbarrier.arrive_drop.expect_tx$arel.shared::cluster.b64 : =_, [X], ~u32[0,1048575] @8.0 @sm90
mbarrier.expect_tx{.relaxed.cta|.relaxed.cluster}{.shared|.shared::cta|.shared::cluster}.b64 : [X], ~u32[0,1048575] @8.0 @sm90
mbarrier.complete_tx{.relaxed.cta|.relaxed.cluster}{.shared|.shared::cta|.shared::cluster}.b64 : [X], ~u32[0,1048575] @8.0 @sm90
mbarrier.test_wait$await{.shared|.shared::cta@7.8}.b64 : =pred, [R], u64 @7.0 @sm80
mbarrier.test_wait.parity$await{.shared|.shared::cta@7.8}.b64 : =pred, [R], ~u32[0,1] @7.1 @sm80
mbarrier.try_wait$await{.shared|.shared::cta}.b64 : =pred, [R], u64, ~u32? @7.8 @sm90
mbarrier.try_wait.parity$await{.shared|.shared::cta}.b64 : =pred, [R], ~u32[0,1], ~u32? @7.8 @sm90
mbarrier.pending_count.b64 : =~u32, u64 @7.0 @sm80
# `.phase_type::primary` waits for the primary phase, and with a second predicate also writes to it, and to the byte
# after it, what an mbarrier of layout v1 reports; `.phase_type::conditional` waits for the conditional phase.
mbarrier.test_wait.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred[|=pred], [R], u64 @9.3 @sm90
mbarrier.test_wait.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred|=pred, =~b8, [R], u64 @9.3 @sm90
mbarrier.test_wait.parity.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred[|=pred], [R], ~u32[0,1] @9.3 @sm90
mbarrier.test_wait.parity.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred|=pred, =~b8, [R], ~u32[0,1] @9.3 @sm90
mbarrier.test_wait.parity.phase_type::conditional$await{.shared|.shared::cta}.b64 : =pred, [R], ~u32[0,1] @9.3 @sm90
mbarrier.try_wait.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred[|=pred], [R], u64, ~u32? @9.3 @sm90
mbarrier.try_wait.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred|=pred, =~b8, [R], u64, ~u32? @9.3 @sm90
mbarrier.try_wait.parity.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred[|=pred], [R], ~u32[0,1], ~u32? @9.3 @sm90
mbarrier.try_wait.parity.phase_type::primary$await{.shared|.shared::cta}.b64 : =pred|=pred, =~b8, [R], ~u32[0,1], ~u32? @9.3 @sm90
mbarrier.try_wait.parity.phase_type::conditional$await{.shared|.shared::cta}.b64 : =pred, [R], ~u32[0,1], ~u32? @9.3 @sm90
mbarrier.check_layout(.layout::v0|.layout::v1){.shared|.shared::cta}.b64 : =pred, [R] @9.3 @sm90
# A request to cancel a cluster of the grid that has not started, whose answer, 16 bytes, goes to shared memory while
# the thread goes on, and what the answer says.
clusterlaunchcontrol.try_cancel.async{.shared::cta}.mbarrier::complete_tx::bytes.b128 : [W], [X] @8.6 @sm100
clusterlaunchcontrol.try_cancel.async{.shared::cta}.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 : [W], [X] @8.8 @sm100f+110f+120f
clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 : =pred, %b128 @8.6 @sm100
clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 : =_b32*4, %b128 @8.6 @sm100
clusterlaunchcontrol.query_cancel(.get_first_ctaid::x|.get_first_ctaid::y|.get_first_ctaid::z).b32.b128 : =b32, %b128 @8.6 @sm100

# The threads of a warp together. A mask of lanes holds the thread that runs the instruction,
# or the ISA leaves it undefined, so it is never 0: ptxas 13.5 takes 0, and writes the same
# code for it as for any other mask known now. Nor does a mask leave out lane 0 where every
# thread runs the instruction: thread 0 is in lane 0.
bar.warp.sync : lanes @6.0 @sm30 +params=mask
barrier.cluster.arrive{.release@8.0|.relaxed@8.0}{.aligned} @7.8 @sm90
barrier.cluster.wait{.acquire@8.0}{.aligned} @7.8 @sm90
griddepcontrol(.launch_dependents|.wait) @7.8 @sm90
vote.sync~sync(.all|.any|.uni).pred : =T, !pred, lanes @6.0 @sm30 +params=mask,parg
# ptxas 13.5 takes `vote.ballot.b32 %r1, %p1;` in a module of PTX 6.0 or 6.1 without a word, though it warns of it
# in every other module it takes, and of every other `shfl` and `vote` without `.sync` in those two. It looks like a
# bug of ptxas.
vote.sync~sync.ballot.b32 : =T, !pred, lanes @6.0 @sm30 +params=mask,parg
match.any.sync(.b32|.b64) : =b32, T, lanes @6.0 @sm70 +params=arg1,mask
match.all.sync(.b32|.b64) : =_b32[|=_pred], T, lanes @6.0 @sm70 +params=arg1,mask
activemask.b32 : =T @6.2 @sm30
elect.sync : =_~u32|=pred, lanes @8.0 @sm90
# ptxas 13.5 takes no `f16x2` for the `u32` or the `s32` of `redux.sync` with `.add`, `.min` or `.max`, where it
# takes one for most: `redux.sync.add.u32 %r1, %h1, %r2;` is "Arguments mismatch for instruction 'redux'".
redux.sync(.add|.min|.max)(.u32|.s32) : =~T, ~T, lanes @7.0 @sm80
redux.sync(.and|.or|.xor).b32 : =T, T, lanes @7.0 @sm80

# Matrices a warp loads and multiplies together, each thread holding a fragment of each: so
# many registers, braced even when one. `mma` takes `_` for what it leaves unwritten, and
# `movmatrix` doesn't: ptxas 13.5 and the driver's own compiler, that of CUDA 13.5, crash
# on `movmatrix.sync.aligned.m8n8.trans.b16 _, %r0`, a segfault, rather than refusing it.
# Of integers, `mma` takes values known now among a fragment's registers beside a variable,
# of which ptxas takes the type, and of floats in `c` alone: ptxas takes none of `f16x2`,
# `bf16x2` or `tf32`. A sparse one's selector is the threads of four that hold the
# metadata, as the ISA has it for the shape, which leaves the rest undefined: ptxas takes
# 0 to 3 for some it has 0 or 1 for.
ldmatrix.sync.aligned.m8n8.x1{.trans}{.shared|.shared::cta@7.8}.b16 : =b32*1, [R] @6.5 @sm75 +addr32
ldmatrix.sync.aligned.m8n8.x2{.trans}{.shared|.shared::cta@7.8}.b16 : =_b32*2, [R] @6.5 @sm75 +addr32
ldmatrix.sync.aligned.m8n8.x4{.trans}{.shared|.shared::cta@7.8}.b16 : =_b32*4, [R] @6.5 @sm75 +addr32
# Matrices of bytes, sixteen by sixteen, which load transposed alone; and rows of sixteen elements of six or four bits
# with padding, each loaded to a byte, or of sixteen of four bits with sign, each loaded to a signed byte.
ldmatrix.sync.aligned.m16n16.x1.trans{.shared|.shared::cta}.b8 : =_b32*2, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m16n16.x2.trans{.shared|.shared::cta}.b8 : =_b32*4, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m16n16.x1.trans{.shared|.shared::cta}.b8x16(.b6x16_p32|.b4x16_p64) : =_b32*2, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m16n16.x2.trans{.shared|.shared::cta}.b8x16(.b6x16_p32|.b4x16_p64) : =_b32*4, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m8n16.x1{.shared|.shared::cta}.b8x16(.b6x16_p32|.b4x16_p64) : =b32*1, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m8n16.x2{.shared|.shared::cta}.b8x16(.b6x16_p32|.b4x16_p64) : =_b32*2, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m8n16.x4{.shared|.shared::cta}.b8x16(.b6x16_p32|.b4x16_p64) : =_b32*4, [R] @8.8 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m8n16.x1{.shared|.shared::cta}.s8.s4 : =b32*1, [R] @9.4 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m8n16.x2{.shared|.shared::cta}.s8.s4 : =_b32*2, [R] @9.4 @sm100f+110f+120f +addr32
ldmatrix.sync.aligned.m8n16.x4{.shared|.shared::cta}.s8.s4 : =_b32*4, [R] @9.4 @sm100f+110f+120f +addr32
# Stores of matrices, as `ldmatrix` loads them.
stmatrix.sync.aligned.m8n8.x1{.trans}{.shared|.shared::cta}.b16 : [W], %b32*1 @7.8 @sm90 +addr32
stmatrix.sync.aligned.m8n8.x2{.trans}{.shared|.shared::cta}.b16 : [W], %b32*2 @7.8 @sm90 +addr32
stmatrix.sync.aligned.m8n8.x4{.trans}{.shared|.shared::cta}.b16 : [W], %b32*4 @7.8 @sm90 +addr32
stmatrix.sync.aligned.m16n8.x1.trans{.shared|.shared::cta}.b8 : [W], %b32*1 @8.8 @sm100f+110f+120f +addr32
stmatrix.sync.aligned.m16n8.x2.trans{.shared|.shared::cta}.b8 : [W], %b32*2 @8.8 @sm100f+110f+120f +addr32
stmatrix.sync.aligned.m16n8.x4.trans{.shared|.shared::cta}.b8 : [W], %b32*4 @8.8 @sm100f+110f+120f +addr32
movmatrix.sync.aligned.m8n8.trans.b16 : =b32, %b32 @7.8 @sm75
mma.sync.aligned.m8n8k4(.row|.col)(.row|.col).f16.f16.f16.f16 : =_f16x2*4, %f16x2*2, %f16x2*2, %f16x2*4 @6.4 @sm70 +params=a1:no-row.col,c1,c2,c3,dst0,dst1,dst2,mma_dst
mma.sync.aligned.m8n8k4(.row|.col)(.row|.col).f32.f16.f16.f16 : =_f32*8, %f16x2*2, %f16x2*2, %f16x2*4 @6.4 @sm70 +params=a1:no-row.col,c0,c1,c2,c3,mma_dst
mma.sync.aligned.m8n8k4(.row|.col)(.row|.col).f32.f16.f16.f32 : =_f32*8, %f16x2*2, %f16x2*2, f32*8 @6.4 @sm70 +params=a1:no-row.col,c0,c1,c2,c3,c4,c5,c6,c7,mma_dst
mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 : =_f16x2*2, %f16x2*2, %f16x2*1, %f16x2*2 @6.5 @sm75
mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 : =_f32*4, %f16x2*2, %f16x2*1, f32*4 @6.5 @sm75
mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 : =_f16x2*2, %f16x2*4, %f16x2*2, %f16x2*2 @7.0 @sm80
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 : =_f32*4, %f16x2*4, %f16x2*2, f32*4 @7.0 @sm80
mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 : =_f32*4, %tf32*2, %tf32*1, f32*4 @7.0 @sm80
mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 : =_f32*4, %tf32*4, %tf32*2, f32*4 @7.0 @sm80
mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 : =_f32*4, %bf16x2*2, %bf16x2*1, f32*4 @7.0 @sm80
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 : =_f32*4, %bf16x2*4, %bf16x2*2, f32*4 @7.0 @sm80
# ptxas 13.5 makes a function of its own of an `mma` of floats of 8 bits for `sm_90` to `sm_110`, which have no tensor
# cores for it, and refuses `_` for d there: "Result discard mode is not allowed for instruction 'add'", of
# `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {_, %d, %e, %f}, ..`. The driver compiles a module for the GPU it
# runs on, so kernite refuses it for every GPU.
mma.sync.aligned.m16n8k32.row.col.f32$f8$f8.f32 : =f32*4, %b32*4, %b32*2, f32*4 @8.4 @sm89
mma.sync.aligned.m16n8k32.row.col.f16$f8$f8.f16 : =f16x2*2, %b32*4, %b32*2, %f16x2*2 @8.7 @sm89
mma.sync.aligned.m16n8k16.row.col.f32$f8$f8.f32 : =f32*4, %b32*2, %b32*1, f32*4 @8.7 @sm89
mma.sync.aligned.m16n8k16.row.col.f16$f8$f8.f16 : =f16x2*2, %b32*2, %b32*1, %f16x2*2 @8.7 @sm89
mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32$f8$f8.f32 : =f32*4, %b32*4, %b32*2, f32*4 @8.8 @sm100f+110f+120f
mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16$f8$f8.f16 : =f16x2*2, %b32*4, %b32*2, %f16x2*2 @8.8 @sm100f+110f+120f
mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32$f64$f864.f32 : =f32*4, %b32*4, %b32*2, f32*4 @8.8 @sm120f
mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16$f64$f864.f16 : =f16x2*2, %b32*4, %b32*2, %f16x2*2 @8.8 @sm120f
mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32$f8$f64.f32 : =f32*4, %b32*4, %b32*2, f32*4 @8.8 @sm120f
mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16$f8$f64.f16 : =f16x2*2, %b32*4, %b32*2, %f16x2*2 @8.8 @sm120f
# A block-scaled `mma` takes the scales of a and of b each in a `b32`, and after each a byte and a thread of the four
# of a quad that pick them, which must be in the range PTX's ISA gives for the size of the scale's vector. ptxas 13.5
# takes a and b in variables of bits alone, and refuses a `u32` or an `s32`, "Arguments mismatch", though it takes one
# for those of each other `mma` of floats of 8 bits or fewer.
mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale{.scale_vec::2X}.f32.e2m1.e2m1.f32.ue8m0 : =_f32*4, %~b32*4, %~b32*2, f32*4, %b32, %u16*2, %b32, %u16*2 @8.8 @sm120f
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 : =_f32*4, %~b32*4, %~b32*2, f32*4, %b32, %u16*2, %b32, %u16*2 @8.8 @sm120f
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32(.ue4m3|.ue8m0@9.1) : =_f32*4, %~b32*4, %~b32*2, f32*4, %b32, %u16*2, %b32, %u16*2 @8.8 @sm120f
mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale{.scale_vec::1X}.f32$f864$f864.f32.ue8m0 : =_f32*4, %~b32*4, %~b32*2, f32*4, %b32, %u16*2, %b32, %u16*2 @8.8 @sm120f
mma.sync.aligned.m8n8k4.row.col{.rn|.rz|.rm|.rp}.f64.f64.f64.f64 : =_f64*2, f64*1, f64*1, f64*2 @7.0 @sm80
# ptxas 13.5 makes a function of its own of an `mma` or a `wmma` of 4-bit integers, and of one of bits by `.xor`, for
# `sm_90` and newer, and of one of bits by `.and` for `sm_100` and newer, which have no tensor cores for them, and fails
# to read a special register as an operand there: "Parsing error near '.x'" of
# `mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%d, %e}, {%tid.x}, {%b}, {%c, %c};`, and "Call argument '%laneid'
# has illegal state space". For `sm_100` and newer it refuses one as `a` or `c` of the `mma` of 8-bit integers
# `m8n8k16`, "Argument 1 of instruction 'mma': must be register or constant", and makes a function of its own of an
# `mma.sp` of 8-bit integers, which fails to read one as `a`; `mma.sp::ordered_metadata` it takes. It takes them for
# older GPUs. The driver compiles a module for the GPU it runs on, so kernite refuses them in these for every GPU.
mma.sync.aligned.m8n8k16.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*2, %~u32*1, %$~u32*1, ~s32*2 @6.5 @sm75
mma.sync.aligned.m8n8k32.row.col{.satfinite}.s32(.u4|.s4)(.u4|.s4).s32 : =_~s32*2, %u32*1, %u32*1, ~s32*2 @6.5 @sm75 +params=c0,c1,mma_dst
mma.sync.aligned.m16n8k16.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*4, ^$u32*2, %$u32*1, $~s32*4 @7.0 @sm80
mma.sync.aligned.m16n8k32.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*4, ^$u32*4, ^$u32*2, $~s32*4 @7.0 @sm80
mma.sync.aligned.m16n8k32.row.col{.satfinite}.s32(.u4|.s4)(.u4|.s4).s32 : =_~s32*4, ^u32*2, %u32*1, ~s32*4 @7.0 @sm80 +params=mma_dst
mma.sync.aligned.m16n8k64.row.col{.satfinite}.s32(.u4|.s4)(.u4|.s4).s32 : =_~s32*4, ^u32*4, ^u32*2, ~s32*4 @7.0 @sm80 +params=mma_dst
mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32(.xor|.and@7.1@sm80).popc : =_~s32*2, %b32*1, %b32*1, ~s32*2 @7.0 @sm75 +params=a0,b0,c0:no-and,c1:no-and,dst0,dst1,dst2,dst3,mma_dst
mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32(.xor|.and@7.1).popc : =_~s32*4, ^b32*2, %b32*1, ~s32*4 @7.0 @sm80 +params=a0,a1,b0,c0:no-and,c1:no-and,c2:no-and,c3:no-and,dst0,dst1,dst2,dst3,mma_dst
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32(.xor|.and@7.1).popc : =_~s32*4, ^b32*4, ^b32*2, ~s32*4 @7.0 @sm80 +params=a0,a1,a2,a3,b0,b1,c0:no-and,c1:no-and,c2:no-and,c3:no-and,dst0,dst1,dst2,dst3,mma_dst
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 : =_f16x2*2, %f16x2*2, %f16x2*2, %f16x2*2, %b32, #=0|1|2|3 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,ret_dst:with-sp
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 : =_f32*4, %f16x2*2, %f16x2*2, f32*4, %b32, #=0|1|2|3 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,ret_dst:with-sp
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 : =_f16x2*2, %f16x2*4, %f16x2*4, %f16x2*2, %b32, #=0|1 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,a2:with-sp,a3:with-sp,ret_dst:with-sp
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 : =_f32*4, %f16x2*4, %f16x2*4, f32*4, %b32, #=0|1 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,a2:with-sp,a3:with-sp,ret_dst:with-sp
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 : =_f32*4, %bf16x2*2, %bf16x2*2, f32*4, %b32, #=0|1|2|3 @7.1 @sm80
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 : =_f32*4, %bf16x2*4, %bf16x2*4, f32*4, %b32, #=0|1 @7.1 @sm80
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 : =_f32*4, %tf32*2, %tf32*2, f32*4, %b32, #=0|1|2|3 @7.1 @sm80
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 : =_f32*4, %tf32*4, %tf32*4, f32*4, %b32, #=0|1 @7.1 @sm80
mma.sp.sync.aligned.m16n8k32.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*4, ^u32*2, ^$u32*2, $~s32*4, %b32, #=0|1 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,ret_dst:with-sp
mma.sp::ordered_metadata@8.5.sync.aligned.m16n8k32.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*4, ^$u32*2, ^$u32*2, $~s32*4, %b32, #=0|1 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,ret_dst:with-sp
mma.sp.sync.aligned.m16n8k64.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*4, ^u32*4, ^$u32*4, $~s32*4, %b32, #=0 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,a2:with-sp,a3:with-sp,ret_dst:with-sp
mma.sp::ordered_metadata@8.5.sync.aligned.m16n8k64.row.col{.satfinite}.s32(.u8|.s8)(.u8|.s8).s32 : =_~s32*4, ^$u32*4, ^$u32*4, $~s32*4, %b32, #=0 @7.1 @sm80 +params=a0:with-sp,a1:with-sp,a2:with-sp,a3:with-sp,ret_dst:with-sp
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k64.row.col{.satfinite}.s32(.u4|.s4)(.u4|.s4).s32 : =_~s32*4, ^u32*2, ^u32*2, ~s32*4, %b32, #=0|1 @7.1 @sm80 +params=a0,a1,c0,c1,c2,c3,e,mma_dst,ret_dst
mma(.sp|.sp::ordered_metadata@8.5).sync.aligned.m16n8k128.row.col{.satfinite}.s32(.u4|.s4)(.u4|.s4).s32 : =_~s32*4, ^u32*4, ^u32*4, ~s32*4, %b32, #=0 @7.1 @sm80 +params=a0,a1,a2,a3,c0,c1,c2,c3,e,mma_dst,ret_dst

# The same, each fragment loaded and stored by the warp together, its stride in elements.
# ptxas requires `.aligned` from PTX 6.3 and refuses it before, so kernite, which writes it,
# writes wmma from 6.3, though the ISA has 6.0 without it; and no `.satfinite` on a float
# one, which 6.5 removes. The driver compiles a module for the GPU it runs on, and ptxas
# 13.5 takes `_` for one of `wmma.mma`'s results for Turing, `sm_75`, of `f16.f32` and of the
# integers alone, though for Ampere, `sm_80`, of every type but `tf32`; and a special register
# in `a` or `b` of `u8` or `s8` for Ampere alone: so kernite takes these only where both do.
wmma.load(.a|.b).sync.aligned$lay$fshape$gsh.f16 : =_f16x2*8, [R], ~u32? @6.3 @sm70 +addr32
wmma.load.c.sync.aligned$lay$fshape$gsh.f16 : =_f16x2*4, [R], ~u32? @6.3 @sm70 +addr32
wmma.load.c.sync.aligned$lay$fshape$gsh.f32 : =_f32*8, [R], ~u32? @6.3 @sm70 +addr32
wmma.load(.a|.b).sync.aligned$lay.m16n16k16$gsh(.u8|.s8) : =_~u32*2, [R], ~u32? @6.3 @sm72 +addr32
wmma.load.a.sync.aligned$lay.m8n32k16$gsh(.u8|.s8) : =~u32*1, [R], ~u32? @6.3 @sm72 +addr32
wmma.load.b.sync.aligned$lay.m8n32k16$gsh(.u8|.s8) : =_~u32*4, [R], ~u32? @6.3 @sm72 +addr32
wmma.load.a.sync.aligned$lay.m32n8k16$gsh(.u8|.s8) : =_~u32*4, [R], ~u32? @6.3 @sm72 +addr32
wmma.load.b.sync.aligned$lay.m32n8k16$gsh(.u8|.s8) : =~u32*1, [R], ~u32? @6.3 @sm72 +addr32
wmma.load.c.sync.aligned$lay$fshape$gsh.s32 : =_~s32*8, [R], ~u32? @6.3 @sm72 +addr32
wmma.load.a.sync.aligned.row.m8n8k32$gsh(.u4|.s4) : =u32*1, [R], ~u32? @6.3 @sm75 +addr32
wmma.load.b.sync.aligned.col.m8n8k32$gsh(.u4|.s4) : =u32*1, [R], ~u32? @6.3 @sm75 +addr32
wmma.load.a.sync.aligned.row.m8n8k128$gsh.b1 : =u32*1, [R], ~u32? @6.3 @sm75 +addr32
wmma.load.b.sync.aligned.col.m8n8k128$gsh.b1 : =u32*1, [R], ~u32? @6.3 @sm75 +addr32
wmma.load.c.sync.aligned$lay(.m8n8k32|.m8n8k128)$gsh.s32 : =_~s32*2, [R], ~u32? @6.3 @sm75 +addr32
wmma.load(.a|.b).sync.aligned$lay.m16n16k16$gsh.bf16 : =_bf16x2*4, [R], ~u32? @7.0 @sm80 +addr32
wmma.load.a.sync.aligned$lay.m8n32k16$gsh.bf16 : =_bf16x2*2, [R], ~u32? @7.0 @sm80 +addr32
wmma.load.b.sync.aligned$lay.m8n32k16$gsh.bf16 : =_bf16x2*8, [R], ~u32? @7.0 @sm80 +addr32
wmma.load.a.sync.aligned$lay.m32n8k16$gsh.bf16 : =_bf16x2*8, [R], ~u32? @7.0 @sm80 +addr32
wmma.load.b.sync.aligned$lay.m32n8k16$gsh.bf16 : =_bf16x2*2, [R], ~u32? @7.0 @sm80 +addr32
wmma.load(.a|.b).sync.aligned$lay.m16n16k8$gsh.tf32 : =_tf32*4, [R], ~u32? @7.0 @sm80 +addr32
wmma.load.c.sync.aligned$lay.m16n16k8$gsh.f32 : =_f32*8, [R], ~u32? @7.0 @sm80 +addr32
wmma.load(.a|.b).sync.aligned$lay.m8n8k4$gsh.f64 : =f64*1, [R], ~u32? @7.0 @sm80 +addr32
wmma.load.c.sync.aligned$lay.m8n8k4$gsh.f64 : =_f64*2, [R], ~u32? @7.0 @sm80 +addr32
wmma.store.d.sync.aligned$lay$fshape$gsh.f16 : [W], %f16x2*4, ~u32? @6.3 @sm70 +addr32
wmma.store.d.sync.aligned$lay$fshape$gsh.f32 : [W], f32*8, ~u32? @6.3 @sm70 +addr32
wmma.store.d.sync.aligned$lay$fshape$gsh.s32 : [W], ~s32*8, ~u32? @6.3 @sm72 +addr32
wmma.store.d.sync.aligned$lay(.m8n8k32|.m8n8k128)$gsh.s32 : [W], ~s32*2, ~u32? @6.3 @sm75 +addr32
wmma.store.d.sync.aligned$lay.m16n16k8$gsh.f32 : [W], f32*8, ~u32? @7.0 @sm80 +addr32
wmma.store.d.sync.aligned$lay.m8n8k4$gsh.f64 : [W], f64*2, ~u32? @7.0 @sm80 +addr32
wmma.mma.sync.aligned$lay$lay$fshape.f16.f16 : =f16x2*4, %f16x2*8, %f16x2*8, %f16x2*4 @6.3 @sm70
wmma.mma.sync.aligned$lay$lay$fshape.f32.f16 : =f32*8, %f16x2*8, %f16x2*8, %f16x2*4 @6.3 @sm70
wmma.mma.sync.aligned$lay$lay$fshape.f16.f32 : =_f16x2*4, %f16x2*8, %f16x2*8, f32*8 @6.3 @sm70
wmma.mma.sync.aligned$lay$lay$fshape.f32.f32 : =f32*8, %f16x2*8, %f16x2*8, f32*8 @6.3 @sm70
wmma.mma.sync.aligned$lay$lay.m16n16k16.s32(.u8.u8|.s8.s8).s32{.satfinite} : =_~s32*8, %~u32*2, %~u32*2, $~s32*8 @6.3 @sm72
wmma.mma.sync.aligned$lay$lay.m8n32k16.s32(.u8.u8|.s8.s8).s32{.satfinite} : =_~s32*8, %~u32*1, %~u32*4, $~s32*8 @6.3 @sm72
wmma.mma.sync.aligned$lay$lay.m32n8k16.s32(.u8.u8|.s8.s8).s32{.satfinite} : =_~s32*8, %~u32*4, %~u32*1, $~s32*8 @6.3 @sm72
wmma.mma.sync.aligned.row.col.m8n8k32.s32(.u4.u4|.s4.s4).s32{.satfinite} : =_~s32*2, %~u32*1, %~u32*1, ~s32*2 @6.3 @sm75 +params=c0,c1,mma_dst
wmma.mma(.xor|.and@7.1@sm80).popc.sync.aligned.row.col.m8n8k128.s32.b1.b1.s32 : =_~s32*2, %~u32*1, %~u32*1, ~s32*2 @6.3 @sm75 +params=a0,b0,c0:no-and,c1:no-and,dst0,dst1,dst2,dst3,mma_dst
wmma.mma.sync.aligned$lay$lay.m16n16k16.f32.bf16.bf16.f32 : =_f32*8, %bf16x2*4, %bf16x2*4, f32*8 @7.0 @sm80
wmma.mma.sync.aligned$lay$lay.m8n32k16.f32.bf16.bf16.f32 : =_f32*8, %bf16x2*2, %bf16x2*8, f32*8 @7.0 @sm80
wmma.mma.sync.aligned$lay$lay.m32n8k16.f32.bf16.bf16.f32 : =_f32*8, %bf16x2*8, %bf16x2*2, f32*8 @7.0 @sm80
wmma.mma.sync.aligned$lay$lay.m16n16k8.f32.tf32.tf32.f32 : =f32*8, %tf32*4, %tf32*4, f32*8 @7.0 @sm80
wmma.mma.sync.aligned$lay$lay.m8n8k4{.rn|.rz|.rm|.rp}.f64.f64.f64.f64 : =_f64*2, f64*1, f64*1, f64*2 @7.0 @sm80

# The stack, and the rest.
stacksave(.u32|.u64) : =T @7.3 @sm52
stackrestore(.u32|.u64) : %T @7.3 @sm52
alloca(.u32|.u64) : =T, T, #^23? @7.3 @sm52
brkpt @1.0
# ptxas 13.5 takes no `f16x2` for the time of `nanosleep.u32`: `nanosleep.u32 %h1;` is "Arguments mismatch for
# instruction 'nanosleep'".
nanosleep.u32 : ~T @6.2 @sm70
pmevent : #4 @1.4
pmevent.mask : #16 @3.0
trap @1.0
# `ptxas` 13.5 takes the count as an `.s32` too, and writes the code of a `.u32`. Hopper's own target, `sm_90a`, has
# `setmaxnreg` as well, for which the table has no instruction.
setmaxnreg(.inc|.dec).sync.aligned(.u32|.s32) : #=24|32|40|48|56|64|72|80|88|96|104|112|120|128|136|144|152|160|168|176|184|192|200|208|216|224|232|240|248|256 @8.8 @sm100f+110f+120f
"#;

/// An instruction's form.
#[derive(Clone, Debug)]
pub struct Form {
    /// The first word of its name: `add`.
    pub op: &'static str,
    /// The words after it, in the order PTX writes them.
    pub elems: Vec<Elem>,
    /// Its operands.
    pub operands: Vec<Spec>,
    /// What it needs, whatever words it has.
    pub needs: Needs,
    /// Whether a register may be wider than the instruction's type, as `ld`, `st` and `cvt`
    /// let it be.
    pub wide: bool,
    /// What the words must be together, beyond what each is alone.
    pub checks: Vec<Check>,
    /// The names of the parameters of the function that ptxas 13.5 makes of it, which a kernel or a function of the
    /// module may not be named, and what the instruction must be for ptxas to name one so.
    pub params: Vec<(&'static str, Vec<Only>)>,
    /// The line of [`TABLE`] it is.
    pub line: &'static str,
}

/// What an instruction must be, for ptxas 13.5 to make a function of it with a parameter of a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Only {
    /// The operand, by its place among those given, is a variable.
    Var(usize),
    /// There is an operand at the place.
    Has(usize),
    /// The name has the words, one after another, as `has` says.
    With(&'static str),
    /// The name has not the words.
    No(&'static str),
}

impl Form {
    /// The operand that holds the data a load, a store or the like moves: the first that is a register or a value and
    /// is not there for a condition. The table gives it a type, and the size of the data is that type's.
    pub fn data(&self) -> Option<&Spec> {
        self.operands.iter().find(|s| matches!(s.role, Role::Dst | Role::Src) && s.when.is_none())
    }
}

/// An element of a name: a word, or one of a few.
#[derive(Clone, Debug)]
pub struct Elem {
    /// The words it may be.
    pub alts: Vec<Alt>,
    /// Whether the name may leave it out.
    pub optional: bool,
    /// Which of the instruction's types it is, if its words are types: 0 for the first.
    pub slot: Option<usize>,
    /// What leaving it out leaves unsaid: `round`, `half` or `cmp`; or `sync`, which PTX deprecated leaving out.
    pub why: Option<&'static str>,
}

/// One of the words an element may be: a word, or a few, as `.xorsign.abs` is.
#[derive(Clone, Debug)]
pub struct Alt {
    /// The words, without their dots.
    pub words: Vec<&'static str>,
    /// What they need.
    pub needs: Needs,
}

/// What an operand is to the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A register it writes.
    Dst,
    /// A register it reads, or a value known now.
    Src,
    /// Memory at an address, and what it does there.
    Addr(Access),
    /// A label it jumps to.
    Label,
    /// Labels taken together, of which a register it reads picks the one it jumps to:
    /// `brx.idx`'s table.
    Labels,
    /// A function of the module, or a kernel, whose address it takes.
    Func,
    /// A texture or a surface, by its handle, in brackets with the coordinates in it where it
    /// takes them: `[t, (x, y)]`. What the brackets hold is [`Spec::inner`].
    Handle,
    /// An integer known now.
    Imm(Imm),
}

/// What an operand that is an integer known now may be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Imm {
    /// One of so many bits, unsigned: `lop3`'s table is 8.
    Bits(u32),
    /// One of these, as the table writes them: `4|8|16`, the bytes `cp.async` copies; `128`,
    /// the only one `applypriority` has for now.
    Of(&'static str),
    /// A power of two, to 2 to this power: `alloca`'s alignment.
    Pow2(u32),
}

impl Imm {
    /// The values one of [`Imm::Of`] may be, and none for another.
    pub fn values(self) -> Vec<i64> {
        match self {
            Imm::Of(values) => values.split('|').filter_map(|v| v.parse().ok()).collect(),
            _ => vec![],
        }
    }
}

/// An operand's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TyRef {
    /// The type the name gives at this place among its types: 0 for the first.
    Slot(usize),
    /// This one.
    Fixed(Ty),
}

/// How many registers an operand is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Count {
    /// One.
    One,
    /// So many, taken together: `{a, b}`.
    Fixed(usize),
    /// As many as `.v2` or `.v4` say, or one.
    Vec,
}

/// The parts of a register an operand may be, as a video instruction selects them after a
/// dot: of a source, the bytes or halves it works on; of a result, those it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sel {
    /// `.bh`: a byte or a half, `.b0` to `.b3`, `.h0` or `.h1`.
    One,
    /// `.hxy`: two of the four halves of the two sources together, as `.h10` or `.h32`.
    Halves,
    /// `.bxyzw`: four of their eight bytes, as `.b3210` or `.b7654`.
    Bytes,
    /// `.hmask`: the halves of the result it writes, `.h0`, `.h1` or `.h10`.
    HalfMask,
    /// `.bmask`: the bytes, from the highest down, each once at most: `.b3210`, `.b31`.
    ByteMask,
}

impl Sel {
    /// Whether an operand of these parts may be `part`.
    pub fn takes(self, part: Part) -> bool {
        let w = part.which();
        match self {
            Sel::One => matches!(w, [x] if *x <= if part.halves { 1 } else { 3 }),
            Sel::Halves => part.halves && w.len() == 2,
            Sel::Bytes => !part.halves && w.len() == 4,
            Sel::HalfMask => part.halves && matches!(w, [0] | [1] | [1, 0]),
            Sel::ByteMask => !part.halves && w.iter().all(|&x| x <= 3) && w.is_sorted_by(|a, b| a > b),
        }
    }

    /// What they are, for an error.
    pub fn what(self) -> &'static str {
        match self {
            Sel::One => "a byte or a half of a variable here, `.b0` to `.b3`, `.h0` or `.h1`",
            Sel::Halves => "two of the four halves of the two sources here, as `.h10` or `.h32`",
            Sel::Bytes => "four of the eight bytes of the two sources here, as `.b3210` or `.b7654`",
            Sel::HalfMask => "the halves of the result it writes here, `.h0`, `.h1` or `.h10`",
            Sel::ByteMask => {
                "the bytes of the result it writes here, from `.b3` down to `.b0`, each once at most, as `.b31`"
            }
        }
    }
}

/// A part of a register, as a video instruction selects it after a dot: bytes, `b`, or halves,
/// `h`, numbered from the lowest, as `b0` and `h10` are; of two sources together, those of the
/// second after the first's, as `b7654` is the bytes of the second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    /// Whether it is halves, not bytes.
    pub halves: bool,
    /// Which, as written, and how many.
    which: [u8; 4],
    len: u8,
}

impl Part {
    /// The part `field` names, if a video instruction has it: four bytes at most, each 0 to
    /// 7, or two halves, each 0 to 3.
    pub fn parse(field: &str) -> Option<Part> {
        let (halves, digits) = match field.as_bytes() {
            [b'b', d @ ..] => (false, d),
            [b'h', d @ ..] => (true, d),
            _ => return None,
        };
        let (most, top) = if halves { (2, b'3') } else { (4, b'7') };
        if digits.is_empty() || digits.len() > most || !digits.iter().all(|d| (b'0'..=top).contains(d)) {
            return None;
        }
        let mut which = [0; 4];
        for (w, d) in which.iter_mut().zip(digits) {
            *w = d - b'0';
        }
        Some(Part { halves, which, len: digits.len() as u8 })
    }

    /// Which bytes or halves, as written.
    pub fn which(&self) -> &[u8] {
        self.which.get(..usize::from(self.len)).unwrap_or_default()
    }
}

impl fmt::Display for Part {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(if self.halves { "h" } else { "b" })?;
        self.which().iter().try_for_each(|w| write!(f, "{w}"))
    }
}

/// An operand of a form.
#[derive(Clone, Debug)]
pub struct Spec {
    /// What it is.
    pub role: Role,
    /// Its type, for a register or a value.
    pub ty: Option<TyRef>,
    /// How many.
    pub count: Count,
    /// The type of the first of so many, where it is not the type of the rest: the layer of
    /// an array, among the coordinates in a texture.
    pub lead: Option<Ty>,
    /// Whether it must be a variable, not a value known now.
    pub reg_only: bool,
    /// Whether values known now may be among its registers only beside a variable: a fragment
    /// of `mma`'s, of whose variables ptxas takes the type.
    pub one_var: bool,
    /// Whether `_` may stand for it.
    pub sink: bool,
    /// Whether it may be read inverted, `!p`.
    pub not: bool,
    /// Whether it may be negated, `-a`.
    pub neg: bool,
    /// Whether it takes no `f16x2` for an integer: ptxas 13.5 takes one for most operands of integer type, and
    /// reads its 32 bits as those of a `b32`, but not for this one.
    pub exact: bool,
    /// Whether it may be a special register, `tid.x`.
    pub sreg: bool,
    /// Whether its lead may be a special register, where the rest may not.
    pub lead_sreg: bool,
    /// Whether it is memory the kernel declares, which stands for its address there.
    pub memory: bool,
    /// What a value known now is from and to, if anything: 0 to 15 for a barrier.
    pub range: Option<(i64, i64)>,
    /// What a value known now is a multiple of: a barrier's threads are warps. A fraction is
    /// a multiple of one over it.
    pub step: Option<i64>,
    /// The bits a value known now may have, if not any: `shfl`'s clamp and segment mask.
    pub mask: Option<i64>,
    /// Whether a value known now is a fraction, more than 0 and at most 1.
    pub fraction: bool,
    /// Whether it is a mask of lanes: the bits of a value known now are the lanes of a warp that
    /// take part, and the thread that runs the instruction is among them.
    pub lanes: bool,
    /// The parts of a register it may be.
    pub part: Option<Sel>,
    /// The word the name has when it is there: the policy of `.L2::cache_hint`.
    pub when: Option<&'static str>,
    /// Whether it may be left out, at the end.
    pub optional: bool,
    /// The state space of an address, where the name gives none in its place: the mbarrier of `cp.async.bulk`'s, in
    /// shared memory.
    pub space: Option<Space>,
    /// The second of two written at once, `a|b`, and whether it may be left out.
    pub second: Option<(Box<Spec>, bool)>,
    /// What it needs where it is there, beyond what the form needs: an offset's PTX 4.3.
    pub needs: Needs,
    /// The operands in brackets of a [`Role::Handle`].
    pub inner: Vec<Spec>,
}

/// A check of a name's words together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// A vector's registers together are 128 bits or fewer.
    Vec,
    /// A conversion rounds where it must and only there, and saturates only where it can.
    Cvt,
    /// `.sys` with `.b128` needs PTX 8.4.
    B128Sys,
    /// Of the operands that may be negated, the product of the first two, which negating one
    /// of them negates, and the third are not both negated.
    Neg,
    /// A texture returns four, `.v4`, but two of `.f16x2`, `.v2`.
    Tex,
    /// An address in a state space of 64-bit addresses may be in a 32-bit variable, which the
    /// GPU extends with zeros, as PTX's ISA says of addresses.
    Addr32,
}

/// Where an address points: the state space the name gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// Any, by a generic address.
    Generic,
    /// Global memory.
    Global,
    /// The CTA's shared memory.
    Shared,
    /// The thread's own.
    Local,
    /// Constant memory.
    Const,
    /// Parameters.
    Param,
}

impl Space {
    /// Whether its addresses are 64 bits: generic and global ones are, under
    /// `.address_size 64`; the others fit 32.
    pub fn wide(self) -> bool {
        matches!(self, Space::Generic | Space::Global)
    }

    /// The state space a word of a name is, `shared` or `shared::cta`, if it is one.
    pub fn of(word: &str) -> Option<Space> {
        match word.split("::").next().unwrap_or_default() {
            "global" => Some(Space::Global),
            "shared" => Some(Space::Shared),
            "local" => Some(Space::Local),
            "const" => Some(Space::Const),
            "param" => Some(Space::Param),
            _ => None,
        }
    }

    /// What its memory is called: `constant` for `.const`, and its word for the rest.
    pub fn noun(self) -> &'static str {
        match self {
            Space::Const => "constant",
            s => s.word(),
        }
    }

    /// The word for it, as in `ld.shared`; nothing for a generic address.
    pub fn word(self) -> &'static str {
        match self {
            Space::Generic => "",
            Space::Global => "global",
            Space::Shared => "shared",
            Space::Local => "local",
            Space::Const => "const",
            Space::Param => "param",
        }
    }
}

/// A form that a name is of, with the words it took.
#[derive(Clone, Debug)]
pub struct Bound {
    /// The form.
    pub form: &'static Form,
    /// Which word each element took, by its place among [`Elem::alts`]; `None` for one the
    /// name leaves out.
    pub choice: Vec<Option<usize>>,
    /// The types the name gives, by slot.
    pub types: Vec<Ty>,
    /// What the form and its words need.
    pub needs: Needs,
}

impl Bound {
    /// The words the name took, after its first.
    pub fn words(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.form
            .elems
            .iter()
            .zip(&self.choice)
            .flat_map(|(e, c)| c.and_then(|k| e.alts.get(k)).map(|a| a.words.as_slice()))
            .flatten()
            .copied()
    }

    /// The names that ptxas 13.5 gives the parameters of the function it makes of the instruction, for operands that
    /// `given` says of by their places: none if there is no operand there, else whether it is a variable.
    pub fn params<'a>(&'a self, given: impl Fn(usize) -> Option<bool> + 'a) -> impl Iterator<Item = &'static str> + 'a {
        let holds = move |only: &Only| match *only {
            Only::Var(i) => given(i) == Some(true),
            Only::Has(i) => given(i).is_some(),
            Only::With(words) => self.has(words),
            Only::No(words) => !self.has(words),
        };
        self.form.params.iter().filter(move |(_, only)| only.iter().all(&holds)).map(|&(name, _)| name)
    }

    /// Whether the name has `words`, a word or several with a `.` between, one after another: `row.col`.
    pub fn has(&self, words: &str) -> bool {
        let (name, run): (Vec<_>, Vec<_>) = (self.words().collect(), words.split('.').collect());
        name.windows(run.len()).any(|at| at == run)
    }

    /// The type `t` is; none, for a slot the name gives no type.
    pub fn ty(&self, t: TyRef) -> Option<Ty> {
        match t {
            TyRef::Slot(i) => self.types.get(i).copied(),
            TyRef::Fixed(t) => Some(t),
        }
    }

    /// How many bytes one scalar of the data the form moves is, the 2 of `ld.global.v2.u16`, which PTX takes as two
    /// accesses of 2 bytes each: none for a form that moves no data, or a name that gives it no type.
    pub fn scalar(&self) -> Option<u64> {
        Some(u64::from(self.ty(self.form.data()?.ty?)?.bits()) / 8)
    }

    /// How many registers a vector of [`Count::Vec`] is: 2 for `.v2`, 4 for `.v4`, and 1 for
    /// a name without either.
    pub fn lanes(&self) -> usize {
        if self.has("v8") {
            8
        } else if self.has("v4") {
            4
        } else if self.has("v2") {
            2
        } else {
            1
        }
    }

    /// How many registers `spec` is: one, so many taken together, or as many as `.v2` or `.v4` say.
    pub fn count(&self, spec: &Spec) -> usize {
        match spec.count {
            Count::One => 1,
            Count::Fixed(n) => n,
            Count::Vec => self.lanes(),
        }
    }

    /// Whether an address in `space` is in a 64-bit variable: a generic or a global one is, but for a form that
    /// takes one in 32 bits, as [`Check::Addr32`] says.
    pub fn wide(&self, space: Space) -> bool {
        space.wide() && !self.form.checks.contains(&Check::Addr32)
    }

    /// The first state space the name gives, where the memory it takes the address of is:
    /// `cvta.shared`'s.
    pub fn space(&self) -> Space {
        self.words().find_map(Space::of).unwrap_or(Space::Generic)
    }

    /// Where each of its addresses points, in order: into the state space the table gives it, or the name gives in
    /// the same place among those it gives none, or the last the name gives, as `cp.async.ca.shared.global` writes
    /// shared memory and reads global; anywhere, by a generic address, if it gives none.
    pub fn spaces(&self) -> Vec<Space> {
        let given: Vec<Space> = self.words().filter_map(Space::of).collect();
        let mut place = 0;
        let addrs = self.form.operands.iter().filter(|s| matches!(s.role, Role::Addr(_)));
        addrs
            .map(|s| match s.space {
                Some(space) => space,
                None => {
                    place += 1;
                    given.get(place - 1).or(given.last()).copied().unwrap_or(Space::Generic)
                }
            })
            .collect()
    }
}

/// Every form, parsed from [`TABLE`] once. A table that does not parse has none: a test of the crate parses it and says
/// which line is wrong.
pub fn forms() -> &'static [Form] {
    static FORMS: OnceLock<Vec<Form>> = OnceLock::new();
    FORMS.get_or_init(|| parse(TABLE).unwrap_or_default())
}

/// What of PTX's for the GPUs after Ampere kernite has no form of, after the oldest GPU the ISA
/// has it for: an instruction, by its name, or a word of one kernite knows, after the instruction
/// and a dot, as `fence.async` is the `.async` of `fence.proxy.async`. A GPU with an `a` is that
/// GPU's own, and with an `f` its family's: of those, kernite writes what `sm_120` and `sm_121`
/// have, and lists the rest. The floats of 8 bits of `multimem` are listed with the family of `sm_100`, which has them:
/// `sm_120a` and `sm_121a` have them too, but not their family's target, which no list of targets says.
pub const NEWER: &str = "
sm_90a: cp.multicast::cluster
sm_107f: cp.multicast::cluster::32b cp.mbarrier::report::disabled
sm_90a: wgmma
sm_100: fabric createpolicy.fabric
sm_100a: tcgen05 cvt.rs cvt.s2f6x2
sm_100f: cp.tile::scatter4 cp.im2col::w::128 cp.cta_group::1 cp.cta_group::2
sm_100f: multimem.e4m3x4 multimem.e5m2x4 multimem.e4m3x2 multimem.e5m2x2 multimem.acc::f16
sm_100f: redux.f32 redux.abs redux.NaN
sm_107a: spcompress spdecompress
sm_107f: mbarrier.multicast::cluster::32b
sm_107f: cvt.pzo cvt.scaled::n1::ue8m0 cvt.ue5m3x2
";

/// The oldest GPU [`NEWER`] has `word` of the instruction `op` for, or the instruction if
/// `word` is empty.
fn newer(op: &str, word: &str) -> Option<&'static str> {
    NEWER.lines().filter_map(|l| l.split_once(": ")).find_map(|(gpu, items)| {
        items.split_whitespace().any(|i| i.split_once('.').unwrap_or((i, "")) == (op, word)).then_some(gpu)
    })
}

/// Why kernite has no form of what [`NEWER`] has for `gpu`, after what it is: of a GPU's own or a family's, that
/// kernite writes those of `sm_120`'s alone, and of a GPU and those after it, that kernite has none yet.
fn newer_why(gpu: &str) -> String {
    match gpu.ends_with(['a', 'f']) {
        true => format!("{gpu}, and of what some GPUs alone have, kernite writes what sm_120 and sm_121 have"),
        false => format!("{gpu} and newer, and kernite has no form of it yet"),
    }
}

/// What of PTX's kernite leaves out, and why: an instruction, by its name and no word, or a word
/// of one kernite knows.
const LEFT_OUT: &[(&str, &str, &str)] = &[(
    "txq",
    "force_unnormalized_coords",
    "asks of a sampler apart from its texture, in the independent mode, which kernite does not write",
)];

/// The forms the instruction `name` is of, its words as PTX writes them, in the order of
/// [`TABLE`]; or what is wrong with its name.
pub fn find(name: &str) -> Result<Vec<Bound>, String> {
    let mut words = name.split('.');
    let op = words.next().unwrap_or_default();
    let words: Vec<&str> = words.collect();
    let of: Vec<&'static Form> = forms().iter().filter(|f| f.op == op).collect();
    if of.is_empty() {
        if let Some((.., why)) = LEFT_OUT.iter().find(|&&(o, w, _)| o == op && w.is_empty()) {
            return Err(format!("PTX's `{op}` {why}"));
        }
        return Err(match newer(op, "") {
            Some(gpu) => format!("PTX's `{op}` is for {}", newer_why(gpu)),
            None => format!("PTX has no instruction `{op}` that kernite knows"),
        });
    }
    let mut bound = vec![];
    for &form in &of {
        let mut choice = vec![];
        if bind(&form.elems, &words, 0, &mut choice) {
            bound.push(make(form, choice));
        }
    }
    if bound.is_empty() {
        return Err(unknown(name, op, &words, &of));
    }
    let mut first = None;
    let mut kept = vec![];
    for mut b in bound {
        match check(&b, name) {
            Ok(n) => {
                b.needs = b.needs.and(n);
                kept.push(b);
            }
            Err(m) => {
                first.get_or_insert(m);
            }
        }
    }
    match (kept.is_empty(), first) {
        (true, Some(m)) => Err(m),
        _ => Ok(kept),
    }
}

/// Matches `words` from `at` with the elements after those `choice` took.
fn bind(elems: &[Elem], words: &[&str], at: usize, choice: &mut Vec<Option<usize>>) -> bool {
    let Some(e) = elems.get(choice.len()) else { return at == words.len() };
    for (k, alt) in e.alts.iter().enumerate() {
        let n = alt.words.len();
        if words.get(at..at + n) == Some(&alt.words[..]) {
            choice.push(Some(k));
            if bind(elems, words, at + n, choice) {
                return true;
            }
            choice.pop();
        }
    }
    if e.optional {
        choice.push(None);
        if bind(elems, words, at, choice) {
            return true;
        }
        choice.pop();
    }
    false
}

fn make(form: &'static Form, choice: Vec<Option<usize>>) -> Bound {
    let mut needs = form.needs;
    let mut types = vec![];
    for (e, c) in form.elems.iter().zip(&choice) {
        if let Some(alt) = c.and_then(|k| e.alts.get(k)) {
            needs = needs.and(alt.needs);
            if e.slot.is_some()
                && let Some(ty) = alt.words.first().and_then(|w| Ty::parse(w))
            {
                types.push(ty);
            }
        }
    }
    let mut b = Bound { form, choice, types, needs };
    // An address in no state space is generic, which PTX has from 2.0 on.
    if b.spaces().contains(&Space::Generic) {
        b.needs = b.needs.and(Needs { ptx: 20, ..Needs::default() });
    }
    b
}

/// Why a name of `op` is of no form, from the form it comes nearest.
fn unknown(name: &str, op: &str, words: &[&str], of: &[&'static Form]) -> String {
    let known = |w: &str| of.iter().any(|f| f.elems.iter().any(|e| e.alts.iter().any(|a| a.words.contains(&w))));
    if let Some(w) = words.iter().find(|w| !known(w)) {
        if let Some((.., why)) = LEFT_OUT.iter().find(|&&(o, x, _)| o == op && x == *w) {
            return format!("PTX's `{op}.{w}` {why}");
        }
        if let Some(gpu) = newer(op, w) {
            return format!("PTX's `{op}` takes `.{w}` on {}", newer_why(gpu));
        }
        return format!("PTX's `{op}` has no `.{w}` that kernite knows");
    }
    let mut best: Option<Near> = None;
    for f in of {
        let n = near(f, words);
        let better = match &best {
            None => true,
            Some(b) => n.distance < b.distance || (n.distance == b.distance && n.why().is_some() && b.why().is_none()),
        };
        if better {
            best = Some(n);
        }
    }
    let Some(n) = best else { return format!("PTX has no `{op}` that kernite knows") };
    let canon = n.canon.join(".");
    if n.distance == 0 {
        return format!("PTX writes `{name}` as `{canon}`, its words in that order");
    }
    match (n.missing.as_slice(), n.extra.as_slice()) {
        ([e], []) => match n.why() {
            Some("round") => {
                format!("`{name}` leaves ptxas to choose how it rounds, and to fuse it; say so: `{canon}`")
            }
            Some("half") => {
                format!(
                    "`{name}` keeps the low half of the product, the high or both: `{op}.lo`, `{op}.hi`, `{op}.wide`"
                )
            }
            Some("cmp") => format!("`{name}` names one comparison, as in `{canon}`"),
            Some("sync") => format!(
                "`{name}` is deprecated since PTX 6.0, and `ptxas` refuses it from PTX 6.4 on `sm_70` and newer, \
                 where the threads of a warp need not run together: `{canon}` takes a mask of lanes, the threads \
                 that take part, as its last operand"
            ),
            _ => {
                let alts: Vec<String> = e.alts.iter().map(|a| format!("`.{}`", a.words.join("."))).collect();
                let what = match alts.as_slice() {
                    [one] => one.clone(),
                    _ => format!("one of {}", alts.join(", ")),
                };
                format!("`{name}` leaves out {what}: `{canon}`")
            }
        },
        ([], [w]) => format!("PTX's `{op}` takes no `.{w}` with the rest of `{name}`: `{canon}`"),
        _ => format!("`{name}` is no form of `{op}` that kernite knows; the nearest is `{canon}`"),
    }
}

/// How near a name's words come to a form: what it would be with the fewest words added or
/// taken away.
struct Near {
    distance: usize,
    canon: Vec<&'static str>,
    missing: Vec<&'static Elem>,
    extra: Vec<String>,
}

impl Near {
    fn why(&self) -> Option<&'static str> {
        match self.missing.as_slice() {
            [e] if self.extra.is_empty() => e.why,
            _ => None,
        }
    }
}

fn near(form: &'static Form, words: &[&str]) -> Near {
    let mut left: Vec<&str> = words.to_vec();
    let (mut canon, mut missing, mut short) = (vec![form.op], vec![], 0);
    for e in &form.elems {
        // A type is the next the name has, where it may be: each says what it is of in its
        // place, as `tld4.r.2d.v4.f32.s32` writes `f32`s of `s32` coordinates.
        let next = left.iter().find(|w| Ty::parse(w).is_some());
        let typed = e.slot.and(next).and_then(|w| e.alts.iter().find(|a| a.words == [*w]));
        let mut best: Option<(usize, &Alt)> = typed.map(|a| (1, a));
        if typed.is_none() {
            for a in &e.alts {
                let k = a.words.iter().filter(|w| left.contains(w)).count();
                if best.is_none_or(|(b, _)| k > b) {
                    best = Some((k, a));
                }
            }
        }
        let Some((k, a)) = best else { continue };
        if k == 0 && e.optional {
            continue;
        }
        for w in &a.words {
            match left.iter().position(|x| x == w) {
                Some(p) => {
                    left.remove(p);
                }
                None => short += 1,
            }
        }
        if k < a.words.len() {
            missing.push(e);
        }
        canon.extend(&a.words);
    }
    Near { distance: left.len() + short, canon, missing, extra: left.into_iter().map(String::from).collect() }
}

/// What `b`'s checks need, or why its words cannot go together.
fn check(b: &Bound, name: &str) -> Result<Needs, String> {
    let mut needs = Needs::default();
    let first = b.types.first().copied();
    for c in &b.form.checks {
        match (c, first) {
            (Check::Vec, Some(t)) => {
                let bits = b.lanes() as u32 * t.bits();
                let op = b.form.op;
                let global = b.spaces().iter().all(|s| matches!(s, Space::Global | Space::Generic));
                if b.has("v8") && t.bits() != 32 {
                    return Err(format!(
                        "`{name}` moves eight values at once, which the ISA has of 32 bits alone, as `.v8.b32`"
                    ));
                }
                if matches!((b.lanes(), t.bits()), (8, 32) | (4, 64)) && (op == "ld" || op == "st") {
                    if !global {
                        return Err(format!(
                            "`{name}` moves 256 bits at once, which PTX's `{op}` does in global memory alone: a vector \
                             of 128 bits at most here, as `.v4.b32` or `.v2.b64`"
                        ));
                    }
                    needs = needs.and(Needs { ptx: 88, sm: 100, ..Needs::default() });
                } else if bits > 128 {
                    let wider = match op {
                        "ld" | "st" => ", but for global memory on sm_100 and newer, `.v8.b32` or `.v4.b64`",
                        _ => "",
                    };
                    return Err(format!(
                        "`{name}` moves {bits} bits at once; a vector of PTX's holds 128 at most, as `.v4.b32` or \
                         `.v2.b64`{wider}"
                    ));
                }
                if ["L2::evict_normal", "L2::evict_first", "L2::evict_last"].iter().any(|w| b.has(w)) && bits != 256 {
                    return Err(format!(
                        "`{name}` gives L2 an eviction priority, which PTX's `{op}` takes of 256 bits at once alone, \
                         as `.v8.b32` or `.v4.b64`"
                    ));
                }
            }
            (Check::B128Sys, Some(t)) => {
                if b.has("sys") && t == Ty::B128 {
                    needs = needs.and(Needs { ptx: 84, ..Needs::default() });
                }
            }
            (Check::Cvt, _) => needs = needs.and(cvt(b, name)?),
            (Check::Tex, Some(ty)) => {
                let t = ty.name();
                match (b.has("v2"), ty == Ty::F16x2) {
                    (true, false) => {
                        return Err(format!(
                            "`{name}` returns four of {}, `.v4`; two only of an `f16x2`, `.v2`",
                            with_article(t)
                        ));
                    }
                    (false, true) => {
                        return Err(format!("`{name}` returns two of an `f16x2`, `.v2`; four only of another type"));
                    }
                    _ => {}
                }
            }
            // Of the operands, which the target checks; or of a type, which a form that has such a check always has one
            // of.
            (Check::Neg | Check::Addr32 | Check::Vec | Check::B128Sys | Check::Tex, _) => {}
        }
    }
    Ok(needs)
}

/// PTX's rules for `cvt` between integers and floats: it rounds where it loses precision,
/// to an integer from a float, and only there or where it rounds a float to an integral
/// value; it flushes subnormals only of an `f32`; and it saturates only where the result can
/// fall outside what its type holds. What it needs beyond its words: ptxas takes `.ftz` from
/// PTX 1.4 on, but with a few conversions from 1.5.
fn cvt(b: &Bound, name: &str) -> Result<Needs, String> {
    let &[d, a, ..] = b.types.as_slice() else { return Ok(Needs::default()) };
    let float = |t: Ty| t.kind() == Kind::Float;
    let irnd = ["rni", "rzi", "rmi", "rpi"].into_iter().find(|w| b.has(w));
    let frnd = ["rn", "rz", "rm", "rp"].into_iter().find(|w| b.has(w));
    let plain = format!("cvt.{}.{}", d.name(), a.name());
    match (float(d), float(a)) {
        (false, false) if irnd.is_some() || frnd.is_some() => {
            return Err(format!("`{name}` converts an integer to an integer, which does not round: `{plain}`"));
        }
        (false, true) if irnd.is_none() => {
            return Err(format!(
                "`{name}` converts a float to an integer, so it says how it rounds to one: `cvt.rni.{}.{}` to \
                 the nearest, `cvt.rzi` toward zero",
                d.name(),
                a.name()
            ));
        }
        (true, false) if frnd.is_none() => {
            return Err(format!(
                "`{name}` converts an integer to a float, so it says how it rounds: `cvt.rn.{}.{}`",
                d.name(),
                a.name()
            ));
        }
        (true, true) if d.bits() < a.bits() && frnd.is_none() => {
            return Err(format!(
                "`{name}` loses precision, so it says how it rounds: `cvt.rn.{}.{}`",
                d.name(),
                a.name()
            ));
        }
        (true, true) if d.bits() == a.bits() && frnd.is_some() => {
            return Err(format!(
                "`{name}` loses no precision, so it does not round, but it may round to an integral value: \
                 `cvt.rni.{}.{}`",
                d.name(),
                a.name()
            ));
        }
        (true, true) if d.bits() > a.bits() && (frnd.is_some() || irnd.is_some()) => {
            return Err(format!("`{name}` loses no precision, so it does not round: `{plain}`"));
        }
        (true, false) | (false, false) if irnd.is_some() => {
            return Err(format!("`{name}` rounds to an integer only from a float"));
        }
        (false, true) if frnd.is_some() => {
            return Err(format!("`{name}` rounds a float to an integer: `.rni`, `.rzi`, `.rmi` or `.rpi`"));
        }
        _ => {}
    }
    if b.has("ftz") && d != Ty::F32 && a != Ty::F32 {
        return Err(format!("`.ftz` flushes the subnormals of an `f32`, and `{name}` has none"));
    }
    if b.has("sat") && !float(d) && !float(a) && holds(d, a) {
        return Err(format!("`{name}` has nothing to saturate: {} holds every `{}`", with_article(d.name()), a.name()));
    }
    let later = [(Ty::F64, Ty::F32), (Ty::F32, Ty::S8), (Ty::F32, Ty::U8), (Ty::S64, Ty::F32), (Ty::U64, Ty::F32)];
    Ok(match b.has("ftz") && later.contains(&(d, a)) {
        true => Needs { ptx: 15, ..Needs::default() },
        false => Needs::default(),
    })
}

/// Whether every value of the integer type `a` is one of `d`.
fn holds(d: Ty, a: Ty) -> bool {
    match (d.kind(), a.kind()) {
        (x, y) if x == y => d.bits() >= a.bits(),
        (Kind::Signed, Kind::Unsigned) => d.bits() > a.bits(),
        _ => false,
    }
}

/// A special register: its name as an instruction's operand writes it, `tid.x`, its type,
/// and what it needs.
#[derive(Clone, Debug)]
pub struct Sreg {
    /// Its name, without PTX's `%`.
    pub name: String,
    /// Its type.
    pub ty: Ty,
    /// What reading it needs.
    pub needs: Needs,
    /// The fewest bits `mov` may read of it, which PTX allows of the registers that were once narrower: 16 for `tid.x`.
    pub fewest: u32,
}

impl Sreg {
    /// Whether an instruction of type `t` reads it: one of the type it is, by PTX's rules, or one that reads fewer of
    /// its bits, [`Sreg::narrowed`]. In a `vector` a float goes too, as `ptxas` reads the register by its size alone,
    /// as bits: a float of as many bits, or, if `wide`, of no more, as `st.global.v2.f32` takes `(f, tid.x)` and
    /// `(gridid, gridid)`.
    pub fn read_as(&self, t: Ty, wide: bool, vector: bool) -> bool {
        let bits = self.ty.bits();
        let float = vector && t.kind() == Kind::Float && if wide { t.bits() <= bits } else { t.bits() == bits };
        float || self.ty.fits(t) || self.narrowed(t, wide)
    }

    /// Whether an instruction of type `t` reads fewer bits of it than it has: an integer, or bits, of fewer bits, down
    /// to [`Sreg::fewest`], as `mov.u32(n, gridid)` reads 32 of the 64, or, if `wide`, as `cvt`, `st` and `sust` take a
    /// register wider than their type, of any fewer: `cvt.u32.u8(i, laneid)`.
    pub fn narrowed(&self, t: Ty, wide: bool) -> bool {
        let fewest = if wide { 0 } else { self.fewest };
        t.kind() != Kind::Float && t.kind() != Kind::Pred && (fewest..self.ty.bits()).contains(&t.bits())
    }
}

/// Every special register kernite knows.
pub fn sregs() -> &'static [Sreg] {
    static SREGS: OnceLock<Vec<Sreg>> = OnceLock::new();
    SREGS.get_or_init(|| {
        let mut out = vec![];
        let mut add = |name: String, ty: Ty, ptx: u32, sm: u32, fewest: u32| {
            out.push(Sreg { name, ty, needs: Needs { ptx, sm, ..Needs::default() }, fewest });
        };
        for v in ["tid", "ntid", "ctaid", "nctaid"] {
            for c in ["x", "y", "z"] {
                add(format!("{v}.{c}"), Ty::U32, 10, 0, 16);
            }
        }
        add("gridid".into(), Ty::U64, 10, 0, 16);
        add("clock".into(), Ty::U32, 10, 0, 32);
        for i in 0..32 {
            add(format!("envreg{i}"), Ty::B32, 10, 0, 32);
        }
        for n in ["laneid", "warpid", "smid"] {
            add(n.into(), Ty::U32, 13, 0, 32);
        }
        for n in ["nwarpid", "nsmid", "lanemask_eq", "lanemask_le", "lanemask_lt", "lanemask_ge", "lanemask_gt"] {
            add(n.into(), Ty::U32, 20, 0, 32);
        }
        add("clock64".into(), Ty::U64, 20, 0, 64);
        add("clock_hi".into(), Ty::U32, 50, 0, 32);
        // On an RTX 3050 (`sm_86`), with NVIDIA's open kernel module 620.70.06 and CUDA 13.5, a kernel's first reads of
        // `%globaltimer` are now and then wrong: from none to 17 in 5000000 launches of one kernel, in different runs.
        // They give the time with its top bits wrong and its low 32 bits right, until the value next changes. A start
        // taken at one of them makes a wait by the clock end at once, or never: a kernel that waits takes its start
        // from the first read after the value changes.
        add("globaltimer".into(), Ty::U64, 31, 30, 64);
        add("globaltimer_lo".into(), Ty::U32, 31, 30, 32);
        add("globaltimer_hi".into(), Ty::U32, 31, 30, 32);
        for i in 0..8 {
            add(format!("pm{i}"), Ty::U32, if i < 4 { 13 } else { 30 }, 0, 32);
            add(format!("pm{i}_64"), Ty::U64, 40, 50, 64);
        }
        add("total_smem_size".into(), Ty::U32, 41, 0, 32);
        add("dynamic_smem_size".into(), Ty::U32, 41, 0, 32);
        for n in ["begin", "end", "cap", "0", "1"] {
            add(format!("reserved_smem_offset_{n}"), Ty::B32, 76, 80, 32);
        }
        add("current_graph_exec".into(), Ty::U64, 80, 50, 64);
        for v in ["clusterid", "nclusterid", "cluster_ctaid", "cluster_nctaid"] {
            for c in ["x", "y", "z"] {
                add(format!("{v}.{c}"), Ty::U32, 78, 90, 32);
            }
        }
        for n in ["cluster_ctarank", "cluster_nctarank"] {
            add(n.into(), Ty::U32, 78, 90, 32);
        }
        add("is_explicit_cluster".into(), Ty::Pred, 78, 90, 1);
        add("aggr_smem_size".into(), Ty::U32, 81, 90, 32);
        out
    })
}

/// The special register `name`, if it is one.
pub fn sreg(name: &str) -> Option<&'static Sreg> {
    sregs().iter().find(|s| s.name == name)
}

/// Why kernite reads neither `%perctamemoryoffset` nor `%perctamemorysize`.
const PER_CTA: &str = "a kernel has it only with the directive `.minperctamemory`, which kernite does not write";

/// The special registers of PTX's that kernite reads none of, and why.
const BEYOND: &[(&str, &str)] = &[("perctamemoryoffset", PER_CTA), ("perctamemorysize", PER_CTA)];

/// Why kernite reads no special register `name`, `clusterid.x`, if it is one of PTX's.
pub fn beyond(name: &str) -> Option<String> {
    let first = name.split('.').next().unwrap_or(name);
    BEYOND.iter().find(|(n, _)| *n == first).map(|&(_, why)| why.to_string())
}

/// Whether a register named `name` would be one of PTX's special registers, or of their
/// vectors: `%tid` is, and so are those kernite reads none of.
pub fn reserved(name: &str) -> bool {
    BEYOND.iter().any(|(n, _)| *n == name) || sregs().iter().any(|s| s.name.split('.').next() == Some(name))
}

/// The forms of `text`, or the first line that is no form, and why.
fn parse(text: &'static str) -> Result<Vec<Form>, String> {
    let mut macros: Vec<(&'static str, Vec<Elem>)> = vec![];
    let mut operands: Vec<(&'static str, &'static str)> = vec![];
    let mut forms = vec![];
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(def) = line.strip_prefix('$') {
            if let Some((name, ops)) = def.split_once(" : ") {
                // `$U` is an operand a special register may be.
                if Ty::parse(name).is_some() || ["T", "U", "V", "W"].contains(&name) {
                    return Err(format!("`{line}` is a type"));
                }
                operands.push((name, ops));
                continue;
            }
            let (name, elem) = def.split_once(" = ").ok_or_else(|| format!("`{line}` defines `$name = ..`"))?;
            let (op, elems) = name_of(elem, &macros)?;
            if !op.is_empty() {
                return Err(format!("`{line}` is elements, not a name"));
            }
            macros.push((name, elems));
            continue;
        }
        forms.push(form(line, &macros, &operands)?);
    }
    Ok(forms)
}

fn form(
    line: &'static str,
    macros: &[(&'static str, Vec<Elem>)],
    operand_macros: &[(&'static str, &'static str)],
) -> Result<Form, String> {
    let (name, rest) = match line.split_once(" : ") {
        Some((name, rest)) => (name, rest),
        None => line.split_once(' ').unwrap_or((line, "")),
    };
    let (op, mut elems) = name_of(name, macros)?;
    let mut slot = 0;
    for e in &mut elems {
        if e.alts.iter().all(|a| matches!(a.words.as_slice(), [w] if Ty::parse(w).is_some())) {
            if e.optional {
                return Err(format!("`{line}`: a type is not to be left out"));
            }
            e.slot = Some(slot);
            slot += 1;
        }
    }
    let mut tokens = vec![];
    for token in rest.split_whitespace() {
        let m = token.trim_end_matches(',').strip_prefix('$');
        match operand_macros.iter().find(|(name, _)| Some(*name) == m) {
            Some((_, ops)) => tokens.extend(ops.split_whitespace()),
            None => tokens.push(token),
        }
    }
    let (mut operands, mut needs, mut wide, mut checks) = (vec![], Needs::default(), false, vec![]);
    let mut params = vec![];
    for token in tokens {
        if let Some(r) = token.strip_prefix('@') {
            needs = needs.and(req(r, line)?);
        } else if let Some(names) = token.strip_prefix("+params=") {
            for name in names.split(',') {
                let mut parts = name.split(':');
                let (name, only) = (parts.next().unwrap_or_default(), parts.map(|only| only_of(only, line)));
                params.push((name, only.collect::<Result<Vec<_>, _>>()?));
            }
        } else if let Some(c) = token.strip_prefix('+') {
            match c {
                "wide" => wide = true,
                "vec" => checks.push(Check::Vec),
                "cvt" => checks.push(Check::Cvt),
                "b128sys" => checks.push(Check::B128Sys),
                "neg" => checks.push(Check::Neg),
                "tex" => checks.push(Check::Tex),
                "addr32" => checks.push(Check::Addr32),
                _ => return Err(format!("`{line}`: no check `+{c}`")),
            }
        } else {
            operands.push(spec(token.trim_end_matches(','), line)?);
        }
    }
    for s in &operands {
        if let Some(TyRef::Slot(i)) = s.ty
            && i >= slot
        {
            return Err(format!("`{line}` has no type {i}"));
        }
    }
    if needs.ptx == 0 {
        return Err(format!("`{line}` says the version of PTX it needs, `@1.0` for any"));
    }
    Ok(Form { op, elems, operands, needs, wide, checks, params, line })
}

/// What `only` says of an instruction in the line `line`: `var0`, `has1`, `with-sp` or `no-aligned`.
fn only_of(only: &'static str, line: &str) -> Result<Only, String> {
    let place = |digits: &str| digits.parse().map_err(|_| format!("`{line}`: no place `{digits}`"));
    match (only.strip_prefix("var"), only.strip_prefix("has"), only.strip_prefix("with-"), only.strip_prefix("no-")) {
        (Some(place_), ..) => place(place_).map(Only::Var),
        (_, Some(place_), ..) => place(place_).map(Only::Has),
        (.., Some(words), _) => Ok(Only::With(words)),
        (.., Some(words)) => Ok(Only::No(words)),
        _ => Err(format!("`{line}`: no condition `{only}`")),
    }
}

/// `s` split before the first of its characters that `stop` says ends it: all of `s` and nothing more, if none does.
fn split_when(s: &str, stop: impl Fn(char) -> bool) -> (&str, &str) {
    s.find(stop).and_then(|at| s.split_at_checked(at)).unwrap_or((s, ""))
}

/// The first word of `s` and the elements after it.
fn name_of(s: &'static str, macros: &[(&'static str, Vec<Elem>)]) -> Result<(&'static str, Vec<Elem>), String> {
    let past_word = |c: char| !(c.is_ascii_alphanumeric() || c == '_');
    let (op, mut rest) = split_when(s, past_word);
    let mut elems: Vec<Elem> = vec![];
    while let Some(c) = rest.chars().next() {
        let tail = rest.strip_prefix(c).unwrap_or_default();
        match c {
            '.' => {
                let (alt, r) = alt_of(rest, true, s)?;
                elems.push(Elem { alts: vec![alt], optional: false, slot: None, why: None });
                rest = r;
            }
            '{' | '(' => {
                let close = if c == '{' { '}' } else { ')' };
                let (inside, after) = tail.split_once(close).ok_or_else(|| format!("`{s}`: `{c}` is not closed"))?;
                let mut alts = vec![];
                for a in inside.split('|') {
                    let (alt, r) = alt_of(a, false, s)?;
                    if !r.is_empty() {
                        return Err(format!("`{s}`: `{a}` is one choice"));
                    }
                    alts.push(alt);
                }
                elems.push(Elem { alts, optional: c == '{', slot: None, why: None });
                rest = after;
            }
            '$' => {
                let (m, after) = split_when(tail, past_word);
                let (_, more) = macros.iter().find(|(n, _)| *n == m).ok_or_else(|| format!("`{s}`: no `${m}`"))?;
                elems.extend(more.iter().cloned());
                rest = after;
            }
            '~' => {
                let (why, after) = split_when(tail, |c| !c.is_ascii_alphabetic());
                let last = elems.last_mut().ok_or_else(|| format!("`{s}`: `~` follows an element"))?;
                last.why = Some(why);
                rest = after;
            }
            _ => return Err(format!("`{s}`: `{rest}` is no element")),
        }
    }
    Ok((op, elems))
}

/// One choice, `.a.b@7.0@sm80`, and what follows it: its first word only, if `one`.
fn alt_of(s: &'static str, one: bool, line: &str) -> Result<(Alt, &'static str), String> {
    let mut rest = s;
    let mut words = vec![];
    while let Some(r) = rest.strip_prefix('.') {
        let (word, after) = split_when(r, |c| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'));
        words.push(word);
        rest = after;
        if one {
            break;
        }
    }
    if words.is_empty() {
        return Err(format!("`{line}`: `{s}` has no word"));
    }
    let mut needs = Needs::default();
    // What follows the digits that `s` starts with.
    fn after_digits(s: &str) -> &str {
        split_when(s, |c| !c.is_ascii_digit()).1
    }
    while let Some(r) = rest.strip_prefix('@') {
        // A GPU, `sm80`, the GPUs whose own targets have it, `sm100f+120f`, or a version, `7.8` or `7`.
        let after = match r.strip_prefix("sm") {
            Some(number) => split_when(number, |c| !(c.is_ascii_digit() || matches!(c, 'a' | 'f' | '+'))).1,
            None => {
                let major = after_digits(r);
                major.strip_prefix('.').map_or(major, after_digits)
            }
        };
        needs = needs.and(req(r.strip_suffix(after).unwrap_or(r), line)?);
        rest = after;
    }
    Ok((Alt { words, needs }, rest))
}

/// A requirement after `@`: `7.8`, `sm80`, or the targets of GPUs with instructions of their own that have it, of
/// one letter, `sm100f+110f+120f`: a family's, `sm120f`, which its GPUs from `sm_120` on have, or a GPU's alone,
/// `sm120a`.
fn req(r: &str, line: &str) -> Result<Needs, String> {
    let num = |s: &str| s.parse::<u32>().map_err(|_| format!("`{line}`: `@{r}` is no requirement"));
    let gpu = |s: &str| {
        let sm = num(s)?;
        if GPUS.iter().any(|&(g, _)| g == sm) {
            Ok(sm)
        } else {
            Err(format!("`{line}`: `@{r}` is no GPU kernite writes for"))
        }
    };
    let version = |s: &str| -> Result<u32, String> {
        let (major, minor) = s.split_once('.').ok_or_else(|| format!("`{line}`: `@{r}` is no version"))?;
        Ok(num(major)? * 10 + num(minor)?)
    };
    let Some(sm) = r.strip_prefix("sm") else { return Ok(Needs { ptx: version(r)?, ..Needs::default() }) };
    if !sm.ends_with(['a', 'f']) {
        return Ok(Needs { sm: gpu(sm)?, ..Needs::default() });
    }
    let mut needs = Needs { own: Some(0), ..Needs::default() };
    for (k, target) in sm.split('+').enumerate() {
        let (number, letter) = target.split_at_checked(target.len().saturating_sub(1)).unwrap_or_default();
        let g = num(number)?;
        if !OWN.iter().any(|&(o, ..)| o == g)
            || (k > 0 && needs.alone != (letter == "a"))
            || !matches!(letter, "a" | "f")
        {
            return Err(format!(
                "`{line}`: `@{r}` is no list of targets of GPUs with instructions of their own, of one letter"
            ));
        }
        needs.alone = letter == "a";
        // A family's target is of the GPU and those after it of its family, a GPU's own of it alone.
        let has = |&(o, ..): &(u32, u32, u32)| o == g || (letter == "f" && o / 10 == g / 10 && o > g);
        needs.own = Some(
            OWN.iter().enumerate().filter(|&(_, o)| has(o)).fold(needs.own.unwrap_or(0), |bits, (i, _)| bits | 1 << i),
        );
    }
    Ok(needs)
}

/// An operand, as [`TABLE`] writes it.
fn spec(s: &'static str, line: &str) -> Result<Spec, String> {
    let (when, s) = match s.strip_prefix('{') {
        Some(r) => {
            let (w, r) = r.split_once('}').ok_or_else(|| format!("`{line}`: `{s}` is not closed"))?;
            (Some(w), r)
        }
        None => (None, s),
    };
    let (optional, s) = match s.strip_suffix('?') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let mut first = if let Some((a, b)) = s.split_once("[|") {
        let mut first = one(a, line)?;
        first.second = Some((Box::new(one(b.trim_suffix(']'), line)?), true));
        first
    } else if let Some((a, b)) = s.split_once('|').filter(|_| !s.starts_with(['[', '#'])) {
        let mut first = one(a, line)?;
        first.second = Some((Box::new(one(b, line)?), false));
        first
    } else {
        one(s, line)?
    };
    first.when = when;
    first.optional = optional;
    Ok(first)
}

fn one(s: &'static str, line: &str) -> Result<Spec, String> {
    let (s, needs) = match s.split_once('@') {
        Some((s, r)) => {
            let mut needs = Needs::default();
            for r in r.split('@') {
                needs = needs.and(req(r, line)?);
            }
            (s, needs)
        }
        None => (s, Needs::default()),
    };
    let mut spec = Spec {
        role: Role::Src,
        ty: None,
        count: Count::One,
        lead: None,
        reg_only: false,
        one_var: false,
        sink: false,
        not: false,
        neg: false,
        exact: false,
        sreg: false,
        lead_sreg: false,
        memory: false,
        range: None,
        step: None,
        mask: None,
        fraction: false,
        lanes: false,
        part: None,
        when: None,
        optional: false,
        space: None,
        second: None,
        needs,
        inner: vec![],
    };
    // `[X:shared]` is an address of shared memory, whatever the name says.
    let s = match s.split_once(':').filter(|(a, _)| matches!(*a, "[R" | "[W" | "[X")) {
        Some((a, r)) => {
            let space = r.strip_suffix(']').and_then(Space::of);
            spec.space = Some(space.ok_or_else(|| format!("`{line}`: `{s}` names no state space"))?);
            match a {
                "[R" => "[R]",
                "[W" => "[W]",
                _ => "[X]",
            }
        }
        None => s,
    };
    let num = |n: &str| n.parse::<i64>().map_err(|_| format!("`{line}`: `{s}` has no number `{n}`"));
    match s {
        "[R]" => spec.role = Role::Addr(Access::Read),
        "[W]" => spec.role = Role::Addr(Access::Write),
        "[X]" => spec.role = Role::Addr(Access::ReadWrite),
        "lab" => spec.role = Role::Label,
        "labs" => spec.role = Role::Labels,
        "fn" => spec.role = Role::Func,
        "lanes" => {
            spec.ty = Some(TyRef::Fixed(Ty::U32));
            spec.range = Some((1, u32::MAX.into()));
            spec.lanes = true;
            spec.exact = true;
        }
        "#" => spec.role = Role::Imm(Imm::Bits(32)),
        _ if let Some(inner) = s.strip_prefix('[') => {
            let inner = inner.strip_suffix(']').ok_or_else(|| format!("`{line}`: `{s}` is not closed"))?;
            spec.role = Role::Handle;
            for o in inner.split(',') {
                spec.inner.push(one(o, line)?);
            }
        }
        _ if let Some(r) = s.strip_prefix('#') => {
            spec.role = Role::Imm(if let Some(n) = r.strip_prefix('=') {
                for v in n.split('|') {
                    num(v)?;
                }
                Imm::Of(n)
            } else if let Some(n) = r.strip_prefix('^') {
                Imm::Pow2(num(n)? as u32)
            } else {
                Imm::Bits(num(r)? as u32)
            });
        }
        _ => {
            let mut t = s;
            while let Some(c) = t.chars().next().filter(|c| "=%^_!-$&~".contains(*c)) {
                match c {
                    '=' => spec.role = Role::Dst,
                    '%' => spec.reg_only = true,
                    '^' => spec.one_var = true,
                    '_' => spec.sink = true,
                    '!' => spec.not = true,
                    '-' => spec.neg = true,
                    '~' => spec.exact = true,
                    '&' => spec.memory = true,
                    _ => spec.sreg = true,
                }
                t = t.strip_prefix(c).unwrap_or_default();
            }
            if let Some((lead, r)) = t.split_once('+') {
                let lead = match lead.strip_suffix('$') {
                    Some(l) => {
                        spec.lead_sreg = true;
                        l
                    }
                    None => lead,
                };
                spec.lead = Some(Ty::parse(lead).ok_or_else(|| format!("`{line}`: `{lead}` is no type"))?);
                t = r;
            }
            if let Some((ty, r)) = t.split_once("{.") {
                let sel = match r.strip_suffix('}') {
                    Some("bh") => Sel::One,
                    Some("hxy") => Sel::Halves,
                    Some("bxyzw") => Sel::Bytes,
                    Some("hmask") => Sel::HalfMask,
                    Some("bmask") => Sel::ByteMask,
                    _ => return Err(format!("`{line}`: `{s}` has no parts that kernite knows")),
                };
                spec.part = Some(sel);
                t = ty;
            }
            if let Some((ty, n)) = t.split_once('/') {
                spec.step = Some(num(n)?);
                t = ty;
            }
            if let Some((ty, m)) = t.split_once('&') {
                let m = m.strip_prefix("0x").and_then(|m| i64::from_str_radix(m, 16).ok());
                spec.mask = Some(m.ok_or_else(|| format!("`{line}`: `{s}` has no mask in hex, `&0x1f1f`"))?);
                t = ty;
            }
            if let Some((ty, r)) = t.split_once('[') {
                let range = r.strip_suffix(']').and_then(|r| r.split_once(','));
                let (lo, hi) = range.ok_or_else(|| format!("`{line}`: `{s}` has no range, `[lo,hi]`"))?;
                spec.range = Some((num(lo)?, num(hi)?));
                t = ty;
            }
            if let Some(ty) = t.strip_suffix("(0,1]") {
                spec.fraction = true;
                t = ty;
            }
            let (ty, count) = match t.split_once('*') {
                Some((ty, "v")) => (ty, Count::Vec),
                Some((ty, n)) => {
                    (ty, Count::Fixed(n.parse().map_err(|_| format!("`{line}`: `{s}` has no count `{n}`"))?))
                }
                None => (t, Count::One),
            };
            let count = match (count, spec.lead) {
                (_, None) => count,
                (Count::Fixed(n), Some(_)) => Count::Fixed(n + 1),
                _ => return Err(format!("`{line}`: `{s}` leads so many taken together, `u32+T*3`")),
            };
            // `=_` is a result the instruction gives back to `_` alone, of no type.
            if ty.is_empty() && spec.role == Role::Dst && spec.sink {
                return Ok(spec);
            }
            spec.ty = Some(match ty {
                "T" => TyRef::Slot(0),
                "U" => TyRef::Slot(1),
                "V" => TyRef::Slot(2),
                "W" => TyRef::Slot(3),
                _ => TyRef::Fixed(Ty::parse(ty).ok_or_else(|| format!("`{line}`: `{ty}` is no type"))?),
            });
            spec.count = count;
        }
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    #[test]
    fn the_table_parses() -> Result {
        let names = parse(TABLE)?.len();
        assert!(names > 500, "{names} names");
        Ok(())
    }

    /// What a load, a store and the like reach is the size of their data, and a form with data of no type would
    /// reach one byte, which no alignment is of: the table gives each form its data, and a type for it.
    #[test]
    fn the_data_of_a_load_or_a_store_has_a_type() {
        for form in forms().iter().filter(|f| matches!(f.op, "ld" | "st" | "atom" | "red" | "wmma")) {
            assert!(form.data().is_some_and(|s| s.ty.is_some()), "`{}` has no data of a type", form.line);
        }
    }

    /// A line of the table that is no form is the first error, and says what is wrong with it.
    #[test]
    fn a_table_that_is_no_table_says_which_line_and_why() {
        let wrong = |text: &'static str| parse(text).err();
        assert_eq!(wrong("$u32 : r"), Some("`$u32 : r` is a type".into()));
        assert_eq!(wrong("$m"), Some("`$m` defines `$name = ..`".into()));
        assert_eq!(wrong("$m = add"), Some("`$m = add` is elements, not a name".into()));
        assert_eq!(wrong("add{.u32 @1.0"), Some("`add{.u32`: `{` is not closed".into()));
        assert_eq!(wrong("add{.a,b|.c} @1.0"), Some("`add{.a,b|.c}`: `.a,b` is one choice".into()));
        assert_eq!(wrong("add$no @1.0"), Some("`add$no`: no `$no`".into()));
        assert_eq!(wrong("add~x @1.0"), Some("`add~x`: `~` follows an element".into()));
        assert_eq!(wrong("add@@"), Some("`add@@`: `@@` is no element".into()));
        assert_eq!(wrong("add.t @1.0 +no"), Some("`add.t @1.0 +no`: no check `+no`".into()));
        assert_eq!(wrong("add @1.x"), Some("`add @1.x`: `@1.x` is no requirement".into()));
        assert_eq!(wrong("add @1"), Some("`add @1`: `@1` is no version".into()));
        assert_eq!(wrong("add @sm1"), Some("`add @sm1`: `@sm1` is no GPU kernite writes for".into()));
        assert_eq!(wrong("add"), Some("`add` says the version of PTX it needs, `@1.0` for any".into()));
        assert_eq!(wrong("add =u9 @1.0"), Some("`add =u9 @1.0`: `u9` is no type".into()));
        assert_eq!(wrong("add =u32[1 @1.0"), Some("`add =u32[1 @1.0`: `=u32[1` has no range, `[lo,hi]`".into()));
        assert_eq!(wrong("add =u32[a,2] @1.0"), Some("`add =u32[a,2] @1.0`: `=u32[a,2]` has no number `a`".into()));
        assert_eq!(
            wrong("add =u32&1f @1.0"),
            Some("`add =u32&1f @1.0`: `=u32&1f` has no mask in hex, `&0x1f1f`".into())
        );
        assert_eq!(wrong("add =u32*x @1.0"), Some("`add =u32*x @1.0`: `=u32*x` has no count `x`".into()));
        assert_eq!(
            wrong("add =u32{.q} @1.0"),
            Some("`add =u32{.q} @1.0`: `=u32{.q}` has no parts that kernite knows".into())
        );
        assert_eq!(wrong("add =T,U @1.0"), Some("`add =T,U @1.0`: `T,U` is no type".into()));
        assert_eq!(wrong("# a comment\n\nnop @1.0"), None);
    }
}
