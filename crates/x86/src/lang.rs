//! x86-64 as the language writes it: [`Kernel`] is the [`Target`] that checks each call
//! against the forms x86 has for its instruction, which [`forms`] holds, and builds the program
//! the builder would.
//!
//! The types are `gpr`, `ymm` and `xmm`, and the views `v.ymm`, `v.xmm`, `g.r32`, `g.r16` and
//! `g.r8`. A write to a vector's `xmm` or to a gpr's `r32` clears the rest of the register, as
//! the machine's do; one to a gpr's `r16` or `r8` keeps the rest, so it reads it, and something
//! must have written it before. A kernel's parameters arrive as SysV passes them: pointers and
//! 64-bit integers in general registers, `f32` and `f64` in vector ones, counted apart. It hands
//! back a float in `xmm0` or an integer in `rax` with `ret(v)`, or nothing with `ret()`, which
//! the end of the body adds if control reaches it. Besides the instructions, `zero(v)` and
//! `ones(v)` set a variable without reading it.
//!
//! SysV passes an `f32` in the low 32 bits of a vector register and an `f64` in the low 64, and leaves the rest as the
//! caller had it; a call gives a float back so. A kernel may not read the rest: `widths.rs` holds each vector variable
//! to how many of its low bits are the kernel's own, over every way through the body, and an instruction that reads
//! more is an error at the instruction. One that carries bits to the same place of its result does not read them, as
//! `vandps` and `vmovaps` carry the bits of their sources, a scalar one the rest of its first source, and a blend by a
//! number the lanes it takes; the result is the kernel's own as far as every bit it carries is.
//!
//! An instruction is called by the name the assembler knows it by, `vaddps(v, v, w)`, SSE's as
//! AVX writes them, and `lock.` before it is the lock prefix: `lock.xadd([p], g)`. [`forms`]
//! says which instructions kernite knows. One takes the operands of each form `llvm-mc` takes
//! it in, and where a form names a register of its own, as `shl` by `cl` and `mul` into
//! `rdx:rax` do, a variable that kernite places there. Memory is as big as the instruction's
//! other operands make it, as `vmovups(v, [p])` loads the 32 bytes of a ymm; where they leave
//! that open, Intel's word before the brackets says how much: `movzx(g.r32, byte[p])`,
//! `add(dword[p], 1)`, with `byte`, `word`, `dword`, `qword`, `xmmword` or `ymmword`. Memory
//! holding data known now, `[[1u16; 4]]`, is as big as its data there. A gather reads memory
//! at a vector of indices, as in `vpgatherdd(v, [p + i * 4], mask)` or, with no base,
//! `[i * 4]`, and faults unless its result, its indices and its mask are three registers.
//!
//! A form needs the CPU features it is of past x86-64's own: AVX for every vector instruction,
//! AVX2 for integers in a ymm, and FMA, F16C, BMI1, BMI2, LZCNT, POPCNT, MOVBE, ADX,
//! `cmpxchg16b` and SSE4.2's `crc32` for theirs. A kernel's listing names what it needs, which
//! kernite does not check for when it runs. A kernel that loads MXCSR, the control of floats,
//! with `vldmxcsr`, stores the caller's as it starts and loads it back before it returns, as
//! SysV asks.
//!
//! Stack memory is declared as PTX's local memory is: `let buf: local<[f32; 64], 32>;` is 256
//! bytes of the kernel's frame at a multiple of 32, and `local<u64>` one `u64`, at a multiple of
//! its 8 bytes. Brackets name what it holds, `vmovaps(v, [buf + 32])`, `vmovss(x, [buf + i * 4])`,
//! and `lea(p, [buf])` takes its address. Until written, it holds whatever was there before.
//! kernite checks an address in it where the index is 0: what it reaches lies inside, the address
//! reaching as far as one past the end for `lea`; and for `vmovaps` and the rest that fault
//! elsewhere, it is a multiple of the bytes they move. The index is the kernel's to keep inside,
//! and at such a multiple.
//!
//! Memory of the module's, a [`Static`] the kernel is let name by [`Kernel::module_memory`], is
//! declared as PTX's is, beside the kernels, of Rust's numbers: `static COUNTS: global<[u32; 16]>;`
//! in the process's memory, which keeps what the kernels write from call to call, and
//! `static WEIGHTS: constant<[f32; 4]> = [..];`, which they only read. A kernel reaches it at a
//! displacement from `rip`, with no register beside it, `mov(t.r32, [COUNTS + 8])`; for an
//! index, `lea(p, [COUNTS])` puts its address in `p`, and `[p + i * 4]` is what it holds there.
//! kernite checks what an address reaches as it does stack memory's, and refuses a write to
//! constant memory: a write through an address `lea` took is the kernel's to keep from.
//!
//! A kernel that is no `unsafe fn`, [`Kernel::safe`], does only what kernite proves safe, so Rust calls it with no
//! `unsafe`. It takes numbers and arrays by reference, `xs: &[f32; 8]` to read and `xs: &mut [f32; 8]` to write, which
//! it reaches as it reaches stack memory, `vmovups(v, [xs + 32])`, at an index known now, each address checked. It
//! passes one to a function of the module that takes one, whole as `[xs]` or a part of it as `[xs + 32]`, which lies
//! inside it, aligned for the elements, and written only by a callee that takes `&mut` of an array it has `&mut` of.
//! Each of these is an error that says the kernel is then an `unsafe fn`: a pointer taken; a static of the module's
//! named; an address in a register, or at an index in one; a bit at an offset in a register; an address taken with
//! `lea`; a non-temporal store that the kernel may return after with no `sfence` between; a call of an `unsafe fn`, or
//! at an address; and a `bool` given back.
//!
//! A kernel that reads where it is by a GPU's names, `ctaid`, `nctaid`, `tid` or `ntid`, each
//! along `x`, `y` or `z`, as in `mov(b, ctaid.x)` or `cmp(i, ntid.x)`, that waits at
//! `bar.sync(0)` or that has shared memory, itself or by a helper it calls, runs on a grid, as
//! [`Kernel::placed`] says: once for each thread of each block, the threads of a block at
//! once, and no block waits for another. Where a thread is is memory, 8 bytes each. It is an
//! `unsafe fn`, takes five integers at most and no slice, and returns nothing, but writes what
//! it computes to memory.
//!
//! Shared memory is declared as stack memory is, `shared<[f32; 256], 64>`, or `shared<[f32]>`,
//! as much as the launch gives, and reached by its name: each variable's address is past the
//! block's, at an offset known now, the launch's all at the start of what the launch gives.
//! `bar.sync(0)` waits until every thread of the block has come to it, so that what each wrote
//! before, every one reads after. It is a dissemination barrier of the kernel's own code,
//! which calls nothing: at each step a thread stores how many times it has come in a line
//! another waits on, and waits for its own, spinning with `pause`, so each thread needs a
//! core. Every thread comes to each, or the others wait for ever: kernite refuses one under an
//! `if`, and a jump around one is the kernel's to see to.
//!
//! The launcher gives each thread the address of its place in the grid, in the register after
//! the kernel's parameters, as SysV passes the next integer. The place begins with its numbers
//! by a GPU's names, `ctaid`, `nctaid`, `tid` and `ntid`, each along `x`, `y` and `z`, as
//! [`kernite_lang::place_in_grid`] counts them; then, of a kernel that waits at `bar.sync(0)`
//! or has shared memory, the addresses of its block's shared memory of its own, of what the
//! launch gives it and of what the thread waits with at the barrier.
//!
//! A kernel calls the functions of its module `extern "sysv64"`, itself among them, but those
//! that run on a grid; [`Kernel::callee`] gives each, or each instance,
//! `tile::<4>`. `call(r, f, (a, b))` calls `f` with `a` and `b` and writes what it returns to
//! `r`, or to nothing, `_`; `call(f, a)` passes one, and `call(f)` none. An argument is a
//! variable of the parameter's file, a gpr's `r32` passing its 32 bits with the rest clear, or a
//! value known now; the result is written to a variable of its file. kernite moves each to the
//! register SysV passes it in, and the result from the one it comes back in; a value live
//! across the call stays in a register the call does not change, or else in the stack frame. A call changes the
//! registers that the functions it may reach write, and do not restore, as [`Kernel::finish`] is told; and if one of
//! them runs `vzeroupper`, it clears the upper half of each vector register, so a vector the kernel reads all of after
//! the call stays in the stack frame, and one it reads the lower half of alone, or writes first, stays in its register;
//! one an address takes its indices from, as a gather's, counts as read whole, for the address does not say how much of
//! it is read. One at an address with no functions given, or that comes back to the function it is in, changes every
//! register a callee may, so an integer live across it stays in `rbx` or `r12` to `r15`, which each callee keeps as it
//! was, and a vector in the stack frame. `lea(fp, [f])` puts the address of `f` in `fp`, which `call(r, fp, (a, b))`
//! calls, passing each in the file its variable is of, and `call(r, fp, (a, b), (f, g))` as one of the functions taken
//! together last, checked against each. One with no functions given passes and takes back each vector as the call names
//! it: an xmm, or all of a ymm. A call reads each argument as far as its callee takes it, 32 bits of an `f32` and 64 of
//! an `f64`, or, at an address with no functions given, a float the kernel took as far as its type and any other vector
//! as far as the call names it, and what it gives back is the kernel's own to as many bits. A call at an address with
//! no functions given has `vzeroupper` before it where the kernel may have set the upper half of a vector register, as
//! a `ret` has: its callee may run SSE code, which pays for an upper half set. So has a call that comes back to the
//! function it is in through another of the module's: it reaches code that is not compiled yet. So has a call of a
//! function of the module that makes such a call, or calls one that does, as its listing says, and a call of the
//! function the kernel is in, where one of its other calls has. A call that passes all of a ymm or takes all of one
//! back has none, and gives none to a call of the function it is in: its callee runs AVX instructions, and `vzeroupper`
//! would clear the upper half of a ymm it passes. Nor has a call of another function of the module, whose instructions
//! are AVX's too. A call that `ret` follows at once is a jump: the kernel takes its frame down and writes `vzeroupper`
//! as `ret` does, and jumps to the callee, which returns to the kernel's caller. A label between them leaves the `ret`
//! for the other ways that come to it, and an address in a register the kernel saves goes first to `r11`, which the
//! epilogue leaves. The call stays a call where an instruction comes between it and the `ret`, and where the jump would
//! not do what the call does: where the kernel has taken the address of its stack memory, and where it calls at an
//! address with no functions given and takes all of a ymm back: the epilogue's `vzeroupper` runs before the callee sets
//! its upper half. A jump that passes all of a ymm has no `vzeroupper` before it: the callee, passed all of a ymm,
//! clears the upper halves before it returns. A function that never returns, `-> !`, ends each way out in `ud2()`,
//! which faults, or in a call of one that never returns.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ops::Range;

use kernite_build::taken;
use kernite_compile::{Atom, Quantity, Spill, grid_atom};
use kernite_core::Access::{self, Ignored, Read, ReadWrite, Write};
use kernite_core::Width::{self, W8, W32, W64, W128, W256};
use kernite_core::{
    Arg, Base, Class, Clobber, ConstId, Flow, FuncId, Imm, Inst, Item, Label, Mem, Operand, PReg, Program, RegInfo,
    Signature, Slot, SlotId, StaticId, VReg,
};
use kernite_lang::{Fault, Guard, Operand as Given, Span, Target, Value, pointer, with_article};

use crate::bounds::{self, Inside, SliceArg};
use crate::bytes;
use crate::forms::{self, Feature, Form, Kind, Miss, Shape};
use crate::grid::{self, Reached};
use crate::op::Op;
use crate::operand::{constant_align, ymm};
use crate::sysv::{CALL_CLOBBERS, FLOAT_PARAMS, FLOAT_RESULT, INT_PARAMS, INT_RESULT, PAGE, RAX, RCX, RDI, SysV};
use crate::{bit_at, order, traffic, widths};

/// The operands of an instruction.
type Args = Vec<Arg<VReg>>;

/// Instructions that follow another, which move variables.
type Moves = Vec<Inst<Op, VReg>>;

/// The most bytes of stack memory a kernel has: as far past the stack pointer as an address
/// reaches, whose displacement is 32 bits, signed.
const FRAME: u64 = i32::MAX as u64;

/// The most bytes of a module's statics in reach of `rip`, together. A kernel names a static at a displacement from
/// `rip`, of 32 bits, signed, which reaches 2 GiB; the rest of the program's code and data take room in that, for the
/// code reaches its data so, and the linker lays the statics out among that data: so a module's statics may take half
/// of it. A static that would make them more is far, and a kernel reaches it by its address.
const NEAR: u64 = 1 << 30;

/// What the size of a type of Rust's is less than, in bytes: `rustc` refuses a type of this many, or of more, as too
/// big.
const SIZE: u64 = 1 << 61;

/// The most bytes of an array a kernel is given by reference: it reaches each element at a displacement from the
/// array's address, of 32 bits, signed.
const ARRAY: u64 = i32::MAX as u64;

/// Where a thread's place in the grid has each of its words: from 0, each number that [`kernite_lang::place_in_grid`]
/// names, then, of a kernel that waits or shares, the address of its block's shared memory of its own, that of the
/// launch's, and that of the thread's barrier. kernite-cpu lays it out so.
const SHARED: i32 = 96;
const LAUNCHED: i32 = 104;
const MEET: i32 = 112;

/// What a kernel calls the word at `disp` of a thread's place in the grid, one of its numbers.
fn grid_name(disp: i32) -> &'static str {
    usize::try_from(disp / 8).ok().and_then(kernite_lang::name_in_grid).unwrap_or_default()
}

/// Where a thread's place in the grid has `register`'s number along x.
fn along_x(register: &str) -> Option<i32> {
    Some(8 * i32::try_from(kernite_lang::place_in_grid(register, "x")?).ok()?)
}

/// Where a thread's barrier has each of its words: how many times it has come, and then, for each step, the line it
/// tells and the line it waits on, 16 bytes a step; the line it tells is 0 after the last.
const COUNT: i32 = 0;
const STEPS: i32 = 8;

/// Rust's numbers, which stack memory holds, and the bytes of each.
const HELD: &[(&str, u64)] = &[
    ("u8", 1),
    ("i8", 1),
    ("u16", 2),
    ("i16", 2),
    ("u32", 4),
    ("i32", 4),
    ("f32", 4),
    ("u64", 8),
    ("i64", 8),
    ("usize", 8),
    ("isize", 8),
    ("f64", 8),
];

/// A variable and the view the language has of it, or memory, of the kernel's stack or of the
/// module's, which stands for its address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(Place);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// A register, seen as the view says.
    Reg(VReg, View),
    /// Memory of the stack frame, by its slot.
    Stack(SlotId),
    /// Memory of the module's, a static, by its index among those the kernel names.
    Static(StaticId),
    /// An array the kernel is given by reference, `&[f32; 8]`, by the register its address arrives in.
    Array(VReg),
    /// A slice the kernel is given by reference, `&[f32]`, by the register its address arrives in.
    Slice(VReg),
    /// Shared memory of the kernel's block, by its index among the variables it declares.
    Shared(usize),
}

/// A variable of shared memory.
#[derive(Debug)]
struct Shared {
    /// What stands for its address until [`Kernel::finish`] gives it its place.
    var: VReg,
    /// Its place in the block's shared memory of the kernel's own; none for the launch's, which is at its start.
    offset: Option<u64>,
    /// Its bytes; none for the launch's, which the kernel does not know.
    bytes: Option<u64>,
    /// What its address is a multiple of.
    align: u64,
    /// Its type, as declared: `shared<[f32; 64], 32>`.
    ty: String,
}

impl Var {
    /// Its register and the view of it, unless it is memory.
    fn reg(self) -> Option<(VReg, View)> {
        match self.0 {
            Place::Reg(reg, view) => Some((reg, view)),
            Place::Stack(_) | Place::Static(_) | Place::Array(_) | Place::Slice(_) | Place::Shared(_) => None,
        }
    }

    /// Whether it is a vector, as memory's vector of indices is.
    fn vector(self) -> bool {
        self.reg().is_some_and(|(reg, _)| reg.class == Class::Vec)
    }
}

/// The register and the view of an operand that is a variable, unless it is memory.
fn reg_of(a: &Given<Var>) -> Option<(VReg, View)> {
    match a {
        Given::Var(v) => v.reg(),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    /// A general register, all 64 bits.
    R64,
    /// Its low 32 bits.
    R32,
    /// Its low 16 bits.
    R16,
    /// Its low 8 bits.
    R8,
    /// A vector register, whole.
    Ymm,
    /// Its low 128 bits.
    Xmm,
}

impl View {
    fn width(self) -> Width {
        match self {
            View::R64 => W64,
            View::R32 => W32,
            View::R16 => Width::W16,
            View::R8 => Width::W8,
            View::Ymm => W256,
            View::Xmm => W128,
        }
    }

    fn name(self) -> &'static str {
        match self {
            View::R64 => "a gpr",
            View::R32 => "a gpr's r32",
            View::R16 => "a gpr's r16",
            View::R8 => "a gpr's r8",
            View::Ymm => "a ymm",
            View::Xmm => "an xmm",
        }
    }
}

/// The names the language calls x86 instructions by, `ret`, `call` and kernite's own `zero` and
/// `ones` among them.
pub fn mnemonics() -> impl Iterator<Item = &'static str> {
    forms::names().chain(["ret", "call", "zero", "ones"])
}

/// A type SysV passes in a register: an integer or a pointer in a general one, a float in the
/// low lanes of a vector one.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    Int,
    F32,
    F64,
    /// A reference to an array: its address, in a general register.
    Array(Array),
    /// A reference to a slice: its address and its length, in two general registers.
    Slice(Slice),
}

/// What an array or a slice a kernel is given holds: one of Rust's numbers, or a struct of the module that aligns an
/// array of them, `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Elem {
    /// What the source calls it: `f32`, or `F8`.
    name: String,
    /// The bytes of each, which is how far one starts from the next.
    size: u64,
    /// What the address of each is a multiple of: its bytes for a number, and for a struct what Rust keeps, the
    /// alignment it is given or its array's, the greater.
    align: u64,
}

impl Elem {
    /// The elements `elem` of an array or a slice by reference, `f32`, or `F8{[f32; 8], 32}` for a struct of the module
    /// as the language writes it; or why `what`, the array or the slice, holds none such.
    fn of(what: &str, elem: &str) -> Result<Elem, String> {
        let Some((name, number, count, align)) = kernite_lang::aligned_elem(elem) else {
            let (number, size) = held(
                what,
                ", or an aligned type of the module, `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`",
                elem,
            )?;
            return Ok(Elem { name: number.into(), size, align: size });
        };
        let (_, each) = held(&format!("`{name}`'s array"), "", number)?;
        let align = align.max(each);
        // As Rust lays it out, which the macro asks rustc: the array, filled up to its alignment.
        match count.checked_mul(each).and_then(|bytes| bytes.checked_next_multiple_of(align)) {
            Some(0) => Err(format!(
                "`{name}` is 0 bytes, and a kernel reaches no memory in a slice of it: it holds a number or more"
            )),
            Some(size) if size <= isize::MAX.unsigned_abs() as u64 => Ok(Elem { name: name.into(), size, align }),
            _ => Err(format!("`{name}` is more than `isize::MAX` bytes, the most Rust lays a type out as")),
        }
    }
}

/// An array a kernel is given by reference, `&[f32; 8]` or `&mut [f32; 8]`: a register holds its address, which Rust
/// keeps a multiple of the alignment of an element, for as long as the kernel runs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Array {
    /// What it holds.
    elem: Elem,
    /// How many elements it has.
    len: u64,
    /// Whether the kernel writes it, `&mut`.
    write: bool,
}

impl Array {
    /// The array that `ty`, written `&[f32; 8]` or `&mut [f32; 8]`, is a reference to, its length worked out; none if
    /// `ty` is no such reference; or why kernite refuses the array: its elements are no number of Rust's, or it is more
    /// bytes than a displacement of 32 bits reaches, [`ARRAY`]. An array of no element is taken, though a static or
    /// stack memory of none is refused: a kernel is given one, and no address is inside it, so each instruction that
    /// reaches it is refused.
    fn of(ty: &str) -> Result<Option<Array>, String> {
        let Some((write, elem, Some(len))) = kernite_lang::array_ref(ty) else { return Ok(None) };
        let elem = Elem::of("an array by reference", elem)?;
        let Ok(len) = len.parse::<u64>() else { return Ok(None) };
        if len.checked_mul(elem.size).is_none_or(|bytes| bytes > ARRAY) {
            return Err(format!(
                "`{ty}` is more than {ARRAY} bytes: a kernel reaches an array by reference at a displacement from its \
                 address, of 32 bits, signed"
            ));
        }
        Ok(Some(Array { elem, len, write }))
    }

    /// How many bytes it is.
    fn bytes(&self) -> u64 {
        self.len * self.elem.size
    }

    /// Its type, as the source writes it.
    fn ty(&self) -> String {
        let write = if self.write { "mut " } else { "" };
        format!("&{write}[{}; {}]", self.elem.name, self.len)
    }
}

/// A slice a kernel is given by reference, `&[f32]` or `&mut [f32]`: a register holds its address, which Rust keeps a
/// multiple of the alignment of an element, and another its length in elements, for as long as the kernel runs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Slice {
    /// What it holds.
    elem: Elem,
    /// Whether the kernel writes it, `&mut`.
    write: bool,
}

impl Slice {
    /// The slice that `ty`, written `&[f32]` or `&mut [f32]`, is a reference to; none if `ty` is no such reference; or
    /// why kernite refuses the slice: its elements are no number of Rust's, and no struct that aligns an array of them.
    fn of(ty: &str) -> Result<Option<Slice>, String> {
        let Some((write, elem, None)) = kernite_lang::array_ref(ty) else { return Ok(None) };
        Ok(Some(Slice { elem: Elem::of("a slice by reference", elem)?, write }))
    }

    /// Its type, as the source writes it.
    fn ty(&self) -> String {
        let write = if self.write { "mut " } else { "" };
        format!("&{write}[{}]", self.elem.name)
    }
}

impl Ty {
    /// The type of a parameter written `ty`, `*const f32`; or why SysV passes none such whole.
    fn param(ty: &str) -> Result<Ty, String> {
        if let Some(array) = Array::of(ty)? {
            return Ok(Ty::Array(array));
        }
        if let Some(slice) = Slice::of(ty)? {
            return Ok(Ty::Slice(slice));
        }
        match ty {
            "f32" => Ok(Ty::F32),
            "f64" => Ok(Ty::F64),
            _ if pointer(ty)? => Ok(Ty::Int),
            "usize" | "isize" | "u64" | "i64" => Ok(Ty::Int),
            "u32" | "i32" | "u16" | "i16" | "u8" | "i8" | "bool" => {
                Err(format!("SysV leaves the high bits of {} as they were; take a usize or a u64", with_article(ty)))
            }
            _ => Err(format!("a kernel takes pointers, 64-bit integers and floats, not `{ty}`")),
        }
    }

    fn class(&self) -> Class {
        match self {
            Ty::Int | Ty::Array(_) | Ty::Slice(_) => Class::Gpr,
            Ty::F32 | Ty::F64 => Class::Vec,
        }
    }

    /// How many bits of its register a value of this type is.
    fn width(&self) -> Width {
        match self {
            Ty::F32 => W32,
            Ty::F64 | Ty::Int | Ty::Array(_) | Ty::Slice(_) => W64,
        }
    }

    fn noun(&self) -> String {
        match self {
            Ty::Int => "an integer".into(),
            Ty::F32 => "an `f32`".into(),
            Ty::F64 => "an `f64`".into(),
            Ty::Array(array) => format!("a `{}`", array.ty()),
            Ty::Slice(slice) => format!("a `{}`", slice.ty()),
        }
    }
}

/// What a function gives back.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Returns {
    /// Nothing, `()`.
    Nothing,
    /// A value: an integer in `rax`, a float in `xmm0`.
    Value(Ty),
    /// It never returns, `-> !`.
    Never,
}

impl Returns {
    /// What a function whose result is written `ty` gives back, an integer narrower than 64 bits
    /// as all of `rax`; or why SysV gives back none such in a register.
    fn of(ty: &str) -> Result<Returns, String> {
        match ty {
            "()" => Ok(Returns::Nothing),
            "!" => Ok(Returns::Never),
            "f32" => Ok(Returns::Value(Ty::F32)),
            "f64" => Ok(Returns::Value(Ty::F64)),
            _ if pointer(ty)? => Ok(Returns::Value(Ty::Int)),
            "usize" | "isize" | "u64" | "i64" | "u32" | "i32" | "u16" | "i16" | "u8" | "i8" | "bool" => {
                Ok(Returns::Value(Ty::Int))
            }
            _ => Err(format!("a kernel returns a float, an integer or a pointer, or never, `!`; not `{ty}`")),
        }
    }
}

/// What a kernel makes of a function of its module `extern "sysv64"`, which it may name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Callee {
    /// One it calls, which takes and gives back what the prototype says.
    Calls(Prototype),
    /// One that is an `unsafe fn`, which takes and gives back what the prototype says, and which a kernel calls if it
    /// is an `unsafe fn` as well.
    Unsafe(Prototype),
    /// A kernel that runs on a grid, which its launcher starts.
    Placed,
    /// One that does not compile, which says why where it is declared.
    Broken,
}

/// What a function of the module takes and gives, as a kernel that calls it passes them: each
/// parameter by its name and its type, and what it returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prototype {
    params: Vec<(String, Ty)>,
    returns: Returns,
}

impl Prototype {
    /// The prototype of a function of the parameters `params`, each a name and a type as
    /// written, `("x", "*const f32")`, and of the result `ret`, `None` for none; or why SysV
    /// does not pass one of them whole in a register.
    pub fn of(params: &[(&str, &str)], ret: Option<&str>) -> Result<Prototype, String> {
        let params: Vec<(String, Ty)> =
            params.iter().map(|&(name, ty)| Ty::param(ty).map(|t| (name.to_string(), t))).collect::<Result<_, _>>()?;
        let ints = params.iter().filter(|(_, t)| t.class() == Class::Gpr).count();
        if ints > INT_PARAMS.len() {
            return Err(SEVENTH.into());
        }
        if params.len() - ints > FLOAT_PARAMS.len() {
            return Err(NINTH.into());
        }
        Ok(Prototype { params, returns: Returns::of(ret.unwrap_or("()"))? })
    }
}

/// Memory of the module's, which a `static` of the source declares: elements of one of Rust's
/// numbers, in the process's memory, which each kernel of the module names, which the host
/// reads and writes, and which keeps what is written from one call to the next. Constant
/// memory the kernels only read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Static {
    /// What the source calls it, which a kernel and its listing name it by: `COUNTS`.
    pub name: String,
    /// Its type, as the source declares it: `global<[u32; 16]>`.
    pub ty: String,
    /// Its elements' type, one of Rust's numbers: `u32`.
    pub elem: &'static str,
    /// The bytes of each element.
    pub size: u64,
    /// How many elements it has.
    pub len: u64,
    /// What its address is a multiple of: a power of two up to a page, its element's bytes
    /// unless it says more.
    pub align: u64,
    /// Whether it is constant memory, `constant<..>`, which the kernels only read.
    pub constant: bool,
    /// What it holds until something writes it, as bytes, the lowest first; zeros past their
    /// end.
    pub init: Vec<u8>,
    /// Whether it is far, past what is in reach of `rip`: it is [`place`](Static::place)d so. To Rust a far static is a
    /// reference to its memory, from which a kernel loads the address.
    pub far: bool,
}

impl Static {
    /// The static `name`, of the type `ty` as the source declares it, `global<[u32; 16]>`, or
    /// `constant<[f32; 8], 32>` at a multiple of 32: holding zeros until
    /// [`init`](Static::init) says otherwise. Or why it is none.
    pub fn new(name: &str, ty: &str) -> Result<Static, String> {
        let (word, constant) = match ty.split_once('<').map(|(word, _)| word) {
            Some("global") => ("global", false),
            Some("constant") => ("constant", true),
            _ => {
                return Err(format!(
                    "a static of the module is memory: `global<[u32; 16]>`, which its kernels read and write, or \
                     `constant<[f32; 4]>`, which they only read; not `{ty}`"
                ));
            }
        };
        let (elem, size, len, align) = shape(ty, word)?;
        let Some(len) = len else {
            return Err(format!("`{ty}` has no size: a static has one, as in `{word}<[{elem}; 64]>`"));
        };
        if len
            .checked_mul(size)
            .and_then(|bytes| bytes.checked_next_multiple_of(align))
            .is_none_or(|bytes| bytes >= SIZE)
        {
            return Err(format!(
                "`{ty}` is more than {} bytes, as many as a type of Rust's may be, its size rounded up to its \
                 alignment",
                SIZE - 1
            ));
        }
        Ok(Static {
            name: name.to_string(),
            ty: ty.to_string(),
            elem,
            size,
            len,
            align,
            constant,
            init: vec![],
            far: false,
        })
    }

    /// Makes it hold `value` until something writes it: an array of as many elements as it
    /// has, each of its element's type, `[1.5, 2.0]`; or one, for memory of one that is no
    /// array, `global<f32>`. Or why it cannot: a far static is the linker's, and holds zeros.
    pub fn init(&mut self, value: &Value) -> Result<(), String> {
        let (ty, elem) = (&self.ty, self.elem);
        if self.far {
            return Err(format!(
                "the statics in reach of `rip` have no room for `{ty}` beside them, so the linker defines it, and it \
                 holds zeros: the host writes what it should hold"
            ));
        }
        let array = ty.split_once('<').is_some_and(|(_, args)| args.starts_with('['));
        let items = match (value, array) {
            (Value::Array(xs), true) if xs.len() as u64 == self.len => xs.as_slice(),
            (Value::Array(xs), true) => {
                return Err(format!("`{ty}` holds {} elements; this has {}", self.len, xs.len()));
            }
            (x, true) => return Err(format!("`{ty}` holds an array of `{elem}`; this is {}", x.kind())),
            (x, false) => std::slice::from_ref(x),
        };
        let mut init = vec![];
        for (i, x) in items.iter().enumerate() {
            let what = if array { format!("element {i}") } else { "this".into() };
            init.extend(datum(elem, self.size, x, &what)?);
        }
        self.init = init;
        Ok(())
    }

    /// How many bytes it is.
    pub fn bytes(&self) -> u64 {
        self.len * self.size
    }

    /// Puts it in reach of `rip`, or past it: where it and the statics `before` it that are in reach, each with the
    /// padding its alignment may need, are more than `NEAR` bytes, it is far.
    pub fn place(&mut self, before: &[Static]) {
        let room = |s: &Static| (s.bytes(), s.align);
        self.far = taken(before.iter().filter(|s| !s.far).chain([&*self]).map(room)) > NEAR;
    }
}

/// `x` as the bytes of a `t`, one of Rust's numbers, of `size` bytes, in memory, the lowest
/// first; or why it is none, of `x` as `what` names it, `this` or `element 2`.
fn datum(t: &str, size: u64, x: &Value, what: &str) -> Result<Vec<u8>, String> {
    let bits = size * 8;
    match *x {
        Value::Int(v, ty) if !t.starts_with('f') => {
            if let Some(ty) = ty
                && ty.name() != t
            {
                return Err(format!("{what} is {}, not {}", with_article(ty.name()), with_article(t)));
            }
            let (lo, hi) = match t.starts_with('i') {
                true => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
                false => (0, (1i128 << bits) - 1),
            };
            if !(lo..=hi).contains(&v) {
                return Err(format!("{what} is {v}, out of range for `{t}`"));
            }
            Ok(v.to_le_bytes().into_iter().take(size as usize).collect())
        }
        Value::Int(v, _) => Err(format!("{what} is an integer, and {} a float: `{v}.0`", with_article(t))),
        Value::F32(v) if t == "f32" => Ok(v.to_le_bytes().to_vec()),
        Value::F64(v) if t == "f64" => Ok(v.to_le_bytes().to_vec()),
        ref x => Err(format!("{what} is {}, not {}", x.kind(), with_article(t))),
    }
}

/// Why a function takes no more integers, or no more floats.
const SEVENTH: &str = "SysV passes a seventh integer on the stack, which kernite does not read";
const NINTH: &str = "SysV passes a ninth float on the stack, which kernite does not read";

/// How a function that never returns ends.
const NEVER: &str = "it ends each way out in `ud2()` or in a call of a function that never returns";

/// A kernel being written in the language, for x86-64 under SysV.
pub struct Kernel {
    p: Program<Op>,
    ints: usize,
    /// The floats it takes, each with its type: the low 32 or 64 bits of its register are the kernel's, and the rest is
    /// as the caller left it.
    floats: Vec<(VReg, Ty)>,
    /// What it gives back.
    returns: Returns,
    /// The functions it may call, each by what the source calls it, with its prototype; `None`
    /// for a kernel that runs on a grid, which it may not.
    callees: Vec<(String, Callee)>,
    /// Each slot's type as declared, `local<[f32; 64], 32>`, by [`SlotId`].
    declared: Vec<String>,
    /// The memory of the module's it may name: each static of the module that compiles.
    module: Vec<Static>,
    /// The memory of the module's it names, by [`StaticId`], as the program names them.
    statics: Vec<Static>,
    /// Whether it runs on a grid: it reads where it is, `ctaid.x` say, waits at `bar.sync(0)` or has shared memory.
    placed: bool,
    /// Whether it waits at `bar.sync(0)`.
    meets: bool,
    /// Whether `bar.sync(0)` tells the others by `xchg`, for ThreadSanitizer, to which a plain store is no atomic.
    sync_by_xchg: bool,
    /// Its block's shared memory, each variable as declared.
    shared: Vec<Shared>,
    /// Whether it is no `unsafe fn`, so that it does only what kernite can prove safe.
    pub(crate) safe: bool,
    /// The pointers it takes, each by the register it arrives in, with what its address is a multiple of: the bytes of
    /// the numbers it points to, which its caller keeps, and 1 where kernite does not read them.
    pointers: Vec<(VReg, u64)>,
    /// The items of the body that are code of kernite's own, `bar.sync(0)`'s.
    own: Vec<Range<usize>>,
    /// What the memory it reaches at an address kernite does not check must be a multiple of, where an instruction
    /// faults otherwise: each the pointer the address is built on, if one of [`pointers`](Kernel::pointers), the bytes,
    /// and the instruction.
    pub(crate) aligned: BTreeSet<(Option<String>, u32, String)>,
    /// The arrays it is given by reference, each by the register its address arrives in.
    arrays: Vec<(VReg, Array)>,
    /// The slices it is given by reference, each by the register its address arrives in, the one its length does, and
    /// its place among the parameters.
    slices: Vec<(VReg, VReg, Slice, usize)>,
    /// The addresses it reaches in a slice, which a safe kernel keeps inside it, and in a grid, in its thread's part.
    inside: Vec<Inside>,
    /// The addresses it reaches in its block's shared memory, which a safe kernel keeps inside it, and between two
    /// barriers in a part of its thread's.
    reached: Vec<Reached>,
    /// How many parameters it has so far.
    params: usize,
    /// Each integer and slice length it is given, by its register, as a number of a launch that a safe kernel of a grid
    /// proves with.
    launched: Vec<(VReg, Quantity)>,
    /// The variable a thread's place in the grid arrives in, once there is one.
    grid: Option<VReg>,
    /// The next label of the kernel's own code, `bar.sync(0)`'s. They count down from the
    /// last, and the evaluator's up from 0, so that the two never meet.
    labels: u32,
    /// Where the caller's MXCSR is kept, once the kernel loads its own.
    mxcsr: Option<SlotId>,
    /// Each variable the source declares in a register, and where: what goes wrong with it
    /// when registers are allocated is placed there.
    pub(crate) decls: Vec<(VReg, Span)>,
    /// The functions a call at an address may reach, each once, by what the source calls it:
    /// those taken together last in `call(fp, (a, b), (f, g))`. The code names none of them.
    pub(crate) reach: Vec<String>,
    /// The functions each call may reach, by what the source calls them, in the order of the calls in the body; `None`
    /// for a call at an address with no functions given, which may reach any.
    sites: Vec<Option<Vec<String>>>,
    /// Where each instruction of the source starts in the body, as [`Target::inst_at`] tells: its first item, its place
    /// in the source, and its operands'.
    starts: Vec<(usize, Span, Vec<Span>)>,
}

impl Kernel {
    /// An empty kernel called `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Kernel {
            p: Program {
                name: name.into(),
                signature: Signature { params: vec![], result: None },
                regs: vec![],
                params: vec![],
                results: vec![],
                pinned: vec![],
                body: vec![],
                slots: vec![],
                consts: vec![],
                funcs: vec![],
                statics: vec![],
            },
            ints: 0,
            floats: vec![],
            returns: Returns::Nothing,
            callees: vec![],
            declared: vec![],
            module: vec![],
            statics: vec![],
            placed: false,
            meets: false,
            sync_by_xchg: false,
            shared: vec![],
            safe: false,
            pointers: vec![],
            own: vec![],
            aligned: BTreeSet::new(),
            arrays: vec![],
            slices: vec![],
            inside: vec![],
            reached: vec![],
            params: 0,
            launched: vec![],
            grid: None,
            labels: u32::MAX,
            mxcsr: None,
            decls: vec![],
            reach: vec![],
            sites: vec![],
            starts: vec![],
        }
    }

    /// Lets the kernel name `name`, a function of its module `extern "sysv64"`, or an instance
    /// of one, `tile::<4>`, which it calls or may not, as `callee` says.
    pub fn callee(&mut self, name: impl Into<String>, callee: Callee) {
        self.callees.push((name.into(), callee));
    }

    /// Lets the kernel name `s`, memory of the module's, by its name in the source, as it names
    /// stack memory: at a displacement from `rip`, as far as its end.
    pub fn module_memory(&mut self, s: &Static) {
        self.module.push(s.clone());
    }

    /// The name of memory `v`, of the stack or of the module's or an array or a slice it is given, and its type as
    /// declared;
    /// `None` for a register.
    fn declared(&self, v: Var) -> Option<(&str, Cow<'_, str>)> {
        match v.0 {
            Place::Reg(..) => None,
            Place::Stack(s) => {
                Some((&self.p.slots.get(s.0 as usize)?.name, Cow::Borrowed(self.declared.get(s.0 as usize)?.as_str())))
            }
            Place::Static(s) => {
                let s = self.statics.get(s.0 as usize)?;
                Some((&s.name, Cow::Borrowed(s.ty.as_str())))
            }
            Place::Array(reg) => {
                let (_, array) = self.arrays.iter().find(|(r, _)| *r == reg)?;
                Some((self.p.var_name(reg), Cow::Owned(array.ty())))
            }
            Place::Slice(reg) => {
                let (_, _, slice, _) = self.slices.iter().find(|(r, ..)| *r == reg)?;
                Some((self.p.var_name(reg), Cow::Owned(slice.ty())))
            }
            Place::Shared(at) => {
                let s = self.shared.get(at)?;
                Some((self.p.var_name(s.var), Cow::Borrowed(s.ty.as_str())))
            }
        }
    }

    /// Makes the kernel one that is no `unsafe fn`, before its parameters are declared: it does only what kernite can
    /// prove safe. It takes no pointer, and reaches no memory but its stack's and the arrays it is given, at addresses
    /// known now, and no bit at an offset in a register, and takes the address of none; an `sfence` or an `mfence`
    /// orders each non-temporal store it makes before it returns; it names no static of the module's; it calls only
    /// functions that are no `unsafe fn`, and none at an address; and it gives back no `bool`.
    pub fn safe(&mut self) {
        self.safe = true;
    }

    /// The prototype of `f`, a function the kernel names by its operand `at`; or why it may not
    /// call it.
    fn called(&self, f: &str, at: usize) -> Result<Prototype, Fault> {
        match self.callees.iter().find(|(name, _)| name == f) {
            Some((_, Callee::Calls(proto))) => Ok(proto.clone()),
            Some((_, Callee::Unsafe(proto))) if !self.safe => Ok(proto.clone()),
            Some((_, Callee::Unsafe(_))) => {
                Err(Fault::at(at, format!("`{f}` is an `unsafe fn`, so a kernel that calls it is an `unsafe fn`")))
            }
            Some((_, Callee::Placed)) => {
                Err(Fault::at(at, format!("`{f}` runs on a grid, which its launcher starts, so no kernel calls it")))
            }
            Some((_, Callee::Broken)) => Err(Fault::at(at, format!("`{f}` does not compile, so no kernel calls it"))),
            None => Err(Fault::at(
                at,
                format!("`{f}` is no x86 function: an x86 kernel calls those of its module `extern \"sysv64\"`"),
            )),
        }
    }

    /// The function `f`, as the program names it: each once.
    fn func(&mut self, f: &str) -> FuncId {
        let at = match self.p.funcs.iter().position(|g| g == f) {
            Some(at) => at,
            None => {
                self.p.funcs.push(f.to_string());
                self.p.funcs.len() - 1
            }
        };
        FuncId(at as u32)
    }

    /// `call`: of a function of the module by its name, `call(r, f, (a, b))`, or of the one at
    /// the address in a gpr, `call(r, fp, (a, b))`, which passes each in the file its variable
    /// is of, or as one of the functions taken together last, `call(r, fp, (a, b), (f, g))`,
    /// which the kernel keeps in `reach`. Each argument is moved to a variable of its own in the
    /// register SysV passes it in, and the result back from one in the register it comes back
    /// in, for the allocator to keep there while the call needs it; the call changes every
    /// register a callee may, until [`finish`](Kernel::finish) is told which the functions it may reach change.
    fn call(&mut self, args: &[Given<Var>]) -> Result<(), Fault> {
        let shape = "`call` is `call(f, (a, b))`, or `call(r, f, (a, b))` for a function that returns a value, `f` \
                     a function of the module or a gpr that holds the address of one";
        let (rest, targets): (&[Given<Var>], Option<Vec<&str>>) = match args.split_last() {
            Some((Given::Vector(fs), rest)) if !fs.is_empty() && fs.iter().all(|f| matches!(f, Given::Func(_))) => {
                let targets = fs.iter().filter_map(|f| if let Given::Func(f) = f { Some(f.as_str()) } else { None });
                (rest, Some(targets.collect()))
            }
            _ => (args, None),
        };
        let (result, (callee, called), passed) = match (rest.iter().position(|a| matches!(a, Given::Func(_))), rest) {
            (Some(0) | None, [f] | [f, _]) => (None, (0, f), rest.get(1)),
            (Some(1), [r, f] | [r, f, _]) | (None, [r, f, _]) => (Some(r), (1, f), rest.get(2)),
            (Some(i), _) if i >= 2 => return Err(Fault::at(i, shape)),
            _ => return Err(Fault::new(shape)),
        };
        let passed: Vec<&Given<Var>> = match passed {
            None => vec![],
            Some(Given::Vector(xs)) => xs.iter().collect(),
            Some(a) => vec![a],
        };
        let at = callee + 1;
        // What the call passes and gives back, whether it returns, the names of its callee's parameters, which name the
        // variables that pass values known now, and the functions it may reach.
        let (target, (tys, kept), never, names, reaches) = match (called, &targets) {
            (Given::Func(f), None) => {
                let proto = self.called(f, callee)?;
                let passing = self.passing(f, &proto, &passed, result, at)?;
                let names = proto.params.into_iter().map(|(name, _)| name).collect();
                (Operand::Func(self.func(f)), passing, proto.returns == Returns::Never, names, Some(vec![f.clone()]))
            }
            (Given::Func(f), Some(_)) => {
                return Err(Fault::at(
                    callee,
                    format!(
                        "`call` names the function it calls, `{f}`, or takes its address from a gpr, of one of the \
                         functions taken together last; not both"
                    ),
                ));
            }
            (fp, targets) => {
                let fp = match reg_of(fp) {
                    Some((reg, View::R64)) if reg.class == Class::Gpr => reg,
                    _ => {
                        return Err(Fault::at(
                            callee,
                            format!(
                                "`call` calls a function by its name, or at the address in a gpr; this is {}",
                                given(fp)
                            ),
                        ));
                    }
                };
                if self.safe {
                    return Err(Fault::at(
                        callee,
                        "`call` at the address in a gpr reaches a function kernite cannot name, so a kernel that does \
                         is an `unsafe fn`",
                    ));
                }
                match targets {
                    // Each of the functions must take what the call passes. They take it the same
                    // way: a variable passes as it is, whatever its callee makes of it, and a value
                    // known now is of one type. The kernel keeps each, for the memory it names.
                    Some(targets) => {
                        let (mut passing, mut never) = (None, true);
                        for t in targets {
                            let proto = self.called(t, args.len() - 1)?;
                            never &= proto.returns == Returns::Never;
                            passing = Some(self.passing(t, &proto, &passed, result, at)?);
                            if !self.reach.iter().any(|r| r == t) {
                                self.reach.push(t.to_string());
                            }
                        }
                        let reaches = targets.iter().map(|t| t.to_string()).collect();
                        (Operand::Reg(fp, W64), passing.ok_or_else(|| Fault::new(shape))?, never, vec![], Some(reaches))
                    }
                    None => (Operand::Reg(fp, W64), self.shaped(&passed, result, at)?, false, vec![], None),
                }
            }
        };
        // Each argument to the register it goes in, in order; then the call; then the result. The call reads what its
        // callee takes and writes what it gives back: as wide as the type of a function of the module, 32 or 64 bits of
        // a float; of one it does not know, each vector as the call names it, as rustc reads a callee's type.
        let known = targets.is_some() || matches!(target, Operand::Func(_));
        let width = |class, view: View| match class {
            Class::Vec if known => W128,
            Class::Vec => view.width(),
            _ => SysV.width(class),
        };
        let mut implicit = vec![];
        let (mut ints, mut floats) = (0, 0);
        for (k, (a, ty)) in passed.iter().zip(&tys).enumerate() {
            let gpr = ty.class() == Class::Gpr;
            let (count, regs) = if gpr { (&mut ints, &INT_PARAMS[..]) } else { (&mut floats, &FLOAT_PARAMS[..]) };
            let Some(&to) = regs.get(*count) else {
                let why = if gpr { SEVENTH } else { NINTH };
                return Err(Fault::at(at, format!("this passes too many: {why}")));
            };
            *count += 1;
            let (name, view, reg) = match reg_of(a) {
                Some((reg, view)) => (self.p.var_name(reg).to_string(), view, Some(reg)),
                None => (names.get(k).cloned().unwrap_or_else(|| format!("argument {}", k + 1)), View::Xmm, None),
            };
            let pinned = self.new_var(to.class, &name);
            self.p.pinned.push((pinned, to));
            let w = width(to.class, view);
            self.pass(pinned, a, ty, w).map_err(|m| Fault::at(at, m))?;
            let read = if to.class == Class::Vec { self.named(reg, view, known.then_some(ty)) } else { w };
            implicit.push(Arg { operand: Operand::Reg(pinned, read), access: Read });
        }
        let back = match (result.and_then(reg_of), kept) {
            (Some((reg, view)), Some(ty)) => {
                let from = if ty == Ty::Int { INT_RESULT } else { FLOAT_RESULT };
                let name = self.p.var_name(reg).to_string();
                let pinned = self.new_var(from.class, &name);
                self.p.pinned.push((pinned, from));
                let w = if from.class == Class::Vec {
                    self.named(Some(reg), view, known.then_some(&ty))
                } else {
                    width(from.class, view)
                };
                implicit.push(Arg { operand: Operand::Reg(pinned, w), access: Write });
                Some((reg, view, pinned))
            }
            _ => None,
        };
        let flow = if never { Flow::Return } else { Flow::Next };
        let call = Inst {
            op: Op::Call,
            args: vec![Arg { operand: target, access: Read }],
            implicit,
            flow,
            clobbers: CALL_CLOBBERS.iter().copied().map(Clobber::All).collect(),
        };
        self.p.body.push(Item::Inst(call));
        self.sites.push(reaches);
        if let Some((reg, view, pinned)) = back {
            self.p.body.push(Item::Inst(match view {
                View::R32 => move_r32(reg, pinned),
                _ => SysV.copy(reg, pinned, width(reg.class, view)),
            }));
        }
        Ok(())
    }

    /// How wide a call passes the vector `reg`, which it names as `view`, or takes it back: as wide as `ty`, the type
    /// of its callee, where that is known; else as the call names it, a float the kernel took as its type, and any
    /// other vector as `view`, an xmm or all of a ymm.
    fn named(&self, reg: Option<VReg>, view: View, ty: Option<&Ty>) -> Width {
        let float = reg.and_then(|r| self.floats.iter().find(|&&(f, _)| f == r)).filter(|_| view == View::Xmm);
        match (ty, float) {
            (Some(ty), _) | (None, Some((_, ty))) => ty.width(),
            (None, None) => view.width(),
        }
    }

    /// Moves `a`, an argument of type `ty`, to `to`, the variable SysV passes it in: `width` of a variable, or a gpr's
    /// `r32` with the rest clear; an integer known now; or a float known now, from memory. An argument that is none of
    /// these is one that [`passing`](Self::passing) refuses.
    fn pass(&mut self, to: VReg, a: &Given<Var>, ty: &Ty, width: Width) -> Result<(), String> {
        // An array, by its address: the register of the array the kernel is given, and past it what `a` is at.
        if let Given::Mem(m) = a
            && let Some(Var(Place::Array(from))) = m.base
        {
            self.p.body.push(Item::Inst(SysV.copy(to, from, width)));
            if m.disp != 0 {
                let (to, by) = (Operand::Reg(to, W64), Operand::Imm(Imm { value: m.disp, hex: false }));
                let args = vec![Arg { operand: to, access: ReadWrite }, Arg { operand: by, access: Read }];
                self.push(Op::Add, args, vec![], Flow::Next);
            }
            return Ok(());
        }
        let inst = match (a, ty) {
            (Given::Int(x), _) => {
                let value = Arg { operand: Operand::Imm(Imm { value: *x as i64, hex: false }), access: Read };
                let to = Arg { operand: Operand::Reg(to, W64), access: Write };
                Inst { op: Op::Mov, args: vec![to, value], implicit: vec![], flow: Flow::Next, clobbers: vec![] }
            }
            (Given::F32(x), _) => self.load_float(to, &x.to_le_bytes(), Op::Vmovss, W32),
            (Given::F64(x), _) => self.load_float(to, &x.to_le_bytes(), Op::Vmovq, W64),
            (a, _) => match reg_of(a) {
                Some((reg, View::R32)) => move_r32(to, reg),
                Some((reg, _)) => SysV.copy(to, reg, width),
                None => return Err(takes_no("call", a)),
            },
        };
        self.p.body.push(Item::Inst(inst));
        Ok(())
    }

    /// `op(to.xmm, [bytes])`: a float known now, as a constant.
    fn load_float(&mut self, to: VReg, bytes: &[u8], op: Op, width: Width) -> Inst<Op, VReg> {
        let at = Mem { base: Base::Const(self.constant(bytes)), index: None, disp: 0, width };
        let args = vec![
            Arg { operand: Operand::Reg(to, W128), access: Write },
            Arg { operand: Operand::Mem(at), access: Read },
        ];
        Inst { op, args, implicit: vec![], flow: Flow::Next, clobbers: vec![] }
    }

    /// How a call of `f`, of `proto`, passes `passed`, the operand `at`, and gives back to
    /// `result`: each argument's type, and the result's, unless nothing keeps it; or what is
    /// wrong.
    fn passing(
        &self,
        f: &str,
        proto: &Prototype,
        passed: &[&Given<Var>],
        result: Option<&Given<Var>>,
        at: usize,
    ) -> Result<(Vec<Ty>, Option<Ty>), Fault> {
        let kept = match (&proto.returns, result) {
            (Returns::Value(t), None) => {
                return Err(Fault::new(format!(
                    "`{f}` returns {}: `call(r, {f}, ..)` writes it to `r`, or `call(_, {f}, ..)` to nothing",
                    t.noun()
                )));
            }
            (Returns::Value(_), Some(Given::Special(s))) if s == "_" => None,
            (Returns::Value(t), Some(r)) => match reg_of(r) {
                Some((reg, _)) if reg.class == t.class() => Some(t.clone()),
                _ => {
                    let into = if *t == Ty::Int { "a gpr" } else { "a vector" };
                    return Err(Fault::at(
                        0,
                        format!("`{f}` returns {}, to {into} or `_`; this is {}", t.noun(), given(r)),
                    ));
                }
            },
            (Returns::Nothing, Some(_)) => {
                return Err(Fault::at(0, format!("`{f}` returns nothing: `call({f}, ..)` calls it")));
            }
            (Returns::Never, Some(_)) => {
                return Err(Fault::at(0, format!("`{f}` never returns: `call({f}, ..)` calls it")));
            }
            (_, None) => None,
        };
        if passed.len() != proto.params.len() {
            let takes = match proto.params.len() {
                0 => "no arguments".into(),
                1 => "1 argument".into(),
                n => format!("{n} arguments"),
            };
            return Err(Fault::at(at, format!("`{f}` takes {takes}, not {}", passed.len())));
        }
        let mut tys = vec![];
        for (k, ((name, t), a)) in proto.params.iter().zip(passed).enumerate() {
            let fits = match (t, a) {
                (Ty::Slice(_), _) => {
                    return Err(Fault::at(
                        at,
                        format!(
                            "`{f}` takes {} `{name}`, which a kernel passes to no function: it takes the address \
                             and the length as two numbers, `*const f32` and `n: usize`",
                            t.noun()
                        ),
                    ));
                }
                (Ty::Array(want), a) => {
                    self.array_arg(f, want, a).map_err(|m| Fault::at(at, m))?;
                    true
                }
                (_, Given::Var(v)) => v.reg().is_some_and(|(reg, _)| reg.class == t.class()),
                (Ty::Int, Given::Int(x)) => (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(x),
                (Ty::F32, Given::F32(_)) | (Ty::F64, Given::F64(_)) => true,
                _ => false,
            };
            if !fits {
                let what = match (t, a) {
                    (_, Given::Func(g)) => format!("the function `{g}`: `lea(p, [{g}])` puts its address in `p`"),
                    (Ty::F64, Given::F32(x)) => format!("the f32 {x}: `{x:?}f64` is an `f64`"),
                    (Ty::F32, Given::Int(x)) => format!("the integer {x}: `{x}.0` is an `f32`"),
                    (Ty::F64, Given::Int(x)) => format!("the integer {x}: `{x}.0f64` is an `f64`"),
                    (_, Given::F32(x)) => format!("the f32 {x}"),
                    (_, Given::F64(x)) => format!("the f64 {x}"),
                    (_, a) => given(a),
                };
                let which = if proto.params.len() == 1 { String::new() } else { format!(" as argument {}", k + 1) };
                return Err(Fault::at(at, format!("`{f}` takes {} `{name}`{which}; this is {what}", t.noun())));
            }
            tys.push(t.clone());
        }
        Ok((tys, kept))
    }

    /// Whether the call of `f` passes `a` as the array `want`: an array the kernel is given, whole, `[xs]`, or part of
    /// it, `[xs + 32]`, of the bytes `want` has, at a multiple of its elements' alignment, and one it writes only if
    /// the kernel may; or, in a kernel that is an `unsafe fn`, a gpr, as any pointer is passed; else why not.
    fn array_arg(&self, f: &str, want: &Array, a: &Given<Var>) -> Result<(), String> {
        let ty = Ty::Array(want.clone()).noun();
        let found = match a {
            Given::Var(v) if !self.safe && v.reg().is_some_and(|(reg, _)| reg.class == Class::Gpr) => return Ok(()),
            Given::Mem(m) if m.index.is_none() => m.base.and_then(|b| match b.0 {
                Place::Array(reg) => {
                    self.arrays.iter().find(|(r, _)| *r == reg).map(|(reg, have)| (*reg, have, m.disp))
                }
                _ => None,
            }),
            _ => None,
        };
        let Some((reg, have, disp)) = found else {
            return Err(format!(
                "`{f}` takes {ty}: an array the kernel is given, as `[xs]`, or part of it, as `[xs + 32]`; this is {}",
                given(a)
            ));
        };
        let xs = self.p.var_name(reg);
        let at = match disp {
            0 => format!("[{xs}]"),
            d if d < 0 => format!("[{xs} - {}]", d.unsigned_abs()),
            d => format!("[{xs} + {d}]"),
        };
        if disp < 0 {
            return Err(format!("`{f}` takes {ty} at `{at}`, before `{xs}` starts"));
        }
        if disp.unsigned_abs() + want.bytes() > have.bytes() {
            return Err(format!(
                "`{f}` takes {ty}, {}, at `{at}`, past the end of `{xs}`, {}",
                bytes(want.bytes()),
                bytes(have.bytes())
            ));
        }
        if want.write && !have.write {
            return Err(format!(
                "`{f}` writes through {ty}, and `{xs}` is a `{}`: a kernel only reads what it is given by `&`",
                have.ty()
            ));
        }
        if have.elem.align < want.elem.align {
            return Err(format!(
                "`{f}` takes {ty}, at a multiple of {}; `{xs}` is at a multiple of {}",
                want.elem.align, have.elem.align
            ));
        }
        if !disp.unsigned_abs().is_multiple_of(want.elem.align) {
            return Err(format!("`{f}` takes {ty}, at a multiple of {}; `{at}` is not one", want.elem.align));
        }
        Ok(())
    }

    /// How a call through a variable, of no functions taken together, passes `passed`, the
    /// operand `at`, and gives back to `result`: each in the file its variable is of, so each
    /// is a variable; or what is wrong.
    fn shaped(
        &self,
        passed: &[&Given<Var>],
        result: Option<&Given<Var>>,
        at: usize,
    ) -> Result<(Vec<Ty>, Option<Ty>), Fault> {
        let ty = |a: &Given<Var>, at: usize, what: &str| match reg_of(a) {
            Some((reg, _)) if reg.class == Class::Gpr => Ok(Ty::Int),
            Some(_) => Ok(Ty::F64),
            None => Err(Fault::at(
                at,
                format!(
                    "a call through a gpr {what} variables, each in the file it is of: this is {}; taking the \
                     functions it may call last, `call(r, fp, (a, b), (f, g))`, lets it be more",
                    given(a)
                ),
            )),
        };
        let kept = match result {
            Some(Given::Special(s)) if s == "_" => None,
            Some(r) => Some(ty(r, 0, "writes")?),
            None => None,
        };
        let tys = passed.iter().map(|a| ty(a, at, "passes")).collect::<Result<_, _>>()?;
        Ok((tys, kept))
    }

    /// Makes the kernel one that runs on a grid, as its body reads where it is, `ctaid.x` say, waits at `bar.sync(0)`
    /// or has shared memory, before its parameters are declared: each thread is given its place in the grid after them.
    pub fn placed(&mut self) {
        self.placed = true;
    }

    /// Writes each `bar.sync(0)` to tell the others by `xchg`.
    pub(crate) fn sync_by_xchg(&mut self) {
        self.sync_by_xchg = true;
    }

    /// Shared memory declared as `let name: ty`, `ty` being `shared<[f32; 64], 32>`, or `shared<[f32]>`, the launch's.
    /// A variable of the kernel's own stands for its address in the block's, which [`finish`](Kernel::finish) gives it
    /// a place in; the launch's are all at its start.
    fn new_shared(&mut self, name: &str, ty: &str) -> Result<usize, String> {
        let (_, size, len, align) = shape(ty, "shared")?;
        let offset = match len {
            Some(len) => {
                let end = self.shared.iter().filter_map(|s| Some(s.offset? + s.bytes?)).max().unwrap_or(0);
                let offset = end.next_multiple_of(align);
                // Within the most an address reaches past the block's.
                if len.checked_mul(size).and_then(|bytes| offset.checked_add(bytes)).is_none_or(|end| end > FRAME) {
                    return Err(format!(
                        "this makes the kernel's shared memory more than {FRAME} bytes, the most an address reaches \
                         past its start"
                    ));
                }
                Some(offset)
            }
            None => None,
        };
        let var = self.new_var(Class::Gpr, name);
        let bytes = len.map(|len| len * size);
        self.shared.push(Shared { var, offset, bytes, align, ty: ty.to_string() });
        Ok(self.shared.len() - 1)
    }

    /// Stack memory declared as `let name: ty`, `ty` being `local<[f32; 64], 32>`.
    fn new_memory(&mut self, name: &str, ty: &str) -> Result<SlotId, String> {
        let (elem, size, len, align) = shape(ty, "local")?;
        let Some(len) = len else {
            return Err(format!("`{ty}` has no size: stack memory has one, as in `local<[{elem}; 64]>`"));
        };
        // The frame as `frame::layout` will lay it out, this last.
        let (mut end, mut most) = (0, align);
        for slot in &self.p.slots {
            end = u64::next_multiple_of(end, slot.align.into()) + u64::from(slot.size);
            most = most.max(slot.align.into());
        }
        let bytes = len.checked_mul(size);
        let all = bytes
            .and_then(|b| end.next_multiple_of(align).checked_add(b))
            .and_then(|e| e.checked_next_multiple_of(most));
        let too_much = || {
            format!(
                "this makes the kernel's stack memory more than {FRAME} bytes, the most an address reaches past the \
                 stack pointer"
            )
        };
        let (Some(bytes), Some(..=FRAME)) = (bytes, all) else { return Err(too_much()) };
        let (Ok(size), Ok(align)) = (u32::try_from(bytes), u32::try_from(align)) else { return Err(too_much()) };
        self.p.slots.push(Slot { name: name.to_string(), size, align, spill: false });
        self.declared.push(ty.to_string());
        Ok(SlotId(self.p.slots.len() as u32 - 1))
    }

    /// The functions the kernel's calls may reach, each by what the source calls it, with repeats.
    pub fn calls(&self) -> impl Iterator<Item = &str> {
        self.sites.iter().flatten().flatten().map(String::as_str)
    }

    /// Whether a call of the kernel may reach any function: one at an address with no functions given.
    pub fn reaches_any(&self) -> bool {
        self.sites.iter().any(Option::is_none)
    }

    /// What the listing's header says of what the kernel's memory moves, as [`traffic::report`] has it. It goes before
    /// [`finish`](Kernel::finish), which adds instructions of kernite's own to the body.
    pub(crate) fn traffic(&self) -> Vec<String> {
        let arrays = self.arrays.iter().map(|(reg, array)| (reg.id, array.elem.align));
        let slices = self.slices.iter().map(|(reg, _, slice, _)| (reg.id, slice.elem.align));
        let pointers = self.pointers.iter().map(|&(reg, align)| (reg.id, align));
        traffic::report(&traffic::Known {
            p: &self.p,
            pointers: pointers.chain(arrays).chain(slices).collect(),
            shared: self.shared.iter().map(|s| (s.var.id, s.align)).collect(),
            statics: self.statics.iter().map(|s| s.align).collect(),
            own: &self.own,
            grid: self.grid,
            grid_name,
            thread: self.thread(),
            block: self.reads("ctaid"),
        })
    }

    /// Where a thread's place in the grid has `tid.x`, its number, of a kernel whose block shows that it has several
    /// threads: it reads `tid.x`, or waits at `bar.sync(0)`. Its report says whether two of them may write one line.
    fn thread(&self) -> Option<i32> {
        let meets = || self.meets.then(|| along_x("tid")).flatten();
        self.reads("tid").or_else(meets)
    }

    /// Where a thread's place in the grid has `register`'s number along x, of a kernel that reads it.
    fn reads(&self, register: &str) -> Option<i32> {
        let (place, grid) = (along_x(register)?, self.grid?);
        let reads =
            |a: &Arg<VReg>| matches!(a.operand, Operand::Mem(m) if m.base == Base::Reg(grid) && m.disp == place);
        let read = self.p.body.iter().any(|item| matches!(item, Item::Inst(inst) if inst.args.iter().any(reads)));
        read.then_some(place)
    }

    /// The first instruction that reads a bit of a vector that is not the kernel's own, if there is one: where it is in
    /// the source, if the source said, and what is wrong. A float the kernel takes is its own in the low 32 or 64 bits
    /// of its register. It goes before [`finish`](Kernel::finish), which adds instructions to the body. A body that is
    /// not whole has no such instruction: allocating registers says what is wrong with it.
    pub(crate) fn unowned(&self) -> Option<(Option<Span>, String)> {
        let start: Vec<_> = self.floats.iter().map(|(v, ty)| (*v, ty.width())).collect();
        let (i, message) = widths::check(&self.p, &start)?;
        Some((self.written_at(i).map(|s| s.1), message))
    }

    /// The first non-temporal store of a kernel that is no `unsafe fn` that it may return after with no `sfence` or
    /// `mfence` between, if there is one: where it is in the source, if the source said, and what is wrong. Its caller
    /// does what it likes next, and x86 may land the store after that. A body that is not whole has none.
    pub(crate) fn unordered(&self) -> Option<(Option<Span>, String)> {
        let (i, message) = self.safe.then(|| order::check(&self.p)).flatten()?;
        Some((self.written_at(i).map(|s| s.1), message))
    }

    /// The instruction of the source that wrote the instruction at `i` in the body, if the source said: its first
    /// item in the body, its place and those of its operands.
    fn written_at(&self, i: usize) -> Option<&(usize, Span, Vec<Span>)> {
        let before = self.starts.partition_point(|&(first, ..)| first <= i);
        before.checked_sub(1).and_then(|k| self.starts.get(k))
    }

    /// Proves what a kernel that is no `unsafe fn` reaches in its slices: inside each, and, on a grid, in a part of its
    /// own, which leaves what each launch must hold, with its certificate. It is an error at the first address it
    /// cannot prove: where it is in the source, if the source said, and what is wrong. A kernel that is an `unsafe fn`
    /// proves nothing. It goes before [`finish`](Kernel::finish), as [`unowned`](Kernel::unowned) does.
    pub(crate) fn prove(&self) -> Result<grid::Proved, (Option<Span>, String)> {
        if !self.safe {
            return Ok((vec![], None));
        }
        let said = |(at, operand, message): (usize, usize, String)| {
            let place = self.written_at(at).map(|(_, span, operands)| operands.get(operand).copied().unwrap_or(*span));
            (place, message)
        };
        if self.placed {
            let (accesses, barriers) = (&self.inside, &self.own);
            return grid::prove(&self.p, self.places(), &self.launched, accesses, &self.reached, barriers)
                .map_err(said);
        }
        if self.slices.is_empty() {
            return Ok((vec![], None));
        }
        let slices: Vec<_> = self
            .slices
            .iter()
            .map(|(_, var, slice, _)| SliceArg {
                var: *var,
                size: slice.elem.size,
                align: slice.elem.align,
                writable: slice.write,
            })
            .collect();
        let certificate = bounds::prove(&self.p.name, &self.p, &slices, &self.inside).map_err(said)?;
        Ok((vec![], certificate))
    }

    /// What a block of it needs, if it waits at `bar.sync(0)` or has shared memory: the bytes of shared memory of its
    /// own, up to the next multiple of their address's, and that, which the launch's memory is at as well.
    pub(crate) fn block(&self) -> Option<(u32, u32)> {
        if !self.meets && self.shared.is_empty() {
            return None;
        }
        let align = self.shared.iter().map(|s| s.align).max().unwrap_or(1);
        let end = self.shared.iter().filter_map(|s| Some(s.offset? + s.bytes?)).max().unwrap_or(0);
        // Within the frame's bytes, and a page's multiple of them within a `u32`.
        let end = u32::try_from(end.next_multiple_of(align)).unwrap_or(u32::MAX);
        Some((end, u32::try_from(align).unwrap_or(1)))
    }

    /// The kernel as written. One that runs on a grid takes its place in it, read or not, as
    /// the launcher passes it; and one that loads MXCSR gives the caller's back. A call does to registers what
    /// `changes` says of the functions it may reach; where that is `None`, or the call may reach any function, it
    /// changes every register a callee may.
    ///
    /// A call that may run SSE code, which pays for an upper half set, has a marker before it, which the frame turns
    /// into a `vzeroupper` where the kernel may have set one. `sse` says whether a call of the function it is given
    /// may, as its listing does: a call at an address with no functions given may, and a call of a function that may,
    /// or that calls one. A call of the kernel itself runs what its other calls do. There is none before a call that
    /// passes all of a ymm or takes all of one back: its callee runs AVX instructions, and `vzeroupper` would clear
    /// the upper half of a ymm it passes.
    pub fn finish(
        mut self,
        changes: impl Fn(&[String]) -> Option<Vec<Clobber>>,
        sse: impl Fn(&str) -> bool,
    ) -> Program<Op> {
        if self.placed {
            self.grid();
        }
        self.place_shared();
        if let Some(s) = self.mxcsr {
            self.keep_mxcsr(s);
        }
        let calls = self.p.body.iter_mut().filter_map(|item| match item {
            Item::Inst(inst) if inst.op == Op::Call => Some(inst),
            _ => None,
        });
        let me = self.p.name.as_str();
        // Whether each call, in the order of the body, may run SSE code, but for a call of the kernel itself.
        let mut may = vec![];
        for (call, reaches) in calls.zip(&self.sites) {
            if let Some(clobbers) = reaches.as_deref().and_then(&changes) {
                call.clobbers = clobbers;
            }
            let others = reaches.as_deref().is_none_or(|r| r.iter().filter(|f| *f != me).any(|f| sse(f)));
            may.push(others && !call.implicit.iter().any(ymm));
        }
        // A call of the kernel itself may run SSE code if one of its other calls may.
        let itself = may.iter().any(|&m| m);
        let names_me = |reaches: &Option<Vec<String>>| reaches.as_deref().is_some_and(|r| r.iter().any(|f| f == me));
        let mut marks = self.sites.iter().zip(may).map(|(reaches, m)| m || (itself && names_me(reaches)));
        let marker = || {
            Item::Inst(Inst { op: Op::Vzeroupper, args: vec![], implicit: vec![], flow: Flow::Next, clobbers: vec![] })
        };
        self.p.body = std::mem::take(&mut self.p.body)
            .into_iter()
            .flat_map(|item| {
                let mark = matches!(&item, Item::Inst(inst) if inst.op == Op::Call) && marks.next() == Some(true);
                mark.then(marker).into_iter().chain([item])
            })
            .collect();
        self.p
    }

    /// Gives each address of shared memory its place: past the register that holds the block's own, or the launch's,
    /// which the kernel loads from its place in the grid as it starts.
    fn place_shared(&mut self) {
        if self.shared.is_empty() {
            return;
        }
        let grid = self.grid();
        let (mut own, mut launch) = (None, None);
        let shared = std::mem::take(&mut self.shared);
        for item in &mut self.p.body {
            let Item::Inst(inst) = item else { continue };
            for a in inst.args.iter_mut().chain(&mut inst.implicit) {
                let Operand::Mem(m) = &mut a.operand else { continue };
                let Base::Reg(r) = m.base else { continue };
                let Some(var) = shared.iter().find(|s| s.var == r) else { continue };
                let (base, offset, name) = match var.offset {
                    Some(offset) => (&mut own, offset, "shared"),
                    None => (&mut launch, 0, "launched"),
                };
                let base = *base.get_or_insert_with(|| {
                    let id = self.p.regs.len() as u32;
                    self.p.regs.push(RegInfo { class: Class::Gpr, name: name.into() });
                    VReg { id, class: Class::Gpr }
                });
                m.base = Base::Reg(base);
                // The address was checked to fit past its variable, and the variable past the block's.
                m.disp = i32::try_from(offset).map_or(m.disp, |offset| m.disp.saturating_add(offset));
            }
        }
        let load = |to: VReg, at: i32| {
            let args = vec![
                Arg { operand: Operand::Reg(to, W64), access: Write },
                Arg {
                    operand: Operand::Mem(Mem { base: Base::Reg(grid), index: None, disp: at, width: W64 }),
                    access: Read,
                },
            ];
            Item::Inst(Inst { op: Op::Mov, args, implicit: vec![], flow: Flow::Next, clobbers: vec![] })
        };
        let loads = [(own, SHARED), (launch, LAUNCHED)].into_iter().filter_map(|(base, at)| Some(load(base?, at)));
        self.p.body = loads.chain(std::mem::take(&mut self.p.body)).collect();
    }

    /// Stores the caller's MXCSR in `s` as the kernel starts, and loads it back before each
    /// `ret`: SysV has a function keep the control bits of MXCSR, its rounding among them, as
    /// it found them.
    fn keep_mxcsr(&mut self, s: SlotId) {
        let at = |access| Arg {
            operand: Operand::Mem(Mem { base: Base::Slot(s), index: None, disp: 0, width: W32 }),
            access,
        };
        let inst = |op, access| {
            Item::Inst(Inst { op, args: vec![at(access)], implicit: vec![], flow: Flow::Next, clobbers: vec![] })
        };
        let mut body = vec![Item::Note("the caller's mxcsr, which it gets back".into()), inst(Op::Vstmxcsr, Write)];
        for item in std::mem::take(&mut self.p.body) {
            // Not before `ud2` or a call of a function that never returns, which come back to no
            // caller.
            if matches!(&item, Item::Inst(i) if i.op == Op::Ret) {
                body.push(inst(Op::Vldmxcsr, Read));
            }
            body.push(item);
        }
        self.p.body = body;
    }

    /// The variable a thread of a kernel that runs on a grid is given its place there in: a
    /// parameter after the others, in the register SysV passes the next integer in, which
    /// [`Target::param`] leaves free.
    fn grid(&mut self) -> VReg {
        if let Some(g) = self.grid {
            return g;
        }
        let g = self.new_var(Class::Gpr, "grid");
        // `param` keeps a kernel that runs on a grid to five integers, which leaves a register for the grid.
        if let Some(&at) = INT_PARAMS.get(self.ints) {
            self.p.params.push((g, at));
            self.p.signature.params.push(Class::Gpr);
        }
        self.grid = Some(g);
        g
    }

    /// The register the thread's place in the grid is at, if the kernel reads it, and each number of it that a proof
    /// reads, at its displacement.
    fn places(&self) -> Option<(VReg, Vec<(i32, Atom)>)> {
        let names = (0..).map_while(kernite_lang::name_in_grid);
        let numbers = (0..).zip(names).filter_map(|(at, name): (i32, &str)| {
            let (register, axis) = name.split_once('.')?;
            Some((8 * at, grid_atom(register, axis)?))
        });
        self.grid.map(|grid| (grid, numbers.collect()))
    }

    /// A label of the kernel's own code.
    fn own_label(&mut self) -> Label {
        self.labels -= 1;
        Label(self.labels + 1)
    }

    /// The memory that `name`, which is no variable, is if it is a number of where a thread is in the grid, `ctaid.x`
    /// say, 8 bytes in the place its thread is given. `None` for a name that is not the grid's.
    fn grid_value(&mut self, name: &str) -> Result<Option<Given<Var>>, String> {
        if let Some(of) = name.strip_prefix("grid.") {
            let instead = match of {
                "thread" => "a thread's place in its block is `tid.x`",
                "threads" => "how many threads a block has is `ntid.x`",
                _ => "a thread of a grid reads where it is as `ctaid`, `nctaid`, `tid` and `ntid`",
            };
            return Err(format!("`{name}` is none of x86's: {instead}"));
        }
        let place = name.split_once('.').and_then(|(register, axis)| kernite_lang::place_in_grid(register, axis));
        let Some(at) = place else { return Ok(None) };
        let disp = 8 * i32::try_from(at).map_err(|e| e.to_string())?;
        let base = Var(Place::Reg(self.grid(), View::R64));
        let place = Given::Mem(kernite_lang::Mem { base: Some(base), index: None, disp: disp.into() });
        Ok(Some(Given::Sized(forms::word(W64).into(), Box::new(place))))
    }

    /// `bar.sync(0)`, which waits until every thread of the block has come to it: code of the kernel's own, for it
    /// calls nothing. It is a dissemination barrier, as kernite-cpu's `Meet` says: the thread counts one more time,
    /// then at each step stores that in the line it tells, and waits until the line it waits on holds as much,
    /// spinning with `pause`, as Intel asks of a loop that spins. x86 makes a thread's stores seen in the order it
    /// makes them, and what one thread has seen, those that see its stores see, so a thread past the last step sees
    /// what every thread wrote before it came.
    fn meet(&mut self, name: &str, args: &[Given<Var>], guard: bool) -> Result<(), Fault> {
        if name != "bar.sync" || !matches!(args, [Given::Int(0)]) {
            return Err(Fault::new(
                "a block of x86 threads has one barrier, of all of them, `bar.sync(0)`: a kernel makes others of \
                 shared memory and `lock.xadd`, as GUIDE.md shows",
            ));
        }
        if guard {
            return Err(Fault::new(
                "`bar.sync(0)` is for every thread of the block, under no `if`: kernite writes it with no guard, and a \
                 kernel that wants it under a condition the same in every thread of a block jumps around it",
            ));
        }
        self.meets = true;
        let from = self.p.body.len();
        let grid = self.grid();
        let (step, wait, told, done) = (self.own_label(), self.own_label(), self.own_label(), self.own_label());
        // The thread's barrier, then each step of it in turn; and the address of each of a step's lines.
        let meet = self.new_var(Class::Gpr, "meet");
        let count = self.new_var(Class::Gpr, "count");
        let line = self.new_var(Class::Gpr, "line");
        let reg = |v: VReg, access: Access| Arg { operand: Operand::Reg(v, W64), access };
        let mem = |base: VReg, disp: i32, access: Access| Arg {
            operand: Operand::Mem(Mem { base: Base::Reg(base), index: None, disp, width: W64 }),
            access,
        };
        let int = |value: i64| Arg { operand: Operand::Imm(Imm { value, hex: false }), access: Read };
        let to = |l: Label| vec![Arg { operand: Operand::Label(l), access: Read }];
        self.p.body.push(Item::Note("bar.sync(0)".into()));
        self.push(Op::Mov, vec![reg(meet, Write), mem(grid, MEET, Read)], vec![], Flow::Next);
        self.push(Op::Mov, vec![reg(count, Write), mem(meet, COUNT, Read)], vec![], Flow::Next);
        self.push(Op::Inc, vec![reg(count, ReadWrite)], vec![], Flow::Next);
        self.push(Op::Mov, vec![mem(meet, COUNT, Write), reg(count, Read)], vec![], Flow::Next);
        self.push(Op::Add, vec![reg(meet, ReadWrite), int(STEPS.into())], vec![], Flow::Next);
        self.p.body.push(Item::Label(step));
        self.push(Op::Mov, vec![reg(line, Write), mem(meet, 0, Read)], vec![], Flow::Next);
        self.push(Op::Test, vec![reg(line, Read), reg(line, Read)], vec![], Flow::Next);
        self.push(Op::Jz, to(done), vec![], Flow::Branch(done));
        if self.sync_by_xchg {
            let sent = self.new_var(Class::Gpr, "sent");
            self.push(Op::Mov, vec![reg(sent, Write), reg(count, Read)], vec![], Flow::Next);
            self.push(Op::Xchg, vec![mem(line, 0, ReadWrite), reg(sent, ReadWrite)], vec![], Flow::Next);
        } else {
            self.push(Op::Mov, vec![mem(line, 0, Write), reg(count, Read)], vec![], Flow::Next);
        }
        self.push(Op::Mov, vec![reg(line, Write), mem(meet, 8, Read)], vec![], Flow::Next);
        self.p.body.push(Item::Label(wait));
        self.push(Op::Cmp, vec![mem(line, 0, Read), reg(count, Read)], vec![], Flow::Next);
        self.push(Op::Jae, to(told), vec![], Flow::Branch(told));
        self.push(Op::Pause, vec![], vec![], Flow::Next);
        self.push(Op::Jmp, to(wait), vec![], Flow::Jump(wait));
        self.p.body.push(Item::Label(told));
        self.push(Op::Add, vec![reg(meet, ReadWrite), int(16)], vec![], Flow::Next);
        self.push(Op::Jmp, to(step), vec![], Flow::Jump(step));
        self.p.body.push(Item::Label(done));
        self.own.push(from..self.p.body.len());
        Ok(())
    }

    /// A new variable `name` for the next integer the kernel takes, in the register SysV passes it in; or why there is
    /// none.
    fn next_int(&mut self, name: &str) -> Result<VReg, String> {
        if self.placed && self.ints == INT_PARAMS.len() - 1 {
            return Err("a kernel that runs on a grid takes five integers at most: SysV passes six in registers, and \
                        the sixth is the thread's place in the grid"
                .into());
        }
        let at = *INT_PARAMS.get(self.ints).ok_or(SEVENTH)?;
        self.ints += 1;
        let reg = self.new_var(Class::Gpr, name);
        self.p.params.push((reg, at));
        self.p.signature.params.push(Class::Gpr);
        Ok(reg)
    }

    fn new_var(&mut self, class: Class, name: &str) -> VReg {
        let id = self.p.regs.len() as u32;
        self.p.regs.push(RegInfo { class, name: name.to_string() });
        VReg { id, class }
    }

    fn push(&mut self, op: Op, args: Vec<Arg<VReg>>, implicit: Vec<Arg<VReg>>, flow: Flow) {
        self.p.body.push(Item::Inst(Inst { op, args, implicit, flow, clobbers: vec![] }));
    }

    /// Read-only `bytes`, aligned to their size up to 32, stored once however often asked for.
    fn constant(&mut self, bytes: &[u8]) -> ConstId {
        self.p.constant(bytes, constant_align(bytes.len()))
    }

    fn ret(&mut self, args: &[Given<Var>]) -> Result<(), Fault> {
        let given = match args {
            [a] => reg_of(a).map(|(reg, _)| reg),
            _ => None,
        };
        let (reg, width, at) = match (&self.returns, args, given) {
            (Returns::Nothing, [], _) => {
                self.push(Op::Ret, vec![], vec![], Flow::Return);
                return Ok(());
            }
            (Returns::Value(Ty::Int), _, Some(r)) if r.class == Class::Gpr => (r, W64, INT_RESULT),
            (Returns::Value(t @ (Ty::F32 | Ty::F64)), _, Some(r)) if r.class == Class::Vec => {
                (r, t.width(), FLOAT_RESULT)
            }
            (Returns::Nothing, ..) => return Err(Fault::new("this kernel returns nothing: `ret()`")),
            (Returns::Never, ..) => {
                return Err(Fault::new(format!("`{}` never returns, `-> !`: {NEVER}", self.p.name)));
            }
            (Returns::Value(Ty::Int), ..) => {
                return Err(Fault::new("this kernel returns an integer: `ret(g)`, `g` a gpr"));
            }
            (Returns::Value(_), ..) => return Err(Fault::new("this kernel returns a float: `ret(v)`, `v` a vector")),
        };
        if !self.p.results.contains(&(reg, at)) {
            self.p.results.push((reg, at));
        }
        let implicit = vec![Arg { operand: Operand::Reg(reg, width), access: Read }];
        self.push(Op::Ret, vec![], implicit, Flow::Return);
        Ok(())
    }

    /// `zero(v)` and `ones(v)`: all bits clear or set, reading nothing.
    fn fill(&mut self, ones: bool, args: &[Given<Var>]) -> Result<(), Fault> {
        let name = if ones { "ones" } else { "zero" };
        let Some((v, view)) = (match args {
            [a] => reg_of(a),
            _ => None,
        }) else {
            return Err(Fault::new(format!("`{name}` takes the variable it sets")));
        };
        let reg = |w: Width, access: Access| Arg { operand: Operand::Reg(v, w), access };
        match (v.class, ones) {
            // A VEX write to the low half clears the rest, so zeros cost the shorter encoding.
            (Class::Vec, false) => self.push(
                Op::Vxorps,
                vec![reg(W128, Write), reg(W128, Ignored), reg(W128, Ignored)],
                vec![],
                Flow::Next,
            ),
            (Class::Vec, true) => {
                let w = view.width();
                self.push(Op::Vpcmpeqd, vec![reg(w, Write), reg(w, Ignored), reg(w, Ignored)], vec![], Flow::Next)
            }
            (_, false) => self.push(Op::Xor, vec![reg(W32, Write), reg(W32, Ignored)], vec![], Flow::Next),
            (_, true) => {
                let all = Arg { operand: Operand::Imm(Imm { value: -1, hex: false }), access: Read };
                self.push(Op::Mov, vec![reg(W64, Write), all], vec![], Flow::Next)
            }
        }
        Ok(())
    }

    /// The operands of `form` built from `args`, which fit it, for the instruction `name`; those
    /// it reaches without writing them out: the vector of indices of a gather's memory, at its
    /// width, and the registers it names; and the moves that follow the instruction, which give
    /// those it writes back.
    fn build(&mut self, form: &Form, args: &[Given<Var>], name: &str) -> Result<(Args, Args, Moves), Fault> {
        let (mut out, mut implicit, mut back) = (vec![], vec![], vec![]);
        let (mut indices, mut writes) = (None, vec![]);
        for (i, (spec, a)) in form.operands.iter().zip(args).enumerate() {
            let mut access = spec.access;
            if spec.kind == Kind::AtRdi {
                let m = self.memory(a, spec.kind, access, name, i).map_err(|m| Fault::at(i, m))?;
                implicit.push(self.at_rdi(m));
                continue;
            }
            let operand = match a {
                Given::Var(v) if let Some((reg, view)) = v.reg() => {
                    if access != Read {
                        // A register the instruction names is a variable of its own, and a variable holds one value.
                        let named = matches!(spec.kind, Kind::Fixed(..));
                        if named && let Some(&(_, first)) = writes.iter().find(|&&(r, _)| r == reg) {
                            let (held, first, second) = (self.p.var_name(reg), written(first), written(spec.kind));
                            let msg = format!("`{name}` writes {first} and {second}: `{held}` is both");
                            return Err(Fault::at(i, msg));
                        }
                        writes.push((reg, spec.kind));
                    }
                    if let Kind::Fixed(to, w) = spec.kind {
                        let (placed, give) = self.place(reg, to, w, access);
                        implicit.push(placed);
                        back.extend(give);
                        continue;
                    }
                    if spec.kind == Kind::Cl {
                        out.push(self.place(reg, RCX, W8, Read).0);
                        continue;
                    }
                    // A write to a gpr's r16 or r8 keeps the rest of it, which it so reads.
                    if access == Write && matches!(view, View::R16 | View::R8) {
                        access = ReadWrite;
                    }
                    Operand::Reg(reg, view.width())
                }
                // Past 2^63 as the 64 bits are, as `mov` takes them.
                Given::Int(x) => Operand::Imm(Imm { value: *x as i64, hex: matches!(spec.kind, Kind::Control(_)) }),
                Given::Mem(_) | Given::Data(_) | Given::Sized(..) | Given::Code(_) => {
                    let m = self.memory(a, spec.kind, access, name, i).map_err(|m| Fault::at(i, m))?;
                    if let (Kind::Vsib(_, w), Some((index, _))) = (spec.kind, m.index) {
                        implicit.push(Arg { operand: Operand::Reg(index, w), access: Read });
                        indices = Some(index);
                    }
                    Operand::Mem(m)
                }
                Given::Label(l) => Operand::Label(Label(*l)),
                _ => return Err(Fault::at(i, takes_no(name, a))),
            };
            out.push(Arg { operand, access });
        }
        if self.safe
            && let Some((m, offset)) = bit_at(name, &out)
        {
            let held = match m.base {
                Base::Reg(array) => self.p.var_name(array),
                Base::Slot(slot) => self.p.slots.get(slot.0 as usize).map_or("", |s| s.name.as_str()),
                _ => "",
            };
            return Err(Fault::at(
                1,
                format!(
                    "`{name}` reaches a bit at the offset in `{}`, which kernite cannot keep inside `{held}`, so a \
                     kernel that does is an `unsafe fn`",
                    self.p.var_name(offset)
                ),
            ));
        }
        if let Some(index) = indices {
            self.apart(name, &out, index)?;
        }
        Ok((out, implicit, back))
    }

    /// Whether the gather `name`, of the operands `out` and at indices in `index`, has its
    /// result, its indices and its mask in three registers, without which it faults; else why
    /// not.
    fn apart(&self, name: &str, out: &[Arg<VReg>], index: VReg) -> Result<(), Fault> {
        let reg = |a: &Arg<VReg>| match a.operand {
            Operand::Reg(reg, _) => Some(reg),
            _ => None,
        };
        let (Some(result), Some(mask)) = (out.first().and_then(reg), out.get(2).and_then(reg)) else { return Ok(()) };
        let pairs = [
            (result, "result", mask, "mask", 2),
            (result, "result", index, "indices", 1),
            (index, "indices", mask, "mask", 2),
        ];
        for (a, one, b, other, at) in pairs {
            if a == b {
                let v = self.p.var_name(a);
                return Err(Fault::at(
                    at,
                    format!(
                        "`{name}` faults unless its result, its indices and its mask are three registers; `{v}` is its \
                         {one} and its {other}"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The variable `reg` as an operand that the instruction names as the register `to`, at `w`, which it reads, and
    /// writes if `access` says so: the operand it reaches without writing it out, and the move that gives `reg` back
    /// what the instruction leaves in the register, if it writes it.
    ///
    /// Kernite places `reg` as it places a call's argument and result: in a variable of its own pinned to the register,
    /// which a move before the instruction fills, unless the instruction writes it whole and reads none of it. The
    /// moves are of the whole gpr, as a call's are, so that the instruction changes what it writes of `reg` and no
    /// more: a write of `r16` or `r8` keeps the rest of it, which it so reads.
    fn place(&mut self, reg: VReg, to: PReg, w: Width, access: Access) -> (Arg<VReg>, Option<Inst<Op, VReg>>) {
        let held = self.p.var_name(reg).to_string();
        let pinned = self.new_var(to.class, &held);
        self.p.pinned.push((pinned, to));
        let access = if access == Write && w < W32 { ReadWrite } else { access };
        // The whole of a gpr moves, and of a vector the xmm it is.
        let all = w.max(W64);
        if access != Write {
            self.p.body.push(Item::Inst(SysV.copy(pinned, reg, all)));
        }
        (Arg { operand: Operand::Reg(pinned, w), access }, (access != Read).then(|| SysV.copy(reg, pinned, all)))
    }

    /// Puts the address of `m`, which an instruction reaches at `rdi`, there: in a variable pinned to `rdi`, which the
    /// instruction reads and the listing does not name. A pointer alone is copied, as [`place`](Self::place) does, and
    /// any other address taken with `lea`.
    fn at_rdi(&mut self, m: Mem<VReg>) -> Arg<VReg> {
        let pointer = match m {
            Mem { base: Base::Reg(p), index: None, disp: 0, .. } => Some(p),
            _ => None,
        };
        let name = pointer.map_or("rdi", |p| self.p.var_name(p)).to_string();
        let pinned = self.new_var(Class::Gpr, &name);
        self.p.pinned.push((pinned, RDI));
        match pointer {
            Some(p) => self.p.body.push(Item::Inst(SysV.copy(pinned, p, W64))),
            None => {
                let to = Arg { operand: Operand::Reg(pinned, W64), access: Write };
                let from = Arg { operand: Operand::Mem(Mem { width: W64, ..m }), access: Read };
                self.push(Op::Lea, vec![to, from], vec![], Flow::Next);
            }
        }
        Arg { operand: Operand::Reg(pinned, W64), access: Read }
    }

    /// The memory `a`, the operand `arg` of the instruction `name`, which reaches what `kind` says with `access`.
    fn memory(
        &mut self,
        a: &Given<Var>,
        kind: Kind,
        access: Access,
        name: &str,
        arg: usize,
    ) -> Result<Mem<VReg>, String> {
        let a = match a {
            Given::Sized(_, inner) => inner.as_ref(),
            a => a,
        };
        // `lea` reaches nothing, and prints no size.
        let width = kind.size().unwrap_or(W64);
        let m = match a {
            Given::Data(bytes) => {
                if matches!(access, Write | ReadWrite) {
                    return Err(format!("`{name}` writes this memory, which holds data known now and is read-only"));
                }
                if kind != Kind::Addr && width.bytes() as usize > bytes.len() {
                    return Err(format!("this reads {} bytes of a constant of {}", width.bytes(), bytes.len()));
                }
                return Ok(Mem { base: Base::Const(self.constant(bytes)), index: None, disp: 0, width });
            }
            Given::Code(f) => {
                self.called(f, 0).map_err(|e| e.message)?;
                return Ok(Mem { base: Base::Func(self.func(f)), index: None, disp: 0, width });
            }
            Given::Mem(m) => m,
            _ => return Err(takes_no(name, a)),
        };
        // Memory stands for its address, which comes first, and a vector of indices is the
        // index; each may be added as it is.
        let (mut base, mut index) = (m.base, m.index);
        if let (Some(b), Some((i, 1))) = (base, index)
            && ((b.reg().is_some() && i.reg().is_none()) || (b.vector() && !i.vector()))
        {
            (base, index) = (Some(i), Some((b, 1)));
        }
        if let (Some(b), None) = (base, index)
            && b.vector()
        {
            (base, index) = (None, Some((b, 1)));
        }
        if let Some((i, k)) = index
            && let Some((held, _)) = self.declared(i)
        {
            return Err(match base.and_then(|b| self.declared(b)) {
                Some((other, _)) => format!("an address names one memory at most; `{other}` and `{held}` are two"),
                None => {
                    let added = if matches!(i.0, Place::Static(_)) { "8" } else { "i * 4" };
                    format!(
                        "an address adds memory as it is, as in `[{held} + {added}]`; this multiplies `{held}` by {k}"
                    )
                }
            });
        }
        if let Some(b) = base
            && b.vector()
        {
            return Err(match index {
                Some((i, _)) if i.vector() => "an address is at one vector of indices at most".into(),
                _ => "an address multiplies its vector of indices, as in `[p + v * 4]`; this multiplies a gpr".into(),
            });
        }
        // x86 scales by 1, 2, 4 or 8, so an index with no base beside it, times 3, 5 or 9, is its
        // own base: `[n * 5]` is `[n + n * 4]`.
        if let (None, Some((i, k @ (3 | 5 | 9)))) = (base, index)
            && !i.vector()
        {
            (base, index) = (Some(i), Some((i, k - 1)));
        }
        let held = base.filter(|b| b.reg().is_none());
        if let (Some(Var(Place::Static(s))), Some((Var(Place::Reg(i, _)), k))) = (held, index) {
            let (held, i) = (self.statics.get(s.0 as usize).map_or("", |s| s.name.as_str()), self.p.var_name(i));
            let scaled = if k == 1 { i.to_string() } else { format!("{i} * {k}") };
            return Err(format!(
                "x86 reaches memory of the module's at a displacement from `rip`, with no register beside it: \
                 `lea(p, [{held}])` puts the address of `{held}` in `p`, for `[p + {scaled}]`"
            ));
        }
        let whole = |v: Var| match v.0 {
            Place::Reg(reg, View::R64) => Ok(reg),
            _ => Err(format!("an address is made of gprs seen whole; this is {}", given(&Given::Var(v)))),
        };
        let base = if held.is_some() { None } else { base.map(whole).transpose()? };
        let index = match index {
            Some((v, k)) => {
                let Ok(scale @ (1 | 2 | 4 | 8)) = u8::try_from(k) else {
                    return Err(format!("x86 scales an index by 1, 2, 4 or 8, not {k}"));
                };
                // A vector of indices, which the form fits at its width, is seen whole or not.
                let reg = match v.reg() {
                    Some((reg, _)) if reg.class == Class::Vec => reg,
                    _ => whole(v)?,
                };
                Some((reg, scale))
            }
            None => None,
        };
        let far = || format!("{} bytes are too far for an address", m.disp);
        if self.safe
            && kind == Kind::Addr
            && let Some((memory, _)) = held.and_then(|v| self.declared(v))
        {
            return Err(format!(
                "`{name}` puts the address of `{memory}` in a register, where kernite cannot check what it reaches, \
                 so a kernel that does is an `unsafe fn`"
            ));
        }
        match held.map(|v| v.0) {
            Some(Place::Stack(s))
                if let (Some(slot), Some(ty)) = (self.p.slots.get(s.0 as usize), self.declared.get(s.0 as usize)) =>
            {
                let memory = Region {
                    name: &slot.name,
                    bytes: Some(slot.size.into()),
                    align: slot.align.into(),
                    ty: Some(ty),
                    proved: false,
                };
                self.within(memory, index, m.disp, kind, access, name)?;
                let disp = i32::try_from(m.disp).map_err(|_| far())?;
                return Ok(Mem { base: Base::Slot(s), index, disp, width });
            }
            Some(Place::Static(s)) if let Some(st) = self.statics.get(s.0 as usize) => {
                if st.constant && kind != Kind::Addr && matches!(access, Write | ReadWrite) {
                    return Err(format!(
                        "`{name}` {} `{}`, which is constant memory: the kernels only read it",
                        verb(access),
                        st.name
                    ));
                }
                let memory = Region {
                    name: &st.name,
                    bytes: Some(st.bytes()),
                    align: st.align,
                    ty: Some(&st.ty),
                    proved: false,
                };
                self.within(memory, None, m.disp, kind, access, name)?;
                let held = &st.name;
                let Ok(disp) = i32::try_from(m.disp) else {
                    return Err(format!(
                        "a displacement is 32 bits, signed, and holds no {}: index it, as in `lea(p, [{held}])` and \
                         `[p + i]`, where `i` holds {}",
                        m.disp, m.disp
                    ));
                };
                if st.far && kind != Kind::Addr {
                    return Err(format!(
                        "x86 reaches memory of the module's past `rip`'s reach by its address, not at a displacement \
                         from `rip`: `lea(p, [{held}])` puts the address of `{held}` in `p`, and `[p]` is what it \
                         holds"
                    ));
                }
                return Ok(Mem { base: Base::Static(s), index: None, disp, width });
            }
            Some(Place::Shared(at)) if let Some(s) = self.shared.get(at) => {
                let name_of = self.p.var_name(s.var);
                let memory = Region { name: name_of, bytes: s.bytes, align: s.align, ty: Some(&s.ty), proved: true };
                self.within(memory, index, m.disp, kind, access, name)?;
                let disp = i32::try_from(m.disp).ok().filter(|_| {
                    s.offset.is_none_or(|offset| offset.checked_add_signed(m.disp).is_some_and(|at| at <= FRAME))
                });
                let disp = disp.ok_or_else(far)?;
                if self.safe
                    && let Some(width) = kind.size()
                {
                    let write = matches!(access, Write | ReadWrite);
                    let reached = self.reached_in_shared(at, index, disp, (width, kind), write, name, arg)?;
                    self.reached.push(reached);
                }
                return Ok(Mem { base: Base::Reg(s.var), index, disp, width });
            }
            Some(Place::Array(reg)) if let Some((_, array)) = self.arrays.iter().find(|(r, _)| *r == reg) => {
                let given = self.p.var_name(reg);
                if !array.write && kind != Kind::Addr && matches!(access, Write | ReadWrite) {
                    return Err(format!(
                        "`{name}` {} `{given}`, which is `{}`: a kernel only reads what it is given by `&`, and writes \
                         what it is given by `&mut`",
                        verb(access),
                        array.ty()
                    ));
                }
                let memory = Region {
                    name: given,
                    bytes: Some(array.bytes()),
                    align: array.elem.align,
                    ty: None,
                    proved: false,
                };
                self.within(memory, index, m.disp, kind, access, name)?;
                let disp = i32::try_from(m.disp).map_err(|_| far())?;
                return Ok(Mem { base: Base::Reg(reg), index, disp, width });
            }
            Some(Place::Slice(reg))
                if let Some((_, len, slice, param)) = self.slices.iter().find(|(r, ..)| *r == reg) =>
            {
                let given = self.p.var_name(reg);
                if !slice.write && kind != Kind::Addr && matches!(access, Write | ReadWrite) {
                    return Err(format!(
                        "`{name}` {} `{given}`, which is `{}`: a kernel only reads what it is given by `&`, and writes \
                         what it is given by `&mut`",
                        verb(access),
                        slice.ty()
                    ));
                }
                let memory = Region { name: given, bytes: None, align: slice.elem.align, ty: None, proved: false };
                self.within(memory, index, m.disp, kind, access, name)?;
                let disp = i32::try_from(m.disp).map_err(|_| far())?;
                if self.safe
                    && let Some(width) = kind.size()
                {
                    let write = matches!(access, Write | ReadWrite);
                    let need = if let Kind::Aligned(_) = kind { u64::from(width.bytes()) } else { 1 };
                    let to = (reg, *len, slice, *param);
                    let inside = self.inside_slice(to, index, disp, (width, need), write, name, arg)?;
                    self.inside.push(inside);
                }
                return Ok(Mem { base: Base::Reg(reg), index, disp, width });
            }
            _ => {}
        }
        // A thread reads its place in the grid at the launcher's pointer, which the launcher alone writes: an
        // instruction that does otherwise with it is refused as it is built.
        let place = base.is_some() && base == self.grid;
        if self.safe && kind != Kind::Addr && access != Ignored && !place {
            let at = base.or(index.map(|(i, _)| i)).map_or(String::new(), |r| self.p.var_name(r).to_string());
            return Err(format!(
                "`{name}` reaches memory at the address in `{at}`, which kernite cannot check, so a kernel that does \
                 is an `unsafe fn`"
            ));
        }
        if let Kind::Aligned(width) = kind {
            let mut held = base.into_iter().chain(index.map(|(i, _)| i));
            let pointer = held.find(|r| self.pointers.iter().any(|(p, _)| p == r));
            let pointer = pointer.map(|r| self.p.var_name(r).to_string());
            self.aligned.insert((pointer, width.bytes(), name.into()));
        }
        let disp = i32::try_from(m.disp).map_err(|_| far())?;
        Ok(Mem { base: base.map_or(Base::None, Base::Reg), index, disp, width })
    }

    /// The address `v + index * scale + disp` as the source writes it: `[xs + i * 4 + 32]`.
    fn address(&self, v: &str, index: Option<(VReg, u8)>, disp: i64) -> String {
        crate::address(Some(v), index.map(|(i, k)| (self.p.var_name(i), k)), disp)
    }

    /// The address of `slice`, whose address and length are in `ptr` and `len`, that the instruction `name` reaches
    /// `width` bytes at, `disp` bytes past `index`: what a safe kernel keeps inside it, as the operand `arg`; or why
    /// kernite cannot keep it so.
    #[allow(clippy::too_many_arguments)]
    fn inside_slice(
        &self,
        (ptr, len, slice, param): (VReg, VReg, &Slice, usize),
        index: Option<(VReg, u8)>,
        disp: i32,
        (width, need): (Width, u64),
        write: bool,
        name: &str,
        arg: usize,
    ) -> Result<Inside, String> {
        let (x, ty, size) = (self.p.var_name(ptr), slice.ty(), slice.elem.size);
        // An index is the element's number scaled by its bytes. x86 scales by 8 at most, so an element of more bytes is
        // reached by a register that holds the element's number `times` over, and a scale of what is left.
        let mut times = 1;
        if let Some((i, scale)) = index {
            if i.class != Class::Gpr {
                return Err(at_vectors(name, x));
            }
            let scale = u64::from(scale);
            if scale != size && (size <= 8 || !size.is_multiple_of(scale)) {
                if size <= 8 {
                    let right = self.address(x, Some((i, size as u8)), 0);
                    return Err(format!(
                        "`{x}` is `{ty}`, so an index into it is scaled by the bytes of one element, {size}, as in \
                         `{right}`; not by {scale}"
                    ));
                }
                let by = 1u64 << size.trailing_zeros().min(3);
                let right = self.address(x, Some((i, by as u8)), 0);
                return Err(format!(
                    "`{x}` is `{ty}`, whose elements are {size} bytes, more than x86 scales an index by: an index into \
                     it is a gpr that holds the element's number times {}, scaled by {by}, as in `{right}`; not by \
                     {scale}",
                    size / by
                ));
            }
            times = size / scale;
        }
        let reaches = (u64::from(disp.unsigned_abs()) + u64::from(width.bytes())).div_ceil(size);
        let at = self.address(x, index, disp.into());
        let keeps = match index {
            Some((i, _)) if times > 1 => format!(
                "`i + {reaches}` at or below `{x}.len`, `i` the number that `{}` is {times} times",
                self.p.var_name(i)
            ),
            Some((i, _)) => format!("`{} + {reaches}` at or below `{x}.len`", self.p.var_name(i)),
            None => format!("`{x}.len` at {reaches} or more"),
        };
        let message = format!(
            "`{name}` reaches `{at}`, which kernite cannot keep inside `{x}`: no compare on every way to it keeps \
             {keeps}, so a kernel that does is an `unsafe fn`"
        );
        Ok(Inside {
            at: self.p.body.len(),
            operand: arg,
            len,
            index,
            times,
            reaches,
            message,
            size,
            align: slice.elem.align,
            need,
            writable: slice.write,
            write,
            disp,
            bytes: width.bytes(),
            name: name.to_string(),
            slice: ptr,
            param,
        })
    }

    /// The address in the block's shared memory, in its array `array`, that the instruction `name` reaches `width`
    /// bytes at, `disp` bytes past `index`, as the operand `arg`: what a safe kernel keeps inside it, and in a part of
    /// its thread's between two barriers; or why kernite cannot.
    #[allow(clippy::too_many_arguments)]
    fn reached_in_shared(
        &self,
        array: usize,
        index: Option<(VReg, u8)>,
        disp: i32,
        (width, kind): (Width, Kind),
        write: bool,
        name: &str,
        arg: usize,
    ) -> Result<Reached, String> {
        let (memory, bytes, align) =
            self.shared.get(array).map_or(("", None, 1), |s| (self.p.var_name(s.var), s.bytes, s.align));
        if index.is_some_and(|(i, _)| i.class != Class::Gpr) {
            return Err(at_vectors(name, memory));
        }
        Ok(Reached {
            at: self.p.body.len(),
            operand: arg,
            array,
            bytes,
            align,
            index,
            disp,
            size: width.bytes(),
            aligned: matches!(kind, Kind::Aligned(_)),
            write,
            name: name.to_string(),
            memory: memory.to_string(),
        })
    }

    /// Whether the instruction `name` stays inside `memory`, of the stack or of the module's,
    /// reaching what `kind` says with `access` at `disp` bytes into it and `index` past that;
    /// else why not. The address is checked where the index is 0, the rest being the kernel's
    /// to keep inside: it lies in the memory, or as far as one past its end for `lea`, which
    /// reaches nothing; and for `vmovaps` and the rest that fault elsewhere, at a multiple of
    /// the bytes they move.
    fn within(
        &self,
        memory: Region,
        index: Option<(VReg, u8)>,
        disp: i64,
        kind: Kind,
        access: Access,
        name: &str,
    ) -> Result<(), String> {
        let (v, ty) = (memory.name, memory.ty);
        let at = self.address(v, index, disp);
        let when = match index {
            Some((i, _)) if i.class == Class::Vec => {
                format!(", when the indices in `{}` are 0", self.p.var_name(i))
            }
            Some((i, _)) => format!(", when `{}` is 0", self.p.var_name(i)),
            None => String::new(),
        };
        if self.safe && index.is_some() && kind.size().is_some() && memory.bytes.is_some() && !memory.proved {
            return Err(format!(
                "`{name}` reaches `{at}`, at an index in a register, which kernite cannot keep inside `{v}`, so a \
                 kernel that does is an `unsafe fn`"
            ));
        }
        let Some(width) = kind.size() else {
            return match (disp, memory.bytes) {
                (d, _) if d < 0 => Err(format!("`{name}` takes the address `{at}`, before `{v}` starts{when}")),
                (d, Some(n)) if d.unsigned_abs() > n => Err(format!(
                    "`{name}` takes the address `{at}`, more than one past the end of `{v}`, {}{when}",
                    bytes(n)
                )),
                _ => Ok(()),
            };
        };
        let verb = verb(access);
        let size = u64::from(width.bytes());
        if disp < 0 {
            return Err(format!("`{name}` {verb} at `{at}`, before `{v}` starts{when}"));
        }
        if let Some(n) = memory.bytes
            && disp.unsigned_abs() + size > n
        {
            return Err(format!(
                "`{name}` {verb} {} at `{at}`, past the end of `{v}`, {}{when}",
                bytes(size),
                bytes(n)
            ));
        }
        let Kind::Aligned(_) = kind else { return Ok(()) };
        if memory.align < size {
            // What mends it: the type with the alignment, for memory the kernel declares, and elements of an aligned
            // type, for a slice or an array it is given; and the instruction that takes any.
            let mut mends = vec![match ty {
                Some(ty) => {
                    let stem = ty.trim_suffix('>');
                    let stem = match stem.rsplit_once(", ") {
                        Some((stem, align)) if align.parse::<u64>().is_ok() => stem,
                        _ => stem,
                    };
                    format!("`{stem}, {size}>`")
                }
                None => format!("elements of a `#[repr(C, align({size}))]` type"),
            }];
            match name {
                "vmovaps" => mends.push("`vmovups` at any".into()),
                "vmovapd" => mends.push("`vmovupd` at any".into()),
                "vmovdqa" => mends.push("`vmovdqu` at any".into()),
                _ => {}
            }
            return Err(format!(
                "`{name}` {verb} {size} bytes at once, at an address that is a multiple of {size}; `{v}` is at a \
                 multiple of {}: {}",
                memory.align,
                mends.join(", or ")
            ));
        }
        if !disp.unsigned_abs().is_multiple_of(size) {
            return Err(format!(
                "`{name}` {verb} {size} bytes at once, at an address that is a multiple of {size}; `{at}` is not \
                 one{when}"
            ));
        }
        Ok(())
    }
}

/// Memory a kernel names, of its stack or of the module's, as [`Kernel::within`] checks an
/// address in it.
struct Region<'a> {
    /// What the source calls it.
    name: &'a str,
    /// How many bytes it is; none for a slice, whose length is in a register.
    bytes: Option<u64>,
    /// What its address is a multiple of.
    align: u64,
    /// Its type, as declared: `local<[f32; 64], 32>`; none for an array or a slice the kernel is given, whose address
    /// is a multiple of its elements' alignment, whatever the kernel writes.
    ty: Option<&'a str>,
    /// Whether the proof of a safe kernel keeps each address inside it: the block's shared memory is, and for the rest
    /// a safe kernel reaches only addresses known now.
    proved: bool,
}

/// What is wrong with the instruction `name` that reaches `memory` at a vector of indices, where a safe kernel keeps
/// each address inside the memory it reaches.
fn at_vectors(name: &str, memory: &str) -> String {
    format!(
        "`{name}` reaches `{memory}` at a vector of indices, which kernite cannot keep inside it, so a kernel that \
         does is an `unsafe fn`"
    )
}

/// Whether `name` takes a count in `cl`.
fn shifts_by_cl(name: &str) -> bool {
    forms::of(name).is_some_and(|forms| forms.iter().any(|f| f.operands.iter().any(|s| s.kind == Kind::Cl)))
}

/// What a refusal calls an operand of `kind` that an instruction writes: `rax`, the accumulator; another register the
/// instruction names, by its name; or else the first operand.
fn written(kind: Kind) -> String {
    match kind {
        Kind::Fixed(RAX, _) => "the accumulator".into(),
        Kind::Fixed(..) => format!("`{}`", kind.text()),
        _ => "its first operand".into(),
    }
}

/// What an instruction does to memory it reaches with `access`, in words.
fn verb(access: Access) -> &'static str {
    match access {
        Write => "writes",
        ReadWrite => "reads and writes",
        Read | Ignored => "reads",
    }
}

/// The Rust number `elem` is and the bytes of one, or why it is no element of `what`, memory of the stack, of the
/// module's, or an array or a slice a kernel is given: all four hold Rust's numbers, and `or` says what else.
fn held(what: &str, or: &str, elem: &str) -> Result<(&'static str, u64), String> {
    HELD.iter().find(|(e, _)| *e == elem).copied().ok_or_else(|| {
        format!(
            "{what} holds Rust's numbers, `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32` and `f64`{or}; not \
             `{elem}`"
        )
    })
}

/// What memory of the type `ty`, `word<args>`, holds, stack memory `local<..>` or the module's,
/// `global<..>` or `constant<..>`: its elements' type and their bytes; how many, `None` for an
/// array of no length, `[f32]`; and what its address is a multiple of, a power of two up to a
/// page, its element's bytes unless it says more: `local<[f32; 64], 32>`.
fn shape(ty: &str, word: &str) -> Result<(&'static str, u64, Option<u64>, u64), String> {
    let wrong = || {
        format!(
            "`{word}<..>` is an array of Rust's numbers and what its address is a multiple of, \
             `{word}<[f32; 64], 32>`, or one, `{word}<u64>`; not `{ty}`"
        )
    };
    // What the memory is, in words.
    let what = match word {
        "local" => "stack memory",
        "shared" => "shared memory",
        _ => "a static",
    };
    let args = ty.strip_prefix(word).and_then(|t| t.strip_prefix('<')).and_then(|t| t.strip_suffix('>'));
    let args = args.ok_or_else(wrong)?;
    let (array, align) = match args.rsplit_once(", ") {
        Some((array, align)) => (array, Some(align)),
        None => (args, None),
    };
    if array.contains(", ") {
        return Err(wrong());
    }
    let (elem, len) = match array.strip_prefix('[').and_then(|a| a.strip_suffix(']')) {
        Some(inner) => match inner.split_once("; ") {
            Some((elem, len)) => (elem, Some(len.parse::<u64>().map_err(|_| wrong())?)),
            None => (inner, None),
        },
        None => (array, Some(1)),
    };
    let (elem, size) = held(what, "", elem)?;
    let align = match align {
        None => size,
        Some(a) => match a.parse::<u64>() {
            Ok(a) if a.is_power_of_two() && a < size => {
                return Err(format!("an array of `{elem}` is aligned to {size} at least, not {a}"));
            }
            Ok(a) if a.is_power_of_two() && a > u64::from(PAGE) => {
                return Err(format!("{what} is aligned to a page at most, {PAGE}; not {a}"));
            }
            Ok(a) if a.is_power_of_two() => a,
            _ => return Err(format!("what an address is a multiple of is a power of two, not {a}")),
        },
    };
    if len == Some(0) {
        return Err(format!("`{ty}` holds nothing"));
    }
    Ok((elem, size, len, align))
}

/// What `a`, an operand the checks of [`Target::inst`] let through, is to the forms; or that the instruction `name`
/// takes none like it, which those checks have refused.
fn operand_shape(name: &str, a: &Given<Var>) -> Result<Shape, String> {
    Ok(match a {
        Given::Var(v) if let Some((reg, view)) = v.reg() => match reg.class {
            Class::Vec => Shape::Vec(view.width()),
            _ => Shape::Gpr(view.width()),
        },
        Given::Int(x) => Shape::Int(*x),
        Given::Mem(m) => Shape::Mem { size: None, data: None, vsib: vector_index(m) },
        Given::Data(bytes) => Shape::Mem { size: None, data: Some(bytes.len()), vsib: None },
        Given::Code(_) => Shape::Mem { size: None, data: None, vsib: None },
        Given::Sized(word, inner) => match operand_shape(name, inner)? {
            Shape::Mem { data, vsib, .. } => Shape::Mem { size: forms::width_of(word), data, vsib },
            _ => return Err(takes_no(name, a)),
        },
        Given::Label(_) => Shape::Label,
        _ => return Err(takes_no(name, a)),
    })
}

/// Why the instruction `name` takes no operand like `a`.
fn takes_no(name: &str, a: &Given<Var>) -> String {
    format!("`{name}` takes no operand that is {}", given(a))
}

/// The width of the vector of indices memory `m` is at, if it adds one.
fn vector_index(m: &kernite_lang::Mem<Var>) -> Option<Width> {
    let index = m.index.map(|(v, _)| v);
    [index, m.base].into_iter().flatten().find_map(|v| match v.reg() {
        Some((reg, view)) if reg.class == Class::Vec => Some(view.width()),
        _ => None,
    })
}

/// Why no form of `name` fits `args`, which are `shapes` to the forms, those of `grid` being
/// the grid's values by their names.
fn missed(name: &str, args: &[Given<Var>], grid: &[(usize, String)], miss: Miss) -> Fault {
    match miss {
        Miss::Count(counts) => {
            let n = match counts.as_slice() {
                [0] => "no operands".to_string(),
                [1] => "1 operand".to_string(),
                counts => {
                    let counts: Vec<String> = counts.iter().map(ToString::to_string).collect();
                    format!("{} operands", forms::list(&counts))
                }
            };
            Fault::new(format!("`{name}` takes {n}, not {}", args.len()))
        }
        Miss::Wants { at, shape, wants } => {
            let this = match grid.iter().find(|(i, _)| *i == at) {
                Some((_, s)) => format!("`{s}`, 8 bytes of memory"),
                None => args.get(at).map(given).unwrap_or_default(),
            };
            Fault::at(at, format!("`{name}` wants {}; this is {this}", forms::wanted(&wants, shape)))
        }
        Miss::Size { at, sizes } => {
            let n: Vec<String> = sizes.iter().map(|w| w.bytes().to_string()).collect();
            let words: Vec<String> = sizes.iter().map(|&w| format!("`{}[..]`", forms::word(w))).collect();
            Fault::at(
                at,
                format!(
                    "`{name}` reaches {} bytes of memory here: say which, {}",
                    forms::list(&n),
                    forms::list(&words)
                ),
            )
        }
    }
}

fn given(a: &Given<Var>) -> String {
    match a {
        Given::Var(v) => match v.0 {
            Place::Reg(_, view) => view.name().into(),
            Place::Stack(_) => "stack memory".into(),
            Place::Static(_) => "memory of the module's".into(),
            Place::Array(_) => "an array".into(),
            Place::Slice(_) => "a slice".into(),
            Place::Shared(_) => "shared memory".into(),
        },
        Given::Special(name) => format!("`{name}`"),
        Given::Int(x) => format!("the integer {x}"),
        Given::F32(x) => format!("the float {x}"),
        Given::F64(x) => format!("the float {x}"),
        Given::F16(x) => format!("the f16 {}", Value::F16(*x)),
        Given::Bf16(x) => format!("the bf16 {}", Value::Bf16(*x)),
        Given::Mem(m) => match vector_index(m) {
            Some(W256) => "memory at a ymm of indices".into(),
            Some(_) => "memory at an xmm of indices".into(),
            None if m.index.is_some() => "memory at an index in a gpr".into(),
            None => "memory".into(),
        },
        Given::Data(_) => "memory holding data".into(),
        Given::Sized(word, inner) => {
            let n = forms::width_of(word).map_or(0, |w| w.bytes());
            format!("{} of {}", bytes(n.into()), given(inner))
        }
        Given::Label(_) => "a label".into(),
        Given::Vector(vs) => format!("{} operands taken together", vs.len()),
        Given::Pair(..) => "two operands joined by `|`".into(),
        Given::Not(_) => "an operand inverted".into(),
        Given::Neg(_) => "an operand negated".into(),
        Given::List(_) => "operands in brackets".into(),
        Given::Func(f) => format!("the function `{f}`"),
        Given::Code(f) => format!("the code of `{f}`"),
    }
}

impl Target for Kernel {
    type Var = Var;

    fn param(&mut self, name: &str, ty: &str) -> Result<Var, String> {
        let kind = Ty::param(ty)?;
        let index = self.params;
        self.params += 1;
        if self.safe && pointer(ty)? {
            return Err(format!(
                "a pointer may point anywhere, so a kernel that takes `{ty}` is an `unsafe fn`; kernite checks an \
                 array by reference, `&[f32; 8]`, and a slice, `&[f32]`"
            ));
        }
        if kind.class() == Class::Vec {
            let at = *FLOAT_PARAMS.get(self.floats.len()).ok_or(NINTH)?;
            let reg = self.new_var(Class::Vec, name);
            self.floats.push((reg, kind));
            self.p.params.push((reg, at));
            self.p.signature.params.push(Class::Vec);
            return Ok(Var(Place::Reg(reg, View::Xmm)));
        }
        if self.safe
            && self.placed
            && let Ty::Array(array) = &kind
            && array.write
        {
            return Err(format!(
                "a kernel reaches an array at displacements known now, so every thread of a grid would write the same \
                 elements of a `{}`, and a kernel that takes one is an `unsafe fn`: a slice has an element for each \
                 thread",
                array.ty()
            ));
        }
        let reg = self.next_int(name)?;
        match kind {
            Ty::Array(array) => {
                self.arrays.push((reg, array));
                Ok(Var(Place::Array(reg)))
            }
            Ty::Slice(slice) => {
                let len = self
                    .next_int(&format!("{name}.len"))
                    .map_err(|m| format!("{m}; a slice is two integers, its address and its length"))?;
                self.launched.push((len, Quantity::Len(index)));
                self.slices.push((reg, len, slice, index));
                Ok(Var(Place::Slice(reg)))
            }
            _ => {
                if pointer(ty)? {
                    let to = ty.strip_prefix("*const ").or_else(|| ty.strip_prefix("*mut ")).unwrap_or(ty);
                    let align = match HELD.iter().find(|(e, _)| *e == to) {
                        Some(&(_, size)) => size,
                        None if to.starts_with('*') => 8,
                        None => 1,
                    };
                    self.pointers.push((reg, align));
                } else if matches!(ty, "u64" | "usize") {
                    self.launched.push((reg, Quantity::Param(index)));
                }
                Ok(Var(Place::Reg(reg, View::R64)))
            }
        }
    }

    fn result(&mut self, ty: &str) -> Result<(), String> {
        let returns = Returns::of(ty)?;
        if self.safe && ty == "bool" {
            return Err("a `bool` is 0 or 1, which kernite cannot prove a kernel gives back, so a kernel that gives \
                        one back is an `unsafe fn`"
                .into());
        }
        if self.placed && returns != Returns::Nothing {
            return Err("the threads of a kernel that runs on a grid return nothing: they write what they compute to \
                        memory"
                .into());
        }
        if let Returns::Value(t) = &returns {
            self.p.signature.result = Some(t.class());
        }
        self.returns = returns;
        Ok(())
    }

    fn var(&mut self, name: &str, ty: &str) -> Result<Var, String> {
        if ty.starts_with("local<") {
            return self.new_memory(name, ty).map(|slot| Var(Place::Stack(slot)));
        }
        if ty.starts_with("shared<") {
            return self.new_shared(name, ty).map(|at| Var(Place::Shared(at)));
        }
        if ty.starts_with("global<") || ty.starts_with("constant<") {
            return Err(format!(
                "global and constant memory are the module's, which a static declares, as `static {name}: {ty};` \
                 beside the kernels: a kernel declares stack memory, `local<..>`"
            ));
        }
        let (class, view) = match ty {
            "gpr" => (Class::Gpr, View::R64),
            "ymm" => (Class::Vec, View::Ymm),
            "xmm" => (Class::Vec, View::Xmm),
            _ => {
                return Err(format!(
                    "x86 variables are `gpr`, `ymm`, `xmm` and memory, `local<..>` or `shared<..>`; not `{ty}`"
                ));
            }
        };
        Ok(Var(Place::Reg(self.new_var(class, name), view)))
    }

    fn global(&mut self, name: &str) -> Result<Var, String> {
        let Some(s) = self.module.iter().find(|s| s.name == name) else {
            return Err(format!("`{name}` does not compile, so no kernel names it"));
        };
        if self.safe {
            return Err(format!(
                "`{name}` is memory of the module's, which every kernel and the host reach, so a kernel that names it \
                 is an `unsafe fn`"
            ));
        }
        let at = match self.p.statics.iter().position(|n| n == name) {
            Some(at) => at,
            None => {
                self.statics.push(s.clone());
                self.p.statics.push(name.to_string());
                self.p.statics.len() - 1
            }
        };
        Ok(Var(Place::Static(StaticId(at as u32))))
    }

    fn view(&mut self, v: Var, view: &str) -> Result<Var, String> {
        let Place::Reg(reg, from) = v.0 else {
            // As a helper's parameter, memory is the memory it was declared.
            return match self.declared(v) {
                Some((name, ty)) if view != ty => Err(format!("`{name}` is memory, `{ty}`; it is no `{view}`")),
                _ => Ok(v),
            };
        };
        let to = match (reg.class, view) {
            (Class::Vec, "ymm") => View::Ymm,
            (Class::Vec, "xmm") => View::Xmm,
            (Class::Vec, "vec") => from,
            (Class::Gpr, "gpr") => View::R64,
            (Class::Gpr, "r32") => View::R32,
            (Class::Gpr, "r16") => View::R16,
            (Class::Gpr, "r8") => View::R8,
            _ if ["local<", "shared<", "global<", "constant<"].iter().any(|w| view.starts_with(w)) => {
                return Err(format!("{} is no memory, `{view}`", from.name()));
            }
            (Class::Vec, _) => return Err(format!("a vector is seen as `ymm`, `xmm` or `vec`, not `{view}`")),
            _ => return Err(format!("a gpr is seen as `gpr`, `r32`, `r16` or `r8`, not `{view}`")),
        };
        Ok(Var(Place::Reg(reg, to)))
    }

    fn field(&mut self, v: Var, field: &str) -> Result<Var, String> {
        match v.0 {
            Place::Slice(reg) if field == "len" => {
                let len = self.slices.iter().find(|(r, ..)| *r == reg).map(|&(_, len, ..)| len);
                len.map(|len| Var(Place::Reg(len, View::R64))).ok_or_else(|| "a slice has a length".to_string())
            }
            Place::Slice(_) => Err(format!("a slice has a length, `.len`, and no `.{field}`")),
            _ => self.view(v, field),
        }
    }

    fn label(&mut self, label: u32) {
        self.p.body.push(Item::Label(Label(label)));
    }

    fn note(&mut self, text: &str) {
        self.p.body.push(Item::note(text));
    }

    fn inst(&mut self, name: &str, args: &[Given<Var>], guard: Option<Guard<Var>>) -> Result<(), Fault> {
        if name == "grid" || name.starts_with("grid.") {
            return Err(Fault::new(format!(
                "`{name}` is none of x86's: the threads of a kernel's block wait for each other at `bar.sync(0)`"
            )));
        }
        if ["bar", "barrier"].iter().any(|bar| name.split('.').next() == Some(bar)) {
            return self.meet(name, args, guard.is_some());
        }
        if guard.is_some() {
            return Err(Fault::new("x86 runs an instruction whatever a predicate says; jump around it"));
        }
        // The grid's values are memory, which an instruction reads, by its name as written.
        let mut args = args.to_vec();
        let mut grid = vec![];
        for (i, a) in args.iter_mut().enumerate() {
            let Given::Special(s) = a else { continue };
            if let Some(m) = self.grid_value(s).map_err(|m| Fault::at(i, m))? {
                grid.push((i, std::mem::take(s)));
                *a = m;
            }
        }
        let args = args.as_slice();
        if name == "call" {
            return self.call(args);
        }
        let forms = forms::of(name);
        let jumps = forms.is_some_and(|f| f.iter().any(|f| f.operands.iter().any(|s| s.kind == Kind::Label)));
        for (i, a) in args.iter().enumerate() {
            match a {
                Given::Var(v) if let Some((held, _)) = self.declared(*v) => {
                    // A safe kernel takes no address, so `lea` is no way out.
                    let lea = if self.safe {
                        String::new()
                    } else {
                        format!("`lea(p, [{held}])` puts the address of `{held}` in `p`, and ")
                    };
                    return Err(Fault::at(
                        i,
                        format!("`{name}` takes no memory as an operand: {lea}`[{held}]` is what it holds"),
                    ));
                }
                Given::Special(s) if s == "cl" && shifts_by_cl(name) => {
                    return Err(Fault::at(
                        i,
                        format!("kernite places the count in `cl`: give it in a gpr's r8, as in `{name}(x, n.r8)`"),
                    ));
                }
                Given::Special(s) => return Err(Fault::at(i, format!("`{s}` is not defined"))),
                Given::Sized(word, _) if forms::width_of(word).is_none() => {
                    return Err(Fault::at(
                        i,
                        format!(
                            "`{word}` is not defined; before brackets, x86 names how much memory an instruction \
                             reaches: `byte`, `word`, `dword`, `qword`, `xmmword` or `ymmword`"
                        ),
                    ));
                }
                Given::F32(x) => return Err(Fault::at(i, format!("x86 takes floats from memory: `[{x:?}]`"))),
                Given::F64(x) => return Err(Fault::at(i, format!("x86 takes floats from memory: `[{x:?}f64]`"))),
                Given::F16(x) => {
                    return Err(Fault::at(i, format!("x86 takes floats from memory: `[{}f16]`", Value::F16(*x))));
                }
                Given::Bf16(x) => {
                    return Err(Fault::at(i, format!("x86 takes floats from memory: `[{}bf16]`", Value::Bf16(*x))));
                }
                Given::Vector(vs) => {
                    return Err(Fault::at(
                        i,
                        format!(
                            "x86 takes a variable here, and these are {} together: name one, as in `a[0]`",
                            vs.len()
                        ),
                    ));
                }
                Given::Pair(..) => return Err(Fault::at(i, "x86 has no instruction that writes `a | b`, two at once")),
                Given::Not(_) | Given::Neg(_) => {
                    return Err(Fault::at(i, "x86 reads no operand inverted or negated; `!p` and `-a` are PTX's"));
                }
                Given::List(_) => return Err(Fault::at(i, "memory is one address in brackets, as in `[x + 4]`")),
                Given::Label(_) if !jumps => return Err(Fault::at(i, "a label is for a jump")),
                Given::Func(f) => {
                    return Err(Fault::at(
                        i,
                        format!(
                            "`{name}` takes no function; `call(r, {f}, (a, b))` calls `{f}`, and `lea(p, [{f}])` puts \
                             its address in `p`"
                        ),
                    ));
                }
                Given::Code(f) if name != "lea" => return Err(Fault::at(i, no_code(name, f))),
                Given::Sized(_, inner)
                    if name != "lea"
                        && let Given::Code(f) = inner.as_ref() =>
                {
                    return Err(Fault::at(i, no_code(name, f)));
                }
                _ => {}
            }
        }
        match name {
            "ret" => return self.ret(args),
            "zero" => return self.fill(false, args),
            "ones" => return self.fill(true, args),
            _ => {}
        }
        let Some(forms) = forms else {
            let vex = format!("v{name}");
            return Err(Fault::new(match name {
                "vzeroupper" | "vzeroall" => format!(
                    "`{name}` clears registers whatever variables are in them, and no variable that is spilled: a \
                     kernel clears a variable with `zero`, and kernite writes `vzeroupper` where a kernel needs it"
                ),
                _ if forms::of(&vex).is_some() => format!("kernite writes `{name}` as AVX does: `{vex}`"),
                _ => format!("x86 has no instruction `{name}` that kernite knows"),
            }));
        };
        if name == "lea" {
            if let Some((i, s)) = grid.first() {
                return Err(Fault::at(
                    *i,
                    format!("`{s}` is read, as in `mov(t, {s})`; `lea` takes the address of the kernel's memory"),
                ));
            }
            if let Some(i) = args.iter().position(|a| matches!(a, Given::Sized(..))) {
                return Err(Fault::at(i, "`lea` takes an address and reaches no memory: no size before the brackets"));
            }
        }
        let mut shapes = vec![];
        for (i, a) in args.iter().enumerate() {
            shapes.push(operand_shape(name, a).map_err(|m| Fault::at(i, m))?);
        }
        let form = forms::choose(forms, &shapes).map_err(|miss| missed(name, args, &grid, miss))?;
        if self.safe && form.feature == Some(Feature::Lahfsahf) {
            return Err(Fault::new(format!(
                "`{name}` needs the CPU feature `lahfsahf`, which stable Rust cannot check where a kernel is called, \
                 so a kernel that does is an `unsafe fn`"
            )));
        }
        let (mut built, implicit, back) = self.build(form, args, name)?;
        idiom(form.op, &mut built);
        // The address of a static past `rip`'s reach: the register loads it from the static, which holds it, and goes
        // on by the displacement.
        if let [
            Arg { operand: Operand::Reg(p, width), .. },
            Arg { operand: Operand::Mem(Mem { base: Base::Static(s), disp, .. }), .. },
        ] = built[..]
            && let Some(st) = self.statics.get(s.0 as usize)
            && st.far
        {
            if width != W64 {
                let held = &st.name;
                return Err(Fault::at(
                    0,
                    format!(
                        "an address of `{held}` is 64 bits, as it is past `rip`'s reach: `lea` it into a gpr seen whole"
                    ),
                ));
            }
            let to = Arg { operand: Operand::Reg(p, W64), access: Write };
            let from =
                |base, disp| Arg { operand: Operand::Mem(Mem { base, index: None, disp, width: W64 }), access: Read };
            self.push(Op::Mov, vec![to, from(Base::Static(s), 0)], vec![], Flow::Next);
            if disp != 0 {
                self.push(Op::Lea, vec![to, from(Base::Reg(p), disp)], vec![], Flow::Next);
            }
            return Ok(());
        }
        for (i, s) in &grid {
            if built.get(*i).is_none_or(|a| a.access != Read) {
                return Err(Fault::at(*i, format!("`{s}` is read, as in `mov(t, {s})`; the launcher writes it")));
            }
        }
        if form.op == Op::Vldmxcsr && self.mxcsr.is_none() {
            self.mxcsr = Some(self.new_memory("mxcsr", "local<u32>").map_err(Fault::new)?);
        }
        let flow = match built.iter().find_map(|a| if let Operand::Label(l) = a.operand { Some(l) } else { None }) {
            Some(l) if form.op == Op::Jmp => Flow::Jump(l),
            Some(l) => Flow::Branch(l),
            // `ud2` faults, and so ends a way out as `ret` does.
            None if form.op == Op::Ud2 => Flow::Return,
            None => Flow::Next,
        };
        self.push(form.op, built, implicit, flow);
        self.p.body.extend(back.into_iter().map(Item::Inst));
        Ok(())
    }

    fn end(&mut self) -> Result<(), String> {
        let open = match self.p.body.iter().rev().find(|item| !matches!(item, Item::Note(_))) {
            Some(Item::Inst(inst)) => inst.flow.falls_through(),
            _ => true,
        };
        match (open, &self.returns) {
            (false, _) => Ok(()),
            (true, Returns::Nothing) => {
                self.push(Op::Ret, vec![], vec![], Flow::Return);
                Ok(())
            }
            (true, Returns::Value(_)) => Err("control reaches the end of the body, and the kernel returns a value; \
                                              end each way out with `ret(v)`"
                .into()),
            (true, Returns::Never) => Err(format!(
                "control reaches the end of the body, and `{}` never returns, `-> !`: {NEVER}",
                self.p.name
            )),
        }
    }

    fn declared_at(&mut self, var: Var, at: Span) {
        if let Some((reg, _)) = var.reg() {
            self.decls.push((reg, at));
        }
    }

    fn inst_at(&mut self, at: Span, operands: &[Span]) {
        self.starts.push((self.p.body.len(), at, operands.to_vec()));
    }
}

/// The instructions that give the same bits whatever their operands hold, where all are one register: zeros,
/// `vpxor(x, x, x)` and `xor(g, g)`, or ones, `vpcmpeqd(x, x, x)`.
const IDIOMS: &[&str] = &[
    "xor", "sub", "vxorps", "vxorpd", "vpxor", "vpsubb", "vpsubw", "vpsubd", "vpsubq", "vpcmpgtb", "vpcmpgtw",
    "vpcmpgtd", "vpcmpgtq", "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq",
];

/// An idiom of [`IDIOMS`] on one register, seen whole, as a gpr's 32 or 64 bits or a vector's: it reads nothing of the
/// register and writes all of it, as `zero` and `ones` do, so that it may be the first to write it.
fn idiom(op: Op, built: &mut [Arg<VReg>]) {
    let whole = |a: &Arg<VReg>| match a.operand {
        Operand::Reg(r, w) => (r.class == Class::Vec || matches!(w, W32 | W64)).then_some((r, w)),
        _ => None,
    };
    let [first, rest @ ..] = built else { return };
    let Some(reg) = whole(first) else { return };
    if IDIOMS.contains(&op.name()) && !rest.is_empty() && rest.iter().all(|a| whole(a) == Some(reg)) {
        first.access = Write;
        for a in rest {
            a.access = Ignored;
        }
    }
}

/// Why the instruction `name`, which is not `lea`, takes no memory that is the code of `f`.
fn no_code(name: &str, f: &str) -> String {
    format!("`{name}` takes no function's code: `lea(p, [{f}])` puts the address of `{f}` in `p`")
}

/// `mov(to.r32, from.r32)`, which clears the rest of `to`.
fn move_r32(to: VReg, from: VReg) -> Inst<Op, VReg> {
    let args = vec![
        Arg { operand: Operand::Reg(to, W32), access: Write },
        Arg { operand: Operand::Reg(from, W32), access: Read },
    ];
    Inst { op: Op::Mov, args, implicit: vec![], flow: Flow::Next, clobbers: vec![] }
}
