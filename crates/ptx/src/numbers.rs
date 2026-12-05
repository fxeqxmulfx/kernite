//! The whole numbers a kernel works out, as [`kernite_compile::follow`] follows them through its loops: each variable
//! as a sum of products of the thread's and the launch's numbers and the rounds of its loops, or as an address `offset`
//! bytes from a pointer parameter. What proves a kernel with no `unsafe` safe, and what says what a kernel moves, both
//! read them, so that kernite follows numbers by one code.
//!
//! A kernel that jumps is followed along its jumps where it is proved, and else as its instructions come. What it
//! cannot know at once, because the launch gives it, is a condition on the launch, which the host checks before a
//! kernel with no `unsafe` runs: that the memory has as many elements as the kernel reaches, and that no number wraps.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use kernite_compile::{Atom, Cmp, Conditions, Followed, Quantity, Term, Vars, follow, launch, may_fit};
use kernite_core::{Flow, Item, Program, VReg};
use kernite_lang::{Mem, Operand as Given, Span};

use crate::entry::Op;
use crate::forms::{Bound, Space};
use crate::ty::Ty;
use crate::var::Var;

/// A whole number, as a sum of products of [`Atom`]s and of the numbers that [`follow`] gives: the rounds of a loop,
/// say.
pub(crate) type Poly = kernite_compile::Poly<Term<Atom>>;

/// The number `a`.
fn its(a: Atom) -> Poly {
    Poly::atom(Term::Its(a))
}

/// What a number worked out from one loaded from memory is, where kernite says why it is not followed.
const LOADED: &str = "a value loaded from memory";

/// Whether `p` holds a number loaded from memory.
pub(crate) fn loaded(p: &Poly) -> bool {
    p.terms().any(|(atoms, _)| atoms.iter().any(|a| matches!(a, Term::Its(Atom::Loaded(..)))))
}

/// What is known of a variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Val {
    /// A whole number, exactly: no sum of it wraps, as the conditions on the launch have it.
    Num(Poly),
    /// An address `offset` bytes from where the pointer parameter `pointer` points.
    Addr { pointer: usize, offset: Poly },
    /// An address `offset` bytes into memory `memory` that the kernel declares, by its place among the kernel's, from
    /// a start that is the same for each thread.
    Declared { memory: usize, offset: Poly },
    /// What `setp` compared: `left` and `right` are whole numbers.
    Cmp { left: Poly, cmp: Cmp, right: Poly },
    /// Nothing: where it comes from is none that kernite follows, as the words say, which end what the variable is
    /// worked out from: `a value loaded from memory`. `from` is the pointer parameter it is worked out from, if it is
    /// one, by its place among the parameters, so that an address that is lost is still some pointer's.
    Lost { why: String, from: Option<usize> },
}

impl Val {
    /// Whether it is a number worked out from one loaded from memory that kernite follows, or an address with one.
    fn loaded(&self) -> bool {
        matches!(self, Val::Num(p) | Val::Addr { offset: p, .. } | Val::Declared { offset: p, .. } if loaded(p))
    }

    /// A number not less than 0 that holds where what `setp` compared holds, if `holds`, and where it does not, if
    /// not.
    pub(crate) fn fact(&self, holds: bool) -> Option<Poly> {
        let Val::Cmp { left, cmp, right } = self else { return None };
        cmp.fact(left, right, holds)
    }

    /// The number that a variable that holds it is followed as: an address as the pointer, or the start of the memory,
    /// and its offset. `None` for what is no number.
    fn number(&self) -> Option<Poly> {
        match self {
            Val::Num(p) => Some(p.clone()),
            Val::Addr { pointer, offset } => offset.add(&its(Atom::Pointer(*pointer))),
            Val::Declared { memory, offset } => offset.add(&its(Atom::Declared(*memory))),
            Val::Cmp { .. } | Val::Lost { .. } => None,
        }
    }
}

/// What is known of a pointer parameter.
#[derive(Debug)]
pub(crate) struct Pointer {
    /// What the kernel calls it.
    pub(crate) name: String,
    /// The bytes of what it points to, and so how it is aligned: 0 if kernite does not know them.
    pub(crate) bytes: i128,
    pub(crate) writable: bool,
}

/// The bytes of the type `ty`, a type of a pointer's target: 0 for one kernite does not know the size of.
fn size(ty: &str) -> i128 {
    match ty {
        "u8" | "i8" => 1,
        "u16" | "i16" | "f16" | "bf16" => 2,
        "u32" | "i32" | "f32" => 4,
        "u64" | "i64" | "f64" | "usize" | "isize" => 8,
        _ => 0,
    }
}

/// One instruction that is followed: its name, what the language bound it to, its operands and the guard it runs
/// under, the registers it writes, and the bytes it reaches at an address.
#[derive(Debug)]
pub(crate) struct Step {
    pub name: String,
    pub bound: Bound,
    pub args: Vec<Given<Var>>,
    pub guard: Option<(VReg, bool)>,
    pub written: Vec<u32>,
    pub reach: u64,
}

impl Step {
    /// The operand that is the address of the instruction's load or store, and its place among the operands.
    pub(crate) fn memory(&self) -> Option<(usize, &Mem<Var>)> {
        self.args.iter().enumerate().find_map(|(at, a)| match a {
            Given::Mem(m) => Some((at, m)),
            _ => None,
        })
    }
}

/// What an item of a kernel's body is, of those that its numbers and what they prove read, as it is listed.
#[derive(Debug)]
pub(crate) enum Record {
    /// An instruction, at `at`, with its operands at `operands`.
    Inst { step: Step, line: String, at: Span, operands: Vec<Span> },
    /// A call, which is passed the operands `passed`.
    Call { passed: Vec<Given<Var>>, line: String },
}

/// What is known of a kernel's numbers as a whole: where they start, its pointers, and what each launch must hold.
#[derive(Debug)]
pub(crate) struct Numbers {
    /// What each parameter's variable holds at the top of the kernel, where it is followed.
    start: Vars<Atom>,
    /// Each pointer parameter, by its place among the parameters.
    pub(crate) pointers: BTreeMap<usize, Pointer>,
    /// What each launch must hold for a kernel with no `unsafe` to be safe.
    pub(crate) conditions: Conditions,
}

impl Numbers {
    /// What is known of a kernel that has no instruction yet.
    pub(crate) fn new() -> Numbers {
        Numbers { start: Vars::new(), pointers: BTreeMap::new(), conditions: Conditions::default() }
    }

    /// The parameter number `index` of the kernel, `name`, of type `ty` as written, which is in register `reg`, of type
    /// `t`.
    pub(crate) fn param(&mut self, name: &str, reg: VReg, index: usize, ty: &str, t: Ty) {
        let pointer =
            ty.strip_prefix("*const ").map(|to| (to, false)).or_else(|| ty.strip_prefix("*mut ").map(|to| (to, true)));
        if let Some((to, writable)) = pointer {
            let pointer = Pointer { name: name.to_string(), bytes: size(to), writable };
            self.pointers.insert(index, pointer);
            self.start.insert(reg.id, its(Atom::Pointer(index)));
        } else if matches!(t, Ty::U32 | Ty::U64) {
            self.start.insert(reg.id, launch(Quantity::Param(index)));
        }
    }
}

/// Why kernite does not follow each number of its own that an instruction gives, by the instruction's item and the
/// variable, and the pointer parameter it is worked out from, if it is.
type Lost = BTreeMap<(usize, u32), (String, Option<usize>)>;

/// What a kernel's variables hold before each of its instructions.
pub(crate) struct Traced {
    /// The kernel as it was followed: with its jumps, or as its instructions come.
    pub(crate) program: Program<Op>,
    followed: Followed<Atom>,
    lost: Lost,
    /// Each number that arithmetic works out for a variable that is followed, by the item of the instruction: the
    /// number, which must not wrap, and its bits.
    pub(crate) worked: BTreeMap<usize, (Poly, u32)>,
}

impl Traced {
    /// What the variables hold before item `at`, if a way comes to it.
    pub(crate) fn before(&self, at: usize) -> Option<Known<'_>> {
        let vars = self.followed.before.get(at)?.as_ref()?;
        Some(Known { vars, lost: &self.lost })
    }
}

/// Follows the kernel `p`, whose instructions are `records`, from the top, where its numbers are as `numbers` has
/// them: along its jumps, or, if `flat`, as its instructions come, with no jump taken and no end met before the last.
/// In a kernel that is `proved` safe no load is followed: no launch can be told what it loads, and a number worked out
/// from it may wrap where the proof would take it not to.
///
/// The inner `Err` is the item of a jump that enters a loop in its middle.
pub(crate) fn trace(
    p: &Program<Op>,
    numbers: &Numbers,
    records: &BTreeMap<usize, Record>,
    proved: bool,
    flat: bool,
) -> Result<Result<Traced, usize>, kernite_compile::Error> {
    let mut program = p.clone();
    if flat {
        let last = program.body.iter().rposition(|item| matches!(item, Item::Inst(_)));
        for (at, item) in program.body.iter_mut().enumerate() {
            if let Item::Inst(inst) = item
                && Some(at) != last
            {
                inst.flow = Flow::Next;
            }
        }
    }
    // The rest hold nothing that anything asks for, and `follow` keeps what each variable holds before each item.
    let read = read(&program, records);
    for item in &mut program.body {
        if let Item::Inst(inst) = item {
            for args in [&mut inst.args, &mut inst.implicit] {
                args.retain(|a| a.writes().is_none_or(|v| read.contains(&v.id)));
            }
        }
    }
    let lost = RefCell::new(Lost::new());
    let worked = RefCell::new(BTreeMap::new());
    let followed = follow(&program, numbers.start.clone(), |at, _, vars, var| {
        let (why, from) = {
            let lost = lost.borrow();
            let known = Known { vars, lost: &lost };
            match records.get(&at) {
                Some(Record::Inst { step, .. }) => {
                    let found = value(&known, step).filter(|&(r, ..)| r == var.id && step.guard.is_none());
                    if let Some((_, v, bits)) = found
                        && let Some(number) = v.number()
                    {
                        if let Some(bits) = bits {
                            worked.borrow_mut().insert(at, (number.clone(), bits));
                        }
                        return Ok(number);
                    }
                    // Each load's numbers are its own: what is at an address may change from one load to the next.
                    if !proved && step.guard.is_none() && known.alike(step) {
                        return Ok(its(Atom::Loaded(at, var.id)));
                    }
                    known.why_lost(step)
                }
                Some(Record::Call { .. }) | None => ("what a function returns".into(), None),
            }
        };
        lost.borrow_mut().insert((at, var.id), (why.clone(), from));
        worked.borrow_mut().remove(&at);
        Err(why)
    })?;
    let (lost, worked) = (lost.into_inner(), worked.into_inner());
    Ok(followed.map(|followed| Traced { program, followed, lost, worked }))
}

/// The variables that the kernel's numbers are asked about: those of the addresses of its instructions, of what `setp`
/// compares, of its guards and of what its calls are passed, and those that these are worked out from.
fn read(p: &Program<Op>, records: &BTreeMap<usize, Record>) -> BTreeSet<u32> {
    let reg = |v: &Var| match v {
        Var::Reg { reg, .. } | Var::Part { reg, .. } => Some(reg.id),
        Var::Mem(_) => None,
    };
    let instruction = |at: usize| match p.body.get(at) {
        Some(Item::Inst(inst)) => Some(inst),
        _ => None,
    };
    let mut read = BTreeSet::new();
    for (&at, record) in records {
        match record {
            Record::Inst { step, .. } => {
                let bases = step.args.iter().filter_map(|a| match a {
                    Given::Mem(m) => m.base.as_ref().and_then(reg),
                    _ => None,
                });
                read.extend(bases.chain(step.guard.map(|(p, _)| p.id)));
                if step.bound.form.op == "setp" {
                    read.extend(instruction(at).into_iter().flat_map(|inst| inst.reads()).map(|v| v.id));
                }
            }
            Record::Call { passed, .. } => {
                read.extend(passed.iter().filter_map(|a| if let Given::Var(v) = a { reg(v) } else { None }));
            }
        }
    }
    // An instruction comes after those that give it what it reads, but round a loop.
    loop {
        let before = read.len();
        for &at in records.keys().rev() {
            if let Some(inst) = instruction(at)
                && inst.writes().any(|v| read.contains(&v.id))
            {
                read.extend(inst.reads().map(|v| v.id));
            }
        }
        if read.len() == before {
            return read;
        }
    }
}

/// What the variables hold before one instruction.
pub(crate) struct Known<'a> {
    vars: &'a Vars<Atom>,
    lost: &'a Lost,
}

impl Known<'_> {
    /// The number of its own that the variable of register `reg` holds, which kernite does not follow, if it holds one:
    /// the item that gave it, and the variable it gave it to.
    pub(crate) fn own(&self, reg: u32) -> Option<(usize, u32)> {
        self.vars.get(&reg)?.terms().flat_map(|(atoms, _)| atoms).find_map(|a| match a {
            Term::Opaque { at, var } => Some((*at, *var)),
            _ => None,
        })
    }

    /// What the variable of register `reg` holds, if it is followed or lost.
    fn held(&self, reg: u32) -> Option<Val> {
        let p = self.vars.get(&reg)?;
        if let Some(own) = self.own(reg) {
            let unsaid = || ("a number that kernite does not follow".into(), None);
            let (why, from) = self.lost.get(&own).cloned().unwrap_or_else(unsaid);
            return Some(Val::Lost { why, from });
        }
        // Where an address starts is one of its terms, with a factor of 1.
        let start = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Pointer(_) | Atom::Declared(_)));
        let starts: Vec<_> = p.terms().filter(|(atoms, _)| atoms.iter().any(start)).collect();
        let none = || Some(Val::Lost { why: "no address of one pointer".into(), from: None });
        Some(match starts.as_slice() {
            [] => Val::Num(p.clone()),
            [([Term::Its(Atom::Pointer(pointer))], 1)] => {
                let offset = p.sub(&its(Atom::Pointer(*pointer)));
                return offset.map(|offset| Val::Addr { pointer: *pointer, offset }).or_else(none);
            }
            [([Term::Its(Atom::Declared(memory))], 1)] => {
                let offset = p.sub(&its(Atom::Declared(*memory)));
                return offset.map(|offset| Val::Declared { memory: *memory, offset }).or_else(none);
            }
            _ => return none(),
        })
    }

    /// What the operand `a` holds, if it is followed or lost.
    fn val(&self, a: &Given<Var>) -> Option<Val> {
        match a {
            Given::Var(Var::Reg { reg, .. }) => self.held(reg.id),
            Given::Var(Var::Mem(i)) => Some(Val::Declared { memory: *i, offset: Poly::default() }),
            Given::Int(x) if *x >= 0 => Some(Val::Num(Poly::int(*x))),
            Given::Special(s) => {
                let atom = match s.as_str() {
                    "tid.x" => Atom::Thread,
                    "ctaid.x" => Atom::Block,
                    "ntid.x" => Atom::Launch(Quantity::Threads),
                    "nctaid.x" => Atom::Launch(Quantity::Blocks),
                    _ => return None,
                };
                Some(Val::Num(its(atom)))
            }
            _ => None,
        }
    }

    /// The pointer parameter that the operand `a` is, or an address of, or is lost from, if there is one.
    fn pointer_in(&self, a: &Given<Var>) -> Option<usize> {
        match self.val(a) {
            Some(Val::Addr { pointer, .. }) => Some(pointer),
            Some(Val::Lost { from, .. }) => from,
            _ => None,
        }
    }

    /// Each pointer parameter that one of the operands `args` is, or an address of, or is lost from.
    pub(crate) fn pointers_in<'a>(&self, args: impl IntoIterator<Item = &'a Given<Var>>) -> Vec<usize> {
        let found: BTreeSet<usize> = args.into_iter().filter_map(|a| self.pointer_in(a)).collect();
        found.into_iter().collect()
    }

    /// Where `m` is, as a pointer parameter and the bytes from where it points, or why it is not followed, and the
    /// pointer it is worked out from, if that is known.
    pub(crate) fn address(&self, m: &Mem<Var>) -> Result<(usize, Poly), (Option<usize>, String)> {
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => self.held(reg.id),
            _ => None,
        };
        match held {
            Some(Val::Addr { pointer, offset }) => offset
                .add(&Poly::int(i128::from(m.disp)))
                .map(|offset| (pointer, offset))
                .ok_or_else(|| (Some(pointer), "its address is too far from its pointer for kernite to follow".into())),
            Some(Val::Lost { why, from }) => Err((from, format!("its address comes from {why}"))),
            // A pointer loaded from memory is none of the kernel's.
            Some(Val::Num(p)) if loaded(&p) => Err((None, format!("its address comes from {LOADED}"))),
            _ => Err((None, "its address is not an address of a pointer of the kernel's".into())),
        }
    }

    /// The bytes from a start that is the same for each thread to the address of shared memory that the variable of `m`
    /// holds, or why it is not followed. The offset written in `m` is the same for each thread, and no part of a step.
    pub(crate) fn shared(&self, m: &Mem<Var>) -> Result<Poly, String> {
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => self.held(reg.id),
            // Memory by its name.
            _ => return Ok(Poly::default()),
        };
        // A number is an address of shared memory too: the bytes from its start.
        match held {
            Some(Val::Num(offset) | Val::Declared { offset, .. }) => Ok(offset),
            Some(Val::Lost { why, .. }) => Err(format!("its address comes from {why}")),
            _ => Err("its address is not one of shared memory that kernite follows".into()),
        }
    }

    /// The variable of the kernel's, by its place among its memory, that `m` is an address in, and the bytes from where
    /// it starts, if kernite follows it to one.
    pub(crate) fn variable(&self, m: &Mem<Var>) -> Option<(usize, Poly)> {
        let (memory, offset) = match m.base.as_ref()? {
            Var::Mem(memory) => (*memory, Poly::default()),
            Var::Reg { reg, .. } => match self.held(reg.id)? {
                Val::Declared { memory, offset } => (memory, offset),
                _ => return None,
            },
            Var::Part { .. } => return None,
        };
        Some((memory, offset.add(&Poly::int(m.disp.into()))?))
    }

    /// Whether `i` is a load that the threads of a warp make at one address, which `tid.x` is no part of, and so load
    /// the same: `ld` or `ldu` of global, shared or constant memory, or at a generic address of a pointer's, which is
    /// of global memory. What a thread loads of local memory is its own.
    fn alike(&self, i: &Step) -> bool {
        let Some((_, m)) = i.memory().filter(|_| matches!(i.bound.form.op, "ld" | "ldu")) else { return false };
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => match self.held(reg.id) {
                Some(held @ (Val::Num(_) | Val::Declared { .. } | Val::Addr { .. })) => {
                    let (Val::Num(p) | Val::Declared { offset: p, .. } | Val::Addr { offset: p, .. }) = &held else {
                        return false;
                    };
                    if p.terms().any(|(k, _)| k.contains(&Term::Its(Atom::Thread))) {
                        return false;
                    }
                    Some(held)
                }
                _ => return false,
            },
            // Memory by its name, or at a number written in the address.
            _ => None,
        };
        match i.bound.spaces().first().copied().unwrap_or(Space::Generic) {
            Space::Global | Space::Shared | Space::Const => true,
            Space::Generic => matches!(held, Some(Val::Addr { .. })),
            Space::Local | Space::Param => false,
        }
    }

    /// Why what `i` writes is not followed, as `Val::Lost` says, and the pointer it is worked out from, if it is: a
    /// guard that may leave a variable as it was, a load, an operand that is not followed, or the instruction itself.
    fn why_lost(&self, i: &Step) -> (String, Option<usize>) {
        // The pointer parameter that an operand of `i` is, or an address of, or is lost from, if there is one.
        let pointer_of = || i.args.iter().skip(1).find_map(|a| self.pointer_in(a));
        if i.guard.is_some() {
            return ("an instruction under a guard".into(), pointer_of());
        }
        if matches!(i.bound.form.op, "ld" | "ldu") {
            return ("what each thread loads from memory".into(), None);
        }
        let unfollowed = |a: &Given<Var>| match (a, self.val(a)) {
            (Given::Special(s), None) => Some(format!("`{s}`, which kernite does not follow")),
            (_, Some(Val::Lost { why, .. })) => Some(why),
            (_, Some(held)) if held.loaded() => Some(LOADED.into()),
            _ => None,
        };
        let why = i.args.iter().skip(1).find_map(unfollowed);
        let why = why.unwrap_or_else(|| format!("what `{}` works out, which kernite does not follow", i.name));
        (why, pointer_of())
    }
}

/// What the register `i` writes whole holds then, if it is followed: the sums and products of numbers, `mov`, `cvt`
/// from 32 bits to 64, the addresses `mad.wide` and `add` make of a pointer and a number, and what `setp` compared.
/// With it, the bits of a number that arithmetic works out, which must not wrap.
pub(crate) fn value(known: &Known, i: &Step) -> Option<(u32, Val, Option<u32>)> {
    let Some(Given::Var(Var::Reg { reg, .. })) = i.args.first() else { return None };
    let src: Vec<Option<Val>> = i.args.iter().skip(1).map(|a| known.val(a)).collect();
    // A number worked out from one loaded from memory is taken not to wrap, and so its sign is no matter: the signed
    // instructions on it are followed as the unsigned.
    let signed = src.iter().flatten().any(Val::loaded);
    let word = |w| match w {
        "s32" if signed => "u32",
        "s64" if signed => "u64",
        w => w,
    };
    let words: Vec<&str> = i.name.split('.').map(word).collect();
    let bits = match words.last().copied() {
        Some("u32" | "b32") => 32,
        Some("u64" | "b64") => 64,
        _ => 0,
    };
    // `cvt` cuts a register wider than 32 bits to its low 32 bits, which need not be the number it holds.
    let cut = matches!(i.args.get(1), Some(Given::Var(Var::Reg { ty, .. })) if ty.bits() > 32);
    let num = |v: &Option<Val>| match v {
        Some(Val::Num(p)) => Some(p.clone()),
        _ => None,
    };
    let (v, bits) = match (words.as_slice(), src.as_slice()) {
        (["mov", _], [Some(v @ (Val::Num(_) | Val::Addr { .. } | Val::Declared { .. }))]) if bits > 0 => {
            (v.clone(), None)
        }
        (["add", _], [Some(a), Some(b)]) if bits > 0 => sum(a, b, bits, false)?,
        (["sub", _], [Some(a), Some(b)]) if bits > 0 => sum(a, b, bits, true)?,
        (["mul", "lo", _], [a, b]) if bits > 0 => whole(num(a)?.mul(&num(b)?)?, bits)?,
        (["mul", "wide", "u32"], [a, b]) => whole(num(a)?.mul(&num(b)?)?, 64)?,
        (["mad", "lo", _], [a, b, Some(c @ Val::Declared { .. })]) if bits > 0 => {
            sum(&Val::Num(num(a)?.mul(&num(b)?)?), c, bits, false)?
        }
        (["mad", "lo", _], [a, b, c]) if bits > 0 => whole(num(a)?.mul(&num(b)?)?.add(&num(c)?)?, bits)?,
        (["mad", "wide", "u32"], [a, b, Some(c)]) => sum(&Val::Num(num(a)?.mul(&num(b)?)?), c, 64, false)?,
        (["shl", _], [a, Some(Val::Num(k))]) if bits > 0 => {
            let k = u32::try_from(k.constant()?).ok().filter(|&k| k < bits)?;
            whole(num(a)?.scale(1 << k)?, bits)?
        }
        (["cvt", "u64", "u32"], [Some(v @ Val::Num(_))]) if !cut => (v.clone(), None),
        (["setp", cmp, "u32" | "u64"], [a, b]) => {
            let cmp = match *cmp {
                "lt" => Cmp::Lt,
                "le" => Cmp::Le,
                "gt" => Cmp::Gt,
                "ge" => Cmp::Ge,
                "eq" => Cmp::Eq,
                "ne" => Cmp::Ne,
                _ => return None,
            };
            (Val::Cmp { left: num(a)?, cmp, right: num(b)? }, None)
        }
        _ => return None,
    };
    Some((reg.id, v, bits))
}

/// The sum or the difference of `a` and `b` in `bits` bits, if it is followed, as [`value`] says.
fn sum(a: &Val, b: &Val, bits: u32, minus: bool) -> Option<(Val, Option<u32>)> {
    let with = |x: &Poly, y: &Poly| if minus { x.sub(y) } else { x.add(y) };
    let v = match (a, b) {
        (Val::Num(x), Val::Num(y)) => return whole(with(x, y)?, bits),
        (Val::Addr { pointer, offset }, Val::Num(n)) if bits == 64 => {
            Val::Addr { pointer: *pointer, offset: with(offset, n)? }
        }
        (Val::Num(n), Val::Addr { pointer, offset }) if bits == 64 && !minus => {
            Val::Addr { pointer: *pointer, offset: offset.add(n)? }
        }
        (Val::Declared { memory, offset }, Val::Num(n)) => Val::Declared { memory: *memory, offset: with(offset, n)? },
        (Val::Num(n), Val::Declared { memory, offset }) if !minus => {
            Val::Declared { memory: *memory, offset: offset.add(n)? }
        }
        _ => return None,
    };
    Some((v, None))
}

/// The whole number `p`, which arithmetic of `bits` bits works out: none if a thread wraps it past 0 or past what the
/// bits hold whatever the launch is. Where it may, the launch says, or the compares of its loop, as the proof checks.
fn whole(p: Poly, bits: u32) -> Option<(Val, Option<u32>)> {
    may_fit(&p, bits).then_some((Val::Num(p), Some(bits)))
}
