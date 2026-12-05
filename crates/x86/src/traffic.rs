//! What a kernel's memory moves, which the listing's header says: for each load and store, the bytes it reaches each
//! time round each loop it is in and how far they move, whether it crosses a line of 64 bytes and how much of the
//! lines it uses, and whether two threads of a block may write one line; and for each pointer, whether any byte of it
//! is read twice. kernite-compile follows the numbers, through the loops. GUIDE.md says what the report takes as
//! given.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use kernite_compile::{Followed, Term, Vars, follow, forward, fraction, gcd, most_read, times};
use kernite_core::{Access, Arg, Base, Class, Imm, Inst, Item, Mem, Operand, Program, VReg, Width};

use crate::bit_at;
use crate::forms::{self, Kind};
use crate::op::Op;

/// The bytes of a line, which memory moves whole.
const LINE: i128 = 64;

/// Why an address that is a number too big to count with is not followed.
const TOO_BIG: &str = "its address is a number too big to follow";

/// What an address is worked out from: a parameter, by its variable, memory of the stack or of the module's, or a
/// word of the thread's place in the grid, by where it is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Origin {
    Var(u32),
    Slot(u32),
    Static(u32),
    Grid(i32),
}

type Poly = kernite_compile::Poly<Term<Origin>>;

/// What the report knows of a kernel.
pub(crate) struct Known<'a> {
    pub p: &'a Program<Op>,
    /// Each pointer, array and slice it takes, by its variable, with what its address is a multiple of.
    pub pointers: BTreeMap<u32, u64>,
    /// What the address of each static it names is a multiple of.
    pub statics: Vec<u64>,
    /// The items of the body that are code of kernite's own, `grid.sync()`'s.
    pub own: &'a [Range<usize>],
    /// The variable a thread's place in the grid arrives in: its memory is kernite's own.
    pub grid: Option<VReg>,
    /// What a kernel calls the word at a displacement of that place.
    pub grid_name: fn(i32) -> &'static str,
    /// Where the place has the thread's number, of a kernel whose report says whether two threads of a block may write
    /// one line.
    pub thread: Option<i32>,
}

/// Where a load or a store is: its address but for what moves it round its loops, and for each loop it is in, the
/// outermost first, by its head, how far the address moves each time round, or why kernite does not follow it there.
#[derive(Clone, Debug)]
struct At {
    base: Poly,
    loops: Vec<(usize, Result<Poly, String>)>,
    /// Why kernite does not know a number that `base` has, if there is one: it may not be the same for two threads.
    unknown: Option<String>,
}

/// A load or a store, or a call that may be either.
#[derive(Debug)]
struct Use {
    /// The instruction, as `vmovups xs, [q + i]`.
    text: String,
    read: bool,
    write: bool,
    /// The bytes it reaches.
    size: i128,
    /// Whether it faults at an address that is no multiple of those bytes, as `vmovaps` does, and so crosses no line.
    aligned: bool,
    /// Whether every round of the loop it is in runs it: a jump may skip it.
    every: bool,
    /// What its address is worked out from; for a call, what it is passed.
    of: BTreeSet<Origin>,
    /// Where it is, or why kernite does not count it.
    at: Result<At, String>,
}

/// The lines the listing's header says of what the kernel's memory moves: none if it reaches none, or has a body that
/// does not compile.
pub(crate) fn report(k: &Known) -> Vec<String> {
    let Some(uses) = uses(k) else { return vec![] };
    let uses = match uses {
        Ok(uses) if uses.is_empty() => return vec![],
        Ok(uses) => uses,
        Err(why) => return vec![why],
    };
    let mut lines = vec!["A thread moves, in lines of 64 bytes:".to_string()];
    for u in &uses {
        // The line begins with the memory the access is of, where kernite knows the one.
        let mut of = u.of.iter();
        let named = match (of.next(), of.next()) {
            (Some(&one), None) => format!("{}: ", k.name(one)),
            _ => String::new(),
        };
        lines.push(format!("  {named}{}: {}", u.text, says(k, &uses, u)));
    }
    for &pointer in k.pointers.keys() {
        let q = Origin::Var(pointer);
        let loads: Vec<&Use> = uses.iter().filter(|u| u.read && u.of.contains(&q)).collect();
        if loads.is_empty() {
            continue;
        }
        let q = k.name(q);
        lines.push(match reads(&loads) {
            Ok(most) => format!("  {q}: each byte is read at most {}", times(most)),
            Err(why) => format!("  {q}: not told how many times a byte is read, as {why}"),
        });
    }
    lines
}

/// The kernel's loads, stores and calls, in the order of the body, or why none is counted; `None` for a body that does
/// not compile, as allocating its registers says.
fn uses(k: &Known) -> Option<Result<Vec<Use>, String>> {
    let derived = derived(k)?;
    // The memory that the registers a call passes are worked out from: a call is a line where there is one.
    let passed = |i: usize, inst: &Inst<Op, VReg>| -> BTreeSet<Origin> {
        let Some(Some(from)) = derived.get(i) else { return BTreeSet::new() };
        let read = inst.implicit.iter().filter(|a| a.access != Access::Write).filter_map(register);
        read.flat_map(|r| from.get(&r.id).into_iter().flatten().copied()).collect()
    };
    let reaches = |i: usize, inst: &Inst<Op, VReg>| {
        let op = inst.op.name();
        let moves = op != "lea" && op != "clflush" && !op.starts_with("prefetch");
        let memory = |a: &Arg<VReg>| matches!(a.operand, Operand::Mem(_)) && a.access != Access::Ignored;
        match op {
            "call" => !passed(i, inst).is_empty(),
            "vmaskmovdqu" => true,
            _ => moves && inst.args.iter().any(memory),
        }
    };
    if !k.p.body.iter().enumerate().any(|(i, item)| matches!(item, Item::Inst(inst) if reaches(i, inst))) {
        return Some(Ok(vec![]));
    }
    let params = k.p.params.iter().filter(|(v, _)| v.class == Class::Gpr);
    let start: Vars<Origin> = params.map(|&(v, _)| (v.id, Poly::atom(Term::Its(Origin::Var(v.id))))).collect();
    let followed = match follow(k.p, start, |_, inst, vars, v| value(inst, vars, v, k.grid)).ok()? {
        Some(followed) => followed,
        None => {
            return Some(Err(
                "kernite does not follow a loop that a jump enters in its middle: what its memory moves \
                             is not counted"
                    .into(),
            ));
        }
    };
    let mut uses = vec![];
    for (i, item) in k.p.body.iter().enumerate() {
        let Item::Inst(inst) = item else { continue };
        if !reaches(i, inst) || k.own.iter().any(|own| own.contains(&i)) {
            continue;
        }
        // An instruction that no way comes to moves nothing.
        let (Some(Some(vars)), Some(Some(from))) = (followed.before.get(i), derived.get(i)) else { continue };
        let loops = followed.loops.get(i).map_or(&[][..], Vec::as_slice);
        let every = loops.is_empty() || followed.every_round.get(i) == Some(&true);
        let origins = |v: VReg| from.get(&v.id).into_iter().flatten().copied();
        if inst.op.name() == "call" {
            let at = Err("kernite does not follow a function a kernel calls".into());
            let of = passed(i, inst);
            let text = text(k.p, inst, None);
            uses.push(Use { text, read: true, write: true, size: 0, aligned: false, every, of, at });
            continue;
        }
        // `vmaskmovdqu` stores at the address in a register that it does not write out.
        let masked = (inst.op.name() == "vmaskmovdqu").then(|| inst.implicit.iter().find_map(register)).flatten();
        let hidden = masked.map(|r| Mem { base: Base::Reg(r), index: None, disp: 0, width: Width::W128 });
        let written = inst.args.iter().filter_map(|a| match a.operand {
            Operand::Mem(m) if a.access != Access::Ignored => Some((m, a.access)),
            _ => None,
        });
        for (m, access) in written.chain(hidden.map(|m| (m, Access::Write))) {
            if matches!(m.base, Base::Const(_) | Base::Func(_)) || k.grid.is_some_and(|g| m.base == Base::Reg(g)) {
                continue;
            }
            let based = match m.base {
                Base::Slot(s) => Some(Origin::Slot(s.0)),
                Base::Static(s) => Some(Origin::Static(s.0)),
                _ => None,
            };
            let mut of: BTreeSet<Origin> = based.into_iter().collect();
            if let Base::Reg(r) = m.base {
                of.extend(origins(r));
            }
            if let Some((r, _)) = m.index {
                of.extend(origins(r));
            }
            let at = match m.index {
                Some((r, _)) if r.class == Class::Vec => {
                    Err("a gather loads at the addresses its vector says, which kernite does not follow".into())
                }
                _ if bit_at(inst.op.name(), &inst.args).is_some() => Err("it reaches the bit at the offset its \
                                                                          register says, which may lie anywhere"
                    .into()),
                _ => sum(&m, vars).ok_or_else(|| TOO_BIG.to_string()).and_then(|a| place(k.p, &followed, loops, &a)),
            };
            let size = i128::from(m.width.bytes());
            let forms = forms::of(inst.op.name()).unwrap_or_default();
            let aligned = forms.iter().flat_map(|f| &f.operands).any(|s| s.kind == Kind::Aligned(m.width));
            let text = text(k.p, inst, hidden);
            let (read, write) = (access != Access::Write, access != Access::Read);
            uses.push(Use { text, read, write, size, aligned, every, of, at });
        }
    }
    Some(Ok(uses))
}

/// What each variable's value is worked out from, by the variable's number.
type From = BTreeMap<u32, BTreeSet<Origin>>;

/// What each variable's value is worked out from before each item of the body: each parameter that is a pointer, and
/// memory whose address was taken. A value loaded from memory is worked out from none, as GUIDE.md says it is taken.
fn derived(k: &Known) -> Option<Vec<Option<From>>> {
    let start: From = k.pointers.keys().map(|&v| (v, BTreeSet::from([Origin::Var(v)]))).collect();
    let meet = |a: &From, b: &From, _| {
        let mut met = a.clone();
        for (v, from) in b {
            met.entry(*v).or_default().extend(from);
        }
        met
    };
    let step = |_, inst: &Inst<Op, VReg>, now: &mut From| {
        let before = now.clone();
        let mut from = BTreeSet::new();
        let add = |from: &mut BTreeSet<Origin>, r: VReg| from.extend(before.get(&r.id).into_iter().flatten());
        for a in inst.operands() {
            match a.operand {
                Operand::Reg(r, _) if matches!(a.access, Access::Read | Access::ReadWrite) => add(&mut from, r),
                // `lea` takes the address, which every other instruction reaches.
                Operand::Mem(m) if inst.op.name() == "lea" => {
                    match m.base {
                        Base::Reg(r) => add(&mut from, r),
                        Base::Slot(s) => drop(from.insert(Origin::Slot(s.0))),
                        Base::Static(s) => drop(from.insert(Origin::Static(s.0))),
                        _ => {}
                    }
                    if let Some((r, _)) = m.index {
                        add(&mut from, r);
                    }
                }
                _ => {}
            }
        }
        for v in inst.writes() {
            match from.is_empty() {
                true => drop(now.remove(&v.id)),
                false => drop(now.insert(v.id, from.clone())),
            }
        }
        before
    };
    forward(k.p, start, meet, step, |_, _, _| {}).ok()
}

/// What `inst` gives the variable `v`, from what its variables held, or why kernite does not work it out. A word of
/// the place in the grid, which `grid` has the address of, is a number the kernel does not change.
fn value(inst: &Inst<Op, VReg>, vars: &Vars<Origin>, v: VReg, grid: Option<VReg>) -> Result<Poly, String> {
    let op = inst.op.name();
    let other = || {
        if op == "call" {
            return "what a function returns".to_string();
        }
        let loads = |a: &Arg<VReg>| matches!(a.operand, Operand::Mem(_)) && a.access == Access::Read;
        match inst.args.iter().any(loads) {
            true => "a value loaded from memory".to_string(),
            false => format!("what `{}` works out", inst.op.mnemonic()),
        }
    };
    let of = |a: &Arg<VReg>| match a.operand {
        Operand::Reg(r, Width::W32 | Width::W64) => vars.get(&r.id).cloned().ok_or_else(other),
        Operand::Imm(Imm { value, .. }) => Ok(Poly::int(value.into())),
        Operand::Mem(Mem { base: Base::Reg(r), index: None, disp, .. }) if grid == Some(r) => {
            Ok(Poly::atom(Term::Its(Origin::Grid(disp))))
        }
        Operand::Mem(_) => Err("a value loaded from memory".to_string()),
        _ => Err(other()),
    };
    // A write of all of the register, which the first operand is: `imul` of `rdx` and `rax` writes neither of its
    // first.
    let to = |a: &Arg<VReg>| {
        matches!(a.operand, Operand::Reg(r, Width::W32 | Width::W64) if r == v) && a.access != Access::Read
    };
    let Some((first, rest)) = inst.args.split_first().filter(|(first, _)| to(first)) else { return Err(other()) };
    let big = || "a number too big to follow".to_string();
    // An idiom reads nothing, and writes 0 where it is `xor` or `sub`.
    let idiom = rest.first().is_some_and(|a| a.access == Access::Ignored);
    let value = match (op, rest) {
        ("xor" | "sub", [_]) if idiom => Some(Poly::int(0)),
        ("mov" | "movsxd", [from]) => Some(of(from)?),
        ("lea", [Arg { operand: Operand::Mem(m), .. }]) => Some(sum(m, vars).ok_or_else(other)?),
        ("add", [by]) => of(first)?.add(&of(by)?),
        ("sub", [by]) => of(first)?.sub(&of(by)?),
        ("inc", []) => of(first)?.add(&Poly::int(1)),
        ("dec", []) => of(first)?.sub(&Poly::int(1)),
        ("neg", []) => of(first)?.scale(-1),
        ("shl", [Arg { operand: Operand::Imm(Imm { value: by @ 0..=63, .. }), .. }]) => of(first)?.scale(1 << by),
        ("imul", [by]) => of(first)?.mul(&of(by)?),
        ("imul", [from, by]) => of(from)?.mul(&of(by)?),
        _ => return Err(other()),
    };
    value.ok_or_else(big)
}

/// The address `m` stands for, from what its variables hold: `None` if it is a number too big to follow, or one holds
/// nothing, which a kernel that compiles reads of no variable.
fn sum(m: &Mem<VReg>, vars: &Vars<Origin>) -> Option<Poly> {
    let mut at = match m.base {
        Base::None => Poly::default(),
        Base::Reg(r) => vars.get(&r.id)?.clone(),
        Base::Slot(s) => Poly::atom(Term::Its(Origin::Slot(s.0))),
        Base::Static(s) => Poly::atom(Term::Its(Origin::Static(s.0))),
        Base::Const(_) | Base::Func(_) => return None,
    };
    if let Some((r, scale)) = m.index {
        at = at.add(&vars.get(&r.id)?.scale(scale.into())?)?;
    }
    at.add(&Poly::int(m.disp.into()))
}

/// `a`, the address of an instruction in `loops`, as the report takes it: or why it is none.
fn place(p: &Program<Op>, followed: &Followed<Origin>, loops: &[usize], a: &Poly) -> Result<At, String> {
    let within = |head: usize, item: usize| followed.loops.get(item).is_some_and(|heads| heads.contains(&head));
    let varies = |head: usize, atom: &Term<Origin>| match *atom {
        Term::Its(_) => false,
        Term::Opaque { at, .. } => within(head, at),
        Term::Round(h) => h == head || within(head, h),
        Term::Rounds(h) => within(head, h),
    };
    let why = |atom: &Term<Origin>| match *atom {
        Term::Opaque { at, var } => {
            let why = followed.why.get(&(at, var)).map_or("not followed", String::as_str);
            format!("`{}` is {why}", p.vreg(var as usize).map_or("", |v| p.var_name(v)))
        }
        Term::Rounds(_) => "it goes on from where a loop inside left off".to_string(),
        Term::Round(_) | Term::Its(_) => "it does not move by the same step each time round".to_string(),
    };
    let mut around = vec![];
    for (depth, &head) in loops.iter().enumerate() {
        let inner = loops.get(depth + 1..).unwrap_or_default();
        let mut stride = Ok(Poly::default());
        for (atoms, factor) in a.terms() {
            let mut changing = atoms.iter().filter(|atom| varies(head, atom));
            match (changing.next(), changing.next()) {
                (None, _) => {}
                (Some(&Term::Round(h)), None) if h == head => {
                    let rest = atoms.iter().copied().filter(|&atom| atom != Term::Round(head)).collect();
                    stride = stride.and_then(|s: Poly| {
                        s.add(&Poly::term(rest, factor)).ok_or_else(|| "a step too big to follow".to_string())
                    });
                }
                // The rounds of a loop inside, which are the same each time round this one.
                (Some(&Term::Round(h)), None) if inner.contains(&h) => {}
                (Some(atom), _) => {
                    stride = Err(why(atom));
                    break;
                }
            }
        }
        around.push((head, stride));
    }
    let rounds = |atom: &Term<Origin>| matches!(atom, Term::Round(h) if loops.contains(h));
    let mut base = Poly::default();
    for (atoms, factor) in a.terms().filter(|(atoms, _)| !atoms.iter().any(rounds)) {
        base = base.add(&Poly::term(atoms.to_vec(), factor)).ok_or(TOO_BIG)?;
    }
    // What is counted with is small enough that counting does not overflow.
    let small = |x: i128| i64::try_from(x).is_ok();
    let steps = around.iter().filter_map(|(_, s)| s.as_ref().ok().and_then(Poly::constant));
    if !steps.chain([base.split().1]).all(small) {
        return Err(TOO_BIG.into());
    }
    let unknown = base.terms().flat_map(|(atoms, _)| atoms).find(|atom| !matches!(atom, Term::Its(_))).map(why);
    Ok(At { base, loops: around, unknown })
}

impl Known<'_> {
    /// What the source calls `origin`.
    fn name(&self, origin: Origin) -> &str {
        match origin {
            Origin::Var(v) => self.p.vreg(v as usize).map_or("", |v| self.p.var_name(v)),
            Origin::Slot(s) => self.p.slots.get(s as usize).map_or("", |s| s.name.as_str()),
            Origin::Static(s) => self.p.statics.get(s as usize).map_or("", String::as_str),
            Origin::Grid(disp) => (self.grid_name)(disp),
        }
    }

    /// What `atom`'s value is known to be a multiple of, 64 at most.
    fn multiple(&self, atom: &Term<Origin>) -> u64 {
        let align = match *atom {
            Term::Its(Origin::Var(v)) => self.pointers.get(&v).copied().unwrap_or(1),
            Term::Its(Origin::Slot(s)) => self.p.slots.get(s as usize).map_or(1, |s| s.align.into()),
            Term::Its(Origin::Static(s)) => self.statics.get(s as usize).copied().unwrap_or(1),
            _ => 1,
        };
        align.min(LINE as u64)
    }

    /// The bytes that each term of `sum` is a multiple of, of those a line holds.
    fn grain(&self, sum: &Poly) -> i128 {
        sum.terms().filter(|(atoms, _)| !atoms.is_empty()).fold(LINE, |grain, (atoms, factor)| {
            let multiple = atoms.iter().fold(1, |m, atom| (m * self.multiple(atom)).min(LINE as u64));
            gcd(grain, factor.rem_euclid(LINE) * i128::from(multiple))
        })
    }

    /// `step`, how far an address moves, in words: `32 on`, `4 back`, or `` `4 * n` bytes on``; `` `n` bytes back``
    /// where each of its terms goes back.
    fn step(&self, step: &Poly) -> String {
        match step.constant() {
            Some(s) if s < 0 => format!("{} back", -s),
            Some(s) => format!("{s} on"),
            None => {
                let back = step.terms().all(|(_, factor)| factor < 0);
                format!("{} bytes {}", self.number(step, back), if back { "back" } else { "on" })
            }
        }
    }

    /// `sum` as the source would write it, in backticks, each term the other way round where `negated`.
    fn number(&self, sum: &Poly, negated: bool) -> String {
        let atom = |atom: &Term<Origin>| match *atom {
            Term::Its(origin) => self.name(origin).to_string(),
            Term::Opaque { var, .. } => self.name(Origin::Var(var)).to_string(),
            Term::Round(_) | Term::Rounds(_) => "rounds".to_string(),
        };
        let terms: Vec<String> = sum
            .terms()
            .map(|(atoms, factor)| {
                let atoms: Vec<String> = atoms.iter().map(atom).collect();
                let factor = if negated { -factor } else { factor };
                match factor {
                    _ if atoms.is_empty() => factor.to_string(),
                    1 => atoms.join(" * "),
                    _ => format!("{factor} * {}", atoms.join(" * ")),
                }
            })
            .collect();
        format!("`{}`", terms.join(" + "))
    }
}

/// What the line of `u`, one of `uses`, says of it.
fn says(k: &Known, uses: &[Use], u: &Use) -> String {
    let at = match &u.at {
        Ok(at) => at,
        Err(why) => return format!("not counted, as {why}"),
    };
    let bytes = crate::bytes(u64::try_from(u.size).unwrap_or_default());
    let mut said = vec![];
    let mut outer = at.loops.iter().rev();
    let inner = outer.next().map(|(_, stride)| stride);
    let round = if u.every { "each time round" } else { "some times round" };
    match inner {
        None => said.push(bytes),
        Some(Ok(s)) if s.constant() == Some(0) && u.every => said.push(format!("{bytes}, the same {round}")),
        Some(Ok(s)) if s.constant() == Some(0) => said.push(format!("{bytes} {round}, the same each time")),
        Some(Ok(s)) => said.push(format!("{bytes} {round}, {}", k.step(s))),
        Some(Err(why)) => return format!("{bytes} {round}, at an address not followed, as {why}"),
    }
    let outer: Vec<&Result<Poly, String>> = outer.map(|(_, stride)| stride).collect();
    for (level, stride) in outer.iter().enumerate() {
        let around = if level == 0 { "round the loop around it" } else { "round the next" };
        match stride {
            Ok(s) if s.constant() == Some(0) => said.push(format!("the same {around}")),
            Ok(s) => said.push(format!("{} {around}", k.step(s))),
            // What moves it unfollowed round a loop does round those further out too.
            Err(why) => {
                let around = match (level, outer.len()) {
                    (0, 1) => "round the loop around it",
                    (0, _) => "round the loops around it",
                    _ => "round those further out",
                };
                said.push(format!("not followed {around}, as {why}"));
                break;
            }
        }
    }
    if !u.aligned {
        said.extend(crossing(k, u, at));
    }
    let step = inner.and_then(|s| s.as_ref().ok()?.constant()).filter(|&s| s != 0);
    said.extend(step.filter(|_| u.every).and_then(|step| usage(uses, u, at, step)));
    said.extend(shared(k, uses, u, at));
    said.join(", ")
}

/// Whether two threads of a block may write one line that `u`, at `at`, writes, in words, or `None` where each writes
/// lines of its own, as far as the addresses say: by how far apart the threads are, with each write that moves as `u`
/// does. A thread's loops are taken to stay between its own first byte and the next thread's.
fn shared(k: &Known, uses: &[Use], u: &Use, at: &At) -> Option<String> {
    let thread = Term::Its(Origin::Grid(k.thread?));
    let own = !u.of.is_empty() && u.of.iter().all(|o| matches!(o, Origin::Slot(_)));
    // What kernite does not follow round a loop, the line says already.
    if !u.write || own || at.loops.iter().any(|(_, stride)| stride.is_err()) {
        return None;
    }
    let untold = |why: String| Some(format!("not told whether two threads of a block write one line, as {why}"));
    let strides = at.loops.iter().filter_map(|(_, stride)| stride.as_ref().ok());
    if strides.flat_map(Poly::terms).any(|(atoms, _)| atoms.contains(&thread)) {
        return untold("its step differs from thread to thread".into());
    }
    if let Some(why) = &at.unknown {
        return untold(why.clone());
    }
    // How far apart two threads whose numbers are one apart are.
    let mut apart = Poly::default();
    for (atoms, factor) in at.base.terms() {
        // The other numbers of a thread in its block, `tid.y` say, are not counted.
        let other = atoms.iter().find_map(|&atom| match atom {
            Term::Its(Origin::Grid(disp)) if atom != thread && (k.grid_name)(disp).starts_with("tid.") => Some(disp),
            _ => None,
        });
        if let Some(disp) = other {
            return untold(format!("it moves with `{}`", (k.grid_name)(disp)));
        }
        match atoms.iter().filter(|&&atom| atom == thread).count() {
            0 => {}
            1 => {
                let rest = atoms.iter().copied().filter(|&atom| atom != thread).collect();
                match apart.add(&Poly::term(rest, factor)) {
                    Some(more) => apart = more,
                    None => return untold("the threads are too far apart to follow".into()),
                }
            }
            _ => return untold("its address moves with the thread's number times itself".into()),
        }
    }
    let n = match apart.constant() {
        Some(0) => return Some("every thread of a block may write one line".into()),
        Some(apart) => {
            let alike = uses.iter().filter(|o| o.write && o.of == u.of);
            let spans: Vec<(i128, i128)> = alike
                .filter_map(|o| Some((o.at.as_ref().ok()?.base.split(), o.size)))
                .filter(|((rest, _), _)| *rest == at.base.split().0)
                .map(|((_, from), size)| (from, size))
                .collect();
            most_a_line(&spans, apart)
        }
        None => {
            return Some(format!(
                "threads of a block may write one line, {} bytes apart",
                k.number(&apart, apart.terms().all(|(_, factor)| factor < 0))
            ));
        }
    };
    (n > 1).then(|| format!("{n} threads of a block may write one line"))
}

/// The most threads that write bytes of one line, where thread `t` writes `spans`, each a start and a size, `t * apart`
/// bytes on, and `apart` is not 0. The start of what they are worked out from is taken to be at a line's.
fn most_a_line(spans: &[(i128, i128)], apart: i128) -> usize {
    // Threads one apart the other way write the same lines.
    let apart = apart.abs();
    // The lines that thread `t` writes lie in their lines as those of thread `t % period` do.
    let period = LINE / gcd(apart, LINE);
    let mut most = 0;
    for &(from, size) in spans {
        for t in 0..period {
            let start = from + t * apart;
            for line in start.div_euclid(LINE)..=(start + size - 1).div_euclid(LINE) {
                let mut threads = BTreeSet::new();
                for &(from, size) in spans {
                    // Thread `u` writes the line where `from + u * apart` is less than its end and `size` bytes
                    // past that is past its start.
                    let first = (line * LINE - from - size).div_euclid(apart) + 1;
                    let last = (line * LINE + LINE - 1 - from).div_euclid(apart);
                    threads.extend(first..=last);
                }
                most = most.max(threads.len());
            }
        }
    }
    most
}

/// How much of its lines the loop that `u`, at `at`, is in uses, in words, with each access that moves as it does,
/// `step` bytes each time round; `None` where kernite cannot tell, as one that a jump may skip would add to it.
fn usage(uses: &[Use], u: &Use, at: &At, step: i128) -> Option<String> {
    let moving = uses.iter().filter(|o| o.of == u.of);
    let moving: Vec<(&Use, &At)> =
        moving.filter_map(|o| Some((o, o.at.as_ref().ok().filter(|a| alike(a, at))?))).collect();
    let every = moving.iter().filter(|(o, _)| o.every);
    let spans: Vec<(i128, i128)> = every.map(|(o, a)| (a.base.split().1, o.size)).collect();
    let skipped = moving.iter().any(|(o, _)| !o.every);
    let (used, moved) = lines(&spans, step);
    Some(match fraction(used, moved) {
        Some(all) if all == "all" => "every byte of each line used".into(),
        _ if skipped => return None,
        Some(part) => format!("{part} of each line used"),
        None => {
            let g = gcd(used, moved).max(1);
            format!("{} of every {} bytes of its lines used", used / g, moved / g)
        }
    })
}

/// Whether two accesses move alike: in the same loops, by the same steps, from the same place but for a number of
/// bytes.
fn alike(a: &At, b: &At) -> bool {
    a.loops == b.loops && a.base.split().0 == b.base.split().0
}

/// Whether `u`, at `at`, crosses from one line to the next, in words, or `None` if it never does.
fn crossing(k: &Known, u: &Use, at: &At) -> Option<String> {
    let size = u.size;
    let mut outer = at.loops.iter().rev();
    let inner = outer.next().and_then(|(_, stride)| stride.as_ref().ok());
    // Where in a line the access may start, but for what the innermost loop adds, is `from` and any multiple of
    // `grain` past it: a loop whose step kernite does not know may add anything.
    let mut grain = k.grain(&at.base);
    for (_, stride) in outer {
        grain = match stride {
            Ok(s) => gcd(grain, gcd(k.grain(s), s.split().1.rem_euclid(LINE))),
            Err(_) => 1,
        };
    }
    let step = match inner.map(|s| (s, s.constant())) {
        Some((_, Some(step))) => step,
        Some((s, None)) => {
            grain = gcd(grain, gcd(k.grain(s), s.split().1.rem_euclid(LINE)));
            0
        }
        None => 0,
    };
    let from = at.base.split().1.rem_euclid(LINE);
    let rounds = LINE / gcd(step.rem_euclid(LINE), LINE);
    let mut counts = (0..LINE / grain).map(|j| {
        let start = from + j * grain;
        (0..rounds).filter(|n| (start + n * step).rem_euclid(LINE) + size > LINE).count()
    });
    let first = counts.next()?;
    if counts.any(|count| count != first) {
        return Some("may cross a line".into());
    }
    let (some, all) = (i128::try_from(first).ok()?, rounds);
    let g = gcd(some, all);
    Some(match (some / g, all / g) {
        (0, _) => return None,
        (1, 1) if at.loops.is_empty() || !u.every => "crosses a line".into(),
        _ if !u.every => "may cross a line".into(),
        (1, 1) => "crosses a line each time round".into(),
        (1, 2) => "crosses a line each other time round".into(),
        (1, n) => format!("crosses a line one time round in {n}"),
        (some, n) => format!("crosses a line {some} times round in {n}"),
    })
}

/// The bytes that accesses at `spans`, each a start and a size, use, each once, and the bytes of the lines they are in,
/// as they move `step` bytes each time round, over as many rounds as take them to where they started in a line. The
/// start of what they are worked out from is taken to be at a line's.
fn lines(spans: &[(i128, i128)], step: i128) -> (i128, i128) {
    let step = step.abs();
    let period = step / gcd(step, LINE) * LINE;
    let mut used = vec![];
    for &(from, size) in spans {
        for n in 0..period / step {
            let from = (from + n * step).rem_euclid(period);
            let to = from + size.min(period);
            used.push((from, to.min(period)));
            if to > period {
                used.push((0, to - period));
            }
        }
    }
    used.sort_unstable();
    let (mut bytes, mut end, mut touched) = (0, 0, BTreeSet::new());
    for (from, to) in used {
        bytes += (to - from.max(end)).max(0);
        end = end.max(to);
        touched.extend(from / LINE..=(to - 1) / LINE);
    }
    (bytes, i128::try_from(touched.len()).unwrap_or(i128::MAX).saturating_mul(LINE))
}

/// How many times at most the `loads` of a pointer read a byte of it, or why kernite cannot tell.
fn reads(loads: &[&Use]) -> Result<i128, String> {
    let mut places = vec![];
    for load in loads {
        let mut of = load.of.iter();
        if load.size == 0 {
            return Err("kernite does not follow a function a kernel calls".into());
        }
        if of.next().is_none() || of.next().is_some() {
            return Err("a load of it may be of another pointer".into());
        }
        let inner = |at: &&At| at.loops.last().is_none_or(|(_, stride)| stride.is_ok());
        places.push((load.at.as_ref().ok().filter(inner).ok_or("a load of it is not followed")?, load.size));
    }
    let Some(&(first, _)) = places.first() else { return Err("it has no load".into()) };
    let heads = |at: &At| at.loops.iter().map(|&(head, _)| head).collect::<Vec<_>>();
    if places.iter().any(|(at, _)| heads(at) != heads(first)) {
        return Err("its loads are in different loops, which kernite does not compare".into());
    }
    if places.iter().any(|(at, _)| !alike(at, first)) {
        return Err("its loads start apart or move by what kernite does not compare".into());
    }
    let spans: Vec<(i128, i128)> = places.iter().map(|(at, size)| (at.base.split().1, *size)).collect();
    let stays = |s: &Result<Poly, String>| s.as_ref().is_ok_and(|s| s.constant() == Some(0));
    if first.loops.iter().any(|(_, s)| stays(s)) {
        return Err("a loop reads it again each time round".into());
    }
    match first.loops.as_slice() {
        [] => Ok(most_read(&spans, 0)),
        [(_, step)] => match step.as_ref().ok().and_then(Poly::constant) {
            Some(step) => Ok(most_read(&spans, step)),
            None => Err("it moves by a step kernite does not know".into()),
        },
        _ => Err("it is read in a loop in a loop, which kernite does not count".into()),
    }
}

/// The register `a` is, if it is one.
fn register(a: &Arg<VReg>) -> Option<VReg> {
    match a.operand {
        Operand::Reg(r, _) => Some(r),
        _ => None,
    }
}

/// `inst` as the source has it: its name, and its operands by what the source calls them, memory as its address. The
/// address of `hidden`, which it does not write out, comes last.
fn text(p: &Program<Op>, inst: &Inst<Op, VReg>, hidden: Option<Mem<VReg>>) -> String {
    let named = |m: &Mem<VReg>| {
        let base = match m.base {
            Base::None => None,
            Base::Reg(r) => Some(p.var_name(r)),
            Base::Slot(s) => p.slots.get(s.0 as usize).map(|s| s.name.as_str()),
            Base::Static(s) => p.statics.get(s.0 as usize).map(String::as_str),
            Base::Const(_) | Base::Func(_) => Some("data"),
        };
        crate::address(base, m.index.map(|(r, scale)| (p.var_name(r), scale)), m.disp.into())
    };
    let operands = inst.args.iter().map(|a| match a.operand {
        Operand::Reg(r, _) => p.var_name(r).to_string(),
        Operand::Imm(imm) => imm.value.to_string(),
        Operand::Mem(m) => named(&m),
        Operand::Func(f) => p.funcs.get(f.0 as usize).cloned().unwrap_or_default(),
        Operand::Label(_) => "..".to_string(),
    });
    let operands: Vec<String> = operands.chain(hidden.map(|m| named(&m))).collect();
    format!("{} {}", inst.op.mnemonic(), operands.join(", "))
}
