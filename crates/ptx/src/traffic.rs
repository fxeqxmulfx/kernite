//! What a kernel's memory moves, which the listing says before the kernel: for each load, store, atomic and copy of
//! global memory, the sectors of 32 bytes that a warp moves against the bytes its threads use, in a line that begins
//! with the pointer it is of, for each pointer, how many times at most the launch reads a byte of it, and for each load
//! and store of shared memory, the times a warp's passes through the banks; in a loop, each time round it, and how far
//! it moves then. [`Traced`] says where each access is, whether the kernel has `unsafe` or not, and this counts, with
//! [`banks`] for shared memory. GUIDE.md says what it takes as given.

use std::collections::{BTreeMap, BTreeSet};

use kernite_core::{Class, Program};
use kernite_lang::{Mem, Operand as Given};

use crate::banks::{self, Passes, WARP};
use crate::entry::Op;
use crate::forms::Space;
use crate::numbers::{Known, Numbers, Poly, Record, Step, Traced, loaded};
use crate::var::Var;
use kernite_compile::{
    Atom, ENTERED, Place, Quantity, Sources, Strides, Term, derived, fraction, gcd, launch, most_read, parts, rounds,
    times,
};

/// The bytes of a sector, which memory serves a warp's access in.
const SECTOR: i128 = 32;

/// An access of global memory that kernite followed to a pointer: where it reaches, as [`parts`] splits the bytes
/// from where the pointer points.
#[derive(Clone, Debug, PartialEq, Eq)]
struct At {
    /// The pointer parameter, by its place among the parameters.
    pointer: usize,
    /// The bytes one thread reaches at once.
    bytes: i128,
    /// The launch's numbers that are in the offset, and those loaded from memory, the same for each thread of a warp.
    launch: Poly,
    /// The bytes that are in the offset besides, the same for each thread.
    shift: i128,
    /// The offset's step from one block to the next, as the launch's numbers say.
    block: Poly,
    /// The offset's step from one thread to the next, in bytes.
    step: i128,
    /// How the access moves round the loops it is in.
    round: Round,
}

/// How an access moves round the loops it is in, the outermost first: none for one in no loop.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Round {
    /// How far it moves each time round each, by the loop's head.
    loops: Strides<Poly>,
    /// Whether every round of the innermost runs it: a jump may skip it.
    every: bool,
}

/// Why kernite does not count an access, and the pointers it is of, as far as it knows them.
type Missed = (Vec<usize>, String);

/// An access of global memory: a load, a store, an atomic, a copy by `cp.async`, or a call that may do any of them.
#[derive(Debug)]
struct Access {
    /// The instruction as it is listed, with no `;`.
    text: String,
    /// Whether it reads what is at its address: a load, an atomic, a copy, or a call.
    read: bool,
    /// Where it reaches, or why kernite does not count it.
    at: Result<At, Missed>,
}

/// A load or a store of shared memory, as it is listed with no `;`, and what the banks do for a warp's, with how it
/// moves round its loops, or why kernite does not count it.
type Shared = (String, Result<(Passes, Round), String>);

/// What is known where the item `at` of a kernel's body is.
struct Here<'a> {
    traced: &'a Traced,
    at: usize,
    known: Known<'a>,
    /// The pointer parameters that each variable may be worked out from, by their places among the parameters.
    from: &'a Sources<usize>,
}

impl Here<'_> {
    /// The pointer parameters that the variable `v` may be worked out from.
    fn pointers_of(&self, v: Option<&Var>) -> Vec<usize> {
        let from = match v {
            Some(Var::Reg { reg, .. }) => self.from.get(&reg.id),
            _ => None,
        };
        from.into_iter().flatten().copied().collect()
    }

    /// `offset`, of an access here, but for what moves it round its loops, and how it moves round them; or why kernite
    /// does not count the access.
    fn moving(&self, offset: &Poly) -> Result<(Poly, Round), String> {
        let followed = &self.traced.followed;
        let around = followed.loops.get(self.at).map_or(&[][..], Vec::as_slice);
        let name = |var| var_name(&self.traced.program, var);
        let Place { base, loops } = followed.place(around, offset, name)?;
        let loops: Strides<Poly> =
            loops.into_iter().map(|(head, stride)| Ok((head, Ok(stride?)))).collect::<Result<_, String>>()?;
        let strides = || loops.iter().filter_map(|(_, stride)| stride.as_ref().ok());
        let atoms = std::iter::once(&base).chain(strides()).flat_map(Poly::terms).flat_map(|(atoms, _)| atoms);
        // An address that goes on from where a loop left off is one kernite does not follow.
        if let Some(rounds) = atoms.copied().find(|a| matches!(a, Term::Rounds(_))) {
            return Err(followed.unknown(&rounds, around, name));
        }
        let thread = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Thread(_)));
        if strides().any(|p| p.terms().any(|(atoms, _)| atoms.iter().any(thread))) {
            return Err("its step from one thread to the next changes each time round".into());
        }
        let every = followed.every_round.get(self.at) == Some(&true);
        Ok((base, Round { loops, every }))
    }
}

/// What the source calls the variable number `var` of `p`.
fn var_name(p: &Program<Op>, var: u32) -> &str {
    p.vreg(var as usize).map_or("", |v| p.var_name(v))
}

/// What the source calls `atom`, of a step of `p`'s: a number of the thread's or of the launch's, or one loaded from
/// memory, as no step has another.
fn named(p: &Program<Op>, atom: &Term<Atom>) -> String {
    let along = |d: &u8| ["x", "y", "z"].get(usize::from(*d)).copied().unwrap_or_default();
    match atom {
        Term::Its(Atom::Thread(d)) => format!("tid.{}", along(d)),
        Term::Its(Atom::Block(d)) => format!("ctaid.{}", along(d)),
        Term::Its(Atom::Launch(Quantity::Threads(d))) => format!("ntid.{}", along(d)),
        Term::Its(Atom::Launch(Quantity::Blocks(d))) => format!("nctaid.{}", along(d)),
        Term::Its(Atom::Launch(Quantity::Param(i))) => p.params.get(*i).map_or("", |&(v, _)| p.var_name(v)).into(),
        Term::Its(Atom::Loaded(_, var)) => var_name(p, *var).into(),
        _ => String::new(),
    }
}

/// The pointer parameters that each variable of the kernel may be worked out from before each item of its body: what
/// an instruction writes is worked out from what it reads, but where it loads it from memory, and a function's from
/// none.
fn worked_out(
    numbers: &Numbers,
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
) -> Option<Vec<Option<Sources<usize>>>> {
    let params = &traced.program.params;
    let start = numbers.pointers.keys().filter_map(|&i| Some((params.get(i)?.0.id, BTreeSet::from([i])))).collect();
    derived(&traced.program, start, |at, inst, before| match records.get(&at) {
        Some(Record::Inst { step, .. }) if !matches!(step.bound.form.op, "ld" | "ldu" | "atom") => {
            let read = inst.reads().filter(|v| v.class != Class::Pred);
            read.flat_map(|v| before.get(&v.id).into_iter().flatten()).copied().collect()
        }
        _ => BTreeSet::new(),
    })
    .ok()
}

/// The lines the listing says before the kernel whose instructions are `records`, which `traced` follows and whose
/// pointers `numbers` has: none if it moves no global memory and reaches no shared memory.
pub(crate) fn report(numbers: &Numbers, records: &BTreeMap<usize, Record>, traced: &Traced) -> Vec<String> {
    let mut traffic = Traffic::default();
    // A body that does not compile says so where its registers are checked.
    let Some(from) = worked_out(numbers, records, traced) else { return vec![] };
    for (&at, record) in records {
        // What no way comes to moves nothing.
        let (Some(known), Some(Some(from))) = (traced.before(at), from.get(at)) else {
            continue;
        };
        let here = Here { traced, at, known, from };
        match record {
            Record::Inst { step, line, .. } => traffic.step(&here, step, line),
            Record::Call { passed, line } => traffic.call(&here, passed, line),
        }
    }
    traffic.report(numbers, &traced.program)
}

/// What the listing says before a kernel with a loop that a jump enters in its middle, whose instructions are
/// `records`: nothing if none may move global memory or reach shared memory.
pub(crate) fn entered(records: &BTreeMap<usize, Record>) -> Vec<String> {
    let reaches = |record: &Record| match record {
        Record::Inst { step, .. } => global(step).is_some() || shared(step).is_some(),
        Record::Call { .. } => true,
    };
    if records.values().any(reaches) { vec![ENTERED.into()] } else { vec![] }
}

/// The accesses of global and of shared memory of a kernel so far.
#[derive(Debug, Default)]
struct Traffic {
    accesses: Vec<Access>,
    shared: Vec<Shared>,
}

impl Traffic {
    /// Takes in the instruction `i`, which is listed as `line` and is `here`.
    fn step(&mut self, here: &Here, i: &Step, line: &str) {
        if let Some((read, m, space)) = global(i) {
            self.accesses.push(Access { text: listed(line), read, at: locate(here, i, m, space) });
        }
        if let Some((m, space)) = shared(i) {
            self.shared.push((listed(line), through(here, i, m, space)));
        }
    }

    /// Takes in the call listed as `line`, which is passed the operands `passed` `here`. kernite does not follow a
    /// function, so what it moves is not counted, and no pointer it is passed an address of is told.
    fn call(&mut self, here: &Here, passed: &[Given<Var>], line: &str) {
        let var = |a: &Given<Var>| if let Given::Var(v) = a { here.pointers_of(Some(v)) } else { vec![] };
        let pointers: BTreeSet<usize> = passed.iter().flat_map(var).collect();
        if !pointers.is_empty() {
            let why = "kernite does not follow a function a kernel calls".to_string();
            let at = Err((pointers.into_iter().collect(), why));
            self.accesses.push(Access { text: listed(line), read: true, at });
        }
    }

    /// The lines the listing says before the kernel, as [`report`] says.
    fn report(&self, n: &Numbers, p: &Program<Op>) -> Vec<String> {
        let name = |atom: &Term<Atom>| named(p, atom);
        let mut lines = vec![];
        if !self.accesses.is_empty() {
            lines.push(format!("A warp of {WARP} threads moves, in sectors of {SECTOR} bytes:"));
        }
        for a in &self.accesses {
            let (of, says) = match &a.at {
                Ok(at) => (std::slice::from_ref(&at.pointer), moves(at, name)),
                Err((of, why)) => (of.as_slice(), format!("not counted, as {why}")),
            };
            // The line begins with the pointer the access is of, where kernite knows the one.
            let pointer = if let [q] = of { n.pointers.get(q) } else { None };
            let of = pointer.map_or(String::new(), |p| format!("{}: ", p.name));
            lines.push(format!("  {of}{}: {says}", a.text));
        }
        for (&pointer, p) in &n.pointers {
            let loads = self.accesses.iter().filter(|a| a.read);
            let followed: Vec<&At> =
                loads.clone().filter_map(|a| a.at.as_ref().ok()).filter(|at| at.pointer == pointer).collect();
            let missed = loads.filter(|a| matches!(&a.at, Err((qs, _)) if qs.contains(&pointer))).count();
            if followed.is_empty() && missed == 0 {
                continue;
            }
            let says = match missed {
                0 => reads(&followed),
                _ => Err("a load of it is not counted".into()),
            };
            lines.push(match says {
                Ok(says) => format!("  {}: {says}", p.name),
                Err(why) => format!("  {}: not told how many times a byte is read, as {why}", p.name),
            });
        }
        if !self.shared.is_empty() {
            let (banks, word) = (banks::BANKS, banks::WORD);
            lines.push(format!("A warp of {WARP} threads reaches shared memory, in {banks} banks of {word} bytes:"));
        }
        lines.extend(self.shared.iter().map(|(text, passes)| match passes {
            Ok((passes, round)) => format!("  {text}: {}", through_banks(*passes, round, name)),
            Err(why) => format!("  {text}: not counted, as {why}"),
        }));
        lines
    }
}

/// The instruction as it is listed, with no `;`.
fn listed(line: &str) -> String {
    line.strip_suffix(';').unwrap_or(line).to_string()
}

/// How `i` reaches global memory at an address, if it does and the report has it: whether it reads what is there, the
/// address, and the space the address is in, global or generic. The report has what a warp moves of `ld`, `ldu`, `st`,
/// `atom`, `red` and `cp.async`, and says that it does not count `wmma`'s yet. The rest of what reaches global memory
/// has no line: `prefetch`, `prefetchu`, `applypriority` and `discard` move no value, and `tex`, `tld4`, `suld`, `sust`
/// and `sured` reach it by a handle.
fn global(i: &Step) -> Option<(bool, &Mem<Var>, Space)> {
    let read = match i.bound.form.op {
        "ld" | "ldu" | "atom" | "red" => true,
        "cp" if i.bound.has("global") => true,
        "st" => false,
        "wmma" => i.bound.has("load"),
        _ => return None,
    };
    let addresses = i.args.iter().filter_map(|a| if let Given::Mem(m) = a { Some(m) } else { None });
    let (m, space) = addresses.zip(i.bound.spaces()).find(|(_, s)| matches!(s, Space::Global | Space::Generic))?;
    Some((read, m, space))
}

/// The address of `i`, and the space it is in, if `i` loads from shared memory or stores to it, as `ld`, `st` and
/// `ldmatrix` do. A generic address of `ld` and `st` is not told apart: the report of global memory has their lines.
fn shared(i: &Step) -> Option<(&Mem<Var>, Space)> {
    let ((_, m), space) = (i.memory()?, *i.bound.spaces().first()?);
    match i.bound.form.op {
        "ld" | "st" if space == Space::Shared => Some((m, space)),
        "ldmatrix" => Some((m, space)),
        _ => None,
    }
}

/// What the banks do for a warp's `i` `here`, at the address `m` in `space`, and how it moves round its loops; or why
/// kernite does not count it.
fn through(here: &Here, i: &Step, m: &Mem<Var>, space: Space) -> Result<(Passes, Round), String> {
    if space == Space::Generic {
        return Err("it reaches shared memory by a generic address, which kernite does not follow".into());
    }
    let (offset, round) = here.moving(&here.known.shared(m)?)?;
    let (_, _, step) = split(&offset)?;
    let step = i32::try_from(step).map_err(|_| "its step from one thread to the next is past all shared memory")?;
    // `ldmatrix` writes a register for each matrix it loads.
    if i.bound.form.op == "ldmatrix" {
        return Ok((banks::matrices(i.written.len(), step), round));
    }
    let passes = banks::access(i.bound.form.op == "ld", i.reach, step);
    Ok((passes.ok_or("how many times depends on where in a word a warp starts")?, round))
}

/// The shift of `offset`, its step from one block to the next, and its step from one thread to the next, which is a
/// number; or why kernite does not count an access at it.
fn split(offset: &Poly) -> Result<(Poly, Poly, i128), &'static str> {
    let y_or_z = offset.terms().flat_map(|(atoms, _)| atoms).find_map(|atom| match atom {
        Term::Its(Atom::Thread(1)) => Some("it moves with `tid.y`"),
        Term::Its(Atom::Thread(2)) => Some("it moves with `tid.z`"),
        Term::Its(Atom::Block(1)) => Some("it moves with `ctaid.y`"),
        Term::Its(Atom::Block(2)) => Some("it moves with `ctaid.z`"),
        _ => None,
    });
    if let Some(why) = y_or_z {
        return Err(why);
    }
    let (shift, block, thread) =
        parts(offset).ok_or("its address is not a sum of steps of its thread's index and its block's")?;
    let step = thread.constant().ok_or(match loaded(&thread) {
        true => "its step from one thread to the next is a number loaded from memory",
        false => "its step from one thread to the next is a number the launch gives",
    })?;
    Ok((shift, block, step))
}

/// Where the access `i` `here`, at the address `m` in `space`, is, if kernite follows it to a pointer and a step of the
/// thread's index; or why not.
fn locate(here: &Here, i: &Step, m: &Mem<Var>, space: Space) -> Result<At, Missed> {
    let found = here.known.address(m);
    let pointers = || match &found {
        Ok((pointer, _)) => vec![*pointer],
        Err(_) => here.pointers_of(m.base.as_ref()),
    };
    if i.bound.form.op == "wmma" {
        let what = if i.bound.has("load") { "load" } else { "store" };
        return Err((pointers(), format!("kernite does not count what `wmma.{what}` moves yet")));
    }
    if space == Space::Generic {
        let why = "it reaches memory by a generic address, which may be shared or local memory as well as global";
        return Err((pointers(), why.into()));
    }
    if matches!(m.base, Some(Var::Mem(_))) {
        return Err((vec![], "it reaches memory that the module declares, which kernite does not follow yet".into()));
    }
    let (pointer, offset) = match found {
        Ok(found) => found,
        Err(why) => return Err((here.pointers_of(m.base.as_ref()), why)),
    };
    let lost = |why: String| (vec![pointer], why);
    let (offset, round) = here.moving(&offset).map_err(lost)?;
    let (shift, block, step) = split(&offset).map_err(|why| lost(why.into()))?;
    let (launch, shift) = shift.split();
    // Where a warp starts moves from one block to the next by what the block's step is: `ntid.x` times anything is a
    // multiple of a warp's threads, and where kernite knows no better, any other number of the launch's is one of a
    // sector's bytes.
    let (_, by) = block.split();
    if step != 0 && by % SECTOR != 0 {
        return Err(lost(format!("the start of its warps moves by {by} bytes from one block to the next")));
    }
    Ok(At { pointer, bytes: i128::from(i.reach), launch, shift, block, step, round })
}

/// What one warp moves of `a`, as a line says: in a loop, each time round it, and how far it moves then, where `name`
/// is what the source calls an atom of its steps. Where a warp starts in a sector may be another each time round, as
/// each loop's step says: then it says the fewest and the most sectors.
fn moves(a: &At, name: impl Fn(&Term<Atom>) -> String) -> String {
    // A warp starts `shift` past a sector's start, and each time round may start further on by the number each step
    // holds: the rest of a step is taken to be a multiple of a sector's bytes, as the launch's numbers are, but for a
    // step with the block's index, which may start it anywhere its bytes are.
    let apart = a.round.loops.iter().filter_map(|(_, stride)| stride.as_ref().ok()).fold(SECTOR, |apart, stride| {
        let block = stride.terms().any(|(atoms, _)| atoms.iter().any(|a| matches!(a, Term::Its(Atom::Block(_)))));
        gcd(apart, if block { a.bytes } else { stride.split().1 })
    });
    let warp = |start: i128| {
        let lanes = (0..i128::from(WARP)).map(|lane| start + a.step * lane);
        let mut spans: Vec<(i128, i128)> = lanes.map(|from| (from, from + a.bytes)).collect();
        let touched = |&(from, to): &(i128, i128)| from.div_euclid(SECTOR)..=(to - 1).div_euclid(SECTOR);
        let sectors = spans.iter().flat_map(touched).collect::<BTreeSet<_>>().len();
        spans.sort_unstable();
        // The bytes the threads use, each once, even where two threads use it.
        let (mut used, mut end) = (0, i128::MIN);
        for (from, to) in spans {
            used += (to - from.max(end)).max(0);
            end = end.max(to);
        }
        (i128::try_from(sectors).unwrap_or(i128::MAX), used)
    };
    let from = a.shift.rem_euclid(apart);
    let warps: Vec<(i128, i128)> = (0..SECTOR / apart).map(|k| warp(from + k * apart)).collect();
    let (fewest, most) = warps.iter().fold((i128::MAX, 0), |(lo, hi), &(n, _)| (lo.min(n), hi.max(n)));
    let used = warps.first().map_or(0, |&(_, used)| used);
    let sectors = match fewest == most {
        true => counted(most, "sector"),
        false => format!("{fewest} to {most} sectors"),
    };
    let what = format!("{sectors} for {}", counted(used, "byte"));
    let part = if fewest == most { fraction(used, most * SECTOR) } else { None };
    said(what, &a.round, part.map(|part| format!("{part} used")), name)
}

/// `what` a warp moves at once, with how it moves round its loops, as `round` says, and then `more`.
fn said(what: String, round: &Round, more: Option<String>, name: impl Fn(&Term<Atom>) -> String) -> String {
    match rounds(what, &round.loops, round.every, name) {
        Ok(mut said) => {
            said.extend(more);
            said.join(", ")
        }
        Err(line) => line,
    }
}

/// `n` of `noun`, which takes an `s` unless `n` is 1: `1 sector`, `4 sectors`.
fn counted(n: i128, noun: &str) -> String {
    let s = if n == 1 { "" } else { "s" };
    format!("{n} {noun}{s}")
}

/// Whether `p` is not less than 0 whatever the launch gives, as each of its factors is not less than 0.
fn at_least_0(p: Option<Poly>) -> bool {
    p.is_some_and(|p| p.terms().all(|(_, c)| c >= 0))
}

/// How many times at most the launch reads a byte of a pointer, as its `loads` say, or why kernite cannot tell.
fn reads(loads: &[&At]) -> Result<String, String> {
    let Some(first) = loads.first() else { return Err("it has no load".into()) };
    // Two threads, at different rounds, may load one byte, which how many times a thread goes round would say.
    if loads.iter().any(|l| !l.round.loops.is_empty()) {
        return Err("a load of it is in a loop, and kernite does not know how many times a thread goes round it".into());
    }
    // Two blocks, or two warps of one, may load the same number or two.
    if loads.iter().any(|l| loaded(&l.launch) || loaded(&l.block)) {
        return Err("its loads start at a number loaded from memory, which kernite does not compare".into());
    }
    if loads.iter().any(|l| (&l.block, l.step) != (&first.block, first.step)) {
        return Err("its loads step differently, which kernite does not compare".into());
    }
    if loads.iter().any(|l| l.launch != first.launch) {
        return Err("its loads start apart by a number the launch gives, which kernite does not compare".into());
    }
    let step = first.step.abs();
    // How many times the loads of one thread, and of the threads in step with it, read a byte.
    let spans: Vec<(i128, i128)> = loads.iter().map(|l| (l.shift, l.bytes)).collect();
    let most = most_read(&spans, step);
    let (blocks_differ, threads_differ) = (first.block.constant() != Some(0), first.step != 0);
    // A block's threads reach from the least start of its loads to the most end, `span` bytes on.
    let start = loads.iter().map(|l| l.shift).min().unwrap_or(0);
    let span = loads.iter().map(|l| l.shift + l.bytes).max().unwrap_or(0) - start;
    // Where a block's step is `ntid.x` steps of a thread, the grid's threads are one run of the step, which `covers`
    // counts whole. Other blocks read bytes apart if a block's step is not less than the bytes its threads cover.
    let threads = launch(Quantity::Threads(0)).scale(step);
    let run = threads.as_ref() == Some(&first.block);
    let cover = threads.and_then(|w| w.add(&Poly::int((span - step).max(0))));
    let apart = match (blocks_differ, threads_differ) {
        (false, _) => true,
        (true, true) => run || at_least_0(cover.and_then(|w| first.block.sub(&w))),
        (true, false) => at_least_0(first.block.sub(&Poly::int(span))),
    };
    if !apart {
        return Err("its blocks may read the same bytes".into());
    }
    let who = match (blocks_differ, threads_differ) {
        (false, true) => " by every block",
        (false, false) => " by every thread",
        (true, false) => " by every thread of a block",
        (true, true) => "",
    };
    Ok(format!("each byte is read at most {}{who}", times(most)))
}

/// What the banks do for a warp's access, as its line says, and how it moves round its loops, where `name` is what the
/// source calls an atom of its steps.
fn through_banks(p: Passes, round: &Round, name: impl Fn(&Term<Atom>) -> String) -> String {
    let line = format!("{} through the banks", times(p.times.into()));
    let conflicts = (p.conflicts > 0).then(|| counted(p.conflicts.into(), "bank conflict"));
    said(line, round, conflicts, name)
}
