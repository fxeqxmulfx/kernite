use kernite_core::{Arg, Clobber, Flow, Inst, Item, Operand, PReg, Program, VReg, Width};

use crate::Error;
use crate::bits::Bits;
use crate::cfg::{blocks, forward};
use crate::live::{
    Touches, analyse, before, copied, first_mentions, interference, liveness, touched, upper_live, upper_touched,
};
use crate::spill;
use crate::{Machine, Spill};

/// `p` as allocated, and each of its variables' registers, by [`VReg::id`]; `None` for a
/// variable the body never names.
///
/// Liveness is solved over the blocks to a fixed point. Two variables interfere when one is written while the other is
/// live, but for the copy of a variable to a call's argument: the two hold one value then, and may share a register if
/// nothing else writes one while the other is live, though the kernel reads the variable after the call, or the call
/// takes it again. A variable live across an instruction that changes registers besides its operands, as a call does,
/// may take none of those; nor, where the instruction clears only the upper half of a register, one when the variable's
/// own upper half is read after it. The variables the calling convention places take their registers first: the
/// parameters, the results, and a call's arguments and result. Then each other variable, in the order the body first
/// names it, takes the register of a call's argument or result it is copied to or from, if it may, or else the first
/// register the machine offers that none of the variables it interferes with holds. A copy of one variable to another
/// is left out where it changes nothing: where the two take one register, or the register it goes to holds the value
/// already on every way to the copy, and where it copies all of the register, or no instruction after it reads all of
/// the register before one writes the variable it goes to, for a copy of part clears the rest. A copy that stays reads
/// the register that held the value first, where an instruction after it reads the variable it copies. Another
/// instruction reads a value that the convention gave back where it did, and a copy into a register that nothing reads
/// after is left out.
///
/// A parameter or a result that cannot keep its register throughout, since another placed
/// variable needs it while both are live, or an instruction it is live across changes it,
/// splits: [`split`] moves it to a variable of its own, and the program is allocated again.
///
/// A variable left without a register spills, or one of those holding the registers it could
/// have does, whichever [`spill::choose`] finds cheapest to keep on the stack; [`spill::rewrite`]
/// keeps it in a slot of its own, and the program is allocated again, until every variable has
/// a register. Each of the program's variables splits once at most and spills once at most, and
/// none that splitting or spilling made, nor a call's argument or result. No choice depends on
/// anything but the program, so the same program always gets the same registers and the same
/// spills.
///
/// Once every variable has a register, [`spill::tidy`] leaves out the moves of a spilled variable that are not needed:
/// a load where a register holds it, a store that no load follows before another store of it, and a slot that no move
/// uses.
pub(crate) fn allocate<Op: Clone + PartialEq>(
    p: &Program<Op>,
    m: &dyn Machine,
    s: &dyn Spill<Op>,
) -> Result<(Program<Op>, Vec<Option<PReg>>), Error> {
    let mut p = p.clone();
    // The variables placed for a while alone, which a variable copied to or from one would
    // rather share a register with: a call's arguments and results, and those splitting makes.
    let mut short: Vec<usize> = p.pinned.iter().map(|&(v, _)| v.id as usize).collect();
    // Which variables may still spill: the program's own, until they do, but a call's.
    let mut may: Vec<bool> = (0..p.regs.len()).map(|v| !short.contains(&v)).collect();
    loop {
        let (blocks, live) = analyse(&p)?;
        let upper = upper_live(&p, &blocks, s);
        let kept = spill::kept(&p, s);
        let (adj, changed) = interference(&p, &blocks, &live, &upper, &kept, s);
        let regs = match fixed(&p, &adj, &changed) {
            Ok(regs) => regs,
            Err(clash) => {
                let made = clash.mended(&p, &short).and_then(|v| split(&mut p, v, s));
                short.push(made.ok_or_else(|| clash.error(&p))?);
                continue;
            }
        };
        let prefer = preferences(&p, &kept, s, &short);
        let (var, held) = match colour(&p, m, &adj, &changed, &prefer, regs) {
            Ok(mut regs) => {
                spill::tidy(&mut p, &mut regs, s)?;
                leave_out(&mut p, &regs, s)?;
                drop_unread(&mut p, &regs, s)?;
                return Ok((p, regs));
            }
            Err(left) => left,
        };
        let v = var.id as usize;
        let offered = m.allocatable(var.class);
        let have = offered.len();
        // The registers an instruction it is live across changes.
        let changes = changed.get(v).map(Vec::as_slice).unwrap_or_default();
        // Those holding a register it could have had, which one of them spilling would free.
        let taken: Vec<(usize, PReg)> =
            held.into_iter().filter(|(_, r)| offered.contains(r) && !changes.contains(r)).collect();
        let candidates: Vec<usize> = std::iter::once(v)
            .chain(taken.iter().map(|&(u, _)| u))
            .filter(|&u| have > 0 && may.get(u) == Some(&true) && spill::may(&p, u))
            .collect();
        let Some(spilled) = spill::choose(&p, &blocks, &live, &candidates) else {
            let name = |i: usize| p.regs.get(i).map_or_else(String::new, |info| info.name.clone());
            let near = first_mentions(&p).get(v).copied().flatten().and_then(|first| {
                p.body.get(..first).unwrap_or_default().iter().rev().find_map(|item| match item {
                    Item::Note(note) => Some(note.clone()),
                    _ => None,
                })
            });
            let changed = offered.iter().filter(|r| changes.contains(r)).copied().collect();
            let taken = taken.into_iter().map(|(u, r)| (name(u), r)).collect();
            return Err(Error::OutOfRegisters {
                class: var.class,
                var: name(v),
                vreg: var,
                near,
                taken,
                changed,
                have,
            });
        };
        if let Some(spills) = may.get_mut(spilled) {
            *spills = false;
        }
        spill::rewrite(&mut p, spilled, s);
    }
}

/// Why the places the calling convention gives variables cannot all hold.
#[derive(Clone, Copy, Debug)]
enum Clash {
    /// A variable is placed in two registers: a parameter returned in another register.
    Twice(VReg),
    /// Two are placed in one register, the first, and the second needs it while the first is
    /// live.
    Shared(VReg, VReg, PReg),
    /// One is placed in a register that an instruction it is live across changes.
    Changed(VReg, PReg),
}

impl Clash {
    /// The parameter or result whose splitting would mend it, if one may split: one the
    /// program has, not one placed for a while alone; a result before a parameter, a result
    /// moving into its register just before it returns.
    fn mended<Op>(self, p: &Program<Op>, short: &[usize]) -> Option<VReg> {
        let result = |v: VReg| p.results.iter().any(|(r, _)| r.id == v.id);
        let param = |v: VReg| p.params.iter().any(|(q, _)| q.id == v.id);
        let may = |v: &VReg| !short.contains(&(v.id as usize)) && (result(*v) || param(*v));
        let these = match self {
            Clash::Twice(v) | Clash::Changed(v, _) => vec![v],
            Clash::Shared(a, b, _) => vec![a, b],
        };
        these.iter().copied().filter(may).find(|&v| result(v)).or_else(|| these.into_iter().find(may))
    }

    /// The error it is, when nothing may split to mend it.
    fn error<Op>(self, p: &Program<Op>) -> Error {
        let name = |v: VReg| p.var_name(v).to_string();
        match self {
            Clash::Twice(v) => Error::FixedTwice { var: name(v), vreg: v },
            Clash::Shared(a, b, reg) => Error::FixedClash { a: name(a), vreg: a, b: name(b), reg },
            Clash::Changed(v, reg) => Error::FixedChanged { var: name(v), vreg: v, reg },
        }
    }
}

/// The registers of the variables the calling convention places, the parameters, the results
/// and a call's arguments and result, once it is known that it places none twice, nor two in
/// one register while both are live, nor one in a register an instruction it is live across
/// changes.
fn fixed<Op>(p: &Program<Op>, adj: &[Bits], changed: &[Vec<PReg>]) -> Result<Vec<Option<PReg>>, Clash> {
    let placed = || p.params.iter().chain(&p.results).chain(&p.pinned).copied();
    let mut regs: Vec<Option<PReg>> = vec![None; p.regs.len()];
    for (v, r) in placed() {
        let Some(at) = regs.get_mut(v.id as usize) else { continue };
        match *at {
            Some(other) if other != r => return Err(Clash::Twice(v)),
            _ => *at = Some(r),
        }
    }
    for (v, r) in placed() {
        let near = adj.get(v.id as usize).and_then(|near| near.iter().find(|&u| regs.get(u) == Some(&Some(r))));
        if let Some(u) = near.and_then(|u| p.vreg(u)) {
            return Err(Clash::Shared(v, u, r));
        }
    }
    match placed().find(|(v, r)| changed.get(v.id as usize).is_some_and(|moved| moved.contains(r))) {
        Some((v, r)) => Err(Clash::Changed(v, r)),
        None => Ok(regs),
    }
}

/// `p` with `var`, a parameter or a result, moved by `s`'s copy to a variable made for it, of
/// its name, which the calling convention places instead: so that `var` is a variable like any
/// other. A result is copied there before each return that reads it, which reads that instead;
/// a parameter arrives there and is copied to `var` on entry. A variable both is a result first.
/// It returns the number of the variable made; none, if the program has no such variable.
fn split<Op>(p: &mut Program<Op>, var: VReg, s: &dyn Spill<Op>) -> Option<usize> {
    let info = p.regs.get(var.id as usize)?.clone();
    let width = *spill::kept(p, s).get(var.id as usize)?;
    let made = VReg { id: p.regs.len() as u32, class: info.class };
    p.regs.push(info);
    if let Some((result, _)) = p.results.iter_mut().find(|(r, _)| *r == var) {
        *result = made;
        for item in std::mem::take(&mut p.body) {
            match item {
                Item::Inst(inst) if inst.flow == Flow::Return && inst.reads().any(|r| r == var) => {
                    p.body.push(Item::Inst(s.copy(made, var, width)));
                    p.body.push(Item::Inst(spill::renamed(inst, |r| if r == var { made } else { r })));
                }
                item => p.body.push(item),
            }
        }
    } else if let Some((param, _)) = p.params.iter_mut().find(|(q, _)| *q == var) {
        // A parameter or a result splits: a variable that is neither has nothing to move.
        *param = made;
        p.body.insert(0, Item::Inst(s.copy(var, made, width)));
    }
    Some(made.id as usize)
}

/// For each variable, the variables of `short` it is copied to or from, in body order: it would
/// rather have the register of one, so that the copy moves nothing.
fn preferences<Op>(p: &Program<Op>, kept: &[Width], s: &dyn Spill<Op>, short: &[usize]) -> Vec<Vec<usize>> {
    let mut prefer = vec![vec![]; p.regs.len()];
    for item in &p.body {
        let Item::Inst(inst) = item else { continue };
        let Some((to, from, _)) = copied(p, inst, kept, s) else { continue };
        let (to, from) = (to.id as usize, from.id as usize);
        for (var, other) in [(to, from), (from, to)] {
            if short.contains(&other)
                && let Some(wants) = prefer.get_mut(var)
            {
                wants.push(other);
            }
        }
    }
    prefer
}

/// A value a register holds, named by what makes it, so that two ways to a label that bring one name bring one value.
/// An item makes a name once, in a loop too: the way into a loop has not made the names the loop makes, and at a label
/// a register holds a name only if each way brings it, so that the value of the last turn is never taken for the value
/// of this one.
#[derive(Clone, Copy, PartialEq)]
enum Value {
    /// The parameter at this index of the program's, as it arrived.
    Param(usize),
    /// What the instruction at this item writes to the variable at this index of the ones it writes.
    Write(usize, usize),
    /// What the copy at this item finds in the register it reads, which no value known is in.
    Found(usize),
}

/// What a register holds: a value, the low `bits` of it, for a copy of less clears the rest, and a variable in the
/// register, to read it by.
#[derive(Clone, Copy, PartialEq)]
struct Held {
    value: Value,
    bits: Width,
    by: VReg,
}

/// The registers that hold a value known, the one that has held its value longest first.
type Holds = Vec<(PReg, Held)>;

/// `held` once `r` holds `h`.
fn put(held: &mut Holds, r: PReg, h: Held) {
    held.retain(|(at, _)| *at != r);
    held.push((r, h));
}

/// What two ways to a label bring: the registers that hold one value on both, in the order of the first, each with as
/// many bits as the fewer of the two ways.
fn meet(a: &Holds, b: &Holds, _: bool) -> Holds {
    let both = |&(r, h): &(PReg, Held)| {
        let (_, other) = b.iter().find(|(at, other)| *at == r && other.value == h.value)?;
        Some((r, Held { bits: h.bits.min(other.bits), ..h }))
    };
    a.iter().filter_map(both).collect()
}

/// What becomes of an instruction of the body.
enum Fate<Op> {
    /// It stays as it is.
    Stays,
    /// It is a copy that changes nothing, and is left out.
    Out,
    /// It is a copy that stays, as this.
    Becomes(Inst<Op, VReg>),
}

/// `p` without the copies of one variable to another that change nothing, with each copy that stays reading the
/// register that held the value first, where an instruction after it reads the variable it copies, and each other
/// instruction reading a value the convention gave back where it did, as [`from_given`] says. A copy is what
/// [`Spill::copies`] says, whichever of a machine's moves it is, and stays the move it is. One of a variable to itself
/// is left out where it moves all of the register, with no flow to follow, and stays where it moves less, which may
/// change the rest.
///
/// A copy changes nothing where the two take one register, or where the register `to` takes holds the value already, on
/// every way to the copy: the value arrived there as a parameter, or an earlier copy put it there or took it from
/// there, and no instruction has written it or the register `from` takes since, nor a call changed one. What each
/// register holds is followed over the flow to a fixed point, by [`forward`]: where ways meet, at a label, a register
/// holds a value if each way brings it in that register, and as much of it as the least of them. A copy changes nothing
/// then only where it moves all of the register, or no instruction after it reads all of `to` before one writes it,
/// which the liveness of the upper halves says, for a copy of less clears the rest. A copy that stays reads the
/// register that held the value first, so that copies of one value in a row do not wait for each other, where an
/// instruction after it reads `from`, which liveness says: else the copy that wrote `from` would move what nothing
/// reads.
fn leave_out<Op: Clone>(p: &mut Program<Op>, regs: &[Option<PReg>], s: &dyn Spill<Op>) -> Result<(), Error> {
    let (blocks, live) = analyse(p)?;
    let (upper, kept) = (upper_live(p, &blocks, s), spill::kept(p, s));
    // A variable the body names has a register, and [`compile`](crate::compile) refuses one that has none: here it
    // holds no register, and a copy of it stays.
    let reg = |v: VReg| regs.get(v.id as usize).copied().flatten();
    // For each copy, whether an instruction after it reads `from`, and whether one reads all of `to` before one writes
    // it.
    let mut after = vec![(false, false); p.body.len()];
    for ((block, out), high_out) in blocks.iter().zip(&live.outs).zip(&upper.outs) {
        let (mut now, mut high) = (out.clone(), high_out.clone());
        for i in block.items.clone().rev() {
            let Some(Item::Inst(inst)) = p.body.get(i) else { continue };
            if let Some((to, from, _)) = copied(p, inst, &kept, s)
                && let Some(at) = after.get_mut(i)
            {
                *at = (now.contains(from.id as usize), high.contains(to.id as usize));
            }
            let (reads, writes) = touched(inst);
            before(&mut now, &reads, &writes);
            let (reads, writes) = upper_touched(inst, s);
            before(&mut high, &reads, &writes);
        }
    }
    // Each parameter arrives in its register, all of it.
    let arrived: Holds = (p.params.iter().enumerate())
        .map(|(j, &(v, r))| (r, Held { value: Value::Param(j), bits: s.width(v.class), by: v }))
        .collect();
    let step = |i: usize, inst: &Inst<Op, VReg>, held: &mut Holds| {
        let Some((to, from, width)) = copied(p, inst, &kept, s) else {
            if s.copies(inst).is_some_and(|(to, from, width)| to == from && width == s.width(to.class)) {
                return Fate::Out;
            }
            let fate = from_given(p, inst, held, regs, s);
            for &(Clobber::All(r) | Clobber::Upper(r)) in &inst.clobbers {
                held.retain(|(at, _)| *at != r);
            }
            for (k, v) in inst.writes().enumerate() {
                if let Some(at) = reg(v) {
                    put(held, at, Held { value: Value::Write(i, k), bits: s.width(v.class), by: v });
                }
            }
            return fate;
        };
        let (Some(at), Some(source)) = (reg(to), reg(from)) else { return Fate::Stays };
        let value = held.iter().find(|(r, _)| *r == source).map(|&(_, h)| h).unwrap_or_else(|| {
            let h = Held { value: Value::Found(i), bits: s.width(from.class), by: from };
            put(held, source, h);
            h
        });
        // Whether a register holds what the copy moves of the value, as `from`'s register does, if it does.
        let alike = |h: &Held| value.bits >= width && h.value == value.value && h.bits >= width;
        let done = at == source || held.iter().any(|(r, h)| *r == at && alike(h));
        // `after` has a pair for each item; without one, a copy stays, unless it is `done` and moves all of `to`.
        let (again, high) = after.get(i).copied().unwrap_or((false, true));
        if done && (width == s.width(to.class) || !high) {
            return Fate::Out;
        }
        let fate = match held.iter().find(|(_, h)| alike(h)) {
            Some((_, h)) if again => Fate::Becomes(spill::renamed(inst.clone(), |v| if v == from { h.by } else { v })),
            _ => Fate::Stays,
        };
        put(held, at, Held { bits: value.bits.min(width), by: to, ..value });
        fate
    };
    let fates = forward(p, arrived, meet, step, |_, _, _| {})?;
    p.body = std::mem::take(&mut p.body)
        .into_iter()
        .zip(fates)
        .filter_map(|(item, fate)| match fate {
            Some(Fate::Out) => None,
            Some(Fate::Becomes(inst)) => Some(Item::Inst(inst)),
            Some(Fate::Stays) | None => Some(item),
        })
        .collect();
    Ok(())
}

/// What becomes of `inst`, which copies no variable to another, where the registers hold what `held` says: it reads
/// each variable that it reads and does not write from the register that held its value first, where that is one the
/// convention places, as a call's result and `lock.cmpxchg`'s accumulator are, and holds as much of the value as `inst`
/// reads, and no other operand of `inst` is in it, so that the move of the value to the variable's register goes where
/// nothing else reads it, as [`drop_unread`] says. A call's argument or result and the kernel's result, which must be
/// where they are placed, stay, and so does an operand `inst` uses without writing it out.
fn from_given<Op: Clone>(
    p: &Program<Op>,
    inst: &Inst<Op, VReg>,
    held: &Holds,
    regs: &[Option<PReg>],
    s: &dyn Spill<Op>,
) -> Fate<Op> {
    let reg = |v: VReg| regs.get(v.id as usize).copied().flatten();
    let pinned = |v: VReg| p.pinned.iter().any(|&(u, _)| u == v);
    // A `ret` takes the result in the register the kernel returns it in, so it stays there as a call's argument does.
    let placed = |v: VReg| pinned(v) || p.results.iter().any(|&(u, _)| u == v);
    // How much of `v` the instruction reads: all of it, where it is the base or the index of an address.
    let read = |v: VReg| {
        let widths = inst.args.iter().filter_map(|arg| match arg.operand {
            Operand::Reg(u, width) if u == v => Some(width),
            _ => arg.reads().any(|u| u == v).then(|| s.width(v.class)),
        });
        widths.max()
    };
    let given = |v: VReg| -> Option<VReg> {
        let out = |a: &Arg<VReg>| a.writes() == Some(v);
        let only = !placed(v) && !inst.args.iter().any(out) && !inst.implicit.iter().any(|a| a.regs().any(|u| u == v));
        let (at, width) = (reg(v).filter(|_| only)?, read(v)?);
        let value = held.iter().find(|(r, h)| *r == at && h.bits >= width)?.1.value;
        let &(first, h) = held.iter().find(|(_, h)| h.value == value && h.bits >= width)?;
        let used = inst.operands().flat_map(Arg::regs).any(|u| u != v && reg(u) == Some(first))
            || inst.clobbers.iter().any(|&(Clobber::All(c) | Clobber::Upper(c))| c == first);
        (pinned(h.by) && first != at && !used).then_some(h.by)
    };
    let to = |v: VReg| given(v).unwrap_or(v);
    let renamed = spill::renamed(inst.clone(), to);
    if renamed.args == inst.args { Fate::Stays } else { Fate::Becomes(renamed) }
}

/// `p` without the copies of one variable to another into a register that nothing reads after: [`leave_out`] has the
/// instructions read a value where it was given back, so the move of it to another register may have no reader, as the
/// move of a call's result to the variable's register has none where `ret` takes the result from the register the
/// callee gave it in. Which registers are read after an instruction is liveness over the registers: of those its
/// operands name, and of those a call's callee changes. A move of a variable to itself, which may change its register's
/// upper part, stays. Taking one out may leave another with no reader, so it goes round until none is left.
fn drop_unread<Op: Clone>(p: &mut Program<Op>, regs: &[Option<PReg>], s: &dyn Spill<Op>) -> Result<(), Error> {
    // The registers the variables got, numbered for the sets.
    let mut all: Vec<PReg> = regs.iter().flatten().copied().collect();
    all.sort();
    all.dedup();
    let number = |r: PReg| all.binary_search(&r).ok();
    let of = |v: VReg| regs.get(v.id as usize).copied().flatten().and_then(number);
    let touches = |inst: &Inst<Op, VReg>| -> Touches {
        let changed = inst.clobbers.iter().filter_map(|clobber| match *clobber {
            Clobber::All(r) => number(r),
            Clobber::Upper(_) => None,
        });
        (inst.reads().filter_map(of).collect(), inst.writes().filter_map(of).chain(changed).collect())
    };
    loop {
        let blocks = blocks(&p.body)?;
        let live = liveness(&p.body, &blocks, all.len(), &touches);
        let mut unread = vec![false; p.body.len()];
        for (block, out) in blocks.iter().zip(&live.outs) {
            let mut now = out.clone();
            for i in block.items.clone().rev() {
                let Some(Item::Inst(inst)) = p.body.get(i) else { continue };
                let copy = s.copies(inst).filter(|(to, from, _)| to != from).and_then(|(to, ..)| of(to));
                if copy.is_some_and(|to| !now.contains(to))
                    && let Some(at) = unread.get_mut(i)
                {
                    *at = true;
                    continue;
                }
                let (reads, writes) = touches(inst);
                before(&mut now, &reads, &writes);
            }
        }
        if !unread.contains(&true) {
            return Ok(());
        }
        let mut unread = unread.into_iter();
        p.body.retain(|_| unread.next() != Some(true));
    }
}

/// A variable colouring left without a register, and the variables beside it that hold one,
/// each with the register it holds.
type Short = (VReg, Vec<(usize, PReg)>);

/// `regs`, the placed variables' registers, with one for every other variable the body names;
/// or the first variable left without one. A variable takes none that an instruction it is live
/// across changes, of `changed`; it takes the register of one it would rather share it with, of
/// `prefer`, if it may.
fn colour<Op>(
    p: &Program<Op>,
    m: &dyn Machine,
    adj: &[Bits],
    changed: &[Vec<PReg>],
    prefer: &[Vec<usize>],
    mut regs: Vec<Option<PReg>>,
) -> Result<Vec<Option<PReg>>, Short> {
    let mut order: Vec<(usize, usize)> =
        first_mentions(p).into_iter().enumerate().filter_map(|(v, first)| Some((first?, v))).collect();
    order.sort_by_key(|&(first, _)| first);
    for (_, v) in order {
        let (Some(info), Some(near), Some(changes), Some(wants)) =
            (p.regs.get(v), adj.get(v), changed.get(v), prefer.get(v))
        else {
            continue;
        };
        let reg = |u: usize| regs.get(u).copied().flatten();
        if reg(v).is_some() {
            continue;
        }
        let held: Vec<(usize, PReg)> = near.iter().filter_map(|u| reg(u).map(|r| (u, r))).collect();
        let offered = m.allocatable(info.class);
        let free = |r: &PReg| offered.contains(r) && !changes.contains(r) && held.iter().all(|(_, h)| h != r);
        let wanted = wants.iter().filter_map(|&u| reg(u)).find(free);
        match wanted.or_else(|| offered.iter().copied().find(free)) {
            Some(r) => {
                if let Some(at) = regs.get_mut(v) {
                    *at = Some(r);
                }
            }
            None => return Err((VReg { id: v as u32, class: info.class }, held)),
        }
    }
    Ok(regs)
}
