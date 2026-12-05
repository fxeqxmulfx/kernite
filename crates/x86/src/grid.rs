//! Whether a safe kernel of a grid keeps its threads to the memory they are lent: kernite-compile's [`Proof`], given
//! the address of each access of a slice, as a sum of the thread's and the launch's numbers and of the rounds of its
//! loops, and the compares that every way to it passed.
//!
//! kernite-compile's [`follow`] follows the kernel's gprs, from the integers it takes and the lengths of its slices,
//! as [`numbers::value`](crate::numbers::value) works them out: a thread's place in the grid is a number too. A number
//! that has a part kernite does not follow is not one. A `cmp`, or a `test` of a gpr with itself, is a fact on each way
//! of a conditional jump that reads its flags under an unsigned condition. What the instructions work out for an
//! address or a compare, and what a compare of 32 bits reads, no thread wraps: that is a condition on the launch.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use kernite_compile::{
    Atom, Certificate, Conditions, ENTERS_MIDDLE, Followed, Lent, Proof, Quantity, Requirement, Term, Vars, cannot,
    facts, follow, forward, launch, may_fit, sources, wraps,
};
use kernite_core::{Base, Inst, Item, Mem, Operand, Program, VReg, Width};

use crate::bounds::{Inside, compared, condition, keeps_flags};
use crate::numbers::{self, read, value};
use crate::op::Op;

/// What a safe kernel's proof gives: what each launch must hold, and the certificate of a kernel of a grid.
pub(crate) type Proved = (Vec<Requirement>, Option<String>);

/// A number of a thread's.
type Number = numbers::Number<Atom>;

/// The register the thread's place in the grid is at, if the kernel reads it, and each number of it at its
/// displacement.
type Place = Option<(VReg, Vec<(i32, Atom)>)>;

/// The number of the thread's place that a load of `m` gives: memory that the launcher alone writes.
fn placed(place: &Place, m: &Mem<VReg>) -> Option<Atom> {
    let (grid, numbers) = place.as_ref()?;
    if m.base != Base::Reg(*grid) || m.index.is_some() {
        return None;
    }
    numbers.iter().find(|(at, _)| *at == m.disp).map(|&(_, atom)| atom)
}

/// Whether `number` has a part that kernite does not follow: one that an instruction gave, or that ways or a loop leave
/// different.
fn lost(number: &Number) -> bool {
    number.terms().any(|(atoms, _)| atoms.iter().any(|a| matches!(a, Term::Opaque { .. })))
}

/// The bits of a compare or of a write of `width`, for the widths whose numbers are followed.
fn bits(width: Width) -> Option<u32> {
    match width {
        Width::W64 => Some(64),
        Width::W32 => Some(32),
        _ => None,
    }
}

/// The number `inst` gives the variable `v`, with the bits it must fit where the instruction works it out rather than
/// copies it; or why it is not followed.
fn worked(inst: &Inst<Op, VReg>, vars: &Vars<Atom>, v: VReg, place: &Place) -> Result<(Number, Option<u32>), String> {
    let number = value(inst, vars, v, &|m| placed(place, m), &|_| None)?;
    if lost(&number) {
        return Err("a number worked out from one not followed".into());
    }
    let narrow = matches!(inst.args.first().map(|a| a.operand), Some(Operand::Reg(_, Width::W32)));
    let bits = if narrow { 32 } else { 64 };
    // `movsxd` copies the sign of its 32 bits, which a number below 2^31 has none of.
    let (bits, copied) = match inst.op.name() {
        "movsxd" => (31, false),
        name => (bits, name == "mov" && bits == 64),
    };
    // A copy of 64 bits cannot wrap, but of a number known now below 0.
    match may_fit(&number, bits) {
        true => Ok((number, (!copied).then_some(bits))),
        false => Err("a number that may wrap".into()),
    }
}

/// What the proof of a grid kernel reads of it.
struct Kernel<'a> {
    p: &'a Program<Op>,
    place: Place,
    followed: Followed<Atom>,
}

impl Kernel<'_> {
    /// The numbers that the compare at item `at` compares, and their bits, if both are followed.
    fn compare(&self, at: usize) -> Option<(Number, Number, u32)> {
        let Item::Inst(inst) = self.p.body.get(at)? else { return None };
        let (a, b) = compared(inst.op.name(), &inst.args)?;
        let bits = bits(match a.operand {
            Operand::Reg(_, width) => width,
            Operand::Mem(m) => m.width,
            _ => return None,
        })?;
        let vars = self.followed.before.get(at)?.as_ref()?;
        let load = |m: &Mem<VReg>| placed(&self.place, m);
        let number = |a| read(a, vars, &load).filter(|n| !lost(n) && may_fit(n, bits));
        let right = match b {
            Some(b) => number(b)?,
            None => Number::default(),
        };
        Some((number(a)?, right, bits))
    }

    /// The address that `access` reaches, in bytes from the start of its slice, where the variables hold `vars`, or why
    /// it is not followed.
    fn address(&self, access: &Inside, vars: &Vars<Atom>) -> Result<Number, String> {
        let Some((index, scale)) = access.index else { return Ok(Number::int(access.disp.into())) };
        let slice = self.p.var_name(access.slice);
        let held = self.p.var_name(index);
        let Some(number) = vars.get(&index.id).filter(|n| !lost(n)) else {
            return Err(format!("reaches `{slice}` at an index in `{held}` that kernite does not follow"));
        };
        let times = i128::from(access.times);
        if number.terms().any(|(_, c)| c.checked_rem(times) != Some(0)) {
            return Err(format!("reaches `{slice}` at an index in `{held}` that is not a multiple of {times}"));
        }
        let address = number.scale(scale.into()).and_then(|a| a.add(&Number::int(access.disp.into())));
        address.ok_or_else(|| format!("reaches `{slice}` at an address too far for kernite to follow"))
    }
}

/// For each item of `p` that is a conditional jump, the compare whose flags it reads, if every way to it leaves them
/// that one's.
fn flags(p: &Program<Op>) -> Vec<Option<usize>> {
    let meet = |a: &Option<usize>, b: &Option<usize>, _: bool| if a == b { *a } else { None };
    let step = |at: usize, inst: &Inst<Op, VReg>, now: &mut Option<usize>| {
        let before = *now;
        let name = inst.op.name();
        if compared(name, &inst.args).is_some() {
            *now = Some(at);
        } else if !keeps_flags(name) {
            *now = None;
        }
        before.filter(|_| name.strip_prefix('j').and_then(condition).is_some())
    };
    let said = forward(p, None, meet, step, |_, _, _| {}).unwrap_or_default();
    said.into_iter().map(Option::flatten).collect()
}

/// Proves that the threads of the grid kernel `p` keep each address it reaches in a slice, `accesses`, inside it, and
/// in a part of their own where the kernel may write the slice, and gives what each launch must hold for that, with
/// the certificate of it; or the first it cannot prove, as the item of the body, the operand and the error. `place` is the register the thread's
/// place in the grid is at, with each number of it at its displacement, and `launched` the register of each integer and
/// length the kernel takes, with the number of the launch it is. A body that is not whole proves nothing: allocating
/// registers says what is wrong with it.
pub(crate) fn prove(
    p: &Program<Op>,
    place: Place,
    launched: &[(VReg, Quantity)],
    accesses: &[Inside],
) -> Result<Proved, (usize, usize, String)> {
    let start: Vars<Atom> = launched.iter().map(|&(v, q)| (v.id, launch(q))).collect();
    // The number each instruction works out for a variable, by its item: the number, its bits and the variable.
    let works = RefCell::new(BTreeMap::new());
    let followed = follow(p, start, |at, inst, vars, _, v| {
        works.borrow_mut().remove(&at);
        let (number, bits) = worked(inst, vars, v, &place)?;
        if let Some(bits) = bits {
            works.borrow_mut().insert(at, (number.clone(), bits, v.id));
        }
        Ok(number)
    });
    let followed = match followed {
        Ok(Ok(followed)) => followed,
        Ok(Err(jump)) => {
            let Some(Item::Inst(inst)) = p.body.get(jump) else { return Ok((vec![], None)) };
            return Err((jump, 0, cannot(inst.op.name(), ENTERS_MIDDLE)));
        }
        Err(_) => return Ok((vec![], None)),
    };
    let works = works.into_inner();
    let kernel = Kernel { p, place, followed };
    let flags = flags(p);
    let says = |at: usize| {
        let Some(Item::Inst(inst)) = p.body.get(at) else { return [None, None] };
        let cmp = inst.op.name().strip_prefix('j').and_then(condition);
        let compare = flags.get(at).copied().flatten().and_then(|set| kernel.compare(set));
        let (Some(cmp), Some((left, right, _))) = (cmp, compare) else { return [None, None] };
        [cmp.fact(&left, &right, true), cmp.fact(&left, &right, false)]
    };
    let Ok(held) = facts(p, says) else { return Ok((vec![], None)) };
    let mut certificate = Certificate::new(p, says, &held);
    // The compares that a jump reads, and the variables that they and the addresses are worked out from.
    let read_by_jumps: BTreeSet<usize> = flags.iter().copied().flatten().collect();
    let compares = read_by_jumps.iter().filter_map(|&at| match p.body.get(at) {
        Some(Item::Inst(inst)) => Some(inst),
        _ => None,
    });
    let indices = accesses.iter().filter_map(|a| a.index.map(|(i, _)| i.id));
    let read = sources(p, compares.flat_map(|inst| inst.reads()).map(|v| v.id).chain(indices).collect());
    let (mut conditions, mut proof) = (Conditions::default(), Proof::default());
    for (at, item) in p.body.iter().enumerate() {
        let Item::Inst(inst) = item else { continue };
        // What no way comes to never runs.
        let (Some(Some(held)), Some(Some(vars))) = (held.get(at), kernel.followed.before.get(at)) else { continue };
        let mut here: Vec<&Inside> = accesses.iter().filter(|a| a.at == at).collect();
        here.sort_by_key(|a| a.operand);
        for a in here {
            let wrong = |what: &str| (at, a.operand, cannot(&a.name, what));
            let address = kernel.address(a, vars).map_err(|what| wrong(&what))?;
            let (size, bytes) = (i128::from(a.size), i128::from(a.bytes));
            proof.facts.clone_from(held);
            proof.inside(&mut conditions, a.param, size, &address, bytes).map_err(wrong)?;
            if a.writable {
                proof.apart(&mut conditions, a.param, &address, bytes, a.write).map_err(wrong)?;
            }
            certificate.pointer(a.param, size, a.align.into(), a.writable);
            let name = format!("`{}` of `{}`", a.name, p.var_name(a.slice));
            let (pointer, need, write) = (a.param, a.need.into(), a.write);
            certificate.access(Lent { name, at, guard: None, pointer, offset: address, bytes, need, write });
        }
        let name = inst.op.name();
        if let Some((number, bits, v)) = works.get(&at)
            && read.contains(v)
        {
            if !conditions.fits(number, *bits, held) {
                return Err((at, 0, cannot(name, &wraps("works out", *bits))));
            }
            certificate.works(name, at, number, *bits);
        }
        if read_by_jumps.contains(&at)
            && let Some((left, right, 32)) = kernel.compare(at)
        {
            for n in [left, right] {
                if !conditions.fits(&n, 32, held) {
                    return Err((at, 0, cannot(name, &wraps("compares", 32))));
                }
                certificate.works(name, at, &n, 32);
            }
        }
    }
    let requires = conditions.requires();
    let certificate = certificate.lean(&p.name, &proof, &requires, false);
    Ok((requires, Some(certificate)))
}
