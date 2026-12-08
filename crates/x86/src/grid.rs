//! Whether a safe kernel of a grid keeps its threads to the memory they are lent, and the threads of a block to its
//! shared memory: kernite-compile's [`Proof`], given the address of each access of a slice or of shared memory, as a
//! sum of the thread's and the launch's numbers and of the rounds of its loops, and the compares that every way to it
//! passed; and the barriers, `bar.sync(0)`, which every thread of a block must reach as often.
//!
//! kernite-compile's [`follow`] follows the kernel's gprs, from the integers it takes and the lengths of its slices,
//! as [`numbers::value`](crate::numbers::value) works them out: a thread's place in the grid is a number too. A number
//! that has a part kernite does not follow is not one. A `cmp`, or a `test` of a gpr with itself, is a fact on each way
//! of a conditional jump that reads its flags under an unsigned condition. What the instructions work out for an
//! address or a compare, and what a compare of 32 bits reads, no thread wraps: that is a condition on the launch.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use kernite_compile::{
    Atom, Certificate, Conditions, ENTERS_MIDDLE, Followed, Lent, Peers, Proof, Quantity, Requirement, Split, Term,
    Vars, cannot, facts, follow, forward, launch, may_fit, not_reached, races, sources, unequal, wraps,
};
use kernite_core::{Base, Flow, Inst, Item, Mem, Operand, Program, VReg, Width};

use crate::bounds::{Inside, compared, condition, keeps_flags};
use crate::numbers::{self, read, value};
use crate::op::Op;

/// What a safe kernel's proof gives: what each launch must hold, and its certificate, if it has one.
pub(crate) type Proved = (Vec<Requirement>, Option<String>);

/// An address a kernel reaches in a variable of its block's shared memory, which it must keep inside it, and apart from
/// what another thread of its block reaches between the same barriers.
#[derive(Clone, Debug)]
pub(crate) struct Reached {
    /// The item of the body that reaches it.
    pub(crate) at: usize,
    /// The operand of the instruction that is the address, counted as the source writes them.
    pub(crate) operand: usize,
    /// The variable, by its place among those the kernel declares, its bytes, none for the launch's, which the kernel
    /// does not know, and what its address is a multiple of.
    pub(crate) array: usize,
    pub(crate) bytes: Option<u64>,
    pub(crate) align: u64,
    /// The variable that holds the index and what it is scaled by, if the address has one.
    pub(crate) index: Option<(VReg, u8)>,
    /// Where the address is from the index, times its scale, and how many bytes the instruction reaches there.
    pub(crate) disp: i32,
    pub(crate) size: u32,
    /// Whether the instruction faults where the address is no multiple of its bytes.
    pub(crate) aligned: bool,
    /// Whether the instruction writes.
    pub(crate) write: bool,
    /// The instruction, and what the source calls the variable.
    pub(crate) name: String,
    pub(crate) memory: String,
}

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

    /// The address that is `disp` bytes past `index`, scaled, in bytes from the start of `memory`, an index being the
    /// number of an element that `times` of its number a register holds, where the variables hold `vars`, or why it is
    /// not followed.
    fn address(
        &self,
        memory: &str,
        (index, times, disp): (Option<(VReg, u8)>, u64, i32),
        vars: &Vars<Atom>,
    ) -> Result<Number, String> {
        let Some((index, scale)) = index else { return Ok(Number::int(disp.into())) };
        let held = self.p.var_name(index);
        let Some(number) = vars.get(&index.id).filter(|n| !lost(n)) else {
            return Err(format!("reaches `{memory}` at an index in `{held}` that kernite does not follow"));
        };
        let times = i128::from(times);
        if number.terms().any(|(_, c)| c.checked_rem(times) != Some(0)) {
            return Err(format!("reaches `{memory}` at an index in `{held}` that is not a multiple of {times}"));
        }
        let address = number.scale(scale.into()).and_then(|a| a.add(&Number::int(disp.into())));
        address.ok_or_else(|| format!("reaches `{memory}` at an address too far for kernite to follow"))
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

/// Whether one way from the jump at item `at` ends the thread at once, as `jb(stay); ret(); label(stay)` does: a guard
/// that ends some threads of a block and not others, and not a jump that only parts them. The `ret` that closes the
/// body is the end of the kernel, which a jump to its last item reaches.
fn returns_at(p: &Program<Op>, at: usize) -> bool {
    let ends = |from: usize| {
        let mut items = p.body.iter().enumerate().skip(from);
        let first = items.find_map(|(i, item)| if let Item::Inst(inst) = item { Some((i, inst)) } else { None });
        first.is_some_and(|(i, inst)| matches!(inst.flow, Flow::Return) && i + 1 < p.body.len())
    };
    let Some(Item::Inst(jump)) = p.body.get(at) else { return false };
    let target = p.body.iter().position(|item| matches!(item, Item::Label(l) if jump.flow.labels().contains(l)));
    ends(at + 1) || target.is_some_and(|label| ends(label + 1))
}

/// Proves that the threads of the grid kernel `p` keep each address it reaches in a slice, `accesses`, inside it, and
/// in a part of their own where the kernel may write the slice; that they keep each address they reach in the block's
/// shared memory, `reached`, inside it, and no two of a block reach one byte between the same barriers, one writing;
/// and that each barrier, `bar.sync(0)` in the body at the ranges `barriers`, is reached by every thread of its block
/// as often: and gives what each launch must hold for that, with the certificate of it; or the first it cannot prove,
/// as the item of the body, the operand and the error. `place` is the register the thread's place in the grid is at,
/// with each number of it at its displacement, and `launched` the register of each integer and length the kernel
/// takes, with the number of the launch it is. A body that is not whole proves nothing: allocating registers says
/// what is wrong with it.
pub(crate) fn prove(
    p: &Program<Op>,
    place: Place,
    launched: &[(VReg, Quantity)],
    accesses: &[Inside],
    reached: &[Reached],
    barriers: &[Range<usize>],
) -> Result<Proved, (usize, usize, String)> {
    // A barrier is one place to the proof, as a GPU's is: its own loops of waiting fall through, so that what the
    // threads do inside it is no jump that parts them. The items are the same, so an error is at the same place.
    let mut straight = p.clone();
    for range in barriers {
        for item in straight.body.get_mut(range.clone()).into_iter().flatten() {
            if let Item::Inst(inst) = item {
                inst.flow = Flow::Next;
            }
        }
    }
    let p = &straight;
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
    // The first barrier's instruction of each `bar.sync(0)`, which each thread of a block passes in one order: the
    // threads that a jump they do not take alike parts do not all reach what is after it as often.
    let barrier = |at: usize| barriers.iter().any(|b| b.start + 1 == at);
    let splits: Vec<Split> = p
        .body
        .iter()
        .enumerate()
        .filter_map(|(at, item)| {
            let Item::Inst(inst) = item else { return None };
            if !matches!(inst.flow, Flow::Branch(_)) {
                return None;
            }
            let compared = flags.get(at).copied().flatten().and_then(|set| kernel.compare(set));
            Some(Split { at, ends: false, compared: compared.map(|(left, right, _)| [left, right]), fact: None })
        })
        .collect();
    let Ok(apart) = unequal(p, &splits, Peers::Block, &BTreeSet::new()) else { return Ok((vec![], None)) };
    let (mut conditions, mut proof) = (Conditions::default(), Proof::default());
    let mut reaches = BTreeMap::new();
    let proved = (|| {
        for (at, item) in p.body.iter().enumerate() {
            let Item::Inst(inst) = item else { continue };
            // What no way comes to never runs.
            let (Some(Some(held)), Some(Some(vars))) = (held.get(at), kernel.followed.before.get(at)) else { continue };
            let name = inst.op.name();
            if let (true, Some(Some(jump))) = (barrier(at), apart.get(at)) {
                return Err((at, usize::MAX, cannot("bar.sync", not_reached(returns_at(p, *jump), Peers::Block))));
            }
            let mut here: Vec<&Inside> = accesses.iter().filter(|a| a.at == at).collect();
            here.sort_by_key(|a| a.operand);
            for a in here {
                let wrong = |what: &str| (at, a.operand, cannot(&a.name, what));
                let slice = p.var_name(a.slice);
                let address = kernel.address(slice, (a.index, a.times, a.disp), vars).map_err(|what| wrong(&what))?;
                let (size, bytes) = (i128::from(a.size), i128::from(a.bytes));
                proof.facts.clone_from(held);
                proof.inside(&mut conditions, a.param, size, &address, bytes).map_err(wrong)?;
                if a.writable {
                    proof.apart(&mut conditions, a.param, &address, bytes, a.write).map_err(wrong)?;
                }
                certificate.pointer(a.param, size, a.align.into(), a.writable, false);
                let name = format!("`{}` of `{}`", a.name, slice);
                let (pointer, need, write) = (a.param, a.need.into(), a.write);
                let offset = address;
                certificate.access(Lent { name, at, guard: None, pointer, offset, bytes, need, write, atomic: false });
            }
            for a in reached.iter().filter(|a| a.at == at) {
                let wrong = |what: &str| (at, a.operand, cannot(&a.name, what));
                let address = kernel.address(&a.memory, (a.index, 1, a.disp), vars).map_err(|what| wrong(&what))?;
                let bytes = i128::from(a.size);
                // `vmovaps` and the rest that fault elsewhere are at a multiple of the bytes they move.
                if a.aligned && address.terms().any(|(_, c)| c.checked_rem(bytes) != Some(0)) {
                    let what = format!("reaches shared memory at an address that may be no multiple of {bytes} bytes");
                    return Err(wrong(&what));
                }
                let size = a.bytes.map_or_else(|| launch(Quantity::Shared), |bytes| Number::int(bytes.into()));
                proof.facts.clone_from(held);
                let moves = (a.write, false);
                let reach = proof.shared(&mut conditions, a.array, &size, &address, bytes, moves).map_err(wrong)?;
                let name = format!("`{}` of `{}`", a.name, a.memory);
                certificate.shared(
                    name,
                    at,
                    None,
                    reach.clone(),
                    (size, a.align.into()),
                    if a.aligned { reach.bytes() } else { 1 },
                );
                reaches.insert(at, reach);
            }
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
        Ok(())
    })();
    // An access races with another that comes after it round a loop, so each is known before any is held against them:
    // a race is found at the later of the two, and no later than the first error.
    let Ok(race) = races(p, &reaches, barrier, conditions.single()) else { return Ok((vec![], None)) };
    let raced = race.and_then(|(at, why)| {
        let a = reached.iter().find(|a| a.at == at)?;
        Some((at, a.operand, cannot(&a.name, why)))
    });
    // The threads of an x86 grid's kernel are those of no warp.
    let waits = (barriers.iter().map(|b| b.start + 1).collect(), vec![]);
    if certificate.barriers(p, waits, &splits, &apart, &kernel.followed.loops).is_err() {
        return Ok((vec![], None));
    }
    match (proved, raced) {
        (Err((at, ..)), Some(raced)) if raced.0 < at => Err(raced),
        (Err(wrong), _) | (Ok(()), Some(wrong)) => Err(wrong),
        (Ok(()), None) => {
            let requires = conditions.requires();
            let certificate = certificate.lean(&p.name, &proof, &requires, false);
            Ok((requires, Some(certificate)))
        }
    }
}
