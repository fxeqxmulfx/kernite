//! What proves a kernel with no `unsafe` safe: each load, store and atomic of global memory reaches whole elements,
//! one for each of its scalars, inside its memory at its alignment, no two threads write one address, and none reads
//! what another writes, but by atomics of a pointer that atomics alone reach; each of the kernel's shared memory is
//! inside its variable at its alignment, and no two threads of a block reach one byte between the same barriers, one
//! writing, but by two atomics of as many bytes; and every thread of a block reaches each `bar.sync(0)` as often.
//!
//! An instruction that it does not follow is refused where it is written. The rest it proves once the kernel is all in,
//! of what [`Traced`] has of the kernel's variables through its jumps: the thread's and the launch's numbers, the
//! rounds of its loops, and the addresses they make of a pointer parameter or of a variable of shared memory; and of
//! the compares that each way to an instruction passed. [`Proof`], which no machine owns, does the proving. What it
//! cannot prove at once, because it is about a number the launch gives, it leaves as a condition on the launch, which
//! the host checks before the kernel runs: that the memory has as many elements as the kernel reaches, and that no
//! number wraps. What no launch can mend, or the kernel's instructions are none that it follows, is an error at the
//! instruction.

use std::collections::{BTreeMap, BTreeSet};

use kernite_compile::{
    Arrival, Bulk, Certificate, Event, Flowed, Lent, Mbarrier, Peers, Pending, Proof, Quantity, Reach, Split, Stage,
    Store, Stuck, Term, Unasked, by_warps, facts, launch, not_reached, races, unequal, wraps,
};
use kernite_core::{Flow, Item, VReg};
use kernite_lang::{Fault, Operand as Given};

use crate::forms::Space;
use crate::numbers::{Numbers, PURE, Pointer, Poly, Record, Step, Traced, Val, first_ctaid, value};
use crate::statics::Memory;
use crate::ty::Ty;
use crate::var::Var;

/// The instructions at which the threads of a warp work together, on their registers, or on rows of a matrix in a
/// block's shared memory, `ldmatrix` and `stmatrix`: kernite proves one safe where every thread of its block reaches it,
/// as a barrier, and every lane of its warp takes part, and the launch gives each block whole warps.
const WARP: &str = "shfl vote match redux elect mma ldmatrix stmatrix movmatrix";

/// The instructions that reach memory atomically: kernite proves one safe as a load or a store, but that two threads'
/// atomics may reach one element, of shared memory between the same barriers, or of a pointer that atomics alone reach.
const ATOMIC: &str = "atom red";

/// The instructions that order what threads reach and wait for nothing: they reach no memory, so each is safe.
const ORDERS: &str = "membar fence";

/// The instructions that make a cache eviction policy, which a load or a store takes as a hint, `.L2::cache_hint`: they
/// reach no memory, `createpolicy.range` none at the address it takes either, and a policy changes only how long the L2
/// cache keeps bytes, never what an access moves, so each is safe.
const POLICIES: &str = "createpolicy";

/// The instructions that wait for the grids before the kernel on its stream, or let those after it start: they reach
/// no memory, so each is safe, and kernite-cuda starts a kernel that waits before it reaches global memory early, as
/// it is.
const GRIDS: &str = "griddepcontrol";

/// What the instructions that are neither [`PURE`] nor a plain load or store, nor the end of a thread, do, which
/// kernite cannot prove safe; `call` and `grid` are the language's, and no instruction of the table.
const REFUSED: &[(&str, &str)] = &[
    ("bar barrier mbarrier grid", "makes threads wait for each other"),
    (
        "wmma",
        "loads, stores and multiplies matrices as the threads of a warp together, at addresses kernite does not follow",
    ),
    ("cp sured multimem", "reaches memory that other threads reach at once"),
    ("tex tld4 txq istypep suld sust suq", "reaches a texture or a surface"),
    ("brx", "jumps through a table of labels"),
    ("setmaxnreg", "changes the registers of a warpgroup, whose warps run it together, which kernite does not follow"),
    ("call", "calls a function"),
    (
        "cvta getctarank ldu prefetch prefetchu applypriority discard stacksave stackrestore alloca tensormap \
         clusterlaunchcontrol",
        "reaches memory in a way kernite does not follow",
    ),
];

/// The instructions that end a thread: with a guard, the threads that go on know it did not hold.
const ENDS: [&str; 3] = ["ret", "exit", "trap"];

/// Whether the proof follows the instruction `name`, of `op`.
pub(crate) fn follows(name: &str, op: &str) -> bool {
    waits(name)
        || clustered(name).is_some()
        || copying(name).is_some()
        || bulk(name).is_some()
        || answers(name)
        || why_not(op).is_none()
}

/// Whether the instruction `name` asks of the answer of `clusterlaunchcontrol.try_cancel`, in a register, whether it
/// canceled a launch, or the index along an axis of the block whose launch it canceled: what it writes is a register's
/// alone, as an instruction of [`PURE`]'s is.
fn answers(name: &str) -> bool {
    name == "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128" || first_ctaid(name)
}

/// Whether the instruction `name` is half of a barrier of the threads of a cluster, which waits for each of them, and
/// which: `barrier.cluster.arrive`, `false`, or `barrier.cluster.wait`, `true`, with whatever words.
fn clustered(name: &str) -> Option<bool> {
    let words: Vec<&str> = name.split('.').take(3).collect();
    match words.as_slice() {
        ["barrier", "cluster", "arrive"] => Some(false),
        ["barrier", "cluster", "wait"] => Some(true),
        _ => None,
    }
}

/// What the instruction `name` does of an mbarrier, or of a copy that completes at one, that kernite proves safe, if it
/// is one of them: sets one up, `mbarrier.init`; fences what set it up, `fence.proxy.async.shared::cta`, or
/// `fence.proxy.async` or `fence.mbarrier_init.release.cluster`; arrives at one and expects bytes of the copies that
/// complete at it, `mbarrier.arrive.expect_tx`; copies global memory to shared memory, `cp.async.bulk`, or asks to
/// cancel the launch of a cluster that has not started, `clusterlaunchcontrol.try_cancel`, which writes its answer to
/// shared memory as a copy does; or waits for one to complete, `mbarrier.try_wait.parity`.
fn bulk(name: &str) -> Option<Bulking> {
    match name {
        "fence.proxy.async.shared::cta" | "fence.proxy.async" => Some(Bulking::Fences(true)),
        "fence.mbarrier_init.release.cluster" => Some(Bulking::Fences(false)),
        _ if name.starts_with("mbarrier.init.") => Some(Bulking::Inits),
        _ if name.starts_with("mbarrier.arrive.expect_tx.") => Some(Bulking::Arrives),
        _ if name.starts_with("mbarrier.try_wait.parity.") => Some(Bulking::Waits),
        _ if name.starts_with("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes") => Some(Bulking::Copies),
        _ if name.starts_with("clusterlaunchcontrol.try_cancel.") => Some(Bulking::Cancels),
        _ => None,
    }
}

/// What an instruction does of an mbarrier: see [`bulk`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bulking {
    Inits,
    /// Whether for the async proxy, by which a copy writes, so that it fences what the thread reached as well.
    Fences(bool),
    Arrives,
    Copies,
    Cancels,
    Waits,
}

/// An mbarrier: the variable of shared memory it is in, by its place among the kernel's memory, and the bytes from
/// where the variable starts.
type Key = (usize, i128);

/// What an instruction of an mbarrier's does, once kernite follows its operands: as [`bulk`] says, of the mbarrier it
/// reaches; and of a copy, its read of global memory and what it writes of a variable of shared memory, of an arrival,
/// the bytes it expects, and of a wait, the parity it waits for.
enum Found {
    Inits(Key),
    /// A fence, and whether for the async proxy.
    Fences(bool),
    Arrives(Key, i128),
    /// A copy, and what it reads of a pointer's memory, if it reads any: an answer of `clusterlaunchcontrol.try_cancel`
    /// reads none.
    Copies(Key, Option<Box<Lent>>, Bulk),
    Waits(Key, u32),
}

/// What the instruction `name` does of copies that kernite proves safe, if it is one of them, and whether of copies in
/// bulk of shared memory to global memory, of groups of their own: starts one, `cp.async.ca` or `.cg` of global memory
/// to shared memory, or `cp.async.bulk.global.shared::cta.bulk_group`; commits those it started since the last to a
/// group, `cp.async.commit_group` or `cp.async.bulk.commit_group`; or waits for groups, `cp.async.wait_group` and
/// `cp.async.wait_all`, or `cp.async.bulk.wait_group` and `cp.async.bulk.wait_group.read`.
fn copying(name: &str) -> Option<(Copying, bool)> {
    match name {
        "cp.async.commit_group" => Some((Copying::Commits, false)),
        "cp.async.wait_group" => Some((Copying::Waits, false)),
        "cp.async.wait_all" => Some((Copying::WaitsAll, false)),
        "cp.async.bulk.global.shared::cta.bulk_group" => Some((Copying::Starts, true)),
        "cp.async.bulk.commit_group" => Some((Copying::Commits, true)),
        "cp.async.bulk.wait_group" | "cp.async.bulk.wait_group.read" => Some((Copying::Waits, true)),
        _ if name.starts_with("cp.async.ca.") || name.starts_with("cp.async.cg.") => Some((Copying::Starts, false)),
        _ => None,
    }
}

/// What an instruction does of copies: see [`copying`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Copying {
    Starts,
    Commits,
    Waits,
    WaitsAll,
}

/// Why the proof does not follow the instruction `op`, `None` for one it does.
fn why_not(op: &str) -> Option<&'static str> {
    let has = |list: &str| list.split_whitespace().any(|o| o == op);
    if matches!(op, "ld" | "st" | "bra")
        || ENDS.contains(&op)
        || [PURE, WARP, ATOMIC, ORDERS, POLICIES, GRIDS].into_iter().any(has)
    {
        return None;
    }
    Some(
        REFUSED.iter().find(|(ops, _)| has(ops)).map_or("is none of the instructions kernite follows", |&(_, why)| why),
    )
}

/// The error for `name`, which does `what`, where it cannot be proved safe, as [`kernite_compile::cannot`] says it.
pub(crate) fn cannot(name: &str, what: &str) -> Fault {
    Fault::new(kernite_compile::cannot(name, what))
}

/// The error for `name`, an instruction of `op` that the proof does not follow.
pub(crate) fn refused(name: &str, op: &str) -> Fault {
    cannot(name, why_not(op).unwrap_or("is none of the instructions kernite follows"))
}

/// Which memory, by its place among the kernel's, `a` names, if it names one: shared and local memory of the kernel's
/// and the module's statics are named by a variable.
pub(crate) fn memory(a: &Given<Var>) -> Option<usize> {
    let of = |v: &Var| match v {
        Var::Mem(i) => Some(*i),
        _ => None,
    };
    match a {
        Given::Var(v) => of(v),
        Given::Mem(m) => m.base.as_ref().and_then(of).or_else(|| m.index.as_ref().and_then(|(v, _)| of(v))),
        Given::Sized(_, a) | Given::Not(a) | Given::Neg(a) => memory(a),
        Given::Pair(a, b) => memory(a).or_else(|| memory(b)),
        Given::Vector(v) | Given::List(v) => v.iter().find_map(memory),
        _ => None,
    }
}

/// Whether `op` is one of the instructions at which the threads of a warp work together.
fn warp(op: &str) -> bool {
    WARP.split_whitespace().any(|o| o == op)
}

/// Whether `i` is an atomic, an atomic load or an atomic store: `atom`, `red`, and `ld` or `st` that is `.relaxed`,
/// `.acquire` or `.release`, which PTX's memory model calls strong.
fn atomic(i: &Step) -> bool {
    ATOMIC.split_whitespace().any(|o| o == i.bound.form.op)
        || i.bound.words().any(|w| matches!(w, "relaxed" | "acquire" | "release"))
}

/// Whether `word` of an atomic's name is one that a plain load or store has not, which leaves it an atomic that kernite
/// proves safe: how it orders what threads reach, which threads it is atomic among, and what it works out.
fn atomic_word(word: &str) -> bool {
    matches!(
        word,
        "relaxed"
            | "acquire"
            | "release"
            | "acq_rel"
            | "cta"
            | "cluster"
            | "gpu"
            | "sys"
            | "and"
            | "or"
            | "xor"
            | "add"
            | "inc"
            | "dec"
            | "min"
            | "max"
            | "exch"
            | "cas"
            | "noftz"
    )
}

/// Whether the instruction `name` is a barrier of a block's threads: `bar.sync` or `barrier.sync`, each with `.cta` or
/// not, and the latter with `.aligned` or not.
fn waits(name: &str) -> bool {
    let mut words = name.split('.');
    matches!(words.next(), Some("bar" | "barrier"))
        && name.split('.').any(|w| w == "sync")
        && words.all(|w| matches!(w, "cta" | "sync" | "aligned"))
}

/// Whether the instruction `name` is a barrier that the threads of a block wait at: one of the block's, as [`waits`]
/// says, or the wait of a barrier of the cluster, `barrier.cluster.wait`, which waits for each thread of the block too.
fn passes(name: &str) -> bool {
    waits(name) || clustered(name) == Some(true)
}

/// Why the proof fails, and the item of the instruction where it does, if it is one.
pub(crate) type Unproved = (Option<usize>, Fault);

/// The instruction at item `at`, if it is one.
fn instruction(records: &BTreeMap<usize, Record>, at: usize) -> Option<&Step> {
    match records.get(&at) {
        Some(Record::Inst { step, .. }) => Some(step),
        _ => None,
    }
}

/// Whether item `at` of the kernel that `traced` followed ends a thread that reaches it: a `ret`, `exit` or `trap`,
/// or the `ret` that the compiler puts at the end of a kernel's body, which no line of the kernel's has.
fn ends(records: &BTreeMap<usize, Record>, traced: &Traced, at: usize) -> bool {
    match records.get(&at) {
        Some(Record::Inst { step, .. }) => ENDS.contains(&step.bound.form.op),
        Some(Record::Call { .. }) => false,
        None => matches!(traced.program.body.get(at), Some(Item::Inst(inst)) if inst.flow == Flow::Return),
    }
}

/// The name of item `at` of the kernel that `traced` followed, as a fault says it: the instruction's, or `ret` for the
/// one at the end of its body.
fn named<'a>(records: &'a BTreeMap<usize, Record>, traced: &Traced, at: usize) -> &'a str {
    match instruction(records, at) {
        Some(step) => &step.name,
        None if ends(records, traced, at) => "ret",
        None => "",
    }
}

/// What an access of shared memory that is proved reaches: its name, the bytes and the threads, and the variable's
/// size and alignment, as [`Reached::Shared`] has them.
type Rows = (String, Reach, Poly, i128);

/// What a load or a store that is proved reaches.
enum Reached {
    /// Global memory, for the certificate.
    Global(Lent),
    /// Shared memory, to be held apart from what other threads reach, in a variable of `size` bytes at a multiple of
    /// `align`.
    Shared { name: String, reach: Reach, size: Poly, align: i128 },
    /// The shared memory of the block of rank `rank` in the cluster, which no thread of the cluster may write between
    /// the same barriers of the cluster.
    Remote { rows: Rows, rank: Poly },
}

/// What the way from each jump or end at item `at` says, of its two: what it says where it jumps, or ends, and where it
/// goes on. The threads that go on past a guarded end did not meet its guard, and each way of a jump says what it did.
/// The way on from an `and` says that its number is at most the one known now that it is of, as `and_says` of
/// `lean/Kernite/Flow.lean` has it.
fn says(records: &BTreeMap<usize, Record>, traced: &Traced, at: usize) -> [Option<Poly>; 2] {
    let Some(step) = instruction(records, at) else { return [None, None] };
    let Some((p, negated)) = step.guard else {
        // The program followed has the variable that it writes only where something asks for its number.
        let asked = match traced.program.body.get(at) {
            Some(Item::Inst(inst)) => inst.writes().next(),
            _ => None,
        };
        return match (step.bound.form.op, step.args.as_slice(), asked) {
            ("and", [_, Given::Int(n), _] | [_, _, Given::Int(n)], Some(made)) if *n >= 0 => {
                [None, Poly::int(*n).sub(&Poly::atom(Term::Opaque { at, var: made.id }))]
            }
            _ => [None, None],
        };
    };
    let says = |holds| compare(records, traced, at, p, holds);
    match step.bound.form.op {
        "bra" => [says(!negated), says(negated)],
        op if ENDS.contains(&op) => [None, says(negated)],
        _ => [None, None],
    }
}

/// Which items the threads of a block, of a warp and of a cluster may not all run as often, as [`unequal`] says, and
/// the jumps and ends that make it so.
pub(crate) struct Parts {
    splits: Vec<Split>,
    apart: Vec<Option<usize>>,
    by_warp: Vec<Option<usize>>,
    by_cluster: Vec<Option<usize>>,
    /// The items of the instructions of a warp's.
    warping: Vec<usize>,
    /// Whose threads `by_warp` is of: a block's, where none of them parts where one of those is, else a warp's, or a
    /// warp's of one row.
    peers: Peers,
}

/// What [`Parts`] are of the kernel that `traced` follows, whose instructions are `records`.
pub(crate) fn parts(records: &BTreeMap<usize, Record>, traced: &Traced) -> Result<Parts, Unproved> {
    let whole = |e: kernite_compile::Error| (None, Fault::new(e.to_string()));
    // A vote's answer is common to the threads of its warp alone.
    let of_warp: BTreeSet<(usize, u32)> = traced.common.keys().copied().collect();
    let common = &of_warp - &traced.votes;
    // Which instructions the threads of a block may not all run as often: after a jump or an end they take apart.
    let splits: Vec<Split> = records
        .keys()
        .filter_map(|&at| {
            let step = instruction(records, at)?;
            let (p, _) = step.guard?;
            let ends = ENDS.contains(&step.bound.form.op);
            (ends || step.bound.form.op == "bra").then(|| {
                let compared = match compared(records, traced, at, p) {
                    Some(Val::Cmp { left, right, .. }) => Some([left, right]),
                    Some(Val::Of(p)) => Some([p, Poly::default()]),
                    _ => None,
                };
                let [taken, on] = says(records, traced, at);
                Split { at, ends, compared, fact: taken.or(on) }
            })
        })
        .collect();
    let apart = unequal(&traced.program, &splits, Peers::Block, &common).map_err(whole)?;
    // The threads of a warp part where those of a block do, but at a compare of what a vote answered; and at one of the
    // index along x with a multiple of 32, which parts no warp of one row: where an instruction of a warp's is after
    // one, the launch gives each block whole warps along x.
    let warping = |at| instruction(records, at).is_some_and(|step| warp(step.bound.form.op));
    let warping: Vec<usize> = records.keys().copied().filter(|&at| warping(at)).collect();
    let parted = |apart: &[Option<usize>]| warping.iter().any(|&at| apart.get(at).copied().flatten().is_some());
    let (mut by_warp, mut peers) = (apart.clone(), Peers::Block);
    for of in [Peers::Warp, Peers::Row] {
        if parted(&by_warp) {
            (by_warp, peers) = (unequal(&traced.program, &splits, of, &of_warp).map_err(whole)?, of);
        }
    }
    // The threads of a cluster part where those of a block do, and at a compare of the block's index, or its rank in
    // the cluster: where a barrier of the cluster is.
    let clustering = |at| instruction(records, at).is_some_and(|step| clustered(&step.name).is_some());
    let by_cluster = match records.keys().any(|&at| clustering(at)) {
        true => unequal(&traced.program, &splits, Peers::Cluster, &common).map_err(whole)?,
        false => apart.clone(),
    };
    Ok(Parts { splits, apart, by_warp, by_cluster, warping, peers })
}

impl Parts {
    /// Whether the threads of a block, and those of a warp, all run item `at` as often.
    fn together(&self, at: usize) -> bool {
        self.apart.get(at).is_some_and(Option::is_none) && self.in_warp(at)
    }

    /// Whether the threads of a warp all run item `at` as often.
    fn in_warp(&self, at: usize) -> bool {
        self.by_warp.get(at).is_some_and(Option::is_none)
    }

    /// The items of the numbers that `traced` takes for ones the threads of a block have the same, which they, or those
    /// of a warp, or the latter alone of a vote's answer, may not all run as often, or not in the same round of a loop
    /// around it, or that are worked out from rounds of a loop they may not all go round as often, or from such
    /// numbers: `Grid.commonOk` of `lean/Kernite/Certificate.lean`.
    pub(crate) fn uncommon(&self, traced: &Traced) -> BTreeSet<usize> {
        let loops = |at: usize| traced.followed.loops.get(at).cloned().unwrap_or_default();
        let mut uncommon = BTreeSet::new();
        for (number, from) in &traced.common {
            let together = |at: usize| match traced.votes.contains(number) {
                true => self.in_warp(at),
                false => self.together(at),
            };
            let same = from.iter().flat_map(|p| p.terms().flat_map(|(atoms, _)| atoms.to_vec())).all(|a| match a {
                Term::Round(head) | Term::Rounds(head) => together(head),
                Term::Opaque { at, var } => traced.common.contains_key(&(at, var)),
                Term::Its(_) => true,
            });
            if !together(number.0) || !loops(number.0).into_iter().all(together) || !same {
                uncommon.insert(number.0);
            }
        }
        uncommon
    }
}

/// Proves the kernel that `traced` follows, whose instructions are `records` and whose memory is `memory`, safe: each
/// load and store, each barrier, and each number that arithmetic works out for an address or a compare, where the
/// threads part as `parts` says. What each launch must hold goes into `numbers`, and what is proved into the
/// certificate and the [`Proof`]. The error is at the first instruction that the proof fails at.
pub(crate) fn prove(
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    parts: Parts,
    numbers: &mut Numbers,
    memory: &[Memory],
) -> Result<(Certificate, Proof), Unproved> {
    let whole = |e: kernite_compile::Error| (None, Fault::new(e.to_string()));
    let says = |at: usize| says(records, traced, at);
    let held = facts(&traced.program, says).map_err(whole)?;
    let mut certificate = Certificate::new(&traced.program, says, &held);
    // The ends under a guard, each with what the way on from it says: a thread ends there where that fails.
    let guarded =
        |&at: &usize| ends(records, traced, at) && instruction(records, at).is_some_and(|s| s.guard.is_some());
    certificate.stops((0..traced.program.body.len()).filter(guarded).map(|at| (at, says(at)[1].clone())).collect());
    // The numbers that the threads of a block, or of a warp, have the same, each with what it is worked out from and
    // the rounds of each loop around it.
    let loops = |at: usize| traced.followed.loops.get(at).cloned().unwrap_or_default();
    certificate.common(
        traced
            .common
            .iter()
            .map(|(&(at, var), from)| {
                let rounds = loops(at).into_iter().map(|head| Poly::atom(Term::Round(head)));
                ((at, var), from.iter().cloned().chain(rounds).collect())
            })
            .collect(),
        traced.votes.clone(),
    );
    // The pointers whose memory an atomic writes, or may read while another thread's atomic writes it: atomics alone
    // reach it.
    let atomics: BTreeSet<usize> = records
        .keys()
        .filter_map(|&at| {
            let step = instruction(records, at).filter(|step| atomic(step))?;
            let (_, m) = step.memory().filter(|_| step.bound.spaces().first() == Some(&Space::Global))?;
            let (pointer, _) = traced.before(at)?.address(m).ok()?;
            numbers.pointers.get(&pointer).filter(|p| p.writable).map(|_| pointer)
        })
        .collect();
    for (&i, p) in numbers.pointers.iter().filter(|(_, p)| p.bytes > 0) {
        certificate.pointer(i, p.bytes, p.bytes, p.writable, atomics.contains(&i));
    }
    let Parts { splits, apart, by_warp, by_cluster, warping, peers } = parts;
    if peers != Peers::Block {
        let mut compares = vec![];
        if peers == Peers::Row {
            numbers.conditions.rows();
            let jumps = splits.iter().filter(|s| !s.ends);
            compares.extend(jumps.filter_map(|s| Some((s.at, by_warps(s.fact.as_ref()?)?))));
        }
        certificate.warps(&by_warp, compares);
    }
    let mut proof = Proof::default();
    let mut reaches: BTreeMap<usize, Reach> = BTreeMap::new();
    // The copies of shared memory, each with whether a guard that the proof follows is on it, which gives it a place
    // of its own.
    let mut copies: BTreeMap<usize, bool> = BTreeMap::new();
    // What reaches an mbarrier, or copies to complete at one, by its item, with its place.
    let mut bulks: BTreeMap<usize, (Found, usize)> = BTreeMap::new();
    let mut unbulked = false;
    // The copies in bulk of shared memory to global memory, by their items, each with its place, the pointer it writes
    // and the variable it reads.
    let mut stores: BTreeMap<usize, (usize, usize, usize)> = BTreeMap::new();
    // The loads of another block's shared memory, by their items, each with its place and the variable it reads.
    let mut remote: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut first: Option<(usize, Fault)> = None;
    for (&at, record) in records {
        let Record::Inst { step, .. } = record else { continue };
        // What no way comes to never runs.
        let Some(Some(held)) = held.get(at) else { continue };
        let done = if let Some(kind) = bulk(&step.name) {
            // A guard keeps the instruction to the threads where it holds, at a place of its own, and the others from
            // it; where kernite does not follow what the guard says, it counts on neither.
            let own = step.guard.and_then(|(p, negated)| compare(records, traced, at, p, !negated));
            let skips = step.guard.and_then(|(p, negated)| compare(records, traced, at, p, negated));
            proof.facts = held.iter().cloned().chain(own.clone()).collect();
            mbarrier(&mut proof, numbers, traced, memory, (at, step), kind).and_then(|found| {
                let counted = step.guard.is_none() || own.is_some();
                if !counted && !matches!(found, Found::Fences(_) | Found::Waits(..)) {
                    return Err(cannot(&step.name, "runs under a guard that kernite does not follow"));
                }
                let place = certificate.place(at, own.as_ref(), skips.as_ref());
                if let Found::Copies(_, Some(lent), _) = &found {
                    certificate.access(Lent { guard: own.clone(), ..(**lent).clone() });
                }
                if counted && (step.guard.is_none() || !matches!(found, Found::Waits(..))) {
                    bulks.insert(at, (found, place));
                }
                Ok(())
            })
        } else if waits(&step.name) {
            barrier(records, step, apart.get(at).copied().flatten())
        } else if let Some(wait) = clustered(&step.name) {
            let parted = apart.get(at).copied().flatten().or(by_cluster.get(at).copied().flatten());
            cluster_barrier(records, traced, (at, step), wait, parted)
        } else if let Some((Copying::Starts, bulk)) = copying(&step.name) {
            let own = step.guard.and_then(|(p, negated)| compare(records, traced, at, p, !negated));
            proof.facts = held.iter().cloned().chain(own.clone()).collect();
            let started = match bulk {
                true => store(&mut proof, numbers, traced, memory, (at, step)),
                false => copy(&mut proof, numbers, traced, memory, (at, step)),
            };
            started.map(|(lent, (name, reach, size, align))| {
                let need = if bulk { 16 } else { reach.bytes() };
                if bulk {
                    stores.insert(at, (2 * at + usize::from(own.is_some()), lent.pointer, reach.array()));
                }
                certificate.access(Lent { guard: own.clone(), ..lent });
                certificate.shared(name, at, own.as_ref(), reach.clone(), (size, align), need);
                reaches.insert(at, reach);
                copies.insert(at, own.is_some());
            })
        } else if warp(step.bound.form.op) {
            numbers.conditions.warps();
            proof.facts.clone_from(held);
            together(records, step, by_warp.get(at).copied().flatten()).and_then(|()| {
                if !matches!(step.bound.form.op, "ldmatrix" | "stmatrix") {
                    return Ok(());
                }
                let (name, reach, size, align) = rows(&proof, numbers, traced, memory, at, step)?;
                certificate.shared(name, at, None, reach.clone(), (size, align), reach.bytes());
                reaches.insert(at, reach);
                Ok(())
            })
        } else {
            let op = step.bound.form.op;
            let checked = if matches!(op, "ld" | "st" | "atom" | "red") {
                // The instruction runs only where its guard holds, and the way past it where it does not.
                let own = step.guard.and_then(|(p, negated)| compare(records, traced, at, p, !negated));
                let skips = step.guard.and_then(|(p, negated)| compare(records, traced, at, p, negated));
                proof.facts = held.iter().cloned().chain(own.clone()).collect();
                access(&mut proof, numbers, traced, memory, &atomics, (at, step)).map(|reached| match reached {
                    Reached::Global(lent) => {
                        certificate.place(at, own.as_ref(), skips.as_ref());
                        certificate.access(Lent { guard: own, ..lent });
                    }
                    Reached::Shared { name, reach, size, align } => {
                        certificate.shared(name, at, own.as_ref(), reach.clone(), (size, align), reach.bytes());
                        reaches.insert(at, reach);
                    }
                    Reached::Remote { rows: (name, reach, size, align), rank } => {
                        let array = reach.array();
                        let place = certificate.remote((name, at, own.as_ref()), reach, (size, align), rank);
                        remote.insert(at, (place, array));
                    }
                })
            } else if ORDERS.split_whitespace().any(|o| o == op) && step.memory().is_some() {
                Err(cannot(&step.name, "orders what is at an address, which kernite does not follow"))
            } else {
                Ok(())
            };
            checked.and_then(|()| match traced.worked.get(&at) {
                Some((p, bits)) if !numbers.conditions.fits(p, *bits, held) => {
                    Err(cannot(&step.name, &wraps("works out", *bits)))
                }
                Some((p, bits)) => {
                    certificate.works(&step.name, at, p, *bits);
                    Ok(())
                }
                None => Ok(()),
            })
        };
        if let Err(fault) = done {
            // An mbarrier with an instruction that is refused is not held against the rest.
            unbulked |= bulk(&step.name).is_some();
            first.get_or_insert((at, fault));
        }
    }
    // An access races with another that comes after it round a loop, so all are known before any is held against them.
    let waiting = |at| instruction(records, at).is_some_and(|step| passes(&step.name));
    if let Some((at, why)) = races(&traced.program, &reaches, waiting, &mut numbers.conditions).map_err(whole)?
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        let step = instruction(records, at);
        let name = step.map_or("", |step| step.name.as_str());
        let arg = step.and_then(Step::memory).map(|(arg, _)| arg);
        first = Some((at, Fault { arg, ..cannot(name, why) }));
    }
    // A copy reaches its bytes at any time until its thread waits for it, which it does before it ends: a copy in bulk
    // by the groups of its kind. A guard on a commit or a wait may keep it from them, so that kernite counts on
    // neither.
    let does = |at, bulk: bool, what: &[Copying]| {
        instruction(records, at).is_some_and(|step| {
            step.guard.is_none() && copying(&step.name).is_some_and(|(c, b)| b == bulk && what.contains(&c))
        })
    };
    let commit = |bulk| move |at| does(at, bulk, &[Copying::Commits, Copying::WaitsAll]);
    let groups = |bulk| {
        move |at| match instruction(records, at) {
            _ if does(at, bulk, &[Copying::WaitsAll]) => Some(0),
            Some(step) if does(at, bulk, &[Copying::Waits]) => match step.args.first() {
                Some(Given::Int(n)) => Some(i64::try_from(*n).unwrap_or(i64::MAX)),
                _ => None,
            },
            _ => None,
        }
    };
    let (started, in_store) = (&copies, &stores);
    let started = |bulk: bool| move |at| started.contains_key(&at) && in_store.contains_key(&at) == bulk;
    let plain = kernite_compile::pending(&traced.program, started(false), commit(false), groups(false));
    let in_bulk = kernite_compile::pending(&traced.program, started(true), commit(true), groups(true));
    let mut pending: Vec<Option<Pending>> = plain
        .map_err(whole)?
        .into_iter()
        .zip(in_bulk.map_err(whole)?)
        .map(|(plain, in_bulk)| match (plain, in_bulk) {
            (Some(mut plain), Some(in_bulk)) => {
                plain.extend(in_bulk);
                Some(plain)
            }
            (plain, in_bulk) => plain.or(in_bulk),
        })
        .collect();
    // A label or a note has the copies in flight that the instruction after it has, where the ways to it meet.
    let mut next = None;
    for (item, held) in traced.program.body.iter().zip(pending.iter_mut()).rev() {
        match item {
            Item::Inst(_) => next.clone_from(held),
            _ => held.clone_from(&next),
        }
    }
    let flight = |at: usize| pending.get(at).and_then(Option::as_ref).and_then(|held| held.keys().next().copied());
    if let Some((at, copy)) =
        (0..traced.program.body.len()).find_map(|at| Some((at, flight(at).filter(|_| ends(records, traced, at))?)))
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        let name = named(records, traced, at);
        let what = if stores.contains_key(&copy) {
            "ends its thread with a bulk copy, `cp.async.bulk`, in flight: `cp.async.bulk.wait_group.read` waits for \
             it"
        } else {
            "ends its thread with a copy, `cp.async`, in flight: `cp.async.wait_all` waits for it"
        };
        first = Some((at, cannot(name, what)));
    }
    let waiting = |at| instruction(records, at).is_some_and(|step| passes(&step.name));
    if let Some((at, why)) =
        kernite_compile::copies_meet(&traced.program, &reaches, &pending, waiting, &mut numbers.conditions)
            .map_err(whole)?
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        let step = instruction(records, at);
        let name = step.map_or("", |step| step.name.as_str());
        let arg = step.and_then(Step::memory).map(|(arg, _)| arg);
        first = Some((at, Fault { arg, ..cannot(name, why) }));
    }
    // The variables of shared memory that copies write, which a copy in bulk to global memory reads from no other way.
    let mut written: BTreeSet<usize> =
        copies.keys().filter_map(|c| reaches.get(c)).filter(|r| r.write()).map(Reach::array).collect();
    written.extend(bulks.values().filter_map(|(found, _)| match found {
        Found::Copies(_, _, bulk) => Some(bulk.array),
        _ => None,
    }));
    let commits = |bulk| records.keys().copied().filter(|&at| commit(bulk)(at)).collect();
    let waited = |bulk| records.keys().filter_map(|&at| Some((at, groups(bulk)(at)?))).collect();
    certificate.bulk(stores.keys().copied().collect(), (commits(true), waited(true)));
    certificate.copies(copies, (commits(false), waited(false)), pending);
    if !unbulked
        && let Err((at, fault)) =
            mbarriers(&mut certificate, records, traced, &bulks, (numbers.conditions.single(), &apart))
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        first = Some((at, fault));
    }
    // The asks to cancel a launch, `clusterlaunchcontrol.try_cancel`, each by its place and the variable of its answer.
    let cancels: Vec<(usize, usize)> = bulks
        .values()
        .filter_map(|(found, place)| match found {
            Found::Copies(_, None, bulk) => Some((*place, bulk.array)),
            _ => None,
        })
        .collect();
    if let Err((at, fault)) = asked(&mut certificate, records, traced, &cancels)
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        first = Some((at, fault));
    }
    if let Err((at, fault)) = stored(&mut certificate, records, traced, &stores, &bulks, &written)
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        first = Some((at, fault));
    }
    let waits_of_cluster: Vec<usize> = records
        .keys()
        .copied()
        .filter(|&at| instruction(records, at).is_some_and(|step| clustered(&step.name) == Some(true)))
        .collect();
    if let Err((at, fault)) =
        loads(&mut certificate, records, traced, &remote, (waits_of_cluster, &by_cluster), &written)
        && first.as_ref().is_none_or(|(first, _)| at < *first)
    {
        first = Some((at, fault));
    }
    let waiting: Vec<usize> = records.keys().copied().filter(|&at| waiting(at)).collect();
    let together = (waiting, warping);
    certificate.barriers(&traced.program, together, &splits, &apart, &traced.followed.loops).map_err(whole)?;
    // Where the kernel waits for the grids before it: a wait that a guard may skip waits for nothing that kernite
    // counts on.
    let grids =
        |at| instruction(records, at).is_some_and(|step| step.name == "griddepcontrol.wait" && step.guard.is_none());
    let waited = kernite_compile::waited(&traced.program, grids).map_err(whole)?;
    certificate.early(records.keys().copied().filter(|&at| grids(at)).collect(), &waited);
    match first {
        Some((at, fault)) => Err((Some(at), fault)),
        None => Ok((certificate, proof)),
    }
}

/// What the predicate `p` holds before item `at`, if it holds what a `setp` with no guard compared.
fn compared(records: &BTreeMap<usize, Record>, traced: &Traced, at: usize, p: VReg) -> Option<Val> {
    let (set, var) = traced.before(at)?.own(p.id)?;
    let step = instruction(records, set)?;
    if var != p.id || step.guard.is_some() {
        return None;
    }
    let (reg, compared, _) = value(&traced.before(set)?, step)?;
    (reg == p.id).then_some(compared)
}

/// What it says that the predicate `p` holds `holds` before item `at`: a number not less than 0, if `p` holds what a
/// `setp` with no guard compared.
fn compare(records: &BTreeMap<usize, Record>, traced: &Traced, at: usize, p: VReg, holds: bool) -> Option<Poly> {
    compared(records, traced, at, p)?.fact(holds)
}

/// A barrier, `i`, which the threads of a block may not run as often where `apart` says what parts them: `bar.sync(0)`,
/// or of another number to 15, which every thread of its block reaches. With no count, each waits for every thread of
/// the block; and as they pass the same barriers in turn, the block waits at one at a time.
fn barrier(records: &BTreeMap<usize, Record>, i: &Step, apart: Option<usize>) -> Result<(), Fault> {
    let other = |at| {
        let what = "waits at a barrier that no constant names, or for a count of threads";
        Fault { arg: Some(at), ..cannot(&i.name, what) }
    };
    match i.args.as_slice() {
        [Given::Int(0..=15)] => {}
        [Given::Int(0..=15), ..] => return Err(other(1)),
        _ => return Err(other(0)),
    }
    if i.guard.is_some() {
        return Err(cannot(&i.name, "runs under a guard, so that a thread of its block may not reach it"));
    }
    let Some(split) = apart.and_then(|split| instruction(records, split)) else { return Ok(()) };
    Err(cannot(&i.name, not_reached(ENDS.contains(&split.bound.form.op), Peers::Block)))
}

/// Half of a barrier of the threads of a cluster, `i` at item `at`, as [`clustered`] says which: an arrival,
/// `barrier.cluster.arrive`, that a wait follows at once, or the wait, `barrier.cluster.wait`, right after an arrival,
/// each of `.release` and `.acquire` or of no word of its order, so that the two are one barrier, at the wait; with no
/// guard, and that every thread of the cluster reaches as often, which `apart` says what keeps from.
fn cluster_barrier(
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    (at, i): (usize, &Step),
    wait: bool,
    apart: Option<usize>,
) -> Result<(), Fault> {
    if i.bound.words().any(|w| w == "relaxed") {
        let what = "has `.relaxed`, which orders nothing kernite counts on: a barrier of a cluster that it proves safe \
                    has `.release` and `.acquire`, or no word of its order";
        return Err(cannot(&i.name, what));
    }
    if i.guard.is_some() {
        return Err(cannot(&i.name, "runs under a guard, so that a thread of its cluster may not reach it"));
    }
    // The item of the instruction next to it, after it or before it, past remarks but no label.
    let body = &traced.program.body;
    let beside = |after: bool| {
        let mut places: Box<dyn Iterator<Item = usize>> =
            if after { Box::new(at + 1..body.len()) } else { Box::new((0..at).rev()) };
        places
            .find_map(|j| match body.get(j) {
                Some(Item::Note(_)) => None,
                Some(Item::Inst(_)) => Some(Some(j)),
                _ => Some(None),
            })
            .flatten()
    };
    let half = |j: Option<usize>| j.and_then(|j| instruction(records, j)).and_then(|s| clustered(&s.name));
    if !wait && half(beside(true)) != Some(true) {
        let what = "has no wait right after it, `barrier.cluster.wait`, with which kernite proves safe an arrival at a \
                    barrier of its cluster";
        return Err(cannot(&i.name, what));
    }
    if wait && half(beside(false)) != Some(false) {
        let what = "has no arrival right before it, `barrier.cluster.arrive`, with which kernite proves safe a wait at \
                    a barrier of its cluster";
        return Err(cannot(&i.name, what));
    }
    let Some(split) = apart.and_then(|split| instruction(records, split)) else { return Ok(()) };
    Err(cannot(&i.name, not_reached(ENDS.contains(&split.bound.form.op), Peers::Cluster)))
}

/// An instruction at which the threads of a warp work together, `i`, which the threads of a warp may not run as often
/// where `apart` says what parts them: one that takes every lane of the warp, `0xffffffff` where it takes a mask of
/// them, and that every thread of its warp reaches, as often, in turn.
fn together(records: &BTreeMap<usize, Record>, i: &Step, apart: Option<usize>) -> Result<(), Fault> {
    if let Some(at) = i.bound.form.operands.iter().position(|spec| spec.lanes)
        && !matches!(i.args.get(at), Some(Given::Int(-1 | 0xffff_ffff)))
    {
        let some = "takes a mask of lanes that may leave out a thread of its warp, where kernite proves safe one of all \
                    32, `0xffffffff`";
        return Err(Fault { arg: Some(at), ..cannot(&i.name, some) });
    }
    if i.guard.is_some() {
        return Err(cannot(&i.name, "runs under a guard, so that a thread of its warp may not reach it"));
    }
    let Some(split) = apart.and_then(|split| instruction(records, split)) else { return Ok(()) };
    Err(cannot(&i.name, not_reached(ENDS.contains(&split.bound.form.op), Peers::Warp)))
}

/// The rows of a matrix that `ldmatrix` or `stmatrix`, `i` at item `at`, loads or stores as the threads of a warp
/// together, each held as a thread's own: of `.m8n8` of `.b16`, 16 bytes of shared memory at the address the thread
/// gives. A thread whose row `.x1` or `.x2` leaves out gives an address too, which is held as the rest are.
fn rows(
    proof: &Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    at: usize,
    i: &Step,
) -> Result<Rows, Fault> {
    if !(i.bound.has("m8n8") && i.bound.has("b16")) {
        let shape = "moves the rows of a matrix of another shape than `.m8n8` of `.b16`, which kernite does not follow";
        return Err(cannot(&i.name, shape));
    }
    if i.bound.spaces().first() != Some(&Space::Shared) {
        return Err(cannot(&i.name, "reaches memory by a generic address, which may be global or local memory"));
    }
    shared(proof, numbers, traced, memory, (at, i), (16, false), (i.bound.form.op == "stmatrix", false))
}

/// A load, a store or an atomic, `i` at item `at`: each of its checks is an error at the instruction, or a condition on
/// the launch. One of shared memory is also an access that no other may race with, and one of a pointer of `atomics`,
/// whose memory atomics alone reach, an atomic. What it reaches says no guard.
fn access(
    proof: &mut Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    atomics: &BTreeSet<usize>,
    (at, i): (usize, &Step),
) -> Result<Reached, Fault> {
    let name = &i.name;
    if i.bound.has("shared::cluster") {
        return remote(proof, numbers, traced, memory, (at, i)).map(|(rows, rank)| Reached::Remote { rows, rank });
    }
    let (strong, op) = (atomic(i), i.bound.form.op);
    if let Some(w) = i.bound.words().find(|w| !plain(w) && *w != "nc" && !(strong && atomic_word(w))) {
        let what = if strong { "an atomic that kernite proves safe" } else { "a plain load or store" };
        return Err(cannot(name, &format!("has `.{w}`, which {what} has not")));
    }
    let write = matches!(op, "st" | "atom" | "red");
    match i.bound.spaces().first().copied().unwrap_or(Space::Generic) {
        Space::Global if strong && i.bound.words().any(|w| matches!(w, "cta" | "cluster")) => {
            let scope = "is atomic among the threads of its block or cluster alone, where threads of other blocks reach \
                         global memory too: an atomic kernite proves safe is of `.gpu` or `.sys`";
            return Err(cannot(name, scope));
        }
        Space::Global => {}
        Space::Shared => {
            let (name, reach, size, align) =
                shared(proof, numbers, traced, memory, (at, i), (i128::from(i.reach), false), (write, strong))?;
            return Ok(Reached::Shared { name, reach, size, align });
        }
        Space::Generic => {
            let any = "reaches memory by a generic address, which may be shared or local memory as well as global";
            return Err(cannot(name, any));
        }
        s => return Err(cannot(name, &format!("reaches {} memory, which no pointer of a kernel is to", s.noun()))),
    }
    let Some((arg, m)) = i.memory() else {
        return Err(cannot(name, "reaches memory at no address"));
    };
    // From here on, the address is what is at fault.
    let here = |what: &str| Fault { arg: Some(arg), ..cannot(name, what) };
    let lost = || here("reaches memory at an address that kernite cannot follow to a pointer of the kernel's");
    let known = traced.before(at).ok_or_else(lost)?;
    let (pointer, a) = known.address(m).map_err(|_| lost())?;
    let Some(&Pointer { name: ref parameter, bytes: target, writable }) =
        numbers.pointers.get(&pointer).filter(|p| p.bytes > 0)
    else {
        return Err(lost());
    };
    let said = format!("`{name}` of `{parameter}`");
    if write && !writable {
        return Err(here("writes through a `*const` pointer, memory lent to be read"));
    }
    // The non-coherent cache may keep what was there before the kernel wrote it: it reads memory that no thread writes.
    if i.bound.has("nc") && writable {
        return Err(here(
            "reads through the non-coherent cache, `.nc`, memory the kernel may write: a `*mut` pointer's",
        ));
    }
    let bytes = i128::from(i.reach);
    // PTX takes a vector as one access for each of its scalars, and each scalar is one access, which must be one whole
    // element: one of fewer bytes reaches part of an element and one of more reaches more than one, and the host may
    // store each element whole, by its atomics, while the kernel runs, and a race of two sizes is outside PTX's memory
    // model.
    let scalar = i128::from(i.bound.scalar().unwrap_or(i.reach));
    if scalar < target {
        let what = format!("reaches part of an element, {scalar} of the {target} bytes of what its pointer is to");
        return Err(here(&what));
    }
    if scalar > target {
        let what = format!("reaches {scalar} bytes by one access, more than the {target} of what its pointer is to");
        return Err(here(&what));
    }
    if a.terms().any(|(_, c)| c.checked_rem(bytes) != Some(0)) {
        let what = format!("reaches an address that is not a multiple of {bytes} bytes from its pointer");
        return Err(here(&what));
    }
    proof.inside(&mut numbers.conditions, pointer, target, &a, bytes).map_err(here)?;
    // Memory that atomics reach, each thread at any element, is reached by atomics alone, so that no two threads
    // reach one element but by two atomics, which PTX orders.
    let shared_by_atomics = writable && atomics.contains(&pointer);
    if shared_by_atomics && !strong {
        return Err(here(&format!(
            "{} memory that atomics reach too, which another thread's atomic may write at once",
            if write { "writes" } else { "reads" }
        )));
    }
    if writable && !shared_by_atomics {
        proof.apart(&mut numbers.conditions, pointer, &a, bytes, write).map_err(here)?;
    }
    // The memory of a pointer is at a multiple of the bytes of what it points to, as Rust lays it out, and no more: an
    // access that moves more is at a multiple of them if the launch says the memory is.
    if bytes > target {
        numbers.conditions.align(pointer, i.reach);
    }
    let atomic = shared_by_atomics;
    let lent = Lent { name: said, at, guard: None, pointer, offset: a, bytes, need: bytes, write, atomic };
    Ok(Reached::Global(lent))
}

/// A copy of global memory to shared memory, `cp.async`, `i` at item `at`: a read of whole elements of memory lent to
/// be read, inside it at a multiple of the bytes it copies, as a load is, and a write of as many bytes inside a
/// variable of shared memory at a multiple of them, as a store is, which is in flight until its thread waits for it.
/// What it reads says no guard.
fn copy(
    proof: &mut Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    (at, i): (usize, &Step),
) -> Result<(Lent, Rows), Fault> {
    let name = &i.name;
    let copied =
        |w: &str| matches!(w, "async" | "ca" | "cg" | "shared" | "shared::cta" | "global") || w.starts_with("L2::");
    if let Some(w) = i.bound.words().find(|w| !copied(w)) {
        return Err(cannot(name, &format!("has `.{w}`, which a copy that kernite proves safe has not")));
    }
    let Some(&Given::Int(bytes)) = i.args.get(2) else {
        return Err(cannot(name, "copies a number of bytes that kernite does not know"));
    };
    let Some((arg, m)) = i.args.iter().enumerate().skip(1).find_map(|(at, a)| match a {
        Given::Mem(m) => Some((at, m)),
        _ => None,
    }) else {
        return Err(cannot(name, "copies from no address"));
    };
    let here = |what: &str| Fault { arg: Some(arg), ..cannot(name, what) };
    let lost = || here("copies from an address that kernite cannot follow to a pointer of the kernel's");
    let known = traced.before(at).ok_or_else(lost)?;
    let (pointer, a) = known.address(m).map_err(|_| lost())?;
    let Some(&Pointer { name: ref parameter, bytes: target, writable }) =
        numbers.pointers.get(&pointer).filter(|p| p.bytes > 0)
    else {
        return Err(lost());
    };
    // The copy reads after it starts, at any time until its thread waits for it: memory that no thread writes.
    if writable {
        return Err(here(
            "copies from memory the kernel may write, a `*mut` pointer's, at a time kernite does not know",
        ));
    }
    if bytes % target != 0 {
        let what = format!("copies part of an element, {bytes} bytes of what its pointer is to, of {target}");
        return Err(here(&what));
    }
    if a.terms().any(|(_, c)| c.checked_rem(bytes) != Some(0)) {
        return Err(here(&format!("copies from an address that is not a multiple of {bytes} bytes from its pointer")));
    }
    proof.inside(&mut numbers.conditions, pointer, target, &a, bytes).map_err(here)?;
    if bytes > target {
        numbers.conditions.align(pointer, u64::try_from(bytes).unwrap_or(u64::MAX));
    }
    let said = format!("`{name}` of `{parameter}`");
    let lent =
        Lent { name: said, at, guard: None, pointer, offset: a, bytes, need: bytes, write: false, atomic: false };
    let rows = shared(proof, numbers, traced, memory, (at, i), (bytes, false), (true, false))?;
    Ok((lent, rows))
}

/// A copy in bulk of shared memory to global memory, `cp.async.bulk.global.shared::cta.bulk_group`, `i` at item `at`: a
/// write of whole elements of memory lent to be written, inside it at a multiple of 16 bytes from its pointer, which
/// the launch holds at a multiple of 16, apart from what other threads reach, as a store is; and a read of as many
/// bytes inside a variable of shared memory at a multiple of 16, as a load is, which is in flight until its thread
/// waits for it. What it writes says no guard.
fn store(
    proof: &mut Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    (at, i): (usize, &Step),
) -> Result<(Lent, Rows), Fault> {
    let name = &i.name;
    let Some(&Given::Int(bytes)) = i.args.get(2) else {
        return Err(Fault { arg: Some(2), ..cannot(name, "takes a number that kernite does not know") });
    };
    // Its form takes a multiple of 16 bytes alone, and each element is of 8 bytes at most: so of whole elements.
    if bytes <= 0 {
        return Err(Fault { arg: Some(2), ..cannot(name, "copies no bytes") });
    }
    let here = |what: &str| Fault { arg: Some(0), ..cannot(name, what) };
    let lost = || here("copies to an address that kernite cannot follow to a pointer of the kernel's");
    let Some(Given::Mem(m)) = i.args.first() else { return Err(lost()) };
    let known = traced.before(at).ok_or_else(lost)?;
    let (pointer, a) = known.address(m).map_err(|_| lost())?;
    let Some(&Pointer { name: ref parameter, bytes: target, writable }) =
        numbers.pointers.get(&pointer).filter(|p| p.bytes > 0)
    else {
        return Err(lost());
    };
    if !writable {
        return Err(here("writes through a `*const` pointer, memory lent to be read"));
    }
    if a.terms().any(|(_, c)| c.checked_rem(16) != Some(0)) {
        return Err(here("copies to an address that is not a multiple of 16 bytes from its pointer"));
    }
    proof.inside(&mut numbers.conditions, pointer, target, &a, bytes).map_err(here)?;
    proof.apart(&mut numbers.conditions, pointer, &a, bytes, true).map_err(here)?;
    if target < 16 {
        numbers.conditions.align(pointer, 16);
    }
    let said = format!("`{name}` of `{parameter}`");
    let lent = Lent { name: said, at, guard: None, pointer, offset: a, bytes, need: 16, write: true, atomic: false };
    let rows = shared(proof, numbers, traced, memory, (at, i), (bytes, true), (false, false))?;
    Ok((lent, rows))
}

/// The bytes of `array`, a variable of a block's shared memory: a number known now, or the launch's.
fn bytes_of(array: &Memory) -> Poly {
    array.bytes.map_or_else(|| launch(Quantity::Shared), |bytes| Poly::int(bytes.into()))
}

/// An instruction of an mbarrier's, `i` at item `at`, that does what `kind` says, as [`bulk`] says it: with the words
/// that kernite proves it safe with, of an mbarrier at a constant place of a variable of shared memory, setting one up
/// for one arrival, waiting for its first phase, and of a copy, reading whole elements of memory lent to be read, as a
/// load does, at a multiple of 16 bytes, and writing as many bytes inside a variable of shared memory, at a constant
/// multiple of 16 bytes from its start.
fn mbarrier(
    proof: &mut Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    (at, i): (usize, &Step),
    kind: Bulking,
) -> Result<Found, Fault> {
    let name = &i.name;
    let words: &[&str] = match kind {
        Bulking::Inits => &["init", "shared", "shared::cta", "b64"],
        Bulking::Fences(_) => &["proxy", "async", "shared::cta", "mbarrier_init", "release", "cluster"],
        Bulking::Arrives => &["arrive", "expect_tx", "release", "cta", "shared", "shared::cta", "b64"],
        Bulking::Copies => &["async", "bulk", "shared::cta", "global", "mbarrier::complete_tx::bytes"],
        Bulking::Cancels => &["try_cancel", "async", "shared::cta", "mbarrier::complete_tx::bytes", "b128"],
        Bulking::Waits => &["try_wait", "parity", "acquire", "cta", "shared", "shared::cta", "b64"],
    };
    if let Some(w) = i.bound.words().find(|w| !words.contains(w)) {
        return Err(cannot(name, &format!("has `.{w}`, which one that kernite proves safe has not")));
    }
    let known = |arg| match i.args.get(arg) {
        Some(&Given::Int(n)) => Ok(n),
        _ => Err(Fault { arg: Some(arg), ..cannot(name, "takes a number that kernite does not know") }),
    };
    // The variable of shared memory an address operand is in, a constant number of bytes from its start, and its size.
    let place = |arg: usize, what: &str| {
        let lost = || Fault { arg: Some(arg), ..cannot(name, what) };
        let Some(Given::Mem(m)) = i.args.get(arg) else { return Err(lost()) };
        let (j, a) = traced.before(at).and_then(|known| known.variable(m)).ok_or_else(lost)?;
        let array = memory.get(j).filter(|array| array.space == Space::Shared).ok_or_else(lost)?;
        Ok((j, a.constant().ok_or_else(lost)?, bytes_of(array), i128::from(array.align)))
    };
    let mut barrier = |arg: usize| {
        let (j, offset, size, align) =
            place(arg, "reaches an mbarrier at an address that is no constant place of a variable of the kernel's")?;
        if offset < 0 || offset % 8 != 0 || align < 8 || !numbers.conditions.room(&size, offset + 8) {
            let what = "reaches an mbarrier outside its variable, or at an address that is no multiple of 8 bytes";
            return Err(Fault { arg: Some(arg), ..cannot(name, what) });
        }
        Ok((j, offset))
    };
    match kind {
        Bulking::Inits => {
            let key = barrier(0)?;
            match known(1)? {
                1 => Ok(Found::Inits(key)),
                _ => Err(Fault { arg: Some(1), ..cannot(name, "sets up an mbarrier for more arrivals than one") }),
            }
        }
        Bulking::Arrives => Ok(Found::Arrives(barrier(1)?, known(2)?)),
        Bulking::Waits => match known(2)? {
            parity @ (0 | 1) => Ok(Found::Waits(barrier(1)?, parity as u32)),
            n => Err(Fault {
                arg: Some(2),
                ..cannot(name, &format!("waits for parity {n} of its mbarrier, of 0 and 1"))
            }),
        },
        Bulking::Fences(proxy) => Ok(Found::Fences(proxy)),
        // The answer is 16 bytes, which it writes to shared memory at a multiple of 16 bytes, as a copy does.
        Bulking::Cancels => {
            let key = barrier(1)?;
            let to = "writes its answer to an address that is no constant place of a variable of the kernel's shared \
                      memory";
            let (array, offset, size, align) = place(0, to)?;
            if offset < 0 || offset % 16 != 0 || align < 16 || !numbers.conditions.room(&size, offset + 16) {
                let what = "writes its answer outside its variable, or at an address that is no multiple of 16 bytes";
                return Err(Fault { arg: Some(0), ..cannot(name, what) });
            }
            Ok(Found::Copies(key, None, Bulk { place: 0, array, offset, bytes: 16, size, align }))
        }
        Bulking::Copies => {
            let key = barrier(3)?;
            let bytes = known(2)?;
            // Its form takes a multiple of 16 bytes alone.
            if bytes <= 0 {
                return Err(Fault { arg: Some(2), ..cannot(name, "copies no bytes") });
            }
            let to = "copies to an address that is no constant place of a variable of the kernel's shared memory";
            let (array, offset, size, align) = place(0, to)?;
            if offset < 0 || offset % 16 != 0 || align < 16 || !numbers.conditions.room(&size, offset + bytes) {
                let what = "copies to bytes outside its variable, or at an address that is no multiple of 16 bytes";
                return Err(Fault { arg: Some(0), ..cannot(name, what) });
            }
            let here = |what: &str| Fault { arg: Some(1), ..cannot(name, what) };
            let lost = || here("copies from an address that kernite cannot follow to a pointer of the kernel's");
            let Some(Given::Mem(m)) = i.args.get(1) else { return Err(lost()) };
            let known = traced.before(at).ok_or_else(lost)?;
            let (pointer, a) = known.address(m).map_err(|_| lost())?;
            let Some(&Pointer { name: ref parameter, bytes: target, writable }) =
                numbers.pointers.get(&pointer).filter(|p| p.bytes > 0)
            else {
                return Err(lost());
            };
            // The copy reads after it starts, at any time until its mbarrier completes: memory that no thread writes.
            if writable {
                return Err(here(
                    "copies from memory the kernel may write, a `*mut` pointer's, at a time kernite does not know",
                ));
            }
            // Each element is of 8 bytes at most, so a multiple of 16 bytes is of whole elements.
            if a.terms().any(|(_, c)| c.checked_rem(16) != Some(0)) {
                return Err(here("copies from an address that is not a multiple of 16 bytes from its pointer"));
            }
            proof.inside(&mut numbers.conditions, pointer, target, &a, bytes).map_err(here)?;
            if target < 16 {
                numbers.conditions.align(pointer, 16);
            }
            let said = format!("`{name}` of `{parameter}`");
            let lent =
                Lent { name: said, at, guard: None, pointer, offset: a, bytes, need: 16, write: false, atomic: false };
            Ok(Found::Copies(key, Some(Box::new(lent)), Bulk { place: 0, array, offset, bytes, size, align }))
        }
    }
}

/// The places of the fences for the async proxy, `fence.proxy.async`, among `bulks`.
fn proxies(bulks: &BTreeMap<usize, (Found, usize)>) -> Vec<usize> {
    bulks.values().filter_map(|(found, place)| matches!(found, Found::Fences(true)).then_some(*place)).collect()
}

/// That the mbarriers of the kernel are safe, as the items of `bulks` reach them, each at its place in `certificate`,
/// whose blocks have one thread along the axes that `single` says: or the item where one is not, and why. Each is set
/// up by one instruction, for one arrival, which one instruction makes, expecting the bytes that the copies that complete
/// at it copy; the first thread of a block alone runs those, each at most once on its way, and fences what set it up
/// before a barrier that comes before each of the others and each wait for it; a wait that sees it complete comes
/// before each access of the shared memory that its copies write, on every way, and before a thread ends; a fence of
/// the async proxy, by which a copy writes, and then a barrier come after each such access before another round is
/// armed; and no instruction but an mbarrier's reaches its memory, nor do two copies write one byte, nor a copy of
/// `cp.async` the memory that they do.
fn mbarriers(
    certificate: &mut Certificate,
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    bulks: &BTreeMap<usize, (Found, usize)>,
    (single, apart): ([bool; 3], &[Option<usize>]),
) -> Result<(), (usize, Fault)> {
    if bulks.is_empty() {
        return Ok(());
    }
    let refuse =
        |at: usize, arg: Option<usize>, what: &str| (at, Fault { arg, ..cannot(named(records, traced, at), what) });
    let fences: Vec<usize> =
        bulks.values().filter_map(|(found, place)| matches!(found, Found::Fences(_)).then_some(*place)).collect();
    let proxies = proxies(bulks);
    let ends: Vec<usize> =
        (0..traced.program.body.len()).filter(|&at| ends(records, traced, at)).map(|at| 2 * at).collect();
    let barriers: BTreeSet<usize> = records
        .keys()
        .filter(|&&at| instruction(records, at).is_some_and(|s| passes(&s.name)))
        .map(|&at| 2 * at)
        .collect();
    let mut all: BTreeMap<Key, Mbarrier> = BTreeMap::new();
    let mut items: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
    for (&at, (found, place)) in bulks {
        let key = match found {
            Found::Inits(key) | Found::Arrives(key, _) | Found::Copies(key, ..) | Found::Waits(key, _) => *key,
            Found::Fences(_) => continue,
        };
        let m = all.entry(key).or_insert_with(|| Mbarrier {
            array: key.0,
            offset: key.1,
            fences: fences.clone(),
            proxies: proxies.clone(),
            ends: ends.clone(),
            ..Mbarrier::default()
        });
        items.entry(key).or_default().push(at);
        match found {
            Found::Inits(_) if !m.inits.is_empty() => {
                return Err(refuse(at, None, "sets up an mbarrier that another instruction sets up as well"));
            }
            Found::Inits(_) => m.inits.push(*place),
            Found::Arrives(_, bytes) => m.arrives.push(Arrival { place: *place, bytes: *bytes }),
            Found::Copies(_, _, bulk) => m.copies.push(Bulk { place: *place, ..bulk.clone() }),
            Found::Waits(..) => m.waits.push(*place),
            Found::Fences(_) => {}
        }
    }
    // The ways a thread takes once a wait saw a round of its mbarrier complete: out of a jump whose guard holds what
    // the wait gave, which it takes where the wait saw it, and goes on past where it did not. Each by its wait's item.
    let mut waited: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (&at, record) in records {
        let Record::Inst { step, .. } = record else { continue };
        let Some((p, negated)) = step.guard.filter(|_| step.bound.form.op == "bra") else { continue };
        let Some((set, _)) = traced.before(at).and_then(|known| known.own(p.id)) else { continue };
        let Some((Found::Waits(key, parity), _)) = bulks.get(&set) else { continue };
        let Some(m) = all.get_mut(key) else { continue };
        let on = 2 * at + 2;
        let way = match negated {
            true => certificate.ways_out(2 * at).find(|&w| w == on),
            false => certificate.ways_out(2 * at).find(|&w| w != on),
        };
        if let Some(w) = way {
            m.completes.push((2 * at, w, *parity));
            waited.insert((2 * at, w), set);
        }
    }
    let mut flowed = vec![];
    let mut arrays: BTreeSet<usize> = BTreeSet::new();
    for (key, m) in all {
        let first = items.get(&key).and_then(|at| at.first().copied()).unwrap_or_default();
        let at = |place: usize| place / 2;
        if m.inits.is_empty() {
            return Err(refuse(first, None, "reaches an mbarrier that no instruction sets up, `mbarrier.init`"));
        }
        if m.arrives.is_empty() && (!m.copies.is_empty() || !m.waits.is_empty()) {
            let what = "reaches an mbarrier that no instruction arrives at, `mbarrier.arrive.expect_tx`";
            let use_ = m.copies.iter().map(|c| c.place).chain(m.waits.iter().copied()).min().unwrap_or_default();
            return Err(refuse(at(use_), None, what));
        }
        if let Some(c) = m.copies.get(64) {
            return Err(refuse(at(c.place), None, "copies to an mbarrier that 64 copies complete at"));
        }
        let armed: Vec<usize> = m.arrives.iter().map(|a| a.place).chain(m.copies.iter().map(|c| c.place)).collect();
        for &place in m.inits.iter().chain(&armed) {
            let mut proof = Proof::default();
            proof.facts = certificate.held(place).to_vec();
            if !proof.first(single) {
                let what = "may run on another thread than the first of its block, of index 0 along each axis, which \
                            alone sets up an mbarrier, arrives at it and copies";
                return Err(refuse(at(place), None, what));
            }
        }
        let (f, stuck) = certificate.flowed(&m, &barriers);
        for &place in &m.inits {
            if f.later.get(&place).is_some_and(|later| later.contains(&place)) {
                return Err(refuse(at(place), None, "may run again on a thread's way, round a loop"));
            }
        }
        // An mbarrier of rounds: every thread of the block comes to each arrival and copy as often, in turn, and to the
        // way on from each wait that saw a round complete, which no other way comes to. The first thread runs each
        // arrival and copy where it comes to it: the compares that keep a thread to the first, facts of its index
        // alone, say on the way past it what the first does not hold, as its certificate shows.
        if !f.single {
            for &place in &armed {
                let split = apart.get(at(place)).copied().flatten().and_then(|s| instruction(records, s));
                if let Some(split) = split {
                    let what = not_reached(ENDS.contains(&split.bound.form.op), Peers::Block);
                    return Err(refuse(at(place), None, what));
                }
            }
            for &(u, w, _) in &m.completes {
                let what = if apart.get(at(w)).copied().flatten().is_some() {
                    PARTED
                } else if certificate.ways_in(w).any(|v| !m.completes.iter().any(|&(a, b, _)| (a, b) == (v, w))) {
                    JOINED
                } else {
                    continue;
                };
                return Err(refuse(waited.get(&(u, w)).copied().unwrap_or(u / 2), None, what));
            }
        }
        let uses = armed.iter().chain(&m.waits).copied();
        if let Some(place) = uses.filter(|p| !f.ready.contains(p)).min() {
            let what = "reaches an mbarrier on a way where no barrier comes after the first thread of its block sets \
                        it up, `mbarrier.init`, and fences, `fence.proxy.async.shared::cta`";
            return Err(refuse(at(place), None, what));
        }
        if let Some(fault) = stuck.iter().map(|s| self::stuck(records, traced, &m, &f, &waited, s)).min_by_key(|f| f.0)
        {
            return Err(fault);
        }
        if let Some(&place) =
            f.flight.iter().find(|&&p| m.ends.contains(&p) || certificate.ways_out(p).next().is_none())
        {
            let what = "ends its thread with a bulk copy, `cp.async.bulk`, in flight: a wait that sees its mbarrier \
                        complete comes before";
            return Err(refuse(at(place), None, what));
        }
        arrays.insert(m.array);
        flowed.push((m, f));
    }
    // No access but an mbarrier's reaches its memory, and no two copies write one byte: of one mbarrier, those of one
    // round, which a wait sees complete together.
    if let Some((place, _)) = certificate.shared_places().filter(|(_, a)| arrays.contains(a)).min() {
        let what = "reaches the memory of an mbarrier, which the instructions of an mbarrier alone may reach";
        let arg = instruction(records, place / 2).and_then(Step::memory).map(|(arg, _)| arg);
        return Err(refuse(place / 2, arg, what));
    }
    let copies: Vec<(usize, usize, &Bulk)> = flowed
        .iter()
        .enumerate()
        .flat_map(|(k, (m, _))| m.copies.iter().enumerate().map(move |(i, c)| (k, i, c)))
        .collect();
    // A copy of `cp.async` writes until its thread waits for it, past a fence and a barrier.
    let plain = |place: usize| {
        instruction(records, place / 2).is_some_and(|s| copying(&s.name) == Some((Copying::Starts, false)))
    };
    if let Some((place, _)) = certificate
        .shared_places()
        .filter(|&(p, array)| plain(p) && copies.iter().any(|(.., c)| c.array == array))
        .min()
    {
        let what = "copies to shared memory that a bulk copy writes as well, which kernite does not follow";
        return Err(refuse(place / 2, Some(0), what));
    }
    for (n, &(k, i, c)) in copies.iter().enumerate() {
        if arrays.contains(&c.array) {
            let what = "copies to the memory of an mbarrier, which the instructions of an mbarrier alone may reach";
            return Err(refuse(c.place / 2, Some(0), what));
        }
        let together = |j: usize| {
            flowed.get(k).is_some_and(|(m, f)| {
                m.completes.iter().any(|(u, ..)| {
                    f.rounds.get(u).into_iter().flatten().any(|r| match r.stage {
                        Stage::Armed { issued, .. } => issued >> i & 1 == 1 && issued >> j & 1 == 1,
                        _ => false,
                    })
                })
            })
        };
        let meets = |&&(l, j, d): &&(usize, usize, &Bulk)| {
            d.array == c.array
                && d.offset < c.offset + c.bytes
                && c.offset < d.offset + d.bytes
                && (l != k || together(j))
        };
        if copies.iter().take(n).any(|d| meets(&d)) {
            return Err(refuse(c.place / 2, Some(0), "copies to bytes of shared memory that another bulk copy writes"));
        }
    }
    certificate.mbarriers(flowed);
    Ok(())
}

/// That the asks to cancel a launch at the places of `cancels`, each with the variable it writes its answer to, are
/// safe, as [`Certificate::cancels`] checks: PTX leaves another ask undefined once one failed, and an ask of the index
/// of the block whose launch one canceled where it did not. A jump on whether an ask canceled one, of what a load of
/// its answer gave, takes the way where it did, and the asks of the index are of what such a load gave.
fn asked(
    certificate: &mut Certificate,
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    cancels: &[(usize, usize)],
) -> Result<(), (usize, Fault)> {
    // The item of the load that a number is what it gave of, whole.
    let loaded = |p: &Poly| match p.terms().collect::<Vec<_>>().as_slice() {
        [([Term::Opaque { at, .. }], 1)] => {
            instruction(records, *at).is_some_and(|s| s.bound.form.op == "ld").then_some(*at)
        }
        _ => None,
    };
    let mut jumps = vec![];
    let mut ctaids = vec![];
    for &at in records.keys() {
        let Some(step) = instruction(records, at) else { continue };
        if step.bound.form.op == "bra"
            && let Some((p, negated)) = step.guard
            && let Some(Val::Of(answer)) = compared(records, traced, at, p)
            && let Some(load) = loaded(&answer)
        {
            jumps.push((at, !negated, load));
        }
        if first_ctaid(&step.name) {
            let answer = step.args.get(1).zip(traced.before(at)).and_then(|(a, known)| known.val(a));
            let load = match answer {
                Some(Val::Num(answer)) => loaded(&answer),
                _ => None,
            };
            ctaids.push((at, load));
        }
    }
    let refuse = |at: usize, what: &str| (at, cannot(named(records, traced, at), what));
    match certificate.cancels(cancels, &jumps, &ctaids) {
        Ok(()) => Ok(()),
        Err(Unasked::Again(place)) => Err(refuse(
            place / 2,
            "may ask to cancel a launch again on a thread's way that took no jump where the answer of the ask before \
             said it canceled one, which PTX leaves undefined once an ask failed",
        )),
        Err(Unasked::Unanswered(at)) => Err(refuse(
            at,
            "asks for the block whose launch an ask canceled on a way from the load of its answer that took no jump \
             where it said the ask canceled one, which PTX leaves undefined",
        )),
    }
}

/// What is wrong with a wait for an mbarrier of rounds whose way on not every thread of the block takes as often.
const PARTED: &str = "goes on, once it sees a round of its mbarrier complete, where not every thread of its block comes \
                      as often";

/// What is wrong with one whose way on another way joins.
const JOINED: &str = "goes on, once it sees a round of its mbarrier complete, to where another way comes as well";

/// Why the rules of the rounds of mbarrier `m`, whose ways [`Certificate::flowed`] found to be `f`, refuse the way
/// `stuck`, at the item of the instruction it is of, as [`mbarriers`] says: `waited` gives the wait of each way on
/// from one that saw a round complete.
fn stuck(
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    m: &Mbarrier,
    f: &Flowed,
    waited: &BTreeMap<(usize, usize), usize>,
    stuck: &Stuck,
) -> (usize, Fault) {
    let refuse =
        |at: usize, arg: Option<usize>, what: &str| (at, Fault { arg, ..cannot(named(records, traced, at), what) });
    let again = |at: usize, stage: Stage| {
        let what = match stage {
            Stage::Seen { passed: false, .. } => {
                "arms its mbarrier for another round on a way where no barrier comes after the wait that saw the last \
                 complete"
            }
            Stage::Seen { .. } => {
                "arms its mbarrier for another round on a way where a thread reaches what its copies write with no \
                 fence, `fence.proxy.async.shared::cta`, and then a barrier after it"
            }
            _ => "arrives at its mbarrier again before a wait saw its round complete",
        };
        refuse(at, None, what)
    };
    let Stuck { from, to, round, event } = *stuck;
    let arrival = |i: usize| m.arrives.get(i).copied().unwrap_or(Arrival { place: from, bytes: 0 });
    let copy = |i: usize| m.copies.get(i).map_or(from, |c| c.place) / 2;
    match (event, round.stage) {
        (Event::Arrives(i), stage) => again(arrival(i).place / 2, stage),
        (Event::Copies(i), Stage::Armed { .. }) => refuse(copy(i), None, "copies twice in one round of its mbarrier"),
        (Event::Copies(i), stage) => again(copy(i), stage),
        (Event::Completes(parity), Stage::Armed { arrival: Some(a), issued }) => {
            let wait = waited.get(&(from, to)).copied().unwrap_or(from / 2);
            let rounds = f.rounds.get(&from).into_iter().flatten();
            let copied: i128 =
                m.copies.iter().enumerate().filter(|&(i, _)| issued >> i & 1 == 1).map(|(_, c)| c.bytes).sum();
            let Arrival { place, bytes } = arrival(a);
            if bytes != copied {
                let what =
                    format!("expects {bytes} bytes of the copies that complete at its mbarrier, which copy {copied}");
                refuse(place / 2, Some(2), &what)
            } else if rounds.map(|r| r.odd).collect::<BTreeSet<bool>>().len() == 2 {
                let what = "waits for a round of its mbarrier that may be of parity 0 or 1, as an odd or an even number \
                            of its arrivals came before on a thread's way";
                refuse(wait, Some(2), what)
            } else {
                let what = format!(
                    "waits for parity {parity} of its mbarrier, where the round it waits for is of parity {}",
                    1 - parity
                );
                refuse(wait, Some(2), &what)
            }
        }
        (Event::Completes(_), Stage::Armed { arrival: None, .. } | Stage::Fresh) => {
            let wait = waited.get(&(from, to)).copied().unwrap_or(from / 2);
            let what = "waits for a round of its mbarrier on a way where no arrival comes before it in the round, \
                        `mbarrier.arrive.expect_tx`";
            refuse(wait, None, what)
        }
        (Event::Completes(_), _) => {
            let wait = waited.get(&(from, to)).copied().unwrap_or(from / 2);
            refuse(wait, None, "waits again for a round of its mbarrier that a wait saw complete")
        }
        (Event::Reaches | Event::Barrier | Event::Fences, _) => {
            let what = "reaches shared memory that a bulk copy writes, `cp.async.bulk`, on a way where no wait that saw \
                        its mbarrier complete comes before it";
            let arg = instruction(records, from / 2).and_then(Step::memory).map(|(arg, _)| arg);
            refuse(from / 2, arg, what)
        }
    }
}

/// That the copies in bulk of shared memory to global memory, `stores`, each by its item with its place, the pointer
/// whose memory it writes and the variable it reads, are safe, as `certificate` has them, with the fences among the
/// items of `bulks`: or the item where one is not, and why. Each writes the memory of its pointer alone, at most once
/// on a thread's way, and reads a variable that no copy writes, of those `written`; and after each write of the
/// variable, on every way, a fence of the async proxy of its thread's comes before each barrier and the copy.
fn stored(
    certificate: &mut Certificate,
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    stores: &BTreeMap<usize, (usize, usize, usize)>,
    bulks: &BTreeMap<usize, (Found, usize)>,
    written: &BTreeSet<usize>,
) -> Result<(), (usize, Fault)> {
    let refuse =
        |at: usize, arg: Option<usize>, what: &str| (at, Fault { arg, ..cannot(named(records, traced, at), what) });
    let fences = proxies(bulks);
    let barriers: Vec<usize> = records
        .keys()
        .filter(|&&at| instruction(records, at).is_some_and(|s| passes(&s.name)))
        .map(|&at| 2 * at)
        .collect();
    let mut all = vec![];
    for (&at, &(place, pointer, array)) in stores {
        if written.contains(&array) {
            let what = "copies from shared memory that a copy writes as well, which kernite does not follow";
            return Err(refuse(at, Some(1), what));
        }
        if let Some((other, _)) = certificate.global_places().find(|&(p, q)| q == pointer && p != place) {
            let what = "reaches memory that a bulk copy, `cp.async.bulk`, writes, which that copy alone may reach";
            let arg = instruction(records, other / 2).and_then(Step::memory).map(|(arg, _)| arg);
            return Err(refuse(other / 2, arg, what));
        }
        let later = certificate.later(|u, _| u == place, |_, _| false);
        if later.contains(&place) {
            return Err(refuse(at, None, "may run again on a thread's way, round a loop"));
        }
        let writes: BTreeSet<usize> =
            certificate.shared_writes().filter(|&(_, a)| a == array).map(|(p, _)| p).collect();
        let unfenced = certificate.later(|u, _| writes.contains(&u), |u, _| fences.contains(&u));
        if unfenced.contains(&place) || barriers.iter().any(|b| unfenced.contains(b)) {
            let what = "copies from shared memory that a thread may write with no fence of its own after the write, \
                        `fence.proxy.async.shared::cta`, before a barrier or this copy";
            return Err(refuse(at, Some(1), what));
        }
        all.push(Store { place, pointer, array, later, fences: fences.clone(), unfenced });
    }
    certificate.stores(all);
    Ok(())
}

/// The loads of another block's shared memory, `remote` by their items, each with its place and the variable it reads,
/// of a kernel whose barriers of the cluster wait at the items `waits`, and whose threads of a cluster may not all run
/// the items that `apart` says as often: on every way to each, a barrier of the cluster comes before it, so that each
/// block of the cluster has started; and on every way from it to the end of its thread, one comes after it, so that
/// none has ended; no thread of the cluster writes what it reads between the same barriers of the cluster, and no copy
/// writes it, as `written` says of each variable. The certificate gets the barriers and, for each load, the places
/// after it on some way with no barrier of the cluster between.
fn loads(
    certificate: &mut Certificate,
    records: &BTreeMap<usize, Record>,
    traced: &Traced,
    remote: &BTreeMap<usize, (usize, usize)>,
    (waits, apart): (Vec<usize>, &[Option<usize>]),
    written: &BTreeSet<usize>,
) -> Result<(), (usize, Fault)> {
    if remote.is_empty() {
        certificate.cluster(waits, apart, &BTreeMap::new());
        return Ok(());
    }
    let barriers: BTreeSet<usize> = waits.iter().map(|at| 2 * at).collect();
    let since = certificate.since(&barriers);
    let phases = |place: usize| since.get(&place).cloned().unwrap_or_default();
    let writes: Vec<(usize, usize)> = certificate.shared_writes().collect();
    let mut after = BTreeMap::new();
    let mut fault = None;
    for (&at, &(place, array)) in remote {
        let refuse = |what: &str| {
            let arg = instruction(records, at).and_then(Step::memory).map(|(arg, _)| arg);
            (at, Fault { arg, ..cannot(named(records, traced, at), what) })
        };
        let later = certificate.later(|u, _| u == place, |u, _| barriers.contains(&u));
        let ends = |p: &usize| !barriers.contains(p) && certificate.ways_out(*p).next().is_none();
        let what = if phases(place).contains(&None) {
            Some(STARTED)
        } else if [place].iter().chain(&later).any(ends) {
            Some(ENDED)
        } else if writes.iter().any(|&(w, a)| a == array && !phases(place).is_disjoint(&phases(w))) {
            Some(WRITTEN)
        } else if written.contains(&array) {
            Some(COPIED)
        } else {
            None
        };
        if let Some(what) = what {
            fault.get_or_insert_with(|| refuse(what));
        }
        after.insert(place, later);
    }
    certificate.cluster(waits, apart, &after);
    fault.map_or(Ok(()), Err)
}

/// What is wrong with a load of another block's shared memory that no barrier of the cluster comes before on some way.
const STARTED: &str = "reads the shared memory of another block of its cluster on a way where no barrier of the \
                       cluster, `barrier.cluster.arrive` and `barrier.cluster.wait`, comes before it, so that the \
                       block may not have started";

/// What is wrong with one that no barrier of the cluster comes after on some way to the end of its thread.
const ENDED: &str = "reads the shared memory of another block of its cluster on a way where no barrier of the cluster \
                     comes after it before its thread ends, so that the block may have ended";

/// What is wrong with one that a thread of the cluster may write what it reads alongside.
const WRITTEN: &str = "reads the shared memory of another block of its cluster, which a thread of the cluster may \
                       write between the same barriers of the cluster";

/// What is wrong with one of what a copy writes.
const COPIED: &str = "reads the shared memory of another block of its cluster, which a copy writes, `cp.async`, at a \
                      time kernite does not follow";

/// A load, a store or an atomic of the kernel's shared memory, `i` at item `at`, of `bytes` that it writes if `moves.0`,
/// atomically if `moves.1`: whole bytes inside a variable of it, at an address that is a multiple of them. A copy in
/// bulk to global memory reads them at an address that is a multiple of 16, its second operand, as `bulk` says.
fn shared(
    proof: &Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    (at, i): (usize, &Step),
    (bytes, bulk): (i128, bool),
    moves: (bool, bool),
) -> Result<Rows, Fault> {
    let name = &i.name;
    let operand = match bulk {
        true => i.args.get(1).and_then(|a| match a {
            Given::Mem(m) => Some((1, m)),
            _ => None,
        }),
        false => i.memory(),
    };
    let Some((arg, m)) = operand else {
        return Err(cannot(name, "reaches memory at no address"));
    };
    let here = |what: &str| Fault { arg: Some(arg), ..cannot(name, what) };
    let found = traced.before(at).and_then(|known| known.variable(m));
    let Some((j, a, array)) = found.and_then(|(j, a)| Some((j, a, memory.get(j)?))) else {
        return Err(here(
            "reaches shared memory at an address that kernite cannot follow to a variable of the kernel's",
        ));
    };
    let need = if bulk { 16 } else { bytes };
    if i128::from(array.align) < need || a.terms().any(|(_, c)| c.checked_rem(need) != Some(0)) {
        return Err(here(&format!("reaches shared memory at an address that may be no multiple of {need} bytes")));
    }
    let size = bytes_of(array);
    let reach = proof.shared(&mut numbers.conditions, j, &size, &a, bytes, moves).map_err(here)?;
    let name = format!("`{name}` of `{}`", array.name);
    Ok((name, reach, size, array.align.into()))
}

/// A load of the shared memory of a block of the kernel's cluster, `ld.shared::cluster`, `i` at item `at`, at an address
/// that `mapa` gave: inside a variable of the block's at a multiple of the bytes it moves, as a load of the block's own
/// is, of a block whose rank in the cluster is below the blocks of a cluster. What it reaches, and the rank.
fn remote(
    proof: &Proof,
    numbers: &mut Numbers,
    traced: &Traced,
    memory: &[Memory],
    (at, i): (usize, &Step),
) -> Result<(Rows, Poly), Fault> {
    let name = &i.name;
    if i.bound.form.op != "ld" || atomic(i) {
        let what = "reaches the shared memory of another block of its cluster but by a plain load, \
                    `ld.shared::cluster`, which kernite does not follow";
        return Err(cannot(name, what));
    }
    if let Some(w) = i.bound.words().find(|w| !plain(w) && *w != "shared::cluster") {
        return Err(cannot(name, &format!("has `.{w}`, which a plain load has not")));
    }
    let Some((arg, m)) = i.memory() else {
        return Err(cannot(name, "reaches memory at no address"));
    };
    let here = |what: &str| Fault { arg: Some(arg), ..cannot(name, what) };
    let found = traced.before(at).and_then(|known| known.remote(m));
    let found = found.and_then(|(j, a, rank)| Some((j, a, rank, memory.get(j).filter(|m| m.space == Space::Shared)?)));
    let Some((j, a, rank, array)) = found else {
        return Err(here(
            "reaches the shared memory of the cluster at an address that kernite cannot follow to a variable of the \
             kernel's shared memory, as `mapa` gives it",
        ));
    };
    let bytes = i128::from(i.reach);
    if i128::from(array.align) < bytes || a.terms().any(|(_, c)| c.checked_rem(bytes) != Some(0)) {
        return Err(here(&format!("reaches shared memory at an address that may be no multiple of {bytes} bytes")));
    }
    let size = bytes_of(array);
    let reach = proof.shared(&mut numbers.conditions, j, &size, &a, bytes, (false, false)).map_err(here)?;
    proof.rank(&mut numbers.conditions, &rank).map_err(here)?;
    let name = format!("`{name}` of `{}`", array.name);
    Ok(((name, reach, size, array.align.into()), rank))
}

/// Whether `word` of a load's or a store's name is one that leaves it a plain access: its state space, how many it
/// loads, a type, or how the cache treats it.
fn plain(word: &str) -> bool {
    Ty::parse(word).is_some()
        || word.starts_with("L1::")
        || word.starts_with("L2::")
        || ["weak", "global", "shared", "shared::cta", "v2", "v4", "v8", "ca", "cg", "cs", "lu", "cv", "wb", "wt"]
            .contains(&word)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::forms::forms;

    /// The instructions the proof sorts, each by the list it is in.
    fn sorted() -> Vec<&'static str> {
        let words = |list: &'static str| list.split_whitespace().collect::<Vec<_>>();
        let mut sorted = [
            words(PURE),
            words(WARP),
            words(ATOMIC),
            words(ORDERS),
            words(POLICIES),
            words(GRIDS),
            vec!["ld", "st", "bra"],
            ENDS.to_vec(),
        ]
        .concat();
        sorted.extend(REFUSED.iter().flat_map(|(ops, _)| words(ops)));
        sorted
    }

    /// Every instruction of PTX's, as kernite has them, is sorted, once: followed, or refused for a reason. What is
    /// sorted is PTX's, but for `call` and `grid`, which the language has.
    #[test]
    fn each_instruction_of_the_table_is_sorted_once_and_each_sorted_is_in_the_table() {
        let table: BTreeSet<&str> = forms().iter().map(|f| f.op).collect();
        let sorted = sorted();
        for op in &table {
            let times = sorted.iter().filter(|s| *s == op).count();
            assert_eq!(times, 1, "`{op}` is sorted {times} times");
        }
        let stale: Vec<&&str> =
            sorted.iter().filter(|s| !table.contains(**s) && !["call", "grid"].contains(*s)).collect();
        assert!(stale.is_empty(), "no instruction of PTX's, as kernite has them: {stale:?}");
    }

    #[test]
    fn the_proof_follows_the_instructions_that_use_no_memory_but_a_pointers_and_refuses_the_rest() {
        let followed = ["add", "mad", "setp", "mov", "cvt", "ld", "st", "bra", "ret", "exit", "trap", "shfl", "mma"];
        for op in followed.into_iter().chain(["atom", "red", "membar", "fence", "createpolicy", "griddepcontrol"]) {
            assert_eq!(why_not(op), None, "{op}");
        }
        for op in ["bar", "cp", "tex", "brx", "cvta", "applypriority", "call", "grid", "wmma"] {
            assert!(why_not(op).is_some(), "{op}");
        }
        let refused = refused("bar.arrive", "bar").message;
        let what = "makes threads wait for each other";
        let end = "and kernite cannot prove that this is safe, so a kernel that does is an `unsafe fn`";
        assert_eq!(refused, format!("`bar.arrive` {what}, {end}"));
        for name in ["bar.sync", "bar.cta.sync", "barrier.sync", "barrier.cta.sync.aligned"] {
            assert!(waits(name), "{name}");
        }
        for name in ["bar.arrive", "bar.red.popc.u32", "bar.warp.sync", "barrier.cluster.sync", "barrier.arrive"] {
            assert!(!waits(name), "{name}");
        }
    }
}
