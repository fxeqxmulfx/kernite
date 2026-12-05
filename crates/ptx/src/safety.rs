//! What proves a kernel with no `unsafe` safe, as its instructions are written: each load and store of global memory
//! reaches whole elements, one for each of its scalars, inside its memory at its alignment, no two threads write one
//! address, and none reads what another writes; each of the kernel's shared memory is inside its variable at its
//! alignment, and no two threads of a block reach one byte between the same barriers, one writing; and every thread of
//! a block reaches each `bar.sync(0)`.
//!
//! The proof reads what [`Numbers`] knows of the kernel's variables, the thread's and the launch's numbers and the
//! addresses they make of a pointer parameter or of a variable of shared memory. What it cannot prove at once,
//! because it is about a number the launch gives, it leaves as a condition on the launch, which the host checks before
//! the kernel runs: that the memory has as many elements as the kernel reaches, and that no number wraps. What no
//! launch can mend, or the kernel's instructions are none that it follows, is an error at the instruction.

use kernite_compile::{Atom, Proof, Quantity, launch};
use kernite_lang::{Fault, Mem, Operand as Given};

use crate::forms::Space;
use crate::numbers::{Numbers, Pointer, Poly, Step, Val};
use crate::statics::Memory;
use crate::ty::Ty;
use crate::var::Var;

/// The instructions that work on registers and nothing else, which no thread can use against another.
const PURE: &str = "add sub mul mad clmad mul24 mad24 sad div rem abs neg min max popc clz bfind fns brev bfe bfi \
                    szext bmsk dp4a dp2a addc subc madc testp copysign fma rcp sqrt rsqrt sin cos lg2 ex2 tanh setp \
                    set selp slct and or xor not cnot lop3 shf shl shr vadd vsub vabsdiff vmin vmax vshl vshr vmad \
                    vset vadd2 vsub2 vavrg2 vabsdiff2 vmin2 vmax2 vset2 vadd4 vsub4 vavrg4 vabsdiff4 vmin4 vmax4 \
                    vset4 mov prmt isspacep cvt brkpt nanosleep pmevent";

/// What the instructions that are neither [`PURE`] nor a plain load or store, nor the end of a thread, do, which
/// kernite cannot prove safe; `call` and `grid` are the language's, and no instruction of the table.
const REFUSED: &[(&str, &str)] = &[
    ("bar barrier membar fence mbarrier grid", "makes threads wait for each other, or orders what they write"),
    (
        "shfl vote match activemask redux ldmatrix movmatrix mma wmma",
        "works on the registers of the threads of a warp together",
    ),
    ("atom red cp sured", "reaches memory that other threads reach at once"),
    ("tex tld4 txq istypep suld sust suq", "reaches a texture or a surface"),
    ("bra brx", "jumps"),
    ("call", "calls a function"),
    (
        "cvta ldu prefetch prefetchu applypriority discard createpolicy stacksave stackrestore alloca",
        "reaches memory in a way kernite does not follow",
    ),
];

/// The instructions that end a thread: with a guard, the threads that go on know it did not hold.
const ENDS: [&str; 3] = ["ret", "exit", "trap"];

/// Why the proof does not follow the instruction `op`, `None` for one it does.
fn why_not(op: &str) -> Option<&'static str> {
    let has = |list: &str| list.split_whitespace().any(|o| o == op);
    if matches!(op, "ld" | "st") || ENDS.contains(&op) || has(PURE) {
        return None;
    }
    Some(
        REFUSED.iter().find(|(ops, _)| has(ops)).map_or("is none of the instructions kernite follows", |&(_, why)| why),
    )
}

/// The error for `name`, which does `what`, where it cannot be proved safe: a kernel that does is an `unsafe fn`.
fn cannot(name: &str, what: &str) -> Fault {
    Fault::new(format!(
        "`{name}` {what}, and kernite cannot prove that this is safe, so a kernel that does is an `unsafe fn`"
    ))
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

/// Whether the instruction `name` is a barrier of a block's threads: `bar.sync` or `barrier.sync`, each with `.cta` or
/// not, and the latter with `.aligned` or not.
fn waits(name: &str) -> bool {
    let mut words = name.split('.');
    matches!(words.next(), Some("bar" | "barrier"))
        && name.split('.').any(|w| w == "sync")
        && words.all(|w| matches!(w, "cta" | "sync" | "aligned"))
}

/// Takes in the instruction `i`, before `n` follows it, of a kernel that declares `memory`: an error if it is one the
/// proof does not follow, or reaches what it cannot prove safe, and else the compares it ends threads by.
pub(crate) fn inst(proof: &mut Proof, n: &mut Numbers, memory: &[Memory], i: &Step) -> Result<(), Fault> {
    let op = i.bound.form.op;
    if waits(i.name) {
        return barrier(proof, i);
    }
    if why_not(op).is_some() {
        return Err(refused(i.name, op));
    }
    // The instruction runs only where its guard holds.
    let own = i.guard.and_then(|(p, negated)| n.vals.get(&p.id)?.fact(!negated));
    let facts = proof.facts.len();
    proof.facts.extend(own);
    let done = if matches!(op, "ld" | "st") { access(proof, n, memory, i) } else { Ok(()) };
    proof.facts.truncate(facts);
    done?;
    if let Some((p, negated)) = i.guard
        && ENDS.contains(&op)
    {
        // The threads of a block end together where the guard compares numbers that are the same for each of them.
        let held = n.vals.get(&p.id);
        proof.end(matches!(held, Some(Val::Cmp { left, right, .. }) if same(left) && same(right)));
        // The threads that go on past a guarded end did not meet its guard.
        proof.facts.extend(held.and_then(|v| v.fact(negated)));
    }
    Ok(())
}

/// Whether `p` is the same for each thread of a block.
fn same(p: &Poly) -> bool {
    p.terms().all(|(atoms, _)| !atoms.contains(&Atom::Thread))
}

/// A barrier: `bar.sync(0)`, which every thread of its block reaches.
fn barrier(proof: &mut Proof, i: &Step) -> Result<(), Fault> {
    let other =
        |at| Fault { arg: Some(at), ..cannot(i.name, "waits at another barrier than 0, or for a count of threads") };
    match i.args {
        [Given::Int(0)] => proof.barrier(i.guard.is_some()).map_err(|why| cannot(i.name, why)),
        [Given::Int(0), ..] => Err(other(1)),
        _ => Err(other(0)),
    }
}

/// A load or a store: each of its checks is an error at the instruction, or a condition on the launch.
fn access(proof: &mut Proof, n: &mut Numbers, memory: &[Memory], i: &Step) -> Result<(), Fault> {
    let name = i.name;
    if let Some(w) = i.bound.words().find(|w| !plain(w)) {
        return Err(cannot(name, &format!("has `.{w}`, which a plain load or store has not")));
    }
    match i.bound.spaces().first().copied().unwrap_or(Space::Generic) {
        Space::Global => {}
        Space::Shared => return shared(proof, n, memory, i),
        Space::Generic => {
            let any = "reaches memory by a generic address, which may be shared or local memory as well as global";
            return Err(cannot(name, any));
        }
        s => return Err(cannot(name, &format!("reaches {} memory, which no pointer of a kernel is to", s.noun()))),
    }
    let Some((at, m)) = i.memory() else {
        return Err(cannot(name, "reaches memory at no address"));
    };
    // From here on, the address is what is at fault.
    let here = |what: &str| Fault { arg: Some(at), ..cannot(name, what) };
    let lost = || here("reaches memory at an address that kernite cannot follow to a pointer of the kernel's");
    let (pointer, a) = n.address(m).map_err(|_| lost())?;
    let Some(&Pointer { bytes: target, writable, .. }) = n.pointers.get(&pointer).filter(|p| p.bytes > 0) else {
        return Err(lost());
    };
    let write = i.bound.form.op == "st";
    if write && !writable {
        return Err(here("writes through a `*const` pointer, memory lent to be read"));
    }
    let bytes = i128::from(i.reach);
    // PTX takes a vector as one access for each of its scalars, and each scalar is one access, which must be one
    // whole element: one of fewer bytes reaches part of an element and one of more reaches more than one, and the
    // host may store each element whole, by its atomics, while the kernel runs, and a race of two sizes is outside
    // PTX's memory model.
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
    proof.inside(&mut n.conditions, pointer, target, &a, bytes).map_err(here)?;
    if writable {
        proof.apart(&mut n.conditions, pointer, &a, bytes, write).map_err(here)?;
    }
    // The memory of a pointer is at a multiple of the bytes of what it points to, as Rust lays it out, and no more:
    // an access that moves more is at a multiple of them if the launch says the memory is.
    if bytes > target {
        n.conditions.align(pointer, i.reach);
    }
    Ok(())
}

/// A load or a store of the kernel's shared memory: whole bytes inside a variable of it, at an address that is a
/// multiple of them, which no other thread of the block writes, or reads where it writes, before the next barrier.
fn shared(proof: &mut Proof, n: &mut Numbers, memory: &[Memory], i: &Step) -> Result<(), Fault> {
    let name = i.name;
    let Some((at, m)) = i.memory() else {
        return Err(cannot(name, "reaches memory at no address"));
    };
    let here = |what: &str| Fault { arg: Some(at), ..cannot(name, what) };
    let Some((j, a, array)) = variable(n, m).and_then(|(j, a)| Some((j, a, memory.get(j)?))) else {
        return Err(here(
            "reaches shared memory at an address that kernite cannot follow to a variable of the kernel's",
        ));
    };
    let bytes = i128::from(i.reach);
    if array.align < i.reach || a.terms().any(|(_, c)| c.checked_rem(bytes) != Some(0)) {
        return Err(here(&format!("reaches shared memory at an address that may be no multiple of {bytes} bytes")));
    }
    let size = array.bytes.map_or_else(|| launch(Quantity::Shared), |bytes| Poly::int(bytes.into()));
    let write = i.bound.form.op == "st";
    proof.shared(&mut n.conditions, j, &size, &a, bytes, write).map_err(here)
}

/// The variable of the kernel's, by its place among its memory, that `m` is an address in, and the bytes from where it
/// starts, if kernite follows it to one.
fn variable(n: &Numbers, m: &Mem<Var>) -> Option<(usize, Poly)> {
    let (j, offset) = match m.base.as_ref()? {
        Var::Mem(j) => (*j, Poly::default()),
        Var::Reg { reg, .. } => match n.vals.get(&reg.id)? {
            Val::Declared { memory, offset } => (*memory, offset.clone()),
            _ => return None,
        },
        Var::Part { .. } => return None,
    };
    Some((j, offset.add(&Poly::int(m.disp.into()))?))
}

/// Whether `word` of a load's or a store's name is one that leaves it a plain access: its state space, how many it
/// loads, a type, or how the cache treats it.
fn plain(word: &str) -> bool {
    Ty::parse(word).is_some()
        || word.starts_with("L1::")
        || word.starts_with("L2::")
        || ["weak", "global", "shared", "shared::cta", "v2", "v4", "ca", "cg", "cs", "lu", "cv", "wb", "wt"]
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
        let mut sorted = [words(PURE), vec!["ld", "st"], ENDS.to_vec()].concat();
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
        for op in ["add", "mad", "setp", "mov", "cvt", "ld", "st", "ret", "exit", "trap"] {
            assert_eq!(why_not(op), None, "{op}");
        }
        for op in ["bar", "shfl", "atom", "red", "tex", "bra", "cvta", "call", "grid", "mma"] {
            assert!(why_not(op).is_some(), "{op}");
        }
        let refused = refused("bar.arrive", "bar").message;
        let what = "makes threads wait for each other, or orders what they write";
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
