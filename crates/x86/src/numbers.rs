//! The whole number an instruction gives a variable, of those its variables hold, as kernite-compile's
//! [`follow`](kernite_compile::follow) follows them round loops: the listing's report of what memory moves reads them,
//! and so does the proof of a safe kernel of a grid. What each takes as known of memory, its atoms, is its own.

use kernite_compile::{Poly, Term, Vars};
use kernite_core::{Access, Arg, Base, Imm, Inst, Mem, Operand, VReg, Width};

use crate::op::Op;

/// A number of what [`follow`](kernite_compile::follow) follows, whose atoms of a machine's are `A`.
pub(crate) type Number<A> = Poly<Term<A>>;

/// What `inst` gives the variable `v`, from what its variables held, or why kernite does not work it out. `load` is the
/// number that a load of memory gives, if it is one the kernel cannot change, and `address` that of the address of
/// memory that is no register's, a slot's say.
pub(crate) fn value<A: Clone + Ord>(
    inst: &Inst<Op, VReg>,
    vars: &Vars<A>,
    v: VReg,
    load: &impl Fn(&Mem<VReg>) -> Option<A>,
    address: &impl Fn(Base<VReg>) -> Option<A>,
) -> Result<Number<A>, String> {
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
    let of = |a: &Arg<VReg>| read(a, vars, load).ok_or_else(other);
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
        ("lea", [Arg { operand: Operand::Mem(m), .. }]) => Some(sum(m, vars, address).ok_or_else(other)?),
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

/// The number the operand `a` reads, if it is one that is followed: a register's, whole or its low 32 bits, an
/// immediate, or what `load` says of memory.
pub(crate) fn read<A: Clone + Ord>(
    a: &Arg<VReg>,
    vars: &Vars<A>,
    load: &impl Fn(&Mem<VReg>) -> Option<A>,
) -> Option<Number<A>> {
    match a.operand {
        Operand::Reg(r, Width::W32 | Width::W64) => vars.get(&r.id).cloned(),
        Operand::Imm(Imm { value, .. }) => Some(Poly::int(value.into())),
        Operand::Mem(m) => load(&m).map(|a| Poly::atom(Term::Its(a))),
        _ => None,
    }
}

/// The address `m` stands for, from what its variables hold, and from what `address` says of memory that is no
/// register's: `None` if it is a number too big to follow, if `address` says nothing of it, or if a variable of it
/// holds nothing, which a kernel that compiles reads of no variable.
pub(crate) fn sum<A: Clone + Ord>(
    m: &Mem<VReg>,
    vars: &Vars<A>,
    address: &impl Fn(Base<VReg>) -> Option<A>,
) -> Option<Number<A>> {
    let mut at = match m.base {
        Base::None => Poly::default(),
        Base::Reg(r) => vars.get(&r.id)?.clone(),
        base => Poly::atom(Term::Its(address(base)?)),
    };
    if let Some((r, scale)) = m.index {
        at = at.add(&vars.get(&r.id)?.scale(scale.into())?)?;
    }
    at.add(&Poly::int(m.disp.into()))
}
