//! The allocator of `kernite`: from a [`Program`] over variables to an [`Allocated`] kernel over
//! machine registers, what did not fit in them spilled to the stack, with its frame laid out.
//!
//! What it knows of the machine comes through the [`Machine`] and [`Spill`] ports, so it
//! runs the same for any instruction set, and its tests run it on a toy machine with a few
//! registers.
//!
//! [`on_every_path`] says which items of a program every path from its start to its end runs, [`forward`] follows a
//! value over its flow, and [`follow`] the whole numbers its variables hold, through its loops. [`Proof`] proves that a
//! grid's threads keep to their memory, by the compares that [`facts`] finds on every way, and leaves what the launch
//! decides as [`Conditions`]. [`unequal`] says which items the threads of a block, a warp or a cluster may not run as
//! often, and [`races`] which accesses of its shared memory two may make between the same barriers.

mod alloc;
mod allocated;
mod bits;
mod certificate;
mod cfg;
mod error;
mod frame;
mod live;
mod numbers;
mod port;
mod proof;
mod spill;

pub use allocated::{Allocated, Frame};
pub use certificate::{
    Arrival, Bulk, Certificate, Event, Flowed, Lent, Mbarrier, Round, Stage, Store, Stuck, Unasked, integer,
};
pub use cfg::{Pending, Sources, derived, edges, forward, on_every_path, pending, waited};
pub use error::Error;
use kernite_core::{Arg, Inst, Item, PReg, Program};
pub use numbers::{
    ENTERED, Followed, Place, Poly, Strides, TOO_BIG, Term, Vars, WAYS, follow, fraction, gcd, most_read, moved,
    number, rounds, sources, times,
};
pub use port::{Machine, Spill};
pub use proof::{
    Atom, Cmp, Conditions, ENTERS_MIDDLE, Peers, Proof, Quantity, Reach, Requirement, Split, Why, by_warps, cannot,
    copies_meet, facts, grid_atom, launch, may_fit, not_reached, parts, races, unequal, wraps,
};

/// What [`compile`] checks before it allocates, for a machine that allocates its own
/// registers: that control stays inside the body, that every jump has its label, and that
/// every variable but the parameters is written before any path reads it.
pub fn check<Op>(p: &Program<Op>) -> Result<(), Error> {
    live::analyse(p).map(|_| ())
}

/// Allocates `p`'s variables to `m`'s registers, spilling to the stack the ones that do not
/// fit, and lays out its frame.
pub fn compile<Op: Clone + PartialEq>(p: &Program<Op>, m: &(impl Machine + Spill<Op>)) -> Result<Allocated<Op>, Error> {
    let (p, regs) = alloc::allocate(p, m, m)?;
    let reg = |v: kernite_core::VReg| {
        let at = regs.get(v.id as usize).copied().flatten();
        at.ok_or_else(|| Error::NoRegister { var: p.var_name(v).to_string(), vreg: v })
    };
    let body: Vec<Item<Op, PReg>> = p
        .body
        .iter()
        .map(|item| match item {
            Item::Label(l) => Ok(Item::Label(*l)),
            Item::Note(note) => Ok(Item::Note(note.clone())),
            Item::Inst(inst) => Ok(Item::Inst(Inst {
                op: inst.op.clone(),
                args: inst.args.iter().map(|arg| arg.try_map(reg)).collect::<Result<_, _>>()?,
                implicit: inst.implicit.iter().map(|arg| arg.try_map(reg)).collect::<Result<_, _>>()?,
                flow: inst.flow.clone(),
                clobbers: inst.clobbers.clone(),
            })),
        })
        .collect::<Result<_, Error>>()?;
    // The registers the code names, which the frame saves those of that it must: a move left out names none.
    let mut used: Vec<PReg> = body
        .iter()
        .flat_map(|item| match item {
            Item::Inst(inst) => inst.operands().flat_map(Arg::regs).collect(),
            Item::Label(_) | Item::Note(_) => vec![],
        })
        .collect();
    used.sort();
    used.dedup();
    Ok(Allocated {
        name: p.name.clone(),
        signature: p.signature.clone(),
        body,
        frame: frame::layout(&p.slots, &used, m),
        consts: p.consts.clone(),
        funcs: p.funcs.clone(),
        statics: p.statics.clone(),
        assignment: p.regs.iter().cloned().zip(regs).collect(),
    })
}

#[cfg(test)]
mod tests;
