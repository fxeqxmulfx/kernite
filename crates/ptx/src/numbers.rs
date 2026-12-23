//! The whole numbers a kernel works out, as [`kernite_compile::follow`] follows them through its loops: each variable
//! as a sum of products of the thread's and the launch's numbers and the rounds of its loops, or as an address `offset`
//! bytes from a pointer parameter. What proves a kernel with no `unsafe` safe, and what says what a kernel moves, both
//! read them, so that kernite follows numbers by one code.
//!
//! A kernel is followed along its jumps. What kernite cannot know at once, because the launch gives it, is a condition
//! on the launch, which the host checks before a kernel with no `unsafe` runs: that the memory has as many elements as
//! the kernel reaches, and that no number wraps.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use kernite_compile::{
    Atom, Cmp, Conditions, Followed, Quantity, Term, Vars, WAYS, edges, follow, grid_atom, launch, may_fit, sources,
};
use kernite_core::{Inst, Item, Program, VReg};
use kernite_lang::{Mem, Operand as Given, Span};

use crate::entry::Op;
use crate::forms::{Bound, Space};
use crate::ty::{Kind, Ty};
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

/// The instructions that work on registers and nothing else, which no thread can use against another.
pub(crate) const PURE: &str = "add sub mul mad clmad mul24 mad24 sad div rem abs neg min max popc clz bfind fns brev \
                               bfe bfi szext bmsk dp4a dp2a addc subc madc testp copysign fma rcp sqrt rsqrt sin cos \
                               lg2 ex2 tanh setp set selp slct and or xor not cnot lop3 shf shl shr vadd vsub \
                               vabsdiff vmin vmax vshl vshr vmad vset vadd2 vsub2 vavrg2 vabsdiff2 vmin2 vmax2 vset2 \
                               vadd4 vsub4 vavrg4 vabsdiff4 vmin4 vmax4 vset4 mov prmt isspacep cvt brkpt nanosleep \
                               pmevent activemask mapa";

/// Whether `op` works on registers and nothing else: one of [`PURE`].
pub(crate) fn pure(op: &str) -> bool {
    PURE.split_whitespace().any(|o| o == op)
}

/// Why a number that a thread loads is not worked out, in a kernel with `unsafe`: in one proved safe, it is followed as
/// any number not below 0.
const EACH_LOADS: &str = "what each thread loads from memory";

/// The start of why kernite does not work out an integer that an instruction on registers alone gives, `div` say, in
/// a kernel proved safe, which follows it as it does a loaded one: a register holds some bits, a number not below 0,
/// which a compare bounds as well as any.
const EACH_WORKS: &str = "what each thread works out by ";

/// The vote whose answer is a number, which has a bit of each lane of its warp: each lane has the same.
const BALLOT: &str = "vote.sync.ballot.b32";

/// Whether a kernel proved safe follows a number of its own, not worked out for `why`, as any number not below 0: one
/// that a thread loads, or works out by an instruction that kernite does not follow, and one that two ways to a join
/// leave different. Whichever way a register got its bits, they are a number not below 0, which only a compare bounds;
/// and a number is no address that kernite follows, of a pointer or of a variable of shared memory, so that two ways
/// that leave an address different still leave none. What an instruction under a guard leaves is not followed: a
/// count that guarded adds keep, which no compare bounds, a compare of it may read where no address does.
fn any(why: &str) -> bool {
    why == EACH_LOADS || why == WAYS || why.starts_with(EACH_WORKS)
}

/// Whether the instruction `name` asks of the answer of `clusterlaunchcontrol.try_cancel` the index along an axis of
/// the block whose launch it canceled, which PTX leaves undefined where it canceled none.
pub(crate) fn first_ctaid(name: &str) -> bool {
    name.strip_prefix("clusterlaunchcontrol.query_cancel.get_first_ctaid::")
        .is_some_and(|rest| matches!(rest, "x.b32.b128" | "y.b32.b128" | "z.b32.b128"))
}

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
    /// An address `offset` bytes into the shared memory `memory` of the block of rank `rank` in the cluster, as `mapa`
    /// gives it.
    Remote { memory: usize, offset: Poly, rank: Poly },
    /// What `setp` compared: `left` and `right` are whole numbers.
    Cmp { left: Poly, cmp: Cmp, right: Poly },
    /// A predicate worked out from the number alone, of which kernite knows nothing more: whether the answer of
    /// `clusterlaunchcontrol.try_cancel` says it canceled a launch.
    Of(Poly),
    /// Nothing: where it comes from is none that kernite follows, as the words say, which end what the variable is
    /// worked out from: `a value loaded from memory`.
    Lost(String),
}

impl Val {
    /// Whether it is a number worked out from one loaded from memory that kernite follows, or an address with one.
    fn loaded(&self) -> bool {
        match self {
            Val::Num(p) | Val::Addr { offset: p, .. } | Val::Declared { offset: p, .. } => loaded(p),
            Val::Remote { offset, rank, .. } => loaded(offset) || loaded(rank),
            Val::Of(p) => loaded(p),
            Val::Cmp { .. } | Val::Lost(_) => false,
        }
    }

    /// A number not less than 0 that holds where what `setp` compared holds, if `holds`, and where it does not, if
    /// not.
    pub(crate) fn fact(&self, holds: bool) -> Option<Poly> {
        let Val::Cmp { left, cmp, right } = self else { return None };
        cmp.fact(left, right, holds)
    }

    /// The number that a variable that holds it is followed as: an address as the pointer, or the start of the memory,
    /// and its offset; and of the shared memory of a block of the cluster, its rank times a number that keeps it apart
    /// from the offset. `None` for what is no number.
    fn number(&self) -> Option<Poly> {
        match self {
            Val::Num(p) => Some(p.clone()),
            Val::Addr { pointer, offset } => offset.add(&its(Atom::Pointer(*pointer))),
            Val::Declared { memory, offset } => offset.add(&its(Atom::Declared(*memory))),
            Val::Remote { memory, offset, rank } => {
                offset.add(&its(Atom::Mapped(*memory)))?.add(&rank.mul(&its(Atom::Window))?)
            }
            Val::Cmp { .. } | Val::Of(_) | Val::Lost(_) => None,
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

/// What a kernel's variables hold before each of its instructions.
pub(crate) struct Traced {
    /// The kernel as it was followed: with the writes alone that something asks for.
    pub(crate) program: Program<Op>,
    pub(crate) followed: Followed<Atom>,
    /// Each number that arithmetic works out for a variable that is followed, by the item of the instruction: the
    /// number, which must not wrap, and its bits.
    pub(crate) worked: BTreeMap<usize, (Poly, u32)>,
    /// The numbers of their own that the threads of a block have the same each time they run the instruction that
    /// gives them, [`Term::Opaque`] by its item and its variable, each with the numbers it is worked out from.
    pub(crate) common: BTreeMap<(usize, u32), Vec<Poly>>,
    /// Those of `common` that a vote of a warp answers, or that are worked out from such an answer, which the threads
    /// of a warp have the same, and those of a block may not.
    pub(crate) votes: BTreeSet<(usize, u32)>,
    /// Whether the kernel is one to prove safe.
    proved: bool,
}

impl Traced {
    /// What the variables hold before item `at`, if a way comes to it.
    pub(crate) fn before(&self, at: usize) -> Option<Known<'_>> {
        let vars = self.followed.before.get(at)?.as_ref()?;
        Some(Known { vars, followed: &self.followed, proved: self.proved })
    }
}

/// Follows the kernel `p`, whose instructions are `records`, from the top, where its numbers are as `numbers` has
/// them, along its jumps. In a kernel that is `proved` safe what a thread loads is a number of its own, which may be
/// any not below 0, as the bits of a register are: only a compare bounds it, and no launch can, so that the compares
/// alone keep what is worked out from it from wrapping. In one with `unsafe`, what the threads of a warp load together
/// is a number that the traffic of its memory may count by.
///
/// The inner `Err` is the item of a jump that enters a loop in its middle.
pub(crate) fn trace(
    p: &Program<Op>,
    numbers: &Numbers,
    records: &BTreeMap<usize, Record>,
    (proved, parted): (bool, &BTreeSet<usize>),
) -> Result<Result<Traced, usize>, kernite_compile::Error> {
    let mut program = p.clone();
    // The rest hold nothing that anything asks for, and `follow` keeps what each variable holds before each item.
    let asked = asked(&program, records);
    let read = sources(&program, asked.iter().map(|&(_, var)| var).collect());
    for item in &mut program.body {
        if let Item::Inst(inst) = item {
            for args in [&mut inst.args, &mut inst.implicit] {
                args.retain(|a| a.writes().is_none_or(|v| read.contains(&v.id)));
            }
        }
    }
    let worked = RefCell::new(BTreeMap::new());
    let common = RefCell::new(BTreeMap::new());
    let votes = RefCell::new(BTreeSet::new());
    // The items that work out a number.
    let gives = RefCell::new(BTreeSet::new());
    let followed = follow(&program, numbers.start.clone(), |at, _, vars, followed, var| {
        common.borrow_mut().remove(&(at, var.id));
        votes.borrow_mut().remove(&(at, var.id));
        let why = match records.get(&at) {
            Some(Record::Inst { step, .. }) => {
                let known = Known { vars, followed, proved };
                let found = value(&known, step).filter(|&(r, ..)| r == var.id && step.guard.is_none());
                if let Some((_, v, bits)) = found
                    && let Some(number) = v.number()
                {
                    if let Some(bits) = bits {
                        worked.borrow_mut().insert(at, (number.clone(), bits));
                    }
                    gives.borrow_mut().insert(at);
                    return Ok(number);
                }
                if !proved && step.guard.is_none() && known.alike(step) {
                    // Each load's numbers are its own: what is at an address may change from one load to the next,
                    // and so from one time round a loop to the next.
                    if followed.loops.get(at).is_none_or(Vec::is_empty) {
                        return Ok(its(Atom::Loaded(at, var.id)));
                    }
                    LOADED.into()
                } else {
                    let why = known.why_lost(step);
                    // What the threads of a block have the same, where kernite proves the kernel safe, at an item
                    // that every thread of the block runs as often, which none of `parted` is.
                    let same = proved && step.guard.is_none() && !parted.contains(&at) && any(&why);
                    let from = same.then(|| known.common(step, &common.borrow())).flatten();
                    if let Some(from) = from {
                        let voted = |a: &Term<Atom>| match a {
                            Term::Opaque { at, var } => votes.borrow().contains(&(*at, *var)),
                            _ => false,
                        };
                        let by = from.iter().flat_map(|p| p.terms()).any(|(atoms, _)| atoms.iter().any(voted));
                        if by || step.name == BALLOT {
                            votes.borrow_mut().insert((at, var.id));
                        }
                        common.borrow_mut().insert((at, var.id), from);
                    }
                    why
                }
            }
            Some(Record::Call { .. }) | None => "what a function returns".into(),
        };
        worked.borrow_mut().remove(&at);
        gives.borrow_mut().remove(&at);
        Err(why)
    })?;
    let (mut worked, common, gives) = (worked.into_inner(), common.into_inner(), gives.into_inner());
    let votes = votes.into_inner();
    // A number may wrap where only what kernite does not work out is worked out from it, which is any number.
    let read_on = read_on(&program, asked, &gives);
    worked.retain(|at, _| read_on.contains(at));
    Ok(followed.map(|followed| Traced { program, followed, worked, common, votes, proved }))
}

/// The items among those that work out a number, `gives`, whose numbers the variables that are `asked` hold there, or
/// that these are worked out from.
fn read_on(p: &Program<Op>, asked: BTreeSet<(usize, u32)>, gives: &BTreeSet<usize>) -> BTreeSet<usize> {
    let mut before: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (from, to, _) in edges(p) {
        before.entry(to).or_default().push(from);
    }
    let mut found = BTreeSet::new();
    let (mut seen, mut next) = (asked.clone(), Vec::from_iter(asked));
    while let Some((at, var)) = next.pop() {
        for &from in before.get(&at).into_iter().flatten() {
            let inst = instruction(p, from).filter(|inst| inst.writes().any(|v| v.id == var));
            let held = match inst {
                None => vec![var],
                Some(inst) if gives.contains(&from) => {
                    found.insert(from);
                    inst.reads().map(|v| v.id).collect()
                }
                Some(_) => vec![],
            };
            next.extend(held.into_iter().map(|var| (from, var)).filter(|&asked| seen.insert(asked)));
        }
    }
    found
}

/// Item `at` of the body, where it is an instruction.
fn instruction(p: &Program<Op>, at: usize) -> Option<&Inst<Op, VReg>> {
    match p.body.get(at) {
        Some(Item::Inst(inst)) => Some(inst),
        _ => None,
    }
}

/// The variables whose numbers the kernel asks about, each with the item that does: those of the addresses of its
/// instructions, of what `setp` compares, of its guards and of what its calls are passed.
fn asked(p: &Program<Op>, records: &BTreeMap<usize, Record>) -> BTreeSet<(usize, u32)> {
    let reg = |v: &Var| match v {
        Var::Reg { reg, .. } | Var::Part { reg, .. } => Some(reg.id),
        Var::Mem(_) => None,
    };
    let mut asked = BTreeSet::new();
    for (&at, record) in records {
        let vars: Vec<u32> = match record {
            Record::Inst { step, .. } => {
                let bases = step.args.iter().filter_map(|a| match a {
                    Given::Mem(m) => m.base.as_ref().and_then(reg),
                    _ => None,
                });
                let compared = instruction(p, at).filter(|_| step.bound.form.op == "setp");
                let compared = compared.into_iter().flat_map(Inst::reads).map(|v| v.id);
                bases.chain(step.guard.map(|(p, _)| p.id)).chain(compared).collect()
            }
            Record::Call { passed, .. } => {
                passed.iter().filter_map(|a| if let Given::Var(v) = a { reg(v) } else { None }).collect()
            }
        };
        asked.extend(vars.into_iter().map(|var| (at, var)));
    }
    asked
}

/// What the variables hold before one instruction.
pub(crate) struct Known<'a> {
    vars: &'a Vars<Atom>,
    followed: &'a Followed<Atom>,
    /// Whether the kernel is one to prove safe, which follows what each thread loads.
    proved: bool,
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
        // A number that a thread loaded, or that an instruction on registers alone works out that kernite does not
        // follow, as the bits of a register, is one not below 0: a kernel proved safe follows it as any such, where a
        // compare bounds it.
        let lost = p.terms().flat_map(|(atoms, _)| atoms).find_map(|a| match *a {
            Term::Opaque { at, var } if !self.proved || !any(self.followed.why(at, var)) => Some((at, var)),
            _ => None,
        });
        if let Some((at, var)) = lost {
            return Some(Val::Lost(self.followed.why(at, var).to_string()));
        }
        // Where an address starts is one of its terms, with a factor of 1; and the rank of the block of the cluster
        // whose shared memory it is in, where `mapa` gave it, is what the terms that keep it apart have.
        let start = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Pointer(_) | Atom::Declared(_) | Atom::Mapped(_)));
        let starts: Vec<_> = p.terms().filter(|(atoms, _)| atoms.iter().any(start)).collect();
        let none = || Some(Val::Lost("no address of one pointer".into()));
        let window = Term::Its(Atom::Window);
        if let [([Term::Its(Atom::Mapped(memory))], 1)] = starts.as_slice() {
            let (mut offset, mut rank) = (Poly::default(), Poly::default());
            for (atoms, c) in p.terms().filter(|&(atoms, _)| atoms != [Term::Its(Atom::Mapped(*memory))]) {
                let rest: Vec<Term<Atom>> = atoms.iter().copied().filter(|a| *a != window).collect();
                match atoms.len() - rest.len() {
                    0 => offset = offset.add(&Poly::term(rest, c))?,
                    1 => rank = rank.add(&Poly::term(rest, c))?,
                    _ => return none(),
                }
            }
            return Some(Val::Remote { memory: *memory, offset, rank });
        }
        if p.terms().any(|(atoms, _)| atoms.contains(&window)) {
            return none();
        }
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
    pub(crate) fn val(&self, a: &Given<Var>) -> Option<Val> {
        match a {
            Given::Var(Var::Reg { reg, .. }) => self.held(reg.id),
            Given::Var(Var::Mem(i)) => Some(Val::Declared { memory: *i, offset: Poly::default() }),
            Given::Int(x) if *x >= 0 => Some(Val::Num(Poly::int(*x))),
            Given::Special(s) => Some(Val::Num(its(grid_atom(s)?))),
            _ => None,
        }
    }

    /// Where `m` is, as a pointer parameter and the bytes from where it points, or why it is not followed.
    pub(crate) fn address(&self, m: &Mem<Var>) -> Result<(usize, Poly), String> {
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => self.held(reg.id),
            _ => None,
        };
        match held {
            Some(Val::Addr { pointer, offset }) => offset
                .add(&Poly::int(i128::from(m.disp)))
                .map(|offset| (pointer, offset))
                .ok_or_else(|| "its address is too far from its pointer for kernite to follow".into()),
            Some(Val::Lost(why)) => Err(format!("its address comes from {why}")),
            // A pointer loaded from memory is none of the kernel's.
            Some(Val::Num(p)) if loaded(&p) => Err(format!("its address comes from {LOADED}")),
            _ => Err("its address is not an address of a pointer of the kernel's".into()),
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
            Some(Val::Lost(why)) => Err(format!("its address comes from {why}")),
            _ => Err("its address is not one of shared memory that kernite follows".into()),
        }
    }

    /// The variable of the kernel's, by its place among its memory, that `m` is an address in, of the shared memory of
    /// a block of the cluster, as `mapa` gave it; the bytes from where it starts; and the block's rank in the cluster;
    /// if kernite follows it to one.
    pub(crate) fn remote(&self, m: &Mem<Var>) -> Option<(usize, Poly, Poly)> {
        let Some(Var::Reg { reg, .. }) = m.base.as_ref() else { return None };
        let Val::Remote { memory, offset, rank } = self.held(reg.id)? else { return None };
        Some((memory, offset.add(&Poly::int(m.disp.into()))?, rank))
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

    /// The numbers that what `i` gives is worked out from, if the threads of a block have it the same each time they
    /// run it, as `common` says of the numbers of their own that it is worked out from: a plain load of the block's
    /// shared memory at a place of a variable that is the same for them, its offset there; or an instruction on
    /// registers alone of numbers that they have the same, or one that asks the answer of an ask to cancel a launch for
    /// the block whose launch it canceled, those numbers; or a vote, whose answer the threads of a warp have the same.
    /// Where they run it is for [`crate::safety::Parts::uncommon`]
    /// to check.
    fn common(&self, i: &Step, common: &BTreeMap<(usize, u32), Vec<Poly>>) -> Option<Vec<Poly>> {
        let same = |p: &Poly| {
            p.terms().flat_map(|(atoms, _)| atoms).all(|a| match a {
                Term::Its(a) => matches!(a, Atom::Block(_) | Atom::Launch(_) | Atom::Rank),
                Term::Opaque { at, var } => common.contains_key(&(*at, *var)),
                Term::Round(_) | Term::Rounds(_) => true,
            })
        };
        let op = i.bound.form.op;
        if i.name == BALLOT {
            return Some(vec![]);
        }
        if op == "ld" {
            let ordered = |w: &str| matches!(w, "volatile" | "relaxed" | "acquire" | "mmio" | "shared::cluster");
            if i.bound.spaces().first() != Some(&Space::Shared) || i.bound.words().any(ordered) {
                return None;
            }
            let (_, offset) = self.variable(i.memory()?.1)?;
            return same(&offset).then(|| vec![offset]);
        }
        if !pure(op) && !first_ctaid(&i.name) {
            return None;
        }
        let mut from = vec![];
        for a in i.args.iter().skip(1) {
            match a {
                Given::Var(Var::Reg { .. }) | Given::Special(_) => match self.val(a)? {
                    Val::Num(p) if same(&p) => from.push(p),
                    _ => return None,
                },
                Given::Var(_) | Given::Mem(_) => return None,
                _ => {}
            }
        }
        Some(from)
    }

    /// Whether `i` is a load that the threads of a warp make at one address, which `tid` is no part of, and so load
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
                    if p.terms().any(|(k, _)| k.iter().any(|a| matches!(a, Term::Its(Atom::Thread(_))))) {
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

    /// Why what `i` writes is not followed, as `Val::Lost` says: a guard that may leave a variable as it was, a load,
    /// an operand that is not followed, or the instruction itself.
    fn why_lost(&self, i: &Step) -> String {
        if i.guard.is_some() {
            return "an instruction under a guard".into();
        }
        if matches!(i.bound.form.op, "ld" | "ldu" | "atom") {
            return EACH_LOADS.into();
        }
        let unfollowed = |a: &Given<Var>| match (a, self.val(a)) {
            // Whichever way a predicate chooses, `selp`'s, what it chooses is some bits.
            (Given::Var(Var::Reg { ty, .. }), _) if ty.kind() == Kind::Pred => None,
            (Given::Special(s), None) => Some(format!("`{s}`, which kernite does not follow")),
            (_, Some(Val::Lost(why))) => Some(why),
            (_, Some(held)) if held.loaded() => Some(LOADED.into()),
            _ => None,
        };
        if let Some(why) = i.args.iter().skip(1).find_map(unfollowed) {
            return why;
        }
        let int = |a: &Given<Var>| match a {
            Given::Var(Var::Reg { ty, .. }) => matches!(ty.kind(), Kind::Bit | Kind::Unsigned | Kind::Signed),
            _ => false,
        };
        let asks = first_ctaid(&i.name) || i.name == BALLOT;
        match self.proved && i.args.first().is_some_and(int) && (pure(i.bound.form.op) || asks) {
            true => format!("{EACH_WORKS}`{}`", i.name),
            false => format!("what `{}` works out, which kernite does not follow", i.name),
        }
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
        (["mov", _], [Some(v @ (Val::Num(_) | Val::Addr { .. } | Val::Declared { .. } | Val::Remote { .. }))])
            if bits > 0 =>
        {
            (v.clone(), None)
        }
        (["mapa", "shared::cluster", "u32"], [Some(Val::Declared { memory, offset }), Some(Val::Num(rank))]) => {
            (Val::Remote { memory: *memory, offset: offset.clone(), rank: rank.clone() }, None)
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
        (["clusterlaunchcontrol", "query_cancel", "is_canceled", "pred", "b128"], [Some(Val::Num(p))]) => {
            (Val::Of(p.clone()), None)
        }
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
        (Val::Remote { memory, offset, rank }, Val::Num(n)) => {
            Val::Remote { memory: *memory, offset: with(offset, n)?, rank: rank.clone() }
        }
        (Val::Num(n), Val::Remote { memory, offset, rank }) if !minus => {
            Val::Remote { memory: *memory, offset: offset.add(n)?, rank: rank.clone() }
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
