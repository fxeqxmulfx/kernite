//! The whole numbers a kernel works out, as its instructions come: each variable as a sum of products of the thread's
//! and the launch's numbers, or as an address `offset` bytes from a pointer parameter. What proves a kernel with no
//! `unsafe` safe, and what says what a kernel moves, both read them, so that kernite follows numbers by one code.
//!
//! The kernel is followed straight through, for a kernel with no jump. What it cannot know at once, because the launch
//! gives it, is a condition on the launch, which the host checks before a kernel with no `unsafe` runs: that the memory
//! has as many elements as the kernel reaches, and that no number wraps.

use std::collections::{BTreeMap, BTreeSet};

use kernite_compile::{Atom, Cmp, Conditions, Quantity, launch};
use kernite_core::VReg;
use kernite_lang::{Mem, Operand as Given};

use crate::forms::{Bound, Space};
use crate::ty::Ty;
use crate::var::Var;

/// What a number worked out from one loaded from memory is, where kernite says why it is not followed.
const LOADED: &str = "a value loaded from memory";

/// A whole number, as a sum of products of [`Atom`]s.
pub(crate) type Poly = kernite_compile::Poly<Atom>;

/// Whether `p` holds a number loaded from memory.
pub(crate) fn loaded(p: &Poly) -> bool {
    p.terms().any(|(atoms, _)| atoms.iter().any(|a| matches!(a, Atom::Loaded(_))))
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
    /// What `setp` compared: `left` and `right` are whole numbers.
    Cmp { left: Poly, cmp: Cmp, right: Poly },
    /// Nothing: where it comes from is none that kernite follows, as the words say, which end what the variable is
    /// worked out from: `a value loaded from memory`. `from` is the pointer parameter it is worked out from, if it is
    /// one, by its place among the parameters, so that an address that is lost is still some pointer's.
    Lost { why: String, from: Option<usize> },
}

impl Val {
    /// Whether it is a number worked out from one loaded from memory that kernite follows, or an address with one.
    fn loaded(&self) -> bool {
        matches!(self, Val::Num(p) | Val::Addr { offset: p, .. } | Val::Declared { offset: p, .. } if loaded(p))
    }

    /// A number not less than 0 that holds where what `setp` compared holds, if `holds`, and where it does not, if
    /// not.
    pub(crate) fn fact(&self, holds: bool) -> Option<Poly> {
        let Val::Cmp { left, cmp, right } = self else { return None };
        cmp.fact(left, right, holds)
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
pub(crate) struct Step<'a> {
    pub name: &'a str,
    pub bound: &'a Bound,
    pub args: &'a [Given<Var>],
    pub guard: Option<(VReg, bool)>,
    pub written: Vec<u32>,
    pub reach: u64,
}

impl<'a> Step<'a> {
    /// The operand that is the address of the instruction's load or store, and its place among the operands.
    pub(crate) fn memory(&self) -> Option<(usize, &'a Mem<Var>)> {
        self.args.iter().enumerate().find_map(|(at, a)| match a {
            Given::Mem(m) => Some((at, m)),
            _ => None,
        })
    }
}

/// What is known of a kernel's variables so far.
#[derive(Debug)]
pub(crate) struct Numbers {
    /// What each variable holds, by its place among the kernel's, where it is followed.
    pub(crate) vals: BTreeMap<u32, Val>,
    /// Each pointer parameter, by its place among the parameters.
    pub(crate) pointers: BTreeMap<usize, Pointer>,
    /// What each launch must hold for a kernel with no `unsafe` to be safe, so far.
    pub(crate) conditions: Conditions,
    /// How many numbers loaded from memory are followed so far.
    loads: u32,
}

impl Numbers {
    /// What is known of a kernel that has no instruction yet.
    pub(crate) fn new() -> Numbers {
        Numbers { vals: BTreeMap::new(), pointers: BTreeMap::new(), conditions: Conditions::default(), loads: 0 }
    }

    /// The parameter number `index` of the kernel, `name`, of type `ty` as written, which is in register `reg`, of type
    /// `t`.
    pub(crate) fn param(&mut self, name: &str, reg: VReg, index: usize, ty: &str, t: Ty) {
        let pointer =
            ty.strip_prefix("*const ").map(|to| (to, false)).or_else(|| ty.strip_prefix("*mut ").map(|to| (to, true)));
        if let Some((to, writable)) = pointer {
            let pointer = Pointer { name: name.to_string(), bytes: size(to), writable };
            self.pointers.insert(index, pointer);
            self.vals.insert(reg.id, Val::Addr { pointer: index, offset: Poly::default() });
        } else if matches!(t, Ty::U32 | Ty::U64) {
            self.vals.insert(reg.id, Val::Num(launch(Quantity::Param(index))));
        }
    }

    /// Takes in the instruction `i`: what it makes of the variables. In a kernel that is `proved` safe no load is
    /// followed: no launch can be told what it loads, and a number worked out from it may wrap where the proof would
    /// take it not to.
    pub(crate) fn follow(&mut self, i: &Step, proved: bool) {
        let value = if i.guard.is_none() { self.value(i) } else { None };
        // Before the variables it writes are lost, one of which may hold its address.
        let alike = !proved && i.guard.is_none() && self.alike(i);
        if !i.written.is_empty() {
            let (why, from) = self.why_lost(i);
            self.lose(&i.written, &why, from);
        }
        if let Some((r, v)) = value {
            self.vals.insert(r, v);
        }
        if alike {
            // Each load's numbers are its own: what is at an address may change from one load to the next.
            for &r in &i.written {
                self.vals.insert(r, Val::Num(Poly::atom(Atom::Loaded(self.loads))));
                self.loads += 1;
            }
        }
    }

    /// Whether `i` is a load that the threads of a warp make at one address, which `tid.x` is no part of, and so load
    /// the same: `ld` or `ldu` of global, shared or constant memory, or at a generic address of a pointer's, which is
    /// of global memory. What a thread loads of local memory is its own.
    fn alike(&self, i: &Step) -> bool {
        let Some((_, m)) = i.memory().filter(|_| matches!(i.bound.form.op, "ld" | "ldu")) else { return false };
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => match self.vals.get(&reg.id) {
                Some(held @ (Val::Num(p) | Val::Declared { offset: p, .. } | Val::Addr { offset: p, .. }))
                    if !p.terms().any(|(k, _)| k.contains(&Atom::Thread)) =>
                {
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

    /// Makes the variables `written` hold nothing kernite follows, as `why` says, and worked out from the pointer
    /// `from`, if there is one.
    pub(crate) fn lose(&mut self, written: &[u32], why: &str, from: Option<usize>) {
        for r in written {
            self.vals.insert(*r, Val::Lost { why: why.to_string(), from });
        }
    }

    /// Why what `i` writes is not followed, as `Val::Lost` says, and the pointer it is worked out from, if it is: a
    /// guard that may leave a variable as it was, a load, an operand that is not followed, or the instruction itself.
    fn why_lost(&self, i: &Step) -> (String, Option<usize>) {
        if i.guard.is_some() {
            return ("an instruction under a guard".into(), self.pointer_of(i));
        }
        if matches!(i.bound.form.op, "ld" | "ldu") {
            return ("what each thread loads from memory".into(), None);
        }
        let unfollowed = |a: &Given<Var>| match (a, self.val(a)) {
            (Given::Special(s), None) => Some(format!("`{s}`, which kernite does not follow")),
            (_, Some(Val::Lost { why, .. })) => Some(why),
            (_, Some(held)) if held.loaded() => Some(LOADED.into()),
            _ => None,
        };
        let why = i.args.iter().skip(1).find_map(unfollowed);
        let why = why.unwrap_or_else(|| format!("what `{}` works out, which kernite does not follow", i.name));
        (why, self.pointer_of(i))
    }

    /// The pointer parameter that the operand `a` is, or an address of, or is lost from, if there is one.
    fn pointer_in(&self, a: &Given<Var>) -> Option<usize> {
        match self.val(a) {
            Some(Val::Addr { pointer, .. }) => Some(pointer),
            Some(Val::Lost { from, .. }) => from,
            _ => None,
        }
    }

    /// The pointer parameter that an operand of `i` is, or an address of, or is lost from, if there is one.
    fn pointer_of(&self, i: &Step) -> Option<usize> {
        i.args.iter().skip(1).find_map(|a| self.pointer_in(a))
    }

    /// Each pointer parameter that one of the operands `args` is, or an address of, or is lost from.
    pub(crate) fn pointers_in<'a>(&self, args: impl IntoIterator<Item = &'a Given<Var>>) -> Vec<usize> {
        let found: BTreeSet<usize> = args.into_iter().filter_map(|a| self.pointer_in(a)).collect();
        found.into_iter().collect()
    }

    /// Where `m` is, as a pointer parameter and the bytes from where it points, or why it is not followed, and the
    /// pointer it is worked out from, if that is known.
    pub(crate) fn address(&self, m: &Mem<Var>) -> Result<(usize, Poly), (Option<usize>, String)> {
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => self.vals.get(&reg.id),
            _ => None,
        };
        match held {
            Some(Val::Addr { pointer, offset }) => {
                offset.add(&Poly::int(i128::from(m.disp))).map(|offset| (*pointer, offset)).ok_or_else(|| {
                    (Some(*pointer), "its address is too far from its pointer for kernite to follow".into())
                })
            }
            Some(Val::Lost { why, from }) => Err((*from, format!("its address comes from {why}"))),
            // A pointer loaded from memory is none of the kernel's.
            Some(Val::Num(p)) if loaded(p) => Err((None, format!("its address comes from {LOADED}"))),
            _ => Err((None, "its address is not an address of a pointer of the kernel's".into())),
        }
    }

    /// The bytes from a start that is the same for each thread to the address of shared memory that the variable of `m`
    /// holds, or why it is not followed. The offset written in `m` is the same for each thread, and no part of a step.
    pub(crate) fn shared(&self, m: &Mem<Var>) -> Result<Poly, String> {
        let held = match m.base {
            Some(Var::Reg { reg, .. }) => self.vals.get(&reg.id),
            // Memory by its name.
            _ => return Ok(Poly::default()),
        };
        // A number is an address of shared memory too: the bytes from its start.
        match held {
            Some(Val::Num(offset) | Val::Declared { offset, .. }) => Ok(offset.clone()),
            Some(Val::Lost { why, .. }) => Err(format!("its address comes from {why}")),
            _ => Err("its address is not one of shared memory that kernite follows".into()),
        }
    }

    /// What the variable `a` holds, if it is followed.
    fn val(&self, a: &Given<Var>) -> Option<Val> {
        match a {
            Given::Var(Var::Reg { reg, .. }) => self.vals.get(&reg.id).cloned(),
            Given::Var(Var::Mem(i)) => Some(Val::Declared { memory: *i, offset: Poly::default() }),
            Given::Int(x) if *x >= 0 => Some(Val::Num(Poly::int(*x))),
            Given::Special(s) => {
                let atom = match s.as_str() {
                    "tid.x" => Atom::Thread,
                    "ctaid.x" => Atom::Block,
                    "ntid.x" => Atom::Launch(Quantity::Threads),
                    "nctaid.x" => Atom::Launch(Quantity::Blocks),
                    _ => return None,
                };
                Some(Val::Num(Poly::atom(atom)))
            }
            _ => None,
        }
    }

    /// The register `i` writes whole, and what it holds then, if it is followed: the sums and products of numbers,
    /// `mov`, `cvt` from 32 bits to 64, and the addresses `mad.wide` and `add` make of a pointer and a number.
    fn value(&mut self, i: &Step) -> Option<(u32, Val)> {
        let Some(Given::Var(Var::Reg { reg, .. })) = i.args.first() else { return None };
        let src: Vec<Option<Val>> = i.args.iter().skip(1).map(|a| self.val(a)).collect();
        // A number worked out from one loaded from memory is taken not to wrap, and so its sign is no matter: the
        // signed instructions on it are followed as the unsigned.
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
        let v = match (words.as_slice(), src.as_slice()) {
            (["mov", _], [Some(v @ (Val::Num(_) | Val::Addr { .. } | Val::Declared { .. }))]) if bits > 0 => v.clone(),
            (["add", _], [Some(a), Some(b)]) if bits > 0 => self.sum(a, b, bits, false)?,
            (["sub", _], [Some(a), Some(b)]) if bits > 0 => self.sum(a, b, bits, true)?,
            (["mul", "lo", _], [a, b]) if bits > 0 => self.whole(num(a)?.mul(&num(b)?)?, bits)?,
            (["mul", "wide", "u32"], [a, b]) => self.whole(num(a)?.mul(&num(b)?)?, 64)?,
            (["mad", "lo", _], [a, b, Some(c @ Val::Declared { .. })]) if bits > 0 => {
                self.sum(&Val::Num(num(a)?.mul(&num(b)?)?), c, bits, false)?
            }
            (["mad", "lo", _], [a, b, c]) if bits > 0 => self.whole(num(a)?.mul(&num(b)?)?.add(&num(c)?)?, bits)?,
            (["mad", "wide", "u32"], [a, b, Some(c)]) => self.sum(&Val::Num(num(a)?.mul(&num(b)?)?), c, 64, false)?,
            (["shl", _], [a, Some(Val::Num(k))]) if bits > 0 => {
                let k = u32::try_from(k.constant()?).ok().filter(|&k| k < bits)?;
                self.whole(num(a)?.scale(1 << k)?, bits)?
            }
            (["cvt", "u64", "u32"], [Some(v @ Val::Num(_))]) if !cut => v.clone(),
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
                Val::Cmp { left: num(a)?, cmp, right: num(b)? }
            }
            _ => return None,
        };
        Some((reg.id, v))
    }

    /// The sum or the difference of `a` and `b` in `bits` bits, if it is followed.
    fn sum(&mut self, a: &Val, b: &Val, bits: u32, minus: bool) -> Option<Val> {
        let with = |x: &Poly, y: &Poly| if minus { x.sub(y) } else { x.add(y) };
        match (a, b) {
            (Val::Num(x), Val::Num(y)) => self.whole(with(x, y)?, bits),
            (Val::Addr { pointer, offset }, Val::Num(n)) if bits == 64 => {
                Some(Val::Addr { pointer: *pointer, offset: with(offset, n)? })
            }
            (Val::Num(n), Val::Addr { pointer, offset }) if bits == 64 && !minus => {
                Some(Val::Addr { pointer: *pointer, offset: offset.add(n)? })
            }
            (Val::Declared { memory, offset }, Val::Num(n)) => {
                Some(Val::Declared { memory: *memory, offset: with(offset, n)? })
            }
            (Val::Num(n), Val::Declared { memory, offset }) if !minus => {
                Some(Val::Declared { memory: *memory, offset: offset.add(n)? })
            }
            _ => None,
        }
    }

    /// The whole number `p`, which a result of `bits` bits holds exactly if no thread of a launch wraps it past 0 or
    /// past what the bits hold: a condition on the launch; none if one wraps whatever the launch is.
    fn whole(&mut self, p: Poly, bits: u32) -> Option<Val> {
        self.conditions.whole(&p, bits).then_some(Val::Num(p))
    }
}
