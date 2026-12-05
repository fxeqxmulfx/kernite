//! Whether a safe kernel keeps each address it reaches inside the slice it reaches it in.
//!
//! The kernel's gpr variables that the proof needs, each length and each index and the gprs that a copy, a compare or a
//! `lea` relates to them, are followed over its flow, each with how far it may be above each other and above zero:
//! `i - n <= -8` says that `i` is 8 below `n` at least. A compare tells of two variables, on the way a jump goes and
//! on the way it falls through; a copy or an addition of a number known now carries what is known of the variable it
//! changes; any other write forgets the variable. Where ways meet, only what holds on every one is kept, and what
//! changes round a loop is dropped.
//!
//! A variable is a number from 0 to 2^64 - 1, as a gpr holds it, so an addition that may wrap forgets the variable.
//! The bounds are those of numbers that never wrap: a slice is no longer than memory, `isize::MAX` bytes, so an index
//! below its length is far from 2^64.
//!
//! x86 scales an index by 8 at most, so a kernel reaches an element of more bytes by a variable that holds the
//! element's number times a count known now, which `lea`, `shl` and `imul` make of a variable that holds the number.
//! That is no bound of one variable over another, so the state keeps it as it is: `a` is `m` times the number in `b`.
//! An address is inside if the number is, and the count is the one that the address's scale needs: it wraps in no
//! address that is inside, for the index is below the length and the bytes of the slice are no more than `isize::MAX`.

use std::collections::{BTreeMap, BTreeSet};

use kernite_compile::{Cmp, forward};
use kernite_core::Access::{ReadWrite, Write};
use kernite_core::{Arg, Base, Class, Imm, Inst, Item, Mem, Operand, Program, VReg, Width};

use crate::op::Op;

/// An address a kernel reaches in a slice, which it must keep inside it.
#[derive(Clone, Debug)]
pub(crate) struct Inside {
    /// The item of the body that reaches it.
    pub(crate) at: usize,
    /// The operand of the instruction that is the address, counted as the source writes them.
    pub(crate) operand: usize,
    /// The variable that holds the slice's length.
    pub(crate) len: VReg,
    /// The variable that holds the index and what it is scaled by, if the address has one.
    pub(crate) index: Option<(VReg, u8)>,
    /// How many times the element's number the variable holds, where the element has more bytes than x86 scales an
    /// index by: 1 where it holds the number.
    pub(crate) times: u64,
    /// How many elements it reaches, from the index.
    pub(crate) reaches: u64,
    /// What is wrong if it is not kept inside, as the error says it.
    pub(crate) message: String,
    /// The bytes of an element of the slice.
    pub(crate) size: u64,
    /// What the slice's address is a multiple of, and what the address the instruction reaches must be one of.
    pub(crate) align: u64,
    pub(crate) need: u64,
    /// Whether the kernel may write the slice, and whether this instruction does.
    pub(crate) writable: bool,
    pub(crate) write: bool,
    /// Where the address is from the index, times its scale, and how many bytes the instruction reaches there.
    pub(crate) disp: i32,
    pub(crate) bytes: u32,
    /// The instruction.
    pub(crate) name: String,
    /// The variable that holds the slice's address, and its place among the parameters.
    pub(crate) slice: VReg,
    pub(crate) param: usize,
}

/// A slice's length: the variable that holds it, and the most it can be, as long as memory.
pub(crate) struct Length {
    /// The variable.
    pub(crate) var: VReg,
    /// The most elements the slice has.
    pub(crate) most: u64,
}

/// No most is known.
const NONE: i128 = i128::MAX;

/// The node of the number zero, which the bounds of a variable on its own are against.
const ZERO: usize = 0;

/// The sum of two bounds, which is none if either is.
fn plus(a: i128, b: i128) -> i128 {
    if a == NONE || b == NONE { NONE } else { a + b }
}

/// What the flags say: the last compare, if the flags are still its.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flags {
    /// Nothing is known.
    Unknown,
    /// The flags of comparing `a` with `b + k`, as unsigned numbers, `a` and `b` being nodes.
    Cmp { a: usize, b: usize, k: i128 },
}

/// How the condition code `cc`, of a jump or a move, compares the first of two numbers with the second, as unsigned
/// numbers; none for one of the signed or the other flags.
pub(crate) fn condition(cc: &str) -> Option<Cmp> {
    Some(match cc {
        "e" | "z" => Cmp::Eq,
        "ne" | "nz" => Cmp::Ne,
        "b" | "c" | "nae" => Cmp::Lt,
        "ae" | "nb" | "nc" => Cmp::Ge,
        "be" | "na" => Cmp::Le,
        "a" | "nbe" => Cmp::Gt,
        _ => return None,
    })
}

/// The two operands that `name` compares, whose flags a condition reads: `cmp`'s, or `test`'s of one gpr with itself,
/// whose second is 0, as a number known now.
pub(crate) fn compared<'a>(name: &str, args: &'a [Arg<VReg>]) -> Option<(&'a Arg<VReg>, Option<&'a Arg<VReg>>)> {
    match (name, args) {
        ("cmp", [a, b]) => Some((a, Some(b))),
        ("test", [a, b]) if a.operand == b.operand => Some((a, None)),
        _ => None,
    }
}

/// Whether `name` leaves the flags as they were: `mov`, `lea`, the jumps and the moves on a condition.
pub(crate) fn keeps_flags(name: &str) -> bool {
    matches!(name, "mov" | "lea") || name.starts_with('j') || name.starts_with("cmov")
}

/// What is known of the variables at a place of the body. The nodes are zero and the variables. A node is of a class,
/// whose nodes differ from one another by numbers known now, as copies of a number do, or of none, and is then any
/// number from 0 up. The bounds are of the classes, so they take time as the cube of how many numbers differ, and not
/// of how many nodes there are.
#[derive(Clone, Debug)]
struct State {
    /// The class of each node, if it has one, and how far above the class's number the node is.
    place: Vec<Option<(usize, i128)>>,
    /// `bound[p][q]` is the most that the number of class `p` less that of class `q` is, or `NONE`.
    bound: Vec<Vec<i128>>,
    /// What the flags say.
    flags: Flags,
    /// `scaled[a] = (b, m)` says that `a` is `m` times the number that `b` is, for `a` and `b` nodes: what `lea`,
    /// `shl` and `imul` make of a number, and `mov` copies.
    scaled: BTreeMap<usize, (usize, u64)>,
    /// Whether no way of running the kernel comes here: what is known contradicts itself.
    dead: bool,
    /// Whether `bound` has all that follows from it: the bounds kept by [`State::limit`] have, and those that
    /// [`State::widen`] leaves, or [`State::join`] of a state that has not, are closed before they are used.
    closed: bool,
}

impl PartialEq for State {
    fn eq(&self, other: &State) -> bool {
        // Two states may number their classes in other ways, which their meets with themselves do not.
        let numbered = |s: &State| s.meet(s, |bound, _| bound, s.closed);
        self.dead == other.dead
            && (self.dead || {
                let (a, b) = (numbered(self), numbered(other));
                a.place == b.place && a.bound == b.bound && a.flags == b.flags && a.scaled == b.scaled
            })
    }
}

impl State {
    /// A state of `n` nodes, of numbers from 0 up that are all that is known.
    fn new(n: usize) -> State {
        let place = (0..n).map(|a| (a == ZERO).then_some((0, 0))).collect();
        let (flags, scaled) = (Flags::Unknown, BTreeMap::new());
        State { place, bound: vec![vec![0]], flags, scaled, dead: false, closed: true }
    }

    fn placed(&self, a: usize) -> Option<(usize, i128)> {
        self.place.get(a).copied().flatten()
    }

    fn set_place(&mut self, a: usize, place: Option<(usize, i128)>) {
        if let Some(slot) = self.place.get_mut(a) {
            *slot = place;
        }
    }

    /// The most that the number of class `p` less that of class `q` is, or `NONE`.
    fn of(&self, p: usize, q: usize) -> i128 {
        self.bound.get(p).and_then(|row| row.get(q)).copied().unwrap_or(NONE)
    }

    fn put(&mut self, p: usize, q: usize, c: i128) {
        if let Some(slot) = self.bound.get_mut(p).and_then(|row| row.get_mut(q)) {
            *slot = c;
        }
    }

    /// The most that `a - b` is, or `NONE`.
    fn at(&self, a: usize, b: usize) -> i128 {
        match (self.placed(a), self.placed(b)) {
            (Some((p, i)), Some((q, j))) => plus(self.of(p, q), i - j),
            _ if a == b => 0,
            // Nothing bounds a node of no class from above, and each number is as far above it at most as above 0.
            (None, _) => NONE,
            (Some(_), None) => self.at(a, ZERO),
        }
    }

    /// The class of `a`, and how far above its number `a` is: a node of no class is given one of its own.
    fn class(&mut self, a: usize) -> (usize, i128) {
        if let Some(place) = self.placed(a) {
            return place;
        }
        let class = self.bound.len();
        // Zero is always of a class.
        let (z, offset) = self.placed(ZERO).unwrap_or_default();
        let above: Vec<i128> = (0..class).map(|x| plus(self.of(x, z), -offset)).collect();
        for (row, above) in self.bound.iter_mut().zip(above) {
            row.push(above);
        }
        let mut row = vec![NONE; class];
        row.push(0);
        self.bound.push(row);
        self.set_place(a, Some((class, 0)));
        (class, 0)
    }

    /// Takes `a` out of its class, and the class away if `a` was all of it.
    fn leave(&mut self, a: usize) {
        let Some((p, _)) = self.placed(a) else { return };
        self.set_place(a, None);
        if self.place.iter().flatten().any(|&(q, _)| q == p) {
            return;
        }
        // The last class takes the number of the one that goes.
        let last = self.bound.len() - 1;
        self.bound.swap_remove(p);
        for row in &mut self.bound {
            row.swap_remove(p);
        }
        for place in self.place.iter_mut().flatten().filter(|place| place.0 == last) {
            place.0 = p;
        }
    }

    /// All that follows from the bounds, as the shortest ways between the classes say.
    fn close(&mut self) {
        if self.closed {
            return;
        }
        let classes = 0..self.bound.len();
        for k in classes.clone() {
            for x in classes.clone() {
                let xk = self.of(x, k);
                if xk == NONE {
                    continue;
                }
                for y in classes.clone() {
                    let by = plus(xk, self.of(k, y));
                    if by < self.of(x, y) {
                        self.put(x, y, by);
                    }
                }
            }
        }
        self.dead |= classes.clone().any(|x| self.of(x, x) < 0);
        self.closed = true;
    }

    /// Says that `a - b <= c`, and all that follows. A bound that no number keeps makes the state dead.
    fn limit(&mut self, a: usize, b: usize, c: i128) {
        if self.dead || c >= self.at(a, b) {
            return;
        }
        if plus(self.at(b, a), c) < 0 {
            self.dead = true;
            return;
        }
        let ((p, i), (q, j)) = (self.class(a), self.class(b));
        let c = c - i + j;
        // The classes that `q` is bounded by, and by how much: no bound said here changes one, as `q - p + c` is 0 or
        // more.
        let after: Vec<(usize, i128)> =
            (0..self.bound.len()).map(|y| (y, self.of(q, y))).filter(|&(_, far)| far != NONE).collect();
        for x in 0..self.bound.len() {
            let xp = plus(self.of(x, p), c);
            if xp == NONE {
                continue;
            }
            for &(y, far) in &after {
                let by = plus(xp, far);
                if by < self.of(x, y) {
                    self.put(x, y, by);
                }
            }
        }
    }

    /// Forgets all of `a`, which is a number of any value, from 0 up.
    fn forget(&mut self, a: usize) {
        self.leave(a);
        self.unflag(a);
        self.unscale(a);
    }

    /// `a` is written with `b + c`, a number from 0 to 2^64 - 1, `b` being another node: it joins the class of `b`.
    fn equal(&mut self, a: usize, b: usize, c: i128) {
        // `a` is 0 or more, so `b` is `-c` or more, which a loop may have dropped.
        self.limit(ZERO, b, c);
        self.forget(a);
        let (q, j) = self.class(b);
        self.set_place(a, Some((q, j + c)));
    }

    /// `a` is written, so it is no multiple of a number, and no number it is the root of is held by a multiple of it.
    fn unscale(&mut self, a: usize) {
        self.scaled.retain(|&x, &mut (root, _)| x != a && root != a);
    }

    /// What `a` is, as a multiple: the number `a` is `m` times, which is `a` itself, once, if `a` is no multiple of
    /// another.
    fn scaled_of(&self, a: usize) -> (usize, u64) {
        self.scaled.get(&a).copied().unwrap_or((a, 1))
    }

    /// The node that `a` is `m` times, if `a` is that.
    fn root_of(&self, a: usize, m: u64) -> Option<usize> {
        match self.scaled_of(a) {
            (root, k) if k == m => Some(root),
            _ => None,
        }
    }

    /// `a = b * k`, as numbers that wrap where they may: `a` is `k` times what `b` is `m` times, if that is known.
    /// `b` may be `a`.
    fn times(&mut self, a: usize, b: usize, k: u64) {
        let (root, m) = self.scaled_of(b);
        self.forget(a);
        if let Some(m) = m.checked_mul(k).filter(|_| root != a) {
            self.scaled.insert(a, (root, m));
        }
    }

    /// The flags say nothing of `a`, which is not what they compared.
    fn unflag(&mut self, a: usize) {
        if matches!(self.flags, Flags::Cmp { a: x, b: y, .. } if x == a || y == a) {
            self.flags = Flags::Unknown;
        }
    }

    /// `a = b + c`, as numbers, where that does not wrap, as a copy, `c` 0, never does; else `a` is a number of any
    /// value. `b` may be `a`.
    fn assign(&mut self, a: usize, b: usize, c: i128) {
        let fits = c == 0 || if c > 0 { self.at(b, ZERO) <= i128::from(u64::MAX) - c } else { self.at(ZERO, b) <= c };
        if !fits || self.dead {
            return self.forget(a);
        }
        if a == b {
            // The same variable, moved by `c`: what is known of it moves as well.
            let (p, i) = self.class(a);
            self.set_place(a, Some((p, i + c)));
            self.unflag(a);
            self.unscale(a);
        } else {
            let (root, m) = self.scaled_of(b);
            self.equal(a, b, c);
            if c == 0 && root != a {
                self.scaled.insert(a, (root, m));
            }
        }
    }

    /// `a = value`, a number known now.
    fn set(&mut self, a: usize, value: u64) {
        self.equal(a, ZERO, i128::from(value));
    }

    /// What the compare of `flags` says on the way a jump `cc` goes, `taken`, or on the way it falls through.
    fn refine(&mut self, cc: &str, taken: bool) {
        let Flags::Cmp { a, b, k } = self.flags else { return };
        let Some(rel) = condition(cc) else { return };
        match if taken { rel } else { !rel } {
            Cmp::Eq => {
                self.limit(a, b, k);
                self.limit(b, a, -k);
            }
            Cmp::Lt => self.limit(a, b, k - 1),
            Cmp::Le => self.limit(a, b, k),
            Cmp::Gt => self.limit(b, a, -k - 1),
            Cmp::Ge => self.limit(b, a, -k),
            // Not equal says more where `a` is known to be on one side of `b + k`, as a count that reaches its end
            // by steps of 1 is.
            Cmp::Ne => {
                if self.at(b, a) <= -k {
                    self.limit(b, a, -k - 1);
                } else if self.at(a, b) <= k {
                    self.limit(a, b, k - 1);
                }
            }
        }
    }

    /// What holds in this state and in `other`: each bound the greater of the two.
    fn join(&self, other: &State) -> State {
        if self.dead {
            return other.clone();
        }
        if other.dead {
            return self.clone();
        }
        State {
            flags: if self.flags == other.flags { self.flags } else { Flags::Unknown },
            ..self.meet(other, i128::max, self.closed && other.closed)
        }
    }

    /// What holds in this state, the one a place had, and in `other`, one more way to it: each bound that `other`
    /// keeps, and none that it does not, so that a bound changes only so many times round a loop.
    fn widen(&self, other: &State) -> State {
        if other.dead {
            return self.clone();
        }
        if self.dead {
            return other.clone();
        }
        State {
            flags: if self.flags == other.flags { self.flags } else { Flags::Unknown },
            ..self.meet(other, |was, is| if is <= was { was } else { NONE }, false)
        }
    }

    /// The state whose bound of two nodes is what `keep` says of this state's and of `other`'s, with the flags of this
    /// one and the multiples that hold in both. Nodes stay in one class where they are in one in both states, as far
    /// apart in each, and the classes are numbered in the order of their first nodes.
    fn meet(&self, other: &State, keep: impl Fn(i128, i128) -> i128, closed: bool) -> State {
        let mut classes = BTreeMap::new();
        // The first node of each class, and how far this state has it above its own class's number.
        let mut firsts: Vec<(usize, i128)> = vec![];
        let place = (0..self.place.len())
            .map(|a| {
                let (here, there) = (self.placed(a), other.placed(a));
                // A node of no class in one of the states, if it is of one in the other, is alone in its class.
                let (key, i) = match (here, there) {
                    (None, None) => return None,
                    (Some((p, i)), Some((q, j))) => ((Ok((p, q)), i - j), i),
                    _ => ((Err(a), 0), 0),
                };
                let class = *classes.entry(key).or_insert_with(|| {
                    firsts.push((a, i));
                    firsts.len() - 1
                });
                Some((class, i - firsts.get(class).map_or(0, |&(_, first)| first)))
            })
            .collect();
        let bound = firsts
            .iter()
            .map(|&(a, _)| firsts.iter().map(|&(b, _)| keep(self.at(a, b), other.at(a, b))).collect())
            .collect();
        let scaled = self.scaled.iter().filter(|&(a, mult)| other.scaled.get(a) == Some(mult));
        let scaled = scaled.map(|(&a, &m)| (a, m)).collect();
        State { place, bound, flags: self.flags, scaled, dead: self.dead, closed }
    }
}

/// The kernel's variables as the nodes of the bounds.
struct Bounds {
    /// The node of each variable that has one, by its number: those that [`needed`] says.
    nodes: BTreeMap<u32, usize>,
}

impl Bounds {
    fn node(&self, v: VReg) -> Option<usize> {
        self.nodes.get(&v.id).copied()
    }

    /// The node of the gpr `a` as the whole register, if it is one.
    fn whole(&self, a: &Arg<VReg>) -> Option<usize> {
        match a.operand {
            Operand::Reg(v, Width::W64) => self.node(v),
            _ => None,
        }
    }

    /// The number `a` is, if it is one known now.
    fn imm(a: &Arg<VReg>) -> Option<i64> {
        match a.operand {
            Operand::Imm(Imm { value, .. }) => Some(value),
            _ => None,
        }
    }

    /// Whether the address `o` is kept inside, where the state is `now`: the element's number is below the length by
    /// what the address reaches. It is the number the index is `o.times` times, and, where `o.times` is 1, the index
    /// itself as well, whatever it is a multiple of.
    fn holds(&self, now: &State, o: &Inside) -> bool {
        let index = o.index.map_or(Some(ZERO), |(i, _)| self.node(i));
        let numbers = [index.and_then(|i| now.root_of(i, o.times)), index.filter(|_| o.times == 1)];
        now.dead
            || self
                .node(o.len)
                .is_some_and(|len| numbers.into_iter().flatten().any(|i| now.at(i, len) <= -i128::from(o.reaches)))
    }

    /// Carries out the instruction `name` on `now`, where it is one of those whose result is known of the variables;
    /// whether it is.
    fn model(&self, name: &str, args: &[Arg<VReg>], now: &mut State) -> bool {
        match (name, args) {
            ("mov", [to, from]) => match (self.whole(to), self.whole(from), Self::imm(from)) {
                (Some(a), Some(b), _) => now.assign(a, b, 0),
                (Some(a), None, Some(value)) => now.set(a, value as u64),
                _ => return false,
            },
            // `xor` of a gpr with itself, whole or its low 32 bits, as `zero` is: 0.
            ("xor", [to, from]) if to.operand == from.operand => match to.operand {
                Operand::Reg(a, Width::W64 | Width::W32) => match self.node(a) {
                    Some(a) => now.set(a, 0),
                    None => return false,
                },
                _ => return false,
            },
            ("lea", [to, from]) => match (self.whole(to), from.operand) {
                (Some(a), Operand::Mem(Mem { base: Base::Reg(b), index: None, disp, .. })) => match self.node(b) {
                    Some(b) => now.assign(a, b, i128::from(disp)),
                    None => return false,
                },
                (Some(a), Operand::Mem(Mem { base: Base::None, index: Some((b, k)), disp: 0, .. })) => {
                    match self.node(b) {
                        Some(b) => now.times(a, b, u64::from(k)),
                        None => return false,
                    }
                }
                _ => return false,
            },
            ("shl", [to, by]) => match (self.whole(to), Self::imm(by)) {
                (Some(a), Some(c @ 0..=63)) => now.times(a, a, 1 << c),
                _ => return false,
            },
            ("imul", [to, from, by]) => match (self.whole(to), self.whole(from), Self::imm(by)) {
                (Some(a), Some(b), Some(c @ 1..)) => now.times(a, b, c as u64),
                _ => return false,
            },
            ("add" | "sub", [to, by]) => match (self.whole(to), Self::imm(by)) {
                (Some(a), Some(c)) => now.assign(a, a, i128::from(c) * if name == "add" { 1 } else { -1 }),
                _ => return false,
            },
            ("inc" | "dec", [to]) => match self.whole(to) {
                Some(a) => now.assign(a, a, if name == "inc" { 1 } else { -1 }),
                None => return false,
            },
            _ => return false,
        }
        true
    }

    /// The state after the instruction `inst`, given the one before it.
    fn apply(&self, inst: &Inst<Op, VReg>, now: &mut State) {
        let (name, args) = (inst.op.name(), inst.args.as_slice());
        if let Some(cc) = name.strip_prefix("cmov")
            && let [to, from] = args
            && let (Some(a), Some(b)) = (self.whole(to), self.whole(from))
        {
            // Where the condition holds `a` is `b`, and where it does not `a` is as it was: what is known of either.
            let (mut moved, mut stayed) = (now.clone(), now.clone());
            moved.refine(cc, true);
            moved.assign(a, b, 0);
            stayed.refine(cc, false);
            *now = moved.join(&stayed);
            return;
        }
        let flags = compared(name, args).map(|(a, b)| match (self.whole(a), b) {
            (Some(a), None) => Flags::Cmp { a, b: ZERO, k: 0 },
            (Some(a), Some(b)) => match (self.whole(b), Self::imm(b)) {
                (Some(b), _) => Flags::Cmp { a, b, k: 0 },
                (None, Some(value)) => Flags::Cmp { a, b: ZERO, k: i128::from(value as u64) },
                _ => Flags::Unknown,
            },
            (None, _) => Flags::Unknown,
        });
        if !self.model(name, args, now) {
            for arg in inst.operands() {
                if let (Operand::Reg(v, _), Write | ReadWrite) = (arg.operand, arg.access)
                    && let Some(a) = self.node(v)
                {
                    now.forget(a);
                }
            }
        }
        match flags {
            Some(flags) => now.flags = flags,
            None if !keeps_flags(name) => now.flags = Flags::Unknown,
            None => {}
        }
    }
}

/// The two gprs, whole, that `inst` relates, if it is a `mov`, a `cmp`, an `imul` or a move on a condition of one to
/// the other, or a `lea` of one at a displacement from the other, or of one times a scale: what the bounds of one say
/// of the other, or the number it is a multiple of.
fn relates(inst: &Inst<Op, VReg>) -> Option<(VReg, VReg)> {
    let name = inst.op.name();
    let [Arg { operand: Operand::Reg(a, Width::W64), .. }, from, ..] = inst.args.as_slice() else { return None };
    let b = match from.operand {
        Operand::Reg(b, Width::W64) if matches!(name, "mov" | "cmp" | "imul") || name.starts_with("cmov") => b,
        Operand::Mem(Mem { base: Base::Reg(b), index: None, .. }) if name == "lea" => b,
        Operand::Mem(Mem { base: Base::None, index: Some((b, _)), .. }) if name == "lea" => b,
        _ => return None,
    };
    (a.class == Class::Gpr && b.class == Class::Gpr).then_some((*a, b))
}

/// The gprs the proof needs a node for: each length and each index, and each gpr that [`relates`] relates to one of
/// them, and so on. A gpr of no node is a number of any value, which costs the proof nothing, however many the kernel
/// has.
fn needed(p: &Program<Op>, lengths: &[Length], inside: &[Inside]) -> BTreeSet<VReg> {
    let mut related: BTreeMap<VReg, Vec<VReg>> = BTreeMap::new();
    for item in &p.body {
        if let Item::Inst(inst) = item
            && let Some((a, b)) = relates(inst)
        {
            related.entry(a).or_default().push(b);
            related.entry(b).or_default().push(a);
        }
    }
    let indices = inside.iter().filter_map(|o| o.index.map(|(i, _)| i));
    let mut todo: Vec<VReg> = lengths.iter().map(|l| l.var).chain(indices).collect();
    let mut needed = BTreeSet::new();
    while let Some(v) = todo.pop() {
        if needed.insert(v) {
            todo.extend(related.get(&v).into_iter().flatten());
        }
    }
    needed
}

/// The first address of `inside` that the kernel `p` does not keep inside its slice, or write of a slice's length, if
/// there is one: the item of the body, the operand of the instruction it is at, and what is wrong. `lengths` are the
/// variables that hold the lengths of the slices the kernel is given. A body that is not whole has none: allocating
/// registers says what is wrong with it.
pub(crate) fn unproven(p: &Program<Op>, lengths: &[Length], inside: &[Inside]) -> Option<(usize, usize, String)> {
    let nodes = needed(p, lengths, inside).into_iter().zip(1..).map(|(v, node)| (v.id, node)).collect();
    let bounds = Bounds { nodes };
    let mut start = State::new(bounds.nodes.len() + 1);
    for length in lengths {
        if let Some(len) = bounds.node(length.var) {
            start.limit(len, ZERO, i128::from(length.most));
        }
    }
    let said = forward(
        p,
        start,
        |old: &State, new: &State, back: bool| if back { old.widen(new) } else { old.join(new) },
        |i, inst, now: &mut State| {
            now.close();
            let mut wrong: Vec<(usize, String)> = inside
                .iter()
                .filter(|o| o.at == i && !bounds.holds(now, o))
                .map(|o| (o.operand, o.message.clone()))
                .collect();
            // The lengths stay as the kernel was given them.
            for (k, arg) in inst.args.iter().enumerate() {
                if let (Operand::Reg(v, _), Write | ReadWrite) = (arg.operand, arg.access)
                    && let Some(length) = lengths.iter().find(|l| l.var == v)
                {
                    let len = p.var_name(length.var);
                    wrong.push((
                        k,
                        format!(
                            "`{len}` is the length of a slice, which kernite keeps as it was given to prove each \
                             address inside the slice, so a kernel that writes it is an `unsafe fn`; `mov(n, {len})` \
                             copies it to a variable `n`, which may change"
                        ),
                    ));
                }
            }
            bounds.apply(inst, now);
            wrong
        },
        |inst, taken, state: &mut State| {
            if let Some(cc) = inst.op.name().strip_prefix('j') {
                state.refine(cc, taken);
            }
        },
    )
    .ok()?;
    p.body.iter().zip(said).enumerate().find_map(|(i, (item, said))| {
        let Item::Inst(_) = item else { return None };
        let (operand, message) = said?.into_iter().min_by_key(|(operand, _)| *operand)?;
        Some((i, operand, message))
    })
}
