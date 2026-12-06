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

use kernite_compile::{Cmp, edges, forward, integer};
use kernite_core::Access::{ReadWrite, Write};
use kernite_core::{Arg, Base, Class, Flow, Imm, Inst, Item, Mem, Operand, Program, VReg, Width};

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

/// A slice the kernel is given: the variable that holds its length in elements, the bytes of an element, what the
/// slice starts at a multiple of, and whether the kernel may write it.
pub(crate) struct SliceArg {
    pub(crate) var: VReg,
    pub(crate) size: u64,
    pub(crate) align: u64,
    pub(crate) writable: bool,
}

/// No most is known.
const NONE: i128 = i128::MAX;

/// The node of the number zero, which the bounds of a variable on its own are against.
const ZERO: usize = 0;

/// The sum of two bounds, which is none if either is.
fn plus(a: i128, b: i128) -> i128 {
    if a == NONE || b == NONE { NONE } else { a + b }
}

/// What an instruction does to the state, as the nodes of the bounds say it.
enum Effect {
    /// The node is a number known now.
    Set(usize, u64),
    /// `a = b + c`, as numbers that wrap.
    Assign(usize, usize, i128),
    /// `a = b * k`, as numbers that wrap.
    Times(usize, usize, u64),
    /// Each of the nodes is written with a number of any value.
    Forget(Vec<usize>),
    /// `a = b` where the condition holds, which is none for one that says nothing of the flags, and else `a` stays.
    Cmov(Option<Cmp>, usize, usize),
    /// The flags are those of comparing `a` with `b`.
    Compare(usize, usize),
    /// The flags are those of comparing `a` with a number known now.
    CompareWith(usize, u64),
    /// The flags are none that the state follows.
    Clobber,
}

impl Effect {
    /// The effect as `Op` of `Kernite.Registers`.
    fn lean(&self) -> String {
        match *self {
            Effect::Set(a, value) => format!(".set {a} {value}"),
            Effect::Assign(a, b, c) => format!(".copy {a} {b} {}", integer(c)),
            Effect::Times(a, b, k) => format!(".times {a} {b} {k}"),
            Effect::Forget(ref nodes) => format!(".forget {}", list(nodes.iter().map(usize::to_string))),
            Effect::Cmov(rel, a, b) => {
                let rel = rel.map_or_else(|| "none".into(), |rel| format!("(some {})", lean_rel(rel)));
                format!(".cmov {rel} {a} {b}")
            }
            Effect::Compare(a, b) => format!(".compare {a} {b}"),
            Effect::CompareWith(a, value) => format!(".compareWith {a} {value}"),
            Effect::Clobber => ".clobber".into(),
        }
    }
}

/// `items` as a list of Lean's.
fn list(items: impl Iterator<Item = String>) -> String {
    format!("[{}]", items.collect::<Vec<_>>().join(", "))
}

/// `rel` as `Rel` of `Kernite.X86`.
fn lean_rel(rel: Cmp) -> &'static str {
    match rel {
        Cmp::Eq => ".eq",
        Cmp::Ne => ".ne",
        Cmp::Lt => ".lt",
        Cmp::Le => ".le",
        Cmp::Gt => ".gt",
        Cmp::Ge => ".ge",
    }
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

    /// What the compare of `flags` says where `rel` holds, which is none for a condition that says nothing of it.
    fn refine(&mut self, rel: Option<Cmp>) {
        let Flags::Cmp { a, b, k } = self.flags else { return };
        let Some(rel) = rel else { return };
        match rel {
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

    /// The state as `Claim` of `Kernite.Registers`.
    fn lean(&self) -> String {
        if self.dead {
            return "{ dead := true }".into();
        }
        let places = self
            .place
            .iter()
            .enumerate()
            .filter_map(|(a, place)| place.map(|(class, above)| format!("({a}, {class}, {})", integer(above))));
        let classes = 0..self.bound.len();
        let bounds = classes
            .clone()
            .flat_map(|p| classes.clone().filter(move |&q| p != q && self.of(p, q) != NONE).map(move |q| (p, q)));
        let bounds = bounds.map(|(p, q)| format!("({p}, {q}, {})", integer(self.of(p, q))));
        let scaled = self.scaled.iter().map(|(a, (root, m))| format!("({a}, {root}, {m})"));
        let flags = match self.flags {
            Flags::Unknown => "none".into(),
            Flags::Cmp { a, b, k } => format!("some ({a}, {b}, {})", integer(k)),
        };
        let (places, bounds, scaled) = (list(places), list(bounds), list(scaled));
        format!("{{ places := {places}, bounds := {bounds}, scaled := {scaled}, flags := {flags} }}")
    }

    /// Carries out `effect`.
    fn carry(&mut self, effect: &Effect) {
        match *effect {
            Effect::Set(a, value) => self.set(a, value),
            Effect::Assign(a, b, c) => self.assign(a, b, c),
            Effect::Times(a, b, k) => self.times(a, b, k),
            Effect::Forget(ref nodes) => nodes.iter().for_each(|&a| self.forget(a)),
            Effect::Cmov(rel, a, b) => {
                // Where the condition holds `a` is `b`, and where it does not `a` is as it was: what is known of
                // either.
                let (mut moved, mut stayed) = (self.clone(), self.clone());
                moved.refine(rel);
                moved.assign(a, b, 0);
                stayed.refine(rel.map(|rel| !rel));
                *self = moved.join(&stayed);
            }
            Effect::Compare(a, b) => self.flags = Flags::Cmp { a, b, k: 0 },
            Effect::CompareWith(a, value) => self.flags = Flags::Cmp { a, b: ZERO, k: i128::from(value) },
            Effect::Clobber => self.flags = Flags::Unknown,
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

/// What was found at an instruction: what is wrong there, what is known before it, what it does, and each address it
/// reaches with the node of its element's number, if one is kept inside.
type Said<'a> = (Vec<(usize, String)>, State, Vec<Effect>, Vec<(&'a Inside, Option<usize>)>);

/// The kernel's variables as the nodes of the bounds.
struct Bounds {
    /// The node of each variable that has one, by its number: those that [`needed`] says.
    nodes: BTreeMap<u32, usize>,
}

impl Bounds {
    /// The certificate of the kernel `p`, named `name`, as Lean checks it, `Kernite.Registers` of `lean/`: what each
    /// instruction does, each way from one item to the next with what its condition says, what is known at each item,
    /// the slices, and each address with the node that holds its element's number.
    fn certificate(&self, name: &str, p: &Program<Op>, slices: &[SliceArg], said: &[Option<Said>]) -> String {
        // What is known at each item: at a label or a note, what is known at the instruction after it.
        let mut known = vec![None; p.body.len()];
        let mut next = None;
        for ((slot, item), said) in known.iter_mut().zip(&p.body).zip(said).rev() {
            if let Item::Inst(_) = item {
                next = said.as_ref().map(|said| &said.1);
            }
            *slot = next;
        }
        let claims = known.iter().map(|k| k.map_or_else(|| "{ dead := true }".into(), State::lean));
        let ops = said.iter().map(|s| list(s.iter().flat_map(|said| said.2.iter().map(Effect::lean))));
        let ways = edges(p).into_iter().map(|(from, to, jumps)| {
            let rel = match p.body.get(from) {
                Some(Item::Inst(inst)) if matches!(inst.flow, Flow::Branch(_)) => {
                    let cc = inst.op.name().strip_prefix('j').and_then(condition);
                    cc.map(|rel| if jumps { rel } else { !rel })
                }
                _ => None,
            };
            format!("⟨{from}, {to}, {}⟩", rel.map_or_else(|| "none".into(), |rel| format!("some {}", lean_rel(rel))))
        });
        let shapes = slices.iter().map(|s| {
            let len = self.node(s.var).unwrap_or(ZERO);
            format!("⟨{}, {}, {len}, {}⟩", s.size, s.align, s.writable)
        });
        let accesses = said.iter().flatten().flat_map(|said| &said.3).filter_map(|&(o, number)| {
            let slice = slices.iter().position(|s| s.var == o.len)?;
            let index = o.index.map_or(Some(ZERO), |(i, _)| self.node(i))?;
            // Where no way comes, any number is taken.
            let number = number.unwrap_or(index);
            let (scale, count) = (o.size / o.times, o.times);
            let (at, disp, bytes, need, write) = (o.at, o.disp, o.bytes, o.need, o.write);
            Some(format!("⟨{at}, {slice}, {index}, {number}, {count}, {scale}, {disp}, {bytes}, {need}, {write}⟩"))
        });
        format!(
            "import Kernite.Registers\nopen Kernite Kernite.Registers\nset_option maxRecDepth 100000\n\n\
             /- `{name}`, as kernite proved it. -/\n\
             namespace Certified\n\ndef certificate : Certificate := {{\n  gprs := {}\n  entry := 0\n  ops := {}\n  \
             edges := {}\n  claims := {}\n  slices := {}\n  accesses := {}\n}}\n\n\
             /- Where this reports nothing, the checks hold, and `Certificate.proved` and `x86_safe` say that\n\
             then the kernel is safe. Lean's compiler runs them: what it says is trusted as the compiler is, and\n\
             no theorem of Lean's kernel states it. -/\n\
             #eval report certificate\n\nend Certified\n",
            self.nodes.len() + 1,
            list(ops),
            list(ways),
            list(claims),
            list(shapes),
            list(accesses),
        )
    }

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

    /// The node of the number of the element that `o` reaches, if one is kept inside, where the state is `now`: below
    /// the length by what the address reaches. It is the number the index is `o.times` times, and, where `o.times` is
    /// 1, the index itself as well, whatever it is a multiple of.
    fn number(&self, now: &State, o: &Inside) -> Option<usize> {
        let index = o.index.map_or(Some(ZERO), |(i, _)| self.node(i));
        let numbers = [index.and_then(|i| now.root_of(i, o.times)), index.filter(|_| o.times == 1)];
        let len = self.node(o.len)?;
        numbers.into_iter().flatten().find(|&i| now.at(i, len) <= -i128::from(o.reaches))
    }

    /// What the instruction `name` does to the variables, where it is one of those whose result is known of them.
    fn model(&self, name: &str, args: &[Arg<VReg>]) -> Option<Effect> {
        Some(match (name, args) {
            ("mov", [to, from]) => match (self.whole(to), self.whole(from), Self::imm(from)) {
                (Some(a), Some(b), _) => Effect::Assign(a, b, 0),
                (Some(a), None, Some(value)) => Effect::Set(a, value as u64),
                _ => return None,
            },
            // `xor` of a gpr with itself, whole or its low 32 bits, as `zero` is: 0.
            ("xor", [to, from]) if to.operand == from.operand => match to.operand {
                Operand::Reg(a, Width::W64 | Width::W32) => Effect::Set(self.node(a)?, 0),
                _ => return None,
            },
            ("lea", [to, from]) => match (self.whole(to), from.operand) {
                (Some(a), Operand::Mem(Mem { base: Base::Reg(b), index: None, disp, .. })) => {
                    Effect::Assign(a, self.node(b)?, i128::from(disp))
                }
                (Some(a), Operand::Mem(Mem { base: Base::None, index: Some((b, k)), disp: 0, .. })) => {
                    Effect::Times(a, self.node(b)?, u64::from(k))
                }
                _ => return None,
            },
            ("shl", [to, by]) => match (self.whole(to), Self::imm(by)) {
                (Some(a), Some(c @ 0..=63)) => Effect::Times(a, a, 1 << c),
                _ => return None,
            },
            ("imul", [to, from, by]) => match (self.whole(to), self.whole(from), Self::imm(by)) {
                (Some(a), Some(b), Some(c @ 1..)) => Effect::Times(a, b, c as u64),
                _ => return None,
            },
            ("add" | "sub", [to, by]) => match (self.whole(to), Self::imm(by)) {
                (Some(a), Some(c)) => Effect::Assign(a, a, i128::from(c) * if name == "add" { 1 } else { -1 }),
                _ => return None,
            },
            ("inc" | "dec", [to]) => {
                Effect::Assign(self.whole(to)?, self.whole(to)?, if name == "inc" { 1 } else { -1 })
            }
            _ => return None,
        })
    }

    /// What the instruction `inst` does to the state: to the variables, and then to what the flags say.
    fn effects(&self, inst: &Inst<Op, VReg>) -> Vec<Effect> {
        let (name, args) = (inst.op.name(), inst.args.as_slice());
        if let Some(cc) = name.strip_prefix("cmov")
            && let [to, from] = args
            && let (Some(a), Some(b)) = (self.whole(to), self.whole(from))
        {
            return vec![Effect::Cmov(condition(cc), a, b)];
        }
        let variables = self.model(name, args).or_else(|| {
            let written: Vec<_> = inst
                .operands()
                .filter_map(|arg| match (arg.operand, arg.access) {
                    (Operand::Reg(v, _), Write | ReadWrite) => self.node(v),
                    _ => None,
                })
                .collect();
            (!written.is_empty()).then_some(Effect::Forget(written))
        });
        let flags = compared(name, args).map(|(a, b)| match (self.whole(a), b) {
            (Some(a), None) => Effect::CompareWith(a, 0),
            (Some(a), Some(b)) => match (self.whole(b), Self::imm(b)) {
                (Some(b), _) => Effect::Compare(a, b),
                (None, Some(value)) => Effect::CompareWith(a, value as u64),
                _ => Effect::Clobber,
            },
            (None, _) => Effect::Clobber,
        });
        let flags = flags.or_else(|| (!keeps_flags(name)).then_some(Effect::Clobber));
        variables.into_iter().chain(flags).collect()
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
fn needed(p: &Program<Op>, slices: &[SliceArg], inside: &[Inside]) -> BTreeSet<VReg> {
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
    let mut todo: Vec<VReg> = slices.iter().map(|s| s.var).chain(indices).collect();
    let mut needed = BTreeSet::new();
    while let Some(v) = todo.pop() {
        if needed.insert(v) {
            todo.extend(related.get(&v).into_iter().flatten());
        }
    }
    needed
}

/// Proves that the kernel `p`, whose name is `name`, keeps each address of `inside` inside its slice, and writes no
/// slice's length, and gives the certificate of it; or the first it cannot prove: the item of the body, the operand of
/// the instruction it is at, and what is wrong. `slices` are those the kernel is given. A body that is not whole has
/// no certificate: allocating registers says what is wrong with it.
pub(crate) fn prove(
    name: &str,
    p: &Program<Op>,
    slices: &[SliceArg],
    inside: &[Inside],
) -> Result<Option<String>, (usize, usize, String)> {
    let nodes = needed(p, slices, inside).into_iter().zip(1..).map(|(v, node)| (v.id, node)).collect();
    let bounds = Bounds { nodes };
    let mut start = State::new(bounds.nodes.len() + 1);
    for slice in slices {
        if let Some(len) = bounds.node(slice.var) {
            start.limit(len, ZERO, i128::from(isize::MAX.unsigned_abs() as u64 / slice.size));
        }
    }
    let said = forward(
        p,
        start,
        |old: &State, new: &State, back: bool| if back { old.widen(new) } else { old.join(new) },
        |i, inst, now: &mut State| {
            now.close();
            let numbers: Vec<(&Inside, Option<usize>)> =
                inside.iter().filter(|o| o.at == i).map(|o| (o, bounds.number(now, o))).collect();
            let mut wrong: Vec<(usize, String)> = numbers
                .iter()
                .filter(|(_, number)| !now.dead && number.is_none())
                .map(|(o, _)| (o.operand, o.message.clone()))
                .collect();
            // The lengths stay as the kernel was given them.
            for (k, arg) in inst.args.iter().enumerate() {
                if let (Operand::Reg(v, _), Write | ReadWrite) = (arg.operand, arg.access)
                    && let Some(slice) = slices.iter().find(|s| s.var == v)
                {
                    let len = p.var_name(slice.var);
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
            let (known, effects) = (now.clone(), bounds.effects(inst));
            effects.iter().for_each(|effect| now.carry(effect));
            (wrong, known, effects, numbers)
        },
        |inst, taken, state: &mut State| {
            if let Some(cc) = inst.op.name().strip_prefix('j') {
                state.refine(condition(cc).map(|rel| if taken { rel } else { !rel }));
            }
        },
    );
    let Ok(said) = said else { return Ok(None) };
    let first = p.body.iter().enumerate().zip(&said).find_map(|((i, _), said)| {
        let (operand, message) = said.as_ref()?.0.iter().min_by_key(|(operand, _)| *operand)?;
        Some((i, *operand, message.clone()))
    });
    match first {
        Some(first) => Err(first),
        None => Ok(Some(bounds.certificate(name, p, slices, &said))),
    }
}
