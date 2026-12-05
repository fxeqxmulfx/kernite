//! What proves that the threads of a grid keep to the memory they are lent: each access inside it, and no two threads
//! writing one address, nor one reading what another writes; and that the threads of a block keep to its shared memory:
//! each access inside it, no two threads reaching one byte between the same barriers, one writing, and every thread of
//! the block reaching each barrier as often. A machine follows its numbers through its loops with
//! [`follow`](crate::follow), and gives [`Proof`] the address of each access, in bytes from a pointer parameter or from
//! the start of an array of shared memory, and the compares that hold there, those that every way to it passed, which
//! [`facts`] finds. [`unequal`] says which items the threads of a block may not all run as often, where no barrier may
//! be, and [`races`] which accesses of shared memory two of them may make between the same barriers. What cannot be
//! proved at once, because it is about a number the launch gives, is left as [`Conditions`] on the launch, which the
//! host checks before the kernel runs.

use std::collections::{BTreeMap, BTreeSet};

use kernite_core::{Flow, Inst, Program, VReg};

use crate::Error;
use crate::cfg::{forward, parted};
use crate::numbers::{Poly, Term, gcd};

/// A number a launch fixes, which a condition on the launch is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    /// How many threads each block has: the kernel's `ntid.x`.
    Threads,
    /// How many blocks the grid has: the kernel's `nctaid.x`.
    Blocks,
    /// The number that parameter `i` is, as the launch gives it.
    Param(usize),
    /// How many elements the memory has that pointer parameter `i` is lent.
    Len(usize),
    /// How many bytes of shared memory the launch gives each block, beside what the kernel declares.
    Shared,
}

/// What a condition on a launch keeps true of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// No number the kernel works out wraps.
    Fits,
    /// Each element the kernel reaches of the memory of pointer parameter `i` is inside it.
    Inside(usize),
    /// No two threads write one element of the memory of pointer parameter `i`, and none reads one another writes.
    Apart(usize),
    /// Each load and store of the memory of pointer parameter `i` is at a multiple of the bytes it moves, the most of
    /// which is `.1`: the memory is at a multiple of them.
    Aligned(usize, u64),
    /// Each element the kernel reaches of its blocks' shared memory is inside it.
    SharedInside,
}

/// A condition on a launch of a kernel that is no `unsafe fn`, which the host checks before the kernel runs: the sum of
/// its terms is not negative. A term is a factor and the quantities multiplied by it, none for a number alone. One
/// that is `Why::Aligned` has no terms: it says where the memory is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requirement {
    /// The terms: each a factor, and the quantities multiplied by it.
    pub terms: Vec<(i128, Vec<Quantity>)>,
    /// What it keeps true.
    pub why: Why,
}

/// A number the proof reasons about, the same all through a run of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Atom {
    /// The thread's index in its block, `tid.x`: from 0 to one less than the block's threads.
    Thread,
    /// The block's index in its grid, `ctaid.x`: from 0 to one less than the grid's blocks.
    Block,
    /// A number the launch gives, not less than 0, and not less than 1 for a count of threads or of blocks.
    Launch(Quantity),
    /// A number that the threads of a warp loaded together at one address, and so see the same: by the load's item and
    /// the variable it writes. Only a kernel with `unsafe` has one.
    Loaded(usize, u32),
    /// Where the pointer parameter, by its place among the parameters, points: in an address alone.
    Pointer(usize),
    /// Where the memory that the kernel declares, by its place among its memory, starts, the same for each thread: in
    /// an address alone.
    Declared(usize),
}

/// A whole number as [`follow`](crate::follow) gives it: a sum of products of [`Atom`]s and of what its loops add, the
/// rounds of a loop, say.
type Number = Poly<Term<Atom>>;

/// What is wrong with a jump into a loop past its head, which [`follow`](crate::follow) does not follow.
pub const ENTERS_MIDDLE: &str = "enters a loop in its middle, which kernite does not follow";

/// What is wrong with an instruction that `does`, "works out" say, a number that a loop may wrap past what `bits` bits
/// hold, where [`Conditions::fits`] says it may.
pub fn wraps(does: &str, bits: u32) -> String {
    format!("{does} a number that a loop may wrap past what {bits} bits hold")
}

/// The error for `name`, which does `what`, where it cannot be proved safe: a kernel that does is an `unsafe fn`.
pub fn cannot(name: &str, what: &str) -> String {
    format!("`{name}` {what}, and kernite cannot prove that this is safe, so a kernel that does is an `unsafe fn`")
}

/// The number the launch gives, `q`.
pub fn launch(q: Quantity) -> Number {
    Poly::atom(Term::Its(Atom::Launch(q)))
}

/// Whether a product holds a number that a loop gives, or that kernite does not work out, of which a thread may have
/// any.
fn moving(atoms: &[Term<Atom>]) -> bool {
    atoms.iter().any(|a| !matches!(a, Term::Its(_)))
}

/// Whether a product of atoms is not the same for each thread.
fn varies(atoms: &[Term<Atom>]) -> bool {
    moving(atoms) || atoms.iter().any(|a| matches!(a, Term::Its(Atom::Thread | Atom::Block)))
}

/// Whether `p` is not the same for each thread.
fn per_thread(p: &Number) -> bool {
    p.terms().any(|(atoms, _)| varies(atoms))
}

/// What `p` is for each thread, as the part that is the same for each thread, and what multiplies the block's index
/// and the thread's, each as a sum of the launch's numbers alone: its terms with neither, with the block's, and with
/// the thread's. `None` where a term has more than one, or a factor is past `i128`.
pub fn parts(p: &Number) -> Option<(Number, Number, Number)> {
    let (mut shift, mut block, mut thread) = (Poly::default(), Poly::default(), Poly::default());
    let (t, b) = (Term::Its(Atom::Thread), Term::Its(Atom::Block));
    for (k, c) in p.terms() {
        let count = |x| k.iter().filter(|&&a| a == x).count();
        let rest = k.iter().copied().filter(|&a| a != t && a != b).collect();
        let term = Poly::term(rest, c);
        let part = match (count(t), count(b)) {
            (0, 0) => &mut shift,
            (1, 0) => &mut thread,
            (0, 1) => &mut block,
            _ => return None,
        };
        *part = part.add(&term)?;
    }
    Some((shift, block, thread))
}

/// The most, or the least, `p` is over every thread of a launch, which is a sum of its own: each product of the
/// thread's or the block's index, with a factor above 0, takes the index's greatest value, and one below, its least,
/// 0, or the other way about; the launch's numbers are not less than 0, and nor is a loop's round, which has no
/// greatest value here.
fn bound(p: &Number, high: bool) -> Option<Number> {
    let mut out = Poly::default();
    for (atoms, c) in p.terms() {
        let term = if !varies(atoms) {
            Poly::term(atoms.to_vec(), c)
        } else if (c > 0) != high {
            continue;
        } else if moving(atoms) {
            return None;
        } else {
            let mut t = Poly::int(c);
            for a in atoms {
                let last = |q| launch(q).sub(&Poly::int(1));
                t = t.mul(&match a {
                    Term::Its(Atom::Thread) => last(Quantity::Threads)?,
                    Term::Its(Atom::Block) => last(Quantity::Blocks)?,
                    a => Poly::atom(*a),
                })?;
            }
            t
        };
        out = out.add(&term)?;
    }
    Some(out)
}

/// What each launch holds for no thread to wrap `p` past 0 or past what `bits` bits hold: the least `p` is over the
/// launch, and what the bits hold less the most.
fn spans(p: &Number, bits: u32) -> Option<(Number, Number)> {
    let low = bound(p, false)?;
    let high = Poly::int((1 << bits) - 1).sub(&bound(p, true)?)?;
    Some((low, high))
}

/// Whether `p`, a number that arithmetic of `bits` bits works out, is one to follow: one that no loop moves wraps past
/// 0 or past what the bits hold on some launches at most, or on none. One that a loop moves, only the compares of its
/// loop keep from wrapping, as [`Conditions::fits`] checks.
pub fn may_fit(p: &Number, bits: u32) -> bool {
    p.terms().any(|(atoms, _)| moving(atoms))
        || spans(p, bits).is_some_and(|(low, high)| [low, high].iter().all(|b| b.constant().is_none_or(|c| c >= 0)))
}

/// How two numbers compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    /// `<`.
    Lt,
    /// `<=`.
    Le,
    /// `>`.
    Gt,
    /// `>=`.
    Ge,
    /// `==`.
    Eq,
    /// `!=`.
    Ne,
}

/// The one that holds where this does not.
impl std::ops::Not for Cmp {
    type Output = Cmp;

    fn not(self) -> Cmp {
        match self {
            Cmp::Lt => Cmp::Ge,
            Cmp::Le => Cmp::Gt,
            Cmp::Gt => Cmp::Le,
            Cmp::Ge => Cmp::Lt,
            Cmp::Eq => Cmp::Ne,
            Cmp::Ne => Cmp::Eq,
        }
    }
}

impl Cmp {
    /// A number not less than 0 that holds where `left cmp right` holds, if `holds`, and where it does not, if not.
    pub fn fact(self, left: &Number, right: &Number, holds: bool) -> Option<Number> {
        let (up, down) = (right.sub(left)?, left.sub(right)?);
        let one = Poly::int(1);
        match (self, holds) {
            (Cmp::Lt, true) | (Cmp::Ge, false) => up.sub(&one),
            (Cmp::Le, true) | (Cmp::Gt, false) => Some(up),
            (Cmp::Gt, true) | (Cmp::Le, false) => down.sub(&one),
            (Cmp::Ge, true) | (Cmp::Lt, false) => Some(down),
            (Cmp::Eq | Cmp::Ne, _) => None,
        }
    }
}

/// What every launch of a kernel with no `unsafe` holds, whether the kernel says it or not: its grid has fewer than
/// 2^32 threads, and so the index `ctaid.x * ntid.x + tid.x` numbers each apart in 32 bits.
fn grid() -> (Number, i128) {
    let threads = launch(Quantity::Threads);
    (threads.mul(&launch(Quantity::Blocks)).and_then(|p| p.scale(-1)).unwrap_or_default(), (1 << 32) - 1)
}

/// What each launch of a kernel must hold for it to be safe: sums of the launch's numbers that are not less than 0, and
/// the pointers whose memory is at a multiple of some bytes.
#[derive(Debug)]
pub struct Conditions {
    /// For each sum that is not less than 0, but for its constant, the least constant.
    needs: BTreeMap<Number, (i128, Why)>,
    /// The most bytes an access through a pointer parameter, by its place among the parameters, moves at once, where
    /// that is more than the bytes of what it points to: its memory is to be at a multiple of them.
    aligned: BTreeMap<usize, u64>,
}

impl Default for Conditions {
    /// What every launch holds.
    fn default() -> Conditions {
        let (grid, most) = grid();
        Conditions { needs: BTreeMap::from([(grid, (most, Why::Fits))]), aligned: BTreeMap::new() }
    }
}

impl Conditions {
    /// Makes each launch hold `p >= 0`, a sum of the launch's numbers alone. `false` if no launch can: it does not
    /// hold, whatever they are.
    fn need(&mut self, p: Number, why: Why) -> bool {
        if per_thread(&p) {
            return false;
        }
        let (rest, c) = p.split();
        let g = rest.terms().fold(0, |g, (_, k)| gcd(g, k));
        if g == 0 {
            return c >= 0;
        }
        // Whole numbers: `g * q + c >= 0` is `q + floor(c / g) >= 0`.
        let (rest, c) = (rest.divide(g), c.div_euclid(g));
        // The numbers are not less than 0.
        if c >= 0 && rest.terms().all(|(_, f)| f > 0) {
            return true;
        }
        match self.needs.get_mut(&rest) {
            Some((least, _)) if *least <= c => {}
            Some(entry) => *entry = (c, why),
            None => {
                self.needs.insert(rest, (c, why));
            }
        }
        true
    }

    /// Whether no thread wraps `p`, which arithmetic of `bits` bits works out where `facts` hold, past 0 or past what
    /// the bits hold, with what each launch must hold for it. `false` if one may whatever the launch is: a number that
    /// a loop moves has no bounds but what the facts say.
    pub fn fits(&mut self, p: &Number, bits: u32, facts: &[Number]) -> bool {
        let bounds = match p.terms().any(|(atoms, _)| moving(atoms)) {
            false => spans(p, bits),
            true => {
                let low = least(p, facts, OVER_THE_LAUNCH);
                let high = Poly::int((1 << bits) - 1).sub(p);
                low.zip(high.and_then(|slack| least(&slack, facts, OVER_THE_LAUNCH)))
            }
        };
        let Some((low, high)) = bounds else { return false };
        let low = self.need(low, Why::Fits);
        self.need(high, Why::Fits) && low
    }

    /// Makes each launch hold that the memory of pointer parameter `pointer` is at a multiple of `bytes`, which an
    /// access through it moves at once.
    pub fn align(&mut self, pointer: usize, bytes: u64) {
        let most = self.aligned.entry(pointer).or_default();
        *most = bytes.max(*most);
    }

    /// Each condition, once the kernel's accesses are all in.
    pub fn requires(self) -> Vec<Requirement> {
        let skip = grid();
        let aligned =
            self.aligned.into_iter().map(|(i, bytes)| Requirement { terms: vec![], why: Why::Aligned(i, bytes) });
        self.needs
            .into_iter()
            .filter(|(p, (c, _))| (p, *c) != (&skip.0, skip.1))
            .map(|(p, (c, why))| {
                // No sum holds an atom of a thread's, for `need` refuses one that varies.
                let given = |k: &[Term<Atom>]| {
                    let quantity = |&a: &Term<Atom>| if let Term::Its(Atom::Launch(q)) = a { Some(q) } else { None };
                    k.iter().filter_map(quantity).collect()
                };
                let mut terms: Vec<(i128, Vec<Quantity>)> = p.terms().map(|(k, f)| (f, given(k))).collect();
                terms.extend((c != 0).then_some((c, vec![])));
                Requirement { terms, why }
            })
            .chain(aligned)
            .collect()
    }
}

/// How many facts one number may take.
const DEPTH: u32 = 8;

/// How many numbers one search for a bound may try: what it has not found a bound for by then it leaves unproved.
const TRIES: u32 = 4096;

/// What a thread's number may be taken for where no fact takes it out of a number: where it is taken from the number,
/// the most it is over a launch, if `most` says; and where it is added to it, 0, the least it is, if `none` says.
#[derive(Clone, Copy)]
struct Else {
    most: fn(&[Term<Atom>]) -> bool,
    none: fn(&[Term<Atom>]) -> bool,
}

/// What a launch says of any number of a thread's, but a loop's: the most it is, or the least.
const OVER_THE_LAUNCH: Else = Else { most: |k| !moving(k), none: |_| true };

/// A number of the launch's alone that is not more than `slack` is for any thread where `facts` hold: each thread's
/// number that is taken from `slack` is taken out by a fact, times numbers of the launch's, and what is left of the
/// threads' numbers is as `or` says. `None` where [`Search`] finds no such number.
fn least(slack: &Number, facts: &[Number], or: Else) -> Option<Number> {
    Search { facts, or, failed: BTreeMap::new(), tries: TRIES }.least(slack, DEPTH)
}

/// A search for what [`least`] gives. Facts that put back what others took out lead it to one number by many ways, so
/// it tries a number again only with more facts to take than before.
struct Search<'a> {
    facts: &'a [Number],
    or: Else,
    /// The most facts that each number it found nothing for could take.
    failed: BTreeMap<Number, u32>,
    /// How many numbers it may still try.
    tries: u32,
}

impl Search<'_> {
    /// What [`least`] gives, of `slack`, taking `depth` facts at most.
    fn least(&mut self, slack: &Number, depth: u32) -> Option<Number> {
        if self.failed.get(slack).is_some_and(|&most| most >= depth) {
            return None;
        }
        self.tries = self.tries.checked_sub(1)?;
        let found = self.take(slack, depth);
        if found.is_none() {
            self.failed.insert(slack.clone(), depth);
        }
        found
    }

    /// Takes the first of the numbers of a thread's out of `slack`, if it has one.
    fn take(&mut self, slack: &Number, depth: u32) -> Option<Number> {
        let or = self.or;
        let Some((k, c)) = slack.terms().find(|&(k, c)| c < 0 && varies(k)) else {
            let stays = slack.terms().any(|(k, _)| varies(k) && !(or.none)(k));
            return if stays { None } else { bound(slack, false) };
        };
        let depth = depth.checked_sub(1)?;
        let facts = self.facts;
        let by_fact = facts.iter().rev().find_map(|f| {
            f.terms().find_map(|(j, g)| {
                let times = without(k, j).filter(|times| !varies(times))?;
                let m = c.checked_div(g).filter(|&m| m > 0 && c % g == 0)?;
                self.least(&slack.sub(&f.mul(&Poly::term(times, m))?)?, depth)
            })
        });
        by_fact.or_else(|| {
            if !(or.most)(k) {
                return None;
            }
            let term = Poly::term(k.to_vec(), c);
            let at_most = bound(&Poly::term(k.to_vec(), 1), true)?.scale(c)?;
            self.least(&slack.sub(&term)?.add(&at_most)?, depth)
        })
    }
}

/// The atoms of `k` less those of `j`, if `k` has them all.
fn without(k: &[Term<Atom>], j: &[Term<Atom>]) -> Option<Vec<Term<Atom>>> {
    let mut rest = k.to_vec();
    for a in j {
        let at = rest.iter().position(|b| b == a)?;
        rest.remove(at);
    }
    Some(rest)
}

/// What a thread knows where it is: numbers that are not less than 0, from the compares of the ways to there; and, at a
/// conditional jump, those that each of its two ways adds.
#[derive(Clone, Default, PartialEq)]
struct Held {
    held: Vec<Number>,
    /// The way to the jump's label, and the way on.
    ways: Option<[Option<Number>; 2]>,
}

/// The numbers that are not less than 0 before each item of `p` that a way comes to, as every way there says. `says`
/// gives what the instruction at an item adds, as a number that is not less than 0, to the way to the label that it may
/// jump to, and to the way on: a conditional jump says what holds on each, and an instruction that ends the threads
/// whose condition holds says on the way on that it did not.
///
/// # Errors
///
/// As [`forward`] says.
pub fn facts<Op>(
    p: &Program<Op>,
    says: impl Fn(usize) -> [Option<Number>; 2],
) -> Result<Vec<Option<Vec<Number>>>, Error> {
    let meet = |a: &Held, b: &Held, _: bool| Held {
        held: a.held.iter().filter(|f| b.held.contains(f)).cloned().collect(),
        ways: None,
    };
    let step = |at: usize, inst: &Inst<Op, VReg>, now: &mut Held| {
        let held = now.held.clone();
        let [taken, on] = says(at);
        match inst.flow {
            Flow::Branch(_) => now.ways = Some([taken, on]),
            _ => now.held.extend(on),
        }
        held
    };
    let edge = |_: &Inst<Op, VReg>, to_label: bool, now: &mut Held| {
        if let Some([taken, on]) = now.ways.take() {
            now.held.extend(if to_label { taken } else { on });
        }
    };
    forward(p, Held::default(), meet, step, edge)
}

/// The part of a pointer's memory that a thread has for itself, as each access to it says: its offset is `shift`, the
/// same for every thread, and `block` times the thread's block, and `thread` times its index in its block, and its
/// bytes are in the `thread` bytes from there, if there are any. What the loops of the kernel add to the offset moves
/// every thread's part by whole parts of the grid.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Frame {
    shift: Number,
    block: Number,
    thread: i128,
}

/// An access of an array of a block's shared memory that [`Proof::shared`] proved inside it: `bytes` at `at` bytes from
/// where the array starts, by a thread of the block whose index is `from` or more, and `to` or less where `to` is some.
#[derive(Debug)]
pub struct Reach {
    array: usize,
    at: Number,
    bytes: i128,
    write: bool,
    from: i128,
    to: Option<i128>,
}

/// What a kernel with no `unsafe` is proved to do so far.
#[derive(Debug, Default)]
pub struct Proof {
    /// Numbers that are not less than 0 where the access it is given is, from the compares that hold there.
    pub facts: Vec<Number>,
    /// The part of each pointer's memory, by its place among the parameters, that a thread has for itself, once an
    /// access says it.
    frames: BTreeMap<usize, Frame>,
}

impl Proof {
    /// That `bytes` at `a` bytes into array `array` of the block's shared memory, which is `size` bytes, are inside it,
    /// as an access that [`races`] holds apart from those of other threads; or why not.
    pub fn shared(
        &self,
        c: &mut Conditions,
        array: usize,
        size: &Number,
        a: &Number,
        bytes: i128,
        write: bool,
    ) -> Result<Reach, &'static str> {
        // A block's threads are as many as the launch says, so an index that is the thread's or the block's alone,
        // counted up or down, has its least and its most whatever the launch is.
        let alone = Else { most: |k| matches!(k, [Term::Its(Atom::Thread | Atom::Block)]), none: |_| true };
        self.within(c, size, a, bytes, Why::SharedInside, alone)?;
        let (from, to) = self.threads();
        Ok(Reach { array, at: a.clone(), bytes, write, from, to })
    }

    /// The least and the greatest index in its block that the compares of the kernel let a thread here have, as far as
    /// they say with numbers known now.
    fn threads(&self) -> (i128, Option<i128>) {
        let (mut from, mut to) = (0, None::<i128>);
        for f in &self.facts {
            let (rest, c) = f.split();
            let mut terms = rest.terms();
            let (Some((&[Term::Its(Atom::Thread)], m)), None) = (terms.next(), terms.next()) else { continue };
            // `c + m * tid.x >= 0`: `tid.x <= floor(c / -m)`, or `tid.x >= -floor(c / m)`.
            if m < 0 {
                let most = c.div_euclid(m.saturating_neg());
                to = Some(to.map_or(most, |t| t.min(most)));
            } else if m > 0 {
                from = from.max(c.div_euclid(m).saturating_neg());
            }
        }
        (from, to)
    }

    /// That `bytes` at `a` bytes from pointer `pointer` are in its memory, which holds `Len` of its target, `target`
    /// bytes each: as a number the thread has, the launch gives, and the compares of the kernel keep below one that
    /// the launch gives; or why not.
    pub fn inside(
        &self,
        c: &mut Conditions,
        pointer: usize,
        target: i128,
        a: &Number,
        bytes: i128,
    ) -> Result<(), &'static str> {
        let size = launch(Quantity::Len(pointer)).scale(target).ok_or(FAR)?;
        // Or its index is a block's or a thread's alone, as many as the launch says there are. An index that a loop
        // counts down is least where it has gone round none.
        let alone = Else { most: |k| matches!(k, [Term::Its(Atom::Thread | Atom::Block)]), none: moving };
        self.within(c, &size, a, bytes, Why::Inside(pointer), alone)
    }

    /// That `bytes` at `a` bytes from the start of memory of `size` bytes are in it, which a launch holds, so that
    /// `why`, where kernite cannot prove it at once: for the compares that keep its index inside, or as `or` says; or
    /// why not.
    fn within(
        &self,
        c: &mut Conditions,
        size: &Number,
        a: &Number,
        bytes: i128,
        why: Why,
        or: Else,
    ) -> Result<(), &'static str> {
        let slack = size.sub(a).and_then(|s| s.sub(&Poly::int(bytes))).ok_or(FAR)?;
        let low = bound(a, false)
            .or_else(|| least(a, &self.facts, OVER_THE_LAUNCH))
            .ok_or("reaches an element at an index that no compare keeps from before the memory's start")?;
        // Each thread's index is below what a compare says.
        let high = match per_thread(&slack) {
            false => slack,
            true => least(&slack, &self.facts, or)
                .ok_or("reaches an element at an index that no compare keeps below the memory's length")?,
        };
        match c.need(low, why) && c.need(high, why) {
            true => Ok(()),
            false => Err("reaches memory before it starts, or past where it ends, whatever the launch is"),
        }
    }

    /// That `bytes` at `a` bytes from pointer `pointer`, which the kernel writes, are in the part of its memory that
    /// only this thread reaches, which each access to it says the same; or why not.
    pub fn apart(
        &mut self,
        c: &mut Conditions,
        pointer: usize,
        a: &Number,
        bytes: i128,
        write: bool,
    ) -> Result<(), &'static str> {
        let not = match write {
            true => "writes at an address that is not only its thread's",
            false => "reads memory the kernel may write, at an address that is not only its thread's",
        };
        // What the loops add to the offset, and what it is with none of that.
        let (mut loops, mut still) = (vec![], Poly::default());
        for (k, f) in a.terms() {
            match moving(k) {
                true => loops.push((k, f)),
                false => still = still.add(&Poly::term(k.to_vec(), f)).ok_or(not)?,
            }
        }
        let (shift, block, thread) = parts(&still).ok_or(not)?;
        let width = thread.constant().filter(|&w| w >= 0).ok_or(not)?;
        let (shift, at) = shift.split();
        let end = at.checked_add(bytes).ok_or(not)?;
        let frame = Frame { shift, block: block.clone(), thread: width };
        let known = self.frames.get(&pointer).cloned();
        if known.as_ref().is_some_and(|f| *f != frame) {
            return Err(not);
        }
        let (threads, blocks) = (launch(Quantity::Threads), launch(Quantity::Blocks));
        let at_most_one = |q: &Number| Poly::int(1).sub(q).ok_or(not);
        if known.is_none() {
            // Each thread has a part of its own: a block has one thread if the offset has no thread, one block if it
            // has no block, and else the part of a block holds its threads' parts.
            let mut holds = true;
            if width == 0 {
                holds &= c.need(at_most_one(&threads)?, Why::Apart(pointer));
            }
            if block.constant() == Some(0) {
                holds &= c.need(at_most_one(&blocks)?, Why::Apart(pointer));
            } else if width > 0 {
                holds &= c.need(block.sub(&threads.scale(width).ok_or(not)?).ok_or(not)?, Why::Apart(pointer));
            }
            if !holds {
                return Err(not);
            }
            self.frames.insert(pointer, frame);
        }
        // And the bytes of the access are in that part.
        let inside = match (width, block.constant() == Some(0)) {
            (0, true) => true,
            (0, false) => at >= 0 && c.need(block.sub(&Poly::int(end)).ok_or(not)?, Why::Apart(pointer)),
            (w, _) => at >= 0 && end <= w,
        };
        // And the loops move it by whole parts of the grid, the parts of all its threads, so that no round of one
        // reaches what a round of another does. A grid of one thread has no other.
        let grid = match block.constant() {
            Some(0) => threads.scale(width),
            _ => block.mul(&blocks),
        };
        let grid = grid.ok_or(not)?;
        let whole = grid.constant() == Some(0)
            || loops.iter().all(|&(k, f)| match grid.terms().collect::<Vec<_>>().as_slice() {
                [(j, g)] => without(k, j).is_some() && f.checked_rem(*g) == Some(0),
                _ => false,
            });
        if inside && whole { Ok(()) } else { Err(not) }
    }
}

/// Why a write of shared memory may race.
const MEETS_WRITE: &str =
    "writes a word of shared memory that another thread of its block may reach between the same barriers";

/// Why a read of shared memory may race.
const MEETS_READ: &str =
    "reads a word of shared memory that another thread of its block may write between the same barriers";

/// Why an address is not followed.
const FAR: &str = "reaches an address too far for kernite to follow";

/// What multiplies the thread's index in `p`, and what does not: `None` where a term has the index twice.
fn affine(p: &Number) -> Option<(Number, Number)> {
    let (mut shift, mut step) = (Poly::default(), Poly::default());
    for (k, c) in p.terms() {
        let thread = Term::Its(Atom::Thread);
        let rest: Vec<Term<Atom>> = k.iter().copied().filter(|&a| a != thread).collect();
        let part = match k.len() - rest.len() {
            0 => &mut shift,
            1 => &mut step,
            _ => return None,
        };
        *part = part.add(&Poly::term(rest, c))?;
    }
    Some((shift, step))
}

/// Whether two threads of a block, one running `a` and the other `b`, may reach one byte.
fn meet(a: &Reach, b: &Reach) -> bool {
    if a.array != b.array {
        return false;
    }
    // What a loop moves, or kernite does not work out, one thread has and another has not: it may be any.
    if [a, b].iter().any(|r| r.at.terms().any(|(k, _)| moving(k))) {
        return true;
    }
    let (Some((s, v)), Some((t, w))) = (affine(&a.at), affine(&b.at)) else { return true };
    let (Some(v), Some(w)) = (v.constant(), w.constant()) else { return true };
    let by_distance = v == w && s.sub(&t).and_then(|d| d.constant()).is_some_and(|d| distance_apart(a, b, v, d));
    !(by_distance || ranges_apart(a, &s, v, b, &t, w) || ranges_apart(b, &t, w, a, &s, v))
}

/// Whether `a` and `b`, whose addresses move by `step` for each thread, and of which `a`'s is `d` bytes past `b`'s for
/// one thread, reach apart for each two threads of a block, `d + step * k` bytes apart where their indices are `k`
/// apart.
fn distance_apart(a: &Reach, b: &Reach, step: i128, d: i128) -> bool {
    // The indices of the two threads apart: those the compares let each have.
    let one = |r: &Reach| r.to == Some(r.from);
    let overlaps = |apart: i128| -a.bytes < apart && apart < b.bytes;
    if step == 0 {
        return !overlaps(d) || one(a) && one(b) && a.from == b.from;
    }
    let (least, most) = (b.to.map(|to| a.from - to), a.to.map(|to| to - b.from));
    // `step * k` is as `-step * -k`.
    let (step, least, most) = match step > 0 {
        true => (step, least, most),
        false => (step.saturating_neg(), most.map(i128::saturating_neg), least.map(i128::saturating_neg)),
    };
    // The `k` with `-a.bytes < d + step * k < b.bytes`.
    let (Some(low), Some(high)) = ((-a.bytes).checked_sub(d), b.bytes.checked_sub(d)) else { return false };
    let first = low.div_euclid(step) + 1;
    let last = (high - 1).div_euclid(step);
    let first = least.map_or(first, |k| first.max(k));
    let last = most.map_or(last, |k| last.min(k));
    // Apart where no `k` but 0, the same thread, is there.
    first > last || first == 0 && last == 0
}

/// Whether every byte `a` reaches, whose address is `s + v * tid.x`, is before every byte `b` does, whose is `t + w *
/// tid.x`: for any launch, as each number of it is not less than 0.
fn ranges_apart(a: &Reach, s: &Number, v: i128, b: &Reach, t: &Number, w: i128) -> bool {
    let index = |to: Option<i128>| match to {
        Some(to) => Some(Poly::int(to)),
        None => launch(Quantity::Threads).sub(&Poly::int(1)),
    };
    let at = |shift: &Number, step: i128, k: &Number| shift.add(&k.scale(step)?);
    let a_end = index(if v > 0 { a.to } else { Some(a.from) })
        .and_then(|k| at(s, v, &k))
        .and_then(|p| p.add(&Poly::int(a.bytes)));
    let b_start = index(if w < 0 { b.to } else { Some(b.from) }).and_then(|k| at(t, w, &k));
    let gap = a_end.zip(b_start).and_then(|(end, start)| start.sub(&end));
    gap.is_some_and(|gap| gap.terms().all(|(_, c)| c >= 0))
}

/// The first access of `reaches`, by its item in `p`, that may reach a byte that it or one before it reaches by another
/// thread of its block between the same barriers, one of the two writing it, and why not. `barrier` says which items
/// are barriers, which each thread of a block is to pass in one order, as [`unequal`] says. Two accesses are between
/// the same barriers where a way from one barrier, or from the top, comes to each before another barrier: whether or
/// not a way goes from one to the other, as the threads of a block may take different ones.
///
/// # Errors
///
/// As [`forward`] says.
pub fn races<Op>(
    p: &Program<Op>,
    reaches: &BTreeMap<usize, Reach>,
    barrier: impl Fn(usize) -> bool,
) -> Result<Option<(usize, &'static str)>, Error> {
    // The barriers that a thread may have passed last before each item, the top of the kernel as one past the items.
    let step = |at: usize, _: &Inst<Op, VReg>, now: &mut BTreeSet<usize>| {
        let before = now.clone();
        if barrier(at) {
            *now = BTreeSet::from([at]);
        }
        before
    };
    let top = BTreeSet::from([p.body.len()]);
    let since = forward(p, top, |a, b, _| a | b, step, |_, _, _| {})?;
    let since = |at: usize| since.get(at).and_then(Option::as_ref);
    Ok(reaches.iter().find_map(|(&at, new)| {
        let from = since(at)?;
        let met = reaches.range(..=at).any(|(&before, old)| {
            (new.write || old.write) && since(before).is_some_and(|other| !from.is_disjoint(other)) && meet(new, old)
        });
        met.then_some((at, if new.write { MEETS_WRITE } else { MEETS_READ }))
    }))
}

/// A jump that a guard decides, or a guarded end of a thread, at the item `at`, and what its guard compares: `None` for
/// what kernite does not follow.
#[derive(Clone, Debug)]
pub struct Split {
    /// The item.
    pub at: usize,
    /// Whether it ends the thread, rather than jumps.
    pub ends: bool,
    /// The two numbers it compares.
    pub compared: Option<[Number; 2]>,
}

/// For each item of `p`'s body that the threads of a block may not all run as often, the item of `splits` that makes
/// it so: one whose compare is not the same for each of them. What a thread runs from it until the first place that
/// every way from it runs, where they come together again, is theirs alone. A loop that has such an item is one they
/// may not go round as often, and so is each number that counts its rounds.
///
/// # Errors
///
/// As [`forward`] says.
pub fn unequal<Op>(p: &Program<Op>, splits: &[Split]) -> Result<Vec<Option<usize>>, Error> {
    let leaves: Vec<usize> = splits.iter().filter(|s| s.ends).map(|s| s.at).collect();
    let mut apart: Vec<Option<usize>> = vec![None; p.body.len()];
    loop {
        let alike = |n: &Number| {
            n.terms().flat_map(|(atoms, _)| atoms).all(|a| match a {
                // What a warp loaded together, another may not have.
                Term::Its(a) => !matches!(a, Atom::Thread | Atom::Loaded(..)),
                Term::Opaque { .. } => false,
                Term::Round(head) | Term::Rounds(head) => apart.get(*head).is_some_and(Option::is_none),
            })
        };
        let splitting = splits.iter().filter(|s| !s.compared.as_ref().is_some_and(|c| c.iter().all(alike)));
        let next = parted(p, &splitting.map(|s| s.at).collect::<Vec<_>>(), &leaves)?;
        // What parts an item is what was first found to, before what it made a loop of.
        let mut grown = false;
        for (item, split) in apart.iter_mut().zip(next) {
            grown |= item.is_none() && split.is_some();
            *item = item.or(split);
        }
        if !grown {
            return Ok(apart);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The search for a bound tries a number again only with more facts to take, so that facts that each put back what
    /// another took out, as many as a kernel compares, cost it a few tries each; and one that has no end of numbers to
    /// try stops at [`TRIES`], with no bound.
    #[test]
    fn a_search_that_finds_no_bound_tries_a_bounded_number_of_numbers() {
        let (a, b) = (Poly::atom(Term::<Atom>::Round(0)), Poly::atom(Term::<Atom>::Round(1)));
        let slack = Poly::int(100).sub(&b).unwrap_or_default();
        let tries = |facts: &[Number]| {
            let mut search = Search { facts, or: OVER_THE_LAUNCH, failed: BTreeMap::new(), tries: TRIES };
            let found = search.least(&slack, DEPTH);
            (found.is_some(), TRIES - search.tries)
        };
        // `a >= b` and `b >= a`, eight times each, as sixteen compares of a loop's count with another's give.
        let (up, down) = (a.sub(&b), b.sub(&a));
        let both: Vec<Number> = [up, down].iter().flatten().flat_map(|f| vec![f.clone(); 8]).collect();
        let (found, tried) = tries(&both);
        assert!(!found && tried <= 2 * DEPTH + 2, "{tried}");
        // As many facts that differ, by constants that no two sums of share, give numbers to try without end.
        let apart: Vec<Number> = (0..16)
            .filter_map(|i| {
                let one = if i % 2 == 0 { a.sub(&b) } else { b.sub(&a) };
                one?.add(&Poly::int(100_i128.pow(i / 2)))
            })
            .collect();
        assert_eq!(tries(&apart), (false, TRIES));
    }
}
