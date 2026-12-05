//! What proves that the threads of a grid keep to the memory they are lent: each access inside it, and no two threads
//! writing one address, nor one reading what another writes; and that the threads of a block keep to its shared memory:
//! each access inside it, no two threads reaching one byte between the same barriers, one writing, and every thread of
//! the block reaching each barrier. A machine gives it the address of each access, in bytes from a pointer parameter or
//! from the start of an array of shared memory, as a sum of the thread's and the launch's numbers, and the compares
//! that hold there. What it cannot prove at once, because it is about a number the launch gives, it leaves as
//! [`Conditions`] on the launch, which the host checks before the kernel runs.

use std::collections::BTreeMap;

use crate::numbers::{Poly, gcd};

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

/// A number the proof reasons about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Atom {
    /// The thread's index in its block, `tid.x`: from 0 to one less than the block's threads.
    Thread,
    /// The block's index in its grid, `ctaid.x`: from 0 to one less than the grid's blocks.
    Block,
    /// A number the launch gives, not less than 0, and not less than 1 for a count of threads or of blocks.
    Launch(Quantity),
    /// A number that the threads of a warp loaded together at one address, and so see the same: each by its place
    /// among those the kernel loads. Only a kernel with `unsafe` has one.
    Loaded(u32),
}

/// The number the launch gives, `q`.
pub fn launch(q: Quantity) -> Poly<Atom> {
    Poly::atom(Atom::Launch(q))
}

/// Whether a product of atoms is not the same for each thread.
fn varies(atoms: &[Atom]) -> bool {
    atoms.iter().any(|a| matches!(a, Atom::Thread | Atom::Block))
}

/// Whether `p` is not the same for each thread.
fn per_thread(p: &Poly<Atom>) -> bool {
    p.terms().any(|(atoms, _)| varies(atoms))
}

/// What `p` is for each thread, as the part that is the same for each thread, and what multiplies the block's index
/// and the thread's, each as a sum of the launch's numbers alone: its terms with neither, with the block's, and with
/// the thread's. `None` where a term has more than one, or a factor is past `i128`.
pub fn parts(p: &Poly<Atom>) -> Option<(Poly<Atom>, Poly<Atom>, Poly<Atom>)> {
    let (mut shift, mut block, mut thread) = (Poly::default(), Poly::default(), Poly::default());
    for (k, c) in p.terms() {
        let count = |x| k.iter().filter(|&&a| a == x).count();
        let rest = k.iter().copied().filter(|a| !matches!(a, Atom::Thread | Atom::Block)).collect();
        let term = Poly::term(rest, c);
        let part = match (count(Atom::Thread), count(Atom::Block)) {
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
/// 0, or the other way about; the launch's numbers are not less than 0.
fn bound(p: &Poly<Atom>, high: bool) -> Option<Poly<Atom>> {
    let mut out = Poly::default();
    for (atoms, c) in p.terms() {
        let term = if !varies(atoms) {
            Poly::term(atoms.to_vec(), c)
        } else if (c > 0) != high {
            continue;
        } else {
            let mut t = Poly::int(c);
            for a in atoms {
                let last = |q| launch(q).sub(&Poly::int(1));
                t = t.mul(&match a {
                    Atom::Thread => last(Quantity::Threads)?,
                    Atom::Block => last(Quantity::Blocks)?,
                    a => Poly::atom(*a),
                })?;
            }
            t
        };
        out = out.add(&term)?;
    }
    Some(out)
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

impl Cmp {
    /// A number not less than 0 that holds where `left cmp right` holds, if `holds`, and where it does not, if not.
    pub fn fact(self, left: &Poly<Atom>, right: &Poly<Atom>, holds: bool) -> Option<Poly<Atom>> {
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
fn grid() -> (Poly<Atom>, i128) {
    let threads = launch(Quantity::Threads);
    (threads.mul(&launch(Quantity::Blocks)).and_then(|p| p.scale(-1)).unwrap_or_default(), (1 << 32) - 1)
}

/// What each launch of a kernel must hold for it to be safe: sums of the launch's numbers that are not less than 0, and
/// the pointers whose memory is at a multiple of some bytes.
#[derive(Debug)]
pub struct Conditions {
    /// For each sum that is not less than 0, but for its constant, the least constant.
    needs: BTreeMap<Poly<Atom>, (i128, Why)>,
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
    pub fn need(&mut self, p: Poly<Atom>, why: Why) -> bool {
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

    /// Whether a result of `bits` bits holds the whole number `p` exactly: no thread of a launch wraps it past 0 or
    /// past what the bits hold, which is a condition on the launch; `false` if one wraps whatever the launch is.
    pub fn whole(&mut self, p: &Poly<Atom>, bits: u32) -> bool {
        let Some(low) = bound(p, false) else { return false };
        let Some(high) = bound(p, true).and_then(|most| Poly::int((1 << bits) - 1).sub(&most)) else { return false };
        if [&low, &high].iter().any(|b| b.constant().is_some_and(|c| c < 0)) {
            return false;
        }
        self.need(low, Why::Fits);
        self.need(high, Why::Fits);
        true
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
                let given = |k: &[Atom]| {
                    k.iter().filter_map(|&a| if let Atom::Launch(q) = a { Some(q) } else { None }).collect()
                };
                let mut terms: Vec<(i128, Vec<Quantity>)> = p.terms().map(|(k, f)| (f, given(k))).collect();
                terms.extend((c != 0).then_some((c, vec![])));
                Requirement { terms, why }
            })
            .chain(aligned)
            .collect()
    }
}

/// The part of a pointer's memory that a thread has for itself, as each access to it says: its offset is `shift`, the
/// same for every thread, and `block` times the thread's block, and `thread` times its index in its block, and its
/// bytes are in the `thread` bytes from there, if there are any.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Frame {
    shift: Poly<Atom>,
    block: Poly<Atom>,
    thread: i128,
}

/// An access of an array of a block's shared memory: `bytes` at `at` bytes from where the array starts, by a thread of
/// the block whose index is `from` or more, and `to` or less where `to` is some.
#[derive(Debug)]
struct Reach {
    array: usize,
    at: Poly<Atom>,
    bytes: i128,
    write: bool,
    from: i128,
    to: Option<i128>,
}

/// What a kernel with no `unsafe` is proved to do so far.
#[derive(Debug, Default)]
pub struct Proof {
    /// Numbers that are not less than 0 where the kernel is, from the compares that hold there.
    pub facts: Vec<Poly<Atom>>,
    /// The part of each pointer's memory, by its place among the parameters, that a thread has for itself, once an
    /// access says it.
    frames: BTreeMap<usize, Frame>,
    /// The accesses of the block's shared memory since the last barrier.
    phase: Vec<Reach>,
    /// Whether a guard has ended some threads of a block and not others, so that a barrier after it is not reached by
    /// all.
    parted: bool,
}

impl Proof {
    /// Takes in that a guard ends the threads it holds for: all of each block's or none of them, if it is `uniform`.
    pub fn end(&mut self, uniform: bool) {
        self.parted |= !uniform;
    }

    /// A barrier of the block, `guarded` if a guard says which threads wait at it, and after it a new phase: what each
    /// thread of the block did before it, the others see after it. Why not, where a thread may not reach it.
    pub fn barrier(&mut self, guarded: bool) -> Result<(), &'static str> {
        if guarded {
            return Err("runs under a guard, so that a thread of its block may not reach it");
        }
        if self.parted {
            return Err(
                "comes after a guard that ends some threads of a block and not others, which would not reach it",
            );
        }
        self.phase.clear();
        Ok(())
    }

    /// That `bytes` at `a` bytes into array `array` of the block's shared memory, which is `size` bytes, are inside it,
    /// and that no other thread of the block writes them between the same barriers, nor reads them if this writes them;
    /// or why not.
    pub fn shared(
        &mut self,
        c: &mut Conditions,
        array: usize,
        size: &Poly<Atom>,
        a: &Poly<Atom>,
        bytes: i128,
        write: bool,
    ) -> Result<(), &'static str> {
        // A block's threads are as many as the launch says, so an index that is the thread's or the block's alone,
        // counted up or down, has its least and its most whatever the launch is.
        let rows = a.terms().filter(|(k, _)| varies(k)).all(|(k, _)| matches!(k, [Atom::Thread] | [Atom::Block]));
        self.within(c, size, a, bytes, Why::SharedInside, rows)?;
        let (from, to) = self.threads();
        let new = Reach { array, at: a.clone(), bytes, write, from, to };
        // Another thread of the block may run each instruction of the phase, this one too.
        if self.phase.iter().chain([&new]).any(|old| (write || old.write) && meet(&new, old)) {
            return Err(match write {
                true => {
                    "writes a word of shared memory that another thread of its block may reach between the same \
                         barriers"
                }
                false => {
                    "reads a word of shared memory that another thread of its block may write between the same \
                          barriers"
                }
            });
        }
        self.phase.push(new);
        Ok(())
    }

    /// The least and the greatest index in its block that the compares of the kernel let a thread here have, as far as
    /// they say with numbers known now.
    fn threads(&self) -> (i128, Option<i128>) {
        let (mut from, mut to) = (0, None::<i128>);
        for f in &self.facts {
            let (rest, c) = f.split();
            let mut terms = rest.terms();
            let (Some((&[Atom::Thread], m)), None) = (terms.next(), terms.next()) else { continue };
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
        a: &Poly<Atom>,
        bytes: i128,
    ) -> Result<(), &'static str> {
        let size = launch(Quantity::Len(pointer)).scale(target).ok_or(FAR)?;
        // Or its index is a block's or a thread's alone, as many as the launch says there are.
        let alone = |(k, c): (&[Atom], i128)| c > 0 && matches!(k, [Atom::Thread] | [Atom::Block]);
        let rows = a.terms().filter(|(k, _)| varies(k)).all(alone);
        self.within(c, &size, a, bytes, Why::Inside(pointer), rows)
    }

    /// That `bytes` at `a` bytes from the start of memory of `size` bytes are in it, which a launch holds, so that
    /// `why`, where kernite cannot prove it at once: for a compare that keeps its index inside, or, where `rows`, for
    /// the most the index is over a launch; or why not.
    fn within(
        &self,
        c: &mut Conditions,
        size: &Poly<Atom>,
        a: &Poly<Atom>,
        bytes: i128,
        why: Why,
        rows: bool,
    ) -> Result<(), &'static str> {
        let slack = size.sub(a).and_then(|s| s.sub(&Poly::int(bytes))).ok_or(FAR)?;
        let low = bound(a, false).ok_or(FAR)?;
        // Each thread's index is below what a compare says: the slack is that many times the compare's own.
        let by_fact = self.facts.iter().rev().find_map(|f| {
            let (k, c) = slack.terms().find(|(k, _)| varies(k))?;
            let (_, g) = f.terms().find(|&(atoms, _)| atoms == k)?;
            let m = c.checked_div(g).filter(|&m| m > 0 && c % g == 0)?;
            slack.sub(&f.scale(m)?).filter(|r| !per_thread(r))
        });
        let high = match per_thread(&slack) {
            false => slack,
            true => match (by_fact, rows) {
                (Some(r), _) => r,
                (None, true) => {
                    let last = bound(a, true).ok_or(FAR)?;
                    size.sub(&last).and_then(|s| s.sub(&Poly::int(bytes))).ok_or(FAR)?
                }
                (None, false) => {
                    return Err("reaches an element at an index that no compare keeps below the memory's length");
                }
            },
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
        a: &Poly<Atom>,
        bytes: i128,
        write: bool,
    ) -> Result<(), &'static str> {
        let not = match write {
            true => "writes at an address that is not only its thread's",
            false => "reads memory the kernel may write, at an address that is not only its thread's",
        };
        let (shift, block, thread) = parts(a).ok_or(not)?;
        let width = thread.constant().filter(|&w| w >= 0).ok_or(not)?;
        let (shift, at) = shift.split();
        let end = at.checked_add(bytes).ok_or(not)?;
        let frame = Frame { shift, block: block.clone(), thread: width };
        let known = self.frames.get(&pointer).cloned();
        if known.as_ref().is_some_and(|f| *f != frame) {
            return Err(not);
        }
        let (threads, blocks) = (launch(Quantity::Threads), launch(Quantity::Blocks));
        let at_most_one = |q: &Poly<Atom>| Poly::int(1).sub(q).ok_or(not);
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
        if inside { Ok(()) } else { Err(not) }
    }
}

/// Why an address is not followed.
const FAR: &str = "reaches an address too far for kernite to follow";

/// What multiplies the thread's index in `p`, and what does not: `None` where a term has the index twice.
fn affine(p: &Poly<Atom>) -> Option<(Poly<Atom>, Poly<Atom>)> {
    let (mut shift, mut step) = (Poly::default(), Poly::default());
    for (k, c) in p.terms() {
        let rest: Vec<Atom> = k.iter().copied().filter(|&a| a != Atom::Thread).collect();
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
fn ranges_apart(a: &Reach, s: &Poly<Atom>, v: i128, b: &Reach, t: &Poly<Atom>, w: i128) -> bool {
    let index = |to: Option<i128>| match to {
        Some(to) => Some(Poly::int(to)),
        None => launch(Quantity::Threads).sub(&Poly::int(1)),
    };
    let at = |shift: &Poly<Atom>, step: i128, k: &Poly<Atom>| shift.add(&k.scale(step)?);
    let a_end = index(if v > 0 { a.to } else { Some(a.from) })
        .and_then(|k| at(s, v, &k))
        .and_then(|p| p.add(&Poly::int(a.bytes)));
    let b_start = index(if w < 0 { b.to } else { Some(b.from) }).and_then(|k| at(t, w, &k));
    let gap = a_end.zip(b_start).and_then(|(end, start)| start.sub(&end));
    gap.is_some_and(|gap| gap.terms().all(|(_, c)| c >= 0))
}
