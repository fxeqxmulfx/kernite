//! The whole numbers a program works out: [`Poly`], a sum of products of atoms, and [`follow`], what each variable
//! holds before each instruction, through the program's loops.

use std::collections::{BTreeMap, BTreeSet};

use kernite_core::{Inst, Item, Program, VReg};

use crate::Error;
use crate::cfg::{Block, blocks, loops};

/// A whole number, as a sum of products of atoms, each with its factor. No sum has a factor of 0, nor of
/// `i128::MIN`, whose negation and absolute value are past `i128`: each factor can be negated and divided by another.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Poly<A>(BTreeMap<Vec<A>, i128>);

impl<A> Default for Poly<A> {
    /// 0.
    fn default() -> Poly<A> {
        Poly(BTreeMap::new())
    }
}

impl<A: Clone + Ord> Poly<A> {
    /// The number `x`.
    pub fn int(x: i128) -> Poly<A> {
        Poly::term(vec![], x)
    }

    /// The atom `a`.
    pub fn atom(a: A) -> Poly<A> {
        Poly::term(vec![a], 1)
    }

    /// `factor` times each of `atoms`.
    pub fn term(mut atoms: Vec<A>, factor: i128) -> Poly<A> {
        atoms.sort();
        Poly(BTreeMap::from([(atoms, factor)]).into_iter().filter(|&(_, c)| c != 0).collect())
    }

    /// Its terms: the atoms each multiplies, in order, and its factor.
    pub fn terms(&self) -> impl Iterator<Item = (&[A], i128)> {
        self.0.iter().map(|(k, &c)| (k.as_slice(), c))
    }

    /// `None` where a factor is past `i128`, or is `i128::MIN`.
    pub fn add(&self, other: &Poly<A>) -> Option<Poly<A>> {
        let mut sum = self.0.clone();
        for (k, c) in &other.0 {
            let e = sum.entry(k.clone()).or_insert(0);
            *e = e.checked_add(*c).filter(|&e| e != i128::MIN)?;
        }
        sum.retain(|_, c| *c != 0);
        Some(Poly(sum))
    }

    /// It times `by`; `None` as [`Poly::add`] says.
    pub fn scale(&self, by: i128) -> Option<Poly<A>> {
        let mut out = BTreeMap::new();
        for (k, c) in &self.0 {
            out.insert(k.clone(), c.checked_mul(by).filter(|&c| c != i128::MIN)?);
        }
        out.retain(|_, c| *c != 0);
        Some(Poly(out))
    }

    /// It less `other`; `None` as [`Poly::add`] says.
    pub fn sub(&self, other: &Poly<A>) -> Option<Poly<A>> {
        self.add(&other.scale(-1)?)
    }

    /// It times `other`; `None` as [`Poly::add`] says.
    pub fn mul(&self, other: &Poly<A>) -> Option<Poly<A>> {
        let mut out = Poly::default();
        for (a, x) in &self.0 {
            for (b, y) in &other.0 {
                out = out.add(&Poly::term(a.iter().chain(b).cloned().collect(), x.checked_mul(*y)?))?;
            }
        }
        Some(out)
    }

    /// The number it is, if it holds no atom.
    pub fn constant(&self) -> Option<i128> {
        match self.0.iter().next() {
            None => Some(0),
            Some((k, c)) if k.is_empty() && self.0.len() == 1 => Some(*c),
            _ => None,
        }
    }

    /// It with each factor divided by `by`, which is above 0 and divides each.
    pub fn divide(&self, by: i128) -> Poly<A> {
        Poly(self.0.iter().map(|(k, c)| (k.clone(), c / by)).collect())
    }

    /// What it is but for its constant, and the constant.
    pub fn split(&self) -> (Poly<A>, i128) {
        let mut rest = self.0.clone();
        let c = rest.remove(&vec![]).unwrap_or(0);
        (Poly(rest), c)
    }

    /// It with each atom as `to` makes it, which makes no two of its atoms one.
    fn rename(&self, to: impl Fn(&A) -> A) -> Poly<A> {
        let term = |(k, &c): (&Vec<A>, &i128)| {
            let mut k: Vec<A> = k.iter().map(&to).collect();
            k.sort();
            (k, c)
        };
        Poly(self.0.iter().map(term).collect())
    }
}

/// The greatest number that divides `a` and `b`.
pub fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

/// The most times a byte is read by loads of `size` bytes from `from`, each a pair of `spans`, each read once if `step`
/// is 0, and else again every `step` bytes on and back, as far as it likes.
pub fn most_read(spans: &[(i128, i128)], step: i128) -> i128 {
    let step = step.abs();
    // How many times the loads read the byte `b`.
    let covers = |b: i128| -> i128 {
        spans
            .iter()
            .map(|&(from, size)| match step {
                0 => i128::from(from <= b && b < from + size),
                _ => (b - from).div_euclid(step) - (b - from - size).div_euclid(step),
            })
            .sum()
    };
    spans.iter().map(|&(from, _)| covers(from)).max().unwrap_or(0)
}

/// `n` times, in words: `once`, `twice`, `3 times`.
pub fn times(n: i128) -> String {
    match n {
        1 => "once".to_string(),
        2 => "twice".to_string(),
        n => format!("{n} times"),
    }
}

/// How much of `whole` the `part` of it is, in words, if it is one a word says: all, half, or a number of quarters,
/// eighths, sixteenths, thirty-seconds or sixty-fourths.
pub fn fraction(part: i128, whole: i128) -> Option<String> {
    let g = gcd(part, whole).max(1);
    let (p, q) = (part / g, whole / g);
    let name = match q {
        1 => return Some("all".into()),
        2 => return Some("half".into()),
        4 => "quarter",
        8 => "eighth",
        16 => "sixteenth",
        32 => "thirty-second",
        64 => "sixty-fourth",
        _ => return None,
    };
    Some(match (p, q) {
        (1, 8) => "an eighth".into(),
        (1, _) => format!("a {name}"),
        _ => format!("{p} {name}s"),
    })
}

/// The variables of `p` that those of `of` are worked out from, and `of` with them: what each instruction that writes
/// one of them reads, and so on.
pub fn sources<Op>(p: &Program<Op>, mut of: BTreeSet<u32>) -> BTreeSet<u32> {
    // An instruction comes after those that give it what it reads, but round a loop.
    loop {
        let before = of.len();
        for item in p.body.iter().rev() {
            if let Item::Inst(inst) = item
                && inst.writes().any(|v| of.contains(&v.id))
            {
                of.extend(inst.reads().map(|v| v.id));
            }
        }
        if of.len() == before {
            return of;
        }
    }
}

/// An atom of what a variable holds, as [`follow`] follows it. The atoms of a machine's, `A`, are numbers that are
/// the same all through a run of the program, as a parameter is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Term<A> {
    /// A number of the machine's.
    Its(A),
    /// What item `at` of the body gave the variable `var`, an instruction that kernite does not work out, or the label
    /// where ways meet or a loop goes round: the same until the item is run again.
    Opaque {
        /// The item.
        at: usize,
        /// The variable's number.
        var: u32,
    },
    /// How many times the loop whose head is the item has gone round, where a thread is in it.
    Round(usize),
    /// How many times it had gone round when a thread left it.
    Rounds(usize),
}

/// What each variable holds, by its number.
pub type Vars<A> = BTreeMap<u32, Poly<Term<A>>>;

/// What [`follow`] found.
#[derive(Clone, Debug)]
pub struct Followed<A> {
    /// What the variables hold before each item of the body that is an instruction a way comes to.
    pub before: Vec<Option<Vars<A>>>,
    /// For each item of the body, the head of each loop it is in, the outermost first: the item of the label it starts
    /// at.
    pub loops: Vec<Vec<usize>>,
    /// For each item of the body, whether every round of the innermost loop it is in runs it, which a way back to the
    /// loop's head passes: `false` for an item in no loop.
    pub every_round: Vec<bool>,
    /// Why kernite does not work out each [`Term::Opaque`], by its item and its variable.
    pub why: BTreeMap<(usize, u32), String>,
}

/// What a join of ways makes of a variable they give different numbers.
const WAYS: &str = "a number that depends on the way a thread came";
/// What a loop makes of a variable that does not grow by one step each time round it.
const ROUND: &str = "a number that does not change by one step each time round a loop";
/// What a loop makes of a variable that holds what a loop that went round before left.
const LEFT: &str = "a number that a loop left, which has run again";

/// Follows what each variable of `p` holds, from `start` at the top of the body: `value` says what the instruction at
/// an item gives a variable it writes, from what the variables held before it, or why kernite does not work it out.
///
/// A loop is a label that a jump after it goes back to, with the items from it to the last such jump. At its head, a
/// variable that holds what it held at the loop's entry, plus the same step each time round, holds the entry's number
/// and the step times the loop's [`Term::Round`]. A step is the same each time round if no atom of it changes inside
/// the loop. Any other variable that changes holds a number of its own, [`Term::Opaque`]. A way out of a loop names its
/// rounds [`Term::Rounds`]. A loop that a jump enters in its middle is none that is followed: it gives `Err` of that
/// jump's item. It fails, as [`check`](crate::check) does, if control leaves the body or a jump has no label.
pub fn follow<Op, A: Clone + Ord>(
    p: &Program<Op>,
    start: Vars<A>,
    value: impl Fn(usize, &Inst<Op, VReg>, &Vars<A>, VReg) -> Result<Poly<Term<A>>, String>,
) -> Result<Result<Followed<A>, usize>, Error> {
    let blocks = blocks(&p.body)?;
    let ends = loops(&blocks);
    // A loop is entered at its head alone: a block ends at each jump, which is its last item.
    let entered = ends.iter().find_map(|(&head, &end)| {
        let inside = |b: usize| head <= b && b <= end;
        let into = |&to: &usize| to != head && inside(to);
        let from = blocks.iter().enumerate().find(|(b, block)| !inside(*b) && block.succs.iter().any(into));
        from.and_then(|(_, block)| block.items.clone().next_back())
    });
    if let Some(jump) = entered {
        return Ok(Err(jump));
    }
    let around: Vec<Vec<usize>> = blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            let heads = ends.iter().filter(|&(&head, &end)| head <= b && b <= end);
            let heads: Vec<usize> = heads.filter_map(|(&head, _)| blocks.get(head).map(|h| h.items.start)).collect();
            block.items.clone().map(move |_| heads.clone())
        })
        .collect();
    let every_round = every_round(&blocks, &ends);
    let mut walk = Walk {
        p,
        blocks: &blocks,
        ends,
        value,
        outs: BTreeMap::new(),
        followed: Followed {
            before: p.body.iter().map(|_| None).collect(),
            loops: around,
            every_round,
            why: BTreeMap::new(),
        },
        start,
    };
    walk.region(0, blocks.len());
    Ok(Ok(walk.followed))
}

/// For each item of the body of `blocks`, whose loops end as `ends` says, whether every way round its innermost loop
/// runs it: its block is on every path from the loop's head to a jump back to it.
fn every_round(blocks: &[Block], ends: &BTreeMap<usize, usize>) -> Vec<bool> {
    let mut every = vec![false; blocks.len()];
    // A loop inside another starts after it, and so says last of its own blocks.
    for (&head, &end) in ends {
        // The blocks on every path from the head to each block of the loop, in the order of the body, which a jump
        // forward goes along.
        let mut on: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::from([(head, BTreeSet::from([head]))]);
        for b in head + 1..=end {
            let preds = (head..b).filter(|&p| blocks.get(p).is_some_and(|p| p.succs.contains(&b)));
            let mut common: Option<BTreeSet<usize>> = None;
            for set in preds.filter_map(|p| on.get(&p)) {
                common = Some(common.map_or_else(|| set.clone(), |c| &c & set));
            }
            if let Some(mut set) = common {
                set.insert(b);
                on.insert(b, set);
            }
        }
        let back = (head..=end).filter(|&l| blocks.get(l).is_some_and(|l| l.succs.contains(&head)));
        let back: Vec<&BTreeSet<usize>> = back.filter_map(|l| on.get(&l)).collect();
        for b in head..=end {
            if let Some(every) = every.get_mut(b) {
                *every = back.iter().all(|set| set.contains(&b));
            }
        }
    }
    blocks.iter().zip(every).flat_map(|(block, every)| block.items.clone().map(move |_| every)).collect()
}

/// A walk of a body's blocks, each loop to its fixed point.
struct Walk<'p, Op, A, F> {
    p: &'p Program<Op>,
    blocks: &'p [Block],
    /// The last block of each loop, by its head's.
    ends: BTreeMap<usize, usize>,
    value: F,
    /// What the variables hold on each way from one block to another, as the last run of the first left them.
    outs: BTreeMap<(usize, usize), Vars<A>>,
    followed: Followed<A>,
    start: Vars<A>,
}

impl<Op, A, F> Walk<'_, Op, A, F>
where
    A: Clone + Ord,
    F: Fn(usize, &Inst<Op, VReg>, &Vars<A>, VReg) -> Result<Poly<Term<A>>, String>,
{
    /// Runs the blocks from `from` to before `to`, in order, each loop that starts at one of them whole.
    fn region(&mut self, from: usize, to: usize) {
        let mut b = from;
        while b < to {
            if let Some(end) = self.ends.get(&b).copied() {
                self.repeat(b, end);
                b = end + 1;
            } else {
                if let Some(top) = self.met(b) {
                    self.block(b, top);
                }
                b += 1;
            }
        }
    }

    /// What the ways into block `b` from the blocks before it make of the variables, if there is one.
    fn met(&mut self, b: usize) -> Option<Vars<A>> {
        let at = self.blocks.get(b)?.items.start;
        let before = self.outs.iter().filter(|&(&(p, to), _)| to == b && p < b).map(|(_, vars)| vars);
        // The body's top is a way into its first block.
        let ways: Vec<&Vars<A>> = (b == 0).then_some(&self.start).into_iter().chain(before).collect();
        let (first, rest) = ways.split_first()?;
        let mut met = (*first).clone();
        met.retain(|var, _| rest.iter().all(|way| way.contains_key(var)));
        let other = |(var, value): (&u32, &Poly<Term<A>>)| rest.iter().any(|way| way.get(var) != Some(value));
        let differ: Vec<u32> = met.iter().filter(|&held| other(held)).map(|(&var, _)| var).collect();
        if !differ.is_empty() {
            self.relabel(&mut met, at);
            for var in differ {
                self.opaque(&mut met, at, var, WAYS);
            }
        }
        Some(met)
    }

    /// Gives `var` a number of its own, from item `at`, for `why`.
    fn opaque(&mut self, vars: &mut Vars<A>, at: usize, var: u32, why: &str) {
        self.followed.why.insert((at, var), why.to_string());
        vars.insert(var, Poly::atom(Term::Opaque { at, var }));
    }

    /// Before item `at` gives out its numbers again, each variable that holds one of those it gave before holds a
    /// number of its own, which no other does.
    fn relabel(&mut self, vars: &mut Vars<A>, at: usize) {
        let old = |value: &Poly<Term<A>>| {
            value.terms().flat_map(|(atoms, _)| atoms).find_map(|a| match a {
                Term::Opaque { at: was, var } if *was == at => Some(*var),
                _ => None,
            })
        };
        let held: Vec<(u32, u32)> = vars.iter().filter_map(|(&var, value)| Some((var, old(value)?))).collect();
        for (var, was) in held {
            let why = self.followed.why.get(&(at, was)).cloned().unwrap_or_default();
            self.opaque(vars, at, var, &why);
        }
    }

    /// Runs block `b` with its variables as `top`.
    fn block(&mut self, b: usize, top: Vars<A>) {
        let Some(block) = self.blocks.get(b) else { return };
        let mut vars = top;
        for (item, i) in block.items_in(&self.p.body).iter().zip(block.items.clone()) {
            let Item::Inst(inst) = item else { continue };
            if let Some(before) = self.followed.before.get_mut(i) {
                *before = Some(vars.clone());
            }
            let written: Vec<VReg> = inst.writes().collect();
            if written.is_empty() {
                continue;
            }
            let values: Vec<_> = written.iter().map(|&v| (v.id, (self.value)(i, inst, &vars, v))).collect();
            if values.iter().any(|(_, value)| value.is_err()) {
                self.relabel(&mut vars, i);
            }
            for (var, value) in values {
                match value {
                    Ok(value) => {
                        vars.insert(var, value);
                    }
                    Err(why) => self.opaque(&mut vars, i, var, &why),
                }
            }
        }
        for &to in &block.succs {
            let mut out = vars.clone();
            self.leave(&mut out, b, to);
            self.outs.insert((b, to), out);
        }
    }

    /// Names the rounds of each loop that a way from block `from` to `to` leaves, which are those it had gone.
    fn leave(&self, vars: &mut Vars<A>, from: usize, to: usize) {
        let left: Vec<usize> = self
            .ends
            .iter()
            .filter(|&(&head, &end)| (head..=end).contains(&from) && !(head..=end).contains(&to))
            .filter_map(|(&head, _)| self.blocks.get(head).map(|h| h.items.start))
            .collect();
        if left.is_empty() {
            return;
        }
        let ended = |a: &Term<A>| match a {
            Term::Round(head) if left.contains(head) => Term::Rounds(*head),
            a => a.clone(),
        };
        // None of them holds the loop's `Rounds`, which the entry of a loop takes out.
        for value in vars.values_mut() {
            *value = value.rename(ended);
        }
    }

    /// Runs the loop of blocks `head` to `end` until what its variables hold at its head, as the entry's number and
    /// a step each round, holds after a round of it.
    fn repeat(&mut self, head: usize, end: usize) {
        let Some(at) = self.blocks.get(head).map(|h| h.items.start) else { return };
        let Some(mut entry) = self.met(head) else { return };
        // The rounds of a run of the loop before are none of this one's.
        self.relabel(&mut entry, at);
        let stale = |value: &Poly<Term<A>>| {
            value.terms().flat_map(|(atoms, _)| atoms).any(|a| matches!(a, Term::Rounds(h) if *h == at))
        };
        let left: Vec<u32> = entry.iter().filter(|(_, value)| stale(value)).map(|(&var, _)| var).collect();
        for var in left {
            self.opaque(&mut entry, at, var, LEFT);
        }
        // The step of each variable each time round: none of 0 until one is seen, and `None` once it has none.
        let mut steps: BTreeMap<u32, Option<Poly<Term<A>>>> = BTreeMap::new();
        loop {
            let mut top = entry.clone();
            for (&var, step) in &steps {
                let rounds = step.as_ref().and_then(|step| step.mul(&Poly::atom(Term::Round(at))));
                match rounds.and_then(|rounds| entry.get(&var)?.add(&rounds)) {
                    Some(value) => {
                        top.insert(var, value);
                    }
                    None => self.opaque(&mut top, at, var, ROUND),
                }
            }
            self.outs.retain(|&(p, to), _| !(to == head && p >= head));
            self.block(head, top.clone());
            self.region(head + 1, end + 1);
            let back = self.outs.iter().filter(|&(&(p, to), _)| to == head && p >= head).map(|(_, vars)| vars);
            let mut changed = false;
            for after in back {
                for (&var, entered) in &entry {
                    let step = steps.entry(var).or_insert_with(|| Some(Poly::default()));
                    let Some(now) = step else { continue };
                    let moved = after.get(&var).zip(top.get(&var)).and_then(|(after, top)| after.sub(top));
                    if moved.as_ref() == Some(now) {
                        continue;
                    }
                    // A step is seen first from the entry's number alone, and may be none that changes in the loop.
                    let first = now.constant() == Some(0) && top.get(&var) == Some(entered);
                    *step = moved.filter(|moved| first && self.same_all_round(moved, at));
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Whether each atom of `value` is the same all through the loop whose head is item `head`.
    fn same_all_round(&self, value: &Poly<Term<A>>, head: usize) -> bool {
        let outside = |i: usize| self.followed.loops.get(i).is_none_or(|heads| !heads.contains(&head));
        value.terms().flat_map(|(atoms, _)| atoms).all(|a| match a {
            Term::Its(_) => true,
            Term::Opaque { at, .. } => outside(*at),
            Term::Round(h) | Term::Rounds(h) => outside(*h),
        })
    }
}
