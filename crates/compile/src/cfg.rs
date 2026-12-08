use std::collections::{BTreeMap, BTreeSet};

use kernite_core::{Flow, Inst, Item, Label, Program, VReg};

use crate::Error;
use crate::bits::Bits;

/// A run of items that control enters only at the top and leaves only at the bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    /// Its items, as a range of the body.
    pub(crate) items: std::ops::Range<usize>,
    /// The blocks control can go to next.
    pub(crate) succs: Vec<usize>,
}

impl Block {
    /// Its items in `body`, the body [`blocks`] cut it from, which has them all.
    pub(crate) fn items_in<'a, Op, R>(&self, body: &'a [Item<Op, R>]) -> &'a [Item<Op, R>] {
        body.get(self.items.clone()).unwrap_or_default()
    }
}

/// A body cut into [`Block`]s, in body order: a block starts at the top, at every label and
/// after every instruction that can jump.
pub(crate) fn blocks<Op, R>(body: &[Item<Op, R>]) -> Result<Vec<Block>, Error> {
    let mut at = BTreeMap::new();
    for (i, item) in body.iter().enumerate() {
        if let Item::Label(Label(l)) = *item
            && at.insert(l, i).is_some()
        {
            return Err(Error::LabelTwice { label: l });
        }
    }
    let mut starts = vec![0];
    for (i, item) in body.iter().enumerate() {
        match item {
            Item::Label(_) if i > 0 => starts.push(i),
            Item::Inst(inst) if inst.flow != Flow::Next && i + 1 < body.len() => starts.push(i + 1),
            _ => {}
        }
    }
    starts.dedup();
    let ends = starts.iter().skip(1).copied().chain([body.len()]);
    let ranges: Vec<_> = starts.iter().copied().zip(ends).map(|(s, e)| s..e).collect();
    let block_at = |label: u32| {
        let i = *at.get(&label).ok_or(Error::NoSuchLabel { label })?;
        ranges.iter().position(|r| r.start == i).ok_or(Error::NoSuchLabel { label })
    };
    let mut blocks = Vec::with_capacity(ranges.len());
    for (b, items) in ranges.iter().enumerate() {
        let last = body.get(items.clone()).unwrap_or_default().iter().rev().find_map(|item| match item {
            Item::Inst(inst) => Some(&inst.flow),
            _ => None,
        });
        let next = || if b + 1 < ranges.len() { Ok(b + 1) } else { Err(Error::FallsOffEnd) };
        let flow = last.unwrap_or(&Flow::Next);
        let succs = flow.labels().iter().map(|&Label(l)| block_at(l)).chain(flow.falls_through().then(next));
        blocks.push(Block { items: items.clone(), succs: succs.collect::<Result<_, _>>()? });
    }
    Ok(blocks)
}

/// Each way from an item of `p` to the one that may run next: the item, the next, and whether the way is a jump to a
/// label the item names; else it is to the item after it. A label that `p` does not have leads nowhere.
pub fn edges<Op>(p: &Program<Op>) -> Vec<(usize, usize, bool)> {
    let labels: BTreeMap<u32, usize> = p
        .body
        .iter()
        .enumerate()
        .filter_map(|(i, item)| match item {
            Item::Label(l) => Some((l.0, i)),
            _ => None,
        })
        .collect();
    let mut edges = vec![];
    for (i, item) in p.body.iter().enumerate() {
        let (jumps, falls) = match item {
            Item::Inst(inst) => (inst.flow.labels(), inst.flow.falls_through()),
            _ => (&[][..], true),
        };
        edges.extend(jumps.iter().filter_map(|l| labels.get(&l.0)).map(|&to| (i, to, true)));
        if falls && i + 1 < p.body.len() {
            edges.push((i, i + 1, false));
        }
    }
    edges
}

/// The loops of `blocks`: for each block that a jump goes back to, its head, the last block that jumps there. A loop is
/// the blocks from its head to that one.
pub(crate) fn loops(blocks: &[Block]) -> BTreeMap<usize, usize> {
    let mut ends: BTreeMap<usize, usize> = BTreeMap::new();
    for (b, block) in blocks.iter().enumerate() {
        for &to in block.succs.iter().filter(|&&to| to <= b) {
            let end = ends.entry(to).or_insert(b);
            *end = (*end).max(b);
        }
    }
    ends
}

/// What each variable's value may be worked out from, by the variable's number.
pub type Sources<A> = BTreeMap<u32, BTreeSet<A>>;

/// What each variable of `p` may be worked out from before each item of the body, from `start` at its top: `from` says
/// what the instruction at an item works out what it writes from, of what the variables were worked out from before it.
/// It is what any way says, so a way a thread came adds to it, and so does a loop. `None` for an item that no way comes
/// to, and for one that is not an instruction.
///
/// # Errors
///
/// As [`forward`] says.
pub fn derived<Op, A: Clone + Ord>(
    p: &Program<Op>,
    start: Sources<A>,
    from: impl Fn(usize, &Inst<Op, VReg>, &Sources<A>) -> BTreeSet<A>,
) -> Result<Vec<Option<Sources<A>>>, Error> {
    let meet = |a: &Sources<A>, b: &Sources<A>, _| {
        let mut met = a.clone();
        for (v, from) in b {
            met.entry(*v).or_default().extend(from.iter().cloned());
        }
        met
    };
    let step = |at, inst: &Inst<Op, VReg>, now: &mut Sources<A>| {
        let before = now.clone();
        let from = from(at, inst, &before);
        for v in inst.writes() {
            match from.is_empty() {
                true => drop(now.remove(&v.id)),
                false => drop(now.insert(v.id, from.clone())),
            }
        }
        before
    };
    forward(p, start, meet, step, |_, _, _| {})
}

/// For each item of `p`'s body, whether every path from the start to the end runs it: whether it
/// post-dominates the start. It fails, as [`check`](crate::check) does, if control leaves the
/// body or a jump has no label.
///
/// A path may end at any of `leaves`, the indexes of the items where a thread may end, or never
/// come back, while the others go on: a guarded `ret`, or a call. What follows one in its block
/// is on no path that ends there. A loop that has no way out is taken as one that may end after
/// any round, at the jump that goes back. These ends are the analysis's alone: the body keeps
/// the flow it has.
pub fn on_every_path<Op>(p: &Program<Op>, leaves: &[usize]) -> Result<Vec<bool>, Error> {
    let blocks = blocks(&p.body)?;
    // The first place a thread may end in a block, if one does. An index that is no item of the body is no such place.
    let leaving = |b: &Block| leaves.iter().copied().filter(|leave| b.items.contains(leave)).min();
    // How far every path into each block runs it: through its first leave, if it has one.
    let runs: Vec<usize> = blocks.iter().map(|b| leaving(b).map_or(b.items.end, |leave| leave + 1)).collect();
    let after = post_dominators(&blocks, |b| leaving(b).is_some());
    // The blocks tile the body in order: a block that every path runs has its items on every path, as far as it runs.
    let first = after.first();
    Ok(blocks
        .iter()
        .zip(&runs)
        .enumerate()
        .flat_map(|(b, (block, &run))| {
            let on = first.is_some_and(|every| every.contains(b));
            block.items.clone().map(move |i| on && i < run)
        })
        .collect())
}

/// For each of `blocks`, and for the end, a block of its own after the last: the blocks that every path from it to the
/// end passes through, itself among them. A path may end at any block that `leaves` says it may. A loop that has no way
/// out is taken as one that may end after any round, at the jump that goes back.
fn post_dominators(blocks: &[Block], leaves: impl Fn(&Block) -> bool) -> Vec<Bits> {
    let end = blocks.len();
    let mut succs: Vec<Vec<usize>> =
        blocks.iter().map(|b| b.succs.iter().copied().chain(leaves(b).then_some(end)).collect()).collect();
    for s in succs.iter_mut().filter(|s| s.is_empty()) {
        s.push(end);
    }
    let mut reaches = Bits::new(end + 1);
    reaches.insert(end);
    let mut grown = true;
    while grown {
        grown = false;
        for (b, s) in succs.iter().enumerate().rev() {
            if !reaches.contains(b) && s.iter().any(|&to| reaches.contains(to)) {
                reaches.insert(b);
                grown = true;
            }
        }
    }
    for (b, s) in succs.iter_mut().enumerate() {
        if !reaches.contains(b) && s.iter().any(|&to| to <= b) {
            s.push(end);
        }
    }
    let mut last = Bits::new(end + 1);
    last.insert(end);
    let mut after = vec![Bits::full(end + 1); end];
    after.push(last);
    let mut changed = true;
    while changed {
        changed = false;
        for (b, s) in succs.iter().enumerate().rev() {
            let mut now = Bits::full(end + 1);
            for to in s.iter().filter_map(|&to| after.get(to)) {
                now.intersect_with(to);
            }
            now.insert(b);
            if let Some(was) = after.get_mut(b)
                && *was != now
            {
                *was = now;
                changed = true;
            }
        }
    }
    after
}

/// For each item of `p`'s body that the threads that split at one of `splits` may not all run as often, the first of
/// them in `splits` that parts them there: an item where a jump is taken, or a thread ends, by some threads and not
/// others. What parts them is what a way from it runs before the first place that every way from it runs, where they
/// come together again. A thread that ends comes together with none, and any of the items `leaves` may end one.
///
/// A loop's head is such an item too where the ways of a jump in the loop meet there and one of them leaves the loop:
/// it comes back from outside, and starts the loop again while the others go round it.
pub(crate) fn parted<Op>(p: &Program<Op>, splits: &[usize], leaves: &[usize]) -> Result<Vec<Option<usize>>, Error> {
    let blocks = blocks(&p.body)?;
    let after = post_dominators(&blocks, |b| leaves.iter().any(|leave| b.items.contains(leave)));
    let loops = loops(&blocks);
    let mut parted = vec![None; p.body.len()];
    for &split in splits {
        let Some(b) = blocks.iter().position(|b| b.items.contains(&split)) else { continue };
        let Some(block) = blocks.get(b) else { continue };
        let Some(Item::Inst(inst)) = p.body.get(split) else { continue };
        // A jump parts the threads until their ways meet; an end of a thread, for good.
        let ends = inst.flow == Flow::Next;
        let mut mark = |items: std::ops::Range<usize>| {
            for at in items {
                if let Some(parted) = parted.get_mut(at) {
                    parted.get_or_insert(split);
                }
            }
        };
        if ends {
            mark(split + 1..block.items.end);
        }
        let (seen, meet) = ways(&blocks, &after, b, ends);
        for next in blocks.iter().enumerate().filter(|&(at, _)| seen.contains(at)).map(|(_, next)| next) {
            mark(next.items.clone());
        }
        let again = meet.and_then(|head| Some((head, head..=*loops.get(&head)?)));
        if let Some((head, inside)) = again
            && inside.contains(&b)
            && seen.iter().any(|at| !inside.contains(&at))
            && let Some(head) = blocks.get(head)
        {
            mark(head.items.start..head.items.start + 1);
        }
    }
    Ok(parted)
}

/// The blocks on the ways from the end of block `b` before they meet again, and the block they meet at, if they do
/// before the end: the one block that every way from the end of `b` to the end runs which each of them stops at first.
/// A thread that ends in `b`, before its end, takes none of these ways. The ways of one that `ends` a thread meet
/// nowhere. `after` is what [`post_dominators`] says.
fn ways(blocks: &[Block], after: &[Bits], b: usize, ends: bool) -> (Bits, Option<usize>) {
    let succs = blocks.get(b).map(|block| block.succs.clone()).unwrap_or_default();
    let every = succs.iter().filter_map(|&to| after.get(to)).cloned().reduce(|mut every, after| {
        every.intersect_with(&after);
        every
    });
    let together = |to: usize| !ends && to != b && every.as_ref().is_some_and(|every| every.contains(to));
    let mut seen = Bits::new(blocks.len());
    let mut todo = succs;
    let mut meet = None;
    while let Some(to) = todo.pop() {
        let Some(next) = blocks.get(to) else { continue };
        if together(to) {
            meet = Some(to);
        } else if !seen.contains(to) {
            seen.insert(to);
            todo.extend(&next.succs);
        }
    }
    (seen, meet)
}

/// The item where the ways from the jump at item `split` meet again, if they do before the end, as [`parted`] has it
/// where `leaves` may end a thread.
pub(crate) fn meets_at<Op>(p: &Program<Op>, split: usize, leaves: &[usize]) -> Result<Option<usize>, Error> {
    let blocks = blocks(&p.body)?;
    let after = post_dominators(&blocks, |b| leaves.iter().any(|leave| b.items.contains(leave)));
    let Some(b) = blocks.iter().position(|b| b.items.contains(&split)) else { return Ok(None) };
    let (_, meet) = ways(&blocks, &after, b, false);
    Ok(meet.and_then(|meet| blocks.get(meet)).map(|meet| meet.items.start))
}

/// The copies that may be in flight before an item, each by the item that started it, with the fewest groups that may
/// have been committed after its own: `-1` where it is in none yet. PTX's `cp.async.wait_group n` waits for every
/// group but the last `n`, so a copy of `n` or more is done after it.
pub type Pending = BTreeMap<usize, i64>;

/// For each item of `p`'s body, the copies that may be in flight before it, as [`Pending`] says: `None` for one that no
/// way comes to, or that is no instruction. `copy` says which items start a copy, `commit` which commit the copies
/// started since the last to a group, and `wait` which wait for the groups but the last that many: `cp.async.wait_all`
/// commits and then waits for all. Where two ways meet, a copy is in flight if it is on either, with the fewer groups
/// after it. It fails as [`forward`] does.
pub fn pending<Op>(
    p: &Program<Op>,
    copy: impl Fn(usize) -> bool,
    commit: impl Fn(usize) -> bool,
    wait: impl Fn(usize) -> Option<i64>,
) -> Result<Vec<Option<Pending>>, Error> {
    let step = |at: usize, _: &Inst<Op, VReg>, now: &mut Pending| {
        let before = now.clone();
        if copy(at) {
            now.insert(at, -1);
        }
        if commit(at) {
            now.values_mut().for_each(|groups| *groups += 1);
        }
        if let Some(n) = wait(at) {
            now.retain(|_, groups| *groups < n);
        }
        before
    };
    let meet = |a: &Pending, b: &Pending, _| {
        let mut both = a.clone();
        for (&c, &groups) in b {
            both.entry(c).and_modify(|g| *g = (*g).min(groups)).or_insert(groups);
        }
        both
    };
    forward(p, Pending::new(), meet, step, |_, _, _| {})
}

/// For each item of `p`'s body, whether one of the instructions that `wait` says comes before it on every way from the
/// top: `None` for one that no way comes to, or that is no instruction. It fails as [`forward`] does.
pub fn waited<Op>(p: &Program<Op>, wait: impl Fn(usize) -> bool) -> Result<Vec<Option<bool>>, Error> {
    let step = |at: usize, _: &Inst<Op, VReg>, now: &mut bool| {
        let before = *now;
        *now |= wait(at);
        before
    };
    forward(p, false, |a, b, _| *a && *b, step, |_, _, _| {})
}

/// Follows a value over `p`'s body to a fixed point: `start` is the value at the top of the body, `step` what the
/// instruction at an index of the body does to it, and `meet` what the value is at a label, of the value it has and the
/// one a way to it brings, given whether that way goes back, to its own block or one before it, as a loop's does. A way
/// out of a jump that goes to its label or on to the next item, one the flags decide, changes the value as `edge` says,
/// given the jump, and whether the way is to its label. It gives what `step` said of each item, the last time `step`
/// ran on it, once the values stop changing: `None` for an item that no way comes to, which is not stepped, and for one
/// that is not an instruction. For the loop to end, a value changes only so many times at each place: `meet` only takes
/// from its first value, as of what every way says, or only adds to it, as of what any way says, and, on a way back,
/// lets a value change only so many times. It fails, as [`check`](crate::check) does, if control leaves the body or a
/// jump has no label.
pub fn forward<Op, S: Clone + PartialEq, T>(
    p: &Program<Op>,
    start: S,
    meet: impl Fn(&S, &S, bool) -> S,
    step: impl Fn(usize, &Inst<Op, VReg>, &mut S) -> T,
    edge: impl Fn(&Inst<Op, VReg>, bool, &mut S),
) -> Result<Vec<Option<T>>, Error> {
    let blocks = blocks(&p.body)?;
    // The value at the top of each block, once a way to it is known: the first block's is `start`.
    let mut tops: Vec<Option<S>> = std::iter::once(Some(start)).chain(blocks.iter().skip(1).map(|_| None)).collect();
    // The value at the bottom of a block, and what `step` said of each of its items.
    let run = |block: &Block, top: &S| {
        let mut now = top.clone();
        let items = block.items_in(&p.body);
        let said: Vec<Option<T>> = items
            .iter()
            .zip(block.items.clone())
            .map(|(item, i)| match item {
                Item::Inst(inst) => Some(step(i, inst, &mut now)),
                _ => None,
            })
            .collect();
        (now, said)
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (b, block) in blocks.iter().enumerate() {
            let Some(Some(top)) = tops.get(b) else { continue };
            let (bottom, _) = run(block, top);
            // The jump the block ends at, if the flags decide it: its way to its label comes first.
            let jump = block.items_in(&p.body).iter().rev().find_map(|item| match item {
                Item::Inst(inst) if matches!(inst.flow, Flow::Branch(_)) => Some(inst),
                _ => None,
            });
            for (way, &to) in block.succs.iter().enumerate() {
                let Some(at) = tops.get_mut(to) else { continue };
                let mut out = bottom.clone();
                if let Some(inst) = jump {
                    edge(inst, way == 0, &mut out);
                }
                let met = at.as_ref().map_or_else(|| out.clone(), |t| meet(t, &out, to <= b));
                if at.as_ref() != Some(&met) {
                    *at = Some(met);
                    changed = true;
                }
            }
        }
    }
    // The blocks tile the body in order, so their items' results, put end to end, are the body's.
    let said = tops.iter().zip(&blocks).flat_map(|(top, block)| match top {
        Some(top) => run(block, top).1,
        None => block.items.clone().map(|_| None).collect(),
    });
    Ok(said.collect())
}
