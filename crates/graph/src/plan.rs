//! Which calls of a graph wait for which.
//!
//! A call waits for each call before it that it must not run beside: one that writes what it reads or writes, and one
//! that reads what it writes; and for those that the program says it is after. The calls of a place run in the order
//! they were written, so a call waits for calls of other places alone, and of each place for its first so many: the
//! last of them is the one it must wait for. What one of those calls has waited for has ended by then, so the call does
//! not wait for it again.

use std::borrow::Cow;
use std::panic::Location;

/// A part of a memory that a call reads or writes: the elements of it from `from` up to `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Use {
    /// The memory, by its number in the graph.
    pub memory: usize,
    /// The first element.
    pub from: usize,
    /// The element after the last.
    pub to: usize,
    /// Whether the call writes the elements, and not only reads them.
    pub writes: bool,
}

impl Use {
    /// Whether a call that makes this use and one that makes `other`, of the same memory, must not run at once.
    fn conflicts(&self, other: &Use) -> bool {
        (self.writes || other.writes) && self.from.max(other.from) < self.to.min(other.to)
    }

    /// Whether a use that conflicts with `earlier`, of the same memory, conflicts with this one too, whose call is
    /// after `earlier`'s and waits for it if the two are not at one place.
    fn replaces(&self, earlier: &Use) -> bool {
        (self.writes || !earlier.writes) && self.from <= earlier.from && earlier.to <= self.to
    }
}

/// The first `calls` calls of a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct First {
    /// How many.
    pub calls: usize,
    /// The place, by its number in the graph.
    pub place: usize,
}

/// A call, and what it waits for.
#[derive(Debug)]
pub struct Step {
    /// Where it was written.
    pub at: &'static Location<'static>,
    /// What the program calls it.
    pub label: Cow<'static, str>,
    /// The calls it begins after the end of, which its thread waits for.
    pub after: Vec<First>,
    /// The calls at its own device that its work begins after the end of, which the device waits for.
    pub behind: Vec<First>,
    /// Whether a thread waits for it to end.
    pub awaited: bool,
    /// Whether its device waits for it to end.
    pub followed: bool,
    /// How many calls of each place have ended once this one has.
    ended: Vec<usize>,
}

/// A place, and the calls there.
struct Place {
    /// The device that the place's calls give work to, by a number of its own. Work of one device waits for work of
    /// another place of it with no thread waiting. A CPU's calls give none, so a CPU is a device of its own.
    device: usize,
    steps: Vec<Step>,
}

/// The calls of a plan, apart from it, of each place and of each memory, and their order: what [`Plan::take`] takes.
pub struct Written {
    steps: Vec<Vec<Step>>,
    uses: Vec<Vec<(Use, First)>>,
    order: Vec<usize>,
}

/// The calls of a graph in the order they were written, each with what it waits for.
#[derive(Default)]
pub struct Plan {
    places: Vec<Place>,
    /// For each memory, the uses of it that a call to come may have to wait for, and where each is.
    uses: Vec<Vec<(Use, First)>>,
    /// The place of each call, in the order they were written.
    order: Vec<usize>,
}

impl Plan {
    /// A place of `device` joins the graph, and this is its number.
    pub fn place(&mut self, device: usize) -> usize {
        self.places.push(Place { device, steps: vec![] });
        self.places.len() - 1
    }

    /// A memory joins the graph, and this is its number.
    pub fn memory(&mut self) -> usize {
        self.uses.push(vec![]);
        self.uses.len() - 1
    }

    /// Drops the calls. The places and the memories are as they were.
    pub fn clear(&mut self) {
        self.places.iter_mut().for_each(|place| place.steps.clear());
        self.uses.iter_mut().for_each(Vec::clear);
        self.order.clear();
    }

    /// Takes the calls, which leaves it with none, as [`clear`](Plan::clear) does.
    pub fn take(&mut self) -> Written {
        let steps = self.places.iter_mut().map(|place| std::mem::take(&mut place.steps)).collect();
        let uses = self.uses.iter_mut().map(std::mem::take).collect();
        Written { steps, uses, order: std::mem::take(&mut self.order) }
    }

    /// Puts back the calls that [`take`](Plan::take) took, in the place of those it has, which it drops: of places and
    /// memories that have joined since, none.
    pub fn put(&mut self, written: Written) {
        let (mut steps, mut uses) = (written.steps.into_iter(), written.uses.into_iter());
        self.places.iter_mut().for_each(|place| place.steps = steps.next().unwrap_or_default());
        self.uses.iter_mut().for_each(|of| *of = uses.next().unwrap_or_default());
        self.order = written.order;
    }

    /// The calls of `place`.
    pub fn steps(&self, place: usize) -> &[Step] {
        self.places.get(place).map_or(&[], |place| &place.steps)
    }

    /// Each call, in the order they were written: where it is, and its step.
    pub fn written(&self) -> impl Iterator<Item = (First, &Step)> {
        let mut seen = vec![0; self.places.len()];
        self.order.iter().filter_map(move |&place| {
            let calls = seen.get_mut(place)?;
            *calls += 1;
            Some((First { calls: *calls, place }, self.steps(place).get(*calls - 1)?))
        })
    }

    /// The call that is the last of the calls `first` says.
    fn step(&self, first: First) -> Option<&Step> {
        self.steps(first.place).get(first.calls.checked_sub(1)?)
    }

    /// Writes a call at `place`, labeled `label`, after the calls written before, which makes `uses` of memory and is
    /// after the calls `after` says besides: of each place, those that are written.
    pub fn call(
        &mut self,
        place: usize,
        at: &'static Location<'static>,
        label: Cow<'static, str>,
        uses: &[Use],
        after: &[First],
    ) {
        let mut ended = self.steps(place).last().map_or_else(Vec::new, |last| last.ended.clone());
        ended.resize(self.places.len(), 0);
        let me = First { calls: self.steps(place).len() + 1, place };
        let waits = self.waits(place, &ended, uses, after);

        let (mut after, mut behind) = (vec![], vec![]);
        let device = self.places.get(place).map(|place| place.device);
        for first in waits {
            let at_mine = self.places.get(first.place).map(|place| place.device) == device;
            if at_mine { &mut behind } else { &mut after }.push(first);
            let steps = self.places.get_mut(first.place).map(|place| &mut place.steps);
            let Some(step) = steps.and_then(|steps| steps.get_mut(first.calls - 1)) else { continue };
            *if at_mine { &mut step.followed } else { &mut step.awaited } = true;
            for (mine, its) in ended.iter_mut().zip(&step.ended) {
                *mine = (*mine).max(*its);
            }
        }
        if let Some(mine) = ended.get_mut(place) {
            *mine = me.calls;
        }
        if let Some(at_place) = self.places.get_mut(place) {
            at_place.steps.push(Step { at, label, after, behind, awaited: false, followed: false, ended });
            self.order.push(place);
        }

        for used in uses {
            let Some(seen) = self.uses.get_mut(used.memory) else { continue };
            seen.retain(|(earlier, first)| !(used.replaces(earlier) && (used.writes || first.place == place)));
            seen.push((*used, me));
        }
    }

    /// The calls of other places than `place` that a call there waits for, as it makes `uses` and is after `after`,
    /// where `ended` says how many calls of each place have ended once the call before it at `place` has.
    fn waits(&self, place: usize, ended: &[usize], uses: &[Use], after: &[First]) -> Vec<First> {
        let mut needs = vec![0; self.places.len()];
        for first in after {
            if let Some(need) = needs.get_mut(first.place) {
                *need = first.calls.min(self.steps(first.place).len()).max(*need);
            }
        }
        for used in uses {
            for (earlier, first) in self.uses.get(used.memory).into_iter().flatten() {
                if let Some(need) = needs.get_mut(first.place).filter(|_| used.conflicts(earlier)) {
                    *need = first.calls.max(*need);
                }
            }
        }
        let needs = needs.into_iter().enumerate().zip(ended);
        let waits: Vec<First> = needs
            .filter(|((other, calls), ended)| *other != place && calls > *ended)
            .map(|((place, calls), _)| First { calls, place })
            .collect();
        // A call that another of them has waited for has ended when that one has.
        let implied = |first: &First| {
            let others = waits.iter().filter(|other| *other != first).filter_map(|other| self.step(*other));
            others.into_iter().any(|step| step.ended.get(first.place).is_some_and(|ended| *ended >= first.calls))
        };
        waits.iter().filter(|first| !implied(first)).copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    /// A use of elements `from` up to `to` of memory 0, to read.
    fn read(from: usize, to: usize) -> Use {
        Use { memory: 0, from, to, writes: false }
    }

    /// A use of elements `from` up to `to` of memory 0, to write.
    fn write(from: usize, to: usize) -> Use {
        Use { writes: true, ..read(from, to) }
    }

    /// A plan of a place of each of `devices`, with a memory.
    fn plan(devices: &[usize]) -> Plan {
        let mut plan = Plan::default();
        for device in devices {
            plan.place(*device);
        }
        plan.memory();
        plan
    }

    /// Writes a call at `place` that makes `uses`, and gives what it waits for: what its thread does, and what its
    /// device does, each as the place and how many of its calls.
    fn call(plan: &mut Plan, place: usize, uses: &[Use]) -> [Vec<(usize, usize)>; 2] {
        plan.call(place, Location::caller(), "".into(), uses, &[]);
        let pairs = |firsts: &[First]| firsts.iter().map(|first| (first.place, first.calls)).collect();
        plan.steps(place).last().map_or_else(Default::default, |step| [pairs(&step.after), pairs(&step.behind)])
    }

    /// What a call waits for that waits for nothing.
    const NOTHING: [Vec<(usize, usize)>; 2] = [vec![], vec![]];

    /// A call reads after the call that wrote, writes after those that read and after the one that wrote, and waits for
    /// no call that only reads what it only reads.
    #[test]
    fn a_call_waits_for_the_calls_that_write_what_it_reaches_or_reach_what_it_writes_and_for_no_other() {
        let mut plan = plan(&[0, 1, 2, 3]);
        assert_eq!(call(&mut plan, 0, &[write(0, 8)]), NOTHING, "the first");
        assert_eq!(call(&mut plan, 1, &[read(0, 8)]), [vec![(0, 1)], vec![]], "a read after the write");
        assert_eq!(call(&mut plan, 2, &[read(0, 8)]), [vec![(0, 1)], vec![]], "a read beside the read");
        assert_eq!(call(&mut plan, 3, &[write(0, 8)]), [vec![(1, 1), (2, 1)], vec![]], "a write after the reads");
        assert_eq!(call(&mut plan, 0, &[write(0, 8)]), [vec![(3, 1)], vec![]], "a write after the write");
        assert_eq!(call(&mut plan, 0, &[read(0, 8)]), NOTHING, "a read at the place of the write");
    }

    /// Calls written once others were dropped wait for none of them, and for one another as any do.
    #[test]
    fn calls_that_were_dropped_are_not_waited_for() {
        let mut plan = plan(&[0, 0]);
        call(&mut plan, 0, &[write(0, 8)]);
        call(&mut plan, 1, &[write(0, 8)]);
        plan.clear();
        assert!(plan.steps(0).is_empty() && plan.steps(1).is_empty());
        assert_eq!(call(&mut plan, 0, &[write(0, 8)]), NOTHING);
        assert_eq!(call(&mut plan, 1, &[read(0, 8)]), [vec![], vec![(0, 1)]]);
    }

    #[test]
    fn parts_that_do_not_overlap_are_not_waited_for_and_those_that_do_by_one_element_are() {
        let mut plan = plan(&[0, 1, 2, 3, 4, 5]);
        call(&mut plan, 0, &[write(4, 8)]);
        assert_eq!(call(&mut plan, 1, &[write(0, 4)]), NOTHING, "up to where it begins");
        assert_eq!(call(&mut plan, 2, &[write(8, 9)]), NOTHING, "from where it ends");
        assert_eq!(call(&mut plan, 3, &[read(3, 5)]), [vec![(0, 1), (1, 1)], vec![]], "over its first element");
        assert_eq!(call(&mut plan, 4, &[read(7, 9)]), [vec![(0, 1), (2, 1)], vec![]], "over its last element");
        assert_eq!(call(&mut plan, 5, &[write(6, 6)]), NOTHING, "no element, in the midst of it");
        let other = Use { memory: plan.memory(), ..write(4, 8) };
        assert_eq!(call(&mut plan, 5, &[other]), NOTHING, "another memory");
    }

    /// What a write has overwritten is not waited for past the write, and what it has not is.
    #[test]
    fn a_write_of_some_of_what_was_written_leaves_the_rest_to_be_waited_for() {
        let mut plan = plan(&[0, 1, 2, 3]);
        call(&mut plan, 0, &[write(0, 8)]);
        assert_eq!(call(&mut plan, 1, &[write(0, 4)]), [vec![(0, 1)], vec![]]);
        assert_eq!(call(&mut plan, 2, &[read(4, 8)]), [vec![(0, 1)], vec![]], "what the second left");
        assert_eq!(call(&mut plan, 3, &[read(0, 4)]), [vec![(1, 1)], vec![]], "what the second wrote");
    }

    /// A call waits for another once: not for what the calls it waits for have waited for, nor for what the call before
    /// it at its place has.
    #[test]
    fn a_call_does_not_wait_for_what_has_ended_by_then() {
        let mut plan = plan(&[0, 1, 2]);
        let other = plan.memory();
        call(&mut plan, 0, &[write(0, 8)]);
        assert_eq!(call(&mut plan, 1, &[write(0, 8)]), [vec![(0, 1)], vec![]]);
        let both = [read(0, 8), Use { memory: other, ..write(0, 1) }];
        assert_eq!(call(&mut plan, 2, &both), [vec![(1, 1)], vec![]], "the second has waited for the first");
        assert_eq!(call(&mut plan, 2, &[read(0, 8)]), NOTHING, "the call before it has waited for the second");
        assert_eq!(call(&mut plan, 0, &[read(0, 8)]), [vec![(1, 1)], vec![]], "the first is at its own place");
        // It waits for a call that has waited for the second.
        assert_eq!(call(&mut plan, 1, &[Use { memory: other, ..write(0, 1) }, read(0, 8)]), [vec![(2, 1)], vec![]]);
    }

    /// A call waits for a place's calls up to the last that it has to, as each of those has ended when that has.
    #[test]
    fn a_call_waits_for_the_last_of_a_places_calls_that_it_has_to() {
        let mut plan = plan(&[0, 1]);
        call(&mut plan, 0, &[write(0, 1)]);
        call(&mut plan, 0, &[write(1, 2)]);
        call(&mut plan, 0, &[write(2, 3)]);
        assert_eq!(call(&mut plan, 1, &[read(0, 2)]), [vec![(0, 2)], vec![]]);
        assert_eq!(call(&mut plan, 1, &[read(2, 3)]), [vec![(0, 3)], vec![]]);
    }

    /// Where the two calls are at one device, the device waits, and the one waited for is `followed`. Where they are
    /// not, a thread waits, and it is `awaited`.
    #[test]
    fn a_device_waits_for_its_own_calls_and_a_thread_for_the_others() {
        // Two queues of device 0, a queue of device 2, and a CPU.
        let mut plan = plan(&[0, 0, 2, 3]);
        let flags = |plan: &Plan, place| plan.steps(place).last().map(|step| (step.awaited, step.followed));
        call(&mut plan, 0, &[write(0, 8)]);
        assert_eq!(flags(&plan, 0), Some((false, false)), "no call waits for it");
        assert_eq!(call(&mut plan, 1, &[read(0, 8)]), [vec![], vec![(0, 1)]], "the other queue of the device");
        assert_eq!(flags(&plan, 0), Some((false, true)), "its device waits for it");
        assert_eq!(call(&mut plan, 2, &[read(0, 8)]), [vec![(0, 1)], vec![]], "the queue of another device");
        assert_eq!(flags(&plan, 0), Some((true, true)), "a thread waits for it too");
        assert_eq!(call(&mut plan, 3, &[write(0, 8)]), [vec![(1, 1), (2, 1)], vec![]], "a CPU");
        assert_eq!(flags(&plan, 1), Some((true, false)));
        assert_eq!(call(&mut plan, 0, &[write(0, 8)]), [vec![(3, 1)], vec![]], "a queue after a CPU");
        assert_eq!(flags(&plan, 3), Some((true, false)));
    }

    /// A place may join after calls were written, and it waits for them as any does.
    #[test]
    fn a_place_joins_after_calls_were_written() {
        let mut plan = plan(&[0]);
        call(&mut plan, 0, &[write(0, 8)]);
        let late = plan.place(1);
        assert_eq!(call(&mut plan, late, &[read(0, 8)]), [vec![(0, 1)], vec![]]);
        assert_eq!(call(&mut plan, 0, &[write(0, 8)]), [vec![(late, 1)], vec![]]);
    }

    /// A call waits for the calls it is said to be after, as for those it conflicts with: for the last of each place
    /// alone, for none at its own place or that it waits for already, and for none of a place that has not so many.
    #[test]
    fn a_call_waits_for_the_calls_it_is_said_to_be_after() {
        let mut plan = plan(&[0, 1, 2]);
        call(&mut plan, 0, &[write(0, 4)]);
        call(&mut plan, 0, &[write(4, 8)]);
        call(&mut plan, 1, &[write(8, 12)]);
        let after = |plan: &mut Plan, place, after: &[(usize, usize)]| {
            let after: Vec<First> = after.iter().map(|&(place, calls)| First { calls, place }).collect();
            plan.call(place, Location::caller(), "".into(), &[], &after);
            plan.steps(place).last().map(|step| (step.after.clone(), step.behind.clone()))
        };
        let firsts = |pairs: &[(usize, usize)]| pairs.iter().map(|&(place, calls)| First { calls, place }).collect();
        let waits = after(&mut plan, 2, &[(0, 1), (0, 2), (1, 1), (2, 0)]);
        assert_eq!(waits, Some((firsts(&[(0, 2), (1, 1)]), vec![])), "the last of each other place");
        assert_eq!(after(&mut plan, 2, &[(0, 2)]), Some((vec![], vec![])), "a call it waits for already");
        assert_eq!(after(&mut plan, 1, &[(1, 1)]), Some((vec![], vec![])), "a call of its own place");
        assert_eq!(after(&mut plan, 1, &[(2, 9)]), Some((firsts(&[(2, 2)]), vec![])), "more calls than there are");
    }

    /// Each call, as `written` lists them, in the order they were written, with its place and its number there.
    #[test]
    fn the_calls_are_listed_in_the_order_they_were_written() {
        let mut plan = plan(&[0, 1]);
        for place in [1, 0, 1, 1, 0] {
            call(&mut plan, place, &[]);
        }
        let listed: Vec<(usize, usize)> = plan.written().map(|(first, _)| (first.place, first.calls)).collect();
        assert_eq!(listed, [(1, 1), (0, 1), (1, 2), (1, 3), (0, 2)]);
        let taken = plan.take();
        assert_eq!(plan.written().count(), 0);
        plan.put(taken);
        assert_eq!(plan.written().count(), 5);
    }

    /// Numbers that are the same on every run, by xorshift.
    struct Numbers(u64);

    impl Numbers {
        /// A number below `end`.
        fn below(&mut self, end: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as usize % end
        }
    }

    /// A call of a drawn plan: its place, how many calls there are there up to it, it counted, its uses, and the calls
    /// before it, by their number, that it is said to be after.
    struct Drawn {
        first: First,
        uses: Vec<Use>,
        after: Vec<usize>,
    }

    impl Drawn {
        /// Whether this call and `other` must not run at once.
        fn conflicts(&self, other: &Drawn) -> bool {
            self.uses.iter().any(|a| other.uses.iter().any(|b| a.memory == b.memory && a.conflicts(b)))
        }
    }

    /// The calls among `waits`, and those that `ended` says have ended once each of them has.
    fn all(waits: impl Iterator<Item = usize>, ended: &[Vec<bool>]) -> Vec<bool> {
        waits.fold(vec![false; ended.len()], |mut all, wait| {
            all.iter_mut().zip(&ended[wait]).for_each(|(all, it)| *all |= it);
            all[wait] = true;
            all
        })
    }

    /// Of plans drawn at random: each call ends before the calls after it that conflict with it, or are said to be
    /// after it, begin, by what they wait for and by the order of the places; each wait is for a call that conflicts or
    /// that the call is said to be after, and is needed; and it is the device's where both calls are at one, and a
    /// thread's where they are not.
    #[test]
    fn the_waits_of_plans_drawn_at_random_keep_each_conflict_in_order_and_none_is_spare() -> Result {
        let devices = [0, 0, 2, 3];
        for seed in 1..=300 {
            let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(seed));
            let mut plan = plan(&devices);
            let memories = 1 + plan.memory();
            let mut calls: Vec<Drawn> = vec![];
            for _ in 0..30 {
                let place = numbers.below(devices.len());
                let uses = (0..=numbers.below(3)).map(|_| {
                    let (from, len) = (numbers.below(8), numbers.below(5));
                    Use { memory: numbers.below(memories), from, to: from + len, writes: numbers.below(3) == 0 }
                });
                let uses: Vec<Use> = uses.collect();
                let after: Vec<usize> =
                    (0..numbers.below(3)).filter_map(|_| calls.len().checked_sub(1 + numbers.below(8))).collect();
                let firsts: Vec<First> = after.iter().map(|&j| calls[j].first).collect();
                plan.call(place, Location::caller(), "".into(), &uses, &firsts);
                calls.push(Drawn { first: First { calls: plan.steps(place).len(), place }, uses, after });
            }
            let step = |call: &Drawn| plan.step(call.first).ok_or("a call has no step");
            // For each call, those that have ended when it begins.
            let mut ended: Vec<Vec<bool>> = vec![vec![false; calls.len()]; calls.len()];
            for (i, call) in calls.iter().enumerate() {
                let Step { after, behind, .. } = step(call)?;
                let mine = devices[call.first.place];
                assert!(after.iter().all(|first| devices[first.place] != mine), "seed {seed}: call {i}, {after:?}");
                assert!(behind.iter().all(|first| devices[first.place] == mine), "seed {seed}: call {i}, {behind:?}");
                let at = |first: &First| calls.iter().position(|call| call.first == *first).ok_or("a wait for no call");
                let waits = after.iter().chain(behind).map(at).collect::<Result<Vec<_>, _>>()?;
                let before = calls[..i].iter().rposition(|earlier| earlier.first.place == call.first.place);
                ended[i] = all(waits.iter().copied().chain(before), &ended);
                for (j, earlier) in calls[..i].iter().enumerate() {
                    assert!(
                        !(call.conflicts(earlier) || call.after.contains(&j)) || ended[i][j],
                        "seed {seed}: call {i} does not wait for call {j}"
                    );
                }
                for wait in &waits {
                    let rest = all(waits.iter().copied().filter(|other| other != wait).chain(before), &ended);
                    let needed = call.conflicts(&calls[*wait]) || call.after.contains(wait);
                    assert!(needed, "seed {seed}: call {i} waits for call {wait} for nothing");
                    assert!(!rest[*wait], "seed {seed}: call {i} waits for call {wait}, which has ended by then");
                }
            }
            for call in &calls {
                let Step { awaited, followed, .. } = step(call)?;
                let steps = calls.iter().map(step).collect::<Result<Vec<_>, _>>()?;
                let mine = |waits: &Vec<First>| waits.contains(&call.first);
                assert_eq!(*awaited, steps.iter().any(|step| mine(&step.after)), "seed {seed}");
                assert_eq!(*followed, steps.iter().any(|step| mine(&step.behind)), "seed {seed}");
            }
        }
        Ok(())
    }
}
