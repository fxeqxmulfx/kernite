//! What a proof of a grid's kernel found of it, written as a certificate that Lean checks against the rules of `lean/`:
//! the kernel's flow, with what each way says, the facts that hold at each item, each access of the memory it is lent,
//! the part of each pointer's memory that a thread has, the numbers that must not wrap, its barriers and the accesses
//! of its shared memory, and what the launcher checks. The checker is `Kernite.Certificate` of `lean/`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use kernite_core::{Flow, Item, Program};

use crate::Error;
use crate::cfg::{self, Pending, meets_at};
use crate::numbers::{Poly, Term};
use crate::proof::{Atom, Proof, Quantity, Reach, Requirement, Split, Why, affine, constants};

/// A number of a certificate.
type Number = Poly<Term<Atom>>;

/// A load or a store of the memory a pointer is lent, for a certificate: `name`, what it is said to be, at item `at`
/// of the body, under `guard`, what holds where it runs and does not before it, moves `bytes` at `offset` bytes from
/// pointer parameter `pointer`, at a multiple of `need` bytes, atomically if `atomic`.
#[derive(Clone, Debug)]
pub struct Lent {
    /// What it is, for what is said of it.
    pub name: String,
    /// Its item.
    pub at: usize,
    /// What holds where it runs, if it has a guard.
    pub guard: Option<Number>,
    /// The pointer parameter, by its place among the parameters.
    pub pointer: usize,
    /// The bytes from where the pointer points.
    pub offset: Number,
    /// The bytes it moves.
    pub bytes: i128,
    /// The bytes its address must be a multiple of.
    pub need: i128,
    /// Whether it writes.
    pub write: bool,
    /// Whether it is atomic, of a scope of the whole grid.
    pub atomic: bool,
}

/// What a proof of a grid's kernel found of it: see [`Certificate::lean`]. Item `i` of the body is its place `2 * i`,
/// and what runs under its guard, if it is an access with one, place `2 * i + 1`.
#[derive(Clone, Debug)]
pub struct Certificate {
    /// The items of the body.
    items: usize,
    /// Each way from one place to the next, with what holds on it.
    edges: BTreeMap<(usize, usize), Vec<Number>>,
    /// What holds at the place of each item that a way comes to.
    facts: Vec<(usize, Vec<Number>)>,
    pointers: BTreeMap<usize, (i128, i128, bool, bool)>,
    accesses: Vec<Lent>,
    numbers: Vec<(String, usize, Number, u32)>,
    shared: Vec<Shared>,
    together: Together,
    /// Where the kernel waits for the grids before it on its stream, and the items that a wait comes before on every
    /// way, where it waits before each access of global memory.
    early: Option<(Vec<usize>, Vec<usize>)>,
    /// The mbarriers, each with what [`flowed`](Certificate::flowed) found of it.
    mbarriers: Vec<(Mbarrier, Flowed)>,
    /// The copies of the mbarriers that ask to cancel a launch, `clusterlaunchcontrol.try_cancel`, the ways where an
    /// ask canceled one, and the asks of the block whose launch one canceled.
    cancels: (Vec<Ask>, Vec<Canceled>, Vec<Ctaid>),
    /// The numbers of their own that the threads of a block have the same, by item and variable, each with the numbers
    /// it is worked out from and the rounds of each loop around it; and those of them that the threads of a warp alone
    /// have the same.
    common: BTreeMap<(usize, u32), Vec<Number>>,
    votes: BTreeSet<(usize, u32)>,
    /// The copies of shared memory to global memory in bulk.
    stores: Vec<Store>,
    /// The loads of the shared memory of a block of the cluster, each with the block's rank in the cluster and the
    /// places after it on some way with no barrier of the cluster between.
    remote: Vec<(Shared, Number, BTreeSet<usize>)>,
    /// The ends under a guard, `@p ret`, by their places, each with what the way on from it says, if kernite follows
    /// the guard.
    stops: Vec<(usize, Option<Number>)>,
}

/// A pointer whose memory the kernel writes each element of below a number the launch gives, `bound`: the store at
/// `place` writes the element at the thread's index along x in the grid, and `before` are the places after the entry
/// on some way that neither comes to it nor says that the index is not below `bound`. GUIDE.md, "A safe kernel's
/// writes".
#[derive(Clone, Debug)]
struct Cover {
    pointer: usize,
    place: usize,
    bound: Number,
    before: BTreeSet<usize>,
}

/// A copy of shared memory to global memory in bulk, `cp.async.bulk.global.shared::cta.bulk_group`: its place, the
/// pointer whose memory it writes and the variable of shared memory it reads; the places that come after it on some
/// way; the places of the fences of the async proxy, `fence.proxy.async`; and the places that come after a write of
/// the variable on some way with no fence between.
#[derive(Clone, Debug, Default)]
pub struct Store {
    /// Its place.
    pub place: usize,
    /// The pointer parameter whose memory it writes, by its place among the parameters.
    pub pointer: usize,
    /// The variable of shared memory it reads, by its place among the kernel's.
    pub array: usize,
    /// The places that come after it on some way.
    pub later: BTreeSet<usize>,
    /// The places of the fences of the async proxy.
    pub fences: Vec<usize>,
    /// The places that come after a write of the variable on some way with no fence between.
    pub unfenced: BTreeSet<usize>,
}

/// A copy of global memory to shared memory that completes at an mbarrier, `cp.async.bulk`: its place, and the bytes it
/// writes of a variable of shared memory, from a number of bytes from its start; and the variable's bytes, and what its
/// address is a multiple of.
#[derive(Clone, Debug)]
pub struct Bulk {
    /// Its place: its item's, or the one under its guard.
    pub place: usize,
    /// The variable, by its place among the kernel's memory.
    pub array: usize,
    /// The bytes from where the variable starts.
    pub offset: i128,
    /// The bytes it copies.
    pub bytes: i128,
    /// The bytes of the variable, a number known now or the launch's.
    pub size: Number,
    /// What the variable's address is a multiple of.
    pub align: i128,
}

/// An arrival at an mbarrier, `mbarrier.arrive.expect_tx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arrival {
    /// Its place.
    pub place: usize,
    /// The bytes it expects of the copies of its round.
    pub bytes: i128,
}

/// An mbarrier of a block's, at a number of bytes from the start of a variable of its shared memory, and the places of
/// what reaches it, by its items' or under their guards: those that set it up, `mbarrier.init`, and that fence what
/// set it up, of any mbarrier, those that fence for the async proxy, `fence.proxy.async`, its arrivals, those copies
/// that complete at it, and those that wait for it, `mbarrier.try_wait.parity`; and the ways out of a jump that a
/// thread takes once a wait saw a round of the mbarrier complete, each with the parity the wait gave, and the places
/// that end a thread.
#[derive(Clone, Debug, Default)]
pub struct Mbarrier {
    /// The variable, by its place among the kernel's memory.
    pub array: usize,
    /// The bytes from where the variable starts.
    pub offset: i128,
    /// The places that set it up.
    pub inits: Vec<usize>,
    /// The places that fence what set up any mbarrier.
    pub fences: Vec<usize>,
    /// The places that fence what the thread reaches for the async proxy, by which a copy writes.
    pub proxies: Vec<usize>,
    /// Its arrivals.
    pub arrives: Vec<Arrival>,
    /// The copies that complete at it.
    pub copies: Vec<Bulk>,
    /// The places that wait for it.
    pub waits: Vec<usize>,
    /// The ways a thread takes once a wait saw a round of it complete, each with the parity the wait gave.
    pub completes: Vec<(usize, usize, u32)>,
    /// The places that end a thread.
    pub ends: Vec<usize>,
}

/// What [`Certificate::flowed`] finds of an mbarrier: on the first thread's ways, the places that it is set up before,
/// `inited`, and then fenced, `fenced`; on every way, the places that a barrier the first thread comes to after both
/// comes before, `ready`; the rounds a thread may be in at each place, `rounds`; on some way, the places a copy of it
/// may be in flight at, `flight`; for each place that sets it up, arrives at it or copies, those that come after it on
/// some way; and whether it has one round alone.
#[derive(Clone, Debug, Default)]
pub struct Flowed {
    /// Places on the first thread's ways that it is set up before.
    pub inited: BTreeSet<usize>,
    /// And then fenced.
    pub fenced: BTreeSet<usize>,
    /// Places that a barrier the first thread comes to fenced comes before, on every way.
    pub ready: BTreeSet<usize>,
    /// The rounds a thread may be in at each place.
    pub rounds: BTreeMap<usize, BTreeSet<Round>>,
    /// Places that a copy of it may be in flight at.
    pub flight: BTreeSet<usize>,
    /// For each place that sets it up, arrives at it or copies, those after it on some way.
    pub later: BTreeMap<usize, BTreeSet<usize>>,
    /// Whether it has one round: one arrival, which runs at most once on a thread's way, as each copy does.
    pub single: bool,
}

/// Where a thread is in the rounds of an mbarrier, as `Stage` of `lean/Kernite/Rounds.lean` has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Before its first arrival or copy.
    Fresh,
    /// With a round armed: the arrival that came, by its index, if one did, and the copies that did, a bit of each by
    /// its index.
    Armed {
        /// The arrival that came.
        arrival: Option<usize>,
        /// The copies that came.
        issued: u64,
    },
    /// Past a wait that saw the round complete.
    Seen {
        /// Whether a barrier came after the wait.
        passed: bool,
        /// Whether the thread reached what the copies write, with no fence for the async proxy and a barrier after.
        reached: bool,
        /// Whether it did with no such fence after.
        unfenced: bool,
    },
}

/// A thread's stage in the rounds of an mbarrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Round {
    /// Whether the thread passed an odd number of the mbarrier's arrivals.
    pub odd: bool,
    /// Its stage.
    pub stage: Stage,
}

/// What a way does of an mbarrier's rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Event {
    /// Arrives at it, by the arrival's index.
    Arrives(usize),
    /// Copies, by the copy's index.
    Copies(usize),
    /// Goes on from a wait that saw a round complete, of the parity that the wait gave.
    Completes(u32),
    /// Passes a barrier of the block.
    Barrier,
    /// Fences what the thread reached for the async proxy.
    Fences,
    /// Comes from an access of what its copies write.
    Reaches,
}

/// What is wrong with the asks to cancel a launch, `clusterlaunchcontrol.try_cancel`, as [`Certificate::cancels`] finds
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unasked {
    /// The ask at this place may come to an ask, it or another, on a way that takes no way where one canceled a launch.
    Again(usize),
    /// The ask of the block whose launch an ask canceled at this item may come on a way from the load of its answer
    /// that takes no way where that said one did, or asks of no load of an answer.
    Unanswered(usize),
}

/// An ask to cancel a launch at `place`, and the places after it on some way that takes no way of [`Canceled`]:
/// `Ask` of `lean/Kernite/Certificate.lean`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ask {
    place: usize,
    later: BTreeSet<usize>,
}

/// A way, from `src` to `dst`, that a jump takes where what the load at `load` gave of an answer says the ask canceled
/// a launch, and for each ask, by its place, the places after it on some way that does not come to the load: `Canceled`
/// of `lean/Kernite/Certificate.lean`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Canceled {
    src: usize,
    dst: usize,
    load: usize,
    before: Vec<(usize, BTreeSet<usize>)>,
}

/// An ask at `place` of the block whose launch an ask canceled, of what the load at `load` gave, and the places after
/// the load on some way that takes no way of [`Canceled`] of the load: `Ctaid` of `lean/Kernite/Certificate.lean`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ctaid {
    place: usize,
    load: usize,
    later: BTreeSet<usize>,
}

/// A way that the rules of an mbarrier's rounds refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Stuck {
    /// The place it comes from.
    pub from: usize,
    /// The place it goes to.
    pub to: usize,
    /// The round a thread may take it in.
    pub round: Round,
    /// What it does.
    pub event: Event,
}

impl Mbarrier {
    /// The round a thread is in past a way that does `event` from `round`, if the rules let it take the way, of an
    /// mbarrier of one round if `single`: as `Round.step` of `lean/Kernite/Rounds.lean` has it. An mbarrier
    /// of one round, of an arrival that runs at most once on a thread's way, as each of its copies does, completes no
    /// round but the first, of parity 0, which a thread may wait for though it passed no arrival.
    pub fn step(&self, round: Round, event: Option<Event>, single: bool) -> Option<Round> {
        let Round { odd, stage } = round;
        let bytes = |issued: u64| -> i128 {
            self.copies.iter().enumerate().filter(|&(i, _)| i < 64 && issued >> i & 1 == 1).map(|(_, c)| c.bytes).sum()
        };
        let armed = |odd, arrival, issued| Some(Round { odd, stage: Stage::Armed { arrival, issued } });
        let seen = |passed, reached, unfenced| Some(Round { odd, stage: Stage::Seen { passed, reached, unfenced } });
        let fresh = matches!(stage, Stage::Fresh | Stage::Seen { passed: true, reached: false, .. });
        match (event, stage) {
            (None, _) => Some(round),
            (Some(Event::Arrives(i)), _) if fresh => armed(!odd, Some(i), 0),
            (Some(Event::Arrives(i)), Stage::Armed { arrival: None, issued }) => armed(!odd, Some(i), issued),
            (Some(Event::Copies(i)), _) if fresh && i < 64 => armed(odd, None, 1 << i),
            (Some(Event::Copies(i)), Stage::Armed { arrival, issued }) if i < 64 && issued >> i & 1 == 0 => {
                armed(odd, arrival, issued | 1 << i)
            }
            (Some(Event::Completes(parity)), Stage::Armed { arrival: Some(a), issued })
                if self.arrives.get(a).is_some_and(|a| a.bytes == bytes(issued)) && (parity == 0) == odd =>
            {
                seen(false, false, false)
            }
            (Some(Event::Completes(parity)), Stage::Seen { passed: false, .. }) if (parity == 0) == odd => Some(round),
            (Some(Event::Completes(0)), Stage::Fresh) if single => seen(false, false, false),
            (Some(Event::Barrier), Stage::Seen { unfenced, .. }) => seen(true, unfenced, unfenced),
            (Some(Event::Fences), Stage::Seen { passed, reached, .. }) => seen(passed, reached, false),
            (Some(Event::Barrier | Event::Fences), _) => Some(round),
            (Some(Event::Reaches), Stage::Seen { passed, .. }) => seen(passed, true, true),
            _ => None,
        }
    }
}

/// An access of a variable of shared memory.
#[derive(Clone, Debug)]
struct Shared {
    name: String,
    place: usize,
    reach: Reach,
    /// The bytes of the variable, and what it starts at a multiple of.
    size: Number,
    align: i128,
    /// What its address is a multiple of: its own bytes, as most accesses of a GPU's are, or 16 for a copy in bulk.
    need: i128,
}

/// The barriers of the kernel, and how its threads of a block may part: what [`unequal`](crate::unequal) and
/// [`races`](crate::races) are given and say. Each is an item's.
#[derive(Clone, Debug, Default)]
struct Together {
    waits: Vec<usize>,
    /// The items at which the threads of a warp work together.
    warps: Vec<usize>,
    /// The numbers each guarded jump compares, where kernite follows them.
    decides: Vec<(usize, [Number; 2])>,
    /// The loops each item is in, by their heads.
    loops: Vec<Vec<usize>>,
    /// The items the threads of a block may not all run as often.
    parted: Vec<usize>,
    /// The items the threads of a warp may not all run as often, where they are not those of a block's, and the
    /// guarded jumps that part a block by warps, each with what it compares, as [`by_warps`](crate::by_warps) gives it.
    warp_parted: Option<Vec<usize>>,
    splits: Vec<(usize, Number)>,
    /// Where the ways of each guarded jump meet again, if they do.
    joins: BTreeMap<usize, Option<usize>>,
    /// The copies of shared memory, `cp.async`, by their items, each with whether a guard is on it.
    copies: BTreeMap<usize, bool>,
    /// The items that commit the copies started since the last to a group, and those that wait for the groups but the
    /// last that many.
    commits: Vec<usize>,
    groups: Vec<(usize, i64)>,
    /// The copies that may be in flight before each item, as [`pending`](crate::pending) gives them.
    pending: Vec<Option<Pending>>,
    /// The items of the copies in bulk, of shared memory to global memory, of groups of their own, and those that
    /// commit them and wait for their groups.
    bulk: BTreeSet<usize>,
    bulk_commits: Vec<usize>,
    bulk_groups: Vec<(usize, i64)>,
    /// The barriers of the cluster, by the items of their waits, `barrier.cluster.wait`, and the items the threads of a
    /// cluster may not all run as often.
    cluster_waits: Vec<usize>,
    cluster_parted: Vec<usize>,
}

impl Certificate {
    /// The certificate of `p`, whose ways say what `says` says, as [`facts`](crate::facts) takes it, and at whose items
    /// `held` holds.
    pub fn new<Op>(
        p: &Program<Op>,
        says: impl Fn(usize) -> [Option<Number>; 2],
        held: &[Option<Vec<Number>>],
    ) -> Certificate {
        let items = p.body.len();
        // What holds at each item: at a label or a note, what holds at the instruction after it.
        let mut at: Vec<Option<&Vec<Number>>> = vec![None; items];
        let mut next = None;
        for (i, item) in p.body.iter().enumerate().rev() {
            if let Item::Inst(_) = item {
                next = held.get(i).and_then(Option::as_ref);
            }
            if let Some(slot) = at.get_mut(i) {
                *slot = next;
            }
        }
        let mut edges = BTreeMap::new();
        for (i, to, jumps) in cfg::edges(p) {
            if at.get(i).is_none_or(Option::is_none) {
                continue;
            }
            let said = match p.body.get(i) {
                Some(Item::Inst(inst)) => {
                    let [taken, on] = says(i);
                    if jumps { taken.filter(|_| matches!(inst.flow, Flow::Branch(_))) } else { on }
                }
                _ => None,
            };
            ways(&mut edges, 2 * i, 2 * to, said);
        }
        let facts = at.iter().enumerate().filter_map(|(i, held)| Some((2 * i, (*held)?.clone()))).collect();
        let (pointers, accesses, numbers) = (BTreeMap::new(), vec![], vec![]);
        let (shared, together) = (vec![], Together::default());
        Certificate {
            items,
            edges,
            facts,
            pointers,
            accesses,
            numbers,
            shared,
            together,
            early: None,
            mbarriers: vec![],
            cancels: (vec![], vec![], vec![]),
            common: BTreeMap::new(),
            votes: BTreeSet::new(),
            stores: vec![],
            remote: vec![],
            stops: vec![],
        }
    }

    /// The ends under a guard, `@p ret`, at the items `stops`, each with what the way on from it says, if kernite
    /// follows the guard: a thread ends there where that fails.
    pub fn stops(&mut self, stops: Vec<(usize, Option<Number>)>) {
        self.stops = stops.into_iter().map(|(at, on)| (2 * at, on)).collect();
    }

    /// Pointer parameter `i`, to elements of `size` bytes, each at a multiple of `align`, which the kernel may write if
    /// `writable`, and reaches by atomics alone if `atomic`.
    pub fn pointer(&mut self, i: usize, size: i128, align: i128, writable: bool, atomic: bool) {
        self.pointers.insert(i, (size, align, writable, atomic));
    }

    /// A load or a store of the memory a pointer is lent. One with a guard runs at a place of its own, after what the
    /// guard says.
    pub fn access(&mut self, access: Lent) {
        self.place(access.at, access.guard.as_ref(), None);
        self.accesses.push(access);
    }

    /// A load or a store `name` of the shared memory of a block at item `at`, under `guard`, which reaches `reach` of a
    /// variable of `size` bytes at a multiple of `align`, at an address that is a multiple of `need`.
    pub fn shared(
        &mut self,
        name: String,
        at: usize,
        guard: Option<&Number>,
        reach: Reach,
        (size, align): (Number, i128),
        need: i128,
    ) {
        let place = self.place(at, guard, None);
        self.shared.push(Shared { name, place, reach, size, align, need });
    }

    /// A load `name` of the shared memory of the block of rank `rank` in the cluster, at item `at`, under `guard`, which
    /// reaches `reach` of a variable of `size` bytes at a multiple of `align`, at an address that is a multiple of its
    /// bytes; and the places after it on some way with no barrier of the cluster between, `after`. Its place.
    pub fn remote(
        &mut self,
        (name, at, guard): (String, usize, Option<&Number>),
        reach: Reach,
        (size, align): (Number, i128),
        rank: Number,
    ) -> usize {
        let place = self.place(at, guard, None);
        let need = reach.bytes();
        self.remote.push((Shared { name, place, reach, size, align, need }, rank, BTreeSet::new()));
        place
    }

    /// The barriers of the cluster, at the items `waits` of their waits, and which items `apart` says the threads of a
    /// cluster may not all run as often; and for each load of another block's shared memory, by its place, the places
    /// after it on some way with no barrier of the cluster between.
    pub fn cluster(&mut self, waits: Vec<usize>, apart: &[Option<usize>], after: &BTreeMap<usize, BTreeSet<usize>>) {
        self.together.cluster_waits = waits;
        self.together.cluster_parted = apart.iter().enumerate().filter_map(|(i, split)| split.map(|_| i)).collect();
        for (load, _, later) in &mut self.remote {
            later.clone_from(after.get(&load.place).unwrap_or(&BTreeSet::new()));
        }
    }

    /// The place where an instruction of item `at` runs, under `guard`: with a guard, a place of its own after what the
    /// guard says. Where `skips` says what holds where the guard does not, the way past it says that.
    pub fn place(&mut self, at: usize, guard: Option<&Number>, skips: Option<&Number>) -> usize {
        let before = 2 * at;
        let Some(guard) = guard else { return before };
        if let Some(skips) = skips
            && let Some(past) = self.edges.get_mut(&(before, before + 2))
            && !past.contains(skips)
        {
            past.push(skips.clone());
        }
        if !self.edges.contains_key(&(before, before + 1)) {
            ways(&mut self.edges, before, before + 1, Some(guard.clone()));
            if at + 1 < self.items {
                ways(&mut self.edges, before + 1, before + 2, None);
            }
            let mut there = self.held(before).to_vec();
            there.push(guard.clone());
            self.facts.push((before + 1, there));
        }
        before + 1
    }

    /// The barriers of `p` at the items `waits`, the instructions at which the threads of a warp work together at the
    /// items `warps`, the guarded jumps and ends `splits`, which of its items `apart` says the threads of a block may not
    /// all run as often, and the loops each item is in.
    ///
    /// # Errors
    ///
    /// As [`forward`](crate::forward) says.
    pub fn barriers<Op>(
        &mut self,
        p: &Program<Op>,
        (waits, warps): (Vec<usize>, Vec<usize>),
        splits: &[Split],
        apart: &[Option<usize>],
        loops: &[Vec<usize>],
    ) -> Result<(), Error> {
        let leaves: Vec<usize> = splits.iter().filter(|s| s.ends).map(|s| s.at).collect();
        let mut joins = BTreeMap::new();
        let mut decides = vec![];
        for split in splits.iter().filter(|s| !s.ends) {
            joins.insert(split.at, meets_at(p, split.at, &leaves)?);
            decides.extend(split.compared.clone().map(|compared| (split.at, compared)));
        }
        let parted = apart.iter().enumerate().filter_map(|(i, split)| split.map(|_| i)).collect();
        // What `copies` said is kept.
        let copies = std::mem::take(&mut self.together);
        self.together = Together { waits, warps, decides, loops: loops.to_vec(), parted, joins, ..copies };
        Ok(())
    }

    /// That the threads of each warp of one row part at the items `apart` alone, as [`unequal`](crate::unequal) says of
    /// them, where those of a block part at more: at the guarded jumps `splits` too, each with what it compares, as
    /// [`by_warps`](crate::by_warps) gives it.
    pub fn warps(&mut self, apart: &[Option<usize>], splits: Vec<(usize, Number)>) {
        let parted = apart.iter().enumerate().filter_map(|(i, split)| split.map(|_| i)).collect();
        (self.together.warp_parted, self.together.splits) = (Some(parted), splits);
    }

    /// The copies of shared memory, `cp.async`, at the items `copies`, each with whether a guard is on it; the items
    /// that commit them to groups, `commits`, and that wait for groups but the last that many, `groups`; and the copies
    /// that may be in flight before each item, `pending`.
    pub fn copies(
        &mut self,
        copies: BTreeMap<usize, bool>,
        (commits, groups): (Vec<usize>, Vec<(usize, i64)>),
        pending: Vec<Option<Pending>>,
    ) {
        let t = &mut self.together;
        (t.copies, t.commits, t.groups, t.pending) = (copies, commits, groups, pending);
    }

    /// That the copies at the items `bulk`, among the [`copies`](Certificate::copies), are in bulk, of shared memory
    /// to global memory, which the items `commits` commit to groups of their own, and `groups` wait for each but the
    /// last that many of.
    pub fn bulk(&mut self, bulk: BTreeSet<usize>, (commits, groups): (Vec<usize>, Vec<(usize, i64)>)) {
        let t = &mut self.together;
        (t.bulk, t.bulk_commits, t.bulk_groups) = (bulk, commits, groups);
    }

    /// That the kernel waits for the grids before it at the items `waits`, and that one of them comes before each access
    /// of global memory, on every way to it, if `waited` says so: for each item, whether a wait comes before it on every
    /// way, as [`waited`](crate::waited) gives it. Whether it does, of a kernel that waits somewhere.
    pub fn early(&mut self, waits: Vec<usize>, waited: &[Option<bool>]) -> bool {
        // A label or a note is waited where the instruction after it is.
        let mut at = vec![false; self.items];
        let mut next = false;
        for i in (0..self.items).rev() {
            if let Some(Some(is)) = waited.get(i) {
                next = *is;
            }
            if let Some(slot) = at.get_mut(i) {
                *slot = next;
            }
        }
        let every = !waits.is_empty() && self.accesses.iter().all(|a| at.get(a.at).copied().unwrap_or(false));
        if every {
            let items = at.iter().enumerate().filter_map(|(i, &is)| is.then_some(i)).collect();
            self.early = Some((waits, items));
        }
        every
    }

    /// Whether the kernel waits for the grids before it before each access of global memory, as [`early`] found.
    ///
    /// [`early`]: Certificate::early
    pub fn waits_first(&self) -> bool {
        self.early.is_some()
    }

    /// A number that the instruction `name` at item `at` works out, which must not wrap past what `bits` bits hold.
    pub fn works(&mut self, name: &str, at: usize, number: &Number, bits: u32) {
        self.numbers.push((format!("`{name}` at item {at}"), at, number.clone(), bits));
    }

    /// The certificate as a module of Lean, of the kernel `name`, whose parts `proof` kept and whose launches hold
    /// `requires`; a GPU kernel's if `gpu`, whose accesses are of whole elements besides.
    pub fn lean(&self, name: &str, proof: &Proof, requires: &[Requirement], gpu: bool) -> String {
        let mut out = String::new();
        let edges = self.edges.iter().map(|(&(from, to), says)| format!("⟨{from}, {to}, {}⟩", self.polys(says)));
        let edges: Vec<String> = edges.collect();
        let facts = self.facts.iter().filter(|(_, held)| !held.is_empty());
        let facts: Vec<String> = facts.map(|(at, held)| format!("({at}, {})", self.polys(held))).collect();
        let most = self.pointers.keys().next_back().map_or(0, |&i| i + 1);
        let pointers: Vec<String> = (0..most)
            .map(|i| {
                let (size, align, writable, atomic) = self.pointers.get(&i).copied().unwrap_or((1, 1, false, false));
                format!("⟨{size}, {align}, {writable}, {atomic}⟩")
            })
            .collect();
        let accesses: Vec<String> = self
            .accesses
            .iter()
            .map(|a| {
                format!(
                    "⟨\"{} at item {}\", {}, {}, {}, {}, {}, {}, {}⟩",
                    a.name,
                    a.at,
                    2 * a.at + usize::from(a.guard.is_some()),
                    a.pointer,
                    self.poly(&a.offset),
                    a.bytes,
                    a.need,
                    a.write,
                    a.atomic
                )
            })
            .collect();
        let parts: Vec<String> = proof
            .parts()
            .map(|(pointer, f)| {
                let axes: Vec<String> =
                    f.axes.iter().map(|(t, b)| format!("⟨{}, {}⟩", self.poly(t), self.poly(b))).collect();
                let order: Vec<String> = f.order.iter().map(|(d, block)| format!("({d}, {block})")).collect();
                let pin = |&(index, at): &(Atom, i128)| format!("({}, {})", self.atom(Term::Its(index)), integer(at));
                let pins: Vec<String> = f.pins.iter().map(pin).collect();
                let (shift, axes, order, pins) =
                    (self.poly(&f.shift), axes.join(", "), order.join(", "), pins.join(", "));
                format!("({pointer}, ⟨{shift}, {axes}, [{order}], [{pins}], {}⟩)", integer(f.top))
            })
            .collect();
        let (conditions, laid) = conditions(requires);
        let whole = requires.iter().any(|r| r.why == Why::Warps);
        let rows = match requires.iter().any(|r| r.why == Why::Rows) {
            true => "  rows := true\n",
            false => "",
        };
        let numbers: Vec<String> = self
            .numbers
            .iter()
            .map(|(name, at, number, bits)| format!("⟨\"{name}\", {}, {}, {bits}⟩", 2 * at, self.poly(number)))
            .collect();
        let list = |items: &[String]| format!("[{}]", items.join(",\n    "));
        let together = self.together().map_or_else(String::new, |t| format!("  together := {t}\n"));
        let mbarriers = self.mbarriers_lean();
        let stores = self.stores_lean();
        let covers = self.covers_lean();
        // The places of the waited items: each item's, and the one under its guard, where a way comes to that.
        let early = self.early.as_ref().map_or_else(String::new, |(waits, items)| {
            let places = self.edges.keys().flat_map(|&(from, to)| [from, to]).collect::<BTreeSet<usize>>();
            let waited = places.into_iter().filter(|&place| items.contains(&(place / 2))).map(|p| p.to_string());
            let waits = waits.iter().map(|w| (2 * w).to_string());
            format!(
                "  grids := [{}]\n  waited := some [{}]\n",
                waits.collect::<Vec<_>>().join(", "),
                waited.collect::<Vec<_>>().join(", ")
            )
        });
        let _ = write!(
            out,
            "import Kernite.Certificate\nopen Kernite Kernite.Certificate\nset_option maxRecDepth 100000\n\
             set_option maxHeartbeats 0\n\n\
             /- `{name}`, as kernite proved it. -/\n\
             namespace Certified\n\n\
             def certificate : Grid := {{\n\
             \x20 entry := 0\n\
             \x20 edges := {}\n\
             \x20 facts := {}\n\
             \x20 pointers := {}\n\
             \x20 accesses := {}\n\
             \x20 parts := {}\n\
             \x20 conditions := {conditions}\n\
             \x20 laid := {laid}\n\
             \x20 whole := {whole}\n{rows}\
             \x20 numbers := {}\n{together}{early}{mbarriers}{stores}{covers}  }}\n\n\
             /- Where this reports nothing, the checks hold, and `Grid.sound` says that then the kernel is safe.\n\
             Lean's compiler runs them: what it says is trusted as the compiler is, and no theorem of Lean's\n\
             kernel states it. -/\n\
             #eval Check.report (certificate.checks {gpu})\n\n\
             end Certified\n",
            list(&edges),
            list(&facts),
            list(&pointers),
            list(&accesses),
            list(&parts),
            list(&numbers),
        );
        out
    }

    /// The numbers of their own that the threads of a block have the same, by item and variable, each with the numbers
    /// it is worked out from and the rounds of each loop around it, and those of them, `votes`, that the threads of a
    /// warp alone have the same: `Grid.Decided` of `lean/Kernite/Certificate.lean` takes threads of one block, or of
    /// one warp, for which these are the same to have it the same.
    pub fn common(&mut self, common: BTreeMap<(usize, u32), Vec<Number>>, votes: BTreeSet<(usize, u32)>) {
        (self.common, self.votes) = (common, votes);
    }

    /// Whether the kernel has barriers or accesses of shared memory, which the threads of a block reach together.
    fn shares(&self) -> bool {
        let t = &self.together;
        !(self.shared.is_empty() && t.waits.is_empty() && t.warps.is_empty() && self.remote.is_empty())
    }

    /// The barriers and the accesses of shared memory, as Lean writes them, if the kernel has any.
    fn together(&self) -> Option<String> {
        let t = &self.together;
        if !self.shares() {
            return None;
        }
        // The places after each, and the bodies that run under a guard.
        let mut after: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(from, to) in self.edges.keys() {
            after.entry(from).or_default().push(to);
        }
        let guarded: BTreeSet<usize> =
            self.edges.keys().filter(|(a, b)| a % 2 == 0 && *b == a + 1).map(|e| e.0).collect();
        let successors = |u: usize| after.get(&u).map_or(&[][..], Vec::as_slice);
        let waits: BTreeSet<usize> = t.waits.iter().map(|i| 2 * i).collect();
        let jumps = after.iter().filter(|(_, to)| to.len() > 1).map(|(&u, _)| {
            let (join, region) = match guarded.contains(&u) {
                true => ((u + 2 < 2 * self.items).then_some(u + 2), vec![u + 1]),
                false => {
                    let join = t.joins.get(&(u / 2)).copied().flatten().map(|item| 2 * item);
                    let mut region = BTreeSet::new();
                    let mut todo = successors(u).to_vec();
                    while let Some(place) = todo.pop() {
                        if Some(place) != join && region.insert(place) {
                            todo.extend(successors(place));
                        }
                    }
                    (join, region.into_iter().collect())
                }
            };
            let join = join.map_or_else(|| "none".to_string(), |j| format!("some {j}"));
            format!("⟨{u}, {join}, {}⟩", numbers(&region))
        });
        let jumps: Vec<String> = jumps.collect();
        let bodies = guarded.iter().map(|u| u + 1);
        let parted: Vec<usize> = t.parted.iter().map(|i| 2 * i).chain(bodies.clone()).collect();
        // Where a warp's threads part at fewer places than a block's, the guarded bodies are parted for them too.
        let by_warps = t.warp_parted.as_ref().map_or_else(String::new, |apart| {
            let apart: Vec<usize> = apart.iter().map(|i| 2 * i).chain(bodies.clone()).collect();
            let splits: Vec<String> =
                t.splits.iter().map(|(at, f)| format!("({}, {})", 2 * at, self.poly(f))).collect();
            format!("\n    warpParted := some {}\n    splits := [{}]", numbers(&apart), splits.join(", "))
        });
        let mut loops: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (item, heads) in t.loops.iter().enumerate() {
            for &head in heads {
                let places = loops.entry(head).or_default();
                places.push(2 * item);
                places.extend(guarded.contains(&(2 * item)).then_some(2 * item + 1));
            }
        }
        let loops: Vec<String> = loops.iter().map(|(head, places)| format!("({head}, {})", numbers(places))).collect();
        let decides: Vec<String> = t.decides.iter().map(|(at, c)| format!("({}, {})", 2 * at, self.polys(c))).collect();
        let commons = match self.common.is_empty() {
            true => String::new(),
            false => {
                let each =
                    self.common.iter().map(|(&(at, var), from)| format!("({}, {})", own(at, var), self.polys(from)));
                let votes = match self.votes.is_empty() {
                    true => String::new(),
                    false => {
                        let votes: Vec<String> = self.votes.iter().map(|&(at, var)| own(at, var).to_string()).collect();
                        format!("\n    votes := [{}]", votes.join(", "))
                    }
                };
                format!("\n    commons := [{}]{votes}", each.collect::<Vec<_>>().join(", "))
            }
        };
        let accesses: Vec<String> = self.shared.iter().map(|a| self.shared_access(a)).collect();
        let since = self.since_lean(&waits);
        // The barriers of the cluster, and the loads of another block's shared memory.
        let cluster = match t.cluster_waits.is_empty() && self.remote.is_empty() {
            true => String::new(),
            false => {
                let waits: BTreeSet<usize> = t.cluster_waits.iter().map(|i| 2 * i).collect();
                let parted: Vec<usize> = t.cluster_parted.iter().map(|i| 2 * i).chain(bodies.clone()).collect();
                let remote: Vec<String> = self
                    .remote
                    .iter()
                    .map(|(a, rank, after)| {
                        let after: Vec<usize> = after.iter().copied().collect();
                        format!("⟨{}, {}, {}⟩", self.shared_access(a), self.poly(rank), numbers(&after))
                    })
                    .collect();
                format!(
                    "\n    cluster := {{\n      waits := {}\n      parted := {}\n      since := {}\n      \
                     remote := [{}] }}",
                    numbers(&waits.iter().copied().collect::<Vec<_>>()),
                    numbers(&parted),
                    self.since_lean(&waits),
                    remote.join(",\n        ")
                )
            }
        };
        let waits: Vec<usize> = waits.into_iter().collect();
        let warps: Vec<usize> = t.warps.iter().map(|i| 2 * i).collect();
        Some(format!(
            "{{\n    accesses := [{}]\n    waits := {}\n    warps := {}\n    decides := [{}]\n    loops := [{}]\n    \
             parted := {}{by_warps}\n    jumps := [{}]\n    since := {}{}{cluster}{commons} }}",
            accesses.join(",\n      "),
            numbers(&waits),
            numbers(&warps),
            decides.join(", "),
            loops.join(", "),
            numbers(&parted),
            jumps.join(", "),
            since,
            self.flight()
        ))
    }

    /// The barriers at the places `waits` that a thread may have passed last at each place, as Lean writes them: none
    /// for the entry, which no barrier comes before.
    fn since_lean(&self, waits: &BTreeSet<usize>) -> String {
        let since: Vec<String> = self
            .since(waits)
            .iter()
            .map(|(place, barriers)| {
                let barriers: Vec<String> =
                    barriers.iter().map(|b| b.map_or_else(|| "none".to_string(), |b| format!("some {b}"))).collect();
                format!("({place}, [{}])", barriers.join(", "))
            })
            .collect();
        format!("[{}]", since.join(", "))
    }

    /// The barriers at the places `waits` that a thread may have passed last at each place that a way comes to: none
    /// for the entry, which no barrier comes before.
    pub fn since(&self, waits: &BTreeSet<usize>) -> BTreeMap<usize, BTreeSet<Option<usize>>> {
        let mut since: BTreeMap<usize, BTreeSet<Option<usize>>> = BTreeMap::from([(0, BTreeSet::from([None]))]);
        let mut grown = true;
        while grown {
            grown = false;
            for &(from, to) in self.edges.keys() {
                let passed = match waits.contains(&from) {
                    true => BTreeSet::from([Some(from)]),
                    false => since.get(&from).cloned().unwrap_or_default(),
                };
                let there = since.entry(to).or_default();
                let size = there.len();
                there.extend(passed);
                grown |= there.len() != size;
            }
        }
        since
    }

    /// The copies of shared memory in flight, as Lean writes them, if the kernel has any: each copy by the place of
    /// its access, the places that commit and wait, and the copies at each place that a way comes to, which are those
    /// before its item.
    fn flight(&self) -> String {
        let t = &self.together;
        if t.copies.is_empty() {
            return String::new();
        }
        let copy = |item: usize| 2 * item + usize::from(t.copies.get(&item).copied().unwrap_or(false));
        let copies: Vec<usize> = t.copies.keys().map(|&c| copy(c)).collect();
        let commits: Vec<usize> = t.commits.iter().map(|i| 2 * i).collect();
        let groups: Vec<String> = t.groups.iter().map(|(i, n)| format!("({}, {n})", 2 * i)).collect();
        let bulk = if t.bulk.is_empty() {
            String::new()
        } else {
            let places: Vec<usize> = t.bulk.iter().map(|&c| copy(c)).collect();
            let commits: Vec<usize> = t.bulk_commits.iter().map(|i| 2 * i).collect();
            let groups: Vec<String> = t.bulk_groups.iter().map(|(i, n)| format!("({}, {n})", 2 * i)).collect();
            format!(
                "\n    bulk := {}\n    bulkCommits := {}\n    bulkGroups := [{}]",
                numbers(&places),
                numbers(&commits),
                groups.join(", ")
            )
        };
        let places: BTreeSet<usize> = self.edges.keys().flat_map(|&(from, to)| [from, to]).collect();
        let pending = places.iter().filter_map(|&place| {
            let held = t.pending.get(place / 2)?.as_ref().filter(|held| !held.is_empty())?;
            let held: Vec<String> =
                held.iter().map(|(&c, &n)| format!("({}, {})", copy(c), integer(i128::from(n)))).collect();
            Some(format!("({place}, [{}])", held.join(", ")))
        });
        format!(
            "\n    copies := {}\n    commits := {}\n    groups := [{}]\n    pending := [{}]{bulk}",
            numbers(&copies),
            numbers(&commits),
            groups.join(", "),
            pending.collect::<Vec<_>>().join(", ")
        )
    }

    /// One access of shared memory, as Lean writes it: the address is what is the same for the threads of a block and
    /// a step times the thread's index along each axis, if it is so and the steps are numbers known now; and else a
    /// shift of all of it, which no two threads' accesses of one variable are apart by. Then the least index along
    /// each axis of the threads that make it, and the most where the compares say one.
    fn shared_access(&self, a: &Shared) -> String {
        let Reach { array, ref at, bytes, write, atomic, from, to } = a.reach;
        let (shift, steps) = affine(at)
            .and_then(|(shift, steps)| Some((shift, constants(&steps)?)))
            .unwrap_or_else(|| (at.clone(), [0; 3]));
        let axes = |each: [String; 3]| format!("⟨{}⟩", each.join(", "));
        let to = to.map(|to| to.map_or_else(|| "none".to_string(), |to| format!("some {}", integer(to))));
        let need = a.need;
        format!(
            "⟨\"{} at place {}\", {}, ⟨{array}, {}, {}, {bytes}, {write}, {atomic}, {}, {}⟩, {}, {}, {}, {need}⟩",
            a.name,
            a.place,
            a.place,
            self.poly(&shift),
            axes(steps.map(integer)),
            axes(from.map(integer)),
            axes(to),
            self.poly(at),
            self.poly(&a.size),
            a.align
        )
    }

    /// What holds at place `at`, as far as the compares say.
    pub fn held(&self, at: usize) -> &[Number] {
        self.facts.iter().find(|(place, _)| *place == at).map_or(&[], |(_, held)| held)
    }

    /// The places that a way comes to or goes from, and the entry.
    fn places(&self) -> BTreeSet<usize> {
        self.edges.keys().flat_map(|&(from, to)| [from, to]).chain([0]).collect()
    }

    /// The places of the kernel's accesses of shared memory, each with the variable it reaches, by its place among the
    /// kernel's memory.
    pub fn shared_places(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.shared.iter().map(|a| (a.place, a.reach.array))
    }

    /// The places of the accesses of shared memory that write, each with the variable it writes.
    pub fn shared_writes(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.shared.iter().filter(|a| a.reach.write).map(|a| (a.place, a.reach.array))
    }

    /// The places of the accesses of global memory, each with the pointer whose memory it reaches.
    pub fn global_places(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.accesses.iter().map(|a| (2 * a.at + usize::from(a.guard.is_some()), a.pointer))
    }

    /// The ways out of place `from`, each by the place it goes to.
    pub fn ways_out(&self, from: usize) -> impl Iterator<Item = usize> + '_ {
        self.edges.keys().filter(move |&&(u, _)| u == from).map(|&(_, w)| w)
    }

    /// The ways into place `to`, each by the place it comes from.
    pub fn ways_in(&self, to: usize) -> impl Iterator<Item = usize> + '_ {
        self.edges.keys().filter(move |&&(_, w)| w == to).map(|&(u, _)| u)
    }

    /// The places that a way out of `from` comes before on every way to each, of the ways that the first thread of a
    /// block may take if `first`: none that says what its index, 0 along each axis, does not hold.
    pub fn after(&self, from: impl Fn(usize, usize) -> bool, first: bool) -> BTreeSet<usize> {
        let ways: Vec<(usize, usize)> =
            self.edges.iter().filter(|(_, says)| !first || !says.iter().any(fails_first)).map(|(&e, _)| e).collect();
        let mut after: BTreeSet<usize> = self.places().into_iter().filter(|&p| p != 0).collect();
        loop {
            let out: Vec<usize> = ways
                .iter()
                .filter(|&&(u, w)| after.contains(&w) && !from(u, w) && !after.contains(&u))
                .map(|&(_, w)| w)
                .collect();
            if out.is_empty() {
                return after;
            }
            for w in out {
                after.remove(&w);
            }
        }
    }

    /// The places that a way out of `from` comes before on some way to each, on which no way that `stop` says is after
    /// it.
    pub fn later(&self, from: impl Fn(usize, usize) -> bool, stop: impl Fn(usize, usize) -> bool) -> BTreeSet<usize> {
        let mut later = BTreeSet::new();
        loop {
            let new: Vec<usize> = self
                .edges
                .keys()
                .filter(|&&(u, w)| !later.contains(&w) && (from(u, w) || later.contains(&u)) && !stop(u, w))
                .map(|&(_, w)| w)
                .collect();
            if new.is_empty() {
                return later;
            }
            later.extend(new);
        }
    }

    /// What the ways of the kernel say of mbarrier `m`, whose block waits at the barriers at places `barriers`: see
    /// [`Flowed`]. The ways that the rules of its rounds refuse, each in each round a thread may take it in.
    pub fn flowed(&self, m: &Mbarrier, barriers: &BTreeSet<usize>) -> (Flowed, Vec<Stuck>) {
        let inited = self.after(|u, _| m.inits.contains(&u), true);
        let fenced = self.after(|u, _| m.fences.contains(&u) && inited.contains(&u), true);
        let ready = self.after(|u, _| barriers.contains(&u) && fenced.contains(&u), false);
        let completes = |u, w| m.completes.iter().any(|&(a, b, _)| (a, b) == (u, w));
        let copies: BTreeSet<usize> = m.copies.iter().map(|c| c.place).collect();
        let flight = self.later(|u, _| copies.contains(&u), completes);
        let armed = m.arrives.iter().map(|a| a.place).chain(copies.iter().copied());
        let later: BTreeMap<usize, BTreeSet<usize>> =
            m.inits.iter().copied().chain(armed).map(|p| (p, self.later(|u, _| u == p, |_, _| false))).collect();
        let once = |p: &usize| later.get(p).is_none_or(|after| !after.contains(p));
        let single = m.arrives.len() == 1 && m.arrives.iter().map(|a| a.place).chain(copies).all(|p| once(&p));
        let (rounds, stuck) = self.rounds(m, barriers, single);
        (Flowed { inited, fenced, ready, rounds, flight, later, single }, stuck)
    }

    /// The rounds of mbarrier `m` that a thread may be in at each place, from the entry, where its block waits at the
    /// barriers at places `barriers`; and the ways that the rules refuse, in order.
    fn rounds(
        &self,
        m: &Mbarrier,
        barriers: &BTreeSet<usize>,
        single: bool,
    ) -> (BTreeMap<usize, BTreeSet<Round>>, Vec<Stuck>) {
        let item = |p: usize| p / 2 * 2;
        let copied = |array: usize| m.copies.iter().any(|c| c.array == array);
        let event = |u: usize, w: usize| {
            if let Some(i) = m.arrives.iter().position(|a| item(a.place) == u) {
                Some(Event::Arrives(i))
            } else if let Some(i) = m.copies.iter().position(|c| item(c.place) == u) {
                Some(Event::Copies(i))
            } else if let Some(&(.., parity)) = m.completes.iter().find(|&&(a, b, _)| (a, b) == (u, w)) {
                Some(Event::Completes(parity))
            } else if barriers.contains(&u) {
                Some(Event::Barrier)
            } else if m.proxies.contains(&u) {
                Some(Event::Fences)
            } else {
                self.shared.iter().any(|a| a.place == u && copied(a.reach.array)).then_some(Event::Reaches)
            }
        };
        let mut out: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(u, w) in self.edges.keys() {
            out.entry(u).or_default().push(w);
        }
        let start = Round { odd: false, stage: Stage::Fresh };
        let mut rounds: BTreeMap<usize, BTreeSet<Round>> = BTreeMap::from([(0, BTreeSet::from([start]))]);
        let mut stuck = BTreeSet::new();
        let mut work = vec![(0, start)];
        while let Some((u, round)) = work.pop() {
            for &w in out.get(&u).into_iter().flatten() {
                let event = event(u, w);
                match (m.step(round, event, single), event) {
                    (Some(next), _) if rounds.entry(w).or_default().insert(next) => work.push((w, next)),
                    (Some(_), _) | (None, None) => {}
                    (None, Some(event)) => {
                        stuck.insert(Stuck { from: u, to: w, round, event });
                    }
                }
            }
        }
        (rounds, stuck.into_iter().collect())
    }

    /// The mbarriers of the kernel, each with what [`flowed`](Certificate::flowed) found of it, and the places of their
    /// copies that ask to cancel a launch, `clusterlaunchcontrol.try_cancel`.
    pub fn mbarriers(&mut self, mbarriers: Vec<(Mbarrier, Flowed)>) {
        self.mbarriers = mbarriers;
    }

    /// That the kernel asks to cancel a launch, `clusterlaunchcontrol.try_cancel`, at the places of `asks`, each with
    /// the shared variable it writes its answer to; that `jumps`, each by its item, whether it jumps where the answer
    /// says the ask canceled one, and the item of the load of the answer, go that way where it did; and that it asks
    /// for the block whose launch one canceled, `get_first_ctaid`, at `ctaids`, each by its item and that of the load
    /// of the answer, if it is one. A jump goes no way where an ask canceled one unless it goes two ways, its load is
    /// of the variable that every ask writes, and the load comes after each ask on every way from it to the jump.
    ///
    /// # Errors
    ///
    /// The ask that may come to an ask on a way that takes no way where one canceled a launch, or the ask for the block
    /// whose launch one canceled that may come after its load on such a way.
    pub fn cancels(
        &mut self,
        asks: &[(usize, usize)],
        jumps: &[(usize, bool, usize)],
        ctaids: &[(usize, Option<usize>)],
    ) -> Result<(), Unasked> {
        let mut after: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(from, to) in self.edges.keys() {
            after.entry(from).or_default().push(to);
        }
        // The places after `p` on some way that takes no way that `stop` says: `Grid.closedFrom` holds of them.
        let later = |p: usize, stop: &dyn Fn(usize, usize) -> bool| {
            let mut later = BTreeSet::new();
            let mut todo = vec![p];
            while let Some(u) = todo.pop() {
                for &w in after.get(&u).into_iter().flatten() {
                    if !stop(u, w) && later.insert(w) {
                        todo.push(w);
                    }
                }
            }
            later
        };
        // The places of the loads of the variable that every ask writes its answer to.
        let answers: BTreeSet<usize> =
            self.shared_places().filter(|&(_, a)| asks.iter().all(|&(_, b)| a == b)).map(|(p, _)| p).collect();
        let mut canceled = vec![];
        for &(item, taken, load) in jumps {
            let (src, load) = (2 * item, 2 * load);
            let ways = after.get(&src).map_or(&[][..], Vec::as_slice);
            let Some(&dst) = ways.iter().find(|&&w| (w == src + 2) != taken).filter(|_| ways.len() == 2) else {
                continue;
            };
            let before: Vec<(usize, BTreeSet<usize>)> =
                asks.iter().map(|&(p, _)| (p, later(p, &|_, w| w == load))).collect();
            if answers.contains(&load) && before.iter().all(|(_, b)| !b.contains(&src)) {
                canceled.push(Canceled { src, dst, load, before });
            }
        }
        let canceled_at = |load: Option<usize>, u: usize, w: usize| {
            canceled.iter().any(|e| load.is_none_or(|l| l == e.load) && e.src == u && e.dst == w)
        };
        let mut asked = vec![];
        for &(place, _) in asks {
            let later = later(place, &|u, w| canceled_at(None, u, w));
            if asks.iter().any(|&(q, _)| later.contains(&q)) {
                return Err(Unasked::Again(place));
            }
            asked.push(Ask { place, later });
        }
        let mut firsts = vec![];
        for &(item, load) in ctaids {
            let Some(load) = load.map(|l| 2 * l) else { return Err(Unasked::Unanswered(item)) };
            let later = later(load, &|u, w| canceled_at(Some(load), u, w));
            if later.contains(&(2 * item)) {
                return Err(Unasked::Unanswered(item));
            }
            firsts.push(Ctaid { place: 2 * item, load, later });
        }
        self.cancels = (asked, canceled, firsts);
        Ok(())
    }

    /// That the kernel's copies of shared memory to global memory in bulk are `stores`.
    pub fn stores(&mut self, stores: Vec<Store>) {
        self.stores = stores;
    }

    /// The copies of shared memory to global memory in bulk, as Lean writes them, if the kernel has any.
    fn stores_lean(&self) -> String {
        if self.stores.is_empty() {
            return String::new();
        }
        let set = |s: &BTreeSet<usize>| numbers(&s.iter().copied().collect::<Vec<_>>());
        let each = self.stores.iter().map(|s| {
            format!(
                "{{\n      place := {}, pointer := {}, array := {}, later := {},\n      fences := {}, \
                 unfenced := {} }}",
                s.place,
                s.pointer,
                s.array,
                set(&s.later),
                numbers(&s.fences),
                set(&s.unfenced)
            )
        });
        format!("  stores := [{}]\n", each.collect::<Vec<_>>().join(",\n    "))
    }

    /// The mbarriers, as Lean writes them, if the kernel has any.
    fn mbarriers_lean(&self) -> String {
        if self.mbarriers.is_empty() {
            return String::new();
        }
        let set = |s: &BTreeSet<usize>| numbers(&s.iter().copied().collect::<Vec<_>>());
        let ways = |ws: &[(usize, usize, u32)]| {
            let ws: Vec<String> = ws.iter().map(|(u, w, parity)| format!("({u}, {w}, {parity})")).collect();
            format!("[{}]", ws.join(", "))
        };
        let round = |r: &Round| {
            let stage = match r.stage {
                Stage::Fresh => ".fresh".to_string(),
                Stage::Armed { arrival: None, issued } => format!(".armed none {issued}"),
                Stage::Armed { arrival: Some(a), issued } => format!(".armed (some {a}) {issued}"),
                Stage::Seen { passed, reached, unfenced } => format!(".seen {passed} {reached} {unfenced}"),
            };
            format!("⟨{}, {stage}⟩", r.odd)
        };
        let each = self.mbarriers.iter().map(|(m, f)| {
            let copies: Vec<String> = m
                .copies
                .iter()
                .map(|c| {
                    let size = self.poly(&c.size);
                    format!("⟨{}, {}, {}, {}, {size}, {}⟩", c.place, c.array, c.offset, c.bytes, c.align)
                })
                .collect();
            let later: Vec<String> = f.later.iter().map(|(p, after)| format!("({p}, {})", set(after))).collect();
            let arrives: Vec<String> =
                m.arrives.iter().map(|a| format!("⟨{}, {}⟩", a.place, integer(a.bytes))).collect();
            let rounds: Vec<String> = f
                .rounds
                .iter()
                .map(|(p, rs)| format!("({p}, [{}])", rs.iter().map(round).collect::<Vec<_>>().join(", ")))
                .collect();
            format!(
                "{{\n      array := {}, offset := {}, inits := {}, fences := {}, proxies := {}, \
                 arrives := [{}],\n      \
                 copies := [{}], waits := {}, completes := {}, ends := {},\n      inited := {}, fenced := {}, \
                 ready := {}, flight := {},\n      later := [{}],\n      rounds := [{}] }}",
                m.array,
                integer(m.offset),
                numbers(&m.inits),
                numbers(&m.fences),
                numbers(&m.proxies),
                arrives.join(", "),
                copies.join(", "),
                numbers(&m.waits),
                ways(&m.completes),
                numbers(&m.ends),
                set(&f.inited),
                set(&f.fenced),
                set(&f.ready),
                set(&f.flight),
                later.join(", "),
                rounds.join(",\n        ")
            )
        });
        format!("  mbarriers := [{}]\n{}", each.collect::<Vec<_>>().join(",\n    "), self.cancels_lean())
    }

    /// The asks to cancel a launch, the ways where one canceled, and the asks of the block whose launch one canceled,
    /// as Lean writes them, if the kernel has any.
    /// The pointers whose memory the kernel writes each element of below a number the launch gives: for each, its
    /// first store at the thread's index along x in the grid, and the first number, of those the ways compare the index
    /// with and the elements of the memory, for which no way comes to where a thread whose index is below it ends but
    /// past the store.
    fn covers(&self) -> Vec<Cover> {
        let its = Term::Its;
        let index = Poly::term(vec![its(Atom::Block(0)), its(Atom::Launch(Quantity::Threads(0)))], 1)
            .add(&Poly::atom(its(Atom::Thread(0))))
            .unwrap_or_default();
        let launch =
            |p: &Number| p.terms().all(|(atoms, _)| atoms.iter().all(|a| matches!(a, Term::Its(Atom::Launch(_)))));
        // What a way that says the index is not below it, and an end that the index below it goes on from, compare the
        // index with.
        let skipped = self.edges.values().flatten().filter_map(|f| index.sub(f));
        let ended = self.stops.iter().filter_map(|(_, on)| on.as_ref()?.add(&index)?.add(&Poly::int(1)));
        let compared: Vec<Number> = skipped.chain(ended).filter(launch).collect();
        let mut after: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(from, to) in self.edges.keys() {
            after.entry(from).or_default().push(to);
        }
        let mut covers: Vec<Cover> = vec![];
        for a in &self.accesses {
            let size = self.pointers.get(&a.pointer).map_or(1, |p| p.0);
            let at_index = index.scale(a.bytes).and_then(|i| a.offset.sub(&i)).is_some_and(|d| d.constant() == Some(0));
            if !a.write || a.atomic || a.bytes != size || !at_index || covers.iter().any(|c| c.pointer == a.pointer) {
                continue;
            }
            let place = 2 * a.at + usize::from(a.guard.is_some());
            let len = Poly::atom(its(Atom::Launch(Quantity::Len(a.pointer))));
            for bound in compared.iter().chain([&len]) {
                let Some(skip) = index.sub(bound) else { continue };
                let stop = |u: usize, w: usize| {
                    u == place || w == place || self.edges.get(&(u, w)).is_some_and(|says| says.contains(&skip))
                };
                let goes_on = bound.sub(&index).and_then(|d| d.sub(&Poly::int(1)));
                let on = |q: usize| {
                    after.contains_key(&q) && self.stops.iter().all(|(s, f)| *s != q || f.is_some() && *f == goes_on)
                };
                // The places after the entry on some way that takes no way `stop` says.
                let (mut before, mut todo) = (BTreeSet::new(), vec![0]);
                while let Some(u) = todo.pop() {
                    for &w in after.get(&u).into_iter().flatten() {
                        if !stop(u, w) && before.insert(w) {
                            todo.push(w);
                        }
                    }
                }
                if [0].iter().chain(&before).all(|&q| q == place || on(q)) {
                    covers.push(Cover { pointer: a.pointer, place, bound: bound.clone(), before });
                    break;
                }
            }
        }
        covers
    }

    /// The pointers whose memory the kernel writes each element of, and the ends under a guard, as Lean writes them.
    fn covers_lean(&self) -> String {
        let covers = self.covers();
        if covers.is_empty() {
            return String::new();
        }
        let set = |s: &BTreeSet<usize>| numbers(&s.iter().copied().collect::<Vec<_>>());
        let on =
            |f: &Option<Number>| f.as_ref().map_or_else(|| "none".to_string(), |f| format!("some {}", self.poly(f)));
        let stops: Vec<String> = self.stops.iter().map(|(at, f)| format!("({at}, {})", on(f))).collect();
        let each: Vec<String> = covers
            .iter()
            .map(|c| format!("⟨{}, {}, {}, {}⟩", c.pointer, c.place, self.poly(&c.bound), set(&c.before)))
            .collect();
        format!("  stops := [{}]\n  covers := [{}]\n", stops.join(", "), each.join(",\n    "))
    }

    fn cancels_lean(&self) -> String {
        let set = |s: &BTreeSet<usize>| numbers(&s.iter().copied().collect::<Vec<_>>());
        let (asks, canceled, ctaids) = &self.cancels;
        let mut out = String::new();
        if !asks.is_empty() {
            let each: Vec<String> = asks.iter().map(|a| format!("⟨{}, {}⟩", a.place, set(&a.later))).collect();
            out += &format!("  cancels := [{}]\n", each.join(", "));
        }
        if !canceled.is_empty() {
            let each: Vec<String> = canceled
                .iter()
                .map(|e| {
                    let before: Vec<String> = e.before.iter().map(|(p, b)| format!("({p}, {})", set(b))).collect();
                    format!("⟨{}, {}, {}, [{}]⟩", e.src, e.dst, e.load, before.join(", "))
                })
                .collect();
            out += &format!("  canceled := [{}]\n", each.join(", "));
        }
        if !ctaids.is_empty() {
            let each: Vec<String> =
                ctaids.iter().map(|g| format!("⟨{}, {}, {}⟩", g.place, g.load, set(&g.later))).collect();
            out += &format!("  ctaids := [{}]\n", each.join(", "));
        }
        out
    }

    /// `p`, a number of the kernel's, as Lean writes it: each loop and each number of its own by the item it is of.
    fn poly(&self, p: &Number) -> String {
        let terms: Vec<String> = p
            .terms()
            .map(|(atoms, c)| {
                let atoms: Vec<String> = atoms.iter().map(|a| self.atom(*a)).collect();
                format!("⟨{c}, [{}]⟩", atoms.join(", "))
            })
            .collect();
        format!("[{}]", terms.join(", "))
    }

    fn polys(&self, ps: &[Number]) -> String {
        let ps: Vec<String> = ps.iter().map(|p| self.poly(p)).collect();
        format!("[{}]", ps.join(", "))
    }

    fn atom(&self, a: Term<Atom>) -> String {
        // A number of its own is told from every other by its item and its variable: `Kernite.Certificate.changes`
        // finds the item in it. One that the threads of a block have the same is of the barriers they pass together.
        let common = |item: usize, var: u32| self.shares() && self.common.contains_key(&(item, var));
        let own = |item: usize, var: u32| match common(item, var) {
            true => format!(".common {}", own(item, var)),
            false => format!(".moving {}", own(item, var)),
        };
        // A number that a machine's atom gives, which no way changes: one kernite does not follow, past every item.
        let still = |kind: usize, i: usize| own(self.items * 2 + kind, i as u32);
        match a {
            Term::Its(Atom::Thread(d)) => format!(".thread {d}"),
            Term::Its(Atom::Block(d)) => format!(".block {d}"),
            Term::Its(Atom::Launch(q)) => format!(".launch {}", quantity(q)),
            Term::Its(Atom::Loaded(item, var)) => still(item, var as usize),
            Term::Its(Atom::Pointer(i)) => still(self.items, i),
            Term::Its(Atom::Declared(i)) => still(self.items + 1, i),
            Term::Its(Atom::Mapped(i)) => still(self.items + 2, i),
            Term::Its(Atom::Window) => still(self.items + 3, 0),
            Term::Its(Atom::Rank) => ".rank".into(),
            Term::Opaque { at, var } => own(at, var),
            Term::Round(head) | Term::Rounds(head) => format!(".rounds {head}"),
        }
    }
}

/// The number that a number of its own, which item `item` gave variable `var`, is told by among the atoms: Lean's
/// `Atom.moving` and `Atom.common` of it.
fn own(item: usize, var: u32) -> u128 {
    (item as u128) << 32 | u128::from(var)
}

/// `n` as Lean writes it where a number of it goes: in parentheses if it is below 0.
pub fn integer(n: i128) -> String {
    match n < 0 {
        true => format!("({n})"),
        false => n.to_string(),
    }
}

fn numbers(places: &[usize]) -> String {
    let places: Vec<String> = places.iter().map(usize::to_string).collect();
    format!("[{}]", places.join(", "))
}

/// Whether no thread whose index is 0 along each axis meets `f`: each term of it has a thread's index or no atom, and
/// the constant is below 0.
fn fails_first(f: &Number) -> bool {
    let index = |t: &Term<Atom>| matches!(t, Term::Its(Atom::Thread(_)));
    f.terms().all(|(k, _)| k.is_empty() || k.iter().any(index)) && f.split().1 < 0
}

/// A way from place `from` to place `to` that says `said`; of two ways between them, what both say holds.
fn ways(edges: &mut BTreeMap<(usize, usize), Vec<Number>>, from: usize, to: usize, said: Option<Number>) {
    let said: Vec<Number> = said.into_iter().collect();
    edges.entry((from, to)).and_modify(|both| both.retain(|n| said.contains(n))).or_insert(said);
}

fn quantity(q: Quantity) -> String {
    match q {
        Quantity::Threads(d) => format!("(.threads {d})"),
        Quantity::Blocks(d) => format!("(.blocks {d})"),
        Quantity::Param(i) => format!("(.param {i})"),
        Quantity::Len(i) => format!("(.len {i})"),
        Quantity::Shared => ".shared".into(),
        Quantity::Cluster => ".cluster".into(),
    }
}

/// What the launcher checks of a launch, `requires` and what it checks of each kernel, as Lean writes it: the sums that
/// are not below 0, those of which one at least is not, and the pointers whose memory is at a multiple of some bytes.
fn conditions(requires: &[Requirement]) -> (String, String) {
    let sum = |terms: &[(i128, Vec<Quantity>)]| {
        let terms: Vec<String> = terms
            .iter()
            .map(|(c, qs)| {
                let atoms: Vec<String> = qs.iter().map(|&q| format!(".launch {}", quantity(q))).collect();
                format!("⟨{c}, [{}]⟩", atoms.join(", "))
            })
            .collect();
        format!("[{}]", terms.join(", "))
    };
    // Along each axis the grid has fewer than 2^32 threads, which the launcher checks of every safe kernel; and along
    // an axis the kernel has no index of, one block of one thread: along each but x, if no condition says which.
    let mut sums: Vec<String> = (0..3u8)
        .map(|d| {
            let grid = vec![Quantity::Blocks(d), Quantity::Threads(d)];
            sum(&[(-1, grid), ((1 << 32) - 1, vec![])])
        })
        .collect();
    let along = requires.iter().find_map(|r| if let Why::Along(axes) = r.why { Some(axes) } else { None });
    for d in (0..3u8).filter(|d| along.unwrap_or(1) & 1 << d == 0) {
        for q in [Quantity::Threads(d), Quantity::Blocks(d)] {
            sums.push(sum(&[(-1, vec![q]), (1, vec![])]));
        }
    }
    let (mut either, mut laid) = (vec![], vec![]);
    for r in requires {
        match r.why {
            Why::Aligned(pointer, bytes) => laid.push(format!("({pointer}, {bytes})")),
            Why::Along(_) | Why::Warps | Why::Rows | Why::Cluster(_) => {}
            _ => match r.sums.as_slice() {
                [one] => sums.push(sum(one)),
                many => either.push(format!("[{}]", many.iter().map(|s| sum(s)).collect::<Vec<_>>().join(", "))),
            },
        }
    }
    let conditions = format!("⟨[{}], [{}]⟩", sums.join(", "), either.join(", "));
    (conditions, format!("[{}]", laid.join(", ")))
}
