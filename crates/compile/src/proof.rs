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
use crate::cfg::{Pending, forward, parted};
use crate::numbers::{Poly, Term, gcd};

/// A number a launch fixes, which a condition on the launch is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    /// How many threads each block has along axis `.0`, 0 for x, 1 for y and 2 for z: the kernel's `ntid.x` say.
    Threads(u8),
    /// How many blocks the grid has along axis `.0`: the kernel's `nctaid.x` say.
    Blocks(u8),
    /// The number that parameter `i` is, as the launch gives it.
    Param(usize),
    /// How many elements the memory has that pointer parameter `i` is lent.
    Len(usize),
    /// How many bytes of shared memory the launch gives each block, beside what the kernel declares.
    Shared,
    /// How many blocks a cluster has, `cluster_nctarank`: those the kernel declares, `#[reqnctapercluster(n)]`, or 1.
    Cluster,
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
    /// Each element the kernel reaches of its blocks' shared memory is inside it, of a block of its cluster.
    SharedInside,
    /// No two threads of a block reach one byte of its shared memory between the same barriers, one writing it: the
    /// block has one thread along an axis that a write does not move along, and the steps of a write's address along
    /// its axes keep each thread's index apart.
    SharedApart,
    /// The grid runs along the axes of `.0` alone, bit `d` for axis `d`, which are those whose index the kernel's
    /// addresses have: along each other it has one block of one thread.
    Along(u8),
    /// The threads of each warp work together, every one of the 32 of them: each block has whole warps, a multiple of
    /// 32 threads.
    Warps,
    /// The threads of each warp take one way from a compare of their index along x with a multiple of 32: each block
    /// has whole warps along x, a multiple of 32 threads, so that each warp is of one row.
    Rows,
    /// The kernel runs its blocks in clusters of `.0` along x, `#[reqnctapercluster(n)]`, which is
    /// [`Quantity::Cluster`]: the grid has a multiple of them along x.
    Cluster(u32),
}

/// A condition on a launch of a kernel that is no `unsafe fn`, which the host checks before the kernel runs: one at
/// least of its sums is not negative. A sum is of terms, each a factor and the quantities multiplied by it, none for a
/// number alone. One that is `Why::Aligned`, `Why::Along`, `Why::Warps`, `Why::Rows` or `Why::Cluster` has no sum: it
/// says where the memory is, which axes the grid runs along, that a block has whole warps, or whole warps along x, or
/// how many blocks a cluster has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requirement {
    /// The sums: of each, its terms, each a factor and the quantities multiplied by it.
    pub sums: Vec<Vec<(i128, Vec<Quantity>)>>,
    /// What it keeps true.
    pub why: Why,
}

/// A number the proof reasons about, the same all through a run of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Atom {
    /// The thread's index in its block along axis `.0`, `tid.x` say: from 0 to one less than the block's threads.
    Thread(u8),
    /// The block's index in its grid along axis `.0`, `ctaid.x` say: from 0 to one less than the grid's blocks.
    Block(u8),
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
    /// The block's rank in its cluster, `cluster_ctarank`: from 0 to one less than the blocks of a cluster.
    Rank,
    /// Where the memory that the kernel declares, by its place among its memory, starts in the shared memory of the
    /// blocks of the cluster, as `mapa` gives it: in an address alone.
    Mapped(usize),
    /// What the rank of the block whose shared memory an address of `mapa`'s is in is multiplied by, to keep it apart
    /// from the bytes into the memory: in an address alone.
    Window,
}

/// The axes of a grid, x, y and z, as [`Atom::Thread`] and [`Atom::Block`] have them.
const AXES: [u8; 3] = [0, 1, 2];

/// The number that the register `register` holds, `tid.y` say, if it is one a proof reads: an index of the thread's or
/// its block's, along an axis, or a size of the grid's; or the block's rank in its cluster, `cluster_ctarank`, or the
/// blocks of a cluster, `cluster_nctarank`.
pub fn grid_atom(register: &str) -> Option<Atom> {
    match register {
        "cluster_ctarank" => return Some(Atom::Rank),
        "cluster_nctarank" => return Some(Atom::Launch(Quantity::Cluster)),
        _ => {}
    }
    let (register, axis) = register.split_once('.')?;
    let (d, _) = AXES.into_iter().zip(["x", "y", "z"]).find(|(_, name)| *name == axis)?;
    Some(match register {
        "tid" => Atom::Thread(d),
        "ctaid" => Atom::Block(d),
        "ntid" => Atom::Launch(Quantity::Threads(d)),
        "nctaid" => Atom::Launch(Quantity::Blocks(d)),
        _ => return None,
    })
}

/// A whole number as [`follow`](crate::follow) gives it: a sum of products of [`Atom`]s and of what its loops add, the
/// rounds of a loop, say.
type Number = Poly<Term<Atom>>;

/// What is wrong with a jump into a loop past its head, which [`follow`](crate::follow) does not follow.
pub const ENTERS_MIDDLE: &str = "enters a loop in its middle, which kernite does not follow";

/// What is wrong with an instruction that `does`, "works out" say, a number that no compare keeps from wrapping past
/// what `bits` bits hold, where [`Conditions::fits`] says it may: one that a loop moves, or that a thread loaded.
pub fn wraps(does: &str, bits: u32) -> String {
    format!("{does} a number that no compare keeps from wrapping past what {bits} bits hold")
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
    moving(atoms) || atoms.iter().any(|a| matches!(a, Term::Its(Atom::Thread(_) | Atom::Block(_) | Atom::Rank)))
}

/// Whether `p` is not the same for each thread.
fn per_thread(p: &Number) -> bool {
    p.terms().any(|(atoms, _)| varies(atoms))
}

/// What `p` is for each thread, as the part that is the same for each thread, and, along each axis, what multiplies
/// the thread's index in its block and the block's in its grid, each as a sum of the launch's numbers alone: its terms
/// with no index, and with one. `None` where a term has more than one, or the block's rank in its cluster, which is no
/// index along an axis, or a factor is past `i128`.
fn by_axis(p: &Number) -> Option<(Number, [(Number, Number); 3])> {
    let (mut shift, mut axes) = (Poly::default(), <[(Number, Number); 3]>::default());
    let index = |a: &Term<Atom>| match a {
        Term::Its(Atom::Thread(d)) => Some((*d, true)),
        Term::Its(Atom::Block(d)) => Some((*d, false)),
        _ => None,
    };
    for (k, c) in p.terms() {
        if k.contains(&Term::Its(Atom::Rank)) {
            return None;
        }
        let rest = k.iter().copied().filter(|a| index(a).is_none()).collect();
        let term = Poly::term(rest, c);
        let mut indices = k.iter().filter_map(index);
        let part = match (indices.next(), indices.next()) {
            (None, _) => &mut shift,
            (Some((d, thread)), None) => {
                let (of_thread, of_block) = axes.get_mut(usize::from(d))?;
                if thread { of_thread } else { of_block }
            }
            _ => return None,
        };
        *part = part.add(&term)?;
    }
    Some((shift, axes))
}

/// What `p` is for each thread of a grid that runs along x alone, as the part that is the same for each thread, and
/// what multiplies the block's index and the thread's, each as a sum of the launch's numbers alone. `None` where a
/// term has more than one index, or one along y or z, or a factor is past `i128`.
pub fn parts(p: &Number) -> Option<(Number, Number, Number)> {
    let (shift, [(thread, block), y, z]) = by_axis(p)?;
    (y == <_>::default() && z == <_>::default()).then_some((shift, block, thread))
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
                    Term::Its(Atom::Thread(d)) => last(Quantity::Threads(*d))?,
                    Term::Its(Atom::Block(d)) => last(Quantity::Blocks(*d))?,
                    Term::Its(Atom::Rank) => last(Quantity::Cluster)?,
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

/// What every launch of a kernel with no `unsafe` holds, whether the kernel says it or not: along each axis its grid
/// has fewer than 2^32 threads, and so the index `ctaid.x * ntid.x + tid.x` numbers each apart in 32 bits.
fn grid(d: u8) -> (Number, i128) {
    let threads = launch(Quantity::Threads(d));
    (threads.mul(&launch(Quantity::Blocks(d))).and_then(|p| p.scale(-1)).unwrap_or_default(), (1 << 32) - 1)
}

/// What each launch of a kernel must hold for it to be safe: sums of the launch's numbers that are not less than 0, one
/// at least of some of them, and the pointers whose memory is at a multiple of some bytes.
#[derive(Debug)]
pub struct Conditions {
    /// For each sum that is not less than 0, but for its constant, the least constant.
    needs: BTreeMap<Number, (i128, Why)>,
    /// The sums of which one at least is not less than 0, each but for its constant, and the constant.
    either: BTreeMap<Vec<(Number, i128)>, Why>,
    /// The most bytes an access through a pointer parameter, by its place among the parameters, moves at once, where
    /// that is more than the bytes of what it points to: its memory is to be at a multiple of them.
    aligned: BTreeMap<usize, u64>,
    /// The axes whose index an address of the kernel's has, bit `d` for axis `d`.
    along: u8,
    /// For each pointer parameter that threads are kept apart in, by its place among the parameters, the axes whose
    /// index its addresses have, bit `d` for axis `d`.
    parted: BTreeMap<usize, u8>,
    /// The axes along which a write of shared memory does not move, bit `d` for axis `d`, and that no compare keeps to
    /// one index of the threads that make it: two threads along one write one byte, but where the block has one.
    unmoved: u8,
    /// Whether the threads of its warps work together, and whether a compare parts a block's threads by warps.
    warps: bool,
    rows: bool,
    /// The blocks of a cluster, where the kernel declares them.
    cluster: Option<u32>,
}

impl Default for Conditions {
    /// What every launch holds.
    fn default() -> Conditions {
        let needs = AXES.map(|d| {
            let (grid, most) = grid(d);
            (grid, (most, Why::Fits))
        });
        let (either, aligned, along, parted) = (BTreeMap::new(), BTreeMap::new(), 0, BTreeMap::new());
        let (unmoved, warps, rows, cluster) = (0, false, false, None);
        Conditions { needs: BTreeMap::from(needs), either, aligned, along, parted, unmoved, warps, rows, cluster }
    }
}

impl Conditions {
    /// Makes each launch hold that one at least of `sums`, each of the launch's numbers alone, is not less than 0.
    /// `false` if no launch can: there is none, or none holds, whatever the launch is.
    fn need(&mut self, sums: impl IntoIterator<Item = Number>, why: Why) -> bool {
        // Each sum as what is not less than 0, but for its constant, and the constant; none that another covers, as a
        // launch that holds the one holds the other.
        let mut kept: Vec<(Number, i128)> = vec![];
        for p in sums {
            if per_thread(&p) {
                continue;
            }
            if always(&p) {
                return true;
            }
            let (rest, c) = p.split();
            let g = rest.terms().fold(0, |g, (_, k)| gcd(g, k));
            // A number alone that is below 0: no launch holds it.
            if g == 0 {
                continue;
            }
            // Whole numbers: `g * q + c >= 0` is `q + floor(c / g) >= 0`.
            let sum = (rest.divide(g), c.div_euclid(g));
            if !kept.iter().any(|other| covers(other, &sum)) {
                kept.retain(|other| !covers(&sum, other));
                kept.push(sum);
            }
        }
        match kept.as_slice() {
            [] => return false,
            [(rest, c)] => match self.needs.get_mut(rest) {
                Some((least, _)) if *least <= *c => {}
                Some(entry) => *entry = (*c, why),
                None => {
                    self.needs.insert(rest.clone(), (*c, why));
                }
            },
            _ => {
                kept.sort();
                self.either.entry(kept).or_insert(why);
            }
        }
        true
    }

    /// Whether no thread wraps `p`, which arithmetic of `bits` bits works out where `facts` hold, past 0 or past what
    /// the bits hold, with what each launch must hold for it. `false` if one may whatever the launch is: a number that
    /// a loop moves has no bounds but what the facts say. Of another, where the least it is over a launch may be below
    /// 0, the facts may keep it from that on every launch: `c - split` where `c >= split`.
    pub fn fits(&mut self, p: &Number, bits: u32, facts: &[Number]) -> bool {
        let (low, high) = match p.terms().any(|(atoms, _)| moving(atoms)) {
            false => {
                let Some((least, high)) = spans(p, bits) else { return false };
                let held =
                    || Some(bounds(p, facts, over_the_launch, &Number::default())).filter(|b| b.iter().any(always));
                let low = if always(&least) { None } else { held() };
                (low.unwrap_or_else(|| vec![least]), vec![high])
            }
            true => {
                let high = Poly::int((1 << bits) - 1).sub(p);
                let high =
                    high.map_or_else(Vec::new, |slack| bounds(&slack, facts, over_the_launch, &Number::default()));
                (bounds(p, facts, over_the_launch, &Number::default()), high)
            }
        };
        let low = self.need(low, Why::Fits);
        self.need(high, Why::Fits) && low
    }

    /// Makes each launch hold that `end` bytes from where a variable of shared memory starts are inside its `size`:
    /// `false` if no launch can.
    pub fn room(&mut self, size: &Number, end: i128) -> bool {
        size.sub(&Poly::int(end)).is_some_and(|slack| self.need([slack], Why::SharedInside))
    }

    /// Makes each launch hold that the memory of pointer parameter `pointer` is at a multiple of `bytes`, which an
    /// access through it moves at once.
    pub fn align(&mut self, pointer: usize, bytes: u64) {
        let most = self.aligned.entry(pointer).or_default();
        *most = bytes.max(*most);
    }

    /// Makes each launch give its blocks whole warps, for the threads of a warp work together.
    pub fn warps(&mut self) {
        self.warps = true;
    }

    /// Makes each launch give its blocks whole warps along x, for a compare of the index along x with a multiple of 32
    /// parts the threads of a block by warps, which each take one way.
    pub fn rows(&mut self) {
        self.rows = true;
    }

    /// Makes each launch run the blocks in clusters of `n` along x, as the kernel declares, `#[reqnctapercluster(n)]`.
    pub fn cluster(&mut self, n: u32) {
        self.cluster = Some(n);
    }

    /// Notes the axes whose index `a`, an address of the kernel's, has.
    fn note(&mut self, a: &Number) {
        for atom in a.terms().flat_map(|(atoms, _)| atoms) {
            if let Term::Its(Atom::Thread(d) | Atom::Block(d)) = atom {
                self.along |= 1 << d;
            }
        }
    }

    /// The axes along which each launch has one thread in a block, once the kernel's accesses are all in: those whose
    /// index no address has, and those along which a write of shared memory does not move. Never x, whose threads a
    /// kernel always keeps apart.
    pub fn single(&self) -> [bool; 3] {
        let along = self.along | 1;
        AXES.map(|d| d != 0 && (along & 1 << d == 0 || self.unmoved & 1 << d != 0))
    }

    /// Each condition, once the kernel's accesses are all in. The grid runs along x and the axes whose index an
    /// address has: along y and z, where a pointer's threads are kept apart by none of the axis's indices, the grid
    /// has one block of one thread; and so where a write of shared memory does not move along the axis.
    pub fn requires(mut self) -> Vec<Requirement> {
        let along = self.along | 1;
        let beyond = || AXES.into_iter().skip(1).filter(move |d| along & 1 << d != 0);
        for (pointer, uses) in std::mem::take(&mut self.parted) {
            for d in beyond().filter(|d| uses & 1 << d == 0) {
                for q in [Quantity::Threads(d), Quantity::Blocks(d)] {
                    self.need([one_at_most(q)], Why::Apart(pointer));
                }
            }
        }
        let unmoved = self.unmoved;
        for d in beyond().filter(|d| unmoved & 1 << d != 0) {
            self.need([one_at_most(Quantity::Threads(d))], Why::SharedApart);
        }
        // A condition of one sum or another that one of one sum alone holds is no condition of its own.
        let held = |sums: &Vec<(Number, i128)>| {
            self.needs.iter().any(|(p, (c, _))| sums.iter().any(|sum| covers(sum, &(p.clone(), *c))))
        };
        let either: Vec<(Vec<(Number, i128)>, Why)> =
            std::mem::take(&mut self.either).into_iter().filter(|(sums, _)| !held(sums)).collect();
        // Nor is one whose every sum covers one of another's, nor a sum that another covers, the grid's say: a launch
        // that holds the other holds it.
        let either = strongest(either, |a, b| b.iter().all(|sum| a.iter().any(|other| covers(other, sum))));
        let needs = strongest(self.needs.into_iter().map(|(p, (c, why))| ((p, c), why)).collect(), covers);
        let skip = AXES.map(grid);
        let aligned =
            self.aligned.into_iter().map(|(i, bytes)| Requirement { sums: vec![], why: Why::Aligned(i, bytes) });
        let axes = (along != 1).then(|| Requirement { sums: vec![], why: Why::Along(along) });
        let warps = self.warps.then(|| Requirement { sums: vec![], why: Why::Warps });
        let rows = self.rows.then(|| Requirement { sums: vec![], why: Why::Rows });
        let cluster = self.cluster.map(|n| Requirement { sums: vec![], why: Why::Cluster(n) });
        needs
            .into_iter()
            .filter(|(sum, _)| !skip.contains(sum))
            .map(|(sum, why)| (vec![sum], why))
            .chain(either)
            .map(|(sums, why)| Requirement { sums: sums.into_iter().map(terms).collect(), why })
            .chain(aligned)
            .chain(axes)
            .chain(warps)
            .chain(rows)
            .chain(cluster)
            .collect()
    }
}

/// Of `all`, in their order, those that no other covers: where `covers(a, b)`, a launch that holds `b` holds `a`.
fn strongest<T>(all: Vec<(T, Why)>, covers: impl Fn(&T, &T) -> bool) -> Vec<(T, Why)> {
    let mut kept: Vec<(T, Why)> = vec![];
    for (a, why) in all {
        if !kept.iter().any(|(b, _)| covers(&a, b)) {
            kept.retain(|(b, _)| !covers(b, &a));
            kept.push((a, why));
        }
    }
    kept
}

/// The terms of `p + c >= 0`, a sum of the launch's numbers alone, as [`Requirement`] has them.
fn terms((p, c): (Number, i128)) -> Vec<(i128, Vec<Quantity>)> {
    // No sum holds an atom of a thread's, for `need` refuses one that varies.
    let given = |k: &[Term<Atom>]| {
        let quantity = |&a: &Term<Atom>| if let Term::Its(Atom::Launch(q)) = a { Some(q) } else { None };
        k.iter().filter_map(quantity).collect()
    };
    let mut terms: Vec<(i128, Vec<Quantity>)> = p.terms().map(|(k, f)| (f, given(k))).collect();
    terms.extend((c != 0).then_some((c, vec![])));
    terms
}

/// Whether `p`, a sum of the launch's numbers, is not less than 0 on any launch that runs a thread: each of its numbers
/// is 0 at least, and each size of the grid 1 at least, so that no factor is below 0 once each size is 1 more than a
/// number.
fn always(p: &Number) -> bool {
    let size = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Launch(Quantity::Threads(_) | Quantity::Blocks(_))));
    let shifted = p.terms().try_fold(Poly::default(), |sum, (atoms, f)| {
        let term = atoms.iter().try_fold(Poly::int(f), |term, a| {
            let number = Poly::atom(*a);
            term.mul(&if size(a) { number.add(&Poly::int(1))? } else { number })
        });
        sum.add(&term?)
    });
    shifted.is_some_and(|shifted| shifted.terms().all(|(_, f)| f >= 0))
}

/// Whether `a + c`, a sum of the launch's numbers, is not less than `b + d` on any launch, so that a launch that holds
/// `b + d >= 0` holds `a + c >= 0`.
fn covers((a, c): &(Number, i128), (b, d): &(Number, i128)) -> bool {
    let more = a.sub(b).zip(Poly::int(*c).sub(&Poly::int(*d))).and_then(|(rest, k)| rest.add(&k));
    more.is_some_and(|more| always(&more))
}

/// What is not less than 0 where `q`, a count of threads or blocks, is 1 at most.
fn one_at_most(q: Quantity) -> Number {
    Poly::int(1).sub(&launch(q)).unwrap_or_default()
}

/// How many facts one number may take.
const DEPTH: u32 = 8;

/// How many numbers one search for a bound may try: what it has not found a bound for by then it leaves unproved.
const TRIES: u32 = 4096;

/// How many bounds one search keeps, the first it finds: it looks no further, so that a kernel that compares one number
/// with many costs its proof, and its launches, only so much. One that holds on every launch is all it keeps.
const BOUNDS: usize = 16;

/// Whether the most `k`, a number of a thread's, is over a launch is one the launch says: that of any but a loop's.
fn over_the_launch(k: &[Term<Atom>]) -> bool {
    !moving(k)
}

/// Whether `k` is an index of a thread alone, the thread's in its block or the block's in its grid, times parameters of
/// the kernel, `ctaid.x * stride` say: as many as the launch says there are, each times numbers not less than 0, so
/// one counted up or down in an access has its most whatever the launch is.
fn lone_index(k: &[Term<Atom>]) -> bool {
    let index = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Thread(_) | Atom::Block(_)));
    let param = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Launch(Quantity::Param(_))));
    k.iter().filter(|a| index(a)).count() == 1 && k.iter().all(|a| index(a) || param(a))
}

/// Each number of the launch's alone that [`Search`] finds that is not more than `slack` is for any thread where
/// `facts` hold: each thread's number that is taken from `slack` is taken out by a fact, times numbers of the launch's,
/// or taken for the most it is over a launch, if `most` says; and each one added to it is taken for 0, the least it is.
/// Where no thread's number is left, a number of the launch's taken out by a fact, with the thread's that the fact
/// adds, may leave one that holds on every launch, which is as good as all: of `ctaid.z >= split`, `128 n ctaid.z - 128
/// n split` is not below 0. A launch where one is not less than 0 has `slack` so too.
///
/// A number of a thread's that `address` has is not taken for 0, though, where it is left added: only one that a fact
/// leaves of a bigger number, `ctaid.x * ntid.x` of `ctaid.x * ntid.x + tid.x < n` for the address of `tid.x`, say.
/// This is not for safety: taking one for 0 is sound, as it is 0 at least. A bound found so asks far more than the
/// access needs, though, or holds on no launch, and would only make the error of a launch long.
fn bounds(slack: &Number, facts: &[Number], most: fn(&[Term<Atom>]) -> bool, address: &Number) -> Vec<Number> {
    let mut search = Search::new(facts, most, address);
    search.search(slack, DEPTH);
    search.found
}

/// A search for what [`bounds`] gives. Facts that put back what others took out lead it to one number by many ways, so
/// it searches a number again only with more facts to take than before.
struct Search<'a> {
    facts: &'a [Number],
    most: fn(&[Term<Atom>]) -> bool,
    address: &'a Number,
    /// The most facts that each number it has searched could take.
    searched: BTreeMap<Number, u32>,
    /// How many numbers it may still try.
    tries: u32,
    /// Which bounds it keeps.
    wanted: fn(&Number) -> bool,
    /// What it has found, each once, as it found them.
    found: Vec<Number>,
}

impl<'a> Search<'a> {
    fn new(facts: &'a [Number], most: fn(&[Term<Atom>]) -> bool, address: &'a Number) -> Self {
        Self { facts, most, address, searched: BTreeMap::new(), tries: TRIES, wanted: |_| true, found: vec![] }
    }

    /// Finds what [`bounds`] gives, of `slack`, taking `depth` facts at most.
    fn search(&mut self, slack: &Number, depth: u32) {
        if self.found.len() == BOUNDS || self.searched.get(slack).is_some_and(|&most| most >= depth) {
            return;
        }
        let Some(tries) = self.tries.checked_sub(1) else { return };
        self.tries = tries;
        self.searched.insert(slack.clone(), depth);
        self.take(slack, depth);
    }

    /// Takes the first of the numbers of a thread's out of `slack`, if it has one, in each way there is; else each of
    /// the launch's that is below 0 by each fact that has it, for one that holds on every launch, and the first of a
    /// loop's above 0 by each fact that has it, for a bound.
    fn take(&mut self, slack: &Number, depth: u32) {
        let Some((k, c)) = slack.terms().find(|&(k, c)| c < 0 && varies(k)) else {
            self.keep(slack);
            if depth > 0 {
                self.whole(slack);
                self.above(slack);
            }
            return;
        };
        let Some(depth) = depth.checked_sub(1) else { return };
        self.out(slack, (k, c), depth);
        if !(self.most)(k) {
            return;
        }
        let term = Poly::term(k.to_vec(), c);
        let most = bound(&Poly::term(k.to_vec(), 1), true).and_then(|p| p.scale(c));
        if let Some(next) = most.and_then(|most| slack.sub(&term)?.add(&most)) {
            self.search(&next, depth);
        }
    }

    /// Keeps the bound of `slack`, which has no thread's number below 0, where `wanted` takes it and no thread's number
    /// above 0 that the address has would be lost: one that holds on every launch, as the only one.
    fn keep(&mut self, slack: &Number) {
        let has = |k| self.address.terms().any(|(j, _)| j == k);
        if !slack.terms().any(|(k, f)| f > 0 && !moving(k) && varies(k) && has(k))
            && let Some(found) = bound(slack, false)
            && (self.wanted)(&found)
            && !self.found.contains(&found)
            && self.found.len() < BOUNDS
        {
            // One that holds on every launch is as good as all there are.
            if always(&found) {
                (self.tries, self.found) = (0, vec![]);
            }
            self.found.push(found);
        }
    }

    /// Of `slack`, which has no thread's number below 0, the first of a loop's numbers above 0 taken out by each fact
    /// that has it, where that leaves no thread's number below 0, for a bound: a loop's number is no less than what a
    /// fact keeps it from being below, `j > row` say, as of an address that goes down as the loop goes round, so the
    /// bound is the greater. A bound that holds on every launch, found already, is as good as all.
    fn above(&mut self, slack: &Number) {
        let Some((k, c)) = slack.terms().find(|&(k, c)| c > 0 && moving(k)) else { return };
        for f in self.facts.iter().rev() {
            for (j, g) in f.terms() {
                if self.tries == 0 {
                    return;
                }
                let next =
                    taken(slack, (k, c), f, (j, g)).filter(|next| !next.terms().any(|(k, c)| c < 0 && varies(k)));
                if let Some(next) = next {
                    self.keep(&next);
                }
            }
        }
    }

    /// Takes `c k` out of `slack` by each fact that has a number that it is a number of the launch's above 0 times.
    fn out(&mut self, slack: &Number, (k, c): (&[Term<Atom>], i128), depth: u32) {
        let facts = self.facts;
        for f in facts.iter().rev() {
            for (j, g) in f.terms() {
                if let Some(next) = taken(slack, (k, c), f, (j, g)) {
                    self.search(&next, depth);
                }
            }
        }
    }

    /// Of `slack`, which has no thread's number below 0, each of the launch's that is below 0 taken out by a fact that
    /// has it, where that leaves no thread's number below 0, and a bound that holds on every launch: the first such is
    /// as good as all, and the search is done.
    fn whole(&mut self, slack: &Number) {
        let (facts, wanted) = (self.facts, self.wanted);
        for (k, c) in slack.terms().filter(|&(_, c)| c < 0) {
            for f in facts.iter().rev() {
                for (j, g) in f.terms() {
                    let next =
                        taken(slack, (k, c), f, (j, g)).filter(|next| !next.terms().any(|(k, c)| c < 0 && varies(k)));
                    if let Some(found) = next.and_then(|next| bound(&next, false)).filter(|b| always(b) && wanted(b)) {
                        (self.tries, self.found) = (0, vec![found]);
                        return;
                    }
                }
            }
        }
    }
}

/// `slack` less the fact `f` times what makes its `g j` the `c k` of `slack`, if that is a number of the launch's above
/// 0: the fact taken out of it.
fn taken(slack: &Number, (k, c): (&[Term<Atom>], i128), f: &Number, (j, g): (&[Term<Atom>], i128)) -> Option<Number> {
    let times = without(k, j).filter(|times| !varies(times))?;
    let m = c.checked_div(g).filter(|&m| m > 0 && c % g == 0)?;
    slack.sub(&f.mul(&Poly::term(times, m))?)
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
/// same for every thread, and what multiplies the block's index and the thread's along each axis, `axes`, and its
/// bytes are within the step of the first digit of `order`, if there is one. What the loops of the kernel add to the
/// offset moves a thread's part by whole grids of a digit, or by multiples of `top`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    pub(crate) shift: Number,
    pub(crate) axes: [(Number, Number); 3],
    /// The digits of the indices the offset has, by axis and whether of the block's index, from the one whose step is
    /// the smallest: what those before each add stays within its step.
    pub(crate) order: Vec<(u8, bool)>,
    /// The indices that the offset has not and that compares keep to one number at each access: the threads that
    /// reach the memory are apart along their axes, as if a launch had one thread or block there.
    pub(crate) pins: Vec<(Atom, i128)>,
    /// A step above all of the digits, which what they add, with the bytes of an access, stays within, and which the
    /// loops that move the part by no whole grid of a digit move it by multiples of, as the numbers of the shift may;
    /// 0 where there is none.
    pub(crate) top: i128,
}

/// One digit of a frame: of the thread's index in its block along axis `at.0`, or of the block's in its grid where
/// `at.1`; its step, what one more of the index adds to the offset; what all of the threads or blocks along it reach,
/// past all of them; and what a thread adds to the offset by it.
struct Digit {
    at: (u8, bool),
    step: Number,
    grid: Number,
    digit: Number,
}

/// Which steps [`Proof::stacked`] may ask a launch to hold, where the compares do not keep what the digits before one
/// add within its step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rooms {
    /// None: the compares keep each.
    None,
    /// A block's along an axis, right after its threads': that it holds their whole grid, `stride >= ntid.x`.
    Blocks,
    /// Any digit's: that it holds the whole grid of the digit right before it, as of a thread's along z, `4 tid.z`,
    /// right after one's along x of 4 threads, `4 >= ntid.x`.
    Any,
}

/// The digits along axis `d` of a frame that has the steps `thread` and `block` of its threads' and blocks' indices:
/// the thread's, then the block's, each where its step is not 0.
fn digits(d: u8, (thread, block): &(Number, Number)) -> Option<Vec<Digit>> {
    let mut each = vec![];
    for (step, of_block, count, index) in
        [(thread, false, Quantity::Threads(d), Atom::Thread(d)), (block, true, Quantity::Blocks(d), Atom::Block(d))]
    {
        if step != &Number::default() {
            let (grid, digit) = (step.mul(&launch(count))?, step.mul(&Poly::atom(Term::Its(index)))?);
            each.push(Digit { at: (d, of_block), step: step.clone(), grid, digit });
        }
    }
    Some(each)
}

/// Whether the loop of factor `f` times `k` moves an offset by whole grids of `digit`: its grid is one term, of which
/// `k` has the product, and whose factor divides `f`.
fn whole(digit: &Digit, k: &[Term<Atom>], f: i128) -> bool {
    match digit.grid.terms().collect::<Vec<_>>().as_slice() {
        [(j, g)] => without(k, j).is_some() && f.checked_rem(*g) == Some(0),
        _ => false,
    }
}

/// Each order of `items`.
fn orders<T: Copy + PartialEq>(items: &[T]) -> Vec<Vec<T>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    items
        .iter()
        .flat_map(|&first| {
            let rest: Vec<T> = items.iter().copied().filter(|&d| d != first).collect();
            orders(&rest).into_iter().map(move |after| [vec![first], after].concat())
        })
        .collect()
}

/// An access of an array of a block's shared memory that [`Proof::shared`] proved inside it: `bytes` at `at` bytes from
/// where the array starts, by a thread of the block whose index along each axis `d` is `from[d]` or more, and `to[d]`
/// or less where that is some; an atomic one, if `atomic`, which another atomic of as many bytes does not race with.
#[derive(Clone, Debug)]
pub struct Reach {
    pub(crate) array: usize,
    pub(crate) at: Number,
    pub(crate) bytes: i128,
    pub(crate) write: bool,
    pub(crate) atomic: bool,
    pub(crate) from: [i128; 3],
    pub(crate) to: [Option<i128>; 3],
}

impl Reach {
    /// The variable it reaches, by its place among the kernel's.
    pub fn array(&self) -> usize {
        self.array
    }

    /// The bytes it reaches.
    pub fn bytes(&self) -> i128 {
        self.bytes
    }

    /// Whether it writes them.
    pub fn write(&self) -> bool {
        self.write
    }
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
    /// The part of each pointer's memory that a thread has for itself, by its place among the parameters: the shift,
    /// what multiplies the thread's index and the block's along each axis, and the order the axes are in.
    pub(crate) fn parts(&self) -> impl Iterator<Item = (usize, &Frame)> {
        self.frames.iter().map(|(&pointer, f)| (pointer, f))
    }

    /// That `bytes` at `a` bytes into array `array` of the block's shared memory, which is `size` bytes, are inside it,
    /// as an access that [`races`] holds apart from those of other threads, which writes if `write`: an atomic one,
    /// if `atomic`, need not be apart from another atomic of as many bytes; or why not.
    pub fn shared(
        &self,
        c: &mut Conditions,
        array: usize,
        size: &Number,
        a: &Number,
        bytes: i128,
        (write, atomic): (bool, bool),
    ) -> Result<Reach, &'static str> {
        self.within(c, size, a, bytes, Why::SharedInside, &Number::default())?;
        c.note(a);
        let (from, to) = self.threads();
        // A write's threads are apart by their indices along the axes it moves along, and along each other, one thread.
        let steps = affine(a).and_then(|(_, steps)| constants(&steps));
        if let Some(steps) = steps.filter(|_| write && !atomic) {
            for ((d, step), (from, to)) in AXES.into_iter().zip(steps).zip(from.into_iter().zip(to)) {
                if step == 0 && to != Some(from) {
                    c.unmoved |= 1 << d;
                }
            }
        }
        Ok(Reach { array, at: a.clone(), bytes, write, atomic, from, to })
    }

    /// That `rank`, the rank in its cluster of a block whose shared memory a thread reaches, is of a block of the
    /// cluster: not below 0, and below the blocks of a cluster; or why not.
    pub fn rank(&self, c: &mut Conditions, rank: &Number) -> Result<(), &'static str> {
        let slack = launch(Quantity::Cluster).sub(rank).and_then(|s| s.sub(&Poly::int(1))).ok_or(FAR)?;
        let low = bounds(rank, &self.facts, over_the_launch, &Number::default());
        let high = bounds(&slack, &self.facts, over_the_launch, &Number::default());
        if low.is_empty() || high.is_empty() {
            return Err("reaches the shared memory of a block at a rank that no compare keeps inside its cluster");
        }
        match c.need(low, Why::SharedInside) && c.need(high, Why::SharedInside) {
            true => Ok(()),
            false => Err("reaches the shared memory of a block at a rank outside its cluster, whatever the launch is"),
        }
    }

    /// The least and the greatest index along each axis that the compares of the kernel let a thread here have, as far
    /// as they say with numbers known now.
    fn threads(&self) -> ([i128; 3], [Option<i128>; 3]) {
        let each = AXES.map(|d| self.index(Atom::Thread(d)));
        (each.map(|(from, _)| from), each.map(|(_, to)| to))
    }

    /// The least and the greatest number that the compares of the kernel let `index`, a thread's or a block's, be here.
    fn index(&self, index: Atom) -> (i128, Option<i128>) {
        let (mut from, mut to) = (0, None::<i128>);
        for f in &self.facts {
            let (rest, c) = f.split();
            // `c + m * tid.x >= 0`: `tid.x <= floor(c / -m)`, or `tid.x >= -floor(c / m)`; and so where the sum is less
            // by other numbers, none of which is below 0: `-tid.x - 4 * tid.y >= 0` keeps each at 0.
            let (its, others): (Vec<_>, Vec<_>) = rest.terms().partition(|(k, _)| *k == [Term::Its(index)]);
            let m = its.iter().map(|(_, m)| m).sum::<i128>();
            if others.iter().any(|(_, m)| *m > 0) {
                continue;
            }
            if m < 0 {
                let most = c.div_euclid(m.saturating_neg());
                to = Some(to.map_or(most, |t| t.min(most)));
            } else if m > 0 {
                from = from.max(c.div_euclid(m).saturating_neg());
            }
        }
        (from, to)
    }

    /// Whether the compares keep a thread here to the first of its block, of index 0 along each axis but those along
    /// which `single` says a block has one thread.
    pub fn first(&self, single: [bool; 3]) -> bool {
        AXES.into_iter().zip(single).all(|(d, single)| single || self.pinned(Atom::Thread(d)) == Some(0))
    }

    /// The one number that the compares keep `index` to here, if they do.
    fn pinned(&self, index: Atom) -> Option<i128> {
        let (from, to) = self.index(index);
        (to == Some(from)).then_some(from)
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
        self.within(c, &size, a, bytes, Why::Inside(pointer), a)?;
        c.note(a);
        Ok(())
    }

    /// That `bytes` at `a` bytes from the start of memory of `size` bytes are in it, which a launch holds, so that
    /// `why`, where kernite cannot prove it at once: by the compares that keep its index inside, or by the most an
    /// index of its thread's or block's alone is over a launch, as [`bounds`] says of `address`; or why not.
    fn within(
        &self,
        c: &mut Conditions,
        size: &Number,
        a: &Number,
        bytes: i128,
        why: Why,
        address: &Number,
    ) -> Result<(), &'static str> {
        let slack = size.sub(a).and_then(|s| s.sub(&Poly::int(bytes))).ok_or(FAR)?;
        let low = bounds(a, &self.facts, over_the_launch, &Number::default());
        if low.is_empty() {
            return Err("reaches an element at an index that no compare keeps from before the memory's start");
        }
        // Each thread's index is below what a compare says.
        let high = bounds(&slack, &self.facts, lone_index, address);
        if high.is_empty() {
            return Err("reaches an element at an index that no compare keeps below the memory's length");
        }
        match c.need(low, why) && c.need(high, why) {
            true => Ok(()),
            false => Err("reaches memory before it starts, or past where it ends, whatever the launch is"),
        }
    }

    /// That `bytes` at `a` bytes from pointer `pointer`, which the kernel writes, are in the part of its memory that
    /// only this thread reaches, which each access to it says the same; or why not.
    ///
    /// The offset of a thread's part is a number of digits, one along each axis whose indices it has, as in a number
    /// written in several bases: two threads' offsets differ by a step of the highest axis that they differ along at
    /// least, and what the axes before it add stays within one step of it, which the compares that hold here, or the
    /// steps themselves, prove.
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
        // What the loops add to the offset, and what it is with none of that. A number a thread loaded is none that
        // keeps it apart from another, which may have loaded the same.
        let (mut loops, mut still) = (vec![], Poly::default());
        for (k, f) in a.terms() {
            if k.iter().any(|a| matches!(a, Term::Opaque { .. })) {
                return Err(not);
            }
            match moving(k) {
                true => loops.push((k, f)),
                false => still = still.add(&Poly::term(k.to_vec(), f)).ok_or(not)?,
            }
        }
        let (shift, axes) = by_axis(&still).ok_or(not)?;
        let (shift, at) = shift.split();
        let end = at.checked_add(bytes).ok_or(not)?;
        let known = self.frames.get(&pointer).cloned();
        let each: Option<Vec<Vec<Digit>>> = AXES.into_iter().zip(&axes).map(|(d, steps)| digits(d, steps)).collect();
        let used: Vec<Digit> = each.ok_or(not)?.into_iter().flatten().collect();
        // The loops that move the part by no whole grid of a digit move it by multiples of its top, the greatest
        // number that divides each of their factors; and the numbers of the shift that are such multiples are the
        // top's too, so that a part a loop goes down or round in is one.
        let top = match &known {
            Some(f) => f.top,
            None => {
                let others = loops.iter().filter(|&&(k, f)| !used.iter().any(|d| whole(d, k, f)));
                others.fold(0, |g, &(_, f)| gcd(g, f))
            }
        };
        let shift = match top {
            0 => shift,
            _ => {
                let mut kept = shift.terms().filter(|&(_, f)| f % top != 0);
                kept.try_fold(Poly::default(), |sum, (k, f)| sum.add(&Poly::term(k.to_vec(), f))).ok_or(not)?
            }
        };
        if known.as_ref().is_some_and(|f| f.shift != shift || f.axes != axes) {
            return Err(not);
        }
        if known.as_ref().is_some_and(|f| f.pins.iter().any(|&(index, at)| self.pinned(index) != Some(at))) {
            return Err(not);
        }
        let mut pins = known.as_ref().map_or_else(Vec::new, |f| f.pins.clone());
        if known.is_none() {
            // Each thread has a part of its own: along x, along each other axis whose indices the offset has, and
            // along one whose index the compares keep to one number, a block has one thread if the offset has no
            // thread, and one block if it has no block, but where the compares keep that index to one number.
            let mut holds = true;
            let zero = Number::default();
            let beyond = |d| used.iter().any(|digit| digit.at.0 == d);
            let kept = |d| self.pinned(Atom::Thread(d)).is_some() || self.pinned(Atom::Block(d)).is_some();
            for (d, (thread, block)) in AXES.into_iter().zip(&axes).filter(|&(d, _)| d == 0 || beyond(d) || kept(d)) {
                for (none, index, quantity) in
                    [(thread, Atom::Thread(d), Quantity::Threads(d)), (block, Atom::Block(d), Quantity::Blocks(d))]
                {
                    match self.pinned(index) {
                        Some(at) if none == &zero => pins.push((index, at)),
                        _ if none == &zero => holds &= c.need([one_at_most(quantity)], Why::Apart(pointer)),
                        _ => {}
                    }
                }
            }
            if !holds {
                return Err(not);
            }
        }
        // The digits in an order that keeps them apart: the one the first access found; else the first that holds on
        // every launch, or else, of those that have each axis's digits together, the thread's first, the first that
        // holds on a launch that the launcher checks of a block's step; or else the first that holds on one that it
        // checks of any digit's step.
        let (order, needs) = match &known {
            Some(f) => (f.order.clone(), self.stacked(&f.order, &used, &loops, (top, end), Rooms::Any).ok_or(not)?),
            None => {
                let at: Vec<(u8, bool)> = used.iter().map(|digit| digit.at).collect();
                let every = orders(&at)
                    .into_iter()
                    .find_map(|order| Some((self.stacked(&order, &used, &loops, (top, end), Rooms::None)?, order)));
                let together = || {
                    let axes: Vec<u8> = AXES.into_iter().filter(|&d| at.iter().any(|&(e, _)| e == d)).collect();
                    orders(&axes).into_iter().find_map(|axes| {
                        let order: Vec<(u8, bool)> =
                            axes.iter().flat_map(|&d| at.iter().copied().filter(move |&(e, _)| e == d)).collect();
                        Some((self.stacked(&order, &used, &loops, (top, end), Rooms::Blocks)?, order))
                    })
                };
                // Of the orders whose steps rise, a number of the launch's past each constant, as no launch holds
                // that a constant step holds the grid of one of the launch's.
                let constant = |at: &(u8, bool)| {
                    let (rest, c) = used.iter().find(|digit| digit.at == *at)?.step.split();
                    (rest == Number::default()).then_some(c)
                };
                let rising = |order: &Vec<(u8, bool)>| {
                    order.windows(2).all(|pair| match pair.iter().map(constant).collect::<Vec<_>>().as_slice() {
                        [Some(a), Some(b)] => a <= b,
                        [None, Some(_)] => false,
                        _ => true,
                    })
                };
                let any = || {
                    orders(&at)
                        .into_iter()
                        .filter(rising)
                        .find_map(|order| Some((self.stacked(&order, &used, &loops, (top, end), Rooms::Any)?, order)))
                };
                let (needs, order) = every.or_else(together).or_else(any).ok_or(not)?;
                (order, needs)
            }
        };
        // And the bytes of the access are in a thread's part, the first step.
        let first = order.first().and_then(|&at| used.iter().find(|digit| digit.at == at));
        let mut inside = match first {
            None => true,
            Some(first) => {
                let rest = first.step.sub(&Poly::int(end)).ok_or(not)?;
                at >= 0 && c.need([rest], Why::Apart(pointer))
            }
        };
        for need in needs {
            inside &= c.need(need, Why::Apart(pointer));
        }
        if !inside {
            return Err(not);
        }
        // The axes its digits are along keep the pointer's threads apart, and so do those its pins are along.
        let axis = |index: &Atom| match index {
            Atom::Thread(d) | Atom::Block(d) => 1 << d,
            _ => 0,
        };
        let pinned = pins.iter().fold(0, |bits, (index, _)| bits | axis(index));
        *c.parted.entry(pointer).or_default() |= order.iter().fold(pinned, |bits, &(d, _)| bits | 1 << d);
        self.frames.insert(pointer, Frame { shift, axes, order, pins, top });
        Ok(())
    }

    /// What a launch is to hold for the digits of `used` in `order` to keep to their places, with what `loops` add to
    /// the offset, each a list of numbers of which one at least is not less than 0; or `None` where kernite finds no
    /// such numbers, or where some are not so on every launch, but where `rooms` lets the launch hold, of a digit
    /// whose step the compares here do not keep what the digits before it add within, that its step holds the whole
    /// grid of the digit right before it. Each loop moves the offset by whole grids of a digit, or by multiples of
    /// `top.0`, and what the digits before each add stays from 0 to its step less the first's, which the part of a
    /// thread is within; and where there is a top, what all add, with the `top.1` bytes into the part that an access
    /// ends at, stays from 0 to it.
    fn stacked(
        &self,
        order: &[(u8, bool)],
        used: &[Digit],
        loops: &[(&[Term<Atom>], i128)],
        (top, end): (i128, i128),
        rooms: Rooms,
    ) -> Option<Vec<Vec<Number>>> {
        let ordered: Vec<&Digit> = order.iter().filter_map(|&at| used.iter().find(|digit| digit.at == at)).collect();
        let Some(first) = ordered.first() else { return Some(vec![]) };
        // The rounds of each loop are in the last digit whose whole grid its step is a multiple of.
        let mut digits: Vec<Number> = ordered.iter().map(|digit| digit.digit.clone()).collect();
        for &(k, f) in loops {
            match ordered.iter().rposition(|digit| whole(digit, k, f)) {
                Some(place) => {
                    let digit = digits.get_mut(place)?;
                    *digit = digit.add(&Poly::term(k.to_vec(), f))?;
                }
                None if top != 0 && f % top == 0 => {}
                None => return None,
            }
        }
        // Whether `p` is not less than 0 for any thread where the facts hold, whatever the launch is.
        let holds = |p: &Number| {
            let none = Number::default();
            let mut search = Search { wanted: always, ..Search::new(&self.facts, over_the_launch, &none) };
            search.search(p, DEPTH);
            !search.found.is_empty()
        };
        let (mut lower, mut needs, mut before) = (Number::default(), vec![], None::<&Digit>);
        for (i, (digit, adds)) in ordered.iter().zip(&digits).enumerate() {
            if i > 0 {
                let rest = digit.step.sub(&first.step)?.sub(&lower)?;
                if !holds(&lower) {
                    return None;
                }
                // Where the compares here do not keep what the digits before add within the step: a step that holds
                // the whole grid of the digit before, which the launch checks, and what the digits before that add
                // within its step.
                if !holds(&rest) {
                    let before = before.filter(|before| match rooms {
                        Rooms::None => false,
                        Rooms::Blocks => digit.at.1 && before.at == (digit.at.0, false),
                        Rooms::Any => true,
                    })?;
                    let room = digit.step.sub(&before.grid)?;
                    if !holds(&rest.sub(&room)?) {
                        return None;
                    }
                    needs.push(vec![room]);
                }
            }
            lower = lower.add(adds)?;
            before = Some(digit);
        }
        if top != 0 && !(holds(&lower) && holds(&Poly::int(top.checked_sub(end)?).sub(&lower)?)) {
            return None;
        }
        Some(needs)
    }
}

/// Why a write of shared memory may race.
const MEETS_WRITE: &str =
    "writes a word of shared memory that another thread of its block may reach between the same barriers";

/// Why a read of shared memory may race.
const MEETS_READ: &str =
    "reads a word of shared memory that another thread of its block may write between the same barriers";

/// Why an access of shared memory may meet another thread's copy in flight.
const MEETS_COPY: &str = "reaches a word of shared memory that a copy of another thread of its block, `cp.async`, may \
                          write before the barrier after that thread waits for it";

/// Why an access of shared memory may meet a copy of its own thread in flight.
const OWN_COPY: &str = "reaches shared memory that a copy of its own thread, `cp.async`, may still write: \
                        `cp.async.wait_group` waits for it";

/// Why a write of shared memory may meet a copy in bulk of another thread's in flight, which reads it.
const MEETS_STORE: &str = "writes a word of shared memory that a bulk copy of another thread of its block, \
                           `cp.async.bulk`, may read before the barrier after that thread waits for it";

/// Why a write of shared memory may meet a copy in bulk of its own thread's in flight.
const OWN_STORE: &str = "writes shared memory that a bulk copy of its own thread, `cp.async.bulk`, may still read: \
                         `cp.async.bulk.wait_group.read` waits for it";

/// Why a barrier, or an instruction of a warp's where `warp`, is refused where [`unequal`] says that some thread of its
/// block, or of its warp, may not reach it as often as the rest: it comes after a guard that ends some threads and not
/// others, `ends`, or it is on the way of a jump that the threads do not take alike.
pub fn not_reached(ends: bool, peers: Peers) -> &'static str {
    match (ends, peers) {
        (true, Peers::Block) => {
            "comes after a guard that ends some threads of a block and not others, which would not reach it"
        }
        (true, Peers::Warp | Peers::Row) => {
            "comes after a guard that ends some threads of a warp and not others, which would not reach it"
        }
        (true, Peers::Cluster) => {
            "comes after a guard that ends some threads of a cluster and not others, which would not reach it"
        }
        (false, Peers::Block) => {
            "is on the way of a jump that not every thread of its block takes alike, so that they may not all reach \
             it as often"
        }
        (false, Peers::Warp | Peers::Row) => {
            "is on the way of a jump that not every thread of its warp takes alike, so that they may not all reach \
             it as often"
        }
        (false, Peers::Cluster) => {
            "is on the way of a jump that not every thread of its cluster takes alike, so that they may not all \
             reach it as often"
        }
    }
}

/// Why an address is not followed.
const FAR: &str = "reaches an address too far for kernite to follow";

/// What multiplies the thread's index along each axis in `p`, and what multiplies none: `None` where a term has two.
pub(crate) fn affine(p: &Number) -> Option<(Number, [Number; 3])> {
    let (mut shift, mut steps) = (Poly::default(), <[Number; 3]>::default());
    for (k, c) in p.terms() {
        let thread = |a: &Term<Atom>| matches!(a, Term::Its(Atom::Thread(_)));
        let rest: Vec<Term<Atom>> = k.iter().copied().filter(|a| !thread(a)).collect();
        let part = match k.iter().find(|a| thread(a)) {
            None => &mut shift,
            Some(_) if k.len() - rest.len() > 1 => return None,
            Some(Term::Its(Atom::Thread(d))) => steps.get_mut(usize::from(*d))?,
            Some(_) => return None,
        };
        *part = part.add(&Poly::term(rest, c))?;
    }
    Some((shift, steps))
}

/// The steps along each axis, where each is a number known now.
pub(crate) fn constants(steps: &[Number; 3]) -> Option<[i128; 3]> {
    let [x, y, z] = steps.each_ref().map(Poly::constant);
    Some([x?, y?, z?])
}

/// An index that tells apart the threads of a block, for an access whose address moves by `steps` along the axes: its
/// step, the one of `steps` least far from 0 but 0, and what it multiplies, the index along each axis times the number
/// that it is in that axis's step, none below 0. `None` where a step is no multiple of it, or of the other sign.
pub(crate) fn flat(steps: [i128; 3]) -> Option<(i128, [i128; 3])> {
    let Some(unit) = steps.into_iter().filter(|&s| s != 0).min_by_key(|s| s.unsigned_abs()) else {
        return Some((0, [0; 3]));
    };
    let mut radix = [0; 3];
    for (r, s) in radix.iter_mut().zip(steps) {
        (s % unit == 0 && s / unit >= 0).then(|| *r = s / unit)?;
    }
    Some((unit, radix))
}

/// The least and the most of an index that a thread of `r` has, where each of its indices along the axes is the
/// number in `radix` times it: the most where the compares say each that it is in, and `r`'s bytes.
fn line(r: &Reach, radix: [i128; 3]) -> Option<(i128, Option<i128>, i128)> {
    let (mut from, mut to) = (0_i128, Some(0_i128));
    for ((k, least), most) in radix.into_iter().zip(r.from).zip(r.to) {
        from = from.checked_add(k.checked_mul(least)?)?;
        let most = match (k, most) {
            (0, _) => Some(0),
            (k, Some(t)) => Some(k.checked_mul(t)?),
            (_, None) => None,
        };
        to = match (to, most) {
            (Some(to), Some(most)) => Some(to.checked_add(most)?),
            _ => None,
        };
    }
    Some((from, to, r.bytes))
}

/// Whether two threads of a block, one running `a` and the other `b`, may reach one byte, on a launch that holds
/// `conditions`, to which it adds what keeps them apart where only the launch can: along the axes of
/// [`Conditions::single`], a launch has one thread in a block.
fn meet(a: &Reach, b: &Reach, conditions: &mut Conditions) -> bool {
    let single = conditions.single();
    if a.array != b.array {
        return false;
    }
    // One thread makes both: along each axis, a block has one thread, or the compares keep both to one index, the same.
    let (a_at, b_at) = (a.from.into_iter().zip(a.to), b.from.into_iter().zip(b.to));
    if single.into_iter().zip(a_at.zip(b_at)).all(|(one, ((a_from, a_to), (b_from, b_to)))| {
        one || a_to == Some(a_from) && b_to == Some(b_from) && a_from == b_from
    }) {
        return false;
    }
    // What a loop moves, or kernite does not work out, one thread has and another has not: it may be any.
    if [a, b].iter().any(|r| r.at.terms().any(|(k, _)| moving(k))) {
        return true;
    }
    let (Some((s, v)), Some((t, w))) = (affine(&a.at), affine(&b.at)) else { return true };
    let (Some(v), Some(w)) = (constants(&v), constants(&w)) else { return true };
    // Two threads apart along an axis that the steps do not move along are none: a block has one thread along it, or
    // the compares keep each access to one index there, the same.
    let fixed = |radix: [i128; 3]| {
        let (a_at, b_at) = (a.from.into_iter().zip(a.to), b.from.into_iter().zip(b.to));
        let mut axes = radix.into_iter().zip(single).zip(a_at.zip(b_at));
        axes.all(|((k, one), ((a_from, a_to), (b_from, b_to)))| {
            k != 0 || one || a_to == Some(a_from) && b_to == Some(b_from) && a_from == b_from
        })
    };
    let d = s.sub(&t).and_then(|d| d.constant()).filter(|_| v == w && fixed(v));
    // Apart for each difference of the threads' indices that the compares let them have, as `box_apart` says; or by
    // one index, on a launch that has room for it.
    !(d.is_some_and(|d| box_apart(a, b, v, d))
        || d.zip(flat(v)).is_some_and(|(d, (unit, radix))| {
            let lines = line(a, radix).zip(line(b, radix));
            lines.is_some_and(|(a, b)| distance_apart(a, b, unit, d)) && nested(radix, conditions)
        })
        || ranges(a, b, conditions))
}

/// Has a launch keep the number in `radix` of each axis past all that the threads of a block add along the axes of
/// smaller ones, so that no two of them have one index of [`flat`]'s; and whether it may.
fn nested(radix: [i128; 3], conditions: &mut Conditions) -> bool {
    let pairs = AXES.into_iter().zip(radix).flat_map(|at| AXES.into_iter().zip(radix).map(move |other| (at, other)));
    let mut rooms = pairs.filter(|&((d, r), (e, q))| d != e && 0 < r && r <= q);
    rooms.all(|((d, r), (_, q))| {
        let room = launch(Quantity::Threads(d)).scale(-r).and_then(|p| p.add(&Poly::int(q)));
        room.is_some_and(|room| conditions.need([room], Why::SharedApart))
    })
}

/// Whether the bytes of `a` are all before those of `b` over the threads of a block, or all after them, where no loop
/// moves either address: what is between them is not below 0 on any launch, or, a sum of the launch's numbers, each
/// launch holds it, as the launcher checks, where no compare keeps a thread's index from the last of its block. The
/// least launch on which each is made by two threads along each axis that either address moves along holds it: what
/// keeps them apart where one is made by one thread alone, or by none, is a race.
fn ranges(a: &Reach, b: &Reach, conditions: &mut Conditions) -> bool {
    let (Some((s, v)), Some((t, w))) = (affine(&a.at), affine(&b.at)) else { return false };
    let (Some(v), Some(w)) = (constants(&v), constants(&w)) else { return false };
    let gaps = [gap(a, &s, v, b, &t, w), gap(b, &t, w, a, &s, v)];
    if gaps.iter().flatten().any(|gap| gap.terms().all(|(_, c)| c >= 0)) {
        return true;
    }
    // The threads of that launch along an axis, of whose numbers the gap's are, the others 1.
    let threads = |d: usize| match (v.get(d)?, w.get(d)?) {
        (0, 0) => Some(1),
        _ => a.from.get(d)?.max(b.from.get(d)?).checked_add(2),
    };
    let number = |a: &Term<Atom>| match a {
        Term::Its(Atom::Launch(Quantity::Threads(d))) => threads(usize::from(*d)),
        _ => Some(1),
    };
    let held = |gap: &Number| {
        let term = |(atoms, c): (&[Term<Atom>], i128)| atoms.iter().try_fold(c, |c, a| c.checked_mul(number(a)?));
        gap.terms().try_fold(0_i128, |sum, t| sum.checked_add(term(t)?)).is_some_and(|sum| sum >= 0)
    };
    gaps.into_iter().flatten().any(|gap| held(&gap) && conditions.need([gap], Why::SharedApart))
}

/// The most differences of the indices of two threads that [`box_apart`] tries.
const BOX: i128 = 1 << 16;

/// Whether `a` and `b`, whose addresses move by `steps` along the axes, and of which `a`'s is `d` bytes past `b`'s for
/// one thread, reach apart for each two threads of a block that differ, by each difference of their indices that the
/// compares let them have: along an axis of a step, from the least of the one making `a` less the most of the other
/// to its most less the other's least, where both mosts are some; along one of none, none, as `fixed` of [`meet`]
/// keeps it. A padded layout's copies, `row + 130 piece + 64 j` of rows `g + 8 z` and pieces `c` say, are apart by
/// it where no one index along the axes tells the threads apart. False where the differences are more than [`BOX`].
fn box_apart(a: &Reach, b: &Reach, steps: [i128; 3], d: i128) -> bool {
    let mut spans = [(0_i128, 0_i128); 3];
    let mut count = 1_i128;
    for (((span, step), (a_from, a_to)), (b_from, b_to)) in
        spans.iter_mut().zip(steps).zip(a.from.into_iter().zip(a.to)).zip(b.from.into_iter().zip(b.to))
    {
        if step == 0 {
            continue;
        }
        let (Some(a_to), Some(b_to)) = (a_to, b_to) else { return false };
        let (Some(low), Some(high)) = (a_from.checked_sub(b_to), a_to.checked_sub(b_from)) else { return false };
        *span = (low, high);
        count = count.saturating_mul(high.saturating_sub(low).saturating_add(1).max(0));
    }
    if count > BOX {
        return false;
    }
    let [(x0, x1), (y0, y1), (z0, z1)] = spans;
    let [sx, sy, sz] = steps;
    (x0..=x1).all(|x| {
        (y0..=y1).all(|y| {
            (z0..=z1).all(|z| {
                let at = [sx.checked_mul(x), sy.checked_mul(y), sz.checked_mul(z)]
                    .into_iter()
                    .try_fold(d, |sum, p| sum.checked_add(p?));
                (x, y, z) == (0, 0, 0) || at.is_some_and(|at| !(-a.bytes < at && at < b.bytes))
            })
        })
    })
}

/// Whether `a` and `b`, each the least and the most index of its threads, where the most is some, and its bytes, whose
/// addresses move by `step` for each thread, and of which `a`'s is `d` bytes past `b`'s for one thread, reach apart
/// for each two threads of a block, `d + step * k` bytes apart where their indices are `k` apart.
fn distance_apart(a: (i128, Option<i128>, i128), b: (i128, Option<i128>, i128), step: i128, d: i128) -> bool {
    // The indices of the two threads apart: those the compares let each have.
    let ((a_from, a_to, a_bytes), (b_from, b_to, b_bytes)) = (a, b);
    let one = |(from, to, _): (i128, Option<i128>, i128)| to == Some(from);
    let overlaps = |apart: i128| -a_bytes < apart && apart < b_bytes;
    if step == 0 {
        return !overlaps(d) || one(a) && one(b) && a_from == b_from;
    }
    let (least, most) = (b_to.map(|to| a_from - to), a_to.map(|to| to - b_from));
    // `step * k` is as `-step * -k`.
    let (step, least, most) = match step > 0 {
        true => (step, least, most),
        false => (step.saturating_neg(), most.map(i128::saturating_neg), least.map(i128::saturating_neg)),
    };
    // The `k` with `-a.bytes < d + step * k < b.bytes`.
    let (Some(low), Some(high)) = ((-a_bytes).checked_sub(d), b_bytes.checked_sub(d)) else { return false };
    let first = low.div_euclid(step) + 1;
    let last = (high - 1).div_euclid(step);
    let first = least.map_or(first, |k| first.max(k));
    let last = most.map_or(last, |k| last.min(k));
    // Apart where no `k` but 0, the same thread, is there.
    first > last || first == 0 && last == 0
}

/// What is between the last byte `a` reaches, whose address is `s` and `v[d]` times the thread's index along each axis
/// `d`, and the first `b` does, whose is `t` and `w[d]` times it, over the threads of a block: not below 0 where every
/// byte of `a` is before every byte of `b`. `None` where a factor is past `i128`.
fn gap(a: &Reach, s: &Number, v: [i128; 3], b: &Reach, t: &Number, w: [i128; 3]) -> Option<Number> {
    // The index along `d` that `most` says, or else the last of a block's threads.
    let index = |d, most: Option<i128>| match most {
        Some(most) => Some(Poly::int(most)),
        None => launch(Quantity::Threads(d)).sub(&Poly::int(1)),
    };
    // Along each axis, the index of the thread that reaches furthest along it, up or down.
    let reach = |r: &Reach, shift: &Number, steps: [i128; 3], up: bool| {
        let mut axes = AXES.into_iter().zip(steps).zip(r.from.into_iter().zip(r.to));
        axes.try_fold(shift.clone(), |at, ((d, step), (from, to))| {
            let far = if (step > 0) == up && step != 0 { index(d, to) } else { Some(Poly::int(from)) };
            at.add(&far?.scale(step)?)
        })
    };
    let a_end = reach(a, s, v, true).and_then(|p| p.add(&Poly::int(a.bytes)));
    let b_start = reach(b, t, w, false);
    a_end.zip(b_start).and_then(|(end, start)| start.sub(&end))
}

/// The first access of `reaches`, by its item in `p`, that may reach a byte that it or one before it reaches by another
/// thread of its block between the same barriers, one of the two writing it, and why not. `barrier` says which items
/// are barriers, which each thread of a block is to pass in one order, as [`unequal`] says. Two accesses are between
/// the same barriers where a way from one barrier, or from the top, comes to each before another barrier: whether or
/// not a way goes from one to the other, as the threads of a block may take different ones. A launch holds
/// `conditions`, to which it adds what keeps two accesses apart where only the launch can.
///
/// # Errors
///
/// As [`forward`] says.
pub fn races<Op>(
    p: &Program<Op>,
    reaches: &BTreeMap<usize, Reach>,
    barrier: impl Fn(usize) -> bool,
    conditions: &mut Conditions,
) -> Result<Option<(usize, &'static str)>, Error> {
    let since = phases(p, barrier)?;
    let since = |at: usize| since.get(at).and_then(Option::as_ref);
    Ok(reaches.iter().find_map(|(&at, new)| {
        let from = since(at)?;
        let met = reaches.range(..=at).any(|(&before, old)| {
            (new.write || old.write)
                && !(new.atomic && old.atomic && new.bytes == old.bytes)
                && since(before).is_some_and(|other| !from.is_disjoint(other))
                && meet(new, old, conditions)
        });
        met.then_some((at, if new.write { MEETS_WRITE } else { MEETS_READ }))
    }))
}

/// The barriers that a thread may have passed last before each item of `p`, of those `barrier` says are, the top of the
/// kernel as one past the items: `None` for an item that no way comes to.
fn phases<Op>(p: &Program<Op>, barrier: impl Fn(usize) -> bool) -> Result<Vec<Option<BTreeSet<usize>>>, Error> {
    let step = |at: usize, _: &Inst<Op, VReg>, now: &mut BTreeSet<usize>| {
        let before = now.clone();
        if barrier(at) {
            *now = BTreeSet::from([at]);
        }
        before
    };
    let top = BTreeSet::from([p.body.len()]);
    forward(p, top, |a, b, _| a | b, step, |_, _, _| {})
}

/// The first item of `p` at which an access of `reaches` may meet a copy of shared memory in flight, `cp.async`, or
/// a copy in bulk of shared memory to global memory, `cp.async.bulk`, and why: one of another thread of its block in a
/// phase the copy may be in flight in, or one of its own thread's in flight before it, where one of them writes. A copy
/// is an access of `reaches` too, by the item that starts it, and `pending` says which copies may be in flight before
/// each item, as [`pending`](crate::pending) gives them. A copy writes its bytes, or reads them, at any time while it
/// is in flight; its thread is past it once it waits for it, and another thread past a barrier after that. `barrier`
/// and `conditions` are as [`races`] takes them.
///
/// # Errors
///
/// As [`forward`] says.
pub fn copies_meet<Op>(
    p: &Program<Op>,
    reaches: &BTreeMap<usize, Reach>,
    pending: &[Option<Pending>],
    barrier: impl Fn(usize) -> bool,
    conditions: &mut Conditions,
) -> Result<Option<(usize, &'static str)>, Error> {
    let since = phases(p, barrier)?;
    let since = |at: usize| since.get(at).and_then(Option::as_ref);
    // The phases each copy may be in flight in.
    let mut flight: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (at, held) in pending.iter().enumerate() {
        let (Some(held), Some(phase)) = (held, since(at)) else { continue };
        for &copy in held.keys() {
            flight.entry(copy).or_default().extend(phase);
        }
    }
    let copies: Vec<(usize, &Reach, &BTreeSet<usize>)> =
        flight.iter().filter_map(|(&c, phases)| Some((c, reaches.get(&c)?, phases))).collect();
    for (&at, r) in reaches {
        // Another thread's copy in flight in this access's phase, or, for a copy, in one this one may be in flight in:
        // what it reads where it starts, it reads from global memory.
        let phase = flight.get(&at).or_else(|| since(at));
        let writes = |copy: &Reach| copy.write || r.write;
        let met = phase.and_then(|phase| {
            copies.iter().find(|(_, copy, ps)| !ps.is_disjoint(phase) && writes(copy) && meet(copy, r, conditions))
        });
        if let Some((_, copy, _)) = met {
            return Ok(Some((at, if copy.write { MEETS_COPY } else { MEETS_STORE })));
        }
        // A copy of its own thread's in flight before it.
        let held = pending.get(at).and_then(Option::as_ref);
        let mut own = held.into_iter().flat_map(|held| held.keys()).filter_map(|c| reaches.get(c));
        if let Some(copy) = own.find(|copy| writes(copy) && !own_apart(copy, r, conditions)) {
            return Ok(Some((at, if copy.write { OWN_COPY } else { OWN_STORE })));
        }
    }
    Ok(None)
}

/// Whether one thread's `a` and `b` reach apart wherever it makes each: of two variables, or at addresses a constant
/// apart that no loop moves, and the thread's index alike in both, or by their [`ranges`] over the threads of a block,
/// on a launch that holds `conditions`, to which it adds.
fn own_apart(a: &Reach, b: &Reach, conditions: &mut Conditions) -> bool {
    if a.array != b.array {
        return true;
    }
    if [a, b].iter().any(|r| r.at.terms().any(|(k, _)| moving(k))) {
        return false;
    }
    let d = a.at.sub(&b.at).and_then(|d| d.constant());
    d.is_some_and(|d| d >= b.bytes || d + a.bytes <= 0) || ranges(a, b, conditions)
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
    /// What one of its ways says, a number not below 0 there, which is below 0 on the other.
    pub fact: Option<Number>,
}

/// What a compare whose one way says `fact`, a number not below 0, compares, if it parts no warp of one row, of a block
/// with whole warps along x: `fact` where it is of numbers that the threads of such a warp have the same, the launch's,
/// the block's and the index along y and z; or the number, `fact` or what the other way says not below 0, `-1 - fact`,
/// that is the index along x and a multiple of 32 of those numbers, in which the threads of the warp are on one side of
/// 0: `Warp.side` of `lean/Kernite/Phases.lean`.
pub fn by_warps(fact: &Number) -> Option<Number> {
    let x = [Term::Its(Atom::Thread(0))];
    let row =
        |a: &Term<Atom>| matches!(a, Term::Its(Atom::Block(_) | Atom::Rank | Atom::Launch(_) | Atom::Thread(1 | 2)));
    if fact.terms().all(|(atoms, _)| atoms.iter().all(row)) {
        return Some(fact.clone());
    }
    [Some(fact.clone()), Poly::int(-1).sub(fact)].into_iter().flatten().find(|f| {
        f.terms().any(|(atoms, c)| atoms == x && c == 1)
            && f.terms().all(|(atoms, c)| atoms == x || atoms.iter().all(row) && c % 32 == 0)
    })
}

/// Whose threads [`unequal`] asks of, and a barrier is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Peers {
    /// A block's.
    Block,
    /// A warp's.
    Warp,
    /// A warp's of one row.
    Row,
    /// A cluster's, which may differ in their blocks' indices and ranks.
    Cluster,
}

/// For each item of `p`'s body that the `peers`' threads may not all run as often, the item of `splits` that makes it
/// so: one whose compare is not the same for each of them, and for those of a warp of one row, one that is not
/// [`by_warps`]. What
/// a thread runs from it until the first place that every way from it runs, where they come together again, is theirs
/// alone. A loop that has such an item is one they may not go round as often, and so is each number that counts its
/// rounds. The peers, of a block or of a warp, have the same each number of its own, [`Term::Opaque`], that `common`
/// has by its item and its variable.
///
/// # Errors
///
/// As [`forward`] says.
pub fn unequal<Op>(
    p: &Program<Op>,
    splits: &[Split],
    peers: Peers,
    common: &BTreeSet<(usize, u32)>,
) -> Result<Vec<Option<usize>>, Error> {
    let leaves: Vec<usize> = splits.iter().filter(|s| s.ends).map(|s| s.at).collect();
    let mut apart: Vec<Option<usize>> = vec![None; p.body.len()];
    loop {
        let alike = |n: &Number| {
            n.terms().flat_map(|(atoms, _)| atoms).all(|a| match a {
                // What a warp loaded together, another may not have; and blocks of a cluster differ.
                Term::Its(a) => {
                    !matches!(a, Atom::Thread(_) | Atom::Loaded(..))
                        && (peers != Peers::Cluster || !matches!(a, Atom::Block(_) | Atom::Rank))
                }
                Term::Opaque { at, var } => peers != Peers::Cluster && common.contains(&(*at, *var)),
                Term::Round(head) | Term::Rounds(head) => apart.get(*head).is_some_and(Option::is_none),
            })
        };
        let rows = |s: &Split| peers == Peers::Row && s.fact.as_ref().and_then(by_warps).is_some();
        let splitting = splits.iter().filter(|s| !rows(s) && !s.compared.as_ref().is_some_and(|c| c.iter().all(alike)));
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

    /// The search for bounds searches a number again only with more facts to take, so that facts that each put back
    /// what another took out, as many as a kernel compares, cost it a few tries each; and one that has no end of
    /// numbers to try stops at [`TRIES`], with the bounds it has found.
    #[test]
    fn a_search_that_finds_no_bound_tries_a_bounded_number_of_numbers() {
        let (a, b) = (Poly::atom(Term::<Atom>::Round(0)), Poly::atom(Term::<Atom>::Round(1)));
        let slack = Poly::int(100).sub(&b).unwrap_or_default();
        let tries = |facts: &[Number]| {
            let none = Number::default();
            let mut search = Search::new(facts, over_the_launch, &none);
            search.search(&slack, DEPTH);
            (!search.found.is_empty(), TRIES - search.tries)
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

    /// A number of the launch's below 0 is taken out by a fact, with the thread's number that the fact adds: of a block
    /// past the first `split`, `ctaid.z >= split`, its rows from `128 (ctaid.z - split)`, times `quads`, are not below
    /// 0 on any launch, where it took the block for the first, and the launch had to hold `quads >= 128 quads split`.
    #[test]
    fn a_fact_takes_out_a_number_of_the_launchs_with_the_threads() {
        let atom = |a| Poly::atom(Term::Its(a));
        let (z, quads) = (atom(Atom::Block(2)), atom(Atom::Launch(Quantity::Param(0))));
        let split = atom(Atom::Launch(Quantity::Param(1)));
        let past = z.sub(&split).unwrap_or_default();
        let slack = past.mul(&quads).and_then(|p| p.scale(128)?.add(&quads)).unwrap_or_default();
        let found = |facts: &[Number]| bounds(&slack, facts, over_the_launch, &Number::default());
        let launch = quads.mul(&split).and_then(|p| quads.sub(&p.scale(128)?)).unwrap_or_default();
        assert_eq!(found(&[]), vec![launch.clone()]);
        assert_eq!(found(std::slice::from_ref(&past)), vec![quads]);
        // So the number, which no loop moves, does not wrap below 0 on any launch.
        let wraps = |facts: &[Number]| {
            let mut c = Conditions::default();
            assert!(c.fits(&slack, 32, facts));
            c.needs.into_keys().collect::<Vec<_>>()
        };
        assert!(wraps(&[]).contains(&launch));
        assert!(!wraps(&[past]).contains(&launch));
    }
}
