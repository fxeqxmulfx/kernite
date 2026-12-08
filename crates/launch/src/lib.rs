//! What a launch of a kernel that is no `unsafe fn` must hold for the kernel to be safe, and the check of it, which
//! `kernite-cuda` and `kernite-cpu` make before the kernel runs. A crate of kernels does not add it: it adds
//! `kernite-macros`, whose launchers check.

/// A number a condition on a launch is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// How many threads each block has along axis `.0`, 0 for x, 1 for y and 2 for z: the kernel's `ntid.x` say.
    Threads(u8),
    /// How many blocks the grid has along axis `.0`: the kernel's `nctaid.x` say.
    Blocks(u8),
    /// The number that parameter `i` is.
    Param(usize),
    /// How many elements the memory has that pointer parameter `i` is lent.
    Len(usize),
    /// How many bytes of shared memory the launch gives each block, beside what the kernel declares: its grid's
    /// `shared`.
    Shared,
    /// How many blocks a cluster has, `cluster_nctarank`: those the kernel declares, `#[reqnctapercluster(n)]`, as
    /// `Why::Cluster` says, or 1.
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
    /// Each element the kernel reaches of its blocks' shared memory is inside it.
    SharedInside,
    /// No two threads of a block reach one byte of its shared memory between the same barriers, one writing it: the
    /// block's threads run along x alone.
    SharedApart,
    /// The grid runs along the axes of `.0` alone, bit `d` for axis `d`, which are those whose index the kernel's
    /// addresses have: along each other it has one block of one thread.
    Along(u8),
    /// The threads of each warp work together, `shfl.sync` say, every one of the 32 of them: each block has whole
    /// warps, a multiple of 32 threads.
    Warps,
    /// The threads of each warp take one way from a compare of their index along x with a multiple of 32: each block
    /// has whole warps along x, a multiple of 32 threads, so that each warp is of one row.
    Rows,
    /// The kernel runs its blocks in clusters of `.0` along x, `#[reqnctapercluster(n)]`, which is
    /// `Quantity::Cluster`: the grid has a multiple of them along x.
    Cluster(u32),
}

/// A condition on a launch of a kernel that is no `unsafe fn`: one at least of its sums is not negative. A sum is of
/// terms, each a factor and the quantities multiplied by it, none for a number alone. One that is `Why::Aligned`,
/// `Why::Along`, `Why::Warps`, `Why::Rows` or `Why::Cluster` has no sum: it says where the memory is, which axes the
/// grid runs along, that a block has whole warps, or whole warps along x, or how many blocks a cluster has.
#[derive(Clone, Copy, Debug)]
pub struct Requirement {
    /// The sums: of each, its terms.
    pub sums: &'static [&'static [(i128, &'static [Quantity])]],
    /// What the condition keeps true.
    pub why: Why,
}

/// What a launch of a kernel is, for its conditions to be worked out: the threads of each block and the blocks of its
/// grid along x, y and z, the bytes of shared memory it gives each block, the blocks of a cluster, the names of its
/// parameters, the number each is, or how many elements the memory lent for it has, a float being 0, and where that
/// memory is, a parameter that is no pointer being at 0.
struct Launch<'a> {
    threads: [u64; 3],
    blocks: [u64; 3],
    shared: u64,
    cluster: u32,
    params: &'a [&'a str],
    values: &'a [i128],
    addresses: &'a [u64],
}

impl Launch<'_> {
    /// What `q` is in this launch.
    fn value(&self, q: Quantity) -> i128 {
        let of = |i: usize| self.values.get(i).copied().unwrap_or_default();
        let along = |sizes: [u64; 3], d: u8| sizes.get(usize::from(d)).copied().unwrap_or_default().into();
        match q {
            Quantity::Threads(d) => along(self.threads, d),
            Quantity::Blocks(d) => along(self.blocks, d),
            Quantity::Param(i) | Quantity::Len(i) => of(i),
            Quantity::Shared => self.shared.into(),
            Quantity::Cluster => self.cluster.into(),
        }
    }

    /// `q` as the launcher's Rust writes it.
    fn name(&self, q: Quantity) -> String {
        let param = |i: usize| self.params.get(i).copied().unwrap_or("?");
        match q {
            Quantity::Threads(d) => format!("grid.threads[{d}]"),
            Quantity::Blocks(d) => format!("grid.blocks[{d}]"),
            Quantity::Param(i) => param(i).into(),
            Quantity::Len(i) => format!("{}.len()", param(i)),
            Quantity::Shared => "grid.shared".into(),
            Quantity::Cluster => "cluster_nctarank".into(),
        }
    }

    /// How far past a multiple of `bytes` the memory lent for pointer parameter `i` is.
    fn past(&self, i: usize, bytes: u64) -> u64 {
        self.addresses.get(i).copied().unwrap_or_default().checked_rem(bytes).unwrap_or_default()
    }

    /// Whether the launch holds the condition `r`.
    fn holds(&self, r: &Requirement) -> bool {
        match r.why {
            Why::Aligned(i, bytes) => self.past(i, bytes) == 0,
            // The grid's sizes along the other axes, its warps and its clusters, are held before.
            Why::Along(_) | Why::Warps | Why::Rows | Why::Cluster(_) => true,
            _ => r.sums.iter().any(|terms| self.sum(terms).is_some_and(|sum| sum >= 0)),
        }
    }

    /// The term of `factor` times `quantities`, as Rust writes it, where `factor` is the size of the term's factor: no
    /// `i128` holds that of `i128::MIN`.
    fn term(&self, factor: u128, quantities: &[Quantity]) -> String {
        let mut parts: Vec<String> = quantities.iter().map(|&q| self.name(q)).collect();
        if factor != 1 || parts.is_empty() {
            parts.insert(0, factor.to_string());
        }
        parts.join(" * ")
    }

    /// The condition as Rust writes it, each sum in backticks, `or` between them: the terms with a factor above 0 on
    /// the left, and the others on the right; an alignment in words, with its parameter's name in backticks.
    fn written(&self, r: &Requirement) -> String {
        if let Why::Aligned(i, bytes) = r.why {
            return format!("`{}` is at a multiple of {bytes} bytes", self.params.get(i).copied().unwrap_or("?"));
        }
        let sums = r.sums.iter().map(|terms| {
            let side = |above: bool| {
                let terms: Vec<String> = terms
                    .iter()
                    .filter(|(factor, _)| (*factor > 0) == above)
                    .map(|(factor, quantities)| self.term(factor.unsigned_abs(), quantities))
                    .collect();
                if terms.is_empty() { "0".to_string() } else { terms.join(" + ") }
            };
            format!("`{} >= {}`", side(true), side(false))
        });
        sums.collect::<Vec<_>>().join(" or ")
    }

    /// Each quantity the condition names, with its value, in the order the condition is written; where the memory is,
    /// and how far past a multiple of its bytes.
    fn values(&self, r: &Requirement) -> String {
        if let Why::Aligned(i, bytes) = r.why {
            let at = self.addresses.get(i).copied().unwrap_or_default();
            return format!(
                "`{}` is at {at:#x}, {} bytes past a multiple of {bytes}",
                self.params.get(i).copied().unwrap_or("?"),
                self.past(i, bytes)
            );
        }
        let mut named: Vec<Quantity> = vec![];
        for terms in r.sums {
            let (left, right): (Vec<_>, Vec<_>) = terms.iter().partition(|(factor, _)| *factor > 0);
            for &q in left.iter().chain(&right).flat_map(|(_, quantities)| quantities.iter()) {
                if !named.contains(&q) {
                    named.push(q);
                }
            }
        }
        let each: Vec<String> = named.iter().map(|&q| format!("`{}` is {}", self.name(q), self.value(q))).collect();
        each.join(", ")
    }

    /// The sum of `terms`; `None` for one past what a number of 128 bits holds.
    fn sum(&self, terms: &[(i128, &[Quantity])]) -> Option<i128> {
        terms.iter().try_fold(0i128, |sum, (factor, quantities)| {
            let term = quantities.iter().try_fold(*factor, |t, &q| t.checked_mul(self.value(q)))?;
            sum.checked_add(term)
        })
    }
}

/// A launch that held its conditions: its grid's blocks, threads and shared memory, its numbers and memory, and where
/// its conditions are, and how many. Conditions that are `'static` are at one place for as long as the program runs,
/// and never change, so that those where these were are these.
struct Held {
    grid: [u64; 7],
    values: Vec<i128>,
    addresses: Vec<u64>,
    requires: (usize, usize),
}

/// How many sets of 2 launches that held each thread keeps: a launch is kept in the set of its hash, in the place of
/// the one of the 2 that held longer ago, so that a launch that comes once does not put out one that comes again.
const SETS: usize = 4096;

thread_local! {
    /// The launches that held that the thread keeps, which a launch the same as one holds without its conditions
    /// worked out again: each set's last first.
    static HELD: std::cell::RefCell<Vec<[Option<Held>; 2]>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Held {
    /// Whether it is the launch over `grid`, with `values` and `addresses`, of conditions `requires`.
    fn is(&self, grid: &[u64; 7], values: &[i128], addresses: &[u64], requires: (usize, usize)) -> bool {
        self.requires == requires && self.grid == *grid && self.values == values && self.addresses == addresses
    }
}

/// The set of the launch over `grid`, with `values` and `addresses`, of conditions `requires`.
fn set(grid: &[u64; 7], values: &[i128], addresses: &[u64], requires: (usize, usize)) -> usize {
    let mix = |h: u64, x: u64| (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    let mut h = mix(mix(0, requires.0 as u64), requires.1 as u64);
    for &x in grid.iter().chain(addresses) {
        h = mix(h, x);
    }
    for &v in values {
        h = mix(mix(h, v as u64), (v >> 64) as u64);
    }
    (h >> 32) as usize % SETS
}

/// Whether the thread keeps the launch over `grid`, with `values` and `addresses`, of conditions `requires`, in set
/// `at`, which then has it first.
fn kept(at: usize, grid: &[u64; 7], values: &[i128], addresses: &[u64], requires: (usize, usize)) -> bool {
    HELD.with_borrow_mut(|sets| {
        let Some(set) = sets.get_mut(at) else { return false };
        let is = |held: &Option<Held>| held.as_ref().is_some_and(|h| h.is(grid, values, addresses, requires));
        if set.first().is_some_and(is) {
            return true;
        }
        let second = set.get(1).is_some_and(is);
        if second {
            set.swap(0, 1);
        }
        second
    })
}

/// Keeps a launch that held first in set `at`, in the place of the one that held longer ago.
fn keep(at: usize, held: Held) {
    HELD.with_borrow_mut(|sets| {
        if sets.is_empty() {
            sets.resize_with(SETS, || [None, None]);
        }
        if let Some(set) = sets.get_mut(at) {
            set.swap(0, 1);
            if let Some(first) = set.first_mut() {
                *first = Some(held);
            }
        }
    });
}

/// Checks a launch of `kernel`, which is no `unsafe fn`, over a grid of `blocks` and of `threads` in each along x, y
/// and z, which gives each block `shared` bytes of shared memory, before the kernel runs: what kernite proved of it
/// holds only for a launch that does. `params` are the names of its parameters, `values` the number each is, or how
/// many elements the memory lent for it has, and `addresses` where that memory is, as the launcher's Rust writes them.
/// The grid must run its threads along x and the axes that `requires` says alone, fewer than 2^32 of them along each,
/// so that `ctaid.x * ntid.x + tid.x` numbers each apart in 32 bits; and each of `requires`, which the kernel's proof
/// leaves for the launch, must hold. An error says which does not, as the Rust of the launcher writes it, with the
/// value of each number it is over, or where the memory is. A thread keeps launches that held, 8192 at most, and a
/// launch the same as one of them, of the same grid, numbers, memory and conditions, holds at once.
#[expect(clippy::too_many_arguments, reason = "each is a part of the launch, which a runtime has as it is")]
pub fn check(
    blocks: [u64; 3],
    threads: [u64; 3],
    shared: u64,
    kernel: &str,
    params: &[&str],
    values: &[i128],
    addresses: &[u64],
    requires: &'static [Requirement],
) -> Result<(), String> {
    let grid = [blocks[0], blocks[1], blocks[2], threads[0], threads[1], threads[2], shared];
    let place = (requires.as_ptr().addr(), requires.len());
    let at = set(&grid, values, addresses, place);
    if kept(at, &grid, values, addresses, place) {
        return Ok(());
    }
    let axes = requires.iter().find_map(|r| if let Why::Along(axes) = r.why { Some(axes) } else { None });
    let axes = axes.unwrap_or(1);
    let has = |d: u8| axes & 1 << d != 0;
    let names = || {
        let names: Vec<&str> = (0..3).zip(["x", "y", "z"]).filter(|&(d, _)| has(d)).map(|(_, name)| name).collect();
        match names.split_last() {
            Some((last, [])) => (*last).to_string(),
            Some((last, before)) => format!("{} and {last}", before.join(", ")),
            None => String::new(),
        }
    };
    for (size, d, along, what) in [
        (blocks[1], 1, "y", "blocks"),
        (blocks[2], 2, "z", "blocks"),
        (threads[1], 1, "y", "threads in each block"),
        (threads[2], 2, "z", "threads in each block"),
    ] {
        if size != 1 && !has(d) {
            let names = names();
            return Err(format!(
                "`{kernel}` is safe on a grid that runs along {names} alone, for kernite proves that its threads \
                 reach memory apart by their index along {names}: the grid has {size} {what} along {along}"
            ));
        }
    }
    for ((blocks, threads), (d, along)) in blocks.into_iter().zip(threads).zip((0..3).zip(["", "along y", "along z"])) {
        let total = u128::from(blocks) * u128::from(threads);
        if has(d) && total >> 32 != 0 {
            let along = if along.is_empty() { String::new() } else { format!(" {along}") };
            return Err(format!(
                "`{kernel}` numbers its threads{along} in 32 bits, so its grid has fewer than 4294967296 of \
                 them{along}: the grid has {blocks} blocks of {threads} threads{along}, {total} in all"
            ));
        }
    }
    // A multiple of 32 by its factors' remainders, which no product of them wraps.
    let whole = threads.iter().fold(1, |block, t| block * (t % 32) % 32) == 0;
    if requires.iter().any(|r| r.why == Why::Warps) && !whole {
        return Err(format!(
            "`{kernel}` works on the registers of the threads of a warp together, every one of its 32, so each block of \
             its grid has whole warps, a multiple of 32 threads: `grid.threads` is {threads:?}"
        ));
    }
    if requires.iter().any(|r| r.why == Why::Rows) && threads.first().is_some_and(|x| x % 32 != 0) {
        return Err(format!(
            "`{kernel}` parts the threads of a block by warps, by a compare of their index along x with a multiple of \
             32, so each block of its grid has whole warps along x, a multiple of 32 threads: `grid.threads` is \
             {threads:?}"
        ));
    }
    let cluster = requires.iter().find_map(|r| if let Why::Cluster(n) = r.why { Some(n) } else { None });
    if let Some(n) = cluster
        && blocks.first().is_some_and(|&x| x % u64::from(n) != 0)
    {
        return Err(format!(
            "`{kernel}` runs its blocks in clusters of {n} along x, `#[reqnctapercluster({n})]`, so its grid has a \
             multiple of {n} blocks along x: `grid.blocks` is {blocks:?}"
        ));
    }
    let cluster = cluster.unwrap_or(1);
    let launch = Launch { threads, blocks, shared, cluster, params, values, addresses };
    if let Some(r) = requires.iter().find(|r| !launch.holds(r)) {
        let param = |i: usize| params.get(i).copied().unwrap_or("?");
        let so = match r.why {
            Why::Fits => "no number it works out wraps".to_string(),
            Why::Inside(i) => format!("each element it reaches of `{}` is inside it", param(i)),
            Why::Apart(i) => {
                format!("no two threads write one element of `{0}`, and none reads one that another writes", param(i))
            }
            Why::Aligned(i, _) => {
                format!("each load and store of `{}` is at a multiple of the bytes it moves", param(i))
            }
            Why::SharedInside => "each element it reaches of its shared memory is inside it".to_string(),
            Why::SharedApart => "no two threads of a block reach one byte of its shared memory between the same \
                                 barriers, one writing it"
                .to_string(),
            Why::Along(_) => format!("its grid runs along {} alone", names()),
            Why::Warps => "its blocks have whole warps".to_string(),
            Why::Rows => "its blocks have whole warps along x".to_string(),
            Why::Cluster(n) => format!("its clusters have {n} blocks"),
        };
        return Err(format!(
            "`{kernel}` is safe on this launch only if {}, so that {so}, and that does not hold: {}",
            launch.written(r),
            launch.values(r)
        ));
    }
    keep(at, Held { grid, values: values.to_vec(), addresses: addresses.to_vec(), requires: place });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: Quantity = Quantity::Len(1);
    const N: Quantity = Quantity::Param(3);
    const NAMES: [&str; 4] = ["a", "x", "y", "n"];

    /// `x.len() >= n`, as the proof of `saxpy` leaves it.
    const INSIDE: Requirement = Requirement { sums: &[&[(1, &[X]), (-1, &[N])]], why: Why::Inside(1) };

    /// `saxpy` launched over `blocks` of `threads`, lent `x` elements for `x` and `y`, with `n`.
    fn saxpy(blocks: [u64; 3], threads: [u64; 3], x: i128, n: i128) -> Result<(), String> {
        check(blocks, threads, 0, "saxpy", &NAMES, &[0, x, x, n], &[0; 4], &[INSIDE])
    }

    /// `saxpy` over 4 blocks of 256 threads.
    fn over_x(x: i128, n: i128) -> Result<(), String> {
        saxpy([4, 1, 1], [256, 1, 1], x, n)
    }

    /// A launch of `scale4` that is lent `x` at `at`, with the memory as long as `INSIDE` needs.
    fn scale4(at: u64, requires: &'static [Requirement]) -> Result<(), String> {
        let (values, addresses) = (&[0, 1000, 1000, 1000], &[0, at, 0, 0]);
        check([4, 1, 1], [256, 1, 1], 0, "scale4", &NAMES, values, addresses, requires)
    }

    #[test]
    fn a_launch_that_holds_what_the_kernel_needs_runs() {
        assert_eq!(over_x(1000, 1000), Ok(()));
        assert_eq!(over_x(1001, 1000), Ok(()));
    }

    #[test]
    fn a_launch_the_same_as_one_that_held_holds_and_one_of_other_numbers_is_checked_again() {
        assert_eq!(over_x(2000, 1500), Ok(()));
        assert_eq!(over_x(2000, 1500), Ok(()));
        assert!(over_x(2000, 2500).is_err());
        assert!(saxpy([4, 1, 1], [256, 1, 1], 1400, 1500).is_err());
        assert_eq!(saxpy([4, 1, 1], [256, 1, 1], 2000, 1500), Ok(()));
    }

    #[test]
    fn a_condition_that_does_not_hold_is_said_in_rust_with_its_values() {
        assert_eq!(
            over_x(999, 1000).err().as_deref(),
            Some(
                "`saxpy` is safe on this launch only if `x.len() >= n`, so that each element it reaches of `x` is \
                 inside it, and that does not hold: `x.len()` is 999, `n` is 1000"
            )
        );
    }

    #[test]
    fn memory_at_a_multiple_of_what_a_kernel_moves_at_once_runs_and_other_memory_is_refused_with_its_address() {
        const fn aligned(bytes: u64) -> Requirement {
            Requirement { sums: &[], why: Why::Aligned(1, bytes) }
        }
        const EACH: [&[Requirement]; 4] =
            [&[INSIDE, aligned(2)], &[INSIDE, aligned(4)], &[INSIDE, aligned(8)], &[INSIDE, aligned(16)]];
        let base = 0x7f00_0000_0000;
        for (bytes, requires) in [2, 4, 8, 16].into_iter().zip(EACH) {
            for past in 0..16 {
                let at = base + past;
                let got = scale4(at, requires).err();
                let want = (past % bytes != 0).then(|| {
                    format!(
                        "`scale4` is safe on this launch only if `x` is at a multiple of {bytes} bytes, so that each \
                         load and store of `x` is at a multiple of the bytes it moves, and that does not hold: `x` is \
                         at {at:#x}, {} bytes past a multiple of {bytes}",
                        past % bytes
                    )
                });
                assert_eq!(got, want, "{bytes} bytes, at {at:#x}");
            }
        }
    }

    #[test]
    fn a_launch_is_checked_for_no_alignment_the_kernel_does_not_ask_for() {
        assert_eq!(scale4(0x7f00_0000_0004, &[INSIDE]), Ok(()));
    }

    #[test]
    fn a_grid_past_x_is_refused_before_the_conditions() {
        let along_x = "`saxpy` is safe on a grid that runs along x alone, for kernite proves that its threads reach \
                       memory apart by their index along x: the grid has";
        for (blocks, threads, said) in [
            ([4, 2, 1], [256, 1, 1], "2 blocks along y"),
            ([4, 1, 3], [256, 1, 1], "3 blocks along z"),
            ([4, 1, 1], [256, 4, 1], "4 threads in each block along y"),
            ([4, 1, 1], [256, 1, 5], "5 threads in each block along z"),
        ] {
            // The memory is too short as well, and the grid is what is said.
            assert_eq!(saxpy(blocks, threads, 0, 1000).err(), Some(format!("{along_x} {said}")));
        }
    }

    /// A kernel whose addresses have indices along x and y runs on a grid along both, and along z no further than one;
    /// it numbers its threads along each in 32 bits.
    #[test]
    fn a_grid_runs_along_the_axes_the_kernel_has_indices_along() {
        const XY: Requirement = Requirement { sums: &[], why: Why::Along(0b11) };
        let of = |blocks, threads| check(blocks, threads, 0, "add", &NAMES, &[0, 4, 4, 4], &[0; 4], &[XY]);
        assert_eq!(of([4, 3, 1], [64, 2, 1]), Ok(()));
        let along = "`add` is safe on a grid that runs along x and y alone, for kernite proves that its threads reach \
                     memory apart by their index along x and y: the grid has";
        for (blocks, threads, said) in
            [([4, 1, 3], [64, 1, 1], "3 blocks along z"), ([4, 1, 1], [64, 1, 2], "2 threads in each block along z")]
        {
            assert_eq!(of(blocks, threads).err(), Some(format!("{along} {said}")));
        }
        assert_eq!(
            of([1, 16_777_216, 1], [1, 256, 1]).err().as_deref(),
            Some(
                "`add` numbers its threads along y in 32 bits, so its grid has fewer than 4294967296 of them along y: \
                 the grid has 16777216 blocks of 256 threads along y, 4294967296 in all"
            )
        );
        const XYZ: Requirement = Requirement { sums: &[], why: Why::Along(0b111) };
        assert_eq!(check([2, 3, 4], [5, 6, 7], 0, "k", &NAMES, &[0; 4], &[0; 4], &[XYZ]), Ok(()));
        // The sizes along each axis are what a condition names.
        const ROWS: Requirement =
            Requirement { sums: &[&[(1, &[Quantity::Threads(1)]), (-1, &[])]], why: Why::SharedApart };
        assert_eq!(
            check([1; 3], [1, 0, 1], 0, "k", &NAMES, &[0; 4], &[0; 4], &[XY, ROWS]).err().as_deref(),
            Some(
                "`k` is safe on this launch only if `grid.threads[1] >= 1`, so that no two threads of a block reach \
                 one byte of its shared memory between the same barriers, one writing it, and that does not hold: \
                 `grid.threads[1]` is 0"
            )
        );
    }

    #[test]
    fn a_kernel_whose_warps_work_together_runs_on_blocks_of_whole_warps() {
        const WARPS: [Requirement; 2] =
            [Requirement { sums: &[], why: Why::Along(0b11) }, Requirement { sums: &[], why: Why::Warps }];
        let of = |threads| check([2, 3, 1], threads, 0, "sum", &NAMES, &[0; 4], &[0; 4], &WARPS);
        assert_eq!(of([64, 1, 1]), Ok(()));
        assert_eq!(of([16, 2, 1]), Ok(()));
        assert_eq!(of([8, 8, 1]), Ok(()));
        let said = "`sum` works on the registers of the threads of a warp together, every one of its 32, so each \
                    block of its grid has whole warps, a multiple of 32 threads: `grid.threads` is";
        for threads in [[48, 1, 1], [16, 3, 1], [1, 1, 1]] {
            assert_eq!(of(threads).err(), Some(format!("{said} {threads:?}")));
        }
    }

    #[test]
    fn a_kernel_that_parts_a_block_by_warps_runs_on_blocks_of_whole_warps_along_x() {
        const ROWS: [Requirement; 3] = [
            Requirement { sums: &[], why: Why::Along(0b11) },
            Requirement { sums: &[], why: Why::Warps },
            Requirement { sums: &[], why: Why::Rows },
        ];
        let of = |threads| check([2, 1, 1], threads, 0, "reduce", &NAMES, &[0; 4], &[0; 4], &ROWS);
        assert_eq!(of([64, 1, 1]), Ok(()));
        assert_eq!(of([32, 4, 1]), Ok(()));
        let said = "`reduce` parts the threads of a block by warps, by a compare of their index along x with a \
                    multiple of 32, so each block of its grid has whole warps along x, a multiple of 32 threads: \
                    `grid.threads` is";
        for threads in [[16, 2, 1], [48, 2, 1]] {
            assert_eq!(of(threads).err(), Some(format!("{said} {threads:?}")));
        }
    }

    #[test]
    fn a_grid_of_2_to_the_32_threads_is_refused() {
        assert_eq!(saxpy([16_777_215, 1, 1], [256, 1, 1], 0, 0), Ok(()));
        assert_eq!(
            saxpy([16_777_216, 1, 1], [256, 1, 1], 0, 0).err().as_deref(),
            Some(
                "`saxpy` numbers its threads in 32 bits, so its grid has fewer than 4294967296 of them: the grid has \
                 16777216 blocks of 256 threads, 4294967296 in all"
            )
        );
        // Threads past what 64 bits hold are counted whole.
        assert_eq!(
            saxpy([u64::MAX, 1, 1], [2, 1, 1], 0, 0).err().as_deref(),
            Some(
                "`saxpy` numbers its threads in 32 bits, so its grid has fewer than 4294967296 of them: the grid has \
                 18446744073709551615 blocks of 2 threads, 36893488147419103230 in all"
            )
        );
    }

    #[test]
    fn a_term_with_a_factor_and_a_constant_is_written_with_the_rest_to_the_right() {
        let r = Requirement {
            sums: &[&[(4, &[X]), (-1, &[Quantity::Blocks(0), Quantity::Threads(0)]), (-4, &[]), (2, &[])]],
            why: Why::Fits,
        };
        let launch = Launch {
            threads: [8, 1, 1],
            blocks: [3, 1, 1],
            shared: 0,
            cluster: 1,
            params: &NAMES,
            values: &[0, 10, 0, 0],
            addresses: &[],
        };
        assert_eq!(launch.written(&r), "`4 * x.len() + 2 >= grid.blocks[0] * grid.threads[0] + 4`");
        assert_eq!(r.sums.first().and_then(|terms| launch.sum(terms)), Some(4 * 10 - 24 - 4 + 2));
        assert_eq!(launch.values(&r), "`x.len()` is 10, `grid.blocks[0]` is 3, `grid.threads[0]` is 8");
    }

    #[test]
    fn a_factor_of_the_least_number_128_bits_hold_is_written_as_the_size_it_has() {
        const R: Requirement = Requirement { sums: &[&[(1, &[]), (i128::MIN, &[X])]], why: Why::Fits };
        let e = check([1; 3], [1; 3], 0, "k", &NAMES, &[0, 4, 0, 0], &[], &[R]).err();
        assert_eq!(
            e.as_deref(),
            Some(
                "`k` is safe on this launch only if `1 >= 170141183460469231731687303715884105728 * x.len()`, so that \
                 no number it works out wraps, and that does not hold: `x.len()` is 4"
            )
        );
    }

    /// A kernel that runs its blocks in clusters has a grid of whole clusters along x, and a condition over the
    /// blocks of a cluster is worked out with those it declares, and with 1 where it declares none.
    #[test]
    fn a_launch_of_a_kernel_of_clusters_has_whole_clusters_and_its_conditions_count_their_blocks() {
        const CLUSTER: Requirement = Requirement { sums: &[], why: Why::Cluster(4) };
        const RANK: Requirement =
            Requirement { sums: &[&[(1, &[Quantity::Cluster]), (-1, &[N]), (-1, &[])]], why: Why::SharedInside };
        let launch = |blocks: u64, n: i128, requires| {
            check([blocks, 1, 1], [32, 1, 1], 0, "k", &NAMES, &[0, 0, 0, n], &[], requires)
        };
        assert_eq!(launch(8, 3, &[CLUSTER, RANK]), Ok(()));
        assert_eq!(
            launch(6, 3, &[CLUSTER, RANK]).err().as_deref(),
            Some(
                "`k` runs its blocks in clusters of 4 along x, `#[reqnctapercluster(4)]`, so its grid has a multiple \
                 of 4 blocks along x: `grid.blocks` is [6, 1, 1]"
            )
        );
        assert_eq!(
            launch(8, 4, &[CLUSTER, RANK]).err().as_deref(),
            Some(
                "`k` is safe on this launch only if `cluster_nctarank >= n + 1`, so that each element it reaches of \
                 its shared memory is inside it, and that does not hold: `cluster_nctarank` is 4, `n` is 4"
            )
        );
        assert_eq!(
            launch(8, 1, &[RANK]).err().as_deref(),
            Some(
                "`k` is safe on this launch only if `cluster_nctarank >= n + 1`, so that each element it reaches of \
                 its shared memory is inside it, and that does not hold: `cluster_nctarank` is 1, `n` is 1"
            )
        );
    }

    #[test]
    fn a_sum_past_128_bits_does_not_hold() {
        const BIG: Requirement = Requirement { sums: &[&[(i128::MAX, &[X, X])]], why: Why::Fits };
        let launch = Launch {
            threads: [1; 3],
            blocks: [1; 3],
            shared: 0,
            cluster: 1,
            params: &NAMES,
            values: &[0, 4, 0, 0],
            addresses: &[],
        };
        assert_eq!(BIG.sums.first().and_then(|terms| launch.sum(terms)), None);
        assert!(check([1; 3], [1; 3], 0, "k", &NAMES, &[0, 4, 0, 0], &[], &[BIG]).is_err());
    }
}
