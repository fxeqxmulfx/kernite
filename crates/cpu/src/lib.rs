//! What x86 kernels need of the process beyond their code, for what `#[kernite_macros::kernels]`
//! writes: the threads of the grid of a kernel that reads where it is, `tid.x` say, waits at
//! `bar.sync(0)` or has shared memory, the CPUs they run on, and the memory of a module's.
//!
//! - [`launch`] runs a kernel on each thread of each block of a [`Grid`], given its [`Place`] there.
//!   The threads of a block run at once, and no block waits for another.
//! - [`launch_parts`] runs a kernel on each thread of a [`Grid`], given its own part of some slices
//!   in [`Rows`], which it writes, and [`Items`] are parts that the threads of a launch take.
//! - [`Global`] is a static of the module's, which its kernels name and the host reads and
//!   writes: `kernels::COUNTS.read()`.
//!
//! ```ignore
//! #[kernite_macros::kernels]
//! mod cpu {
//!     /// `x[t] = t` for each thread `t` of a block.
//!     pub unsafe extern "sysv64" fn fill(x: *mut u64) {
//!         let t: gpr;
//!         mov(t, tid.x);
//!         mov([x + t * 8], t);
//!     }
//! }
//!
//! let mut x = vec![0; kernite_cpu::most()?];
//! unsafe { cpu::fill(kernite_cpu::Grid::new(1, x.len()), x.as_mut_ptr())? };
//! ```
//!
//! The threads of a block of an x86 kernel that waits at `bar.sync(0)` spin until the last comes, so each needs a
//! core of its own while it waits, as a block of a GPU has its warps: a block has at most as many threads as the
//! process runs at once, [`most`]. That is the CPUs [`cpus`] lists, or fewer where a cgroup limits the process to
//! fewer. Unlike a GPU's, a block has that one barrier, and it waits for a thread that has returned too. The threads of
//! a block share its memory, `shared<..>`; GUIDE.md says what a wait and that memory cost.
//!
//! The threads a launch needs besides the caller's are kept for the caller's launches after it:
//! the first starts them, and each next hands the kernel to threads that run already. A kept
//! thread with no kernel to run spins for as long as the grid says, [`SPIN`] unless [`Grid::spin`]
//! says otherwise, then sleeps until a launch wakes it, and it ends when the caller's thread does.
//! A process that forks and does not `exec` has none of them in the child, where a launch of more
//! than one thread waits for ever.
//!
//! Where the threads run is the system's to say, unless the caller places them. A
//! [`Grid::new`] runs each thread on any CPU the caller's thread may run on, and the system moves
//! it from one to another as it likes. A [`Grid::on`] puts thread `t` on CPU `cpus[t]`, and on no
//! other, in every launch. [`cpus`] lists the CPUs to choose from: those the caller's thread may
//! run on, which `numactl --physcpubind` and `taskset` set for a process when they start it.
//!
//! The caller's thread is the grid's first. The first launch that places it puts it on `cpus[0]`,
//! and it stays there, as the grid's other threads stay where they are placed, until a launch from
//! it places it elsewhere, or places none, which puts it and every thread kept for it back on the
//! CPUs it could run on. A thread it starts meanwhile starts on that one CPU, as a thread starts on
//! the CPUs of its creator, and [`cpus`] still lists the CPUs it could run on before. If the
//! program moves the caller's thread itself in between, kernite does not know. A launch makes one
//! call to the system for each thread it moves, and none when none moves. A thread bound to one
//! CPU shares it with another that spins there, so a launch that moves threads first ends the spin
//! of each kept thread on a CPU a thread moves to, and of each the system places, however long it
//! was to last: it sleeps until a launch wakes it. A launch that moves none ends no spin.
//!
//! A page of memory is on the NUMA node of the CPU that first writes it, so a grid's threads are
//! near their memory when each writes its part of a buffer first. The crate places no memory.
//!
//! A static of a module of x86 kernels is a [`Global`] of its elements, which the kernels reach
//! at a displacement from `rip`, or by its address where that is past `rip`'s reach, and which keeps what they write
//! from one call to the next:
//!
//! ```ignore
//! #[kernite_macros::kernels]
//! mod cpu {
//!     /// How many times `bump` has run.
//!     pub static RUNS: global<u64>;
//!
//!     pub unsafe extern "sysv64" fn bump() {
//!         let n: gpr;
//!         mov(n, [RUNS]);
//!         inc(n);
//!         mov([RUNS], n);
//!     }
//! }
//!
//! unsafe { cpu::bump() };
//! assert_eq!(cpu::RUNS.read(), [1]);
//! ```
//!
//! The crate depends on kernite-launch alone. kernite-x86 writes the kernels, which read a place as [`Place`] lays it
//! out, wait at the barrier it says and reach the shared memory it does, and the macro writes the launchers, which call
//! [`launch`], or what is its own for a kernel that waits or shares, and, in each thread, the kernel, and the statics.
//! The only `unsafe` here is in `affinity`, which reads and sets the CPUs a thread may run on through the C library, as
//! Rust has no call for that, in `post`, which lends a kernel that borrows from its caller to threads that outlast it,
//! as Rust has no type for that, and multiplies by an instruction of a feature that not every x86-64 CPU has, once it
//! has found that this one has it, in `split`, which lends the threads of a launch parts of a slice that Rust does not
//! see are apart, and in the one function of `Global` that reads its elements, which Rust does not check one at a time,
//! for that takes it 0.3 seconds for each MiB of a static. Each block says why it holds. Calling the kernel is `unsafe`
//! too, and the launcher does that.

// The modules the crate's lints let have `unsafe` in them; `Global` has one function that does.
#[allow(unsafe_code)]
mod affinity;
mod global;
#[allow(unsafe_code)]
mod order;
#[allow(unsafe_code)]
mod post;
#[allow(unsafe_code)]
mod split;

use affinity::Cpus;

#[doc(hidden)]
pub use global::Stub;
pub use global::{Align, Alignment, Element, Global};
pub use kernite_launch::{Quantity, Requirement, Why};
#[doc(hidden)]
pub use order::{acquire, release};
pub use post::pause;
pub use split::{Items, Rows, Shares, Split, Tiles, launch_parts};

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::io;
use std::num::NonZero;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// How many blocks a kernel is launched in and how many threads each block has, along x, y and z, as
/// kernite-cuda's `Grid` has them; and, as a CPU's, which CPUs it runs on, and how long its threads wait
/// spinning before they sleep, [`SPIN`] unless [`Grid::spin`] says otherwise.
///
/// The threads of a block run at once, as a barrier needs, on consecutive threads of the grid: of `n` threads a
/// block, on threads `n * k` to `n * k + n - 1`. As many blocks run at once as the grid's threads have room for, and
/// threads past the last whole block wait. A block waits for no other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid<'a> {
    /// The blocks, along x, y and z.
    pub blocks: [usize; 3],
    /// The threads of each block, along x, y and z.
    pub threads: [usize; 3],
    /// The CPU of each thread of the grid, if the caller places them.
    cpus: Option<&'a [usize]>,
    /// How long a thread of the grid that waits spins before it sleeps.
    spin: Duration,
    /// The bytes of shared memory the launch gives each block, beside what its kernel declares.
    shared: usize,
}

impl Grid<'static> {
    /// `blocks` blocks of `threads` threads, along x, which the system runs on any CPU the caller's thread may run
    /// on, and moves from one to another as it likes, on as many threads as the grid has use for, [`most`] at most.
    pub fn new(blocks: usize, threads: usize) -> Grid<'static> {
        Grid { blocks: [blocks, 1, 1], threads: [threads, 1, 1], cpus: None, spin: SPIN, shared: 0 }
    }
}

impl<'a> Grid<'a> {
    /// The grid on a thread for each of `cpus`, thread `t` on CPU `cpus[t]` and on no other, in every launch.
    /// [`cpus`] lists the CPUs to choose from. A CPU the caller's thread may not run on is an error, and so is one
    /// given to two threads, since a thread that waits needs a CPU of its own. Grids launched from threads at once
    /// are not checked against each other: two that place a thread on one CPU share it.
    ///
    /// The caller's thread is the first. The first launch that places it puts it on `cpus[0]`, and
    /// it stays there, as the grid's other threads stay where they are placed, until a launch from
    /// it places it elsewhere, or places none, which puts it and every thread kept for it back on
    /// the CPUs it could run on. A thread it starts meanwhile starts on that one CPU, as a thread
    /// starts on the CPUs of its creator. [`launch`] says the rest.
    pub fn on<'b>(self, cpus: &'b [usize]) -> Grid<'b> {
        Grid { blocks: self.blocks, threads: self.threads, cpus: Some(cpus), spin: self.spin, shared: self.shared }
    }

    /// The grid with its threads waiting spinning for `spin` before they sleep, not for [`SPIN`]: a
    /// kept thread for the next launch, and the caller for each of the others to end. A thread that
    /// spins sees what it waits for at once; one that sleeps is woken by the system, which costs a
    /// launch some microseconds, and some hundreds once the cores have gone idle. A thread that has
    /// spun for 4 000 pauses gives its CPU, every 1 024 pauses after, to any other thread that
    /// wants it: a launch that comes while that one runs waits for the system to give the CPU back.
    /// A kept thread uses its CPU for `spin` after each launch that it runs a part of or that wakes
    /// it, so a grid whose launches come less than `spin` apart finds its threads spinning, and one
    /// of `Duration::ZERO` has them sleep at once. A launch that moves threads ends the spins it
    /// must at once, however long they were to last, as [`launch`] says. Kept threads of two
    /// callers that a placed grid each puts on one CPU share it while both spin, as any two threads
    /// on one CPU do: a launch waits for its thread to get the CPU, and not for the other's spin to
    /// end.
    pub fn spin(self, spin: Duration) -> Grid<'a> {
        Grid { spin, ..self }
    }

    /// The grid with `bytes` of shared memory for each block of an x86 kernel, beside what the kernel declares: what
    /// its `shared<[f32]>` is, as `kernite_cuda::Grid::with_shared` gives a GPU's blocks. A closure that [`launch`]
    /// runs has none.
    pub fn with_shared(self, bytes: usize) -> Grid<'a> {
        Grid { shared: bytes, ..self }
    }
}

/// Where a thread of a launch is: which block of how many, and which thread of how many in it, along x, y and z,
/// as a GPU kernel reads `ctaid`, `nctaid`, `tid` and `ntid`, and an x86 kernel that reads where it is does too.
///
/// An x86 kernel is given its address in the register after its parameters, and reads these words as kernite-x86
/// says, 8 bytes each, in this order: `ctaid`, `nctaid`, `tid` and `ntid`, then, of a kernel that waits at
/// `bar.sync(0)` or has shared memory, the address of its block's shared memory of the kernel's own, that of what the
/// launch gives the block after it, and that of its thread's barrier.
#[repr(C)]
#[derive(Debug)]
pub struct Place {
    ctaid: [usize; 3],
    nctaid: [usize; 3],
    tid: [usize; 3],
    ntid: [usize; 3],
    shared: usize,
    launched: usize,
    meet: usize,
}

impl Place {
    /// The block's place in the grid along x, y and z, from 0.
    pub fn ctaid(&self) -> [usize; 3] {
        self.ctaid
    }

    /// How many blocks the grid has along x, y and z.
    pub fn nctaid(&self) -> [usize; 3] {
        self.nctaid
    }

    /// The thread's place in its block along x, y and z, from 0.
    pub fn tid(&self) -> [usize; 3] {
        self.tid
    }

    /// How many threads each block has along x, y and z.
    pub fn ntid(&self) -> [usize; 3] {
        self.ntid
    }
}

/// Where number `i` of a box of `dims` is along x, y and z, x counting fastest.
#[inline]
fn along(i: usize, dims: [usize; 3]) -> [usize; 3] {
    let [x, y, _] = dims;
    // The CPU divides slowly, and need not along an axis of one.
    let (rest, x) = if i < x { (0, i) } else { (i / x, i % x) };
    let (z, y) = if rest < y { (0, rest) } else { (rest / y, rest % y) };
    [x, y, z]
}

/// A line a thread of a block tells another in that it has come to the block's barrier, how many times it now has: a
/// cache line of its own, which one thread writes and one reads at a time.
#[repr(align(64))]
#[derive(Default)]
struct Line {
    /// The kernels write and read it, by its address.
    _count: AtomicU64,
}

/// A page of the lines of the barriers, which have pages of their own: no core's prefetchers, which go past no page,
/// then take one with what else the process keeps. With lines among its other data, a wait of 2 threads took a fifth
/// longer on a Ryzen 5 5600H.
#[repr(align(4096))]
struct Page([Line; LINES]);

/// The lines of a page.
const LINES: usize = 4096 / size_of::<Line>();

impl Default for Page {
    fn default() -> Page {
        Page(std::array::from_fn(|_| Line::default()))
    }
}

/// How many lines each thread of a block of `n` waits on, one a step of its barrier: the steps, of 1, 2, 4 and so on
/// threads, below `n`.
fn steps(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}

/// What a thread of a block waits at `bar.sync(0)` with, which a kernel finds at its [`Place`]: a dissemination
/// barrier of the block's `n` threads. At step `s`, of `2^s` below `n`, thread `t` stores how many times it has come
/// in the line that thread `t + 2^s`, round the end to the first, waits on at that step, and waits until its own line
/// holds as much, which thread `t - 2^s` stores. After the last step it has heard of every thread, through others.
/// Nothing is reset: the count goes on from block to block and from launch to launch, and no line holds more than the
/// most times that a thread has come. Each starts a line, so that no two threads write one.
#[repr(C, align(64))]
struct Meet {
    /// How many times the thread has come.
    count: AtomicU64,
    /// At each step, the line it tells and the line it waits on; the line it tells is 0 after the last.
    steps: [[usize; 2]; usize::BITS as usize],
}

impl Default for Meet {
    fn default() -> Meet {
        Meet { count: AtomicU64::new(0), steps: [[0; 2]; usize::BITS as usize] }
    }
}

/// Why a grid did not run, or why memory of a module's was not read or written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    /// What went wrong.
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Checks a launch of `kernel`, which is no `unsafe fn`, over `grid`, before the kernel runs: that the CPU has the
/// `features` past x86-64's own that its code needs, each with whether `is_x86_feature_detected!` found it, and what
/// [`kernite_launch::check`] checks, given `params`, `values`, `addresses` and `requires` as it takes them. The error
/// says what does not hold, and no kernel runs.
pub fn holds(
    grid: &Grid,
    kernel: &str,
    features: &[(&str, bool)],
    params: &[&str],
    values: &[i128],
    addresses: &[u64],
    requires: &'static [Requirement],
) -> Result<(), Error> {
    if features.iter().any(|&(_, found)| !found) {
        let list = |names: Vec<String>| match names.split_last() {
            Some((last, [])) => last.clone(),
            Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
            None => String::new(),
        };
        let noun = if let [_] = features { "feature" } else { "features" };
        let all = list(features.iter().map(|(name, _)| format!("`{name}`")).collect());
        let lacks = list(features.iter().filter(|(_, found)| !found).map(|(name, _)| format!("`{name}`")).collect());
        let message =
            format!("`{kernel}` needs the CPU {noun} {all}, past x86-64's own, and this CPU has not got {lacks}");
        return Err(Error { message });
    }
    let (blocks, threads) = (grid.blocks.map(|n| n as u64), grid.threads.map(|n| n as u64));
    kernite_launch::check(blocks, threads, grid.shared as u64, kernel, params, values, addresses, requires)
        .map_err(|message| Error { message })
}

/// How many threads a grid has at most: as many as the process runs at once, as
/// [`std::thread::available_parallelism`] says the first time it is asked, since a thread that
/// waits for the others of its block spins, and needs a core while it does. That is the CPUs [`cpus`]
/// lists, or fewer where a cgroup limits the process to fewer.
pub fn most() -> Result<usize, Error> {
    static MOST: LazyLock<Result<usize, Error>> = LazyLock::new(|| {
        thread::available_parallelism().map(NonZero::get).map_err(|e| Error {
            message: format!("the system does not say how many threads the process runs at once: {e}"),
        })
    });
    MOST.clone()
}

/// The CPUs the calling thread may run on, by number, in order. `numactl --physcpubind` and
/// `taskset` set them for a process when they start it, and a program may narrow them for a
/// thread. These are the CPUs for [`Grid::on`] to give. A thread that a placed launch has left on
/// one CPU lists the CPUs it could run on before.
pub fn cpus() -> Result<Vec<usize>, Error> {
    let kept = CALLER.with_borrow(|caller| caller.as_ref().map(|placed| placed.home.iter().collect()));
    match kept {
        Some(cpus) => Ok(cpus),
        None => Ok(mask()?.iter().collect()),
    }
}

/// The CPUs the calling thread may run on, as a set.
fn mask() -> Result<Cpus, Error> {
    Cpus::current()
        .map_err(|e| Error { message: format!("the system does not say which CPUs the thread may run on: {e}") })
}

/// Whether `on` gives each thread of a grid a CPU of `home`, the CPUs the caller's thread may run
/// on, and no two threads the same.
fn checked(on: &[usize], home: &Cpus) -> Result<(), Error> {
    // The CPUs passed, for the check to take time as the grid's threads do, not as their square.
    let mut passed = Cpus::empty();
    for (t, &cpu) in on.iter().enumerate() {
        if !home.contains(cpu) {
            let message = format!(
                "thread {t} of the grid is placed on CPU {cpu}, and the caller's thread may run on CPUs {home}"
            );
            return Err(Error { message });
        }
        // `home` has room for `cpu`, so `passed` has: it changes unless a thread passed `cpu`.
        if !passed.insert(cpu) {
            let other = on.iter().take_while(|&&other| other != cpu).count();
            let message = format!(
                "threads {other} and {t} of the grid are both placed on CPU {cpu}, and a thread that waits needs a CPU \
                 of its own"
            );
            return Err(Error { message });
        }
    }
    Ok(())
}

/// How long a thread of a grid that waits spins before it sleeps, unless [`Grid::spin`] says
/// otherwise: a kept thread for the next launch, and the caller for each of the others to end. A spinning
/// thread sees what it waits for at once; a sleeping one is woken by the system, which costs the
/// launch some microseconds, and more once the machine has been idle. A spinning thread gives its CPU
/// to any other that wants it now and then, as [`Grid::spin`] says.
pub const SPIN: Duration = Duration::from_micros(200);

/// Runs `kernel` on each thread of each block of `grid`, given its place there, and returns once all have
/// ended, everything they wrote seen by the caller. So the kernel may borrow what the caller has,
/// as a thread of [`std::thread::scope`] may, and each thread has the kernel itself, not a copy:
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
///
/// let (xs, sum) = ([1, 2, 3, 4, 5], AtomicU64::new(0));
/// // A block for each element.
/// kernite_cpu::launch(kernite_cpu::Grid::new(xs.len(), 1), |place| {
///     sum.fetch_add(xs.get(place.ctaid()[0]).copied().unwrap_or_default(), Relaxed);
/// })?;
/// assert_eq!(sum.into_inner(), 15);
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// rustc refuses a kernel that has what one thread alone may:
///
/// ```compile_fail,E0277
/// let count = std::cell::Cell::new(0);
/// kernite_cpu::launch(kernite_cpu::Grid::new(1, 1), |_| count.set(1))?;
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// The grid has threads of its own, as many as [`Grid::on`] places, or, unplaced, as many as it has use for, [`most`]
/// at most. The caller's thread is the first; the others are threads kept from the caller's launches before, and those
/// the grid needs that none has started are started now, with the stack Rust gives a thread, 2 MB unless
/// `RUST_MIN_STACK` says otherwise. Each is the same thread of the grid in every launch, and named by it:
/// `grid thread 3` is the fourth. None runs the kernel until all exist and are where the grid places them, so that one
/// that cannot start, or move, leaves none waiting for it: the launch is an error then, as it is for a block of no
/// threads, or of more threads than the grid has CPUs, a grid placed on more CPUs than [`most`], or one that gives a
/// thread a CPU the caller's thread may not run on, or two threads the same, or a grid of more than `usize::MAX / 2`
/// threads in all its blocks. No kernel runs and no thread moves then. A grid of no blocks runs nothing.
///
/// A block of `n` threads runs on the grid's threads `n * k` to `n * k + n - 1`, its threads at once. One block, and
/// each block of several threads of a grid with no more of them than run at once, has its own threads: block `k` those
/// of that `k`, in every launch. Else the threads take the blocks, each block's together, the next as they end one, as
/// they do blocks of one thread each, however few, and more blocks than run at once: so a thread that is late holds
/// back no block it has not taken, which the system may have put aside for another process. The launch then takes
/// itself back from the threads that have not come when no block is left. No block waits for another.
///
/// A grid with no [`Grid::on`] leaves its threads to the system, on the CPUs the caller's thread
/// could run on, whatever the launches before it did: it puts the caller's thread back there, and
/// every kept thread a placed launch placed. A placed grid has each thread on its
/// CPU, and the caller's thread stays on `cpus[0]` when the launch ends, as the kept threads stay
/// where they are placed, until a launch from it places it elsewhere, or places none. A thread
/// the caller starts meanwhile starts on that one CPU, as a thread starts on the CPUs of its
/// creator. If the program moves the caller's thread itself in between, kernite does not know:
/// the next launch that places it on the CPU kernite left it on does not move it. A launch moves
/// a thread only when it is not where the launch puts it, with one call to the system for each,
/// and makes none when none moves; the first that places the caller's thread, and the first after
/// one that placed none, also asks which CPUs the thread may run on, once.
///
/// A kept thread waits for the next launch spinning for the [`Grid::spin`] of the last launch that
/// woke it or that it ran a block of, [`SPIN`] if that grid says none, and the caller waits for each
/// of the others to end spinning for as long.
///
/// A thread bound to one CPU shares it with another that spins there, and a spin that no launch
/// ends lasts as long as its grid said. So a launch that moves threads first ends the spin of each kept
/// thread on a CPU a thread moves to, and of each the system places, which may spin on any,
/// however long it was to last: it sleeps until a launch wakes it, and the launch does not wait for
/// the spin. A launch that moves none ends no spin. A thread that a launch starts sleeps until all
/// are where the launch puts them, so that none spins on the caller's CPU, where the caller has to
/// run to start the next.
///
/// Launches from threads at once run at once, each on threads of its own. A thread that panics ends the launch, once
/// every block taken has ended, as a panic in the caller with the payload it was given; no block is taken after it, and
/// the threads are kept as they are. Where more than one panics and each has a block of its own, it is the panic of the
/// first thread of those; where the blocks are taken, of the first to panic.
pub fn launch(grid: Grid<'_>, kernel: impl Fn(&Place) + Sync) -> Result<(), Error> {
    on_places(&grid, &At::NONE, move |_, _, place, _| kernel(&place))
}

/// [`on_grid`], with the [`Place`] of a thread that waits and shares nothing in place of its numbers, which of the
/// blocks that run at once its block is one of, and which of the threads of those it is, from 0. Each is given `at`
/// too.
fn on_places(grid: &Grid<'_>, at: &At, thread: impl Fn(usize, usize, Place, &At) + Sync) -> Result<(), Error> {
    let (nctaid, ntid) = (grid.blocks, grid.threads);
    // A grid along x alone, as most are, holds nothing but `thread` for its threads: what else is in a place along x
    // comes to each thread with its part. Any other holds its shape as well.
    if nctaid[1..] == [1, 1] && ntid[1..] == [1, 1] {
        let part = move |group: usize, block: usize, blocks: usize, t: usize, threads: usize, at: &At| {
            let (ctaid, nctaid, tid, ntid) = ([block, 0, 0], [blocks, 1, 1], [t, 0, 0], [threads, 1, 1]);
            let place = Place { ctaid, nctaid, tid, ntid, shared: 0, launched: 0, meet: 0 };
            thread(group, group * threads + t, place, at);
        };
        on_grid(grid, [nctaid[0], ntid[0]], at, part)
    } else {
        on_shaped(grid, at, thread)
    }
}

/// [`on_places`] of a grid along more axes than x: out of line, so that one along x, as most are, makes no frame for
/// it.
#[inline(never)]
fn on_shaped(grid: &Grid<'_>, at: &At, thread: impl Fn(usize, usize, Place, &At) + Sync) -> Result<(), Error> {
    let (nctaid, ntid) = (grid.blocks, grid.threads);
    let part = move |group: usize, block: usize, _: usize, t: usize, threads: usize, at: &At| {
        let (ctaid, tid) = (along(block, nctaid), along(t, ntid));
        let place = Place { ctaid, nctaid, tid, ntid, shared: 0, launched: 0, meet: 0 };
        thread(group, group * threads + t, place, at);
    };
    on_grid(grid, counts(grid), at, part)
}

/// How many blocks `grid` has, and how many threads each of them: a count past a `usize`'s is its most, which is past
/// every limit, and one of a 0 along any axis is 0.
fn counts(grid: &Grid<'_>) -> [usize; 2] {
    [grid.blocks, grid.threads].map(|dims| dims.into_iter().fold(1, usize::saturating_mul))
}

/// [`launch`] of an x86 kernel whose threads wait at `bar.sync(0)` or that has shared memory, for what the macros
/// write: each block of the threads that runs at once has `own` bytes of shared memory of the kernel's, and what the
/// grid gives after them, from a multiple of `align` and of a line, and its threads a barrier. The thread's place
/// says where.
#[doc(hidden)]
pub fn launch_meeting(grid: Grid<'_>, [own, align]: [usize; 2], kernel: impl Fn(&Place) + Sync) -> Result<(), Error> {
    // A launch from this thread's own part finds none, and makes its own. One that fails drops the memory, which the
    // next makes anew: so a launch gives back `Ok(())` made in place, not a copy of its `Result`, whose bytes the copy
    // would wait for.
    let mut memory = MEMORY.take().unwrap_or_default();
    memory.launch(&grid, [own, align], kernel)?;
    MEMORY.set(Some(memory));
    Ok(())
}

/// The memory of the blocks of this thread's launches of kernels that wait or share: kept, so that a launch allocates
/// none that one before it did, and one like the last lays out nothing.
#[derive(Default)]
struct Memory {
    /// The lines of the barriers of the blocks that run at once, [`steps`] of them for each thread of each.
    lines: Vec<Page>,
    /// What each of those threads waits with, thread `t` of the `group`th block's at `group * threads + t`.
    meets: Vec<Meet>,
    /// The threads of the blocks that `meets` was last laid out for, and how many of its threads were.
    laid: [usize; 2],
    /// Their shared memory, none of it initialized: a block finds in it what the last that had it left there.
    shared: Vec<u8>,
    /// What the memory is laid out for, the last launch's that was ready: none since one that was not.
    of: Option<Of>,
    /// Where it is, laid out so, which the threads of each launch read here, unchanged.
    at: At,
}

/// What a launch of a kernel that waits or shares has that its memory depends on. It is compared field by field, as
/// each launch makes it anew, which a comparison of its bytes at once would wait for.
#[derive(Clone, Copy, PartialEq)]
struct Of {
    blocks: usize,
    threads: usize,
    /// How many CPUs the grid is placed on, [`usize::MAX`] if on none.
    cpus: usize,
    /// The kernel's bytes of shared memory, and what they are aligned to.
    own: usize,
    align: usize,
    /// The launch's bytes of shared memory.
    given: usize,
}

/// Where the memory of a launch is.
#[derive(Clone, Copy, Default)]
struct At {
    /// The shared memory of the first block at once, how far past it the next one's is, and how far into a block's the
    /// launch's is.
    shared: usize,
    stride: usize,
    launched: usize,
    /// What the first thread of the blocks at once waits with, whose address the others are counted from.
    meets: usize,
}

impl At {
    /// Of a kernel that neither waits nor shares, which reads none of it.
    const NONE: At = At { shared: 0, stride: 0, launched: 0, meets: 0 };
}

impl Memory {
    /// [`launch_meeting`] of `grid`.
    fn launch(
        &mut self,
        grid: &Grid<'_>,
        [own, align]: [usize; 2],
        kernel: impl Fn(&Place) + Sync,
    ) -> Result<(), Error> {
        let [blocks, threads] = counts(grid);
        let cpus = grid.cpus.map_or(usize::MAX, <[usize]>::len);
        let of = Of { blocks, threads, cpus, own, align, given: grid.shared };
        if self.of != Some(of) {
            self.ready(grid, of)?;
        }
        on_places(grid, &self.at, move |group, i, place, at| {
            let At { shared, stride, launched, meets } = *at;
            let shared = shared + group * stride;
            let meet = meets + i * size_of::<Meet>();
            kernel(&Place { shared, launched: shared + launched, meet, ..place });
        })
    }

    /// Checks that a launch of `grid`, which is `of`, runs, and lays out its memory, or says why it does not run.
    #[inline(never)]
    fn ready(&mut self, grid: &Grid<'_>, of: Of) -> Result<(), Error> {
        self.of = None;
        let Of { blocks, threads, own, align, given, .. } = of;
        // Before any memory is laid out: why the launch does not run, if it does not.
        let at_once = at_once(grid, blocks, threads)?;
        // As many as the threads of the blocks at once, which are no more than the CPUs.
        self.lay(threads, at_once * threads);
        let align = align.max(align_of::<Line>());
        // Each block's memory is the kernel's own, then the launch's, then what is left of a line.
        let launched = own.checked_next_multiple_of(align);
        let stride = launched.and_then(|at| at.checked_add(given)?.checked_next_multiple_of(align));
        let all = stride.and_then(|stride| stride.checked_mul(at_once)?.checked_add(align));
        let too_much = || Error {
            message: format!(
                "each block has {} bytes of shared memory, the kernel's {own} and the launch's {given}, and {at_once} \
                 run at once: more than the system gives",
                own.saturating_add(given)
            ),
        };
        let (Some(launched), Some(stride), Some(all)) = (launched, stride, all) else { return Err(too_much()) };
        if all > self.shared.capacity() {
            self.shared = Vec::new();
            self.shared.try_reserve_exact(all).map_err(|_| too_much())?;
        }
        // Its address at a multiple of `align`, as the first of the blocks has it.
        let shared = self.shared.spare_capacity_mut().as_mut_ptr().expose_provenance().next_multiple_of(align);
        self.at = At { shared, stride, launched, meets: self.meets.as_ptr().expose_provenance() };
        self.of = Some(of);
        Ok(())
    }

    /// Lays out what the `n` threads of the blocks at once, of `threads` each, wait with, unless they are laid out so.
    fn lay(&mut self, threads: usize, n: usize) {
        let [of, laid] = self.laid;
        if of == threads && n <= laid {
            return;
        }
        let steps = steps(threads);
        // No line holds more than the most times that a thread has come: those laid out now count on from there.
        let count = self.meets.iter_mut().map(|meet| *meet.count.get_mut()).max().unwrap_or(0);
        let pages = (n * steps).div_ceil(LINES);
        if pages > self.lines.len() {
            self.lines.resize_with(pages, Page::default);
        }
        if n > self.meets.len() {
            self.meets.resize_with(n, Meet::default);
        }
        let lines = &self.lines;
        for (at, meet) in self.meets.iter_mut().take(n).enumerate() {
            // The block's lines are `steps` for each of its threads, from `first`.
            let (first, t) = (at / threads * threads * steps, at % threads);
            let line = |l: usize| {
                let line = lines.get((first + l) / LINES).and_then(|page| page.0.get((first + l) % LINES));
                line.map_or(0, |line| std::ptr::from_ref(line).expose_provenance())
            };
            *meet.count.get_mut() = count;
            for (s, pair) in meet.steps.iter_mut().enumerate() {
                *pair = match s < steps {
                    true => [line((t + (1 << s)) % threads * steps + s), line(t * steps + s)],
                    false => [0; 2],
                };
            }
        }
        self.laid = [threads, n];
    }
}

/// Runs `thread` for each thread of each block of a launch of `grid`, which has `blocks` blocks of `threads` threads.
/// `thread` is given which of the blocks that run at once its own is one of, from 0, its block's number, how many
/// blocks there are, the thread's number in its block and how many threads the block has.
///
/// This is generic over the kernel, and is compiled with it. What the kernel has no part in is in [`on_team`] and what
/// it calls, which are not: they are compiled in this crate, in one another.
fn on_grid(
    grid: &Grid<'_>,
    [blocks, threads]: [usize; 2],
    at: &At,
    thread: impl Fn(usize, usize, usize, usize, usize, &At) + Sync,
) -> Result<(), Error> {
    // Each part holds `thread` itself, not by reference: a thread that comes reads it where the part is.
    if blocks == 1 {
        // The number of the block and how many there are, known here.
        let part = move |t: usize, threads: usize, at: &At| thread(0, 0, 1, t, threads, at);
        return on_team(grid, 1, post::Launch { part: &part, threads, at, spin: grid.spin }, false);
    }
    of_blocks(grid, [blocks, threads], at, thread)
}

/// [`on_grid`] of several blocks, or of none: out of line, so that a launch of one block, as most are, makes no frame
/// for them.
#[inline(never)]
fn of_blocks(
    grid: &Grid<'_>,
    [blocks, threads]: [usize; 2],
    at: &At,
    thread: impl Fn(usize, usize, usize, usize, usize, &At) + Sync,
) -> Result<(), Error> {
    let run = |part: &(dyn Fn(usize, usize, &At) + Sync), open| {
        on_team(grid, blocks, post::Launch { part, threads, at, spin: grid.spin }, open)
    };
    // How many blocks of several threads run at once, which the parts below are chosen by.
    let at_once = if threads > 1 { at_once(grid, blocks, threads)? } else { 0 };
    if blocks == at_once && threads > 1 && blocks != 0 {
        // Each block has threads of its own, which take none from a count, and the same each launch.
        let part = move |t: usize, threads: usize, at: &At| {
            thread(t / threads, t / threads, blocks, t % threads, threads, at);
        };
        return run(&part, false);
    }
    let panicked = Mutex::new(None);
    // Each part takes it by value, and so a thread that comes reads it where the part is.
    let taken = Taken { next: AtomicUsize::new(0), blocks, panicked: &panicked };
    if threads <= 1 {
        let part = move |t: usize, _: usize, at: &At| {
            let mut block = taken.take();
            let blocks = taken.blocks;
            while block < blocks {
                taken.run(|| thread(t, block, blocks, 0, 1, at));
                block = taken.take();
            }
        };
        run(&part, true)?;
    } else {
        // Each block of threads has a round to meet at. They are kept for the caller's next launch, so that it
        // allocates none.
        let mut rounds = ROUNDS.take();
        rounds.clear();
        rounds.resize_with(at_once, Round::default);
        let ran = {
            let rounds = rounds.as_slice();
            let part = move |t: usize, threads: usize, at: &At| {
                // A launch of no block has no round, and its caller waits for none.
                let Some(round) = rounds.get(t / threads) else { return };
                let blocks = taken.blocks;
                for number in 0.. {
                    let Some(block) = round.meet(number, threads, &taken, blocks) else { return };
                    taken.run(|| thread(t / threads, block, blocks, t % threads, threads, at));
                }
            };
            run(&part, true)
        };
        ROUNDS.replace(rounds);
        ran?;
    }
    match panicked.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(payload) => panic::resume_unwind(payload),
        None => Ok(()),
    }
}

/// How many of the `blocks` blocks of `threads` threads of a launch of `grid` run at once; or why it does not run.
#[inline]
fn at_once(grid: &Grid<'_>, blocks: usize, threads: usize) -> Result<usize, Error> {
    let most = most()?;
    let said = |message| Err(Error { message });
    if let Some(on) = grid.cpus
        && on.len() > most
    {
        return said(format!(
            "the grid is placed on {} CPUs, and the process runs {most} threads at once: the CPUs the caller's thread \
             may run on, or fewer where a cgroup limits the process to fewer",
            on.len()
        ));
    }
    let room = grid.cpus.map_or(most, <[usize]>::len);
    if threads == 0 {
        return said("each block has one thread at least, and this grid's have none".into());
    }
    if threads > room {
        // Said in a `u128`, which holds more than a `usize`'s most.
        let each = grid.threads.into_iter().fold(1u128, |each, n| each.saturating_mul(n as u128));
        return said(match grid.cpus {
            Some(_) => format!("each block has {each} threads, and the grid is placed on {room} CPUs"),
            None => format!(
                "each block has {each} threads, and the process runs {most} at once: the CPUs the caller's thread may \
                 run on, or fewer where a cgroup limits the process to fewer"
            ),
        });
    }
    // One block, as most launches are: its threads are as many as there is room for, or fewer, and so in any count.
    if blocks == 1 {
        return Ok(1);
    }
    let all = blocks.saturating_mul(threads);
    if all > MOST {
        return said(format!(
            "a launch has {MOST} threads at most in all its blocks, and this has {:?} blocks of {:?}",
            grid.blocks, grid.threads
        ));
    }
    // All the blocks, as most grids' do, or as many as there is room for: a division, only where they do not fit.
    Ok(if all <= room { blocks } else { room / threads })
}

/// Checks a launch of `blocks` blocks of `grid`, puts the grid's threads where it says, starts those it needs that
/// none has, and runs the part of `launch` on the caller's thread and on those of the kept ones the blocks at once
/// need, each given its number, the caller's 0. A thread that panicked ends it with its panic, the first such thread's.
/// If `open`, the launch takes itself back from the kept threads that have not come when the caller's has run its part.
fn on_team(grid: &Grid<'_>, blocks: usize, launch: post::Launch<'_>, open: bool) -> Result<(), Error> {
    // The caller's thread is one of them.
    let others = (at_once(grid, blocks, launch.threads)? * launch.threads).saturating_sub(1);
    // The thread-locals are replaced, not set: `set` also asks whether there is a value yet, at some tens of
    // instructions each. A launch from `part` finds none kept, as the kept ones are with this launch.
    let id = LAUNCHES.get() + 1;
    LAUNCHES.replace(id);
    let mut team = KEPT.take().unwrap_or_default();
    let ready = CALLER.with_borrow_mut(|caller| match grid.cpus {
        Some(on) => put_on(&mut team, caller, on, id),
        None => put_anywhere(&mut team, caller, others),
    });
    let ran = ready.and_then(|()| {
        if team.iter().take(others).any(|worker| worker.thread.is_finished()) {
            team.clear();
            return Err(Error { message: "a thread of the grid ended before its launch did".into() });
        }
        let workers = team.get_mut(..others).unwrap_or_default();
        Ok(post::run(workers, id, launch, open))
    });
    drop(KEPT.replace(Some(team)));
    match ran? {
        Ok(()) => Ok(()),
        Err(payload) => panic::resume_unwind(payload),
    }
}

/// How many threads a launch has at most in all its blocks: half of what a count holds, so that a part of each has a
/// number, and the count of the tries to take a block has room for the last try of each thread, which finds none.
const MOST: usize = usize::MAX / 2;

/// The blocks of a launch that its threads take. It has a cache line to itself, which each take writes: a thread that
/// comes reads what it needs with the count, and a take makes no thread read again what else the part or the caller
/// holds. A thread reads `blocks` once and keeps it, as a read after another's take would fetch the line again. One
/// that takes its blocks alone reads it after its first take, which has fetched the line.
#[repr(align(64))]
struct Taken<'l> {
    /// The next block to take, which each try counts, and a thread that finds none tries no more: it is `blocks` or
    /// more when no block is left.
    next: AtomicUsize,
    blocks: usize,
    /// The first panic of a block.
    panicked: &'l Mutex<Option<Box<dyn Any + Send>>>,
}

impl Taken<'_> {
    /// Takes the next block, which no other thread has: gives its number, `blocks` or more where none is left.
    #[inline]
    fn take(&self) -> usize {
        // `Acquire`, so that what is read of the line after it is not read before it.
        self.next.fetch_add(1, Acquire)
    }

    /// Runs a thread of a block, and takes no block after it if it panics.
    #[inline]
    fn run(&self, thread: impl FnOnce()) {
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(thread)) {
            self.panicked.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(payload);
            self.next.fetch_max(self.blocks, Relaxed);
        }
    }
}

/// Where the threads of a block meet to take the next together: all of them or none, so that no block is taken that a
/// thread does not come to run.
#[repr(align(64))]
#[derive(Default)]
struct Round {
    /// The number of the round that is, in the high half, and how many threads have come to it, in the low.
    state: AtomicU64,
    /// The block that the round before took.
    block: AtomicUsize,
}

impl Round {
    /// Waits until `threads` threads have come to round `number`, and gives each the block that the last to come took
    /// for them; none if no block is left. A thread that waits for others when no block is left goes, as they have
    /// nothing to run.
    fn meet(&self, number: u32, threads: usize, taken: &Taken, blocks: usize) -> Option<usize> {
        let round = |state: u64| (state >> 32) as u32;
        let come = |state: u64| state as u32 as usize;
        // What a thread did in the block before happens before what any does in the next, which reuses its shared
        // memory: ThreadSanitizer is told, which sees nothing of the round's atomics.
        release(self);
        let met = |block: usize| {
            acquire(self);
            Some(block).filter(|&block| block < blocks)
        };
        let state = self.state.fetch_add(1, AcqRel) + 1;
        if come(state) == threads {
            let block = taken.take();
            self.block.store(block, Relaxed);
            self.state.store(u64::from(number.wrapping_add(1)) << 32, Release);
            return met(block);
        }
        let mut turns = 0;
        loop {
            let state = self.state.load(Acquire);
            if round(state) != number {
                return met(self.block.load(Relaxed));
            }
            // One that has come goes only while not all have, so that none that is counted is gone.
            if come(state) < threads
                && taken.next.load(Relaxed) >= blocks
                && self.state.compare_exchange(state, state - 1, Relaxed, Relaxed).is_ok()
            {
                return None;
            }
            post::turn(&mut turns);
        }
    }
}

/// Where a placed launch has put the caller's thread, which stays there.
struct Placed {
    /// The placement the last launch gave, which was checked: the caller's thread is on `on[0]`. A
    /// launch that gives the same checks nothing again.
    on: Vec<usize>,
    /// The CPUs it could run on before: those a placement is checked against, and [`cpus`] lists,
    /// and the ones a launch that places none gives back.
    home: Cpus,
}

/// Puts the caller's thread on `on[0]` and the kept threads on the rest of `on`, when they are
/// not there, and starts the threads the grid needs that none has, each on its CPU. The CPUs are
/// checked first, unless the last launch gave the same, and an error from the check moves nothing.
/// `id` is the number of the launch.
fn put_on(team: &mut Vec<Worker>, caller: &mut Option<Placed>, on: &[usize], id: u64) -> Result<(), Error> {
    // A grid has a thread at least, which `launch` sees to, and the caller's is the first.
    let [first, others @ ..] = on else { return Ok(()) };
    match caller {
        Some(placed) => {
            let same = placed.on == on;
            let mut kept = team.iter().map(|worker| worker.at);
            if same && others.iter().all(|&cpu| kept.next() == Some(Some(cpu))) {
                // Each thread is where the grid puts it.
                return Ok(());
            }
            if !same {
                checked(on, &placed.home)?;
            }
            rest(team, placed.on.first().copied(), on, id);
            if placed.on.first() != Some(first) {
                move_caller(*first)?;
            }
            if !same {
                on.clone_into(&mut placed.on);
            }
        }
        None => {
            let home = mask()?;
            checked(on, &home)?;
            rest(team, None, on, id);
            move_caller(*first)?;
            *caller = Some(Placed { on: on.to_vec(), home });
        }
    }
    for (worker, &cpu) in team.iter_mut().zip(others) {
        worker.go_to(cpu)?;
    }
    start(team, others.len(), Some(on))
}

/// Before any thread moves, ends the spin of each kept thread that a thread would wait for on its new CPU: those on a
/// CPU a thread moves to, and those the system places, which may spin on any. A thread that may run on one CPU alone
/// shares it with one that spins there, and a spin that no launch ends lasts as long as its grid said. A launch that
/// moves no thread ends no spin. `here` is the CPU the caller's thread is on, if a launch placed it, and `id` the
/// number of the launch.
fn rest(team: &[Worker], here: Option<usize>, on: &[usize], id: u64) {
    let now = |t: usize| if t == 0 { here } else { team.get(t - 1).and_then(|worker| worker.at) };
    // The CPUs threads move to, in a set made once a thread moves, for the work to take time as the
    // threads do, not as their square.
    let mut to = None;
    for (t, &cpu) in on.iter().enumerate() {
        if now(t) != Some(cpu) {
            to.get_or_insert_with(Cpus::empty).insert(cpu);
        }
    }
    if let Some(to) = to {
        for worker in team.iter().filter(|worker| worker.at.is_none_or(|cpu| to.contains(cpu))) {
            worker.post.rest(id);
        }
    }
}

/// Lets the caller's thread and every thread kept for it run on the CPUs the caller's thread could
/// run on, those of them a placed launch put on one CPU, and starts the threads the grid needs
/// that none has.
fn put_anywhere(team: &mut Vec<Worker>, caller: &mut Option<Placed>, workers: usize) -> Result<(), Error> {
    if team.iter().any(|worker| worker.at.is_some()) {
        // The CPUs a launch noted, or, if none did, the ones the thread may run on now.
        let read;
        let home = match caller {
            Some(placed) => &placed.home,
            None => {
                read = mask()?;
                &read
            }
        };
        for worker in team.iter_mut() {
            worker.free(home)?;
        }
    }
    if let Some(placed) = caller {
        let moved = placed.home.bind(None);
        moved.map_err(|e| Error {
            message: format!("the caller's thread did not move to the CPUs it could run on: {e}"),
        })?;
        *caller = None;
    }
    start(team, workers, None)
}

/// Puts the calling thread on `cpu`.
fn move_caller(cpu: usize) -> Result<(), Error> {
    let moved = Cpus::one(cpu).bind(None);
    moved.map_err(|e| Error { message: format!("the caller's thread did not move to CPU {cpu}: {e}") })
}

/// Starts the kept threads that none has, for `workers` to be kept. A thread starts on the CPUs of
/// its creator: the one CPU the caller's thread is on, if the grid is placed, as `on` says. It
/// sleeps until a launch is left for it, which is when all are where the grid puts them: none spins
/// on the caller's CPU, where the caller has to run to start the next.
fn start(team: &mut Vec<Worker>, workers: usize, on: Option<&[usize]>) -> Result<(), Error> {
    while team.len() < workers {
        let t = team.len() + 1;
        let started = Worker::start(t, on.and_then(|on| on.first().copied()));
        let mut worker = started.map_err(|e| Error { message: format!("a thread of the grid did not start: {e}") })?;
        if let Some(&cpu) = on.and_then(|on| on.get(t)) {
            worker.go_to(cpu)?;
        }
        team.push(worker);
    }
    Ok(())
}

/// A thread kept for launches.
struct Worker {
    /// Where launches are left for it.
    post: post::Callers,
    /// The thread, whose CPUs [`Worker::go_to`] and [`Worker::free`] set.
    thread: JoinHandle<()>,
    /// The CPU the thread is placed on; none if it runs on any the caller's thread may.
    at: Option<usize>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.post.end();
        self.thread.thread().unpark();
    }
}

impl Worker {
    /// Starts the thread that serves as thread `t` of each launch it is given, as [`serve`] says, until the `Worker` is
    /// dropped. It is named by its place, `grid thread 3`, as a profiler or a debugger lists it. It starts on the CPUs
    /// of the caller's thread, which are the one CPU `at`, or any it may run on if there is none.
    fn start(t: usize, at: Option<usize>) -> io::Result<Worker> {
        let (post, kept) = post::post();
        let name = format!("grid thread {t}");
        let thread = thread::Builder::new().name(name).spawn(move || serve(t, kept))?;
        Ok(Worker { post, thread, at })
    }

    /// Puts the thread on `cpu`, if it is not there already.
    fn go_to(&mut self, cpu: usize) -> Result<(), Error> {
        if self.at != Some(cpu) {
            let moved = Cpus::one(cpu).bind(Some(&self.thread));
            moved.map_err(|e| Error { message: format!("a thread of the grid did not move to CPU {cpu}: {e}") })?;
            self.at = Some(cpu);
        }
        Ok(())
    }

    /// Lets the thread run on `home`, the CPUs the caller's thread could run on, if it is placed
    /// on one CPU.
    fn free(&mut self, home: &Cpus) -> Result<(), Error> {
        if self.at.is_some() {
            let moved = home.bind(Some(&self.thread));
            let to = "the CPUs the caller's thread may run on";
            moved.map_err(|e| Error { message: format!("a thread of the grid did not move to {to}: {e}") })?;
            self.at = None;
        }
        Ok(())
    }
}

thread_local! {
    /// The threads this thread's launches have started, which its next launches run on, the one
    /// at index `i` as thread `i + 1` of each grid. They end with this thread. None while a launch has them: so what it
    /// puts back replaces nothing to drop, at the cost of a tag's check, but those of a launch from its own part.
    static KEPT: Cell<Option<Vec<Worker>>> = const { Cell::new(None) };
    /// Where a placed launch from this thread has put it, if no launch has let it go since.
    static CALLER: RefCell<Option<Placed>> = const { RefCell::new(None) };
    /// How many launches this thread has made, a launch of blocks as one of threads: the number of the last, which
    /// each launch has.
    static LAUNCHES: Cell<u64> = const { Cell::new(0) };
    /// Where the blocks of this thread's launches meet to be taken, kept so that a launch allocates none that one
    /// before it did.
    static ROUNDS: Cell<Vec<Round>> = const { Cell::new(Vec::new()) };
    /// The barriers and the shared memory of the blocks of this thread's launches of kernels that wait or share, boxed
    /// so that a launch moves one word to take them and to put them back.
    static MEMORY: Cell<Option<Box<Memory>>> = const { Cell::new(None) };
}

/// What a kept thread does as thread `t`, until its `Worker` is dropped: runs its part of each launch left at its post.
fn serve(t: usize, mut post: post::Kept) {
    while post.wait() {
        post.run(t);
    }
}

/// What the tests of how a grid's threads wait share, those in `tests/` and the crate's own.
#[cfg(test)]
#[path = "../tests/waits/mod.rs"]
mod waits;

#[cfg(test)]
mod tests {
    use std::fs;
    use std::mem::{align_of, offset_of, size_of};
    use std::panic;
    use std::path::PathBuf;
    use std::slice;
    use std::sync::atomic::{
        AtomicBool, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    };
    use std::sync::{Arc, Mutex, PoisonError, mpsc};
    use std::thread;
    use std::time::Duration;

    use super::{
        Cpus, Grid, LINES, Line, Meet, Memory, Page, Place, Quantity, Requirement, SPIN, Why, Worker, checked, cpus,
        holds, launch, most, post, put_on, rest, steps,
    };
    use crate::waits::{HANG, Result, asleep, me, spun, until};

    #[test]
    fn a_launch_that_does_not_hold_what_the_kernel_needs_says_what_does_not_hold() {
        const N: Requirement =
            Requirement { sums: &[&[(1, &[Quantity::Len(0)]), (-1, &[Quantity::Param(1)])]], why: Why::Inside(0) };
        let grid = Grid::new(4, 2);
        let avx = [("avx", true)];
        assert_eq!(holds(&grid, "saxpy", &avx, &["x", "n"], &[8, 8], &[0; 2], &[N]), Ok(()));
        let e = holds(&grid, "saxpy", &avx, &["x", "n"], &[7, 8], &[0; 2], &[N]).err();
        assert_eq!(
            e.map(|e| e.to_string()).as_deref(),
            Some(
                "`saxpy` is safe on this launch only if `x.len() >= n`, so that each element it reaches of `x` is \
                 inside it, and that does not hold: `x.len()` is 7, `n` is 8"
            )
        );
        // A CPU that lacks a feature the code needs runs no kernel, whatever else holds.
        let lacks = [("avx", true), ("fma", false), ("f16c", false)];
        let e = holds(&grid, "saxpy", &lacks, &["x", "n"], &[8, 8], &[0; 2], &[N]).err();
        assert_eq!(
            e.map(|e| e.to_string()).as_deref(),
            Some(
                "`saxpy` needs the CPU features `avx`, `fma` and `f16c`, past x86-64's own, and this CPU has not got \
                 `fma` and `f16c`"
            )
        );
    }

    #[test]
    fn each_thread_runs_the_kernel_once_given_its_place() -> Result {
        for threads in 1..=most()?.min(4) {
            let seen = Arc::new(Mutex::new(vec![]));
            let into = Arc::clone(&seen);
            launch(Grid::new(1, threads), move |place| {
                into.lock().unwrap_or_else(PoisonError::into_inner).push((place.tid()[0], place.ntid()[0]))
            })?;
            let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner).clone();
            seen.sort();
            let want: Vec<(usize, usize)> = (0..threads).map(|t| (t, threads)).collect();
            assert_eq!(seen, want);
        }
        Ok(())
    }

    /// A thread of the grid is named by its place, as a profiler or a debugger lists threads,
    /// in the launches after the first as in it; the caller's keeps its own name.
    #[test]
    fn a_thread_of_the_grid_is_named_by_its_place() -> Result {
        let threads = most()?.min(4);
        let caller = thread::current().name().map(String::from);
        for _ in 0..3 {
            let named = Arc::new(Mutex::new(vec![]));
            let into = Arc::clone(&named);
            launch(Grid::new(1, threads), move |place| {
                into.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((place.tid()[0], thread::current().name().map(String::from)));
            })?;
            let mut named = named.lock().unwrap_or_else(PoisonError::into_inner).clone();
            named.sort();
            let want: Vec<(usize, Option<String>)> = (0..threads)
                .map(|t| (t, if t == 0 { caller.clone() } else { Some(format!("grid thread {t}")) }))
                .collect();
            assert_eq!(named, want);
        }
        Ok(())
    }

    /// The caller's thread is the grid's first, and the launch returns once every thread has ended: the others wait
    /// until the caller sleeps, as it waits for them, and each has run when the launch returns.
    #[test]
    fn the_callers_thread_is_the_first_and_the_launch_returns_when_all_have_ended() -> Result {
        let (caller, task) = (thread::current().id(), me()?);
        let threads = most()?.min(4);
        let ran = Arc::new(Mutex::new(vec![]));
        let into = Arc::clone(&ran);
        launch(Grid::new(1, threads), move |place| {
            let waited = match place.tid()[0] {
                0 => Ok(()),
                _ => until("the caller asleep", || asleep(&task)).map_err(|e| e.to_string()),
            };
            into.lock().unwrap_or_else(PoisonError::into_inner).push((
                place.tid()[0],
                thread::current().id() == caller,
                waited,
            ));
        })?;
        let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner).clone();
        ran.sort();
        let want: Vec<(usize, bool, Result<(), String>)> = (0..threads).map(|t| (t, t == 0, Ok(()))).collect();
        assert_eq!(ran, want);
        Ok(())
    }

    /// Two launches at once, from two threads, each have all their threads running: every
    /// thread of both waits for all of both, which none could if a launch waited for the other
    /// to end, or ran on the other's threads.
    #[test]
    fn launches_from_two_threads_at_once_run_at_once_each_on_threads_of_its_own() -> Result {
        let threads = most()?.min(3);
        let meet = Arc::new(std::sync::Barrier::new(2 * threads));
        let ids = Arc::new(Mutex::new(vec![]));
        let callers: Vec<_> = Vec::from_fn(2, |_| {
            let (meet, ids) = (Arc::clone(&meet), Arc::clone(&ids));
            thread::spawn(move || -> Result {
                launch(Grid::new(1, threads), move |_| {
                    meet.wait();
                    ids.lock().unwrap_or_else(PoisonError::into_inner).push(thread::current().id());
                })?;
                Ok(())
            })
        });
        for caller in callers {
            caller.join().map_err(|_| "a thread panicked")??;
        }
        let ids = ids.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(ids.len(), 2 * threads);
        assert!(ids.iter().enumerate().all(|(i, id)| !ids[i + 1..].contains(id)), "{ids:?}");
        Ok(())
    }

    /// A thread of the grid that panics ends the launch, once all have, as a panic in the
    /// caller with the payload it was given; the threads run the next launch as before.
    #[test]
    fn a_panic_in_a_thread_of_the_grid_ends_the_launch_in_the_caller() -> Result {
        let threads = most()?.min(3);
        let last = threads - 1;
        // `resume_unwind` panics without the message a hook would print.
        let launched = panic::catch_unwind(|| {
            launch(Grid::new(1, threads), move |place| {
                if place.tid()[0] == last {
                    panic::resume_unwind(Box::new("the last thread panics"));
                }
            })
        });
        let payload = launched.err().ok_or("launched gave Ok")?;
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"the last thread panics"));
        let ran = Arc::new(Mutex::new(vec![]));
        let into = Arc::clone(&ran);
        launch(Grid::new(1, threads), move |place| {
            into.lock().unwrap_or_else(PoisonError::into_inner).push(place.tid()[0])
        })?;
        let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner).clone();
        ran.sort();
        assert_eq!(ran, (0..threads).collect::<Vec<_>>());
        Ok(())
    }

    /// Where more than one thread panics, the panic is that of the first of them in the grid, whichever panicked first:
    /// thread 1 panics once thread 2 is about to.
    #[test]
    fn a_launch_whose_threads_panic_ends_with_the_panic_of_the_first_of_them() -> Result {
        if most()? < 3 {
            eprintln!("the process runs fewer than 3 threads at once: skipped");
            return Ok(());
        }
        let second = AtomicBool::new(false);
        let launched = panic::catch_unwind(panic::AssertUnwindSafe(|| {
            launch(Grid::new(1, 3), |place| match place.tid()[0] {
                0 => {}
                1 => {
                    let waited = until("thread 2 about to panic", || Ok(second.load(Acquire)));
                    panic::resume_unwind(Box::new(waited.map_err(|e| e.to_string())));
                }
                _ => {
                    second.store(true, Release);
                    panic::resume_unwind(Box::new("thread 2 panics"));
                }
            })
        }));
        let payload = launched.err().ok_or("launched gave Ok")?;
        assert_eq!(payload.downcast_ref::<Result<(), String>>(), Some(&Ok(())));
        Ok(())
    }

    /// A kernel borrows from its caller: what it captures need be there for the launch alone. Each thread reads what
    /// the caller has, and writes an element of its own, and the caller has both to itself once the launch has
    /// returned.
    #[test]
    fn a_kernel_borrows_from_its_caller() -> Result {
        for threads in 1..=most()?.min(4) {
            let mut seen: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
            for round in 1..=100 {
                let ten = String::from("ten bytes.");
                launch(Grid::new(1, threads), |place| {
                    if let Some(seen) = seen.get(place.tid()[0]) {
                        seen.store(round * ten.len() as u64 + place.tid()[0] as u64, Relaxed);
                    }
                })?;
                drop(ten);
                let seen: Vec<u64> = seen.iter_mut().map(|seen| *seen.get_mut()).collect();
                assert_eq!(seen, (0..threads as u64).map(|t| 10 * round + t).collect::<Vec<_>>());
            }
        }
        Ok(())
    }

    /// The caller waits for the others where its own part panics too, as they may still be in what the kernel borrows:
    /// the other thread goes on until the caller sleeps, as it waits, and the panic comes once it has ended.
    #[test]
    fn a_launch_whose_caller_panics_ends_once_the_other_threads_have() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let (caller, waited) = (me()?, Mutex::new(None));
        let launched = panic::catch_unwind(panic::AssertUnwindSafe(|| {
            launch(Grid::new(1, 2), |place| {
                if place.tid()[0] == 0 {
                    panic::resume_unwind(Box::new("the caller panics"));
                }
                let slept = until("the caller asleep", || asleep(&caller));
                *waited.lock().unwrap_or_else(PoisonError::into_inner) = Some(slept.map_err(|e| e.to_string()));
            })
        }));
        let payload = launched.err().ok_or("launched gave Ok")?;
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"the caller panics"));
        assert_eq!(waited.into_inner().unwrap_or_else(PoisonError::into_inner), Some(Ok(())));
        Ok(())
    }

    /// A launch that comes as a thread goes to sleep wakes it: the threads of these launches, which follow each other
    /// at once, do not spin, so each goes to sleep as the next launch comes, and the caller does as they end.
    #[test]
    fn a_launch_that_comes_as_a_thread_goes_to_sleep_wakes_it() -> Result {
        let threads = most()?.min(3);
        within("a launch waited for a thread that slept", move || {
            let ran = AtomicU64::new(0);
            for _ in 0..10_000 {
                launch(Grid::new(1, threads).spin(Duration::ZERO), |_| _ = ran.fetch_add(1, Relaxed))?;
            }
            assert_eq!(ran.into_inner(), 10_000 * threads as u64);
            Ok(())
        })
    }

    /// A launch of the placement the launch before it gave checks nothing again, and a launch of
    /// another checks it, and notes it when it passes. The first launch notes its placement, and a
    /// next that differs moves the threads, and notes that. Then the CPUs the caller's thread could
    /// run on are made ones that no placement fits, which a check would refuse: the placement noted
    /// is not checked again, so it passes, and any other is, so it fails and leaves the note as it
    /// was. A launch of the placement noted still puts each thread there that is not, as one that the
    /// launch before could not move, or could not start.
    #[test]
    fn a_launch_of_the_placement_the_launch_before_gave_checks_nothing_again() -> Result {
        let all = cpus()?;
        if all.len() < 2 {
            eprintln!("the thread may run on one CPU: skipped");
            return Ok(());
        }
        let (first, second) = ([all[0], all[1]], [all[1], all[0]]);
        let (mut team, mut caller) = (Vec::new(), None);
        put_on(&mut team, &mut caller, &first, 1)?;
        assert_eq!(caller.as_ref().ok_or("as_ref gave None")?.on, first);
        put_on(&mut team, &mut caller, &second, 2)?;
        assert_eq!(caller.as_ref().ok_or("as_ref gave None")?.on, second);
        let none_fits = all[1] + 1;
        caller.as_mut().ok_or("as_mut gave None")?.home = Cpus::one(none_fits);
        assert_eq!(put_on(&mut team, &mut caller, &second, 3), Ok(()));
        let message = format!(
            "thread 0 of the grid is placed on CPU {}, and the caller's thread may run on CPUs {none_fits}",
            first[0]
        );
        assert_eq!(put_on(&mut team, &mut caller, &first, 4).err().ok_or("put_on gave Ok")?.message, message);
        assert_eq!(caller.as_ref().ok_or("as_ref gave None")?.on, second);
        let at = |team: &[Worker]| team.iter().map(|worker| worker.at).collect::<Vec<_>>();
        team[0].go_to(second[0])?;
        put_on(&mut team, &mut caller, &second, 5)?;
        assert_eq!(at(&team), [Some(second[1])], "where a thread is that was elsewhere");
        team.clear();
        put_on(&mut team, &mut caller, &second, 6)?;
        assert_eq!(at(&team), [Some(second[1])], "where a thread is that was not there");
        Ok(())
    }

    /// The check stops at the first thread it refuses, for a CPU the caller's thread may not run
    /// on or for one taken, and for a CPU taken it names the thread that had it first and the one
    /// that has it again.
    #[test]
    fn the_check_names_the_two_threads_given_one_cpu() -> Result {
        let mut home = Cpus::empty();
        (0..8).for_each(|cpu| _ = home.insert(cpu));
        let said = |on: &[usize]| -> Result<_> { Ok(checked(on, &home).err().ok_or("checked gave Ok")?.message) };
        let twice = |other, t, cpu| {
            format!(
                "threads {other} and {t} of the grid are both placed on CPU {cpu}, and a thread that waits needs a CPU \
                 of its own"
            )
        };
        let outside = |t, cpu| {
            format!("thread {t} of the grid is placed on CPU {cpu}, and the caller's thread may run on CPUs 0-7")
        };
        assert_eq!(checked(&[7, 0, 3, 5], &home), Ok(()));
        assert_eq!(said(&[3, 5, 3])?, twice(0, 2, 3));
        assert_eq!(said(&[1, 2, 3, 2])?, twice(1, 3, 2));
        assert_eq!(said(&[4, 5, 6, 5, 4, 6])?, twice(1, 3, 5));
        assert_eq!(said(&[2, 2, 2])?, twice(0, 1, 2));
        assert_eq!(said(&[1, 8, 1])?, outside(1, 8));
        assert_eq!(said(&[1, 1, 8])?, twice(0, 1, 1));
        assert_eq!(said(&[8, 8])?, outside(0, 8));
        Ok(())
    }

    /// The directory in `/proc/self/task` of the thread of this process named `name`, if there is
    /// one.
    fn task_named(name: &str) -> Option<PathBuf> {
        let tasks = fs::read_dir("/proc/self/task").ok()?;
        tasks
            .flatten()
            .map(|task| task.path())
            .find(|task| fs::read_to_string(task.join("comm")).is_ok_and(|comm| comm.trim_end() == name))
    }

    /// A thread that is started sleeps until a launch is left for it, so that it never spins on the CPU where it
    /// started, the caller's, which has to run there to start the next: where the launch does not come, it stays
    /// asleep. The thread is the seventieth of a grid, which no other test of this file starts, and the launch that
    /// comes is of two.
    #[test]
    fn a_thread_that_is_started_sleeps_until_a_launch_is_left_for_it() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let worker = Worker::start(70, None)?;
        let name = "grid thread 70";
        until(&format!("{name} asleep"), || task_named(name).as_deref().map_or(Ok(false), asleep))?;
        super::KEPT.set(Some(vec![worker]));
        let (ran, places) = (AtomicU64::new(0), Mutex::new(vec![]));
        launch(Grid::new(1, 2), |_| {
            ran.fetch_add(1, Relaxed);
            let named = thread::current().name() == Some(name);
            places.lock().unwrap_or_else(PoisonError::into_inner).push(named);
        })?;
        let mut places = places.into_inner().unwrap_or_else(PoisonError::into_inner);
        places.sort();
        assert_eq!((ran.into_inner(), places), (2, vec![false, true]));
        Ok(())
    }

    /// A kept thread placed on `at`, as `rest` reads one, of which the thread's half of the post is the test's: the
    /// system does not run it, and it takes no launch but what the test has it run. A `Worker` holds the handle of a
    /// thread, so this one has a thread, which waits until the sender that this gives is dropped, and ends.
    fn fake(at: Option<usize>) -> (Worker, (post::Kept, mpsc::Sender<()>)) {
        let (post, kept) = post::post();
        let (alive, until) = mpsc::channel::<()>();
        (Worker { post, thread: thread::spawn(move || _ = until.recv()), at }, (kept, alive))
    }

    /// Such kept threads, that the system places.
    fn fakes(threads: usize) -> (Vec<Worker>, Vec<(post::Kept, mpsc::Sender<()>)>) {
        (0..threads).map(|_| fake(None)).unzip()
    }

    /// Runs `launch`, of 2 threads or of 2 blocks, of a team of one thread that is gone, which a panic in the kernel
    /// does not make a thread: it is an error, and no thread runs the kernel, which `launch` is given a count for. And
    /// the team is no more, so the launch after starts one, and runs the kernel twice. A launch that the thread is not
    /// in, on the caller's alone, runs before all that.
    fn gone(launch: impl Fn(&AtomicU64) -> Result<(), super::Error>) -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let (team, held) = fakes(1);
        drop(held);
        until("a thread gone", || Ok(team.iter().all(|worker| worker.thread.is_finished())))?;
        super::KEPT.set(Some(team));
        let ran = AtomicU64::new(0);
        super::launch(Grid::new(1, 1), |_| ())?;
        let refused = launch(&ran).err().ok_or("launch gave Ok")?;
        assert_eq!(refused.message, "a thread of the grid ended before its launch did");
        assert_eq!(ran.load(Relaxed), 0);
        launch(&ran)?;
        assert_eq!(ran.load(Relaxed), 2);
        Ok(())
    }

    #[test]
    fn a_thread_that_is_gone_ends_the_launch_in_an_error_and_the_next_launch_starts_afresh() -> Result {
        gone(|ran| launch(Grid::new(1, 2), |_| _ = ran.fetch_add(1, Relaxed)))
    }

    #[test]
    fn a_thread_that_is_gone_ends_a_launch_of_blocks_in_an_error_and_the_next_launch_starts_afresh() -> Result {
        gone(|ran| launch(Grid::new(2, 1), |_| _ = ran.fetch_add(1, Relaxed)))
    }

    /// Runs `test` on a thread of its own, where it makes the kept threads it needs by hand, and says `waited` if it
    /// does not end in `HANG`, as in a hang: a launch that waits for a thread that never comes fails the test, and does
    /// not hang it. The thread it leaves behind ends with the process.
    fn within<T: Send + 'static>(waited: &str, test: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
        let (said, heard) = mpsc::channel();
        thread::spawn(move || _ = said.send(test()));
        heard.recv_timeout(HANG).map_err(|_| format!("{waited}: not in {HANG:?}, a hang"))?
    }

    /// A kept thread that never comes holds a launch of blocks of one thread back by nothing, however few the blocks:
    /// the caller runs each block, once, the thread's too where the blocks are as many as the grid's threads, and takes
    /// back what it left for the thread, which finds nothing after.
    #[test]
    fn a_thread_that_never_comes_holds_a_launch_of_blocks_back_by_nothing() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        for blocks in [2, 100] {
            let on = cpus()?;
            let (mut seen, caller, left) =
                within("a launch of blocks waited for a thread that never comes", move || {
                    let (team, held) = fakes(1);
                    super::KEPT.set(Some(team));
                    let seen = Mutex::new(vec![]);
                    let was_left = AtomicBool::new(false);
                    launch(Grid::new(blocks, 1).on(&on[..2]), |place| {
                        let block = place.ctaid()[0];
                        was_left.fetch_or(held.iter().all(|(kept, _)| kept.has_one()), Relaxed);
                        seen.lock().unwrap_or_else(PoisonError::into_inner).push((block, thread::current().id()));
                    })?;
                    let is_left = held.into_iter().any(|(mut kept, _)| kept.has_one() || kept.run(1).is_some());
                    let seen = seen.into_inner().unwrap_or_else(PoisonError::into_inner);
                    Ok((seen, thread::current().id(), (was_left.into_inner(), is_left)))
                })?;
            seen.sort_by_key(|&(block, _)| block);
            assert_eq!(seen.iter().map(|&(block, _)| block).collect::<Vec<_>>(), (0..blocks).collect::<Vec<_>>());
            assert!(seen.iter().all(|&(_, runner)| runner == caller), "a block ran on a thread that never came");
            assert_eq!(left, (true, false), "whether the launch was left for the thread while it ran, and after");
        }
        Ok(())
    }

    /// A launch of more blocks than run at once is left for the threads of those that do but the caller's, and a launch
    /// of one block or of none for no thread: of the three threads the grid has besides the caller's.
    #[test]
    fn a_launch_of_blocks_wakes_no_thread_that_has_no_block_to_run() -> Result {
        let on = cpus()?;
        if most()? < 3 || on.len() < 3 {
            eprintln!("the process runs fewer than 3 threads at once: skipped");
            return Ok(());
        }
        for (blocks, woken) in [(0, 0), (1, 0), (4, 2), (100, 2)] {
            let (team, held) = fakes(2);
            super::KEPT.set(Some(team));
            let most_left = AtomicUsize::new(0);
            launch(Grid::new(blocks, 1).on(&on[..3]), |_| {
                most_left.fetch_max(held.iter().filter(|(kept, _)| kept.has_one()).count(), Relaxed);
            })?;
            assert_eq!(most_left.into_inner(), woken, "threads that a launch of {blocks} blocks is left for");
        }
        Ok(())
    }

    /// A kept thread that comes while a launch of blocks runs takes blocks of it, and the launch waits for the one that
    /// it has. The first block of the launch has the thread come, a thread of the test's, and the caller's other blocks
    /// wait until it has begun one, which goes on until the caller sleeps, as it waits. Each block runs once.
    #[test]
    fn a_thread_that_comes_to_a_launch_of_blocks_holds_it_back_by_the_block_it_has() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let on = cpus()?;
        let (team, mut held) = fakes(1);
        super::KEPT.set(Some(team));
        let (mut kept, _alive) = held.pop().ok_or("pop gave None")?;
        let (task, caller) = (me()?, thread::current().id());
        let (open, gate) = mpsc::channel();
        let late = thread::spawn(move || {
            let _ = gate.recv();
            kept.run(1)
        });
        let (began, seen) = (AtomicBool::new(false), Mutex::new(vec![]));
        launch(Grid::new(100, 1).on(&on[..2]), |place| {
            let block = place.ctaid()[0];
            let waited = if thread::current().id() != caller {
                began.store(true, Release);
                until("the caller asleep", || asleep(&task))
            } else {
                let _ = open.send(());
                until("the other thread in a block", || Ok(began.load(Acquire)))
            };
            let waited = waited.map_err(|e| e.to_string());
            seen.lock().unwrap_or_else(PoisonError::into_inner).push((block, thread::current().id(), waited));
        })?;
        let mut seen = seen.into_inner().unwrap_or_else(PoisonError::into_inner);
        seen.sort_by_key(|&(block, ..)| block);
        assert_eq!(seen.iter().map(|&(block, ..)| block).collect::<Vec<_>>(), (0..100).collect::<Vec<_>>());
        assert!(seen.iter().all(|(.., waited)| *waited == Ok(())), "{seen:?}");
        assert_eq!(seen.iter().filter(|&&(_, runner, _)| runner != caller).count(), 1, "blocks of the other thread");
        assert_eq!(late.join().map_err(|_| "the late thread panicked")?, Some(super::LAUNCHES.get()));
        Ok(())
    }

    /// A launch that moves two threads ends the spins of the kept threads on the CPUs they move to, and of no other.
    /// The team is 7 threads on CPUs 1 to 7, but for threads 1 and 2, which are on each other's, and a launch of 8 puts
    /// them back.
    #[test]
    fn a_launch_that_moves_two_threads_ends_the_spins_of_the_threads_on_their_cpus_alone() {
        let on: Vec<usize> = (0..8).collect();
        let mut before = on.clone();
        before.swap(1, 2);
        let (team, kept): (Vec<_>, Vec<_>) = before[1..].iter().map(|&cpu| fake(Some(cpu))).unzip();
        rest(&team, Some(0), &on, 1);
        let ended: Vec<usize> = (0..team.len()).filter(|&i| kept[i].0.is_to_rest()).collect();
        assert_eq!(ended, [0, 1]);
    }

    /// A kept thread that a launch of blocks wakes, and that comes when that has ended, spins for the next as that
    /// launch says, though it has run no block of any, and takes the next awake. The thread is the test's, whose first
    /// wait puts it to sleep, as nothing is left for it. The launch that comes meanwhile places the grid, and so ends
    /// the thread's spin first, as a launch that moves a thread onto its CPU does. It does not wake the thread, as its
    /// `Worker` has the handle of another thread, and the test does, once the launch has ended. No launch can wake a
    /// thread that has gone back to sleep, for the same reason: it runs a block of the next only if it spins.
    #[test]
    fn a_thread_that_comes_to_a_launch_of_blocks_too_late_spins_for_the_next() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let on = cpus()?;
        let (late, next) = within("a thread woken for nothing slept on", move || {
            let (team, mut held) = fakes(1);
            super::KEPT.set(Some(team));
            let (mut kept, _alive) = held.pop().ok_or("pop gave None")?;
            let (said, heard) = mpsc::channel();
            let late = thread::spawn(move || {
                _ = said.send(me().map_err(|e| e.to_string()));
                let first = (kept.wait(), kept.run(1));
                (first, (kept.wait(), kept.run(1)))
            });
            let task = heard.recv()??;
            until("the thread asleep", || asleep(&task))?;
            let grid = Grid::new(3, 1).on(&on[..2]).spin(Duration::MAX);
            launch(grid, |_| {})?;
            late.thread().unpark();
            spun("the thread woken for a launch it found taken", slice::from_ref(&task), SPIN)?;
            let (caller, began) = (thread::current().id(), AtomicBool::new(false));
            launch(grid, |_| {
                if thread::current().id() == caller {
                    _ = until("the other thread in a block", || Ok(began.load(Acquire)));
                } else {
                    began.store(true, Release);
                }
            })?;
            Ok((late.join().map_err(|_| "the thread panicked")?, super::LAUNCHES.get()))
        })?;
        assert_eq!(late, ((true, None), (true, Some(next))), "whether the thread goes on, and the launch that it ran");
        Ok(())
    }

    /// The words of a place and of a thread's barrier where kernite-x86 reads them, and each line of a barrier a
    /// cache line of its own.
    #[test]
    fn a_place_is_laid_out_as_a_kernel_reads_it() {
        assert_eq!((offset_of!(Place, ctaid), offset_of!(Place, nctaid)), (0, 24));
        assert_eq!((offset_of!(Place, tid), offset_of!(Place, ntid)), (48, 72));
        assert_eq!((offset_of!(Place, shared), offset_of!(Place, launched)), (96, 104));
        assert_eq!((offset_of!(Place, meet), size_of::<Place>()), (112, 120));
        assert_eq!((offset_of!(Meet, count), offset_of!(Meet, steps), size_of::<[usize; 2]>()), (0, 8, 16));
        assert_eq!((size_of::<Line>(), align_of::<Line>()), (64, 64));
        assert_eq!((size_of::<Page>(), align_of::<Page>(), LINES), (4096, 4096, 64));
    }

    /// The lines of the barriers of two blocks: each thread waits on a line of its own at each step, and tells at step
    /// `s` the line that the thread of its block `2^s` past it waits on, round the end to the first. No line is told
    /// by two, and each step doubles how far a thread has heard, so after the last it has heard of all of its block.
    /// Blocks of another shape, laid out over the same lines, count on from the most times a thread has come.
    #[test]
    fn a_block_has_a_line_for_each_thread_at_each_step_of_its_barrier() {
        for n in [1, 2, 3, 4, 5, 16, 17, 128, 256, 1024] {
            let mut memory = Memory::default();
            memory.lay(n, 2 * n);
            let steps = steps(n);
            assert!(1 << steps >= n && (steps == 0 || 1 << (steps - 1) < n), "{n}: {steps} steps");
            let mut told = std::collections::BTreeSet::new();
            let mut waited = std::collections::BTreeSet::new();
            for (at, meet) in memory.meets.iter().enumerate() {
                assert_eq!((meet.count.load(Relaxed), meet.steps[steps]), (0, [0; 2]), "{n} {at}");
                for (s, &[tell, wait]) in meet.steps.iter().take(steps).enumerate() {
                    let to = at / n * n + (at % n + (1 << s)) % n;
                    assert_eq!(tell, memory.meets[to].steps[s][1], "{n} {at} {s}");
                    assert!(told.insert(tell), "{n} {at} {s}: told twice");
                    assert!(waited.insert(wait), "{n} {at} {s}: waited on twice");
                }
            }
            // Every line, each waited on by one thread and told by one.
            assert_eq!((told.len(), told == waited), (2 * n * steps, true), "{n}");
            memory.meets[n].count.store(9, Relaxed);
            memory.lay(n + 1, n + 1);
            let counts: Vec<u64> = memory.meets.iter().take(n + 1).map(|meet| meet.count.load(Relaxed)).collect();
            assert_eq!(counts, vec![9; n + 1], "{n}");
        }
    }

    /// Where a number of a box is along its axes.
    #[test]
    fn a_number_is_along_x_first_then_y_then_z() {
        let all: Vec<_> = (0..12).map(|i| super::along(i, [2, 3, 2])).collect();
        let want: Vec<_> = (0..2).flat_map(|z| (0..3).flat_map(move |y| (0..2).map(move |x| [x, y, z]))).collect();
        assert_eq!(all, want);
    }
}
