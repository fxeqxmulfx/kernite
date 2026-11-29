//! What x86 kernels need of the process beyond their code, for what `#[kernite_macros::kernels]`
//! writes: the threads a cooperative kernel runs on and the CPUs they run on, and the memory of a
//! module's.
//!
//! - [`launch`] runs a kernel on each thread of a [`Grid`], given its [`Place`] there, which
//!   holds the barrier its `grid.sync()` waits at.
//! - [`launch_blocks`] runs a kernel once for each of some blocks, on the threads of a [`Grid`]:
//!   each thread takes the next block when it ends one, and no block waits for another.
//! - [`launch_parts`] runs a kernel on each thread of a [`Grid`], given its own part of some slices
//!   in [`Rows`], which it writes, and [`Items`] are parts that the threads of a launch take.
//! - [`Global`] is a static of the module's, which its kernels name and the host reads and
//!   writes: `kernels::COUNTS.read()`.
//!
//! ```ignore
//! #[kernite_macros::kernels]
//! mod cpu {
//!     /// `x[t] = t` for each thread `t` of the grid.
//!     #[cooperative]
//!     pub unsafe extern "sysv64" fn fill(x: *mut u64) {
//!         let t: gpr;
//!         mov(t, grid.thread);
//!         mov([x + t * 8], t);
//!     }
//! }
//!
//! let mut x = vec![0; kernite_cpu::most()?];
//! unsafe { cpu::fill(kernite_cpu::Grid::new(x.len()), x.as_mut_ptr())? };
//! ```
//!
//! A thread that waits at `grid.sync()` spins until the last comes, so each needs a core of
//! its own while it waits, as each block of a cooperative GPU kernel needs room on the GPU: a
//! grid has at most as many threads as the process runs at once, [`most`]. That is the CPUs
//! [`cpus`] lists, or fewer where a cgroup limits the process to fewer.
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
//! CPU cannot run while another spins there, so a launch that moves threads first ends the spin of
//! each kept thread on a CPU a thread moves to, and of each the system places, however long it was
//! to last: it sleeps until a launch uses it. A launch that moves none ends no spin.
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
//! The crate depends on no other. kernite-x86 writes the kernels, which read a place as [`Place`] lays it out, and the
//! macro writes the launchers, which call [`launch`] and, in each thread, the kernel, and the statics. The only
//! `unsafe` here is in `affinity`, which reads and sets the CPUs a thread may run on through the C library, as Rust has
//! no call for that, in `post`, which lends a kernel that borrows from its caller to threads that outlast it, as Rust
//! has no type for that, in `split`, which lends the threads of a launch parts of a slice that Rust does not see are
//! apart, and in the one function of `Global` that reads its elements, which Rust does not check one at a time, for
//! that takes it 0.3 seconds for each MiB of a static. Each block says why it holds. Calling the kernel is `unsafe`
//! too, and the launcher does that.

// The modules the crate's lints let have `unsafe` in them; `Global` has one function that does.
#[allow(unsafe_code)]
mod affinity;
mod global;
#[allow(unsafe_code)]
mod post;
#[allow(unsafe_code)]
mod split;

use affinity::Cpus;

#[doc(hidden)]
pub use global::Stub;
pub use global::{Align, Alignment, Element, Global};
pub use split::{Items, Rows, Shares, Split, Tiles, launch_parts};

use std::cell::{Cell, RefCell};
use std::fmt;
use std::io;
use std::num::NonZero;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// How many threads a kernel runs on, each all of it, at once, where they run: on any CPU the
/// caller's thread may run on, as the system likes, or on the CPUs the caller gives; and how long
/// they wait spinning before they sleep, [`SPIN`] unless [`Grid::spin`] says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid<'a> {
    /// The threads: one at least, and at most [`most`].
    threads: usize,
    /// The CPU of each thread, if the caller places them.
    cpus: Option<&'a [usize]>,
    /// How long a thread of the grid that waits spins before it sleeps.
    spin: Duration,
}

impl Grid<'static> {
    /// A grid of `threads` threads, which the system runs on any CPU the caller's thread may run
    /// on, and moves from one to another as it likes.
    pub fn new(threads: usize) -> Grid<'static> {
        Grid { threads, cpus: None, spin: SPIN }
    }
}

impl<'a> Grid<'a> {
    /// A grid with a thread for each of `cpus`, thread `t` on CPU `cpus[t]` and on no other, in
    /// every launch. [`cpus`] lists the CPUs to choose from. A CPU the caller's thread may not run
    /// on is an error, and so is one given to two threads, since a thread that waits at
    /// `grid.sync()` needs a CPU of its own. Grids launched from threads at once are not checked
    /// against each other: two that place a thread on one CPU share it.
    ///
    /// The caller's thread is the first. The first launch that places it puts it on `cpus[0]`, and
    /// it stays there, as the grid's other threads stay where they are placed, until a launch from
    /// it places it elsewhere, or places none, which puts it and every thread kept for it back on
    /// the CPUs it could run on. A thread it starts meanwhile starts on that one CPU, as a thread
    /// starts on the CPUs of its creator. [`launch`] says the rest.
    pub fn on(cpus: &'a [usize]) -> Grid<'a> {
        Grid { threads: cpus.len(), cpus: Some(cpus), spin: SPIN }
    }

    /// The grid with its threads waiting spinning for `spin` before they sleep, not for [`SPIN`]: a
    /// kept thread for the next launch, and the caller for each of the others to end. A thread that
    /// spins sees what it waits for at once; one that sleeps is woken by the system, which costs a launch
    /// some microseconds, and some hundreds once the cores have gone idle. A kept thread uses its
    /// CPU for `spin` after each launch that uses it, so a grid whose launches come less than `spin`
    /// apart finds its threads spinning, and one of `Duration::ZERO` has them sleep at once. A
    /// launch that moves threads ends the spins it must at once, however long they were to last, as
    /// [`launch`] says. Kept threads of two callers that a placed grid each puts on one CPU share it
    /// while both spin, as any two threads on one CPU do: a launch waits for its thread to get the
    /// CPU, and not for the other's spin to end.
    pub fn spin(self, spin: Duration) -> Grid<'a> {
        Grid { spin, ..self }
    }
}

/// What a thread of a grid is given, in the register after the kernel's parameters: its index,
/// how many threads there are, and the address of the grid's barrier, a word each, in that
/// order, as kernite-x86 reads them. The barrier is two words: how many threads have come to it
/// since all last did, and how many times all have.
#[repr(C)]
#[derive(Debug)]
pub struct Place {
    thread: u64,
    threads: u64,
    barrier: *const Barrier,
}

impl Place {
    /// The thread's index in the grid, from 0, as a kernel reads it: `grid.thread`.
    pub fn thread(&self) -> u64 {
        self.thread
    }

    /// How many threads the grid has, as a kernel reads it: `grid.threads`.
    pub fn threads(&self) -> u64 {
        self.threads
    }
}

/// What `grid.sync()` waits at: how many threads have come to it since all last did, and how
/// many times all have, its generation, which a thread that has come waits to see change. A
/// thread counts itself in with `lock xadd`, and the last to come puts the count back to 0,
/// then moves the generation on. It has a cache line of its own, which only the grid's threads
/// touch.
#[repr(C, align(64))]
#[derive(Debug, Default)]
struct Barrier {
    arrived: AtomicU64,
    generation: AtomicU64,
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

/// How many threads a grid has at most: as many as the process runs at once, as
/// [`std::thread::available_parallelism`] says the first time it is asked, since a thread that
/// waits at `grid.sync()` spins, and needs a core while it does. That is the CPUs [`cpus`]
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
/// launch some microseconds, and more once the machine has been idle.
pub const SPIN: Duration = Duration::from_micros(200);

/// Runs `kernel` on each thread of `grid`, given its place there, and returns once all have
/// ended, everything they wrote seen by the caller. So the kernel may borrow what the caller has,
/// as a thread of [`std::thread::scope`] may, and each thread has the kernel itself, not a copy:
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
///
/// let (xs, sum) = ([1, 2, 3, 4], AtomicU64::new(0));
/// kernite_cpu::launch(kernite_cpu::Grid::new(2), |place| {
///     // Thread 0 has the first half, and thread 1 the other.
///     let half = xs.chunks(2).nth(place.thread() as usize).unwrap_or_default();
///     sum.fetch_add(half.iter().sum(), Relaxed);
/// })?;
/// assert_eq!(sum.into_inner(), 10);
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// rustc refuses a kernel that has what one thread alone may:
///
/// ```compile_fail,E0277
/// let count = std::cell::Cell::new(0);
/// kernite_cpu::launch(kernite_cpu::Grid::new(1), |_| count.set(1))?;
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// The caller's thread is the first; the
/// others are threads kept from the caller's launches before, and those the grid needs that
/// none has started are started now, with the stack Rust gives a thread, 2 MB unless
/// `RUST_MIN_STACK` says otherwise. Each is the same thread of the grid in every launch, and
/// named by it: `grid thread 3` is the fourth. None runs the kernel until all exist and are
/// where the grid places them, so that one that cannot start, or move, leaves none waiting for
/// it at `grid.sync()`: the launch is an error then, as it is for a grid of no threads, or of
/// more than [`most`], or a placed one that gives a thread a CPU the caller's thread may not run
/// on, or two threads the same, for which no kernel runs and no thread moves.
///
/// A grid made by [`Grid::new`] leaves its threads to the system, on the CPUs the caller's thread
/// could run on, whatever the launches before it did: it puts the caller's thread back there, and
/// every kept thread a placed launch placed. A grid made by [`Grid::on`] has each thread on its
/// CPU, and the caller's thread stays on `cpus[0]` when the launch ends, as the kept threads stay
/// where they are placed, until a launch from it places it elsewhere, or places none. A thread
/// the caller starts meanwhile starts on that one CPU, as a thread starts on the CPUs of its
/// creator. If the program moves the caller's thread itself in between, kernite does not know:
/// the next launch that places it on the CPU kernite left it on does not move it. A launch moves
/// a thread only when it is not where the launch puts it, with one call to the system for each,
/// and makes none when none moves; the first that places the caller's thread, and the first after
/// one that placed none, also asks which CPUs the thread may run on, once.
///
/// A kept thread waits for the next launch spinning for the grid's [`Grid::spin`], [`SPIN`] if it
/// says none, and the caller waits for each of the others to end spinning for as long.
///
/// A thread bound to one CPU cannot run while another spins there, and a spin that no launch ends
/// lasts as long as its grid said. So a launch that moves threads first ends the spin of each kept
/// thread on a CPU a thread moves to, and of each the system places, which may spin on any,
/// however long it was to last: it sleeps until a launch uses it, and the launch does not wait for
/// the spin. A launch that moves none ends no spin. A thread that a launch starts sleeps until all
/// are where the launch puts them, so that none spins on the caller's CPU, where the caller has to
/// run to start the next.
///
/// Launches from threads at once run at once, each on threads of its own. A thread of the grid
/// that panics ends the launch, when all have, with that panic in the caller, the first thread's
/// if more than one panic; the threads are kept as they are.
pub fn launch(grid: Grid<'_>, kernel: impl Fn(&Place) + Sync) -> Result<(), Error> {
    on_team(grid, &kernel, None)
}

/// Runs `kernel` once for each block from 0 to `blocks`, on the threads of `grid`, and returns
/// once the last block has ended, everything they wrote seen by the caller. Each thread, the
/// caller's the first, takes the next block when it ends one, so a thread that is late holds
/// nothing back: the system may have put it aside for another process, and the others take its
/// blocks. A launch of one block or of none wakes no thread, and one of `n` wakes `n - 1` at most.
/// The launch takes itself back from the threads that have not come when no block is left: they
/// have nothing of it, and the caller drops the kernel.
///
/// The kernel may borrow what the caller has, as a kernel of [`launch`] may:
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
///
/// let (xs, sum) = ([1, 2, 3, 4, 5], AtomicU64::new(0));
/// kernite_cpu::launch_blocks(kernite_cpu::Grid::new(1), 5, |block| {
///     sum.fetch_add(xs.get(block as usize).copied().unwrap_or_default(), Relaxed);
/// })?;
/// assert_eq!(sum.into_inner(), 15);
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// No block waits for another: the kernel is given the index of its block, and no [`Place`], whose
/// barrier a `grid.sync()` waits at, and a block that waits for one taken later waits for ever, if
/// every thread is in one. A closure that takes the index runs, and one that takes a place does not
/// compile, as these two show, which differ in that alone:
///
/// ```
/// kernite_cpu::launch_blocks(kernite_cpu::Grid::new(1), 4, |block: u64| _ = block)?;
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// ```compile_fail,E0631
/// kernite_cpu::launch_blocks(kernite_cpu::Grid::new(1), 4, |block: &kernite_cpu::Place| _ = block)?;
/// # Ok::<(), kernite_cpu::Error>(())
/// ```
///
/// A block that panics ends the launch, once every block taken has ended, as a panic in the caller
/// with the payload it was given, the first if more than one panicked; no block is taken after it.
/// The threads run the next launch as before.
///
/// The grid is as [`launch`] says: the same errors, in the same words, and no block runs when
/// there is one. The kept threads, their CPUs and their spin are as [`launch`] leaves them, and a
/// launch of blocks and a launch of threads each can follow the other on the same kept threads. A
/// thread that the launch wakes and takes itself back from waits for the next launch anew, spinning
/// as after the last it ran. A launch has `u64::MAX / 2` blocks at most, and says so if it has more.
pub fn launch_blocks(grid: Grid<'_>, blocks: u64, kernel: impl Fn(u64) + Sync) -> Result<(), Error> {
    if blocks > MOST_BLOCKS {
        let message = format!("a launch has {MOST_BLOCKS} blocks at most, and this has {blocks}");
        return Err(Error { message });
    }
    // The next block to take, which each try counts, and a thread that finds none tries no more:
    // it is `blocks` or more when no block is left. And the first panic of a block.
    let (next, panicked) = (AtomicU64::new(0), Mutex::new(None));
    let take = |_: &Place| {
        loop {
            let block = next.fetch_add(1, Relaxed);
            if block >= blocks {
                return;
            }
            if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| kernel(block))) {
                panicked.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(payload);
                next.fetch_max(blocks, Relaxed);
            }
        }
    };
    // The caller takes a block too.
    let others = usize::try_from(blocks.saturating_sub(1)).unwrap_or(usize::MAX);
    on_team(grid, &take, Some(others))?;
    match panicked.into_inner().unwrap_or_else(PoisonError::into_inner) {
        None => Ok(()),
        Some(payload) => panic::resume_unwind(payload),
    }
}

/// How many blocks a launch has at most: half of what a count holds, so that the count of the tries to
/// take a block has room for the last try of each thread, which finds none.
const MOST_BLOCKS: u64 = u64::MAX / 2;

/// Puts the grid's threads where it says, starts those it needs that none has, and runs `kernel` on
/// each, given its place, the caller's the first. A thread of the grid that is gone, which no panic
/// of a kernel's makes it, is an error, and a team that has one is no more: the next launch starts
/// another. If `others` says a number, the launch is left for so many of the kept threads at most,
/// and it takes itself back from those that have not come when the caller's has run the kernel.
fn on_team(grid: Grid<'_>, kernel: &(dyn Fn(&Place) + Sync), others: Option<usize>) -> Result<(), Error> {
    let most = most()?;
    let threads = grid.threads;
    if threads == 0 {
        return Err(Error { message: "a grid has one thread at least, and this has none".into() });
    }
    if threads > most {
        let message = format!(
            "the grid has {threads} threads, and the process runs {most} at once: the CPUs the caller's thread may run \
             on, or fewer where a cgroup limits the process to fewer"
        );
        return Err(Error { message });
    }
    let id = LAUNCHES.get() + 1;
    LAUNCHES.set(id);
    let mut team = KEPT.take();
    let ready = CALLER.with_borrow_mut(|caller| match grid.cpus {
        Some(on) => put_on(&mut team, caller, on, id),
        None => put_anywhere(&mut team, caller, threads - 1),
    });
    let barrier = Barrier::default();
    let launch = post::Launch { kernel, threads: threads as u64, barrier: &barrier, spin: grid.spin };
    let ran = ready.and_then(|()| {
        if team.iter().take(threads - 1).any(|worker| worker.thread.is_finished()) {
            team.clear();
            return Err(Error { message: "a thread of the grid ended before its launch did".into() });
        }
        let most = others.unwrap_or(threads).min(threads - 1);
        Ok(post::run(team.get_mut(..most).unwrap_or_default(), id, launch, others.is_some()))
    });
    KEPT.set(team);
    match ran? {
        Ok(()) => Ok(()),
        Err(payload) => panic::resume_unwind(payload),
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
/// cannot run while another spins there, and a spin that no launch ends lasts as long as its grid said. A launch that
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
        let started = Worker::start(t as u64, on.and_then(|on| on.first().copied()));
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
    fn start(t: u64, at: Option<usize>) -> io::Result<Worker> {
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
    /// at index `i` as thread `i + 1` of each grid. They end with this thread.
    static KEPT: RefCell<Vec<Worker>> = const { RefCell::new(Vec::new()) };
    /// Where a placed launch from this thread has put it, if no launch has let it go since.
    static CALLER: RefCell<Option<Placed>> = const { RefCell::new(None) };
    /// How many launches this thread has made, a launch of blocks as one of threads: the number of the last, which
    /// each launch has.
    static LAUNCHES: Cell<u64> = const { Cell::new(0) };
}

/// What a kept thread does as thread `t`, until its `Worker` is dropped: runs its part of each launch left at its post.
fn serve(t: u64, mut post: post::Kept) {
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
    use std::sync::atomic::{
        AtomicBool, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
    };
    use std::sync::{Arc, Mutex, PoisonError, mpsc};
    use std::thread;
    use std::time::Duration;

    use super::{Barrier, Cpus, Grid, Place, Worker, checked, cpus, launch, launch_blocks, most, post, put_on, rest};
    use crate::waits::{HANG, Result, asleep, me, until};

    #[test]
    fn each_thread_runs_the_kernel_once_given_its_place() -> Result {
        for threads in 1..=most()?.min(4) {
            let seen = Arc::new(Mutex::new(vec![]));
            let into = Arc::clone(&seen);
            launch(Grid::new(threads), move |place| {
                into.lock().unwrap_or_else(PoisonError::into_inner).push((place.thread(), place.threads()))
            })?;
            let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner).clone();
            seen.sort();
            let want: Vec<(u64, u64)> = (0..threads as u64).map(|t| (t, threads as u64)).collect();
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
            launch(Grid::new(threads), move |place| {
                into.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((place.thread(), thread::current().name().map(String::from)));
            })?;
            let mut named = named.lock().unwrap_or_else(PoisonError::into_inner).clone();
            named.sort();
            let want: Vec<(u64, Option<String>)> = (0..threads as u64)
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
        launch(Grid::new(threads), move |place| {
            let waited = match place.thread() {
                0 => Ok(()),
                _ => until("the caller asleep", || asleep(&task)).map_err(|e| e.to_string()),
            };
            into.lock().unwrap_or_else(PoisonError::into_inner).push((
                place.thread(),
                thread::current().id() == caller,
                waited,
            ));
        })?;
        let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner).clone();
        ran.sort();
        let want: Vec<(u64, bool, Result<(), String>)> = (0..threads as u64).map(|t| (t, t == 0, Ok(()))).collect();
        assert_eq!(ran, want);
        Ok(())
    }

    #[test]
    fn a_grid_has_one_thread_to_as_many_as_the_process_runs_at_once() -> Result {
        let most = most()?;
        let never = |_: &Place| {};
        assert_eq!(
            launch(Grid::new(0), never).err().ok_or("launch gave Ok")?.message,
            "a grid has one thread at least, and this has none"
        );
        assert_eq!(
            launch(Grid::new(most + 1), never).err().ok_or("launch gave Ok")?.message,
            format!(
                "the grid has {} threads, and the process runs {most} at once: the CPUs the caller's thread may run \
                 on, or fewer where a cgroup limits the process to fewer",
                most + 1
            )
        );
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
                launch(Grid::new(threads), move |_| {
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
        let last = threads as u64 - 1;
        // `resume_unwind` panics without the message a hook would print.
        let launched = panic::catch_unwind(|| {
            launch(Grid::new(threads), move |place| {
                if place.thread() == last {
                    panic::resume_unwind(Box::new("the last thread panics"));
                }
            })
        });
        let payload = launched.err().ok_or("launched gave Ok")?;
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"the last thread panics"));
        let ran = Arc::new(Mutex::new(vec![]));
        let into = Arc::clone(&ran);
        launch(Grid::new(threads), move |place| {
            into.lock().unwrap_or_else(PoisonError::into_inner).push(place.thread())
        })?;
        let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner).clone();
        ran.sort();
        assert_eq!(ran, (0..threads as u64).collect::<Vec<_>>());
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
            launch(Grid::new(3), |place| match place.thread() {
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
                launch(Grid::new(threads), |place| {
                    if let Some(seen) = seen.get(place.thread() as usize) {
                        seen.store(round * ten.len() as u64 + place.thread(), Relaxed);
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
            launch(Grid::new(2), |place| {
                if place.thread() == 0 {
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
                launch(Grid::new(threads).spin(Duration::ZERO), |_| _ = ran.fetch_add(1, Relaxed))?;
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
        super::KEPT.set(vec![worker]);
        let (ran, places) = (AtomicU64::new(0), Mutex::new(vec![]));
        launch(Grid::new(2), |place| {
            ran.fetch_add(1, Relaxed);
            places.lock().unwrap_or_else(PoisonError::into_inner).push(place.thread());
        })?;
        let mut places = places.into_inner().unwrap_or_else(PoisonError::into_inner);
        places.sort();
        assert_eq!((ran.into_inner(), places), (2, vec![0, 70]));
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
        super::KEPT.set(team);
        let ran = AtomicU64::new(0);
        super::launch(Grid::new(1), |_| ())?;
        let refused = launch(&ran).err().ok_or("launch gave Ok")?;
        assert_eq!(refused.message, "a thread of the grid ended before its launch did");
        assert_eq!(ran.load(Relaxed), 0);
        launch(&ran)?;
        assert_eq!(ran.load(Relaxed), 2);
        Ok(())
    }

    #[test]
    fn a_thread_that_is_gone_ends_the_launch_in_an_error_and_the_next_launch_starts_afresh() -> Result {
        gone(|ran| launch(Grid::new(2), |_| _ = ran.fetch_add(1, Relaxed)))
    }

    #[test]
    fn a_thread_that_is_gone_ends_a_launch_of_blocks_in_an_error_and_the_next_launch_starts_afresh() -> Result {
        gone(|ran| launch_blocks(Grid::new(2), 2, |_| _ = ran.fetch_add(1, Relaxed)))
    }

    /// Runs `test` on a thread of its own, where it makes the kept threads it needs by hand, and says `waited` if it
    /// does not end in `HANG`, as in a hang: a launch that waits for a thread that never comes fails the test, and does
    /// not hang it. The thread it leaves behind ends with the process.
    fn within<T: Send + 'static>(waited: &str, test: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
        let (said, heard) = mpsc::channel();
        thread::spawn(move || _ = said.send(test()));
        heard.recv_timeout(HANG).map_err(|_| format!("{waited}: not in {HANG:?}, a hang"))?
    }

    /// A kept thread that never comes holds a launch of blocks back by nothing: the caller runs each block, once, and
    /// takes back what it left for the thread, which finds nothing after.
    #[test]
    fn a_thread_that_never_comes_holds_a_launch_of_blocks_back_by_nothing() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let (mut seen, caller, left) = within("a launch of blocks waited for a thread that never comes", || {
            let (team, held) = fakes(1);
            super::KEPT.set(team);
            let seen = Mutex::new(vec![]);
            let was_left = AtomicBool::new(false);
            launch_blocks(Grid::new(2), 100, |block| {
                was_left.fetch_or(held.iter().all(|(kept, _)| kept.has_one()), Relaxed);
                seen.lock().unwrap_or_else(PoisonError::into_inner).push((block, thread::current().id()));
            })?;
            let is_left = held.into_iter().any(|(mut kept, _)| kept.has_one() || kept.run(1).is_some());
            let seen = seen.into_inner().unwrap_or_else(PoisonError::into_inner);
            Ok((seen, thread::current().id(), (was_left.into_inner(), is_left)))
        })?;
        seen.sort_by_key(|&(block, _)| block);
        assert_eq!(seen.iter().map(|&(block, _)| block).collect::<Vec<_>>(), (0..100).collect::<Vec<_>>());
        assert!(seen.iter().all(|&(_, runner)| runner == caller), "a block ran on a thread that never came");
        assert_eq!(left, (true, false), "whether the launch was left for the thread while it ran, and after");
        Ok(())
    }

    /// A launch of blocks is left for a thread for each block but the caller's, and for no more: none for 0 blocks or
    /// 1, one for 2, two for 3, and two for any count above, of the three threads the grid has besides the caller's.
    #[test]
    fn a_launch_of_blocks_wakes_a_thread_for_each_block_but_the_callers_at_most() -> Result {
        if most()? < 3 {
            eprintln!("the process runs fewer than 3 threads at once: skipped");
            return Ok(());
        }
        for (blocks, woken) in [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (100, 2)] {
            let (team, held) = fakes(2);
            super::KEPT.set(team);
            let most_left = AtomicUsize::new(0);
            launch_blocks(Grid::new(3), blocks, |_| {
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
        let (team, mut held) = fakes(1);
        super::KEPT.set(team);
        let (mut kept, _alive) = held.pop().ok_or("pop gave None")?;
        let (task, caller) = (me()?, thread::current().id());
        let (open, gate) = mpsc::channel();
        let late = thread::spawn(move || {
            let _ = gate.recv();
            kept.run(1)
        });
        let (began, seen) = (AtomicBool::new(false), Mutex::new(vec![]));
        launch_blocks(Grid::new(2), 100, |block| {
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

    /// A launch of blocks drops its kernel in the caller, before it returns, whoever ran its blocks.
    #[test]
    fn a_launch_of_blocks_drops_its_kernel_in_the_caller_before_it_returns() -> Result {
        /// Says which thread dropped it.
        struct Guard(mpsc::Sender<thread::ThreadId>);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = self.0.send(thread::current().id());
            }
        }
        let (dropped, said) = mpsc::channel();
        for threads in 1..=most()?.min(3) {
            let guard = Guard(dropped.clone());
            launch_blocks(Grid::new(threads), 100, move |_| _ = &guard)?;
            assert_eq!(said.try_recv(), Ok(thread::current().id()), "the thread that dropped the kernel");
        }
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

    /// A kept thread that a launch of blocks wakes, and that comes when that has ended, waits for the next anew,
    /// spinning as after the launch it ran last, for the next to find it awake. The thread is the test's, whose first
    /// wait puts it to sleep, as it has run none, and ends when it is woken, with nothing to run. The launch that comes
    /// meanwhile does not wake it, as its `Worker` has the handle of another thread, and the test does, once the launch
    /// has ended.
    #[test]
    fn a_thread_that_comes_to_a_launch_of_blocks_too_late_waits_for_the_next_anew() -> Result {
        if most()? < 2 {
            eprintln!("the process runs one thread at once: skipped");
            return Ok(());
        }
        let late = within("a thread woken for nothing slept on", || {
            let (team, mut held) = fakes(1);
            super::KEPT.set(team);
            let (mut kept, _alive) = held.pop().ok_or("pop gave None")?;
            let (said, heard) = mpsc::channel();
            let late = thread::spawn(move || {
                _ = said.send(me().map_err(|e| e.to_string()));
                (kept.wait(), kept.run(1))
            });
            let task = heard.recv()??;
            until("the thread asleep", || asleep(&task))?;
            launch_blocks(Grid::new(2), 2, |_| {})?;
            late.thread().unpark();
            Ok(late.join().map_err(|_| "the thread panicked")?)
        })?;
        assert_eq!(late, (true, None), "whether the thread goes on, and the launch that it ran");
        Ok(())
    }

    /// The words of a place and of the barrier where kernite-x86 reads them, the barrier a cache
    /// line of its own.
    #[test]
    fn a_place_is_laid_out_as_a_kernel_reads_it() {
        assert_eq!((offset_of!(Place, thread), offset_of!(Place, threads), offset_of!(Place, barrier)), (0, 8, 16));
        assert_eq!(size_of::<Place>(), 24);
        assert_eq!((offset_of!(Barrier, arrived), offset_of!(Barrier, generation)), (0, 8));
        assert_eq!((size_of::<Barrier>(), align_of::<Barrier>()), (64, 64));
    }
}
