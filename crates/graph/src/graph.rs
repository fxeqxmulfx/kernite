//! A graph of calls: what is written of it, and its runs.

use std::cell::OnceCell;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::panic::{self, AssertUnwindSafe, Location};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use kernite_cpu::{Grid, SPIN};

use crate::cpu::{self, Cpu};
use crate::error::Error;
use crate::gpu::Gpu;
use crate::memory::{Access, Hosted, Mem, Memory, Outcome};
use crate::plan::{Plan, Written};
use crate::progress::{Failure, Progress, Timer, Timing};
use crate::queue::{self, Queue};

/// What a run says of a graph a call of which is at another graph's place.
const PLACE: &str = "the place is another graph's";

/// What it says where a call is given another graph's memory, and what the host is told that asks another graph for it.
const MEMORY: &str = "the memory is another graph's";

/// A place that a graph has to itself until it is dropped, which [`Graph::cpu`] and [`Graph::queue`] take: one that it
/// is given, or one that it is lent.
pub enum Own<'env, T> {
    /// The graph's, which drops it as it is dropped.
    Given(T),
    /// Lent to the graph, and free again once that is dropped.
    Lent(&'env mut T),
}

impl<T> Deref for Own<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Own::Given(place) => place,
            Own::Lent(place) => place,
        }
    }
}

impl<T> From<T> for Own<'_, T> {
    fn from(place: T) -> Self {
        Own::Given(place)
    }
}

impl<'env, T> From<&'env mut T> for Own<'env, T> {
    fn from(place: &'env mut T) -> Self {
        Own::Lent(place)
    }
}

/// A value of any type, to be dropped.
trait Erased {}

impl<T> Erased for T {}

/// What memory of a graph's is reached by, a `Vec` say, at an address that stays until this drops it.
struct Held<'env>(*mut (dyn Erased + 'env));

impl Drop for Held<'_> {
    fn drop(&mut self) {
        // SAFETY: the address is a box's that was let go for this alone. It is dropped once nothing reaches the memory:
        // with the graph, which drops it after the calls of each page; by `replace`, after it has dropped those and
        // once the one `Mem` of it, which it borrows, reaches the memory that takes its place; or by `hold`, before any
        // reached it.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

impl<'env> Held<'env> {
    /// Holds `memory` in a box, and gives where what it lends is, and how many elements it has.
    fn hold<M>(memory: M) -> Result<(Held<'env>, <M::Target as Memory>::Base, usize), Error>
    where
        M: DerefMut<Target: Memory> + 'env,
    {
        let memory = Box::into_raw(Box::new(memory));
        let held = Held(memory);
        // SAFETY: it is a box's, which `held` drops as it is dropped, and reaches here alone. So what it lends is lent
        // until then.
        let lent: &mut M::Target = unsafe { &mut *memory };
        let (base, len) = lent.base().map_err(Error::of)?;
        Ok((held, base, len))
    }
}

/// The calls of a place.
enum Calls<'env, Q: Queue> {
    /// At a CPU.
    Cpu(Own<'env, Cpu>, Vec<cpu::Call<'env>>),
    /// At a queue, with the mark of each that is waited for, once it has been made.
    Queue(Own<'env, Q>, Vec<queue::Call<'env>>, Vec<OnceCell<Q::Mark>>),
}

impl<'env, Q: Queue> Calls<'env, Q> {
    /// Takes the calls, which leaves the place with none.
    fn take(&mut self) -> Kept<'env, Q> {
        match self {
            Calls::Cpu(_, calls) => Kept::Cpu(std::mem::take(calls)),
            Calls::Queue(_, calls, marks) => Kept::Queue(std::mem::take(calls), std::mem::take(marks)),
        }
    }

    /// Puts back the calls that [`take`](Calls::take) took of this place, in the place of those it has.
    fn put(&mut self, kept: Kept<'env, Q>) {
        match (self, kept) {
            (Calls::Cpu(_, calls), Kept::Cpu(kept)) => *calls = kept,
            (Calls::Queue(_, calls, marks), Kept::Queue(kept, kept_marks)) => (*calls, *marks) = (kept, kept_marks),
            // A place's calls are of its kind.
            (Calls::Cpu(..), Kept::Queue(..)) | (Calls::Queue(..), Kept::Cpu(..)) => {}
        }
    }

    /// Whether the place has any.
    fn is_empty(&self) -> bool {
        match self {
            Calls::Cpu(_, calls) => calls.is_empty(),
            Calls::Queue(_, calls, _) => calls.is_empty(),
        }
    }
}

/// The calls of a place, apart from it.
enum Kept<'env, Q: Queue> {
    Cpu(Vec<cpu::Call<'env>>),
    Queue(Vec<queue::Call<'env>>, Vec<OnceCell<Q::Mark>>),
}

/// A page of a graph that it is not at, and what is written to it: its calls, of each place, as in the plan, and the
/// first that is refused.
struct Page<'env, Q: Queue> {
    number: usize,
    plan: Written,
    calls: Vec<Kept<'env, Q>>,
    refused: Option<(&'static Location<'static>, &'static str)>,
}

/// A graph of calls. Places and memory join it, calls are written to it, and it is run, as often as it is asked:
///
/// ```
/// use kernite_graph::{Cpu, Graph};
///
/// let mut g = Graph::new();
/// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
/// let mut x = g.memory(vec![1; 100])?;
/// cpu0.call(&mut g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 2));
/// for _ in 0..3 {
///     g.run()?;
/// }
/// assert_eq!(x.host(&g)?.iter().sum::<i32>(), 800);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// The places and the memory of its calls are its own until it is dropped, those that it is given and those that it is
/// lent for `'env`, which what its calls have borrowed outlasts as well. One of `'static` borrows nothing, so a struct
/// has it, beside its places and its memory, and is moved as any value is:
///
/// ```
/// use kernite_graph::{Cpu, CpuPlace, Error, Graph, Mem};
///
/// /// Adds up what it is given.
/// struct Sum {
///     g: Graph<'static>,
///     x: Mem<[u64]>,
///     sum: Mem<[u64]>,
/// }
///
/// impl Sum {
///     fn new(cpu: Cpu, len: usize) -> Result<Sum, Error> {
///         let mut g = Graph::new();
///         let cpu: CpuPlace = g.cpu(cpu);
///         let (x, mut sum) = (g.memory(vec![0; len])?, g.memory(vec![0])?);
///         cpu.call(&mut g, (x.part(..), sum.part_mut(..)), |(x, sum)| sum[0] = x.iter().sum());
///         Ok(Sum { g, x, sum })
///     }
///
///     fn of(&mut self, x: &[u64]) -> Result<u64, Error> {
///         self.x.host_mut(&self.g)?.copy_from_slice(x);
///         self.g.run()?;
///         Ok(self.sum.host(&self.g)?[0])
///     }
/// }
///
/// let mut sum = Sum::new(Cpu::on(&kernite_cpu::cpus()?[..1])?, 3)?;
/// assert_eq!(sum.of(&[1, 2, 3])? + sum.of(&[4, 5, 6])?, 21);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// A place and memory are of their graph alone. A call at another graph's place, or of another's memory, is an error of
/// each run of the graph that it was written to:
///
/// ```
/// # use kernite_graph::{Cpu, Graph};
/// # let cpus = kernite_cpu::cpus()?;
/// let (mut g, mut other) = (Graph::new(), Graph::new());
/// let (cpu0, x) = (g.cpu(Cpu::on(&cpus[..1])?), other.memory(vec![1; 100])?);
/// cpu0.call(&mut g, x.part(..), |x| println!("{x:?}"));
/// let error = g.run().expect_err("a call of another graph's memory");
/// assert!(error.to_string().ends_with(": the memory is another graph's"), "{error}");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Graph<'env, Q: Queue = Gpu> {
    /// What no other graph of the process has.
    id: u64,
    plan: Plan,
    /// The calls of each place, which are as many as the plan has there, and in their order.
    calls: Vec<Calls<'env, Q>>,
    /// The first call that is at another graph's place or of another's memory, and what a run says of it.
    refused: Option<(&'static Location<'static>, &'static str)>,
    /// The page that the plan, the calls and `refused` are of, and the others that have calls.
    page: usize,
    pages: Vec<Page<'env, Q>>,
    /// What the memory is reached by, dropped after the calls of each page.
    memory: Vec<Held<'env>>,
}

impl<'env> Graph<'env> {
    /// A graph with no calls.
    pub fn new() -> Graph<'env> {
        Graph::default()
    }
}

impl<Q: Queue> Default for Graph<'_, Q> {
    /// A graph with no calls, whose queues are of any type.
    fn default() -> Self {
        static GRAPHS: AtomicU64 = AtomicU64::new(0);
        let id = GRAPHS.fetch_add(1, Relaxed);
        Graph { id, plan: Plan::default(), calls: vec![], refused: None, page: 0, pages: vec![], memory: vec![] }
    }
}

impl<'env, Q: Queue> Graph<'env, Q> {
    /// Makes `cpu` a place of the graph, which has it to itself: a [`Cpu`], or a `&mut Cpu` that outlasts the graph.
    pub fn cpu(&mut self, cpu: impl Into<Own<'env, Cpu>>) -> CpuPlace {
        let (cpu, place) = (cpu.into(), self.plan.place(self.calls.len()));
        let made = CpuPlace { graph: self.id, place, cpus: cpu.cpus, spin: cpu.spin, name: "" };
        self.calls.push(Calls::Cpu(cpu, vec![]));
        made
    }

    /// Makes `queue`, a [`Gpu`], a place of the graph, which has it to itself: one, or a `&mut` to one that outlasts
    /// the graph.
    pub fn queue(&mut self, queue: impl Into<Own<'env, Q>>) -> QueuePlace<Q> {
        let queue = queue.into();
        let beside = |calls: &Calls<'env, Q>| matches!(calls, Calls::Queue(other, ..) if queue.is_beside(other));
        let device = self.calls.iter().position(beside).unwrap_or(self.calls.len());
        let place = self.plan.place(device);
        self.calls.push(Calls::Queue(queue, vec![], vec![]));
        QueuePlace { graph: self.id, place, name: "", of: PhantomData }
    }

    /// Makes what `memory` dereferences to memory of the graph, which its calls read and write: the elements of a
    /// `Vec`, or of a slice lent as `&mut x[..]`, a [`Buffer`](kernite_cuda::Buffer), or
    /// [`Unified`](kernite_cuda::Unified) memory of `'static`, in a `Box` or lent. The graph has it to itself, and the
    /// host between two runs, by [`Mem::host`]. For memory that a GPU and the host both reach, this waits for the work
    /// that the GPU was given before, as [`Unified::host_mut`] does, and is an error if that failed.
    ///
    /// rustc keeps the host from memory that is lent until the graph is dropped:
    ///
    /// ```compile_fail,E0506
    /// # use kernite_graph::{Error, Graph};
    /// let mut x = [0.0; 4];
    /// let mut g = Graph::new();
    /// let a = g.memory(&mut x[..])?;
    /// x[0] = 1.0;
    /// g.run()?;
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// What no call writes need not be the graph's: a call's closure has a reference to it, and `calls!` takes one as a
    /// value.
    ///
    /// [`Unified::host_mut`]: kernite_cuda::Unified::host_mut
    pub fn memory<M>(&mut self, memory: M) -> Result<Mem<M::Target>, Error>
    where
        M: DerefMut<Target: Memory> + 'env,
    {
        let (held, base, len) = Held::hold(memory)?;
        // The graph holds memory number `n` at `self.memory[n]`.
        self.memory.push(held);
        Ok(Mem { graph: self.id, number: self.plan.memory(), base, len })
    }

    /// Makes what `memory` dereferences to the graph's memory in the place of what `x` was, which it drops, and `x` is
    /// of it from then: a buffer of another length, say. It drops the calls of each page first, as
    /// [`clear_pages`](Graph::clear_pages) does, which may have been lent what `x` was. Memory that
    /// [`memory`](Graph::memory) does not take, and another graph's, are errors, which leave the graph and `x` as they
    /// were:
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
    /// let mut x = g.memory(vec![1; 4])?;
    /// cpu0.call(&mut g, x.part_mut(..), |x| x.fill(2));
    /// g.replace(&mut x, vec![1; 8])?;
    /// g.run()?;
    /// assert_eq!(x.host(&g)?, [1; 8]);
    /// cpu0.call(&mut g, x.part_mut(4..), |x| x.fill(3));
    /// g.run()?;
    /// assert_eq!(x.host(&g)?, [1, 1, 1, 1, 3, 3, 3, 3]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn replace<M>(&mut self, x: &mut Mem<M::Target>, memory: M) -> Result<(), Error>
    where
        M: DerefMut<Target: Memory> + 'env,
    {
        if x.graph != self.id {
            return Err(Error::of(MEMORY));
        }
        let (held, base, len) = Held::hold(memory)?;
        let old = self.memory.get_mut(x.number).ok_or_else(|| Error::of(MEMORY))?;
        let old = std::mem::replace(old, held);
        self.clear_pages();
        (x.base, x.len) = (base, len);
        // No call reaches what `x` was, and the host reached it by `x` alone, which is borrowed and reaches the new.
        drop(old);
        Ok(())
    }

    /// Drops the calls written so far to the page the graph is at, and with them what they have borrowed. The places
    /// and the memory stay the graph's, and the memory is as the calls have left it, for others to be written: those
    /// that load what the graph works on, say, each at the place that it is near, are run once, and then come those
    /// that work on it.
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
    /// let mut x = g.memory(vec![0; 100])?;
    /// cpu0.call(&mut g, x.part_mut(..), |x| x.fill(1));
    /// g.run()?;
    /// g.clear();
    /// cpu0.call(&mut g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 2));
    /// g.run()?;
    /// g.run()?;
    /// assert_eq!(x.host(&g)?, [4; 100]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn clear(&mut self) {
        self.plan.clear();
        self.refused = None;
        for calls in &mut self.calls {
            match calls {
                Calls::Cpu(_, calls) => calls.clear(),
                Calls::Queue(_, calls, marks) => {
                    calls.clear();
                    marks.clear();
                }
            }
        }
    }

    /// Drops the calls of each page, as [`clear`](Graph::clear) drops those of the page the graph is at.
    pub fn clear_pages(&mut self) {
        self.pages.clear();
        self.clear();
    }

    /// Turns to page `page` of the graph's calls, and gives whether it has any. A graph keeps the calls written to each
    /// page apart, and is at one at a time, page 0 at first: calls written are written to it, a run makes those alone,
    /// and [`clear`](Graph::clear) drops those alone. So a program that runs calls of a few kinds, a step of each
    /// count of tokens say, writes each once, and turns to its page to run it again:
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
    /// let mut x = g.memory(vec![1; 4])?;
    /// for _ in 0..3 {
    ///     for (page, by) in [(1, 2), (2, 3)] {
    ///         if !g.turn(page) {
    ///             cpu0.call(&mut g, x.part_mut(..), move |x| x.iter_mut().for_each(|x| *x *= by));
    ///         }
    ///         g.run()?;
    ///     }
    /// }
    /// assert_eq!(x.host(&g)?, [216; 4]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A call of another graph's memory makes each run of its page fail, as it makes each run of a graph of one page.
    /// [`replace`](Graph::replace) and [`clear_pages`](Graph::clear_pages) drop the calls of each page.
    pub fn turn(&mut self, page: usize) -> bool {
        if page != self.page {
            let written = self.written();
            let calls = self.calls.iter_mut().map(Calls::take).collect();
            let left = Page { number: self.page, plan: self.plan.take(), calls, refused: self.refused.take() };
            if let Some(at) = self.pages.iter().position(|kept| kept.number == page) {
                let found = self.pages.swap_remove(at);
                self.plan.put(found.plan);
                self.calls.iter_mut().zip(found.calls).for_each(|(calls, kept)| calls.put(kept));
                self.refused = found.refused;
            }
            if written {
                self.pages.push(left);
            }
            self.page = page;
        }
        self.written()
    }

    /// Whether the page the graph is at has calls, or a call refused.
    fn written(&self) -> bool {
        self.refused.is_some() || self.calls.iter().any(|calls| !calls.is_empty())
    }

    /// The call written at `at` is at another graph's place, or of another's memory, as `why` says.
    fn refuse(&mut self, at: &'static Location<'static>, why: &'static str) {
        self.refused.get_or_insert((at, why));
    }

    /// Runs the calls written so far, each at its place, and returns once the last has ended. They leave what they
    /// leave made one after another, in the order they were written: a call waits for each call before it that writes
    /// what it reads or writes, or reads what it writes, and for the calls before it at its own place. It waits for no
    /// other, so calls at two places that need not wait run at once. A run begins with the first call, which finds what
    /// the run before it left, and what the host wrote between the two.
    ///
    /// A call that returns an error ends the run: no call begins after that, those that have begun run to their end,
    /// and the error says where the call was written, `the call at src/main.rs:20:9: ..`. A call that panics ends it
    /// too, and the panic goes on in this thread. The graph can be run again after either, from its first call.
    ///
    /// The calls at a [`Gpu`] are made on this thread. While a call at a CPU waits for one of them, this thread asks
    /// the GPU again and again whether it has ended, as a GPU wakes no thread, so it needs a CPU that no place has, the
    /// other hyperthread of a place's core say.
    pub fn run(&mut self) -> Result<(), Error> {
        self.make(&Arc::new(Progress::new(self.calls.len(), false)))
    }

    /// Runs the calls as [`run`](Graph::run) does, and gives when each began and ended, those that began first first.
    /// So a program sees what takes its time, and which calls the others wait for:
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
    /// let mut x = g.memory(vec![1; 100])?;
    /// cpu0.named("double").call(&mut g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 2));
    /// cpu0.named("sort").call(&mut g, x.part_mut(..), |x| x.sort());
    /// let timings = g.run_timed()?;
    /// for timing in &timings {
    ///     println!("{}: {:?} after {:?}", timing.name, timing.ended - timing.began, timing.began);
    /// }
    /// assert_eq!(timings.iter().map(|timing| timing.name).collect::<Vec<_>>(), ["double", "sort"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A call at a [`Gpu`] began when it was made, though the GPU may begin its work later, and had ended when this
    /// thread saw that its work had. So the GPU marks the end of each, where in a [`run`](Graph::run) it marks the end
    /// of those that another waits for.
    pub fn run_timed(&mut self) -> Result<Vec<Timing>, Error> {
        let progress = Arc::new(Progress::new(self.calls.len(), true));
        self.make(&progress)?;
        Ok(progress.timer().map(Timer::timings).unwrap_or_default())
    }

    /// Makes the calls of a run, which `progress` is of.
    fn make(&mut self, progress: &Arc<Progress>) -> Result<(), Error> {
        if let Some((at, why)) = self.refused {
            return Err(Error::at(at, why.into()));
        }
        let spins = self.calls.iter().filter_map(|calls| match calls {
            Calls::Cpu(cpu, _) => Some(cpu.spin),
            Calls::Queue(..) => None,
        });
        let spin = spins.max().unwrap_or(SPIN);
        let made = panic::catch_unwind(AssertUnwindSafe(|| {
            let (mut lanes, mut queued) = (vec![], vec![]);
            for (place, calls) in self.calls.iter_mut().enumerate() {
                let steps = self.plan.steps(place);
                match calls {
                    Calls::Cpu(_, calls) if calls.is_empty() => {}
                    Calls::Cpu(cpu, calls) => {
                        // SAFETY: each call of the graph's has a step. Both are the graph's, which this has borrowed,
                        // and what the calls have borrowed outlasts it. Nothing here reaches the calls until
                        // `wait_for_all` has seen `running` dropped, which comes next, as no panic gets out of here.
                        let lane = unsafe { cpu::Lane::new(place, steps, calls, cpu.spin, progress.enter()) };
                        cpu.give(lane);
                    }
                    Calls::Queue(queue, calls, marks) => {
                        lanes.push(queue::Lane::new(place, &**queue, steps, marks));
                        queued.push(calls.iter_mut());
                    }
                }
            }
            queue::drive(&lanes, &mut queued, progress, spin);
        }));
        if let Err(panicked) = made {
            progress.stop(Failure::Panic(panicked));
        }
        progress.wait_for_all(spin);
        for calls in &self.calls {
            if let Calls::Queue(queue, ..) = calls
                && let Err(why) = queue.sync()
            {
                progress.stop(Failure::Error(Error::of(why)));
            }
        }
        match progress.failure() {
            None => Ok(()),
            Some(Failure::Error(error)) => Err(error),
            Some(Failure::Panic(panicked)) => panic::resume_unwind(panicked),
        }
    }
}

impl<M: Hosted + ?Sized> Mem<M> {
    /// The host's slice of it, between two runs of its graph, which is `graph`: what the calls have left. It borrows
    /// the graph, so rustc refuses a run, and a call written, while the host has it:
    ///
    /// ```compile_fail,E0502
    /// # use kernite_graph::{Error, Graph};
    /// let mut g = Graph::new();
    /// let x = g.memory(vec![1; 4])?;
    /// let of_x = x.host(&g)?;
    /// g.run()?;
    /// println!("{of_x:?}");
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// Another graph's memory is an error: `the memory is another graph's`.
    pub fn host<'a, Q: Queue>(&'a self, graph: &'a Graph<'_, Q>) -> Result<&'a [M::Element], Error> {
        self.check(graph)?;
        // SAFETY: the memory is there, as the graph has it to itself. Its calls reach it in a run alone, which would
        // borrow the graph mutably, and it is borrowed for `'a`, as this is, by which alone the host writes it.
        Ok(unsafe { M::slice(self.base).all() })
    }

    /// The host's slice of it to write, between two runs of its graph, which is `graph`: what the calls have left, and
    /// what those of the next run find.
    pub fn host_mut<'a, Q: Queue>(&'a mut self, graph: &'a Graph<'_, Q>) -> Result<&'a mut [M::Element], Error> {
        self.check(graph)?;
        // SAFETY: as in `host`, and this is borrowed mutably, so the host has no other slice of the memory.
        Ok(unsafe { M::slice(self.base).all_mut() })
    }

    /// Whether it is memory of `graph`.
    fn check<Q: Queue>(&self, graph: &Graph<'_, Q>) -> Result<(), Error> {
        match self.graph == graph.id {
            true => Ok(()),
            false => Err(Error::of(MEMORY)),
        }
    }
}

/// A [`Cpu`] as a place of a graph.
#[derive(Clone, Copy)]
pub struct CpuPlace {
    graph: u64,
    place: usize,
    cpus: &'static [usize],
    spin: Duration,
    name: &'static str,
}

impl CpuPlace {
    /// `blocks` blocks of `threads` threads on the place's CPUs, a thread of the grid on each, with the place's spin,
    /// for a call there to launch a kernel on:
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    ///
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// /// How many threads have run the kernel.
    /// static RAN: AtomicUsize = AtomicUsize::new(0);
    ///
    /// let cpus = kernite_cpu::cpus()?;
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&cpus)?);
    /// cpu0.call(&mut g, (), move |()| kernite_cpu::launch(cpu0.grid(100, 1), |_| _ = RAN.fetch_add(1, Relaxed)));
    /// g.run()?;
    /// assert_eq!(RAN.load(Relaxed), 100);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn grid(self, blocks: usize, threads: usize) -> Grid<'static> {
        Grid::new(blocks, threads).on(self.cpus).spin(self.spin)
    }

    /// The place, with `name` as that of the calls written at it, by which a [timed run](Graph::run_timed) lists them.
    /// `calls!` names a call by the function that it is of.
    pub fn named(self, name: &'static str) -> CpuPlace {
        CpuPlace { name, ..self }
    }

    /// Writes a call at this place, after the calls written before. Each run makes it on the place's thread, once the
    /// calls have ended that it waits for, and gives `call` the parts of memory that `access` says.
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&kernite_cpu::cpus()?[..1])?);
    /// let (mut x, mut sum) = (g.memory(vec![1.5; 8])?, g.memory(vec![0.0])?);
    /// cpu0.call(&mut g, x.part_mut(..4), |x| x.fill(0.5));
    /// cpu0.call(&mut g, (x.part(..), sum.part_mut(..)), |(x, sum)| sum[0] = x.iter().sum());
    /// g.run()?;
    /// assert_eq!(sum.host(&g)?, [8.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// The place's thread makes the call, so rustc refuses one that has what one thread alone may:
    ///
    /// ```compile_fail,E0277
    /// # use kernite_graph::{Cpu, Error, Graph};
    /// # fn f(cpu0: Cpu) -> Result<(), Error> {
    /// let count = std::cell::Cell::new(0);
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(cpu0);
    /// cpu0.call(&mut g, (), |()| count.set(1));
    /// g.run()
    /// # }
    /// ```
    #[track_caller]
    pub fn call<'env, Q: Queue, A, F, R>(self, graph: &mut Graph<'env, Q>, access: A, mut call: F)
    where
        A: Access<Cpu, Kept: Send>,
        F: for<'a> FnMut(A::Given<'a>) -> R + Send + 'env,
        R: Outcome,
    {
        let (at, mut uses) = (Location::caller(), vec![]);
        let Some(Calls::Cpu(cpu, calls)) = graph.calls.get_mut(self.place).filter(|_| self.graph == graph.id) else {
            return graph.refuse(at, PLACE);
        };
        let Some(kept) = access.keep(graph.id, cpu, &mut uses) else { return graph.refuse(at, MEMORY) };
        calls.push(Box::new(move || {
            // SAFETY: the memory is the graph's until that is dropped. A run makes the call once the calls have ended
            // that write what it reads or reach what it writes, and begins none such after it until it has ended. No
            // part that it writes overlaps another of its own, as each borrowed its memory.
            call(unsafe { A::give(&kept) }?).outcome()
        }));
        graph.plan.call(self.place, at, self.name, &uses);
    }
}

/// A queue, a [`Gpu`], as a place of a graph.
pub struct QueuePlace<Q: Queue = Gpu> {
    graph: u64,
    place: usize,
    name: &'static str,
    of: PhantomData<fn(&Q)>,
}

impl<Q: Queue> Clone for QueuePlace<Q> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: Queue> Copy for QueuePlace<Q> {}

impl<Q: Queue> QueuePlace<Q> {
    /// The place, with `name` as that of the calls written at it, as [`CpuPlace::named`] gives one.
    pub fn named(self, name: &'static str) -> QueuePlace<Q> {
        QueuePlace { name, ..self }
    }

    /// Writes a call at this place, after the calls written before. Each run makes it on the thread that runs the
    /// graph, and gives `call` the parts of memory that `access` says, and the work that `call` gives the GPU goes to
    /// this queue. The call has ended once that work has.
    ///
    /// Its work waits, on the GPU, for that of the calls at its own GPU which it waits for, and it is made before they
    /// have ended. It is made once the others that it waits for have.
    #[track_caller]
    pub fn call<'env, A, F, R>(self, graph: &mut Graph<'env, Q>, access: A, mut call: F)
    where
        A: Access<Q>,
        F: for<'a> FnMut(A::Given<'a>) -> R + 'env,
        R: Outcome,
    {
        let (at, mut uses) = (Location::caller(), vec![]);
        let of = graph.calls.get_mut(self.place).filter(|_| self.graph == graph.id);
        let Some(Calls::Queue(queue, calls, marks)) = of else { return graph.refuse(at, PLACE) };
        let Some(kept) = access.keep(graph.id, queue, &mut uses) else { return graph.refuse(at, MEMORY) };
        calls.push(Box::new(move || {
            // SAFETY: as in `CpuPlace::call`, where a call has ended once its work has. Of the calls at its own device
            // that it waits for, the work has ended before its own begins.
            call(unsafe { A::give(&kept) }?).outcome()
        }));
        marks.push(OnceCell::new());
        graph.plan.call(self.place, at, self.name, &uses);
    }
}
