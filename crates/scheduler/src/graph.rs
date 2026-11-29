//! A graph of calls: what is written of it, and its runs.

use std::cell::OnceCell;
use std::marker::PhantomData;
use std::panic::{self, AssertUnwindSafe, Location};
use std::sync::Arc;

use kernite_cpu::{Grid, SPIN};

use crate::cpu::{self, Cpu};
use crate::error::Error;
use crate::gpu::Gpu;
use crate::memory::{Access, Hosted, Mem, Memory, Of, Outcome};
use crate::plan::Plan;
use crate::progress::{Failure, Progress, Timer, Timing};
use crate::queue::{self, Queue};

/// The calls of a place.
enum Calls<'g, 'env, Q: Queue> {
    /// At a CPU.
    Cpu(&'env Cpu, Vec<cpu::Call<'g>>),
    /// At a queue, with the mark of each that is waited for, once it has been made.
    Queue(&'env Q, Vec<queue::Call<'g>>, Vec<OnceCell<Q::Mark>>),
}

/// A graph of calls, which [`graph`] gives to be written and run. It has the places and the memory of its calls to
/// itself for `'env`, as long as or longer than `'g`, for which its calls are there. What `'g` marks is of this graph
/// and of no other, for rustc knows no two graphs' to be one.
pub struct Graph<'g, 'env: 'g, Q: Queue = Gpu> {
    plan: Plan,
    /// The calls of each place, which are as many as the plan has there, and in their order.
    calls: Vec<Calls<'g, 'env, Q>>,
    of: Of<'g>,
}

/// Gives `write` a graph with no calls, and gives back what it returns. In `write`, places and memory join the graph,
/// its calls are written, and it is run, as often as `write` likes.
///
/// ```
/// use kernite_scheduler::{Cpu, graph};
///
/// let mut cpu0 = Cpu::on(&kernite_cpu::cpus()?[..1])?;
/// let mut x = vec![1; 100];
/// let sum = graph(|g| {
///     let cpu0 = g.cpu(&mut cpu0);
///     let mut x = g.memory(&mut x[..])?;
///     cpu0.call(g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 2));
///     for _ in 0..3 {
///         g.run()?;
///     }
///     Ok::<i32, kernite_scheduler::Error>(x.host(g).iter().sum())
/// })?;
/// assert_eq!(sum, 800);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// A place and memory are of their graph alone. rustc refuses one out of `write`, and one of another graph:
///
/// ```compile_fail,E0521
/// # use kernite_scheduler::{Cpu, graph};
/// # fn f(mut cpu0: Cpu) {
/// let mut kept = None;
/// graph(|g| kept = Some(g.cpu(&mut cpu0)));
/// # }
/// ```
///
/// ```compile_fail,E0521
/// # use kernite_scheduler::{Cpu, Error, graph};
/// # fn f(mut cpu0: Cpu, mut x: Vec<f32>) -> Result<(), Error> {
/// graph(|g| {
///     let x = g.memory(&mut x[..])?;
///     graph(|other| {
///         let cpu0 = other.cpu(&mut cpu0);
///         cpu0.call(other, x.part(..), |x| println!("{x:?}"));
///         other.run()
///     })
/// })
/// # }
/// ```
pub fn graph<'env, R>(write: impl for<'g> FnOnce(&mut Graph<'g, 'env>) -> R) -> R {
    graph_of(write)
}

/// Gives `write` a graph, as [`graph`] does, whose queues are of any type.
pub fn graph_of<'env, Q: Queue + 'env, R>(write: impl for<'g> FnOnce(&mut Graph<'g, 'env, Q>) -> R) -> R {
    write(&mut Graph { plan: Plan::default(), calls: vec![], of: PhantomData })
}

impl<'g, 'env, Q: Queue> Graph<'g, 'env, Q> {
    /// Makes `cpu` a place of the graph, which has it to itself.
    pub fn cpu(&mut self, cpu: &'env mut Cpu) -> CpuPlace<'g, 'env> {
        let place = self.plan.place(self.calls.len());
        self.calls.push(Calls::Cpu(cpu, vec![]));
        CpuPlace { place, cpu, of: PhantomData }
    }

    /// Makes `queue`, a [`Gpu`], a place of the graph, which has it to itself.
    pub fn queue(&mut self, queue: &'env mut Q) -> QueuePlace<'g, 'env, Q> {
        let beside = |calls: &Calls<'g, 'env, Q>| matches!(calls, Calls::Queue(other, ..) if queue.is_beside(other));
        let device = self.calls.iter().position(beside).unwrap_or(self.calls.len());
        let place = self.plan.place(device);
        self.calls.push(Calls::Queue(queue, vec![], vec![]));
        QueuePlace { place, queue, of: PhantomData }
    }

    /// Makes `memory` memory of the graph, which its calls read and write: a slice, `&mut x[..]` of a `Vec`, a
    /// [`Buffer`](kernite_cuda::Buffer), or [`Unified`](kernite_cuda::Unified) memory of `'static`. The graph has it to
    /// itself, and the host between two runs, by [`Mem::host`]. For memory that a GPU and the host both reach, this
    /// waits for the work that the GPU was given before, as [`Unified::host_mut`] does, and is an error if that failed.
    ///
    /// rustc keeps the host from it until the graph ends:
    ///
    /// ```compile_fail,E0506
    /// # use kernite_scheduler::{Error, graph};
    /// let mut x = [0.0; 4];
    /// graph(|g| {
    ///     let a = g.memory(&mut x[..])?;
    ///     x[0] = 1.0;
    ///     g.run()
    /// })?;
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// What no call writes need not be the graph's: a call's closure has a reference to it, and `calls!` takes one as a
    /// value.
    ///
    /// [`Unified::host_mut`]: kernite_cuda::Unified::host_mut
    pub fn memory<M: Memory + ?Sized>(&mut self, memory: &'env mut M) -> Result<Mem<'g, M>, Error> {
        let (base, len) = memory.base().map_err(Error::of)?;
        Ok(Mem { number: self.plan.memory(), base, len, of: PhantomData })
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
    /// use kernite_scheduler::{Cpu, graph};
    ///
    /// let mut cpu0 = Cpu::on(&kernite_cpu::cpus()?[..1])?;
    /// let mut x = vec![1; 100];
    /// graph(|g| {
    ///     let cpu0 = g.cpu(&mut cpu0);
    ///     let mut x = g.memory(&mut x[..])?;
    ///     cpu0.call(g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 2));
    ///     cpu0.call(g, x.part_mut(..), |x| x.sort());
    ///     for timing in g.run_timed()? {
    ///         println!("{}: {:?} after {:?}", timing.at, timing.ended - timing.began, timing.began);
    ///     }
    ///     Ok::<(), kernite_scheduler::Error>(())
    /// })?;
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
                        // and what the calls have borrowed is there for `'g`. Nothing here reaches the calls until
                        // `wait_for_all` has seen `running` dropped, which comes next, as no panic gets out of here.
                        let lane = unsafe { cpu::Lane::new(place, steps, calls, cpu.spin, progress.enter()) };
                        cpu.give(lane);
                    }
                    Calls::Queue(queue, calls, marks) => {
                        lanes.push(queue::Lane::new(place, *queue, steps, marks));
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

impl<'g, M: Hosted + ?Sized> Mem<'g, M> {
    /// The host's slice of it, between two runs of `graph`: what the calls have left. It borrows the graph, so rustc
    /// refuses a run, and a call written, while the host has it.
    pub fn host<'a, Q: Queue>(&'a self, graph: &'a Graph<'g, '_, Q>) -> &'a [M::Element] {
        let _ = graph;
        // SAFETY: the memory is there, as the graph has it to itself. Its calls reach it in a run alone, which would
        // borrow the graph mutably, and it is borrowed for `'a`, as this is, by which alone the host writes it.
        unsafe { M::slice(self.base).all() }
    }

    /// The host's slice of it to write, between two runs of `graph`: what the calls have left, and what those of the
    /// next run find.
    pub fn host_mut<'a, Q: Queue>(&'a mut self, graph: &'a Graph<'g, '_, Q>) -> &'a mut [M::Element] {
        let _ = graph;
        // SAFETY: as in `host`, and this is borrowed mutably, so the host has no other slice of the memory.
        unsafe { M::slice(self.base).all_mut() }
    }
}

/// A [`Cpu`] as a place of the graph `'g`.
pub struct CpuPlace<'g, 'env> {
    place: usize,
    cpu: &'env Cpu,
    of: Of<'g>,
}

impl Clone for CpuPlace<'_, '_> {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for CpuPlace<'_, '_> {}

impl<'g, 'env> CpuPlace<'g, 'env> {
    /// The grid of the place's CPUs, a thread on each, for a call there to launch a kernel on:
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    ///
    /// use kernite_scheduler::{Cpu, graph};
    ///
    /// /// How many threads have run the kernel.
    /// static RAN: AtomicUsize = AtomicUsize::new(0);
    ///
    /// let cpus = kernite_cpu::cpus()?;
    /// let mut cpu0 = Cpu::on(&cpus)?;
    /// graph(|g| {
    ///     let cpu0 = g.cpu(&mut cpu0);
    ///     cpu0.call(g, (), move |()| kernite_cpu::launch(cpu0.grid(), |_| _ = RAN.fetch_add(1, Relaxed)));
    ///     g.run()
    /// })?;
    /// assert_eq!(RAN.load(Relaxed), cpus.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn grid(self) -> Grid<'env> {
        Grid::on(&self.cpu.cpus).spin(self.cpu.spin)
    }

    /// Writes a call at this place, after the calls written before. Each run makes it on the place's thread, once the
    /// calls have ended that it waits for, and gives `call` the parts of memory that `access` says.
    ///
    /// ```
    /// use kernite_scheduler::{Cpu, graph};
    ///
    /// let mut cpu0 = Cpu::on(&kernite_cpu::cpus()?[..1])?;
    /// let (mut x, mut sum) = ([1.5; 8], [0.0]);
    /// graph(|g| {
    ///     let cpu0 = g.cpu(&mut cpu0);
    ///     let (mut x, mut sum) = (g.memory(&mut x[..])?, g.memory(&mut sum[..])?);
    ///     cpu0.call(g, x.part_mut(..4), |x| x.fill(0.5));
    ///     cpu0.call(g, (x.part(..), sum.part_mut(..)), |(x, sum)| sum[0] = x.iter().sum());
    ///     g.run()
    /// })?;
    /// assert_eq!(sum, [8.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// The place's thread makes the call, so rustc refuses one that has what one thread alone may:
    ///
    /// ```compile_fail,E0277
    /// # use kernite_scheduler::{Cpu, Error, graph};
    /// # fn f(mut cpu0: Cpu) -> Result<(), Error> {
    /// let count = std::cell::Cell::new(0);
    /// graph(|g| {
    ///     let cpu0 = g.cpu(&mut cpu0);
    ///     cpu0.call(g, (), |()| count.set(1));
    ///     g.run()
    /// })
    /// # }
    /// ```
    #[track_caller]
    pub fn call<Q: Queue, A, F, R>(self, graph: &mut Graph<'g, 'env, Q>, access: A, mut call: F)
    where
        A: Access<'g, Cpu, Kept: Send>,
        F: for<'a> FnMut(A::Given<'a>) -> R + Send + 'g,
        R: Outcome,
    {
        let mut uses = vec![];
        let kept = access.keep(self.cpu, &mut uses);
        if let Some(Calls::Cpu(_, calls)) = graph.calls.get_mut(self.place) {
            calls.push(Box::new(move || {
                // SAFETY: the memory is the graph's for `'env`. A run makes the call once the calls have ended that
                // write what it reads or reach what it writes, and begins none such after it until it has ended. No
                // part that it writes overlaps another of its own, as each borrowed its memory.
                call(unsafe { A::give(&kept) }?).outcome()
            }));
            graph.plan.call(self.place, Location::caller(), &uses);
        }
    }
}

/// A queue, a [`Gpu`], as a place of the graph `'g`.
pub struct QueuePlace<'g, 'env, Q: Queue = Gpu> {
    place: usize,
    queue: &'env Q,
    of: Of<'g>,
}

impl<Q: Queue> Clone for QueuePlace<'_, '_, Q> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q: Queue> Copy for QueuePlace<'_, '_, Q> {}

impl<'g, 'env, Q: Queue> QueuePlace<'g, 'env, Q> {
    /// Writes a call at this place, after the calls written before. Each run makes it on the thread that runs the
    /// graph, and gives `call` the parts of memory that `access` says, and the work that `call` gives the GPU goes to
    /// this queue. The call has ended once that work has.
    ///
    /// Its work waits, on the GPU, for that of the calls at its own GPU which it waits for, and it is made before they
    /// have ended. It is made once the others that it waits for have.
    #[track_caller]
    pub fn call<A, F, R>(self, graph: &mut Graph<'g, 'env, Q>, access: A, mut call: F)
    where
        A: Access<'g, Q>,
        F: for<'a> FnMut(A::Given<'a>) -> R + 'g,
        R: Outcome,
    {
        let mut uses = vec![];
        let kept = access.keep(self.queue, &mut uses);
        if let Some(Calls::Queue(_, calls, marks)) = graph.calls.get_mut(self.place) {
            calls.push(Box::new(move || {
                // SAFETY: as in `CpuPlace::call`, where a call has ended once its work has. Of the calls at its own
                // device that it waits for, the work has ended before its own begins.
                call(unsafe { A::give(&kept) }?).outcome()
            }));
            marks.push(OnceCell::new());
            graph.plan.call(self.place, Location::caller(), &uses);
        }
    }
}
