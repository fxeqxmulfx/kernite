//! A CPU's threads as a place: the thread that makes the calls there, on the first of its CPUs.

use std::panic::{self, AssertUnwindSafe};
use std::slice;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use kernite_cpu::{Grid, SPIN, acquire, release};

use crate::error::{AnyError, Error};
use crate::plan::{First, Step};
use crate::progress::{Failure, Progress, Running};

/// A call at a CPU, which returns once it has ended.
pub type Call<'g> = Box<dyn FnMut() -> Result<(), AnyError> + Send + 'g>;

/// CPUs of the host's, with a thread on each, as a place for the calls of graphs: the CPUs of one socket, say.
///
/// The calls there are made on a thread of the place's own, on the first of its CPUs, one at a time, in the order they
/// were written. A call that runs a kernel on all of the CPUs launches it on a grid of the place's, which
/// [`CpuPlace::grid`](crate::CpuPlace::grid) gives: the place's thread is the grid's first, and the others are kept for
/// it. A launch on another grid moves the place's thread, as any launch moves the thread it is made on, until the next
/// launch on the place's.
///
/// A page of memory is on the NUMA node of the CPU that first writes it, so a call at a place that writes memory first
/// puts it near that place.
///
/// Dropping it ends its threads.
pub struct Cpu {
    pub(crate) cpus: &'static [usize],
    pub(crate) spin: Duration,
    lanes: Sender<Lane>,
}

impl Cpu {
    /// The CPUs `cpus` as a place: its thread on `cpus[0]`, and the others of its grid each on its own, all started
    /// now. [`kernite_cpu::cpus`] lists the CPUs to choose from. A CPU this thread may not run on is an error, and so
    /// is one given twice, and none given. A thread starts on the CPUs of the thread that starts it, so a place is made
    /// before a launch on a placed grid leaves this thread on one CPU.
    pub fn on(cpus: &[usize]) -> Result<Cpu, Error> {
        let (lanes, inbox) = mpsc::channel();
        let (outbox, placed) = mpsc::channel();
        let cpus = kept(cpus);
        let start = move || {
            // A launch of nothing puts this thread on the first of the CPUs, and starts the others there.
            let launched = kernite_cpu::launch(Grid::new(1, cpus.len()).on(cpus), |_| ());
            let is_placed = launched.is_ok();
            // `Cpu::on` waits for it.
            let _ = outbox.send(launched);
            if is_placed {
                serve(&inbox);
            }
        };
        let name = format!("calls on CPU {}", cpus.first().copied().unwrap_or_default());
        thread::Builder::new().name(name).spawn(start).map_err(Error::of)?;
        placed.recv().map_err(Error::of)?.map_err(Error::of)?;
        Ok(Cpu { cpus, spin: SPIN, lanes })
    }

    /// The place with its threads waiting spinning for `spin` before they sleep, not for [`kernite_cpu::SPIN`]: its
    /// thread for the calls it waits for, and for the next run of a graph, and the others for the next launch on the
    /// place's grid. A thread that spins sees what it waits for at once, and uses its CPU meanwhile; one that sleeps is
    /// woken by the system, which takes some microseconds, and some hundreds once its core has gone idle.
    pub fn spin(self, spin: Duration) -> Cpu {
        Cpu { spin, ..self }
    }

    /// Gives the place's thread the calls of a run to make.
    pub(crate) fn give(&self, lane: Lane) {
        release(lane.running.progress());
        // The thread ends when the place is dropped, and not before: no call's panic gets past `Lane::run`.
        let _ = self.lanes.send(lane);
    }
}

/// `cpus`, kept until the process ends, for the grids on them to borrow nothing. A list is kept once, however many
/// places are made of it.
fn kept(cpus: &[usize]) -> &'static [usize] {
    static LISTS: Mutex<Vec<&[usize]>> = Mutex::new(vec![]);
    let mut lists = LISTS.lock().unwrap_or_else(PoisonError::into_inner);
    match lists.iter().find(|list| **list == cpus) {
        Some(list) => list,
        None => {
            let list: &'static [usize] = Box::leak(cpus.into());
            lists.push(list);
            list
        }
    }
}

/// What a place's thread does: makes the calls of each run it is given, until the place is dropped. It waits for the
/// next run spinning for as long as the last one's place said, and then asleep.
fn serve(lanes: &Receiver<Lane>) {
    let mut spin = SPIN;
    while let Some(lane) = next(lanes, spin) {
        spin = lane.spin;
        lane.run();
    }
}

/// The next run, waited for spinning for `spin`, and then asleep; none once the place is dropped.
fn next(lanes: &Receiver<Lane>, spin: Duration) -> Option<Lane> {
    let began = Instant::now();
    loop {
        match lanes.try_recv() {
            Ok(lane) => return Some(lane),
            Err(TryRecvError::Disconnected) => return None,
            Err(TryRecvError::Empty) if began.elapsed() < spin => kernite_cpu::pause(),
            Err(TryRecvError::Empty) => return lanes.recv().ok(),
        }
    }
}

/// The calls of a place in a run of a graph, for the place's thread to make.
pub struct Lane {
    place: usize,
    steps: *const [Step],
    /// The first of the calls, which are as many as the steps.
    calls: *mut Call<'static>,
    spin: Duration,
    /// What says that they are being made until it is dropped, after all else the lane does.
    running: Running,
}

// SAFETY: the calls are `Send`, and the lane alone has them. The steps are `Sync`, for the threads of other places and
// the one that runs the graph read them too.
unsafe impl Send for Lane {}

impl Lane {
    /// The `calls` of the place numbered `place`, whose steps are `steps`.
    ///
    /// # Safety
    ///
    /// There are as many `calls` as `steps`. Both, and what the calls have borrowed, are there until `running` is
    /// dropped, and nothing else reaches the calls until then.
    pub unsafe fn new(place: usize, steps: &[Step], calls: &mut [Call<'_>], spin: Duration, running: Running) -> Lane {
        Lane { place, steps, calls: calls.as_mut_ptr().cast(), spin, running }
    }

    /// Makes the calls in order, each once those it waits for have ended, until one fails, here or at another place.
    fn run(self) {
        let progress = self.running.progress();
        acquire(progress);
        let made = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: both are there until `self.running` is dropped, which is after this, there are as many calls as
            // steps, and nothing else reaches the calls: the caller's of `new`.
            let (steps, calls) = unsafe {
                let steps = &*self.steps;
                (steps, slice::from_raw_parts_mut(self.calls, steps.len()))
            };
            let place = self.place;
            match progress.timer() {
                None => make(place, steps, calls, progress, self.spin, |_, call| call()),
                Some(timer) => make(place, steps, calls, progress, self.spin, |step, call| {
                    let began = timer.now();
                    let made = call();
                    timer.time(step, place, began);
                    made
                }),
            }
        }));
        if let Err(panicked) = made {
            progress.stop(Failure::Panic(panicked));
        }
    }
}

/// Makes `calls` in order, each as `made` does, once the calls that its step waits for have ended, until one fails,
/// here or elsewhere.
fn make(
    place: usize,
    steps: &[Step],
    calls: &mut [Call],
    progress: &Progress,
    spin: Duration,
    made: impl Fn(&Step, &mut Call) -> Result<(), AnyError>,
) {
    for (before, (step, call)) in steps.iter().zip(calls).enumerate() {
        if !progress.wait_for(spin, || step.after.iter().all(|first| progress.has_ended(first))) {
            return;
        }
        if let Err(why) = made(step, call) {
            return progress.stop(Failure::Error(Error::at(step.at, step.label.clone(), why)));
        }
        if step.awaited {
            progress.end(First { calls: before + 1, place });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::kept;

    /// A list of CPUs is kept once, and another list apart from it.
    #[test]
    fn a_list_of_cpus_is_kept_once() {
        let (first, again, other) = (kept(&[1, 2, 3]), kept(&[1, 2, 3]), kept(&[1, 2]));
        assert_eq!((first, other), (&[1, 2, 3][..], &[1, 2][..]));
        assert!(std::ptr::eq(first, again));
    }
}
