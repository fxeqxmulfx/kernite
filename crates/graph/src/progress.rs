//! How far a run of a graph has come: how many calls of each place have ended, which the places' threads wait to see,
//! and whether a call has failed, which stops them; and when each call began and ended, of a run that is timed.

use std::any::Any;
use std::borrow::Cow;
use std::mem;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use kernite_cpu::{acquire, pause, release};

use crate::error::Error;
use crate::plan::{First, Step};

/// What stopped a run.
pub enum Failure {
    /// A call returned an error, or a queue's work failed.
    Error(Error),
    /// A call panicked, with this.
    Panic(Box<dyn Any + Send>),
}

/// When a call of a run began and ended, as [`Graph::run_timed`](crate::Graph::run_timed) gives it: since the run
/// began.
#[derive(Clone, Debug)]
pub struct Timing {
    /// Where the call is written.
    pub at: &'static Location<'static>,
    /// Its label: the name of the function that the call is of, which `calls!` gives it, or the one that
    /// [`CpuPlace::labeled`](crate::CpuPlace::labeled) does; empty if neither has.
    pub label: Cow<'static, str>,
    /// The number of its place: how many joined the graph before it.
    pub place: usize,
    /// When it began.
    pub began: Duration,
    /// When it had ended.
    pub ended: Duration,
}

/// What times the calls of a run.
pub struct Timer {
    run: Instant,
    timings: Mutex<Vec<Timing>>,
}

impl Timer {
    /// The timer of a run that begins.
    fn new() -> Timer {
        Timer { run: Instant::now(), timings: Mutex::default() }
    }

    /// How long ago the run began.
    pub fn now(&self) -> Duration {
        self.run.elapsed()
    }

    /// The call whose step is `step`, at the place numbered `place`, which began then, has ended.
    pub fn time(&self, step: &Step, place: usize, began: Duration) {
        let timing = Timing { at: step.at, label: step.label.clone(), place, began, ended: self.now() };
        lock(&self.timings).push(timing);
    }

    /// When the calls began and ended: those that began first are first.
    pub fn timings(&self) -> Vec<Timing> {
        let mut timings = mem::take(&mut *lock(&self.timings));
        timings.sort_by_key(|timing| timing.began);
        timings
    }
}

/// How far a run has come.
///
/// Each count and flag that a thread waits for is read and written in the one order of `SeqCst`, as `asleep` is, so
/// that a thread about to sleep sees what another writes, or that one sees that it sleeps, and wakes it. On x86 a read
/// in that order costs what any read does, and it is the write that waits for what the thread wrote before, streamed
/// past the cache too, to be seen.
pub struct Progress {
    /// How many calls of each place have ended.
    ended: Vec<Ended>,
    /// How many threads are in a place's calls, which the thread that runs the graph waits to see leave them.
    running: AtomicUsize,
    runner: Thread,
    /// Whether a call has failed, so that no call begins any more.
    stopped: AtomicBool,
    /// What has failed, in order. Each is dropped on the thread that runs the graph, as the drop of what a call
    /// panicked with may panic too.
    failures: Mutex<Vec<Failure>>,
    /// How many threads have begun to sleep until something moves.
    asleep: AtomicUsize,
    sleep: Mutex<()>,
    moved: Condvar,
    /// What times the calls, if the run is timed.
    timer: Option<Timer>,
}

/// How many calls of a place have ended. It has the two cache lines that the CPU fetches at once to itself: the place's
/// thread writes it, and those of other places read it.
#[derive(Default)]
#[repr(align(128))]
struct Ended(AtomicUsize);

/// What a lock guards, whether or not a thread that held it panicked.
fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Spins until `now` says so, for `spin` at most, and gives whether it did.
fn spin_until(spin: Duration, now: impl Fn() -> bool) -> bool {
    if now() {
        return true;
    }
    let began = Instant::now();
    while began.elapsed() < spin {
        if now() {
            return true;
        }
        pause();
    }
    false
}

impl Progress {
    /// A run of a graph of `places` places, at its beginning, timed or not, by this thread.
    pub fn new(places: usize, timed: bool) -> Progress {
        Progress {
            ended: (0..places).map(|_| Ended::default()).collect(),
            running: AtomicUsize::new(0),
            runner: thread::current(),
            stopped: AtomicBool::new(false),
            failures: Mutex::new(vec![]),
            asleep: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            moved: Condvar::new(),
            timer: timed.then(Timer::new),
        }
    }

    /// What times the calls, if the run is timed.
    pub fn timer(&self) -> Option<&Timer> {
        self.timer.as_ref()
    }

    /// Whether the calls `first` says have ended.
    pub fn has_ended(&self, first: &First) -> bool {
        self.ended.get(first.place).is_some_and(|ended| {
            let calls = ended.0.load(SeqCst);
            acquire(ended);
            calls >= first.calls
        })
    }

    /// The calls `first` says have ended.
    pub fn end(&self, first: First) {
        if let Some(ended) = self.ended.get(first.place) {
            release(ended);
            ended.0.store(first.calls, SeqCst);
            self.wake();
        }
    }

    /// Whether a call has failed.
    pub fn has_stopped(&self) -> bool {
        self.stopped.load(SeqCst)
    }

    /// A call has failed, with `failure`.
    pub fn stop(&self, failure: Failure) {
        lock(&self.failures).push(failure);
        self.stopped.store(true, SeqCst);
        self.wake();
    }

    /// The first failure, if there is one.
    pub fn failure(&self) -> Option<Failure> {
        mem::take(&mut *lock(&self.failures)).into_iter().next()
    }

    /// A thread is in a place's calls until what this gives is dropped.
    pub fn enter(self: &Arc<Progress>) -> Running {
        self.running.fetch_add(1, SeqCst);
        Running(Arc::clone(self))
    }

    /// Waits, on the thread that runs the graph, until no thread is in a place's calls: spinning for `spin`, and then
    /// asleep, until the last that leaves them wakes it. A call that ends meanwhile has none to wake.
    pub fn wait_for_all(&self, spin: Duration) {
        let none_is = || self.running.load(SeqCst) == 0;
        spin_until(spin, none_is);
        while !none_is() {
            thread::park();
        }
        acquire(&self.running);
    }

    /// Waits until `now` says so, or a call has failed: spinning for `spin`, and then asleep until something moves.
    /// Gives whether no call has failed. It is inlined in each loop that waits, where a call that need not wait then
    /// costs a few loads.
    #[inline]
    pub fn wait_for(&self, spin: Duration, now: impl Fn() -> bool) -> bool {
        let now = || self.has_stopped() || now();
        if !spin_until(spin, now) {
            let mut awake = lock(&self.sleep);
            self.asleep.fetch_add(1, SeqCst);
            while !now() {
                awake = self.moved.wait(awake).unwrap_or_else(PoisonError::into_inner);
            }
            self.asleep.fetch_sub(1, SeqCst);
        }
        !self.has_stopped()
    }

    /// Wakes the threads that sleep, as something has moved. One that has begun to sleep holds the lock from before it
    /// last looked until it sleeps, so once the lock is had, it has seen what moved, or it sleeps and is woken.
    fn wake(&self) {
        if self.asleep.load(SeqCst) > 0 {
            drop(lock(&self.sleep));
            self.moved.notify_all();
        }
    }
}

/// A thread in a place's calls.
pub struct Running(Arc<Progress>);

impl Running {
    /// How far the run has come.
    pub fn progress(&self) -> &Progress {
        &self.0
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        release(&self.0.running);
        if self.0.running.fetch_sub(1, SeqCst) == 1 {
            self.0.runner.unpark();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;
    use std::sync::mpsc;

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    /// How long a test waits for another thread before it says that it hangs.
    const HANG: Duration = Duration::from_secs(60);

    /// The first call of the first place.
    const FIRST: First = First { calls: 1, place: 0 };

    /// What `wait` gives on a thread of its own, where `then` is done once the thread is asleep.
    fn woken<T: Send + 'static>(
        progress: &Arc<Progress>,
        wait: impl FnOnce(&Progress) -> T + Send + 'static,
        then: impl FnOnce(&Progress),
    ) -> Result<T> {
        let (outbox, inbox) = mpsc::channel();
        let its = Arc::clone(progress);
        thread::spawn(move || outbox.send(wait(&its)));
        let began = Instant::now();
        while progress.asleep.load(SeqCst) == 0 {
            if began.elapsed() > HANG {
                return Err(format!("the thread is not asleep in {HANG:?}").into());
            }
            thread::yield_now();
        }
        then(progress);
        Ok(inbox.recv_timeout(HANG)?)
    }

    #[test]
    fn a_thread_that_sleeps_until_a_call_has_ended_is_woken_by_it_and_by_a_failure() -> Result {
        let wait = |progress: &Progress| progress.wait_for(Duration::ZERO, || progress.has_ended(&FIRST));
        let progress = Arc::new(Progress::new(2, false));
        assert!(woken(&progress, wait, |progress| progress.end(FIRST))?, "the call has ended");
        assert!(wait(&progress), "it has ended before");
        let progress = Arc::new(Progress::new(2, false));
        // A call of another place that ends wakes the thread, which sleeps again.
        let others = |progress: &Progress| {
            progress.end(First { calls: 1, place: 1 });
            progress.stop(Failure::Error(Error::of("a call has failed")));
        };
        assert!(!woken(&progress, wait, others)?, "a call has failed");
        assert!(!wait(&progress), "one has failed before");
        Ok(())
    }

    /// The thread that runs the graph sleeps as it waits for the last thread in a place's calls, as Linux says, and is
    /// not one of those that a call which ends wakes, or a failure. The last that leaves them wakes it.
    #[test]
    fn the_thread_that_runs_the_graph_sleeps_until_the_last_thread_that_is_in_a_places_calls_leaves_them() -> Result {
        if !Path::new("/proc/thread-self").exists() {
            eprintln!("no /proc/thread-self: skipped");
            return Ok(());
        }
        let (outbox, inbox) = mpsc::channel();
        let runner = thread::spawn(move || -> Result {
            let progress = Arc::new(Progress::new(1, false));
            let task = Path::new("/proc").join(fs::read_link("/proc/thread-self")?);
            outbox.send((task, Arc::clone(&progress), [progress.enter(), progress.enter()]))?;
            progress.wait_for_all(Duration::ZERO);
            Ok(())
        });
        let (task, progress, [first, last]) = inbox.recv_timeout(HANG)?;
        // Its state is the letter after its name, which is in brackets.
        let is_asleep = || -> Result<bool> { Ok(fs::read_to_string(task.join("stat"))?.contains(") S ")) };
        let until_asleep = || -> Result {
            let began = Instant::now();
            while !is_asleep()? {
                if began.elapsed() > HANG {
                    return Err(format!("the thread is not asleep in {HANG:?}").into());
                }
                thread::yield_now();
            }
            Ok(())
        };
        until_asleep()?;
        assert_eq!(progress.asleep.load(SeqCst), 0, "threads that a call which ends wakes");
        drop(first);
        until_asleep()?;
        drop(last);
        runner.join().map_err(|_| "the thread that runs the graph panicked")?
    }

    /// As many calls have ended as were said to last, and not a call of another place, nor of a place there is not.
    #[test]
    fn the_calls_that_have_ended_are_the_places_first() {
        let progress = Progress::new(2, false);
        progress.end(First { calls: 2, place: 1 });
        let ended = |calls, place| progress.has_ended(&First { calls, place });
        assert_eq!([ended(1, 1), ended(2, 1), ended(3, 1)], [true, true, false]);
        assert_eq!([ended(1, 0), ended(1, 2)], [false, false]);
    }

    /// The first failure is the run's. The others are dropped on the thread that asks, what a call panicked with among
    /// them.
    #[test]
    fn the_first_failure_is_given_and_the_others_are_dropped_by_the_thread_that_asks() -> Result {
        /// Says which thread drops it.
        struct Says(mpsc::Sender<thread::ThreadId>);
        impl Drop for Says {
            fn drop(&mut self) {
                let _ = self.0.send(thread::current().id());
            }
        }
        let progress = Arc::new(Progress::new(1, false));
        let (outbox, inbox) = mpsc::channel();
        assert!(progress.failure().is_none() && !progress.has_stopped());
        progress.stop(Failure::Error(Error::of("the first")));
        let its = Arc::clone(&progress);
        let other = thread::spawn(move || its.stop(Failure::Panic(Box::new(Says(outbox)))));
        other.join().map_err(|_| "the other thread panicked")?;
        assert!(inbox.try_recv().is_err(), "what the other call panicked with is dropped already");
        assert!(matches!(progress.failure(), Some(Failure::Error(e)) if e.to_string() == "the first"));
        assert_eq!(inbox.try_recv()?, thread::current().id(), "the thread that dropped it");
        assert!(progress.has_stopped());
        Ok(())
    }
}
