//! A queue of a device as a place: calls that give it work, and end when the work does.

use std::cell::{Cell, OnceCell, RefCell};
use std::slice::IterMut;
use std::thread;
use std::time::{Duration, Instant};

use kernite_cpu::pause;

use crate::error::{AnyError, Error};
use crate::plan::{First, Step};
use crate::progress::{Failure, Progress, Timer};

/// A call at a queue, which returns once the work it gives is queued.
pub type Call<'g> = Box<dyn FnMut() -> Result<(), AnyError> + 'g>;

/// A queue of a device's work, as a place for the calls of a graph: a [`Gpu`](crate::Gpu). The calls there are made on
/// the thread that runs the graph. One gives the queue work, which the device does on its own, in the order it was
/// given, and it returns before the work is done. The call has ended once its work has.
///
/// # Safety
///
/// [`has_ended`](Queue::has_ended) says so of a mark only once the work has ended that the queue was given before the
/// mark was recorded. The work a queue is given after a [`wait`](Queue::wait) for a mark begins only once the mark's
/// work has ended. [`sync`](Queue::sync) does not panic, and once it returns, the queue has no work, whether or not it
/// returns an error. What the calls at two queues reach beside the memory of the graph, the queues' work may reach at
/// once.
pub unsafe trait Queue {
    /// A point in the queue's work, which [`record`](Queue::record) sets.
    type Mark;

    /// Whether this queue and `other` are of one device, where the work of either waits for a mark of the other's, and
    /// no thread does.
    fn is_beside(&self, other: &Self) -> bool;

    /// Makes `call`, and has the work it gives go to this queue.
    fn give(&self, call: impl FnOnce() -> Result<(), AnyError>) -> Result<(), AnyError>;

    /// A mark, of no work until it is recorded.
    fn mark(&self) -> Result<Self::Mark, AnyError>;

    /// Has `mark` stand for the work this queue was given so far. It is called in a [`give`](Queue::give).
    fn record(&self, mark: &Self::Mark) -> Result<(), AnyError>;

    /// Has the work this queue is given next wait for the work of `mark`, of a queue beside it. It is called in a
    /// [`give`](Queue::give).
    fn wait(&self, mark: &Self::Mark) -> Result<(), AnyError>;

    /// Whether the work of `mark`, which this queue recorded, has ended; or why it failed.
    fn has_ended(&self, mark: &Self::Mark) -> Result<bool, AnyError>;

    /// Waits for all the work of the queue.
    fn sync(&self) -> Result<(), AnyError>;
}

/// The calls of a queue in a run of a graph.
pub struct Lane<'l, Q: Queue> {
    place: usize,
    queue: &'l Q,
    steps: &'l [Step],
    /// The mark of each call that is waited for, once it has been made.
    marks: &'l [OnceCell<Q::Mark>],
    /// How many calls have been made.
    made: Cell<usize>,
    /// How many of those are past: each has ended, as far as a thread waits for it.
    past: Cell<usize>,
    /// When each of those made was, if the run is timed.
    began: RefCell<Vec<Duration>>,
}

impl<'l, Q: Queue> Lane<'l, Q> {
    /// The calls at `queue`, the place numbered `place`, which are as many as `steps` and `marks`.
    pub fn new(place: usize, queue: &'l Q, steps: &'l [Step], marks: &'l [OnceCell<Q::Mark>]) -> Lane<'l, Q> {
        Lane { place, queue, steps, marks, made: Cell::new(0), past: Cell::new(0), began: RefCell::default() }
    }

    /// The next call to make, if there is one.
    fn next(&self) -> Option<&'l Step> {
        self.steps.get(self.made.get())
    }

    /// The next call, if the calls it is made after have ended, and those its work is behind have been made.
    fn ready(&self, lanes: &[Lane<Q>], progress: &Progress) -> Option<&'l Step> {
        self.next().filter(|step| {
            step.after.iter().all(|first| progress.has_ended(first))
                && step.behind.iter().all(|first| lanes.iter().any(|lane| lane.has_made(first)))
        })
    }

    /// Whether it is the place of `first`, and has made those calls.
    fn has_made(&self, first: &First) -> bool {
        self.place == first.place && self.made.get() >= first.calls
    }

    /// The mark of the last of the calls `first` says, if this is their place.
    fn mark(&self, first: &First) -> Option<&'l Q::Mark> {
        self.marks.get(first.calls.checked_sub(1)?).filter(|_| self.place == first.place)?.get()
    }

    /// Makes `call`, whose step is `step`, the next one.
    fn make(&self, step: &Step, call: &mut Call, lanes: &[Lane<Q>], progress: &Progress) -> Result<(), AnyError> {
        self.began.borrow_mut().extend(progress.timer().map(Timer::now));
        self.queue.give(|| {
            for first in &step.behind {
                if let Some(mark) = lanes.iter().find_map(|lane| lane.mark(first)) {
                    self.queue.wait(mark)?;
                }
            }
            call()?;
            let is_marked = step.followed || is_awaited(step, progress);
            if let Some(kept) = self.marks.get(self.made.get()).filter(|_| is_marked) {
                let mark = match kept.get() {
                    Some(mark) => mark,
                    None => {
                        let mark = self.queue.mark()?;
                        kept.get_or_init(|| mark)
                    }
                };
                self.queue.record(mark)?;
            }
            Ok(())
        })?;
        self.made.set(self.made.get() + 1);
        Ok(())
    }

    /// The first of the calls made that a thread waits for and is not past, and its step.
    fn awaited(&self, progress: &Progress) -> Option<(First, &'l Step)> {
        let made = self.steps.get(self.past.get()..self.made.get())?;
        let past = self.past.get() + made.iter().take_while(|step| !is_awaited(step, progress)).count();
        self.past.set(past);
        Some((First { calls: past + 1, place: self.place }, self.steps.get(past).filter(|_| past < self.made.get())?))
    }

    /// The calls of `first`, whose last has the step `step`, have ended.
    fn pass(&self, first: First, step: &Step, progress: &Progress) {
        if let (Some(timer), Some(began)) = (progress.timer(), self.began.borrow().get(self.past.get())) {
            timer.time(step, self.place, *began);
        }
        self.past.set(first.calls);
        progress.end(first);
    }
}

/// Whether a thread waits for the call whose step is `step`: in a run that is timed, it does for each.
fn is_awaited(step: &Step, progress: &Progress) -> bool {
    step.awaited || progress.timer().is_some()
}

/// Makes the calls of `lanes`, whose `calls` are in the same order, each once it may, and says of each that a thread
/// waits for when it has ended, until all are made and all those have ended, or a call has failed, here or elsewhere.
///
/// Each lane in turn makes a call, if one may be made, and asks the device whether the call has ended that a thread
/// waits for, if there is one. A device wakes no thread, so this thread asks again and again while it has nothing to
/// make.
pub fn drive<Q: Queue>(lanes: &[Lane<Q>], calls: &mut [IterMut<Call>], progress: &Progress, spin: Duration) {
    let mut since = Instant::now();
    while !progress.has_stopped() {
        let (mut moved, mut flies) = (false, false);
        for (lane, calls) in lanes.iter().zip(&mut *calls) {
            if let Some(step) = lane.ready(lanes, progress)
                && let Some(call) = calls.next()
            {
                if let Err(why) = lane.make(step, call, lanes, progress) {
                    return progress.stop(Failure::Error(Error::at(step.at, step.label.clone(), why)));
                }
                moved = true;
            }
            if let Some((first, step)) = lane.awaited(progress) {
                flies = true;
                match lane.mark(&first).map_or(Ok(false), |mark| lane.queue.has_ended(mark)) {
                    Ok(false) => {}
                    Ok(true) => {
                        lane.pass(first, step, progress);
                        moved = true;
                    }
                    Err(why) => return progress.stop(Failure::Error(Error::at(step.at, step.label.clone(), why))),
                }
            }
        }
        if moved {
            since = Instant::now();
        } else if flies {
            match since.elapsed() < spin {
                true => pause(),
                false => thread::yield_now(),
            }
        } else if lanes.iter().all(|lane| lane.next().is_none()) {
            return;
        } else {
            progress.wait_for(spin, || lanes.iter().any(|lane| lane.ready(lanes, progress).is_some()));
        }
    }
}
