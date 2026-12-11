//! Calls at queues, of a device that is a fake: the work that a call gives a queue is done later, as the device is
//! asked of a mark, a piece at a time, of a queue drawn among those that may go on. So a call that does not wait for
//! work that it has to wait for finds it not done.

#![allow(unsafe_code, reason = "a queue answers for its work, which reaches the graph's memory after its call")]

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use kernite_graph::{AnyError, Cpu, Graph, Queue, Timing};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// How long a call waits for another before it says that it hangs.
const HANG: Duration = Duration::from_secs(60);

/// Gives `write` a graph, which is dropped when it returns, so that what was lent to it is free again.
fn graph<'env, R>(write: impl FnOnce(&mut Graph<'env, Fake>) -> R) -> R {
    write(&mut Graph::default())
}

/// A point in a queue's work: how many times it was recorded, and how many times reached.
#[derive(Default)]
struct Mark {
    recorded: Cell<usize>,
    reached: Cell<usize>,
}

/// A piece of what a queue has yet to do.
enum Piece {
    Work(Box<dyn FnOnce()>),
    /// To reach a mark as it was recorded so many times.
    Reach(Rc<Mark>, usize),
    /// To wait for a mark as it was recorded so many times.
    Wait(Rc<Mark>, usize),
}

/// The pieces that a queue has yet to do, in order.
type Pieces = Rc<RefCell<VecDeque<Piece>>>;

/// A device of some queues.
#[derive(Default)]
struct Device {
    queues: RefCell<Vec<Pieces>>,
    /// The queue that a call is being made at.
    current: RefCell<Pieces>,
    /// How many marks were made.
    marks: Cell<usize>,
    /// The function of the queues that fails.
    fails: Cell<&'static str>,
    /// What the queue that goes on is drawn by.
    number: Cell<u64>,
}

impl Device {
    /// A queue of the device's.
    fn queue(self: &Rc<Device>) -> Fake {
        let pieces = Pieces::default();
        self.queues.borrow_mut().push(Rc::clone(&pieces));
        Fake { device: Rc::clone(self), pieces }
    }

    /// An error if `function` is the one that fails.
    fn may_fail(&self, function: &'static str) -> Result {
        match self.fails.get() == function {
            true => Err(format!("{function} fails").into()),
            false => Ok(()),
        }
    }

    /// Gives the current queue work, which is done later: `work`, given what it reads and what it writes, parts that
    /// the graph gave the call.
    fn work(&self, reads: [&[u64]; 2], writes: &mut [u64], work: impl FnOnce([&[u64]; 2], &mut [u64]) + 'static) {
        let (reads, writes): ([*const [u64]; 2], *mut [u64]) = (reads.map(|part| &raw const *part), writes);
        let work = move || {
            // SAFETY: the graph has the memory until it ends, and until this work is done no other call reaches what it
            // writes, or writes what it reads: one at this device gives it work alone, which waits for this.
            unsafe { work(reads.map(|part| &*part), &mut *writes) }
        };
        self.current.borrow().borrow_mut().push_back(Piece::Work(Box::new(work)));
    }

    /// How many pieces each queue has yet to do.
    fn queued(&self) -> Vec<usize> {
        self.queues.borrow().iter().map(|queue| queue.borrow().len()).collect()
    }

    /// Does one piece, of a queue drawn among those that may go on. Gives whether there was one.
    fn step(&self) -> bool {
        let goes_on = |queue: &&Pieces| match queue.borrow().front() {
            None => false,
            Some(Piece::Wait(mark, times)) => mark.reached.get() >= *times,
            Some(_) => true,
        };
        let queues = self.queues.borrow();
        let ready: Vec<&Pieces> = queues.iter().filter(goes_on).collect();
        self.number.set(self.number.get().wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407));
        let drawn = (self.number.get() >> 33) as usize;
        let Some(queue) = ready.get(drawn % ready.len().max(1)) else { return false };
        let piece = queue.borrow_mut().pop_front();
        match piece {
            Some(Piece::Work(work)) => work(),
            Some(Piece::Reach(mark, times)) => mark.reached.set(times),
            Some(Piece::Wait(..)) | None => {}
        }
        true
    }
}

/// A queue of the fake device's.
struct Fake {
    device: Rc<Device>,
    pieces: Pieces,
}

// SAFETY: the pieces of a queue are done in order, a mark is reached after the pieces before it, and a queue that waits
// for one does no piece until then. `sync` leaves the queue no piece.
unsafe impl Queue for Fake {
    type Mark = Rc<Mark>;

    fn is_beside(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.device, &other.device)
    }

    fn give(&self, call: impl FnOnce() -> Result<(), AnyError>) -> Result<(), AnyError> {
        self.device.current.replace(Rc::clone(&self.pieces));
        call()
    }

    fn mark(&self) -> Result<Rc<Mark>, AnyError> {
        self.device.may_fail("mark")?;
        self.device.marks.set(self.device.marks.get() + 1);
        Ok(Rc::default())
    }

    fn record(&self, mark: &Rc<Mark>) -> Result<(), AnyError> {
        self.device.may_fail("record")?;
        mark.recorded.set(mark.recorded.get() + 1);
        self.pieces.borrow_mut().push_back(Piece::Reach(Rc::clone(mark), mark.recorded.get()));
        Ok(())
    }

    fn wait(&self, mark: &Rc<Mark>) -> Result<(), AnyError> {
        self.device.may_fail("wait")?;
        self.pieces.borrow_mut().push_back(Piece::Wait(Rc::clone(mark), mark.recorded.get()));
        Ok(())
    }

    fn has_ended(&self, mark: &Rc<Mark>) -> Result<bool, AnyError> {
        self.device.may_fail("has_ended")?;
        self.device.step();
        Ok(mark.recorded == mark.reached)
    }

    fn sync(&self) -> Result<(), AnyError> {
        let has_work = || !self.pieces.borrow().is_empty();
        while has_work() && self.device.step() {}
        if has_work() {
            self.pieces.borrow_mut().clear();
            return Err("the queue's work waits for work that was not given".into());
        }
        self.device.may_fail("sync")
    }
}

/// What work reads that reads nothing.
const NONE: [&[u64]; 2] = [&[]; 2];

/// A place on the first of the CPUs that the test may run on.
fn cpu() -> Result<Cpu> {
    Ok(Cpu::on(kernite_cpu::cpus()?.get(..1).ok_or("no CPU")?)?)
}

/// `x * 10 + digit`, of each element: what several leave says their order.
fn append(x: &mut [u64], digit: u64) {
    x.iter_mut().for_each(|x| *x = x.wrapping_mul(10).wrapping_add(digit));
}

/// A call at a CPU that reads what a queue's work writes finds it written, and a queue's call that reads what a CPU's
/// writes is made once that has ended.
#[test]
fn a_call_at_a_queue_has_ended_once_its_work_has() -> Result {
    let (device, mut cpu0) = (Rc::new(Device::default()), cpu()?);
    let mut queue = device.queue();
    let (device, mut x) = (&device, [0; 2]);
    graph(|g| -> Result {
        let (cpu0, queue) = (g.cpu(&mut cpu0), g.queue(&mut queue));
        let mut x = g.memory(&mut x[..])?;
        for digit in [1, 3, 5, 7] {
            queue.call(g, x.part_mut(..), move |x| device.work(NONE, x, move |_, x| append(x, digit)));
            cpu0.call(g, x.part_mut(..), move |x| append(x, digit + 1));
        }
        for _ in 0..20 {
            x.host_mut(g)?.fill(0);
            g.run()?;
            assert_eq!(x.host(g)?, [12345678; 2]);
        }
        Ok(())
    })
}

#[test]
fn the_calls_at_a_queue_are_made_in_order_on_the_thread_that_runs_the_graph() -> Result {
    let device = Rc::new(Device::default());
    let (mut queue, mut other, made) = (device.queue(), device.queue(), RefCell::new(vec![]));
    let made = &made;
    graph(|g| {
        let (queue, other) = (g.queue(&mut queue), g.queue(&mut other));
        for call in 0..10 {
            queue.call(g, (), move |()| made.borrow_mut().push((thread::current().id(), call)));
            other.call(g, (), |()| ());
        }
        g.run()
    })?;
    assert_eq!(made.take(), (0..10).map(|call| (thread::current().id(), call)).collect::<Vec<_>>());
    Ok(())
}

/// Where a call of a queue waits for one of another queue of its device, the device waits, and the call is made at
/// once. Where it waits for one of another device, it is made once that has ended.
#[test]
fn the_device_waits_for_its_own_calls_and_the_thread_for_another_devices() -> Result {
    let devices = [Rc::new(Device::default()), Rc::new(Device::default())];
    let [here, there] = &devices;
    let (mut a, mut b, mut c) = (here.queue(), here.queue(), there.queue());
    let (mut x, made) = ([0; 1], RefCell::new(vec![]));
    let made = &made;
    graph(|g| {
        let (a, b, c) = (g.queue(&mut a), g.queue(&mut b), g.queue(&mut c));
        let mut x = g.memory(&mut x[..])?;
        for (place, device, digit) in [(a, here, 1), (b, here, 2), (c, there, 3)] {
            place.call(g, x.part_mut(..), move |x| {
                made.borrow_mut().push(here.queued());
                device.work(NONE, x, move |_, x| append(x, digit));
            });
        }
        g.run()
    })?;
    // The second is made with the first's work to be done and its mark to be reached, and its own queue to wait for
    // that.
    assert_eq!(made.take(), [[0, 0], [2, 1], [0, 0]], "what the first device had to do when each call was made");
    assert_eq!(x, [123]);
    Ok(())
}

/// Each run's calls wait for those of the same run, and a call that is waited for has one mark, for every run.
#[test]
fn a_call_that_is_waited_for_has_a_mark_which_each_run_records() -> Result {
    let device = Rc::new(Device::default());
    let (mut a, mut b) = (device.queue(), device.queue());
    let (its, mut x) = (&device, [0; 1]);
    graph(|g| -> Result {
        let (a, b) = (g.queue(&mut a), g.queue(&mut b));
        let mut x = g.memory(&mut x[..])?;
        for (place, digit) in [(a, 1), (b, 2), (a, 3), (b, 4)] {
            place.call(g, x.part_mut(..), move |x| its.work(NONE, x, move |_, x| append(x, digit)));
        }
        for _ in 0..20 {
            x.host_mut(g)?[0] = 0;
            g.run()?;
            assert_eq!(x.host(g)?, [1234]);
        }
        Ok(())
    })?;
    assert_eq!(device.marks.get(), 3, "the last call is waited for by none");
    Ok(())
}

/// The calls written once a graph was cleared wait for one another alone, each with a mark of its own.
#[test]
fn the_calls_at_a_queue_of_a_graph_that_was_cleared_wait_for_one_another() -> Result {
    let (device, mut cpu0) = (Rc::new(Device::default()), cpu()?);
    let (mut a, mut b) = (device.queue(), device.queue());
    let (its, mut x) = (&device, [0; 1]);
    graph(|g| -> Result {
        let (a, b, cpu0) = (g.queue(&mut a), g.queue(&mut b), g.cpu(&mut cpu0));
        let mut x = g.memory(&mut x[..])?;
        for (first, then, digits) in [(a, b, [1, 2, 3]), (b, a, [4, 5, 6])] {
            g.clear();
            x.host_mut(g)?[0] = 0;
            let [i, j, k] = digits;
            first.call(g, x.part_mut(..), move |x| its.work(NONE, x, move |_, x| append(x, i)));
            then.call(g, x.part_mut(..), move |x| its.work(NONE, x, move |_, x| append(x, j)));
            cpu0.call(g, x.part_mut(..), move |x| append(x, k));
            g.run()?;
            assert_eq!(x.host(g)?, [i * 100 + j * 10 + k]);
        }
        Ok(())
    })?;
    assert_eq!(device.marks.get(), 4, "two calls of three are waited for, of each two graphs");
    Ok(())
}

/// A timed run marks the end of each call at a queue, where a run marks those that are waited for. A call there had
/// ended when the thread that runs the graph saw that its work had, and one at a CPU that waits for it began once it
/// had.
#[test]
fn a_timed_run_marks_the_end_of_each_call() -> Result {
    let (device, mut cpu0) = (Rc::new(Device::default()), cpu()?);
    let mut queue = device.queue();
    let (its, mut x) = (&device, [0; 2]);
    graph(|g| -> Result {
        let (queue, cpu0) = (g.queue(&mut queue), g.cpu(&mut cpu0));
        let mut x = g.memory(&mut x[..])?;
        queue.call(g, x.part_mut(..1), move |x| its.work(NONE, x, |_, x| append(x, 1)));
        cpu0.call(g, x.part_mut(..1), |x| append(x, 2));
        for (digit, name) in [(3, "three"), (4, "four")] {
            queue.labeled(name).call(g, x.part_mut(1..), move |x| its.work(NONE, x, move |_, x| append(x, digit)));
        }
        g.run()?;
        assert_eq!(its.marks.get(), 1, "the calls that are waited for");
        for _ in 0..20 {
            x.host_mut(g)?.fill(0);
            let timings = g.run_timed()?;
            assert_eq!(x.host(g)?, [12, 34]);
            let (queued, waits): (Vec<&Timing>, Vec<&Timing>) = timings.iter().partition(|timing| timing.place == 0);
            let ([first, _, _], [waits]) = (&queued[..], &waits[..]) else {
                return Err(format!("not three calls at the queue and one at the CPU: {timings:?}").into());
            };
            assert!([first.began, first.ended, waits.began, waits.ended].is_sorted(), "{timings:?}");
            assert!(queued.iter().map(|timing| &timing.label).eq(["", "three", "four"]), "{timings:?}");
            let in_order =
                queued.is_sorted_by_key(|timing| timing.began) && queued.is_sorted_by_key(|timing| timing.ended);
            assert!(in_order, "{timings:?}");
        }
        assert_eq!(its.marks.get(), 3, "each call at the queue");
        Ok(g.run()?)
    })?;
    assert_eq!(x, [1212, 3434]);
    Ok(())
}

/// A call at a CPU after one at a queue, of no memory that both reach, begins once the queue's work has ended: it sees
/// what that work set, which the queue marks for it.
#[test]
fn a_call_at_a_cpu_after_one_at_a_queue_begins_once_its_work_has_ended() -> Result {
    static SET: AtomicU64 = AtomicU64::new(0);
    let (device, mut cpu0) = (Rc::new(Device::default()), cpu()?);
    let mut queue = device.queue();
    let (its, mut x, mut seen) = (&device, [0; 1], [0; 1]);
    graph(|g| -> Result {
        let (queue, cpu0) = (g.queue(&mut queue), g.cpu(&mut cpu0));
        let (mut x, mut seen) = (g.memory(&mut x[..])?, g.memory(&mut seen[..])?);
        let set = queue.call(g, x.part_mut(..), move |x| its.work(NONE, x, |_, _| SET.store(7, SeqCst)));
        cpu0.after([set]).call(g, seen.part_mut(..), |seen| seen[0] = SET.load(SeqCst));
        g.run()?;
        assert_eq!((seen.host(g)?, its.marks.get()), (&[7][..], 1), "the call at the queue is marked");
        Ok(())
    })
}

/// The work of two queues whose calls share no memory is on the device at once, beside a CPU's call.
#[test]
fn calls_at_two_queues_and_a_cpu_that_share_no_memory_run_at_once() -> Result {
    let (device, mut cpu0) = (Rc::new(Device::default()), cpu()?);
    let (mut a, mut b) = (device.queue(), device.queue());
    let ((to_cpu, from_queue), (to_queue, from_cpu)) = (mpsc::channel(), mpsc::channel());
    let (device, mut x) = (&device, [0; 3]);
    graph(|g| {
        let (cpu0, a, b) = (g.cpu(&mut cpu0), g.queue(&mut a), g.queue(&mut b));
        let mut x = g.memory(&mut x[..])?;
        // The CPU's call ends once the last of the queues' is made, which ends once the CPU's has begun.
        cpu0.call(g, x.part_mut(..1), move |x| -> Result {
            to_queue.send(())?;
            x[0] = 1;
            from_queue.recv_timeout(HANG).map_err(|_| "the queues' calls are not made beside it".into())
        });
        a.call(g, x.part_mut(1..2), move |x| device.work(NONE, x, |_, x| append(x, 2)));
        b.call(g, x.part_mut(2..), move |x| -> Result {
            device.work(NONE, x, |_, x| append(x, 3));
            assert_eq!(device.queued(), [1, 1], "what is on the device at once");
            from_cpu.recv_timeout(HANG).map_err(|_| "the CPU's call is not made beside it")?;
            Ok(to_cpu.send(())?)
        });
        g.run()
    })?;
    assert_eq!(x, [1, 2, 3]);
    Ok(())
}

/// A run leaves the queues no work, where it returns, where a call returns an error, and where one panics. A run after
/// it is made as any is.
#[test]
fn a_run_leaves_no_work_whether_or_not_a_call_fails() -> Result {
    let device = Rc::new(Device::default());
    let (mut a, mut b) = (device.queue(), device.queue());
    let (mut x, runs, last) = ([0; 1], Cell::new(0), Cell::new(0));
    let (device, runs, last) = (&device, &runs, &last);
    graph(|g| -> Result {
        let (a, b) = (g.queue(&mut a), g.queue(&mut b));
        let mut x = g.memory(&mut x[..])?;
        for (place, digit) in [(a, 1), (b, 2), (a, 3)] {
            place.call(g, x.part_mut(..), move |x| device.work(NONE, x, move |_, x| append(x, digit)));
        }
        let line = line!() + 1;
        b.call(g, (), move |()| match runs.replace(runs.get() + 1) {
            0 => Err("the first run"),
            1 => panic::resume_unwind(Box::new("the second run")),
            _ => Ok(()),
        });
        b.call(g, (), move |()| last.set(last.get() + 1));
        let e = g.run().err().ok_or("run gave Ok")?;
        assert_eq!(e.to_string(), format!("the call at {}:{line}:11: the first run", file!()));
        assert_eq!(device.queued(), [0, 0], "after an error");
        let panicked = panic::catch_unwind(AssertUnwindSafe(|| g.run())).err().ok_or("run did not panic")?;
        assert_eq!(panicked.downcast_ref(), Some(&"the second run"));
        assert_eq!(device.queued(), [0, 0], "after a panic");
        assert_eq!(last.get(), 0, "a call was made after the one that failed");
        x.host_mut(g)?[0] = 0;
        g.run()?;
        assert_eq!((device.queued(), last.get()), (vec![0, 0], 1), "after a run");
        assert_eq!(x.host(g)?, [123]);
        Ok(())
    })
}

/// What fails of a queue ends the run, with an error of the call that it was for, and of no call where it is the run's
/// last wait for the queue.
#[test]
fn what_fails_of_a_queue_is_an_error_of_the_call_that_it_was_for() -> Result {
    let (device, mut cpu0) = (Rc::new(Device::default()), cpu()?);
    let (mut a, mut b) = (device.queue(), device.queue());
    let mut x = [0; 1];
    graph(|g| -> Result {
        let (cpu0, a, b) = (g.cpu(&mut cpu0), g.queue(&mut a), g.queue(&mut b));
        let mut x = g.memory(&mut x[..])?;
        let line = line!() + 1;
        a.call(g, x.part_mut(..), |_| ());
        b.call(g, x.part_mut(..), |_| ());
        cpu0.call(g, x.part_mut(..), |_| ());
        let at = |lines| format!("the call at {}:{}:11: ", file!(), line + lines);
        let want = [
            ("mark", at(0) + "mark fails"),
            ("record", at(0) + "record fails"),
            ("wait", at(1) + "wait fails"),
            ("has_ended", at(1) + "has_ended fails"),
            ("sync", "sync fails".to_string()),
        ];
        for (fails, want) in want {
            device.fails.set(fails);
            assert_eq!(g.run().err().ok_or("run gave Ok")?.to_string(), want);
        }
        device.fails.set("");
        Ok(g.run()?)
    })
}

/// The thread that runs the graph waits for a CPU's call asleep, with no time to spin, and is woken by its end.
#[test]
fn the_thread_that_runs_the_graph_is_woken_by_the_call_that_it_waits_for() -> Result {
    let device = Rc::new(Device::default());
    let (mut cpu0, mut queue) = (cpu()?.spin(Duration::ZERO), device.queue());
    let mut x = [0; 1];
    graph(|g| -> Result {
        let (cpu0, queue) = (g.cpu(&mut cpu0), g.queue(&mut queue));
        let mut x = g.memory(&mut x[..])?;
        for digit in [1, 3, 5, 7] {
            cpu0.call(g, x.part_mut(..), move |x| append(x, digit));
            queue.call(g, x.part_mut(..), move |x| append(x, digit + 1));
        }
        for _ in 0..100 {
            x.host_mut(g)?[0] = 0;
            g.run()?;
            assert_eq!(x.host(g)?, [12345678]);
        }
        Ok(())
    })
}

/// What each call of the graphs below writes, of what it reads and what is there: it depends on the order of the calls.
fn mix(call: u64, reads: [&[u64]; 2], writes: &mut [u64]) {
    let read = reads.iter().copied().flatten().fold(call, |sum, x| sum.wrapping_mul(31).wrapping_add(*x));
    writes.iter_mut().for_each(|x| *x = x.wrapping_mul(17).wrapping_add(read));
}

/// Numbers that are the same on every run, by xorshift.
struct Numbers(u64);

impl Numbers {
    /// A number below `end`.
    fn below(&mut self, end: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as usize % end
    }
}

/// Graphs drawn at random, of calls at two CPUs and at three queues of two devices, leave what their calls leave made
/// one after another, in each of their runs.
#[test]
fn graphs_drawn_at_random_leave_what_their_calls_leave_made_one_after_another() -> Result {
    const LEN: usize = 6;
    for seed in 1..=40 {
        let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(seed));
        let devices = [Rc::new(Device::default()), Rc::new(Device::default())];
        devices.iter().for_each(|device| device.number.set(seed));
        let [here, there] = &devices;
        let (mut cpus, mut queues) = ([cpu()?, cpu()?], [here.queue(), here.queue(), there.queue()]);
        let mut memories = [[1; LEN], [2; LEN], [3; LEN]];
        let mut want = memories;
        graph(|g| -> Result {
            let cpus = cpus.each_mut().map(|cpu| g.cpu(cpu));
            let queues = queues.each_mut().map(|queue| g.queue(queue));
            let mut memory = vec![];
            for x in &mut memories {
                memory.push(g.memory(&mut x[..])?);
            }
            // Each call reads a part of two memories, and writes a part of the third.
            let mut calls = vec![];
            for call in 0..60 {
                let c = numbers.below(3);
                let of = [(c + 1) % 3, (c + 2) % 3, c];
                let parts = [(); 3].map(|()| {
                    let from = numbers.below(LEN);
                    from..from + numbers.below(LEN + 1 - from)
                });
                let ([a, b, c], [part_a, part_b, part_c]) = (memory.get_disjoint_mut(of)?, parts.clone());
                let access = (a.part(part_a), b.part(part_b), c.part_mut(part_c));
                match numbers.below(5) {
                    place @ 0..2 => cpus[place].call(g, access, move |(a, b, c)| mix(call, [a, b], c)),
                    place => {
                        let device = [here, here, there][place - 2];
                        let work = move |reads: [&[u64]; 2], writes: &mut [u64]| mix(call, reads, writes);
                        queues[place - 2].call(g, access, move |(a, b, c)| device.work([a, b], c, work))
                    }
                };
                calls.push((call, of, parts));
            }
            for run in 0..3 {
                g.run()?;
                for (call, of, [part_a, part_b, part_c]) in calls.clone() {
                    let [a, b, c] = want.get_disjoint_mut(of)?;
                    mix(call, [&a[part_a], &b[part_b]], &mut c[part_c]);
                }
                for (memory, want) in memory.iter().zip(&want) {
                    assert_eq!(memory.host(g)?, want, "seed {seed}, run {run}");
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Pages drawn at random, each of calls at two CPUs and at three queues of two devices, written a few calls at a time
/// with turns to the others between, leave what their calls leave made one after another, in each of their runs,
/// whichever pages run between; and the marks that a page's first run makes serve its later runs.
#[test]
fn pages_drawn_at_random_leave_what_their_calls_leave_made_one_after_another() -> Result {
    const LEN: usize = 6;
    for seed in 1..=20 {
        let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(seed));
        let devices = [Rc::new(Device::default()), Rc::new(Device::default())];
        devices.iter().for_each(|device| device.number.set(seed));
        let [here, there] = &devices;
        let (mut cpus, mut queues) = ([cpu()?, cpu()?], [here.queue(), here.queue(), there.queue()]);
        let mut memories = [[1; LEN], [2; LEN], [3; LEN]];
        let mut want = memories;
        graph(|g| -> Result {
            let cpus = cpus.each_mut().map(|cpu| g.cpu(cpu));
            let queues = queues.each_mut().map(|queue| g.queue(queue));
            let mut memory = vec![];
            for x in &mut memories {
                memory.push(g.memory(&mut x[..])?);
            }
            // Each call reads a part of two memories, and writes a part of the third.
            let mut pages = vec![vec![]; 3];
            for call in 0..60 {
                let page = numbers.below(3);
                g.turn(page);
                let c = numbers.below(3);
                let of = [(c + 1) % 3, (c + 2) % 3, c];
                let parts = [(); 3].map(|()| {
                    let from = numbers.below(LEN);
                    from..from + numbers.below(LEN + 1 - from)
                });
                let ([a, b, c], [part_a, part_b, part_c]) = (memory.get_disjoint_mut(of)?, parts.clone());
                let access = (a.part(part_a), b.part(part_b), c.part_mut(part_c));
                match numbers.below(5) {
                    place @ 0..2 => cpus[place].call(g, access, move |(a, b, c)| mix(call, [a, b], c)),
                    place => {
                        let device = [here, here, there][place - 2];
                        let work = move |reads: [&[u64]; 2], writes: &mut [u64]| mix(call, reads, writes);
                        queues[place - 2].call(g, access, move |(a, b, c)| device.work([a, b], c, work))
                    }
                };
                pages[page].push((call, of, parts));
            }
            let mut marks = None;
            for run in 0..12 {
                // Each page once, then at random.
                let page = if run < 3 { run } else { numbers.below(3) };
                assert_eq!(g.turn(page), !pages[page].is_empty());
                g.run()?;
                for (call, of, [part_a, part_b, part_c]) in pages[page].clone() {
                    let [a, b, c] = want.get_disjoint_mut(of)?;
                    mix(call, [&a[part_a], &b[part_b]], &mut c[part_c]);
                }
                for (memory, want) in memory.iter().zip(&want) {
                    assert_eq!(memory.host(g)?, want, "seed {seed}, run {run} of page {page}");
                }
                let made = devices.each_ref().map(|device| device.marks.get());
                if run >= 3 {
                    assert_eq!(*marks.get_or_insert(made), made, "seed {seed}, run {run} of page {page}");
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// `clear` drops the calls of the page the graph is at, and `replace` and `clear_pages` those of each page.
#[test]
fn clear_drops_a_pages_calls_and_replace_each_pages() -> Result {
    let mut cpu0 = cpu()?;
    let mut x = [0u64; 1];
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        let mut x = g.memory(&mut x[..])?;
        let write = |g: &mut Graph<'_, Fake>, x: &mut kernite_graph::Mem<[u64]>| {
            for page in [0, 1, 2] {
                assert!(!g.turn(page));
                cpu0.call(g, x.part_mut(..), move |x| append(x, page as u64 + 1));
            }
        };
        write(g, &mut x);
        g.turn(1);
        g.clear();
        assert!(!g.turn(1) && g.turn(2) && g.turn(0));
        g.run()?;
        assert_eq!(x.host(g)?, [1]);
        g.clear_pages();
        assert!(!g.turn(0) && !g.turn(1) && !g.turn(2));
        write(g, &mut x);
        g.replace(&mut x, vec![0u64; 2])?;
        assert!(!g.turn(0) && !g.turn(1) && !g.turn(2));
        Ok(())
    })
}

/// A call of another graph's memory makes each run of its page fail, and the runs of other pages make their calls.
#[test]
fn a_refused_call_fails_the_runs_of_its_page_alone() -> Result {
    let mut cpu0 = cpu()?;
    let (mut x, mut y) = ([0u64; 1], [0u64; 1]);
    let mut other = Graph::<Fake>::default();
    let y = other.memory(&mut y[..])?;
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        let mut x = g.memory(&mut x[..])?;
        g.turn(1);
        cpu0.call(g, y.part(..), |_| ());
        assert!(!g.turn(2));
        cpu0.call(g, x.part_mut(..), |x| append(x, 7));
        for _ in 0..2 {
            assert!(g.turn(1), "a page of a call refused is written");
            let Err(error) = g.run() else { return Err("a call of another graph's memory ran".into()) };
            assert!(error.to_string().ends_with(": the memory is another graph's"), "{error}");
            g.turn(2);
            g.run()?;
        }
        assert_eq!(x.host(g)?, [77]);
        Ok(())
    })
}
