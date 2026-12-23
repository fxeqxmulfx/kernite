//! Calls at CPUs, on real threads: which are made at once, in what order, on which thread, and what a call that fails
//! does to the run. Calls that must run at once send each other a message and wait for the other's: if one of them
//! waits for the other to end, none comes, and the test says that it hangs. No test holds a time.

use std::fs;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use kernite_graph::{Cpu, Error, Graph, Read, Timing};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// How long a call waits for another before it says that it hangs.
const HANG: Duration = Duration::from_secs(60);

/// Gives `write` a graph, which is dropped when it returns, so that what was lent to it is free again.
fn graph<'env, R>(write: impl FnOnce(&mut Graph<'env>) -> R) -> R {
    write(&mut Graph::new())
}

/// Two places: on the first of the CPUs that the test may run on, and on the last, which is the first where there is
/// one.
fn places() -> Result<[Cpu; 2]> {
    let cpus = kernite_cpu::cpus()?;
    let (first, last) = (cpus.first().ok_or("no CPU")?, cpus.last().ok_or("no CPU")?);
    Ok([Cpu::on(&[*first])?, Cpu::on(&[*last])?])
}

/// Two ends of which each sends to the other and waits for it: two calls that meet run at once.
fn meeting() -> [impl FnMut() -> Result + Send; 2] {
    fn end(to: Sender<()>, from: Receiver<()>) -> impl FnMut() -> Result + Send {
        move || {
            to.send(())?;
            from.recv_timeout(HANG).map_err(|_| "the calls do not run at once".into())
        }
    }
    let ((to_b, from_a), (to_a, from_b)) = (mpsc::channel(), mpsc::channel());
    [end(to_b, from_b), end(to_a, from_a)]
}

#[test]
fn calls_at_two_places_that_share_no_memory_run_at_once() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (mut x, mut y) = ([0; 4], [0; 4]);
    let [mut a, mut b] = meeting();
    graph(|g| -> Result {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let (mut x, mut y) = (g.memory(&mut x[..])?, g.memory(&mut y[..])?);
        cpu0.call(g, x.part_mut(..), move |x| {
            x.fill(1);
            a()
        });
        cpu1.call(g, y.part_mut(..), move |y| {
            y.fill(2);
            b()
        });
        // As often as it is run.
        (0..3).try_for_each(|_| Ok(g.run()?))
    })?;
    assert_eq!((x, y), ([1; 4], [2; 4]));
    Ok(())
}

#[test]
fn calls_that_only_read_what_they_share_run_at_once() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let mut x = [7; 4];
    let [mut a, mut b] = meeting();
    graph(|g| {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let x = g.memory(&mut x[..])?;
        cpu0.call(g, x.part(..), move |x| {
            assert_eq!(x, [7; 4]);
            a()
        });
        cpu1.call(g, x.part(..), move |x| {
            assert_eq!(x, [7; 4]);
            b()
        });
        g.run()
    })?;
    Ok(())
}

#[test]
fn parts_of_one_memory_that_do_not_overlap_are_written_at_once() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let mut x = [0; 5];
    let [mut a, mut b] = meeting();
    graph(|g| {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut x = g.memory(&mut x[..])?;
        cpu0.call(g, x.part_mut(..2), move |x| {
            x.fill(1);
            a()
        });
        cpu1.call(g, x.part_mut(2..=3), move |x| {
            x.fill(2);
            b()
        });
        g.run()
    })?;
    assert_eq!(x, [1, 1, 2, 2, 0]);
    Ok(())
}

/// One call is given parts of one memory that are split of a part of it, and split again: it reads some and writes the
/// others. A part split past its end keeps to itself, and what is past is an error, when the call is made.
#[test]
fn a_call_is_given_the_parts_that_one_part_is_split_in() -> Result {
    let [cpu0, cpu1] = places()?;
    let mut g = Graph::new();
    let (cpu0, cpu1) = (g.cpu(cpu0), g.cpu(cpu1));
    let mut x = g.memory(vec![1, 2, 3, 4, 5, 6, 7, 8])?;
    let (a, rest) = x.part_mut(1..7).split_at(2);
    let (b, c) = rest.split_at(2);
    cpu0.call(&mut g, (a, b, c), |(a, b, c)| (0..2).for_each(|i| c[i] = 10 * a[i] + b[i]));
    // It waits for what the call wrote, and only reads the first part.
    let (from, to) = x.part_mut(..).split_at(6);
    cpu1.call(&mut g, (Read::from(from), to), |(x, y): (&[i32], _)| y.copy_from_slice(&x[4..]));
    g.run()?;
    assert_eq!(x.host(&g)?, [1, 2, 3, 4, 5, 24, 5, 24]);
    g.clear();
    // The first of a part split past its end is the part, and none of the part beside it.
    let (a, b) = x.part_mut(..).split_at(5);
    let (all, _) = a.split_at(7);
    cpu0.call(&mut g, (all, b), |(all, b)| (all.fill(0), b.fill(1)).0);
    g.run()?;
    assert_eq!(x.host(&g)?, [0, 0, 0, 0, 0, 1, 1, 1]);
    g.clear();
    let (_, past) = x.part_mut(2..6).split_at(5);
    cpu0.call(&mut g, past, |_| ());
    let error = g.run().err().ok_or("run gave Ok")?;
    assert_eq!(error.why().to_string(), "a part from element 7 up to 6 of memory of 8 elements");
    Ok(())
}

/// A call finds what the calls before it wrote, at its place and at the other, and the calls after it find what it
/// wrote.
#[test]
fn each_call_finds_what_the_calls_before_it_wrote() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (mut x, mut steps) = ([1u64; 1], [0; 1]);
    graph(|g| -> Result {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let (mut x, mut steps) = (g.memory(&mut x[..])?, g.memory(&mut steps[..])?);
        for step in 0..1000 {
            // What a call works out depends on each of those before it, and on the order.
            let next = move |x: &mut [u64]| x[0] = x[0].wrapping_mul(31).wrapping_add(step);
            match step % 3 {
                0 => cpu0.call(g, x.part_mut(..), next),
                1 => cpu1.call(g, (x.part_mut(..), steps.part_mut(..)), move |(x, steps)| {
                    next(x);
                    steps[0] += 1;
                }),
                _ => cpu0.call(g, (x.part_mut(..),), move |(x,)| next(x)),
            };
        }
        for _ in 0..3 {
            x.host_mut(g)?[0] = 1;
            steps.host_mut(g)?[0] = 0;
            g.run()?;
            let want = (0..1000u64).fold(1u64, |x, step| x.wrapping_mul(31).wrapping_add(step));
            assert_eq!((x.host(g)?, steps.host(g)?), (&[want][..], &[333][..]));
        }
        Ok(())
    })
}

/// Which CPUs the calling thread may run on, as Linux lists them, if it does: `3`.
fn allowed() -> Option<String> {
    let status = fs::read_to_string("/proc/thread-self/status").ok()?;
    Some(status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?.trim().to_string())
}

/// What each call of a test says of itself, in order.
#[derive(Default)]
struct Log(Mutex<Vec<String>>);

impl Log {
    fn say(&self, what: impl Into<String>) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push(what.into());
    }

    fn said(&self) -> Vec<String> {
        std::mem::take(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[test]
fn a_place_makes_its_calls_in_order_on_one_thread_that_is_on_the_first_of_its_cpus() -> Result {
    let cpus = kernite_cpu::cpus()?;
    let last = *cpus.last().ok_or("no CPU")?;
    let mut cpu0 = Cpu::on(&[last])?;
    let log = Log::default();
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        for call in 0..100 {
            let log = &log;
            cpu0.call(g, (), move |()| {
                let thread = thread::current();
                let (name, allowed) = (thread.name().unwrap_or("no name"), allowed());
                log.say(format!("{call} on {name} {:?}, {allowed:?}", thread.id()));
            });
        }
        g.run()?;
        let first = log.said();
        let said: Vec<&str> = first.iter().filter_map(|line| line.split_once(' ')).map(|(_, rest)| rest).collect();
        let numbers: Vec<&str> = first.iter().filter_map(|line| line.split(' ').next()).collect();
        assert_eq!(numbers, (0..100).map(|call| call.to_string()).collect::<Vec<_>>());
        assert!(said.iter().all(|line| *line == said[0]), "{said:?}");
        assert!(said[0].starts_with(&format!("on calls on CPU {last} ")), "{}", said[0]);
        match allowed() {
            Some(_) => assert!(said[0].ends_with(&format!("{:?}", Some(last.to_string()))), "{}", said[0]),
            None => eprintln!("no /proc/thread-self: the CPU is not checked"),
        }
        g.run()?;
        assert_eq!(log.said(), first, "the next run, on the same thread");
        Ok(())
    })
}

#[test]
fn a_call_launches_a_kernel_on_the_grid_of_its_place_a_thread_on_each_of_its_cpus() -> Result {
    let cpus = kernite_cpu::cpus()?;
    let on: Vec<usize> = cpus.iter().copied().rev().take(3).collect();
    let mut cpu0 = Cpu::on(&on)?;
    let threads_of_it = on.len();
    let threads = Log::default();
    let threads = &threads;
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        cpu0.call(g, (), move |()| -> Result<(), kernite_cpu::Error> {
            let (outbox, inbox) = mpsc::channel();
            let outbox = Mutex::new(outbox);
            kernite_cpu::launch(cpu0.grid(1, threads_of_it), move |place| {
                let outbox = outbox.lock().unwrap_or_else(PoisonError::into_inner);
                let _ = outbox.send((place.tid()[0], place.ntid()[0], allowed()));
            })?;
            let mut said: Vec<_> = inbox.try_iter().collect();
            said.sort();
            said.into_iter().for_each(|said| threads.say(format!("{said:?}")));
            Ok(())
        });
        Ok(g.run()?)
    })?;
    let want = on.iter().enumerate().map(|(thread, cpu)| {
        let cpu = allowed().map(|_| cpu.to_string());
        format!("{:?}", (thread, on.len(), cpu))
    });
    assert_eq!(threads.said(), want.collect::<Vec<_>>());
    Ok(())
}

/// A launch on another grid moves the place's thread, as it moves any, until the next launch on the place's own.
#[test]
fn a_launch_on_another_grid_moves_the_places_thread_until_the_next_on_its_own() -> Result {
    let cpus = kernite_cpu::cpus()?;
    let (first, mine) = (*cpus.first().ok_or("no CPU")?, allowed());
    let (mut cpu0, log) = (Cpu::on(&[first])?, Log::default());
    let log = &log;
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        cpu0.call(g, (), move |()| {
            log.say(format!("{:?}", allowed()));
            kernite_cpu::launch(kernite_cpu::Grid::new(1, 1), |_| ())
        });
        cpu0.call(g, (), move |()| {
            log.say(format!("{:?}", allowed()));
            kernite_cpu::launch(cpu0.grid(1, 1), |_| ())
        });
        cpu0.call(g, (), move |()| log.say(format!("{:?}", allowed())));
        Ok(g.run()?)
    })?;
    let placed = mine.as_ref().map(|_| first.to_string());
    assert_eq!(log.said(), [&placed, &mine, &placed].map(|cpus| format!("{cpus:?}")));
    Ok(())
}

/// The graph is run again from its first call, with the calls written since the last run, and finds what that left, and
/// what the host wrote between.
#[test]
fn a_graph_is_run_again_with_the_calls_written_since() -> Result {
    let [mut cpu0, _] = places()?;
    let mut x = [0; 3];
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        g.run()?;
        let mut x = g.memory(&mut x[..])?;
        assert_eq!((x.len(), x.is_empty(), g.memory(&mut [0; 0][..])?.is_empty()), (3, false, true));
        cpu0.call(g, x.part_mut(1..), |x| x.iter_mut().for_each(|x| *x += 1));
        g.run()?;
        g.run()?;
        assert_eq!(x.host(g)?, [0, 2, 2]);
        x.host_mut(g)?[2] = 5;
        cpu0.call(g, x.part_mut(..=1), |x| x.iter_mut().for_each(|x| *x *= 10));
        g.run()?;
        assert_eq!(x.host(g)?, [0, 30, 6]);
        Ok(())
    })?;
    assert_eq!(x, [0, 30, 6], "what the graph left");
    Ok(())
}

/// A timed run makes the calls, and gives of each where it is written, its name, if it has one, its place, and when it
/// began and ended: one that waits for another began once that had ended.
#[test]
fn a_timed_run_gives_when_each_call_began_and_ended() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (mut x, mut line) = ([0; 1], 0);
    let timings = graph(|g| -> Result<Vec<Timing>> {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut x = g.memory(&mut x[..])?;
        line = line!() + 2;
        for _ in 0..3 {
            cpu0.labeled("one").call(g, x.part_mut(..), |x| x[0] = x[0] * 10 + 1);
            cpu1.call(g, x.part_mut(..), |x| x[0] = x[0] * 10 + 2);
        }
        g.run()?;
        assert_eq!(x.host(g)?, [121212]);
        x.host_mut(g)?[0] = 0;
        Ok(g.run_timed()?)
    })?;
    assert_eq!(x, [121212]);
    let of = |place| timings.iter().filter(move |timing| timing.place == place);
    assert_eq!([of(0).count(), of(1).count(), timings.len()], [3, 3, 6]);
    for timing in &timings {
        assert_eq!(timing.at.file(), file!());
        assert_eq!((&*timing.label, timing.at.line()), [("one", line), ("", line + 1)][timing.place]);
    }
    // By turns: each began once the one before it had ended, and ended after it began.
    let times: Vec<Duration> = of(0).zip(of(1)).flat_map(|(a, b)| [a.began, a.ended, b.began, b.ended]).collect();
    assert!(times.is_sorted(), "{timings:?}");
    Ok(())
}

/// Of two calls of a timed run, the first is the one that began first, though the other ended before it.
#[test]
fn the_calls_of_a_timed_run_that_began_first_are_first() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let ((begins, begun), (ends, ended)) = (mpsc::channel(), mpsc::channel());
    let timings = graph(|g| {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        cpu0.call(g, (), move |()| -> Result {
            begins.send(())?;
            Ok(ended.recv_timeout(HANG)?)
        });
        // The second of these begins once that call has begun, and has ended when the third lets that call end.
        cpu1.call(g, (), move |()| begun.recv_timeout(HANG));
        cpu1.call(g, (), |()| ());
        cpu1.call(g, (), move |()| ends.send(()));
        g.run_timed()
    })?;
    assert!(timings.len() == 4 && timings.is_sorted_by_key(|timing| timing.began), "{timings:?}");
    Ok(())
}

/// A call that fails once, and the calls that count what is made beside it.
#[test]
fn a_call_that_returns_an_error_ends_the_run_and_the_error_says_where_it_was_written() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (mut x, made, runs) = ([0; 1], AtomicUsize::new(0), AtomicUsize::new(0));
    let (mut line, made, runs) = (0, &made, &runs);
    let e = graph(|g| -> Result<Error> {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut x = g.memory(&mut x[..])?;
        line = line!() + 1;
        cpu0.call(g, x.part_mut(..), |_| match runs.fetch_add(1, SeqCst) {
            0 => Err("it is the first run"),
            _ => Ok(()),
        });
        cpu0.call(g, (), |()| _ = made.fetch_add(1, SeqCst));
        cpu1.call(g, x.part(..), |_| _ = made.fetch_add(10, SeqCst));
        let e = g.run().err().ok_or("run gave Ok")?;
        assert_eq!(made.load(SeqCst), 0, "a call was made after the one that failed, or beside it");
        g.run()?;
        assert_eq!(made.load(SeqCst), 11, "the calls of the second run");
        Ok(e)
    })?;
    assert_eq!(e.to_string(), format!("the call at {}:{line}:14: it is the first run", file!()));
    assert_eq!(e.why().to_string(), "it is the first run");
    Ok(())
}

/// A call that has begun runs to its end when one at another place fails, and a call that waits for both is not made.
#[test]
fn the_calls_that_have_begun_when_one_fails_run_to_their_end_and_no_other_begins() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (mut x, log) = ([0; 1], Log::default());
    let (log, (begins, begun), (fails, failed)) = (&log, mpsc::channel(), mpsc::channel());
    let e = graph(|g| -> Result<Error> {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut x = g.memory(&mut x[..])?;
        cpu0.call(g, x.part_mut(..), move |x| -> Result {
            begins.send(())?;
            failed.recv_timeout(HANG)?;
            x[0] = 1;
            log.say("to its end");
            Ok(())
        });
        cpu1.call(g, (), move |()| -> Result {
            begun.recv_timeout(HANG)?;
            fails.send(())?;
            Err("it fails".into())
        });
        cpu1.call(g, x.part(..), |_| log.say("after both"));
        Ok(g.run().err().ok_or("run gave Ok")?)
    })?;
    assert!(e.to_string().ends_with(": it fails"), "{e}");
    assert_eq!(log.said(), ["to its end"]);
    assert_eq!(x, [1]);
    Ok(())
}

#[test]
fn a_call_that_panics_ends_the_run_with_its_panic_in_the_caller_and_the_places_work_on() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (mut x, made, panics) = ([0; 1], AtomicUsize::new(0), AtomicUsize::new(0));
    let (made, panics) = (&made, &panics);
    graph(|g| -> Result {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut x = g.memory(&mut x[..])?;
        cpu0.call(g, x.part_mut(..), |_| {
            if panics.fetch_add(1, SeqCst) == 0 {
                // Without the message that a hook would print.
                panic::resume_unwind(Box::new("the call panics"));
            }
        });
        cpu1.call(g, x.part(..), |_| _ = made.fetch_add(1, SeqCst));
        let panicked = panic::catch_unwind(AssertUnwindSafe(|| g.run())).err().ok_or("run did not panic")?;
        assert_eq!(panicked.downcast_ref(), Some(&"the call panics"));
        assert_eq!(made.load(SeqCst), 0, "a call was made after the one that panicked");
        g.run()?;
        assert_eq!(made.load(SeqCst), 1, "the calls of the second run");
        Ok(())
    })
}

/// A part past the end of its memory, or that ends before it starts, is an error of its call's, which is not made. No
/// part of no element is.
#[test]
fn a_part_that_the_memory_does_not_have_is_an_error_of_the_call() -> Result {
    let [mut cpu0, _] = places()?;
    let (mut x, made) = ([0u8; 10], AtomicUsize::new(0));
    let made = &made;
    let mut error = |from, to| -> Result<String> {
        let e = graph(|g| {
            let cpu0 = g.cpu(&mut cpu0);
            let mut x = g.memory(&mut x[..])?;
            cpu0.call(g, x.part(from..to), |_| _ = made.fetch_add(1, SeqCst));
            cpu0.call(g, x.part_mut(from..to), |_| _ = made.fetch_add(1, SeqCst));
            g.run()
        });
        Ok(e.err().ok_or("run gave Ok")?.why().to_string())
    };
    assert_eq!(error(5, 11)?, "a part from element 5 up to 11 of memory of 10 elements");
    assert_eq!(error(11, 11)?, "a part from element 11 up to 11 of memory of 10 elements");
    assert_eq!(error(4, 3)?, "a part from element 4 up to 3 of memory of 10 elements");
    assert_eq!(made.load(SeqCst), 0, "a call was made");
    graph(|g| -> Result {
        let cpu0 = g.cpu(&mut cpu0);
        let mut x = g.memory(&mut x[..])?;
        cpu0.call(g, x.part(10..), |x| _ = made.fetch_add(1 + x.len(), SeqCst));
        cpu0.call(g, x.part_mut(3..3), |x| _ = made.fetch_add(1 + x.len(), SeqCst));
        Ok(g.run()?)
    })?;
    assert_eq!(made.load(SeqCst), 2, "the calls of no element");
    Ok(())
}

/// A call at another graph's place, or of another's memory, is an error of each run, which makes no call, and says
/// where the first such was written. The host is refused another graph's memory.
#[test]
fn what_is_another_graphs_is_an_error_of_the_run_and_of_the_host() -> Result {
    let [cpu0, cpu1] = places()?;
    let (mut g, mut other) = (Graph::new(), Graph::new());
    let (cpu0, cpu1) = (g.cpu(cpu0), other.cpu(cpu1));
    let (mut x, mut y) = (g.memory(vec![1; 4])?, other.memory(vec![2; 4])?);
    let (made, at) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let (made, line) = (&made, &at);
    let mut g = {
        let mut g = g;
        cpu0.call(&mut g, x.part(..), |_| _ = made.fetch_add(1, SeqCst));
        line.store(line!() as usize + 1, SeqCst);
        cpu0.call(&mut g, (x.part_mut(..), y.part_mut(..)), |_| _ = made.fetch_add(1, SeqCst));
        cpu1.call(&mut g, (), |()| _ = made.fetch_add(1, SeqCst));
        g
    };
    let want = format!("the call at {}:{}:14: the memory is another graph's", file!(), line.load(SeqCst));
    for _ in 0..2 {
        assert_eq!(g.run().err().ok_or("run gave Ok")?.to_string(), want);
        assert_eq!(g.run_timed().err().ok_or("run_timed gave Ok")?.to_string(), want);
    }
    let mut third = Graph::new();
    let at = line!() + 1;
    cpu0.call(&mut third, (), |()| _ = made.fetch_add(1, SeqCst));
    let want = format!("the call at {}:{at}:10: the place is another graph's", file!());
    assert_eq!(third.run().err().ok_or("run gave Ok")?.to_string(), want);
    assert_eq!(made.load(SeqCst), 0, "a call was made");
    other.run()?;

    let want = "the memory is another graph's";
    assert_eq!(x.host(&other).err().ok_or("host gave Ok")?.to_string(), want);
    assert_eq!(y.host_mut(&g).err().ok_or("host_mut gave Ok")?.to_string(), want);
    assert_eq!((x.host_mut(&g)?, y.host(&other)?), (&mut [1; 4][..], &[2; 4][..]));
    Ok(())
}

/// A call after another at the other place, of no memory that both reach, begins once that has ended, in each run: each
/// of a chain sees what the one before it left in what both closures hold.
#[test]
fn a_call_after_another_waits_for_it_where_no_memory_says_so() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let (held, mut seen) = (Arc::new(AtomicUsize::new(0)), [0; 1]);
    graph(|g| -> Result {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut seen = g.memory(&mut seen[..])?;
        let mut last = None;
        for step in 1..=200 {
            let held = Arc::clone(&held);
            let at = if step % 2 == 0 { cpu0 } else { cpu1 };
            let bump = move || {
                // A call that ran beside the one before it would find what that one had not yet left.
                let found = held.load(SeqCst);
                thread::yield_now();
                held.store(found * 3 % 1_000_003 + step, SeqCst);
            };
            last = Some(match step {
                200 => at.after(last).call(g, seen.part_mut(..), move |seen| {
                    bump();
                    seen[0] = 1;
                }),
                _ => at.after(last).labeled(format!("step {step}")).call(g, (), move |()| bump()),
            });
        }
        let want = (1..=200).fold(0, |held, step| held * 3 % 1_000_003 + step);
        for _ in 0..20 {
            held.store(0, SeqCst);
            g.run()?;
            assert_eq!(held.load(SeqCst), want);
        }
        let listed = g.calls();
        assert_eq!(listed.len(), 200);
        for (i, call) in listed.iter().enumerate().skip(1) {
            assert_eq!(call.waits, [listed[i - 1].call], "call {i} waits for the one before it alone");
            assert_eq!(call.label, if i == 199 { String::new() } else { format!("step {}", i + 1) });
        }
        Ok(())
    })?;
    assert_eq!(seen, [1]);
    Ok(())
}

/// A call after one that is not of the page's calls is refused, and so is each run of the page: one of another graph,
/// of another page, or one that was dropped. One of a page that the graph turned from and back to is of its calls.
#[test]
fn a_call_after_one_of_other_calls_is_an_error_of_the_run() -> Result {
    let [cpu0, cpu1] = places()?;
    let (mut g, mut other) = (Graph::new(), Graph::new());
    let (cpu0, cpu1) = (g.cpu(cpu0), other.cpu(cpu1));
    let theirs = cpu1.call(&mut other, (), |()| {});
    let first = cpu0.call(&mut g, (), |()| {});
    g.turn(1);
    let line = line!() + 1;
    cpu0.labeled("late").after([first]).call(&mut g, (), |()| {});
    let want = format!("the call at {}:{line}:41 (late): a call it is after is not of the page's calls", file!());
    assert_eq!(g.run().err().ok_or("run gave Ok")?.to_string(), want);
    g.clear();
    let mine = cpu0.call(&mut g, (), |()| {});
    cpu0.after([mine, theirs]).call(&mut g, (), |()| {});
    assert!(g.run().is_err(), "a call after another graph's");
    g.clear();
    let mine = cpu0.call(&mut g, (), |()| {});
    g.clear();
    cpu0.after([mine]).call(&mut g, (), |()| {});
    assert!(g.run().is_err(), "a call after one that was dropped");
    g.turn(0);
    let again = cpu0.after([first]).call(&mut g, (), |()| {});
    g.run()?;
    assert_eq!(g.calls().iter().map(|listed| listed.call).collect::<Vec<_>>(), [first, again]);
    other.run()?;
    Ok(())
}

/// The DOT of a graph has a cluster of each place, its calls by their labels and where they are written, in their
/// order, and an arrow to each from those of the other place it waits for.
#[test]
fn the_dot_of_a_graph_draws_its_calls_and_what_they_wait_for() -> Result {
    let [cpu0, cpu1] = places()?;
    let mut g = Graph::new();
    let (cpu0, cpu1) = (g.cpu(cpu0), g.cpu(cpu1));
    let mut x = g.memory(vec![0; 4])?;
    let line = line!() + 1;
    cpu0.labeled("fill \"x\"").call(&mut g, x.part_mut(..), |x| x.fill(1));
    cpu1.call(&mut g, x.part(..), |_| {});
    cpu0.labeled("again").call(&mut g, x.part_mut(..), |x| x.fill(2));
    let at = |line, column| format!("{}:{line}:{column}", file!());
    let lines: Vec<String> = vec![
        "digraph {".into(),
        "    subgraph cluster_0 {".into(),
        "        label = \"place 0\";".into(),
        format!("        \"0.1\" [label = \"fill \\\"x\\\"\\n{}\"];", at(line, 32)),
        format!("        \"0.2\" [label = \"again\\n{}\"];", at(line + 2, 27)),
        "        \"0.1\" -> \"0.2\" [style = dotted];".into(),
        "    }".into(),
        "    subgraph cluster_1 {".into(),
        "        label = \"place 1\";".into(),
        format!("        \"1.1\" [label = \"{}\"];", at(line + 1, 10)),
        "    }".into(),
        "    \"0.1\" -> \"1.1\";".into(),
        "    \"1.1\" -> \"0.2\";".into(),
        "}\n".into(),
    ];
    assert_eq!(g.dot(), lines.join("\n"));
    Ok(())
}

/// A graph's memory is what it is given, a `Vec` or a box say, or what it is lent, and that is free again once the
/// graph is dropped.
#[test]
fn a_graph_has_what_it_is_given_and_what_it_is_lent() -> Result {
    let [mut cpu0, _] = places()?;
    let (mut x, mut array) = (vec![1], [2; 3]);
    let mut g = Graph::new();
    let place = g.cpu(&mut cpu0);
    let (mut x_of, mut array_of) = (g.memory(&mut x[..])?, g.memory(&mut array[..])?);
    let (mut vec, mut boxed) = (g.memory(vec![3; 2])?, g.memory(Box::<[i32]>::from([4; 4]))?);
    for of in [&mut x_of, &mut array_of, &mut vec, &mut boxed] {
        place.call(&mut g, of.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 10));
    }
    g.run()?;
    assert_eq!((vec.host(&g)?, boxed.host(&g)?), (&[30; 2][..], &[40; 4][..]));
    drop(g);
    assert_eq!((x, array), (vec![10], [20; 3]));

    // The place that was lent is free too, for another graph.
    let mut g = Graph::new();
    let place = g.cpu(&mut cpu0);
    let mut x = g.memory(vec![0])?;
    place.call(&mut g, x.part_mut(..), |x| x[0] = 5);
    g.run()?;
    assert_eq!(x.host(&g)?, [5]);
    Ok(())
}

/// Says what it is when it is dropped.
struct Says(&'static str, Sender<&'static str>);

impl Drop for Says {
    fn drop(&mut self) {
        let _ = self.1.send(self.0);
    }
}

/// A graph that is moved finds its memory where it was. The calls of a graph that is cleared are dropped, with what
/// they have, and it has no error of theirs. Its places make the calls written after, which find what those before have
/// left.
#[test]
fn a_graph_that_is_cleared_has_its_places_and_memory_and_no_call() -> Result {
    let [cpu0, cpu1] = places()?;
    let (mut g, mut other, has) = (Graph::new(), Graph::new(), Arc::new(()));
    let (cpu0, cpu1) = (g.cpu(cpu0), g.cpu(cpu1));
    let (mut x, not_mine) = (g.memory(vec![0; 4])?, other.memory(vec![0])?);
    for cpu in [cpu0, cpu1] {
        let has = Arc::clone(&has);
        cpu.call(&mut g, x.part_mut(..), move |x| {
            let _ = &has;
            x.iter_mut().for_each(|x| *x += 1);
        });
    }
    g.run()?;
    cpu0.call(&mut g, not_mine.part(..), |_| ());
    assert!(g.run().is_err(), "a call of another graph's memory");
    assert_eq!(Arc::strong_count(&has), 3);

    g.clear();
    assert_eq!(Arc::strong_count(&has), 1);
    g.run()?;
    assert_eq!(x.host(&g)?, [2; 4], "what the calls left, of which there are none now");
    cpu1.call(&mut g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x += 1));
    cpu0.call(&mut g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x *= 10));
    g.run()?;
    assert_eq!(x.host(&g)?, [30; 4]);
    Ok(())
}

#[test]
fn a_graph_is_moved_between_its_runs() -> Result {
    let [cpu0, cpu1] = places()?;
    let mut g = Graph::new();
    let places = [g.cpu(cpu0), g.cpu(cpu1)];
    let mut x = g.memory(vec![1; 100])?;
    for place in places {
        place.call(&mut g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x += 1));
    }
    g.run()?;
    let mut moved = Box::new((x, g));
    moved.1.run()?;
    let (mut x, mut g) = *moved;
    // Memory that joins now moves what the graph has of the first.
    for _ in 0..100 {
        g.memory(vec![0; 1])?;
    }
    assert_eq!(x.host(&g)?, [5; 100]);
    x.host_mut(&g)?.fill(0);
    g.run()?;
    assert_eq!(x.host(&g)?, [2; 100]);
    Ok(())
}

/// A graph drops what it has when it is dropped, its calls before its memory, and lets go of nothing before.
#[test]
fn a_graph_drops_its_calls_and_then_its_memory() -> Result {
    let [cpu0, _] = places()?;
    let (says, said) = mpsc::channel();
    let mut g = Graph::new();
    let cpu0 = g.cpu(cpu0);
    let x = g.memory(vec![Says("the first of the memory", says.clone()), Says("the second", says.clone())])?;
    let call = Says("the call", says);
    cpu0.call(&mut g, x.part(..), move |x| {
        let call = &call;
        assert_eq!((x.len(), call.0), (2, "the call"));
    });
    g.run()?;
    assert!(said.try_recv().is_err(), "something was dropped while the graph is there");
    drop(g);
    assert_eq!(said.try_iter().collect::<Vec<_>>(), ["the call", "the first of the memory", "the second"]);
    Ok(())
}

/// Memory that is replaced is dropped once the calls are, before `replace` returns, and the calls written after reach
/// what took its place, of its own length. Another graph's memory is an error, which drops what was to take its place
/// and leaves the graph as it was.
#[test]
fn memory_that_is_replaced_is_dropped_after_the_calls_and_those_written_after_reach_the_new() -> Result {
    let [cpu0, cpu1] = places()?;
    let (says, said) = mpsc::channel();
    let (mut g, mut other, made) = (Graph::new(), Graph::new(), AtomicUsize::new(0));
    let (cpu0, made) = (g.cpu(cpu0), &made);
    let mut g = {
        let mut g = g;
        let mut x = g.memory(vec![Says("the old memory", says.clone())])?;
        let call = Says("the call", says.clone());
        cpu0.call(&mut g, x.part(..), move |x| {
            let _ = &call;
            assert_eq!(x.len(), 1);
            made.fetch_add(1, SeqCst);
        });
        let (_cpu1, mut y) = (other.cpu(cpu1), other.memory(vec![0; 3])?);
        let error = g.replace(&mut y, vec![0; 5]).err().ok_or("replace gave Ok")?;
        assert_eq!(error.to_string(), "the memory is another graph's");
        assert_eq!((y.len(), y.host(&other)?), (3, &[0; 3][..]));
        g.run()?;
        assert_eq!(made.load(SeqCst), 1, "the call is there");
        assert!(said.try_recv().is_err(), "something was dropped by a replace that failed");

        g.replace(&mut x, vec![Says("the new memory", says.clone()), Says("its second", says)])?;
        assert_eq!(said.try_iter().collect::<Vec<_>>(), ["the call", "the old memory"]);
        g.run()?;
        assert_eq!((made.load(SeqCst), x.len()), (1, 2));
        cpu0.call(&mut g, x.part(..), |x| assert_eq!([x[0].0, x[1].0], ["the new memory", "its second"]));
        g.run()?;
        g
    };
    g.run()?;
    drop(g);
    assert_eq!(said.try_iter().collect::<Vec<_>>(), ["the new memory", "its second"]);
    Ok(())
}

/// Of more than 12 parts, a call is given a tuple of tuples.
#[test]
fn a_call_is_given_the_parts_of_a_tuple_of_tuples() -> Result {
    let [mut cpu0, _] = places()?;
    let (mut x, mut y) = ([1, 2, 3, 4], [0; 2]);
    graph(|g| {
        let cpu0 = g.cpu(&mut cpu0);
        let (x, mut y) = (g.memory(&mut x[..])?, g.memory(&mut y[..])?);
        cpu0.call(g, ((x.part(..1), x.part(1..)), y.part_mut(1..)), |((a, b), y)| y[0] = a.len() + b.len() * 10);
        g.run()
    })?;
    assert_eq!(y, [0, 31]);
    Ok(())
}

#[test]
fn a_call_reads_several_parts_of_one_memory_and_writes_another() -> Result {
    let [mut cpu0, _] = places()?;
    let (mut x, mut y) = ([1, 2, 3, 4], [0; 2]);
    graph(|g| {
        let cpu0 = g.cpu(&mut cpu0);
        let (x, mut y) = (g.memory(&mut x[..])?, g.memory(&mut y[..])?);
        cpu0.call(g, (x.part(..2), x.part(1..), y.part_mut(..)), |(a, b, y)| {
            y[0] = a.iter().sum();
            y[1] = b.iter().sum();
        });
        g.run()
    })?;
    assert_eq!(y, [3, 9]);
    Ok(())
}

/// A call runs a graph of its own, at places of its own.
#[test]
fn a_call_runs_a_graph() -> Result {
    let [mut cpu0, mut cpu1] = places()?;
    let mut x = [0; 2];
    graph(|g| {
        let cpu0 = g.cpu(&mut cpu0);
        let mut x = g.memory(&mut x[..])?;
        let cpu1 = &mut cpu1;
        cpu0.call(g, x.part_mut(..), move |x| {
            graph(|g| {
                let cpu1 = g.cpu(&mut *cpu1);
                let mut x = g.memory(x)?;
                cpu1.call(g, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x += 1));
                g.run()
            })
        });
        g.run()?;
        g.run()
    })?;
    assert_eq!(x, [2; 2]);
    Ok(())
}

#[test]
fn a_place_of_no_cpu_of_one_twice_or_of_one_that_the_thread_may_not_run_on_is_an_error() -> Result {
    let cpus = kernite_cpu::cpus()?;
    let first = *cpus.first().ok_or("no CPU")?;
    let error = |on: &[usize]| -> Result<String> { Ok(Cpu::on(on).err().ok_or("on gave Ok")?.to_string()) };
    assert_eq!(error(&[])?, "each block has one thread at least, and this grid's have none");
    let twice = format!(
        "threads 0 and 1 of the grid are both placed on CPU {first}, and a thread that waits needs a CPU of its own"
    );
    if cpus.len() > 1 {
        assert_eq!(error(&[first, first])?, twice);
    }
    let said = error(&[1 << 20])?;
    let start = "thread 0 of the grid is placed on CPU 1048576, and the caller's thread may run on CPUs ";
    assert!(said.starts_with(start), "{said}");
    Ok(())
}

/// The thread of a place ends when the place is dropped, with the graph that was given it say, and with it what it
/// kept.
#[test]
fn the_thread_of_a_place_ends_when_the_place_is_dropped() -> Result {
    thread_local! {
        static KEPT: std::cell::RefCell<Option<Says>> = const { std::cell::RefCell::new(None) };
    }
    for spin in [Duration::ZERO, HANG] {
        for given in [false, true] {
            let [cpu0, _] = places()?;
            let mut cpu0 = cpu0.spin(spin);
            let (ended, ends) = mpsc::channel();
            let keep = move |()| KEPT.set(Some(Says("the thread", ended.clone())));
            match given {
                true => {
                    let mut g = Graph::new();
                    g.cpu(cpu0).call(&mut g, (), keep);
                    g.run()?;
                    assert!(ends.try_recv().is_err(), "the thread ended with the run");
                }
                false => {
                    graph(|g| {
                        g.cpu(&mut cpu0).call(g, (), keep);
                        g.run()
                    })?;
                    assert!(ends.try_recv().is_err(), "the thread ended with the graph, which was lent the place");
                    drop(cpu0);
                }
            }
            ends.recv_timeout(HANG).map_err(|_| "the thread runs on, its place dropped")?;
        }
    }
    Ok(())
}

/// The threads of a place wait asleep, with no time to spin, and are woken.
#[test]
fn places_that_do_not_spin_are_woken() -> Result {
    let [cpu0, cpu1] = places()?;
    let (mut cpu0, mut cpu1) = (cpu0.spin(Duration::ZERO), cpu1.spin(Duration::ZERO));
    let mut x = [0; 1];
    graph(|g| -> Result {
        let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
        let mut x = g.memory(&mut x[..])?;
        for call in 0..100 {
            [cpu0, cpu1][call % 2].call(g, x.part_mut(..), |x| x[0] += 1);
        }
        (0..10).try_for_each(|_| Ok(g.run()?))
    })?;
    assert_eq!(x, [1000]);
    Ok(())
}

/// What a graph holds, its env, is lent to the calls that `write` writes, at a place of their own thread too, as the
/// graph is moved; it changes, with the calls of each page dropped, by `env_mut`; and it is dropped after the calls,
/// which still have it as they are dropped.
#[test]
fn what_a_graph_holds_is_lent_to_its_calls_until_they_are_dropped() -> Result {
    /// Says when it is dropped, and what it holds then.
    struct Held(Vec<u64>, Arc<Mutex<Vec<String>>>);
    impl Drop for Held {
        fn drop(&mut self) {
            self.1.lock().unwrap_or_else(PoisonError::into_inner).push(format!("env {:?}", self.0));
        }
    }
    /// Says when the call that has it is dropped, and what the env holds then.
    struct Seen<'e>(&'e Held);
    impl Drop for Seen<'_> {
        fn drop(&mut self) {
            self.0.1.lock().unwrap_or_else(PoisonError::into_inner).push(format!("call {:?}", self.0.0));
        }
    }
    let [cpu0, _] = places()?;
    let said = Arc::new(Mutex::new(vec![]));
    let mut g: Graph<'static, _, Held> = Graph::new().with(Held(vec![2, 3], said.clone()));
    let cpu0 = g.cpu(cpu0);
    let mut x = g.memory(vec![1u64; 2])?;
    g.write(|held, g| {
        let seen = Seen(held);
        cpu0.call(g, &mut x, move |x| x.iter_mut().zip(&seen.0.0).for_each(|(x, by)| *x *= by));
        assert_eq!(g.env().0, [2, 3]);
    });
    let mut moved = Box::new(g);
    moved.run()?;
    assert_eq!(x.host(&moved)?, [2, 3]);
    moved.env_mut().0 = vec![5, 7];
    assert_eq!(*said.lock().unwrap_or_else(PoisonError::into_inner), ["call [2, 3]"]);
    moved.run()?;
    assert_eq!(x.host(&moved)?, [2, 3], "env_mut dropped the calls");
    moved.write(|held, g| {
        let seen = Seen(held);
        cpu0.call(g, &mut x, move |x| x.iter_mut().zip(&seen.0.0).for_each(|(x, by)| *x *= by));
    });
    moved.run()?;
    assert_eq!(x.host(&moved)?, [10, 21]);
    drop(moved);
    let said = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
    assert_eq!(said, ["call [2, 3]", "call [5, 7]", "env [5, 7]"]);
    Ok(())
}
