//! A launch of blocks: the kernel runs once for each thread of each block, on the threads of a grid, which take the
//! next block when they end one, and the launch returns once the last block has ended. What a thread that comes late
//! does, which needs a thread kernite does not start, is in the tests of the crate's own.

use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Barrier, Mutex, PoisonError, mpsc};
use std::{fs, panic, thread};

use kernite_cpu::{Grid, Place, cpus, launch, most};

mod waits;
use waits::{HANG, Result, asleep, me, until};

/// A grid of `blocks` blocks of a thread, along x, placed on `on` if it says.
fn blocks_of<'a>(blocks: usize, on: Option<&'a [usize]>) -> Grid<'a> {
    let grid = Grid::new(blocks, 1);
    on.map_or(grid, |on| grid.on(on))
}

/// The kernel runs once for each block, and for no other: 0, 1, 7, a thousand and a million blocks, on the threads that
/// the system places, and on 1, 2, 6 and 12 CPUs. A grid of more CPUs than the process runs at once is left out, and
/// says so.
#[test]
fn each_block_runs_once() -> Result {
    let (most, on) = (most()?, cpus()?);
    let mut grids = vec![(String::from("the system's threads"), None)];
    for threads in [1, 2, 6, 12] {
        match on.get(..threads).filter(|_| threads <= most) {
            Some(placed) => grids.push((format!("{threads} CPUs"), Some(placed))),
            None => eprintln!("{threads} threads: skipped, the process runs {most} at once"),
        }
    }
    for (how, on) in grids {
        for blocks in [0, 1, 7, 1000, 1_000_000] {
            let seen: Vec<AtomicU8> = (0..blocks).map(|_| AtomicU8::new(0)).collect();
            let stray = AtomicU64::new(0);
            launch(blocks_of(blocks, on), |place| match seen.get(place.ctaid()[0]) {
                Some(seen) => _ = seen.fetch_add(1, Relaxed),
                None => _ = stray.fetch_add(1, Relaxed),
            })?;
            let once = seen.iter().filter(|seen| seen.load(Relaxed) == 1).count();
            assert_eq!(once, blocks, "{how}, {blocks} blocks: blocks that ran once");
            assert_eq!(stray.load(Relaxed), 0, "{how}, {blocks} blocks: blocks that ran, with an index of no block");
        }
    }
    Ok(())
}

/// Where a thread is, as its place says it: `ctaid`, `nctaid`, `tid` and `ntid`.
type Where = ([usize; 3], [usize; 3], [usize; 3], [usize; 3]);

/// Each thread of each block runs once, given which block of how many and which thread of how many it is, along x, y
/// and z; and a block's threads run at once, each waiting until all of its block have come, on the grid's threads
/// `n * k` to `n * k + n - 1` for some `k`, which is the block's number where it is one block, or one of blocks of
/// several threads no more of which there are than run at once. The grids are of blocks and threads along each axis,
/// on the threads the system places and on 12 and 13 CPUs, where the process runs as many.
#[test]
fn each_thread_of_each_block_runs_once_beside_the_others_of_its_block() -> Result {
    let (most, on) = (most()?, cpus()?);
    let shapes: [([usize; 3], [usize; 3]); 8] = [
        ([2, 1, 1], [2, 1, 1]),
        ([3, 1, 1], [4, 1, 1]),
        ([1, 1, 1], [3, 1, 1]),
        ([1, 1, 1], [12, 1, 1]),
        ([1000, 1, 1], [1, 1, 1]),
        ([1000, 1, 1], [3, 1, 1]),
        ([5, 4, 3], [2, 2, 1]),
        ([3, 1, 2], [2, 1, 2]),
    ];
    let mut cpus = vec![None];
    cpus.extend([12, 13].into_iter().filter(|&n| n <= most).filter_map(|n| on.get(..n)).map(Some));
    for on in cpus {
        for (blocks, threads) in shapes {
            let n: usize = threads.iter().product();
            if n > on.map_or(most, <[usize]>::len) {
                eprintln!("blocks of {n} threads: skipped, the process runs {most} at once");
                continue;
            }
            let count: usize = blocks.iter().product();
            let mut grid = blocks_of(count, on);
            (grid.blocks, grid.threads) = (blocks, threads);
            let came: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
            let seen = Mutex::new(vec![]);
            launch(grid, |place| {
                let [x, y, z] = place.ctaid();
                let block = x + blocks[0] * (y + blocks[1] * z);
                let all = came.get(block).is_some_and(|came| {
                    came.fetch_add(1, AcqRel);
                    until("the block's threads come", || Ok(came.load(Acquire) >= n as u64)).is_ok()
                });
                let at: Where = (place.ctaid(), place.nctaid(), place.tid(), place.ntid());
                let name = thread::current().name().map(String::from);
                seen.lock().unwrap_or_else(PoisonError::into_inner).push((at, all, name));
            })?;
            let seen = seen.into_inner().unwrap_or_else(PoisonError::into_inner);
            let what = format!("{blocks:?} blocks of {threads:?}, on {on:?}");
            let mut places: Vec<Where> = seen.iter().map(|&(at, ..)| at).collect();
            places.sort_by_key(|&([x, y, z], _, [i, j, k], _)| (z, y, x, k, j, i));
            assert_eq!(places, every(blocks, threads), "{what}: the places of the threads that ran");
            assert!(seen.iter().all(|&(_, all, _)| all), "{what}: each saw its block's threads come");
            let own = count == 1 || n > 1 && count <= on.map_or(most, <[usize]>::len) / n;
            for (([x, y, z], _, [i, j, k], _), _, name) in &seen {
                let (block, t) = (x + blocks[0] * (y + blocks[1] * z), i + threads[0] * (j + threads[1] * k));
                // The caller's thread, which is the test's, is thread 0 of the grid.
                let at = name.as_deref().and_then(|name| name.strip_prefix("grid thread "));
                let at = at.map_or(Ok(0), str::parse::<usize>)?;
                assert_eq!(at % n, t, "{what}: thread {t} of a block ran on thread {at} of the grid");
                assert!(!own || at / n == block, "{what}: block {block} ran on the threads of block {}", at / n);
            }
        }
    }
    Ok(())
}

/// As many blocks run at once as the grid's threads have room for: of blocks of 3 threads on 11 CPUs three, on 12
/// four, and so on 13, where the process runs as many, whose threads each wait until all of those blocks' have come,
/// which a block fewer at once could not bring; and the threads past the last whole block run none. So it is with the
/// blocks that each have threads of their own, as many as run at once, and with those the threads take, 400.
#[test]
fn as_many_blocks_run_at_once_as_the_grids_threads_have_room_for() -> Result {
    let (most, on) = (most()?, cpus()?);
    for cpus in [11, 12, 13].into_iter().filter(|&n| n <= most.max(12)) {
        let Some(placed) = on.get(..cpus).filter(|_| cpus <= most) else {
            eprintln!("{cpus} CPUs: skipped, the process runs {most} threads at once");
            continue;
        };
        let at_once = cpus / 3;
        for blocks in [at_once, 400] {
            let (came, ran) = (AtomicU64::new(0), Mutex::new(vec![]));
            launch(Grid::new(blocks, 3).on(placed), |place| {
                let [block, ..] = place.ctaid();
                // The first blocks wait for each other, if they are all at once.
                let all = block >= at_once || {
                    came.fetch_add(1, AcqRel);
                    until("the blocks at once", || Ok(came.load(Acquire) >= 3 * at_once as u64)).is_ok()
                };
                let name = thread::current().name().map(String::from);
                ran.lock().unwrap_or_else(PoisonError::into_inner).push((all, name));
            })?;
            let ran = ran.into_inner().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(ran.len(), 3 * blocks, "{blocks} blocks on {cpus} CPUs: threads that ran");
            assert!(ran.iter().all(|&(all, _)| all), "{blocks} blocks on {cpus} CPUs: {at_once} ran at once");
            let past = |name: &Option<String>| {
                (3 * at_once..cpus).any(|t| name.as_deref() == Some(format!("grid thread {t}").as_str()))
            };
            assert!(ran.iter().all(|(_, name)| !past(name)), "{blocks} blocks on {cpus} CPUs: a thread past them ran");
        }
    }
    Ok(())
}

/// A thread of a block of several that panics ends the launch, once every block taken has ended, with its panic in the
/// caller: no thread of its block is left waiting for another block, and no block is taken once the launch has the
/// panic. The threads run the next launch as before.
#[test]
fn a_thread_of_a_block_that_panics_ends_the_launch_with_every_thread_of_the_grid_free() -> Result {
    let (most, on) = (most()?, cpus()?);
    let Some(placed) = on.get(..4).filter(|_| most >= 4) else {
        eprintln!("the process runs {most} threads at once: skipped");
        return Ok(());
    };
    // Grid threads 0 and 1 run one block, whose thread `panics` panics once 2 and 3 have another. Those wait until the
    // launch has the panic, which it has once the caller sleeps, after the unwinding began: the caller sleeps when it
    // has no block to take, and waits for the other block's threads.
    let caller = me()?;
    for panics in [0, 1] {
        let (came, ran, unwinding) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
        let waits = Mutex::new(vec![]);
        let waited = |what: &str, now: &dyn Fn() -> Result<bool>| {
            let waited = until(what, now).map_err(|e| e.to_string());
            waits.lock().unwrap_or_else(PoisonError::into_inner).push(waited);
        };
        let launched = panic::catch_unwind(panic::AssertUnwindSafe(|| {
            launch(Grid::new(100, 2).on(placed), |_| {
                ran.fetch_add(1, Relaxed);
                let at = thread::current().name().and_then(|name| name.strip_prefix("grid thread ")?.parse().ok());
                // The caller's thread, which is the test's, is thread 0 of the grid.
                match at.unwrap_or(0) {
                    t if t == panics => {
                        waited("the other block", &|| Ok(came.load(Acquire) >= 2));
                        let _unwinding = SetAsDropped(&unwinding);
                        panic::resume_unwind(Box::new("a thread of a block panics"));
                    }
                    2 | 3 => {
                        came.fetch_add(1, AcqRel);
                        waited("the launch has the panic", &|| Ok(unwinding.load(Acquire) && asleep(&caller)?));
                    }
                    _ => {}
                }
            })
        }));
        let payload = launched.err().ok_or("launched gave Ok")?;
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"a thread of a block panics"));
        let waits = waits.into_inner().unwrap_or_else(PoisonError::into_inner);
        assert!(waits.iter().all(|wait| wait.is_ok()), "{waits:?}");
        assert_eq!(ran.load(Relaxed), 4, "threads of the two blocks that were taken before the launch had the panic");
        let again = AtomicU64::new(0);
        launch(Grid::new(100, 2).on(placed), |_| _ = again.fetch_add(1, Relaxed))?;
        assert_eq!(again.load(Relaxed), 200, "threads of the blocks of the next launch");
    }
    Ok(())
}

/// Sets its flag as it is dropped: one that a panic drops, as the thread unwinds.
struct SetAsDropped<'a>(&'a AtomicBool);

impl Drop for SetAsDropped<'_> {
    fn drop(&mut self) {
        self.0.store(true, Release);
    }
}

/// The place of each thread of each block, the last axis counting slowest, and the blocks before the threads.
fn every(blocks: [usize; 3], threads: [usize; 3]) -> Vec<Where> {
    let along =
        |[x, y, z]: [usize; 3]| (0..z).flat_map(move |k| (0..y).flat_map(move |j| (0..x).map(move |i| [i, j, k])));
    along(blocks).flat_map(|b| along(threads).map(move |t| (b, blocks, t, threads))).collect()
}

/// A grid that a launch refuses, each error before any block runs, and saying both counts: a block of no threads, one
/// of more threads than the grid runs at once, a grid placed on more CPUs than the process runs threads, two
/// placements, of a CPU the caller's thread may not run on and of one CPU given to two threads, and more blocks than a
/// launch has, also where only the product along the axes is too many, whatever the blocks, none too. A grid of no
/// blocks runs nothing. A launch of the most blocks ends, by the panic of a block, as no launch of that many does
/// otherwise.
#[test]
fn a_grid_that_a_launch_refuses_runs_no_block() -> Result {
    let (most, home) = (most()?, cpus()?);
    let first = *home.first().ok_or("first gave None")?;
    let outside = [home.iter().max().map_or(0, |last| last + 1)];
    let twice = [first, first];
    let many = vec![first; most + 1];
    let ran = AtomicU64::new(0);
    let said = |grid: Grid<'_>| -> Result<String> {
        let refused = launch(grid, |_| _ = ran.fetch_add(1, Relaxed));
        Ok(refused.err().ok_or("launch gave Ok")?.message)
    };
    for blocks in [0, 5] {
        assert_eq!(said(Grid::new(blocks, 0))?, "each block has one thread at least, and this grid's have none");
        let at_once = "the CPUs the caller's thread may run on, or fewer where a cgroup limits the process to fewer";
        assert_eq!(
            said(Grid::new(blocks, most + 1))?,
            format!("each block has {} threads, and the process runs {most} at once: {at_once}", most + 1)
        );
        let mut grid = Grid::new(blocks, usize::MAX);
        grid.threads[1] = 2;
        assert_eq!(
            said(grid)?,
            format!(
                "each block has {} threads, and the process runs {most} at once: {at_once}",
                2 * usize::MAX as u128
            )
        );
        assert_eq!(
            said(Grid::new(blocks, 2).on(&[first]))?,
            "each block has 2 threads, and the grid is placed on 1 CPUs"
        );
        assert_eq!(
            said(Grid::new(blocks, 1).on(&many))?,
            format!(
                "the grid is placed on {} CPUs, and the process runs {most} threads at once: the CPUs the caller's \
                 thread may run on, or fewer where a cgroup limits the process to fewer",
                most + 1
            )
        );
        assert!(said(Grid::new(blocks, 1).on(&outside))?.starts_with("thread 0 of the grid is placed on CPU "));
        if most >= 2 {
            assert!(said(Grid::new(blocks, 1).on(&twice))?.starts_with("threads 0 and 1 of the grid are both "));
        }
    }
    let most_blocks = usize::MAX / 2;
    let past = format!("a launch has {most_blocks} threads at most in all its blocks, and this has");
    assert_eq!(said(Grid::new(most_blocks + 1, 1))?, format!("{past} [{}, 1, 1] blocks of [1, 1, 1]", most_blocks + 1));
    let mut grid = Grid::new(1, 1);
    grid.blocks = [usize::MAX, 2, 1];
    assert_eq!(said(grid)?, format!("{past} [{}, 2, 1] blocks of [1, 1, 1]", usize::MAX));
    if most >= 2 {
        let blocks = most_blocks / 2 + 1;
        assert_eq!(said(Grid::new(blocks, 2))?, format!("{past} [{blocks}, 1, 1] blocks of [2, 1, 1]"));
    }
    launch(Grid::new(0, 1), |_| _ = ran.fetch_add(1, Relaxed))?;
    assert_eq!(ran.load(Relaxed), 0, "blocks that ran");
    // The blocks left count as ended when a block panics, with no count to overflow. A launch that ran them would not
    // end, so it runs on a thread of its own, which the test waits for until a hang.
    let (said, heard) = mpsc::channel();
    thread::spawn(move || {
        let launched = panic::catch_unwind(|| {
            launch(Grid::new(most_blocks, 1), |place| {
                if place.ctaid()[0] == 3 {
                    panic::resume_unwind(Box::new("block 3 panics"));
                }
            })
        });
        _ = said.send(launched.err().map(|payload| payload.downcast_ref::<&str>().copied()));
    });
    let payload =
        heard.recv_timeout(HANG).map_err(|_| format!("a launch of the most blocks: not in {HANG:?}, a hang"))?;
    assert_eq!(payload, Some(Some("block 3 panics")), "how a launch of the most blocks, one of which panics, ended");
    Ok(())
}

/// A block that panics ends the launch, once every block taken has ended, as a panic in the caller with the payload it
/// was given, the first if more than one panicked; and no block is taken after it. On two threads, of a thousand
/// blocks, the first two each wait for the other to begin, so that each thread has one. The caller's panics. The
/// other's waits until the caller sleeps, which has no block left that it may take, and then panics too. The launch
/// ends then, with the caller's panic, and those two are the only blocks that began. The launches after run each block
/// and each thread once.
#[test]
fn a_block_that_panics_ends_the_launch_in_the_caller_once_every_block_taken_has_ended() -> Result {
    if most()? < 2 {
        eprintln!("the process runs one thread at once: skipped");
        return Ok(());
    }
    let (caller, id) = (Arc::new(me()?), thread::current().id());
    let (begun, other) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new(None)));
    let (began, into) = (Arc::clone(&begun), Arc::clone(&other));
    let on = cpus()?;
    let two = on.get(..2).ok_or("fewer than 2 CPUs")?;
    let launched = panic::catch_unwind(move || {
        launch(Grid::new(1000, 1).on(two), move |_| {
            if began.fetch_add(1, AcqRel) >= 2 {
                return;
            }
            let both = until("the other block begun", || Ok(began.load(Acquire) >= 2));
            // `resume_unwind` panics without the message a hook would print.
            if thread::current().id() == id {
                panic::resume_unwind(Box::new("the caller's block panics"));
            }
            let slept = both.and_then(|()| until("the caller asleep", || asleep(&caller)));
            *into.lock().unwrap_or_else(PoisonError::into_inner) = Some(slept.map_err(|e| e.to_string()));
            panic::resume_unwind(Box::new("the other block panics"));
        })
    });
    let payload = launched.err().ok_or("launched gave Ok")?;
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"the caller's block panics"));
    let other = other.lock().unwrap_or_else(PoisonError::into_inner).take();
    assert_eq!(other, Some(Ok(())), "the other block waited for the caller to sleep, and ended before the launch did");
    assert_eq!(begun.load(Acquire), 2, "blocks that began, of a launch whose first two panicked");
    // The threads run the next launches as before.
    let blocks = Arc::new(Mutex::new(vec![]));
    let into = Arc::clone(&blocks);
    launch(Grid::new(100, 1).on(two), move |place| {
        into.lock().unwrap_or_else(PoisonError::into_inner).push(place.ctaid()[0]);
    })?;
    let mut blocks = blocks.lock().unwrap_or_else(PoisonError::into_inner).clone();
    blocks.sort();
    assert_eq!(blocks, (0..100).collect::<Vec<_>>());
    let ran = Arc::new(Mutex::new(vec![]));
    let into = Arc::clone(&ran);
    launch(Grid::new(1, 2), move |place| into.lock().unwrap_or_else(PoisonError::into_inner).push(place.tid()[0]))?;
    let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner).clone();
    ran.sort();
    assert_eq!(ran, [0, 1]);
    Ok(())
}

/// Two threads that each launch 3 blocks on 3 threads, at once, have every block run at once, each on a thread of its
/// own: each block waits at one barrier of 6, which none could if a launch waited for the other to end, or ran on the
/// other's threads.
#[test]
fn launches_of_blocks_from_two_threads_at_once_run_at_once_each_on_threads_of_its_own() -> Result {
    let most = most()?;
    if most < 3 {
        eprintln!("the process runs {most} threads at once: skipped");
        return Ok(());
    }
    let meet = Arc::new(Barrier::new(6));
    let callers: Vec<_> = Vec::from_fn(2, |_| {
        let meet = Arc::clone(&meet);
        thread::spawn(move || -> Result {
            launch(Grid::new(3, 1), move |_| _ = meet.wait())?;
            Ok(())
        })
    });
    for caller in callers {
        caller.join().map_err(|_| "a thread panicked")??;
    }
    Ok(())
}

/// A launch of blocks and a launch of threads each can follow the other, on the same kept threads: the second runs on
/// every thread, each once, when the first has left some of them late or not woken, as a launch of 2 blocks wakes one
/// thread of 3. Its threads wait for each other, as `bar.sync(0)` makes them, and each sees all of them come: one that
/// was still in the first launch would not.
#[test]
fn a_launch_of_threads_follows_a_launch_of_blocks_on_the_same_threads_and_the_reverse() -> Result {
    let threads = most()?.min(3);
    let grid = Grid::new(1, threads);
    let ran = Arc::new(Mutex::new(vec![]));
    let by_threads = |name: &'static str| -> Result {
        let (into, arrived) = (Arc::clone(&ran), Arc::new(AtomicU64::new(0)));
        launch(grid, move |place| {
            arrived.fetch_add(1, AcqRel);
            let all_came = until("all the threads come", || Ok(arrived.load(Acquire) >= threads as u64)).is_ok();
            into.lock().unwrap_or_else(PoisonError::into_inner).push((place.tid()[0], all_came));
        })?;
        let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner);
        ran.sort();
        assert_eq!(
            *ran,
            (0..threads).map(|thread| (thread, true)).collect::<Vec<_>>(),
            "{name}: the threads, and whether each saw all come"
        );
        ran.clear();
        Ok(())
    };
    let by_blocks = |blocks: usize| -> Result {
        let seen = Arc::new(Mutex::new(vec![]));
        let into = Arc::clone(&seen);
        launch(Grid::new(blocks, 1), move |place| {
            into.lock().unwrap_or_else(PoisonError::into_inner).push(place.ctaid()[0]);
        })?;
        let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.sort();
        assert_eq!(*seen, (0..blocks).collect::<Vec<_>>(), "{blocks} blocks");
        Ok(())
    };
    // Blocks, then threads; each count of blocks, then threads.
    for blocks in [0, 1, 2, 3, 100] {
        by_blocks(blocks)?;
        by_threads("after blocks")?;
    }
    // Threads, then blocks.
    for blocks in [0, 1, 2, 3, 100] {
        by_threads("before blocks")?;
        by_blocks(blocks)?;
    }
    Ok(())
}

/// The CPUs a thread may run on, as Linux lists them (`0-5,8`), for the calling thread.
fn allowed() -> Result<String> {
    let status = fs::read_to_string("/proc/thread-self/status")?;
    let line = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
    Ok(line.ok_or("find_map gave None")?.trim().to_string())
}

/// A launch of blocks of a placed grid puts its threads as a launch of threads does: each on its CPU alone, and the
/// caller's thread on the first, where it stays. Three blocks each wait at a barrier for the others, so that each of
/// the three threads takes one.
#[test]
fn a_launch_of_blocks_of_a_placed_grid_puts_its_threads_on_their_cpus() -> Result {
    if !std::path::Path::new("/proc/thread-self/status").exists() {
        eprintln!("no /proc/thread-self: skipped");
        return Ok(());
    }
    let on = cpus()?;
    let Some(placed) = on.get(..3).filter(|_| most().is_ok_and(|most| most >= 3)) else {
        eprintln!("the process runs fewer than 3 threads at once: skipped");
        return Ok(());
    };
    let (where_blocks_ran, caller, meet) =
        (Arc::new(Mutex::new(vec![])), thread::current().id(), Arc::new(Barrier::new(3)));
    let into = Arc::clone(&where_blocks_ran);
    launch(Grid::new(3, 1).on(placed), move |_| {
        meet.wait();
        let at = allowed().map(|cpus| (thread::current().id() == caller, cpus));
        into.lock().unwrap_or_else(PoisonError::into_inner).push(at);
    })?;
    let mut seen = vec![];
    for at in where_blocks_ran.lock().unwrap_or_else(PoisonError::into_inner).drain(..) {
        let (is_the_caller, cpus) = at?;
        seen.push(cpus.clone());
        let fits = |cpu: &usize| cpus == cpu.to_string();
        assert!(placed.iter().any(fits), "a block ran on {cpus}, where the grid's CPUs are {placed:?}");
        assert!(!is_the_caller || cpus == placed[0].to_string(), "a block ran on the caller's thread, on {cpus}");
    }
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), 3, "the blocks ran on the CPUs {seen:?}, where each of 3 threads took one");
    assert_eq!(allowed()?, placed[0].to_string(), "the caller's thread is on the first CPU of the grid");
    Ok(())
}

/// A block that waits for a block taken later waits for ever, if every thread is in one: a grid of one thread takes
/// block 1 only once block 0 has ended. Block 0 looks for block 1 a thousand times, and never sees it begin, and block
/// 1 sees block 0 ended: block 0, had it waited for block 1, would have waited for ever.
#[test]
fn a_block_that_waits_for_a_block_taken_later_waits_for_ever_if_every_thread_is_in_one() -> Result {
    let on = cpus()?;
    let one = on.get(..1).ok_or("no CPU")?;
    let (one_began, zero_ended) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let saw: Arc<Mutex<Vec<(&str, bool)>>> = Arc::default();
    let into = Arc::clone(&saw);
    launch(Grid::new(2, 1).on(one), move |place: &Place| {
        let block = place.ctaid()[0];
        let saw = |what, seen| into.lock().unwrap_or_else(PoisonError::into_inner).push((what, seen));
        if block == 1 {
            one_began.store(true, Release);
            saw("block 1 saw block 0 ended", zero_ended.load(Acquire));
            return;
        }
        let seen = (0..1000).fold(false, |seen, _| {
            thread::yield_now();
            seen || one_began.load(Acquire)
        });
        saw("block 0 saw block 1 begin", seen);
        zero_ended.store(true, Release);
    })?;
    let saw = std::mem::take(&mut *saw.lock().unwrap_or_else(PoisonError::into_inner));
    assert_eq!(saw, [("block 0 saw block 1 begin", false), ("block 1 saw block 0 ended", true)]);
    Ok(())
}

/// A launch of blocks returns once its last block has ended, and not before, whichever thread runs it. Two blocks each
/// wait for the other to begin, so that each runs on a thread of its own. The one that the caller does not run ends
/// once the caller sleeps, which has no block left and waits for it, and says so: a launch that returned before its
/// last block ended would find it not ended, as its caller would not sleep in it.
#[test]
fn the_launch_returns_once_the_last_block_has_ended() -> Result {
    if most()? < 2 {
        eprintln!("the process runs one thread at once: skipped");
        return Ok(());
    }
    let (caller, id) = (Arc::new(me()?), thread::current().id());
    let (begun, ended) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new(None)));
    let into = Arc::clone(&ended);
    launch(Grid::new(2, 1), move |_| {
        begun.fetch_add(1, AcqRel);
        let both = until("the other block begun", || Ok(begun.load(Acquire) >= 2));
        if thread::current().id() != id {
            let slept = both.and_then(|()| until("the caller asleep", || asleep(&caller)));
            *into.lock().unwrap_or_else(PoisonError::into_inner) = Some(slept.map_err(|e| e.to_string()));
        }
    })?;
    let ended = ended.lock().unwrap_or_else(PoisonError::into_inner).take();
    assert_eq!(ended, Some(Ok(())), "the block the caller did not run, when the launch returned");
    Ok(())
}
