//! A launch as it goes to the kept threads and comes back: by a post each, where the caller leaves the launch, and the
//! thread says that it has ended its part.
//!
//! A launch is of a kernel that borrows from its caller, for less time than a kept thread lives. So a thread reaches it
//! only from when it begins its part until it has said that it has ended it, and [`run`] returns once no thread is in
//! its part, and none may begin it: a launch of threads waits for each, and one of blocks takes itself back from those
//! that have not come.

use std::any::Any;
use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::mem;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
    fence,
};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use crate::order::{acquire, release};
use crate::{At, Worker};

/// How many turns of a wait that spins pause before its first that gives the CPU to any other thread that wants it, by
/// a call of the system: a wait sees at once what it waits for, but where that comes during such a call.
const PAUSES: u32 = 4000;

/// How many turns of such a wait pause between two that give the CPU away.
const BETWEEN: u32 = 1024;

/// A turn of a wait that spins: a pause, or the CPU given away. `turns` counts the wait's pauses, `BETWEEN` fewer for
/// each time it has given the CPU away.
pub fn turn(turns: &mut u32) {
    if *turns < PAUSES {
        *turns += 1;
        pause();
    } else {
        *turns -= BETWEEN;
        thread::yield_now();
    }
}

/// What a launch gives each of its threads: on the line that says there is one, so that a thread reads it with that.
#[derive(Clone, Copy)]
pub struct Launch<'k> {
    /// What each runs, given which thread of the launch it is, from 0, and the two that follow.
    pub part: &'k (dyn Fn(usize, usize, &At) + Sync),
    /// How many threads each block has: a part needs no copy of its own of it.
    pub threads: usize,
    /// Where the memory of a kernel that waits or shares is, [`At::NONE`] for any other. A thread reads it with the
    /// launch: read off the caller's stack, which the caller writes as it runs its own part, it cost a launch of 2
    /// threads some 50 ns.
    pub at: &'k At,
    /// How long a kept thread waits spinning for the launch after this one, and the caller for each of them to end.
    pub spin: Duration,
}

impl Launch<'_> {
    /// Runs the part of `thread`, and says how it ended.
    fn run(&self, thread: usize) -> thread::Result<()> {
        panic::catch_unwind(AssertUnwindSafe(|| (self.part)(thread, self.threads, self.at)))
    }
}

/// What the caller's thread and a kept one share: a cache line that the caller writes, and one that the kept one does.
#[derive(Default)]
struct Post {
    down: Down,
    up: Up,
}

/// What the kept thread looks at as it waits.
#[derive(Default)]
#[repr(align(64))]
struct Down {
    /// The number of the last launch left here, with [`OPEN`] while that may be taken back. It is `ended` when the
    /// thread has run it, or none is left, or the one that was has been taken back.
    left: AtomicU64,
    /// That launch, which is here before its number is.
    launch: UnsafeCell<Option<Launch<'static>>>,
    /// Whether the thread sleeps, or is about to, so that the caller wakes it.
    asleep: AtomicBool,
    /// Whether the thread is to end.
    over: AtomicBool,
}

// The thread reads the launch with the line that says there is one.
const _: () = assert!(size_of::<Down>() == 64);

/// What the caller looks at as it waits.
#[derive(Default)]
#[repr(align(64))]
struct Up {
    /// The number of the last launch whose part the thread has ended.
    ended: AtomicU64,
    /// What the thread panicked with in it, if it did.
    panicked: UnsafeCell<Option<Box<dyn Any + Send>>>,
    /// Whether the caller sleeps until the thread has ended its part, or is about to, so that the thread wakes it.
    awaited: AtomicBool,
    /// The number of the last launch that told the thread to spin no more until it has run that one, or one after; 0
    /// once the thread has been woken for a launch since.
    rest: AtomicU64,
    /// How long the last launch that woke the thread said it spins, in nanoseconds: apart from the launch, which a
    /// thread that is woken may find taken back. It is here, beside `rest`, as the line of `left` has no room for it.
    woken: AtomicU64,
}

/// What the number of a launch has that the thread may take, as it begins its part, or the caller take back.
const OPEN: u64 = 1 << 63;

// SAFETY: but for `launch` and `panicked`, it is of atomics. The caller's half alone reaches those two while `left` is
// `ended`, and it makes `left` another number. The thread's half alone reaches them while that is so, and `OPEN` is not
// in it, and it makes `ended` that number. Each sees what the other wrote before, and what the two hold is `Send`.
unsafe impl Sync for Post {}

/// The caller's half of a post.
pub struct Callers(Arc<Post>);

/// The kept thread's half of a post.
pub struct Kept {
    post: Arc<Post>,
    /// The thread that keeps this one, and launches on it.
    caller: Thread,
    /// How long the thread spins as it waits for a launch, as the last that woke it or that it ran says.
    spin: Duration,
}

/// The two halves of a post of the calling thread and one that it keeps, which spins for no launch until one has woken
/// it or it has run one.
pub fn post() -> (Callers, Kept) {
    let post = Arc::new(Post::default());
    (Callers(Arc::clone(&post)), Kept { post, caller: thread::current(), spin: Duration::ZERO })
}

/// Leaves each of `workers` the launch numbered `id`, the first of them as thread 1, runs the part of thread 0, and
/// says how the parts ended once all have: with the panic of the first thread of those that panicked. An `open` launch
/// is taken back from the threads that have not begun their parts when this one has ended.
pub fn run(workers: &mut [Worker], id: u64, launch: Launch, open: bool) -> thread::Result<()> {
    // SAFETY: it says for how long what the launch borrows is there, and nothing else of it. `close` returns once the
    // thread reaches the launch no more, and it is called for each thread before this returns, as nothing before it
    // unwinds: `launch.run` gives a panic of the kernel's.
    let lasting = unsafe { mem::transmute::<Launch, Launch<'static>>(launch) };
    for worker in &mut *workers {
        worker.post.leave(if open { id | OPEN } else { id }, lasting);
    }
    // A thread that is about to sleep sees what is left for it, or this sees that it sleeps.
    fence(SeqCst);
    for worker in &*workers {
        if worker.post.0.down.asleep.load(Relaxed) {
            // It is woken for this launch, which ends any rest told before it, and says how it spins for the next,
            // whether or not it runs a block of this one.
            worker.post.0.up.rest.store(0, Relaxed);
            // A spin of more nanoseconds than a `u64` holds, 584 years, is as good as one without end.
            let spin = u64::try_from(launch.spin.as_nanos()).unwrap_or(u64::MAX);
            worker.post.0.up.woken.store(spin, Relaxed);
            worker.post.0.down.asleep.store(false, Release);
            worker.thread.thread().unpark();
        }
    }
    let mine = launch.run(0);
    for worker in &*workers {
        worker.post.close(launch.spin);
        acquire(&worker.post.0.up.ended);
    }
    workers.iter_mut().map(|worker| worker.post.take_panicked()).fold(mine, thread::Result::and)
}

impl Callers {
    /// Leaves the thread the launch numbered `id`, as none is left for it.
    fn leave(&mut self, id: u64, launch: Launch<'static>) {
        // SAFETY: `left` is `ended`, as `close` saw to for the launch before, and this is the caller's half.
        unsafe { *self.0.down.launch.get() = Some(launch) };
        release(&self.0.down.left);
        self.0.down.left.store(id, Release);
    }

    /// Sees to it that `left` is `ended`: takes the launch back, if it may, or waits until the thread has ended its
    /// part, spinning for `spin`, and then asleep.
    fn close(&self, spin: Duration) {
        let Post { down, up } = &*self.0;
        let left = down.left.load(Relaxed);
        if left & OPEN != 0 && down.left.compare_exchange(left, up.ended.load(Relaxed), Relaxed, Relaxed).is_ok() {
            return;
        }
        let id = left & !OPEN;
        if up.ended.load(Acquire) == id {
            return;
        }
        let (began, mut turns) = (Instant::now(), 0);
        while began.elapsed() < spin {
            if up.ended.load(Acquire) == id {
                return;
            }
            turn(&mut turns);
        }
        up.awaited.store(true, SeqCst);
        // A wake that is not the thread's, which `park` may give, finds the part not ended.
        while up.ended.load(SeqCst) != id {
            thread::park();
        }
        up.awaited.store(false, Relaxed);
    }

    /// What the thread panicked with in the last launch, if it did.
    fn take_panicked(&mut self) -> thread::Result<()> {
        // SAFETY: `left` is `ended`, as `close` has seen to, and this is the caller's half.
        let panicked = unsafe { &mut *self.0.up.panicked.get() };
        // To write what is seldom there would take the line from the thread.
        if panicked.is_none() {
            return Ok(());
        }
        panicked.take().map_or(Ok(()), Err)
    }

    /// The launch numbered `id` tells the thread to spin no more until it has run that one, or one after.
    pub fn rest(&self, id: u64) {
        self.0.up.rest.store(id, Relaxed);
    }

    /// Tells the thread to end, which it does once it is woken.
    pub fn end(&self) {
        self.0.down.over.store(true, Relaxed);
    }
}

impl Kept {
    /// Whether a launch is left here that the thread has not run.
    pub fn has_one(&self) -> bool {
        self.post.down.left.load(SeqCst) != self.post.up.ended.load(Relaxed)
    }

    /// Whether a launch has told the thread to spin no more.
    pub fn is_to_rest(&self) -> bool {
        self.post.up.rest.load(Relaxed) > self.post.up.ended.load(Relaxed)
    }

    /// Runs the part of thread `t` of the launch that is left here, says that it has ended, and gives the launch's
    /// number; none, if there is none, or the caller has taken it back.
    pub fn run(&mut self, t: usize) -> Option<u64> {
        let Post { down, up } = &*self.post;
        let left = down.left.load(Acquire);
        let id = left & !OPEN;
        if left == up.ended.load(Relaxed)
            || left != id && down.left.compare_exchange(left, id, Acquire, Relaxed).is_err()
        {
            return None;
        }
        acquire(&down.left);
        // SAFETY: `left` is not `ended`, and is open no more, and this is the thread's half.
        let launch = unsafe { *down.launch.get() }?;
        self.spin = launch.spin;
        if let Err(payload) = launch.run(t) {
            // SAFETY: as above.
            unsafe { *up.panicked.get() = Some(payload) };
        }
        release(&up.ended);
        up.ended.store(id, SeqCst);
        if up.awaited.load(SeqCst) {
            self.caller.unpark();
        }
        Some(id)
    }

    /// Waits until a launch is left here, and says whether the thread goes on, or is to end: spinning, if it is not to
    /// rest, for as long as the last launch that woke it or that it ran says, and then asleep. If it is woken for a
    /// launch that has been taken back when it looks, it goes on with none left.
    pub fn wait(&mut self) -> bool {
        if self.idle() {
            self.spin = Duration::from_nanos(self.post.up.woken.load(Relaxed));
        }
        !self.post.down.over.load(Relaxed)
    }

    /// Spins and then sleeps while there is no launch to run and the thread is not to end, and says whether the caller
    /// woke it from that sleep.
    fn idle(&self) -> bool {
        let down = &self.post.down;
        let is_idle = || !self.has_one() && !down.over.load(Relaxed);
        let (began, mut turns) = (Instant::now(), 0);
        while is_idle() {
            if self.is_to_rest() || began.elapsed() >= self.spin {
                down.asleep.store(true, SeqCst);
                while is_idle() && down.asleep.load(Relaxed) {
                    thread::park();
                }
                // Only the caller, as it wakes the thread, says before the thread does that it is awake.
                return !down.asleep.swap(false, Acquire);
            }
            turn(&mut turns);
        }
        false
    }
}

/// A pause of a wait that spins, as `spin_loop` is, that keeps the CPU's units of vector multiplies on, so that what
/// the wait is for, most often a kernel, runs at full speed at once: an x86-64 CPU turns them off when no multiply has
/// come for some hundreds of microseconds, and runs the next ones slowly until they are on again. On a Xeon E5-2680 v4,
/// a launch of 14 threads took 92 microseconds when it came 0.2 ms after the last, and 117 when it came 4 ms after.
/// Only a multiply keeps them on: a 256-bit `xor` does not.
pub fn pause() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the CPU has AVX, which is all that `multiply` needs.
        unsafe { multiply() }
    }
    spin_loop();
}

/// A multiply of 8 floats by 8, which the compiler neither knows nor drops.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn multiply() {
    use std::arch::x86_64::{_mm256_mul_ps, _mm256_set1_ps};
    use std::hint::black_box;
    let (x, y) = black_box((_mm256_set1_ps(1.0), _mm256_set1_ps(2.0)));
    black_box(_mm256_mul_ps(x, y));
}

#[cfg(test)]
mod tests {
    use super::{pause, turn};

    /// A pause returns, on a CPU with AVX once it has multiplied.
    #[test]
    fn a_pause_returns() {
        pause();
    }

    /// A wait that spins gives its CPU away after 4 000 pauses, and then every 1 024 pauses after. A turn that gives it
    /// away is no pause: it takes `turns`, the count of pauses, back.
    #[test]
    fn a_wait_gives_its_cpu_away_after_4000_pauses_and_every_1024_after() {
        let mut turns = 0;
        let given: Vec<u32> = (0..8000)
            .filter(|_| {
                let before = turns;
                turn(&mut turns);
                turns < before
            })
            .collect();
        // The turns are counted from 0: 4 000 pauses are those before turn 4 000, and 1 024 those between two.
        assert_eq!(given, [4000, 5025, 6050, 7075]);
    }
}
