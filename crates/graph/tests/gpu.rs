//! Calls at a GPU, the one here, if there is one, beside calls at a CPU: what they leave, what runs at once, and what
//! fails. `append`, written here, writes `x * 10 + digit` over each word of its memory, so that what several leave says
//! their order. `waits` looks for a flag that `sets` writes, or the host: one that sees it ran beside what wrote it.
//! Where it must see it, it gives up only in a hang. No test holds a time.
//!
//! The tests go one at a time: the null stream is the GPU's and not a thread's, so a kernel that waits on a stream
//! keeps back what another test puts on it.

#![allow(unsafe_code, reason = "the kernels of the tests are launched by their addresses")]

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, PoisonError};

use kernite_cuda::{Buffer, Cuda, Grid, Memory, MemoryMut, Module, Ptr, arg};
use kernite_graph::{Common, Cpu, Error, Gpu, Graph, Mem};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// Gives `write` a graph, which is dropped when it returns, so that what was lent to it is free again.
fn graph<'env, R>(write: impl FnOnce(&mut Graph<'env>) -> R) -> R {
    write(&mut Graph::new())
}

/// `append(words, n, digit)`: `words[i] = words[i] * 10 + digit` for each `i < n`, a thread each. `waits(flag, out,
/// looks)` looks at `*flag` until it is not 0, `looks` times at most; then it writes 1 to `*out` if it saw it, and 2 if
/// not. `sets(flag)` writes 1 to `*flag`.
const PTX: &str = "
.version 7.5
.target sm_61
.address_size 64

.visible .entry append(.param .u64 words_param, .param .u32 n_param, .param .u32 digit_param)
{
	.reg .u64 %words, %at;
	.reg .u32 %n, %digit, %i, %block, %size, %thread, %word;
	.reg .pred %past;

	ld.param.u64 %words, [words_param];
	ld.param.u32 %n, [n_param];
	ld.param.u32 %digit, [digit_param];
	mov.u32 %block, %ctaid.x;
	mov.u32 %size, %ntid.x;
	mov.u32 %thread, %tid.x;
	mad.lo.u32 %i, %block, %size, %thread;
	setp.ge.u32 %past, %i, %n;
	@%past bra DONE;
	mad.wide.u32 %at, %i, 4, %words;
	ld.global.u32 %word, [%at];
	mad.lo.u32 %word, %word, 10, %digit;
	st.global.u32 [%at], %word;
DONE:
	ret;
}

.visible .entry waits(.param .u64 flag_param, .param .u64 out_param, .param .u64 looks_param)
{
	.reg .u64 %flag, %out, %looks;
	.reg .u32 %word;
	.reg .pred %clear, %over;

	ld.param.u64 %flag, [flag_param];
	ld.param.u64 %out, [out_param];
	ld.param.u64 %looks, [looks_param];
LOOK:
	setp.eq.u64 %over, %looks, 0;
	@%over bra NOT_SEEN;
	sub.u64 %looks, %looks, 1;
	ld.volatile.global.u32 %word, [%flag];
	setp.eq.u32 %clear, %word, 0;
	@%clear bra LOOK;
	mov.u32 %word, 1;
	st.volatile.global.u32 [%out], %word;
	ret;
NOT_SEEN:
	mov.u32 %word, 2;
	st.volatile.global.u32 [%out], %word;
	ret;
}

.visible .entry sets(.param .u64 flag_param)
{
	.reg .u64 %flag;
	.reg .u32 %one;

	ld.param.u64 %flag, [flag_param];
	mov.u32 %one, 1;
	st.volatile.global.u32 [%flag], %one;
	ret;
}
";

/// The kernels of `PTX`, in the order that `Module::load` is given their names.
const KERNELS: &[&str] = &["append", "waits", "sets"];
const APPEND: usize = 0;
const WAITS: usize = 1;
const SETS: usize = 2;

/// What `waits` writes: that it saw the flag, or that it looked as many times as it was told to and did not.
const SEEN: u32 = 1;
const NOT_SEEN: u32 = 2;

/// How many times `waits` looks before it gives up, which it does in a hang alone: for some tens of seconds.
const HANG: u64 = 1 << 26;

/// And at a flag that nothing writes: for some milliseconds, which is longer than a thread takes to look at what
/// `waits` writes after them.
const LOOKS: u64 = 1 << 14;

/// Held by each test, from its start to its end.
static ALONE: Mutex<()> = Mutex::new(());

/// The GPU, with the kernels and the lock that keeps the other tests off it; or a line that says the test is skipped.
fn gpu() -> Result<Option<(Cuda, Module, MutexGuard<'static, ()>)>> {
    let alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    match Cuda::new() {
        Ok(cuda) => {
            let module = Module::load(&cuda, PTX, KERNELS, &[])?;
            Ok(Some((cuda, module, alone)))
        }
        Err(e) => {
            eprintln!("no GPU: skipped. {e}");
            Ok(None)
        }
    }
}

/// The kernel `kernel` over `grid`, launched with `args`.
fn launch(module: &Module, kernel: usize, grid: Grid, args: &[*const c_void]) -> Result<(), kernite_cuda::Error> {
    // SAFETY: each kernel is given what its `.param`s are, addresses of memory of the GPU's that the test holds, and
    // numbers. It reaches the words that it is told of, and no other.
    unsafe { module.launch(kernel, grid, args) }
}

/// `append` over `words`.
fn append(module: &Module, words: &mut impl MemoryMut<u32>, digit: u32) -> Result<()> {
    let (at, len) = words.lend(module)?;
    let n = u32::try_from(len)?;
    Ok(launch(module, APPEND, Grid::new(n.div_ceil(32), 32), &[arg(&at), arg(&n), arg(&digit)])?)
}

/// `waits` at `flag`, which writes whether it saw it to `out`, for `looks` at most.
fn waits(
    module: &Module,
    flag: Ptr<u32>,
    out: &mut impl MemoryMut<u32>,
    looks: u64,
) -> Result<(), kernite_cuda::Error> {
    launch(module, WAITS, Grid::new(1, 1), &[arg(&flag), arg(&out.ptr()), arg(&looks)])
}

/// A place on the first of the CPUs that the test may run on.
fn cpu() -> Result<Cpu> {
    Ok(Cpu::on(kernite_cpu::cpus()?.get(..1).ok_or("no CPU")?)?)
}

/// The host's `append`.
fn append_here(words: &mut [u32], digit: u32) {
    words.iter_mut().for_each(|word| *word = word.wrapping_mul(10).wrapping_add(digit));
}

/// A stream of the GPU's.
fn stream(cuda: &Cuda) -> Result<Gpu> {
    // SAFETY: the calls that the tests make at two streams of the GPU reach no memory but the graph's, and a flag, a
    // word that one writes whole and the other reads by loads of it.
    Ok(unsafe { Gpu::stream(cuda) }?)
}

/// Copies each way, kernels, and calls at a CPU, over a buffer and memory that the host reaches too, at the null stream
/// and at a stream of its own, in each of some runs.
#[test]
fn copies_kernels_and_calls_at_a_cpu_leave_what_they_leave_made_one_after_another() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let (cuda, module) = (&cuda, &module);
    for mut gpu0 in [Gpu::new(cuda), stream(cuda)?] {
        let mut cpu0 = cpu()?;
        let (mut x, mut y, mut a) = (cuda.pinned::<u32>(1000)?, cuda.pinned::<u32>(1000)?, cuda.alloc::<u32>(1000)?);
        graph(|g| -> Result {
            let (cpu0, gpu0) = (g.cpu(&mut cpu0), g.queue(&mut gpu0));
            let (mut x, mut y, mut a) = (g.memory(&mut x)?, g.memory(&mut y)?, g.memory(&mut a)?);
            cpu0.call(g, x.part_mut(..), |x| append_here(x, 1));
            gpu0.call(g, (x.part(..), a.part_mut(..)), |(x, mut a)| cuda.copy(&mut a, &x));
            gpu0.call(g, a.part_mut(..), |mut a| append(module, &mut a, 2));
            gpu0.call(g, (a.part(..), y.part_mut(..)), |(a, mut y)| cuda.copy(&mut y, &a));
            cpu0.call(g, y.part_mut(..), |y| append_here(y, 3));
            // A kernel over memory that the host reaches too.
            gpu0.call(g, y.part_mut(..), |mut y| append(module, &mut y, 4));
            cpu0.call(g, (y.part(..), x.part_mut(..)), |(y, x)| x.copy_from_slice(y));
            for run in 0..20 {
                x.host_mut(g)?.iter_mut().zip(0..).for_each(|(x, i)| *x = run + i);
                g.run()?;
                let want = (0..1000).map(|i| (run + i) * 10_000 + 1234).collect::<Vec<u32>>();
                assert_eq!(x.host(g)?, want, "run {run}");
                assert_eq!(y.host(g)?, want, "run {run}");
            }
            Ok(())
        })?;
        assert_eq!(a.read()?, (0..1000).map(|i| (19 + i) * 100 + 12).collect::<Vec<u32>>(), "the buffer");
    }
    Ok(())
}

/// A call at the GPU is given the parts that it says, and the elements outside them stay.
#[test]
fn a_call_at_a_gpu_reaches_the_parts_that_it_says() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let (cuda, module) = (&cuda, &module);
    let (mut gpu0, mut a, mut b) = (Gpu::new(cuda), cuda.upload(&[1u32, 2, 3, 4, 5, 6])?, cuda.alloc::<u32>(6)?);
    let mut sizes = [2usize];
    graph(|g| {
        let gpu0 = g.queue(&mut gpu0);
        let (mut a, mut b, sizes) = (g.memory(&mut a)?, g.memory(&mut b)?, g.memory(&mut sizes[..])?);
        gpu0.call(g, a.part_mut(1..4), |mut a| append(module, &mut a, 7));
        gpu0.call(g, (a.part(2..), b.part_mut(..4)), |(a, mut b)| cuda.copy(&mut b, &a));
        // Two parts of one buffer to read, and a slice of the host's, read as the call is made.
        gpu0.call(g, (a.part(..1), a.part(5..), b.part_mut(4..), sizes.part(..)), |(a, c, mut b, sizes)| -> Result {
            assert_eq!((a.lend(module)?.1, c.lend(module)?.1, b.lend(module)?.1, sizes), (1, 1, 2, &[2][..]));
            append(module, &mut b, 9)
        });
        g.run()
    })?;
    assert_eq!(a.read()?, [1, 27, 37, 47, 5, 6]);
    assert_eq!(b.read()?, [37, 47, 5, 6, 9, 9]);
    Ok(())
}

/// Calls at two streams, of which each waits for the one before, leave what they leave in order, and the GPU does the
/// waiting: the first one's kernel waits for a flag that the last one sets as it is made, so no thread waits for it.
#[test]
fn a_stream_waits_for_another_on_the_gpu_and_the_thread_that_runs_the_graph_does_not() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let (cuda, module) = (&cuda, &module);
    let (mut s0, mut s1) = (stream(cuda)?, stream(cuda)?);
    let (mut flag, mut seen, mut words) = (cuda.pinned::<u32>(1)?, cuda.pinned::<u32>(1)?, cuda.alloc::<u32>(100)?);
    let flag_at = flag.ptr();
    let flag = flag.atomics().first().ok_or("the flag has no word")?;
    graph(|g| -> Result {
        let (s0, s1) = (g.queue(&mut s0), g.queue(&mut s1));
        let (mut words, mut seen) = (g.memory(&mut words)?, g.memory(&mut seen)?);
        s0.call(g, (seen.part_mut(..), words.part_mut(..)), |(mut seen, mut words)| -> Result {
            waits(module, flag_at, &mut seen, HANG)?;
            append(module, &mut words, 1)
        });
        for (place, digit) in [(s1, 2), (s0, 3), (s1, 4)] {
            place.call(g, words.part_mut(..), move |mut words| append(module, &mut words, digit));
        }
        s0.call(g, (), |()| flag.store(1, Ordering::Release));
        for run in 0..5 {
            flag.store(0, Ordering::Release);
            g.run()?;
            assert_eq!(seen.host(g)?, [SEEN], "run {run}");
        }
        Ok(())
    })?;
    let digits = (0..5).fold(0u32, |words, _| words.wrapping_mul(10_000).wrapping_add(1234));
    assert_eq!(words.read()?, [digits; 100]);
    Ok(())
}

/// The work of two streams whose calls share no memory of the graph runs at once: a kernel of one sees the flag that a
/// kernel of the other sets.
#[test]
fn the_work_of_two_streams_that_shares_no_memory_runs_at_once() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let (cuda, module) = (&cuda, &module);
    let (mut s0, mut s1) = (stream(cuda)?, stream(cuda)?);
    let (flag, mut seen): (Buffer<u32>, _) = (cuda.alloc(1)?, cuda.alloc::<u32>(1)?);
    let flag = &flag;
    graph(|g| {
        let (s0, s1) = (g.queue(&mut s0), g.queue(&mut s1));
        let mut seen = g.memory(&mut seen)?;
        s0.call(g, seen.part_mut(..), |mut seen| waits(module, flag.ptr(), &mut seen, HANG));
        s1.call(g, (), |()| launch(module, SETS, Grid::new(1, 1), &[arg(&flag.ptr())]));
        g.run()
    })?;
    assert_eq!(seen.read()?, [SEEN]);
    Ok(())
}

/// A copy at a stream runs beside a kernel at another, to the GPU and from it: the kernel sees the flag that the copy
/// writes.
#[test]
fn a_copy_each_way_runs_beside_a_kernel_at_another_stream() -> Result {
    /// The copy of `one`, which holds 1, to `flag`, beside a kernel that waits for it.
    fn beside(cuda: &Cuda, module: &Module, one: &impl Memory<u32>, flag: &mut impl MemoryMut<u32>) -> Result {
        let (mut s0, mut s1, mut seen) = (stream(cuda)?, stream(cuda)?, cuda.alloc::<u32>(1)?);
        let flag_at = flag.ptr();
        graph(|g| {
            let (s0, s1, mut seen) = (g.queue(&mut s0), g.queue(&mut s1), g.memory(&mut seen)?);
            s0.call(g, seen.part_mut(..), move |mut seen| waits(module, flag_at, &mut seen, HANG));
            s1.call(g, (), |()| cuda.copy(flag, one));
            g.run()
        })?;
        assert_eq!(seen.read()?, [SEEN]);
        Ok(())
    }
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let mut one = cuda.pinned(1)?;
    one.host_mut()?[0] = 1;
    beside(&cuda, &module, &one, &mut cuda.alloc(1)?)?;
    beside(&cuda, &module, &cuda.upload(&[1])?, &mut cuda.pinned(1)?)
}

/// A call at a CPU that shares no memory with a call at the GPU is made while that one's kernel runs: the kernel sees
/// the flag that it sets.
#[test]
fn a_call_at_a_cpu_that_shares_no_memory_with_a_kernel_runs_beside_it() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let module = &module;
    let (mut cpu0, mut gpu0) = (cpu()?, Gpu::new(&cuda));
    let (mut flag, mut seen) = (cuda.pinned::<u32>(1)?, cuda.pinned::<u32>(1)?);
    let flag_at = flag.ptr();
    let flag = flag.atomics().first().ok_or("the flag has no word")?;
    let mut x = [0];
    graph(|g| {
        let (cpu0, gpu0) = (g.cpu(&mut cpu0), g.queue(&mut gpu0));
        let (mut seen, mut x) = (g.memory(&mut seen)?, g.memory(&mut x[..])?);
        gpu0.call(g, seen.part_mut(..), |mut seen| waits(module, flag_at, &mut seen, HANG));
        cpu0.call(g, (), |()| flag.store(1, Ordering::Release));
        // It waits for the kernel, and finds what that wrote.
        cpu0.call(g, (seen.part(..), x.part_mut(..)), |(seen, x)| x.copy_from_slice(seen));
        g.run()
    })?;
    assert_eq!(x, [SEEN]);
    Ok(())
}

/// A run returns once the GPU has done the work of its last calls, at the null stream and at a stream of its own: what
/// their kernels write to memory that the host reads without waiting is there.
#[test]
fn a_run_returns_once_the_gpu_has_done_its_work() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let (cuda, module) = (&cuda, &module);
    for mut gpu0 in [Gpu::new(cuda), stream(cuda)?] {
        let (flag, mut out) = (cuda.alloc::<u32>(1)?, cuda.pinned::<u32>(1)?);
        let flag = &flag;
        graph(|g| -> Result {
            let (gpu0, mut out) = (g.queue(&mut gpu0), g.memory(&mut out)?);
            gpu0.call(g, out.part_mut(..), |mut out| waits(module, flag.ptr(), &mut out, LOOKS));
            for run in 0..5 {
                out.host_mut(g)?[0] = 0;
                g.run()?;
                assert_eq!(out.host(g)?, [NOT_SEEN], "run {run}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// What the GPU refuses is an error of the call that asked it, and the GPU works on.
#[test]
fn a_launch_that_is_refused_is_an_error_of_its_call() -> Result {
    let Some((cuda, module, _alone)) = gpu()? else { return Ok(()) };
    let module = &module;
    let (mut gpu0, mut a) = (Gpu::new(&cuda), cuda.alloc::<u32>(4)?);
    let mut blocks = [0u32];
    graph(|g| -> Result {
        let gpu0 = g.queue(&mut gpu0);
        let (mut a, mut blocks) = (g.memory(&mut a)?, g.memory(&mut blocks[..])?);
        let line = line!() + 1;
        gpu0.call(g, (a.part_mut(..), blocks.part(..)), |(a, blocks)| {
            let args = (a.ptr(), 4u32, 1u32);
            launch(module, APPEND, Grid::new(blocks[0], 32), &[arg(&args.0), arg(&args.1), arg(&args.2)])
        });
        let e = g.run().err().ok_or("run gave Ok")?.to_string();
        assert!(e.starts_with(&format!("the call at {}:{line}:14: cuLaunchKernel: ", file!())), "{e}");
        blocks.host_mut(g)?[0] = 1;
        g.run()?;
        Ok(())
    })?;
    assert_eq!(a.read()?, [1; 4]);
    Ok(())
}

/// A part that a buffer, or memory that the host reaches too, does not have is an error of its call's.
#[test]
fn a_part_that_a_gpus_memory_does_not_have_is_an_error_of_the_call() -> Result {
    let Some((cuda, _, _alone)) = gpu()? else { return Ok(()) };
    let (mut gpu0, mut a, mut x) = (Gpu::new(&cuda), cuda.alloc::<u32>(4)?, cuda.pinned::<u32>(4)?);
    let why = |e: Result<(), Error>| -> Result<String> { Ok(e.err().ok_or("run gave Ok")?.why().to_string()) };
    let said = "a part from element 3 up to 5 of memory of 4 elements";
    let e = graph(|g| {
        let (gpu0, a) = (g.queue(&mut gpu0), g.memory(&mut a)?);
        gpu0.call(g, a.part(3..5), |_| ());
        g.run()
    });
    assert_eq!(why(e)?, said);
    let e = graph(|g| {
        let (gpu0, mut x) = (g.queue(&mut gpu0), g.memory(&mut x)?);
        gpu0.call(g, x.part_mut(3..5), |_| ());
        g.run()
    });
    assert_eq!(why(e)?, said);
    Ok(())
}

/// Memory of another GPU than the call is at is an error of the call, and memory of the same GPU is none, whichever
/// `Cuda` it is of.
#[test]
fn memory_of_another_gpu_than_the_call_is_at_is_an_error_of_the_call() -> Result {
    let Some((cuda0, _, _alone)) = gpu()? else { return Ok(()) };
    let is_another = Cuda::count()? > 1;
    if !is_another {
        eprintln!("two GPUs: skipped, the driver shows 1; the test runs on GPU 0 twice");
    }
    let cuda1 = Cuda::on(usize::from(is_another))?;
    let (mut gpu0, mut gpu1) = (Gpu::new(&cuda0), Gpu::new(&cuda1));
    let (mut a, mut x) = (cuda0.alloc::<u32>(4)?, cuda0.pinned::<u32>(4)?);
    let want = is_another.then_some("the memory is on another GPU than the call is at".to_string());
    let why = |run: Result<(), Error>| run.err().map(|e| e.why().to_string());
    graph(|g| -> Result {
        let (gpu0, gpu1) = (g.queue(&mut gpu0), g.queue(&mut gpu1));
        let (mut a, x) = (g.memory(&mut a)?, g.memory(&mut x)?);
        gpu0.call(g, (a.part_mut(..), x.part(..)), |(mut a, x)| cuda0.copy(&mut a, &x));
        g.run()?;
        gpu1.call(g, a.part_mut(..), |_| ());
        assert_eq!(why(g.run()), want, "a buffer, to write");
        Ok(())
    })?;
    graph(|g| -> Result {
        let (gpu1, x) = (g.queue(&mut gpu1), g.memory(&mut x)?);
        gpu1.call(g, x.part(..), |_| ());
        assert_eq!(why(g.run()), want, "memory that the host reaches too, to read");
        Ok(())
    })
}

/// Memory that the host and a GPU have in common is reached by calls at both. The host's alone, of the same type, is
/// reached by calls at CPUs, and is an error of a call at a GPU.
#[test]
fn common_memory_is_reached_by_the_host_and_by_a_gpu_where_there_is_one() -> Result {
    let cpu0 = || -> Result<Cpu> { Ok(Cpu::on(&kernite_cpu::cpus()?[..1])?) };
    let written = |g: &mut Graph, cuda: Option<&Cuda>| -> Result<Mem<Common<u32>>> {
        let cpu0 = g.cpu(cpu0()?);
        let mut x = g.memory(Box::new(Common::new(cuda, 4)?))?;
        assert_eq!((x.len(), x.host(g)?), (4, &[0; 4][..]));
        x.host_mut(g)?[3] = 5;
        cpu0.call(g, x.part_mut(1..3), |x| x.fill(2));
        Ok(x)
    };
    let mut g = Graph::new();
    let x = written(&mut g, None)?;
    g.run()?;
    assert_eq!(x.host(&g)?, [0, 2, 2, 5]);

    let Some((cuda, _, _alone)) = gpu()? else { return Ok(()) };
    let gpu0 = g.queue(Gpu::new(&cuda));
    gpu0.call(&mut g, x.part(..), |_| ());
    assert_eq!(g.run().err().ok_or("run gave Ok")?.why().to_string(), "the memory is the host's alone");

    let mut g = Graph::new();
    let mut x = written(&mut g, Some(&cuda))?;
    let gpu0 = g.queue(Gpu::new(&cuda));
    let mut a = g.memory(Box::new(cuda.alloc::<u32>(4)?))?;
    gpu0.call(&mut g, (x.part(1..), a.part_mut(..3)), |(x, mut a)| cuda.copy(&mut a, &x));
    gpu0.call(&mut g, (a.part(..2), x.part_mut(..2)), |(a, mut x)| cuda.copy(&mut x, &a));
    g.run()?;
    assert_eq!(x.host(&g)?, [2, 2, 2, 5]);
    gpu0.call(&mut g, x.part(3..5), |_| ());
    let said = "a part from element 3 up to 5 of memory of 4 elements";
    assert_eq!(g.run().err().ok_or("run gave Ok")?.why().to_string(), said);
    Ok(())
}
