//! The calls of a graph, in each form that `calls!` takes: the tests run them, and each leaves what it leaves written
//! by hand. Rust builds the crate without a word, under `#![deny(warnings)]`, and Clippy says nothing of it.

#![deny(warnings)]

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use kernite_graph::{Cpu, CpuPlace, Error, Gpu, Graph, Mem};
    use kernite_macros::calls;

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    /// Gives `write` a graph, which is dropped when it returns, so that what was lent to it is free again.
    fn graph<'env, R>(write: impl FnOnce(&mut Graph<'env>) -> R) -> R {
        write(&mut Graph::new())
    }

    #[kernite_macros::kernels]
    mod kernels {
        /// `x[i] = v` for each `i` below the last multiple of 8 of `x`'s length.
        pub extern "sysv64" fn fill(x: &mut [f32], v: f32) {
            let (i, j): (gpr, gpr);
            let w: ymm;
            vbroadcastss(w, v);
            zero(i);
            label(top);
            lea(j, [i + 8]);
            cmp(j, x.len);
            ja(done);
            vmovups([x + i * 4], w);
            add(i, 8);
            jmp(top);
            label(done);
        }

        /// `x[i] = v`, for each `i < n`, `n` not 0.
        pub unsafe extern "sysv64" fn set(x: *mut u32, n: u64, v: u64) {
            label(top);
            mov([x], v.r32);
            add(x, 4);
            dec(n);
            jnz(top);
        }

        /// The sum of the `n` integers at `x`, `n` not 0.
        pub unsafe extern "sysv64" fn sum(x: *const u32, n: u64) -> u32 {
            let s: gpr;
            zero(s);
            label(top);
            add(s.r32, dword[x]);
            add(x, 4);
            dec(n);
            jnz(top);
            ret(s.r32);
        }

        /// `x[i] += 1` for each `i < n` of the thread's, which are each `grid.threads`th from its own number on.
        #[cooperative]
        pub unsafe extern "sysv64" fn bump(x: *mut u32, n: u64) {
            let i: gpr;
            mov(i, grid.thread);
            label(top);
            cmp(i, n);
            jae(done);
            inc(dword[x + i * 4]);
            add(i, grid.threads);
            jmp(top);
            label(done);
            grid.sync();
        }
    }

    #[kernite_macros::kernels]
    mod gpu {
        /// `x[i] = x[i] * m + a` for each `i < n`.
        pub extern "ptx-kernel" fn step(x: *mut u32, m: u32, a: u32, n: u32) {
            let (block, size, thread, i): (u32, u32, u32, u32);
            mov.u32(block, ctaid.x);
            mov.u32(size, ntid.x);
            mov.u32(thread, tid.x);
            mad.lo.u32(i, block, size, thread);
            let past: pred;
            setp.ge.u32(past, i, n);
            if past {
                ret();
            }
            let at: u64;
            mad.wide.u32(at, i, 4, x);
            let v: u32;
            ld.global.u32(v, [at]);
            mad.lo.u32(v, v, m, a);
            st.global.u32([at], v);
        }

        /// The same, for addresses that the launch gives.
        pub unsafe extern "ptx-kernel" fn from(x: *const u32, y: *mut u32, m: u32, n: u32) {
            let (block, size, thread, i): (u32, u32, u32, u32);
            mov.u32(block, ctaid.x);
            mov.u32(size, ntid.x);
            mov.u32(thread, tid.x);
            mad.lo.u32(i, block, size, thread);
            let past: pred;
            setp.ge.u32(past, i, n);
            if past {
                ret();
            }
            let (from, to): (u64, u64);
            mad.wide.u32(from, i, 4, x);
            mad.wide.u32(to, i, 4, y);
            let v: u32;
            ld.global.u32(v, [from]);
            mul.lo.u32(v, v, m);
            st.global.u32([to], v);
        }
    }

    /// The first of the CPUs that the test may run on, and the last.
    fn places() -> Result<[Cpu; 2]> {
        let cpus = kernite_cpu::cpus()?;
        let (first, last) = (cpus.first().ok_or("no CPU")?, cpus.last().ok_or("no CPU")?);
        Ok([Cpu::on(&[*first])?, Cpu::on(&[*last])?])
    }

    /// `y += x`, as a Rust function.
    fn add(x: &[u32], y: &mut [u32]) {
        y.iter_mut().zip(x).for_each(|(y, x)| *y += x);
    }

    /// `x = [v; N]`, of any type.
    fn all<T: Copy, const N: usize>(x: &mut [T], v: T) {
        x[..N].fill(v);
    }

    /// What `x` adds up to.
    fn total(x: &[u32]) -> u32 {
        x.iter().sum()
    }

    /// `x += by`.
    fn bump(x: &mut [u32], by: u32) {
        x.iter_mut().for_each(|x| *x += by);
    }

    type One<'x> = &'x [u32];

    /// The number of these digits, each the first of its slice's.
    #[allow(clippy::too_many_arguments, reason = "they are more parts than a tuple of them has")]
    fn digits(a: One, b: One, c: One, d: One, e: One, f: One, g: One, h: One, i: One, j: One, k: One, l: One) -> u64 {
        [a, b, c, d, e, f, g, h, i, j, k, l].iter().fold(0, |n, digit| n * 10 + u64::from(digit[0]))
    }

    /// What tells a call from another: an error, once.
    fn fails_once(x: &mut [u32], calls: &AtomicUsize) -> Result<(), &'static str> {
        x[0] += 1;
        if calls.fetch_add(1, SeqCst) == 0 { Err("the first run") } else { Ok(()) }
    }

    /// Memory whole and in parts, to read and to write, the result of a call to an element, and numbers that are worked
    /// out as the calls are written.
    #[test]
    fn functions_are_called_on_parts_of_memory_and_their_results_go_to_elements() -> Result {
        let [mut cpu0, mut cpu1] = places()?;
        let (mut x, mut y, mut sums, half) = (vec![0u32; 10], vec![1u32; 10], [0u32; 3], 5);
        graph(|g| -> Result {
            let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
            let (mut x, mut y) = (g.memory(&mut x[..])?, g.memory(&mut y[..])?);
            let mut sums = g.memory(&mut sums[..])?;
            calls! { g =>
                cpu0: all::<_, 5>(&mut x[..half], 2);
                cpu1: all::<u32, 5>(&mut x[half..], half as u32 + 1);
                cpu0: add(&x, &mut y);
                cpu0: sums[0] = total(&y[..half]);
                cpu1: sums[2 - 1] = total(&y[half..=9]);
                cpu1: sums[2] = total(&x,)
            }
            Ok(g.run()?)
        })?;
        assert_eq!((y, sums), ([[3; 5], [7; 5]].concat(), [15, 35, 40]));
        Ok(())
    }

    /// A call has any number of parts, of memory that it reads and writes: 13, where its result goes to one, and 12,
    /// the most that a tuple has.
    #[test]
    fn a_call_has_any_number_of_parts() -> Result {
        const THREE: One = &[3];
        let [mut cpu0, _] = places()?;
        let (mut x, mut n) = ([9u32, 8, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4], [0; 2]);
        graph(|g| {
            let (cpu0, x, mut n) = (g.cpu(&mut cpu0), g.memory(&mut x[..])?, g.memory(&mut n[..])?);
            calls! { g =>
                cpu0: n[0] = digits(&x, &x[1..], &x[2..], &x[3..], &x[4..], &x[5..], &x[6..], &x[7..], &x[8..], &x[9..],
                    &x[10..], &x[11..]);
                cpu0: n[1] = digits(&x, &x[1..], &x[2..], &x[3..], &x[4..], &x[5..], &x[6..], &x[7..], &x[8..], &x[9..],
                    &x[10..], THREE);
            }
            g.run()
        })?;
        assert_eq!(n, [987_654_321_234, 987_654_321_233]);
        Ok(())
    }

    /// The kernels that kernite compiles: one that is no `unsafe fn` is called with no `unsafe`, in a function that has
    /// the CPU's features, and one that is an `unsafe fn` is given addresses.
    #[test]
    fn kernels_are_called_as_functions_are() -> Result {
        #[target_feature(enable = "avx2")]
        fn safe(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
            graph(|g| {
                let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
                calls! { g => cpu0: kernels::fill(&mut x[8..], 2.5); }
                g.run()
            })
        }
        let [mut cpu0, mut cpu1] = places()?;
        let mut x = [0.0; 24];
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2, and so AVX.
            unsafe { safe(&mut cpu0, &mut x) }?;
            assert_eq!((x[7], &x[8..]), (0.0, &[2.5; 16][..]));
        }
        let (mut y, mut sums) = ([1u32; 100], [0; 2]);
        graph(|g| {
            let (cpu0, cpu1) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1));
            let (mut y, mut sums) = (g.memory(&mut y[..])?, g.memory(&mut sums[..])?);
            // SAFETY: each is given as many integers as it is told.
            calls! { g =>
                cpu0: unsafe { kernels::set(&raw mut y[40..], 50, 7) };
                cpu1: sums[0] = unsafe { kernels::sum(&raw const y[..40], 40) };
                cpu1: sums[1] = unsafe { kernels::sum(&raw const y, 100) };
                cpu0: unsafe { kernels::bump(cpu0.grid(1, 1), &raw mut y, 100) };
            }
            g.run()
        })?;
        assert_eq!((sums, &y[39..41], &y[89..91]), ([40, 40 + 350 + 10], &[2, 8][..], &[8, 2][..]));
        Ok(())
    }

    /// The memory of one layer of something.
    struct Layer {
        x: Mem<[u32]>,
        sums: [Mem<[u32]>; 2],
    }

    /// The first of two places.
    fn first(cpus: &[CpuPlace; 2]) -> CpuPlace {
        cpus[0]
    }

    /// The places, the memory and the graph are any expressions, and a graph is written by functions.
    #[test]
    fn places_memory_and_the_graph_are_any_expressions() -> Result {
        fn layer(graphs: &mut [&mut Graph], cpus: &[CpuPlace; 2], layer: &mut Layer) {
            calls! { graphs[0] =>
                cpus[0]: all::<u32, { 1 + 2 }>(&mut layer.x[..3], 4);
                cpus[1]: layer.sums[1][0] = total(&layer.x[..]);
                self::first(cpus): <[u32]>::fill(&mut layer.sums[0][..], 9);
                first(cpus): add(&layer.sums[0][..1], &mut layer.x[1..]);
            }
        }
        let mut cpus = places()?;
        let (mut x, mut a, mut b) = ([0; 4], [0; 1], [0; 1]);
        graph(|g| -> Result {
            let cpus = cpus.each_mut().map(|cpu| g.cpu(cpu));
            let sums = [g.memory(&mut a[..])?, g.memory(&mut b[..])?];
            let mut layer_of = Layer { x: g.memory(&mut x[..])?, sums };
            layer(&mut [&mut *g], &cpus, &mut layer_of);
            Ok(g.run()?)
        })?;
        assert_eq!((x, a, b), ([4, 13, 4, 0], [9], [12]));
        Ok(())
    }

    /// Adds what it holds, a number that no call takes away.
    struct Adds(Vec<u32>);

    impl Adds {
        fn to(&self, x: &mut [u32]) {
            add(&self.0, x);
        }

        fn many<const N: u32>(&self, x: &mut [u32]) {
            x.iter_mut().zip(&self.0).for_each(|(x, add)| *x += add * N);
        }
    }

    /// What a method is called on is borrowed, where it is, or through a reference, when the call is written: it is
    /// there for the next call, and after the graph.
    #[test]
    fn what_a_method_is_called_on_is_borrowed() -> Result {
        let [mut cpu0, mut cpu1] = places()?;
        let (adds, pair) = (Adds(vec![1, 2]), [Adds(vec![10, 20]), Adds(vec![100, 200])]);
        let mut x = [0; 2];
        graph(|g| {
            let (cpu0, cpu1, mut x) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1), g.memory(&mut x[..])?);
            let by_reference = &pair;
            calls! { g =>
                cpu0: adds.to(&mut x);
                cpu1: adds.many::<3>(&mut x);
            }
            calls! { g => cpu1: by_reference[0].to(&mut x) }
            for adds in by_reference {
                calls! { g => cpu0: adds.to(&mut x) }
            }
            g.run()
        })?;
        assert_eq!((x, adds.0, pair[1].0.len()), ([124, 248], vec![1, 2], 2));
        Ok(())
    }

    /// What is no part of memory, and the ends of a part, are worked out once, when their call is written, and not in
    /// each run.
    #[test]
    fn values_and_the_ends_of_parts_are_worked_out_once_when_the_call_is_written() -> Result {
        let ([mut cpu0, _], counts) = (places()?, [const { Cell::new(0) }; 2]);
        let next = |of: usize| {
            counts[of].set(counts[of].get() + 1);
            counts[of].get()
        };
        let mut x = [0u32; 4];
        graph(|g| {
            let (cpu0, mut x) = (g.cpu(&mut cpu0), g.memory(&mut x[..])?);
            calls! { g =>
                cpu0: <[u32]>::fill(&mut x[..next(0)], next(1) as u32);
                cpu0: x[next(0)] = u32::pow(next(1) as u32, 3);
            }
            assert_eq!(counts, [const { Cell::new(2) }; 2]);
            g.run()?;
            g.run()
        })?;
        assert_eq!((x, counts), ([1, 0, 8, 0], [const { Cell::new(2) }; 2]));
        Ok(())
    }

    /// How many of `x` are `v`.
    fn count(x: &[u8], v: u8) -> u32 {
        x.iter().map(|x| u32::from(*x == v)).sum()
    }

    /// Any function is called so: a file is written and read at a place of its own, from memory that a call has written
    /// and to memory that one reads next.
    #[test]
    fn a_file_is_written_and_read_by_calls() -> Result {
        use std::os::unix::fs::FileExt;

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("calls.bin");
        let file = std::fs::File::options().read(true).write(true).create(true).truncate(true).open(path)?;
        let [mut cpu0, mut disk] = places()?;
        let (mut x, mut y, mut sevens) = ([0u8; 100], [0u8; 100], [0u32; 1]);
        graph(|g| {
            let (cpu0, disk) = (g.cpu(&mut cpu0), g.cpu(&mut disk));
            let (mut x, mut y) = (g.memory(&mut x[..])?, g.memory(&mut y[..])?);
            let mut sevens = g.memory(&mut sevens[..])?;
            calls! { g =>
                cpu0: <[u8]>::fill(&mut x[..60], 7);
                disk: file.write_all_at(&x[..60], 0);
                disk: file.read_exact_at(&mut y[40..], 0);
                cpu0: sevens[0] = count(&y[40..], 7);
            }
            g.run()
        })?;
        assert_eq!((sevens, &y[..40]), ([60], &[0; 40][..]));
        Ok(())
    }

    /// The error of a call goes out of the run, and says where the call is written: its place.
    #[test]
    fn the_error_of_a_call_says_where_it_is_written() -> Result {
        let ([mut cpu0, _], runs) = (places()?, AtomicUsize::new(0));
        let mut x = [0u32; 1];
        let runs = &runs;
        graph(|g| -> Result {
            let (cpu0, mut x) = (g.cpu(&mut cpu0), g.memory(&mut x[..])?);
            let line = line!() + 3;
            calls! { g =>
                cpu0: <[u32]>::fill(&mut x, 5);
                cpu0: fails_once(&mut x, runs);
                cpu0: all::<u32, 1>(&mut x[2..], 3);
            }
            let at = |line| format!("the call at {}:{line}:17: ", file!());
            let e = g.run().err().ok_or("run gave Ok")?;
            assert_eq!(e.to_string(), at(line) + "the first run");
            let e = g.run().err().ok_or("run gave Ok")?;
            assert_eq!(e.to_string(), at(line + 1) + "a part from element 2 up to 1 of memory of 1 elements");
            Ok(())
        })?;
        assert_eq!(x, [6]);
        Ok(())
    }

    /// A graph of no calls, and one whose calls are written one at a time, in a loop.
    #[test]
    fn calls_are_written_in_several_places() -> Result {
        let [mut cpu0, mut cpu1] = places()?;
        let mut x = [1u32; 1];
        graph(|g| {
            let cpus = [g.cpu(&mut cpu0), g.cpu(&mut cpu1)];
            let mut x = g.memory(&mut x[..])?;
            calls! { g => }
            for call in 0..8 {
                calls! { g => cpus[call % 2]: x[0] = u32::wrapping_add(call as u32, 0) }
                calls!(g => cpus[call / 4]: bump(&mut x, 10));
            }
            g.run()
        })?;
        assert_eq!(x, [17]);
        Ok(())
    }

    /// A call is named by the function that it is of, or the method, and one of what has no name by none.
    #[test]
    fn a_call_is_named_by_its_function() -> Result {
        let [mut cpu0, _] = places()?;
        let (pair, mut x, mut sums) = ([Adds(vec![1, 2]), Adds(vec![10, 20])], [1; 5], [0; 1]);
        let timings = graph(|g| {
            let (cpu0, mut x) = (g.cpu(&mut cpu0), g.memory(&mut x[..])?);
            let mut sums = g.memory(&mut sums[..])?;
            calls! { g =>
                cpu0: bump(&mut x, 1);
                cpu0: all::<u32, { 1 + 2 }>(&mut x, 7);
                cpu0: <[u32]>::fill(&mut x[..1], 5);
                cpu0: sums[0] = self::total(&x[1..]);
                cpu0: pair[1].to(&mut x);
                cpu0: pair[0].many::<3>(&mut x);
                cpu0: unsafe { kernels::set(&raw mut x, 2, 7) };
                cpu0: [drop::<&[u32]>][0](&x);
            }
            g.run_timed()
        })?;
        let names: Vec<&str> = timings.iter().map(|timing| timing.name).collect();
        assert_eq!(names, ["bump", "all", "fill", "total", "to", "many", "set", ""]);
        assert_eq!((x, sums), ([7, 7, 7, 2, 2], [7 + 7 + 2 + 2]));
        Ok(())
    }

    /// Copies, launchers with no `unsafe` and launchers of addresses go to the GPU, beside calls at two CPUs.
    #[test]
    fn launchers_and_copies_are_called_at_a_gpu() -> Result {
        if kernite_cuda::Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = kernite_cuda::Cuda::new()?;
        let (gpu, [mut cpu0, mut cpu1], mut gpu0) = (gpu::Kernels::load(&cuda)?, places()?, Gpu::new(&cuda));
        let (mut x, mut y) = (cuda.pinned::<u32>(64)?, cuda.pinned::<u32>(64)?);
        let (mut a, mut b, mut sums) = (cuda.alloc::<u32>(64)?, cuda.alloc::<u32>(64)?, [0u32; 2]);
        let grid = kernite_cuda::Grid::new(2, 32);
        graph(|g| -> Result {
            let (cpu0, cpu1, gpu0) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1), g.queue(&mut gpu0));
            let (mut x, mut y) = (g.memory(&mut x)?, g.memory(&mut y)?);
            let (mut a, mut b) = (g.memory(&mut a)?, g.memory(&mut b)?);
            let mut sums = g.memory(&mut sums[..])?;
            // SAFETY: each kernel is given as many integers as it is told.
            calls! { g =>
                cpu0: <[u32]>::fill(&mut x[..32], 1);
                cpu1: <[u32]>::fill(&mut x[32..], 2);
                gpu0: cuda.copy(&mut a, &x);
                gpu0: gpu.step(grid, &mut a, 10, 3, 64);
                gpu0: unsafe { gpu.from(grid, &raw const a[..32], &raw mut b[32..], 2, 32) };
                gpu0: unsafe { gpu.from(grid, &raw const a[32..], &raw mut b[..32], 3, 32) };
                gpu0: cuda.copy(&mut y, &b);
                cpu0: sums[0] = total(&y[..32]);
                cpu1: sums[1] = total(&y[32..]);
            }
            g.run()?;
            assert_eq!(sums.host(g)?, [(2 * 10 + 3) * 3 * 32, (10 + 3) * 2 * 32]);
            Ok(g.run()?)
        })?;
        assert_eq!(sums, [(2 * 10 + 3) * 3 * 32, (10 + 3) * 2 * 32]);
        Ok(())
    }
}

/// In a crate that forbids `unsafe_code`, a graph of calls is written and run.
pub mod safe {
    #![forbid(unsafe_code)]

    use kernite_graph::{Cpu, Error, Graph};
    use kernite_macros::calls;

    fn twice(x: &mut [f32]) {
        x.iter_mut().for_each(|x| *x *= 2.0);
    }

    /// `x`, twice, at `cpu0`.
    pub fn twice_at(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
        let mut g = Graph::new();
        let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
        calls! { &mut g => cpu0: twice(&mut x); }
        g.run()
    }
}
