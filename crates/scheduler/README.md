# kernite-scheduler

kernite-scheduler calls kernels as a graph. Each call is made at a place, the threads of some CPUs or a stream of a GPU,
and says what memory it reads and writes. It waits for the calls before it that write what it reaches, or reach what it
writes, and for no other, so the rest run at once: kernels on two sockets and a GPU, and the copies between them. A
crate of kernels adds it, beside `kernite-macros`.

```sh
cargo add kernite-macros kernite-cuda kernite-cpu kernite-scheduler
```

```rust,no_run
use kernite_cuda::{Cuda, Grid};
use kernite_scheduler::{Cpu, Gpu, graph};

#[kernite_macros::kernels]
mod cpu {
    /// `x[i] = v` for each element of `x`.
    pub extern "sysv64" fn fill(x: &mut [u32], v: u64) {
        let i: gpr;
        zero(i);
        label(top);
        cmp(i, x.len);
        jae(done);
        mov([x + i * 4], v.r32);
        inc(i);
        jmp(top);
        label(done);
    }

    /// The sum of `x`, wrapping.
    pub extern "sysv64" fn sum(x: &[u32]) -> u64 {
        let (i, s): (gpr, gpr);
        zero(i);
        zero(s);
        label(top);
        cmp(i, x.len);
        jae(done);
        add(s.r32, [x + i * 4]);
        inc(i);
        jmp(top);
        label(done);
        ret(s);
    }
}

#[kernite_macros::kernels]
mod gpu {
    /// `x[i] *= a` for each `i < n`, wrapping.
    pub extern "ptx-kernel" fn times(a: u32, x: *mut u32, n: u32) {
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
        mul.lo.u32(v, v, a);
        st.global.u32([at], v);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cuda = Cuda::new()?;
    let kernels = gpu::Kernels::load(&cuda)?;
    // The CPUs of one socket, those of the other, and the GPU.
    let (mut cpu0, mut cpu1, mut gpu0) = (Cpu::on(&[0, 1, 2, 3])?, Cpu::on(&[4, 5, 6, 7])?, Gpu::new(&cuda));
    // The host and the GPU both reach `x` and `y`, the GPU alone `a`, and the host alone `sums`.
    let (mut x, mut y, mut a) = (cuda.pinned::<u32>(1000)?, cuda.pinned::<u32>(1000)?, cuda.alloc::<u32>(1000)?);
    let mut sums = [0; 2];
    graph(|g| {
        let (cpu0, cpu1, gpu0) = (g.cpu(&mut cpu0), g.cpu(&mut cpu1), g.queue(&mut gpu0));
        let (mut x, mut y, mut a) = (g.memory(&mut x)?, g.memory(&mut y)?, g.memory(&mut a)?);
        let mut sums = g.memory(&mut sums[..])?;
        cpu0.call(g, x.part_mut(..500), |x| cpu::fill(x, 1));
        cpu1.call(g, x.part_mut(500..), |x| cpu::fill(x, 2));
        gpu0.call(g, (x.part(..), a.part_mut(..)), |(x, mut a)| cuda.copy(&mut a, &x));
        gpu0.call(g, a.part_mut(..), |mut a| kernels.times(Grid::new(4, 256), 3, &mut a, 1000));
        gpu0.call(g, (a.part(..), y.part_mut(..)), |(a, mut y)| cuda.copy(&mut y, &a));
        cpu0.call(g, (y.part(..500), sums.part_mut(..1)), |(y, sum)| sum[0] = cpu::sum(y));
        cpu1.call(g, (y.part(500..), sums.part_mut(1..)), |(y, sum)| sum[0] = cpu::sum(y));
        g.run()
    })?;
    assert_eq!(sums, [1500, 3000]);
    Ok(())
}
```

The two fills run at once. The first copy waits for both; the kernel waits for that copy, and the second copy for the
kernel, on the GPU, with no thread waiting; and the two sums wait for the second copy, and run at once. A graph is run
as often as it is asked, for no more than what its calls cost and a hand-over between its threads where a call waits for
one of another place. rustc checks how a call borrows its memory, as it checks a function's call, and the graph needs no
`unsafe` but that of the kernels that are `unsafe` themselves and of a second stream of one GPU.

The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-scheduler).
