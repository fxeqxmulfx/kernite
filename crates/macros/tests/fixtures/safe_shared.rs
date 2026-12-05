//! A crate that forbids `unsafe_code` has GPU kernels that are no `unsafe fn` and share their blocks' memory: each
//! thread writes its own float of it, waits at `bar.sync(0)`, and reads the float of the thread opposite it. The
//! launcher checks that the shared memory has a float for each thread of a block, the memory the kernel declares and
//! what the launch gives alike, and the test runs the kernels on the GPU, if there is one that can, and holds each to
//! a scalar reference bit for bit. Rust builds the crate without a word, under `#![deny(warnings)]`.

#![deny(warnings)]
#![forbid(unsafe_code)]

#[kernite_macros::kernels]
pub mod gpu {
    /// `y[i]`, the float of `x` at the thread opposite thread `i` in its block, for each `i < n`, or 0 where that
    /// thread has no float, through shared memory the kernel declares.
    pub extern "ptx-kernel" fn reverse(x: *const f32, y: *mut f32, n: u32) {
        let tile: shared<[f32; 256], 16>;
        let (i, t, s, mine, j, base): (u32, u32, u32, u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        let v: f32;
        mov.f32(v, 0.0);
        if inside {
            ld.global.f32(v, [at_x]);
        }
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], v);
        bar.sync(0);
        sub.u32(j, s, t);
        sub.u32(j, j, 1);
        mad.lo.u32(j, j, 4, base);
        ld.shared.f32(v, [j]);
        if inside {
            st.global.f32([at_y], v);
        }
    }

    /// As [`reverse`], through the shared memory the launch gives.
    pub extern "ptx-kernel" fn reverse_given(x: *const f32, y: *mut f32, n: u32) {
        let tile: shared<[f32]>;
        let (i, t, s, mine, j, base): (u32, u32, u32, u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        let v: f32;
        mov.f32(v, 0.0);
        if inside {
            ld.global.f32(v, [at_x]);
        }
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], v);
        bar.sync(0);
        sub.u32(j, s, t);
        sub.u32(j, j, 1);
        mad.lo.u32(j, j, 4, base);
        ld.shared.f32(v, [j]);
        if inside {
            st.global.f32([at_y], v);
        }
    }

    /// This thread's index among all the grid's.
    fn global_index(i: u32) {
        let (block, size, thread): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
    }
}

/// What the reversing kernels leave in `y` of `n` floats of `x`, in blocks of `threads`.
#[cfg(test)]
fn reversed(x: &[f32], n: usize, threads: usize) -> Vec<u32> {
    (0..n)
        .map(|i| {
            let opposite = i - i % threads + (threads - 1 - i % threads);
            if opposite < n { x[opposite].to_bits() } else { 0 }
        })
        .collect()
}

#[test]
fn each_block_reverses_its_floats_through_shared_memory_and_the_launch_holds_a_float_for_each_thread() {
    use kernite_cuda::{Cuda, Grid};

    if Cuda::count().unwrap() == 0 {
        return eprintln!("no GPU: skipped");
    }
    let cuda = Cuda::new().unwrap();
    let kernels = gpu::Kernels::load(&cuda).unwrap();
    let n = 1000;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 7.0).collect();
    let xs = cuda.upload(&x).unwrap();
    let bits = |ys: &kernite_cuda::Buffer<f32>| ys.read().unwrap().iter().map(|y| y.to_bits()).collect::<Vec<_>>();
    for threads in [256, 100, 1] {
        let grid = Grid::new((n as u32).div_ceil(threads), threads);
        let want = reversed(&x, n, threads as usize);
        let mut ys = cuda.alloc::<f32>(n).unwrap();
        kernels.reverse(grid, &xs, &mut ys, n as u32).unwrap();
        assert_eq!(bits(&ys), want, "reverse, {threads} threads a block");
        let mut ys = cuda.alloc::<f32>(n).unwrap();
        kernels.reverse_given(grid.with_shared(4 * threads), &xs, &mut ys, n as u32).unwrap();
        assert_eq!(bits(&ys), want, "reverse_given, {threads} threads a block");
    }
    // A block of more threads than the shared memory has floats runs no kernel.
    let mut ys = cuda.alloc::<f32>(n).unwrap();
    let refused = kernels.reverse(Grid::new(1, 512), &xs, &mut ys, n as u32).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "cuLaunchKernel: `reverse` is safe on this launch only if `256 >= grid.threads[0]`, so that each element it \
         reaches of its shared memory is inside it, and that does not hold: `grid.threads[0]` is 512"
    );
    let refused = kernels.reverse_given(Grid::new(4, 256).with_shared(1020), &xs, &mut ys, n as u32).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "cuLaunchKernel: `reverse_given` is safe on this launch only if `grid.shared >= 4 * grid.threads[0]`, so that \
         each element it reaches of its shared memory is inside it, and that does not hold: `grid.shared` is 1020, \
         `grid.threads[0]` is 256"
    );
}
