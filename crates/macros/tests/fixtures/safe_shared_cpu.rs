//! A crate that forbids `unsafe_code` has x86 kernels that are no `unsafe fn` and share their blocks' memory: each
//! thread writes its own number of it, waits at `bar.sync(0)`, and reads the number of the thread opposite it. The
//! launcher checks that the shared memory has a number for each thread of a block, the memory the kernel declares and
//! what the launch gives alike, and the test runs the kernels on the CPU's threads and holds each to a scalar
//! reference bit for bit. Rust builds the crate without a word, under `#![deny(warnings)]`.

#![deny(warnings)]
#![forbid(unsafe_code)]

#[kernite_macros::kernels]
pub mod cpu {
    /// `y[i]`, the number of `x` at the thread opposite thread `i` in its block, for each `i` below `y.len`, or 0 where
    /// that thread has none, through shared memory the kernel declares.
    pub extern "sysv64" fn reverse(x: &[u64], y: &mut [u64]) {
        let tile: shared<[u64; 256], 8>;
        let (i, t, j, v): (gpr, gpr, gpr, gpr);
        global_index(i);
        mov(t, tid.x);
        zero(v);
        cmp(i, x.len);
        jae(own);
        mov(v, [x + i * 8]);
        label(own);
        mov([tile + t * 8], v);
        bar.sync(0);
        mov(j, ntid.x);
        sub(j, t);
        dec(j);
        mov(v, [tile + j * 8]);
        cmp(i, y.len);
        jae(done);
        mov([y + i * 8], v);
        label(done);
    }

    /// As [`reverse`], through the shared memory the launch gives.
    pub extern "sysv64" fn reverse_given(x: &[u64], y: &mut [u64]) {
        let tile: shared<[u64]>;
        let (i, t, j, v): (gpr, gpr, gpr, gpr);
        global_index(i);
        mov(t, tid.x);
        zero(v);
        cmp(i, x.len);
        jae(own);
        mov(v, [x + i * 8]);
        label(own);
        mov([tile + t * 8], v);
        bar.sync(0);
        mov(j, ntid.x);
        sub(j, t);
        dec(j);
        mov(v, [tile + j * 8]);
        cmp(i, y.len);
        jae(done);
        mov([y + i * 8], v);
        label(done);
    }

    /// This thread's index among all the grid's.
    fn global_index(i: gpr) {
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
    }
}

/// What the reversing kernels leave in `y` of `n` numbers of `x`, in blocks of `threads`.
#[cfg(test)]
fn reversed(x: &[u64], n: usize, threads: usize) -> Vec<u64> {
    (0..n)
        .map(|i| {
            let opposite = i - i % threads + (threads - 1 - i % threads);
            x.get(opposite).copied().unwrap_or(0)
        })
        .collect()
}

#[test]
fn each_block_reverses_its_numbers_through_shared_memory_and_the_launch_holds_a_number_for_each_thread() {
    use kernite_cpu::Grid;

    let n: usize = 1000;
    let x: Vec<u64> = (0..n as u64).map(|i| i * 3 + 7).collect();
    for threads in [1, 2, 3].into_iter().filter(|&t| t <= kernite_cpu::most().unwrap()) {
        let grid = Grid::new(n.div_ceil(threads), threads);
        let want = reversed(&x, n, threads);
        let mut ys = vec![0; n];
        cpu::reverse(grid, &x, &mut ys).unwrap();
        assert_eq!(ys, want, "reverse, {threads} threads a block");
        let mut ys = vec![0; n];
        cpu::reverse_given(grid.with_shared(8 * threads), &x, &mut ys).unwrap();
        assert_eq!(ys, want, "reverse_given, {threads} threads a block");
    }
    // A block of more threads than the shared memory has numbers runs no kernel.
    let mut ys = vec![0; n];
    let refused = cpu::reverse(Grid::new(1, 512), &x, &mut ys).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "`reverse` is safe on this launch only if `256 >= grid.threads[0]`, so that each element it reaches of its \
         shared memory is inside it, and that does not hold: `grid.threads[0]` is 512"
    );
    let refused = cpu::reverse_given(Grid::new(4, 256).with_shared(2040), &x, &mut ys).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "`reverse_given` is safe on this launch only if `grid.shared >= 8 * grid.threads[0]`, so that each element it \
         reaches of its shared memory is inside it, and that does not hold: `grid.shared` is 2040, `grid.threads[0]` \
         is 256"
    );
    assert_eq!(ys, vec![0; n]);
}
