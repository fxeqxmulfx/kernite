//! A crate that forbids `unsafe_code` has x86 kernels that are no `unsafe fn`, of numbers, arrays and slices, and calls
//! them as it calls any function: the code the macro writes for one is no `unsafe` of the crate's. Three need a CPU
//! feature past x86-64's own, one of x86-64-v3's, `avx`, and ADX, which is past it, and each checks that the CPU has it
//! when it is called, so that any function calls it. Three run on a grid, whose launcher it calls with no `unsafe` as
//! well, and which checks what the launch must hold, the CPU's features among it.

#![forbid(unsafe_code)]

#[kernite_macros::kernels]
pub mod cpu {
    /// Twice `x`.
    pub extern "sysv64" fn twice(x: u64) -> u64 {
        add(x, x);
        ret(x);
    }

    /// The first of the four floats at `xs`.
    pub extern "sysv64" fn first(xs: &[f32; 4]) -> f32 {
        let v: xmm;
        vmovss(v, [xs]);
        ret(v);
    }

    /// Twice `x`, by `twice`, which it calls.
    pub extern "sysv64" fn four_times(x: u64) -> u64 {
        call(x, twice, x);
        call(x, twice, x);
        ret(x);
    }

    /// `a + b`, by `adcx`, from a carry of 0.
    pub extern "sysv64" fn sum_of(mut a: u64, b: u64) -> u64 {
        clc();
        adcx(a, b);
        ret(a);
    }

    /// Sets the two integers at `xs` to `x`.
    pub extern "sysv64" fn fill(xs: &mut [u64; 2], x: u64) {
        mov(qword[xs], x);
        mov(qword[xs + 8], x);
    }

    /// `x` and `N` added, in an instance for each `N`.
    #[instances(1, 2)]
    pub extern "sysv64" fn tile<const N: u64>(x: u64) -> u64 {
        add(x, N);
        ret(x);
    }

    /// The second of the `N` integers at `xs`, in an instance for each `N`: the array's length is a compile-time
    /// argument, which the instance checks the address against.
    #[instances(2, 3)]
    pub extern "sysv64" fn second<const N: usize>(xs: &[u64; N]) -> u64 {
        let x: gpr;
        mov(x, [xs + 8]);
        ret(x);
    }

    /// The sum of the integers of `xs`, of any length: each is added where the index is below the length, as the
    /// compare says, which is all kernite needs to prove each address inside the slice.
    pub extern "sysv64" fn sum(xs: &[u64]) -> u64 {
        let (i, sum): (gpr, gpr);
        zero(i);
        zero(sum);
        label(top);
        cmp(i, xs.len);
        jae(done);
        add(sum, [xs + i * 8]);
        inc(i);
        jmp(top);
        label(done);
        ret(sum);
    }

    /// Adds `x[i]` to `y[i]` for the thread's `i`, `ctaid.x * ntid.x + tid.x`, below `y.len`.
    pub extern "sysv64" fn add_each(x: &[u64], y: &mut [u64]) {
        let (i, v): (gpr, gpr);
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
        cmp(i, y.len);
        jae(done);
        mov(v, [x + i * 8]);
        add([y + i * 8], v);
        label(done);
    }

    /// Adds `x[i]` to `y[i]` for the thread's `i`, below `y.len`, by `vaddss`, which needs `avx`.
    pub extern "sysv64" fn add_floats(x: &[f32], y: &mut [f32]) {
        let i: gpr;
        let (a, b): (xmm, xmm);
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
        cmp(i, y.len);
        jae(done);
        vmovss(a, [x + i * 4]);
        vmovss(b, [y + i * 4]);
        vaddss(a, a, b);
        vmovss([y + i * 4], a);
        label(done);
    }

    /// Stores `x` at `y[0]`, where there is one: every thread does, so a grid of it is one block of one thread.
    pub extern "sysv64" fn put_first(y: &mut [u64], x: u64) {
        let t: gpr;
        mov(t, tid.x);
        cmp(y.len, 0);
        je(done);
        mov([y], x);
        label(done);
    }

    /// Sets each integer of `xs` to `x`.
    pub extern "sysv64" fn set(xs: &mut [u64], x: u64) {
        let i: gpr;
        zero(i);
        label(top);
        cmp(i, xs.len);
        jae(done);
        mov([xs + i * 8], x);
        inc(i);
        jmp(top);
        label(done);
    }
}

/// `twice`, `four_times` and `tile` are called with no `unsafe`, and so is `fill`, which writes an array.
pub fn of_values(x: u64, xs: &mut [u64; 2]) -> u64 {
    cpu::fill(xs, 7);
    cpu::twice(x) + cpu::four_times(x) + cpu::tile::<1>(x) + cpu::tile::<2>(x)
}

/// `second` is called with no `unsafe` at the length of the array it is given.
pub fn of_instances(xs: &[u64; 2], ys: &[u64; 3]) -> u64 {
    cpu::second::<2>(xs) + cpu::second::<3>(ys)
}

/// `set` and `sum` are called with a slice of any length, none too, and no `unsafe`.
pub fn of_slices(xs: &mut [u64], ys: &[u64]) -> u64 {
    cpu::set(xs, 7);
    cpu::sum(xs) + cpu::sum(ys)
}

/// `first` needs AVX, which it checks for when it is called, so a function of no features calls it with no `unsafe`.
pub fn of_avx(xs: &[f32; 4]) -> f32 {
    cpu::first(xs)
}

#[cfg(test)]
mod tests {
    use super::cpu::{add_each, add_floats, put_first};
    use kernite_cpu::{Error, Grid};

    #[test]
    fn a_safe_kernel_of_a_grid_runs_where_its_launch_holds() -> Result<(), Error> {
        let (x, mut y) = ([1, 2, 3, 4, 5], [10; 5]);
        add_each(Grid::new(5, 1), &x, &mut y)?;
        assert_eq!(y, [11, 12, 13, 14, 15]);
        // The CPU that runs the tests has `avx`, and the kernels that need it run.
        let (a, mut b) = ([1.0, 2.0, 3.0], [0.5; 3]);
        add_floats(Grid::new(3, 1), &a, &mut b)?;
        assert_eq!(b, [1.5, 2.5, 3.5]);
        assert_eq!(super::of_avx(&[2.0, 0.0, 0.0, 0.0]), 2.0);
        put_first(Grid::new(1, 1), &mut y, 3)?;
        assert_eq!(y, [3, 12, 13, 14, 15]);
        let two = put_first(Grid::new(2, 1), &mut y, 4).map_err(|e| e.message);
        let said = "`put_first` is safe on this launch only if `1 >= grid.blocks[0]`, so that no two threads write one \
                    element of `y`, and none reads one that another writes, and that does not hold: `grid.blocks[0]` \
                    is 2";
        assert_eq!(two, Err(said.to_string()));
        assert_eq!(y, [3, 12, 13, 14, 15]);
        // Two threads of a block are two CPU threads, which would store at one place at once.
        let two = put_first(Grid::new(1, 2), &mut y, 4).map_err(|e| e.message);
        let said = "`put_first` is safe on this launch only if `1 >= grid.threads[0]`, so that no two threads write \
                    one element of `y`, and none reads one that another writes, and that does not hold: \
                    `grid.threads[0]` is 2";
        assert_eq!(two, Err(said.to_string()));
        assert_eq!(y, [3, 12, 13, 14, 15]);
        Ok(())
    }
}
