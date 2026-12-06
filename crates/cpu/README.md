# kernite-cpu

kernite-cpu runs an x86 kernel that reads where it is, `ctaid.x` say, waits at `bar.sync(0)` or has shared memory, or a
closure, on a `Grid` of blocks of threads, as kernite-cuda's, on any CPUs or on those the caller names, and keeps the
threads spinning for the next launch for as long as the caller says. `launch` runs each thread of each block once, given
its place there, and its closure may borrow what its caller has. The threads of a block run at once; the blocks of a
grid are taken by the threads that are free, so that a thread that comes late holds nothing back, and no block waits for
another. `launch_parts` gives each thread its own part of some slices, to write, with no `unsafe`. It also holds the
memory of a module's statics, which the kernels and the host both reach. A crate of kernels adds it, beside
`kernite-macros`, for either.

```sh
cargo add kernite-macros kernite-cpu
```

```rust
#[kernite_macros::kernels]
mod kernels {
    /// `x[t] = t` for each thread `t` of the grid's one block.
    pub unsafe extern "sysv64" fn fill(x: *mut u64) {
        let t: gpr;
        mov(t, tid.x);
        mov([x + t * 8], t);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A block has at most as many threads as the process runs at once.
    let mut x = vec![0; kernite_cpu::most()?];
    // SAFETY: `x` has a word for each thread of the grid, and each writes its own and no other.
    unsafe { kernels::fill(kernite_cpu::Grid::new(1, x.len()), x.as_mut_ptr())? };
    assert_eq!(x, (0..x.len() as u64).collect::<Vec<_>>());
    Ok(())
}
```

The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-cpu).
