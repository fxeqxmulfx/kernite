# kernite

Kernels written where they are called, in Rust's syntax read as instructions over variables: compiled for x86-64
to assembly that changes only when they do, and for NVIDIA GPUs to PTX.

A kernel's body is instructions, called by name, over variables declared with a type and no value; kernite allocates
the registers. Everything that is not an instruction happens while the kernel compiles: `for` unrolls, `if` on a bool
chooses, and `<const N: usize>` makes one generic.

```sh
cargo add kernite-macros
```

```rust
#[kernite_macros::kernels]
mod kernels {
    /// The sum of the eight floats at `xs`.
    pub extern "sysv64" fn sum8(xs: &[f32; 8]) -> f32 {
        let v: ymm;
        vmovups(v, [xs]);
        let high: ymm;
        vextractf128(high.xmm, v, 1);
        let sum: ymm;
        vaddps(sum.xmm, v.xmm, high.xmm);
        let pair: ymm;
        vmovhlps(pair.xmm, sum.xmm, sum.xmm);
        vaddps(sum.xmm, sum.xmm, pair.xmm);
        vmovshdup(pair.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, pair.xmm);
        ret(sum.xmm);
    }
}

fn main() {
    assert_eq!(kernels::sum8(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]), 36.0);
}
```

`sum8` is a function of the signature it declares, and Rust calls it with no `unsafe`: it takes an array by reference
and reaches no memory but that and its own frame, which kernite checks where it compiles the kernel, so there is
nothing for the caller to promise. It needs AVX, which it checks for each time it is called, and panics on a CPU that
has it not. Its body is the kernel in Intel syntax, in an
`#[unsafe(naked)]` function. A kernel that takes a pointer, or that kernite cannot prove safe in some other way, is an
`unsafe extern "sysv64" fn`. A kernel for a GPU is written the same way, as an `extern "ptx-kernel"` function, and
it is no `unsafe fn` where kernite proves that each thread reads and writes inside the memory it is lent, and writes
a part of its own: [kernite-cuda's README](crates/cuda) has one.

## Crates

A crate of kernels adds `kernite-macros`, `kernite-cuda` or `kernite-cpu` where its kernels need them, `kernite-graph`
where it calls them as a graph, `kernite-graph-engine` where it has a machine to itself, and `kernite-dense` where it
takes dense products of tokens, a model's say. The rest are the layers behind `kernite-macros`, each depending only on
those below it.

- [`kernite-macros`](crates/macros): `#[kernite_macros::kernels]` on a module compiles each function that names an ABI.
- [`kernite-cuda`](crates/cuda): the CUDA driver, opened when a GPU is asked for: memory on it, modules, launches.
- [`kernite-cpu`](crates/cpu): the threads of an x86 kernel's grid, and the memory of a module of x86 kernels.
- [`kernite-graph`](crates/graph): a graph of calls of kernels, on CPUs and GPUs, each beside those it need not
  wait for.
- [`kernite-graph-engine`](crates/graph-engine): a graph, with a place on each NUMA node of a machine, memory near it,
  and a profile of its runs.
- [`kernite-dense`](crates/dense): kernels of dense products of tokens each alone, the same bit for bit of any count
  of tokens, and of the exact most likely token of a vocabulary head.
- [`kernite-launch`](crates/launch): what a launch of a safe kernel must hold, which kernite-cuda and kernite-cpu
  check.
- [`kernite`](crates/kernite): kernels compiled from text, `x86_str` and `ptx_str`, for tools and tests.
- [`kernite-x86`](crates/x86): x86-64-v3 and ADX: its instructions, the System V calling convention, Intel syntax.
- [`kernite-ptx`](crates/ptx): PTX for NVIDIA GPUs: each instruction checked against the types its name gives.
- [`kernite-build`](crates/build): what kernite does with a module of kernels, whatever machine compiles it.
- [`kernite-compile`](crates/compile): the allocator: liveness, register allocation that spills, the frame's layout.
- [`kernite-lang`](crates/lang): the language: a Rust function's body read as instructions over variables.
- [`kernite-core`](crates/core): a kernel as instructions over registers.

## Commands

```sh
./make.py check    # formatting, clippy, every test, and the docs
./make.py fmt      # formats every crate
./make.py publish  # publishes each crate crates.io lacks at its version, one at a time
```

`make.py` runs under [uv](https://docs.astral.sh/uv/).

The language, the targets, the guarantees and the examples are in [GUIDE.md](GUIDE.md).
