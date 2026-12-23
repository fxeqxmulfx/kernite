# kernite-dense

kernite-dense is the dense products of a model's decoder, as safe kernels of kernite's for NVIDIA GPUs, Ampere's and
those after: a BF16 matrix, as a checkpoint stores it, times the f32 vectors of tokens each alone, on the CUDA cores or
the tensor cores, each token's products the same bit for bit of any count of tokens; a prompt's tokens at once; rms
norms; and the most likely token of a vocabulary head, exact, by a sketch of the head that bounds each tile of rows, so
that the head's product reads only the rows that may hold it. For Hopper and the GPUs after it, a module of its own,
`packed`, has a prompt's products of a matrix packed for them, which an RTX 5070 Ti makes in as little as 0.54 of the
time; built with the feature `sm_80` it is for Ampere too, and takes 1.16 times as long as without. A crate that decodes
on a GPU adds it, beside `kernite-cuda`.

```sh
cargo add kernite-dense kernite-cuda
```

```rust,no_run
use kernite_cuda::{Cuda, Grid};
use kernite_dense::kernels::Kernels;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cuda = Cuda::new()?;
    let k = Kernels::load(&cuda)?;
    // 64 rows of 2304 BF16 values, each 1, as words of two; and the inputs of 3 tokens, each value 0.5.
    let (rows, cols, tokens) = (64u32, 2304u32, 3u32);
    let w = cuda.upload(&vec![0x3f80_3f80u32; (rows * cols / 2) as usize])?;
    let x = cuda.upload(&vec![0.5f32; (tokens * cols) as usize])?;
    let mut y = cuda.alloc::<f32>((tokens * rows) as usize)?;
    // `y[t][r]`, row `r` of `w` times token `t`'s input, on the tensor cores: a block of 8 warps has 16 rows of 8
    // tokens, and token `t`'s inputs are `t quads` runs of 8 on, its products `t rows` floats on.
    let quads = cols / 8;
    let grid = Grid { blocks: [rows / 16, tokens.div_ceil(8), 1], threads: [4, 8, 8], shared: 0 };
    let (all, none) = (tokens * quads, u32::MAX);
    k.gemv_mma::<8, 0, 0>(
        grid, &w, &x, &x, &x, &mut y, rows, quads, 0.0, 0, 0, all, 0, 1, none, none, 0, quads, quads, quads, rows,
        tokens, &w,
    )?;
    assert!(y.read()?.iter().all(|&v| v == 1152.0));
    Ok(())
}
```

Each kernel's doc says what it takes and gives. The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-dense).
