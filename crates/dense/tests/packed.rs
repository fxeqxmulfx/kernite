//! The kernels of `packed` on a GPU, `sm_90` or newer, or with the feature `sm_80` that or newer, against a reference
//! in f64.

mod common;

use std::ops::Range;

use common::{BEYOND, Result, gpu, matrix, near, numbers, products, value, words};
use kernite_cuda::Grid;
use kernite_dense::packed::kernels::Kernels;

/// The oldest GPU that the kernels run on, as the crate is built.
const OLDEST: u32 = if cfg!(feature = "sm_80") { 80 } else { 90 };

/// `gemm` of what `pack_rows` and `pack_tokens` packed, of shapes of rows and tokens past a panel's 128 and not, of
/// runs of 8 values past a round's 24 and not, of an even count of rounds and an odd one, and of blocks that pack with
/// fewer threads than a round has and more: each product is within `2^-12`, a rounding of FP16, of the magnitudes of
/// its terms from the exact one, though rows and tokens are up to 2^40 apart in size, and one of each is zeros; and
/// nothing past the tokens is written. A launch of less shared memory than a stage takes does not run.
#[test]
fn gemm_of_what_the_kernels_packed_is_the_reference() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    if cuda.sm() < OLDEST {
        eprintln!("the {} is older than sm_{OLDEST}: skipped", cuda.name());
        return Ok(());
    }
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(23);
    let size = |i: usize| if i == 5 { 0.0 } else { 2f32.powi((i * 7 % 41) as i32 - 20) };
    let shapes =
        [(80usize, 37usize, 2304usize, 144usize), (260, 140, 2304, 60), (16, 1, 192, 5), (132, 129, 2312, 256)];
    for (rows, tokens, cols, threads) in shapes {
        let (halves, _) = matrix(rows * cols, &mut u);
        let halves: Vec<u16> = halves
            .iter()
            .enumerate()
            .map(|(i, &h)| ((value(h) as f32 * size(i / cols)).to_bits() >> 16) as u16)
            .collect();
        let x: Vec<f32> = (0..tokens * cols).map(|i| u() * size(i / cols)).collect();
        let want = products(&halves, cols, &x, None, 0.0);
        let rounds = cols.div_ceil(192);
        let (wide, long) = (rows.div_ceil(128), tokens.div_ceil(128));
        let [runs, n, quads, r, t] = [cols / 8, rounds, rows / 4, rows, tokens].map(|v| v as u32);
        let (w, x) = (cuda.upload(&words(&halves))?, cuda.upload(&x)?);
        let (mut wp, mut ws) = (cuda.alloc(wide * rounds * 12288)?, cuda.alloc(wide * 128)?);
        let (mut xp, mut xs) = (cuda.alloc(long * rounds * 12288)?, cuda.alloc(long * 128)?);
        let mut y = cuda.upload(&vec![BEYOND; (tokens + 1) * rows])?;
        k.pack_rows(Grid::of([8, 16, wide], [threads, 2, 1]), &w, &mut wp, &mut ws, runs, n, r)?;
        k.pack_tokens(Grid::of([16, 8, long], [threads, 2, 1]), &x, &mut xp, &mut xs, runs, n, t)?;
        let blocks = Grid::of([wide, long, 1], [4, 32, 2]);
        k.gemm(blocks.with_shared(24576), &wp, &ws, &xp, &xs, &mut y, n, quads, t)?;
        let got = y.read()?;
        let what = format!("{rows} rows of {cols} of {tokens} tokens");
        assert_eq!(near(&got, &want, 0.5f64.powi(12)), Ok(()), "{what}");
        assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{what}");
        let small = k.gemm(blocks.with_shared(24560), &wp, &ws, &xp, &xs, &mut y, n, quads, t);
        let error = small.err().ok_or("a launch of too little shared memory ran")?.to_string();
        assert!(error.contains("so that each element it reaches of its shared memory is inside it"), "{error}");
    }
    Ok(())
}

/// A token's products by `gemm` are the same bit for bit whichever tokens are beside it, and wherever it is among them:
/// alone, on another row of a tile, in a warp's other tile of tokens, in another warp, and in another panel.
#[test]
fn a_tokens_products_are_the_same_bits_in_any_batch() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    if cuda.sm() < OLDEST {
        eprintln!("the {} is older than sm_{OLDEST}: skipped", cuda.name());
        return Ok(());
    }
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(29);
    let (rows, cols, rounds, tokens) = (260usize, 2304usize, 12usize, 140usize);
    let wide = rows.div_ceil(128);
    let w = cuda.upload(&words(&matrix(rows * cols, &mut u).0))?;
    let (mut wp, mut ws) = (cuda.alloc(wide * rounds * 12288)?, cuda.alloc(wide * 128)?);
    let (runs, n) = ((cols / 8) as u32, rounds as u32);
    k.pack_rows(Grid::of([8, 16, wide], [144, 2, 1]), &w, &mut wp, &mut ws, runs, n, rows as u32)?;
    let x: Vec<f32> = (0..tokens * cols).map(|_| u()).collect();
    let products = |at: Range<usize>| -> Result<Vec<u32>> {
        let (long, t) = (at.len().div_ceil(128), at.len() as u32);
        let x = cuda.upload(&x[at.start * cols..at.end * cols])?;
        let (mut xp, mut xs) = (cuda.alloc(long * rounds * 12288)?, cuda.alloc(long * 128)?);
        let mut y = cuda.alloc(at.len() * rows)?;
        k.pack_tokens(Grid::of([16, 8, long], [144, 2, 1]), &x, &mut xp, &mut xs, runs, n, t)?;
        let grid = Grid::of([wide, long, 1], [4, 32, 2]).with_shared(24576);
        k.gemm(grid, &wp, &ws, &xp, &xs, &mut y, n, (rows / 4) as u32, t)?;
        Ok(y.read()?.iter().map(|v: &f32| v.to_bits()).collect())
    };
    let all = products(0..tokens)?;
    for at in [0..1, 1..17, 16..48, 33..34, 37..140, 64..140, 139..140] {
        assert!(products(at.clone())? == all[at.start * rows..at.end * rows], "tokens {at:?} of {tokens}");
    }
    Ok(())
}
