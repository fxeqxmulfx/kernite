//! The most likely token: of all logits, by `softcap` and `argmax`, and of a head's rows that may hold it, by `sketch`,
//! `sketch_input`, `screen`, `limit`, `gemv_mma` and `best`. Each test runs where a GPU is.

mod common;

use common::{Result, gpu, numbers, words};
use kernite_cuda::{Buffer, Cuda, Grid};
use kernite_dense::kernels::Kernels;

/// The index that `argmax` gives is that of the greatest of the floats by `total_cmp`, the last of those equal, as
/// `max_by` gives it: of floats spread, tied, of zeros of both signs, infinities and NaNs, past which are NaNs that it
/// does not read as floats; of counts that are not whole runs of 4, and of fewer than its threads.
#[test]
fn argmax_gives_the_last_greatest() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(7);
    for n in [1, 3, 5, 1000, 4099, 200_058] {
        let spread: Vec<f32> = (0..n).map(|_| u() * 10.0).collect();
        let ties: Vec<f32> = (0..n).map(|_| ((u() + 0.5) * 4.0).floor()).collect();
        let mut odd = spread.clone();
        for (i, v) in odd.iter_mut().enumerate().step_by(7) {
            *v = [f32::INFINITY, f32::NAN, -0.0, f32::NEG_INFINITY, -f32::NAN][i % 5];
        }
        for x in [spread, ties, odd, vec![-0.0; n], vec![f32::NEG_INFINITY; n]] {
            let quads = n.div_ceil(4);
            let mut runs = x.clone();
            runs.resize(4 * quads, f32::NAN);
            let mut best = cuda.alloc::<u32>(1)?;
            k.argmax(Grid::of([1, 1, 1], [1024, 1, 1]), &cuda.upload(&runs)?, quads as u32, n as u32, &mut best)?;
            let want = (0..n).max_by(|&a, &b| x[a].total_cmp(&x[b])).ok_or("no floats")?;
            assert_eq!(best.read()?[0] as usize, want, "of {n} floats");
        }
    }
    Ok(())
}

/// The soft cap that `softcap` works out is within `1e-5` of `cap tanh(v / cap)` of a cap of 30, of floats from 0 to
/// past where `tanh` is 1 in f32, of both signs: less than half the `2^-10` by which `limit` lowers its limit and
/// raises each tile's bound, so that no tile it drops holds a token's most likely.
#[test]
fn the_soft_cap_is_near_cap_tanh() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let cap = 30.0f32;
    let ends: Vec<f32> = (0..1 << 20).map(|i| i as f32 * 4e-4).collect();
    let x: Vec<f32> = ends.iter().flat_map(|&v| [v, -v, f32::from_bits(v.to_bits() + 1)]).collect();
    let mut y = cuda.upload(&x)?;
    k.softcap(Grid::of([x.len().div_ceil(256), 1, 1], [256, 1, 1]), &mut y, x.len(), cap)?;
    let far = |(v, got): (&f32, &f32)| (f64::from(*got) - 30.0 * (f64::from(*v) / 30.0).tanh()).abs();
    let worst = x.iter().zip(&y.read()?).map(far).fold(0.0, f64::max);
    assert!(worst < 1e-5, "the soft cap is {worst} from cap tanh(v / cap)");
    Ok(())
}

/// A launcher takes any integer for a kernel's `u32`, a `usize` say, and one that a `u32` does not hold is an error of
/// the launch, which runs no kernel.
#[test]
fn a_launch_takes_any_integer_that_the_parameter_holds() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut y = cuda.upload(&[60.0f32, 1.0])?;
    let past = 1usize << 32;
    let e = k.softcap(Grid::of([1, 1, 1], [256, 1, 1]), &mut y, past, 30.0).err().ok_or("a launch past a u32")?;
    let said = "cuLaunchKernel: `softcap` is given 4294967296 for `n`, which a u32 does not hold";
    assert_eq!(e.to_string(), said);
    assert_eq!(y.read()?, [60.0, 1.0]);
    k.softcap(Grid::of([1, 1, 1], [256, 1, 1]), &mut y, 1usize, 30.0)?;
    assert!((y.read()?[0] - 30.0 * 2f32.tanh()).abs() < 1e-5);
    Ok(())
}

/// A grid of more blocks than a `u32` holds is one of `u32::MAX` blocks, which the launch refuses, as a grid past the
/// GPU's, with no kernel run.
#[test]
fn a_grid_past_a_u32_is_refused_by_the_launch() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut y = cuda.upload(&[60.0f32])?;
    let grid = Grid::of([1 << 33, 1, 1], [256, 1, 1]);
    assert_eq!(grid.blocks, [u32::MAX, 1, 1]);
    let e = k.softcap(grid, &mut y, 1, 30.0).err().ok_or("a launch of a grid past a u32")?;
    println!("{e}");
    assert!(e.to_string().starts_with("cuLaunchKernel: "), "{e}");
    assert_eq!(y.read()?, [60.0]);
    Ok(())
}

/// What the bound of a sketch's error holds beside what the sketch leaves of a row, as a multiple of the norms of the
/// row and the input, `c` of `sketch`, of rows of 2304 values.
const ROUNDING: f32 = 2e-3;

/// A head's sketch, as `sketch` makes it of `rows` rows of `cols` values, `w` as words: its codes, scales and bounds.
fn sketch(cuda: &Cuda, k: &Kernels, w: &Buffer<u32>, rows: usize, cols: usize) -> Result<Sketch> {
    let tiles = rows.div_ceil(16);
    let mut codes = cuda.alloc::<u32>(tiles * 16 * cols * 3 / 16)?;
    let (mut s, mut e) = (cuda.alloc::<f32>(rows)?, cuda.alloc::<f32>(rows)?);
    let [r32, chunks, supers] = [rows, cols / 16, cols / 128].map(|x| x as u32);
    let block = Grid::of([tiles, 3, 1], [4, 8, (cols / 128).max(16)]);
    k.sketch(block, w, &mut codes, &mut s, &mut e, r32, chunks, supers, ROUNDING)?;
    Ok((codes, s, e))
}

/// A sketch's codes, scales and bounds.
type Sketch = (Buffer<u32>, Buffer<f32>, Buffer<f32>);

/// The screened head gives each token the most likely token of the full head's logits soft capped, as `argmax` gives
/// it, bit for bit: of 8 tokens, 3 and 1; of inputs at random, of one of the head's rows, which a later row has again,
/// of the last of the vocabulary, of 0s and of a NaN; and of the norm's weights near 1 and 200 times those, whose
/// logits are past the cap, many equal there. Each tile's bounds hold its rows' logits; of a token whose input is a
/// row's, of weights near 1, the screen keeps a few tiles; and `screen` of `M = 1` gives the same bounds and the
/// sketch's product of token 0, as near each row's logit as its tile's bound is above it, or, of a drafter not sure
/// enough, writes nothing.
#[test]
fn the_screened_head_gives_the_most_likely_token_of_the_full_head() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let (rows, vocab, n, cap, eps) = (4096usize, 3990usize, 2304usize, 30.0f32, 1e-5f32);
    let (tiles, quads, supers) = (rows / 16, n / 8, n / 128);
    let mut u = numbers(7);
    let mut values: Vec<u16> = (0..rows * n).map(|_| ((0.1 * u()).to_bits() >> 16) as u16).collect();
    let (twin, again) = (2900, 3100);
    values.copy_within(twin * n..(twin + 1) * n, again * n);
    let w = cuda.upload(&words(&values))?;
    let (codes, s, e) = sketch(&cuda, &k, &w, rows, n)?;
    let near: Vec<f32> = (0..n).map(|_| 1.0 + u()).collect();
    let value = |r: usize, j: usize| f32::from_bits(u32::from(values[r * n + j]) << 16);
    enum Input {
        Random,
        Row(usize),
        Zero,
        Nan,
    }
    use Input::*;
    let cases = [
        vec![Random, Row(twin), Random, Zero, Random, Row(17), Nan, Random],
        vec![Row(vocab - 1), Random, Row(again)],
        vec![Row(1234)],
        vec![Random],
    ];
    let [r32, t32, q32, v32, s32] = [rows, tiles, rows / 4, vocab, supers].map(|v| v as u32);
    let (q, none) = (quads as u32, u32::MAX);
    for (times, case) in [1.0, 200.0].into_iter().flat_map(|t| cases.iter().map(move |c| (t, c))) {
        let count = case.len();
        let g: Vec<f32> = near.iter().map(|g| times * g).collect();
        let x: Vec<f32> = case
            .iter()
            .flat_map(|input| -> Vec<f32> {
                match *input {
                    Random => (0..n).map(|_| 2.0 * u()).collect(),
                    Row(r) => (0..n).map(|j| value(r, j) / g[j]).collect(),
                    Zero => vec![0.0; n],
                    Nan => (0..n).map(|j| if j == 5 { f32::NAN } else { 1.0 }).collect(),
                }
            })
            .collect();
        let (x, g) = (cuda.upload(&x)?, cuda.upload(&g)?);
        let what = format!("{count} tokens, the norm's weights {times} times");
        // Each token's logits of all the head, and their most likely capped.
        let (c32, xs) = (count as u32, (count as u32 - 1) * q + q);
        let products = Grid::of([tiles, count.div_ceil(8), 1], [4, 8, 8]);
        let (mut y, mut most) = (cuda.alloc::<f32>(count * rows)?, cuda.alloc::<u32>(count)?);
        let keep = cuda.upload(&vec![1u32; tiles])?;
        k.gemv_mma::<8, 1, 0>(
            products, &w, &x, &x, &g, &mut y, r32, q, eps, 0, 0, xs, 0, 1, none, none, 0, q, q, q, r32, c32, &keep,
        )?;
        let logits = y.read()?;
        k.softcap(Grid::of([(count * rows).div_ceil(256), 1, 1], [256, 1, 1]), &mut y, (count * rows) as u32, cap)?;
        let block = Grid::of([count, 1, 1], [1024, 1, 1]);
        k.argmax(block, &y, q32, v32, &mut most)?;
        let want = most.read()?;
        // The screen's, which sums only the rows of the tiles it keeps.
        let (mut xq, mut xsc) = (cuda.alloc::<u32>(8 * n / 2)?, cuda.alloc::<f32>(8 * 4)?);
        let (mut lo, mut hi) = (cuda.alloc::<f32>(8 * tiles)?, cuda.alloc::<f32>(8 * tiles)?);
        let (mut keep, mut y) = (cuda.alloc::<u32>(tiles)?, cuda.alloc::<f32>(count * rows)?);
        k.sketch_input(
            Grid::of([count, 1, 1], [quads.next_multiple_of(32), 1, 1]),
            &x,
            &g,
            &mut xq,
            &mut xsc,
            q,
            eps,
            1,
        )?;
        let screen = Grid::of([tiles, 1, 1], [4, 8, 9]);
        k.screen::<0>(
            screen,
            &codes,
            &s,
            &e,
            &xq,
            &xsc,
            &mut lo,
            &mut hi,
            r32,
            v32,
            s32,
            s32 / 9,
            t32,
            c32,
            &mut y,
            &xsc,
            0.0,
        )?;
        k.limit(Grid::of([1, 1, 1], [1024, 1, 1]), &lo, &hi, &xsc, &mut keep, t32, c32, cap)?;
        k.gemv_mma::<8, 1, 1>(
            products, &w, &x, &x, &g, &mut y, r32, q, eps, 0, 0, xs, 0, 1, none, none, 0, q, q, q, r32, c32, &keep,
        )?;
        k.best(block, &y, &keep, &mut most, t32, q32, v32, cap)?;
        assert_eq!(most.read()?, want, "{what}");
        let (lo, hi, kept) = (lo.read()?, hi.read()?, keep.read()?);
        for (t, input) in case.iter().enumerate().filter(|(_, input)| !matches!(input, Nan)) {
            for i in 0..vocab.div_ceil(16) {
                let of = &logits[t * rows + 16 * i..(t * rows + 16 * (i + 1)).min(t * rows + vocab)];
                let greatest = of.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let (low, high) = (lo[t * tiles + i], hi[t * tiles + i]);
                assert!(low <= greatest && of.iter().all(|&v| v <= high), "{what}, token {t}, tile {i}: {low} {high}");
            }
            if let (1, Row(r)) = (count, input)
                && times < 2.0
            {
                let of = kept.iter().filter(|&&k| k != 0).count();
                assert!(of < tiles / 16 && kept[r / 16] != 0, "{of} tiles of {tiles} kept of row {r}");
            }
        }
        // Of a drafter's screen, the same bounds, and token 0's sketch's products; or, where it is not sure enough of
        // its guesses, nothing.
        for (how_sure, least) in [(0.5f32, 0.4f32), (0.3, 0.4)] {
            let (mut lo1, mut hi1) = (cuda.upload(&vec![1.5f32; 8 * tiles])?, cuda.upload(&vec![1.5f32; 8 * tiles])?);
            let mut mids = cuda.upload(&vec![1.5f32; vocab])?;
            let sure = cuda.upload(&[how_sure])?;
            k.screen::<1>(
                screen,
                &codes,
                &s,
                &e,
                &xq,
                &xsc,
                &mut lo1,
                &mut hi1,
                r32,
                v32,
                s32,
                s32 / 9,
                t32,
                c32,
                &mut mids,
                &sure,
                least,
            )?;
            let (lo1, hi1, mids) = (lo1.read()?, hi1.read()?, mids.read()?);
            if how_sure < least {
                let untouched = |v: &[f32]| v.iter().all(|&v| v == 1.5);
                assert!(untouched(&lo1) && untouched(&hi1) && untouched(&mids), "{what}, of a drafter not sure enough");
                continue;
            }
            let bits = |v: &[f32]| v[..count * tiles].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!((bits(&lo1), bits(&hi1)), (bits(&lo), bits(&hi)), "{what}, of a drafter");
            for (r, (&mid, &logit)) in mids.iter().zip(&logits[..vocab]).enumerate() {
                let high = hi[r / 16];
                assert!((logit - mid).abs() <= high - mid, "{what}, row {r}: {mid} of {logit}, below {high}");
            }
        }
    }
    Ok(())
}
