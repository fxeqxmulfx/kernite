//! The products of `gemv`, `gemv_mma` and `gemm`, and the norms of `rms_norm`, against references in f64. Each test
//! runs where a GPU is.

mod common;

use common::{BEYOND, Result, gpu, matrix, near, norm, numbers, products, value};
use kernite_cuda::{Buffer, Grid};
use kernite_dense::kernels::Kernels;

/// The products of `gemv` are within the rounding of f32 of the matrix's times the input, normed or not, of each count
/// of rows a block, of a count of tokens, past whose products it writes nothing.
#[test]
fn gemv_of_each_count_of_rows_sums_as_the_reference() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(11);
    let (rows, eps) = (64, 1e-5);
    for (cols, tokens) in [(2304usize, 11usize), (3072, 3), (9216, 5)] {
        let (halves, words) = matrix(rows * cols, &mut u);
        let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
        let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
        let (w, xg, gg) = (cuda.upload(&words)?, cuda.upload(&x)?, cuda.upload(&g)?);
        let threads = 32 * cols.div_ceil(256).clamp(1, 16);
        let quads = (cols / 8) as u32;
        let run = |r: usize, p: usize| -> Result<Vec<f32>> {
            let mut y = cuda.upload(&vec![BEYOND; (tokens + 1) * rows])?;
            let grid = Grid::of([tokens, rows / r, 1], [threads, 1, 1]);
            let (rw, xs, n, one) = (rows as u32, tokens as u32 * quads, tokens as u32, u32::MAX);
            macro_rules! go {
                ($r:literal, $p:literal) => {
                    k.gemv::<$r, $p>(
                        grid, &w, &xg, &xg, &gg, &mut y, rw, quads, eps, 0, 0, xs, 0, 1, one, one, 0, quads, quads,
                        quads, rw, n,
                    )
                };
            }
            match (r, p) {
                (2, 0) => go!(2, 0),
                (8, 0) => go!(8, 0),
                (32, 0) => go!(32, 0),
                (2, 1) => go!(2, 1),
                (8, 1) => go!(8, 1),
                (32, 1) => go!(32, 1),
                _ => return Err(format!("no gemv of {r} rows and P {p}").into()),
            }?;
            Ok(y.read()?)
        };
        for p in [0, 1] {
            let want = products(&halves, cols, &x, (p == 1).then_some(&g), eps);
            for r in [2, 8, 32] {
                let what = format!("{rows}x{cols}, P {p}, R {r}");
                let got = run(r, p)?;
                assert_eq!(near(&got, &want, 1e-5), Ok(()), "{what}");
                assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{what}");
            }
        }
    }
    Ok(())
}

/// The grid of `gemv_mma` of `rows` rows of `tokens` and `products`, of `warps` warps a block.
fn mma_grid(rows: usize, tokens: usize, products: usize, warps: usize) -> kernite_cuda::Grid {
    Grid::of([rows.div_ceil(16), tokens.div_ceil(8), products], [4, 8, warps])
}

/// The products of `gemv_mma` are within f32's rounding of the matrix's times the input, normed or not, of each count
/// of warps a block, and of a count of runs of 8 that is not even; a token's, bit for bit, are those of a launch of it
/// alone; and past the tokens' products, and past the rows, it writes nothing.
#[test]
fn gemv_mma_sums_each_token_alone_as_among_others() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(11);
    let (rows, eps) = (72, 1e-5);
    for (cols, tokens) in [(2304usize, 11usize), (2312, 3), (9216, 5)] {
        let (halves, words) = matrix(rows * cols, &mut u);
        let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
        let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
        let (w, xg, gg) = (cuda.upload(&words)?, cuda.upload(&x)?, cuda.upload(&g)?);
        let quads = (cols / 8) as u32;
        let run = |warps: usize, p: usize, x: &Buffer<f32>, n: usize| -> Result<Vec<f32>> {
            let mut y = cuda.upload(&vec![BEYOND; (n + 1) * rows])?;
            let grid = mma_grid(rows, n, 1, warps);
            let (rw, xs, n, one) = (rows as u32, n as u32 * quads, n as u32, u32::MAX);
            macro_rules! go {
                ($w:literal, $p:literal) => {
                    k.gemv_mma::<$w, $p, 0>(
                        grid, &w, x, x, &gg, &mut y, rw, quads, eps, 0, 0, xs, 0, 1, one, one, 0, quads, quads, quads,
                        rw, n, &w,
                    )
                };
            }
            match (warps, p) {
                (8, 0) => go!(8, 0),
                (8, 1) => go!(8, 1),
                (16, 0) => go!(16, 0),
                (16, 1) => go!(16, 1),
                _ => return Err(format!("no gemv_mma of {warps} warps and P {p}").into()),
            }?;
            Ok(y.read()?)
        };
        for p in [0, 1] {
            let want = products(&halves, cols, &x, (p == 1).then_some(&g), eps);
            for warps in [8, 16] {
                let what = format!("{rows}x{cols}, P {p}, {warps} warps");
                let got = run(warps, p, &xg, tokens)?;
                assert_eq!(near(&got, &want, 1e-6), Ok(()), "{what}");
                assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{what}");
                for t in 0..tokens {
                    let alone = run(warps, p, &cuda.upload(&x[t * cols..(t + 1) * cols])?, 1)?;
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&alone[..rows]), bits(&got[t * rows..(t + 1) * rows]), "{what}, token {t}");
                }
            }
        }
    }
    Ok(())
}

/// Of two halves of inputs, each normed by its own mean, the products of 2 matrices side by side, each of its own
/// inputs; and of a matrix whose rows from `second` on take a second input and from `third` on a third, each normed by
/// its own weights: each is within f32's rounding of its reference.
#[test]
fn gemv_mma_of_halves_products_and_three_inputs_is_the_reference() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(13);
    let (cols, tokens, eps, one) = (2304usize, 3usize, 1e-5f32, u32::MAX);
    let quads = cols / 8;
    // Two products of 32 rows, each row two halves, of inputs `[token][product][cols]` in `x` and in `x2`.
    let (rows, products) = (32usize, 2usize);
    let (halves, words) = matrix(products * rows * 2 * cols, &mut u);
    let x: Vec<f32> = (0..tokens * products * cols).map(|_| 4.0 * u()).collect();
    let x2: Vec<f32> = (0..tokens * products * cols).map(|_| 4.0 * u()).collect();
    let g: Vec<f32> = (0..cols).map(|_| 1.0 + u()).collect();
    let mut want = vec![(0.0, 0.0); tokens * products * rows];
    for t in 0..tokens {
        for z in 0..products {
            let ins = [&x, &x2].map(|x| &x[(t * products + z) * cols..][..cols]);
            let scales = ins.map(|x| norm(x, eps));
            for r in 0..rows {
                let out: &mut (f64, f64) = &mut want[(t * products + z) * rows + r];
                for h in 0..2 {
                    for c in 0..cols {
                        let wv = value(halves[((z * rows + r) * 2 + h) * cols + c]);
                        let term = wv * f64::from(ins[h][c]) * f64::from(g[c]) * scales[h];
                        *out = (out.0 + term, out.1 + term.abs());
                    }
                }
            }
        }
    }
    let (w, xg, x2g, gg) = (cuda.upload(&words)?, cuda.upload(&x)?, cuda.upload(&x2)?, cuda.upload(&g)?);
    let [rw, q, ty, n, zs, all] =
        [rows, quads, products * rows, tokens, products, tokens * products * quads].map(|v| v as u32);
    for warps in [8, 16] {
        let mut y = cuda.upload(&vec![BEYOND; tokens * products * rows])?;
        let grid = mma_grid(rows, tokens, products, warps);
        let (tx, zx) = (zs * q, q);
        match warps {
            8 => k.gemv_mma::<8, 2, 0>(
                grid, &w, &xg, &x2g, &gg, &mut y, rw, q, eps, zx, zx, all, all, zs, one, one, 0, q, tx, tx, ty, n, &w,
            ),
            _ => k.gemv_mma::<16, 2, 0>(
                grid, &w, &xg, &x2g, &gg, &mut y, rw, q, eps, zx, zx, all, all, zs, one, one, 0, q, tx, tx, ty, n, &w,
            ),
        }?;
        assert_eq!(near(&y.read()?, &want, 1e-6), Ok(()), "two halves, {warps} warps");
    }
    // 48 rows, those from 16 on of the second input and from 32 on of the third, of inputs `[token][3][cols]`, each of
    // its own weights.
    let rows = 48;
    let (halves, words) = matrix(rows * cols, &mut u);
    let x: Vec<f32> = (0..tokens * 3 * cols).map(|_| 4.0 * u()).collect();
    let g: Vec<f32> = (0..3 * cols).map(|_| 1.0 + u()).collect();
    let mut want = vec![(0.0, 0.0); tokens * rows];
    for t in 0..tokens {
        for r in 0..rows {
            let j = r / 16;
            let (xj, gj) = (&x[(t * 3 + j) * cols..][..cols], &g[j * cols..][..cols]);
            let scale = norm(xj, eps);
            let out: &mut (f64, f64) = &mut want[t * rows + r];
            for c in 0..cols {
                let term = value(halves[r * cols + c]) * f64::from(xj[c]) * f64::from(gj[c]) * scale;
                *out = (out.0 + term, out.1 + term.abs());
            }
        }
    }
    let (w, xg, gg) = (cuda.upload(&words)?, cuda.upload(&x)?, cuda.upload(&g)?);
    let [rw, xs, gs, tx] = [rows, tokens * 3 * quads, 3 * quads, 3 * quads].map(|v| v as u32);
    for warps in [8, 16] {
        let mut y = cuda.upload(&vec![BEYOND; tokens * rows])?;
        let grid = mma_grid(rows, tokens, 1, warps);
        match warps {
            8 => k.gemv_mma::<8, 1, 0>(
                grid, &w, &xg, &xg, &gg, &mut y, rw, q, eps, q, 0, xs, 0, 1, 16, 32, q, gs, tx, 0, rw, n, &w,
            ),
            _ => k.gemv_mma::<16, 1, 0>(
                grid, &w, &xg, &xg, &gg, &mut y, rw, q, eps, q, 0, xs, 0, 1, 16, 32, q, gs, tx, 0, rw, n, &w,
            ),
        }?;
        assert_eq!(near(&y.read()?, &want, 1e-6), Ok(()), "three inputs, {warps} warps");
    }
    Ok(())
}

/// The products of `gemm` are within f32's rounding of the matrix's times the input rounded to BF16, of counts of rows
/// and tokens that are not whole tiles of a block, a block for each 64 rows and 32 tokens, of 1 to 4 warps, by the
/// instance of 1 and of 4, and of rows of runs of 8 values that are a multiple of 4 runs, of 2 and of none; and past
/// the tokens' products it writes nothing.
#[test]
fn gemm_is_the_reference_of_the_input_in_bf16() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(17);
    let shapes = [(80usize, 37usize, 2304usize), (1024, 64, 2304), (16, 1, 2304), (80, 37, 1200), (48, 9, 2312)];
    for (rows, tokens, cols) in shapes {
        let (halves, words) = matrix(rows * cols, &mut u);
        let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
        // Each input rounded to the nearest BF16, the even of two as near.
        let rounded: Vec<f32> = x
            .iter()
            .map(|v| {
                let b = v.to_bits();
                f32::from_bits((b + 0x7fff + (b >> 16 & 1)) & 0xffff_0000)
            })
            .collect();
        let want = products(&halves, cols, &rounded, None, 0.0);
        let [q, w, n] = [rows / 4, cols / 8, tokens].map(|v| v as u32);
        let (words, x) = (cuda.upload(&words)?, cuda.upload(&x)?);
        for warps in 1..=4 {
            let mut y = cuda.upload(&vec![BEYOND; (tokens + 1) * rows])?;
            let blocks = Grid::of([rows.div_ceil(64), tokens.div_ceil(32), 1], [4, 8, warps]);
            match warps {
                1 => k.gemm::<1>(blocks, &words, &x, &mut y, q, w, n),
                _ => k.gemm::<4>(blocks, &words, &x, &mut y, q, w, n),
            }?;
            let got = y.read()?;
            let what = format!("{rows} rows of {cols} of {tokens} tokens, {warps} warps");
            assert_eq!(near(&got, &want, 1e-6), Ok(()), "{what}");
            assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{what}");
        }
    }
    Ok(())
}

/// `gemm_shared`, of shapes of rows and tokens past a block's 128 and not, and of runs of 8 values past a step's 4 and
/// not, is within f32's rounding of the products of the input rounded to BF16, and writes nothing past the tokens.
#[test]
fn gemm_shared_is_the_reference_of_the_input_in_bf16() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(19);
    let shapes = [(80usize, 37usize, 2304usize), (1024, 300, 2304), (16, 1, 2304), (132, 129, 1200), (48, 9, 2312)];
    for (rows, tokens, cols) in shapes {
        let (halves, words) = matrix(rows * cols, &mut u);
        let x: Vec<f32> = (0..tokens * cols).map(|_| 4.0 * u()).collect();
        let rounded: Vec<f32> = x
            .iter()
            .map(|v| {
                let b = v.to_bits();
                f32::from_bits((b + 0x7fff + (b >> 16 & 1)) & 0xffff_0000)
            })
            .collect();
        let want = products(&halves, cols, &rounded, None, 0.0);
        let [q, w, n] = [rows / 4, cols / 8, tokens].map(|v| v as u32);
        let (words, x) = (cuda.upload(&words)?, cuda.upload(&x)?);
        let mut y = cuda.upload(&vec![BEYOND; (tokens + 1) * rows])?;
        let blocks = Grid::of([rows.div_ceil(128), tokens.div_ceil(128), 1], [4, 8, 8]).with_shared(49728);
        k.gemm_shared(blocks, &words, &x, &mut y, q, w, n)?;
        let got = y.read()?;
        let what = format!("{rows} rows of {cols} of {tokens} tokens");
        assert_eq!(near(&got, &want, 1e-6), Ok(()), "{what}");
        assert!(got[tokens * rows..].iter().all(|&v| v == BEYOND), "{what}");
    }
    Ok(())
}

/// `rms_norm` of vectors of `n` floats, of tokens, into rows `stride` apart, by blocks of a warp and more: each is within
/// f32's rounding of `x / sqrt(mean(x²) + eps) w`, and what is between the rows is as it was.
#[test]
fn rms_norm_is_the_reference() -> Result {
    let Some(cuda) = gpu()? else { return Ok(()) };
    let k = Kernels::load(&cuda)?;
    let mut u = numbers(5);
    let (tokens, eps) = (3usize, 1e-6f32);
    for (n, stride, threads) in [(2304usize, 2304usize, 1024usize), (1000, 1003, 256), (61, 70, 32)] {
        let x: Vec<f32> = (0..tokens * n).map(|_| 4.0 * u()).collect();
        let w: Vec<f32> = (0..n).map(|_| 1.0 + u()).collect();
        let mut y = cuda.upload(&vec![BEYOND; tokens * stride])?;
        let [n32, t32, s32] = [n, tokens, stride].map(|v| v as u32);
        let block = Grid::of([1, 1, tokens], [threads, 1, 1]);
        k.rms_norm(block, &cuda.upload(&x)?, &cuda.upload(&w)?, &mut y, n32, t32, s32, eps)?;
        let got = y.read()?;
        for t in 0..tokens {
            let (xt, at) = (&x[t * n..(t + 1) * n], t * stride);
            let scale = norm(xt, eps);
            for (c, (&v, &g)) in xt.iter().zip(&w).enumerate() {
                let want = f64::from(v) * scale * f64::from(g);
                let had = f64::from(got[at + c]);
                assert!((had - want).abs() <= 1e-6 * want.abs(), "{n} of {stride}, token {t}: {had} of {want}, at {c}");
            }
            assert!(got[at + n..at + stride].iter().all(|&v| v == BEYOND), "{n} of {stride}, token {t}");
        }
    }
    Ok(())
}
