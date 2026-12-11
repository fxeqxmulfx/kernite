//! What the tests have in common: the GPU, or a skip where there is none; numbers at random; BF16 matrices and their
//! values; and references in f64.
#![allow(dead_code, reason = "a test file takes what it needs of this module, and rustc calls the rest dead")]

use kernite_cuda::{Cuda, Grid};

pub type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// What no kernel writes.
pub const BEYOND: f32 = 12345.0;

/// GPU 0, or `None` where the driver shows none, after a line that says the test is skipped. A driver that fails, or a
/// GPU that it shows and does not give, fails the test.
pub fn gpu() -> Result<Option<Cuda>> {
    if Cuda::count()? == 0 {
        eprintln!("no GPU: skipped, the driver shows none");
        return Ok(None);
    }
    Ok(Some(Cuda::new()?))
}

/// A grid of `blocks` of `threads`.
pub fn grid(blocks: [usize; 3], threads: [usize; 3]) -> Grid {
    Grid { blocks: blocks.map(|n| n as u32), threads: threads.map(|n| n as u32), shared: 0 }
}

/// Numbers from -0.5 to 0.5.
pub fn numbers(mut s: u64) -> impl FnMut() -> f32 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// `n` BF16 values, and the words of two each that the kernels read, the first in the low half.
pub fn matrix(n: usize, u: &mut impl FnMut() -> f32) -> (Vec<u16>, Vec<u32>) {
    let halves: Vec<u16> = (0..n).map(|_| (u().to_bits() >> 16) as u16).collect();
    (halves.clone(), words(&halves))
}

/// BF16 values as words of two each, the first in the low half.
pub fn words(halves: &[u16]) -> Vec<u32> {
    halves.chunks(2).map(|h| h.iter().rev().fold(0, |w, &h| w << 16 | u32::from(h))).collect()
}

/// The value of a BF16.
pub fn value(h: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(h) << 16))
}

/// `1 / sqrt(mean(x²) + eps)`.
pub fn norm(x: &[f32], eps: f32) -> f64 {
    1.0 / (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64 + f64::from(eps)).sqrt()
}

/// Of each token's input of `x`, `[tokens][cols]`, its products with the rows of `halves`, `[rows][cols]`, normed by
/// its rms, `eps` and `g` where `g` is given, and the sum of the magnitudes of their terms: `[tokens][rows]`.
pub fn products(halves: &[u16], cols: usize, x: &[f32], g: Option<&[f32]>, eps: f32) -> Vec<(f64, f64)> {
    x.chunks(cols)
        .flat_map(|xt| {
            let scale = g.map_or(1.0, |_| norm(xt, eps));
            let gs: Vec<f64> = g.map_or(vec![1.0; cols], |g| g.iter().map(|&g| f64::from(g) * scale).collect());
            let ins: Vec<f64> = xt.iter().zip(&gs).map(|(&v, g)| f64::from(v) * g).collect();
            halves.chunks(cols).map(move |row| {
                row.iter().zip(&ins).map(|(&h, v)| value(h) * v).fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()))
            })
        })
        .collect()
}

/// Whether each of `got` is within `rel` of the sum of the magnitudes of its terms from its reference, and the first
/// that is not.
pub fn near(got: &[f32], want: &[(f64, f64)], rel: f64) -> std::result::Result<(), String> {
    match got.iter().zip(want).enumerate().find(|(_, (g, (w, m)))| (f64::from(**g) - w).abs() > rel * m) {
        Some((i, (g, (w, _)))) => Err(format!("{g} of {w}, at {i}")),
        None => Ok(()),
    }
}
