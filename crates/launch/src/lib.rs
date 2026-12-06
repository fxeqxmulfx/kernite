//! What a launch of a kernel that is no `unsafe fn` must hold for the kernel to be safe, and the check of it, which
//! `kernite-cuda` and `kernite-cpu` make before the kernel runs. A crate of kernels does not add it: it adds
//! `kernite-macros`, whose launchers check.

/// A number a condition on a launch is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// How many threads each block has along axis `.0`, 0 for x, 1 for y and 2 for z: the kernel's `ntid.x` say.
    Threads(u8),
    /// How many blocks the grid has along axis `.0`: the kernel's `nctaid.x` say.
    Blocks(u8),
    /// The number that parameter `i` is.
    Param(usize),
    /// How many elements the memory has that pointer parameter `i` is lent.
    Len(usize),
    /// How many bytes of shared memory the launch gives each block, beside what the kernel declares: its grid's
    /// `shared`.
    Shared,
}

/// What a condition on a launch keeps true of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// No number the kernel works out wraps.
    Fits,
    /// Each element the kernel reaches of the memory of pointer parameter `i` is inside it.
    Inside(usize),
    /// No two threads write one element of the memory of pointer parameter `i`, and none reads one another writes.
    Apart(usize),
    /// Each load and store of the memory of pointer parameter `i` is at a multiple of the bytes it moves, the most of
    /// which is `.1`: the memory is at a multiple of them.
    Aligned(usize, u64),
    /// Each element the kernel reaches of its blocks' shared memory is inside it.
    SharedInside,
    /// No two threads of a block reach one byte of its shared memory between the same barriers, one writing it: the
    /// block's threads run along x alone.
    SharedApart,
    /// The grid runs along the axes of `.0` alone, bit `d` for axis `d`, which are those whose index the kernel's
    /// addresses have: along each other it has one block of one thread.
    Along(u8),
    /// The threads of each warp work together, `shfl.sync` say, every one of the 32 of them: each block has whole
    /// warps, a multiple of 32 threads.
    Warps,
}

/// A condition on a launch of a kernel that is no `unsafe fn`: one at least of its sums is not negative. A sum is of
/// terms, each a factor and the quantities multiplied by it, none for a number alone. One that is `Why::Aligned`,
/// `Why::Along` or `Why::Warps` has no sum: it says where the memory is, which axes the grid runs along, or that a block
/// has whole warps.
#[derive(Clone, Copy, Debug)]
pub struct Requirement {
    /// The sums: of each, its terms.
    pub sums: &'static [&'static [(i128, &'static [Quantity])]],
    /// What the condition keeps true.
    pub why: Why,
}

/// What a launch of a kernel is, for its conditions to be worked out: the threads of each block and the blocks of its
/// grid along x, y and z, the bytes of shared memory it gives each block, the names of its parameters, the number each
/// is, or how many elements the memory lent for it has, a float being 0, and where that memory is, a parameter that is
/// no pointer being at 0.
struct Launch<'a> {
    threads: [u64; 3],
    blocks: [u64; 3],
    shared: u64,
    params: &'a [&'a str],
    values: &'a [i128],
    addresses: &'a [u64],
}

impl Launch<'_> {
    /// What `q` is in this launch.
    fn value(&self, q: Quantity) -> i128 {
        let of = |i: usize| self.values.get(i).copied().unwrap_or_default();
        let along = |sizes: [u64; 3], d: u8| sizes.get(usize::from(d)).copied().unwrap_or_default().into();
        match q {
            Quantity::Threads(d) => along(self.threads, d),
            Quantity::Blocks(d) => along(self.blocks, d),
            Quantity::Param(i) | Quantity::Len(i) => of(i),
            Quantity::Shared => self.shared.into(),
        }
    }

    /// `q` as the launcher's Rust writes it.
    fn name(&self, q: Quantity) -> String {
        let param = |i: usize| self.params.get(i).copied().unwrap_or("?");
        match q {
            Quantity::Threads(d) => format!("grid.threads[{d}]"),
            Quantity::Blocks(d) => format!("grid.blocks[{d}]"),
            Quantity::Param(i) => param(i).into(),
            Quantity::Len(i) => format!("{}.len()", param(i)),
            Quantity::Shared => "grid.shared".into(),
        }
    }

    /// How far past a multiple of `bytes` the memory lent for pointer parameter `i` is.
    fn past(&self, i: usize, bytes: u64) -> u64 {
        self.addresses.get(i).copied().unwrap_or_default().checked_rem(bytes).unwrap_or_default()
    }

    /// Whether the launch holds the condition `r`.
    fn holds(&self, r: &Requirement) -> bool {
        match r.why {
            Why::Aligned(i, bytes) => self.past(i, bytes) == 0,
            // The grid's sizes along the other axes, and its warps, are held before.
            Why::Along(_) | Why::Warps => true,
            _ => r.sums.iter().any(|terms| self.sum(terms).is_some_and(|sum| sum >= 0)),
        }
    }

    /// The term of `factor` times `quantities`, as Rust writes it, where `factor` is the size of the term's factor: no
    /// `i128` holds that of `i128::MIN`.
    fn term(&self, factor: u128, quantities: &[Quantity]) -> String {
        let mut parts: Vec<String> = quantities.iter().map(|&q| self.name(q)).collect();
        if factor != 1 || parts.is_empty() {
            parts.insert(0, factor.to_string());
        }
        parts.join(" * ")
    }

    /// The condition as Rust writes it, each sum in backticks, `or` between them: the terms with a factor above 0 on
    /// the left, and the others on the right; an alignment in words, with its parameter's name in backticks.
    fn written(&self, r: &Requirement) -> String {
        if let Why::Aligned(i, bytes) = r.why {
            return format!("`{}` is at a multiple of {bytes} bytes", self.params.get(i).copied().unwrap_or("?"));
        }
        let sums = r.sums.iter().map(|terms| {
            let side = |above: bool| {
                let terms: Vec<String> = terms
                    .iter()
                    .filter(|(factor, _)| (*factor > 0) == above)
                    .map(|(factor, quantities)| self.term(factor.unsigned_abs(), quantities))
                    .collect();
                if terms.is_empty() { "0".to_string() } else { terms.join(" + ") }
            };
            format!("`{} >= {}`", side(true), side(false))
        });
        sums.collect::<Vec<_>>().join(" or ")
    }

    /// Each quantity the condition names, with its value, in the order the condition is written; where the memory is,
    /// and how far past a multiple of its bytes.
    fn values(&self, r: &Requirement) -> String {
        if let Why::Aligned(i, bytes) = r.why {
            let at = self.addresses.get(i).copied().unwrap_or_default();
            return format!(
                "`{}` is at {at:#x}, {} bytes past a multiple of {bytes}",
                self.params.get(i).copied().unwrap_or("?"),
                self.past(i, bytes)
            );
        }
        let mut named: Vec<Quantity> = vec![];
        for terms in r.sums {
            let (left, right): (Vec<_>, Vec<_>) = terms.iter().partition(|(factor, _)| *factor > 0);
            for &q in left.iter().chain(&right).flat_map(|(_, quantities)| quantities.iter()) {
                if !named.contains(&q) {
                    named.push(q);
                }
            }
        }
        let each: Vec<String> = named.iter().map(|&q| format!("`{}` is {}", self.name(q), self.value(q))).collect();
        each.join(", ")
    }

    /// The sum of `terms`; `None` for one past what a number of 128 bits holds.
    fn sum(&self, terms: &[(i128, &[Quantity])]) -> Option<i128> {
        terms.iter().try_fold(0i128, |sum, (factor, quantities)| {
            let term = quantities.iter().try_fold(*factor, |t, &q| t.checked_mul(self.value(q)))?;
            sum.checked_add(term)
        })
    }
}

/// Checks a launch of `kernel`, which is no `unsafe fn`, over a grid of `blocks` and of `threads` in each along x, y
/// and z, which gives each block `shared` bytes of shared memory, before the kernel runs: what kernite proved of it
/// holds only for a launch that does. `params` are the names of its parameters, `values` the number each is, or how
/// many elements the memory lent for it has, and `addresses` where that memory is, as the launcher's Rust writes them.
/// The grid must run its threads along x and the axes that `requires` says alone, fewer than 2^32 of them along each,
/// so that `ctaid.x * ntid.x + tid.x` numbers each apart in 32 bits; and each of `requires`, which the kernel's proof
/// leaves for the launch, must hold. An error says which does not, as the Rust of the launcher writes it, with the
/// value of each number it is over, or where the memory is.
#[expect(clippy::too_many_arguments, reason = "each is a part of the launch, which a runtime has as it is")]
pub fn check(
    blocks: [u64; 3],
    threads: [u64; 3],
    shared: u64,
    kernel: &str,
    params: &[&str],
    values: &[i128],
    addresses: &[u64],
    requires: &[Requirement],
) -> Result<(), String> {
    let axes = requires.iter().find_map(|r| if let Why::Along(axes) = r.why { Some(axes) } else { None });
    let axes = axes.unwrap_or(1);
    let has = |d: u8| axes & 1 << d != 0;
    let names: Vec<&str> = (0..3).zip(["x", "y", "z"]).filter(|&(d, _)| has(d)).map(|(_, name)| name).collect();
    let names = match names.split_last() {
        Some((last, [])) => (*last).to_string(),
        Some((last, before)) => format!("{} and {last}", before.join(", ")),
        None => String::new(),
    };
    for (size, d, along, what) in [
        (blocks[1], 1, "y", "blocks"),
        (blocks[2], 2, "z", "blocks"),
        (threads[1], 1, "y", "threads in each block"),
        (threads[2], 2, "z", "threads in each block"),
    ] {
        if size != 1 && !has(d) {
            return Err(format!(
                "`{kernel}` is safe on a grid that runs along {names} alone, for kernite proves that its threads \
                 reach memory apart by their index along {names}: the grid has {size} {what} along {along}"
            ));
        }
    }
    for ((blocks, threads), (d, along)) in blocks.into_iter().zip(threads).zip((0..3).zip(["", "along y", "along z"])) {
        let total = u128::from(blocks) * u128::from(threads);
        if has(d) && total >> 32 != 0 {
            let along = if along.is_empty() { String::new() } else { format!(" {along}") };
            return Err(format!(
                "`{kernel}` numbers its threads{along} in 32 bits, so its grid has fewer than 4294967296 of \
                 them{along}: the grid has {blocks} blocks of {threads} threads{along}, {total} in all"
            ));
        }
    }
    // A multiple of 32 by its factors' remainders, which no product of them wraps.
    let whole = threads.iter().fold(1, |block, t| block * (t % 32) % 32) == 0;
    if requires.iter().any(|r| r.why == Why::Warps) && !whole {
        return Err(format!(
            "`{kernel}` works on the registers of the threads of a warp together, every one of its 32, so each block of \
             its grid has whole warps, a multiple of 32 threads: `grid.threads` is {threads:?}"
        ));
    }
    let launch = Launch { threads, blocks, shared, params, values, addresses };
    if let Some(r) = requires.iter().find(|r| !launch.holds(r)) {
        let param = |i: usize| params.get(i).copied().unwrap_or("?");
        let so = match r.why {
            Why::Fits => "no number it works out wraps".to_string(),
            Why::Inside(i) => format!("each element it reaches of `{}` is inside it", param(i)),
            Why::Apart(i) => {
                format!("no two threads write one element of `{0}`, and none reads one that another writes", param(i))
            }
            Why::Aligned(i, _) => {
                format!("each load and store of `{}` is at a multiple of the bytes it moves", param(i))
            }
            Why::SharedInside => "each element it reaches of its shared memory is inside it".to_string(),
            Why::SharedApart => "no two threads of a block reach one byte of its shared memory between the same \
                                 barriers, one writing it"
                .to_string(),
            Why::Along(_) => format!("its grid runs along {names} alone"),
            Why::Warps => "its blocks have whole warps".to_string(),
        };
        return Err(format!(
            "`{kernel}` is safe on this launch only if {}, so that {so}, and that does not hold: {}",
            launch.written(r),
            launch.values(r)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: Quantity = Quantity::Len(1);
    const N: Quantity = Quantity::Param(3);
    const NAMES: [&str; 4] = ["a", "x", "y", "n"];

    /// `x.len() >= n`, as the proof of `saxpy` leaves it.
    const INSIDE: Requirement = Requirement { sums: &[&[(1, &[X]), (-1, &[N])]], why: Why::Inside(1) };

    /// `saxpy` launched over `blocks` of `threads`, lent `x` elements for `x` and `y`, with `n`.
    fn saxpy(blocks: [u64; 3], threads: [u64; 3], x: i128, n: i128) -> Result<(), String> {
        check(blocks, threads, 0, "saxpy", &NAMES, &[0, x, x, n], &[0; 4], &[INSIDE])
    }

    /// `saxpy` over 4 blocks of 256 threads.
    fn over_x(x: i128, n: i128) -> Result<(), String> {
        saxpy([4, 1, 1], [256, 1, 1], x, n)
    }

    /// A launch of `scale4` that is lent `x` at `at`, with the memory as long as `INSIDE` needs.
    fn scale4(at: u64, requires: &[Requirement]) -> Result<(), String> {
        let (values, addresses) = (&[0, 1000, 1000, 1000], &[0, at, 0, 0]);
        check([4, 1, 1], [256, 1, 1], 0, "scale4", &NAMES, values, addresses, requires)
    }

    #[test]
    fn a_launch_that_holds_what_the_kernel_needs_runs() {
        assert_eq!(over_x(1000, 1000), Ok(()));
        assert_eq!(over_x(1001, 1000), Ok(()));
    }

    #[test]
    fn a_condition_that_does_not_hold_is_said_in_rust_with_its_values() {
        assert_eq!(
            over_x(999, 1000).err().as_deref(),
            Some(
                "`saxpy` is safe on this launch only if `x.len() >= n`, so that each element it reaches of `x` is \
                 inside it, and that does not hold: `x.len()` is 999, `n` is 1000"
            )
        );
    }

    #[test]
    fn memory_at_a_multiple_of_what_a_kernel_moves_at_once_runs_and_other_memory_is_refused_with_its_address() {
        let base = 0x7f00_0000_0000;
        for bytes in [2, 4, 8, 16] {
            for past in 0..16 {
                let at = base + past;
                let aligned = Requirement { sums: &[], why: Why::Aligned(1, bytes) };
                let got = scale4(at, &[INSIDE, aligned]).err();
                let want = (past % bytes != 0).then(|| {
                    format!(
                        "`scale4` is safe on this launch only if `x` is at a multiple of {bytes} bytes, so that each \
                         load and store of `x` is at a multiple of the bytes it moves, and that does not hold: `x` is \
                         at {at:#x}, {} bytes past a multiple of {bytes}",
                        past % bytes
                    )
                });
                assert_eq!(got, want, "{bytes} bytes, at {at:#x}");
            }
        }
    }

    #[test]
    fn a_launch_is_checked_for_no_alignment_the_kernel_does_not_ask_for() {
        assert_eq!(scale4(0x7f00_0000_0004, &[INSIDE]), Ok(()));
    }

    #[test]
    fn a_grid_past_x_is_refused_before_the_conditions() {
        let along_x = "`saxpy` is safe on a grid that runs along x alone, for kernite proves that its threads reach \
                       memory apart by their index along x: the grid has";
        for (blocks, threads, said) in [
            ([4, 2, 1], [256, 1, 1], "2 blocks along y"),
            ([4, 1, 3], [256, 1, 1], "3 blocks along z"),
            ([4, 1, 1], [256, 4, 1], "4 threads in each block along y"),
            ([4, 1, 1], [256, 1, 5], "5 threads in each block along z"),
        ] {
            // The memory is too short as well, and the grid is what is said.
            assert_eq!(saxpy(blocks, threads, 0, 1000).err(), Some(format!("{along_x} {said}")));
        }
    }

    /// A kernel whose addresses have indices along x and y runs on a grid along both, and along z no further than one;
    /// it numbers its threads along each in 32 bits.
    #[test]
    fn a_grid_runs_along_the_axes_the_kernel_has_indices_along() {
        let xy = Requirement { sums: &[], why: Why::Along(0b11) };
        let of = |blocks, threads| check(blocks, threads, 0, "add", &NAMES, &[0, 4, 4, 4], &[0; 4], &[xy]);
        assert_eq!(of([4, 3, 1], [64, 2, 1]), Ok(()));
        let along = "`add` is safe on a grid that runs along x and y alone, for kernite proves that its threads reach \
                     memory apart by their index along x and y: the grid has";
        for (blocks, threads, said) in
            [([4, 1, 3], [64, 1, 1], "3 blocks along z"), ([4, 1, 1], [64, 1, 2], "2 threads in each block along z")]
        {
            assert_eq!(of(blocks, threads).err(), Some(format!("{along} {said}")));
        }
        assert_eq!(
            of([1, 16_777_216, 1], [1, 256, 1]).err().as_deref(),
            Some(
                "`add` numbers its threads along y in 32 bits, so its grid has fewer than 4294967296 of them along y: \
                 the grid has 16777216 blocks of 256 threads along y, 4294967296 in all"
            )
        );
        let xyz = Requirement { sums: &[], why: Why::Along(0b111) };
        assert_eq!(check([2, 3, 4], [5, 6, 7], 0, "k", &NAMES, &[0; 4], &[0; 4], &[xyz]), Ok(()));
        // The sizes along each axis are what a condition names.
        let rows = Requirement { sums: &[&[(1, &[Quantity::Threads(1)]), (-1, &[])]], why: Why::SharedApart };
        assert_eq!(
            check([1; 3], [1, 0, 1], 0, "k", &NAMES, &[0; 4], &[0; 4], &[xy, rows]).err().as_deref(),
            Some(
                "`k` is safe on this launch only if `grid.threads[1] >= 1`, so that no two threads of a block reach \
                 one byte of its shared memory between the same barriers, one writing it, and that does not hold: \
                 `grid.threads[1]` is 0"
            )
        );
    }

    #[test]
    fn a_kernel_whose_warps_work_together_runs_on_blocks_of_whole_warps() {
        let (warps, xy) =
            (Requirement { sums: &[], why: Why::Warps }, Requirement { sums: &[], why: Why::Along(0b11) });
        let of = |threads| check([2, 3, 1], threads, 0, "sum", &NAMES, &[0; 4], &[0; 4], &[xy, warps]);
        assert_eq!(of([64, 1, 1]), Ok(()));
        assert_eq!(of([16, 2, 1]), Ok(()));
        assert_eq!(of([8, 8, 1]), Ok(()));
        let said = "`sum` works on the registers of the threads of a warp together, every one of its 32, so each \
                    block of its grid has whole warps, a multiple of 32 threads: `grid.threads` is";
        for threads in [[48, 1, 1], [16, 3, 1], [1, 1, 1]] {
            assert_eq!(of(threads).err(), Some(format!("{said} {threads:?}")));
        }
    }

    #[test]
    fn a_grid_of_2_to_the_32_threads_is_refused() {
        assert_eq!(saxpy([16_777_215, 1, 1], [256, 1, 1], 0, 0), Ok(()));
        assert_eq!(
            saxpy([16_777_216, 1, 1], [256, 1, 1], 0, 0).err().as_deref(),
            Some(
                "`saxpy` numbers its threads in 32 bits, so its grid has fewer than 4294967296 of them: the grid has \
                 16777216 blocks of 256 threads, 4294967296 in all"
            )
        );
        // Threads past what 64 bits hold are counted whole.
        assert_eq!(
            saxpy([u64::MAX, 1, 1], [2, 1, 1], 0, 0).err().as_deref(),
            Some(
                "`saxpy` numbers its threads in 32 bits, so its grid has fewer than 4294967296 of them: the grid has \
                 18446744073709551615 blocks of 2 threads, 36893488147419103230 in all"
            )
        );
    }

    #[test]
    fn a_term_with_a_factor_and_a_constant_is_written_with_the_rest_to_the_right() {
        let r = Requirement {
            sums: &[&[(4, &[X]), (-1, &[Quantity::Blocks(0), Quantity::Threads(0)]), (-4, &[]), (2, &[])]],
            why: Why::Fits,
        };
        let launch = Launch {
            threads: [8, 1, 1],
            blocks: [3, 1, 1],
            shared: 0,
            params: &NAMES,
            values: &[0, 10, 0, 0],
            addresses: &[],
        };
        assert_eq!(launch.written(&r), "`4 * x.len() + 2 >= grid.blocks[0] * grid.threads[0] + 4`");
        assert_eq!(r.sums.first().and_then(|terms| launch.sum(terms)), Some(4 * 10 - 24 - 4 + 2));
        assert_eq!(launch.values(&r), "`x.len()` is 10, `grid.blocks[0]` is 3, `grid.threads[0]` is 8");
    }

    #[test]
    fn a_factor_of_the_least_number_128_bits_hold_is_written_as_the_size_it_has() {
        let r = Requirement { sums: &[&[(1, &[]), (i128::MIN, &[X])]], why: Why::Fits };
        let e = check([1; 3], [1; 3], 0, "k", &NAMES, &[0, 4, 0, 0], &[], &[r]).err();
        assert_eq!(
            e.as_deref(),
            Some(
                "`k` is safe on this launch only if `1 >= 170141183460469231731687303715884105728 * x.len()`, so that \
                 no number it works out wraps, and that does not hold: `x.len()` is 4"
            )
        );
    }

    #[test]
    fn a_sum_past_128_bits_does_not_hold() {
        let big = Requirement { sums: &[&[(i128::MAX, &[X, X])]], why: Why::Fits };
        let launch = Launch {
            threads: [1; 3],
            blocks: [1; 3],
            shared: 0,
            params: &NAMES,
            values: &[0, 4, 0, 0],
            addresses: &[],
        };
        assert_eq!(big.sums.first().and_then(|terms| launch.sum(terms)), None);
        assert!(check([1; 3], [1; 3], 0, "k", &NAMES, &[0, 4, 0, 0], &[], &[big]).is_err());
    }
}
