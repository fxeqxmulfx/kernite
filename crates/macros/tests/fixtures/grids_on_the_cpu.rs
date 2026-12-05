//! x86 kernels that read where they are in a grid, as GPU kernels do, along x, y and z: each becomes a function that
//! takes the grid and the kernel's parameters, and runs the kernel once for each thread of each block. They name the
//! block's index alone, the count of blocks alone, both, the thread's index and the count of a block's, one is of
//! compile-time arguments, some name y or z, one writes its names raw, one has a parameter named as the launcher's own
//! local, `__kernite_grid`, and one reads where it is through helpers alone. Each is launched on 24 blocks of 4 threads
//! along x and on 3 by 4 by 2 blocks of 2 by 2 threads, and counts, for each thread, what it read of its place: the
//! counts are those of a loop over every thread of every block. A kernel that names every number records the whole
//! place of each thread, once.
#![deny(warnings)]

#[kernite_macros::kernels]
pub mod cpu {
    /// Adds 1 at each block's index.
    pub unsafe extern "sysv64" fn by_block(hits: *mut u64) {
        let b: gpr;
        mov(b, ctaid.x);
        lock.add(qword[hits + b * 8], 1);
    }

    /// Adds the count of blocks to the first word.
    pub unsafe extern "sysv64" fn counted(hits: *mut u64) {
        let n: gpr;
        mov(n, nctaid.x);
        lock.add(qword[hits], n);
    }

    /// Adds the count of blocks at each block's index.
    pub unsafe extern "sysv64" fn both(hits: *mut u64) {
        let (b, n): (gpr, gpr);
        mov(b, ctaid.x);
        mov(n, nctaid.x);
        lock.add(qword[hits + b * 8], n);
    }

    /// Adds the count of a block's threads at each thread's index in its block.
    pub unsafe extern "sysv64" fn threads(hits: *mut u64) {
        let (t, n): (gpr, gpr);
        mov(t, tid.x);
        mov(n, ntid.x);
        lock.add(qword[hits + t * 8], n);
    }

    /// Adds its number at each block's index.
    #[instances(5, 9)]
    pub unsafe extern "sysv64" fn tiles<const N: u64>(hits: *mut u64) {
        let b: gpr;
        mov(b, ctaid.x);
        lock.add(qword[hits + b * 8], N);
    }

    /// Adds 1 at each block's index, its name written raw.
    pub unsafe extern "sysv64" fn raw(hits: *mut u64) {
        let b: gpr;
        mov(b, r#ctaid.r#x);
        lock.add(qword[hits + b * 8], 1);
    }

    /// Adds the count of blocks at each block's index, which it reads through helpers alone, one of which reads it
    /// through another: a helper is compiled where it is called, as a GPU's is.
    pub unsafe extern "sysv64" fn by_helpers(hits: *mut u64) {
        let (b, n): (gpr, gpr);
        index(b);
        count::<8>(n);
        lock.add(qword[hits + b * 8], n);
    }

    fn index(b: gpr) {
        its_block(b);
    }

    fn its_block(b: gpr) {
        mov(b, ctaid.x);
    }

    fn count<const EACH: usize>(n: gpr) {
        imul(n, nctaid.x, EACH);
        shr(n, 3);
    }

    /// Adds its last parameter at each block's index: its parameters are named as the local the launcher binds for
    /// itself, and are the kernel's own.
    pub unsafe extern "sysv64" fn named(__kernite_grid: *mut u64, k: u64) {
        let b: gpr;
        mov(b, ctaid.x);
        lock.add(qword[__kernite_grid + b * 8], k);
    }

    /// Adds the count of blocks along y at each block's index along y.
    pub unsafe extern "sysv64" fn along_y(hits: *mut u64) {
        let (b, n): (gpr, gpr);
        mov(b, ctaid.y);
        mov(n, nctaid.y);
        lock.add(qword[hits + b * 8], n);
    }

    /// Adds 1 at each block's index along z.
    pub unsafe extern "sysv64" fn along_z(hits: *mut u64) {
        let b: gpr;
        mov(b, ctaid.z);
        lock.add(qword[hits + b * 8], 1);
    }

    /// Adds the count of a block's threads along z at each thread's index along y.
    pub unsafe extern "sysv64" fn thread_y(hits: *mut u64) {
        let (t, n): (gpr, gpr);
        mov(t, tid.y);
        mov(n, ntid.z);
        lock.add(qword[hits + t * 8], n);
    }

    /// Writes each thread's `ctaid`, `nctaid`, `tid` and `ntid`, along x, y and z, to the 13 words of its own, and
    /// adds 1 to the thirteenth: a thread's words are those of its number among all, the blocks counted first and
    /// along x first, as are a block's threads.
    pub unsafe extern "sysv64" fn places(p: *mut u64) {
        let (at, t, size): (gpr, gpr, gpr);
        mov(at, ctaid.z);
        imul(at, nctaid.y);
        add(at, ctaid.y);
        imul(at, nctaid.x);
        add(at, ctaid.x);
        mov(size, ntid.x);
        imul(size, ntid.y);
        imul(size, ntid.z);
        imul(at, size);
        mov(t, tid.z);
        imul(t, ntid.y);
        add(t, tid.y);
        imul(t, ntid.x);
        add(t, tid.x);
        add(at, t);
        imul(at, at, 104);
        mov(t, ctaid.x);
        mov([p + at], t);
        mov(t, ctaid.y);
        mov([p + at + 8], t);
        mov(t, ctaid.z);
        mov([p + at + 16], t);
        mov(t, nctaid.x);
        mov([p + at + 24], t);
        mov(t, nctaid.y);
        mov([p + at + 32], t);
        mov(t, nctaid.z);
        mov([p + at + 40], t);
        mov(t, tid.x);
        mov([p + at + 48], t);
        mov(t, tid.y);
        mov([p + at + 56], t);
        mov(t, tid.z);
        mov([p + at + 64], t);
        mov(t, ntid.x);
        mov([p + at + 72], t);
        mov(t, ntid.y);
        mov([p + at + 80], t);
        mov(t, ntid.z);
        mov([p + at + 88], t);
        lock.add(qword[p + at + 96], 1);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cpu::Grid;

    type Result<T = (), E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

    /// The blocks and the threads of a block, along x, y and z, of each grid the kernels run on.
    const SHAPES: [([usize; 3], [usize; 3]); 2] = [([24, 1, 1], [4, 1, 1]), ([3, 4, 2], [2, 2, 1])];

    /// What a thread reads of its place: its block's index and the count of blocks, its index in the block and the
    /// count of the block's threads, along x, y and z.
    #[derive(Clone, Copy)]
    struct Read {
        ctaid: [usize; 3],
        nctaid: [usize; 3],
        tid: [usize; 3],
        ntid: [usize; 3],
    }

    /// The place of each thread of each block of `blocks` blocks of `threads` threads: the blocks counted first, along
    /// x first, as are a block's threads.
    fn places(blocks: [usize; 3], threads: [usize; 3]) -> Vec<Read> {
        let all = |dims: [usize; 3]| {
            let [x, y, z] = dims;
            (0..x * y * z).map(move |i| [i % x, i / x % y, i / (x * y)])
        };
        all(blocks)
            .flat_map(|ctaid| all(threads).map(move |tid| Read { ctaid, nctaid: blocks, tid, ntid: threads }))
            .collect()
    }

    /// That `launched`, on each of [`SHAPES`], adds at 32 words what `of` says each thread adds, at the word it says.
    fn counts(
        launched: impl Fn(Grid<'static>, *mut u64) -> Result<(), kernite_cpu::Error>,
        of: impl Fn(Read) -> (usize, usize),
    ) -> Result {
        for (blocks, threads) in SHAPES {
            let mut grid = Grid::new(1, 1);
            (grid.blocks, grid.threads) = (blocks, threads);
            let mut want = [0u64; 32];
            for read in places(blocks, threads) {
                let (at, add) = of(read);
                want[at] += add as u64;
            }
            let mut got = [0u64; 32];
            launched(grid, got.as_mut_ptr())?;
            assert_eq!(got, want, "{blocks:?} blocks of {threads:?}");
        }
        Ok(())
    }

    /// Whether the process runs as many threads at once as the largest block has, 4, or says it skips.
    fn room() -> Result<bool> {
        let most = kernite_cpu::most()?;
        if most < 4 {
            eprintln!("the process runs {most} threads at once, and a block here has 4: skipped");
        }
        Ok(most >= 4)
    }

    /// Each kernel that names x alone is given what it names: each thread of each block runs once with its own.
    #[test]
    fn each_thread_of_each_block_reads_its_place_along_x() -> Result {
        if !room()? {
            return Ok(());
        }
        // SAFETY, here and below: 32 words behind the pointer, more than any kernel here counts at, which nothing else
        // touches while the threads run, and each adds to them with `lock`.
        counts(|grid, p| unsafe { super::cpu::by_block(grid, p) }, |r| (r.ctaid[0], 1))?;
        counts(|grid, p| unsafe { super::cpu::counted(grid, p) }, |r| (0, r.nctaid[0]))?;
        counts(|grid, p| unsafe { super::cpu::both(grid, p) }, |r| (r.ctaid[0], r.nctaid[0]))?;
        counts(|grid, p| unsafe { super::cpu::by_helpers(grid, p) }, |r| (r.ctaid[0], r.nctaid[0]))?;
        counts(|grid, p| unsafe { super::cpu::threads(grid, p) }, |r| (r.tid[0], r.ntid[0]))?;
        counts(|grid, p| unsafe { super::cpu::tiles::<5>(grid, p) }, |r| (r.ctaid[0], 5))?;
        counts(|grid, p| unsafe { super::cpu::tiles::<9>(grid, p) }, |r| (r.ctaid[0], 9))?;
        counts(|grid, p| unsafe { super::cpu::raw(grid, p) }, |r| (r.ctaid[0], 1))?;
        counts(|grid, p| unsafe { super::cpu::named(grid, p, 11) }, |r| (r.ctaid[0], 11))
    }

    /// So is each that names y or z.
    #[test]
    fn each_thread_of_each_block_reads_its_place_along_y_and_z() -> Result {
        if !room()? {
            return Ok(());
        }
        // SAFETY, here and below: as in the test of x.
        counts(|grid, p| unsafe { super::cpu::along_y(grid, p) }, |r| (r.ctaid[1], r.nctaid[1]))?;
        counts(|grid, p| unsafe { super::cpu::along_z(grid, p) }, |r| (r.ctaid[2], 1))?;
        counts(|grid, p| unsafe { super::cpu::thread_y(grid, p) }, |r| (r.tid[1], r.ntid[2]))
    }

    /// Each thread of each block runs once, and reads its whole place.
    #[test]
    fn each_thread_of_each_block_runs_once_with_its_own_place() -> Result {
        if !room()? {
            return Ok(());
        }
        for (blocks, threads) in SHAPES {
            let mut grid = Grid::new(1, 1);
            (grid.blocks, grid.threads) = (blocks, threads);
            let want: Vec<[usize; 13]> = places(blocks, threads)
                .into_iter()
                .map(|r| {
                    let mut words = [1; 13];
                    for (word, n) in words.iter_mut().zip([r.ctaid, r.nctaid, r.tid, r.ntid].into_iter().flatten()) {
                        *word = n;
                    }
                    words
                })
                .collect();
            let mut got = vec![[0usize; 13]; want.len()];
            // SAFETY: 13 words behind the pointer for each thread of each block, which nothing else touches while the
            // threads run; each writes its own 13.
            unsafe { super::cpu::places(grid, got.as_mut_ptr().cast())? };
            assert_eq!(got, want, "{blocks:?} blocks of {threads:?}");
        }
        Ok(())
    }

    /// A grid of no blocks runs nothing, whatever the kernel.
    #[test]
    fn a_grid_of_no_blocks_runs_nothing() -> Result {
        let mut hits = [0u64; 1];
        // SAFETY: as in the test of x; no thread runs.
        unsafe { super::cpu::counted(Grid::new(0, 1), hits.as_mut_ptr())? };
        assert_eq!(hits, [0]);
        Ok(())
    }
}
