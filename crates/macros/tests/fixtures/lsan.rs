//! A program of kernels linked with LLVM's LeakSanitizer runtime: a leak of its own is reported, with the frames of its
//! allocation, and nothing of kernite's is: not its kernels' statics, the threads a grid keeps, a graph's places and
//! memory, nor what the CUDA driver keeps to the end of the process.

#![deny(warnings)]

#[kernite_macros::kernels]
pub mod kernels {
    pub static TOTAL: global<[u64; 1]> = [0];

    /// Adds `x` to `TOTAL`, atomically.
    pub unsafe extern "sysv64" fn add(x: u64) {
        lock.add([TOTAL], x);
    }
}

#[kernite_macros::kernels]
pub mod gpu {
    /// Stores 1 at `y`.
    pub unsafe extern "ptx-kernel" fn one(y: *mut u32) {
        st.global.u32([y], 1);
    }
}

#[cfg(test)]
mod tests {
    use super::kernels::add;
    use kernite_cpu::{Grid, Rows, cpus, launch, launch_parts};
    use kernite_cuda::{Cuda, Grid as Blocks};
    use kernite_graph::{Cpu, Graph};
    use std::error::Error;
    use std::process::Command;

    type Result = std::result::Result<(), Box<dyn Error>>;

    const CASE: &str = "LSAN_CASE";

    /// A grid, whose threads kernite keeps for the next launch, a kernel's static, and a graph, whose places run on
    /// threads of their own and whose memory it drops with it.
    fn uses_kernite() -> Result {
        // SAFETY: the kernel adds to the module's static atomically.
        launch(Grid::new(4, 1), |at| unsafe { add(at.ctaid()[0] as u64) })?;
        let mut places = Graph::new();
        let cpus = cpus()?;
        let (first, last) = (places.cpu(Cpu::on(&cpus[..1])?), places.cpu(Cpu::on(&cpus[cpus.len() - 1..])?));
        let mut x = places.memory(vec![0u64; 100])?;
        first.call(&mut places, x.part_mut(..), |x| x.fill(1));
        places.run()?;
        places.clear();
        last.call(&mut places, x.part_mut(..), |x| x.iter_mut().for_each(|x| *x += 1));
        places.run()?;
        assert_eq!(x.host(&places)?, [2; 100]);
        Ok(())
    }

    /// A GPU kernel, launched on the first GPU.
    fn uses_the_gpu() -> Result {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = Cuda::new()?;
        let kernels = super::gpu::Kernels::load(&cuda)?;
        let y = cuda.alloc::<u32>(1)?;
        // SAFETY: `y` has the word the kernel stores.
        unsafe { kernels.one(Blocks::new(1, 1), y.ptr())? };
        assert_eq!(y.read()?, [1]);
        Ok(())
    }

    #[inline(never)]
    fn leaks_a_box() -> Result {
        Box::leak(Box::new([7u64; 5]));
        Ok(())
    }

    #[inline(never)]
    fn forgets_a_grids_memory() -> Result {
        let mut out = vec![0u64; 100];
        launch_parts(Grid::new(2, 1), Rows::new(&mut out, 50).by_rows(1), |_, mut part| {
            part.rows().for_each(|row| part.row_mut(row).unwrap_or_default().fill(1));
        })?;
        std::mem::forget(out);
        Ok(())
    }

    /// A slice leaked to register it with the first GPU for good, which stays leaked once the program is done with it.
    #[inline(never)]
    fn registers_a_leaked_slice() -> Result {
        let slice = Vec::leak(vec![0u64; 25]);
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        drop(Cuda::new()?.register(slice)?);
        Ok(())
    }

    /// Each case: its name, what it does, and, where LeakSanitizer reports a leak of it, the total it ends with and the
    /// function that allocated it.
    const CASES: [(&str, fn() -> Result, Option<(&str, &str)>); 5] = [
        ("kernite", uses_kernite, None),
        ("gpu", uses_the_gpu, None),
        ("box", leaks_a_box, Some(("40 byte(s) leaked in 1 allocation(s)", "lsan::tests::leaks_a_box"))),
        (
            "grid",
            forgets_a_grids_memory,
            Some(("800 byte(s) leaked in 1 allocation(s)", "lsan::tests::forgets_a_grids_memory")),
        ),
        (
            "registered",
            registers_a_leaked_slice,
            Some(("200 byte(s) leaked in 1 allocation(s)", "lsan::tests::registers_a_leaked_slice")),
        ),
    ];

    /// Runs each case in a process of its own, and holds what LeakSanitizer says at its end. The case runs on a thread
    /// that ends before the process does, so that no stack holds what it leaked.
    #[test]
    fn a_leak_of_the_programs_is_reported_and_none_of_kernites() -> Result {
        if let Ok(case) = std::env::var(CASE) {
            let (_, does, _) = CASES.iter().find(|(name, ..)| *name == case).ok_or("no such case")?;
            let does = *does;
            let done = std::thread::spawn(move || does().map_err(|e| e.to_string())).join();
            return Ok(done.map_err(|_| "the case panicked")??);
        }
        let exe = std::env::current_exe()?;
        for (case, _, report) in CASES {
            let out = Command::new(&exe)
                .args(["--exact", "tests::a_leak_of_the_programs_is_reported_and_none_of_kernites", "--nocapture"])
                .env(CASE, case)
                // Rust's code has no frame pointers, by which the fast unwinder finds the frames of an allocation.
                .env("LSAN_OPTIONS", "fast_unwind_on_malloc=0")
                // Where it is set, the symbolizer asks that server for each library's debug info, over the network.
                .env_remove("DEBUGINFOD_URLS")
                .output()?;
            let said = String::from_utf8_lossy(&out.stderr);
            said.lines().filter(|line| line.contains("skipped")).for_each(|line| eprintln!("{line}"));
            match report {
                None => assert!(out.status.success() && !said.contains("LeakSanitizer"), "{case}: {said}"),
                Some((total, function)) => {
                    assert!(!out.status.success(), "{case}: {said}");
                    assert!(said.contains(&format!("SUMMARY: LeakSanitizer: {total}")), "{case}: {said}");
                    assert!(said.contains(function), "{case}: {said}");
                }
            }
        }
        Ok(())
    }
}
