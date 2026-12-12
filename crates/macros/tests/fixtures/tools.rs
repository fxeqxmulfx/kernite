//! The tools that watch a GPU kernel run name the lines of its Rust: memcheck the line of a store past the end of a
//! slice, and Nsight Compute's source page shows each line beside its SASS; of a module of `.version 3.0`, whose lines
//! the driver's compiler drops unless it is asked for them, and of a module of a later version. And each tool of
//! Compute Sanitizer sees what it watches for in a kernel that kernite compiles, a fault made for it, whose report
//! names the kernel, but a leak's, which names none. `./make.py sanitize` fails where one is not reported.

/// A module of PTX 3.0, which most of kernite's are.
#[kernite_macros::kernels]
pub mod first {
    pub unsafe extern "ptx-kernel" fn store(p: *mut u32, i: u32) {
        let at: u64;
        mad.wide.u32(at, i, 4, p);
        st.global.u32([at], 30);
    }
}

/// A module of PTX 6.2, for `activemask`.
#[kernite_macros::kernels]
pub mod later {
    pub unsafe extern "ptx-kernel" fn store(p: *mut u32, i: u32) {
        let (at, lanes): (u64, u32);
        mad.wide.u32(at, i, 4, p);
        activemask.b32(lanes);
        st.global.u32([at], 62);
    }
}

/// A fault for each of racecheck, initcheck and synccheck, in a kernel of its own.
#[kernite_macros::kernels]
pub mod faults {
    /// Every thread writes `slot` and reads it, with no barrier between: a hazard in shared memory.
    pub unsafe extern "ptx-kernel" fn race(p: *mut u32) {
        let slot: shared<[u32; 1], 4>;
        let (t, v): (u32, u32);
        mov.u32(t, tid.x);
        st.shared.u32([slot], t);
        ld.shared.u32(v, [slot]);
        st.global.u32([p], v);
    }

    /// Reads element `i` past `from`, which nothing has written.
    pub unsafe extern "ptx-kernel" fn unwritten(from: *const u32, i: u32, to: *mut u32) {
        let at: u64;
        let v: u32;
        mad.wide.u32(at, i, 4, from);
        ld.global.u32(v, [at]);
        st.global.u32([to], v);
    }

    /// Threads 0 to 16 of the block, all in its first warp, wait at a barrier whose mask, at `mask`, names 0 to 15:
    /// thread 16 waits at a barrier that leaves it out. The mask is in memory, so that the driver's compiler does not
    /// see it.
    pub unsafe extern "ptx-kernel" fn outside(mask: *const u32) {
        let (t, named): (u32, u32);
        let early: pred;
        mov.u32(t, tid.x);
        ld.global.u32(named, [mask]);
        setp.lt.u32(early, t, 17);
        if early {
            bar.warp.sync(named);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::path::PathBuf;
    use std::process::Command;

    use super::{faults, first, later};

    type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

    /// What a test sets, for the process that a tool runs to launch a kernel in: the module, `first` or `later`, whose
    /// `store` it launches, and the element it writes, as `later 4`; or a fault of [`each_tool_reports_its_fault`]'s.
    const LAUNCH: &str = "KERNITE_LINES_LAUNCH";

    /// A tool, if it is here: the variable `var`, `name` on the path, or `name` at `under` in a toolkit under
    /// `/usr/local`.
    fn tool(var: &str, name: &str, under: &str) -> Option<PathBuf> {
        if let Some(p) = std::env::var_os(var) {
            return Some(p.into());
        }
        if Command::new(name).arg("--version").output().is_ok_and(|o| o.status.success()) {
            return Some(name.into());
        }
        let toolkits = std::fs::read_dir("/usr/local").into_iter().flatten().flatten();
        let mut found: Vec<PathBuf> = toolkits.map(|e| e.path().join(under)).filter(|p| p.exists()).collect();
        found.sort();
        found.pop()
    }

    /// `store` of a module launched on a slice of 4 elements, as `LAUNCH` says, if it is set.
    fn launched() -> Option<Result> {
        let launch = std::env::var(LAUNCH).ok()?;
        Some((|| {
            let cuda = kernite_cuda::Cuda::new()?;
            let (four, grid) = (cuda.alloc::<u32>(4)?, kernite_cuda::Grid::new(1, 1));
            match launch.split_once(' ') {
                // SAFETY: the element is past the slice only where memcheck runs the process, and holds the store back.
                Some(("first", at)) => {
                    unsafe { first::Kernels::load(&cuda)?.store(grid, four.ptr(), at.parse::<u32>()?) }?
                }
                Some((_, at)) => unsafe { later::Kernels::load(&cuda)?.store(grid, four.ptr(), at.parse::<u32>()?) }?,
                None if launch == "leak" => std::mem::forget(four),
                None if launch == "race" => {
                    // SAFETY: each faults as its tool watches for, in a process that the tool runs: no thread reads or
                    // writes outside the memory it is given. A buffer's drop waits for the kernel before it.
                    unsafe { faults::Kernels::load(&cuda)?.race(kernite_cuda::Grid::new(1, 64), four.ptr()) }?
                }
                None if launch == "unwritten" => {
                    // The element past a reserved buffer's one is mapped, so that memcheck takes it, and never written.
                    let mut one = cuda.reserve::<u32>(1 << 20)?;
                    one.grow(1)?;
                    // SAFETY: element 100 is past the buffer's one, but in the granule the buffer holds: the read stays
                    // in memory that is mapped and the buffer's own. A buffer's drop waits for the kernel before it.
                    unsafe { faults::Kernels::load(&cuda)?.unwritten(grid, one.ptr(), 100, four.ptr()) }?
                }
                None => {
                    let named = cuda.upload(&[0x0000_ffff])?;
                    // SAFETY: as above.
                    unsafe { faults::Kernels::load(&cuda)?.outside(kernite_cuda::Grid::new(1, 64), named.ptr()) }?
                }
            }
            Ok(cuda.sync()?)
        })())
    }

    /// What `tool`, with `args`, says of `test` of this binary run again, to launch as `launch` says; or `None`, said,
    /// where there is no GPU. It runs it once more each time the tool says that a driver resource was unavailable, as
    /// `ncu` does where another has the GPU's counters, or is starting beside it.
    fn said(tool: &mut Command, args: &[&str], test: &str, launch: &str) -> Result<Option<String>> {
        if kernite_cuda::Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(None);
        }
        tool.args(args)
            .arg(std::env::current_exe()?)
            .args(["--exact", &format!("tests::{test}"), "--nocapture"])
            .env(LAUNCH, launch);
        loop {
            let out = tool.output()?;
            let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
            if !said.contains("a driver resource was unavailable") {
                return Ok(Some(said));
            }
            // To stdout, which what runs this test says as it comes: it holds the stderr to nothing.
            println!("{test}: ncu says a driver resource was unavailable: running it again");
        }
    }

    /// The line of this file that has `store`'s store of `value`, which no other line has.
    fn line_of(value: &str) -> usize {
        let store = format!("st.global.u32([at], {value});");
        include_str!("lib.rs").lines().position(|line| line.trim() == store).map_or(0, |i| i + 1)
    }

    #[test]
    fn memcheck_names_the_line_of_a_store_past_the_end_of_a_slice() -> Result {
        if let Some(ran) = launched() {
            return ran;
        }
        let under = "compute-sanitizer/compute-sanitizer";
        let Some(tool) = tool("COMPUTE_SANITIZER", "compute-sanitizer", under) else {
            eprintln!("no compute-sanitizer here: skipped; set COMPUTE_SANITIZER to run it");
            return Ok(());
        };
        let test = "memcheck_names_the_line_of_a_store_past_the_end_of_a_slice";
        for (module, value) in [("first", "30"), ("later", "62")] {
            let Some(said) = said(&mut Command::new(&tool), &["--tool", "memcheck"], test, &format!("{module} 4"))?
            else {
                return Ok(());
            };
            let line = line_of(value);
            let named = said.contains(&format!("::{module}::store+"));
            let at = format!("in lib.rs:{line}\n");
            assert!(line > 0 && named && said.contains(&at), "{module}, line {line}:\n{said}");
        }
        Ok(())
    }

    #[test]
    fn each_tool_reports_its_fault() -> Result {
        if let Some(ran) = launched() {
            return ran;
        }
        let under = "compute-sanitizer/compute-sanitizer";
        let Some(tool) = tool("COMPUTE_SANITIZER", "compute-sanitizer", under) else {
            eprintln!("no compute-sanitizer here: skipped; set COMPUTE_SANITIZER to run it");
            return Ok(());
        };
        // For each: the tool, what to launch, and what its report says. A report of a kernel's fault names the kernel.
        let controls: [(&[&str], &str, &str); 4] = [
            (&["--tool", "memcheck", "--leak-check", "full"], "leak", "Leaked 16 bytes"),
            // With its default report, `analysis`, Compute Sanitizer 2026.4.0.0 crashes the program here with SIGSEGV:
            // the module of `race` is unloaded, as the `Kernels` that launched it is dropped, before the sync.
            (&["--tool", "racecheck", "--racecheck-report", "hazard"], "race", "hazard detected at __shared__"),
            (&["--tool", "initcheck"], "unwritten", "Uninitialized __global__ memory read of size 4 bytes"),
            (&["--tool", "synccheck"], "outside", "Barrier error detected. Invalid arguments."),
        ];
        for (args, launch, report) in controls {
            let Some(said) = said(&mut Command::new(&tool), args, "each_tool_reports_its_fault", launch)? else {
                return Ok(());
            };
            let named = launch == "leak" || said.contains(&format!("::faults::{launch}+"));
            assert!(said.contains(report) && named, "{launch}:\n{said}");
        }
        println!("each tool reported its fault");
        Ok(())
    }

    #[test]
    fn nsight_compute_shows_each_line_beside_its_sass() -> Result {
        if let Some(ran) = launched() {
            return ran;
        }
        let Some(tool) = tool("NCU", "ncu", "bin/ncu") else {
            eprintln!("no ncu here: skipped; set NCU to run it");
            return Ok(());
        };
        let args = ["--page", "source", "--print-source", "cuda,sass"];
        for (module, value) in [("first", "30"), ("later", "62")] {
            let test = "nsight_compute_shows_each_line_beside_its_sass";
            // Two ncu take turns at a GPU's counters, by a lock each keeps under `TMPDIR`, `/tmp` where none is set:
            // with two directories, as of two checks that each set their own, one of them fails instead.
            let mut ncu = Command::new(&tool);
            let Some(said) = said(ncu.env_remove("TMPDIR"), &args, test, &format!("{module} 3"))? else {
                return Ok(());
            };
            if said.contains("ERR_NVGPUCTRPERM") {
                eprintln!("ncu may not read the GPU's counters here: skipped. {said}");
                return Ok(());
            }
            let line = line_of(value);
            let shown = |text: &str| {
                text.trim_start().starts_with(&format!("{line} "))
                    && text.contains(&format!("st.global.u32([at], {value});"))
            };
            assert!(said.lines().any(shown), "{module}, line {line}:\n{said}");
        }
        Ok(())
    }
}
