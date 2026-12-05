//! The tools that watch a GPU kernel run name the lines of its Rust: memcheck the line of a store past the end of a
//! slice, and Nsight Compute's source page shows each line beside its SASS; of a module of `.version 3.0`, whose lines
//! the driver's compiler drops unless it is asked for them, and of a module of a later version.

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

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::path::PathBuf;
    use std::process::Command;

    use super::{first, later};

    type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

    /// What a test sets, for the process that a tool runs to launch a kernel in: the module, `first` or `later`, whose
    /// `store` it launches, and the element it writes, as `later 4`.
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
            let (module, at) = launch.split_once(' ').ok_or("no element")?;
            let (at, cuda) = (at.parse()?, kernite_cuda::Cuda::new()?);
            let (four, grid) = (cuda.alloc::<u32>(4)?, kernite_cuda::Grid::new(1, 1));
            // SAFETY: `at` is past the slice only in a process that memcheck runs, which holds the store back.
            match module {
                "first" => unsafe { first::Kernels::load(&cuda)?.store(grid, four.ptr(), at) }?,
                _ => unsafe { later::Kernels::load(&cuda)?.store(grid, four.ptr(), at) }?,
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
            assert!(line > 0 && said.contains(&format!("in lib.rs:{line}\n")), "{module}, line {line}:\n{said}");
        }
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
