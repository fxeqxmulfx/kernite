//! A program of kernite's kernels under Valgrind: memcheck reports a kernel's access past a heap block's end, one after
//! the block is freed and a branch on memory never written, each with the kernel in frame #0, and nothing of the same
//! kernels on their blocks, written; helgrind and DRD report two threads of a grid that write one word, and accesses
//! that a launch or a `grid.sync()` orders, whose atomics they do not see; and Valgrind changes OF at an `rcl` by a
//! count that cuts to 0, which a CPU keeps.

#![deny(warnings)]

#[kernite_macros::kernels]
pub mod kernels {
    /// Stores `x` at `p[i]`.
    pub unsafe extern "sysv64" fn put(p: *mut u64, i: u64, x: u64) {
        mov([p + i * 8], x);
    }

    /// `p[i]`.
    pub unsafe extern "sysv64" fn get(p: *const u64, i: u64) -> u64 {
        let x: gpr;
        mov(x, [p + i * 8]);
        ret(x);
    }

    /// 1 if the word at `p` is 7, else 0, by a branch on it.
    pub unsafe extern "sysv64" fn seven(p: *const u64) -> u64 {
        let r: gpr;
        mov(r, 0);
        cmp(qword[p], 7);
        jne(done);
        mov(r, 1);
        label(done);
        ret(r);
    }

    /// Stores 1 at the thread's word of two, then, past `grid.sync()`, copies the other thread's to its word of two
    /// more.
    #[cooperative]
    pub unsafe extern "sysv64" fn exchange(words: *mut u64) {
        let (t, other, v): (gpr, gpr, gpr);
        mov(t, grid.thread);
        mov(qword[words + t * 8], 1);
        grid.sync();
        mov(other, 1);
        sub(other, t);
        mov(v, [words + other * 8]);
        mov([words + t * 8 + 16], v);
    }

    /// OF after `rcl` of 32 bits of 0 by `n`, below 100, over flags with CF 1 and OF 0.
    pub unsafe extern "sysv64" fn overflow_after_rcl(n: u64) -> u64 {
        let (x, c, of): (gpr, gpr, gpr);
        mov(x, 0);
        mov(of, 0);
        mov(c, n);
        cmp(c, 100);
        rcl(x.r32, c.r8);
        seto(of.r8);
        ret(of);
    }
}

#[cfg(test)]
mod tests {
    use super::kernels::{exchange, get, overflow_after_rcl, put, seven};
    use kernite_cpu::{Grid, launch};
    use std::error::Error;
    use std::path::PathBuf;
    use std::process::Command;

    type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

    const CASE: &str = "VALGRIND_CASE";

    /// Valgrind: `$VALGRIND`, or `valgrind` on the path; or `None`, said.
    fn valgrind() -> Option<PathBuf> {
        let found = std::env::var_os("VALGRIND").map(PathBuf::from).or_else(|| {
            Command::new("valgrind")
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
                .then(|| "valgrind".into())
        });
        if found.is_none() {
            eprintln!("no Valgrind here: skipped; set VALGRIND to run it");
        }
        found
    }

    /// What Valgrind's `tool` says of `test` of this binary run again as `case`, and whether it found an error.
    fn under(valgrind: &PathBuf, tool: &str, test: &str, case: &str) -> Result<(bool, String)> {
        let out = Command::new(valgrind)
            // Without `--vex-guest-chase=no`, Valgrind's translator follows a call into a kernel, and may then say that
            // its load is at the call.
            .args([&format!("--tool={tool}"), "--error-exitcode=99", "--vgdb=no", "--vex-guest-chase=no"])
            .arg(std::env::current_exe()?)
            .args(["--exact", &format!("tests::{test}"), "--nocapture"])
            .env(CASE, case)
            // Where it is set, Valgrind asks that server for debug info, over the network.
            .env_remove("DEBUGINFOD_URLS")
            .output()?;
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        match out.status.code() {
            Some(0) => Ok((false, said)),
            Some(99) => Ok((true, said)),
            _ => Err(format!("{tool} on {case}: {}\n{said}", out.status).into()),
        }
    }

    /// Whether `said` has an error `what` whose frame #0 is `kernel`.
    fn at(said: &str, what: &str, kernel: &str) -> bool {
        let frame = format!(": valgrind::kernels::{kernel} ");
        // The rest of an error's first line, which may say an address, then its frames.
        let first =
            |error: &str| error.lines().skip(1).find(|l| l.contains(" at 0x")).is_some_and(|l| l.contains(&frame));
        said.split(what).skip(1).any(first)
    }

    #[test]
    fn memcheck_reports_each_bad_access_of_a_kernel() -> Result {
        let written = vec![7u64; 4];
        if let Ok(case) = std::env::var(CASE) {
            let mut v = written;
            let block = vec![7u64; 4];
            let freed = block.as_ptr();
            drop(block);
            let never: Vec<u64> = Vec::with_capacity(4);
            // SAFETY: each case but `within` reaches memory that is no live block's, or never written, which memcheck
            // is to report: the process does nothing else after.
            unsafe {
                match case.as_str() {
                    "past" => put(v.as_mut_ptr(), 4, 1),
                    "freed" => assert!(get(freed, 0) < u64::MAX),
                    "unwritten" => assert!(seven(never.as_ptr()) < 2),
                    _ => {
                        put(v.as_mut_ptr(), 3, 1);
                        assert_eq!((get(v.as_ptr(), 3), seven(v.as_ptr())), (1, 1));
                    }
                }
            }
            return Ok(());
        }
        let Some(valgrind) = valgrind() else { return Ok(()) };
        let test = "memcheck_reports_each_bad_access_of_a_kernel";
        let cases = [
            ("past", "Invalid write of size 8", "put"),
            ("freed", "Invalid read of size 8", "get"),
            ("unwritten", "Conditional jump or move depends on uninitialised value(s)", "seven"),
        ];
        for (case, what, kernel) in cases {
            let (found, said) = under(&valgrind, "memcheck", test, case)?;
            assert!(found && at(&said, what, kernel), "{case}:\n{said}");
        }
        let (found, said) = under(&valgrind, "memcheck", test, "within")?;
        assert!(!found && said.contains("ERROR SUMMARY: 0 errors"), "within:\n{said}");
        Ok(())
    }

    /// A grid of two threads that store at one word, or each at its own; or, `between` two launches, the caller writes
    /// the words and each thread of the second loads its own; or, `synced`, each loads the other's past `grid.sync()`.
    /// Neither helgrind nor DRD sees the atomics that kernite-cpu's threads wait by, so each reports accesses of
    /// `launch` itself whatever the kernel does, a kernel's load of what another thread wrote before its launch, and
    /// one of what another stored before a `grid.sync()`.
    #[test]
    fn helgrind_and_drd_report_two_threads_that_write_one_word() -> Result {
        if let Ok(case) = std::env::var(CASE) {
            if case == "synced" {
                let mut words = vec![0u64; 4];
                // SAFETY: each thread stores at its own words, and loads the other's once both have stored theirs.
                unsafe { exchange(Grid::new(1, 2), words.as_mut_ptr())? };
                assert_eq!(words, [1; 4]);
                return Ok(());
            }
            let mut words = vec![0u64; 2];
            let at = words.as_mut_ptr() as usize;
            let together = case == "together";
            launch(Grid::new(1, 2), |place| {
                let t = place.tid()[0] as u64;
                let i = if together { 0 } else { t };
                // SAFETY: `words` has the two words, and each thread stores at its own, but in `together`, whose race
                // the tools are to report.
                unsafe { put(at as *mut u64, i, t) }
            })?;
            if case == "between" {
                // The first launch's threads are done, and the second's have not started.
                words.iter_mut().for_each(|word| *word += 1);
                let at = words.as_ptr() as usize;
                launch(Grid::new(1, 2), |place| {
                    // SAFETY: no thread stores at `words` while the launch's threads load.
                    assert!(unsafe { get(at as *const u64, place.tid()[0] as u64) } > 0);
                })?;
            }
            return Ok(());
        }
        let Some(valgrind) = valgrind() else { return Ok(()) };
        let test = "helgrind_and_drd_report_two_threads_that_write_one_word";
        let tools = [
            ("helgrind", "Possible data race during write of size 8", "Possible data race during read of size 8"),
            ("drd", "Conflicting store", "Conflicting load"),
        ];
        for (tool, store, load) in tools {
            let (found, said) = under(&valgrind, tool, test, "together")?;
            assert!(found && at(&said, store, "put"), "{tool}:\n{said}");
            let (found, said) = under(&valgrind, tool, test, "apart")?;
            assert!(!said.contains("valgrind::kernels::"), "{tool}:\n{said}");
            assert!(found && said.contains("kernite_cpu::launch"), "{tool}:\n{said}");
            let (_, said) = under(&valgrind, tool, test, "between")?;
            assert!(at(&said, load, "get"), "{tool}:\n{said}");
            let (_, said) = under(&valgrind, tool, test, "synced")?;
            assert!(at(&said, load, "__kernite_exchange_I0"), "{tool}:\n{said}");
        }
        Ok(())
    }

    /// A CPU keeps OF at an `rcl` by a count that cuts to 0, which Valgrind 3.26.0 changes.
    #[test]
    fn valgrind_changes_of_where_a_count_of_rcl_cuts_to_0() -> Result {
        // SAFETY: the kernel reaches no memory.
        let of = unsafe { overflow_after_rcl(32) };
        if std::env::var_os(CASE).is_some() {
            eprintln!("OF {of}");
            return Ok(());
        }
        assert_eq!(of, 0);
        let Some(valgrind) = valgrind() else { return Ok(()) };
        let (_, said) = under(&valgrind, "memcheck", "valgrind_changes_of_where_a_count_of_rcl_cuts_to_0", "rcl")?;
        assert!(said.contains("OF 1"), "{said}");
        Ok(())
    }
}
