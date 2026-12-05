//! A build that asks for ThreadSanitizer, `KERNITE_SANITIZE=thread`, linked with LLVM's runtime, reports two threads
//! that reach one word, one writing it, with nothing that orders them, both accesses with their kernel in frame #0; and
//! nothing of threads that write their own parts, count by locked instructions, hand over by one, wait at
//! `grid.sync()`, run one launch after another, or run the calls of a graph one after another.

#![deny(warnings)]

#[kernite_macros::kernels]
pub mod kernels {
    pub static WORDS: global<[u64; 2]>;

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

    /// Stores `x` at `xs[0]`, which is proven, and does nothing to a slice of none.
    pub extern "sysv64" fn safe_put(xs: &mut [u64], x: u64) {
        cmp(xs.len, 0);
        je(none);
        mov([xs], x);
        label(none);
    }

    /// Stores `x` at the first of the module's two words.
    pub unsafe extern "sysv64" fn put_static(x: u64) {
        mov([WORDS], x);
    }

    /// The first of the module's two words.
    pub unsafe extern "sysv64" fn get_static() -> u64 {
        let x: gpr;
        mov(x, [WORDS]);
        ret(x);
    }

    /// Stores the low 4 bytes of `x` at the 4 bytes `i` of those at `p`.
    pub unsafe extern "sysv64" fn put32(p: *mut u32, i: u64, x: u64) {
        mov([p + i * 4], x.r32);
    }

    /// The 4 bytes `i` of those at `p`.
    pub unsafe extern "sysv64" fn get32(p: *const u32, i: u64) -> u64 {
        let x: gpr;
        mov(x.r32, [p + i * 4]);
        ret(x);
    }

    /// Stores `x` in each of the 4 words at `p`, by one store of 32 bytes.
    pub unsafe extern "sysv64" fn put256(p: *mut u64, x: u64) {
        let v: ymm;
        vmovq(v.xmm, x);
        vpbroadcastq(v, v.xmm);
        vmovdqu([p], v);
    }

    /// Stores the low 4 bytes of `x` at each of the 8 at `p` whose word of `m` has its high bit set, by one masked
    /// store.
    pub unsafe extern "sysv64" fn put_lanes(p: *mut u32, m: *const [u32; 8], x: u64) {
        let (mask, v): (ymm, ymm);
        vmovdqu(mask, [m]);
        vmovd(v.xmm, x.r32);
        vpbroadcastd(v, v.xmm);
        vpmaskmovd([p], mask, v);
    }

    /// The second lane of a gather of the 4 bytes `idx[j]` of those at `p`, for each `j` whose word of `m` has its high
    /// bit set.
    pub unsafe extern "sysv64" fn gather_lane(p: *const u32, idx: *const [u32; 4], m: *const [u32; 4]) -> u64 {
        let (index, mask, x): (ymm, ymm, ymm);
        let lane: gpr;
        vmovdqu(index.xmm, [idx]);
        vmovdqu(mask.xmm, [m]);
        vpxor(x.xmm, x.xmm, x.xmm);
        vpgatherdd(x.xmm, [p + index.xmm * 4], mask.xmm);
        vpextrd(lane.r32, x.xmm, 1);
        ret(lane);
    }

    /// Sets bit `i` of those at `p`.
    pub unsafe extern "sysv64" fn set_bit(p: *mut u64, i: u64) {
        bts(qword[p], i);
    }

    /// Adds 1 to `p[0]` by `lock.xadd`, `times` times.
    pub unsafe extern "sysv64" fn count(p: *mut u64, times: u64) {
        let one: gpr;
        label(again);
        mov(one, 1);
        lock.xadd([p], one);
        dec(times);
        jnz(again);
    }

    /// Adds 1 to `p[0]` by a loop of `lock.cmpxchg`, `times` times.
    pub unsafe extern "sysv64" fn count_by_cmpxchg(p: *mut u64, times: u64) {
        let (old, new): (gpr, gpr);
        mov(old, [p]);
        label(again);
        mov(new, old);
        inc(new);
        lock.cmpxchg([p], new, old);
        jne(again);
        dec(times);
        jnz(again);
    }

    /// Adds 1 to each of the two words at `p`, which is a multiple of 16, as one step, `times` times, by
    /// `lock.cmpxchg16b`.
    pub unsafe extern "sysv64" fn count_both(p: *mut u64, times: u64) {
        let (old_hi, old_lo, new_hi, new_lo): (gpr, gpr, gpr, gpr);
        mov(old_lo, [p]);
        mov(old_hi, [p + 8]);
        label(again);
        lea(new_lo, [old_lo + 1]);
        lea(new_hi, [old_hi + 1]);
        lock.cmpxchg16b([p], new_hi, new_lo, old_hi, old_lo);
        jne(again);
        dec(times);
        jnz(again);
    }

    /// Stores 7 at `word`, then adds 1 to `flag` by `lock.inc`.
    pub unsafe extern "sysv64" fn publish(word: *mut u64, flag: *mut u64) {
        mov(qword[word], 7);
        lock.inc(qword[flag]);
    }

    /// Waits, by loads alone, for `flag` to be other than 0, then gives what `word` holds.
    pub unsafe extern "sysv64" fn wait_then_get(word: *const u64, flag: *const u64) -> u64 {
        let x: gpr;
        label(again);
        cmp(qword[flag], 0);
        je(again);
        mov(x, [word]);
        ret(x);
    }

    /// The 4 bytes at `p + 2`, which are at no multiple of 4.
    pub unsafe extern "sysv64" fn get_askew(p: *const u8) -> u64 {
        let x: gpr;
        mov(x.r32, [p + 2]);
        ret(x);
    }

    /// Stores 1 at the thread's word of two, then, past `grid.sync()`, copies the other thread's to its word of two
    /// more, `rounds` times.
    #[cooperative]
    pub unsafe extern "sysv64" fn exchange(words: *mut u64, rounds: u64) {
        let (t, other, v): (gpr, gpr, gpr);
        mov(t, grid.thread);
        mov(other, 1);
        sub(other, t);
        label(again);
        mov(qword[words + t * 8], 1);
        grid.sync();
        mov(v, [words + other * 8]);
        mov([words + t * 8 + 16], v);
        grid.sync();
        dec(rounds);
        jnz(again);
    }

    /// Waits at `grid.sync()`, then stores 1 at the thread's word of two and copies the other thread's, which nothing
    /// orders, to its word of two more.
    #[cooperative]
    pub unsafe extern "sysv64" fn late(words: *mut u64) {
        let (t, other, v): (gpr, gpr, gpr);
        mov(t, grid.thread);
        mov(other, 1);
        sub(other, t);
        grid.sync();
        mov(qword[words + t * 8], 1);
        mov(v, [words + other * 8]);
        mov([words + t * 8 + 16], v);
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::hint::spin_loop;
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering::Acquire, Ordering::Release};

    use kernite_cpu::{Grid, Items, Rows, cpus, launch};
    use kernite_graph::{Cpu, Graph};

    use super::kernels::*;

    type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

    /// Whether the build asks for ThreadSanitizer.
    fn asked() -> bool {
        option_env!("KERNITE_SANITIZE") == Some("thread")
    }

    #[test]
    fn each_access_of_memory_is_told_of_where_the_build_asks() {
        for (name, listing) in LISTINGS {
            assert_eq!(listing.contains("call __tsan_"), asked(), "{name}: {listing}");
            let atomic = ["count", "count_by_cmpxchg", "count_both", "publish", "exchange", "late"].contains(name);
            assert_eq!(listing.contains("call __tsan_atomic64_fetch_add"), asked() && atomic, "{name}: {listing}");
            // The value that each fetch and add of the runtime's adds, in `rsi`, is 0 by the kernel's own line since
            // the call before it, which may have changed it, the other word's of 16 bytes too.
            let calls: Vec<&str> = listing.split("call __tsan_atomic64_fetch_add").collect();
            for before in &calls[..calls.len() - 1] {
                let since = before.rsplit("call ").next().unwrap_or(before);
                assert!(since.contains("xor esi, esi"), "{name}: {listing}");
            }
        }
    }

    /// What names the race a run makes, in a process of its own.
    const CASE: &str = "KERNITE_TSAN_CASE";

    /// Each race: what names it, and the two accesses, each its kind and size and the symbol of its kernel. A load of 8
    /// bytes or fewer at a multiple of them is atomic, as x86 makes it.
    const RACES: [(&str, [(&str, &str); 2]); 11] = [
        ("write", [("write of size 8", "put"), ("write of size 8", "put")]),
        ("read", [("write of size 8", "put"), ("atomic read of size 8", "get")]),
        ("slice", [("write of size 8", "__kernite_safe_put_I0"), ("write of size 8", "__kernite_safe_put_I0")]),
        ("static", [("write of size 8", "put_static"), ("atomic read of size 8", "get_static")]),
        ("late", [("write of size 8", "__kernite_late_I0"), ("atomic read of size 8", "__kernite_late_I0")]),
        ("flag", [("write of size 8", "put"), ("atomic read of size 8", "wait_then_get")]),
        ("askew", [("atomic write of size 8", "count"), ("read of size 4", "get_askew")]),
        // Of a store of 32 bytes, its upper 16.
        ("upper", [("write of size 8", "put256"), ("atomic read of size 8", "get")]),
        // One lane of a masked store, and of a gather.
        ("masked", [("write of size 4", "put_lanes"), ("atomic read of size 4", "get32")]),
        ("gathered", [("write of size 4", "put32"), ("read of size 4", "gather_lane")]),
        // The word, 3 past the address, that a bit at a register's offset is in.
        ("bit", [("write of size 8", "set_bit"), ("atomic read of size 8", "get")]),
    ];

    /// Runs `access` of thread `t` of a launch of two: thread 1 once thread 0 has run its own, which `done` says, an
    /// atomic of Rust's, of which the runtime is told nothing. So it sees nothing that orders the two accesses, and
    /// they are not made at one instant, when it may miss them: it looks for the other's and records its own with no
    /// lock between.
    fn in_turn(t: usize, done: &AtomicBool, access: impl FnOnce()) {
        if t == 0 {
            access();
            done.store(true, Release);
        } else {
            while !done.load(Acquire) {
                spin_loop();
            }
            access();
        }
    }

    /// Runs two threads that reach one word as `case` names, which nothing orders.
    fn race(case: &str) -> Result {
        let mut words = vec![0u64; 4];
        let at = words.as_mut_ptr() as usize;
        if case == "late" {
            // SAFETY: none: each thread loads what the other stores, on purpose, for the runtime to say so.
            unsafe { late(Grid::new(1, 2), words.as_mut_ptr())? };
            return Ok(());
        }
        let done = AtomicBool::new(false);
        launch(Grid::new(1, 2), |place| {
            let (t, p) = (place.tid()[0] as u64, at as *mut u64);
            // SAFETY: none: the threads reach one word, with nothing that orders them for the runtime, on purpose for
            // it to say so. It is a word of `words`, or of the module's.
            in_turn(place.tid()[0], &done, || unsafe {
                match (case, t) {
                    ("write", _) => put(p, 0, t),
                    ("read", 0) => put(p, 0, 1),
                    ("read", _) => assert!(get(p, 0) < 2),
                    ("slice", _) => safe_put(std::slice::from_raw_parts_mut(p, 1), t),
                    ("static", 0) => put_static(1),
                    ("static", _) => assert!(get_static() < 2),
                    // A flag written by `mov`, which no atomic is.
                    ("flag", 0) => put(p, 1, 1),
                    ("flag", _) => assert!(wait_then_get(p, p.add(1)) == 0),
                    ("askew", 0) => count(p, 1),
                    ("askew", _) => assert!(get_askew(p.cast()) < 1 << 32),
                    ("upper", 0) => put256(p, 1),
                    ("upper", _) => assert!(get(p, 3) < 2),
                    ("masked", 0) => put_lanes(p.cast(), &[0, 0, !0, 0, 0, 0, 0, 0], 1),
                    ("masked", _) => assert!(get32(p.cast(), 2) < 2),
                    ("gathered", 0) => put32(p.cast(), 5, 1),
                    ("gathered", _) => assert!(gather_lane(p.cast(), &[0, 5, 0, 0], &[0, !0, 0, 0]) < 2),
                    ("bit", 0) => set_bit(p, 64 * 3 + 5),
                    ("bit", _) => assert!(get(p, 3) == 0 || get(p, 3) == 32),
                    _ => panic!("no case {case}"),
                }
            })
        })?;
        Ok(())
    }

    /// The accesses `said` names, in order: each its kind and size, as `write of size 8`, and the kernel of its frame
    /// #0, or the whole frame where it is none's.
    fn accesses(said: &str) -> Vec<(String, &str)> {
        let lines: Vec<&str> = said.lines().map(str::trim_start).collect();
        let mut found: Vec<(String, &str)> = lines
            .windows(2)
            .filter_map(|two| {
                let access = two[0].strip_prefix("Previous ").unwrap_or(two[0]).to_lowercase();
                let access = access.split(" at ").next()?;
                let kind = access.strip_prefix("atomic ").unwrap_or(access);
                (kind.starts_with("write of size") || kind.starts_with("read of size")).then_some(())?;
                let kernel = two[1].strip_prefix("#0 tsan::kernels::").and_then(|of| of.split(' ').next());
                Some((access.to_string(), kernel.unwrap_or(two[1])))
            })
            .collect();
        found.sort_unstable();
        found
    }

    #[test]
    fn two_threads_that_nothing_orders_are_reported_at_their_kernels() -> Result {
        if !asked() {
            return Ok(());
        }
        if let Ok(case) = std::env::var(CASE) {
            return race(&case);
        }
        for (case, accessed) in RACES {
            let out = run("two_threads_that_nothing_orders_are_reported_at_their_kernels", case)?;
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success() && said.contains("WARNING: ThreadSanitizer: data race"), "{case}: {said}");
            let mut expected: Vec<(String, &str)> = accessed.map(|(access, kernel)| (access.into(), kernel)).into();
            expected.sort_unstable();
            assert_eq!(accesses(&said), expected, "{case}: {said}");
        }
        Ok(())
    }

    /// Runs `test` of this binary again as `case`, which stops at the first report.
    fn run(test: &str, case: &str) -> Result<std::process::Output> {
        Ok(Command::new(std::env::current_exe()?)
            .args(["--exact", &format!("tests::{test}"), "--test-threads=1", "--nocapture"])
            .env(CASE, case)
            .env("TSAN_OPTIONS", "ignore_interceptors_accesses=1 halt_on_error=1")
            // Where it is set, the symbolizer asks that server for each library's debug info, over the network.
            .env_remove("DEBUGINFOD_URLS")
            .output()?)
    }

    /// What orders threads: none of it is reported, in a process whose runtime would stop it at the first report.
    #[test]
    fn what_is_ordered_is_not_reported() -> Result {
        if asked() && std::env::var_os(CASE).is_none() {
            let out = run("what_is_ordered_is_not_reported", "ordered")?;
            let said = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success() && !said.contains("ThreadSanitizer"), "{said}");
            return Ok(());
        }
        own_parts()?;
        own_lanes()?;
        counts()?;
        hands_over()?;
        syncs()?;
        launches()?;
        graph()
    }

    /// Threads that write each its own lanes of one 32 bytes, by masked stores.
    fn own_lanes() -> Result {
        let mut words = [0u32; 8];
        let at = words.as_mut_ptr() as usize;
        launch(Grid::new(1, 2), |place| {
            let t = place.tid()[0];
            let mine = std::array::from_fn(|i| if i % 2 == t { !0 } else { 0 });
            // SAFETY: each thread stores at the lanes that are its own.
            unsafe { put_lanes(at as *mut u32, &mine, t as u64 + 1) }
        })?;
        assert_eq!(words, [1, 2, 1, 2, 1, 2, 1, 2]);
        Ok(())
    }

    /// Threads that write each its own part: by its place, by items of a slice, and of the module's by the one thread.
    fn own_parts() -> Result {
        let mut words = vec![0u64; 2];
        let at = words.as_mut_ptr() as usize;
        // SAFETY: each thread stores at its own word, and thread 0 alone at the module's.
        launch(Grid::new(1, 2), |place| unsafe {
            put(at as *mut u64, place.tid()[0] as u64, 1);
            if place.tid()[0] == 0 {
                put_static(5);
            }
        })?;
        // SAFETY: the launch has ended.
        assert_eq!((words, unsafe { get_static() }), (vec![1, 1], 5));
        let mut items = vec![0u64; 64];
        let parts = Items::new(64, Rows::new(&mut items, 1).by_rows(1));
        launch(Grid::new(1, 2), |_| {
            for (i, mut part) in &parts {
                safe_put(part.row_mut(i).unwrap_or_default(), i as u64);
            }
        })?;
        assert_eq!(items, (0..64).collect::<Vec<_>>());
        Ok(())
    }

    /// Two words at a multiple of 16, as `lock.cmpxchg16b` takes them.
    #[repr(align(16))]
    struct Pair([u64; 2]);

    /// Threads that count by locked instructions, which are atomics: of 8 bytes, and of 16, which keep what they hold.
    fn counts() -> Result {
        let mut pair = Pair([0, 0]);
        let at = pair.0.as_mut_ptr() as usize;
        // SAFETY: the words are reached by `lock.cmpxchg16b` alone while the launch runs.
        launch(Grid::new(1, 2), |_| unsafe { count_both(at as *mut u64, 100) })?;
        assert_eq!(pair.0, [200, 200]);
        let mut word = 0u64;
        let at = &raw mut word as usize;
        // SAFETY: the word is reached by locked instructions alone while the launch runs.
        launch(Grid::new(1, 2), |_| unsafe {
            count(at as *mut u64, 100);
            count_by_cmpxchg(at as *mut u64, 100);
        })?;
        assert_eq!(word, 400);
        Ok(())
    }

    /// A thread that publishes a word by `lock.inc` of a flag, and one that waits for it by loads and reads it.
    fn hands_over() -> Result {
        let mut words = vec![0u64; 2];
        let at = words.as_mut_ptr() as usize;
        launch(Grid::new(1, 2), |place| {
            let (word, flag) = (at as *mut u64, (at as *mut u64).wrapping_add(1));
            // SAFETY: the word is read once the flag says that it is written.
            unsafe {
                match place.tid()[0] {
                    0 => publish(word, flag),
                    _ => assert_eq!(wait_then_get(word, flag), 7),
                }
            }
        })?;
        assert_eq!(words, [7, 1]);
        Ok(())
    }

    /// Threads that read after `grid.sync()` what each wrote before it, over and over.
    fn syncs() -> Result {
        let mut words = vec![0u64; 4];
        // SAFETY: each thread stores at its own words, and loads the other's once both have stored theirs.
        unsafe { exchange(Grid::new(1, 2), words.as_mut_ptr(), 100)? };
        assert_eq!(words, [1; 4]);
        Ok(())
    }

    /// The caller's writes, read by a launch's threads; theirs, by the next's, each the other's; and by the caller.
    fn launches() -> Result {
        let mut words = vec![0u64; 2];
        let at = words.as_mut_ptr() as usize;
        // SAFETY: the caller stores while no launch runs, and each thread of a launch reaches one word that no other
        // does.
        unsafe {
            put(at as *mut u64, 0, 3);
            put(at as *mut u64, 1, 4);
            for round in 0..4 {
                launch(Grid::new(1, 2), |place| {
                    let i = (place.tid()[0] as u64 + round) % 2;
                    let x = get(at as *const u64, i);
                    put(at as *mut u64, i, x + 1);
                })?;
            }
            assert_eq!((get(at as *const u64, 0), get(at as *const u64, 1)), (7, 8));
        }
        Ok(())
    }

    /// The calls of a graph at two places, each after the one that writes what it reads, and the host after the run.
    fn graph() -> Result {
        let cpus = cpus()?;
        let mut g = Graph::new();
        let first = g.cpu(Cpu::on(&cpus[..1])?);
        let second = g.cpu(Cpu::on(&cpus[cpus.len().min(2) - 1..][..1])?);
        let mut x = g.memory(vec![0u64; 1])?;
        let mut y = g.memory(vec![0u64; 1])?;
        // SAFETY: each call's kernels reach the words it is given alone.
        first.call(&mut g, x.part_mut(..), |x| unsafe { put(x.as_mut_ptr(), 0, get(x.as_ptr(), 0) + 1) });
        second.call(&mut g, (x.part(..), y.part_mut(..)), |(x, y)| unsafe {
            put(y.as_mut_ptr(), 0, get(x.as_ptr(), 0) + 10);
        });
        first.call(&mut g, (y.part(..), x.part_mut(..)), |(y, x)| unsafe {
            put(x.as_mut_ptr(), 0, get(y.as_ptr(), 0) + 100);
        });
        for round in 1..=3 {
            g.run()?;
            // SAFETY: the run has ended.
            let (x, y) = unsafe { (get(x.host(&g)?.as_ptr(), 0), get(y.host(&g)?.as_ptr(), 0)) };
            assert_eq!((x, y), (111 * round, 111 * round - 100));
        }
        Ok(())
    }
}
