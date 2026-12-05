//! What an x86 kernel's memory moves, which its listing's header says: for each load and store, the bytes it reaches
//! each time round each loop it is in, how far they move, whether it crosses a line of 64 bytes and how much of the
//! lines it uses; and for each pointer, whether any byte of it is read twice. The kernels here are `unsafe fn`s, but
//! where a test says: the report is the same for each kernel, as what it counts needs no length.

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// The first line of a report.
const HEAD: &str = "A thread moves, in lines of 64 bytes:";

/// Kernel `k`, an `unsafe fn`, of parameters `params` and body `lines`, one to a line.
fn kernel(params: &str, lines: &[&str]) -> String {
    let body: String = lines.iter().map(|l| format!("    {l}\n")).collect();
    format!("pub unsafe extern \"sysv64\" fn k({params}) {{\n{body}}}\n")
}

/// The lines of the header of the kernel `k` of `src` that say what its memory moves, each without its `#` and indent.
fn report(src: &str) -> Result<Vec<String>> {
    let listing = kernite::x86_str(src, "k")?.to_string();
    let from = |l: &&str| !l.starts_with("# A thread moves") && !l.starts_with("# kernite does not follow");
    let lines = listing.lines().skip_while(from).take_while(|l| !l.starts_with("# frame:"));
    Ok(lines.map(|l| l.trim_start_matches('#').trim_start().to_string()).collect())
}

/// The lines of the report of the kernel `k` of `src` after its first: one to an access, and then those that say of a
/// pointer how many times a byte is read.
fn lines(src: &str) -> Result<Vec<String>> {
    let mut report = report(src)?;
    assert_eq!(report.first().map(String::as_str), Some(HEAD), "{report:#?}");
    report.remove(0);
    Ok(report)
}

/// The lines of the kernel of `params` and `body`.
fn of(params: &str, body: &[&str]) -> Result<Vec<String>> {
    lines(&kernel(params, body))
}

/// A pointer's line that says how many times at most a byte of it is read.
fn read(q: &str, times: &str) -> String {
    format!("{q}: each byte is read at most {times}")
}

/// A pointer's line that says why kernite cannot tell how many times a byte of it is read.
fn untold(q: &str, why: &str) -> String {
    format!("{q}: not told how many times a byte is read, as {why}")
}

/// A loop that reads 32 bytes of `q` and 4 of `s` each time round, as inkling-rs's `dot_nv4_avx2` does: each moves on
/// as far as it reads, so that every byte of each line is used, once.
#[test]
fn a_line_of_a_loop_says_the_bytes_it_reaches_each_time_round_and_how_far_on() -> Result {
    let body = [
        "let (i, j): (gpr, gpr);",
        "zero(i);",
        "zero(j);",
        "let (a, b): (ymm, xmm);",
        "label(top);",
        "vmovups(a, [q + i]);",
        "vmovd(b, [s + j]);",
        "add(i, 32);",
        "add(j, 4);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(
        of("q: *const u8, s: *const u8, n: usize", &body)?,
        [
            "q: vmovups a, [q + i]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used"
                .to_string(),
            "s: vmovd b, [s + j]: 4 bytes each time round, 4 on, may cross a line, every byte of each line used"
                .to_string(),
            read("q", "once"),
            read("s", "once"),
        ]
    );
    Ok(())
}

/// A loop that reads 4 bytes 64 apart uses a sixteenth of each line, and one that reads the same 32 bytes each time
/// round reads each of them again and again: a store uses lines as a load does, and moves back too.
#[test]
fn a_line_of_a_loop_says_how_much_of_each_line_it_uses() -> Result {
    let apart = ["let v: gpr;", "label(top);", "mov(v.r32, [q]);", "add(q, 64);", "dec(n);", "jnz(top);"];
    assert_eq!(
        of("q: *const f32, n: usize", &apart)?,
        ["q: mov v, [q]: 4 bytes each time round, 64 on, a sixteenth of each line used".to_string(), read("q", "once")]
    );
    let same = ["let v: ymm;", "label(top);", "vmovups(v, [q]);", "dec(n);", "jnz(top);"];
    assert_eq!(
        of("q: *const f32, n: usize", &same)?,
        [
            "q: vmovups v, [q]: 32 bytes, the same each time round, may cross a line".to_string(),
            untold("q", "a loop reads it again each time round"),
        ]
    );
    // A thirty-second of each line, 3 quarters of it, and 1 of every 6 bytes of lines that a step of 24 passes.
    let cases = [
        ("mov(word[q], 0);", 64, "q: mov [q], 0: 2 bytes each time round, 64 back, a thirty-second of each line used"),
        (
            "mov(dword[q + 8], 0);",
            24,
            "q: mov [q + 8], 0: 4 bytes each time round, 24 back, may cross a line, \
          1 of every 6 bytes of its lines used",
        ),
    ];
    for (store, step, want) in cases {
        let sub = format!("sub(q, {step});");
        let body = ["label(top);", store, sub.as_str(), "dec(n);", "jnz(top);"];
        assert_eq!(of("q: *mut u16, n: usize", &body)?, [want], "{store}");
    }
    // Loads that move alike use their lines together.
    let parts = [
        "let (a, b, c): (gpr, gpr, gpr);",
        "label(top);",
        "mov(a, [q]);",
        "mov(b, [q + 8]);",
        "mov(c, [q + 16]);",
        "add(q, 32);",
        "dec(n);",
        "jnz(top);",
    ];
    let used = |load: &str| format!("q: {load}: 8 bytes each time round, 32 on, 3 quarters of each line used");
    assert_eq!(
        of("q: *const u64, n: usize", &parts)?,
        [used("mov a, [q]"), used("mov b, [q + 8]"), used("mov c, [q + 16]"), read("q", "once")]
    );
    Ok(())
}

/// A loop in a loop, as matmul's `sgemm` has: what each load reaches each time round the inner loop, and how far it
/// moves round the outer one. A third loop says "round the next", and one whose address does not move round an outer
/// loop says the same.
#[test]
fn a_line_says_what_each_loop_around_it_moves_it_by() -> Result {
    let nested = [
        "let (row, j, k): (gpr, gpr, gpr);",
        "let v: ymm;",
        "mov(row, a);",
        "label(rows);",
        "mov(j, row);",
        "mov(k, m);",
        "label(cols);",
        "vmovups(v, [j]);",
        "add(j, 32);",
        "dec(k);",
        "jnz(cols);",
        "add(row, 4096);",
        "dec(n);",
        "jnz(rows);",
    ];
    assert_eq!(
        of("a: *const f32, n: usize, m: usize", &nested)?,
        [
            "a: vmovups v, [j]: 32 bytes each time round, 32 on, 4096 on round the loop around it, may cross a line, \
             every byte of each line used"
                .to_string(),
            untold("a", "it is read in a loop in a loop, which kernite does not count"),
        ]
    );
    let three = [
        "let (x, y, z, i, j, k): (gpr, gpr, gpr, gpr, gpr, gpr);",
        "let v: gpr;",
        "mov(x, a);",
        "mov(i, n);",
        "label(l1);",
        "mov(y, x);",
        "mov(j, n);",
        "label(l2);",
        "mov(z, y);",
        "mov(k, n);",
        "label(l3);",
        "mov(v.r32, [z]);",
        "add(z, 4);",
        "dec(k);",
        "jnz(l3);",
        "add(y, 64);",
        "dec(j);",
        "jnz(l2);",
        "dec(i);",
        "jnz(l1);",
    ];
    assert_eq!(
        of("a: *const f32, n: usize", &three)?,
        [
            "a: mov v, [z]: 4 bytes each time round, 4 on, 64 on round the loop around it, the same round the next, \
             every byte of each line used"
                .to_string(),
            untold("a", "a loop reads it again each time round"),
        ]
    );
    Ok(())
}

/// A step that a register holds, the same each time round, is said by its name, and a pointer that it moves is not told
/// how many times a byte is read, as the step is not known.
#[test]
fn a_step_known_only_when_the_kernel_runs_is_said_by_its_name() -> Result {
    let body = ["let v: gpr;", "label(top);", "mov(v.r32, [q]);", "lea(q, [q + ld * 4]);", "dec(n);", "jnz(top);"];
    assert_eq!(
        of("q: *const f32, ld: usize, n: usize", &body)?,
        [
            "q: mov v, [q]: 4 bytes each time round, `4 * ld` bytes on".to_string(),
            untold("q", "it moves by a step kernite does not know"),
        ]
    );
    Ok(())
}

/// A table's lookup, at an address worked out from a loaded value, and a loop whose step changes each time round: each
/// says that it is not followed, and why, and the rest are counted.
#[test]
fn a_load_that_kernite_cannot_follow_says_so_and_why() -> Result {
    let lookup = [
        "let (i, b, v): (gpr, gpr, gpr);",
        "zero(i);",
        "label(top);",
        "movzx(b.r32, byte[k + i]);",
        "mov(v.r32, [t + b * 4]);",
        "inc(i);",
        "cmp(i, n);",
        "jb(top);",
    ];
    assert_eq!(
        of("t: *const u32, k: *const u8, n: usize", &lookup)?,
        [
            "k: movzx b, [k + i]: 1 byte each time round, 1 on, every byte of each line used".to_string(),
            "t: mov v, [t + b * 4]: 4 bytes each time round, at an address not followed, as `b` is a value loaded \
             from memory"
                .to_string(),
            untold("t", "a load of it is not followed"),
            read("k", "once"),
        ]
    );
    let growing = [
        "let (i, step, v): (gpr, gpr, gpr);",
        "zero(i);",
        "mov(step, 4);",
        "label(top);",
        "mov(v.r32, [q + i]);",
        "add(i, step);",
        "add(step, 4);",
        "dec(n);",
        "jnz(top);",
    ];
    let not = |why: &str| format!("q: mov v, [q + i]: 4 bytes each time round, at an address not followed, as {why}");
    assert_eq!(
        of("q: *const f32, n: usize", &growing)?,
        [
            not("`i` is a number that does not change by one step each time round a loop"),
            untold("q", "a load of it is not followed"),
        ]
    );
    // What a thread's way into a place, an operation kernite does not follow and a loop left behind give, each by its
    // reason.
    let way = [
        "let (i, v): (gpr, gpr);",
        "label(top);",
        "zero(i);",
        "test(n, n);",
        "jz(on);",
        "mov(i, 4);",
        "label(on);",
        "mov(v.r32, [q + i]);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(
        of("q: *const f32, n: usize", &way)?.first(),
        Some(&not("`i` is a number that depends on the way a thread came"))
    );
    let shifted = [
        "let (i, v): (gpr, gpr);",
        "label(top);",
        "mov(i, n);",
        "shr(i, 3);",
        "mov(v.r32, [q + i]);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(of("q: *const f32, n: usize", &shifted)?.first(), Some(&not("`i` is what `shr` works out")));
    let after = [
        "let (p, v, k): (gpr, gpr, gpr);",
        "label(rows);",
        "mov(p, q);",
        "mov(k, m);",
        "label(cols);",
        "add(p, 4);",
        "dec(k);",
        "jnz(cols);",
        "mov(v.r32, [p]);",
        "dec(n);",
        "jnz(rows);",
    ];
    assert_eq!(
        of("q: *const f32, n: usize, m: usize", &after)?.first(),
        Some(
            &"q: mov v, [p]: 4 bytes each time round, at an address not followed, as it goes on from where a loop \
               inside left off"
                .to_string()
        )
    );
    Ok(())
}

/// A gather, whose addresses its vector says, and a call, which kernite does not follow, are not counted; a kernel that
/// a jump enters in the middle of a loop has no line but the one that says why.
#[test]
fn what_kernite_does_not_count_says_so() -> Result {
    let gather = [
        "let (v, m, o): (ymm, ymm, ymm);",
        "zero(v);",
        "zero(o);",
        "label(top);",
        "ones(m);",
        "vpgatherdd(v, [q + o * 4], m);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(
        of("q: *const u32, n: usize", &gather)?,
        [
            "q: vpgatherdd v, [q + o * 4], m: not counted, as a gather loads at the addresses its vector says, which \
             kernite does not follow"
                .to_string(),
            untold("q", "a load of it is not followed"),
        ]
    );
    let calls = [
        "let v: gpr;",
        "label(top);",
        "call(v, peek, (q));",
        "add(dword[c], 1);",
        "add(q, 4);",
        "dec(n);",
        "jnz(top);",
    ];
    let src = format!(
        "{}extern \"sysv64\" fn peek(x: usize) -> usize {{ ret(x); }}\n",
        kernel("q: *const u32, c: *mut u32, n: usize", &calls)
    );
    assert_eq!(
        lines(&src)?,
        [
            "q: call peek: not counted, as kernite does not follow a function a kernel calls".to_string(),
            "c: add [c], 1: 4 bytes, the same each time round".to_string(),
            untold("q", "kernite does not follow a function a kernel calls"),
            untold("c", "a loop reads it again each time round"),
        ]
    );
    // A bit at the offset in a register may lie anywhere; at one known now, it lies in the operand.
    let bits = ["let i: gpr;", "mov(i, 100);", "bts(dword[q], i.r32);", "bt(dword[q], 3);"];
    assert_eq!(
        of("q: *mut u32", &bits)?,
        [
            "q: bts [q], i: not counted, as it reaches the bit at the offset its register says, which may lie anywhere",
            "q: bt [q], 3: 4 bytes",
            "q: not told how many times a byte is read, as a load of it is not followed",
        ]
    );
    let middle = [
        "let v: gpr;",
        "test(n, n);",
        "jz(second);",
        "label(first);",
        "mov(v.r32, [q]);",
        "label(second);",
        "dec(n);",
        "jnz(first);",
    ];
    assert_eq!(
        report(&kernel("q: *const u32, n: usize", &middle))?,
        ["kernite does not follow a loop that a jump enters in its middle: what its memory moves is not counted"]
    );
    Ok(())
}

/// The loads and stores of an `unsafe` kernel of pointers are counted as a safe kernel's of slices are.
#[test]
fn an_unsafe_kernel_s_loads_are_counted_as_a_safe_one_s() -> Result {
    let body = [
        "let (i, e, v): (gpr, gpr, ymm);",
        "zero(i);",
        "label(top);",
        "lea(e, [i + 8]);",
        "cmp(e, LEN);",
        "ja(done);",
        "vmovups(v, [ys + i * 4]);",
        "vmovups([ys + i * 4], v);",
        "add(i, 8);",
        "jmp(top);",
        "label(done);",
    ];
    let with = |len: &str| body.map(|l| l.replace("LEN", len));
    let (safe, unsafe_) = (with("ys.len"), with("n"));
    let safe: Vec<&str> = safe.iter().map(String::as_str).collect();
    let unsafe_: Vec<&str> = unsafe_.iter().map(String::as_str).collect();
    let safe = format!("pub extern \"sysv64\" fn k(ys: &mut [f32]) {{\n{}\n}}\n", safe.join("\n"));
    let want = [
        "ys: vmovups v, [ys + i * 4]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used"
            .to_string(),
        "ys: vmovups [ys + i * 4], v: 32 bytes each time round, 32 on, may cross a line, every byte of each line used"
            .to_string(),
        read("ys", "once"),
    ];
    assert_eq!(lines(&safe)?, want);
    assert_eq!(of("ys: *mut f32, n: usize", &unsafe_)?, want);
    Ok(())
}

/// A load may cross a line where its pointer's alignment is not known, does not where its address is a multiple of its
/// size, as `vmovaps` faults otherwise, or a multiple known now, and crosses one as often as its address says it does.
#[test]
fn a_line_says_whether_a_load_may_cross_a_line_of_64_bytes() -> Result {
    let slots = ["let block: local<[u8; 256], 64>;", "let half: local<[u8; 256], 32>;"];
    let load = |lines_: &[&str]| -> Result<Vec<String>> {
        let mut body = slots.to_vec();
        body.extend(["let (i, v): (gpr, ymm);", "zero(i);"]);
        body.extend(lines_);
        of("q: *const f32, n: usize", &body)
    };
    let looped = |at: &str, step: u32| -> Result<String> {
        let (vmovups, add) = (format!("vmovups(v, [{at}]);"), format!("add(i, {step});"));
        let got = load(&["label(top);", &vmovups, &add, "dec(n);", "jnz(top);"])?;
        Ok(got.into_iter().next().unwrap_or_default())
    };
    let all = "every byte of each line used";
    let line = |at: &str, step: &str, crossing: &str, used: &str| {
        format!(
            "{}: vmovups v, [{at}]: 32 bytes each time round, {step}{crossing}, {used}",
            at.split(' ').next().unwrap_or_default()
        )
    };
    assert_eq!(looped("q + i", 32)?, line("q + i", "32 on", ", may cross a line", all));
    // Memory aligned to 32 starts a line or half way through one: a load at a multiple of 32 of it crosses none, and
    // one 16 past a multiple of 32 does each other time round.
    assert_eq!(looped("half + i", 32)?, line("half + i", "32 on", "", all));
    let other = ", crosses a line each other time round";
    assert_eq!(looped("half + i + 16", 32)?, line("half + i + 16", "32 on", other, all));
    assert_eq!(looped("block + i + 48", 32)?, line("block + i + 48", "32 on", other, all));
    let each = ", crosses a line each time round";
    assert_eq!(looped("block + i + 48", 64)?, line("block + i + 48", "64 on", each, "half of each line used"));
    let one = ", crosses a line one time round in 4";
    assert_eq!(looped("block + i + 48", 16)?, line("block + i + 48", "16 on", one, all));
    let some = ", crosses a line 3 times round in 8";
    assert_eq!(looped("block + i + 48", 8)?, line("block + i + 48", "8 on", some, all));
    // Outside a loop a load crosses a line or not; `vmovaps` crosses none.
    assert_eq!(
        load(&["vmovups(v, [block + 48]);", "vmovups(v, [block + 32]);", "vmovaps(v, [q]);"])?,
        [
            "block: vmovups v, [block + 48]: 32 bytes, crosses a line",
            "block: vmovups v, [block + 32]: 32 bytes",
            "q: vmovaps v, [q]: 32 bytes",
            "q: each byte is read at most once",
        ]
    );
    // A static is aligned as it says, and `lea` and a prefetch move nothing.
    let body = [
        "let (i, p): (gpr, gpr);",
        "let x: xmm;",
        "zero(i);",
        "lea(p, [TABLE]);",
        "prefetcht0([p + 128]);",
        "label(top);",
        "clflush([p + 64]);",
        "mov(dword[p + i], 0);",
        "vmovd(x, [TABLE + 4]);",
        "add(i, 4);",
        "cmp(i, n);",
        "jb(top);",
    ];
    let src = format!("{}static TABLE: global<[u32; 64], 64>;\n", kernel("n: usize", &body));
    assert_eq!(
        lines(&src)?,
        [
            "TABLE: mov [p + i], 0: 4 bytes each time round, 4 on, every byte of each line used",
            "TABLE: vmovd x, [TABLE + 4]: 4 bytes, the same each time round",
        ]
    );
    // Shared memory is aligned as it says too, a pointer's elements' where it says no more, and no line says how many
    // times a byte of it is read.
    let body = [
        "let tile: shared<[u8; 256], 64>;",
        "let rest: shared<[f32]>;",
        "let (i, v): (gpr, ymm);",
        "zero(i);",
        "label(top);",
        "vmovups(v, [tile + i + 48]);",
        "vmovups([rest + i], v);",
        "add(i, 64);",
        "cmp(i, n);",
        "jb(top);",
    ];
    assert_eq!(
        of("n: usize", &body)?,
        [
            "tile: vmovups v, [tile + i + 48]: 32 bytes each time round, 64 on, crosses a line each time round, \
             half of each line used",
            "rest: vmovups [rest + i], v: 32 bytes each time round, 64 on, may cross a line, half of each line used",
        ]
    );
    Ok(())
}

/// A load a jump may skip moves its bytes some times round: kernite says of it what holds each time it runs, and says
/// nothing of how much of its lines are used but where those that run each time round use them all.
#[test]
fn a_load_that_a_jump_may_skip_moves_its_bytes_some_times_round() -> Result {
    let body = [
        "let (i, x, y): (gpr, gpr, gpr);",
        "zero(i);",
        "label(top);",
        "mov(x.r32, [q + i]);",
        "test(x.r32, x.r32);",
        "jnz(skip);",
        "mov(y.r32, [s + i]);",
        "label(skip);",
        "mov(y.r32, [q + i + 4]);",
        "add(i, 8);",
        "cmp(i, n);",
        "jb(top);",
    ];
    assert_eq!(
        of("q: *const u8, s: *const u8, n: usize", &body)?,
        [
            "q: mov x, [q + i]: 4 bytes each time round, 8 on, may cross a line, every byte of each line used"
                .to_string(),
            "s: mov y, [s + i]: 4 bytes some times round, 8 on, may cross a line".to_string(),
            "q: mov y, [q + i + 4]: 4 bytes each time round, 8 on, may cross a line, every byte of each line used"
                .to_string(),
            read("q", "once"),
            read("s", "once"),
        ]
    );
    // The load that is skipped moves with the one that is not, so how much of the lines are used is not told.
    let mut half: Vec<&str> = body.to_vec();
    half.swap(6, 8);
    half[6] = "mov(y.r32, [q + i + 4]);";
    half[8] = "mov(y.r32, [s]);";
    assert_eq!(
        of("q: *const u32, s: *const u32, n: usize", &half)?,
        [
            "q: mov x, [q + i]: 4 bytes each time round, 8 on".to_string(),
            "q: mov y, [q + i + 4]: 4 bytes some times round, 8 on".to_string(),
            "s: mov y, [s]: 4 bytes, the same each time round".to_string(),
            read("q", "once"),
            untold("s", "a loop reads it again each time round"),
        ]
    );
    Ok(())
}

/// Whether a pointer is read once: each byte read twice, and what kernite cannot compare.
#[test]
fn a_pointer_s_line_says_how_many_times_at_most_a_byte_is_read() -> Result {
    let twice = [
        "let (a, b): (ymm, ymm);",
        "label(top);",
        "vmovups(a, [q]);",
        "vmovups(b, [q]);",
        "add(q, 32);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(of("q: *const f32, n: usize", &twice)?.last(), Some(&read("q", "twice")));
    let loops = [
        "let (a, p): (ymm, gpr);",
        "mov(p, q);",
        "label(one);",
        "vmovups(a, [p]);",
        "add(p, 32);",
        "dec(n);",
        "jnz(one);",
        "label(two);",
        "vmovups(a, [q + m * 4]);",
        "dec(m);",
        "jnz(two);",
    ];
    assert_eq!(
        of("q: *const f32, n: usize, m: usize", &loops)?.last(),
        Some(&untold("q", "its loads are in different loops, which kernite does not compare"))
    );
    let apart = [
        "let (a, b, i, p): (ymm, ymm, gpr, gpr);",
        "zero(i);",
        "lea(p, [q + m]);",
        "label(top);",
        "vmovups(a, [q + i]);",
        "vmovups(b, [p + i]);",
        "add(i, 32);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(
        of("q: *const u8, n: usize, m: usize", &apart)?.last(),
        Some(&untold("q", "its loads start apart or move by what kernite does not compare"))
    );
    // A load whose address may be either of two pointers names none, and counts for both.
    let either = ["let (p, v): (gpr, gpr);", "mov(p, q);", "test(n, n);", "cmovz(p, s);", "mov(v.r32, [p]);"];
    let other = "a load of it may be of another pointer";
    assert_eq!(
        of("q: *const u32, s: *const u32, n: usize", &either)?,
        ["mov v, [p]: 4 bytes, may cross a line".to_string(), untold("q", other), untold("s", other)]
    );
    // A pointer loaded from memory is none of the kernel's.
    let loaded = ["let (p, v): (gpr, gpr);", "mov(p, [t]);", "mov(v.r32, [p]);"];
    assert_eq!(
        of("t: *const u64", &loaded)?,
        ["t: mov p, [t]: 8 bytes".to_string(), "mov v, [p]: 4 bytes, may cross a line".to_string(), read("t", "once")]
    );
    Ok(())
}

/// A kernel's reads of the grid, of `ctaid.x` say, and `bar.sync(0)`'s code are kernite's own, and not listed; a
/// kernel that reaches no memory has no report.
#[test]
fn what_is_kernite_s_own_is_not_listed() -> Result {
    let body = [
        "let t: gpr;",
        "mov(t, tid.x);",
        "label(top);",
        "mov(dword[out + t * 4], 1);",
        "bar.sync(0);",
        "mov(dword[out + t * 4], 2);",
        "dec(n);",
        "jnz(top);",
    ];
    let src = kernel("out: *mut u32, n: usize", &body);
    let store = |value: u32| {
        format!(
            "out: mov [out + t * 4], {value}: 4 bytes, the same each time round, \
             16 threads of a block may write one line"
        )
    };
    assert_eq!(lines(&src)?, [store(1), store(2)]);
    let placed = ["let t: gpr;", "mov(t, ctaid.x);", "add(t, tid.x);", "mov([out], t);"];
    assert_eq!(
        of("out: *mut u64", &placed)?,
        ["out: mov [out], t: 8 bytes, every thread of a block may write one line, every block may write one line"]
    );
    // `vmaskmovdqu` stores at an address that it does not write out, which its line says all the same.
    let masked = ["let (x, y): (xmm, xmm);", "vmovdqu(x, [v]);", "vmovdqu(y, [m]);", "vmaskmovdqu(x, y, [out]);"];
    assert_eq!(
        of("v: *const u8, m: *const u8, out: *mut u8", &masked)?.get(2),
        Some(&"out: vmaskmovdqu x, y, [out]: 16 bytes, may cross a line".to_string())
    );
    assert_eq!(report(&kernel("n: usize", &["ret();"]))?, [""; 0]);
    Ok(())
}

/// A pointer is at a multiple of what it points to, one to a pointer at a multiple of 8 and another at any address; an
/// array of an aligned type is at its alignment; and a number kernite does not work out is any number.
#[test]
fn what_a_pointer_points_to_says_what_it_is_a_multiple_of() -> Result {
    let body = [
        "let (a, b, c, d, i, v): (gpr, gpr, gpr, gpr, gpr, gpr);",
        "mov(a.r32, [f]);",
        "mov(b.r32, [g]);",
        "mov(c, [p]);",
        "mov(d.r32, [h]);",
        "mov(i, [n]);",
        "mov(v.r32, [f + i * 4]);",
    ];
    let got = of("f: *const u32, g: *const u8, p: *const *const u8, h: *const bool, n: *const u64", &body)?;
    assert_eq!(
        got.get(..6).unwrap_or_default(),
        [
            "f: mov a, [f]: 4 bytes",
            "g: mov b, [g]: 4 bytes, may cross a line",
            "p: mov c, [p]: 8 bytes",
            "h: mov d, [h]: 4 bytes, may cross a line",
            "n: mov i, [n]: 8 bytes",
            "f: mov v, [f + i * 4]: 4 bytes",
        ]
    );
    let src = "#[repr(C, align(32))]
        pub struct F8(pub [f32; 8]);
        pub extern \"sysv64\" fn k(xs: &[F8; 4], ys: &[f32; 32]) {
            let (a, b): (ymm, ymm);
            vmovups(a, [xs + 32]);
            vmovups(b, [ys + 32]);
        }";
    let want = ["xs: vmovups a, [xs + 32]: 32 bytes", "ys: vmovups b, [ys + 32]: 32 bytes, may cross a line"];
    assert_eq!(lines(src)?.get(..2).unwrap_or_default(), want);
    Ok(())
}

/// A masked load is counted as if its mask took every element: one whose mask takes none uses all its lines too.
#[test]
fn a_masked_load_is_counted_whole() -> Result {
    let body = [
        "let (v, m): (ymm, ymm);",
        "zero(m);",
        "label(top);",
        "vmaskmovps(v, m, [q]);",
        "add(q, 32);",
        "dec(n);",
        "jnz(top);",
    ];
    let want =
        "q: vmaskmovps v, m, [q]: 32 bytes each time round, 32 on, may cross a line, every byte of each line used";
    assert_eq!(of("q: *const f32, n: usize", &body)?.first().map(String::as_str), Some(want));
    Ok(())
}

/// A sum of 32 bits that wraps when the kernel runs is counted as the whole sum: `i` is 0 where kernite takes it to be
/// 2^32, so both loads are of the first 4 bytes of `q`.
#[test]
fn a_number_a_kernel_works_out_is_taken_not_to_wrap() -> Result {
    let body = [
        "let (i, a, b): (gpr, gpr, gpr);",
        "mov(i.r32, 0x7fffffff);",
        "add(i.r32, 0x7fffffff);",
        "add(i.r32, 2);",
        "mov(a.r32, [q]);",
        "mov(b.r32, [q + i]);",
    ];
    assert_eq!(of("q: *const u32", &body)?.last(), Some(&read("q", "once")));
    Ok(())
}

/// The numbers kernite works out: `mov`, `movsxd`, `lea`, `add`, `sub`, `inc`, `dec`, `neg`, `shl`, `imul` and an
/// idiom that zeroes a register; a step that a register holds, as the sum of what each made of it, goes back where each
/// of its parts does.
#[test]
fn kernite_works_out_the_numbers_that_add_multiply_and_shift_make() -> Result {
    let body = [
        "let (s, t, v, w): (gpr, gpr, gpr, gpr);",
        "movsxd(s, m.r32);",
        "shl(s, 3);",
        "imul(s, s, 3);",
        "neg(s);",
        "xor(w, w);",
        "add(w, s);",
        "sub(w, m);",
        "mov(t, q);",
        "label(top);",
        "mov(v.r32, [t]);",
        "lea(t, [t + w]);",
        "inc(t);",
        "inc(t);",
        "dec(t);",
        "add(t, 3);",
        "sub(t, 4);",
        "dec(n);",
        "jnz(top);",
    ];
    let want = "q: mov v, [t]: 4 bytes each time round, `25 * m` bytes back, may cross a line";
    assert_eq!(of("q: *const u32, m: usize, n: usize", &body)?.first().map(String::as_str), Some(want));
    // `imul` of two operands, and a step of a number and of a register's, which go different ways.
    let mixed = [
        "let (s, v): (gpr, gpr);",
        "mov(s, 4);",
        "imul(s, m);",
        "label(top);",
        "mov(v.r32, [q]);",
        "add(q, s);",
        "sub(q, 8);",
        "dec(n);",
        "jnz(top);",
    ];
    let want = "q: mov v, [q]: 4 bytes each time round, `-8 + 4 * m` bytes on";
    assert_eq!(of("q: *const u32, m: usize, n: usize", &mixed)?.first().map(String::as_str), Some(want));
    // `imul` of `rdx` and `rax` writes the high half of what it multiplies to `rdx`, which is not followed.
    let widening = [
        "let (x, y, v): (gpr, gpr, gpr);",
        "mov(y, 4);",
        "label(top);",
        "mov(x, 8);",
        "imul(x, x, y);",
        "mov(v.r32, [q + x * 4]);",
        "dec(n);",
        "jnz(top);",
    ];
    let want = "q: mov v, [q + x * 4]: 4 bytes each time round, at an address not followed, as `x` is what `imul` \
                works out";
    assert_eq!(of("q: *const u32, n: usize", &widening)?.first().map(String::as_str), Some(want));
    Ok(())
}

/// What a function returns, a loop's number times itself, and a number too big to count with are not followed, and a
/// function's loads are its own listing's to say.
#[test]
fn what_is_not_followed_says_why() -> Result {
    let body = [
        "let (r, v, i, j): (gpr, gpr, gpr, gpr);",
        "zero(i);",
        "label(top);",
        "call(r, peek, (m));",
        "mov(v.r32, [q + r]);",
        "mov(j, i);",
        "imul(j, i);",
        "mov(v.r32, [q + j]);",
        "inc(i);",
        "dec(n);",
        "jnz(top);",
    ];
    let src = format!(
        "{}unsafe extern \"sysv64\" fn peek(x: usize) -> usize {{ let v: gpr; mov(v, [x]); ret(v); }}\n",
        kernel("q: *const u32, m: usize, n: usize", &body)
    );
    let not = |at: &str, why: &str| {
        format!("q: mov v, [{at}]: 4 bytes each time round, at an address not followed, as {why}")
    };
    assert_eq!(
        lines(&src)?.get(..2).unwrap_or_default(),
        [
            not("q + r", "`r` is what a function returns"),
            not("q + j", "it does not move by the same step each time round"),
        ]
    );
    assert_eq!(
        kernite::x86_str(&src, "peek")?.to_string().lines().find(|l| l.starts_with("#   ")),
        Some("#   mov v, [x]: 8 bytes, may cross a line")
    );
    // 2^63 - 1 added to itself is past what an address is.
    let big = ["let (i, v): (gpr, gpr);", "mov(i, 0x7fffffffffffffff);", "add(i, i);", "mov(v.r32, [q + i]);"];
    let want = "q: mov v, [q + i]: not counted, as its address is a number too big to follow";
    assert_eq!(of("q: *const u32", &big)?.first().map(String::as_str), Some(want));
    Ok(())
}

/// A loop further out that an address is not followed round: the line says it round the loop around it, the loops
/// around it, or those further out.
#[test]
fn a_line_says_which_loops_further_out_it_does_not_follow_round() -> Result {
    // Three loops, whose inner one reads 4 bytes on from `p`, which starts where `y` says: the line of the load.
    let line = |outer: [&str; 2], middle: [&str; 2]| -> Result<String> {
        let mut body = vec!["let (i, j, k, y, p, v): (gpr, gpr, gpr, gpr, gpr, gpr);", "mov(i, n);", "label(l1);"];
        body.extend([outer[0], "mov(j, n);", "label(l2);", middle[0], "mov(k, n);", "label(l3);"]);
        body.extend(["mov(v.r32, [p]);", "add(p, 4);", "dec(k);", "jnz(l3);", middle[1], "dec(j);", "jnz(l2);"]);
        body.extend([outer[1], "dec(i);", "jnz(l1);"]);
        let got = of("t: *const u64, n: usize", &body)?;
        Ok(got.into_iter().find(|l| l.starts_with("mov v, [p]")).unwrap_or_default())
    };
    let bytes = "mov v, [p]: 4 bytes each time round, 4 on";
    let why = "as `y` is a value loaded from memory, may cross a line, every byte of each line used";
    // Loaded each time round the middle loop, so not followed round either loop around the inner one.
    assert_eq!(
        line(["", ""], ["mov(y, [t]);\nmov(p, y);", ""])?,
        format!("{bytes}, not followed round the loops around it, {why}")
    );
    // One loop around the inner one, which loads what `p` starts at.
    let two = [
        "let (i, k, p, v): (gpr, gpr, gpr, gpr);",
        "mov(i, n);",
        "label(l1);",
        "mov(p, [t]);",
        "mov(k, n);",
        "label(l2);",
        "mov(v.r32, [p]);",
        "add(p, 4);",
        "dec(k);",
        "jnz(l2);",
        "dec(i);",
        "jnz(l1);",
    ];
    let why_p = "as `p` is a value loaded from memory, may cross a line, every byte of each line used";
    assert_eq!(
        of("t: *const u64, n: usize", &two)?.get(1),
        Some(&format!("{bytes}, not followed round the loop around it, {why_p}"))
    );
    // Loaded each time round the outer loop, and 64 on round the middle one.
    assert_eq!(
        line(["mov(y, [t]);", ""], ["mov(p, y);", "add(y, 64);"])?,
        format!("{bytes}, 64 on round the loop around it, not followed round those further out, {why}")
    );
    Ok(())
}

/// The lines of the writes of the kernel that reads its thread's number, `tid.x`, into `t`, and then does `body`.
fn writes(body: &[&str]) -> Result<Vec<String>> {
    let mut all = vec!["let (t, p, n_): (gpr, gpr, gpr);", "let v: ymm;", "vpxor(v, v, v);", "mov(t, tid.x);"];
    all.extend(body);
    of("out: *mut u64, n: usize", &all)
}

/// Whether two threads of a block write one line is told by how far apart their addresses are: 16 of them write each
/// line of numbers of 4 bytes, one after another, 2 each line of 32 bytes, and none where each writes lines of its
/// own, as a part of 64 bytes or of 4 096.
#[test]
fn a_write_says_how_many_threads_of_a_block_write_one_line() -> Result {
    let line = |text: &str, bytes: &str, said: &str| format!("out: {text}: {bytes}{said}");
    let four = ["mov(dword[out + t * 4], 1);"];
    assert_eq!(writes(&four)?, [line("mov [out + t * 4], 1", "4 bytes", ", 16 threads of a block may write one line")]);
    let thirty_two = ["shl(t, 5);", "vmovups([out + t], v);"];
    assert_eq!(
        writes(&thirty_two)?,
        [line("vmovups [out + t], v", "32 bytes", ", may cross a line, 2 threads of a block may write one line")]
    );
    // Two of 32 bytes make a part of 64, which one thread alone writes.
    let sixty_four = ["shl(t, 6);", "vmovups([out + t], v);", "vmovups([out + t + 32], v);"];
    assert_eq!(
        writes(&sixty_four)?,
        [
            line("vmovups [out + t], v", "32 bytes", ", may cross a line"),
            line("vmovups [out + t + 32], v", "32 bytes", ", may cross a line"),
        ]
    );
    // A part of 4 096 bytes, which a loop writes.
    let part = [
        "shl(t, 12);",
        "lea(p, [out + t]);",
        "mov(n_, 128);",
        "label(top);",
        "vmovups([p], v);",
        "add(p, 32);",
        "dec(n_);",
        "jnz(top);",
    ];
    assert_eq!(
        writes(&part)?,
        ["out: vmovups [p], v: 32 bytes each time round, 32 on, may cross a line, every byte of each line used"]
    );
    // A write goes with each other write of its memory that moves as it does: 8 bytes 4 before the next thread's line
    // go into it, and two writes of 64 apart make a thread's part overlap the next's.
    let past = ["shl(t, 6);", "mov(qword[out + t + 60], 1);"];
    assert_eq!(
        writes(&past)?,
        [line("mov [out + t + 60], 1", "8 bytes", ", may cross a line, 2 threads of a block may write one line")]
    );
    let two = ["shl(t, 6);", "mov(qword[out + t], 1);", "mov(qword[out + t + 64], 1);"];
    let said = |at: &str| line(at, "8 bytes", ", 2 threads of a block may write one line");
    assert_eq!(writes(&two)?, [said("mov [out + t], 1"), said("mov [out + t + 64], 1")]);
    // Threads one apart the other way write as they do.
    let back = ["neg(t);", "mov(dword[out + t * 4], 1);"];
    assert_eq!(writes(&back)?, [line("mov [out + t * 4], 1", "4 bytes", ", 16 threads of a block may write one line")]);
    // A locked instruction writes, and a load does not; the stack is each thread's own.
    let locked = ["mov(p, 1);", "lock.xadd(qword[out], p);", "mov(p, [out + t * 8]);"];
    assert_eq!(
        writes(&locked)?,
        [
            line("lock xadd [out], p", "8 bytes", ", every thread of a block may write one line"),
            line("mov p, [out + t * 8]", "8 bytes", ""),
            untold("out", "its loads start apart or move by what kernite does not compare"),
        ]
    );
    let own = ["let s: local<u64>;", "mov([s], t);"];
    assert_eq!(writes(&own)?, ["s: mov [s], t: 8 bytes"]);
    Ok(())
}

/// Where kernite cannot tell how far apart threads write, the line says why, and one that the report does not judge has
/// nothing of it.
#[test]
fn a_write_says_why_kernite_cannot_tell_whether_two_threads_write_one_line() -> Result {
    let untold = |why: &str| format!(", not told whether two threads of a block write one line, as {why}");
    let one = |body: &[&str]| -> Result<String> {
        Ok(writes(body)?.into_iter().find(|line| line.contains("], 1: ")).unwrap_or_default())
    };
    let apart = one(&["imul(t, n);", "mov(dword[out + t], 1);"])?;
    assert_eq!(
        apart,
        "out: mov [out + t], 1: 4 bytes, may cross a line, threads of a block may write one line, `n` \
                       bytes apart"
    );
    let squared = one(&["imul(t, t);", "mov(dword[out + t * 4], 1);"])?;
    assert!(squared.ends_with(&untold("its address moves with the thread's number times itself")), "{squared}");
    let and = one(&["and(t, 7);", "mov(dword[out + t * 4], 1);"])?;
    assert!(and.ends_with(&untold("`t` is what `and` works out")), "{and}");
    let loaded = one(&["mov(p, [out]);", "mov(dword[p + t * 4], 1);"])?;
    assert!(loaded.ends_with(&untold("`p` is a value loaded from memory")), "{loaded}");
    // A step that differs from thread to thread.
    let step = one(&["mov(p, out);", "label(top);", "mov(dword[p], 1);", "add(p, t);", "dec(n);", "jnz(top);"])?;
    assert!(step.ends_with(&untold("its step differs from thread to thread")), "{step}");
    let y = one(&["add(t, tid.y);", "mov(dword[out + t * 4], 1);"])?;
    assert!(y.ends_with(&untold("it moves with `tid.y`")), "{y}");
    // Threads that are one apart along x may step apart as `tid.y` says.
    let steps = ["mov(p, tid.y);", "label(top);", "mov(dword[out + t * 4], 1);", "add(t, p);", "dec(n);", "jnz(top);"];
    assert!(one(&steps)?.ends_with(&untold("it moves with `tid.y`")), "{:?}", one(&steps)?);
    // The block, which is the same for each of its threads, and its length move all of them alike; but the blocks are
    // not told, as the address moves with `tid.x`.
    let block = one(&["add(t, ctaid.x);", "add(t, ntid.x);", "mov(dword[out + t * 4], 1);"])?;
    let both = ", 16 threads of a block may write one line, not told whether two blocks write one line, as it moves \
                with `tid.x`";
    assert!(block.ends_with(both), "{block}");
    // A loop that ended before the write left its address, whether the write is in a loop of its own or not.
    let after = ["mov(p, t);", "label(top);", "add(p, 8);", "cmp(p, n);", "jb(top);", "mov(dword[out + p * 4], 1);"];
    let left = untold("it goes on from where a loop before it left off");
    assert_eq!(one(&after)?, format!("out: mov [out + p * 4], 1: 4 bytes{left}"));
    let next = [
        "mov(p, out);",
        "label(first);",
        "add(p, 8);",
        "dec(n);",
        "jnz(first);",
        "mov(n_, 4);",
        "label(then);",
        "mov(dword[p + t * 4], 1);",
        "add(p, 64);",
        "dec(n_);",
        "jnz(then);",
    ];
    let line = "out: mov [p + t * 4], 1: 4 bytes each time round, 64 on, a sixteenth of each line used";
    assert_eq!(one(&next)?, format!("{line}{left}"));
    // An address not followed round a loop says that alone.
    let grows = one(&["label(top);", "mov(dword[out + t], 1);", "shl(t, 1);", "dec(n);", "jnz(top);"])?;
    assert_eq!(
        grows,
        "out: mov [out + t], 1: 4 bytes each time round, at an address not followed, as `t` is a number that does not \
         change by one step each time round a loop"
    );
    // Threads that take parts in turn, `ntid.x` on, which is the same for each.
    let turns = [
        "let c: gpr;",
        "mov(c, tid.x);",
        "label(top);",
        "mov(dword[out + c * 4], 1);",
        "add(c, ntid.x);",
        "dec(n);",
        "jnz(top);",
    ];
    assert_eq!(
        of("out: *mut u32, n: usize", &turns)?,
        ["out: mov [out + c * 4], 1: 4 bytes each time round, `4 * ntid.x` bytes on, 16 threads of a block may write \
          one line"]
    );
    // A kernel of blocks that does not read `tid.x`, and one that is on no grid, say nothing of threads.
    let blocks = ["let b: gpr;", "mov(b, ctaid.x);", "mov([out], b);"];
    assert_eq!(of("out: *mut u64", &blocks)?, ["out: mov [out], b: 8 bytes, every block may write one line"]);
    assert_eq!(of("out: *mut u64", &["mov(qword[out], 1);"])?, ["out: mov [out], 1: 8 bytes"]);
    Ok(())
}

/// The lines of the writes of the kernel that reads its block's number, `ctaid.x`, into `b`, and then does `body`.
fn blocks(body: &[&str]) -> Result<Vec<String>> {
    let mut all = vec!["let (b, p): (gpr, gpr);", "let v: ymm;", "vpxor(v, v, v);", "mov(b, ctaid.x);"];
    all.extend(body);
    of("out: *mut u64, n: usize", &all)
}

/// Whether two blocks write one line is told as for two threads of a block, by how far apart the addresses of blocks
/// next to each other are: 16 write each line of numbers of 4 bytes, one after another, and none where each writes
/// lines of its own. A write says it of threads and then of blocks.
#[test]
fn a_write_says_how_many_blocks_write_one_line() -> Result {
    let four = blocks(&["mov(dword[out + b * 4], 1);"])?;
    assert_eq!(four, ["out: mov [out + b * 4], 1: 4 bytes, 16 blocks may write one line"]);
    let sixty_four = ["shl(b, 6);", "vmovups([out + b], v);", "vmovups([out + b + 32], v);"];
    assert_eq!(
        blocks(&sixty_four)?,
        [
            "out: vmovups [out + b], v: 32 bytes, may cross a line",
            "out: vmovups [out + b + 32], v: 32 bytes, may cross a line"
        ]
    );
    let alike = ["mov(p, tid.x);", "mov(dword[out + b * 4], 1);"];
    let each = "every thread of a block may write one line, 16 blocks may write one line";
    assert_eq!(blocks(&alike)?, [format!("out: mov [out + b * 4], 1: 4 bytes, {each}")]);
    let apart = ["imul(b, n);", "mov(dword[out + b], 1);"];
    assert_eq!(
        blocks(&apart)?,
        ["out: mov [out + b], 1: 4 bytes, may cross a line, blocks may write one line, `n` bytes apart"]
    );
    Ok(())
}

/// Where kernite cannot tell how far apart blocks write, the line says why.
#[test]
fn a_write_says_why_kernite_cannot_tell_whether_two_blocks_write_one_line() -> Result {
    // The threads of a block may not write the same bytes, and kernite does not know how many they are.
    let each = ["mov(p, tid.x);", "shl(b, 6);", "shl(p, 6);", "add(b, p);", "mov(dword[out + b], 1);"];
    let moves = "not told whether two blocks write one line, as it moves with `tid.x`";
    assert_eq!(blocks(&each)?, [format!("out: mov [out + b], 1: 4 bytes, {moves}")]);
    let next = ["mov(p, tid.x);", "add(b, p);", "mov(dword[out + b * 4], 1);"];
    let threads = "16 threads of a block may write one line";
    assert_eq!(blocks(&next)?, [format!("out: mov [out + b * 4], 1: 4 bytes, {threads}, {moves}")]);
    let cases: [(&[&str], &str); 5] = [
        (&["add(b, ctaid.y);", "mov(dword[out + b * 4], 1);"], "it moves with `ctaid.y`"),
        (&["imul(b, b);", "mov(dword[out + b * 4], 1);"], "its address moves with the block's number times itself"),
        (&["mov(p, [out]);", "mov(dword[p + b * 4], 1);"], "`p` is a value loaded from memory"),
        (
            &["mov(p, out);", "label(top);", "mov(dword[p], 1);", "add(p, b);", "dec(n);", "jnz(top);"],
            "its step differs from block to block",
        ),
        (
            &["mov(p, tid.x);", "label(top);", "mov(dword[out + b * 4], 1);", "add(b, p);", "dec(n);", "jnz(top);"],
            "it moves with `tid.x`",
        ),
    ];
    for (body, why) in cases {
        let said = blocks(body)?.into_iter().find(|line| line.contains("], 1: ")).unwrap_or_default();
        assert!(said.ends_with(&format!(", not told whether two blocks write one line, as {why}")), "{said}");
    }
    // A loop that ended before the write left its address, which kernite-compile's words say as for two threads.
    let (one, two) = ("mov(dword[out + b * 4], 1);", "mov(dword[out + b * 4], 2);");
    let after = ["label(top);", one, "add(b, 8);", "cmp(b, 64);", "jb(top);", two];
    let said = blocks(&after)?.into_iter().find(|line| line.contains("], 2: ")).unwrap_or_default();
    let left = "not told whether two blocks write one line, as it goes on from where a loop before it left off";
    assert_eq!(said, format!("out: mov [out + b * 4], 2: 4 bytes, {left}"));
    Ok(())
}
