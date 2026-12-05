//! What a GPU kernel's memory moves, which the listing says in comments before the kernel: for each load, store,
//! atomic and copy of global memory, the sectors of 32 bytes a warp moves and how many of their bytes it uses, for
//! each pointer, how many times at most the launch reads a byte of it, and for each load and store of shared memory,
//! how many times a warp's access passes through the banks. The kernels here are `unsafe fn`s, but for
//! `saxpy`: the report is the same for each kernel, as what it counts needs no length.

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// The helper that the kernels call: this thread's index among all the grid's.
const GLOBAL_INDEX: &str = r#"
fn global_index(i: u32) {
    let (block, size, thread): (u32, u32, u32);
    mov.u32(block, ctaid.x);
    mov.u32(size, ntid.x);
    mov.u32(thread, tid.x);
    mad.lo.u32(i, block, size, thread);
}
"#;

/// The first line of a report.
const HEAD: &str = "A warp of 32 threads moves, in sectors of 32 bytes:";

/// Kernel `k`, an `unsafe fn`, of parameters `params` and body `lines`, one to a line, and the helper it calls.
fn kernel(params: &str, lines: &[&str]) -> String {
    let body: String = lines.iter().map(|l| format!("    {l}\n")).collect();
    format!("pub unsafe extern \"ptx-kernel\" fn k({params}) {{\n{body}}}\n{GLOBAL_INDEX}")
}

/// The comments before the kernel `name` of the listing of `src`, each with its `// ` taken off.
fn report_of(src: &str, name: &str) -> Result<Vec<String>> {
    let listing = kernite::ptx_str(src)?;
    let lines: Vec<&str> = listing.lines().collect();
    let entry =
        lines.iter().position(|l| l.starts_with(&format!(".visible .entry {name}("))).ok_or("no such kernel")?;
    let before = lines.iter().take(entry).rev().take_while(|l| l.starts_with("//"));
    let mut report: Vec<String> =
        before.map(|l| l.trim_start_matches("// ").trim_start_matches("//").to_string()).collect();
    report.reverse();
    Ok(report)
}

/// The report of the kernel `k` of `src`.
fn report(src: &str) -> Result<Vec<String>> {
    report_of(src, "k")
}

/// The lines of `report` that say what a warp moves, one to an access, and then those that say of a pointer how many
/// times a byte is read, without the indent the report gives them.
fn lines(report: &[String]) -> Vec<&str> {
    report.iter().skip(1).map(|l| l.trim_start()).collect()
}

/// The lines that give the thread its index `i` among all the grid's, and the address `at` that is `scale` bytes from
/// `x` for each of them.
fn index_at(scale: u32) -> Vec<String> {
    let mad = format!("mad.wide.u32(at, i, {scale}, x);");
    ["let i: u32;", "global_index(i);", "let at: u64;", mad.as_str()].map(String::from).to_vec()
}

/// The kernel `k` of `x: *mut {ty}` whose body is `index_at(scale)` and then `access`.
fn at_index(ty: &str, scale: u32, access: &[&str]) -> String {
    let mut body = index_at(scale);
    body.extend(access.iter().map(|l| l.to_string()));
    let body: Vec<&str> = body.iter().map(String::as_str).collect();
    kernel(&format!("x: *mut {ty}"), &body)
}

/// A line of an access begins with the pointer it is of, where kernite knows the one: a load, a store, an atomic, a
/// reduction and a copy, one it does not count, and a call passed one. It begins with none where kernite knows no
/// pointer of the access, or the call is passed more than one.
#[test]
fn a_line_of_an_access_begins_with_the_pointer_it_is_of() -> Result {
    let body = [
        "let i: u32;",
        "global_index(i);",
        "let (at_q, at_s, at_t, to, n, p): (u64, u64, u64, u64, u32, u64);",
        "mad.wide.u32(at_q, i, 4, q);",
        "mad.wide.u32(at_s, i, 4, s);",
        "mad.wide.u32(to, i, 4, out);",
        "let (v, old): (f32, u32);",
        "let tile: shared<[u32; 32], 16>;",
        "ld.global.f32(v, [at_q]);",
        "ld.global.u32(n, [at_s]);",
        "st.global.f32([to], v);",
        "atom.global.add.u32(old, [at_s], 1);",
        "red.global.add.u32([at_s], 1);",
        "cp.r#async.ca.shared.global([tile], [at_s], 4);",
        "mad.wide.u32(at_q, n, 4, q);",
        "ld.global.f32(v, [at_q]);",
        "mad.wide.u32(at_t, i, 8, table);",
        "ld.global.u64(p, [at_t]);",
        "ld.global.f32(v, [p]);",
        "call(both, (q, s));",
        "call(one, out);",
    ];
    let functions = r#"
extern "ptx-func" fn both(a: u64, b: u64) {}
extern "ptx-func" fn one(a: u64) {}
"#;
    let src = format!("{}\n{functions}", kernel("q: *mut f32, s: *mut u32, table: *const u64, out: *mut f32", &body));
    let got = report(&src)?;
    let counted = |line: &str, sectors: &str| format!("{line}: {sectors}, all used");
    let missed = |line: &str, why: &str| format!("{line}: not counted, as {why}");
    let loaded = "its address comes from what each thread loads from memory";
    let followed = "kernite does not follow a function a kernel calls";
    let untold = |q: &str| format!("{q}: not told how many times a byte is read, as a load of it is not counted");
    assert_eq!(
        lines(&got),
        [
            counted("q: ld.global.f32 %v, [%at_q]", "4 sectors for 128 bytes"),
            counted("s: ld.global.u32 %n, [%at_s]", "4 sectors for 128 bytes"),
            counted("out: st.global.f32 [%to], %v", "4 sectors for 128 bytes"),
            counted("s: atom.global.add.u32 %old, [%at_s], 1", "4 sectors for 128 bytes"),
            counted("s: red.global.add.u32 [%at_s], 1", "4 sectors for 128 bytes"),
            counted("s: cp.async.ca.shared.global [tile], [%at_s], 4", "4 sectors for 128 bytes"),
            missed("q: ld.global.f32 %v, [%at_q]", loaded),
            counted("table: ld.global.u64 %p, [%at_t]", "8 sectors for 256 bytes"),
            missed("ld.global.f32 %v, [%p]", loaded),
            missed("call both, (%q, %s)", followed),
            missed("out: call one, (%out)", followed),
            untold("q"),
            untold("s"),
            "table: each byte is read at most once".to_string(),
            untold("out"),
        ]
    );
    // A write that a guard may leave undone leaves the address of `q`: it is neither pointer's, and neither is told.
    let body = [
        "let i: u32;",
        "global_index(i);",
        "let at: u64;",
        "let v: f32;",
        "let p: pred;",
        "mad.wide.u32(at, i, 4, q);",
        "ld.global.f32(v, [at]);",
        "setp.eq.u32(p, i, 0);",
        "if p {",
        "mad.wide.u32(at, i, 4, s);",
        "}",
        "ld.global.f32(v, [at]);",
    ];
    let guarded = "its address comes from an instruction under a guard";
    assert_eq!(
        lines(&whole("q: *const f32, s: *const f32", &body)?),
        [
            counted("q: ld.global.f32 %v, [%at]", "4 sectors for 128 bytes"),
            missed("ld.global.f32 %v, [%at]", guarded),
            untold("q"),
            untold("s"),
        ]
    );
    Ok(())
}

/// What a warp moves, as the listing says of each access, in each case: the type of what `x` points to, the bytes
/// from one thread's address to the next's, the lines that access it, and what the listing says of it, as the
/// instruction is listed and then its line.
#[test]
fn a_warp_moves_the_sectors_its_threads_addresses_are_in() -> Result {
    let cases: [(&str, u32, &[&str], &str); 11] = [
        // Each thread its own float: 128 bytes in 4 sectors, all used.
        (
            "f32",
            4,
            &["let v: f32;", "ld.global.f32(v, [at]);"],
            "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used",
        ),
        // Each thread the first float of 8: a sector to a thread, of which an eighth is used.
        (
            "f32",
            32,
            &["let v: f32;", "ld.global.f32(v, [at]);"],
            "x: ld.global.f32 %v, [%at]: 32 sectors for 128 bytes, an eighth used",
        ),
        // One address for every thread: one sector, for the 4 bytes they all use.
        (
            "f32",
            0,
            &["let v: f32;", "ld.global.f32(v, [at]);"],
            "x: ld.global.f32 %v, [%at]: 1 sector for 4 bytes, an eighth used",
        ),
        // Vectors, each thread its own: 8 bytes, and 16.
        (
            "f32",
            8,
            &["let (v, w): (f32, f32);", "ld.global.v2.f32((v, w), [at]);"],
            "x: ld.global.v2.f32 {%v, %w}, [%at]: 8 sectors for 256 bytes, all used",
        ),
        (
            "f32",
            16,
            &["let (v, w, a, b): (f32, f32, f32, f32);", "ld.global.v4.f32((v, w, a, b), [at]);"],
            "x: ld.global.v4.f32 {%v, %w, %a, %b}, [%at]: 16 sectors for 512 bytes, all used",
        ),
        // The warp starts 4 bytes past a sector, and so moves a fifth.
        (
            "f32",
            4,
            &["let v: f32;", "ld.global.f32(v, [at + 4]);"],
            "x: ld.global.f32 %v, [%at+4]: 5 sectors for 128 bytes",
        ),
        // The same byte for every thread: a sector, for the 1 byte they all use.
        (
            "u8",
            0,
            &["let v: u8;", "ld.global.u8(v, [at]);"],
            "x: ld.global.u8 %v, [%at]: 1 sector for 1 byte, a thirty-second used",
        ),
        // Bytes, halves and doubles: 32 bytes in a sector, 64 in 2, 256 in 8.
        (
            "u8",
            1,
            &["let v: u8;", "ld.global.u8(v, [at]);"],
            "x: ld.global.u8 %v, [%at]: 1 sector for 32 bytes, all used",
        ),
        (
            "u16",
            2,
            &["let v: u16;", "ld.global.u16(v, [at]);"],
            "x: ld.global.u16 %v, [%at]: 2 sectors for 64 bytes, all used",
        ),
        (
            "f64",
            8,
            &["let v: f64;", "ld.global.f64(v, [at]);"],
            "x: ld.global.f64 %v, [%at]: 8 sectors for 256 bytes, all used",
        ),
        // A store moves what a load does.
        (
            "f32",
            4,
            &["st.global.f32([at], 1.0);"],
            "x: st.global.f32 [%at], 0f3F800000: 4 sectors for 128 bytes, all used",
        ),
    ];
    for (ty, scale, access, line) in cases {
        let got = report(&at_index(ty, scale, access))?;
        assert_eq!(got.first().map(String::as_str), Some(HEAD), "{line}");
        assert_eq!(lines(&got)[0], line);
    }
    Ok(())
}

/// How much of what a warp moves its threads use is said in a word where one says it: all, half, a quarter, an eighth,
/// a sixteenth or a thirty-second, or a number of them; and in none where none does, as a third is not. Threads whose
/// bytes overlap use each once.
#[test]
fn how_much_of_what_a_warp_moves_is_used_is_said_in_words() -> Result {
    let cases: [(&str, u32, &[&str], &str); 7] = [
        // Every other byte: half of 2 sectors.
        (
            "u8",
            2,
            &["let v: u8;", "ld.global.u8(v, [at]);"],
            "x: ld.global.u8 %v, [%at]: 2 sectors for 32 bytes, half used",
        ),
        // A float in each 4: 16 sectors, of which a quarter is used.
        (
            "f32",
            16,
            &["let v: f32;", "ld.global.f32(v, [at]);"],
            "x: ld.global.f32 %v, [%at]: 16 sectors for 128 bytes, a quarter used",
        ),
        // A sector to each thread, of which a half, a sixteenth and a thirty-second are used.
        (
            "f32",
            32,
            &["let (v, w, a, b): (f32, f32, f32, f32);", "ld.global.v4.f32((v, w, a, b), [at]);"],
            "x: ld.global.v4.f32 {%v, %w, %a, %b}, [%at]: 32 sectors for 512 bytes, half used",
        ),
        (
            "u16",
            32,
            &["let v: u16;", "ld.global.u16(v, [at]);"],
            "x: ld.global.u16 %v, [%at]: 32 sectors for 64 bytes, a sixteenth used",
        ),
        (
            "u8",
            32,
            &["let v: u8;", "ld.global.u8(v, [at]);"],
            "x: ld.global.u8 %v, [%at]: 32 sectors for 32 bytes, a thirty-second used",
        ),
        // Words 2 bytes apart overlap: their 66 bytes are in 3 sectors, and 66 of 96 is 11 sixteenths.
        (
            "u32",
            2,
            &["let v: u32;", "ld.global.u32(v, [at]);"],
            "x: ld.global.u32 %v, [%at]: 3 sectors for 66 bytes, 11 sixteenths used",
        ),
        // A third of 12 sectors is no part that a word says.
        (
            "f32",
            12,
            &["let v: f32;", "ld.global.f32(v, [at]);"],
            "x: ld.global.f32 %v, [%at]: 12 sectors for 128 bytes",
        ),
    ];
    for (ty, scale, access, line) in cases {
        let got = report(&at_index(ty, scale, access))?;
        assert_eq!(lines(&got)[0], line);
    }
    Ok(())
}

/// A thread of a block reads the floats of `x` from the last of 32 to the first: its step is 4 bytes down, and the
/// warp moves the same 4 sectors.
#[test]
fn a_warp_whose_addresses_go_down_moves_the_sectors_they_are_in() -> Result {
    let src = kernel(
        "x: *const f32",
        &[
            "let (block, size, thread, back, i): (u32, u32, u32, u32, u32);",
            "mov.u32(block, ctaid.x);",
            "mov.u32(size, ntid.x);",
            "mov.u32(thread, tid.x);",
            "sub.u32(back, 31, thread);",
            "mad.lo.u32(i, block, size, back);",
            "let (at, v): (u64, f32);",
            "mad.wide.u32(at, i, 4, x);",
            "ld.global.f32(v, [at]);",
        ],
    );
    let got = report(&src)?;
    assert_eq!(lines(&got)[0], "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used");
    Ok(())
}

/// The report of a kernel of `x: *const f32` and `y: *mut f32` that loads from `x` at the addresses `at` makes, each
/// `at` of the instructions that make it, and stores to `y` where each thread is: the line of `x`, after the lines
/// of the accesses.
fn what_is_read(params: &str, loads: &[&[&str]]) -> Result<String> {
    let mut body: Vec<String> =
        vec!["let i: u32;".into(), "global_index(i);".into(), "let (at, v): (u64, f32);".into()];
    for load in loads {
        body.extend(load.iter().map(|l| l.to_string()));
        body.push("ld.global.f32(v, [at]);".into());
    }
    let body: Vec<&str> = body.iter().map(String::as_str).collect();
    let got = report(&kernel(params, &body))?;
    let last = got.last().ok_or("no report")?;
    Ok(last.trim_start().to_string())
}

/// What the report says of a pointer: how many times at most the launch reads a byte of it, as the address says.
#[test]
fn a_pointer_says_how_many_times_a_byte_of_it_is_read() -> Result {
    let own = "mad.wide.u32(at, i, 4, x);";
    let next = ["let j: u32;", "add.u32(j, i, 1);", "mad.wide.u32(at, j, 4, x);"];
    let before = ["mad.wide.u32(at, i, 4, x);", "sub.u64(at, at, 4);"];
    // An index that wraps below 0 for the thread that is the grid's first is none kernite follows.
    let wraps = ["let j: u32;", "sub.u32(j, i, 1);", "mad.wide.u32(at, j, 4, x);"];
    // The block's start, 3 floats for each of its threads and 8 more, which is `j`.
    let apart = [
        "let (b, s, t, j): (u32, u32, u32, u32);",
        "mov.u32(b, ctaid.x);",
        "mov.u32(s, ntid.x);",
        "mad.lo.u32(s, s, 3, 8);",
        "mov.u32(t, tid.x);",
        "mul.lo.u32(t, t, 3);",
        "mad.lo.u32(j, b, s, t);",
        "mad.wide.u32(at, j, 4, x);",
    ];
    let cases: [(&[&[&str]], &str); 13] = [
        // Each thread its own element.
        (&[&[own]], "x: each byte is read at most once"),
        // Each block all of them, as a product of a matrix and a vector reads the vector.
        (
            &[&["let t: u32;", "mov.u32(t, tid.x);", "mad.wide.u32(at, t, 4, x);"]],
            "x: each byte is read at most once by every block",
        ),
        // Each thread its element and the next.
        (&[&[own], &next], "x: each byte is read at most twice"),
        (&[&[own], &next, &before], "x: each byte is read at most 3 times"),
        (&[&[own], &wraps], "x: not told how many times a byte is read, as a load of it is not counted"),
        // The two floats of each pair, by one thread: no byte twice.
        (
            &[&["mad.wide.u32(at, i, 8, x);"], &["mad.wide.u32(at, i, 8, x);", "add.u64(at, at, 4);"]],
            "x: each byte is read at most once",
        ),
        // Its element, and the element its block's thread of that index reads: the blocks step apart, but not alike.
        (
            &[&[own], &["let t: u32;", "mov.u32(t, tid.x);", "mad.wide.u32(at, t, 4, x);"]],
            "x: not told how many times a byte is read, as its loads step differently, which kernite does not compare",
        ),
        // Every thread the same element, and every thread of a block.
        (&[&["mad.wide.u32(at, i, 0, x);"]], "x: each byte is read at most once by every thread"),
        (
            &[&["let b: u32;", "mov.u32(b, ctaid.x);", "mad.wide.u32(at, b, 4, x);"]],
            "x: each byte is read at most once by every thread of a block",
        ),
        // Blocks that may overlap: a block's step is 32 floats, and its threads may be more.
        (
            &[&[
                "let (b, t, k): (u32, u32, u32);",
                "mov.u32(b, ctaid.x);",
                "shl.b32(b, b, 5);",
                "mov.u32(t, tid.x);",
                "add.u32(k, b, t);",
                "mad.wide.u32(at, k, 4, x);",
            ]],
            "x: not told how many times a byte is read, as its blocks may read the same bytes",
        ),
        // A block's step is 32 bytes more than its threads' 12 each, and a load 140 bytes before reaches back past
        // that, so a block reads what the one before it does.
        (
            &[&apart, &["sub.u64(at, at, 140);"]],
            "x: not told how many times a byte is read, as its blocks may read the same bytes",
        ),
        // A block's step is 2 floats, and its two loads reach 3: the blocks read the same float.
        (
            &[&["let b: u32;", "mov.u32(b, ctaid.x);", "mad.wide.u32(at, b, 8, x);"], &["add.u64(at, at, 8);"]],
            "x: not told how many times a byte is read, as its blocks may read the same bytes",
        ),
        // Its element and the element `n` on, which the launch gives: where one starts from the other is not known.
        (
            &[&[own], &["let j: u32;", "add.u32(j, i, n);", "mad.wide.u32(at, j, 4, x);"]],
            "x: not told how many times a byte is read, as its loads start apart by a number the launch gives, which \
             kernite does not compare",
        ),
    ];
    for (loads, line) in cases {
        assert_eq!(what_is_read("x: *const f32, n: u32", loads)?, line, "{loads:?}");
    }
    Ok(())
}

/// The kernel `k` of `unsafe fn` of parameters `params` and body `lines`, which the report of is wanted whole.
fn whole(params: &str, lines: &[&str]) -> Result<Vec<String>> {
    report(&kernel(params, lines))
}

/// What kernite does not follow, it says, in the access's own line, and why; and the rest it counts as it does of a
/// kernel with none of it.
#[test]
fn an_access_that_kernite_cannot_follow_says_why() -> Result {
    let got = whole(
        "x: *const f32, table: *const u64, m: *mut u64",
        &[
            "let i: u32;",
            "global_index(i);",
            // Shared memory, whose line is after those of global memory; a barrier, and a barrier that a copy arrives
            // at, which access none and so have no line.
            "let tile: shared<[f32; 32]>;",
            "let s: u32;",
            "mov.u32(s, tile);",
            "st.shared.f32([s], 1.0);",
            "bar.sync(0);",
            "cp.r#async.mbarrier.arrive.b64([m]);",
            // A load at an address that was loaded.
            "let (p, v): (u64, f32);",
            "ld.global.u64(p, [table]);",
            "ld.global.f32(v, [p]);",
            // A load at a generic address.
            "let at: u64;",
            "mad.wide.u32(at, i, 4, x);",
            "ld.f32(v, [at]);",
            // A load at an address of `tid.y`.
            "let (row, below): (u32, u64);",
            "mov.u32(row, tid.y);",
            "mad.wide.u32(below, row, 4, x);",
            "ld.global.f32(v, [below]);",
        ],
    )?;
    assert_eq!(
        got,
        [
            HEAD,
            "  table: ld.global.u64 %p, [%table]: 1 sector for 8 bytes, a quarter used",
            "  ld.global.f32 %v, [%p]: not counted, as its address comes from a value loaded from memory",
            "  x: ld.f32 %v, [%at]: not counted, as it reaches memory by a generic address, which may be shared or \
             local memory as well as global",
            "  x: ld.global.f32 %v, [%below]: not counted, as it moves with `tid.y`",
            "  x: not told how many times a byte is read, as a load of it is not counted",
            "  table: each byte is read at most once by every thread",
            BANKED,
            "  st.shared.f32 [%s], 0f3F800000: once through the banks",
        ]
    );
    Ok(())
}

/// A base that the threads of a warp load at one address is followed, `bank + slot * size`, so that a warp's reads at
/// it are counted as reads at a pointer are, whatever block's slot it is; and how many times the launch reads a byte of
/// `bank` is not told, as two blocks may load one slot. A load that each thread makes at an address of its own, a
/// gather, leaves what is read at it not counted.
#[test]
fn a_base_that_the_threads_of_a_warp_load_alike_is_followed() -> Result {
    // The slot at `ma` plus the block's index times `step`, and then each thread's float at the slot it says.
    let at_slot = |step: u32| {
        let slot = format!("mad.wide.u32(sa, ke, {step}, ma);");
        whole(
            "ma: *const i32, bank: *const f32, size: u64",
            &[
                "let (i, ke, sl, v): (u32, u32, s32, f32);",
                "global_index(i);",
                "mov.u32(ke, ctaid.x);",
                "let (sa, wide, base, at): (u64, u64, u64, u64);",
                &slot,
                "ld.global.s32(sl, [sa]);",
                "cvt.u64.s32(wide, sl);",
                "mul.lo.u64(wide, wide, size);",
                "add.u64(base, bank, wide);",
                "mad.wide.u32(at, i, 4, base);",
                "ld.global.f32(v, [at]);",
            ],
        )
    };
    let reads = "bank: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used";
    let untold = "bank: not told how many times a byte is read, as its loads start at a number loaded from memory, \
         which kernite does not compare";
    for (step, slots) in [(0, "by every thread"), (4, "by every thread of a block")] {
        assert_eq!(
            lines(&at_slot(step)?),
            [
                "ma: ld.global.s32 %sl, [%sa]: 1 sector for 4 bytes, an eighth used".to_string(),
                reads.to_string(),
                format!("ma: each byte is read at most once {slots}"),
                untold.to_string(),
            ]
        );
    }
    let gather = whole(
        "x: *const f32, index: *const u32",
        &[
            "let (i, n, v): (u32, u32, f32);",
            "global_index(i);",
            "let (from, at): (u64, u64);",
            "mad.wide.u32(from, i, 4, index);",
            "ld.global.u32(n, [from]);",
            "mad.wide.u32(at, n, 4, x);",
            "ld.global.f32(v, [at]);",
        ],
    )?;
    assert_eq!(
        lines(&gather),
        [
            "index: ld.global.u32 %n, [%from]: 4 sectors for 128 bytes, all used",
            "x: ld.global.f32 %v, [%at]: not counted, as its address comes from what each thread loads from memory",
            "x: not told how many times a byte is read, as a load of it is not counted",
            "index: each byte is read at most once",
        ]
    );
    Ok(())
}

/// Which loads give a number that the threads of a warp see alike: `ld` and `ldu` of global, shared and constant
/// memory, and at a generic address of a pointer's, at an address that `tid.x` is no part of, even one that holds a
/// number loaded so; and what follows such a number: the signed instructions as the unsigned.
#[test]
fn a_number_loaded_at_one_address_is_followed_where_a_warp_loads_one() -> Result {
    // Each thread's float at the index `i` from `x` plus `off` bytes, which `load` makes: the line of its load.
    let read = |load: &[&str]| -> Result<String> {
        let mut body = vec![
            "let (i, o, k, s, v): (u32, u32, u32, s32, f32);",
            "global_index(i);",
            "let (off, base, at, sa, n): (u64, u64, u64, u64, u64);",
            "let tile: shared<[u32; 4]>;",
            "let own: local<[u32; 4]>;",
        ];
        body.extend(load);
        body.extend(["add.u64(base, x, off);", "mad.wide.u32(at, i, 4, base);", "ld.global.f32(v, [at]);"]);
        let table = "static TABLE: constant<[u32; 4]> = [0, 1, 2, 3];\n";
        let got = report(&format!("{table}{}", kernel("x: *const f32, table: *const u32", &body)))?;
        let line = got.iter().find(|l| l.contains("[%at]")).ok_or("no line of the load at `at`")?;
        Ok(line.trim_start().to_string())
    };
    let times_4 = "mul.wide.u32(off, o, 4);";
    let counted = "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used".to_string();
    let past = "x: ld.global.f32 %v, [%at]: 5 sectors for 128 bytes".to_string();
    let missed = |why: &str| format!("x: ld.global.f32 %v, [%at]: not counted, as {why}");
    let each = missed("its address comes from what each thread loads from memory");
    let cases: [(&[&str], &String); 13] = [
        (&["ld.global.u32(o, [table]);", times_4], &counted),
        (&["ldu.global.u32(o, [table]);", times_4], &counted),
        (&["ld.u32(o, [table + 4]);", times_4], &counted),
        (&["ld.shared.u32(o, [tile]);", times_4], &counted),
        (&["ld.const.u32(o, [TABLE + 8]);", times_4], &counted),
        // At an address made of a number loaded so.
        (
            &["ld.global.u32(k, [table]);", "mad.wide.u32(sa, k, 4, table);", "ld.global.u32(o, [sa]);", times_4],
            &counted,
        ),
        // Taken not to wrap, though it would where the number loaded is 0: the warp starts 4 bytes before it.
        (&["ld.global.u32(o, [table]);", "sub.u32(o, o, 1);", times_4], &past),
        // Each thread's own: of local memory, at an address of its own, and at a number that may be of local memory.
        (&["ld.local.u32(o, [own]);", times_4], &each),
        (&["mad.wide.u32(sa, i, 4, table);", "ld.global.u32(o, [sa]);", times_4], &each),
        (&["mov.u64(n, 4096);", "ld.u32(o, [n]);", times_4], &each),
        // Signed: a product of 64 bits, of 32 bits to 64, and a sign extended.
        (&["ld.global.s32(s, [table]);", "cvt.s64.s32(off, s);", "mul.lo.s64(off, off, 4);"], &counted),
        (&["ld.global.s32(s, [table]);", "mul.wide.s32(off, s, 4);"], &counted),
        (&["ld.global.s32(s, [table]);", "cvt.u64.s32(off, s);", "shl.b64(off, off, 2);"], &counted),
    ];
    for (load, line) in cases {
        assert_eq!(&read(load)?, line, "{load:?}");
    }
    // What kernite does not follow of the number, it says as it does of any loaded.
    let not_followed = ["ld.global.u32(o, [table]);", "and.b32(o, o, 7);", times_4];
    assert_eq!(read(&not_followed)?, missed("its address comes from a value loaded from memory"));
    // Under a guard, a thread may have another.
    let guarded = [
        "mov.u32(o, 0);",
        "let p: pred;",
        "setp.lt.u32(p, i, 8);",
        "if p {",
        "ld.global.u32(o, [table]);",
        "}",
        times_4,
    ];
    assert_eq!(read(&guarded)?, missed("its address comes from an instruction under a guard"));
    // A step from one thread to the next that is a number loaded, of which kernite does not count sectors.
    let strided = whole(
        "x: *const f32, table: *const u32",
        &[
            "let (i, o, v): (u32, u32, f32);",
            "global_index(i);",
            "ld.global.u32(o, [table]);",
            "let at: u64;",
            "mad.wide.u32(at, i, o, x);",
            "ld.global.f32(v, [at]);",
        ],
    )?;
    let step = "its step from one thread to the next is a number loaded from memory";
    assert!(strided.iter().any(|l| l.trim_start() == missed(step)), "{strided:#?}");
    Ok(())
}

/// What reaches global memory and moves no value, or reaches it by a handle that is no pointer of the kernel's, and
/// what reaches shared, local or constant memory, has no line: a kernel that has one of each has no report.
#[test]
fn what_has_no_line_leaves_a_kernel_with_no_report() -> Result {
    let table = "static TABLE: constant<[f32; 4], 16> = [1.0, 2.0, 0.5, -1.0];\n";
    let src = format!(
        "{table}{}",
        kernel(
            "x: *mut f32, t: u64",
            &[
                // Global memory, and no value moves.
                "prefetch.global.L1([x]);",
                "prefetchu.L1([x]);",
                "applypriority.global.L2__evict_normal([x], 128);",
                "discard.global.L2([x], 128);",
                // Global memory, by a handle: a texture or a surface.
                "let (f, r0, r1, r2, r3): (f32, f32, f32, f32, f32);",
                "mov.f32(f, 0.5);",
                "tex._2d.v4.f32.f32((r0, r1, r2, r3), [t, (f, f)]);",
                "tld4.r._2d.v4.f32.f32((r0, r1, r2, r3), [t, (f, f)]);",
                "let (n, a, b): (u32, u32, u32);",
                "mov.u32(n, 1);",
                "suld.b._2d.v2.b32.trap((a, b), [t, (n, n)]);",
                "sust.b._2d.v2.b32.trap([t, (n, n)], (a, b));",
                "sured.b.add._2d.u32.trap([t, (n, n)], a);",
                // Shared memory, by an atomic and a reduction; local memory; constant memory.
                "let (tile, own, old): (shared<[u32; 32]>, local<[f32; 4]>, u32);",
                "atom.shared.add.u32(old, [tile], 1);",
                "red.shared.add.u32([tile], 1);",
                "st.local.f32([own], 1.0);",
                "ld.const.f32(f, [TABLE + 4]);",
            ],
        )
    );
    assert_eq!(report(&src)?, Vec::<String>::new());
    Ok(())
}

/// An atomic, a reduction, a copy by `cp.async` and a load by `ldu` reach global memory at an address as a load does,
/// and the GPU counts what they move as it does a load's: each has a line of its own, in the words of a load's.
#[test]
fn what_an_atomic_a_reduction_a_copy_and_a_uniform_load_move_is_counted_as_a_loads_is() -> Result {
    let cases: [(u32, &[&str], &str); 6] = [
        // Each thread adds to its own word, and has what was there.
        (
            4,
            &["let old: u32;", "atom.global.add.u32(old, [at], 1);"],
            "x: atom.global.add.u32 %old, [%at], 1: 4 sectors for 128 bytes, all used",
        ),
        // The same, and nothing comes back.
        (4, &["red.global.add.u32([at], 1);"], "x: red.global.add.u32 [%at], 1: 4 sectors for 128 bytes, all used"),
        // Each thread copies its own word to shared memory.
        (
            4,
            &["let tile: shared<[u32; 32], 16>;", "cp.r#async.ca.shared.global([tile], [at], 4);"],
            "x: cp.async.ca.shared.global [tile], [%at], 4: 4 sectors for 128 bytes, all used",
        ),
        // Every thread loads the same word, as `ldu` asks.
        (
            0,
            &["let v: u32;", "ldu.global.u32(v, [at]);"],
            "x: ldu.global.u32 %v, [%at]: 1 sector for 4 bytes, an eighth used",
        ),
        // A copy may read fewer of the bytes it copies, the rest being zeros, by a number of them; and where it reads
        // none, as `n` of 0 says, it reads nothing. It is counted as one that reads all it copies.
        (
            4,
            &[
                "let (tile, n): (shared<[u32; 32], 16>, u32);",
                "mov.u32(n, 2);",
                "cp.r#async.ca.shared.global([tile], [at], 4, n);",
            ],
            "x: cp.async.ca.shared.global [tile], [%at], 4, %n: 4 sectors for 128 bytes, all used",
        ),
        // The same, by a predicate that has it read none.
        (
            4,
            &[
                "let (tile, p): (shared<[u32; 32], 16>, pred);",
                "setp.ge.u32(p, i, 1);",
                "cp.r#async.ca.shared.global([tile], [at], 4, p);",
            ],
            "x: cp.async.ca.shared.global [tile], [%at], 4, %p: 4 sectors for 128 bytes, all used",
        ),
    ];
    for (scale, access, line) in cases {
        let got = report(&at_index("u32", scale, access))?;
        assert_eq!(got.first().map(String::as_str), Some(HEAD), "{line}");
        assert_eq!(lines(&got)[0], line);
    }
    Ok(())
}

/// A byte of a pointer is read by an atomic, a reduction, a copy and a load by `ldu` as it is by a load, and so a
/// kernel that has one of them besides a load of the same address reads each byte twice; and one that has a copy and
/// no load has a report.
#[test]
fn a_pointer_is_read_by_what_reads_it_besides_a_load() -> Result {
    let cases: [(u32, &[&str], &str); 4] = [
        (
            4,
            &["let (v, old): (u32, u32);", "ld.global.u32(v, [at]);", "atom.global.add.u32(old, [at], 1);"],
            "x: each byte is read at most twice",
        ),
        (
            4,
            &["let v: u32;", "ld.global.u32(v, [at]);", "red.global.add.u32([at], 1);"],
            "x: each byte is read at most twice",
        ),
        (
            4,
            &[
                "let (v, tile): (u32, shared<[u32; 32], 16>);",
                "ld.global.u32(v, [at]);",
                "cp.r#async.ca.shared.global([tile], [at], 4);",
            ],
            "x: each byte is read at most twice",
        ),
        (
            0,
            &["let (v, w): (u32, u32);", "ld.global.u32(v, [at]);", "ldu.global.u32(w, [at]);"],
            "x: each byte is read at most twice by every thread",
        ),
    ];
    for (scale, access, line) in cases {
        let got = report(&at_index("u32", scale, access))?;
        assert_eq!(got.last().map(|l| l.trim_start()), Some(line), "{access:?}");
    }
    let copy = report(&at_index(
        "u32",
        4,
        &["let tile: shared<[u32; 32], 16>;", "cp.r#async.ca.shared.global([tile], [at], 4);"],
    ))?;
    assert_eq!(copy.last().map(|l| l.trim_start()), Some("x: each byte is read at most once"));
    Ok(())
}

/// A function is not followed: a call that is passed an address of a pointer has a line that says so, and leaves the
/// pointer not told, whether the function loads from it or gives it back for a load to use. A call that is passed no
/// pointer has none.
#[test]
fn a_call_that_is_passed_a_pointer_is_not_followed_and_leaves_it_not_told() -> Result {
    let functions = r#"
extern "ptx-func" fn peek(p: u64) -> f32 {
    let v: f32;
    ld.global.f32(v, [p]);
    ret(v);
}
extern "ptx-func" fn address(p: u64) -> u64 {
    ret(p);
}
extern "ptx-func" fn twice(n: u32) -> u32 {
    let m: u32;
    add.u32(m, n, n);
    ret(m);
}
"#;
    let load = [
        "let i: u32;",
        "global_index(i);",
        "let (at, v, w): (u64, f32, f32);",
        "mad.wide.u32(at, i, 4, x);",
        "ld.global.f32(v, [at]);",
    ];
    let cases: [(&[&str], Vec<&str>); 3] = [
        // What a function loads from the address it is passed.
        (
            &["call(w, peek, at);"],
            vec![
                "x: call (%w), peek, (%at): not counted, as kernite does not follow a function a kernel calls",
                "x: not told how many times a byte is read, as a load of it is not counted",
            ],
        ),
        // An address that a function gives back, which every thread loads from.
        (
            &["let p: u64;", "call(p, address, x);", "ld.global.f32(w, [p]);"],
            vec![
                "x: call (%p), address, (%x): not counted, as kernite does not follow a function a kernel calls",
                "ld.global.f32 %w, [%p]: not counted, as its address comes from what a function returns",
                "x: not told how many times a byte is read, as a load of it is not counted",
            ],
        ),
        // A number: the pointer is not passed.
        (&["let n: u32;", "call(n, twice, i);"], vec!["x: each byte is read at most once"]),
    ];
    for (lines_after, tail) in cases {
        let mut body: Vec<&str> = load.to_vec();
        body.extend(lines_after);
        let src = format!("{}{functions}", kernel("x: *const f32", &body));
        let got = report(&src)?;
        let mut want = vec!["x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used"];
        want.extend(tail);
        assert_eq!(lines(&got), want, "{lines_after:?}");
    }
    Ok(())
}

/// `wmma` reaches global memory by an address, and kernite does not count what it moves yet: its line says so, and a
/// pointer it loads from is not told.
#[test]
fn what_a_wmma_moves_is_not_counted_yet_and_leaves_a_pointer_it_loads_from_not_told() -> Result {
    let got = whole(
        "x: *const f32, y: *mut f32",
        &[
            "let (a, b): ([f16x2; 8], [f16x2; 8]);",
            "let c: [f32; 8];",
            "wmma.load.c.sync.aligned.row.m16n16k16.f32(c, [x]);",
            "wmma.store.d.sync.aligned.row.m16n16k16.global.f32([y], c);",
        ],
    )?;
    assert_eq!(
        lines(&got),
        [
            "x: wmma.load.c.sync.aligned.row.m16n16k16.f32 {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7}, [%x]: \
             not counted, as kernite does not count what `wmma.load` moves yet",
            "y: wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%y], {%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7}: \
             not counted, as kernite does not count what `wmma.store` moves yet",
            "x: not told how many times a byte is read, as a load of it is not counted",
        ]
    );
    Ok(())
}

/// What the report takes as given of the numbers a kernel works out: one that wraps on some launches, as `i + n` does
/// where `n` is a number the launch gives, is counted as if it never did, and one that wraps on every launch, `i - 1`
/// where `i` may be 0, is not followed.
#[test]
fn a_number_is_taken_not_to_wrap_and_one_that_always_wraps_is_not_followed() -> Result {
    let kernel = |work: &[&str]| -> Result<Vec<String>> {
        let mut body = vec!["let (i, j, v): (u32, u32, f32);", "global_index(i);"];
        body.extend(work);
        body.extend(["let at: u64;", "mad.wide.u32(at, j, 4, x);", "ld.global.f32(v, [at]);"]);
        report(&kernel("x: *const f32, n: u32", &body))
    };
    let got = kernel(&["add.u32(j, i, n);"])?;
    assert_eq!(
        lines(&got),
        ["x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used", "x: each byte is read at most once"]
    );
    let got = kernel(&["sub.u32(j, i, 1);"])?;
    assert_eq!(
        lines(&got),
        [
            "x: ld.global.f32 %v, [%at]: not counted, as its address comes from what `sub.u32` works out, which \
             kernite does not follow",
            "x: not told how many times a byte is read, as a load of it is not counted",
        ]
    );
    Ok(())
}

/// What the report takes as given of the memory of a launch: each pointer is to memory of its own. A load at an
/// address that a kernel loads from memory, or at a number, is counted of no pointer, though the address may be one of
/// a pointer, and so leaves the line of each pointer as the loads kernite follows to it say.
#[test]
fn a_pointer_is_taken_to_be_to_memory_of_its_own() -> Result {
    let got = whole(
        "x: *const f32, table: *const u64",
        &[
            "let (i, at, v): (u32, u64, f32);",
            "global_index(i);",
            "mad.wide.u32(at, i, 4, x);",
            "ld.global.f32(v, [at]);",
            // A load at an address that was loaded, which may be `x`, and one at a number, which may be too.
            "let (p, w, n, u): (u64, f32, u64, f32);",
            "ld.global.u64(p, [table]);",
            "ld.global.f32(w, [p]);",
            "mov.u64(n, 4096);",
            "ld.global.f32(u, [n]);",
        ],
    )?;
    assert_eq!(
        lines(&got),
        [
            "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used",
            "table: ld.global.u64 %p, [%table]: 1 sector for 8 bytes, a quarter used",
            "ld.global.f32 %w, [%p]: not counted, as its address comes from a value loaded from memory",
            "ld.global.f32 %u, [%n]: not counted, as its address is not an address of a pointer of the kernel's",
            "x: each byte is read at most once",
            "table: each byte is read at most once by every thread",
        ]
    );
    Ok(())
}

/// The lines of the report of a kernel of `params` that runs `before` and then `body` round a loop, `j` from 0 to 7:
/// `t` is `tid.x` and `b` is `ctaid.x`.
fn round_a_loop(params: &str, before: &[&str], body: &[&str]) -> Result<Vec<String>> {
    let mut all = vec![
        "let (t, b, j, i): (u32, u32, u32, u32);",
        "let (at, step): (u64, u64);",
        "let v: f32;",
        "let (more, q): (pred, pred);",
        "mov.u32(t, tid.x);",
        "mov.u32(b, ctaid.x);",
    ];
    all.extend(before);
    all.extend(["mov.u32(j, 0);", "label(top);"]);
    all.extend(body);
    all.extend(["add.u32(j, j, 1);", "setp.lt.u32(more, j, 8);", "if more {", "bra(top);", "}"]);
    whole(params, &all)
}

/// The lines of the accesses of `round_a_loop`, but for those of the pointers.
fn in_a_loop(params: &str, before: &[&str], body: &[&str]) -> Result<Vec<String>> {
    let got = round_a_loop(params, before, body)?;
    let accesses = lines(&got).into_iter().filter(|l| !l.contains(": not told how many times"));
    Ok(accesses.map(str::to_string).collect())
}

/// In a loop, a line says what a warp moves each time round, and how far the address moves then, in the launch's terms
/// where a register holds a step that is the same each time round, and how much of the sectors it uses; where the
/// start of a warp in a sector changes round the loop, the fewest and the most sectors. Round a loop around the loop
/// too, how far it moves.
#[test]
fn a_loop_says_what_a_warp_moves_each_time_round_and_how_far_it_moves() -> Result {
    let load = |index: &'static str| {
        move |before: &[&str]| -> Result<Vec<String>> {
            let body = [index, "mad.wide.u32(at, i, 4, x);", "ld.global.f32(v, [at]);"];
            in_a_loop("x: *const f32, n: u32, k: u32", before, &body)
        }
    };
    let line = |says: &str| vec![format!("x: ld.global.f32 %v, [%at]: {says}")];
    // Each thread along its row of 8 floats, and down its column of rows of `n`.
    let row = "mad.lo.u32(i, t, 8, j);";
    assert_eq!(load(row)(&[])?, line("32 sectors for 128 bytes each time round, 4 on, an eighth used"));
    let column = "mad.lo.u32(i, j, n, t);";
    assert_eq!(load(column)(&[])?, line("4 sectors for 128 bytes each time round, `4 * n` bytes on, all used"));
    let launched = "mad.lo.u32(i, t, k, j);";
    let not = "not counted, as its step from one thread to the next is a number the launch gives";
    assert_eq!(load(launched)(&[])?, line(not));
    // The first round wraps as a number outside a loop does, `t - 1` for thread 0, and the rounds after are taken not
    // to: `i` from `t + 8` down by 1 a round is followed, and from `t` is not.
    let down = |from: &str| load("sub.u32(i, i, 1);")(&["mov.u32(i, t);", from]);
    assert_eq!(down("add.u32(i, i, 8);")?, line("4 to 5 sectors for 128 bytes each time round, 4 back"));
    let wraps = "not counted, as its address comes from what `sub.u32` works out, which kernite does not follow";
    assert_eq!(down("add.u32(i, i, 0);")?, line(wraps));
    // Moving 4 bytes on each time round, a warp is in 4 sectors, or 5 where it starts past a sector's start.
    assert_eq!(load("add.u32(i, j, t);")(&[])?, line("4 to 5 sectors for 128 bytes each time round, 4 on"));
    // A pointer that steps on by a number, back by one, or not at all.
    let start = ["mad.wide.u32(at, t, 4, x);", "mul.wide.u32(step, n, 4);", "add.u64(at, at, 4096);"];
    let stepped = |step: &str| in_a_loop("x: *const f32, n: u32", &start, &["ld.global.f32(v, [at]);", step]);
    let on = "4 sectors for 128 bytes each time round, `4 * n` bytes on, all used";
    assert_eq!(stepped("add.u64(at, at, step);")?, line(on));
    assert_eq!(stepped("sub.u64(at, at, 32);")?, line("4 sectors for 128 bytes each time round, 32 back, all used"));
    assert_eq!(stepped("mov.u32(i, 0);")?, line("4 sectors for 128 bytes, the same each time round, all used"));
    // A step with the block's index starts a warp anywhere its floats may be.
    let by_block = ["mul.wide.u32(step, b, 4);", "mad.wide.u32(at, t, 4, x);"];
    let moved = in_a_loop("x: *const f32", &by_block, &["ld.global.f32(v, [at]);", "add.u64(at, at, step);"])?;
    assert_eq!(moved, line("4 to 5 sectors for 128 bytes each time round, `4 * ctaid.x` bytes on"));
    // A load that a jump may skip is run some times round.
    let skip = ["setp.lt.u32(q, j, 3);", "if q {", "bra(skip);", "}", "ld.global.f32(v, [at]);", "label(skip);"];
    let skipped = in_a_loop("x: *const f32", &["mad.wide.u32(at, t, 4, x);"], &skip)?;
    assert_eq!(skipped, line("4 sectors for 128 bytes some times round, the same each time, all used"));
    // A thread that has left a loop its warp goes round is counted as if it ran the access: thread 0 goes round once.
    let uneven = [
        "let (t, j): (u32, u32);",
        "let at: u64;",
        "let v: f32;",
        "let more: pred;",
        "mov.u32(t, tid.x);",
        "mad.wide.u32(at, t, 4, x);",
        "mov.u32(j, 0);",
        "label(top);",
        "ld.global.f32(v, [at]);",
        "add.u32(j, j, 1);",
        "setp.lt.u32(more, j, t);",
        "if more {",
        "bra(top);",
        "}",
    ];
    let each = "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, the same each time round, all used";
    assert_eq!(lines(&whole("x: *const f32", &uneven)?).first(), Some(&each));
    // A loop in a loop: how far it moves round the one it is in, and then round the one around it.
    let nested = [
        "mov.u32(i, 0);",
        "label(inner);",
        "mad.lo.u32(step32, j, 32, i);",
        "mad.lo.u32(step32, t, 256, step32);",
        "mad.wide.u32(at, step32, 4, x);",
        "ld.global.f32(v, [at]);",
        "add.u32(i, i, 1);",
        "setp.lt.u32(q, i, 32);",
        "if q {",
        "bra(inner);",
        "}",
    ];
    let said = in_a_loop("x: *const f32", &["let step32: u32;"], &nested)?;
    let line_ = "32 sectors for 128 bytes each time round, 4 on, 128 on round the loop around it, an eighth used";
    assert_eq!(said, line(line_));
    Ok(())
}

/// What kernite does not follow round a loop, it says, in the access's line, and why: a number that does not grow by
/// one step each time round, one that depends on the way a thread came or that a loop left, one loaded in the loop, and
/// a step from one thread to the next that changes each time round. A kernel with a loop that a jump enters in its
/// middle says that alone.
#[test]
fn a_loop_says_why_kernite_does_not_count_an_access() -> Result {
    let params = "x: *const f32, s: *const u32";
    let load = ["mad.wide.u32(at, i, 4, x);", "ld.global.f32(v, [at]);"];
    let said = |before: &[&str], body: &[&str]| -> Result<Vec<String>> {
        let body: Vec<&str> = body.iter().chain(&load).copied().collect();
        in_a_loop(params, before, &body)
    };
    let not = |why: &str| vec![format!("x: ld.global.f32 %v, [%at]: not counted, as {why}")];
    let came = |why: &str| not(&format!("its address comes from {why}"));
    let changes = "a number that does not change by one step each time round a loop";
    assert_eq!(said(&["mov.u32(i, t);"], &["add.u32(i, i, i);"])?, came(changes));
    assert_eq!(said(&["mov.u32(i, t);"], &["shl.b32(i, i, 1);"])?, came(changes));
    // A number loaded in the loop at one address, which each time round may load anew, and one each thread loads.
    let loaded = |at: &str| said(&["let g: u64;", at], &["ld.global.u32(i, [g]);", "add.u32(i, i, t);"]);
    assert_eq!(loaded("mov.u64(g, s);")?.last(), came("a value loaded from memory").first());
    let each = "its address comes from what each thread loads from memory";
    assert_eq!(loaded("mad.wide.u32(g, t, 4, s);")?.last(), not(each).first());
    // The way a thread came.
    let ways = [
        "setp.lt.u32(q, t, 16);",
        "if q {",
        "bra(other);",
        "}",
        "mov.u32(i, t);",
        "bra.uni(join);",
        "label(other);",
        "mov.u32(i, j);",
        "label(join);",
    ];
    assert_eq!(said(&[], &ways)?, came("a number that depends on the way a thread came"));
    let guarded = ["setp.lt.u32(q, t, 16);", "if q {", "mov.u32(i, t);", "}"];
    assert_eq!(said(&["mov.u32(i, 0);"], &guarded)?, came("an instruction under a guard"));
    // One that wraps whatever the launch is, as in a kernel that does not jump.
    let wraps = came("what `sub.u32` works out, which kernite does not follow");
    assert_eq!(said(&[], &["sub.u32(i, t, 1);"])?, wraps);
    // A number not followed as it comes into the loop, which the loop only adds to, says why it was not.
    let halved = came("what `shr.u32` works out, which kernite does not follow");
    assert_eq!(said(&["shr.u32(i, t, 1);"], &["add.u32(i, i, 4);"])?, halved);
    let growing = "its step from one thread to the next changes each time round";
    assert_eq!(said(&[], &["mul.lo.u32(i, j, t);"])?, not(growing));
    // After a loop, a number it counted.
    let after = [
        "let (t, j): (u32, u32);",
        "let at: u64;",
        "let v: f32;",
        "let more: pred;",
        "mov.u32(t, tid.x);",
        "mov.u32(j, 0);",
        "label(top);",
        "add.u32(j, j, 4);",
        "setp.lt.u32(more, j, 64);",
        "if more {",
        "bra(top);",
        "}",
        "add.u32(j, j, t);",
        "mad.wide.u32(at, j, 4, x);",
        "ld.global.f32(v, [at]);",
    ];
    let left = "x: ld.global.f32 %v, [%at]: not counted, as it goes on from where a loop before it left off";
    assert_eq!(lines(&whole("x: *const f32", &after)?).first(), Some(&left));
    // In a loop, after a loop inside it that counted the index up: the address is not followed round the loop around
    // the load, and the loop it goes on from is inside that one.
    let inner = [
        "mov.u32(i, t);",
        "label(inner);",
        "add.u32(i, i, 4);",
        "setp.lt.u32(q, i, 64);",
        "if q {",
        "bra(inner);",
        "}",
        "mad.wide.u32(at, i, 4, x);",
        "ld.global.f32(v, [at]);",
    ];
    let left = "x: ld.global.f32 %v, [%at]: not counted, as it goes on from where a loop inside left off";
    assert_eq!(lines(&round_a_loop("x: *const f32", &[], &inner)?).first(), Some(&left));
    // A loop that a jump enters in its middle.
    let entered = ["setp.eq.u32(q, t, 0);", "if q {", "bra(middle);", "}", "label(top);", "label(middle);"];
    let body = [&entered[..], &["ld.global.f32(v, [x]);", "setp.eq.u32(q, t, 1);", "if q {", "bra(top);", "}"]];
    let kernel = ["let t: u32;", "let v: f32;", "let q: pred;", "mov.u32(t, tid.x);"];
    let kernel: Vec<&str> = kernel.iter().chain(body.iter().flat_map(|part| part.iter())).copied().collect();
    let only = "kernite does not follow a loop that a jump enters in its middle: what its memory moves is not counted";
    assert_eq!(whole("x: *const f32", &kernel)?, [only]);
    Ok(())
}

/// A pointer with a load in a loop is not told how many times a byte of it is read, as its threads, at different
/// rounds, may read one byte; one whose loads a jump may skip, but in no loop, is told as if each ran. A load that no
/// way comes to has no line. Shared memory is counted round a loop too.
#[test]
fn a_pointer_a_loop_reads_is_not_told_and_shared_memory_is_counted_round_a_loop() -> Result {
    let looped = round_a_loop("x: *const f32", &["mad.wide.u32(at, t, 4, x);"], &["ld.global.f32(v, [at]);"])?;
    let in_loop = "x: not told how many times a byte is read, as a load of it is in a loop, and kernite does not \
                   know how many times a thread goes round it";
    assert_eq!(lines(&looped).last(), Some(&in_loop));
    let skipped = [
        "let t: u32;",
        "let at: u64;",
        "let v: f32;",
        "let q: pred;",
        "mov.u32(t, tid.x);",
        "mad.wide.u32(at, t, 4, x);",
        "setp.lt.u32(q, t, 4);",
        "if q {",
        "bra(end);",
        "}",
        "ld.global.f32(v, [at]);",
        "label(end);",
        "bra.uni(out);",
        "ld.global.f32(v, [at]);",
        "label(out);",
    ];
    let got = whole("x: *const f32", &skipped)?;
    let load = "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used";
    assert_eq!(lines(&got), [load, "x: each byte is read at most once by every block"]);
    // An address that the loop loses is still its pointer's, which is not told, and one worked out from two pointers is
    // neither's, and neither is told.
    let untold = |q: &str| format!("{q}: not told how many times a byte is read, as a load of it is not counted");
    let doubled = ["ld.global.f32(v, [at]);", "add.u64(at, at, at);"];
    let walked = round_a_loop("x: *const f32", &["mov.u64(at, x);"], &doubled)?;
    let lost = "x: ld.global.f32 %v, [%at]: not counted, as its address comes from what `add.u64` works out, which \
                kernite does not follow";
    assert_eq!(lines(&walked), [lost.to_string(), untold("x")]);
    let both = round_a_loop("x: *const f32, y: *const f32", &["add.u64(at, x, y);"], &["ld.global.f32(v, [at]);"])?;
    let lost = "ld.global.f32 %v, [%at]: not counted, as its address comes from what `add.u64` works out, which \
                kernite does not follow";
    assert_eq!(lines(&both), [lost.to_string(), untold("x"), untold("y")]);
    // A tile read down a column, each time round 4 bytes on, and one whose step from thread to thread grows.
    let tile = ["let tile: shared<[f32; 4096], 16>;", "mov.u32(i, tile);", "mad.lo.u32(i, t, 128, i);"];
    let banked = round_a_loop("n: u32", &tile, &["ld.shared.f32(v, [i]);", "add.u32(i, i, 4);"])?;
    let line = "ld.shared.f32 %v, [%i]: 32 times through the banks each time round, 4 on, 31 bank conflicts";
    assert_eq!(lines(&banked), [line]);
    let grown = round_a_loop("n: u32", &tile, &["mul.lo.u32(i, j, t);", "ld.shared.f32(v, [i]);"])?;
    let not = "ld.shared.f32 %v, [%i]: not counted, as its step from one thread to the next changes each time round";
    assert_eq!(lines(&grown), [not]);
    Ok(())
}

/// The report is comments, directly before the kernel's entry, and the only ones but the listing's first line: no line
/// of code says any of it.
#[test]
fn the_report_is_comments_before_its_kernel() -> Result {
    let listing = kernite::ptx_str(&at_index("f32", 4, &["let v: f32;", "ld.global.f32(v, [at]);"]))?;
    let lines: Vec<&str> = listing.lines().collect();
    let entry = lines.iter().position(|l| l.starts_with(".visible .entry k(")).ok_or("no entry")?;
    let mut report: Vec<&str> = lines[..entry].iter().rev().take_while(|l| l.starts_with("//")).copied().collect();
    report.reverse();
    assert_eq!(
        report,
        [
            "// A warp of 32 threads moves, in sectors of 32 bytes:",
            "//   x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used",
            "//   x: each byte is read at most once",
        ]
    );
    let others: Vec<&str> = lines.iter().filter(|l| l.starts_with("//") && !report.contains(l)).copied().collect();
    assert_eq!(others, ["// Written by kernite."]);
    assert!(lines.iter().filter(|l| !l.starts_with("//")).all(|l| !l.contains("sector") && !l.contains("warp")));
    Ok(())
}

/// A kernel with no access of global or of shared memory has no report, and nor has a function a kernel calls.
#[test]
fn a_kernel_that_moves_no_memory_has_no_report() -> Result {
    let src = format!(
        "{}{}",
        kernel("n: u32", &["let i: u32;", "global_index(i);"]),
        "extern \"ptx-func\" fn peek(x: u64) -> f32 {\n    let v: f32;\n    ld.global.f32(v, [x]);\n    ret(v);\n}\n"
    );
    let listing = kernite::ptx_str(&src)?;
    assert!(!listing.contains("A warp"), "{listing}");
    assert!(listing.contains(".func (.param .f32 peek_retval) peek("), "{listing}");
    Ok(())
}

/// `saxpy` of the examples, with no `unsafe`: kernite proves it safe, and it says what it moves as it does of the
/// kernel with `unsafe`, whose code it is.
#[test]
fn a_kernel_with_no_unsafe_says_what_it_moves_as_one_with_unsafe_does() -> Result {
    let safe = format!(
        "{}{GLOBAL_INDEX}",
        r#"pub extern "ptx-kernel" fn saxpy(a: f32, x: *const f32, y: *mut f32, n: u32) {
    let i: u32;
    global_index(i);
    let past: pred;
    setp.ge.u32(past, i, n);
    if past {
        ret();
    }
    let (at_x, at_y): (u64, u64);
    mad.wide.u32(at_x, i, 4, x);
    mad.wide.u32(at_y, i, 4, y);
    let (xi, yi): (f32, f32);
    ld.global.f32(xi, [at_x]);
    ld.global.f32(yi, [at_y]);
    fma.rn.f32(yi, a, xi, yi);
    st.global.f32([at_y], yi);
}
"#
    );
    let trusted = safe.replace("pub extern", "pub unsafe extern");
    let want = [
        HEAD,
        "  x: ld.global.f32 %xi, [%at_x]: 4 sectors for 128 bytes, all used",
        "  y: ld.global.f32 %yi, [%at_y]: 4 sectors for 128 bytes, all used",
        "  y: st.global.f32 [%at_y], %yi: 4 sectors for 128 bytes, all used",
        "  x: each byte is read at most once",
        "  y: each byte is read at most once",
    ];
    assert_eq!(report_of(&safe, "saxpy")?, want);
    assert_eq!(report_of(&trusted, "saxpy")?, want);
    Ok(())
}

/// A warp is counted as if each of its 32 threads ran an access, whatever guards it, and where a warp starts is a
/// multiple of 32 bytes from its pointer wherever kernite knows no better: what `ntid.x` multiplies is one, as a
/// block's threads are whole warps, and so is what another number of the launch's does.
#[test]
fn a_guarded_access_is_counted_for_every_thread_and_an_unknown_start_is_a_sector_s_start() -> Result {
    let guarded = whole(
        "x: *mut f32, n: u32",
        &[
            "let i: u32;",
            "global_index(i);",
            "let (p, at): (pred, u64);",
            "setp.lt.u32(p, i, n);",
            "mad.wide.u32(at, i, 4, x);",
            "if p {",
            "    st.global.f32([at], 1.0);",
            "}",
        ],
    )?;
    assert_eq!(lines(&guarded)[0], "x: @%p st.global.f32 [%at], 0f3F800000: 4 sectors for 128 bytes, all used");
    // `n` floats on: the launch gives where the warp starts, and kernite takes it to be a sector's start.
    let moved = whole(
        "x: *const f32, n: u32",
        &[
            "let (i, j): (u32, u32);",
            "global_index(i);",
            "add.u32(j, i, n);",
            "let (at, v): (u64, f32);",
            "mad.wide.u32(at, j, 4, x);",
            "ld.global.f32(v, [at]);",
        ],
    )?;
    assert_eq!(lines(&moved)[0], "x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes, all used");
    // A block's start that is 4 bytes from the last one's moves each warp's start by that: no one count is the
    // warps'.
    let skewed = whole(
        "x: *const f32",
        &[
            "let (b, t, k): (u32, u32, u32);",
            "mov.u32(b, ctaid.x);",
            "mov.u32(t, tid.x);",
            "add.u32(k, b, t);",
            "let (at, v): (u64, f32);",
            "mad.wide.u32(at, k, 4, x);",
            "ld.global.f32(v, [at]);",
        ],
    )?;
    assert_eq!(
        lines(&skewed)[0],
        "x: ld.global.f32 %v, [%at]: not counted, as the start of its warps moves by 4 bytes from one block to the next"
    );
    Ok(())
}

/// Where kernite does not follow an address it says what the address is: a number, what a function returns, what an
/// instruction works out that kernite does not follow, or memory the module declares; or what is wrong with its steps:
/// a product of the thread's index and the block's, or a step from one thread to the next that the launch gives.
#[test]
fn an_address_that_kernite_does_not_follow_is_told_as_what_it_is() -> Result {
    let loaded = "ld.global.f32 %v, [%at]: not counted, as its address";
    let unread = "x: not told how many times a byte is read, as a load of it is not counted";
    let cases: [(&[&str], Vec<String>); 7] = [
        // A number, where no pointer of the kernel's is.
        (
            &["let (at, v): (u64, f32);", "mov.u64(at, 4096);", "ld.global.f32(v, [at]);"],
            vec![format!("{loaded} is not an address of a pointer of the kernel's")],
        ),
        // What a function returns, which it is given a pointer to give back.
        (
            &["let (at, v): (u64, f32);", "call(at, address, x);", "ld.global.f32(v, [at]);"],
            vec![
                "x: call (%at), address, (%x): not counted, as kernite does not follow a function a kernel calls"
                    .into(),
                format!("{loaded} comes from what a function returns"),
                unread.into(),
            ],
        ),
        // A product of the thread's index and the block's.
        (
            &[
                "let (b, t, k): (u32, u32, u32);",
                "mov.u32(b, ctaid.x);",
                "mov.u32(t, tid.x);",
                "mul.lo.u32(k, b, t);",
                "let (at, v): (u64, f32);",
                "mad.wide.u32(at, k, 4, x);",
                "ld.global.f32(v, [at]);",
            ],
            vec![format!("x: {loaded} is not a sum of steps of its thread's index and its block's"), unread.into()],
        ),
        // A step from one thread to the next that the launch gives.
        (
            &[
                "let (t, s, k): (u32, u32, u32);",
                "mov.u32(t, tid.x);",
                "mov.u32(s, ntid.x);",
                "mul.lo.u32(k, t, s);",
                "let (at, v): (u64, f32);",
                "mad.wide.u32(at, k, 4, x);",
                "ld.global.f32(v, [at]);",
            ],
            vec![
                "x: ld.global.f32 %v, [%at]: not counted, as its step from one thread to the next is a number the \
                 launch gives"
                    .into(),
                unread.into(),
            ],
        ),
        // An address that an instruction under a guard may leave as it was.
        (
            &[
                "let (i, p): (u32, pred);",
                "global_index(i);",
                "setp.lt.u32(p, i, 100);",
                "let (at, v): (u64, f32);",
                "mov.u64(at, x);",
                "if p {",
                "    mad.wide.u32(at, i, 4, x);",
                "}",
                "ld.global.f32(v, [at]);",
            ],
            vec![format!("x: {loaded} comes from an instruction under a guard"), unread.into()],
        ),
        // What an instruction kernite does not follow works out.
        (
            &[
                "let (i, k): (u32, u32);",
                "global_index(i);",
                "div.u32(k, i, 2);",
                "let (at, v): (u64, f32);",
                "mad.wide.u32(at, k, 4, x);",
                "ld.global.f32(v, [at]);",
            ],
            vec![
                format!("x: {loaded} comes from what `div.u32` works out, which kernite does not follow"),
                unread.into(),
            ],
        ),
        // No access of global memory: no line.
        (&["let v: f32;", "mov.f32(v, 1.0);"], vec![]),
    ];
    for (body, want) in cases {
        let src = format!(
            "{}extern \"ptx-func\" fn address(x: u64) -> u64 {{\n    ret(x);\n}}\n",
            kernel("x: *const f32", body)
        );
        let got = report(&src)?;
        let want: Vec<&str> = want.iter().map(String::as_str).collect();
        assert_eq!(lines(&got), want, "{body:?}");
    }
    // Memory the module declares, which every kernel and the host reach, and which no pointer of the kernel's is to.
    let body = ["let v: u32;", "ld.global.u32(v, [COUNTS + 4]);", "st.global.u32([y], v);"];
    let got = report(&format!("pub static COUNTS: global<[u32; 16]>;\n{}", kernel("y: *mut u32", &body)))?;
    assert_eq!(
        lines(&got),
        [
            "ld.global.u32 %v, [COUNTS+4]: not counted, as it reaches memory that the module declares, which kernite \
             does not follow yet",
            "y: st.global.u32 [%y], %v: 1 sector for 4 bytes, an eighth used",
        ]
    );
    Ok(())
}

/// The first line of what a report says of shared memory.
const BANKED: &str = "A warp of 32 threads reaches shared memory, in 32 banks of 4 bytes:";

/// Kernel `k` of shared memory `tile`, whose thread of `tid.x` t has `a`, `step` bytes times t into it, and then
/// `access`.
fn of_a_tile(step: u32, access: &[&str]) -> String {
    let mad = format!("mad.lo.u32(a, t, {step}, a);");
    let mut body = vec![
        "let tile: shared<[f32; 2048], 16>;",
        "let (t, a): (u32, u32);",
        "mov.u32(t, tid.x);",
        "mov.u32(a, tile);",
        mad.as_str(),
        "let (v, w, x, y): (f32, f32, f32, f32);",
        "let (d, e): (f64, f64);",
        "let (b, c): (u32, u32);",
        "mov.f32(v, 0.0); mov.f32(w, 0.0); mov.f32(x, 0.0); mov.f32(y, 0.0);",
        "mov.f64(d, 0f64); mov.f64(e, 0f64); mov.u32(b, 0); mov.u32(c, 0);",
    ];
    body.extend(access);
    kernel("p: *const u32", &body)
}

/// How many times a warp's access passes through the banks of shared memory, as the listing says of each load and
/// store, in each case: the bytes from one thread's address to the next's, the access, and the line.
#[test]
fn a_warp_passes_through_the_banks_as_many_times_as_the_banks_of_its_threads_addresses_need() -> Result {
    #[rustfmt::skip]
    let cases: &[(u32, &str, &str)] = &[
        // A tile of 32 by 32 floats read down a column, `tile[tid.x * 32 + j]`, is in one bank.
        (128, "ld.shared.f32(v, [a + 12]);",
         "ld.shared.f32 %v, [%a+12]: 32 times through the banks, 31 bank conflicts"),
        (128, "st.shared.f32([a], v);", "st.shared.f32 [%a], %v: 32 times through the banks, 31 bank conflicts"),
        // Padded to 33, each thread's float is in a bank of its own; and along a row.
        (132, "ld.shared.f32(v, [a]);", "ld.shared.f32 %v, [%a]: once through the banks"),
        (4, "ld.shared.f32(v, [a]);", "ld.shared.f32 %v, [%a]: once through the banks"),
        (64, "ld.shared.f32(v, [a]);", "ld.shared.f32 %v, [%a]: 16 times through the banks, 15 bank conflicts"),
        // 16 and 8 bytes a thread pass 4 times and twice, as no conflict.
        (16, "ld.shared.v4.f32((v, w, x, y), [a]);",
         "ld.shared.v4.f32 {%v, %w, %x, %y}, [%a]: 4 times through the banks"),
        (16, "st.shared.v4.f32([a], (v, w, x, y));",
         "st.shared.v4.f32 [%a], {%v, %w, %x, %y}: 4 times through the banks"),
        (8, "ld.shared.f64(d, [a]);", "ld.shared.f64 %d, [%a]: twice through the banks"),
        (8, "st.shared.v2.f32([a], (v, w));", "st.shared.v2.f32 [%a], {%v, %w}: twice through the banks"),
        // Wide accesses down a column conflict as the words they reach do.
        (128, "ld.shared.f64(d, [a]);", "ld.shared.f64 %d, [%a]: 32 times through the banks, 30 bank conflicts"),
        (128, "st.shared.v4.f32([a], (v, w, x, y));",
         "st.shared.v4.f32 [%a], {%v, %w, %x, %y}: 32 times through the banks, 28 bank conflicts"),
        (32, "ld.shared.v4.f32((v, w, x, y), [a]);",
         "ld.shared.v4.f32 {%v, %w, %x, %y}, [%a]: 8 times through the banks, 4 bank conflicts"),
        // The two halves of a warp that loads 8 bytes a thread are served as one where each passes twice at most, and
        // a store's are not: every thread's own 8 bytes of `[tile]`.
        (0, "ld.shared.f64(d, [a]);", "ld.shared.f64 %d, [%a]: once through the banks"),
        (0, "st.shared.f64([a], d);", "st.shared.f64 [%a], %d: twice through the banks"),
        (0, "st.shared.v4.f32([a], (v, w, x, y));",
         "st.shared.v4.f32 [%a], {%v, %w, %x, %y}: 4 times through the banks"),
        (32, "ld.shared.f64(d, [a]);", "ld.shared.f64 %d, [%a]: 8 times through the banks, 6 bank conflicts"),
        // Every thread's the same word, and memory by its name or at an address that no thread's index moves.
        (0, "ld.shared.u32(b, [a]);", "ld.shared.u32 %b, [%a]: once through the banks"),
        (128, "ld.shared.u32(b, [tile + 16]);", "ld.shared.u32 %b, [tile+16]: once through the banks"),
        (4, "mov.u32(c, 64); ld.shared.u32(b, [c]);", "ld.shared.u32 %b, [%c]: once through the banks"),
        // Bytes: 32 threads 1 byte apart are in 8 or 9 words, a bank each, and 128 apart in one bank.
        (1, "ld.shared.u8(b, [a]);", "ld.shared.u8 %b, [%a]: once through the banks"),
        (128, "ld.shared.u8(b, [a]);", "ld.shared.u8 %b, [%a]: 32 times through the banks, 31 bank conflicts"),
        // A step down, and a number the kernel works out.
        (4, "sub.u32(c, a, t); sub.u32(c, c, t); ld.shared.f32(v, [c]);",
         "ld.shared.f32 %v, [%c]: once through the banks"),
        (4, "mul.lo.u32(c, t, 128); ld.shared.f32(v, [c]);",
         "ld.shared.f32 %v, [%c]: 32 times through the banks, 31 bank conflicts"),
        // `ldmatrix`: each matrix is 8 threads' rows of 16 bytes, served by itself.
        (16, "ldmatrix.sync.aligned.m8n8.x4.shared.b16((b, c, d_, e_), [a]);",
         "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%b, %c, %d_, %e_}, [%a]: 4 times through the banks"),
        (128, "ldmatrix.sync.aligned.m8n8.x1.shared.b16(b, [a]);",
         "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%b}, [%a]: 8 times through the banks, 7 bank conflicts"),
        // What kernite does not count says why.
        (4, "xor.b32(a, a, t); ld.shared.f32(v, [a]);",
         "ld.shared.f32 %v, [%a]: not counted, as its address comes from what `xor.b32` works out, which \
          kernite does not follow"),
        (4, "mov.u32(c, ntid.x); mad.lo.u32(a, t, c, a); ld.shared.f32(v, [a]);",
         "ld.shared.f32 %v, [%a]: not counted, as its step from one thread to the next is a number the launch gives"),
        (31, "ld.shared.u8(b, [a]);",
         "ld.shared.u8 %b, [%a]: not counted, as how many times depends on where in a word a warp starts"),
        (4, "mul.lo.u32(c, t, t); ld.shared.u32(b, [c]);",
         "ld.shared.u32 %b, [%c]: not counted, as its address is not a sum of steps of its thread's index and its \
          block's"),
        (4, "ld.shared.u32(b, [p]);",
         "ld.shared.u32 %b, [%p]: not counted, as its address is not one of shared memory that kernite follows"),
        (4, "mul.lo.u32(c, t, 65536); mul.lo.u32(c, c, 65536); ld.shared.u32(b, [c]);",
         "ld.shared.u32 %b, [%c]: not counted, as its step from one thread to the next is past all shared memory"),
    ];
    for &(step, access, line) in cases {
        let access: &[&str] = if access.contains("d_") { &["let (d_, e_): (u32, u32);", access] } else { &[access] };
        let report = report(&of_a_tile(step, access))?;
        assert_eq!(report.first().map(String::as_str), Some(BANKED), "{access:?}");
        assert!(lines(&report).contains(&line), "{step} {access:?}: {report:#?}");
    }
    Ok(())
}

/// What is not counted of shared memory says why, a thread that a guard may stop is counted as if it ran its access, a
/// load at a generic address has its line with global memory, and a kernel that jumps says that and no more.
#[test]
fn what_of_shared_memory_is_counted_as_if_run_or_not_counted_says_so() -> Result {
    let report_with = |access: &[&str]| report(&of_a_tile(4, access));
    // Under a guard, all 32 threads' addresses are counted.
    assert_eq!(
        report_with(&["let p: pred;", "setp.lt.u32(p, t, 8);", "if p {", "ld.shared.f32(v, [a]);", "}"])?,
        [BANKED, "  @%p_1 ld.shared.f32 %v, [%a]: once through the banks"]
    );
    // An `ldmatrix` at a generic address.
    let report_of_generic =
        report_with(&["let g: u64;", "cvta.shared.u64(g, tile);", "ldmatrix.sync.aligned.m8n8.x1.b16(b, [g]);"])?;
    assert_eq!(
        lines(&report_of_generic),
        ["ldmatrix.sync.aligned.m8n8.x1.b16 {%b}, [%g]: not counted, as it reaches shared memory by a generic \
             address, which kernite does not follow"]
    );
    // A load at a generic address has its line with global memory's, and no line of the banks'.
    let report_of_load = report_with(&["let g: u64;", "cvta.shared.u64(g, tile);", "ld.f32(v, [g]);"])?;
    assert_eq!(report_of_load.first().map(String::as_str), Some(HEAD));
    assert!(!report_of_load.iter().any(|l| l == BANKED), "{report_of_load:#?}");
    // A kernel that jumps, of shared memory alone.
    assert_eq!(
        report_with(&["label(top);", "ld.shared.f32(v, [a]);", "bra.uni(top);"])?,
        [BANKED, "  ld.shared.f32 %v, [%a]: once through the banks, the same each time round"]
    );
    Ok(())
}
