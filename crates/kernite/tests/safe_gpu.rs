//! A GPU kernel that is no `unsafe fn`: kernite proves, as its instructions come, that each load and store reaches one
//! whole element, inside the memory it is lent, at its alignment, that no two threads write one address, and that none
//! reads what another writes. What the proof leaves for the launch, a count of elements say, the host checks before the
//! kernel runs, and the kernel's code says it. What kernite cannot prove it refuses, at the first instruction or
//! operand it cannot, and says that the kernel is then an `unsafe fn`, which compiles as it always has.

use kernite::{Quantity, Requirement, Why};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// The helper that `saxpy` of the examples calls: this thread's index among all the grid's.
const GLOBAL_INDEX: &str = r#"
fn global_index(i: u32) {
    let (block, size, thread): (u32, u32, u32);
    mov.u32(block, ctaid.x);
    mov.u32(size, ntid.x);
    mov.u32(thread, tid.x);
    mad.lo.u32(i, block, size, thread);
}
"#;

/// A function a kernel may call if it is an `unsafe fn`.
const ONE: &str = "extern \"ptx-func\" fn one(a: u32) -> u32 {\n    ret(a);\n}\n";

/// The lines that give a thread its index `i` among all the grid's, and end it where `i` is not below `n`.
const BELOW_N: [&str; 7] =
    ["let i: u32;", "global_index(i);", "let past: pred;", "setp.ge.u32(past, i, n);", "if past {", "    ret();", "}"];

/// `saxpy` of the examples, with no `unsafe`.
const SAXPY: &str = r#"pub extern "ptx-kernel" fn saxpy(a: f32, x: *const f32, y: *mut f32, n: u32) {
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
"#;

/// Kernel `k`, with no `unsafe`, of parameters `params` and body `lines`, one to a line, 4 columns in.
fn kernel(params: &str, lines: &[&str]) -> String {
    let body: String = lines.iter().map(|l| format!("    {l}\n")).collect();
    format!("pub extern \"ptx-kernel\" fn k({params}) {{\n{body}}}\n")
}

/// [`BELOW_N`] and then `lines`.
fn below_n(lines: &[&'static str]) -> Vec<&'static str> {
    BELOW_N.iter().chain(lines).copied().collect()
}

/// `kernel` and the helper `global_index`, with `extra` before them.
fn module(extra: &str, kernel: &str) -> String {
    format!("{extra}{kernel}{GLOBAL_INDEX}")
}

/// `src` with `unsafe` before each `extern "ptx-kernel"`: its kernels are `unsafe fn`s.
fn trusted(src: &str) -> String {
    src.replace("pub extern \"ptx-kernel\"", "pub unsafe extern \"ptx-kernel\"")
}

/// A module of kernel `k`, with no `unsafe`, whose threads each have an index `i` below `n`, which `access` uses as the
/// address `at` of `scale` bytes from the thread before it, from the pointer `y` to `ptr`s.
fn vector(ptr: &str, scale: u32, access: &[&str]) -> String {
    let at = format!("mad.wide.u32(at, i, {scale}, y);");
    let lines: Vec<&str> = BELOW_N.iter().copied().chain(["let at: u64;", &at]).chain(access.iter().copied()).collect();
    module("", &kernel(&format!("y: *mut {ptr}, n: u32"), &lines))
}

/// What the error of a kernel that does `what`, which kernite cannot prove safe, says.
fn cannot(what: &str) -> String {
    format!("{what}, and kernite cannot prove that this is safe, so a kernel that does is an `unsafe fn`")
}

/// A condition on a launch as one line: its sums, `or` between them, each of terms, a factor and the quantities
/// multiplied by it, and what it keeps.
fn show(r: &Requirement) -> String {
    let sum = |terms: &Vec<(i128, Vec<Quantity>)>| {
        let terms = terms.iter().map(|(factor, quantities)| {
            let each = quantities.iter().map(|q| format!("{q:?}"));
            std::iter::once(factor.to_string()).chain(each).collect::<Vec<_>>().join("*")
        });
        format!("{} >= 0", terms.collect::<Vec<_>>().join(" + "))
    };
    let sums: Vec<String> = r.sums.iter().map(sum).collect();
    match r.why {
        Why::Aligned(..) | Why::Along(_) | Why::Warps | Why::Rows | Why::Cluster(_) => format!("{:?}", r.why),
        why => format!("{} ({why:?})", sums.join(" or ")),
    }
}

/// What a launch of kernel `name` of `src` must hold, or the error where kernite cannot prove the kernel safe.
fn requires(src: &str, name: &str) -> Result<Vec<String>, String> {
    let module = kernite::lang::parse(src).map_err(|e| e.at(src))?;
    let f = kernite::function(&module, name).ok_or("no such function")?;
    let compiled = kernite::ptx(&module, f, &[], "").map_err(|e| e.at(src))?;
    Ok(compiled.code.requires.iter().map(show).collect())
}

/// Where `needle` first is in `src`, as `line:column`.
fn place(src: &str, needle: &str) -> Result<String> {
    let (line, text) = src.lines().enumerate().find(|(_, l)| l.contains(needle)).ok_or("no such text")?;
    Ok(format!("{}:{}", line + 1, text.find(needle).ok_or("no such text")? + 1))
}

/// A load of memory lent to be read may go through the non-coherent cache, which keeps what no thread writes.
#[test]
fn a_load_of_a_const_pointers_memory_may_go_through_the_non_coherent_cache() -> Result {
    let src = module("", &SAXPY.replace("ld.global.f32(xi, [at_x])", "ld.global.nc.f32(xi, [at_x])"));
    assert!(src.contains("ld.global.nc.f32"), "{src}");
    assert_eq!(
        requires(&src, "saxpy")?,
        ["-1*Param(3) + 1*Len(1) >= 0 (Inside(1))", "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))"]
    );
    Ok(())
}

/// A cache policy reaches no memory, and a load or a store takes it as a hint, which changes where L2 keeps bytes and
/// never what the access moves: each form of `createpolicy` is safe, a range's at an address of a pointer's too, and so
/// is a load that takes a policy, one made of any 64 bits by `createpolicy.cvt` too.
#[test]
fn a_kernel_may_make_a_cache_policy_and_load_under_it() -> Result {
    let forms = [
        "createpolicy.fractional.L2__evict_first.b64(policy, 1.0);",
        "createpolicy.fractional.L2__evict_last.L2__evict_unchanged.b64(policy, 0.5);",
        "createpolicy.range.global.L2__evict_last.b64(policy, [x], 128, 256);",
        "createpolicy.cvt.L2.b64(policy, 0);",
    ];
    for made in forms {
        let load = format!("let policy: b64;\n    {made}\n    ld.global.L2__cache_hint.f32(xi, [at_x], policy);");
        let src = module("", &SAXPY.replace("ld.global.f32(xi, [at_x]);", &load));
        assert!(src.contains("L2__cache_hint.f32"), "{src}");
        assert_eq!(
            requires(&src, "saxpy")?,
            ["-1*Param(3) + 1*Len(1) >= 0 (Inside(1))", "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))"],
            "{made}"
        );
    }
    Ok(())
}

/// A gather: each thread loads an index, and reads the element at it of other memory, which a compare keeps inside.
const GATHER: &str = r#"pub extern "ptx-kernel" fn gather(ids: *const u32, x: *const f32, y: *mut f32, n: u32, m: u32) {
    let i: u32;
    global_index(i);
    let past: pred;
    setp.ge.u32(past, i, n);
    if past {
        ret();
    }
    let at: u64;
    mad.wide.u32(at, i, 4, ids);
    let e: u32;
    ld.global.nc.u32(e, [at]);
    let wrong: pred;
    setp.ge.u32(wrong, e, m);
    if wrong {
        ret();
    }
    let (from, to): (u64, u64);
    mad.wide.u32(from, e, 4, x);
    mad.wide.u32(to, i, 4, y);
    let v: f32;
    ld.global.nc.f32(v, [from]);
    st.global.f32([to], v);
}
"#;

/// A number a thread loads may be any, so the proof follows it where a compare bounds it: a read of memory lent to be
/// read at it is inside where the compare keeps it, and the arithmetic on it does not wrap where the compares keep it.
#[test]
fn a_thread_may_read_at_an_index_it_loaded_that_a_compare_bounds() -> Result {
    let src = module("", GATHER);
    assert_eq!(
        requires(&src, "gather")?,
        [
            "-1*Param(3) + 1*Len(0) >= 0 (Inside(0))",
            "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))",
            "-1*Param(4) + 1*Len(1) >= 0 (Inside(1))"
        ]
    );
    // Rows of `cols` floats: the row `e` that each thread loaded, and the column that the thread's index in its block
    // says, which a compare keeps below `cols`.
    let column = "let (c, k): (u32, u32);\n    mov.u32(c, tid.x);\n    let wide: pred;\n    \
                  setp.ge.u32(wide, c, cols);\n    if wide {\n        ret();\n    }";
    let rows = module(
        "",
        &GATHER
            .replace("n: u32, m: u32)", "n: u32, m: u32, cols: u32)")
            .replace("let (from, to): (u64, u64);", &format!("let (from, to): (u64, u64);\n    {column}"))
            .replace("mad.wide.u32(from, e, 4, x);", "mad.lo.u32(k, e, cols, c);\n    mad.wide.u32(from, k, 4, x);"),
    );
    // The launch holds that `e * cols + c` fits in 32 bits, and that `x` has as many rows as `m` says.
    assert_eq!(
        requires(&rows, "gather")?,
        [
            "-1*Param(3) + 1*Len(0) >= 0 (Inside(0))",
            "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))",
            "-1*Threads(0) + -1*Param(4)*Param(5) + 1*Param(5) + 4294967296 >= 0 or -1*Param(3) + \
             -1*Param(4)*Param(5) + 1*Param(5) + 4294967296 >= 0 or -1*Param(4)*Param(5) + 4294967296 >= 0 (Fits)",
            "-1*Threads(0) + -1*Param(4)*Param(5) + 1*Param(5) + 1*Len(1) >= 0 or -1*Param(3) + -1*Param(4)*Param(5) + \
             1*Param(5) + 1*Len(1) >= 0 or -1*Param(4)*Param(5) + 1*Len(1) >= 0 (Inside(1))"
        ]
    );
    Ok(())
}

/// An integer that `div`, `rem`, `and`, `shr` or `selp` works out, which the proof does not follow, it takes as any
/// number, as one a thread loads: a read at it is inside where a compare keeps it, and refused where none does.
#[test]
fn a_thread_may_read_at_an_index_of_div_or_rem_that_a_compare_bounds() -> Result {
    let k = GATHER
        .replace("fn gather(ids: *const u32, ", "fn k(")
        .replace("    let at: u64;\n    mad.wide.u32(at, i, 4, ids);\n", "")
        .replace("ld.global.nc.u32(e, [at]);", "rem.u32(e, i, m);");
    assert_eq!(
        requires(&module("", &k), "k")?,
        ["-1*Param(2) + 1*Len(1) >= 0 (Inside(1))", "-1*Param(3) + 1*Len(0) >= 0 (Inside(0))"]
    );
    for op in ["div.u32(e, i, 3);", "and.b32(e, i, 255);", "shr.u32(e, i, 2);"] {
        let k = k.replace("rem.u32(e, i, m);", op);
        requires(&module("", &k), "k").map_err(|e| format!("{op}: {e}"))?;
    }
    let bound = "    let wrong: pred;\n    setp.ge.u32(wrong, e, m);\n    if wrong {\n        ret();\n    }\n";
    let unbound = "`ld.global.nc.f32` reaches an element at an index that no compare keeps below the memory's length";
    refused(&module("", &k.replace(bound, "")), "[from]", unbound)?;
    // What `selp` chooses is a number as well, whatever its predicate is of, a compare of a compare say: one compare of
    // it then keeps out the threads that the predicate does.
    let chosen = "let own: pred;\n    setp.lt.u32(own, i, 7);\n    setp.ge.and.u32(own, i, 3, own);\n    \
                  selp.u32(e, i, m, own);";
    let k = k.replace("rem.u32(e, i, m);", chosen);
    assert_eq!(
        requires(&module("", &k), "k")?,
        ["-1*Param(2) + 1*Len(1) >= 0 (Inside(1))", "-1*Param(3) + 1*Len(0) >= 0 (Inside(0))"]
    );
    refused(&module("", &k.replace(bound, "")), "[from]", unbound)?;
    // An address that it chooses is none of one pointer's, and a number of an operand that is not followed is not.
    let lost =
        "`ld.global.nc.f32` reaches memory at an address that kernite cannot follow to a pointer of the kernel's";
    let from = "ld.global.nc.f32(";
    let either = k.replacen(from, &format!("selp.u64(from, from, to, own);\n    {from}"), 1);
    assert_ne!(either, k);
    refused(&module("", &either), "[from]", lost)?;
    let guarded = k.replace(
        "selp.u32(e, i, m, own);",
        "mov.u32(e, 0);\n    if own {\n        mov.u32(e, i);\n    }\n    selp.u32(e, e, m, own);",
    );
    refused(&module("", &guarded), "[from]", lost)
}

/// What `and` makes of a number known now is at most that number, with no compare: a read at it asks the launch for as
/// many elements and one more, or is inside a variable of shared memory that has them, and arithmetic on it does not
/// wrap. Of a number not known now, under a guard, which may leave what the register held, or written again after, it is
/// any number still.
#[test]
fn what_and_makes_of_a_number_known_now_is_at_most_that_number() -> Result {
    let bound = "    let wrong: pred;\n    setp.ge.u32(wrong, e, m);\n    if wrong {\n        ret();\n    }\n";
    let k = GATHER.replace("fn gather(", "fn k(").replace(bound, "");
    let made = |lines: &str| module("", &k.replace("ld.global.nc.u32(e, [at]);", lines));
    for (lines, elements) in [
        ("and.b32(e, i, 255);", 256),
        ("and.b32(e, 255, i);", 256),
        ("and.b32(e, i, 255);\n    mad.lo.u32(e, e, 3, 1);", 767),
        ("ld.global.nc.u32(e, [at]);\n    and.b32(e, e, 24);", 25),
    ] {
        let inside = format!("1*Len(1) + -{elements} >= 0 (Inside(1))");
        assert!(requires(&made(lines), "k")?.contains(&inside), "{lines}: {:?}", requires(&made(lines), "k")?);
    }
    let unbound = "`ld.global.nc.f32` reaches an element at an index that no compare keeps below the memory's length";
    for lines in ["and.b32(e, i, m);", "and.b32(e, i, 255);\n    ld.global.nc.u32(e, [at]);", "or.b32(e, i, 255);"] {
        refused(&made(lines), "[from]", unbound).map_err(|e| format!("{lines}: {e}"))?;
    }
    let guarded = "mov.u32(e, 0);\n    let low: pred;\n    setp.lt.u32(low, i, m);\n    if low {\n        \
                   and.b32(e, i, 255);\n    }";
    let lost =
        "`ld.global.nc.f32` reaches memory at an address that kernite cannot follow to a pointer of the kernel's";
    refused(&made(guarded), "[from]", lost)?;
    // Each thread writes its own of 8 words, and then reads that of the thread its index is, `and` 7: a block of 16
    // threads reads inside the 8, with no compare and nothing asked of the launch.
    let tile = |mask: u32| {
        let read = format!("and.b32(j, t, {mask});");
        let lines = [
            "let tile: shared<[u32; 8]>;",
            "let (t, j, v): (u32, u32, u32);",
            "mov.u32(t, tid.x);",
            &read,
            "mov.u32(v, tile);",
            "mad.lo.u32(j, j, 4, v);",
            "ld.shared.u32(v, [j]);",
        ];
        kernel("", &lines)
    };
    assert_eq!(requires(&tile(7), "k")?, Vec::<String>::new());
    let outside = "`ld.shared.u32` reaches memory before it starts, or past where it ends, whatever the launch is";
    refused(&tile(8), "[j]", outside)
}

/// A number a thread loaded is bounded by the compares on it alone: a read at it that no compare keeps inside is
/// refused, and so is arithmetic on it that none keeps from wrapping, a write at it, which another thread may make too,
/// and a read of memory the kernel writes at it. What a load under a guard leaves is not followed, as it may be what
/// the register held before; what two ways to a join leave different, one loaded and one not, is any number, which the
/// compare bounds as it bounds a loaded one, and a read at it that no compare keeps inside is refused.
#[test]
fn a_number_a_thread_loaded_is_bounded_by_the_compares_on_it_alone() -> Result {
    let k = GATHER.replace("fn gather(", "fn k(");
    let bound = "    let wrong: pred;\n    setp.ge.u32(wrong, e, m);\n    if wrong {\n        ret();\n    }\n";
    let unbounded = k.replace(bound, "");
    let unbound = "`ld.global.nc.f32` reaches an element at an index that no compare keeps below the memory's length";
    refused(&module("", &unbounded), "[from]", unbound)?;
    let wrapped = k.replace(bound, &format!("    add.u32(e, e, 1);\n{bound}"));
    let wraps = "`add.u32` works out a number that no compare keeps from wrapping past what 32 bits hold";
    refused(&module("", &wrapped), "u32(e, e, 1)", wraps)?;
    // It may wrap where `shr` alone reads it, whose number the compare bounds.
    let hashed = k.replace(bound, &format!("    mul.lo.u32(e, e, 0x9e37_79b1);\n    shr.u32(e, e, 12);\n{bound}"));
    assert_eq!(requires(&module("", &hashed), "k")?, requires(&module("", &k), "k")?);
    let unshifted = hashed.replace("    shr.u32(e, e, 12);\n", "");
    refused(&module("", &unshifted), "u32(e, e, 0x9e37", &wraps.replace("add.u32", "mul.lo.u32"))?;
    let written = k.replace("mad.wide.u32(to, i, 4, y);", "mad.wide.u32(to, e, 4, y);");
    refused(&module("", &written), "[to]", "`st.global.f32` writes at an address that is not only its thread's")?;
    let back =
        "let back: u64;\n    mad.wide.u32(back, e, 4, y);\n    ld.global.f32(v, [back]);\n    st.global.f32([to], v);";
    let read = k.replace("st.global.f32([to], v);", back);
    let reads = "`ld.global.f32` reads memory the kernel may write, at an address that is not only its thread's";
    refused(&module("", &read), "[back]", reads)?;
    let guarded = k.replace(
        "    ld.global.nc.u32(e, [at]);",
        "    mov.u32(e, 0);\n    if wrong {\n        ld.global.nc.u32(e, [at]);\n    }",
    );
    let guarded = guarded
        .replace("    let e: u32;", "    let e: u32;\n    let wrong: pred;\n    setp.ge.u32(wrong, i, m);")
        .replacen("    let wrong: pred;\n    setp.ge.u32(wrong, e, m);", "    setp.ge.u32(wrong, e, m);", 1);
    let lost =
        "`ld.global.nc.f32` reaches memory at an address that kernite cannot follow to a pointer of the kernel's";
    refused(&module("", &guarded), "[from]", lost)?;
    let gathered = requires(&module("", &k), "k")?;
    let joined = guarded.replace(
        "    mov.u32(e, 0);\n    if wrong {\n        ld.global.nc.u32(e, [at]);\n    }",
        "    mov.u32(e, m);\n    if wrong {\n        bra(joined);\n    }\n    ld.global.nc.u32(e, [at]);\n    \
         label(joined);",
    );
    // The load past the jump reaches `ids` where `i` is below `n` and below `m`.
    let ids = "-1*Param(3) + 1*Len(0) >= 0 or -1*Param(4) + 1*Len(0) >= 0 (Inside(0))";
    let rest = gathered.iter().filter(|r| !r.ends_with("(Inside(0))")).cloned();
    assert_eq!(requires(&module("", &joined), "k")?, rest.chain([ids.to_string()]).collect::<Vec<_>>());
    let bound = "    setp.ge.u32(wrong, e, m);\n    if wrong {\n        ret();\n    }\n";
    refused(&module("", &joined.replace(bound, "")), "[from]", unbound)?;
    Ok(())
}

/// Each thread's float of `x`, and the sum of its warp's, into `y`: the threads of a warp add theirs by shuffles, each a
/// step of a butterfly, so that each has the sum. A thread past `n` adds 0, and stores nothing.
const WARP_SUM: &str = r#"pub extern "ptx-kernel" fn k(x: *const f32, y: *mut f32, n: u32) {
    let i: u32;
    global_index(i);
    let inside: pred;
    setp.lt.u32(inside, i, n);
    let (at_x, at_y): (u64, u64);
    mad.wide.u32(at_x, i, 4, x);
    mad.wide.u32(at_y, i, 4, y);
    let (v, w): (f32, f32);
    mov.f32(v, 0.0);
    if inside {
        ld.global.f32(v, [at_x]);
    }
    shfl.sync.bfly.b32(w, v, 16, 31, 0xffffffff);
    add.rn.f32(v, v, w);
    shfl.sync.bfly.b32(w, v, 8, 31, 0xffffffff);
    add.rn.f32(v, v, w);
    shfl.sync.bfly.b32(w, v, 4, 31, 0xffffffff);
    add.rn.f32(v, v, w);
    shfl.sync.bfly.b32(w, v, 2, 31, 0xffffffff);
    add.rn.f32(v, v, w);
    shfl.sync.bfly.b32(w, v, 1, 31, 0xffffffff);
    add.rn.f32(v, v, w);
    if inside {
        st.global.f32([at_y], v);
    }
}
"#;

/// A kernel whose warps work together on their registers is safe where every thread of its block reaches each such
/// instruction, with every lane of its warp, and the launch gives each block whole warps; `ldmatrix` and `stmatrix`
/// move rows of shared memory, each thread's 16 bytes at the address it gives, which are held as its own.
#[test]
fn the_threads_of_a_warp_may_work_together_where_each_reaches_the_instruction() -> Result {
    let src = module("", WARP_SUM);
    assert_eq!(
        requires(&src, "k")?,
        ["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))", "Warps"]
    );
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    let rows = |load: &str| {
        kernel(
            "y: *mut u32, n: u32",
            &[
                "let tile: shared<[u32; 1024], 16>;",
                "let (t, base, row, i): (u32, u32, u32, u32);",
                "mov.u32(t, tid.x);",
                "mov.u32(base, tile);",
                "mad.lo.u32(row, t, 16, base);",
                "let (a, b, c, d): (u32, u32, u32, u32);",
                "mov.u32(a, 1);",
                "mov.u32(b, 2);",
                "mov.u32(c, 3);",
                "mov.u32(d, 4);",
                "stmatrix.sync.aligned.m8n8.x4.shared.b16([row], (a, b, c, d));",
                "bar.sync(0);",
                load,
                "global_index(i);",
                "let inside: pred;",
                "setp.lt.u32(inside, i, n);",
                "let at: u64;",
                "mad.wide.u32(at, i, 4, y);",
                "if inside {",
                "    st.global.u32([at], a);",
                "}",
            ],
        )
    };
    // The matrix multiply of a warp's threads, of registers alone.
    let mma = kernel(
        "n: u32",
        &[
            "let (a, b, c, d, e, f): (b32, b32, b32, b32, b32, b32);",
            "mov.b32(a, n); mov.b32(b, n); mov.b32(c, n); mov.b32(d, n); mov.b32(e, n); mov.b32(f, n);",
            "let (p, q, r, s): (f32, f32, f32, f32);",
            "mov.f32(p, 0.0); mov.f32(q, 0.0); mov.f32(r, 0.0); mov.f32(s, 0.0);",
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32((p, q, r, s), (a, b, c, d), (e, f), (p, q, r, s));",
        ],
    );
    assert_eq!(requires(&module("", &mma), "k")?, ["Warps"]);
    let src = module("", &rows("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16((a, b, c, d), [row]);"));
    assert_eq!(
        requires(&src, "k")?,
        ["-1*Threads(0) + 256 >= 0 (SharedInside)", "-1*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Warps"]
    );
    Ok(())
}

/// An instruction of a warp's is refused where a thread of its warp may not reach it, under a guard or after a thread
/// of its block ended, or where its mask leaves out a lane; a row that `stmatrix` writes that another thread may reach
/// races; and a matrix of another shape, and one at a generic address, are refused.
#[test]
fn an_instruction_of_a_warps_that_a_thread_may_not_reach_is_refused() -> Result {
    let first = "shfl.sync.bfly.b32(w, v, 16, 31, 0xffffffff);";
    let some = WARP_SUM.replacen("16, 31, 0xffffffff", "16, 31, 0xffff", 1);
    let mask = "`shfl.sync.bfly.b32` takes a mask of lanes that may leave out a thread of its warp, where kernite proves \
                safe one of all 32, `0xffffffff`";
    refused(&module("", &some), "0xffff)", mask)?;
    let guarded = WARP_SUM.replacen("mov.f32(v, 0.0);", "mov.f32(v, 0.0);\n    mov.f32(w, 0.0);", 1).replacen(
        first,
        &format!("if inside {{\n        {first}\n    }}"),
        1,
    );
    let guard = "`shfl.sync.bfly.b32` runs under a guard, so that a thread of its warp may not reach it";
    refused(&module("", &guarded), "b32(w, v, 16", guard)?;
    let ended = WARP_SUM.replacen(
        "    mov.f32(v, 0.0);\n",
        "    mov.f32(v, 0.0);\n    if !inside {\n        ret();\n    }\n",
        1,
    );
    let after = "`shfl.sync.bfly.b32` comes after a guard that ends some threads of a warp and not others, which would \
                 not reach it";
    refused(&module("", &ended), "b32(w, v, 16", after)?;
    let stored = |row: &str, name: &str| {
        kernel(
            "",
            &[
                "let tile: shared<[u32; 1024], 16>;",
                "let (t, base, row): (u32, u32, u32);",
                "mov.u32(t, tid.x);",
                "mov.u32(base, tile);",
                row,
                "let (a, b, c, d): (u32, u32, u32, u32);",
                "mov.u32(a, 1);",
                "mov.u32(b, 2);",
                "mov.u32(c, 3);",
                "mov.u32(d, 4);",
                name,
            ],
        )
    };
    let own = "mad.lo.u32(row, t, 16, base);";
    let x4 = "stmatrix.sync.aligned.m8n8.x4.shared.b16([row], (a, b, c, d));";
    let one = stored("mov.u32(row, base);", x4);
    let races = "`stmatrix.sync.aligned.m8n8.x4.shared.b16` writes a word of shared memory that another thread of its \
                 block may reach between the same barriers";
    refused(&module("", &one), "[row]", races)?;
    let generic = stored(own, &x4.replace(".shared.b16", ".b16"));
    let at =
        "`stmatrix.sync.aligned.m8n8.x4.b16` reaches memory by a generic address, which may be global or local memory";
    refused(&module("", &generic), "b16([row]", at)?;
    let bytes = stored(own, "stmatrix.sync.aligned.m16n8.x1.trans.shared.b8([row], a);");
    let shape = "`stmatrix.sync.aligned.m16n8.x1.trans.shared.b8` moves the rows of a matrix of another shape than \
                 `.m8n8` of `.b16`, which kernite does not follow";
    refused(&module("", &bytes), "b8([row]", shape)?;
    Ok(())
}

/// [`WARP_SUM`] with its warps' sums made by the threads that the lines `parts` let through: those that do not jump
/// past them to `label(summed)`, or that a guarded end of the lines leaves.
fn warps_of(parts: &[&str]) -> String {
    let (start, end) = ("    shfl.sync.bfly.b32(w, v, 16", "    if inside {\n        st.global");
    let Some((before, rest)) = WARP_SUM.split_once(start) else { return String::new() };
    let Some((sums, after)) = rest.split_once(end) else { return String::new() };
    let parts: String = parts.iter().map(|l| format!("    {l}\n")).collect();
    let label = if parts.contains("bra(summed)") { "    label(summed);\n" } else { "" };
    format!("{before}{parts}{start}{sums}{label}{end}{after}")
}

/// The threads of a warp may work together past a compare that parts the threads of a block by warps, of the index
/// along x with a multiple of 32 or of the index along y, where the launch gives each block whole warps along x, so
/// that each warp is of one row and takes one way. A compare that parts a warp is refused, as a barrier past one that
/// parts a block is.
#[test]
fn the_threads_of_a_warp_may_work_together_past_a_compare_that_parts_a_block_by_warps() -> Result {
    let index = |axis: &str| format!("mov.u32(t, tid.{axis});");
    let skip = |axis: &str, setp: &str| {
        warps_of(&["let t: u32;", &index(axis), "let skip: pred;", setp, "if skip {", "    bra(summed);", "}"])
    };
    let ended =
        |setp: &str| warps_of(&["let t: u32;", &index("x"), "let past: pred;", setp, "if past {", "    ret();", "}"]);
    let accepted =
        ["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))", "Warps", "Rows"];
    for src in [
        skip("x", "setp.ge.u32(skip, t, 32);"),
        skip("x", "setp.gt.u32(skip, t, 63);"),
        skip("x", "setp.lt.u32(skip, t, 64);"),
        skip("y", "setp.ge.u32(skip, t, 1);"),
        ended("setp.ge.u32(past, t, 32);"),
    ] {
        let src = module("", &src);
        assert_eq!(requires(&src, "k")?, accepted, "{src}");
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    }
    let often = "`shfl.sync.bfly.b32` is on the way of a jump that not every thread of its warp takes alike, so that \
                 they may not all reach it as often";
    for setp in ["setp.ge.u32(skip, t, 16);", "setp.gt.u32(skip, t, 32);", "setp.ne.u32(skip, t, 0);"] {
        refused(&module("", &skip("x", setp)), "b32(w, v, 16", often)?;
    }
    let ends = "`shfl.sync.bfly.b32` comes after a guard that ends some threads of a warp and not others, which would \
                not reach it";
    refused(&module("", &ended("setp.ge.u32(past, t, 48);")), "b32(w, v, 16", ends)?;
    let barrier = skip("x", "setp.ge.u32(skip, t, 32);").replacen("    shfl", "    bar.sync(0);\n    shfl", 1);
    let block = "`bar.sync` is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often";
    refused(&module("", &barrier), "sync(0)", block)?;
    Ok(())
}

/// What a vote answers the threads of its warp have the same, and what registers alone work out from it: a jump on it
/// parts a block by warps of any shape, so that the launch gives whole warps, and no more of its grid, and a warp may
/// go round a loop as often as its threads vote to. One on a number that no vote answered parts a warp, and one on a
/// vote's answer a block, whose barrier is refused past it.
#[test]
fn the_threads_of_a_warp_may_work_together_past_a_jump_on_what_they_voted() -> Result {
    let vote = "vote.sync.ballot.b32(lanes, some, 0xffffffff);";
    let skip = |lines: &[&str]| {
        let head = ["let lanes: u32;", "let some: pred;", "setp.lt.u32(some, i, n);"];
        warps_of(&[&head, lines, &["if some {", "    bra(summed);", "}"]].concat())
    };
    let none = "setp.eq.u32(some, lanes, 0);";
    let accepted = ["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))", "Warps"];
    let ended =
        skip(&[vote, none]).replace("        bra(summed);", "        ret();").replace("    label(summed);\n", "");
    // The warps add their floats until no thread of theirs has a bit left of `i % 4`.
    let rounds = warps_of(&[
        "let (left, lanes): (u32, u32);",
        "let some: pred;",
        "and.b32(left, i, 3);",
        "label(again);",
    ])
    .replace(
        "    if inside {\n        st.global",
        &format!(
            "    setp.gt.u32(some, left, 0);\n    {vote}\n    shr.u32(left, left, 1);\n    setp.ne.u32(some, lanes, \
                 0);\n    if some {{\n        bra(again);\n    }}\n    if inside {{\n        st.global"
        ),
    );
    for src in [skip(&[vote, none]), skip(&[vote, "popc.b32(lanes, lanes);", none]), ended, rounds] {
        let src = module("", &src);
        assert_eq!(requires(&src, "k")?, accepted, "{src}");
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    }
    let often = "`shfl.sync.bfly.b32` is on the way of a jump that not every thread of its warp takes alike, so that \
                 they may not all reach it as often";
    for lines in [&["popc.b32(lanes, i);", none][..], &[vote, "xor.b32(lanes, lanes, i);", none], &[vote]] {
        refused(&module("", &skip(lines)), "b32(w, v, 16", often)?;
    }
    let block = "`bar.sync` is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often";
    let barrier = skip(&[vote, none]).replacen("    shfl", "    bar.sync(0);\n    shfl", 1);
    refused(&module("", &barrier), "sync(0)", block)?;
    Ok(())
}

#[test]
fn saxpy_is_safe_and_its_launch_holds_what_it_reaches() -> Result {
    let src = module("", SAXPY);
    // Each of `x` and `y` has as many elements as `n` says.
    assert_eq!(
        requires(&src, "saxpy")?,
        ["-1*Param(3) + 1*Len(1) >= 0 (Inside(1))", "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))"]
    );
    // The PTX is that of the kernel with `unsafe`: kernite adds nothing to it.
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    Ok(())
}

/// A condition that another says is no condition of its own: of a kernel that reads element `i` of `x` and element
/// `2 * i + 1`, a launch holds `x.len() >= 2 * n` alone, for a launch that holds it holds `x.len() >= n`. So of one
/// bound or another: where `i` is below `m` as well, `x.len() >= 2 * n` or `x.len() >= 2 * m` says the same of `n`
/// and `m`.
#[test]
fn a_launch_holds_no_condition_that_another_says() -> Result {
    let reads = [
        "let (at, far, out): (u64, u64, u64);",
        "mad.wide.u32(at, i, 4, x);",
        "mad.wide.u32(far, i, 8, x);",
        "add.u64(far, far, 4);",
        "mad.wide.u32(out, i, 4, y);",
        "let (a, b): (f32, f32);",
        "ld.global.f32(a, [at]);",
        "ld.global.f32(b, [far]);",
        "add.rn.f32(a, a, b);",
        "st.global.f32([out], a);",
    ];
    let src = module("", &kernel("x: *const f32, y: *mut f32, n: u32", &below_n(&reads)));
    assert_eq!(
        requires(&src, "k")?,
        ["-2*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))"]
    );
    let lines: Vec<&str> =
        below_n(&["setp.ge.u32(past, i, m);", "if past { ret(); }"]).into_iter().chain(reads).collect();
    let src = module("", &kernel("x: *const f32, y: *mut f32, n: u32, m: u32", &lines));
    assert_eq!(
        requires(&src, "k")?,
        [
            "-2*Param(2) + 1*Len(0) >= 0 or -2*Param(3) + 1*Len(0) >= 0 (Inside(0))",
            "-1*Param(2) + 1*Len(1) >= 0 or -1*Param(3) + 1*Len(1) >= 0 (Inside(1))"
        ]
    );
    Ok(())
}

/// A launch holds an access where one of the bounds the proof found of it holds, and the proof keeps the first 16 of
/// them: of an element at an index that 17 compares keep below 17 parameters, the compares that come last, so that a
/// launch where only the first compare's parameter is in the memory is refused.
#[test]
fn a_launch_is_held_to_16_of_the_bounds_of_an_access() -> Result {
    let params: Vec<String> = (0..17).map(|j| format!("n{j}: u32")).collect();
    let mut lines: Vec<String> = [
        "let (b, s, t, i): (u32, u32, u32, u32);",
        "mov.u32(b, ctaid.x);",
        "mov.u32(s, ntid.x);",
        "mov.u32(t, tid.x);",
    ]
    .map(String::from)
    .to_vec();
    lines.extend(["mad.lo.u32(i, b, s, t);".to_string(), "let past: pred;".to_string()]);
    for j in 0..17 {
        lines.extend([format!("setp.ge.u32(past, i, n{j});"), "if past { ret(); }".to_string()]);
    }
    lines.extend(["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.global.u32([at], i);"].map(String::from));
    let src =
        kernel(&format!("y: *mut u32, {}", params.join(", ")), &lines.iter().map(String::as_str).collect::<Vec<_>>());
    // `y.len() >= n16`, ..., `y.len() >= n1`: `y` is parameter 0, and `nj` parameter j + 1.
    let ways: Vec<String> = (2..18).map(|param| format!("-1*Param({param}) + 1*Len(0) >= 0")).collect();
    assert_eq!(requires(&src, "k")?, [format!("{} (Inside(0))", ways.join(" or "))]);
    Ok(())
}

/// Threads are kept apart by a compare that holds on every launch, which the 16 do not count: of a matrix whose column
/// is compared with the row's step, `cols`, and then with 16 other numbers, whose compares the proof takes first.
#[test]
fn a_compare_that_keeps_threads_apart_is_found_past_16_others() -> Result {
    let mut bounds: Vec<String> = within("cols").into();
    bounds.extend((100..116).map(|n| format!("setp.ge.u32(past, col, {n}); if past {{ ret(); }}")));
    let bounds: Vec<&str> = bounds.iter().map(String::as_str).collect();
    proved(&matrix(&bounds, "cols"))
}

/// A kernel that loads and stores each element whole, by one access of its size, is proved safe whatever the size of
/// the element, 1, 2, 4 or 8 bytes: a launch holds that each of the memories has as many elements as `n` says, and the
/// PTX is that of the kernel with `unsafe`.
#[test]
fn a_kernel_that_reaches_each_element_whole_is_safe_whatever_its_size() -> Result {
    for (ty, bytes) in [("u8", 1), ("u16", 2), ("u32", 4), ("u64", 8)] {
        // PTX has no register of 8 bits: a byte goes in one of 16.
        let register = if bytes == 1 { "u16" } else { ty };
        let lines = [
            "let i: u32;".to_string(),
            "global_index(i);".to_string(),
            "let past: pred;".to_string(),
            "setp.ge.u32(past, i, n);".to_string(),
            "if past {".to_string(),
            "    ret();".to_string(),
            "}".to_string(),
            "let (at_x, at_y): (u64, u64);".to_string(),
            format!("mad.wide.u32(at_x, i, {bytes}, x);"),
            format!("mad.wide.u32(at_y, i, {bytes}, y);"),
            format!("let v: {register};"),
            format!("ld.global.{ty}(v, [at_x]);"),
            format!("st.global.{ty}([at_y], v);"),
        ];
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let src = module("", &kernel(&format!("x: *const {ty}, y: *mut {ty}, n: u32"), &lines));
        assert_eq!(
            requires(&src, "k")?,
            ["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))"],
            "{src}"
        );
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?, "{src}");
    }
    Ok(())
}

/// What kernite cannot prove a GPU kernel safe of is refused at the first instruction or operand that it cannot, in
/// words that say what the kernel does and that it is then an `unsafe fn`; as one, it compiles, with nothing left for
/// a launch to hold.
#[test]
fn what_kernite_cannot_prove_safe_is_refused_unless_the_kernel_is_unsafe() -> Result {
    // A case is the module, the text where its error is, and the error: at the operand it is about, and else at the
    // last word of the instruction's name, as every error of an instruction's is.
    let case = |extra: &str, params: &str, lines: &[&str], needle: &'static str, error: String| {
        (module(extra, &kernel(params, lines)), needle, error)
    };
    let next = ["let (next, at): (u32, u64);", "add.u32(next, i, 1);", "mad.wide.u32(at, next, 4, y);"];
    let own = ["let i: u32;", "global_index(i);", "let at: u64;", "mad.wide.u32(at, i, 4, y);"];
    let one = ["let one: f32;", "mov.f32(one, 1.0);"];
    let store = ["st.global.f32([at], one);"];
    let store_next = [&next[..], &one, &store].concat();
    let store_own = [&own[..], &one, &store].concat();
    let compare_after = [&store_own[..], &BELOW_N[2..]].concat();
    let load_next = [&next[..], &["let v: f32;", "ld.global.f32(v, [at]);"]].concat();
    let volatile = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.volatile.global.f32([at], 1.0);"];
    let generic = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.f32([at], 1.0);"];
    let cached = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "let v: f32;", "ld.global.nc.f32(v, [at]);"];
    let moved = ["let at: u64;", "mov.u64(at, 0);", "let v: f32;", "ld.global.f32(v, [at]);"];
    let skewed = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.global.f32([at + 2], 1.0);"];
    let part_load = ["let at: u64;", "mad.wide.u32(at, i, 4, x);", "let h: u16;", "ld.global.u16(h, [at + 2]);"];
    let byte_load = ["let at: u64;", "mad.wide.u32(at, i, 4, x);", "let h: u16;", "ld.global.u8(h, [at + 1]);"];
    let part_store =
        ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "let h: u16;", "mov.u16(h, 7);", "st.global.u16([at + 2], h);"];
    let lanes =
        ["let at: u64;", "mad.wide.u32(at, i, 4, x);", "let (h, l): (u16, u16);", "ld.global.v2.u16((h, l), [at]);"];
    let half = ["let at: u64;", "mad.wide.u32(at, i, 8, x);", "let h: u32;", "ld.global.u32(h, [at + 4]);"];
    let before = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.global.f32([at - 4], 1.0);"];
    let back = [
        "let (b, j): (u32, u32);",
        "mov.u32(b, ctaid.x);",
        "add.u32(j, b, k);",
        "let at: u64;",
        "mad.wide.u32(at, j, 4, y);",
        "st.global.f32([at], 1.0);",
        "st.global.f32([at - 8], 1.0);",
    ];
    let cut = [
        "let c: u32;",
        "mov.u32(c, ctaid.x);",
        "let (c64, big, v, d, e, off, at): (u64, u64, u64, u64, u64, u64, u64);",
        "cvt.u64.u32(c64, c);",
        "shl.b64(big, c64, 32);",
        "add.u64(v, big, c64);",
        "cvt.u64.u32(d, v);",
        "sub.u64(e, d, big);",
        "shl.b64(off, e, 2);",
        "add.u64(at, y, off);",
        "st.global.f32([at], 1.0);",
    ];
    let not_only = "at an address that is not only its thread's";
    let not_16 = "reaches an address that is not a multiple of 16 bytes from its pointer";
    let floats = "let (a, b, c, d): (f32, f32, f32, f32);";
    let ones = ["mov.f32(a, 1.0);", "mov.f32(b, 1.0);", "mov.f32(c, 1.0);", "mov.f32(d, 1.0);"];
    let no_compare = "reaches an element at an index that no compare keeps below the memory's length";
    let cases = [
        // A thread writes an element that is not its own.
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&store_next),
            "[at], one",
            cannot(&format!("`st.global.f32` writes {not_only}")),
        ),
        // A block, one float of its own, writes the float of the block two before it.
        case("", "y: *mut f32, k: u32", &back, "[at - 8]", cannot(&format!("`st.global.f32` writes {not_only}"))),
        // It reads an element of memory the kernel may write that is not its own.
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&load_next),
            "[at]);",
            cannot(&format!("`ld.global.f32` reads memory the kernel may write, {not_only}")),
        ),
        // An address of a number loaded from memory that no compare keeps inside, and a compare with one, which keeps
        // the index below a number that the launch is not told.
        case(
            "",
            "y: *mut f32, slot: *const u32",
            &[
                "let (sl, at): (u32, u64);",
                "ld.global.u32(sl, [slot]);",
                "mad.wide.u32(at, sl, 4, y);",
                "st.global.f32([at], 1.0);",
            ],
            "[at], 1.0",
            cannot(&format!("`st.global.f32` {no_compare}")),
        ),
        case(
            "",
            "y: *mut f32, slot: *const u32",
            &[
                "let (i, sl, at): (u32, u32, u64);",
                "global_index(i);",
                "ld.global.u32(sl, [slot]);",
                "let past: pred;",
                "setp.ge.u32(past, i, sl);",
                "if past {",
                "    ret();",
                "}",
                "mad.wide.u32(at, i, 4, y);",
                "st.global.f32([at], 1.0);",
            ],
            "[at], 1.0",
            cannot(&format!("`st.global.f32` {no_compare}")),
        ),
        // No compare keeps the index below the length, or the compare comes after the access.
        case("", "y: *mut f32", &store_own, "[at], one", cannot(&format!("`st.global.f32` {no_compare}"))),
        case("", "y: *mut f32, n: u32", &compare_after, "[at], one", cannot(&format!("`st.global.f32` {no_compare}"))),
        // A generic address of shared memory, an atomic of it, a barrier that does not wait, an instruction of a
        // warp's threads together, a static and a call.
        case(
            "",
            "y: *mut f32",
            &["let tile: shared<[f32; 32]>;", "let g: u64;", "cvta.shared.u64(g, tile);"],
            "u64(g",
            cannot("`cvta.shared.u64` reaches memory in a way kernite does not follow"),
        ),
        case(
            "",
            "y: *mut f32",
            &["bar.arrive(1, 32);"],
            "arrive",
            cannot("`bar.arrive` makes threads wait for each other"),
        ),
        // Local memory, and a fence of what is at an address.
        case(
            "",
            "y: *mut f32",
            &["let own: local<[f32; 8]>;", "let s: u32;", "mov.u32(s, own);"],
            "own);",
            "`own` is local memory, which kernite does not follow, so a kernel that names it is an `unsafe fn`".into(),
        ),
        case(
            "",
            "x: *const u8",
            &["fence.proxy.tensormap__generic.acquire.gpu([x], 128);"],
            "gpu([x]",
            cannot(
                "`fence.proxy.tensormap::generic.acquire.gpu` orders what is at an address, which kernite does not \
                 follow",
            ),
        ),
        // A matrix that a warp's threads load from memory together, `cp.async`, which another thread's copy may race, a
        // texture and a surface.
        case(
            "",
            "x: *const f32",
            &[
                "let (a, b, c, d, e, f, g, h): (f32, f32, f32, f32, f32, f32, f32, f32);",
                "wmma.load.c.sync.aligned.row.m16n16k16.global.f32((a, b, c, d, e, f, g, h), [x]);",
            ],
            "f32((a",
            cannot(
                "`wmma.load.c.sync.aligned.row.m16n16k16.global.f32` loads, stores and multiplies matrices as the \
                 threads of a warp together, at addresses kernite does not follow",
            ),
        ),
        case(
            "",
            "s: u32, y: *mut f32",
            &["cp.r#async.ca.shared.global([s], [y], 4);"],
            "[y], 4",
            cannot(
                "`cp.async.ca.shared.global` copies from memory the kernel may write, a `*mut` pointer's, at a time \
                 kernite does not know",
            ),
        ),
        case(
            "",
            "y: *mut f32",
            &["cp.r#async.bulk.prefetch.L2.global([y], 16);"],
            "global([y]",
            cannot("`cp.async.bulk.prefetch.L2.global` reaches memory that other threads reach at once"),
        ),
        case(
            "",
            "t: u64, x: f32, y: f32",
            &["let (r, g, b, a): (f32, f32, f32, f32);", "tex._2d.v4.f32.f32((r, g, b, a), [t, (x, y)]);"],
            "f32((r",
            cannot("`tex.2d.v4.f32.f32` reaches a texture or a surface"),
        ),
        case(
            "",
            "s: u64, n: u32",
            &["let (a, b): (b32, b32);", "suld.b._2d.v2.b32.trap((a, b), [s, (n, n)]);"],
            "trap((a",
            cannot("`suld.b.2d.v2.b32.trap` reaches a texture or a surface"),
        ),
        case(
            "",
            "n: u32",
            &["let v: u32;", "shfl.sync.idx.b32(v, n, 0, 31, 0xffff);"],
            "0xffff)",
            cannot(
                "`shfl.sync.idx.b32` takes a mask of lanes that may leave out a thread of its warp, where kernite \
                 proves safe one of all 32, `0xffffffff`",
            ),
        ),
        case(
            "static COUNTS: global<[u32; 16]>;\n",
            "y: *mut u32",
            &["let at: u64;", "mov.u64(at, COUNTS);"],
            "COUNTS);",
            "`COUNTS` is memory of the module's, which every kernel and the host reach, so a kernel that names it is \
             an `unsafe fn`"
                .into(),
        ),
        case(ONE, "n: u32", &["let r: u32;", "call(r, one, (n));"], "call(r", cannot("`call` calls a function")),
        // A jump through a table, a vote of a warp's threads after some of them ended, and a conversion of an address.
        case(
            "",
            "y: *mut u32, n: u32",
            &["label(a);", "brx.idx(n, (a,));"],
            "idx(n",
            cannot("`brx.idx` jumps through a table of labels"),
        ),
        case(
            "#[maxnreg(128)]",
            "",
            &["setmaxnreg.dec.sync.aligned.u32(40);"],
            "u32(40",
            cannot(
                "`setmaxnreg.dec.sync.aligned.u32` changes the registers of a warpgroup, whose warps run it together, \
                 which kernite does not follow",
            ),
        ),
        case(
            "",
            "n: u32",
            &[
                "let (p, t): (pred, u32);",
                "mov.u32(t, tid.x);",
                "setp.eq.u32(p, t, n);",
                "if p {",
                "    ret();",
                "}",
                "vote.sync.all.pred(p, p, 0xffffffff);",
            ],
            "pred(p, p",
            cannot(
                "`vote.sync.all.pred` comes after a guard that ends some threads of a warp and not others, which \
                 would not reach it",
            ),
        ),
        case(
            "",
            "y: *mut f32",
            &["let g: u64;", "cvta.to.global.u64(g, y);"],
            "u64(g, y",
            cannot("`cvta.to.global.u64` reaches memory in a way kernite does not follow"),
        ),
        // A word that makes a load or a store more than a plain one, a generic address, one not from a pointer, a
        // pointer to what is not the access's size, and an address its element does not align.
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&volatile),
            "f32([at], 1.0)",
            cannot("`st.volatile.global.f32` has `.volatile`, which a plain load or store has not"),
        ),
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&cached),
            "[at]);",
            cannot(
                "`ld.global.nc.f32` reads through the non-coherent cache, `.nc`, memory the kernel may write: a `*mut` \
                 pointer's",
            ),
        ),
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&generic),
            "f32([at], 1.0)",
            cannot(
                "`st.f32` reaches memory by a generic address, which may be shared or local memory as well as global",
            ),
        ),
        case(
            "",
            "y: *mut f32",
            &moved,
            "[at]);",
            cannot(
                "`ld.global.f32` reaches memory at an address that kernite cannot follow to a pointer of the kernel's",
            ),
        ),
        // An address worked out from `cvt` of a 64-bit register, which keeps its low 32 bits: the proof takes those
        // as any number, as one a thread loads, and what takes `big` away from them may go below 0.
        case(
            "",
            "y: *mut f32",
            &cut,
            "u64(e, d, big)",
            cannot("`sub.u64` works out a number that no compare keeps from wrapping past what 64 bits hold"),
        ),
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&skewed),
            "[at + 2]",
            cannot("`st.global.f32` reaches an address that is not a multiple of 4 bytes from its pointer"),
        ),
        case(
            "",
            "y: *mut f32, n: u32",
            &below_n(&before),
            "[at - 4]",
            cannot("`st.global.f32` reaches memory before it starts, or past where it ends, whatever the launch is"),
        ),
        // What no launch can mend of a vector: its address is not at a multiple of its bytes, whether by what the
        // kernel adds, `+ 4`, or by a thread's step that is less than what it moves, which is a part of the thread's
        // that holds fewer bytes than it moves; or it stores past its thread's part. Of each width of `u8` and `f64`
        // as of `f32`, the address's multiple says.
        (
            vector("f32", 16, &[floats, "ld.global.v4.f32((a, b, c, d), [at + 4]);"]),
            "[at + 4]",
            cannot(&format!("`ld.global.v4.f32` {not_16}")),
        ),
        (
            vector("f32", 8, &[floats, "ld.global.v4.f32((a, b, c, d), [at]);"]),
            "[at]);",
            cannot(&format!("`ld.global.v4.f32` {not_16}")),
        ),
        (
            vector(
                "f32",
                16,
                &[floats, ones[0], ones[1], ones[2], ones[3], "st.global.v4.f32([at + 16], (a, b, c, d));"],
            ),
            "[at + 16]",
            cannot(&format!("`st.global.v4.f32` writes {not_only}")),
        ),
        (
            vector("f32", 8, &["let (a, b): (f32, f32);", "ld.global.v2.f32((a, b), [at + 4]);"]),
            "[at + 4]",
            cannot("`ld.global.v2.f32` reaches an address that is not a multiple of 8 bytes from its pointer"),
        ),
        (
            vector("u8", 1, &["let (a, b): (u8, u8);", "ld.global.v2.u8((a, b), [at]);"]),
            "[at]);",
            cannot("`ld.global.v2.u8` reaches an address that is not a multiple of 2 bytes from its pointer"),
        ),
        (
            vector("u8", 2, &["let (a, b, c, d): (u8, u8, u8, u8);", "ld.global.v4.u8((a, b, c, d), [at]);"]),
            "[at]);",
            cannot("`ld.global.v4.u8` reaches an address that is not a multiple of 4 bytes from its pointer"),
        ),
        (
            vector("f64", 8, &["let (a, b): (f64, f64);", "ld.global.v2.f64((a, b), [at]);"]),
            "[at]);",
            cannot("`ld.global.v2.f64` reaches an address that is not a multiple of 16 bytes from its pointer"),
        ),
        // More bytes by one access than an element has, which the host may store whole, by its atomics, while the
        // kernel runs: a vector of scalars of 4 bytes through a pointer to bytes or to halves, and a scalar of 8 bytes
        // through a pointer to bytes or to words.
        (
            vector("u8", 16, &["let (a, b, c, d): (u32, u32, u32, u32);", "ld.global.v4.u32((a, b, c, d), [at]);"]),
            "[at]);",
            cannot("`ld.global.v4.u32` reaches 4 bytes by one access, more than the 1 of what its pointer is to"),
        ),
        (
            vector("f16", 16, &["let (a, b, c, d): (u32, u32, u32, u32);", "ld.global.v4.u32((a, b, c, d), [at]);"]),
            "[at]);",
            cannot("`ld.global.v4.u32` reaches 4 bytes by one access, more than the 2 of what its pointer is to"),
        ),
        (
            vector(
                "u8",
                16,
                &[
                    "let (a, b, c, d): (u32, u32, u32, u32);",
                    "mov.u32(a, 1);",
                    "mov.u32(b, 1);",
                    "mov.u32(c, 1);",
                    "mov.u32(d, 1);",
                    "st.global.v4.u32([at], (a, b, c, d));",
                ],
            ),
            "[at], (a",
            cannot("`st.global.v4.u32` reaches 4 bytes by one access, more than the 1 of what its pointer is to"),
        ),
        (
            vector("u8", 8, &["let a: u64;", "ld.global.u64(a, [at]);"]),
            "[at]);",
            cannot("`ld.global.u64` reaches 8 bytes by one access, more than the 1 of what its pointer is to"),
        ),
        (
            vector("u32", 8, &["let a: u64;", "ld.global.u64(a, [at]);"]),
            "[at]);",
            cannot("`ld.global.u64` reaches 8 bytes by one access, more than the 4 of what its pointer is to"),
        ),
        // Part of an element, which the host may store whole, by its atomics, while the kernel runs: a scalar of fewer
        // bytes than the element, loaded or stored; and a vector of such scalars, which PTX takes as an access for
        // each of them.
        case(
            "",
            "x: *const u32, n: u32",
            &below_n(&part_load),
            "[at + 2]",
            cannot("`ld.global.u16` reaches part of an element, 2 of the 4 bytes of what its pointer is to"),
        ),
        case(
            "",
            "x: *const u32, n: u32",
            &below_n(&byte_load),
            "[at + 1]",
            cannot("`ld.global.u8` reaches part of an element, 1 of the 4 bytes of what its pointer is to"),
        ),
        case(
            "",
            "y: *mut u32, n: u32",
            &below_n(&part_store),
            "[at + 2]",
            cannot("`st.global.u16` reaches part of an element, 2 of the 4 bytes of what its pointer is to"),
        ),
        case(
            "",
            "x: *const u32, n: u32",
            &below_n(&lanes),
            "[at]);",
            cannot("`ld.global.v2.u16` reaches part of an element, 2 of the 4 bytes of what its pointer is to"),
        ),
        case(
            "",
            "x: *const u64, n: u32",
            &below_n(&half),
            "[at + 4]",
            cannot("`ld.global.u32` reaches part of an element, 4 of the 8 bytes of what its pointer is to"),
        ),
        case(
            "",
            "y: *const f32, n: u32",
            &below_n(&[&own[2..], &one, &store].concat()),
            "[at], one",
            cannot("`st.global.f32` writes through a `*const` pointer, memory lent to be read"),
        ),
    ];
    for (src, needle, error) in cases {
        let want = format!("{}: {error}", place(&src, needle)?);
        assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want, "{src}");
        // As an `unsafe fn` the kernel is what it is without this, and a launch holds nothing for it.
        assert_eq!(requires(&trusted(&src), "k")?, Vec::<String>::new(), "{src}");
    }
    Ok(())
}

/// Atomics of a pointer that atomics alone reach may reach one element together: of `.gpu` or `.sys`, at any element
/// the compares keep inside, an atomic load and store too, and a vector as an atomic of each element. Of shared
/// memory, atomics of as many bytes may reach one word between the same barriers. A fence orders and reaches nothing.
#[test]
fn atomics_may_reach_one_element_together_where_atomics_alone_reach_its_memory() -> Result {
    let index = ["let (b, at): (u32, u64);", "ld.global.u32(b, [x]);", "let out: pred;", "setp.ge.u32(out, b, bins);"];
    let counted = [&index[..], &["if out {", "    ret();", "}", "mad.wide.u32(at, b, 4, y);"]].concat();
    let sums = [
        "let tile: shared<[u32; 1], 4>;",
        "let (t, v, at): (u32, u32, u64);",
        "mov.u32(t, tid.x);",
        "let other: pred;",
        "setp.gt.u32(other, t, 0);",
        "if other {",
        "    bra(zeroed);",
        "}",
        "st.shared.u32([tile], 0);",
        "label(zeroed);",
        "bar.sync(0);",
        "red.shared.add.u32([tile], t);",
        "bar.sync(0);",
        "if other {",
        "    ret();",
        "}",
        "ld.shared.u32(v, [tile]);",
        "mov.u32(t, ctaid.x);",
        "mad.wide.u32(at, t, 4, y);",
        "st.global.u32([at], v);",
    ];
    // What an atomic gives a thread is a place, which the compare keeps inside.
    let taken = [
        "let (place, at): (u32, u64);",
        "atom.global.add.u32(place, [count], 1);",
        "let out: pred;",
        "setp.ge.u32(out, place, n);",
        "if out {",
        "    ret();",
        "}",
        "mad.wide.u32(at, place, 4, y);",
        "st.relaxed.gpu.global.u32([at], place);",
    ];
    let cases: [(&str, Vec<&str>, Vec<&str>); 7] = [
        (
            "y: *mut u32, count: *mut u32, n: u32",
            taken.to_vec(),
            vec!["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "1*Len(1) + -1 >= 0 (Inside(1))"],
        ),
        (
            "y: *mut u32, x: *const u32, bins: u32",
            [&counted[..], &["let old: u32;", "atom.global.add.u32(old, [at], 1);"]].concat(),
            vec!["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "1*Len(1) + -1 >= 0 (Inside(1))"],
        ),
        (
            "y: *mut u32, x: *const u32, bins: u32",
            [&counted[..], &["let v: u32;", "ld.relaxed.gpu.global.u32(v, [at]);", "red.sys.global.max.u32([y], v);"]]
                .concat(),
            vec![
                "-1*Param(2) + 1*Len(0) >= 0 (Inside(0))",
                "1*Len(0) + -1 >= 0 (Inside(0))",
                "1*Len(1) + -1 >= 0 (Inside(1))",
            ],
        ),
        (
            "y: *mut f32, a: f32",
            vec!["red.global.add.f32([y], a);", "fence.sc.gpu();", "membar.gl();"],
            vec!["1*Len(0) + -1 >= 0 (Inside(0))"],
        ),
        (
            "y: *mut f32, n: u32",
            below_n(&[
                "let at: u64;",
                "mad.wide.u32(at, i, 16, y);",
                "red.global.add.v4.f32([at], (1.0, 1.0, 1.0, 1.0));",
            ]),
            vec!["-4*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 16)"],
        ),
        ("y: *mut u32", sums.to_vec(), vec!["-1*Blocks(0) + 1*Len(0) >= 0 (Inside(0))"]),
        (
            "y: *mut u64",
            vec!["let old: u64;", "atom.global.cas.b64(old, [y], 0, 1);"],
            vec!["1*Len(0) + -1 >= 0 (Inside(0))"],
        ),
    ];
    for (params, lines, want) in cases {
        let src = module("", &kernel(params, &lines));
        assert_eq!(requires(&src, "k")?, want, "{src}");
        assert_eq!(requires(&trusted(&src), "k")?, Vec::<String>::new(), "{src}");
    }
    Ok(())
}

/// An atomic is refused where another thread may reach its element but by an atomic, or where it is atomic among fewer
/// threads than reach the memory: a plain load or store of memory an atomic reaches, an atomic of a block's or a
/// cluster's scope of global memory, of another state space, of a device's registers, `.async`, or through a `*const`
/// pointer, and a plain access of shared memory, or an atomic of other bytes, between the same barriers as an atomic of
/// it.
#[test]
fn an_atomic_that_another_thread_may_race_is_refused() -> Result {
    let plain = below_n(&[
        "let at: u64;",
        "mad.wide.u32(at, i, 4, y);",
        "red.global.add.u32([y], 1);",
        "st.global.u32([at], 0);",
    ]);
    let read = below_n(&[
        "let at: u64;",
        "mad.wide.u32(at, i, 4, y);",
        "red.global.add.u32([y], 1);",
        "let v: u32;",
        "ld.global.u32(v, [at]);",
    ]);
    let raced = [
        "let tile: shared<[u32; 1], 4>;",
        "let v: u32;",
        "red.shared.add.u32([tile], 1);",
        "ld.shared.u32(v, [tile]);",
    ];
    let sizes = ["let tile: shared<[u64; 1], 8>;", "red.shared.add.u32([tile], 2);", "red.shared.add.u64([tile], 1);"];
    let other = "which another thread's atomic may write at once";
    let cases = [
        ("y: *mut u32, n: u32", plain, "[at], 0", format!("`st.global.u32` writes memory that atomics reach too, {other}")),
        ("y: *mut u32, n: u32", read, "[at]);", format!("`ld.global.u32` reads memory that atomics reach too, {other}")),
        (
            "y: *mut u32",
            vec!["red.cta.global.add.u32([y], 1);"],
            "u32([y]",
            "`red.cta.global.add.u32` is atomic among the threads of its block or cluster alone, where threads of other \
             blocks reach global memory too: an atomic kernite proves safe is of `.gpu` or `.sys`"
                .into(),
        ),
        (
            "y: *mut u32",
            vec!["let tile: shared<[u32; 1], 4>;", "red.shared__cluster.add.u32([tile], 1);"],
            "u32([tile]",
            "`red.shared::cluster.add.u32` reaches the shared memory of another block of its cluster but by a plain \
             load, `ld.shared::cluster`, which kernite does not follow"
                .into(),
        ),
        (
            "y: *mut u32",
            vec!["let v: u32;", "ld.mmio.relaxed.sys.global.u32(v, [y]);"],
            "u32(v",
            "`ld.mmio.relaxed.sys.global.u32` has `.mmio`, which an atomic that kernite proves safe has not".into(),
        ),
        (
            "y: *mut u32",
            vec!["st.async.release.gpu.global.u32([y], 1);"],
            "u32([y]",
            "`st.async.release.gpu.global.u32` has `.async`, which an atomic that kernite proves safe has not".into(),
        ),
        (
            "y: *const u32",
            vec!["red.global.add.u32([y], 1);"],
            "[y], 1",
            "`red.global.add.u32` writes through a `*const` pointer, memory lent to be read".into(),
        ),
        (
            "y: *mut u32",
            raced.to_vec(),
            "[tile]);",
            "`ld.shared.u32` reads a word of shared memory that another thread of its block may write between the same \
             barriers"
                .into(),
        ),
        (
            "y: *mut u32",
            sizes.to_vec(),
            "[tile], 1",
            "`red.shared.add.u64` writes a word of shared memory that another thread of its block may reach between \
             the same barriers"
                .into(),
        ),
    ];
    for (params, lines, needle, error) in cases {
        refused(&module("", &kernel(params, &lines)), needle, &error)?;
    }
    Ok(())
}

/// A safe kernel may wait for the grids before it on its stream, `griddepcontrol.wait`, and let those after it start,
/// `griddepcontrol.launch_dependents`, which reach no memory. One that waits before each access of global memory, on
/// every way to it, says so first over its `.entry`, so that kernite-cuda puts no wait of its own first in it, and its
/// certificate has Lean check it; one that may reach global memory before a wait, or waits under a guard, does not.
#[test]
fn a_kernel_that_waits_for_the_grids_before_it_before_it_reaches_global_memory_says_so() -> Result {
    let says = "// Waits for the grids before it, at griddepcontrol.wait, before it reaches global memory.\n";
    let store = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.global.f32([at], 1.0);"];
    let wait = ["griddepcontrol.launch_dependents();", "griddepcontrol.wait();"];
    let guarded = ["let first: pred;", "setp.eq.u32(first, i, 0);", "if first {", "    griddepcontrol.wait();", "}"];
    let cases = [
        (below_n(&[&wait[..], &store].concat()), true),
        (below_n(&[&store[..], &wait].concat()), false),
        (below_n(&[&guarded[..], &store].concat()), false),
        // Waited on one way alone, of two that come together before the store.
        (
            below_n(
                &[
                    &["let odd: pred;", "setp.gt.u32(odd, i, 7);", "if odd {", "    bra(on);", "}"],
                    &wait[1..],
                    &["label(on);"],
                    &store[..],
                ]
                .concat(),
            ),
            false,
        ),
    ];
    for (lines, early) in cases {
        let src = module("", &kernel("y: *mut f32, n: u32", &lines));
        assert_eq!(requires(&src, "k")?, ["-1*Param(1) + 1*Len(0) >= 0 (Inside(0))"], "{src}");
        let listing = kernite::ptx_str(&src)?;
        assert_eq!(listing.contains(says), early, "{listing}");
        // The `unsafe` kernel is proved nothing of, and says nothing.
        assert!(!kernite::ptx_str(&trusted(&src))?.contains(says), "{src}");
    }
    Ok(())
}

/// The proof works with factors of 127 bits and a sign, and follows no number with a factor past them: `i128::MIN`
/// is one, for its negation is. A kernel that makes the threads of a block and the index of a thread each -2^126 times
/// as many, and adds them, makes a sum whose least over a launch, `-2^127 * ntid.x + 2^126`, has the factor -2^127:
/// kernite does not follow the sum, which it takes as any number, as one a thread loads, and an address made of it is
/// at no multiple of 4 bytes that it knows, an error at the address. With -2^125 it follows the sum. A kernel that
/// does nothing with the sum compiles, and so does the `unsafe fn` that it is, as it always did.
#[test]
fn the_proof_does_not_follow_a_number_with_a_factor_past_127_bits() -> Result {
    // A kernel that works out `w`, `-2^power` times the threads of a block and the index of a thread, and takes `y`
    // that far on, to store at, if it `uses` it.
    let src = |power: u32, uses: bool| {
        let mut lines =
            ["let (n32, t32): (u32, u32);", "mov.u32(n32, ntid.x);", "mov.u32(t32, tid.x);"].map(String::from).to_vec();
        lines.extend(
            ["let (n, t, a, b, w): (u64, u64, u64, u64, u64);", "cvt.u64.u32(n, n32);", "cvt.u64.u32(t, t32);"]
                .map(String::from),
        );
        for (name, from) in [("a", "n"), ("b", "t")] {
            lines.push(format!("shl.b64({name}, {from}, {});", power - 63));
            lines.push(format!("mul.lo.u64({name}, {name}, 9223372036854775808);"));
            lines.push(format!("sub.u64({name}, 0, {name});"));
        }
        lines.push("add.u64(w, a, b);".to_string());
        if uses {
            lines.extend(
                ["let (at, one): (u64, f32);", "add.u64(at, y, w);", "mov.f32(one, 1.0);", "st.global.f32([at], one);"]
                    .map(String::from),
            );
        }
        kernel("y: *mut f32", &lines.iter().map(String::as_str).collect::<Vec<_>>())
    };
    let store = "`st.global.f32` reaches";
    let cases = [
        (126, "an address that is not a multiple of 4 bytes from its pointer"),
        (125, "an element at an index that no compare keeps below the memory's length"),
    ];
    for (power, error) in cases {
        let src = src(power, true);
        let want = format!("{}: {}", place(&src, "[at], one")?, cannot(&format!("{store} {error}")));
        assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want, "2^{power}\n{src}");
    }
    for power in [125, 126] {
        let src = src(power, false);
        requires(&src, "k").map_err(|e| format!("2^{power}: {e}"))?;
        requires(&trusted(&src), "k").map_err(|e| format!("2^{power}, unsafe: {e}"))?;
    }
    Ok(())
}

/// What a launch holds, of each shape of a kernel that kernite proves safe: one thread that writes a place of its own;
/// a thread for each row, which reads and writes the second float of its two; and a block for each row of 16 and a
/// thread for each element of it. Each is a sum that is not negative: the memory is as long as the kernel reaches, the
/// threads or the blocks are as few as the part of the memory each has for itself allows, and no number wraps.
#[test]
fn a_launch_holds_what_each_shape_of_a_safe_kernel_reaches() -> Result {
    let holds = |params: &str, lines: &[&str]| -> Result<Vec<String>> {
        let mut holds = requires(&kernel(params, lines), "k")?;
        holds.sort();
        Ok(holds)
    };
    // One thread of one block writes the float at `y`, which has one.
    assert_eq!(
        holds("y: *mut f32", &["let one: f32;", "mov.f32(one, 1.0);", "st.global.f32([y], one);"])?,
        ["-1*Blocks(0) + 1 >= 0 (Apart(0))", "-1*Threads(0) + 1 >= 0 (Apart(0))", "1*Len(0) + -1 >= 0 (Inside(0))",]
    );
    // A thread for each row of 2 floats, from row `t0`, in one block: the second of each. `x` and `y` have as many rows
    // as `t0` and the threads.
    let rows = [
        "let (t, at_x, at_y): (u32, u64, u64);",
        "mov.u32(t, tid.x);",
        "add.u32(t, t, t0);",
        "mad.wide.u32(at_x, t, 8, x);",
        "mad.wide.u32(at_y, t, 8, y);",
        "let v: f32;",
        "ld.global.f32(v, [at_x + 4]);",
        "st.global.f32([at_y + 4], v);",
    ];
    assert_eq!(
        holds("y: *mut f32, x: *const f32, t0: u32", &rows)?,
        [
            "-1*Blocks(0) + 1 >= 0 (Apart(0))",
            "-1*Threads(0) + -1*Param(2) + 4294967296 >= 0 (Fits)",
            "-2*Threads(0) + -2*Param(2) + 1*Len(0) >= 0 (Inside(0))",
            "-2*Threads(0) + -2*Param(2) + 1*Len(1) >= 0 (Inside(1))",
        ]
    );
    // A block for each row of 16 floats and a thread for each, at most 16 in a block.
    let blocks = [
        "let (block, thread, i): (u32, u32, u32);",
        "mov.u32(block, ctaid.x);",
        "mov.u32(thread, tid.x);",
        "mad.lo.u32(i, block, 16, thread);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "let v: f32;",
        "ld.global.f32(v, [at_x]);",
        "st.global.f32([at_y], v);",
    ];
    assert_eq!(
        holds("y: *mut f32, x: *const f32", &blocks)?,
        [
            "-1*Threads(0) + -16*Blocks(0) + 1*Len(0) + 16 >= 0 (Inside(0))",
            "-1*Threads(0) + -16*Blocks(0) + 1*Len(1) + 16 >= 0 (Inside(1))",
            "-1*Threads(0) + -16*Blocks(0) + 4294967312 >= 0 (Fits)",
            "-1*Threads(0) + 16 >= 0 (Apart(0))",
        ]
    );
    Ok(())
}

/// What the proof follows of the numbers a thread works out, as it follows `mad`: a sum and a difference, a product
/// and a shift, of 32 bits or of 64, and an end by `exit` or `trap`, as by `ret`. Each kernel here writes its thread's
/// float of `y` alone, and so holds what the kernel that does by `mad.wide` holds. A number of 32 bits that is more
/// than the index adds a condition that no thread wraps it: the block's index times its size, that the blocks less one
/// times the threads of one are fewer than 2^32, and the index shifted left by 2, that the grid has 2^30 threads or
/// fewer.
#[test]
fn the_proof_follows_the_sums_products_and_shifts_of_a_threads_numbers() -> Result {
    let holds = |lines: &[&str]| -> Result<Vec<String>> {
        let mut holds = requires(&module("", &kernel("y: *mut f32, n: u32", lines)), "k")?;
        holds.sort();
        Ok(holds)
    };
    let to = |at: &[&'static str]| -> Vec<&'static str> {
        [&BELOW_N[..], &["let (j, k, w, at): (u32, u32, u64, u64);"], at, &["st.global.f32([at], 1.0);"]].concat()
    };
    let plain = holds(&to(&["mad.wide.u32(at, i, 4, y);"]))?;
    assert_eq!(plain, ["-1*Param(1) + 1*Len(0) >= 0 (Inside(0))"]);
    // A sum and a difference that give the index back.
    assert_eq!(holds(&to(&["add.u32(j, i, 1);", "sub.u32(k, j, 1);", "mad.wide.u32(at, k, 4, y);"]))?, plain);
    // A product of 32 bits, that of the block's index and its size, and the index it adds to: that neither wraps the
    // grid's size says, which the launcher checks of each launch.
    let by_mul = [
        "let (block, size, thread): (u32, u32, u32);",
        "mov.u32(block, ctaid.x);",
        "mov.u32(size, ntid.x);",
        "mov.u32(thread, tid.x);",
        "mul.lo.u32(j, block, size);",
        "add.u32(k, j, thread);",
        "mad.wide.u32(at, k, 4, y);",
    ];
    assert_eq!(holds(&to(&by_mul))?, plain);
    // A product of 64 bits, and the sum of the address and it.
    assert_eq!(holds(&to(&["mul.wide.u32(w, i, 4);", "add.u64(at, y, w);"]))?, plain);
    // A shift, which is the product by 4, in 32 bits or in 64.
    let by_shl = ["shl.b32(j, i, 2);", "cvt.u64.u32(w, j);", "add.u64(at, y, w);"];
    assert_eq!(
        holds(&to(&by_shl))?,
        ["-1*Param(1) + 1*Len(0) >= 0 (Inside(0))", "-1*Threads(0)*Blocks(0) + 1073741824 >= 0 (Fits)"]
    );
    let by_shl = ["cvt.u64.u32(w, i);", "shl.b64(w, w, 2);", "add.u64(at, y, w);"];
    assert_eq!(holds(&to(&by_shl))?, plain);
    // A thread that ends by `exit` or by `trap` is one that has gone on past where `i < n`, as one that ends by `ret`.
    for end in ["exit", "trap"] {
        let src = module("", &kernel("y: *mut f32, n: u32", &to(&["mad.wide.u32(at, i, 4, y);"])));
        let src = src.replace("ret()", &format!("{end}()"));
        assert_eq!(requires(&src, "k")?, plain, "{end}");
    }
    Ok(())
}

/// `scale4`, which scales the floats of `x` into `y` four at a time, with no `unsafe`: a thread for each four, `quads`
/// of them.
const SCALE4: &str = r#"pub extern "ptx-kernel" fn scale4(s: f32, x: *const f32, y: *mut f32, quads: u32) {
    let i: u32;
    global_index(i);
    let past: pred;
    setp.ge.u32(past, i, quads);
    if past {
        ret();
    }
    let (at_x, at_y): (u64, u64);
    mad.wide.u32(at_x, i, 16, x);
    mad.wide.u32(at_y, i, 16, y);
    let (a, b, c, d): (f32, f32, f32, f32);
    ld.global.v4.f32((a, b, c, d), [at_x]);
    mul.rn.f32(a, a, s);
    mul.rn.f32(b, b, s);
    mul.rn.f32(c, c, s);
    mul.rn.f32(d, d, s);
    st.global.v4.f32([at_y], (a, b, c, d));
}
"#;

/// A kernel that moves four of its pointer's numbers at once is proved safe as one that moves one is: its launch holds
/// that the memory is as long as the threads need, and, for each pointer it moves so, that the memory is at a multiple
/// of the bytes it moves. The kernel's code is what it is as an `unsafe fn`.
#[test]
fn a_vector_of_four_is_safe_if_the_launch_keeps_the_memory_at_a_multiple_of_its_bytes() -> Result {
    let src = module("", SCALE4);
    assert_eq!(
        requires(&src, "scale4")?,
        [
            "-4*Param(3) + 1*Len(1) >= 0 (Inside(1))",
            "-4*Param(3) + 1*Len(2) >= 0 (Inside(2))",
            "Aligned(1, 16)",
            "Aligned(2, 16)"
        ]
    );
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    Ok(())
}

/// What a launch holds of a kernel that moves more than one of the numbers its pointer is to at once, as a vector of
/// them, of any type and in each width the GPU has: the memory is as long as the threads need, and at a multiple of the
/// bytes it moves; but where it moves one number at a time, the memory is as it is.
#[test]
fn a_load_or_store_of_more_than_one_number_asks_the_launch_for_the_memory_at_a_multiple_of_its_bytes() -> Result {
    let holds = |ptr: &str, scale: u32, access: &[&str]| -> Result<Vec<String>, String> {
        let mut holds = requires(&vector(ptr, scale, access), "k")?;
        holds.sort();
        Ok(holds)
    };
    let cases: [(&str, u32, &[&str], &[&str]); 9] = [
        // Two floats, four floats, two bytes, four bytes and two doubles, each at its own bytes.
        (
            "f32",
            8,
            &["let (a, b): (f32, f32);", "ld.global.v2.f32((a, b), [at]);"],
            &["-2*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 8)"],
        ),
        (
            "f32",
            16,
            &[
                "let (a, b, c, d): (f32, f32, f32, f32);",
                "mov.f32(a, 1.0);",
                "mov.f32(b, 1.0);",
                "mov.f32(c, 1.0);",
                "mov.f32(d, 1.0);",
                "st.global.v4.f32([at], (a, b, c, d));",
            ],
            &["-4*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 16)"],
        ),
        (
            "u8",
            2,
            &["let (a, b): (u8, u8);", "ld.global.v2.u8((a, b), [at]);"],
            &["-2*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 2)"],
        ),
        (
            "u8",
            4,
            &["let (a, b, c, d): (u8, u8, u8, u8);", "ld.global.v4.u8((a, b, c, d), [at]);"],
            &["-4*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 4)"],
        ),
        (
            "f64",
            16,
            &["let (a, b): (f64, f64);", "ld.global.v2.f64((a, b), [at]);"],
            &["-2*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 16)"],
        ),
        // 256 bits at once, which `ld` and `st` move in global memory from sm_100 on.
        (
            "f64",
            32,
            &["let (a, b, c, d): (f64, f64, f64, f64);", "ld.global.v4.f64((a, b, c, d), [at]);"],
            &["-4*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 32)"],
        ),
        (
            "f32",
            32,
            &[
                "let (a, b): (f32, f32);",
                "mov.f32(a, 1.0);",
                "mov.f32(b, 2.0);",
                "st.global.v8.f32([at], (a, b, a, b, a, b, a, b));",
            ],
            &["-8*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 32)"],
        ),
        // Two accesses of one pointer, of two and of four floats: the memory is as long as the most needs, and at a
        // multiple of the most.
        (
            "f32",
            16,
            &[
                "let (a, b, c, d): (f32, f32, f32, f32);",
                "ld.global.v2.f32((a, b), [at]);",
                "ld.global.v4.f32((a, b, c, d), [at]);",
            ],
            &["-4*Param(1) + 1*Len(0) >= 0 (Inside(0))", "Aligned(0, 16)"],
        ),
        // And one number at a time, as always: no alignment is asked.
        ("f32", 4, &["let a: f32;", "ld.global.f32(a, [at]);"], &["-1*Param(1) + 1*Len(0) >= 0 (Inside(0))"]),
    ];
    for (ptr, scale, access, want) in cases {
        assert_eq!(holds(ptr, scale, access)?, want, "{ptr} {access:?}");
    }
    Ok(())
}

/// A kernel that reverses each block's floats of `x` into `y` through shared memory, with no `unsafe`: each thread
/// whose index is below `n` loads its float of `x`, each writes its float, or 0, in `memory`, waits at the barrier,
/// and reads the float of the thread opposite it, which those below `n` store. No thread ends before the barrier.
fn reverse(memory: &str) -> String {
    let declared = format!("let tile: {memory};");
    let lines = [
        &declared,
        "let (t, s, i, j, base, mine): (u32, u32, u32, u32, u32, u32);",
        "mov.u32(t, tid.x);",
        "mov.u32(s, ntid.x);",
        "global_index(i);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "let inside: pred;",
        "setp.lt.u32(inside, i, n);",
        "let v: f32;",
        "mov.f32(v, 0.0);",
        "if inside {",
        "    ld.global.f32(v, [at_x]);",
        "}",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "st.shared.f32([mine], v);",
        "bar.sync(0);",
        "sub.u32(j, s, t);",
        "sub.u32(j, j, 1);",
        "mad.lo.u32(j, j, 4, base);",
        "ld.shared.f32(v, [j]);",
        "if inside {",
        "    st.global.f32([at_y], v);",
        "}",
    ];
    module("", &kernel("x: *const f32, y: *mut f32, n: u32", &lines))
}

/// Threads of a block that each write their own words of shared memory, wait at `bar.sync(0)`, and then read what the
/// others wrote are safe, in memory the kernel declares and in what the launch gives: the launch holds that the shared
/// memory has a float for each thread of a block, and the PTX is that of the kernel with `unsafe`. A barrier of another
/// number to 15, with no count, waits for every thread of the block as well. The first thread alone, as a compare
/// keeps it, may write a word at an address of its index and read it back at a constant one between the same barriers.
#[test]
fn threads_that_write_their_own_shared_words_and_wait_before_they_read_are_safe() -> Result {
    let global = ["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))"];
    // The launch's memory has a float for each thread only if the launch says so; that `ntid.x - tid.x` fits 32 bits
    // the grid's size says.
    for (memory, shared) in [
        ("shared<[f32; 256], 16>", "-1*Threads(0) + 256 >= 0 (SharedInside)"),
        ("shared<[f32]>", "-4*Threads(0) + 1*Shared >= 0 (SharedInside)"),
    ] {
        let src = reverse(memory);
        assert_eq!(requires(&src, "k")?, [&[shared][..], &global].concat(), "{memory}");
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?, "{memory}");
    }
    let shared = ["-1*Threads(0) + 256 >= 0 (SharedInside)"];
    for named in ["bar.sync(15);", "barrier.sync.aligned(3);"] {
        let src = reverse("shared<[f32; 256], 16>").replacen("bar.sync(0);", named, 1);
        assert_eq!(requires(&src, "k")?, [&shared[..], &global].concat(), "{named}");
    }
    let first = [
        "st.shared.f32([mine], v);",
        "let (first, w, at): (pred, f32, u32);",
        "setp.lt.u32(first, t, 1);",
        "mov.u32(at, own);",
        "mad.lo.u32(at, t, 4, at);",
        "if first {",
        "    st.shared.f32([at], v);",
        "}",
        "if first {",
        "    ld.shared.f32(w, [own]);",
        "}",
    ];
    let src = reverse("shared<[f32; 256], 16>").replacen(
        "let tile: shared<[f32; 256], 16>;",
        "let tile: shared<[f32; 256], 16>;\n    let own: shared<[f32; 256], 16>;",
        1,
    );
    proved(&swap(&src, &["st.shared.f32([mine], v);"], &first))?;
    Ok(())
}

/// A safe kernel of shared memory is refused at the access or the barrier kernite cannot prove: two threads of a block
/// that may reach one word between the same two barriers, one writing; a barrier that some thread may not reach, under
/// a guard or after a guard that ends threads, or one of another id or of a count; and an index no compare keeps inside
/// the memory.
#[test]
fn a_race_or_a_barrier_that_a_thread_may_not_reach_is_refused() -> Result {
    let own = [
        "let tile: shared<[f32; 256]>;",
        "let (t, base, mine): (u32, u32, u32);",
        "mov.u32(t, tid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let v: f32;",
        "mov.f32(v, 1.0);",
    ];
    let case = |lines: &[&str], needle: &'static str, what: &str| {
        let lines: Vec<&str> = own.iter().chain(lines).copied().collect();
        (module("", &kernel("n: u32", &lines)), needle, cannot(what))
    };
    let next = ["st.shared.f32([mine], v);", "ld.shared.f32(v, [mine + 4]);"];
    let one = ["st.shared.f32([tile], v);"];
    let apart = ["let p: pred;", "setp.lt.u32(p, t, 32);", "if p {", "    bar.sync(0);", "}"];
    let after = ["let p: pred;", "setp.ge.u32(p, t, n);", "if p {", "    ret();", "}", "bar.sync(0);"];
    let named = ["let b: u32;", "mov.u32(b, 1);", "bar.sync(b);"];
    let count = ["bar.sync(1, n);"];
    // Two threads to a word: `div` is followed as any number, as a loaded one is, which a compare keeps inside.
    let half = [
        "let h: u32;",
        "div.u32(h, t, 2);",
        "let p: pred;",
        "setp.ge.u32(p, h, 16);",
        "if p {",
        "    ret();",
        "}",
        "mad.lo.u32(mine, h, 4, base);",
        "st.shared.f32([mine], v);",
    ];
    let past = [
        "let (b, s, i): (u32, u32, u32);",
        "mov.u32(b, ctaid.x);",
        "mov.u32(s, ntid.x);",
        "mad.lo.u32(i, b, s, t);",
        "mad.lo.u32(mine, i, 4, base);",
        "st.shared.f32([mine], v);",
    ];
    let reads = "`ld.shared.f32` reads a word of shared memory that another thread of its block may write between the \
                 same barriers";
    let writes = "`st.shared.f32` writes a word of shared memory that another thread of its block may reach between \
                  the same barriers";
    let parted = "`bar.sync` comes after a guard that ends some threads of a block and not others, which would not \
                  reach it";
    let other = "`bar.sync` waits at a barrier that no constant names, or for a count of threads";
    let past_end = "`st.shared.f32` reaches an element at an index that no compare keeps below the memory's length";
    let cases = [
        case(&next, "[mine + 4]", reads),
        case(&one, "[tile]", writes),
        case(&apart, "sync(0)", "`bar.sync` runs under a guard, so that a thread of its block may not reach it"),
        case(&after, "sync(0)", parted),
        case(&named, "b);", other),
        case(&count, "n);", other),
        case(&half, "[mine]", writes),
        case(&past, "[mine]", past_end),
    ];
    for (src, needle, error) in cases {
        let want = format!("{}: {error}", place(&src, needle)?);
        assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want, "{src}");
        assert_eq!(requires(&trusted(&src), "k")?, Vec::<String>::new(), "{src}");
    }
    Ok(())
}

/// What else a safe kernel may do with its blocks' shared memory, and what else it may not: the levels of a tree that
/// adds the upper half of a block to the lower, each after a barrier; an address by name; each form of the barrier;
/// a guard that ends whole blocks before a barrier; a load kept inside by a compare; and pairs at multiples of 8 bytes.
/// An address of a number or a loaded one, one before the variable, one that is no multiple of what is moved or in a
/// variable aligned to fewer bytes, and a barrier that counts are refused.
#[test]
fn each_rule_of_a_safe_kernels_shared_memory_holds() -> Result {
    let own = [
        "let tile: shared<[f32; 16], 8>;",
        "let (t, base, mine): (u32, u32, u32);",
        "mov.u32(t, tid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let (v, w): (f32, f32);",
        "mov.f32(v, 1.0);",
    ];
    let src = |lines: &[&str]| {
        let lines: Vec<&str> = own.iter().chain(lines).copied().collect();
        module("", &kernel("n: u32", &lines))
    };
    let tree = [
        "st.shared.f32([mine], v);",
        "let low: pred;",
        "for half in [4, 2, 1] {",
        "    bar.sync(0);",
        "    setp.lt.u32(low, t, half);",
        "    if low {",
        "        ld.shared.f32(w, [mine + 4 * half]);",
        "        add.rn.f32(v, v, w);",
        "        st.shared.f32([mine], v);",
        "    }",
        "}",
    ];
    let named = ["st.weak.shared.f32([mine], v);", "barrier.sync(0);", "ld.weak.shared.f32(w, [tile + 4]);"];
    let barriers = ["barrier.cta.sync.aligned(0);", "bar.cta.sync(0);", "barrier.sync.aligned(0);"];
    let ended = [
        "let b: u32;",
        "mov.u32(b, ctaid.x);",
        "let p: pred;",
        "setp.ge.u32(p, b, n);",
        "if p {",
        "    ret();",
        "}",
        "bar.sync(0);",
    ];
    let compared = [
        "st.shared.f32([mine], v);",
        "bar.sync(0);",
        "let p: pred;",
        "setp.lt.u32(p, t, 8);",
        "if p {",
        "    ld.shared.f32(w, [mine + 32]);",
        "}",
    ];
    let pairs = [
        "let at: u32;",
        "mad.lo.u32(at, t, 8, base);",
        "st.shared.v2.f32([at], (v, v));",
        "bar.sync(0);",
        "ld.shared.v2.f32((v, w), [at]);",
    ];
    for (lines, holds) in [
        (&tree[..], "-1*Threads(0) + 16 >= 0 (SharedInside)"),
        (&named[..], "-1*Threads(0) + 16 >= 0 (SharedInside)"),
        (&compared[..], "-1*Threads(0) + 16 >= 0 (SharedInside)"),
        (&pairs[..], "-1*Threads(0) + 8 >= 0 (SharedInside)"),
    ] {
        let src = src(lines);
        assert_eq!(requires(&src, "k")?, [holds], "{src}");
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?, "{src}");
    }
    for lines in [&barriers[..], &ended[..]] {
        assert_eq!(requires(&src(lines), "k")?, Vec::<String>::new());
    }
    let number = ["mov.u32(mine, 0);", "st.shared.f32([mine], v);"];
    let before = ["st.shared.f32([mine - 4], v);"];
    let skewed = ["st.shared.v2.f32([mine], (v, v));"];
    let counts = ["let (c, p): (u32, pred);", "setp.eq.u32(p, t, 0);", "bar.red.popc.u32(c, 0, p);"];
    let loaded = ["ld.shared.u32(mine, [tile]);", "st.shared.f32([mine], v);"];
    let unaligned = [
        "let four: shared<[f32; 32]>;",
        "mov.u32(base, four);",
        "mad.lo.u32(mine, t, 8, base);",
        "st.shared.v2.f32([mine], (v, v));",
    ];
    let lost = "`st.shared.f32` reaches shared memory at an address that kernite cannot follow to a variable of the \
                kernel's";
    let outside = "`st.shared.f32` reaches memory before it starts, or past where it ends, whatever the launch is";
    let multiple = "`st.shared.v2.f32` reaches shared memory at an address that may be no multiple of 8 bytes";
    let red = "`bar.red.popc.u32` makes threads wait for each other";
    for (lines, needle, error) in [
        (&number[..], "[mine]", lost),
        (&before[..], "[mine - 4]", outside),
        (&skewed[..], "[mine]", multiple),
        (&counts[..], "u32(c", red),
        (&loaded[..], "[mine]", lost),
        (&unaligned[..], "[mine]", multiple),
    ] {
        let src = src(lines);
        let want = format!("{}: {}", place(&src, needle)?, cannot(error));
        assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want, "{src}");
    }
    Ok(())
}

/// The lines of a kernel's loop whose thread takes every `ntid.x * nctaid.x`th element from its own, `i`, while `i` is
/// below `n`: `body` for each.
fn strided(body: &[&str]) -> Vec<String> {
    let head = [
        "let (i, step, threads, blocks): (u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(threads, ntid.x);",
        "mov.u32(blocks, nctaid.x);",
        "mul.lo.u32(step, threads, blocks);",
        "let past: pred;",
        "label(top);",
        "setp.ge.u32(past, i, n);",
        "if past {",
        "    bra(done);",
        "}",
    ];
    let tail = ["add.u32(i, i, step);", "bra(top);", "label(done);"];
    head.iter().chain(body).chain(&tail).map(ToString::to_string).collect()
}

/// A module of kernel `k`, with no `unsafe`, of parameters `params` and body `lines`, and the helper `global_index`.
fn looping(params: &str, lines: &[String]) -> String {
    module("", &kernel(params, &lines.iter().map(String::as_str).collect::<Vec<_>>()))
}

/// A kernel that jumps is proved safe along its jumps: a loop whose step is the grid's threads, one that counts its
/// own numbers up or down below what the launch gives, one inside another, and a branch on what a thread loaded. What
/// a loop reaches, a launch holds as for any kernel, that the memory has the elements the loop's compares keep it
/// below, and that no number it works out wraps; and the PTX is that of the kernel with `unsafe`.
#[test]
fn a_safe_kernel_may_loop_and_branch() -> Result {
    let saxpy = [
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "let (xi, yi): (f32, f32);",
        "ld.global.f32(xi, [at_x]);",
        "ld.global.f32(yi, [at_y]);",
        "fma.rn.f32(yi, a, xi, yi);",
        "st.global.f32([at_y], yi);",
    ];
    // The sum of a thread's row of `a`, of `m` floats, and `x`, in a loop over `k` below `m`.
    let sum_row = [
        "let (k, e): (u32, u32);",
        "let sum: f32;",
        "mov.f32(sum, 0.0);",
        "mov.u32(k, 0);",
        "label(inner);",
        "let end: pred;",
        "setp.ge.u32(end, k, m);",
        "if end {",
        "    bra(out);",
        "}",
        "mad.lo.u32(e, i, m, k);",
        "let (at_a, at_x): (u64, u64);",
        "mad.wide.u32(at_a, e, 4, a);",
        "mad.wide.u32(at_x, k, 4, x);",
        "let (av, xv): (f32, f32);",
        "ld.global.f32(av, [at_a]);",
        "ld.global.f32(xv, [at_x]);",
        "fma.rn.f32(sum, av, xv, sum);",
        "add.u32(k, k, 1);",
        "bra(inner);",
        "label(out);",
        "let at_y: u64;",
        "mad.wide.u32(at_y, i, 4, y);",
        "st.global.f32([at_y], sum);",
    ];
    let matvec: Vec<String> = ["let i: u32;", "global_index(i);", "let past: pred;", "setp.ge.u32(past, i, n);"]
        .iter()
        .chain(&["if past {", "    ret();", "}"])
        .chain(&sum_row)
        .map(ToString::to_string)
        .collect();
    // The same, of each row, each thread's `step` rows apart.
    let rows = strided(&sum_row);
    // A loop that counts down: `y[i] = x[k]` for each `k` below `m`, the last of which is `x[0]`.
    let down = [
        "let (i, k): (u32, u32);",
        "global_index(i);",
        "let past: pred;",
        "setp.ge.u32(past, i, n);",
        "if past {",
        "    ret();",
        "}",
        "mov.u32(k, m);",
        "label(top);",
        "setp.le.u32(past, k, 0);",
        "if past {",
        "    bra(done);",
        "}",
        "sub.u32(k, k, 1);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, k, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "let v: f32;",
        "ld.global.f32(v, [at_x]);",
        "st.global.f32([at_y], v);",
        "bra(top);",
        "label(done);",
    ];
    let positive = [
        "let i: u32;",
        "global_index(i);",
        "let past: pred;",
        "setp.ge.u32(past, i, n);",
        "if past {",
        "    ret();",
        "}",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "let v: f32;",
        "ld.global.f32(v, [at_x]);",
        "setp.le.f32(past, v, 0.0);",
        "if past {",
        "    bra(done);",
        "}",
        "mad.wide.u32(at_y, i, 4, y);",
        "st.global.f32([at_y], v);",
        "label(done);",
    ];
    let down: Vec<String> = down.iter().map(ToString::to_string).collect();
    let positive: Vec<String> = positive.iter().map(ToString::to_string).collect();
    let cases: [(&str, &str, &[String], &[&str]); 5] = [
        (
            "grid-stride",
            "a: f32, x: *const f32, y: *mut f32, n: u32",
            &strided(&saxpy),
            &[
                "-1*Threads(0)*Blocks(0) + -1*Param(3) + 4294967296 >= 0 (Fits)",
                "-1*Param(3) + 1*Len(1) >= 0 (Inside(1))",
                "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))",
            ],
        ),
        (
            "dot product",
            "a: *const f32, x: *const f32, y: *mut f32, n: u32, m: u32",
            &matvec,
            &[
                "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))",
                "-1*Param(3)*Param(4) + 1*Len(0) >= 0 (Inside(0))",
                "-1*Param(4) + 1*Len(1) >= 0 (Inside(1))",
                "-1*Param(4) + 4294967295 >= 0 (Fits)",
                // A row's start, `i * m`, fits by the compare of `i` with `n`, or by the most `i` is over the grid.
                "-1*Threads(0)*Blocks(0)*Param(4) + 4294967296 >= 0 or -1*Param(3)*Param(4) + 4294967296 >= 0 (Fits)",
            ],
        ),
        (
            "dot product of each row",
            "a: *const f32, x: *const f32, y: *mut f32, n: u32, m: u32",
            &rows,
            &[
                "-1*Threads(0)*Blocks(0) + -1*Param(3) + 4294967296 >= 0 (Fits)",
                "-1*Param(3) + 1*Len(2) >= 0 (Inside(2))",
                "-1*Param(3)*Param(4) + 4294967296 >= 0 (Fits)",
                "-1*Param(3)*Param(4) + 1*Len(0) >= 0 (Inside(0))",
                "-1*Param(4) + 4294967295 >= 0 (Fits)",
                "-1*Param(4) + 1*Len(1) >= 0 (Inside(1))",
            ],
        ),
        (
            "counting down",
            "x: *const f32, y: *mut f32, n: u32, m: u32",
            &down,
            &[
                "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))",
                "-1*Param(3) + 1*Len(0) >= 0 (Inside(0))",
                "-1*Param(3) + 4294967296 >= 0 (Fits)",
            ],
        ),
        (
            "a branch on a loaded value",
            "x: *const f32, y: *mut f32, n: u32",
            &positive,
            &["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))"],
        ),
    ];
    for (what, params, lines, want) in cases {
        let src = looping(params, lines);
        let mut holds = requires(&src, "k").map_err(|e| format!("{what}: {e}"))?;
        holds.sort();
        let mut want: Vec<&str> = want.to_vec();
        want.sort_unstable();
        assert_eq!(holds, want, "{what}");
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?, "{what}");
    }
    Ok(())
}

/// What kernite cannot prove of a kernel that jumps is refused at the instruction that it cannot, and the kernel is
/// then an `unsafe fn`: an access that no compare reaches first on every way, one whose rounds meet another thread's, a
/// number that a loop works out which no compare keeps from wrapping, one that changes by no fixed step round a loop,
/// and a loop that a jump enters in its middle.
#[test]
fn what_kernite_cannot_prove_of_a_loop_is_refused_unless_the_kernel_is_unsafe() -> Result {
    let store = ["let at: u64;", "mad.wide.u32(at, i, 4, y);", "st.global.f32([at], 1.0);"];
    let own = ["let i: u32;", "global_index(i);"];
    let params = "y: *mut f32, n: u32";
    let lines = |parts: &[&[&str]]| -> Vec<String> { parts.concat().iter().map(ToString::to_string).collect() };
    let stride = ["mov.u32(threads, ntid.x);", "mov.u32(blocks, nctaid.x);", "mul.lo.u32(step, threads, blocks);"];
    let vars = ["let (step, threads, blocks, k): (u32, u32, u32, u32);", "let (past, skip): (pred, pred);"];
    let below = ["setp.ge.u32(past, i, n);", "if past {", "    ret();", "}"];
    let round = ["add.u32(i, i, step);", "bra(top);"];
    // The compare comes after the access, at the end of each round.
    let after = lines(&[
        &own,
        &vars,
        &stride,
        &["label(top);"],
        &store,
        &["add.u32(i, i, step);", "setp.lt.u32(past, i, n);", "if past {", "    bra(top);", "}"],
    ]);
    // One way round skips the compare.
    let one_way = lines(&[
        &own,
        &vars,
        &["mov.u32(k, 0);", "label(top);", "setp.eq.u32(skip, k, 0);", "if skip {", "    bra(write);", "}"],
        &below,
        &["label(write);"],
        &store,
        &["mov.u32(k, 1);", "bra(top);"],
    ]);
    // The step is a block's threads alone, not the grid's: the threads of other blocks meet.
    let by_block = lines(&[&own, &vars, &["mov.u32(step, ntid.x);", "label(top);"], &below, &store, &round]);
    let next = lines(&[
        &own,
        &vars,
        &stride,
        &["label(top);"],
        &below,
        &["let (j, at): (u32, u64);", "add.u32(j, i, 1);", "mad.wide.u32(at, j, 4, y);", "st.global.f32([at], 1.0);"],
        &round,
    ]);
    // A count that the compare does not keep below what 32 bits hold.
    let wraps = lines(&[
        &["let k: u32;", "mov.u32(k, 0);", "let past: pred;", "label(top);", "setp.eq.u32(past, k, n);"],
        &["if past {", "    ret();", "}", "add.u32(k, k, 1);", "bra(top);"],
    ]);
    let doubled = lines(&[&own, &vars, &["label(top);"], &below, &store, &["add.u32(i, i, i);", "bra(top);"]]);
    let by_loaded = lines(&[&own, &vars, &["ld.global.u32(step, [s]);", "label(top);"], &below, &store, &round]);
    let middle = lines(&[
        &["let (k, step): (u32, u32);", "mov.u32(k, 0);", "let past: pred;", "setp.eq.u32(past, n, 0);"],
        &["if past {", "    bra(mid);", "}", "label(top);", "add.u32(k, k, 1);", "label(mid);"],
        &["setp.lt.u32(past, k, n);", "if past {", "    bra(top);", "}"],
    ]);
    // A number that one way gives the index and the other the index and 1: any number, which no compare bounds.
    let two_ways = lines(&[
        &own,
        &["let past: pred;"],
        &below,
        &["let skip: pred;", "setp.eq.u32(skip, n, 7);", "let j: u32;", "if skip {", "    bra(other);", "}"],
        &["mov.u32(j, i);", "bra(join);", "label(other);", "add.u32(j, i, 1);", "label(join);"],
        &["let at: u64;", "mad.wide.u32(at, j, 4, y);", "st.global.f32([at], 1.0);"],
    ]);
    // An instruction that kernite does not follow is refused where it is, before what the whole kernel cannot prove.
    let barrier = lines(&[&own, &store, &["bar.arrive(1, 32);"]]);
    // Of two that kernite cannot prove, the error is at the first.
    let twice = lines(&[
        &own,
        &["let past: pred;"],
        &below,
        &["let (j, at): (u32, u64);", "add.u32(j, i, 1);", "mad.wide.u32(at, j, 4, y);", "st.global.f32([at], 1.0);"],
        &["st.global.f32([at], 2.0);"],
    ]);
    let no_compare = "reaches an element at an index that no compare keeps below the memory's length";
    let lost = "reaches memory at an address that kernite cannot follow to a pointer of the kernel's";
    let not_only = "at an address that is not only its thread's";
    let waits = "makes threads wait for each other";
    let cases = [
        (params, twice, "[at], 1.0", format!("`st.global.f32` writes {not_only}")),
        (params, two_ways, "[at], 1.0", format!("`st.global.f32` {no_compare}")),
        (params, barrier, "arrive(", format!("`bar.arrive` {waits}")),
        (params, after, "[at], 1.0", format!("`st.global.f32` {no_compare}")),
        (params, one_way, "[at], 1.0", format!("`st.global.f32` {no_compare}")),
        (params, by_block, "[at], 1.0", format!("`st.global.f32` writes {not_only}")),
        (params, next, "[at], 1.0", format!("`st.global.f32` writes {not_only}")),
        (
            params,
            wraps,
            "u32(k, k",
            "`add.u32` works out a number that no compare keeps from wrapping past what 32 bits hold".into(),
        ),
        (params, doubled, "[at], 1.0", format!("`st.global.f32` {lost}")),
        (
            "y: *mut f32, s: *const u32, n: u32",
            by_loaded,
            "[at], 1.0",
            "`st.global.f32` writes at an address that is not only its thread's".into(),
        ),
        (params, middle, "bra(mid)", "`bra` enters a loop in its middle, which kernite does not follow".into()),
    ];
    for (params, lines, needle, error) in cases {
        let src = looping(params, &lines);
        let want = format!("{}: {}", place(&src, needle)?, cannot(&error));
        assert_eq!(requires(&src, "k").err().ok_or_else(|| format!("proved: {src}"))?, want, "{src}");
        // As an `unsafe fn` the kernel is what it is without this, and a launch holds nothing for it.
        assert_eq!(requires(&trusted(&src), "k")?, Vec::<String>::new(), "{src}");
    }
    Ok(())
}

/// The lines of a safe kernel whose block's threads exchange numbers through shared memory, `body`, with `t` their
/// index, `s` their count, `mine` the address of `tile[t]` and `other` of `tile[s - 1 - t]`.
fn exchanging(body: &[&str]) -> String {
    let head = [
        "let tile: shared<[u32; 256]>;",
        "let (t, s, base, mine, other, v, k, b): (u32, u32, u32, u32, u32, u32, u32, u32);",
        "mov.u32(t, tid.x);",
        "mov.u32(s, ntid.x);",
        "mov.u32(b, ctaid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "sub.u32(other, s, t);",
        "sub.u32(other, other, 1);",
        "mad.lo.u32(other, other, 4, base);",
        "mov.u32(v, t);",
        "mov.u32(k, 0);",
        "let (past, skip): (pred, pred);",
    ];
    let lines: Vec<&str> = head.iter().chain(body).copied().collect();
    module("", &kernel("n: u32", &lines))
}

/// The lines of a loop of `body` that goes round while `k` is below `bound`.
fn rounds(bound: &str, body: &[&str]) -> Vec<String> {
    let head = format!("setp.ge.u32(past, k, {bound});");
    let top = ["label(top);", &head, "if past {", "    bra(done);", "}"];
    let tail = ["add.u32(k, k, 1);", "bra(top);", "label(done);"];
    top.iter().chain(body).chain(&tail).map(ToString::to_string).collect()
}

/// The words of `list`, to put lines of kernels together with.
fn words(list: &[&str]) -> Vec<String> {
    list.iter().map(ToString::to_string).collect()
}

/// A safe kernel of `lines`, after those of [`exchanging`].
fn exchange(lines: &[String]) -> String {
    exchanging(&lines.iter().map(String::as_str).collect::<Vec<_>>())
}

/// A tiled loop: each thread writes its own word, waits, reads all of the block's in a loop, and waits again.
fn tiled() -> Vec<String> {
    let round = [
        "st.shared.u32([mine], v);",
        "bar.sync(0);",
        "mov.u32(v, 0);",
        "mov.u32(b, 0);",
        "label(each);",
        "setp.ge.u32(skip, b, s);",
        "if skip {",
        "    bra(next);",
        "}",
        "mad.lo.u32(other, b, 4, base);",
        "ld.shared.u32(other, [other]);",
        "add.u32(v, v, other);",
        "add.u32(b, b, 1);",
        "bra(each);",
        "label(next);",
        "bar.sync(0);",
    ];
    rounds("n", &round)
}

/// A number that kernite does not work out is one the threads of a block have the same where they all run the
/// instruction that gives it as often, in the same round of each loop around it: a load of shared memory at an
/// address that is the same for them, past the barrier after the one thread that wrote it, or an instruction on
/// registers of numbers they have the same, a division of the launch's say. A loop that counts to it, and to `n`, which
/// keeps its count from wrapping, then goes round as often for each, and may have a barrier in it.
#[test]
fn a_number_that_the_threads_of_a_block_have_the_same_may_count_the_rounds_of_a_loop_with_a_barrier() -> Result {
    let written = ["setp.lt.u32(skip, t, 1);", "if skip {", "    st.shared.u32([base], b);", "}", "bar.sync(0);"];
    let counted = ["setp.ge.u32(past, k, v);", "if past {", "    bra(done);", "}", "bar.sync(1);"];
    let counts = |load: &[&str]| exchange(&[words(&written), words(load), rounds("n", &counted)].concat());
    proved(&counts(&["ld.shared.u32(v, [base]);"]))?;
    proved(&counts(&["div.u32(v, n, 3);"]))?;
    proved(&counts(&["ld.shared.u32(v, [base]);", "mul.hi.u32(v, v, v);"]))?;
    let often = "`bar.sync` is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often";
    // A load at an address of each thread's own; a strong one, `.relaxed`, which an atomic of another thread may meet;
    // one that a guard keeps to some threads; and one past a jump that some threads of the block take, so that they do
    // not all run it.
    let own = counts(&["ld.shared.u32(v, [mine]);"]);
    let ordered = counts(&["ld.relaxed.cta.shared.u32(v, [base]);"]);
    let guarded = counts(&["if skip {", "    ld.shared.u32(v, [base]);", "}"]);
    let past = counts(&[
        "setp.lt.u32(skip, t, 32);",
        "if skip {",
        "    bra(on);",
        "}",
        "ld.shared.u32(v, [base]);",
        "label(on);",
    ]);
    for src in [own, ordered, guarded, past] {
        refused(&src, "sync(1)", often)?;
    }
    Ok(())
}

/// That a safe kernel of `src` is proved, as the `unsafe` one is written.
fn proved(src: &str) -> Result {
    requires(src, "k").map_err(|e| format!("{e}\n{src}"))?;
    assert_eq!(kernite::ptx_str(src)?, kernite::ptx_str(&trusted(src))?, "{src}");
    Ok(())
}

/// That a safe kernel of `src` is refused at `needle` with `error`, and the `unsafe` one is not.
fn refused(src: &str, needle: &str, error: &str) -> Result {
    let want = format!("{}: {}", place(src, needle)?, cannot(error));
    assert_eq!(requires(src, "k").err().ok_or_else(|| format!("proved: {src}"))?, want, "{src}");
    assert_eq!(requires(&trusted(src), "k")?, Vec::<String>::new(), "{src}");
    Ok(())
}

/// A barrier may be in a loop where each thread of a block goes round it as often: one that counts to what the launch
/// gives. A block may skip one together, a loop with no barrier may go round as often as each thread has it before one,
/// and a block's threads may end together before the loop. A barrier that some thread would reach more often than
/// another is refused.
#[test]
fn a_barrier_in_a_loop_is_reached_by_every_thread_as_often() -> Result {
    let exchanged = ["st.shared.u32([mine], v);", "bar.sync(0);", "ld.shared.u32(v, [other]);", "bar.sync(0);"];
    // The block's threads skip it together.
    let together = words(&["setp.lt.u32(skip, b, n);", "if skip {", "    bra(on);", "}", "bar.sync(0);", "label(on);"]);
    // A loop of each thread's own count, with no barrier in it.
    let own = [rounds("t", &["add.u32(v, v, 1);"]), words(&["bar.sync(0);"])].concat();
    // The threads of a block end together, or not at all, before the barrier of a loop.
    let ended = [words(&["setp.ge.u32(skip, b, n);", "if skip {", "    ret();", "}"]), rounds("n", &["bar.sync(0);"])];
    // The threads of a block end together, and then some jump past a write, with no label between: the ways of the
    // jump meet again before the barrier.
    let rejoined = words(&[
        "setp.ge.u32(past, b, n);",
        "if past {",
        "    ret();",
        "}",
        "setp.lt.u32(skip, t, 32);",
        "if skip {",
        "    bra(on);",
        "}",
        "add.u32(v, v, 1);",
        "label(on);",
        "bar.sync(0);",
    ]);
    for lines in [rounds("n", &exchanged), together, own, ended.concat(), rejoined, tiled()] {
        proved(&exchange(&lines))?;
    }
    let often = "`bar.sync` is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often";
    let ends =
        "`bar.sync` comes after a guard that ends some threads of a block and not others, which would not reach it";
    // A loop that each thread goes round as often as its own index has it.
    let uneven = rounds("t", &["bar.sync(0);"]);
    // A barrier that some threads of the block jump past.
    let past = words(&["setp.lt.u32(skip, t, 32);", "if skip {", "    bra(on);", "}", "bar.sync(0);", "label(on);"]);
    // Some of the block's threads jump past an end that the others take, so that they do not all come to the barrier.
    let half = words(&["setp.lt.u32(skip, t, 32);", "if skip {", "    bra(on);", "}"]);
    let end = words(&["setp.ge.u32(past, b, n);", "if past {", "    ret();", "}", "label(on);", "bar.sync(0);"]);
    // One thread of a block ends in a round, and not the others.
    let leaves = ["setp.eq.u32(skip, t, k);", "if skip {", "    ret();", "}", "bar.sync(0);"];
    // A grid-stride loop, whose threads go round it as often as their index has it.
    let stride = words(&[
        "mov.u32(other, nctaid.x);",
        "mul.lo.u32(other, s, other);",
        "mad.lo.u32(k, b, s, t);",
        "label(top);",
        "setp.ge.u32(past, k, n);",
        "if past {",
        "    bra(done);",
        "}",
        "bar.sync(0);",
        "add.u32(k, k, other);",
        "bra(top);",
        "label(done);",
    ]);
    // How often a loop that a thread goes round as its index says has gone round differs between threads, though the
    // number counted holds no index: a thread that ends by it does not reach a barrier after the loop.
    let counted = words(&[
        "mov.u32(k, t);",
        "mov.u32(b, 0);",
        "label(top);",
        "setp.ge.u32(past, k, n);",
        "if past {",
        "    bra(done);",
        "}",
        "add.u32(k, k, 1);",
        "add.u32(b, b, 1);",
        "bra(top);",
        "label(done);",
        "setp.eq.u32(past, b, n);",
        "if past {",
        "    ret();",
        "}",
        "bar.sync(0);",
    ]);
    for (lines, error) in [
        (uneven, often),
        (past, often),
        ([half, end].concat(), often),
        (rounds("n", &leaves), ends),
        (stride, often),
        (counted, ends),
    ] {
        refused(&exchange(&lines), "sync(0)", error)?;
    }
    Ok(())
}

/// A jump in a loop that parts the threads of a block, one way going round again while the other leaves the loop and
/// comes back from an outer one, starts the loop again for some of them: they count its rounds apart. One whose ways
/// meet at the loop's start without leaving it does not.
#[test]
fn a_loop_that_some_threads_leave_and_enter_again_is_not_one_they_go_round_as_often() -> Result {
    let often = "`bar.sync` is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often";
    // Thread 0 writes word 0 in its rounds. The first time round the outer loop it then leaves the inner one and starts
    // it again, so that it waits at the barrier once more than the others.
    let again = words(&[
        "mov.u32(v, 0);",
        "label(outer);",
        "mov.u32(k, 0);",
        "label(top);",
        "setp.ge.u32(past, k, n);",
        "if past {",
        "    bra(done);",
        "}",
        "bar.sync(0);",
        "setp.lt.u32(skip, t, 1);",
        "if skip {",
        "    st.shared.u32([base], k);",
        "}",
        "add.u32(k, k, 1);",
        "or.b32(other, t, v);",
        "setp.eq.u32(skip, other, 0);",
        "if skip {",
        "    bra(again);",
        "}",
        "bra(top);",
        "label(again);",
        "mov.u32(v, 1);",
        "bra(outer);",
        "label(done);",
    ]);
    // The others read the word after what they take to be the same barrier.
    let read = words(&["bar.sync(0);", "ld.shared.u32(other, [base]);"]);
    for lines in [[again.clone(), read].concat(), again] {
        refused(&exchange(&lines), "sync(0)", often)?;
    }
    // Each way of the jump goes round once: the threads count the rounds as one.
    let stays = words(&[
        "label(top);",
        "setp.ge.u32(past, k, n);",
        "if past {",
        "    bra(done);",
        "}",
        "bar.sync(0);",
        "setp.lt.u32(skip, t, 1);",
        "if skip {",
        "    bra(first);",
        "}",
        "add.u32(k, k, 1);",
        "bra(top);",
        "label(first);",
        "add.u32(v, v, 1);",
        "add.u32(k, k, 1);",
        "bra(top);",
        "label(done);",
    ]);
    proved(&exchange(&stays))
}

/// A barrier in a loop parts what its rounds do, but what a round does after its last barrier and what the next does
/// before its first run in one phase, and so do all the rounds of a loop with none. An access of one that may meet an
/// access of another in one phase is refused, whichever way each is on, as is a write at an address of shared memory
/// that a loop moves.
#[test]
fn a_phase_of_shared_memory_runs_on_across_rounds_and_ways() -> Result {
    // Each thread writes its own word, waits, and reads another's, and waits again.
    proved(&exchange(&[words(&["st.shared.u32([mine], v);", "bar.sync(0);"]), tiled()].concat()))?;
    let writes = "`st.shared.u32` writes a word of shared memory that another thread of its block may reach between \
                  the same barriers";
    let reads = "`ld.shared.u32` reads a word of shared memory that another thread of its block may write between the \
                 same barriers";
    // Between the read at the end of a round and the write at the start of the next, no barrier is.
    let round = rounds("n", &["st.shared.u32([mine], v);", "bar.sync(0);", "ld.shared.u32(v, [other]);"]);
    // The word that a thread writes is one that the loop moves.
    let moved = rounds("n", &["mad.lo.u32(v, k, 4, mine);", "st.shared.u32([v], k);", "bar.sync(0);"]);
    // A loop with one barrier, whose round writes `tile[t]` after it and reads `tile[t + 1]` before it.
    let one = rounds("n", &["ld.shared.u32(v, [mine + 4]);", "bar.sync(0);", "st.shared.u32([mine], v);"]);
    // A loop with no barrier, whose rounds write `tile[t]` and read `tile[t + 1]`.
    let none = rounds("n", &["st.shared.u32([mine], v);", "ld.shared.u32(v, [mine + 4]);"]);
    // The read at the start of a round may meet the write at the end of the round before it: the error is at the later
    // of the two.
    let late = rounds("n", &["ld.shared.u32(v, [other]);", "bar.sync(0);", "st.shared.u32([mine], v);"]);
    // Two threads of a block that take different ways between the same barriers meet, though no way goes from one
    // access to the other: those below 32 write the word of the thread 32 past them.
    let ways = words(&[
        "setp.lt.u32(skip, t, 32);",
        "if skip {",
        "    bra(low);",
        "}",
        "st.shared.u32([mine], v);",
        "bra(on);",
        "label(low);",
        "add.u32(k, mine, 128);",
        "st.shared.u32([k], v);",
        "label(on);",
        "bar.sync(0);",
    ]);
    for (lines, needle, error) in [
        (round, "[other]);", reads),
        (moved, "[v], k", writes),
        (one, "[mine], v", writes),
        (none, "[mine + 4]", reads),
        (late, "[mine], v", writes),
        (ways, "[k], v", writes),
    ] {
        refused(&exchange(&lines), needle, error)?;
    }
    Ok(())
}

/// Each variable of shared memory has a start of its own: a write of one and a read of another between the same
/// barriers never meet, however their addresses move.
#[test]
fn an_access_of_one_shared_variable_meets_none_of_another() -> Result {
    let src = exchanging(&[
        "let four: shared<[u32; 256]>;",
        "let at: u32;",
        "mov.u32(at, four);",
        "mad.lo.u32(at, t, 4, at);",
        "st.shared.u32([mine], v);",
        "ld.shared.u32(v, [at + 4]);",
        "st.shared.u32([at], v);",
    ]);
    let writes = "`st.shared.u32` writes a word of shared memory that another thread of its block may reach between \
                  the same barriers";
    refused(&src, "[at], v", writes)?;
    let apart = src.replace("ld.shared.u32(v, [at + 4]);", "ld.shared.u32(v, [at]);");
    requires(&apart, "k")?;
    Ok(())
}

/// Kernel `k`, in which each thread below `n` copies its float of `x` to its word of `tile`, `cp.async`, and then does
/// `lines`; after them it reads the word of the thread across its block, `j`, into `v`, and stores it at `y[i]`.
fn copying(lines: &[&str]) -> String {
    let head = [
        "let tile: shared<[f32; 256], 16>;",
        "let (i, t, s, mine, j, base): (u32, u32, u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(s, ntid.x);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "sub.u32(j, s, t);",
        "sub.u32(j, j, 1);",
        "mad.lo.u32(j, j, 4, base);",
        "let inside: pred;",
        "setp.lt.u32(inside, i, n);",
        "if inside {",
        "    cp.async.ca.shared.global([mine], [at_x], 4);",
        "}",
    ];
    let tail = ["let v: f32;", "ld.shared.f32(v, [j]);", "if inside {", "    st.global.f32([at_y], v);", "}"];
    let lines: Vec<&str> = head.iter().chain(lines).chain(&tail).copied().collect();
    module("", &kernel("x: *const f32, y: *mut f32, n: u32", &lines))
}

/// Kernel `k`, in which each thread below `n` copies `x[i]` to its word of `a0` and `x[i + n]` to its word of `a1`, in
/// two groups, and then does `lines`, which read the words of the thread across its block, `j0` and `j1`, into `v` and
/// `w`; and stores their sum at `y[i]`.
fn double(lines: &[&str]) -> String {
    let head = [
        "let a0: shared<[f32; 256], 16>;",
        "let a1: shared<[f32; 256], 16>;",
        "let (i, t, s, i1, b0, b1, m0, m1, j0, j1): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(s, ntid.x);",
        "let (at_x, at_x1, at_y): (u64, u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "add.u32(i1, i, n);",
        "mad.wide.u32(at_x1, i1, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "mov.u32(b0, a0);",
        "mov.u32(b1, a1);",
        "mad.lo.u32(m0, t, 4, b0);",
        "mad.lo.u32(m1, t, 4, b1);",
        "sub.u32(j0, s, t);",
        "sub.u32(j0, j0, 1);",
        "mad.lo.u32(j1, j0, 4, b1);",
        "mad.lo.u32(j0, j0, 4, b0);",
        "let inside: pred;",
        "setp.lt.u32(inside, i, n);",
        "if inside {",
        "    cp.async.ca.shared.global([m0], [at_x], 4);",
        "}",
        "cp.async.commit_group();",
        "if inside {",
        "    cp.async.ca.shared.global([m1], [at_x1], 4);",
        "}",
        "cp.async.commit_group();",
        "let (v, w): (f32, f32);",
    ];
    let tail = ["add.rn.f32(v, v, w);", "if inside {", "    st.global.f32([at_y], v);", "}"];
    let lines: Vec<&str> = head.iter().chain(lines).chain(&tail).copied().collect();
    module("", &kernel("x: *const f32, y: *mut f32, n: u32", &lines))
}

/// A copy of global memory to shared memory, `cp.async`, is safe where its thread waits for it before the barrier
/// before another reads what it wrote: by `cp.async.wait_all`, or a commit and `cp.async.wait_group`, which may leave
/// a later group in flight while a thread reads what an earlier one copied; to `.shared::cta`, which is `.shared`; past
/// a jump that keeps the threads past `n` from it, in flight at its label; and in each round of a loop. A copy of 16
/// bytes asks the launch for memory at a multiple of them, as a load of 16 bytes does; and the PTX is that of the
/// kernel with `unsafe`.
#[test]
fn a_copy_to_shared_memory_that_its_thread_waits_for_before_a_barrier_is_safe() -> Result {
    let global = ["-1*Param(2) + 1*Len(0) >= 0 (Inside(0))", "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))"];
    let shared = "-1*Threads(0) + 256 >= 0 (SharedInside)";
    for waits in [
        &["cp.async.wait_all();", "bar.sync(0);"][..],
        &["cp.async.commit_group();", "cp.async.wait_group(0);", "bar.sync(0);"],
    ] {
        let src = copying(waits);
        assert_eq!(requires(&src, "k")?, [&[shared][..], &global].concat(), "{src}");
        proved(&src)?;
    }
    let both = ["cp.async.wait_group(1);", "bar.sync(0);", "ld.shared.f32(v, [j0]);", "cp.async.wait_group(0);"];
    let src = double(&[&both[..], &["bar.sync(0);", "ld.shared.f32(w, [j1]);"]].concat());
    proved(&src)?;
    let wide = copying(&["cp.async.wait_all();", "bar.sync(0);"])
        .replace("mad.wide.u32(at_x, i, 4, x);", "mad.wide.u32(at_x, i, 16, x);")
        .replace("mad.lo.u32(mine, t, 4, base);", "mad.lo.u32(mine, t, 16, base);")
        .replace("cp.async.ca.shared.global([mine], [at_x], 4);", "cp.async.cg.shared.global([mine], [at_x], 16);");
    let mut asked = requires(&wide, "k")?;
    asked.sort();
    let want = [
        "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))",
        "-1*Threads(0) + 256 >= 0 (SharedInside)",
        "-1*Threads(0) + 64 >= 0 or -1*Param(2) + 64 >= 0 (SharedInside)",
        "-4*Param(2) + 1*Len(0) >= 0 (Inside(0))",
        "Aligned(0, 16)",
    ];
    assert_eq!(asked, want, "{wide}");
    proved(&wide)?;
    let cta = "cp.async.ca.shared__cta.global([mine], [at_x], 4);";
    proved(
        &copying(&["cp.async.wait_all();", "bar.sync(0);"])
            .replace("cp.async.ca.shared.global([mine], [at_x], 4);", cta),
    )?;
    let jumped = [
        "let outside: pred;",
        "setp.ge.u32(outside, i, n);",
        "if outside {",
        "    bra(copied);",
        "}",
        "cp.async.ca.shared.global([mine], [at_x], 4);",
        "label(copied);",
    ];
    let copy = ["if inside {", "    cp.async.ca.shared.global([mine], [at_x], 4);", "}"];
    proved(&swap(&copying(&["cp.async.wait_all();", "bar.sync(0);"]), &copy, &jumped))?;
    proved(&rows(&[]))
}

/// Kernel `k`, whose threads below `n` sum, over the rows `k` below `m`, the floats `x[k * n + j]` of the thread across
/// their block, `j`, into `y[i]`: in each round each copies its own, waits for it, and meets the block at a barrier
/// before it reads, and again after; `wait` is the lines it waits by.
fn rows(wait: &[&str]) -> String {
    let wait = if wait.is_empty() { &["cp.async.wait_all();"][..] } else { wait };
    let head = [
        "let tile: shared<[f32; 256], 16>;",
        "let (i, t, s, mine, j, base, k, row): (u32, u32, u32, u32, u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(s, ntid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "sub.u32(j, s, t);",
        "sub.u32(j, j, 1);",
        "mad.lo.u32(j, j, 4, base);",
        "let inside: pred;",
        "setp.lt.u32(inside, i, n);",
        "let (sum, v): (f32, f32);",
        "mov.f32(sum, 0.0);",
        "mov.u32(k, 0);",
        "let past: pred;",
        "label(top);",
        "setp.ge.u32(past, k, m);",
        "if past {",
        "    bra(done);",
        "}",
        "mad.lo.u32(row, k, n, i);",
        "let at_x: u64;",
        "mad.wide.u32(at_x, row, 4, x);",
        "if inside {",
        "    cp.async.ca.shared.global([mine], [at_x], 4);",
        "}",
    ];
    let tail = [
        "bar.sync(0);",
        "ld.shared.f32(v, [j]);",
        "add.rn.f32(sum, sum, v);",
        "bar.sync(0);",
        "add.u32(k, k, 1);",
        "bra(top);",
        "label(done);",
        "let at_y: u64;",
        "mad.wide.u32(at_y, i, 4, y);",
        "if inside {",
        "    st.global.f32([at_y], sum);",
        "}",
    ];
    let lines: Vec<&str> = head.iter().chain(wait).chain(&tail).copied().collect();
    module("", &kernel("x: *const f32, y: *mut f32, n: u32, m: u32", &lines))
}

/// A copy, `cp.async`, that a read may meet in flight is refused at the read: by another thread of its block, before
/// the barrier after its thread waits for it, or with no barrier, or after a wait under a guard, which counts for
/// nothing, or before the wait for its group; and by its own thread before it waits, as is a copy of the next round of
/// a loop to where the last may still write. A thread may not end with a copy in flight, by a `ret` of its own or the
/// one that ends the kernel's body, nor copy from memory the kernel may write, or part of an element, or at an address
/// that is not a multiple of what it copies.
#[test]
fn a_copy_that_a_read_may_meet_in_flight_is_refused() -> Result {
    let meets = "`ld.shared.f32` reaches a word of shared memory that a copy of another thread of its block, \
                 `cp.async`, may write before the barrier after that thread waits for it";
    let race = "`ld.shared.f32` reads a word of shared memory that another thread of its block may write between the \
                same barriers";
    let own = "`ld.shared.f32` reaches shared memory that a copy of its own thread, `cp.async`, may still write: \
               `cp.async.wait_group` waits for it";
    let read = "[j]);";
    refused(&copying(&["bar.sync(0);", "cp.async.wait_all();"]), read, meets)?;
    refused(&copying(&["cp.async.wait_all();"]), read, race)?;
    refused(&copying(&["if inside {", "    cp.async.wait_all();", "}", "bar.sync(0);"]), read, meets)?;
    refused(&copying(&["cp.async.commit_group();", "cp.async.wait_group(1);", "bar.sync(0);"]), read, meets)?;
    let early = ["let w: f32;", "ld.shared.f32(w, [mine]);", "cp.async.wait_all();", "bar.sync(0);"];
    refused(&copying(&early), "[mine]);", own)?;
    let back = ["cp.async.commit_group();", "cp.async.wait_group(1);"];
    let again = "`cp.async.ca.shared.global` reaches shared memory that a copy of its own thread, `cp.async`, may \
                 still write: `cp.async.wait_group` waits for it";
    refused(&rows(&back), "[mine], [at_x]", again)?;
    let second = ["cp.async.wait_group(1);", "bar.sync(0);", "ld.shared.f32(v, [j0]);", "ld.shared.f32(w, [j1]);"];
    refused(&double(&second), "[j1]);", meets)?;
    let ends = copying(&["ret();"]);
    let flight = "`ret` ends its thread with a copy, `cp.async`, in flight: `cp.async.wait_all` waits for it";
    refused(&ends, "ret();", flight)?;
    // The `ret` that ends the kernel's body, at its name, ends a thread as one of the kernel's own does.
    let fell = [
        "let tile: shared<[f32; 256], 16>;",
        "let (i, t, base, mine): (u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let at_x: u64;",
        "mad.wide.u32(at_x, i, 4, x);",
        "let inside: pred;",
        "setp.lt.u32(inside, i, n);",
        "if inside {",
        "    cp.async.ca.shared.global([mine], [at_x], 4);",
        "}",
    ];
    refused(&module("", &kernel("x: *const f32, n: u32", &fell)), "k(", flight)?;
    let waited = copying(&["cp.async.wait_all();", "bar.sync(0);"]);
    let writable = waited.replace("x: *const f32", "x: *mut f32");
    let written = "`cp.async.ca.shared.global` copies from memory the kernel may write, a `*mut` pointer's, at a time \
                   kernite does not know";
    refused(&writable, "[at_x], 4", written)?;
    let part = waited
        .replace("x: *const f32", "x: *const f64")
        .replace("mad.wide.u32(at_x, i, 4, x);", "mad.wide.u32(at_x, i, 8, x);");
    let half = "`cp.async.ca.shared.global` copies part of an element, 4 bytes of what its pointer is to, of 8";
    refused(&part, "[at_x], 4", half)?;
    let start = "mad.wide.u32(at_x, i, 4, x);";
    let off = waited.replace(start, &format!("{start}\n    add.u64(at_x, at_x, 2);"));
    let odd = "`cp.async.ca.shared.global` copies from an address that is not a multiple of 4 bytes from its pointer";
    refused(&off, "[at_x], 4", odd)
}

/// A padded tile, whose steps are not each past what the threads along the others add, is each thread's own where it
/// is for each difference of two threads' indices that the compares let them have: a write of rows 8 apart, and not
/// one of rows 4 apart, which another thread's write reaches. Two stages of shared memory are apart where every byte of
/// one is before every byte of the other over the block, as the launch holds where no compare keeps a thread's index
/// from the last of its block: a read of one stage while the copies to the next are in flight, another thread's or its
/// own, and not a read of its own copy's word.
#[test]
fn a_padded_tile_and_the_stages_of_a_pipeline_are_apart() -> Result {
    let padded = |apart: u32| {
        let second = format!("st.shared.v4.b32([put + {}], (zero, zero, zero, zero));", 16 * apart);
        let mut lines = vec![
            "let tile: shared<[u32; 2072], 16>;",
            "let (c, g, z, base, put, zero): (u32, u32, u32, u32, u32, u32);",
            "let past: pred;",
            "mov.u32(c, tid.x);",
            "mov.u32(g, tid.y);",
            "mov.u32(z, tid.z);",
            "mov.u32(zero, 0);",
        ];
        for bound in ["setp.ge.u32(past, c, 4);", "setp.ge.u32(past, g, 8);", "setp.ge.u32(past, z, 8);"] {
            lines.extend([bound, "if past {", "    ret();", "}"]);
        }
        lines.extend([
            "mov.u32(base, tile);",
            "mad.lo.u32(put, c, 2080, base);",
            "mad.lo.u32(put, z, 256, put);",
            "mad.lo.u32(put, g, 16, put);",
            "st.shared.v4.b32([put], (zero, zero, zero, zero));",
            &second,
        ]);
        module("", &kernel("", &lines))
    };
    proved(&padded(8))?;
    let race = "`st.shared.v4.b32` writes a word of shared memory that another thread of its block may reach between \
                the same barriers";
    refused(&padded(4), "[put + 64]", race)?;
    let staged = |read: &str| {
        let read = format!("ld.shared.u32(v, [{read}]);");
        let lines = [
            "let tile: shared<[u32; 2048], 16>;",
            "let (i, t, base, mine, v): (u32, u32, u32, u32, u32);",
            "global_index(i);",
            "mov.u32(t, tid.x);",
            "mov.u32(base, tile);",
            "mad.lo.u32(mine, t, 4, base);",
            "let at_x: u64;",
            "mad.wide.u32(at_x, i, 4, x);",
            "let inside: pred;",
            "setp.lt.u32(inside, i, n);",
            "if inside {",
            "    cp.async.ca.shared.global([mine + 1024], [at_x], 4);",
            "}",
            "cp.async.commit_group();",
            &read,
            "cp.async.wait_all();",
        ];
        module("", &kernel("x: *const u32, n: u32", &lines))
    };
    let apart = staged("mine");
    assert!(requires(&apart, "k")?.contains(&"-1*Threads(0) + 256 >= 0 (SharedApart)".to_string()), "{apart}");
    proved(&apart)?;
    let own = "`ld.shared.u32` reaches shared memory that a copy of its own thread, `cp.async`, may still write: \
               `cp.async.wait_group` waits for it";
    refused(&staged("mine + 1024"), "[mine + 1024]);", own)
}

/// Compares that each take out of a number what another put in, as many of one loop's count with another's as a kernel
/// makes, leave the proof of a number that wraps an error at its instruction.
#[test]
fn compares_that_take_back_what_others_gave_leave_a_number_unproved() -> Result {
    let mut lines: Vec<&str> = vec![
        "let (a, b): (u32, u32);",
        "let p: pred;",
        "mov.u32(a, 0);",
        "label(outer);",
        "setp.eq.u32(p, a, n);",
        "if p {",
        "    ret();",
        "}",
        "mov.u32(b, 0);",
        "label(inner);",
        "setp.eq.u32(p, b, n);",
        "if p {",
        "    bra(next);",
        "}",
    ];
    for _ in 0..8 {
        lines.extend(["setp.lt.u32(p, a, b);", "if p {", "    ret();", "}"]);
        lines.extend(["setp.lt.u32(p, b, a);", "if p {", "    ret();", "}"]);
    }
    lines.extend(["add.u32(b, b, 1);", "bra(inner);", "label(next);", "add.u32(a, a, 1);", "bra(outer);"]);
    let src = looping("n: u32", &lines.iter().map(ToString::to_string).collect::<Vec<_>>());
    let wraps = "`add.u32` works out a number that no compare keeps from wrapping past what 32 bits hold";
    let want = format!("{}: {}", place(&src, "u32(b, b")?, cannot(wraps));
    assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want);
    Ok(())
}

/// A kernel of a matrix, or of a volume, whose threads each take the element at their row, `ctaid.y * ntid.y + tid.y`,
/// and column, along x, and their depth along z: `bounds` compares each below a number the kernel takes, and `stride`
/// is the row's step, in elements.
fn matrix(bounds: &[&str], stride: &str) -> String {
    let mut lines = vec![
        "let (b, n, t): (u32, u32, u32);",
        "let (col, row, at): (u32, u32, u32);",
        "mov.u32(b, ctaid.x); mov.u32(n, ntid.x); mov.u32(t, tid.x);",
        "mad.lo.u32(col, b, n, t);",
        "mov.u32(b, ctaid.y); mov.u32(n, ntid.y); mov.u32(t, tid.y);",
        "mad.lo.u32(row, b, n, t);",
        "let past: pred;",
    ];
    lines.extend(bounds);
    let at = format!("mad.lo.u32(at, row, {stride}, col);");
    let rest = [
        "let (pa, pc): (u64, u64);",
        "mad.wide.u32(pa, at, 4, a);",
        "mad.wide.u32(pc, at, 4, c);",
        "let v: f32;",
        "ld.global.f32(v, [pa]);",
        "add.rn.f32(v, v, v);",
        "st.global.f32([pc], v);",
    ];
    lines.push(&at);
    lines.extend(rest);
    kernel("a: *const f32, c: *mut f32, rows: u32, cols: u32, end: u32", &lines)
}

/// The compares of a [`matrix`] kernel that keep its column and its row in the matrix, with the column below `width`.
fn within(width: &str) -> [String; 2] {
    [
        format!("setp.ge.u32(past, col, {width}); if past {{ ret(); }}"),
        "setp.ge.u32(past, row, rows); if past { ret(); }".into(),
    ]
}

/// A kernel's threads are kept apart along x, y and z: by compares that keep the column below the row's step, or by a
/// step that is the grid's width, `ntid.x * nctaid.x`. The launch holds that no index wraps and the memory is as long
/// as the kernel reaches, and the PTX is that of the kernel with `unsafe`.
#[test]
fn a_blocks_digit_may_be_past_those_of_other_axes() -> Result {
    // Each block along x a token whose rows are along y, 32 a block, a thread a row: token `ctaid.x`'s row
    // `32 ctaid.y + tid.x` at `ctaid.x per + row`, which a compare keeps below `per`. The block's digit along x is past
    // the block's along y, which is past the thread's along x.
    let lines = [
        "let (t, token, row, at): (u32, u32, u32, u32);",
        "mov.u32(t, tid.x); mov.u32(token, ctaid.x); mov.u32(row, ctaid.y);",
        "let past: pred;",
        "setp.ge.u32(past, t, 32); if past { ret(); }",
        "mad.lo.u32(row, row, 32, t);",
        "setp.ge.u32(past, row, per); if past { ret(); }",
        "mad.lo.u32(at, token, per, row);",
        "let pc: u64;",
        "mad.wide.u32(pc, at, 4, c);",
        "st.global.f32([pc], 1.0);",
    ];
    let src = kernel("c: *mut f32, per: u32", &lines);
    assert_eq!(
        requires(&src, "k")?,
        [
            "-1*Threads(0) + -1*Blocks(0)*Param(1) + -32*Blocks(1) + 1*Param(1) + 4294967328 >= 0 (Fits)",
            "-1*Threads(1) + 1 >= 0 (Apart(0))",
            "-1*Threads(0) + -1*Blocks(0)*Param(1) + -32*Blocks(1) + 1*Param(1) + 1*Len(0) + 32 >= 0 or \
             -1*Blocks(0)*Param(1) + -32*Blocks(1) + 1*Param(1) + 1*Len(0) >= 0 or -1*Blocks(0)*Param(1) + 1*Len(0) >= 0 \
             (Inside(0))",
            "Along(3)",
        ]
    );
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    // Where the rows may reach the next token's, the launch holds that a token's step holds the rows of all its blocks
    // along y, `per >= 32 * grid.blocks[1]`.
    let src = src.replace("setp.ge.u32(past, row, per); if past { ret(); }", "");
    assert_eq!(
        requires(&src, "k")?,
        [
            "-1*Threads(0) + -1*Blocks(0)*Param(1) + -32*Blocks(1) + 1*Param(1) + 4294967328 >= 0 (Fits)",
            "-1*Threads(1) + 1 >= 0 (Apart(0))",
            "-32*Blocks(1) + 1*Param(1) >= 0 (Apart(0))",
            "-1*Threads(0) + -1*Blocks(0)*Param(1) + -32*Blocks(1) + 1*Param(1) + 1*Len(0) + 32 >= 0 or \
             -1*Blocks(0)*Param(1) + -32*Blocks(1) + 1*Param(1) + 1*Len(0) >= 0 (Inside(0))",
            "Along(3)",
        ],
        "{src}"
    );
    Ok(())
}

#[test]
fn a_kernel_of_a_matrix_is_proved_along_each_of_its_axes() -> Result {
    let bounds = within("cols");
    let bounds: Vec<&str> = bounds.iter().map(String::as_str).collect();
    let src = matrix(&bounds, "cols");
    assert_eq!(
        requires(&src, "k")?,
        [
            "-1*Threads(0)*Blocks(0) + -1*Threads(1)*Blocks(1)*Param(3) + 1*Param(3) + 4294967296 >= 0 (Fits)",
            "-1*Param(2)*Param(3) + 1*Len(0) >= 0 (Inside(0))",
            "-1*Param(2)*Param(3) + 1*Len(1) >= 0 (Inside(1))",
            "Along(3)",
        ]
    );
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    // A step that is the grid's width needs no compare of the column against it, as the column is below it.
    let width = [
        "let w: u32;",
        "mov.u32(n, ntid.x); mov.u32(b, nctaid.x); mul.lo.u32(w, n, b);",
        "setp.ge.u32(past, row, rows); if past { ret(); }",
        "mad.lo.u32(at, row, w, col);",
        "setp.ge.u32(past, at, end); if past { ret(); }",
    ];
    let src = matrix(&width, "w");
    assert_eq!(
        requires(&src, "k")?,
        [
            "-1*Threads(0)*Threads(1)*Blocks(0)*Blocks(1) + 4294967296 >= 0 (Fits)",
            "-1*Param(4) + 1*Len(0) >= 0 (Inside(0))",
            "-1*Param(4) + 1*Len(1) >= 0 (Inside(1))",
            "Along(3)",
        ]
    );
    // A column compared with another number than the row's step is not kept apart from the next row's columns.
    let other = within("rows");
    let other: Vec<&str> = other.iter().map(String::as_str).collect();
    let src = matrix(&other, "cols");
    let said = cannot("`st.global.f32` writes at an address that is not only its thread's");
    assert_eq!(requires(&src, "k"), Err(format!("{}: {said}", place(&src, "[pc], v")?)), "{src}");
    // Memory written at an index along x alone is written by one thread along y, which the launch holds, though the
    // grid runs its other memory along y; and threads of a block that reach shared memory run along x alone.
    let lines = [
        "let (b, n, t, col, row, at): (u32, u32, u32, u32, u32, u32);",
        "mov.u32(b, ctaid.x); mov.u32(n, ntid.x); mov.u32(t, tid.x); mad.lo.u32(col, b, n, t);",
        "mov.u32(b, ctaid.y); mov.u32(n, ntid.y); mov.u32(t, tid.y); mad.lo.u32(row, b, n, t);",
        "let past: pred;",
        "setp.ge.u32(past, col, cols); if past { ret(); }",
        "setp.ge.u32(past, row, rows); if past { ret(); }",
        "mad.lo.u32(at, row, cols, col);",
        "let (pc, pd): (u64, u64);",
        "mad.wide.u32(pc, at, 4, c);",
        "mad.wide.u32(pd, col, 4, d);",
        "st.global.f32([pc], 1.0);",
        "st.global.f32([pd], 1.0);",
    ];
    let src = kernel("c: *mut f32, d: *mut f32, rows: u32, cols: u32", &lines);
    let held = requires(&src, "k")?;
    for one in ["-1*Blocks(1) + 1 >= 0 (Apart(1))", "-1*Threads(1) + 1 >= 0 (Apart(1))"] {
        assert!(held.iter().any(|r| r == one), "{one}: {held:?}");
    }
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    let lines = [
        "let tile: shared<[u32; 64]>;",
        "let (b, n, t, col, row, at): (u32, u32, u32, u32, u32, u32);",
        "mov.u32(b, ctaid.x); mov.u32(n, ntid.x); mov.u32(t, tid.x); mad.lo.u32(col, b, n, t);",
        "mov.u32(b, ctaid.y); mov.u32(n, ntid.y); mov.u32(t, tid.y); mad.lo.u32(row, b, n, t);",
        "let (base, mine): (u32, u32);",
        "mov.u32(base, tile);",
        "mov.u32(t, tid.x);",
        "mad.lo.u32(mine, t, 4, base);",
        "st.shared.u32([mine], row);",
        "let past: pred;",
        "setp.ge.u32(past, col, cols); if past { ret(); }",
        "setp.ge.u32(past, row, rows); if past { ret(); }",
        "mad.lo.u32(at, row, cols, col);",
        "let pc: u64;",
        "mad.wide.u32(pc, at, 4, c);",
        "st.global.u32([pc], row);",
    ];
    let src = kernel("c: *mut u32, rows: u32, cols: u32", &lines);
    let held = requires(&src, "k")?;
    for one in ["-1*Threads(1) + 1 >= 0 (SharedApart)", "-1*Threads(0) + 64 >= 0 (SharedInside)"] {
        assert!(held.iter().any(|r| r == one), "{one}: {held:?}");
    }
    Ok(())
}

/// The threads of a block whose index along x a compare keeps below 4 write `tile[4 * tid.y + tid.x]`, each its own
/// word, on a launch of any width, as the compares keep both indices under a most; the compare of `tid.y` too, without
/// which the launch holds that a row is 4 threads. So it holds where a thread that no compare keeps reads the word at
/// its own such index before the next barrier, which a thread of the next row may write.
#[test]
fn a_row_that_the_compares_keep_within_the_step_asks_no_width_of_the_launch() -> Result {
    let lines = |high: &'static str, reads: &'static str| {
        [
            "let tile: shared<[u32; 1024]>;",
            "let (x, y, at, v): (u32, u32, u32, u32);",
            "let past: pred;",
            "mov.u32(x, tid.x); mov.u32(y, tid.y);",
            "mov.u32(at, tile); mad.lo.u32(at, y, 16, at); mad.lo.u32(at, x, 4, at);",
            "mov.u32(v, 0);",
            reads,
            "setp.ge.u32(past, x, 4); if past { bra(written); }",
            high,
            "st.shared.u32([at], x);",
            "label(written);",
            "bar.sync(0);",
        ]
    };
    let rows = "setp.ge.u32(past, y, 64); if past { bra(written); }";
    let row = "-1*Threads(0) + 4 >= 0 (SharedApart)";
    for (high, reads, asks) in [(rows, "", false), ("", "", true), (rows, "ld.shared.u32(v, [at]);", true)] {
        let src = kernel("", &lines(high, reads));
        let held = requires(&src, "k")?;
        assert_eq!(held.iter().any(|r| r == row), asks, "{high} {reads}: {held:?}");
        assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    }
    Ok(())
}

/// A block in rows and columns writes a tile of shared memory, each thread its own word at `32 * tid.y + tid.x`,
/// and reads it the other way round after a barrier; past a guard that keeps row 0 alone, it writes a word for each
/// column. The launch holds that a row is no wider than the tile's, and that the block is flat along z, which no access
/// moves along; not along y, where the guard keeps the threads to row 0. An address whose steps along the axes are no
/// multiples of the least, `8 * tid.x + 12 * tid.y`, is refused.
#[test]
fn a_block_in_rows_writes_its_own_shared_words_and_reads_them_the_other_way_round() -> Result {
    let lines = |write: &'static str| {
        [
            "let (tile, row): (shared<[u32; 1024]>, shared<[u32; 64]>);",
            "let (x, y, i, base, at, v): (u32, u32, u32, u32, u32, u32);",
            "mov.u32(x, tid.x);",
            "mov.u32(y, tid.y);",
            "mov.u32(base, tile);",
            write,
            "st.shared.u32([at], x);",
            "bar.sync(0);",
            "mad.lo.u32(i, x, 32, y);",
            "mad.lo.u32(at, i, 4, base);",
            "ld.shared.u32(v, [at]);",
            "let p: pred;",
            "setp.gt.u32(p, y, 0);",
            "if p {",
            "    ret();",
            "}",
            "mov.u32(base, row);",
            "mad.lo.u32(at, x, 4, base);",
            "st.shared.u32([at], v);",
        ]
    };
    let src = kernel("", &lines("mad.lo.u32(i, y, 32, x); mad.lo.u32(at, i, 4, base);"));
    let held = requires(&src, "k")?;
    for one in ["-1*Threads(0) + 32 >= 0 (SharedApart)", "Along(3)"] {
        assert!(held.iter().any(|r| r == one), "{one}: {held:?}");
    }
    assert!(!held.iter().any(|r| r.contains("Threads(1) + 1 >= 0 (SharedApart)")), "{held:?}");
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    let apart = "mul.lo.u32(i, y, 12); mad.lo.u32(at, x, 8, base); add.u32(at, at, i);";
    let src = kernel("", &lines(apart));
    let writes = "`st.shared.u32` writes a word of shared memory that another thread of its block may reach between \
                  the same barriers";
    let want = format!("{}: {}", place(&src, "[at], x")?, cannot(writes));
    assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want);
    Ok(())
}

/// Blocks that each do a part of the work: block 0 writes `a` and block 1 writes `b`, a float for each thread, where
/// compares keep `ctaid.x` to the one block, so that the launch need not have one block along x; the part of a block
/// that `setp.ne` tells, which says nothing where it fails, asks for one; and a pointer two blocks reach is refused.
#[test]
fn blocks_that_each_do_a_part_under_a_compare_of_their_index_keep_apart() -> Result {
    let lines = |second: &'static str, past: &'static str| {
        [
            "let (bx, t, at): (u32, u32, u64);",
            "let p: pred;",
            "mov.u32(bx, ctaid.x);",
            "mov.u32(t, tid.x);",
            "setp.ge.u32(p, t, n); if p { ret(); }",
            "setp.ge.u32(p, bx, 1); if p { bra(second); }",
            "mad.wide.u32(at, t, 4, a);",
            "st.global.f32([at], 1.0);",
            "ret();",
            "label(second);",
            past,
            "mad.wide.u32(at, t, 4, b);",
            second,
        ]
    };
    let one = "-1*Blocks(0) + 1 >= 0 (Apart(";
    let src = kernel(
        "a: *mut f32, b: *mut f32, n: u32",
        &lines("st.global.f32([at], 2.0);", "setp.gt.u32(p, bx, 1); if p { ret(); }"),
    );
    let held = requires(&src, "k")?;
    assert!(!held.iter().any(|r| r.starts_with(one)), "{held:?}");
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    let src = kernel(
        "a: *mut f32, b: *mut f32, n: u32",
        &lines("st.global.f32([at], 2.0);", "setp.ne.u32(p, bx, 1); if p { ret(); }"),
    );
    let held = requires(&src, "k")?;
    assert!(held.iter().any(|r| r == "-1*Blocks(0) + 1 >= 0 (Apart(1))"), "{held:?}");
    let both = "mad.wide.u32(at, t, 4, a); st.global.f32([at], 2.0);";
    let src = kernel("a: *mut f32, b: *mut f32, n: u32", &lines(both, "setp.gt.u32(p, bx, 1); if p { ret(); }"));
    let writes = "`st.global.f32` writes at an address that is not only its thread's";
    let want = format!("{}: {}", place(&src, "[at], 2.0")?, cannot(writes));
    assert_eq!(requires(&src, "k").err().ok_or("requires gave Ok")?, want);
    Ok(())
}

/// Kernel `k`, in which the first thread of each block sets up the mbarrier `bar` for one arrival, fences, and after
/// the block's barrier arrives at it, expecting 1024 bytes, and copies the block's 256 floats of `x` to `tile`,
/// `cp.async.bulk`, which completes at it; then each thread waits for it, and does `lines`, which store at `y[i]`
/// what it reads of `tile` into `v`.
fn bulk(lines: &[&str]) -> String {
    let head = [
        "let tile: shared<[f32; 256], 16>;",
        "let bar: shared<[u64; 1], 8>;",
        "let (i, t, b, base, mine): (u32, u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(b, ctaid.x);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, b, 1024, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let first: pred;",
        "setp.lt.u32(first, t, 1);",
        "if first {",
        "    mbarrier.init.shared__cta.b64([bar], 1);",
        "}",
        "fence.proxy.async.shared__cta();",
        "bar.sync(0);",
        "if first {",
        "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);",
        "}",
        "if first {",
        "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 1024, [bar]);",
        "}",
        "let done: pred;",
        "label(wait);",
        "mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);",
        "if !done {",
        "    bra(wait);",
        "}",
        "let v: f32;",
    ];
    let lines: Vec<&str> = head.iter().chain(lines).copied().collect();
    module("", &kernel("x: *const f32, y: *mut f32, n: u32", &lines))
}

/// [`bulk`] of blocks of rows, along y: each thread stores at `y[ty * n + i]`, where `ty` is its index along y.
fn bulk_rows(lines: &[&str]) -> String {
    let src = bulk(lines);
    let index = ["mov.u32(t, tid.x);", "let (ty, row): (u32, u32);", "mov.u32(ty, tid.y);"];
    let src = swap(&src, &["mov.u32(t, tid.x);"], &index);
    swap(&src, &["mad.wide.u32(at_y, i, 4, y);"], &["mad.lo.u32(row, ty, n, i);", "mad.wide.u32(at_y, row, 4, y);"])
}

/// `src` with the lines `to` in place of the lines `from` of its kernel, each as [`kernel`] indents it.
fn swap(src: &str, from: &[&str], to: &[&str]) -> String {
    let lines = |ls: &[&str]| ls.iter().map(|l| format!("    {l}\n")).collect::<String>();
    let (from, to) = (lines(from), lines(to));
    assert!(src.contains(&from), "no {from:?} in {src}");
    src.replacen(&from, &to, 1)
}

/// What [`bulk`] does after the wait: each thread reads its float of `tile`, and stores it at `y[i]` if `i < n`.
const READS: [&str; 6] = [
    "ld.shared.f32(v, [mine]);",
    "let inside: pred;",
    "setp.lt.u32(inside, i, n);",
    "if inside {",
    "    st.global.f32([at_y], v);",
    "}",
];

/// The lines of [`bulk`] that set up the mbarrier, fence, arrive at it, copy, and wait for it.
const INIT: [&str; 3] = ["if first {", "    mbarrier.init.shared__cta.b64([bar], 1);", "}"];
const FENCE: [&str; 1] = ["fence.proxy.async.shared__cta();"];
const ARRIVE: [&str; 3] = ["if first {", "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);", "}"];
const COPY: [&str; 3] = [
    "if first {",
    "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 1024, [bar]);",
    "}",
];
const WAIT: [&str; 1] = ["mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);"];
const LOOP: [&str; 3] = ["if !done {", "    bra(wait);", "}"];

/// A copy of global memory to shared memory that completes at an mbarrier, `cp.async.bulk`, is safe where the first
/// thread of each block sets the mbarrier up for one arrival and fences before the block's barrier, arrives at it
/// expecting the bytes that its copies write, and copies; and each thread waits for it to complete before it reads what
/// they wrote. So it is past a jump that keeps the others from setting it up, with `.acquire.cta` and `.release.cta`,
/// with `fence.mbarrier_init.release.cluster`, by two copies of half the bytes, out of the wait's loop by a jump that
/// its result takes, and in a block of rows whose rows past the first jump past what the first thread does. The
/// launch's `x` has a whole tile for each block, at a multiple of 16 bytes, and the PTX is that of the kernel with
/// `unsafe`.
#[test]
fn a_bulk_copy_that_each_thread_waits_for_at_an_mbarrier_is_safe() -> Result {
    let src = bulk(&READS);
    let want = [
        "-1*Threads(0) + 256 >= 0 (SharedInside)",
        "-256*Blocks(0) + 1*Len(0) >= 0 (Inside(0))",
        "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))",
        "Aligned(0, 16)",
    ];
    assert_eq!(requires(&src, "k")?, want);
    proved(&src)?;
    let jumped = [
        "let later: pred;",
        "setp.gt.u32(later, t, 0);",
        "if later {",
        "    bra(set);",
        "}",
        "mbarrier.init.shared__cta.b64([bar], 1);",
        "label(set);",
    ];
    let halves = [
        "if first {",
        "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 512, [bar]);",
        "}",
        "if first {",
        "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile + 512], [at_x + 512], 512, [bar]);",
        "}",
    ];
    let out = ["if done {", "    bra(read);", "}", "bra(wait);", "label(read);"];
    // In a block of rows, the rows past the first jump past what the first thread alone does.
    let set = [
        &["let later: pred;", "setp.gt.u32(later, ty, 0);", "if later {", "    bra(set);", "}"][..],
        &INIT,
        &["label(set);"],
    ];
    let rows = swap(&bulk_rows(&READS), &INIT, &set.concat());
    let sent = [&["if later {", "    bra(sent);", "}"][..], &ARRIVE, &COPY, &["label(sent);"]].concat();
    proved(&swap(&rows, &[&ARRIVE[..], &COPY].concat(), &sent))?;
    for (from, to) in [
        (&INIT[..], &jumped[..]),
        (&WAIT, &["mbarrier.try_wait.parity.acquire.cta.shared__cta.b64(done, [bar], 0);"]),
        (&ARRIVE, &["if first {", "    mbarrier.arrive.expect_tx.release.cta.shared__cta.b64(_, [bar], 1024);", "}"]),
        (&FENCE, &["fence.mbarrier_init.release.cluster();"]),
        (&COPY, &halves),
        (&LOOP, &out),
    ] {
        proved(&swap(&src, from, to))?;
    }
    // Told from the others of a block of rows by one compare of a sum of its indices, each of which is 0 where it is.
    let row = "let (ty, row): (u32, u32);\n    mov.u32(ty, tid.y);";
    let summed = |sum: &str| {
        let first = format!("let e: u32;\n    {sum}\n    setp.lt.u32(first, e, 1);");
        let src = bulk_rows(&READS).replace("setp.lt.u32(first, t, 1);", &first);
        assert!(src.contains(row) && src.contains(&first), "{src}");
        src
    };
    proved(&summed("mad.lo.u32(e, ty, 4, t);"))?;
    let other = "`mbarrier.init.shared::cta.b64` may run on another thread than the first of its block, of index 0 \
                 along each axis, which alone sets up an mbarrier, arrives at it and copies";
    refused(&summed("mov.u32(e, ty);"), "b64([bar], 1)", other)?;
    // To the launch's shared memory, and an mbarrier in it: the launch holds the bytes of each.
    let lent = |from: &str, to: &str| {
        let src = src.replace(from, to);
        requires(&src, "k").map(|held| (held, src))
    };
    let (held, tile) = lent("let tile: shared<[f32; 256], 16>;", "let tile: shared<[f32], 16>;")?;
    let [threads, x, y, aligned] = want;
    let threads = threads.replace("+ 256", "+ 1*Shared").replace("-1*", "-4*");
    assert_eq!(held, [&threads, x, y, "1*Shared + -1024 >= 0 (SharedInside)", aligned]);
    proved(&tile)?;
    let (held, bar) = lent("let bar: shared<[u64; 1], 8>;", "let bar: shared<[u64], 8>;")?;
    assert!(held.contains(&"1*Shared + -8 >= 0 (SharedInside)".into()), "{held:?}");
    proved(&bar)
}

/// A bulk copy and its mbarrier are refused where kernite cannot prove them safe: where an mbarrier may be reached
/// before the first thread of its block has set it up and fenced past a barrier, or by more than it is set up for, or
/// may complete before what its copies write is there; where a thread reaches what a copy writes on a way with no wait
/// that saw it complete, or ends with one in flight; and where a copy reaches outside its memory, or what another
/// writes, or an mbarrier's.
#[test]
fn a_bulk_copy_or_an_mbarrier_that_kernite_cannot_prove_safe_is_refused() -> Result {
    let src = bulk(&READS);
    let copy = "`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes`";
    let init = "`mbarrier.init.shared::cta.b64`";
    let arrive = "`mbarrier.arrive.expect_tx.shared::cta.b64`";
    let wait = "`mbarrier.try_wait.parity.shared::cta.b64`";
    let first = |line: &str| vec!["if first {".to_string(), format!("    {line}"), "}".to_string()];
    let copying = |to: &str, from: &str, bytes: u32| {
        first(&format!(
            "cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([{to}], [{from}], {bytes}, [bar]);"
        ))
    };
    let swapped =
        |src: &str, from: &[&str], to: &[String]| swap(src, from, &to.iter().map(String::as_str).collect::<Vec<_>>());
    let arrived = |bytes: u32| first(&format!("mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], {bytes});"));
    let two = |a: &[String], b: &[String]| [a, b].concat();
    let ready = "reaches an mbarrier on a way where no barrier comes after the first thread of its block sets it up, \
                 `mbarrier.init`, and fences, `fence.proxy.async.shared::cta`";
    let unwaited = "reaches shared memory that a bulk copy writes, `cp.async.bulk`, on a way where no wait that saw \
                    its mbarrier complete comes before it";
    let flight = "ends its thread with a bulk copy, `cp.async.bulk`, in flight: a wait that sees its mbarrier complete \
                  comes before";
    let looped = [
        "let (r, more): (u32, pred);",
        "mov.u32(r, 0);",
        "label(again);",
        "if first {",
        "    mbarrier.init.shared__cta.b64([bar], 1);",
        "}",
        "add.u32(r, r, 1);",
        "setp.lt.u32(more, r, 2);",
        "if more {",
        "    bra(again);",
        "}",
    ];
    let wide = src.replace("let bar: shared<[u64; 1], 8>;", "let bar: shared<[u64; 2], 16>;");
    let inits = two(&INIT.map(String::from), &first("mbarrier.init.shared__cta.b64([bar + 0], 1);"));
    let cases: Vec<(String, &str, String)> = vec![
        (
            swap(&src, &WAIT, &["mbarrier.try_wait.parity.relaxed.cta.shared__cta.b64(done, [bar], 0);"]),
            "b64(done",
            "`mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64` has `.relaxed`, which one that kernite proves safe \
             has not"
                .into(),
        ),
        (
            swapped(&src, &ARRIVE, &first("mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], t);")),
            "t);",
            format!("{arrive} takes a number that kernite does not know"),
        ),
        (
            swap(&src, &WAIT, &[
                "let at: u32;",
                "mov.u32(at, bar);",
                "mad.lo.u32(at, t, 8, at);",
                "mbarrier.try_wait.parity.shared__cta.b64(done, [at], 0);",
            ]),
            "[at], 0",
            format!("{wait} reaches an mbarrier at an address that is no constant place of a variable of the kernel's"),
        ),
        (
            swap(&wide, &WAIT, &[
                "let at: u32;",
                "mov.u32(at, bar);",
                "add.u32(at, at, 4);",
                "mbarrier.try_wait.parity.shared__cta.b64(done, [at], 0);",
            ]),
            "[at], 0",
            format!("{wait} reaches an mbarrier outside its variable, or at an address that is no multiple of 8 bytes"),
        ),
        (
            swapped(&src, &INIT, &first("mbarrier.init.shared__cta.b64([bar], 7);")),
            "7);",
            format!("{init} sets up an mbarrier for more arrivals than one"),
        ),
        (
            swap(&src, &WAIT, &["mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0x1);"]),
            "0x1",
            format!("{wait} waits for parity 1 of its mbarrier, where the round it waits for is of parity 0"),
        ),
        (
            swapped(&src, &COPY, &copying("tile", "at_x", 0)),
            "0, [bar]",
            format!("{copy} copies no bytes"),
        ),
        (
            swapped(&src, &COPY, &copying("mine", "at_x", 1024)),
            "[mine], [at_x]",
            format!(
                "{copy} copies to an address that is no constant place of a variable of the kernel's shared \
                 memory"
            ),
        ),
        (
            swapped(&src, &COPY, &copying("tile + 8", "at_x", 1008)),
            "[tile + 8]",
            format!("{copy} copies to bytes outside its variable, or at an address that is no multiple of 16 bytes"),
        ),
        (
            swapped(&src, &COPY, &copying("tile", "z", 1024)).replace("n: u32)", "n: u32, z: u64)"),
            "[z], 1024",
            format!("{copy} copies from an address that kernite cannot follow to a pointer of the kernel's"),
        ),
        (
            src.replace("x: *const f32", "x: *mut f32"),
            "[at_x], 1024",
            format!(
                "{copy} copies from memory the kernel may write, a `*mut` pointer's, at a time kernite does not \
                 know"
            ),
        ),
        (
            swapped(&src, &COPY, &copying("tile", "at_x + 4", 1008)),
            "[at_x + 4]",
            format!("{copy} copies from an address that is not a multiple of 16 bytes from its pointer"),
        ),
        (
            swap(&src, &ARRIVE, &[
                "let odd: pred;",
                "and.pred(odd, first, first);",
                "if odd {",
                "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);",
                "}",
            ]),
            "b64(_, [bar], 1024",
            format!("{arrive} runs under a guard that kernite does not follow"),
        ),
        (
            swapped(&src, &INIT, &inits),
            "b64([bar + 0]",
            format!("{init} sets up an mbarrier that another instruction sets up as well"),
        ),
        (
            swapped(
                &src,
                &ARRIVE,
                &two(&arrived(512), &first("mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar + 0], 512);")),
            ),
            "b64(_, [bar + 0]",
            format!("{arrive} arrives at its mbarrier again before a wait saw its round complete"),
        ),
        (
            swap(&src, &INIT, &[]),
            "b64(_, [bar], 1024",
            format!("{arrive} reaches an mbarrier that no instruction sets up, `mbarrier.init`"),
        ),
        (
            swap(&src, &ARRIVE, &[]),
            "mbarrier__complete_tx__bytes([tile]",
            format!("{copy} reaches an mbarrier that no instruction arrives at, `mbarrier.arrive.expect_tx`"),
        ),
        (
            swapped(&src, &ARRIVE, &arrived(512)),
            "512);",
            format!("{arrive} expects 512 bytes of the copies that complete at its mbarrier, which copy 1024"),
        ),
        (
            swap(&src, &ARRIVE, &["mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);"]),
            "b64(_, [bar], 1024",
            format!(
                "{arrive} may run on another thread than the first of its block, of index 0 along each axis, which \
                 alone sets up an mbarrier, arrives at it and copies"
            ),
        ),
        (swap(&src, &INIT, &looped), "b64([bar], 1)", format!("{init} may run again on a thread's way, round a loop")),
        // A block of rows has threads of index 0 along x past the first row.
        (
            bulk_rows(&READS),
            "b64([bar], 1)",
            format!(
                "{init} may run on another thread than the first of its block, of index 0 along each axis, which \
                 alone sets up an mbarrier, arrives at it and copies"
            ),
        ),
        (swap(&src, &FENCE, &[]), "b64(_, [bar], 1024", format!("{arrive} {ready}")),
        (swap(&src, &["bar.sync(0);"], &[]), "b64(_, [bar], 1024", format!("{arrive} {ready}")),
        (
            swap(&src, &WAIT, &["let w: f32;", "ld.shared.f32(w, [mine]);", WAIT[0]]),
            "[mine]);",
            format!("`ld.shared.f32` {unwaited}"),
        ),
        (
            swap(&bulk(&["ret();"]), &[&WAIT[..], &LOOP].concat(), &[]),
            "ret();",
            format!("`ret` {flight}"),
        ),
        // The `ret` that ends the kernel's body, at its name, ends a thread as one of the kernel's own does.
        (swap(&bulk(&[]), &[&WAIT[..], &LOOP].concat(), &[]), "k(", format!("`ret` {flight}")),
        (
            swap(&src, &READS[..1], &["let w: u64;", "ld.shared.u64(w, [bar + 0]);", "ld.shared.f32(v, [mine]);"]),
            "[bar + 0]",
            "`ld.shared.u64` reaches the memory of an mbarrier, which the instructions of an mbarrier alone may reach"
                .into(),
        ),
        (
            swapped(&wide, &COPY, &two(&copying("tile", "at_x", 1008), &copying("bar", "at_x + 1008", 16))),
            "[bar], [at_x + 1008]",
            format!(
                "{copy} copies to the memory of an mbarrier, which the instructions of an mbarrier alone may \
                 reach"
            ),
        ),
        (
            swapped(&src, &COPY, &two(&copying("tile", "at_x", 512), &copying("tile + 256", "at_x + 512", 512))),
            "[tile + 256]",
            format!("{copy} copies to bytes of shared memory that another bulk copy writes"),
        ),
    ];
    let mut wrong = Vec::new();
    for (src, needle, error) in &cases {
        let got = requires(src, "k").err().unwrap_or_else(|| "proved".into());
        let want = format!("{}: {}", place(src, needle).unwrap_or_default(), cannot(error));
        if got != want {
            wrong.push(format!("want {want}\n got {got}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
    for (src, needle, error) in cases {
        refused(&src, needle, &error)?;
    }
    Ok(())
}

/// A kernel whose first thread asks once to cancel the launch of a block that has not started, and stores at `y[i]`
/// whether it did, by `lines` in place of [`CANCEL`]'s lines.
fn cancel(lines: &[&str]) -> String {
    let head = [
        "let answer: shared<[u64; 2], 16>;",
        "let bar: shared<[u64; 1], 8>;",
        "let (i, t, v): (u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "let at_y: u64;",
        "mad.wide.u32(at_y, i, 4, y);",
        "let (first, done, canceled, inside): (pred, pred, pred, pred);",
        "setp.lt.u32(first, t, 1);",
        "if first {",
        "    mbarrier.init.shared__cta.b64([bar], 1);",
        "}",
        "fence.proxy.async.shared__cta();",
        "bar.sync(0);",
        "if first {",
        "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 16);",
        "}",
    ];
    let tail = [
        "label(wait);",
        "mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);",
        "if !done {",
        "    bra(wait);",
        "}",
        "setp.lt.u32(inside, i, n);",
        "if inside {",
        "    st.global.u32([at_y], v);",
        "}",
    ];
    let (wait, store) = tail.split_at(5);
    let lines: Vec<&str> = head.iter().chain(lines).chain(wait).chain(&ANSWER).chain(store).copied().collect();
    module("", &kernel("y: *mut u32, n: u32", &lines))
}

/// The lines of [`cancel`] that read the answer and ask of it whether the ask canceled a launch.
const ANSWER: [&str; 4] = [
    "let r: b128;",
    "ld.shared.b128(r, [answer]);",
    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, r);",
    "selp.u32(v, 1, 0, canceled);",
];

/// The lines of [`cancel`] that ask to cancel a launch.
const CANCEL: [&str; 3] = [
    "if first {",
    "    clusterlaunchcontrol.try_cancel.async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);",
    "}",
];

/// An ask to cancel the launch of a block that has not started, `clusterlaunchcontrol.try_cancel`, is safe as a copy
/// in bulk that completes at an mbarrier is: it writes its answer, 16 bytes, to shared memory at a multiple of 16
/// bytes, and the threads read it once a wait saw the mbarrier complete. What it asks of the answer is a register's,
/// and the threads of a block have it the same, so that a jump on it may pass a barrier.
#[test]
fn an_ask_to_cancel_a_launch_that_each_thread_waits_for_at_an_mbarrier_is_safe() -> Result {
    let src = cancel(&CANCEL);
    assert_eq!(requires(&src, "k")?, ["-1*Param(1) + 1*Len(0) >= 0 (Inside(0))"]);
    proved(&src)?;
    let jump = ["if !canceled {", "    bra(skip);", "}", "bar.sync(1);", "label(skip);"];
    let jumps = swap(&src, &["selp.u32(v, 1, 0, canceled);"], &[&["selp.u32(v, 1, 0, canceled);"][..], &jump].concat());
    proved(&jumps)?;
    let often = "`bar.sync` is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often";
    // What the first thread loads again is what a way to the join gave, which differs between the threads.
    let load = "ld.shared.b128(r, [answer]);";
    let again = ["ld.shared.b128(r, [answer]);", "if first {", "    ld.shared.b128(r, [answer]);", "}"];
    refused(&swap(&jumps, &[load], &again), "sync(1)", often)
}

/// An ask to cancel a launch is refused where kernite cannot prove it safe: of more than the block, where its answer is
/// outside its variable or at no multiple of 16 bytes, and where a thread may ask again in one round of its mbarrier.
#[test]
fn an_ask_to_cancel_a_launch_that_kernite_cannot_prove_safe_is_refused() -> Result {
    let src = cancel(&CANCEL);
    let name = "`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128`";
    let asked = |at: &str| {
        let line = format!(
            "    clusterlaunchcontrol.try_cancel.async.shared__cta.mbarrier__complete_tx__bytes.b128([{at}], [bar]);"
        );
        swap(&src, &CANCEL, &["if first {", &line, "}"])
    };
    let outside =
        format!("{name} writes its answer outside its variable, or at an address that is no multiple of 16 bytes");
    let wide = asked("answer + 8").replace("shared<[u64; 2], 16>", "shared<[u64; 4], 16>");
    // An answer at a multiple of 8 bytes alone, which no thread reads, as `ld.shared.b128` reads at a multiple of 16.
    let unread = swap(&src, &ANSWER, &["mov.u32(v, 1);"]);
    let loose = unread.replace("shared<[u64; 2], 16>", "shared<[u64; 2], 8>");
    let looped = [
        &["let (k, more): (u32, pred);", "mov.u32(k, 0);", "label(again);"][..],
        &CANCEL,
        &["add.u32(k, k, 1);", "setp.lt.u32(more, k, 2);", "if more {", "    bra(again);", "}"],
    ]
    .concat();
    let all =
        "clusterlaunchcontrol.try_cancel.async.shared__cta.mbarrier__complete_tx__bytes.multicast__cluster__all.b128";
    let twice = "copies twice in one round of its mbarrier";
    let cases: Vec<(String, &str, String)> = vec![
        (
            src.replace("clusterlaunchcontrol.try_cancel.async.shared__cta.mbarrier__complete_tx__bytes.b128", all),
            "b128([answer]",
            "`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128` \
             has `.multicast::cluster::all`, which one that kernite proves safe has not"
                .into(),
        ),
        (wide, "[answer + 8]", outside.clone()),
        (loose, "[answer], [bar]", outside),
        (swap(&src, &CANCEL, &looped), "b128([answer], [bar])", format!("{name} {twice}")),
    ];
    for (src, needle, error) in cases {
        refused(&src, needle, &error)?;
    }
    Ok(())
}

/// What is wrong with an ask to cancel a launch that may come again where the one before may have failed.
const AGAIN: &str = "may ask to cancel a launch again on a thread's way that took no jump where the answer of the ask \
                     before said it canceled one, which PTX leaves undefined once an ask failed";

/// Kernel `k`, whose blocks each add 1 to `y` at their index, then ask to cancel the launch of another, round after
/// round, and add 1 at the index of each block whose launch they canceled, while they cancel one. A round of its loop
/// asks twice, as each ask's round of the mbarrier is of another parity: each half waits for its round, loads the
/// answer, leaves the loop where the ask canceled none, and asks the answer for the block's index.
fn canceling() -> String {
    let half = |parity: u32| {
        [
            "bar.sync(0);".to_string(),
            "if first {".into(),
            "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 16);".into(),
            "}".into(),
            "if first {".into(),
            "    clusterlaunchcontrol.try_cancel.async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);"
                .into(),
            "}".into(),
            format!("label(wait{parity});"),
            format!("mbarrier.try_wait.parity.shared__cta.b64(done, [bar], {parity});"),
            "if !done {".into(),
            format!("    bra(wait{parity});"),
            "}".into(),
            "ld.shared.b128(r, [answer]);".into(),
            "fence.proxy.async.shared__cta();".into(),
            "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, r);".into(),
            "if !canceled {".into(),
            "    bra(finish);".into(),
            "}".into(),
            "clusterlaunchcontrol.query_cancel.get_first_ctaid__x.b32.b128(b, r);".into(),
        ]
        .into_iter()
        .chain(WORK.map(String::from))
        .collect::<Vec<String>>()
    };
    let head = [
        "let answer: shared<[u64; 2], 16>;",
        "let bar: shared<[u64; 1], 8>;",
        "let (t, b): (u32, u32);",
        "let r: b128;",
        "let at: u64;",
        "let (first, done, canceled, inside): (pred, pred, pred, pred);",
        "mov.u32(t, tid.x);",
        "setp.lt.u32(first, t, 1);",
        "if first {",
        "    mbarrier.init.shared__cta.b64([bar], 1);",
        "}",
        "fence.proxy.async.shared__cta();",
        "bar.sync(0);",
        "mov.u32(b, ctaid.x);",
    ];
    let lines: Vec<String> = head
        .iter()
        .chain(&WORK)
        .map(|l| l.to_string())
        .chain(["label(top);".to_string()])
        .chain(half(0))
        .chain(half(1))
        .chain(["bra(top);".to_string(), "label(finish);".into()])
        .collect();
    module("", &kernel("y: *mut u32, n: u32", &lines.iter().map(String::as_str).collect::<Vec<_>>()))
}

/// What [`canceling`] does for block `b`: add 1 to `y[b]`, where `b` is below `n`.
const WORK: [&str; 5] = [
    "setp.lt.u32(inside, b, n);",
    "mad.wide.u32(at, b, 4, y);",
    "if inside {",
    "    red.global.add.u32([at], 1);",
    "}",
];

/// A block may ask to cancel the launch of another again where a jump on the answer of the ask before went the way
/// where it canceled one, so round a loop that it leaves where one did not; and it may ask the answer for the index of
/// the block whose launch it canceled past such a jump, which is a number that its threads have the same. The listing
/// of the `unsafe fn` says its address comes from a value loaded from memory, where the safe one says what works it
/// out.
#[test]
fn a_block_may_ask_to_cancel_a_launch_again_where_the_ask_before_canceled_one() -> Result {
    let src = canceling();
    assert_eq!(requires(&src, "k")?, ["-1*Param(1) + 1*Len(0) >= 0 (Inside(0))"]);
    let code = |src: &str| -> Result<Vec<String>> {
        Ok(kernite::ptx_str(src)?.lines().filter(|l| !l.starts_with("//")).map(String::from).collect())
    };
    assert_eq!(code(&src)?, code(&trusted(&src))?);
    let name = "`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128`";
    let ctaid = "`clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128` asks for the block whose launch an \
                 ask canceled on a way from the load of its answer that took no jump where it said the ask canceled \
                 one, which PTX leaves undefined";
    let jump = ["if !canceled {", "    bra(finish);", "}"];
    let first = "clusterlaunchcontrol.query_cancel.get_first_ctaid__x.b32.b128(b, r);";
    // No jump on the first answer, a jump that goes on where the ask canceled none, a jump on the answer of the ask
    // before the last, and an ask for the block's index before the jump.
    let unjumped = swap(&src, &jump, &[]);
    let wrong = swap(&src, &jump, &["if canceled {", "    bra(finish);", "}"]);
    let ask =
        "    clusterlaunchcontrol.try_cancel.async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);";
    let last = ask.replace("[answer]", "[answer + 0]");
    let stale = swap(&src, &[ask.trim_start(), "}", "label(wait1);"], &[last.trim_start(), "}", "label(wait1);"]);
    let stale = swap(&stale, &["    bra(wait1);", "}", "ld.shared.b128(r, [answer]);"], &["    bra(wait1);", "}"]);
    let early = swap(&src, &[&jump[..], &[first]].concat(), &[&[first][..], &jump].concat());
    // The first thread of a block stores at the index of the block whose work it does, which another block may store
    // at as well, as kernite does not know that the indices it gives two blocks differ.
    let added = WORK.map(|l| format!("    {l}\n")).concat();
    let stored: String = src
        .split(&added)
        .enumerate()
        .map(|(k, part)| match k {
            0 => part.to_string(),
            _ => format!(
                "    setp.ge.u32(inside, b, n);\n    mad.wide.u32(at, b, 4, y);\n    if inside {{\n        \
                 bra(skip{k});\n    }}\n    if first {{\n        st.global.u32([at], {k});\n    }}\n    \
                 label(skip{k});\n{part}"
            ),
        })
        .collect();
    let shared = "`st.global.u32` writes at an address that is not only its thread's";
    for (src, needle, error) in [
        (unjumped, "b128([answer], [bar])", format!("{name} {AGAIN}")),
        (wrong, "b128([answer], [bar])", format!("{name} {AGAIN}")),
        (stale, "b128([answer + 0], [bar])", format!("{name} {AGAIN}")),
        (early, "b128(b, r)", ctaid.to_string()),
        (stored, "[at], 2)", shared.to_string()),
    ] {
        refused(&src, needle, &error)?;
    }
    Ok(())
}

/// Kernel `k`, whose blocks' threads each put twice their float of `x`, or 0 past its `n`, in `tile`, fence and wait at
/// a barrier; then the first thread of the block copies the block's tile to its 256 floats of `y` in bulk, and each
/// thread waits for the reads of the group, and then does `lines`.
fn storing(lines: &[&str]) -> String {
    let head = [
        "let tile: shared<[f32; 256], 16>;",
        "let (i, t, b, base, mine): (u32, u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(b, ctaid.x);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "mad.wide.u32(at_y, b, 1024, y);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let (v, inside): (f32, pred);",
        "mov.f32(v, 0.0);",
        "setp.lt.u32(inside, i, n);",
        "if inside {",
        "    ld.global.nc.f32(v, [at_x]);",
        "}",
        "add.rn.f32(v, v, v);",
        "st.shared.f32([mine], v);",
        "fence.proxy.async.shared__cta();",
        "bar.sync(0);",
        "let first: pred;",
        "setp.lt.u32(first, t, 1);",
        "if first {",
        "    cp.async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);",
        "}",
        "cp.async.bulk.commit_group();",
        "cp.async.bulk.wait_group.read(0);",
    ];
    let lines: Vec<&str> = head.iter().chain(lines).copied().collect();
    module("", &kernel("x: *const f32, y: *mut f32, n: u32", &lines))
}

/// The lines of [`storing`] that copy the tile to `y`, commit the copy, wait for its group, and fence.
const STORE: [&str; 3] = ["if first {", "    cp.async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);", "}"];
const COMMIT: [&str; 1] = ["cp.async.bulk.commit_group();"];
const READ: [&str; 1] = ["cp.async.bulk.wait_group.read(0);"];

/// A copy of `cp.async` of each thread's float of `x` to its word of `tile`, and the first thread's write of its word.
const COPIED: [&str; 3] = ["if inside {", "    cp.async.ca.shared.global([mine], [at_x], 4);", "}"];
const OWN: [&str; 3] = ["if first {", "    st.shared.f32([mine], w);", "}"];

/// A copy in bulk of shared memory to global memory, `cp.async.bulk.global.shared::cta.bulk_group`, is safe where it
/// writes memory lent to be written that nothing else of the kernel reaches, apart from what other threads write, at
/// most once on a thread's way; where each write of the shared memory it reads has a fence of the async proxy of its
/// thread's, `fence.proxy.async`, after it, before the block's barrier and the copy; and where its thread waits for
/// the reads of its group, `cp.async.bulk.wait_group.read`, before it ends, and before the barrier past which a thread
/// writes what it reads. So it is with `cp.async.bulk.wait_group`, which waits for its writes as well, with the fence
/// of the async proxy of each state space, past a jump that keeps the other threads from it, with the other threads
/// reading what it reads while it is in flight, with its thread writing it past the wait, and with each thread writing
/// it again past a barrier after the wait. The launch's `y` has a whole tile for each block, at a multiple of 16 bytes,
/// and the PTX is that of the kernel with `unsafe`; where each thread copies the tile, a block has one thread.
#[test]
fn a_bulk_copy_to_global_memory_that_its_thread_waits_for_is_safe() -> Result {
    let src = storing(&[]);
    let want = [
        "-1*Threads(0) + 256 >= 0 (SharedInside)",
        "-256*Blocks(0) + 1*Len(1) >= 0 (Inside(1))",
        "-1*Param(2) + 1*Len(0) >= 0 (Inside(0))",
        "Aligned(1, 16)",
    ];
    assert_eq!(requires(&src, "k")?, want);
    proved(&src)?;
    let jumped = [
        "let later: pred;",
        "setp.gt.u32(later, t, 0);",
        "if later {",
        "    bra(sent);",
        "}",
        "cp.async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);",
        "label(sent);",
    ];
    for (from, to) in
        [(&READ[..], &["cp.async.bulk.wait_group(0);"][..]), (&FENCE, &["fence.proxy.async();"]), (&STORE, &jumped)]
    {
        proved(&swap(&src, from, to))?;
    }
    proved(&storing(&["let w: f32;", "ld.shared.f32(w, [mine]);"]))?;
    proved(&storing(&["if first {", "    st.shared.f32([mine], v);", "}"]))?;
    proved(&storing(&["bar.sync(0);", "st.shared.f32([mine], v);"]))?;
    let each = swap(&src, &STORE, &["cp.async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);"]);
    assert_eq!(requires(&each, "k")?.first().map(String::as_str), Some("-1*Threads(0) + 1 >= 0 (Apart(1))"));
    proved(&each)?;
    Ok(())
}

/// A copy in bulk of shared memory to global memory is refused where kernite cannot prove it safe: where it copies a
/// number of bytes that kernite does not know, or none; where it writes where kernite cannot follow it, or memory lent
/// to be read, or at an address that is no multiple of 16 bytes from its pointer, or what another thread writes, or
/// memory that the kernel reaches elsewhere; where it reads shared memory where kernite cannot follow it, or at an
/// address that may be no multiple of 16 bytes, or outside its variable, or that a copy writes, of `cp.async` or in
/// bulk to shared memory; where it may run again; where a write of what it reads has no fence of its thread's after it before the barrier or the copy; where
/// another thread writes what it reads between the same barriers, or past a barrier before its thread waits for it, or
/// its own thread does before it waits; and where its thread ends with it in flight, as after a wait for all groups but
/// the last, or with the commit and the wait of `cp.async`, whose groups it is not in, as a copy of `cp.async` is in
/// none of a bulk copy's.
#[test]
fn a_bulk_copy_to_global_memory_that_kernite_cannot_prove_safe_is_refused() -> Result {
    let src = storing(&[]);
    let store = "`cp.async.bulk.global.shared::cta.bulk_group`";
    let first = |line: String| vec!["if first {".to_string(), format!("    {line}"), "}".to_string()];
    let copy = |to: &str, from: &str, bytes: &str| {
        first(format!("cp.async.bulk.global.shared__cta.bulk_group([{to}], [{from}], {bytes});"))
    };
    let swapped =
        |src: &str, from: &[&str], to: &[String]| swap(src, from, &to.iter().map(String::as_str).collect::<Vec<_>>());
    let lines = |ls: &[&str]| ls.iter().map(|l| l.to_string()).collect::<Vec<_>>();
    let unfenced = "copies from shared memory that a thread may write with no fence of its own after the write, \
                    `fence.proxy.async.shared::cta`, before a barrier or this copy";
    let flight = "`ret` ends its thread with a bulk copy, `cp.async.bulk`, in flight: \
                  `cp.async.bulk.wait_group.read` waits for it";
    let looped = [
        "let (r, more): (u32, pred);",
        "mov.u32(r, 0);",
        "label(again);",
        "if first {",
        "    cp.async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);",
        "}",
        "add.u32(r, r, 1);",
        "setp.lt.u32(more, r, 2);",
        "if more {",
        "    bra(again);",
        "}",
    ];
    let write = "st.shared.f32([mine], v);";
    let outside = "reaches memory before it starts, or past where it ends, whatever the launch is";
    let again = ["let w: f32;", "mov.f32(w, 1.0);", "st.shared.f32([mine], w);"];
    let cases: Vec<(String, &str, String)> = vec![
        (
            swapped(
                &src,
                &STORE,
                &[lines(&["let size: u32;", "mov.u32(size, 1024);"]), copy("at_y", "tile", "size")].concat(),
            ),
            "size);",
            format!("{store} takes a number that kernite does not know"),
        ),
        (swapped(&src, &STORE, &copy("at_y", "tile", "0x0")), "0x0", format!("{store} copies no bytes")),
        (
            swapped(&src, &STORE, &copy("z", "tile", "1024")).replace("n: u32)", "n: u32, z: u64)"),
            "[z]",
            format!("{store} copies to an address that kernite cannot follow to a pointer of the kernel's"),
        ),
        (
            src.replace("y: *mut f32", "y: *const f32"),
            "[at_y], [tile]",
            format!("{store} writes through a `*const` pointer, memory lent to be read"),
        ),
        (
            swapped(&src, &STORE, &copy("at_y + 4", "tile", "1008")),
            "[at_y + 4]",
            format!("{store} copies to an address that is not a multiple of 16 bytes from its pointer"),
        ),
        (
            storing(&["let w: f32;", "if first {", "    ld.global.f32(w, [at_y]);", "}"]),
            "[at_y]);",
            "`ld.global.f32` reaches memory that a bulk copy, `cp.async.bulk`, writes, which that copy alone may reach"
                .into(),
        ),
        (
            swapped(&src, &STORE, &[lines(&["let s: u32;", "mov.u32(s, t);"]), copy("at_y", "s", "1024")].concat()),
            "[s]",
            format!(
                "{store} reaches shared memory at an address that kernite cannot follow to a variable of the kernel's"
            ),
        ),
        (
            swapped(&src, &STORE, &copy("at_y", "tile + 4", "1008")),
            "[tile + 4]",
            format!("{store} reaches shared memory at an address that may be no multiple of 16 bytes"),
        ),
        (swapped(&src, &STORE, &copy("at_y", "tile + 16", "1024")), "[tile + 16]", format!("{store} {outside}")),
        (
            swap(&src, &[write], &[&COPIED[..], &["cp.async.wait_all();"]].concat()),
            "[tile], 1024",
            format!("{store} copies from shared memory that a copy writes as well, which kernite does not follow"),
        ),
        (
            swap(&src, &STORE, &looped),
            "bulk_group([at_y]",
            format!("{store} may run again on a thread's way, round a loop"),
        ),
        (swap(&src, &FENCE, &[]), "[tile], 1024", format!("{store} {unfenced}")),
        (swap(&src, &[write, FENCE[0]], &[FENCE[0], write]), "[tile], 1024", format!("{store} {unfenced}")),
        (
            storing(&again),
            "[mine], w",
            "`st.shared.f32` writes a word of shared memory that another thread of its block may reach between the \
             same barriers"
                .into(),
        ),
        (
            swap(&src, &COMMIT, &[&COMMIT[..], &["bar.sync(0);"], &again].concat()),
            "[mine], w",
            "`st.shared.f32` writes a word of shared memory that a bulk copy of another thread of its block, \
             `cp.async.bulk`, may read before the barrier after that thread waits for it"
                .into(),
        ),
        (
            swap(&src, &COMMIT, &[&COMMIT[..], &["let w: f32;", "mov.f32(w, 1.0);"], &OWN].concat()),
            "[mine], w",
            "`st.shared.f32` writes shared memory that a bulk copy of its own thread, `cp.async.bulk`, may still read: \
             `cp.async.bulk.wait_group.read` waits for it"
                .into(),
        ),
        (swap(&src, &READ, &[]), "k(", flight.into()),
        (swap(&src, &READ, &["cp.async.bulk.wait_group.read(1);"]), "k(", flight.into()),
        (
            src.replace("shared<[f32; 256], 16>", "shared<[f32; 256], 4>"),
            "[tile], 1024",
            format!("{store} reaches shared memory at an address that may be no multiple of 16 bytes"),
        ),
        (
            bulk(&[&["let at_z: u64;", "mad.wide.u32(at_z, b, 1024, y);"][..], &STORE, &COMMIT, &READ].concat())
                .replace("([at_y], [tile]", "([at_z], [tile]"),
            "[tile], 1024",
            format!("{store} copies from shared memory that a copy writes as well, which kernite does not follow"),
        ),
        (
            copying(&["cp.async.bulk.commit_group();", "cp.async.bulk.wait_group(0);", "bar.sync(0);"]),
            "[j]);",
            "`ld.shared.f32` reaches a word of shared memory that a copy of another thread of its block, `cp.async`, \
             may write before the barrier after that thread waits for it"
                .into(),
        ),
        (swap(&src, &[COMMIT[0], READ[0]], &["cp.async.commit_group();", "cp.async.wait_all();"]), "k(", flight.into()),
    ];
    let mut wrong = Vec::new();
    for (src, needle, error) in &cases {
        let got = requires(src, "k").err().unwrap_or_else(|| "proved".into());
        let want = format!("{}: {}", place(src, needle).unwrap_or_default(), cannot(error));
        if got != want {
            wrong.push(format!("want {want}\n got {got}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
    for (src, needle, error) in cases {
        refused(&src, needle, &error)?;
    }
    Ok(())
}

/// Kernel `k`, whose blocks run in clusters of 2: each thread works out the address of its word of `tile` in the other
/// block of its cluster, of rank `1 - rank`, as `mapa` gives it, puts its float of `x`, or 0 past its `n`, in its own
/// word, and the cluster waits at a barrier; then each thread reads the other block's word into its float of `y`, and
/// the cluster waits at a barrier again; then each thread does `lines`.
fn clustering(lines: &[&str]) -> String {
    let head = [
        "let tile: shared<[f32; 256], 4>;",
        "let (i, t, base, mine): (u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(t, tid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let (rank, other, far): (u32, u32, u32);",
        "mov.u32(rank, cluster_ctarank);",
        "sub.u32(other, 1, rank);",
        "mapa.shared__cluster.u32(far, mine, other);",
        "let (at_x, at_y): (u64, u64);",
        "mad.wide.u32(at_x, i, 4, x);",
        "mad.wide.u32(at_y, i, 4, y);",
        "let (v, inside): (f32, pred);",
        "mov.f32(v, 0.0);",
        "setp.lt.u32(inside, i, n);",
        "if inside {",
        "    ld.global.nc.f32(v, [at_x]);",
        "}",
        "st.shared.f32([mine], v);",
        "barrier.cluster.arrive.release.aligned();",
        "barrier.cluster.wait.acquire.aligned();",
        "let w: f32;",
        "ld.shared__cluster.f32(w, [far]);",
        "barrier.cluster.arrive.release.aligned();",
        "barrier.cluster.wait.acquire.aligned();",
        "if inside {",
        "    st.global.f32([at_y], w);",
        "}",
    ];
    let lines: Vec<&str> = head.iter().chain(lines).copied().collect();
    module("", &format!("#[reqnctapercluster(2)]\n{}", kernel("x: *const f32, y: *mut f32, n: u32", &lines)))
}

/// A load of the shared memory of another block of the cluster, `ld.shared::cluster` at an address that `mapa` gives,
/// is safe where it is inside the variable, at a multiple of its bytes, of a block of the cluster; where a barrier of
/// the cluster, `barrier.cluster.arrive` and right after it `barrier.cluster.wait`, comes before it on every way, so that
/// the block has started, and after it on every way to the end of the thread, so that the block has not ended; and
/// where no thread of the cluster writes what it reads between the same barriers of the cluster, as a thread may past
/// the next. A wait at a barrier of the cluster is one of the block as well: a thread may read what another of its block
/// wrote before it. The launch runs its blocks in clusters of 2, which the kernel declares, and the PTX is that of the
/// kernel with `unsafe`.
#[test]
fn a_load_of_another_blocks_shared_memory_between_barriers_of_the_cluster_is_safe() -> Result {
    let src = clustering(&[]);
    let want = [
        "-1*Threads(0) + 256 >= 0 (SharedInside)",
        "-1*Param(2) + 1*Len(0) >= 0 (Inside(0))",
        "-1*Param(2) + 1*Len(1) >= 0 (Inside(1))",
        "-1*Cluster + 2 >= 0 (Fits)",
        "1*Cluster + -2 >= 0 (SharedInside)",
        "Cluster(2)",
    ];
    assert_eq!(requires(&src, "k")?, want);
    proved(&src)?;
    proved(&clustering(&["st.shared.f32([mine], w);"]))?;
    proved(&swap(&src, &REMOTE, &["let u: f32;", "ld.shared.f32(u, [base]);", REMOTE[0]]))?;
    Ok(())
}

/// The two halves of a barrier of the cluster, and the load of the other block's word, of [`clustering`]. A fault of a
/// barrier is at its name's last word, which is the first `aligned` of the kernel where it is the first barrier.
const ARRIVAL: [&str; 1] = ["barrier.cluster.arrive.release.aligned();"];
const CLUSTER_WAIT: [&str; 1] = ["barrier.cluster.wait.acquire.aligned();"];
const BARRIER: [&str; 2] = [ARRIVAL[0], CLUSTER_WAIT[0]];
const REMOTE: [&str; 1] = ["ld.shared__cluster.f32(w, [far]);"];

/// A barrier of the cluster, and a load of another block's shared memory, are refused where kernite cannot prove them
/// safe: a barrier whose arrival is `.relaxed`, or under a guard, or that a wait does not follow at once, or a wait that
/// comes after no arrival, or one that a jump that differs between the blocks of a cluster keeps some threads of the
/// cluster from; a store or an atomic of another block's shared memory, a load with a word of its name that a plain
/// load has not, or at an address that `mapa` did not give, or that may be no multiple of its bytes, or of a block
/// whose rank may be past the cluster's; and a load with no barrier of the cluster before it on some way,
/// or after it on some way to the end of its thread, or of what a thread of the cluster may write between the same
/// barriers of the cluster, or of what a copy writes.
#[test]
fn a_barrier_of_a_cluster_or_a_load_of_another_blocks_shared_memory_that_kernite_cannot_prove_safe_is_refused() -> Result
{
    let src = clustering(&[]);
    let (arrive, wait, load) = (
        "`barrier.cluster.arrive.release.aligned`",
        "`barrier.cluster.wait.acquire.aligned`",
        "`ld.shared::cluster.f32`",
    );
    let reads = "reads the shared memory of another block of its cluster";
    let parted = swap(
        &src,
        &BARRIER,
        &[
            "let lead: pred;",
            "setp.eq.u32(lead, rank, 0);",
            "if lead {",
            "    bra(skip);",
            "}",
            BARRIER[0],
            BARRIER[1],
            "label(skip);",
        ],
    );
    let copied = swap(
        &src,
        &["st.shared.f32([mine], v);"],
        &[
            "if inside {",
            "    cp.async.ca.shared.global([mine], [at_x], 4);",
            "}",
            "cp.async.commit_group();",
            "cp.async.wait_all();",
        ],
    );
    let cases: Vec<(String, &str, String)> = vec![
        (
            swap(&src, &ARRIVAL, &["barrier.cluster.arrive.relaxed.aligned();"]),
            "aligned();",
            "`barrier.cluster.arrive.relaxed.aligned` has `.relaxed`, which orders nothing kernite counts on: a barrier \
             of a cluster that it proves safe has `.release` and `.acquire`, or no word of its order"
                .into(),
        ),
        (
            swap(&src, &ARRIVAL, &["if inside {", "    barrier.cluster.arrive.release.aligned();", "}"]),
            "aligned();",
            format!("{arrive} runs under a guard, so that a thread of its cluster may not reach it"),
        ),
        (
            swap(&src, &BARRIER, &[ARRIVAL[0]]),
            "aligned();",
            format!(
                "{arrive} has no wait right after it, `barrier.cluster.wait`, with which kernite proves safe an \
                 arrival at a barrier of its cluster"
            ),
        ),
        (
            swap(&src, &BARRIER, &[CLUSTER_WAIT[0]]),
            "aligned();",
            format!(
                "{wait} has no arrival right before it, `barrier.cluster.arrive`, with which kernite proves safe a \
                 wait at a barrier of its cluster"
            ),
        ),
        (
            parted.clone(),
            "aligned();",
            format!(
                "{arrive} is on the way of a jump that not every thread of its cluster takes alike, so that they may \
                 not all reach it as often"
            ),
        ),
        (
            swap(&src, &REMOTE, &["st.shared__cluster.f32([far], v);", "mov.f32(w, v);"]),
            "f32([far]",
            "`st.shared::cluster.f32` reaches the shared memory of another block of its cluster but by a plain load, \
             `ld.shared::cluster`, which kernite does not follow"
                .into(),
        ),
        (
            swap(&src, &REMOTE, &["ld.volatile.shared__cluster.f32(w, [far]);"]),
            "f32(w, [far]",
            "`ld.volatile.shared::cluster.f32` has `.volatile`, which a plain load has not".into(),
        ),
        (
            swap(&src, &REMOTE, &["add.u32(far, far, 2);", REMOTE[0]]),
            "[far]",
            format!("{load} reaches shared memory at an address that may be no multiple of 4 bytes"),
        ),
        (
            swap(&src, &REMOTE, &["ld.shared__cluster.f32(w, [mine]);"]),
            "[mine]);",
            format!(
                "{load} reaches the shared memory of the cluster at an address that kernite cannot follow to a \
                 variable of the kernel's shared memory, as `mapa` gives it"
            ),
        ),
        (
            swap(&src, &["sub.u32(other, 1, rank);"], &["add.u32(other, rank, 1);"]),
            "[far]",
            format!("{load} reaches the shared memory of a block at a rank outside its cluster, whatever the launch is"),
        ),
        (
            swap(&src, &BARRIER, &[]),
            "[far]",
            format!(
                "{load} {reads} on a way where no barrier of the cluster, `barrier.cluster.arrive` and \
                 `barrier.cluster.wait`, comes before it, so that the block may not have started"
            ),
        ),
        (
            clustering(&[]).replacen(&format!("    {}\n    {}\n    if inside", BARRIER[0], BARRIER[1]), "    if inside", 1),
            "[far]",
            format!(
                "{load} {reads} on a way where no barrier of the cluster comes after it before its thread ends, so \
                 that the block may have ended"
            ),
        ),
        (
            swap(&src, &BARRIER, &[BARRIER[0], BARRIER[1], "st.shared.f32([mine], v);"]),
            "[far]",
            format!("{load} {reads}, which a thread of the cluster may write between the same barriers of the cluster"),
        ),
        (
            copied,
            "[far]",
            format!("{load} {reads}, which a copy writes, `cp.async`, at a time kernite does not follow"),
        ),
    ];
    let mut wrong = Vec::new();
    for (src, needle, error) in &cases {
        let got = requires(src, "k").err().unwrap_or_else(|| "proved".into());
        let want = format!("{}: {}", place(src, needle).unwrap_or_default(), cannot(error));
        if got != want {
            wrong.push(format!("want {want}\n got {got}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
    for (src, needle, error) in cases {
        refused(&src, needle, &error)?;
    }
    Ok(())
}

/// The lines of [`rounding`] that arm the first round of an iteration and the second, wait for each, and read the tile.
const ARM_A: [&str; 6] = [
    "if first {",
    "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);",
    "}",
    "if first {",
    "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 1024, [bar]);",
    "}",
];
const ARM_B: [&str; 6] = [
    "if first {",
    "    mbarrier.arrive.expect_tx.release.cta.shared__cta.b64(_, [bar], 1024);",
    "}",
    "if first {",
    "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_z], 1024, [bar]);",
    "}",
];
const WAIT_A: [&str; 5] = [
    "label(wait0);",
    "mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);",
    "if !done {",
    "    bra(wait0);",
    "}",
];
const WAIT_B: [&str; 5] = [
    "label(wait1);",
    "mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 1);",
    "if !done {",
    "    bra(wait1);",
    "}",
];
const READ_A: [&str; 1] = ["ld.shared.f32(v, [mine]);"];
const READ_B: [&str; 1] = ["ld.shared.f32(w, [mine]);"];
const MIDDLE: [&str; 2] = ["fence.proxy.async.shared__cta();", "bar.sync(1);"];

/// Kernel `k`, whose blocks each go round a loop `n` times, each time over two tiles of 256 floats of `x`: the first
/// thread arms one mbarrier for a round, arriving and copying tile `2 * (b * n + r)` in bulk, every thread waits for
/// the round, of parity 0, reads its float of the tile, fences that, and waits at a barrier; then the same for the next
/// tile, of parity 1; and each thread stores the sum of its two floats in `y`, at its index in the grid past `r` times
/// the grid's threads, if that is below `m`. Then each thread does `lines`.
fn rounding(lines: &[&str]) -> String {
    let head = [
        "let tile: shared<[f32; 256], 16>;",
        "let bar: shared<[u64; 1], 8>;",
        "let (t, b, base, mine, r, q, k, e): (u32, u32, u32, u32, u32, u32, u32, u32);",
        "mov.u32(t, tid.x);",
        "mov.u32(b, ctaid.x);",
        "mov.u32(base, tile);",
        "mad.lo.u32(mine, t, 4, base);",
        "let first: pred;",
        "setp.lt.u32(first, t, 1);",
        "if first {",
        "    mbarrier.init.shared__cta.b64([bar], 1);",
        "}",
        "fence.proxy.async.shared__cta();",
        "bar.sync(0);",
        "let (at_x, at_z, at_y): (u64, u64, u64);",
        "let (v, w): (f32, f32);",
        "let (done, stop, inside): (pred, pred, pred);",
        "let (i, j, step, threads, blocks): (u32, u32, u32, u32, u32);",
        "global_index(i);",
        "mov.u32(threads, ntid.x);",
        "mov.u32(blocks, nctaid.x);",
        "mul.lo.u32(step, threads, blocks);",
        "mov.u32(j, i);",
        "mov.u32(r, 0);",
        "label(round);",
        "setp.ge.u32(stop, r, n);",
        "if stop {",
        "    bra(end);",
        "}",
        "mad.lo.u32(q, b, n, r);",
        "add.u32(k, q, q);",
        "mad.wide.u32(at_x, k, 1024, x);",
        "add.u32(e, k, 1);",
        "mad.wide.u32(at_z, e, 1024, x);",
    ];
    let tail = [
        "fence.proxy.async.shared__cta();",
        "bar.sync(2);",
        "mad.wide.u32(at_y, j, 4, y);",
        "add.rn.f32(v, v, w);",
        "setp.lt.u32(inside, j, m);",
        "if inside {",
        "    st.global.f32([at_y], v);",
        "}",
        "add.u32(j, j, step);",
        "add.u32(r, r, 1);",
        "bra(round);",
        "label(end);",
    ];
    let lines: Vec<&str> =
        [&head[..], &ARM_A, &WAIT_A, &READ_A, &MIDDLE, &ARM_B, &WAIT_B, &READ_B, &tail, lines].concat();
    module("", &kernel("x: *const f32, y: *mut f32, n: u32, m: u32", &lines))
}

/// An mbarrier may go round after round in a loop: each round the first thread arms it, arriving and copying, and each
/// thread waits for it at the parity of its arrivals so far, 0 for the first round and 1 for the next, reads what the
/// copies wrote, fences that for the async proxy, by which a copy writes, and waits at a barrier before the next
/// round's arrival or copy. The loop goes round two rounds, so a wait has the same parity whichever round of the loop
/// it is. The PTX is that of the kernel with `unsafe`. The fence may be of all memory, come more than once, and come
/// where a thread has read nothing.
#[test]
fn an_mbarrier_may_go_round_after_round_with_a_barrier_between() -> Result {
    let src = rounding(&[]);
    let want = [
        "-1*Threads(0) + 256 >= 0 (SharedInside)",
        "-1*Threads(0)*Blocks(0) + -1*Threads(0)*Blocks(0)*Param(2) + 4294967296 >= 0 (Fits)",
        "-512*Blocks(0)*Param(2) + 1*Len(0) >= 0 (Inside(0))",
        "-1*Blocks(0)*Param(2) + 2147483648 >= 0 (Fits)",
        "-1*Param(3) + 1*Len(1) >= 0 (Inside(1))",
        "Aligned(0, 16)",
    ];
    assert_eq!(requires(&src, "k")?, want);
    proved(&src)?;
    proved(&swap(&src, &MIDDLE, &["fence.proxy.async();", "fence.proxy.async();", "bar.sync(1);", "bar.sync(1);"]))?;
    // The second tile, which no thread reads, needs no fence before the round after.
    proved(&swap(&src, &[&READ_B[..], &["fence.proxy.async.shared__cta();"]].concat(), &["mov.f32(w, 0.0);"]))?;
    Ok(())
}

/// Where `word` is in the first line of `src` that has `line`, as `line:column`.
fn at(src: &str, line: &str, word: &str) -> String {
    let (n, text) = src.lines().enumerate().find(|(_, l)| l.contains(line)).unwrap_or_default();
    format!("{}:{}", n + 1, text.find(word).map_or(0, |c| c + 1))
}

/// An mbarrier of rounds is refused where kernite cannot prove it safe: where an arrival or a copy arms it for another
/// round with no barrier after the wait that saw the last complete, or with a read of what its copies write that no
/// fence of the async proxy and then a barrier come after; where a copy of `cp.async` writes what its copies do, which
/// may be in flight past a fence and a barrier; where a copy runs twice in one round; where a wait gives another parity
/// than its round's, or its round may be of either, or no arrival came in it, or a wait saw it complete before; where
/// not every thread of the block comes to an arrival, or to the way on from a wait, as often, or another way comes
/// there.
#[test]
fn an_mbarrier_of_rounds_that_kernite_cannot_prove_safe_is_refused() -> Result {
    let src = rounding(&[]);
    let again = "arms its mbarrier for another round on a way where";
    let (arrive_b, wait_b) = ("release.cta.shared__cta", "(done, [bar], 1)");
    let arrival = "`mbarrier.arrive.expect_tx.release.cta.shared::cta.b64`";
    let wait = "`mbarrier.try_wait.parity.shared::cta.b64`";
    let reached = "a thread reaches what its copies write with no fence, `fence.proxy.async.shared::cta`, and then a \
                   barrier after it";
    let unfenced = format!("{arrival} {again} {reached}");
    let swapped = |from: &[&str], to: &[&str]| swap(&src, from, to);
    let twice = [
        "if first {",
        "    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 512);",
        "}",
        "let (c, more): (u32, pred);",
        "mov.u32(c, 0);",
        "label(twice);",
        "if first {",
        "    cp.async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 512, [bar]);",
        "}",
        "add.u32(c, c, 1);",
        "setp.lt.u32(more, c, 2);",
        "if more {",
        "    bra(twice);",
        "}",
    ];
    let split = [
        &["let later: pred;", "setp.gt.u32(later, t, 0);", "if later {", "    bra(other);", "}"][..],
        &WAIT_B,
        &["bra(joined);", "label(other);", "label(wait3);"],
        &["mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 1);", "if !done {", "    bra(wait3);", "}"],
        &["label(joined);"],
    ]
    .concat();
    let skipped = [
        &["let skip: pred;", "setp.gt.u32(skip, r, 5);", "if skip {", "    bra(read);", "}"][..],
        &WAIT_B,
        &["label(read);"],
    ]
    .concat();
    let later = ["let later: pred;", "setp.gt.u32(later, t, 0);", "if later {", "    bra(armed);", "}"];
    let parted = [&later[..], &ARM_B, &["label(armed);"]].concat();
    let late = [&ARM_B[3..], &WAIT_B, &ARM_B[..3]].concat();
    let rewait = [
        "label(wait2);",
        "mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0x0);",
        "if !done {",
        "    bra(wait2);",
        "}",
    ];
    let one = ["mov.f32(w, 0.0);"];
    let copied = [
        &["let at_c: u64;", "mad.wide.u32(at_c, t, 4, x);", "cp.async.ca.shared.global([mine], [at_c], 4);"][..],
        &["cp.async.commit_group();"],
        &MIDDLE,
        &["cp.async.wait_all();"],
    ]
    .concat();
    // Each case: its kernel, the line and the word of it where kernite refuses it, and why.
    let cases: Vec<(String, (&str, &str), String)> = vec![
        (
            swapped(&MIDDLE, &copied),
            ("cp.async.ca", "[mine]"),
            "`cp.async.ca.shared.global` copies to shared memory that a bulk copy writes as well, which kernite does \
             not follow"
                .into(),
        ),
        (
            swapped(&MIDDLE, &[]),
            (arrive_b, "b64(_"),
            format!("{arrival} {again} no barrier comes after the wait that saw the last complete"),
        ),
        (swapped(&MIDDLE, &["bar.sync(1);"]), (arrive_b, "b64(_"), unfenced.clone()),
        (swapped(&MIDDLE, &["bar.sync(1);", MIDDLE[0]]), (arrive_b, "b64(_"), unfenced.clone()),
        (
            swapped(&MIDDLE, &["fence.mbarrier_init.release.cluster();", "bar.sync(1);"]),
            (arrive_b, "b64(_"),
            unfenced.clone(),
        ),
        (
            swapped(&MIDDLE, &["if first {", "    fence.proxy.async.shared__cta();", "}", "bar.sync(1);"]),
            (arrive_b, "b64(_"),
            unfenced.clone(),
        ),
        (
            swapped(&MIDDLE, &[&MIDDLE[..], &["ld.shared.f32(w, [mine]);"]].concat()),
            (arrive_b, "b64(_"),
            unfenced.clone(),
        ),
        (swapped(&MIDDLE, &[MIDDLE[0], "ld.shared.f32(w, [mine]);", MIDDLE[1]]), (arrive_b, "b64(_"), unfenced.clone()),
        // The last read of the loop's, which the first round of the next time round it comes after.
        (
            swapped(&[&READ_B[..], &MIDDLE[..1]].concat(), &READ_B),
            ("shared__cta.b64(_", "b64(_"),
            format!("`mbarrier.arrive.expect_tx.shared::cta.b64` {again} {reached}"),
        ),
        (
            swapped(&ARM_A, &twice),
            ("[at_x], 512", "mbarrier__complete_tx__bytes("),
            "`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` copies twice in one round of its mbarrier"
                .into(),
        ),
        (
            swapped(&WAIT_B[1..2], &["mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0x0);"]),
            ("0x0", "0x0"),
            format!("{wait} waits for parity 0 of its mbarrier, where the round it waits for is of parity 1"),
        ),
        (
            swapped(&[&MIDDLE[..], &ARM_B, &WAIT_B, &READ_B].concat(), &one),
            ("(done, [bar], 0)", "0);"),
            format!(
                "{wait} waits for a round of its mbarrier that may be of parity 0 or 1, as an odd or an even number of \
                 its arrivals came before on a thread's way"
            ),
        ),
        (
            swapped(&[&ARM_B[..], &WAIT_B].concat(), &late),
            (wait_b, "b64("),
            format!(
                "{wait} waits for a round of its mbarrier on a way where no arrival comes before it in the round, \
                 `mbarrier.arrive.expect_tx`"
            ),
        ),
        (
            swapped(&MIDDLE, &[&MIDDLE[..], &rewait].concat()),
            ("0x0", "b64("),
            format!("{wait} waits again for a round of its mbarrier that a wait saw complete"),
        ),
        (
            swapped(&ARM_B, &parted),
            (arrive_b, "b64(_"),
            format!(
                "{arrival} is on the way of a jump that not every thread of its block takes alike, so that they may \
                 not all reach it as often"
            ),
        ),
        (
            swapped(&WAIT_B, &split),
            (wait_b, "b64("),
            format!(
                "{wait} goes on, once it sees a round of its mbarrier complete, where not every thread of its block \
                 comes as often"
            ),
        ),
        (
            swapped(&WAIT_B, &skipped),
            (wait_b, "b64("),
            format!(
                "{wait} goes on, once it sees a round of its mbarrier complete, to where another way comes as well"
            ),
        ),
    ];
    let mut wrong = Vec::new();
    for (src, (line, word), error) in &cases {
        let got = requires(src, "k").err().unwrap_or_else(|| "proved".into());
        let want = format!("{}: {}", at(src, line, word), cannot(error));
        if got != want {
            wrong.push(format!("want {want}\n got {got}"));
        }
        assert_eq!(requires(&trusted(src), "k")?, Vec::<String>::new(), "{src}");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
    Ok(())
}

/// Kernel `k` of a ring of `rows` rows of `width` floats, of which the threads `32 ctaid.x + tid.x` below 128 write
/// each a float of the row of each of `tokens` tokens in turn: the rows go down from `row`, and past row 0 on from the
/// last.
fn ring(width: u32) -> String {
    let row = |value: &str| {
        [
            format!("mad.lo.u32(e, r, {width}, i);"),
            "mad.wide.u32(at, e, 4, y);".into(),
            format!("st.global.f32([at], {value});"),
        ]
    };
    let lines: Vec<String> = [
        "let (t, bx, i, j, r, e): (u32, u32, u32, u32, u32, u32);",
        "let at: u64;",
        "let p: pred;",
        "mov.u32(t, tid.x);",
        "mov.u32(bx, ctaid.x);",
        "setp.ge.u32(p, t, 32); if p { ret(); }",
        "setp.ge.u32(p, bx, 4); if p { ret(); }",
        "mad.lo.u32(i, bx, 32, t);",
        "mov.u32(j, 0);",
        "label(top);",
        "setp.ge.u32(p, j, tokens); if p { bra(done); }",
        "setp.gt.u32(p, j, row); if p { bra(wrapped); }",
        "sub.u32(r, row, j);",
    ]
    .into_iter()
    .map(String::from)
    .chain(row("1.0"))
    .chain(["bra(next);", "label(wrapped);", "add.u32(r, row, rows);", "sub.u32(r, r, j);"].map(String::from))
    .chain(row("2.0"))
    .chain(["label(next);", "add.u32(j, j, 1);", "bra(top);", "label(done);"].map(String::from))
    .collect();
    looping("y: *mut f32, rows: u32, row: u32, tokens: u32", &lines)
}

/// A loop may move a thread's part by a step that holds what all of its digits add, as by a row of a ring that each
/// round writes the next of, down from one row and round from the last: the part's top. The bound of the rows past
/// the round is what the compare that sends a token there keeps it above. Rows narrower than the threads' floats are
/// refused, as two threads may write one float in different rounds.
#[test]
fn a_loop_may_move_a_threads_part_by_a_step_that_holds_all_of_its_digits() -> Result {
    let src = ring(128);
    let held = requires(&src, "k")?;
    // The rows down from `row` are inside where the ring has row `row`; those past the round, which the compare keeps
    // `j` above `row` for, where it has `rows`; and `row + rows - j` does not wrap.
    for want in [
        " or -128*Param(2) + 1*Len(0) + -128 >= 0 (Inside(0))",
        " or -128*Param(1) + 1*Len(0) >= 0 (Inside(0))",
        "1*Param(1) + 1*Param(2) + -1*Param(3) + 1 >= 0 (Fits)",
    ] {
        assert!(held.iter().any(|r| r.ends_with(want)), "{want}: {held:#?}");
    }
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    let narrow = ring(64);
    refused(&narrow, "[at], 1.0", "`st.global.f32` writes at an address that is not only its thread's")?;
    Ok(())
}

/// Blocks along an axis that an address has no index of may share its memory where a compare keeps those that reach it
/// to one index there, as the blocks of token 0 alone keep a ring: the launch is not held to one block along it.
#[test]
fn a_compare_that_keeps_the_blocks_reaching_memory_to_one_index_of_an_axis_keeps_them_apart_along_it() -> Result {
    let lines = |keep: &'static str| {
        kernel(
            "q: *mut f32, ring: *mut f32",
            &[
                "let (t, bz, e, at): (u32, u32, u32, u64);",
                "let p: pred;",
                "mov.u32(t, tid.x);",
                "mov.u32(bz, ctaid.z);",
                "setp.ge.u32(p, t, 128); if p { ret(); }",
                "mad.lo.u32(e, bz, 128, t);",
                "mad.wide.u32(at, e, 4, q);",
                "st.global.f32([at], 1.0);",
                keep,
                "mad.wide.u32(at, t, 4, ring);",
                "st.global.f32([at], 2.0);",
            ],
        )
    };
    let one = "-1*Blocks(2) + 1 >= 0 (Apart(1))";
    let src = lines("setp.ge.u32(p, bz, 1); if p { ret(); }");
    let held = requires(&src, "k")?;
    assert!(!held.iter().any(|r| r == one), "{held:?}");
    assert_eq!(kernite::ptx_str(&src)?, kernite::ptx_str(&trusted(&src))?);
    // Blocks 0 and 1 along z may both reach it.
    let held = requires(&lines("setp.ge.u32(p, bz, 2); if p { ret(); }"), "k")?;
    assert!(held.iter().any(|r| r == one), "{held:?}");
    Ok(())
}
