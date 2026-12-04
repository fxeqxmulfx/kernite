//! A slice or an array a kernel is given may hold a struct of its module that aligns an array of Rust's numbers,
//! `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`. kernite takes each element to be at a multiple of the
//! alignment, as Rust keeps it, so a safe kernel moves one with `vmovaps`; and an element of more bytes than x86 scales
//! an index by is reached by a gpr that holds its number times a count, which kernite follows.

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// The types the kernels take, each an array of floats: `F8` is 32 bytes at a multiple of 32, `F4` 16 at 16, `F16` 64
/// at 64, `F24` 96 at 32, `F7` 28 bytes in 32 at 32, `F3` 12 at 4, `P` 8 at 8 and `W` 12 at 4, whose `align(2)` is less
/// than its array's 4.
const TYPES: &str = "\
#[repr(C, align(32))]
pub struct F8(pub [f32; 8]);
#[repr(C, align(16))]
pub struct F4(pub [f32; 4]);
#[repr(C, align(64))]
pub struct F16(pub [f32; 16]);
#[repr(C, align(32))]
pub struct F24(pub [f32; 24]);
#[repr(C, align(32))]
pub struct F7(pub [f32; 7]);
#[repr(C, align(4))]
pub struct F3(pub [f32; 3]);
#[repr(C, align(8))]
pub struct P(pub [f32; 2]);
#[repr(align(2))]
pub struct W(pub [u32; 3]);
";

/// Kernel `k` of `src` as x86, the lines of its code, or the error.
fn code(src: &str) -> Result<Vec<String>, String> {
    kernite::x86_str(src, "k").map(|listing| listing.code().map(str::to_string).collect())
}

/// The error kernel `k` of `src` gives.
fn error(src: &str) -> Result<String> {
    Ok(code(src).err().ok_or("code gave Ok")?)
}

/// `src` with `unsafe` before each `extern`: its kernels are `unsafe fn`s.
fn trusted(src: &str) -> String {
    src.replace("extern \"sysv64\"", "unsafe extern \"sysv64\"")
}

/// Where the first `needle` is in `src`, as an error says it, `line:column`.
fn at(src: &str, needle: &str) -> Result<String> {
    let (before, _) = src.split_once(needle).ok_or("no such text in the source")?;
    let column = before.rsplit('\n').next().map_or(0, str::len) + 1;
    Ok(format!("{}:{column}", before.matches('\n').count() + 1))
}

/// Where the type `ty` of the parameter `xs` of the kernel is, as an error says it: `src` has `xs: ` before it.
fn at_type(src: &str, ty: &str) -> Result<String> {
    let place = at(src, &format!("xs: {ty}"))?;
    let (line, column) = place.split_once(':').ok_or("no column")?;
    Ok(format!("{line}:{}", column.parse::<usize>()? + "xs: ".len()))
}

/// A pair of numbers at a multiple of 16, which `cmpxchg16b` needs.
const PAIR: &str = "\
#[repr(C, align(16))]
pub struct Q(pub [u64; 2]);
";

/// A safe kernel `k` of `params`, whose `xs` hold pairs, that takes the pair at `address` and gives it each number plus
/// one, as one atomic step by `lock.cmpxchg16b`; `before` is what it runs first.
fn takes(params: &str, before: &[&str], address: &str, after: &[&str]) -> String {
    let high = address.replace(']', " + 8]");
    let take = [
        format!("mov(old_lo, {address});"),
        format!("mov(old_hi, {high});"),
        "label(again);".into(),
        "lea(new_lo, [old_lo + 1]);".into(),
        "lea(new_hi, [old_hi + 1]);".into(),
        format!("lock.cmpxchg16b({address}, new_hi, new_lo, old_hi, old_lo);"),
        "jne(again);".into(),
    ];
    let lets = "let (old_hi, old_lo, new_hi, new_lo, o): (gpr, gpr, gpr, gpr, gpr);";
    let lines: Vec<&str> = [lets]
        .into_iter()
        .chain(before.iter().copied())
        .chain(take.iter().map(String::as_str))
        .chain(after.iter().copied())
        .collect();
    format!("{PAIR}pub extern \"sysv64\" fn k({params}) {{\n{}\n}}\n", lines.join("\n"))
}

/// A safe kernel takes a pair of a slice or an array of a type aligned to 16 by `lock.cmpxchg16b`, which needs a
/// multiple of 16: of an array, and of a slice at an index a compare keeps, each element's number twice in a gpr, as
/// written by hand.
#[test]
fn a_safe_kernel_takes_a_pair_of_a_type_aligned_to_16_by_cmpxchg16b() -> Result {
    let array = takes("xs: &mut [Q; 1]", &[], "[xs]", &[]);
    let want = [
        ".p2align 6",
        "push rbx",
        "mov rax, qword ptr [rdi]",
        "mov rdx, qword ptr [rdi + 8]",
        ".p2align 5",
        "2:",
        "lea rbx, [rax + 1]",
        "lea rcx, [rdx + 1]",
        "lock cmpxchg16b xmmword ptr [rdi]",
        "jne 2b",
        "pop rbx",
        "ret",
    ];
    assert_eq!(code(&array)?, want);
    let slice = takes(
        "xs: &mut [Q], i: usize",
        &["cmp(i, xs.len);", "jae(done);", "lea(o, [i * 2]);"],
        "[xs + o * 8]",
        &["label(done);"],
    );
    let want = [
        ".p2align 6",
        "push rbx",
        "cmp rdx, rsi",
        "jae 3f",
        "lea rsi, [rdx*2]",
        "mov rax, qword ptr [rdi + rsi*8]",
        "mov rdx, qword ptr [rdi + rsi*8 + 8]",
        ".p2align 5",
        "2:",
        "lea rbx, [rax + 1]",
        "lea rcx, [rdx + 1]",
        "lock cmpxchg16b xmmword ptr [rdi + rsi*8]",
        "jne 2b",
        "3:",
        "pop rbx",
        "ret",
    ];
    assert_eq!(code(&slice)?, want);
    Ok(())
}

/// The types and the kernel `k` that takes `params`, whose body is `lines`.
fn program(params: &str, lines: &[&str]) -> String {
    format!("{TYPES}pub extern \"sysv64\" fn k({params}) {{\n{}\n}}\n", lines.join("\n"))
}

/// A kernel `k` over `xs`, a slice of `ty`, that moves a vector `v` of the type `reg` with `load` at `address`, where
/// `xs` has two elements at least.
fn moves(ty: &str, load: &str, reg: &str, address: &str) -> String {
    let (xs, v) = (format!("xs: &mut [{ty}]"), format!("let v: {reg};"));
    program(&xs, &[&v, "cmp(xs.len, 2);", "jb(done);", &format!("{load}(v, {address});"), "label(done);"])
}

/// A slice of `F8`s is at a multiple of 32, which a type aligned to 32 says and `vmovaps` of a `ymm` needs, in a kernel
/// of either kind; and no more than the type says: an address 16 on from an element, or a `ymm` of a type aligned to
/// 16, is not.
#[test]
fn a_slice_is_at_a_multiple_of_the_alignment_of_its_type() -> Result {
    code(&moves("F8", "vmovaps", "ymm", "[xs]"))?;
    code(&trusted(&moves("F8", "vmovaps", "ymm", "[xs]")))?;
    let off = moves("F8", "vmovaps", "ymm", "[xs + 16]");
    let want = format!(
        "{}: `vmovaps` reads 32 bytes at once, at an address that is a multiple of 32; `[xs + 16]` is not one",
        at(&off, "[xs + 16]")?
    );
    assert_eq!(error(&off)?, want);
    assert_eq!(error(&trusted(&off))?, want);
    let sixteen = moves("F4", "vmovaps", "ymm", "[xs]");
    let want = format!(
        "{}: `vmovaps` reads 32 bytes at once, at an address that is a multiple of 32; `xs` is at a multiple of 16: \
         elements of a `#[repr(C, align(32))]` type, or `vmovups` at any",
        at(&sixteen, "[xs]")?
    );
    assert_eq!(error(&sixteen)?, want);
    assert_eq!(error(&trusted(&sixteen))?, want);
    // An element is at a multiple of 32, and so is the address of its number times 8, scaled by 4, but not one 16 bytes
    // on from it.
    code(&walk("F8", &["lea(o, [i * 8]);"], "vmovaps", "ymm", "[xs + o * 4]"))?;
    let on = walk("F8", &["lea(o, [i * 8]);"], "vmovaps", "ymm", "[xs + o * 4 + 16]");
    let want = format!(
        "{}: `vmovaps` reads 32 bytes at once, at an address that is a multiple of 32; `[xs + o * 4 + 16]` is not one, \
         when `o` is 0",
        at(&on, "[xs + o * 4 + 16]")?
    );
    assert_eq!(error(&on)?, want);
    // What a type aligned to 16 gives is enough for a vector of 16 bytes, at each of its elements.
    code(&moves("F4", "vmovdqa", "xmm", "[xs]"))?;
    code(&moves("F4", "vmovaps", "xmm", "[xs + 16]"))?;
    assert!(error(&moves("F4", "vmovaps", "xmm", "[xs + 8]"))?.contains("`[xs + 8]` is not one"));
    code(&moves("F4", "vmovups", "ymm", "[xs]"))?;
    // An alignment less than its array's is its array's, as Rust lays it out.
    let wide = moves("W", "vmovdqa", "xmm", "[xs]");
    let want = format!(
        "{}: `vmovdqa` reads 16 bytes at once, at an address that is a multiple of 16; `xs` is at a multiple of 4: \
         elements of a `#[repr(C, align(16))]` type, or `vmovdqu` at any",
        at(&wide, "[xs]")?
    );
    assert_eq!(error(&wide)?, want);
    code(&moves("W", "vmovdqu", "xmm", "[xs]"))?;
    Ok(())
}

/// An array of `F8`s by reference, `&[F8; 4]` to read and `&mut [F8; 4]` to write, is at a multiple of 32 and 128
/// bytes: each `F8` is read or written with `vmovaps` where it is, at a displacement known now, as an array of numbers
/// is, and no address is past its end or between two `F8`s.
#[test]
fn an_array_of_an_aligned_type_is_at_a_multiple_of_its_alignment_and_as_long_as_its_elements() -> Result {
    let array = |ty: &str, body: &[&str]| {
        let body = [&["let v: ymm;"], body].concat();
        program(&format!("xs: {ty}, ys: &mut [F8; 4]"), &body)
    };
    code(&array("&[F8; 4]", &["vmovaps(v, [xs + 96]);", "vmovaps([ys + 32], v);"]))?;
    code(&array("&mut [F8; 4]", &["vmovaps(v, [xs]);", "vmovaps([xs + 96], v);"]))?;
    code(&trusted(&array("&[F8; 4]", &["vmovaps(v, [xs + 96]);"])))?;
    let past = array("&[F8; 4]", &["vmovaps(v, [xs + 128]);"]);
    let want = format!(
        "{}: `vmovaps` reads 32 bytes at `[xs + 128]`, past the end of `xs`, 128 bytes",
        at(&past, "[xs + 128]")?
    );
    assert_eq!(error(&past)?, want);
    let between = array("&[F8; 4]", &["vmovaps(v, [xs + 16]);"]);
    let want = format!(
        "{}: `vmovaps` reads 32 bytes at once, at an address that is a multiple of 32; `[xs + 16]` is not one",
        at(&between, "[xs + 16]")?
    );
    assert_eq!(error(&between)?, want);
    let write = array("&[F8; 4]", &["vmovaps(v, [xs]);", "vmovaps([xs], v);"]);
    let want = format!(
        "{}: `vmovaps` writes `xs`, which is `&[F8; 4]`: a kernel only reads what it is given by `&`, and writes what \
         it is given by `&mut`",
        at(&write, "[xs], v")?
    );
    assert_eq!(error(&write)?, want);
    // A part of an array, passed to a kernel that takes `&[F8; 2]`, is at a multiple of the `F8`'s 32 bytes.
    let call = |at: &str| {
        let call = format!("call(v.xmm, first, [{at}]);");
        let first = ["pub extern \"sysv64\" fn first(xs: &[F8; 2]) -> f32 {", "let v: ymm;", "vmovaps(v, [xs]);"];
        let first = format!("{}\nret(v.xmm);\n}}\n", first.join("\n"));
        program("xs: &[F8; 4]", &["let v: ymm;", &call]) + &first
    };
    code(&call("xs + 64"))?;
    let apart = call("xs + 16");
    let want = format!(
        "{}: `first` takes a `&[F8; 2]`, at a multiple of 32; `[xs + 16]` is not one",
        at(&apart, "[xs + 16]")?
    );
    assert_eq!(error(&apart)?, want);
    Ok(())
}

/// A loop over a slice of `ty` that moves an element each turn with `load`, a vector `v` of the type `reg`, at
/// `address`, which the lines `make` have ready: `o` holds what they make of the number `i`. The loop runs while `i` is
/// below the length, as a loop over numbers does.
fn walk(ty: &str, make: &[&str], load: &str, reg: &str, address: &str) -> String {
    let (v, load) = (format!("let v: {reg};"), format!("{load}(v, {address});"));
    let top = ["let (i, o): (gpr, gpr);", &v, "zero(i);", "label(top);", "cmp(i, xs.len);", "jae(done);"];
    let bottom = [load.as_str(), "inc(i);", "jmp(top);", "label(done);"];
    program(&format!("xs: &[{ty}]"), &[&top[..], make, &bottom[..]].concat())
}

/// An element of more bytes than x86 scales an index by, 8, is reached by a gpr that holds its number times a count,
/// and the scale that is left: `lea` with a scale, `shl` of a copy and `imul` by a number known now make it, and each
/// makes it of a gpr that holds the number. The count times the scale is the element's bytes, and each address is
/// proved inside the slice by the compare of the number with the length, as one of numbers is.
#[test]
fn an_element_of_more_bytes_than_x86_scales_an_index_by_is_reached_by_its_number_times_a_count() -> Result {
    // `F8`, 32 bytes: its number times 8, 4, 2 and 1, by each way to make it.
    for (make, address) in [
        (&["lea(o, [i * 8]);"][..], "[xs + o * 4]"),
        (&["lea(o, [i * 4]);"], "[xs + o * 8]"),
        (&["lea(o, [i * 8]);", "lea(o, [o * 2]);"], "[xs + o * 2]"),
        (&["mov(o, i);", "shl(o, 3);"], "[xs + o * 4]"),
        (&["mov(o, i);", "shl(o, 5);"], "[xs + o]"),
        (&["mov(o, i);", "shl(o, 1);", "shl(o, 2);"], "[xs + o * 4]"),
        (&["imul(o, i, 32);"], "[xs + o]"),
        (&["imul(o, i, 4);"], "[xs + o * 8]"),
    ] {
        let src = walk("F8", make, "vmovaps", "ymm", address);
        code(&src).map_err(|e| format!("{make:?} {address}: {e}"))?;
        // An `unsafe fn` compiles the same.
        assert_eq!(code(&trusted(&src))?, code(&src)?);
    }
    // `F4`, 16 bytes: a vector of 16 bytes.
    code(&walk("F4", &["lea(o, [i * 2]);"], "vmovaps", "xmm", "[xs + o * 8]"))?;
    code(&walk("F4", &["mov(o, i);", "shl(o, 4);"], "vmovdqa", "xmm", "[xs + o]"))?;
    // `F16`, 64 bytes, two vectors of 32; each of the two is inside, the second one `F8` on.
    code(&walk("F16", &["lea(o, [i * 8]);"], "vmovaps", "ymm", "[xs + o * 8]"))?;
    code(&walk("F16", &["lea(o, [i * 8]);"], "vmovaps", "ymm", "[xs + o * 8 + 32]"))?;
    // `F24`, 96 bytes, which is no power of 2.
    code(&walk("F24", &["imul(o, i, 96);"], "vmovaps", "ymm", "[xs + o]"))?;
    code(&walk("F24", &["imul(o, i, 12);"], "vmovaps", "ymm", "[xs + o * 8 + 64]"))?;
    // `F7`, 28 bytes of floats in 32, as Rust lays it out: 32 bytes apart, not 28.
    code(&walk("F7", &["imul(o, i, 32);"], "vmovaps", "ymm", "[xs + o]"))?;
    let apart = walk("F7", &["imul(o, i, 28);"], "vmovaps", "ymm", "[xs + o]");
    assert!(error(&apart)?.ends_with("`i` the number that `o` is 32 times, so a kernel that does is an `unsafe fn`"));
    Ok(())
}

/// What kernite says of the address `address`, `[xs + o * 4]` say, that the instruction `vmovaps` reaches in a slice of
/// `F8`s, which the gpr `o` is `times` the number of an `F8` for, when no compare keeps that number below the length.
fn unkept(place: &str, address: &str, o: &str, times: u32) -> String {
    format!(
        "{place}: `vmovaps` reaches `{address}`, which kernite cannot keep inside `xs`: no compare on every way to it \
         keeps `i + 1` at or below `xs.len`, `i` the number that `{o}` is {times} times, so a kernel that does is an \
         `unsafe fn`"
    )
}

/// A gpr is its element's number times a count only where kernite has followed it from the number: a gpr that is
/// another count, one that is written after, one made from a number that is not the one compared, or one that is
/// compared itself, is no index of the slice, and the kernel is an `unsafe fn`.
#[test]
fn a_gpr_that_is_not_the_elements_number_times_its_count_is_no_index_of_the_slice() -> Result {
    let say = |make: &[&str], address: &str, times: u32| -> Result {
        let src = walk("F8", make, "vmovaps", "ymm", address);
        let want = unkept(&at(&src, address)?, address, "o", times);
        assert_eq!(error(&src)?, want, "{make:?}");
        // The kernel as an `unsafe fn` is compiled as it is.
        code(&trusted(&src))?;
        Ok(())
    };
    // Another count: 4 times makes 16 bytes, and a copy of the number, 1 time, 4 bytes.
    say(&["lea(o, [i * 4]);"], "[xs + o * 4]", 8)?;
    say(&["mov(o, i);"], "[xs + o * 4]", 8)?;
    say(&["mov(o, i);", "shl(o, 4);"], "[xs + o * 4]", 8)?;
    say(&["imul(o, i, 31);"], "[xs + o]", 32)?;
    say(&["imul(o, i, 0);"], "[xs + o]", 32)?;
    // `shl` of a gpr that is no copy of the number says nothing, nor `add`, nor a count that is a gpr.
    say(&["mov(o, 8);", "shl(o, 2);"], "[xs + o]", 32)?;
    say(&["lea(o, [i * 8]);", "add(o, 8);"], "[xs + o * 4]", 8)?;
    say(&["lea(o, [i * 8]);", "xor(o.r32, o.r32);"], "[xs + o * 4]", 8)?;
    // A number moved on after the gpr is made: the gpr is of the one before.
    say(&["lea(o, [i * 8]);", "inc(i);"], "[xs + o * 4]", 8)?;
    say(&["lea(o, [i * 8]);", "add(i, 1);"], "[xs + o * 4]", 8)?;
    say(&["lea(o, [i * 8]);", "mov(i, 0);"], "[xs + o * 4]", 8)?;
    Ok(())
}

/// What kernite follows a gpr through is the kernel's flow, as the bounds of a number are: a copy of the gpr is the
/// gpr; where two ways meet, it is what both say, so a gpr made one way on each is followed and one made another way on
/// each is not; and it is the number that a compare keeps below the length, which may be any gpr's, and not the gpr
/// that is its multiple.
#[test]
fn a_gpr_that_is_an_elements_number_times_its_count_is_followed_as_the_bounds_of_a_number_are() -> Result {
    // `o` is the number times 8, and `p` a gpr that the lines `lines` make of it, which the load at `[xs + p * 4]`
    // uses.
    let between = |lines: &[&str]| {
        let top = ["let (i, o, p): (gpr, gpr, gpr);", "let v: ymm;", "zero(i);", "label(top);", "cmp(i, xs.len);"];
        let bottom = ["vmovaps(v, [xs + p * 4]);", "inc(i);", "jmp(top);", "label(done);"];
        program("xs: &[F8], j: usize", &[&top[..], &["jae(done);"], lines, &bottom[..]].concat())
    };
    // A copy of it.
    code(&between(&["lea(o, [i * 8]);", "mov(p, o);"]))?;
    // On both ways to the load, made the same way: with an `lea`, or by a copy of a gpr that is.
    let both = |one: &str, other: &str| {
        between(&[
            "lea(o, [i * 8]);",
            "cmp(j, 100);",
            "jb(small);",
            one,
            "jmp(made);",
            "label(small);",
            other,
            "label(made);",
        ])
    };
    code(&both("mov(p, o);", "mov(p, o);"))?;
    code(&both("lea(p, [i * 8]);", "mov(p, o);"))?;
    let src = both("mov(p, o);", "lea(p, [i * 4]);");
    assert_eq!(error(&src)?, unkept(&at(&src, "[xs + p * 4]")?, "[xs + p * 4]", "p", 8));
    // A number kept below the length is the number of the element, whatever the gpr is named for: a gpr made from `j`,
    // which a compare keeps below the length, is an index.
    let from_j = ["let o: gpr;", "let v: ymm;", "cmp(j, xs.len);", "jae(done);"];
    let load = ["lea(o, [j * 8]);", "vmovaps(v, [xs + o * 4]);", "label(done);"];
    code(&program("xs: &[F8], j: usize", &[&from_j[..], &load[..]].concat()))?;
    // The gpr compared with the length is no bound of the number it is a multiple of.
    let of_o = ["let o: gpr;", "let v: ymm;", "lea(o, [j * 8]);", "cmp(o, xs.len);", "jae(done);"];
    let load = ["vmovaps(v, [xs + o * 4]);", "label(done);"];
    let src = program("xs: &[F8], j: usize", &[&of_o[..], &load[..]].concat());
    assert_eq!(error(&src)?, unkept(&at(&src, "[xs + o * 4]")?, "[xs + o * 4]", "o", 8));
    // A gpr made before a loop, and the number moved on in it, is not followed: each turn is a new number.
    let src = program(
        "xs: &[F8]",
        &[
            "let (i, o): (gpr, gpr);",
            "let v: ymm;",
            "zero(i);",
            "lea(o, [i * 8]);",
            "label(top);",
            "cmp(i, xs.len);",
            "jae(done);",
            "vmovaps(v, [xs + o * 4]);",
            "inc(i);",
            "jmp(top);",
            "label(done);",
        ],
    );
    assert_eq!(error(&src)?, unkept(&at(&src, "[xs + o * 4]")?, "[xs + o * 4]", "o", 8));
    Ok(())
}

/// What an instruction reaches of an element past the first byte of it counts, as in a slice of numbers: a load of 32
/// bytes at 4 into an `F8` reaches two, so two must be inside, and a compare of `i + 2` keeps them.
#[test]
fn an_address_in_the_next_element_needs_the_next_element_inside() -> Result {
    let src = |compare: &str| {
        let lea = format!("lea(j, [i + {compare}]);");
        let body = [
            "let (i, o, j): (gpr, gpr, gpr);",
            "let v: ymm;",
            "zero(i);",
            "label(top);",
            &lea,
            "cmp(j, xs.len);",
            "ja(done);",
            "lea(o, [i * 8]);",
            "vmovups(v, [xs + o * 4 + 4]);",
            "inc(i);",
            "jmp(top);",
            "label(done);",
        ];
        program("xs: &[F8]", &body)
    };
    code(&src("2"))?;
    let one = src("1");
    let want = format!(
        "{}: `vmovups` reaches `[xs + o * 4 + 4]`, which kernite cannot keep inside `xs`: no compare on every way to \
         it keeps `i + 2` at or below `xs.len`, `i` the number that `o` is 8 times, so a kernel that does is an \
         `unsafe fn`",
        at(&one, "[xs + o * 4 + 4]")?
    );
    assert_eq!(error(&one)?, want);
    Ok(())
}

/// x86 scales an index by 1, 2, 4 or 8, so the scale of an address in a slice of elements of more bytes is one that
/// divides their bytes, and the gpr holds their number times what is left: a struct of 12 bytes is reached at 3 times
/// the number, by 4, or 6 by 2, or 12 by 1, and not by 8, which does not divide 12.
#[test]
fn a_scale_of_an_index_into_a_wide_element_divides_the_elements_bytes() -> Result {
    for (make, address) in
        [("imul(o, i, 3);", "[xs + o * 4]"), ("imul(o, i, 6);", "[xs + o * 2]"), ("imul(o, i, 12);", "[xs + o]")]
    {
        code(&walk("F3", &[make], "vmovss", "xmm", address))?;
    }
    let src = walk("F3", &["imul(o, i, 3);"], "vmovss", "xmm", "[xs + o * 8]");
    let want = format!(
        "{}: `xs` is `&[F3]`, whose elements are 12 bytes, more than x86 scales an index by: an index into it is a gpr \
         that holds the element's number times 3, scaled by 4, as in `[xs + o * 4]`; not by 8",
        at(&src, "[xs + o * 8]")?
    );
    assert_eq!(error(&src)?, want);
    // An element of 8 bytes or fewer is scaled by its bytes, as it is for a number.
    let body = ["let (i, g): (gpr, gpr);", "zero(i);", "label(top);", "cmp(i, xs.len);", "jae(done);"];
    let bottom = ["mov(g, [xs + i * 8]);", "inc(i);", "jmp(top);", "label(done);"];
    let src = program("xs: &[P]", &[&body[..], &bottom[..]].concat());
    code(&src)?;
    let src = src.replace("[xs + i * 8]", "[xs + i * 4]");
    let want = format!(
        "{}: `xs` is `&[P]`, so an index into it is scaled by the bytes of one element, 8, as in `[xs + i * 8]`; not \
         by 4",
        at(&src, "[xs + i * 4]")?
    );
    assert_eq!(error(&src)?, want);
    Ok(())
}

/// What a struct must be to be the elements of a slice or an array is said where a kernel takes it, at its type in the
/// parameters: `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`. A struct that no kernel takes is Rust's alone.
#[test]
fn a_struct_that_is_no_aligned_type_is_refused_where_a_kernel_takes_it() -> Result {
    let hint = "an aligned type is a tuple struct of one array of Rust's numbers and an alignment: \
                `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`";
    let numbers = "holds Rust's numbers, `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32` and `f64`";
    let no_align = format!("`F8` has no `repr(align(..))`, which says what its address is a multiple of: {hint}");
    let power = |n: &str| format!("`F8` aligns to {n} bytes, which is no power of 2 up to 2^29, as Rust says: {hint}");
    let most = "`F8` is more than `isize::MAX` bytes, the most Rust lays a type out as".to_string();
    let kernel = "pub extern \"sysv64\" fn k(xs: &[F8]) {\n}\n";
    for (head, want) in [
        (
            "#[repr(C, align(32))] pub struct F8 { pub x: [f32; 8] }",
            format!("`F8` is no tuple struct of one field: {hint}"),
        ),
        (
            "#[repr(C, align(32))] pub struct F8(pub [f32; 8], pub f32);",
            format!("`F8` has more than one field: {hint}"),
        ),
        ("#[repr(C, align(32))] pub struct F8(pub f32);", format!("`F8`'s field is no array, `[f32; 8]`: {hint}")),
        (
            "#[repr(C, align(32))] pub struct F8<T>(pub [T; 8]);",
            format!("`F8` is generic, which has no size known now: {hint}"),
        ),
        (
            "#[repr(C, packed)] pub struct F8(pub [f32; 8]);",
            format!("`F8` is `repr(packed)`, which lays its field out at any address: {hint}"),
        ),
        ("#[repr(C)] pub struct F8(pub [f32; 8]);", no_align.clone()),
        ("pub struct F8(pub [f32; 8]);", no_align.clone()),
        ("#[repr(transparent)] pub struct F8(pub [f32; 8]);", no_align),
        ("#[repr(C, align(33))] pub struct F8(pub [f32; 8]);", power("33")),
        ("#[repr(C, align(0))] pub struct F8(pub [f32; 8]);", power("0")),
        ("#[repr(C, align(1073741824))] pub struct F8(pub [f32; 8]);", power("1073741824")),
        ("#[repr(C, align(32))] pub struct F8(pub [Foo; 8]);", format!("`F8`'s array {numbers}; not `Foo`")),
        ("#[repr(C, align(32))] pub struct F8(pub [bool; 8]);", format!("`F8`'s array {numbers}; not `bool`")),
        (
            "#[repr(C, align(32))] pub struct F8(pub [f32; 0]);",
            "`F8` is 0 bytes, and a kernel reaches no memory in a slice of it: it holds a number or more".to_string(),
        ),
        ("#[repr(C, align(32))] pub struct F8(pub [u8; 9223372036854775808]);", most.clone()),
        ("#[repr(C, align(32))] pub struct F8(pub [u8; 9223372036854775807]);", most.clone()),
        ("#[repr(C, align(32))] pub struct F8(pub [u64; 4611686018427387904]);", most),
    ] {
        let src = format!("{head}\n{kernel}");
        assert_eq!(error(&src)?, format!("{}: {want}", at_type(&src, "&[F8]")?), "{head}");
        let src = trusted(&src);
        assert_eq!(error(&src)?, format!("{}: {want}", at_type(&src, "&[F8]")?), "unsafe {head}");
        // No kernel takes it: Rust's, as any struct is.
        code(&format!("{head}\npub extern \"sysv64\" fn k() {{\n}}\n"))?;
    }
    // What it takes: `align` alone, among others, or beside `C`, up to 2^29, and the length a const of the module.
    for head in [
        "#[repr(align(32))] pub struct F8(pub [f32; 8]);",
        "#[repr(C, align(16), align(32))] pub struct F8(pub [f32; 8]);",
        "#[repr(C, align(536870912))] pub struct F8(pub [f32; 8]);",
        "#[derive(Clone, Copy)] #[repr(C, align(32))] pub struct F8([f32; 8]);",
        "#[repr(C, align(32))] pub(crate) struct F8(pub(crate) [f32; 8]);",
        "#[repr(C, align(32))] struct F8([f32; 8]);",
    ] {
        code(&format!("{head}\n{kernel}")).map_err(|e| format!("{head}: {e}"))?;
    }
    // The length is worked out among the module's constants, where the struct is: an undefined one is said there.
    code(&format!("const N: usize = 8;\n#[repr(C, align(32))] pub struct F8(pub [f32; N]);\n{kernel}"))?;
    let src = format!("#[repr(C, align(32))]\npub struct F8(pub [f32; N]);\n{kernel}");
    assert_eq!(error(&src)?, format!("{}: `N` is not defined", at(&src, "N]")?));
    Ok(())
}

/// A struct is an aligned type of its module: one that is no struct of the module, or no struct at all, is what a slice
/// holds if it is a number, and else it is refused at the type, saying what a slice holds.
#[test]
fn a_slice_holds_only_the_aligned_types_of_its_module() -> Result {
    let numbers = "a slice by reference holds Rust's numbers, `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32` \
                   and `f64`, or an aligned type of the module, \
                   `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`";
    let src = program("xs: &[F9]", &[]);
    assert_eq!(error(&src)?, format!("{}: {numbers}; not `F9`", at_type(&src, "&[F9]")?));
    let src = "pub extern \"sysv64\" fn k(xs: &[F8]) {\n}\n";
    assert_eq!(error(src)?, format!("{}: {numbers}; not `F8`", at_type(src, "&[F8]")?));
    // A slice of arrays of them is no slice of one.
    let src = program("xs: &[[F8; 2]]", &[]);
    assert_eq!(error(&src)?, format!("{}: {numbers}; not `[F8; 2]`", at_type(&src, "&[[F8; 2]]")?));
    // What a kernel takes by pointer, by value or by reference to one is no memory kernite checks, as with a number.
    let src = program("xs: *const F8", &[]);
    assert_eq!(
        error(&src)?,
        format!(
            "{}: a pointer may point anywhere, so a kernel that takes `*const F8` is an `unsafe fn`; kernite checks \
             an array by reference, `&[f32; 8]`, and a slice, `&[f32]`",
            at_type(&src, "*const F8")?
        )
    );
    code(&trusted(&src))?;
    for ty in ["&F8", "F8", "[F8; 2]"] {
        let src = program(&format!("xs: {ty}"), &[]);
        let want = format!("{}: a kernel takes pointers, 64-bit integers and floats, not `{ty}`", at_type(&src, ty)?);
        assert_eq!(error(&src)?, want);
    }
    Ok(())
}

/// A GPU kernel takes no slice, and says so of an aligned type as it does of a number: the type as the kernel writes
/// it, `&mut [F8]`.
#[test]
fn a_gpu_kernel_that_takes_a_slice_of_an_aligned_type_is_told_the_type_as_written() -> Result {
    let kernel = |ty: &str| format!("{TYPES}pub unsafe extern \"ptx-kernel\" fn k(xs: {ty}) {{\n}}\n");
    for ty in ["&mut [F8]", "&mut [F8; 4]", "&[f32]"] {
        let error = kernite::ptx_str(&kernel(ty)).err().ok_or("ptx gave Ok")?;
        let want =
            format!("a GPU kernel takes pointers, integers and the floats `f16`, `bf16`, `f32` and `f64`, not `{ty}`");
        assert!(error.ends_with(&want), "{ty}: {error}");
    }
    Ok(())
}
