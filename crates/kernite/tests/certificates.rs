//! The certificate of a safe kernel, which kernite writes on request, is checked by Lean against the rules of `lean/`:
//! one that says what is not so is refused, with the claim that is not. `./make.py check` checks the certificate of
//! each safe kernel that its tests build. Without Lean's `lake`, `$LAKE`, the path or `~/.elan/bin/lake`, the tests
//! skip, and say so.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use kernite_build::Backend;
use kernite_x86::X86;

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// A grid's kernel whose threads each write their own float of shared memory, wait, and read what another wrote, and
/// each write their own element of `y`.
const REVERSE: &str = r#"
pub extern "ptx-kernel" fn k(x: *const f32, y: *mut f32, n: u32) {
    let tile: shared<[f32; 256], 16>;
    let (block, size, t, i, j, base, mine): (u32, u32, u32, u32, u32, u32, u32);
    mov.u32(block, ctaid.x);
    mov.u32(size, ntid.x);
    mov.u32(t, tid.x);
    mad.lo.u32(i, block, size, t);
    let (at_x, at_y): (u64, u64);
    mad.wide.u32(at_x, i, 4, x);
    mad.wide.u32(at_y, i, 4, y);
    let inside: pred;
    setp.lt.u32(inside, i, n);
    let v: f32;
    mov.f32(v, 0.0);
    if inside {
        ld.global.f32(v, [at_x]);
    }
    mov.u32(base, tile);
    mad.lo.u32(mine, t, 4, base);
    st.shared.f32([mine], v);
    bar.sync(0);
    sub.u32(j, size, t);
    sub.u32(j, j, 1);
    mad.lo.u32(j, j, 4, base);
    ld.shared.f32(v, [j]);
    if inside {
        st.global.f32([at_y], v);
    }
}
"#;

/// A grid's kernel for x86 whose threads each write their own number of shared memory, wait at `bar.sync(0)`, and read
/// what another wrote.
const REVERSE_X86: &str = r#"
pub extern "sysv64" fn k(x: &[u64], y: &mut [u64]) {
    let tile: shared<[u64; 256], 8>;
    let (i, t, j, v): (gpr, gpr, gpr, gpr);
    mov(i, ctaid.x);
    imul(i, ntid.x);
    add(i, tid.x);
    mov(t, tid.x);
    zero(v);
    cmp(i, x.len);
    jae(own);
    mov(v, [x + i * 8]);
    label(own);
    mov([tile + t * 8], v);
    bar.sync(0);
    mov(j, ntid.x);
    sub(j, t);
    dec(j);
    mov(v, [tile + j * 8]);
    cmp(i, y.len);
    jae(done);
    mov([y + i * 8], v);
    label(done);
}
"#;

/// A kernel off the grid that adds the floats of `xs`.
const SUM: &str = r#"
pub extern "sysv64" fn k(xs: &[f32]) -> f32 {
    let i: gpr;
    let acc: ymm;
    zero(i);
    zero(acc);
    label(top);
    cmp(i, xs.len);
    jae(done);
    vaddss(acc.xmm, acc.xmm, [xs + i * 4]);
    inc(i);
    jmp(top);
    label(done);
    ret(acc.xmm);
}
"#;

/// The certificate of kernel `k` of `src`, which `compile` gives.
fn certificate(
    src: &str,
    compile: impl Fn(&kernite::lang::Module, &kernite::lang::Fn) -> Result<String>,
) -> Result<String> {
    let module = kernite::lang::parse(src).map_err(|e| e.at(src))?;
    compile(&module, kernite::function(&module, "k").ok_or("no kernel `k`")?)
}

fn gpu(src: &str) -> Result<String> {
    certificate(src, |module, f| {
        let compiled = kernite::ptx(module, f, &[], "").map_err(|e| e.at(src))?;
        Ok(compiled.code.certificate.ok_or("no certificate")?)
    })
}

fn x86(src: &str) -> Result<String> {
    certificate(src, |module, f| {
        let compiled = kernite::x86(module, f, &[]).map_err(|e| e.at(src))?;
        Ok(X86::default().certificate(&compiled.code).ok_or("no certificate")?.to_string())
    })
}

/// `lake`, once it has built the library of `lean/`; none where there is no `lake`.
fn lake() -> Option<&'static Path> {
    static LAKE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let found = LAKE.get_or_init(|| {
        let elan = std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".elan/bin/lake"));
        let on_path = || {
            let path = std::env::var_os("PATH")?;
            std::env::split_paths(&path).map(|dir| dir.join("lake")).find(|lake| lake.is_file())
        };
        let lake = std::env::var_os("LAKE").map(PathBuf::from);
        let lake = lake.or_else(on_path).or_else(|| elan.filter(|lake| lake.is_file()))?;
        let built = Command::new(&lake).args(["build", "-q", "--wfail"]).current_dir(lean_dir()).status();
        assert!(built.is_ok_and(|status| status.success()), "lake build of lean/ failed");
        Some(lake)
    });
    if found.is_none() {
        eprintln!("no lake here: skipped; set LAKE to run it");
    }
    found.as_deref()
}

fn lean_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lean")
}

/// What Lean says of `certificate`, written as the file `name`: whether it passes, and what it printed. None where
/// there is no `lake`.
fn lean(name: &str, certificate: &str) -> Result<Option<(bool, String)>> {
    let Some(lake) = lake() else { return Ok(None) };
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.lean"));
    std::fs::write(&file, certificate)?;
    let said = Command::new(lake).args(["env", "lean"]).arg(&file).current_dir(lean_dir()).output()?;
    let printed = String::from_utf8_lossy(&said.stdout).into_owned() + &String::from_utf8_lossy(&said.stderr);
    Ok(Some((said.status.success(), printed)))
}

/// `certificate` with `from`, which it holds once, said as `to`.
fn edited(certificate: &str, from: &str, to: &str) -> Result<String> {
    match certificate.matches(from).count() {
        1 => Ok(certificate.replace(from, to)),
        n => Err(format!("{n} times {from:?} in {certificate}").into()),
    }
}

/// The files in `dir`, by their names.
fn written(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = std::fs::read_dir(dir)?.map(|file| Ok(file?.path())).collect::<Result<Vec<_>>>()?;
    files.sort();
    Ok(files)
}

/// Each safe kernel that `x86_str`, `ptx_str`, `kernite::x86` and `kernite::ptx` compile writes its certificate in
/// the directory that `KERNITE_CERTIFY` names, in a file named after it, with the listing that is written where none
/// is asked for; where the certificate cannot be written the kernel is refused with why; and where the variable is
/// empty it asks for none, and where it is not a path from the root it is an error that says so, and nothing is
/// written in the folder the compiler runs in.
#[test]
fn a_certificate_is_written_where_kernite_certify_asks() -> Result {
    const NAME: &str = "a_certificate_is_written_where_kernite_certify_asks";
    const CHILD: &str = "KERNITE_CERTIFICATES_CHILD";
    if let Some(form) = std::env::var_os(CHILD) {
        if form == "direct" {
            println!("sum: {:?}", x86(SUM).map(drop));
            println!("reverse: {:?}", gpu(REVERSE).map(drop));
        } else {
            println!("sum: {:?}", kernite::x86_str(SUM, "k").map(|listing| listing.to_string()));
            println!("reverse: {:?}", kernite::ptx_str(REVERSE));
        }
        return Ok(());
    }
    const CERTIFY: &str = "KERNITE_CERTIFY";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("certify");
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    // The folder each run of the test is in, as the compiler is in a folder of the build's.
    let folder = dir.join("folder");
    std::fs::create_dir_all(&folder)?;
    // What each kernel gave a run of this test that compiled by `form`, `"str"` or `"direct"`, and asked for
    // certificates in `into`, or for none.
    let compiled = |form: &str, into: Option<&Path>| -> Result<[String; 2]> {
        let mut run = Command::new(std::env::current_exe()?);
        run.args(["--exact", NAME, "--nocapture", "--test-threads=1"]).env(CHILD, form).current_dir(&folder);
        match into {
            Some(into) => run.env(CERTIFY, into),
            None => run.env_remove(CERTIFY),
        };
        let out = run.output()?;
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
        let said = |kernel: &str| text.lines().find_map(|line| Some(line.split_once(kernel)?.1.to_string()));
        Ok([said("sum: ").ok_or("no sum")?, said("reverse: ").ok_or("no reverse")?])
    };
    let compile = |into: Option<&Path>| compiled("str", into);
    let into = dir.join("certificates");
    let unasked = compile(None)?;
    assert!(unasked.iter().all(|said| said.starts_with("Ok(")), "{unasked:?}");
    assert_eq!(compile(Some(&into))?, unasked);
    let files = written(&into)?;
    let held = files.iter().map(std::fs::read_to_string).collect::<std::io::Result<Vec<_>>>()?;
    assert!(files.iter().all(|f| f.file_name().is_some_and(|n| n.to_string_lossy().starts_with("k-"))), "{files:?}");
    assert!(held.contains(&x86(SUM)?) && held.contains(&gpu(REVERSE)?) && held.len() == 2, "{files:?}");
    // A file where the directory should be.
    let file = dir.join("file");
    std::fs::write(&file, "")?;
    let said = compile(Some(&file))?;
    let why = "cannot write the certificate of `k`, as `KERNITE_CERTIFY` asks: ";
    assert!(said.iter().all(|said| said.starts_with("Err(") && said.contains(why)), "{said:?}");
    // The same where the kernels are compiled by `kernite::x86` and `kernite::ptx`, which say where the kernel is.
    let direct = dir.join("direct");
    let said = compiled("direct", Some(&direct))?;
    assert!(said.iter().all(|said| said.starts_with("Ok(")), "{said:?}");
    assert_eq!(written(&direct)?.len(), 2, "{:?}", written(&direct)?);
    let said = compiled("direct", Some(&file))?;
    assert!(said.iter().all(|said| said.starts_with("Err(\"2:") && said.contains(why)), "{said:?}");
    // Empty asks for none, and a path that is not from the root is an error: neither writes in the folder it is in.
    assert_eq!(compile(Some(Path::new("")))?, unasked);
    let said = compile(Some(Path::new("certificates")))?;
    let why = "`KERNITE_CERTIFY` is a path from the root, or unset, not \\\"certificates\\\"";
    assert!(said.iter().all(|said| said.starts_with("Err(") && said.contains(why)), "{said:?}");
    assert!(written(&folder)?.is_empty(), "{:?}", written(&folder)?);
    Ok(())
}

/// `kernite::module` writes the certificate of each safe kernel of a module, of the GPU's and of the process's, in the
/// directory it is given, which the use cases of kernite-build do not know; and a kernel whose certificate cannot be
/// written has the error among its own.
#[test]
fn a_module_writes_each_safe_kernels_certificate_where_it_is_asked_to() -> Result {
    let src = format!("{REVERSE}{}", SUM.replace("fn k(", "fn s("));
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("module_certificates");
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    let made = |into: &Path| -> Result<kernite::ModuleOut> {
        let module = kernite::lang::parse(&src).map_err(|e| e.at(&src))?;
        Ok(kernite::module(module, None, false, "", vec![], None, Some(into)))
    };
    let into = dir.join("certificates");
    let errors = |made: &kernite::ModuleOut| -> Vec<String> {
        let said = made.items.iter().flat_map(|item| match item {
            kernite::ItemOut::Native(k) => k.errors.as_slice(),
            kernite::ItemOut::Device(d) => d.errors.as_slice(),
            _ => &[],
        });
        said.map(|e| e.message.clone()).collect()
    };
    assert_eq!(errors(&made(&into)?), Vec::<String>::new());
    let names: Vec<String> =
        written(&into)?.iter().filter_map(|f| Some(f.file_name()?.to_string_lossy().into())).collect();
    assert!(matches!(names.as_slice(), [k, s] if k.starts_with("k-") && s.starts_with("s-")), "{names:?}");
    // A file where the directory should be.
    let file = dir.join("file");
    std::fs::write(&file, "")?;
    let said = errors(&made(&file)?);
    let why = "as `KERNITE_CERTIFY` asks: ";
    assert!(said.len() == 2 && said.iter().all(|said| said.contains(why)), "{said:?}");
    Ok(())
}

#[test]
fn lean_checks_the_certificate_of_a_grids_kernel_and_refuses_a_write_at_the_next_element() -> Result {
    let said = gpu(REVERSE)?;
    let Some((passes, printed)) = lean("reverse", &said)? else { return Ok(()) };
    assert!(passes, "{printed}");
    // The write of `y` claimed 4 bytes further, at element `i + 1`, which is not the thread's own: its address, at
    // place 35, is `4 * i` bytes from `y`, where `i` is `tid.x + ctaid.x * ntid.x`.
    let wrong = edited(&said, "35, 1, [", "35, 1, [⟨4, []⟩, ")?;
    let (passes, printed) = lean("reverse_apart", &wrong)?.ok_or("no lake")?;
    assert!(!passes, "{printed}");
    assert!(printed.contains("`st.global.f32` of `y` at item 17 is in its thread's part"), "{printed}");
    Ok(())
}

#[test]
fn lean_checks_the_certificate_of_an_x86_grids_kernel_that_shares_and_waits() -> Result {
    let said = x86(REVERSE_X86)?;
    let Some((passes, printed)) = lean("reverse_x86", &said)? else { return Ok(()) };
    assert!(passes, "{printed}");
    // The write of `tile` claimed at one word for every thread, as `[tile]`, which is not where its address is.
    let (right, step) = ("⟨0, [], ⟨8, 0, 0⟩, 8, true", "⟨0, [], ⟨0, 0, 0⟩, 8, true");
    let wrong = edited(&said, right, step)?;
    let (passes, printed) = lean("reverse_x86_word", &wrong)?.ok_or("no lake")?;
    assert!(!passes, "{printed}");
    assert!(printed.contains("`mov` of `tile` at place 18 is at the address it says"), "{printed}");
    Ok(())
}

#[test]
fn lean_checks_the_certificate_of_a_kernel_off_the_grid_and_refuses_an_address_that_is_not_inside() -> Result {
    let said = x86(SUM)?;
    let Some((passes, printed)) = lean("sum", &said)? else { return Ok(()) };
    assert!(passes, "{printed}");
    // The address claimed 4 bytes further, at `[xs + i * 4 + 4]`: the displacement, after the scale of 4, is 4.
    let wrong = edited(&said, "1, 4, 0, 4, 1, false⟩", "1, 4, 4, 4, 1, false⟩")?;
    let (passes, printed) = lean("sum_inside", &wrong)?.ok_or("no lake")?;
    assert!(!passes, "{printed}");
    assert!(printed.contains("address 0, at instruction 5, is inside its slice"), "{printed}");
    Ok(())
}

/// `saxpy`: each thread past `if i >= n { ret(); }` stores its element of `y`, at its index `i`; and if `ends`, it ends
/// before as well where `i` is not below `m`.
fn saxpy(ends: &str) -> String {
    let body = r#"pub extern "ptx-kernel" fn k(a: f32, x: *const f32, y: *mut f32, n: u32, m: u32) {
    let (b, s, t, i): (u32, u32, u32, u32);
    mov.u32(b, ctaid.x);
    mov.u32(s, ntid.x);
    mov.u32(t, tid.x);
    mad.lo.u32(i, b, s, t);
    let past: pred;
    setp.ge.u32(past, i, n);
    if past {
        ret();
    }
    ENDS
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
    body.replace("ENDS", ends)
}

/// What `and` makes of a number known now is a fact of the certificate where an address asks for it, and none where only
/// a value does: a fact is kept at each place after it, for Lean to check there.
#[test]
fn an_and_is_a_fact_of_the_certificate_only_where_an_address_asks_for_it() -> Result {
    let kernel = |from: &str, stored: &str| {
        format!(
            r#"
pub extern "ptx-kernel" fn k(x: *const u32, y: *mut u32) {{
    let (t, i, v, bits): (u32, u32, u32, u32);
    let (from, to): (u64, u64);
    mov.u32(t, tid.x);
    and.b32(i, t, 251);
    mad.wide.u32(from, {from}, 4, x);
    mad.wide.u32(to, t, 4, y);
    ld.global.nc.u32(v, [from]);
    and.b32(bits, v, 0xffff_0000);
    st.global.u32([to], {stored});
}}
"#
        )
    };
    let says = |src: &str, most: u32| -> Result<bool> {
        Ok(gpu(src)?.contains(&format!("⟨{most}, []⟩, ⟨-1, [.moving")))
    };
    let (index, value) = (kernel("i", "bits"), kernel("t", "i"));
    assert!(says(&index, 251)?, "{}", gpu(&index)?);
    assert!(!says(&index, 0xffff_0000)?, "{}", gpu(&index)?);
    assert!(!says(&value, 251)?, "{}", gpu(&value)?);
    Ok(())
}

/// The certificate of a grid's kernel says which pointers' memory it writes each element of below a bound, and Lean
/// checks it: a thread whose index is below `n` passes the store of `y` before it ends, whether a guard on the store
/// keeps the others from it or an end under a guard ends them. Lean refuses the claim where a thread below `n` may end
/// before the store: where the way past the store said nothing of the index, or the end under a guard did not follow
/// its compare. A kernel that may end a thread below `n` before its store, where its index is not below `m`, is said to
/// write no element. An x86 kernel that compares the index with the elements of its slice writes each of them.
#[test]
fn lean_checks_that_a_grids_kernel_writes_each_element_below_n() -> Result {
    // `y` is pointer 1, written under `if inside` at place 35, below `n`, parameter 2.
    let said = gpu(REVERSE)?;
    assert!(said.contains("covers := [⟨1, 35, [⟨1, [.launch (.param 2)]⟩], [2, "), "{said}");
    let Some((passes, printed)) = lean("reverse_covers", &said)? else { return Ok(()) };
    assert!(passes, "{printed}");
    let skips = "⟨34, 36, [[⟨1, [.thread 0]⟩, ⟨1, [.block 0, .launch (.threads 0)]⟩, ⟨-1, [.launch (.param 2)]⟩]]⟩";
    let wrong = edited(&said, skips, "⟨34, 36, []⟩")?;
    let (passes, printed) = lean("reverse_covers_skipped", &wrong)?.ok_or("no lake")?;
    assert!(!passes, "{printed}");
    assert!(
        printed.contains("each element of the memory of pointer 1 below its bound is written at place 35"),
        "{printed}"
    );
    // `y` is pointer 2, written at place 22 past the end at place 10, below `n`, parameter 3.
    let said = gpu(&saxpy(""))?;
    assert!(said.contains("covers := [⟨2, 22, [⟨1, [.launch (.param 3)]⟩], [2, "), "{said}");
    let (passes, printed) = lean("saxpy_covers", &said)?.ok_or("no lake")?;
    assert!(passes, "{printed}");
    let start = said.find("stops := [(10, some ").ok_or("no end under a guard")?;
    let end = start + said.get(start..).and_then(|rest| rest.find('\n')).ok_or("no line")?;
    let wrong = edited(&said, said.get(start..end).ok_or("no line")?, "stops := [(10, none)]")?;
    let (passes, printed) = lean("saxpy_covers_unfollowed", &wrong)?.ok_or("no lake")?;
    assert!(!passes, "{printed}");
    assert!(
        printed.contains("each element of the memory of pointer 2 below its bound is written at place 22"),
        "{printed}"
    );
    let ends = "setp.ge.u32(past, i, m);\n    if past {\n        ret();\n    }";
    let said = gpu(&saxpy(ends))?;
    assert!(!said.contains("covers :="), "{said}");
    let (passes, printed) = lean("saxpy_ends", &said)?.ok_or("no lake")?;
    assert!(passes, "{printed}");
    // `y` is slice 1, written at place 74 below `y.len`.
    let said = x86(REVERSE_X86)?;
    assert!(said.contains("covers := [⟨1, 74, [⟨1, [.launch (.len 1)]⟩], [2, "), "{said}");
    let (passes, printed) = lean("reverse_x86_covers", &said)?.ok_or("no lake")?;
    assert!(passes, "{printed}");
    Ok(())
}
