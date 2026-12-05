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

/// Each safe kernel that `x86_str` and `ptx_str` compile writes its certificate in the directory that
/// `KERNITE_CERTIFY` names, in a file named after it, with the listing that is written where none is asked for; and
/// where the certificate cannot be written the kernel is refused with why.
#[test]
fn a_certificate_is_written_where_kernite_certify_asks() -> Result {
    const NAME: &str = "a_certificate_is_written_where_kernite_certify_asks";
    const CHILD: &str = "KERNITE_CERTIFICATES_CHILD";
    if std::env::var_os(CHILD).is_some() {
        println!("sum: {:?}", kernite::x86_str(SUM, "k").map(|listing| listing.to_string()));
        println!("reverse: {:?}", kernite::ptx_str(REVERSE));
        return Ok(());
    }
    // What each kernel gave a run of this test that asked for certificates in `into`, or for none.
    let compile = |into: Option<&Path>| -> Result<[String; 2]> {
        let mut run = Command::new(std::env::current_exe()?);
        run.args(["--exact", NAME, "--nocapture", "--test-threads=1"]).env(CHILD, "1");
        match into {
            Some(into) => run.env(kernite::CERTIFY, into),
            None => run.env_remove(kernite::CERTIFY),
        };
        let out = run.output()?;
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
        let said = |kernel: &str| text.lines().find_map(|line| Some(line.split_once(kernel)?.1.to_string()));
        Ok([said("sum: ").ok_or("no sum")?, said("reverse: ").ok_or("no reverse")?])
    };
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("certify");
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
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
