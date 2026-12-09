//! What the macro says of the kernels it is given: each error where it is, at its
//! `line:column`, in the order Cargo prints them, and each kernel's safety contract, in its
//! docs. Each fixture is built as a user's crate is, and what Cargo says of it is compared line
//! for line, the errors in rustc's short form, `src/lib.rs:4:1: error: ..`. A fixture is a
//! crate's `src/lib.rs`, so the line an error names is that line of the fixture. One that holds
//! tests is run as well, to show that its kernels do what they are written to.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

mod common;

use common::{BUILD_ENV, ROOT, Result, crate_of, fixture, written};

/// Whether Cargo did `command`, `["build"]` say, for fixture `name`, written afresh, and what it
/// said, a line each, in order.
fn cargo(command: &[&str], name: &str) -> Result<(bool, Vec<String>)> {
    cargo_in(command, &written(name)?)
}

/// Fixture `name` as `written` writes it, but with each `from` of `edits` in its manifest written as its `to`.
/// A dependency is left out by making its line a comment: `("kernite-cuda =", "# kernite-cuda =")`.
fn edited(name: &str, edits: &[(&str, &str)]) -> Result<PathBuf> {
    let dir = written(name)?;
    let manifest = dir.join("Cargo.toml");
    let text = fs::read_to_string(&manifest)?;
    fs::write(&manifest, edits.iter().fold(text, |text, (from, to)| text.replace(from, to)))?;
    Ok(dir)
}

/// Crate `name`, which a test has written, a dependency of the crate at `dir`, which is built where `name` was.
fn depends_on(dir: &Path, name: &str) -> Result {
    built_beside(&fixture_at(dir)?, name);
    let manifest = dir.join("Cargo.toml");
    let path = Path::new(ROOT).join(name).join("project");
    let line = format!("[dependencies]\n{name} = {{ path = {:?} }}\n", path.display().to_string());
    fs::write(&manifest, fs::read_to_string(&manifest)?.replace("[dependencies]\n", &line))?;
    Ok(())
}

/// A crate as `written` writes it, whose `src/lib.rs` is `source`, which no file holds: a test that makes a crate of a
/// size or a shape that a file in the repository should not have writes it.
fn generated(name: &str, source: &str) -> Result<PathBuf> {
    crate_of(name, |_, dir| Ok(fs::write(dir.join("src/lib.rs"), source)?))
}

/// Whether Cargo did `command` in the crate at `dir`, and what it said, a line each, in order.
fn cargo_in(command: &[&str], dir: &Path) -> Result<(bool, Vec<String>)> {
    let out = cargo_out("short", command, dir)?;
    let said = String::from_utf8(out.stderr)?;
    Ok((out.status.success(), said.lines().map(String::from).collect()))
}

/// How many Cargos build fixtures at once, each in a target directory of its own: a Cargo holds its target directory
/// while it builds, and one that would build in it as well waits, and says so. Each target directory has the crates
/// the fixtures depend on built in it, which takes a few seconds.
const TARGETS: usize = 8;

/// Which target directories a Cargo builds in, and the one each fixture is built in, by its name: the one that no Cargo
/// was building in when it was built first, or that of the fixture it depends on. Each build of a fixture is in the
/// same one, as each build of a user's crate is, so that what a build leaves for the next is there.
struct Targets {
    held: BTreeSet<usize>,
    of: BTreeMap<String, usize>,
}

static TARGETS_NOW: Mutex<Targets> = Mutex::new(Targets { held: BTreeSet::new(), of: BTreeMap::new() });

/// Told each time a target directory is let go.
static LET_GO: Condvar = Condvar::new();

/// [`TARGETS_NOW`], which a test that panicked while it held it leaves as it was.
fn targets() -> MutexGuard<'static, Targets> {
    TARGETS_NOW.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Target directory `at`, where Cargo builds the fixtures given it.
fn target_dir(at: usize) -> PathBuf {
    Path::new(ROOT).join(format!("target-{at}"))
}

/// A target directory held: no Cargo builds in it but the one this is for, until this is dropped.
struct Held(usize);

impl Held {
    /// The target directory fixture `name` is built in, held, once no Cargo builds in it: the one it was built in
    /// before, or, if it has none, the first that is free, which is its own from now on.
    fn building(name: &str) -> Held {
        let mut now = targets();
        loop {
            let free = match now.of.get(name) {
                Some(&at) => (!now.held.contains(&at)).then_some(at),
                None => (0..TARGETS).find(|at| !now.held.contains(at)),
            };
            if let Some(at) = free {
                now.held.insert(at);
                now.of.insert(name.into(), at);
                return Held(at);
            }
            now = LET_GO.wait(now).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        targets().held.remove(&self.0);
        LET_GO.notify_all();
    }
}

/// That fixture `name` is built where fixture `dependency` was, which a build of it builds again: where the dependency
/// has been built, the build of `name` finds it built.
fn built_beside(name: &str, dependency: &str) {
    let mut now = targets();
    if let Some(&at) = now.of.get(dependency) {
        now.of.insert(name.into(), at);
    }
}

/// The target directory fixture `name` was built in, where its documents and its library are.
fn target_of(name: &str) -> Result<PathBuf> {
    let at = *targets().of.get(name).ok_or_else(|| format!("fixture {name} was not built"))?;
    Ok(target_dir(at))
}

/// The fixture whose crate is at `dir`, or in it: `ROOT/name/project` is fixture `name`'s.
fn fixture_at(dir: &Path) -> Result<String> {
    let name = dir.strip_prefix(ROOT)?.iter().next().ok_or_else(|| format!("{} is no fixture's", dir.display()))?;
    Ok(name.to_string_lossy().into_owned())
}

/// What Cargo did when it ran `command` in the crate at `dir`, saying its messages in `format`: `short`, a line each,
/// as the tests compare them, or `human`, in full, as it says them to a person; what follows a `--` in `command` is for
/// rustc. The crate is built offline into a target directory of the fixtures', `kernite-macros/target-0` say, so that
/// it never waits for the build that runs these tests, and Cargos build several fixtures at once. What the environment
/// would change of a build is taken out of it, and the build is incremental, as the dev profile's is: only then does
/// rustc tell of a use at one place once for each function that has it, which the tests of deprecated items count.
fn cargo_out(format: &str, command: &[&str], dir: &Path) -> Result<Output> {
    let name = fixture_at(dir)?;
    let (_one, target) = (fixture(&name), Held::building(&name));
    let (cargo, rustc) = command.split_at(command.iter().position(|&word| word == "--").unwrap_or(command.len()));
    let mut run = Command::new(env!("CARGO"));
    run.args(cargo);
    run.args(["--offline", "--quiet", "--color=never", "--target-dir"]);
    run.arg(target_dir(target.0)).arg(format!("--message-format={format}")).args(rustc).current_dir(dir);
    for var in BUILD_ENV {
        run.env_remove(var);
    }
    output_telling(run.env("CARGO_INCREMENTAL", "1"))
}

/// What a fixture's test prints each time it runs a tool again.
const AGAIN: &str = "ncu says a driver resource was unavailable: running it again";

/// What `run` did, as `Command::output` says it, with each line of its stdout that has `AGAIN` said on stderr as soon
/// as it comes: a test that waits for another's `ncu` is seen to.
fn output_telling(run: &mut Command) -> Result<Output> {
    let mut child = run.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let mut errors = child.stderr.take().ok_or("no stderr")?;
    // Read beside stdout: a pipe that no one reads fills, and the child waits.
    let errors = thread::spawn(move || {
        let mut all = Vec::new();
        errors.read_to_end(&mut all).map(|_| all)
    });
    let mut lines = BufReader::new(child.stdout.take().ok_or("no stdout")?);
    let (mut stdout, mut line) = (Vec::new(), Vec::new());
    while lines.read_until(b'\n', &mut line)? > 0 {
        let said = String::from_utf8_lossy(&line);
        if said.contains(AGAIN) {
            // Not `eprint!`, which the harness holds back until the test ends.
            write!(io::stderr(), "{said}")?;
        }
        stdout.append(&mut line);
    }
    let stderr = errors.join().map_err(|_| "the thread that read stderr panicked")??;
    Ok(Output { status: child.wait()?, stdout, stderr })
}

/// That Cargo builds fixture `name` without a word.
fn builds_quietly(name: &str) -> Result {
    builds_quietly_in(&["build"], name, &written(name)?)
}

/// That Cargo does `command`, `["build", "--features", "cuda"]` say, in `dir`, where fixture `name` is
/// written, without a word.
fn builds_quietly_in(command: &[&str], name: &str, dir: &Path) -> Result {
    let (built, said) = cargo_in(command, dir)?;
    assert!(
        built && said.is_empty(),
        "fixtures/{name}.rs: {command:?} built {built}, and Cargo said:\n{}",
        said.join("\n")
    );
    Ok(())
}

/// That Cargo does `command`, `["test", "--features", "big"]` say, for fixture `name`, without a word, and
/// the tests in it pass, its own and its doc tests, which are crates that call it: the kernels run, as a
/// crate that uses them runs them. Returns what the tests printed. A test that finds the GPU missing says
/// so in a line with "skipped" and passes: that line is no word of Cargo's, and it is said again here, as a
/// test of this file says of a tool it lacks.
fn runs_quietly(command: &[&str], name: &str) -> Result<String> {
    runs_quietly_in(command, name, &written(name)?)
}

/// That Cargo does `command`, as `runs_quietly` has it, in `dir`, where fixture `name` is written.
fn runs_quietly_in(command: &[&str], name: &str, dir: &Path) -> Result<String> {
    let out = cargo_out("short", command, dir)?;
    let (said, printed) = (String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(&out.stdout));
    let (skipped, said): (Vec<&str>, Vec<&str>) = said.lines().partition(|line| line.contains("skipped"));
    for line in skipped {
        eprintln!("{line}");
    }
    let (passed, said) = (out.status.success() && said.is_empty(), said.join("\n"));
    assert!(passed, "fixtures/{name}.rs: ran {}, and Cargo said:\n{said}\n{printed}", out.status.success());
    Ok(printed.into_owned())
}

/// That Cargo documents fixture `name` without a word; then where rustdoc wrote its pages.
fn documents_quietly(name: &str) -> Result<PathBuf> {
    let (done, said) = cargo(&["doc", "--no-deps"], name)?;
    assert!(done && said.is_empty(), "fixtures/{name}.rs: documented {done}, and Cargo said:\n{}", said.join("\n"));
    Ok(target_of(name)?.join("doc").join(name))
}

/// That Cargo documents fixture `name` without a word; then, of each function `f` of its module
/// `module`, the lines rustdoc wrote of it, from `start` to the `</div>` after it.
fn documented(name: &str, module: &str, start: &str) -> Result<impl Fn(&str) -> Result<Vec<String>>> {
    let dir = documents_quietly(name)?.join(module);
    Ok(move |f: &str| {
        let page = fs::read_to_string(dir.join(format!("fn.{f}.html")))?;
        let (_, docs) = page.split_once(start).ok_or_else(|| format!("fn.{f}.html has no `{start}`"))?;
        let (docs, _) = docs.split_once("</div>").ok_or("the docs do not end")?;
        Ok(docs.lines().map(String::from).collect())
    })
}

/// What rustdoc's `docs`, the HTML of a page's docs, say, in order: a heading as its level and its title, `h2 Safety`,
/// and each paragraph and block of code as its text, without tags.
fn outline(docs: &str) -> Vec<String> {
    let (mut out, mut text, mut level) = (vec![], String::new(), None);
    for (i, piece) in docs.split('<').enumerate() {
        // A piece is a tag, up to its `>`, and the text after it; the first has no tag.
        let (tag, words) = if i == 0 { ("", piece) } else { piece.split_once('>').unwrap_or((piece, "")) };
        let name = tag.split(' ').next().unwrap_or_default();
        let block = name.trim_start_matches('/');
        // A tag of a block ends the text before it; an inline tag, `<code>`, does not.
        if matches!(block, "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "pre" | "div") {
            let title = text.trim().trim_start_matches('§');
            if !title.is_empty() {
                out.push(level.map_or_else(|| title.to_string(), |level| format!("h{level} {title}")));
            }
            text.clear();
            level = block.strip_prefix('h').filter(|_| name == block).and_then(|level| level.chars().next());
        }
        text += words;
    }
    out
}

/// `outline`'s lines, with each paragraph that the macros write as what it says, as its first words show: `TRUST`, that
/// the kernel trusts the pointers it is given, `MEM`, that nothing else touches the module's memory, `CPU`, the
/// features it needs, `GRID`, that the grid's blocks run at once, `PLACED`, that an x86 kernel runs on a grid, and
/// `CHECKED`, that the launch is checked.
fn tagged(outline: Vec<String>) -> Vec<String> {
    const OWN: [(&str, &str); 6] = [
        ("The kernel trusts the pointers", "TRUST"),
        ("Nothing else touches the module", "MEM"),
        ("Needs the CPU", "CPU"),
        ("Every block of the grid", "GRID"),
        ("The kernel runs on a grid", "PLACED"),
        ("The launch is checked first", "CHECKED"),
    ];
    let tag = |line: String| {
        OWN.iter().find(|(words, _)| line.starts_with(words)).map_or(line.clone(), |(_, tag)| tag.to_string())
    };
    outline.into_iter().map(tag).collect()
}

/// That Cargo documents fixture `docs_headings` without a word; then, of each kernel `f` of its module `module`, what
/// the docs of its function say, for an x86 kernel, `cpu`, or of its launcher, for a GPU kernel, `gpu`, as [`outline`]
/// has them.
fn kernel_docs() -> Result<impl Fn(&str, &str) -> Result<Vec<String>>> {
    let dir = documents_quietly("docs_headings")?;
    Ok(move |module: &str, f: &str| {
        // A GPU kernel's launcher is a method of `Kernels`, whose docs follow its id.
        let page = match module {
            "gpu" => {
                let kernels = fs::read_to_string(dir.join("gpu/struct.Kernels.html"))?;
                let (_, method) = kernels.split_once(&format!("id=\"method.{f}\"")).ok_or("the method is not there")?;
                method.to_string()
            }
            _ => fs::read_to_string(dir.join(format!("{module}/fn.{f}.html")))?,
        };
        let (_, docs) = page.split_once("<div class=\"docblock\">").ok_or_else(|| format!("`{f}` has no docs"))?;
        let (docs, _) = docs.split_once("</div></details>").ok_or("the docs do not end")?;
        Ok(outline(docs))
    })
}

/// That Cargo does not build fixture `name`, and says `lines`, in that order, and nothing else.
fn refuses(name: &str, lines: &[&str]) -> Result {
    refuses_by(&["build"], name, lines)?;
    Ok(())
}

/// That Cargo does not do `command`, `["build", "--features", "cpu"]` say, for fixture `name`, and says
/// `lines`, in that order, and nothing else.
fn refuses_by(command: &[&str], name: &str, lines: &[&str]) -> Result {
    let (done, said) = cargo(command, name)?;
    assert!(!done, "fixtures/{name}.rs: {command:?} did it");
    assert_eq!(said, lines, "fixtures/{name}.rs: Cargo said:\n{}", said.join("\n"));
    Ok(())
}

/// What kernite says of a kernel that is no `unsafe fn` and takes the pointer `ty`.
fn takes_pointer(ty: &str) -> String {
    format!(
        "a pointer may point anywhere, so a kernel that takes `{ty}` is an `unsafe fn`; kernite checks an array by \
         reference, `&[f32; 8]`, and a slice, `&[f32]`"
    )
}

/// Rust's help, to return an owned value, for each kernel of fixture `name` whose result has a `&` and no lifetime to
/// take, in the order Cargo says them: the line that goes and the line that takes its place, as the macro, or the call
/// that gives the result, writes them. Cargo says its messages here in full, as it does to a person, with the code of a
/// help beside it. Only the helps for kernels are told: a plain function of a fixture, `pub fn`, is Rust's own to say.
/// A help of more than one line fails the test.
fn owned_values(name: &str) -> Result<Vec<(String, String)>> {
    let said = String::from_utf8(cargo_out("human", &["build"], &written(name)?)?.stderr)?;
    let lines: Vec<&str> = said.lines().collect();
    let mut helps = vec![];
    for (at, line) in lines.iter().enumerate() {
        if line.trim() != "help: ...or alternatively, you might want to return an owned value" {
            continue;
        }
        // The code is between two bars, the first of them the line after the help's words.
        let after = lines.get(at + 2..).unwrap_or_default();
        let code: Vec<&str> = after.iter().copied().take_while(|line| line.trim() != "|").collect();
        if code.first().is_some_and(|line| line.contains("pub fn ")) {
            continue;
        }
        let [minus, plus] = code[..] else {
            return Err(
                format!("fixtures/{name}.rs: Rust's help takes out more than one line:\n{}", code.join("\n")).into()
            );
        };
        let (_, minus) = minus.split_once(" - ").ok_or("no line that goes")?;
        let (_, plus) = plus.split_once(" + ").ok_or("no line that takes its place")?;
        helps.push((minus.to_string(), plus.to_string()));
    }
    Ok(helps)
}

/// The code of each line of fixture `name`, without its comment, and the line's number.
fn code_lines(name: &str) -> Result<Vec<(usize, String)>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.rs"));
    let source = fs::read_to_string(path)?;
    let code = |text: &str| text.split_once("//").map_or(text, |(code, _)| code).to_string();
    Ok(source.lines().enumerate().map(|(line, text)| (line + 1, code(text))).collect())
}

/// What Rust says of each name it lets be written raw in no place that fixture `name` writes raw, outside its comments,
/// `r#self`, `r#Self`, `r#super`, `r#crate` or `r#_`: "`crate` cannot be a raw identifier", at each place, in the
/// order of the fixture. It says so of the source, before any macro runs.
fn refused_raw(name: &str) -> Result<Vec<String>> {
    let mut said = vec![];
    for (line, code) in code_lines(name)? {
        for (at, _) in code.match_indices("r#") {
            let word = code.get(at + 2..).unwrap_or_default();
            let ident = word.split(|c: char| c != '_' && !c.is_alphanumeric()).next().unwrap_or_default();
            if ["self", "Self", "super", "crate", "_"].contains(&ident) {
                said.push(format!("src/lib.rs:{line}:{}: error: `{ident}` cannot be a raw identifier", at + 1));
            }
        }
    }
    Ok(said)
}

/// What kernite says of a GPU kernel that is no `unsafe fn` and has `bar.arrive`, which it cannot prove safe.
const BARRIER: &str = "`bar.arrive` makes threads wait for each other, and kernite cannot \
                       prove that this is safe, so a kernel that does is an `unsafe fn`";

/// What Rust says of `name`, a type that is not there, at `place` of `src/lib.rs`.
fn not_found(place: &str, name: &str) -> String {
    format!("src/lib.rs:{place}: error[E0425]: cannot find type `{name}` in this scope: not found in this scope")
}

/// What Rust says of `name`, a value that is not there, at `place` of `src/lib.rs`.
fn no_value(place: &str, name: &str) -> String {
    format!("src/lib.rs:{place}: error[E0425]: cannot find value `{name}` in this scope: not found in this scope")
}

/// What kernite says of `name`, which `cfg` leaves out, named by `reader`, which `cfg` keeps, at `place` of
/// `src/lib.rs`.
fn left_out(place: &str, name: &str, reader: &str) -> String {
    format!("src/lib.rs:{place}: error: `{name}` is left out by `cfg` where `{reader}`, which names it, is kept")
}

/// What Rust says of a pointer to a type with no size, or of a value of one, `ty` the part of it that
/// has none, at `place` of `src/lib.rs`: that its size cannot be known.
fn size_unknown(place: &str, ty: &str) -> String {
    format!(
        "src/lib.rs:{place}: error[E0277]: the size for values of type `{ty}` cannot be known at compilation \
         time: doesn't have a size known at compile-time"
    )
}

/// What Rust says of a struct's argument that is not `Copy`, `ty`, where the struct asks for one, at
/// `place` of `src/lib.rs`: that the trait bound is not satisfied.
fn not_copy(place: &str, ty: &str) -> String {
    format!(
        "src/lib.rs:{place}: error[E0277]: the trait bound `{ty}: Copy` is not satisfied: the trait `Copy` is \
         not implemented for `{ty}`"
    )
}

/// What Rust says of a `_` in a signature, at `place` of `src/lib.rs`: that it is not allowed in the types of
/// `what`, `functions`, `methods` or `return types`.
fn not_allowed(place: &str, what: &str) -> String {
    format!(
        "src/lib.rs:{place}: error[E0121]: the placeholder `_` is not allowed within types on item signatures for \
         {what}: not allowed in type signatures"
    )
}

/// What Rust says of a number's name that the module gives another type, `found`, at `place` of
/// `src/lib.rs`: that the type is not the number, `expected`.
fn not_the_number(place: &str, expected: &str, found: &str) -> String {
    format!("src/lib.rs:{place}: error[E0308]: mismatched types: expected `{expected}`, found `{found}`")
}

/// What Rust says of `ty`, `f16` or `f128`, at `place` of `src/lib.rs`: that the type is unstable.
fn unstable(place: &str, ty: &str) -> String {
    format!("src/lib.rs:{place}: error[E0658]: the type `{ty}` is unstable")
}

/// What Rust says of `path`, a module, where a type is written, at `place` of `src/lib.rs`: that it is no type.
fn not_a_type(place: &str, path: &str) -> String {
    format!("src/lib.rs:{place}: error[E0573]: expected type, found module `{path}`: not a type")
}

/// What Rust says of a `&` in a result that has no lifetime to take, at `place` of `src/lib.rs`.
fn no_lifetime(place: &str) -> String {
    format!("src/lib.rs:{place}: error[E0106]: missing lifetime specifier: expected named lifetime parameter")
}

/// What Rust says of a lifetime, `name`, that is not declared, at `place` of `src/lib.rs`.
fn undeclared(place: &str, name: &str) -> String {
    format!("src/lib.rs:{place}: error[E0261]: use of undeclared lifetime name `{name}`: undeclared lifetime")
}

/// What Rust says of a trait object of `name`, a trait that is not dyn compatible, at `place` of `src/lib.rs`.
fn not_dyn_compatible(place: &str, name: &str) -> String {
    format!(
        "src/lib.rs:{place}: error[E0038]: the trait `{name}` is not dyn compatible: `{name}` is not dyn compatible"
    )
}

/// What kernite says of a pointer to `ty`, a type with no size, at `place` of `src/lib.rs`: that it has two
/// words, where a kernel's pointer has one; `kernel` begins the message, as it does for [`x86_takes`].
fn two_words(place: &str, kernel: &str, ty: &str) -> String {
    format!(
        "src/lib.rs:{place}: error: {kernel}a pointer to `{ty}` has two words, an address and a length or a table, \
         and a kernel's pointer has one"
    )
}

/// What kernite says of `ty`, a type an x86 kernel does not take, at `place` of `src/lib.rs`; `kernel`
/// begins the message: [`instance`], or nothing.
fn x86_takes(place: &str, kernel: &str, ty: &str) -> String {
    format!("src/lib.rs:{place}: error: {kernel}a kernel takes pointers, 64-bit integers and floats, not `{ty}`")
}

/// What kernite says of `ty`, a type an x86 kernel does not give back, at `place` of `src/lib.rs`; `kernel`
/// begins the message, as it does for [`x86_takes`].
fn x86_gives(place: &str, kernel: &str, ty: &str) -> String {
    format!(
        "src/lib.rs:{place}: error: {kernel}a kernel returns a float, an integer or a pointer, or never, `!`; \
         not `{ty}`"
    )
}

/// What kernite says of a pointer an x86 kernel on a grid gives back, at `place` of `src/lib.rs`: that its threads
/// return nothing; `kernel` begins the message, as it does for [`x86_takes`].
fn grid_returns(place: &str, kernel: &str) -> String {
    format!(
        "src/lib.rs:{place}: error: {kernel}the threads of a kernel that runs on a grid return nothing: they write \
         what they compute to memory"
    )
}

/// What kernite says of `ty`, a type a GPU kernel gives back, at `place` of `src/lib.rs`; `kernel` begins the
/// message, as it does for [`x86_takes`].
fn gpu_returns(place: &str, kernel: &str, ty: &str) -> String {
    format!(
        "src/lib.rs:{place}: error: {kernel}a GPU kernel returns nothing, not `{ty}`: it writes what it works out \
         to memory"
    )
}

/// What kernite says of `ty`, a type a GPU kernel does not take, at `place` of `src/lib.rs`; `kernel` begins
/// the message, as it does for [`x86_takes`].
fn gpu_takes(place: &str, kernel: &str, ty: &str) -> String {
    format!(
        "src/lib.rs:{place}: error: {kernel}a GPU kernel takes pointers, integers and the floats `f16`, `bf16`, \
         `f32` and `f64`, not `{ty}`"
    )
}

/// What a message of kernite's begins with where it is of the instance `n` of the kernel `name`.
fn instance(name: &str, n: u64) -> String {
    format!("in `{name}::<{n}>`: ")
}

/// Whether this machine has Clippy, which the tests that run it skip without, and say so.
fn clippy_here() -> bool {
    let has = Command::new(env!("CARGO")).args(["clippy", "--version"]).output().is_ok_and(|out| out.status.success());
    if !has {
        eprintln!("no Clippy here: skipped");
    }
    has
}

/// A machine other than x86-64 to check a crate for: a 32-bit ARM, which has no `extern "sysv64"`. Cargo checks a
/// crate for it without a linker, so long as the target's standard library is here.
const ARM: &str = "arm-unknown-linux-gnueabihf";

/// A system other than Linux to check a crate for: Windows, whose linker is not ELF's.
const WINDOWS: &str = "x86_64-pc-windows-gnu";

/// Whether this machine has the standard library of `target`, which the tests that check a crate for it skip without,
/// and say so.
fn std_here(target: &str) -> bool {
    let libs = Command::new("rustc").args(["--print", "target-libdir", "--target", target]).output();
    let has = libs.is_ok_and(|out| Path::new(String::from_utf8_lossy(&out.stdout).trim()).is_dir());
    if !has {
        eprintln!("no standard library for {target} here: skipped");
    }
    has
}

/// That Cargo checks fixture `name` for [`ARM`] without a word, if this machine can check a crate for it.
fn checks_quietly_for_arm(name: &str) -> Result {
    if std_here(ARM) {
        builds_quietly_in(&["check", "--target", ARM], name, &written(name)?)?;
    }
    Ok(())
}

#[test]
fn the_macro_says_what_it_refuses_where_it_is() -> Result {
    // The modules given `STEP` come last: Rust expands each a step later, when the macro of the
    // module of consts calls `__kernels!` back.
    refuses(
        "refused",
        &[
            "src/lib.rs:4:1: error: `#[kernels]` goes on a module written in braces, `mod name { .. }`, where the \
             kernels are",
            "src/lib.rs:6:27: error: `#[kernels]` takes the module of consts its kernels read, as `consts = \
             crate::model::sizes`, a module `#[kernite_macros::consts]` is on; or nothing",
            "src/lib.rs:9:26: error: `#[consts]` takes no arguments",
            "src/lib.rs:13:1: error: `#[consts]` goes on a module written in braces, `mod name { .. }`, of the consts \
             kernels read",
            "src/lib.rs:17:5: error: a const of a module of consts is `pub`, for the modules of kernels that take it \
             to see",
            "src/lib.rs:22:5: error: a module of consts holds the consts kernels read, as `pub const E: usize = 16;`, \
             and nothing else",
            "src/lib.rs:25:1: error: `__kernels!` is how `#[kernels(consts = ..)]` is given its consts",
            "src/lib.rs:27:1: error: `__kernels!` is how `#[kernels(consts = ..)]` is given its consts",
            "src/lib.rs:31:23: error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \
             \"ptx-kernel\"` ones, for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \
             \"C\"` is none of these",
            &format!("src/lib.rs:36:33: error: {}", takes_pointer("*const u32")),
            "src/lib.rs:51:7: error: `#[cooperative]` gives `Kernels` a method `k_blocks`, which says how many blocks \
             a grid of `k` has at most, and a kernel or a static of the module is named `k_blocks` as well",
            "src/lib.rs:60:8: error: `h` names another function of the module as well",
            "src/lib.rs:46:15: error: `STEP` names one of the consts the module takes from `crate::sizes` as well",
            "error: could not compile `refused` (lib) due to 13 previous errors",
        ],
    )?;
    Ok(())
}

/// kernite reads no item of a module whose brackets nest too deep. Rust says nothing of the code that names a kernel of
/// it by path or by `use`, but cannot find it by a glob, and says the import is unused.
#[test]
fn brackets_nested_past_64_deep_are_refused_where_they_open() -> Result {
    // The 64th parenthesis is the first past the most, as `kernite::x86_str` counts the same
    // tokens.
    refuses(
        "nested",
        &[
            "src/lib.rs:8:80: error: this nests 64 deep at most",
            "src/lib.rs:25:9: warning: unused import: `crate::brackets::*`",
            "src/lib.rs:28:18: error[E0425]: cannot find function `f` in this scope: not found in this scope",
            "error: could not compile `nested` (lib) due to 2 previous errors; 1 warning emitted",
        ],
    )?;
    Ok(())
}

#[test]
fn an_instance_not_listed_stops_the_build() -> Result {
    // `cargo check` evaluates no generic function's constants, so it says nothing of these.
    refuses(
        "instances",
        &[
            "src/lib.rs:4:1: error[E0080]: evaluation panicked: `k` is compiled for `k::<1>`, `k::<2>` alone, as its \
             `#[instances(..)]` lists: evaluation of `cpu::k::<3>::{constant#0}` failed here",
            "src/lib.rs:4:1: note: erroneous constant encountered",
            "src/lib.rs:23:14: note: the above error was encountered while instantiating `fn k::<3>`",
            "src/lib.rs:13:1: error[E0080]: evaluation panicked: `k` is compiled for `k::<1>`, `k::<2>` alone, as its \
             `#[instances(..)]` lists: evaluation of `gpu::Kernels::k::<3>::{constant#0}` failed here",
            "src/lib.rs:13:1: note: erroneous constant encountered",
            "src/lib.rs:28:14: note: the above error was encountered while instantiating `fn Kernels::k::<3>`",
            "error: could not compile `instances` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

#[test]
fn the_workspace_is_named_as_its_directory_is_unless_its_manifest_names_it() -> Result {
    // Each fixture asserts, as it builds, what its kernel is named in PTX: as the directory of
    // its workspace, `project`, is; or as `renamed.toml` names the workspace.
    builds_quietly("named")?;
    builds_quietly("renamed")?;
    Ok(())
}

#[test]
fn a_workspace_named_nothing_is_left_out_of_its_kernels_names() -> Result {
    // The fixture asserts, as it builds, that its kernel is named in PTX in its crate's namespace
    // and its module's alone: `unnamed.toml` names the workspace `''`.
    builds_quietly("unnamed")?;
    Ok(())
}

/// A module whose PTX is much, one kernel of 32768 instructions and 787 KB, is built in the crate that has it and in a
/// crate that names its `PTX`, and neither allows `long_running_const_eval`, which Rust denies: it stops a constant
/// that takes more than 2 000 000 steps, and makes the constant again in each crate that names it. The second crate
/// holds that the text is the kernel's, with its name in it.
#[test]
fn the_ptx_of_a_kernel_of_much_code_is_built_where_it_is_made_and_in_each_crate_that_names_it() -> Result {
    builds_quietly("much_ptx")?;
    let user = written("much_ptx_user")?;
    depends_on(&user, "much_ptx")?;
    runs_quietly_in(&["test"], "much_ptx_user", &user)?;
    Ok(())
}

/// A module whose PTX has the name of its static 30000 times has 30000 holes in a part of 1.5 MB, more than one
/// constant of Rust's takes steps for: the macros cut it in parts of a few thousand pieces, and the second crate holds
/// that each use of the static has its name, whole, where a part is cut as well as where it is not, and that no hole is
/// left.
#[test]
fn a_part_with_many_holes_is_cut_and_each_hole_has_the_names_of_the_path() -> Result {
    builds_quietly("many_names")?;
    let user = written("many_names_user")?;
    depends_on(&user, "many_names")?;
    runs_quietly_in(&["test"], "many_names_user", &user)?;
    Ok(())
}

/// `__named!` joins parts of 5 MiB in all, with 30 000 holes, in a constant of a crate that allows nothing, and in a
/// crate that names the constant. The pieces are told apart by a number, and have a character of two bytes in them, so
/// that a piece joined at the wrong place, or cut in a character, is found: the second crate holds the text to the
/// pieces of the first, with the names of the path in each hole, `app::gpu` as `3app3gpu`, and none between the parts.
#[test]
fn parts_of_megabytes_with_many_holes_are_joined_with_the_names_in_each_hole() -> Result {
    const PARTS: usize = 30;
    const PIECES: usize = 1001;
    let piece = |n: usize| format!("{n:08}{}", "ß".repeat(80));
    let mut lib = String::from("pub const TEXT: &str = kernite_cuda::__named!(\"app::gpu\", [\n");
    for part in 0..PARTS {
        lib.push('[');
        for i in 0..PIECES {
            lib += &format!("{:?}, ", piece(part * PIECES + i));
        }
        lib.push_str("],\n");
    }
    lib.push_str("]);\n");
    let dir = generated("parts_of_5_mib", &lib)?;
    builds_quietly_in(&["build"], "parts_of_5_mib", &dir)?;
    let user = r#"
/// The bytes of the text, known now: Rust makes the constant, and counts its steps, in this crate.
pub const LEN: usize = parts_of_5_mib::TEXT.len();

/// Piece `n` as the other crate has it.
pub fn piece(n: usize) -> String {
    format!("{n:08}{}", "ß".repeat(80))
}

#[test]
fn the_text_is_the_pieces_with_the_names_in_each_hole_and_none_between_the_parts() {
    let mut rest = parts_of_5_mib::TEXT;
    for part in 0..@PARTS@ {
        for i in 0..@PIECES@ {
            let piece = piece(part * @PIECES@ + i);
            rest = rest.strip_prefix(piece.as_str()).unwrap_or_else(|| panic!("part {part} has not piece {i}"));
            if i + 1 < @PIECES@ {
                rest = rest.strip_prefix("3app3gpu").unwrap_or_else(|| panic!("part {part} has not its hole {i}"));
            }
        }
    }
    assert_eq!(rest, "");
    assert_eq!(LEN, @PARTS@ * (@PIECES@ * 168 + (@PIECES@ - 1) * 8));
}
"#
    .replace("@PARTS@", &PARTS.to_string())
    .replace("@PIECES@", &PIECES.to_string());
    let user = generated("parts_of_5_mib_user", &user)?;
    depends_on(&user, "parts_of_5_mib")?;
    runs_quietly_in(&["test"], "parts_of_5_mib_user", &user)?;
    Ok(())
}

/// A kernel whose PTX has 8192 pieces is cut in two parts of 4096, as the macros cut a part, and one of 8193 pieces in
/// two of 4096 and one of a piece. Each cut has the hole after its last piece, and the last has none: the module
/// has each hole of the names of the path, and no more.
#[test]
fn a_part_cut_where_its_pieces_are_a_multiple_of_the_cut_and_where_they_are_not_has_each_hole() -> Result {
    runs_quietly(&["test"], "cut_edges")?;
    Ok(())
}

/// A module of kernels that do nothing, `kernels` of them, whose PTX is one part for the module's header and one for
/// each kernel; and a test in it, that holds each kernel to be in the PTX once, in order, with the names of the path of
/// crate `name` in its name, and no hole to be left.
fn kernels_with_tests(name: &str, kernels: usize) -> String {
    let mut lib = String::from("#[kernite_macros::kernels]\npub mod gpu {\n");
    for i in 0..kernels {
        lib += &format!("    pub unsafe extern \"ptx-kernel\" fn k{i}() {{}}\n");
    }
    lib += r#"}

#[test]
fn each_kernel_is_in_the_ptx_once_in_order_with_the_names_of_the_path() {
    let ptx = gpu::PTX;
    let mut rest = ptx;
    for i in 0..@KERNELS@ {
        let name = format!("k{i}");
        let entry = format!(".entry _ZN7project@PATH@{}{name}E(", name.len());
        let at = rest.find(&entry).unwrap_or_else(|| panic!("no kernel `{name}` after the one before it"));
        rest = &rest[at + entry.len()..];
    }
    assert_eq!(ptx.matches(".entry ").count(), @KERNELS@);
    assert!(!ptx.contains('\0'), "a hole is left in the PTX");
}
"#;
    lib.replace("@KERNELS@", &kernels.to_string()).replace("@PATH@", &format!("{}{name}3gpu", name.len()))
}

/// A constant of the macros' joins 64 parts at most, so a module of 64 parts, the header of its PTX and 63 kernels, has
/// them in one, and one of 65, the header and 64 kernels, has 64 in one and the last in another, and those in a third.
/// Each is built in a crate that allows nothing, and has each kernel once, in order, where the parts are joined.
#[test]
fn a_module_of_as_many_parts_as_a_constant_joins_and_of_one_more_has_each_kernel_once_in_order() -> Result {
    for (name, kernels) in [("parts_of_one_constant", 63), ("parts_of_one_constant_and_one", 64)] {
        let dir = generated(name, &kernels_with_tests(name, kernels))?;
        runs_quietly_in(&["test"], name, &dir)?;
    }
    Ok(())
}

/// The PTX of a module of GPU kernels names the line and column of each instruction, by `.loc`, in files named by
/// `.file` as `file!()` names them where the module is, remapped as a panic's are: fixtures/lines.rs says each. Built
/// here with `--remap-path-prefix`, which Cargo gives the macros as it gives rustc.
#[test]
fn a_gpu_module_names_the_line_of_each_instruction_in_files_named_as_file_does() -> Result {
    let remap = "build.rustflags=[\"--remap-path-prefix\", \"src=elsewhere\"]";
    let printed = runs_quietly(&["test", "--config", remap, "--", "--nocapture"], "lines")?;
    assert!(printed.contains("the crate's root is elsewhere/lib.rs"), "{printed}");
    Ok(())
}

/// Compute Sanitizer's memcheck and Nsight Compute name the lines of a GPU kernel's Rust, and each tool of Compute
/// Sanitizer reports a fault made for it, as fixtures/tools.rs says, one tool at a time. It says what the fixture does:
/// `./make.py sanitize` asks it for the line that says the four tools reported theirs.
#[test]
fn the_tools_that_watch_a_gpu_kernel_name_its_lines_and_report_its_faults() -> Result {
    print!("{}", runs_quietly(&["test", "--", "--nocapture", "--test-threads=1"], "tools")?);
    Ok(())
}

/// `$CLANG`; or the clang of the newest LLVM here that has its runtime for the sanitizer `sanitizer`, in
/// `/usr/lib/llvm-*`.
fn clang_with(sanitizer: &str) -> Option<PathBuf> {
    if let Some(clang) = std::env::var_os("CLANG") {
        return Some(clang.into());
    }
    let runtime = format!("libclang_rt.{sanitizer}-x86_64.a");
    let newest = fs::read_dir("/usr/lib").ok()?.flatten().filter_map(|entry| {
        let version: u32 = entry.file_name().to_str()?.strip_prefix("llvm-")?.parse().ok()?;
        let releases = fs::read_dir(entry.path().join("lib/clang")).ok()?;
        let mut releases = releases.flatten().map(|release| release.path().join("lib/linux"));
        releases.any(|lib| lib.join(&runtime).is_file()).then(|| (version, entry.path().join("bin/clang")))
    });
    newest.max().map(|(_, clang)| clang)
}

/// Cargo's arguments for the tests of a fixture linked by clang with LLVM's runtime for the sanitizer `sanitizer`, as
/// `-fsanitize={flag}` asks for it; or `None`, after a line that says the test is skipped, where no clang here has it.
fn linked_with(sanitizer: &str, flag: &str) -> Option<[String; 7]> {
    let Some(clang) = clang_with(sanitizer) else {
        eprintln!("no clang with the runtime of -fsanitize={flag} here: skipped; set CLANG to run it");
        return None;
    };
    let target = "x86_64-unknown-linux-gnu";
    let linker = format!("target.{target}.linker={:?}", clang.display().to_string());
    let flags = format!("target.{target}.rustflags=[\"-Clink-arg=-fsanitize={flag}\"]");
    Some(["test", "--target", target, "--config", &linker, "--config", &flags].map(String::from))
}

/// A build that asks for AddressSanitizer's checks, `KERNITE_SANITIZE=address`, linked by clang with LLVM's runtime,
/// has each bad access of an x86 kernel reported, as fixtures/asan.rs says; and Cargo builds it again when it asks no
/// more, with no check.
#[test]
fn a_build_that_asks_for_addresssanitizer_has_each_bad_access_of_a_kernel_reported() -> Result {
    let Some(unasked) = linked_with("asan", "address") else { return Ok(()) };
    let unasked = unasked.each_ref().map(String::as_str);
    let asked = [&unasked[..], &["--config", "env.KERNITE_SANITIZE=\"address\""]].concat();
    let dir = written("asan")?;
    runs_quietly_in(&asked, "asan", &dir)?;
    runs_quietly_in(&unasked, "asan", &dir)?;
    // A value kernite does not know is an error.
    let unknown = [&unasked[..], &["--config", "env.KERNITE_SANITIZE=\"memory\""]].concat();
    let (built, said) = cargo_in(&unknown, &dir)?;
    let want = "error: `KERNITE_SANITIZE` is `address`, `thread`, or unset, not \"memory\"";
    assert!(!built && said.iter().any(|line| line.ends_with(want)), "{}", said.join("\n"));
    Ok(())
}

/// A build with `KERNITE_CERTIFY` set writes the certificate of a crate's safe kernel in the directory it names, and
/// Cargo builds the crate again when the variable names another, which then gets it. Empty, it asks for none; and a
/// path that is not from the root is an error at the kernel, which writes nothing in the folder the build runs in.
#[test]
fn a_crate_is_built_again_when_certificates_are_asked_for_elsewhere() -> Result {
    let source = "#![forbid(unsafe_code)]\n\
                  #[kernite_macros::kernels]\n\
                  pub mod cpu {\n\
                  /// The first float of `xs`, or 0.\n\
                  pub extern \"sysv64\" fn first(xs: &[f32]) -> f32 {\n\
                  let v: xmm;\n\
                  vxorps(v, v, v);\n\
                  cmp(xs.len, 0);\n\
                  je(done);\n\
                  vmovss(v, [xs]);\n\
                  label(done);\n\
                  ret(v);\n\
                  }\n\
                  }\n";
    let dir = generated("certified", source)?;
    // Directories no build before this run has asked for, so that Cargo has not built the crate with either.
    let run = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos().to_string();
    for name in ["one", "two"] {
        let into = Path::new(ROOT).join("certified").join(&run).join(name);
        let value = format!("env.KERNITE_CERTIFY.value={:?}", into.display().to_string());
        let asked = ["build", "--config", &value, "--config", "env.KERNITE_CERTIFY.force=true"];
        let (built, said) = cargo_in(&asked, &dir)?;
        assert!(built && said.is_empty(), "built {built}, and Cargo said:\n{}", said.join("\n"));
        let files = fs::read_dir(&into).map_err(|e| format!("no certificate was written in {name}: {e}"))?;
        let files: Vec<_> = files.map(|file| Ok(file?.file_name())).collect::<Result<_>>()?;
        assert!(files.len() == 1 && files.iter().all(|f| f.to_string_lossy().starts_with("first-")), "{files:?}");
    }
    let asks = |value: &str| format!("env.KERNITE_CERTIFY.value={value:?}");
    let force = ["--config", "env.KERNITE_CERTIFY.force=true"];
    let empty = ["build", "--config", &asks(""), force[0], force[1]];
    let (built, said) = cargo_in(&empty, &dir)?;
    assert!(built && said.is_empty(), "built {built}, and Cargo said:\n{}", said.join("\n"));
    let relative = ["build", "--config", &asks("certificates"), force[0], force[1]];
    let (built, said) = cargo_in(&relative, &dir)?;
    let want = "`KERNITE_CERTIFY` is a path from the root, or unset, not \"certificates\"";
    assert!(!built && said.iter().any(|line| line.ends_with(want)), "{}", said.join("\n"));
    // Neither wrote a file in the crate's folder.
    let among: Vec<_> = fs::read_dir(&dir)?.map(|file| Ok(file?.file_name())).collect::<Result<_>>()?;
    assert!(among.iter().all(|f| !f.to_string_lossy().ends_with(".lean") && f != "certificates"), "{among:?}");
    Ok(())
}

/// A program of kernels linked by clang with LLVM's LeakSanitizer runtime has its own leaks reported, and none of
/// kernite's, as fixtures/lsan.rs says.
#[test]
fn leaksanitizer_reports_a_leak_of_the_programs_and_none_of_kernites() -> Result {
    let Some(cargo) = linked_with("lsan", "leak") else { return Ok(()) };
    runs_quietly(&cargo.each_ref().map(String::as_str), "lsan")?;
    Ok(())
}

/// A build that asks for ThreadSanitizer, `KERNITE_SANITIZE=thread`, linked by clang with LLVM's runtime, has two
/// threads that nothing orders reported at their kernels, as fixtures/tsan.rs says, and none that something does; and
/// each shape of check, which fixtures/asan.rs has, keeps what the kernel holds.
#[test]
fn a_build_that_asks_for_threadsanitizer_has_two_threads_that_race_reported() -> Result {
    let Some(unasked) = linked_with("tsan", "thread") else { return Ok(()) };
    let unasked = unasked.each_ref().map(String::as_str);
    // The runtime is told of no access of the Rust code, which is not instrumented, and so of none of its own either.
    let options = "env.TSAN_OPTIONS=\"ignore_interceptors_accesses=1\"";
    let thread = "env.KERNITE_SANITIZE=\"thread\"";
    let asked = [&unasked[..], &["--config", thread, "--config", options]].concat();
    runs_quietly(&asked, "tsan")?;
    // In a crate of its own, apart from the one the test above builds for AddressSanitizer.
    let kernels = crate_of("asan_by_tsan", |fixtures, dir| {
        fs::copy(fixtures.join("asan.rs"), dir.join("src/lib.rs"))?;
        Ok(())
    })?;
    runs_quietly_in(&asked, "asan", &kernels)?;
    runs_quietly(&["test"], "tsan")?;
    Ok(())
}

/// Valgrind's memcheck, helgrind and DRD report what kernels do wrong, as fixtures/valgrind.rs says, where Valgrind is.
#[test]
fn valgrind_reports_what_kernels_do_wrong() -> Result {
    runs_quietly(&["test", "--", "--nocapture"], "valgrind")?;
    Ok(())
}

#[test]
fn a_crate_is_built_again_when_its_workspace_is_renamed() -> Result {
    // The crate is a member of a workspace one directory up, as a user's is, each example among
    // them. It is not a workspace of its own, where its manifest and the workspace's would be one
    // file: the macro includes the workspace's manifest, not the crate's own, and this test tells
    // the two apart. The test writes the workspace's manifest, naming it `before`, and the fixture
    // asserts, as it builds, that its kernel is named so. The test then names it `after`, and
    // Cargo builds the crate again: the kernel is `after::rebuilt::gpu::k` now, and the assert
    // fails. Cargo names the file from the workspace's root, `project/src/lib.rs`.
    let dir = written("rebuilt")?;
    let manifest = dir.join("Cargo.toml");
    let member = fs::read_to_string(&manifest)?.replace("[workspace]\n", "");
    fs::write(&manifest, member)?;
    let named = |name: &str| -> Result<_> {
        let workspace = format!(
            "[workspace]\nresolver = \"3\"\nmembers = [\"project\"]\n\n[workspace.metadata.kernite]\nname = {name:?}\n"
        );
        fs::write(Path::new(ROOT).join("rebuilt/Cargo.toml"), workspace)?;
        Ok(())
    };
    named("before")?;
    let (built, said) = cargo_in(&["build"], &dir)?;
    assert!(built && said.is_empty(), "fixtures/rebuilt.rs: built {built}, and Cargo said:\n{}", said.join("\n"));
    named("after")?;
    let (built, said) = cargo_in(&["build"], &dir)?;
    assert!(!built, "fixtures/rebuilt.rs built, its workspace named `after`");
    let error = "project/src/lib.rs:18:9: error[E0080]: evaluation panicked: the kernel is not named \
                 before::rebuilt::gpu::k: evaluation of `_` failed here";
    assert_eq!(said, [error, "error: could not compile `rebuilt` (lib) due to 1 previous error"]);
    Ok(())
}

/// The error is at the attribute, and names the manifest, which is the crate's own: the crate is a workspace of its
/// own. The kernel compiles, so the error is the only one of its module. A module that `#[kernels]` refuses at its
/// attribute, beside it, is told its refusal alone: nothing of it is compiled, so it reads no workspace.
#[test]
fn a_workspace_named_by_what_is_not_a_string_is_refused_where_the_module_is() -> Result {
    let manifest = Path::new(ROOT).join("nonstring/project/Cargo.toml");
    let error = format!(
        "src/lib.rs:5:1: error: `name` in `[workspace.metadata.kernite]` of {} is not a string: a workspace is named by \
         one, as `name = \"kernite\"`",
        manifest.display()
    );
    refuses(
        "nonstring",
        &[
            &error,
            &format!("src/lib.rs:14:27: error: {REFUSED}"),
            "error: could not compile `nonstring` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

#[test]
fn errors_inside_a_module_point_into_it() -> Result {
    // Rust's parser speaks first; then the macro, of the module as a whole, then of each item.
    refuses(
        "inside",
        &[
            "src/lib.rs:11:13: error: expected pattern, found `;`: expected pattern",
            "src/lib.rs:19:16: error: a static is memory of the module's kernels: the GPU's, for PTX kernels, or the \
             process's, for x86 ones; and this module has both, so it is two modules, one of each kind of kernel and \
             the statics they name",
            "src/lib.rs:7:22: error: `vaddps` wants a ymm; this is a gpr",
            "src/lib.rs:11:13: error: expected a name, found `;`",
            "src/lib.rs:14:7: error: a helper is compiled where it is called, for what `::<..>` gives it there: \
             `#[instances(..)]` lists what a function that names an ABI is compiled for",
            "error: could not compile `inside` (lib) due to 5 previous errors",
        ],
    )?;
    Ok(())
}

#[test]
fn what_a_module_says_when_its_parts_fail() -> Result {
    // The module given `STEP` comes last: Rust expands it a step later, when the macro of the
    // module of consts calls `__kernels!` back.
    refuses(
        "parts",
        &[
            "src/lib.rs:6:7: error: `bad` takes no compile-time arguments, so it is compiled once, with no \
             `#[instances(..)]`",
            "src/lib.rs:10:7: error: `#[cooperative]` goes on a GPU kernel whose blocks wait for each other, \
             `extern \"ptx-kernel\"`; `f` is a function the kernels call, which runs as the kernel that calls it is \
             launched",
            &format!("src/lib.rs:15:44: error: {BARRIER}"),
            "src/lib.rs:37:12: error: a static is memory of the module's kernels: the GPU's, for PTX kernels, or the \
             process's, for x86 ones; and this module has both, so it is two modules, one of each kind of kernel and \
             the statics they name",
            "src/lib.rs:45:23: error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \
             \"ptx-kernel\"` ones, for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \
             \"C\"` is none of these",
            "src/lib.rs:26:16: error: `STEP` names one of the consts the module takes from `crate::sizes` as well",
            "error: could not compile `parts` (lib) due to 6 previous errors",
        ],
    )?;
    Ok(())
}

#[test]
fn a_static_that_does_not_compile_is_said_once() -> Result {
    // Once where it is, not for each kernel that names it; each of those says it cannot.
    refuses(
        "statics",
        &[
            "src/lib.rs:5:24: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:9:18: error: `COUNTS` does not compile, so no kernel names it",
            "src/lib.rs:14:18: error: `COUNTS` does not compile, so no kernel names it",
            "src/lib.rs:20:24: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:24:21: error: `COUNTS` does not compile, so no kernel names it",
            "src/lib.rs:29:21: error: `COUNTS` does not compile, so no kernel names it",
            "error: could not compile `statics` (lib) due to 6 previous errors",
        ],
    )?;
    Ok(())
}

/// A static whose value alone is wrong stands as its type has it, so that the code that uses it is
/// read as it is for one that compiles: a use that leaves the type of the elements to the static,
/// `COUNTS.read()[0] as u64`, needs no type, and a use that the type does not fit, `COUNTS.read()`
/// where a `Vec<u64>` is wanted, is Rust's error, beside kernite's, as it is for one that compiles.
/// A static whose type kernite does not take, here one that holds nothing, stands as one whose
/// elements are of any type: a use that says the type is no error of Rust's, and a use that says none
/// is, beside kernite's. So does one whose type is refused and whose value is wrong too, `HOLLOW`:
/// kernite says the value only, since it reads that first, and Rust asks for the type of a use that says
/// none, of the process's static and of the GPU's.
#[test]
fn a_static_whose_value_alone_is_wrong_stands_as_its_type_has_it() -> Result {
    refuses(
        "static_stubs",
        &[
            "src/lib.rs:8:43: error: `global<[u32; 4]>` holds 4 elements; this has 5",
            "src/lib.rs:9:48: error: element 0 is an integer, and an `f32` a float: `1.0`",
            "src/lib.rs:10:35: error: 300 is out of range for u8",
            "src/lib.rs:11:45: error: `nope` is not defined",
            "src/lib.rs:12:23: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:21:43: error: `global<[u32; 4]>` holds 4 elements; this has 5",
            "src/lib.rs:22:45: error: element 0 is an integer, and an `f16` a float: `1.0`",
            "src/lib.rs:23:45: error: `nope` is not defined",
            "src/lib.rs:24:23: error: `global<[u32; 0]>` holds nothing",
            // `HOLLOW`, whose type is refused too: kernite says the value, which it reads first.
            "src/lib.rs:155:44: error: `nope` is not defined",
            "src/lib.rs:164:44: error: `nope` is not defined",
            // Rust's, in the order of the uses: the process's `COUNTS` where `u64`s are wanted; its `EMPTY`, read
            // and cast to an address with no type said; the GPU's `COUNTS` where `u64`s are wanted; its `EMPTY`,
            // with no type said; and the `HOLLOW` of the process's, read with no type said, and the GPU's.
            "src/lib.rs:65:5: error[E0308]: mismatched types: expected `Vec<u64>`, found `Vec<u32>`",
            "src/lib.rs:76:16: error[E0282]: type annotations needed: cannot infer type of the type parameter `T` \
             declared on the method `read`",
            "src/lib.rs:80:25: error[E0641]: cannot cast from a pointer of an unknown kind",
            "src/lib.rs:136:5: error[E0308]: mismatched types: expected `Result<Vec<u64>, Error>`, found \
             `Result<Vec<u32>, Error>`",
            "src/lib.rs:147:16: error[E0283]: type annotations needed: cannot infer type of the type parameter `T` \
             declared on the method `EMPTY`",
            "src/lib.rs:173:24: error[E0282]: type annotations needed: cannot infer type of the type parameter `T` \
             declared on the method `read`",
            "src/lib.rs:178:16: error[E0283]: type annotations needed: cannot infer type of the type parameter `T` \
             declared on the method `HOLLOW`",
            "error: could not compile `static_stubs` (lib) due to 18 previous errors",
        ],
    )?;
    Ok(())
}

/// An integer where an integer of another type is wanted is told by its type, `a u16` where a `u8` is wanted, and
/// `an i32` for a signed one: `an integer` would say no fault, for a `u8` is one too. So it is for a const, `A`,
/// whether the type wanted is signed, `B`, or not; for an element of an array const, `C`, told at the array; and for
/// a compile-time argument of `#[instances(..)]`, on x86 and on a GPU. A static's value says its type already, in
/// words of its own, on both. Where the type wanted is no integer's, `D`, what is wrong is that the value is an
/// integer, and kernite says `an integer`. Rust's own error stands beside kernite's, at the const.
#[test]
fn an_integer_of_another_type_is_told_by_its_type_beside_rusts_error() -> Result {
    refuses(
        "int_kinds",
        &[
            "src/lib.rs:9:23: error: this is a u16, not u8",
            "src/lib.rs:10:24: error: this is a u32, not i64",
            "src/lib.rs:11:28: error: this is a u16, not u8",
            "src/lib.rs:12:25: error: this is an integer, not bool",
            "src/lib.rs:37:17: error: this is a u16, not u8",
            "src/lib.rs:46:20: error: this is an i32, not u8",
            "src/lib.rs:56:33: error: this is a `u16`, not a `u32`",
            "src/lib.rs:65:33: error: this is a `u16`, not a `u32`",
            &not_the_number("9:23", "u8", "u16"),
            &not_the_number("10:24", "i64", "u32"),
            &not_the_number("11:34", "u8", "u16"),
            &not_the_number("12:25", "bool", "u16"),
            "error: could not compile `int_kinds` (lib) due to 12 previous errors",
        ],
    )?;
    Ok(())
}

/// A crate that does not depend on `kernite-cpu` is told where it needs the crate, at each static of a module of x86
/// kernels and at each kernel that runs on a grid, by kernite and not by Rust, which would say that `kernite_cpu` is
/// not found, at the attribute. Such a kernel's result is said as it is in a crate that has `kernite-cpu`: kernite's
/// error at the type, and Rust's, after kernite's, that a pointer's type has no size.
#[test]
fn a_crate_without_kernite_cpu_is_told_at_what_needs_it() -> Result {
    let (built, said) = cargo_in(&["build"], &edited("no_cpu", &[("kernite-cpu =", "# kernite-cpu =")])?)?;
    assert!(!built, "fixtures/no_cpu.rs built");
    assert_eq!(
        said,
        [
            "src/lib.rs:9:16: error: a static of x86 kernels needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            "src/lib.rs:21:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            "src/lib.rs:27:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            "src/lib.rs:32:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            grid_returns("32:58", "").as_str(),
            "src/lib.rs:37:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            size_unknown("32:65", "[i8]").as_str(),
            "error: could not compile `no_cpu` (lib) due to 7 previous errors",
        ]
    );
    Ok(())
}

/// A crate that does not depend on `kernite-cuda` is told where it needs the crate, once at each
/// module of GPU kernels, by kernite and not by Rust, which would say that `kernite_cuda` is not
/// found, at the attribute; and nothing is said of the code that uses the module, nor of a module
/// that gives `str` another type, whose empty `PTX` is a `&str` all the same. The crate's own name
/// holds `kernite-cuda`, which does not make it a dependency.
#[test]
fn a_crate_without_kernite_cuda_is_told_at_each_module_of_gpu_kernels() -> Result {
    let edits = [("kernite-cuda =", "# kernite-cuda ="), ("\"no_cuda\"", "\"my-kernite-cuda-app\"")];
    let (built, said) = cargo_in(&["build"], &edited("no_cuda", &edits)?)?;
    assert!(!built, "fixtures/no_cuda.rs built");
    assert_eq!(
        said,
        [
            "src/lib.rs:7:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            "src/lib.rs:31:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            "src/lib.rs:68:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            "error: could not compile `my-kernite-cuda-app` (lib) due to 3 previous errors",
        ]
    );
    Ok(())
}

/// A crate whose dependencies on `kernite-macros`, `kernite-cuda` and `kernite-cpu` are renamed in its
/// manifest, `cuda = { package = "kernite-cuda", .. }`, is told as one that has none is, for the Rust
/// kernite writes names `kernite_macros`, for the room of a GPU module's statics and for the consts a
/// module of kernels is given, `kernite_cuda` and `kernite_cpu`, which it has not; and Rust says nothing
/// else, nor at the module of consts. A module whose statics `cfg` leaves out is told nothing, and one
/// with a static there only with a feature, `more`, is told with it. So is a module given consts, at its
/// attribute: Rust takes out one that `cfg` leaves out, written before the attribute, after it or in the
/// module's braces, before the macro runs, and the macro runs on each one that `cfg` keeps. A module of GPU kernels
/// with a static that `#[kernels]` refuses at its attribute, last, is told its refusal and the `kernite-cuda` it
/// needs, as the first is, and not the `kernite-macros` it needs for its static: no room of it is counted.
#[test]
fn a_crate_that_renames_kernite_macros_kernite_cuda_and_kernite_cpu_is_told_it_has_none() -> Result {
    let edits = [
        ("kernite-macros = {", "km = { package = \"kernite-macros\","),
        ("kernite-cuda = {", "cuda = { package = \"kernite-cuda\","),
        ("kernite-cpu = {", "cpu = { package = \"kernite-cpu\","),
    ];
    let dir = edited("renamed_deps", &edits)?;
    let (built, without) = cargo_in(&["build"], &dir)?;
    assert!(!built, "fixtures/renamed_deps.rs built");
    assert_eq!(
        without,
        [
            "src/lib.rs:8:1: error: a static of GPU kernels needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:8:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            "src/lib.rs:19:16: error: a static of x86 kernels needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            "src/lib.rs:21:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            "src/lib.rs:62:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:92:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            format!("src/lib.rs:110:15: error: {REFUSED}").as_str(),
            "src/lib.rs:110:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, which this \
             crate does not have",
            "error: could not compile `renamed_deps` (lib) due to 8 previous errors",
        ]
    );
    let (built, with) = cargo_in(&["build", "--features", "more"], &dir)?;
    assert!(!built, "fixtures/renamed_deps.rs built with the feature");
    assert_eq!(with[..4], without[..4]);
    assert_eq!(
        with[4..],
        [
            "src/lib.rs:46:1: error: a static of GPU kernels needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:46:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            "src/lib.rs:62:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:82:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:88:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:103:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            format!("src/lib.rs:110:15: error: {REFUSED}").as_str(),
            "src/lib.rs:110:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, which this \
             crate does not have",
            "error: could not compile `renamed_deps` (lib) due to 12 previous errors",
        ]
    );
    Ok(())
}

/// A crate that renames `kernite-macros` builds a module of consts that no module of kernels takes without
/// a word: it is a module of kernels given consts that needs a dependency of that name.
#[test]
fn a_crate_that_renames_kernite_macros_builds_consts_no_module_takes() -> Result {
    let dir = edited("renamed_consts", &[("kernite-macros = {", "km = { package = \"kernite-macros\",")])?;
    builds_quietly_in(&["build"], "renamed_consts", &dir)?;
    Ok(())
}

/// What `#[kernels]` says of an argument that is not `consts = path`.
const REFUSED: &str = "`#[kernels]` takes the module of consts its kernels read, as `consts = crate::model::sizes`, a \
                       module `#[kernite_macros::consts]` is on; or nothing";

/// A module of kernels that `#[kernels]` refuses at its attribute, `consts = 5`, is told its refusal once, there. It is
/// still there, each kernel as of one that does not compile and each static as its type has it, and a module of x86
/// kernels has an empty `LISTINGS`, so Rust says nothing of the code that names its items: from the crate's root, from
/// another module by path and by `use`, or by a glob. A module kernite cannot read has the refusal alone, and the
/// items kernite reads of it. What else such a module is told is the tests' below.
#[test]
fn a_module_of_kernels_refused_at_its_attribute_is_still_there_for_the_code_that_names_it() -> Result {
    refuses(
        "refused_attribute",
        &[
            &format!("src/lib.rs:6:27: error: {REFUSED}"),
            &format!("src/lib.rs:48:27: error: {REFUSED}"),
            &format!("src/lib.rs:77:27: error: {REFUSED}"),
            "error: could not compile `refused_attribute` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// A static of a module that `#[kernels]` refuses at its attribute stands as its type has it, as a static whose value
/// alone is wrong does, though nothing of the module is compiled and nothing is said of what the static holds:
/// the code that uses it is read as for one that compiles, though it says no type for the elements, and a use the type
/// does not fit is Rust's error, beside the refusal. A static whose type reads a const the module would be given,
/// `SIZED`, stands as one whose elements are of any type: a use that says the type is no error of Rust's, and a use that
/// says none is, beside the refusal. The process's statics and the GPU's alike.
#[test]
fn a_static_of_a_module_refused_at_its_attribute_stands_as_its_type_has_it() -> Result {
    refuses(
        "refused_statics",
        &[
            &format!("src/lib.rs:8:27: error: {REFUSED}"),
            &format!("src/lib.rs:18:27: error: {REFUSED}"),
            // Rust's, in the order of the uses: the process's `COUNTS` where `u64`s are wanted; its `SIZED`, read
            // and cast to an address with no type said; the GPU's `COUNTS` where `u64`s are wanted; its `SIZED`,
            // with no type said.
            "src/lib.rs:46:5: error[E0308]: mismatched types: expected `Vec<u64>`, found `Vec<u32>`",
            "src/lib.rs:57:16: error[E0282]: type annotations needed: cannot infer type of the type parameter `T` \
             declared on the method `read`",
            "src/lib.rs:61:25: error[E0641]: cannot cast from a pointer of an unknown kind",
            "src/lib.rs:79:5: error[E0308]: mismatched types: expected `Result<Vec<u64>, Error>`, found \
             `Result<Vec<u32>, Error>`",
            "src/lib.rs:90:16: error[E0283]: type annotations needed: cannot infer type of the type parameter `T` \
             declared on the method `SIZED`",
            "error: could not compile `refused_statics` (lib) due to 7 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of kernels that `#[kernels]` refuses at its attribute is told its refusal, and what the macro finds in
/// writing it for Rust, as a module that is not refused is: the dependency its crate needs, which the tests below
/// hold, a compile-time argument named as a parameter of a launcher, `__kernite_grid`, or of a `_blocks` method,
/// `__kernite_threads` and `__kernite_shared`, and a GPU kernel or a static named as a cooperative kernel's `_blocks`
/// method. It is told nothing that kernite would find in its items, for kernite checks none: a kernel that is not
/// `unsafe`, a `#[instances(..)]` that does not hold, a name that is not defined, an ABI kernite does not compile for,
/// a static that holds nothing, and kernels of both kinds with a static. With the feature `taken` the same modules are
/// not refused, and each mistake is said.
#[test]
fn a_module_refused_at_its_attribute_is_told_what_the_macro_finds_in_writing_it_and_nothing_in_its_items() -> Result {
    refuses(
        "refused_mistakes",
        &[
            &format!("src/lib.rs:7:60: error: {REFUSED}"),
            "src/lib.rs:42:50: error: `__kernite_grid` names a parameter of the launcher as well",
            &format!("src/lib.rs:48:60: error: {REFUSED}"),
            "src/lib.rs:68:54: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:76:54: error: `__kernite_threads` names a parameter of `together_blocks` as well",
            "src/lib.rs:76:84: error: `__kernite_shared` names a parameter of `together_blocks` as well",
            "src/lib.rs:81:7: error: `#[cooperative]` gives `Kernels` a method `cut_blocks`, which says how many \
             blocks a grid of `cut` has at most, and a kernel or a static of the module is named `cut_blocks` as well",
            &format!("src/lib.rs:92:60: error: {REFUSED}"),
            "error: could not compile `refused_mistakes` (lib) due to 8 previous errors",
        ],
    )?;
    refuses_by(
        &["build", "--features", "taken"],
        "refused_mistakes",
        &[
            &format!("src/lib.rs:11:37: error: {}", takes_pointer("*const u64")),
            "src/lib.rs:16:7: error: `once` takes no compile-time arguments, so it is compiled once, with no \
             `#[instances(..)]`",
            "src/lib.rs:23:16: error: `nope` is not defined",
            "src/lib.rs:28:7: error: a helper is compiled where it is called, for what `::<..>` gives it there: \
             `#[instances(..)]` lists what a function that names an ABI is compiled for",
            "src/lib.rs:34:23: error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \
             \"ptx-kernel\"` ones, for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \
             \"C\"` is none of these",
            "src/lib.rs:37:23: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:42:50: error: `__kernite_grid` names a parameter of the launcher as well",
            &format!("src/lib.rs:52:13: error: {BARRIER}"),
            "src/lib.rs:55:7: error: `once` takes no compile-time arguments, so it is compiled once, with no \
             `#[instances(..)]`",
            "src/lib.rs:61:28: error: `nope` is not defined",
            "src/lib.rs:64:23: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:68:54: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:76:54: error: `__kernite_threads` names a parameter of `together_blocks` as well",
            "src/lib.rs:76:84: error: `__kernite_shared` names a parameter of `together_blocks` as well",
            "src/lib.rs:81:7: error: `#[cooperative]` gives `Kernels` a method `cut_blocks`, which says how many \
             blocks a grid of `cut` has at most, and a kernel or a static of the module is named `cut_blocks` as well",
            "src/lib.rs:95:16: error: a static is memory of the module's kernels: the GPU's, for PTX kernels, or the \
             process's, for x86 ones; and this module has both, so it is two modules, one of each kind of kernel and \
             the statics they name",
            "error: could not compile `refused_mistakes` (lib) due to 16 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of kernels that kernite cannot read is still there, as far as kernite reads it, for the code that names its
/// items: a module of x86 kernels and one of GPU kernels, each with two items of a name, `same` and `scale`, say so
/// once, at the second, and are left the first of the two and every item beside them: a kernel as of one that does not
/// compile, a const, a struct, and a static as its type has it. So Rust says nothing of the code that names them, from
/// the crate's root, from another module by `use` or by a glob.
#[test]
fn a_module_with_two_items_of_a_name_is_still_there_for_the_code_that_names_it() -> Result {
    refuses(
        "unreadable_glob",
        &[
            "src/lib.rs:10:35: error: `same` names another function of the module as well",
            "src/lib.rs:37:39: error: `scale` names another function of the module as well",
            "error: could not compile `unreadable_glob` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of kernels with the head of a function kernite does not take, `bad<T>`, says so once, and is still there as
/// far as kernite reads it: `good` comes before `bad`, so Rust says nothing of the code that names `good` by the
/// module's path, by `use` or by a glob, as it says nothing of one that names a module that compiles.
#[test]
fn a_module_with_the_head_of_a_kernel_it_cannot_read_is_still_there_for_the_kernel_it_reads() -> Result {
    refuses(
        "unreadable_head",
        &[
            "src/lib.rs:10:39: error: a function's generics are values, as in `<const N: usize>`",
            "error: could not compile `unreadable_head` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// A function kernite cannot read ends at its body, though its head holds a brace group in `<..>`, as a const argument
/// does: of its result's type, of a bound or of a `where` clause. So nothing of the three is left over for Rust to read
/// as an item, which it would refuse. kernite's error is said alone, at the first. `good`, after them, is still there
/// for the glob that names it.
#[test]
fn a_function_kernite_cannot_read_ends_at_its_body_whatever_a_const_argument_of_its_head_holds() -> Result {
    refuses(
        "unreadable_angle",
        &[
            "src/lib.rs:11:22: error: a function's generics are values, as in `<const N: usize>`",
            "error: could not compile `unreadable_angle` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// kernite reads every item of a module but the one it cannot read, `bad`: `good` and `scale` before it, `late` after
/// it. Rust says nothing of a path or a `use` that names `bad`, for the error is in the module, but cannot find it by a
/// glob, as it cannot find a name no module has; and the import is unused, as for any glob, where `bad` is all it
/// names. A GPU kernel is named as a method of `Kernels`: Rust finds `scale` and `late`, and not `bad`.
#[test]
fn rust_cannot_find_by_a_glob_what_kernite_does_not_know_of_a_module_it_cannot_read() -> Result {
    refuses(
        "unreadable_unknown",
        &[
            "src/lib.rs:11:39: error: a function's generics are values, as in `<const N: usize>`",
            "src/lib.rs:29:43: error: a function's generics are values, as in `<const N: usize>`",
            "src/lib.rs:76:9: warning: unused import: `crate::cpu::*`",
            "src/lib.rs:48:17: error[E0599]: no method named `bad` found for reference `&Kernels` in the current \
             scope: method not found in `&Kernels`",
            "src/lib.rs:70:28: error[E0425]: cannot find function `bad` in this scope: not found in this scope",
            "src/lib.rs:79:18: error[E0425]: cannot find function `bad` in this scope: not found in this scope",
            "error: could not compile `unreadable_unknown` (lib) due to 5 previous errors; 1 warning emitted",
        ],
    )?;
    Ok(())
}

/// A module of x86 kernels that kernite cannot read has a static that kernite knows where it has read a function that
/// names an ABI, before the item it cannot read, `first`, or after it, `last`, and else knows none, for such a function
/// says whose a static is, the process's or the GPU's. Rust says nothing of the code that names the first two by a
/// path, by `use` or by a glob, nor of the third by a path or by `use`, and cannot find it by a glob. Nor does it ask
/// for `kernite-cuda`, as it would if kernite took the third for the GPU's.
#[test]
fn a_static_of_a_module_kernite_cannot_read_is_known_if_a_function_that_names_an_abi_is_read() -> Result {
    let lines = [
        "src/lib.rs:15:39: error: a function's generics are values, as in `<const N: usize>`",
        "src/lib.rs:24:39: error: a function's generics are values, as in `<const N: usize>`",
        "src/lib.rs:37:39: error: a function's generics are values, as in `<const N: usize>`",
        "src/lib.rs:73:9: error[E0425]: cannot find value `COUNTS` in this scope: not found in this scope",
        "src/lib.rs:70:9: warning: unused import: `crate::no_other::*`",
        "error: could not compile `unreadable_statics` (lib) due to 4 previous errors; 1 warning emitted",
    ];
    refuses("unreadable_statics", &lines)?;
    let (built, said) =
        cargo_in(&["build"], &edited("unreadable_statics", &[("kernite-cuda =", "# kernite-cuda =")])?)?;
    assert!(!built, "fixtures/unreadable_statics.rs built without kernite-cuda");
    assert_eq!(said, lines, "without kernite-cuda, Cargo said:\n{}", said.join("\n"));
    Ok(())
}

/// A `const` or a `static` that kernite cannot read ends at its `;`, though its value holds a brace group with more
/// after it: a block added to, a struct literal read for a field and a branch are each told once, and Rust says nothing
/// of what would be left of them as an item of its own, nor of the code that names the kernel beside them.
#[test]
fn a_const_or_a_static_kernite_cannot_read_ends_at_its_semicolon() -> Result {
    refuses(
        "unreadable_cut",
        &[
            "src/lib.rs:8:24: error: a block is a statement, not a value",
            "src/lib.rs:17:43: error: expected `;`, found `{ a: 1 }`",
            "src/lib.rs:26:27: error: expected `;`, found `true`",
            "error: could not compile `unreadable_cut` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// A module that takes consts and that kernite cannot read says so alone, and is still there as far as kernite reads
/// it, the consts it takes among its items, and a static whose type reads one of them. A kernel of its own named as a
/// const it takes, `STEP`, is not said, as it is in a module that compiles, for the error that can be mended first is
/// the head.
#[test]
fn a_module_given_consts_that_kernite_cannot_read_is_still_there_and_says_its_error_alone() -> Result {
    refuses(
        "unreadable_given",
        &[
            "src/lib.rs:25:39: error: a function's generics are values, as in `<const N: usize>`",
            "error: could not compile `unreadable_given` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// An argument of `#[consts]` is told where it is, once, and changes nothing else. The module is the one it is without
/// the argument, so Rust says nothing of the code that reads its consts, nor of a module of kernels that takes them.
#[test]
fn a_module_of_consts_given_an_argument_is_still_there_for_the_code_that_reads_it() -> Result {
    refuses(
        "consts_argument",
        &[
            "src/lib.rs:6:26: error: `#[consts]` takes no arguments",
            "error: could not compile `consts_argument` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// The module of consts is the one it is without the argument, so its other errors are said, beside the argument's:
/// they are other mistakes. The module of kernels that takes its consts reads the one that is right, and says its own
/// error.
#[test]
fn a_module_of_consts_given_an_argument_says_its_other_errors_as_well() -> Result {
    refuses(
        "consts_argument_beside",
        &[
            "src/lib.rs:6:26: error: `#[consts]` takes no arguments",
            "src/lib.rs:8:5: error: a const of a module of consts is `pub`, for the modules of kernels that take it to \
             see",
            "src/lib.rs:10:5: error: a module of consts holds the consts kernels read, as `pub const E: usize = 16;`, \
             and nothing else",
            "src/lib.rs:17:16: error: `nope` is not defined",
            "error: could not compile `consts_argument_beside` (lib) due to 4 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of GPU kernels that `#[kernels]` refuses at its attribute needs `kernite-cuda` where `cfg` keeps one of
/// its GPU items, as a module kernite does not refuse does: the crate is told once, at the module, beside the
/// attribute, and not where the feature leaves the kernel out.
#[test]
fn a_module_refused_at_its_attribute_needs_kernite_cuda_where_cfg_keeps_a_gpu_item() -> Result {
    let dir = edited("refused_features", &[("kernite-cuda =", "# kernite-cuda =")])?;
    let (built, kept) = cargo_in(&["build", "--features", "a"], &dir)?;
    assert!(!built, "fixtures/refused_features.rs built with the feature");
    assert_eq!(
        kept,
        [
            format!("src/lib.rs:6:27: error: {REFUSED}").as_str(),
            "src/lib.rs:6:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, which this crate \
             does not have",
            "error: could not compile `refused_features` (lib) due to 2 previous errors",
        ]
    );
    let (built, left_out) = cargo_in(&["build"], &dir)?;
    assert!(!built, "fixtures/refused_features.rs built without the feature");
    assert_eq!(
        left_out,
        [
            format!("src/lib.rs:6:27: error: {REFUSED}").as_str(),
            "error: could not compile `refused_features` (lib) due to 1 previous error",
        ]
    );
    Ok(())
}

/// A module of x86 kernels that `#[kernels]` refuses at its attribute needs `kernite-cpu` for its static and its kernel
/// on a grid, as a module kernite does not refuse does: each is told, at the static and at the kernel, beside the
/// attribute. Rust says nothing of the code that names them.
#[test]
fn a_module_refused_at_its_attribute_needs_kernite_cpu_for_a_static_and_a_cooperative_kernel() -> Result {
    let dir = edited("refused_cpu", &[("kernite-cpu =", "# kernite-cpu =")])?;
    let (built, said) = cargo_in(&["build"], &dir)?;
    assert!(!built, "fixtures/refused_cpu.rs built");
    assert_eq!(
        said,
        [
            format!("src/lib.rs:5:27: error: {REFUSED}").as_str(),
            "src/lib.rs:7:16: error: a static of x86 kernels needs a dependency named `kernite-cpu`, which this crate \
             does not have",
            "src/lib.rs:9:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, which \
             this crate does not have",
            "error: could not compile `refused_cpu` (lib) due to 3 previous errors",
        ]
    );
    Ok(())
}

/// A module of kernels given consts, in a crate that renames `kernite-macros`, is told once, at its attribute. It
/// is still there, as a module that `#[kernels]` refuses is, so Rust says nothing of the code that names its items.
/// The static of the GPU one does not tell it again that it needs `kernite-macros`: no room of it is counted.
#[test]
fn a_module_of_kernels_given_consts_without_kernite_macros_is_still_there_for_the_code_that_names_it() -> Result {
    let dir = edited("renamed_given", &[("kernite-macros = {", "km = { package = \"kernite-macros\",")])?;
    let (built, said) = cargo_in(&["build"], &dir)?;
    assert!(!built, "fixtures/renamed_given.rs built");
    assert_eq!(
        said,
        [
            "src/lib.rs:11:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "src/lib.rs:19:1: error: a module of kernels given consts needs a dependency named `kernite-macros`, \
             which this crate does not have",
            "error: could not compile `renamed_given` (lib) due to 2 previous errors",
        ]
    );
    Ok(())
}

/// A module of kernels, x86 or GPU, whose consts' path Rust cannot find, `crate::nope`, is told once, at the path, for
/// each attribute that has it: Rust says the crate has no `nope`, and nothing of the code that names the module's
/// items, wherever it is: from the crate's root, from another module by path, or through a glob of the module. The glob
/// brings in nothing, and Rust warns of that alone. kernite cannot tell that the path fails, for Rust finds it after
/// the macro runs, so the module is there, with nothing in it, for that code to find.
#[test]
fn a_module_of_kernels_whose_consts_path_rust_cannot_find_is_told_once() -> Result {
    refuses(
        "consts_path_missing",
        &[
            "src/lib.rs:5:43: error[E0432]: unresolved import `crate::nope`: could not find `nope` in the crate root",
            "src/lib.rs:15:43: error[E0432]: unresolved import `crate::nope`: could not find `nope` in the crate root",
            "src/lib.rs:45:9: warning: unused import: `crate::cpu::*`",
            "src/lib.rs:53:9: warning: unused import: `crate::gpu::*`",
            "error: could not compile `consts_path_missing` (lib) due to 2 previous errors; 2 warnings emitted",
        ],
    )?;
    Ok(())
}

/// A module of kernels whose consts' path is a module with no `#[kernite_macros::consts]` on it is told once, at the
/// path, as one that is not there is: the module has no `__kernite_consts`, which that attribute writes. Rust says
/// nothing of the code that names the module's items. The glob brings in nothing, and Rust warns of that alone.
#[test]
fn a_module_of_kernels_whose_consts_path_is_a_module_with_no_consts_attribute_is_told_once() -> Result {
    refuses(
        "consts_path_plain",
        &[
            "src/lib.rs:9:43: error[E0432]: unresolved import `__plain_3`: no `__kernite_consts` in `plain`",
            "src/lib.rs:31:9: warning: unused import: `crate::cpu::*`",
            "error: could not compile `consts_path_plain` (lib) due to 1 previous error; 1 warning emitted",
        ],
    )?;
    Ok(())
}

/// A consts path Rust cannot find is told once, at the name it cannot find, whatever form the path has: from the root
/// of the crate, `crate::nope`; of a crate, `::forms::nope`, and one that is not there; of a name, `self` or `super`,
/// which Rust says from the module the macro writes in the module of kernels, `nope` as `super::super::nope`; one that
/// ends at a const, which is no module; and one of which the first name is not there, or the last, or one between. A
/// name after the first is said in the module before it, by the name the macro gives that module, `__hidden_3::nope`.
/// The code that calls the kernels of each, from the crate's root and from the module they are in, is told nothing.
/// Rust says first the paths that fail at their first name, and then those that fail at a later one.
#[test]
fn a_consts_path_is_told_once_at_the_name_rust_cannot_find_in_each_form() -> Result {
    refuses(
        "consts_path_forms",
        &[
            "src/lib.rs:16:43: error[E0432]: unresolved import `crate::nope`: could not find `nope` in the crate root",
            "src/lib.rs:30:38: error[E0432]: unresolved import `nope`: could not find `nope` in the list of imported \
             crates",
            "src/lib.rs:37:36: error[E0432]: unresolved import `super::super::nope`: could not find `nope` in the \
             crate root",
            "src/lib.rs:44:42: error[E0432]: unresolved import `super::super::nope`: could not find `nope` in the \
             crate root",
            "src/lib.rs:51:43: error[E0432]: unresolved import `crate::SIZE`: could not find `SIZE` in the crate root",
            "src/lib.rs:58:43: error[E0432]: unresolved import `crate::nope`: could not find `nope` in the crate root",
            "src/lib.rs:81:47: error[E0432]: unresolved import `super::super::super::nope`: could not find `nope` in \
             the crate root",
            "src/lib.rs:88:46: error[E0432]: unresolved import `super::super::sizes`: could not find `sizes` in \
             `super`",
            "src/lib.rs:23:45: error[E0432]: unresolved import `__forms_2::nope`: could not find `nope` in the crate \
             root",
            "src/lib.rs:65:51: error[E0432]: unresolved import `__hidden_3::nope`: could not find `nope` in \
             `__hidden_3`",
            "src/lib.rs:72:51: error[E0432]: unresolved import `__hidden_3::nope`: could not find `nope` in \
             `__hidden_3`",
            "error: could not compile `consts_path_forms` (lib) due to 11 previous errors",
        ],
    )?;
    Ok(())
}

/// A `use` of an item of such a module by name is Rust's error as well, beside the path's: the module has no such item
/// until the path is mended, and kernite cannot give it one, for what the module has is what the consts make of it. The
/// module itself, imported or renamed, is there, and Rust says nothing of the code that calls its kernels by it.
#[test]
fn a_use_of_an_item_by_name_of_a_module_whose_consts_path_rust_cannot_find_is_told_as_well() -> Result {
    refuses(
        "consts_path_named",
        &[
            "src/lib.rs:5:43: error[E0432]: unresolved import `crate::nope`: could not find `nope` in the crate root",
            "src/lib.rs:18:9: error[E0432]: unresolved import `crate::cpu::step`",
            "src/lib.rs:26:28: error[E0432]: unresolved imports `crate::cpu::step`, `crate::cpu::twice`: no `step` in \
             `cpu`, no `twice` in `cpu`",
            "src/lib.rs:34:13: error[E0432]: unresolved import `crate::cpu::step`",
            "error: could not compile `consts_path_named` (lib) due to 4 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of kernels given consts keeps its own attributes first in it, the docs `//!` and the attributes `#![..]`,
/// as a module that is given none does: its docs are on its page, and a lint that it forbids is not broken by what the
/// macro writes in it to find the module of consts. No page shows that, not even a page of private items.
#[test]
fn a_module_of_kernels_given_consts_keeps_its_own_attributes_first() -> Result {
    builds_quietly("consts_inner")?;
    let docs = documents_quietly("consts_inner")?;
    for (module, said) in [("cpu", "Kernels that step."), ("gpu", "Kernels that step on the GPU.")] {
        let page = fs::read_to_string(docs.join(module).join("index.html"))?;
        assert!(page.contains(said), "the page of `{module}` lacks its docs, `{said}`");
    }
    builds_quietly_in(&["doc", "--no-deps", "--document-private-items"], "consts_inner", &written("consts_inner")?)?;
    for module in ["cpu", "gpu"] {
        let page = fs::read_to_string(docs.join(module).join("index.html"))?;
        assert!(!page.contains("__consts"), "the page of `{module}` shows the module the macro wrote in it");
    }
    Ok(())
}

/// A kernel's safety contract says that nothing else touches the memory of the module's it
/// names while it runs, with what the functions it calls name, whether it calls them by name
/// or at an address: in a `# Safety` of its own, or after the one its docs have; and for a
/// grid's kernel, while its threads run.
#[test]
fn a_kernels_safety_contract_says_nothing_else_touches_the_memory_it_names() -> Result {
    // The paragraphs of the kernel's `# Safety`, as rustdoc writes them.
    let safety = documented("contract", "cpu", ">Safety</h2>\n")?;
    let runs = "<p>The kernel trusts the pointers it is given: each must be to memory as long as the kernel reads and \
                writes through it. Nothing else touches the module’s memory, <code>RUNS</code>, while it runs.</p>";
    assert_eq!(safety("run")?, [runs]);
    // A call at an address names no function in the code, and the contract names the memory of
    // each it may reach: `run` is the last of the two, and `idle` names none.
    assert_eq!(safety("either")?, [runs]);
    assert_eq!(
        safety("scale")?,
        [
            "<p><code>x</code> points at an integer.</p>",
            "<p>Nothing else touches the module’s memory, <code>RUNS</code> and <code>FACTORS</code>, while it \
             runs.</p>",
        ]
    );
    assert_eq!(
        safety("runs")?,
        ["<p>The kernel trusts the pointers it is given: each must be to memory as long as the kernel’s threads \
             read and write through it, which nothing else touches while they run. Nothing else touches the \
             module’s memory, <code>RUNS</code>, while they run.</p>"]
    );
    Ok(())
}

/// A kernel that is no `unsafe fn` is a function Rust calls without `unsafe`, and its docs have no `# Safety`. Where its
/// code needs CPU features past x86-64's own, it checks that the CPU has them each time it is called, and its docs say
/// so, and that it panics where the CPU has them not; a launcher of one that runs on a grid checks them with the rest
/// of the launch. A crate that forbids `unsafe_code` has such kernels and calls them: the code the macro writes for
/// one is no `unsafe` of the crate's. Three of them run on a grid, and their launchers run them where the launch holds
/// what kernite proved of them, and refuse it where it does not, which the fixture's own test checks.
#[test]
fn a_safe_kernel_checks_its_cpu_features_and_a_crate_that_forbids_unsafe_calls_it() -> Result {
    builds_quietly("safe_kernels")?;
    let printed = runs_quietly(&["test"], "safe_kernels")?;
    assert!(printed.contains("test result: ok. 1 passed"), "fixtures/safe_kernels.rs printed:\n{printed}");
    let docs = documents_quietly("safe_kernels")?.join("cpu");
    let page = |f: &str| fs::read_to_string(docs.join(format!("fn.{f}.html")));
    for f in [
        "twice",
        "first",
        "four_times",
        "sum_of",
        "fill",
        "tile",
        "second",
        "sum",
        "set",
        "add_each",
        "add_floats",
        "put_first",
    ] {
        let page = page(f)?;
        assert!(!page.contains(">Safety</h2>"), "the docs of `{f}` have a `# Safety`");
        assert!(!page.contains("unsafe fn"), "`{f}` is an `unsafe fn` in its docs");
        assert!(!page.contains("target_feature"), "`{f}` is `#[target_feature]` in its docs");
    }
    let said = "The first of the four floats at <code>xs</code>.";
    assert!(page("first")?.contains(said), "the docs of `first` lack `{said}`");
    let said = "Needs the CPU feature <code>avx</code>, past x86-64’s own, which it checks for each time it is called: \
                on a CPU that has it not, it panics.";
    assert!(page("first")?.contains(said), "the docs of `first` lack `{said}`");
    // ADX is past x86-64-v3, and is checked as `avx` is.
    let said = "Needs the CPU feature <code>adx</code>, past x86-64’s own, which it checks for each time it is called";
    assert!(page("sum_of")?.contains(said), "the docs of `sum_of` lack `{said}`");
    let said = "with no kernel run: the CPU has <code>avx</code>, past x86-64’s own, which the kernel’s code needs, the \
                grid runs along x";
    assert!(page("add_floats")?.contains(said), "the docs of `add_floats` lack `{said}`");
    for f in ["twice", "add_each"] {
        let page = page(f)?;
        assert!(!page.contains("Needs the CPU") && !page.contains("the CPU has"), "`{f}` names a feature it needs not");
    }
    Ok(())
}

/// Rust refuses a call of a kernel that is an `unsafe fn` outside an `unsafe` block, whatever features the caller has
/// and the build is configured with. It takes a call of a safe kernel that needs `avx` by any function, one that has
/// it or not, as the kernel checks for it; and a kernel that calls one that needs it needs it too.
#[test]
fn a_kernel_that_needs_a_cpu_feature_is_called_as_any_kernel_is() -> Result {
    let lines: [&str; 2] = [
        "src/lib.rs:43:5: error[E0133]: call to unsafe function `load` is unsafe and requires unsafe block: call \
         to unsafe function",
        "error: could not compile `safe_kernels_refused` (lib) due to 1 previous error",
    ];
    refuses("safe_kernels_refused", &lines)?;
    let flags = "build.rustflags=[\"-C\", \"target-cpu=x86-64-v3\"]";
    refuses_by(&["build", "--config", flags], "safe_kernels_refused", &lines)
}

/// A GPU kernel's launcher says what a launch keeps to, as `Module::launch` does: the kernel's own
/// `# Safety`, or, where it has none, the macros': each pointer is to a buffer or to unified
/// memory of the GPU; from the launch until the kernel is done, the host holds no slice of memory
/// the kernel writes, and no slice it may write of memory the kernel reads. The host may hold atomics of any memory
/// the kernel reaches, and the kernel then reaches each of its elements by the element's size alone, as a race of two
/// sizes is outside PTX's memory model.
#[test]
fn a_gpu_kernels_launcher_says_what_a_launch_keeps_to() -> Result {
    let page = fs::read_to_string(documents_quietly("contract")?.join("gpu/struct.Kernels.html"))?;
    // The paragraphs after the heading of `name`'s `# Safety`, as rustdoc writes them.
    let safety = |name: &str| -> Result<Vec<String>> {
        let (_, method) = page.split_once(&format!("id=\"method.{name}\"")).ok_or("the method is not there")?;
        let (_, docs) = method.split_once(">Safety</h5>\n").ok_or_else(|| format!("`{name}` has no `# Safety`"))?;
        let (docs, _) = docs.split_once("</div>").ok_or("the docs do not end")?;
        Ok(docs.lines().map(String::from).collect())
    };
    let contract = "<p>The kernel trusts the pointers it is given: each must be to a buffer or to unified memory of \
                    the GPU the kernels are loaded on, as long as the kernel reads and writes through it. From the \
                    launch until the kernel is done, the host must hold no slice of memory the kernel writes, and no \
                    slice it may write of memory the kernel reads. The host may hold atomics of any memory the kernel \
                    reaches, and the kernel then reaches each of its elements by the element’s size alone, as a race \
                    of two sizes is outside PTX’s memory model.</p>";
    assert_eq!(safety("one")?, [contract]);
    assert_eq!(safety("two")?, ["<p><code>x</code> points at an integer.</p>"]);
    Ok(())
}

/// A GPU kernel that is no `unsafe fn` has a launcher that Rust calls without `unsafe`: its docs have no `# Safety`,
/// and say that the launch is checked first. A crate that forbids `unsafe_code` has such kernels and launches them: the
/// code the macro writes for one is no `unsafe` of the crate's.
#[test]
fn a_gpu_kernel_that_is_no_unsafe_fn_has_a_safe_launcher_and_a_crate_that_forbids_unsafe_launches_it() -> Result {
    builds_quietly("safe_gpu_kernels")?;
    let page = fs::read_to_string(documents_quietly("safe_gpu_kernels")?.join("gpu/struct.Kernels.html"))?;
    // The launcher's signature and docs, up to the next method.
    let (_, method) = page.split_once("id=\"method.plus\"").ok_or("the method is not there")?;
    let method = method.split_once("id=\"method.").map_or(method, |(before, _)| before);
    assert!(!method.contains("unsafe"), "the launcher is an `unsafe fn`: {method}");
    assert!(!method.contains(">Safety</h5>"), "the launcher's docs have a `# Safety`: {method}");
    let said = "The launch is checked first, and is an error that says what does not hold, with no kernel run";
    assert!(method.contains(said), "the launcher's docs lack `{said}`: {method}");
    Ok(())
}

/// GPU kernels that are no `unsafe fn` and jump, in a crate that forbids `unsafe_code`: a loop whose step is the grid's
/// threads, a thread's dot product of its row, a store only where what the thread loaded says, a gather of rows at the
/// indices the threads load, rows past a split that start from the first again, the first warps of a block that write
/// each of two ways, rows that the lanes of blocks that `mma` parts write, the sums of each warp's floats by shuffles,
/// and of each block's by its first warp past a compare that parts the block by warps, rounds that exchange a block's
/// numbers through its shared memory between barriers, one of which reads all of a block's in a loop, and one that goes
/// round as often as a count that the block's first thread loads and shares, a histogram and a block's sums by atomics,
/// a chain of kernels that each wait for the one before on their own, tiles that bulk copies bring to shared memory,
/// which an mbarrier waits for, round after round, and take from it, tiles that the blocks of a cluster swap through
/// each other's shared memory, and blocks that each ask once to cancel the launch of another, and blocks that do the
/// work of each block whose launch they cancel, round after round. Each is held to a scalar reference bit for bit on
/// the GPU, or to what the hardware promises, and a launch that does not hold what the loops reach is an error.
#[test]
fn safe_gpu_kernels_that_jump_run_as_their_references_say() -> Result {
    let printed = runs_quietly(&["test"], "safe_gpu_loops")?;
    assert!(printed.contains("test result: ok. 23 passed"), "fixtures/safe_gpu_loops.rs printed:\n{printed}");
    Ok(())
}

/// The function's `# Safety` names the CPU features its kernel needs past x86-64's own, which nothing checks for when
/// it runs, as the listing's header does: three, two or one; and, where an instruction faults but at a multiple of its
/// bytes, what the memory it reaches at an address kernite does not check must be a multiple of; a kernel that needs
/// none and names no memory has no `# Safety`. The macros' own says first that the kernel trusts the pointers it is
/// given, and the memory of the module's that it names, if any, and then the features; the one a kernel's docs have is
/// followed by them, with no second heading. A generic kernel's names those of every instance, each once, in the order
/// of their names, and a grid's kernel's launcher's those of the kernel.
#[test]
fn the_functions_safety_contract_names_the_cpu_features_a_kernel_needs() -> Result {
    // What the function's docs say before its `# Safety`, and the paragraphs of the `# Safety`, as rustdoc writes them.
    let all = documented("needs", "kernels", "<div class=\"docblock\">")?;
    let docs = |f: &str| -> Result<Vec<String>> {
        Ok(all(f)?.into_iter().take_while(|line| !line.ends_with(">Safety</h2>")).collect())
    };
    let safety = documented("needs", "kernels", ">Safety</h2>\n")?;
    let trusts = "<p>The kernel trusts the pointers it is given: each must be to memory as long as the kernel reads \
                  and writes through it.</p>";
    let needs =
        |list: &str| format!("<p>Needs the CPU {list}, past x86-64’s own, which nothing checks for when it runs.</p>");
    assert_eq!(docs("bits")?, ["<p>How many bits of <code>x</code> are set, lead and trail, summed.</p>"]);
    assert_eq!(
        safety("bits")?,
        [trusts.to_string(), needs("features <code>bmi1</code>, <code>lzcnt</code> and <code>popcnt</code>")]
    );
    assert_eq!(docs("axpy")?, ["<p><code>y += a * x</code>, eight floats at once.</p>"]);
    assert_eq!(safety("axpy")?, [trusts.to_string(), needs("features <code>avx</code> and <code>fma</code>")]);
    assert_eq!(docs("ones")?, ["<p>How many bits of <code>x</code> are set.</p>"]);
    assert_eq!(safety("ones")?, [trusts.to_string(), needs("feature <code>popcnt</code>")]);
    // After the features, what the memory an instruction that faults elsewhere reaches must be a multiple of: of a
    // pointer, where the address is built on one the kernel takes, with the instructions that reach it so.
    let aligned = |list: &str, said: &[(&str, u32, &str)]| {
        let said: String = said
            .iter()
            .map(|&(pointer, bytes, by)| {
                let of = if pointer.is_empty() { String::new() } else { format!(" of <code>{pointer}</code> that") };
                format!(" The memory{of} {by} must be at a multiple of {bytes} bytes, as x86 faults otherwise.")
            })
            .collect();
        needs(list).replace("</p>", &format!("{said}</p>"))
    };
    let (vmovaps, avx) = ("<code>vmovaps</code> reaches", "feature <code>avx</code>");
    let pair = aligned("feature <code>cmpxchg16b</code>", &[("p", 16, "<code>lock.cmpxchg16b</code> reaches")]);
    assert_eq!(safety("pair")?, [trusts.to_string(), pair]);
    assert_eq!(safety("loaded")?, [trusts.to_string(), aligned(avx, &[("p", 32, vmovaps)])]);
    // Each pointer's multiple once, whatever instructions need it; the index is no pointer.
    let swaps = aligned(
        "features <code>avx</code> and <code>cmpxchg16b</code>",
        &[
            ("p", 16, "<code>vmovaps</code> and <code>vmovdqa</code> reach"),
            ("q", 16, "<code>lock.cmpxchg16b</code> and <code>vmovntdq</code> reach"),
        ],
    );
    assert_eq!(safety("swaps")?, [trusts.to_string(), swaps]);
    // Those of every instance; of an address built on no pointer the kernel takes, a copy of one say, the
    // instruction's.
    let widths = aligned(avx, &[("", 16, vmovaps), ("p", 16, vmovaps), ("p", 32, vmovaps)]);
    assert_eq!(safety("widths")?, [trusts.to_string(), widths]);
    // Those of a function it calls, of no pointer of its own.
    assert_eq!(safety("calling")?, [trusts.to_string(), aligned(avx, &[("", 32, vmovaps)])]);
    // None of memory kernite checks, a slice, a static or the stack.
    assert_eq!(
        safety("kept")?,
        [
            "<p>The kernel trusts the pointers it is given: each must be to memory as long as the kernel reads and \
             writes through it. Nothing else touches the module’s memory, <code>FOUR</code>, while it runs.</p>"
                .to_string(),
            needs(avx),
        ]
    );
    // A kernel whose docs have a `# Safety` has the features after it, and no second heading.
    assert_eq!(
        safety("counted")?,
        ["<p><code>x</code> points at an integer.</p>".to_string(), needs("feature <code>popcnt</code>")]
    );
    // A kernel that names a static of its module has the memory in the paragraph of the pointers it trusts, and the
    // features after it.
    assert_eq!(docs("word_bits")?, ["<p>How many bits of <code>WORD</code> are set.</p>"]);
    assert_eq!(
        safety("word_bits")?,
        [
            "<p>The kernel trusts the pointers it is given: each must be to memory as long as the kernel reads and \
             writes through it. Nothing else touches the module’s memory, <code>WORD</code>, while it runs.</p>"
                .to_string(),
            needs("feature <code>popcnt</code>"),
        ]
    );
    // A kernel that needs none and names no memory has no `# Safety`.
    assert_eq!(docs("next")?, ["<p><code>x</code> and one.</p>"]);
    assert_eq!(docs("pick")?, ["<p>How many zeros lead <code>x</code>, or how many of its bits are set.</p>"]);
    assert_eq!(safety("pick")?, [trusts.to_string(), needs("features <code>lzcnt</code> and <code>popcnt</code>")]);
    assert_eq!(
        docs("count")?,
        ["<p>How many bits of <code>x</code> are set, or how many zeros lead it, when <code>N</code> is 2.</p>"]
    );
    assert_eq!(safety("count")?, [trusts.to_string(), needs("features <code>lzcnt</code> and <code>popcnt</code>")]);
    assert_eq!(
        docs("together")?[0],
        "<p>How many bits are set of the word at <code>x</code>, once every thread of the grid is there.</p>"
    );
    assert_eq!(
        safety("together")?,
        [
            "<p>The kernel trusts the pointers it is given: each must be to memory as long as the kernel’s threads \
             read and write through it, which nothing else touches while they run.</p>"
                .to_string(),
            aligned("features <code>avx</code> and <code>popcnt</code>", &[("x", 16, "<code>vmovdqa</code> reaches")]),
        ]
    );
    Ok(())
}

/// The macros find a kernel's `# Safety` by its heading, and not by its words: docs that name `# Safety` in a sentence
/// or in a block of code have none, so the macros write one of their own, at the end of the docs, for each of the three
/// places that write it: an x86 kernel that names a static of its module, with the pointers it trusts and the memory,
/// the launcher of an x86 kernel on a grid, and the launcher of a GPU kernel that is an `unsafe fn`. Clippy tells of
/// none.
#[test]
fn the_macros_write_a_safety_for_docs_that_name_it_in_a_sentence_or_a_code_block() -> Result {
    let docs = kernel_docs()?;
    let trusts = "The kernel trusts the pointers it is given: each must be to memory as long as the kernel reads and \
                  writes through it. Nothing else touches the module’s memory, WORD, while it runs.";
    assert_eq!(
        docs("cpu", "named")?,
        ["Names WORD; its docs say # Safety in a sentence, and have no such heading.", "h2 Safety", trusts]
    );
    assert_eq!(
        tagged(docs("cpu", "fenced")?),
        [
            "Names WORD; its docs have # Safety in a code block alone, and no such heading.",
            "# Safety",
            "h2 Safety",
            "TRUST"
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "joined")?),
        [
            "A kernel on a grid whose docs say # Safety in a sentence, and have no such heading.",
            "PLACED",
            "h2 Safety",
            "TRUST"
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "idle")?),
        ["A GPU kernel whose docs say # Safety in a sentence, and have no such heading.", "h5 Safety", "TRUST"]
    );
    if clippy_here() {
        let (done, said) = cargo(&["clippy"], "docs_headings")?;
        assert!(done && said.is_empty(), "fixtures/docs_headings.rs: Clippy {done}, and said:\n{}", said.join("\n"));
    }
    Ok(())
}

/// The macros take the docs of a kernel for having a `# Safety` as Clippy does, in each form that Markdown has for a
/// heading of the word Safety alone, as rustdoc reads it: where they do, what they write of the module's memory is a
/// paragraph of it, and the docs' last, as their `# Safety` ends them; and where they do not, they write one of their
/// own, which says that the kernel trusts the pointers it is given, in a paragraph of the page. A heading may be in a
/// block quote or a list item, a numbered one too, after a line that begins with `<` and is no block of HTML, and after
/// a code block that its container's end closes. The words in a sentence are no heading, nor is a title that says more,
/// `#`s too many or glued, a line of a code block, fenced, indented or left open, or of a block of HTML, to its end
/// mark or to a blank line; nor is a line of `=` or `-` that begins a block quote, a list item or a break, or that not
/// all of the containers of the paragraph above it go on, an underline of it. A heading is one after the indent that
/// all the lines of the docs share, six spaces say: rustdoc takes off that much of them, and of the lines the macros
/// add, which have it too. Each rule that says where a block begins or ends has a kernel, as the fixture's docs list
/// them: the macros close a code block that the docs leave open at the top level, and none in a container, so that
/// their own paragraphs are no lines of it. Clippy tells of no kernel of them, as it would of one whose docs the macros
/// took for having a `# Safety` that Clippy takes for none; but it takes a title of two lines for one that has the word
/// on one, and the macros do not, so they write a `# Safety` of their own too.
#[test]
fn the_macros_take_docs_for_having_a_safety_as_clippy_does() -> Result {
    // The kernels of the fixture whose docs the macros take for having a `# Safety`, and those whose docs they take for
    // having none. Clippy takes the same of all but `two_line_title` and `lazy_title`, whose title has the word on one
    // of two lines: the macros write a `# Safety` of their own there as well.
    let has = "atx1 atx2 atx6 closed spaced tab indent3 upper emph strong setext1 setext2 quote list after_fence \
               attr_newlines block autolink inline_tag lone_tag comment_line pre_line ordered item_text \
               backtick_info quote_fence item_fence fence_spaces after_indented after_lazy ordered_after_text \
               underline_spaces tab_item_title closing_spaces hash_feed feed_before_hash lone_tag_no_break \
               attribute_no_break value_tab values_glued value_empty hr_feed item_feed_fence empty_item_gap \
               item_four_spaces nine_digits tab_after_marker two_ticks feed_indent no_break_line attribute_between \
               no_break_last shared_indent";
    let lacks = "lower code_span more bang hash_glued nospace seven fenced tilde rust_fence long_fence unclosed \
                 indented sentence html html_block comment_gap pre_gap pre_open comment_open quote_under \
                 break_under lazy_quote lazy_item ordered_fence tab_fence fence_quote_line quote_open item_open \
                 fence_text two_line_title lazy_title nested_lazy ordered_two item_code underline_four \
                 lone_tag_space lone_tag_quoted lone_tag_value spaces_after_empty_item bullet_after_quote_text \
                 spaced_break_open dashes_item_open bullet_after_text_open empty_item_open empty_item_short_open \
                 code_item_open code_item_short_open comment_after_text declaration_after_text div_after_text \
                 tab_item_open fence_no_break fence_tab fence_feed item_no_break underline_no_break closing_no_break \
                 closing_tab lone_tag_spaces space_before_eq div_unended pre_tabulation feed_before_tag \
                 empty_item_feed bare_plus ten_digits tab_after_ten feed_in_fence macro_text";
    let dir = documents_quietly("safety_headings")?.join("cpu");
    let page = |name: &str| fs::read_to_string(dir.join(format!("fn.{name}.html")));
    // The sentence on the memory, as a paragraph of the page, and no line of a block of code or of HTML.
    let memory = "<p>Nothing else touches the module’s memory";
    for name in has.split(' ') {
        let page = page(name)?;
        assert!(
            !page.contains("The kernel trusts the pointers"),
            "`{name}`: the macros wrote a `# Safety` of their own"
        );
        assert_eq!(
            page.matches(memory).count(),
            1,
            "`{name}`: the macros did not add the memory to its `# Safety` once, as a paragraph"
        );
        // It is the docs' last paragraph, as each kernel's `# Safety` is the docs' last section.
        let (_, after) = page.split_once(memory).unwrap_or_default();
        let (after, _) = after.split_once("</details>").unwrap_or_default();
        assert!(!after.contains("<p>"), "`{name}`: a paragraph of the docs comes after the memory");
    }
    for name in lacks.split(' ') {
        // The paragraph is a paragraph of the page, and no line of a block of code that the docs leave open.
        let page = page(name)?;
        assert!(
            page.contains("<p>The kernel trusts the pointers"),
            "`{name}`: the macros took its docs for having one"
        );
    }
    let pages = fs::read_dir(&dir)?
        .filter(|file| file.as_ref().is_ok_and(|f| f.file_name().to_string_lossy().starts_with("fn.")))
        .count();
    assert_eq!(pages, has.split(' ').count() + lacks.split(' ').count(), "the fixture has a kernel not named here");
    if clippy_here() {
        let (done, said) = cargo(&["clippy"], "safety_headings")?;
        assert!(done && said.is_empty(), "fixtures/safety_headings.rs: Clippy {done}, and said:\n{}", said.join("\n"));
    }
    Ok(())
}

/// What the macros add to the docs' `# Safety`, the sentence on the module's memory and the CPU features, is its last
/// paragraphs, before the next heading of its level or higher: after a heading of a lower level that it holds, and
/// before the `# Examples` that follows it, as the Rust API guidelines have the sections. It is so where the docs are
/// one `#[doc]`, and in the launcher of an x86 kernel on a grid, whose paragraph on the grid is before the `# Safety`.
/// It is a paragraph of its own, so an `Examples` right after a block of code, with a line of `=` under it or in a list
/// that begins at 2, is still a heading; and it ends no list item, so where two `# Safety` are in one, it comes after
/// the item.
#[test]
fn what_the_macros_add_to_a_safety_is_its_last_paragraphs() -> Result {
    let docs = kernel_docs()?;
    let reads = "The kernel reads nothing.";
    assert_eq!(
        tagged(docs("cpu", "ordered")?),
        [
            "Names WORD and needs popcnt, with a # Safety and an # Examples after it.",
            "h2 Safety",
            reads,
            "MEM",
            "CPU",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "nested")?),
        [
            "Names WORD, with a ## Safety that has a ### Why of its own, and an ## Examples after it.",
            "h3 Safety",
            reads,
            "h4 Why",
            "It only writes.",
            "MEM",
            "h3 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "setext_one")?),
        [
            "Names WORD, with a Safety underlined by =, and an # Examples after it.",
            "h2 Safety",
            reads,
            "MEM",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "setext_two")?),
        [
            "Names WORD, with a Safety underlined by -, a ### Why in it, and an ## Examples after it.",
            "h3 Safety",
            reads,
            "h4 Why",
            "It only writes.",
            "MEM",
            "h3 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "one_doc")?),
        ["Names WORD, with its docs in one #[doc].", "h2 Safety", reads, "MEM", "h2 Examples", "Call it once.",]
    );
    assert_eq!(
        tagged(docs("cpu", "titled_after_code")?),
        [
            "Names WORD; its # Safety ends in code, and an Examples with a line of = under it follows.",
            "h2 Safety",
            reads,
            "Nothing else.",
            "MEM",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "listed_after_code")?),
        [
            "Names WORD; its # Safety ends in code, and a list that begins at 2, with an # Examples in it, follows.",
            "h2 Safety",
            reads,
            "Nothing else.",
            "MEM",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "titled_after_code_together")?),
        [
            "A kernel on a grid that names WORD; its # Safety ends in code, and a title with = under it follows.",
            "PLACED",
            "h2 Safety",
            reads,
            "Nothing else.",
            "MEM",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "twice")?),
        ["Names WORD, with two # Safety in one list item.", "h2 Safety", "h2 Safety", reads, "MEM"]
    );
    assert_eq!(
        tagged(docs("cpu", "ordered_together")?),
        [
            "A kernel on a grid that names WORD and needs popcnt, with a # Safety and an # Examples after it.",
            "PLACED",
            "h2 Safety",
            reads,
            "MEM",
            "CPU",
            "h2 Examples",
            "Run it on two threads.",
        ]
    );
    Ok(())
}

/// What the macros add to the docs has the indent that the docs' lines share, as rustdoc counts it, a space and a tab
/// alike, so that rustdoc takes off as much of the docs as it would without those lines. Block docs whose lines have
/// the eight spaces of the module's code keep their paragraphs, headings and code in each place that adds lines: an
/// x86 kernel that names a static, an x86 kernel on a grid and the launcher of a GPU kernel. So do docs whose lines
/// have two tabs, docs whose first line has more indent than the rest, docs with a block of code in their `# Safety`,
/// and docs whose last block of code is open.
#[test]
fn what_the_macros_add_to_the_docs_has_the_indent_that_their_lines_share() -> Result {
    let docs = kernel_docs()?;
    let reads = "The kernel reads nothing.";
    assert_eq!(
        tagged(docs("cpu", "indented")?),
        [
            "Names WORD and needs popcnt, in block docs indented as code, with a # Safety and an # Examples.",
            "h2 Safety",
            reads,
            "MEM",
            "CPU",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "indented_own")?),
        [
            "Names WORD and needs popcnt, in block docs indented as code, with an # Examples alone.",
            "h2 Examples",
            "Call it once.",
            "h2 Safety",
            "TRUST",
            "CPU",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "indented_open")?),
        ["Names WORD, in block docs that leave a block of code open.", "code", "h2 Safety", "TRUST"]
    );
    assert_eq!(
        tagged(docs("cpu", "indented_deeper")?),
        [
            "Names WORD, in block docs indented as code, with a block of code in its # Safety.",
            "h2 Safety",
            "The kernel reads nothing, as this code does:",
            "let n = WORD;",
            "MEM",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "indented_first")?),
        [
            "let n = WORD;",
            "Names WORD, in block docs whose first line has four spaces more than the others, so it is code.",
            "h2 Safety",
            reads,
            "MEM",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "tabbed")?),
        [
            "Names WORD, in docs whose lines have two tabs, with a # Safety and an # Examples after it.",
            "h2 Safety",
            reads,
            "MEM",
            "h2 Examples",
            "Call it once.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "indented_together")?),
        [
            "A kernel on a grid that names WORD, in block docs indented as code, with a # Safety and an # Examples.",
            "PLACED",
            "h2 Safety",
            reads,
            "MEM",
            "CPU",
            "h2 Examples",
            "Run it on two threads.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "indented_together_own")?),
        [
            "A kernel on a grid that names WORD, in block docs indented as code, with an # Examples alone.",
            "PLACED",
            "h2 Examples",
            "Run it on two threads.",
            "h2 Safety",
            "TRUST",
            "CPU",
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "indented")?),
        [
            "A cooperative GPU kernel, in block docs indented as code, that end with an example.",
            "GRID",
            "h5 Examples",
            "Launch it on one block.",
            "h5 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "indented_safe")?),
        [
            "A GPU kernel that is no unsafe fn, in block docs indented as code, that end with an example.",
            "CHECKED",
            "h5 Examples",
            "Launch it on one block.",
        ]
    );
    Ok(())
}

/// A paragraph of the macros' own that is no part of a `# Safety`, the grid an x86 kernel runs on and the launch of a
/// safe GPU kernel that is checked first, comes at the end of the docs' text before their first
/// heading, so that no heading of the user's has it: before an `# Examples` that is the docs' first heading, or the
/// first thing in them, and after a block of code that has a line of `#` in it. It has a blank line after it, so a
/// title with a line of `=` under it, the first thing in the docs, is still the title; and where the first heading is
/// in a list item or a block quote, it comes before that block, which it would end, and after a block quote of code
/// before it. The macros' own `# Safety` comes at the end of the docs.
#[test]
fn a_paragraph_of_the_macros_own_comes_before_the_first_heading_of_the_docs() -> Result {
    let docs = kernel_docs()?;
    assert_eq!(
        tagged(docs("cpu", "placed")?),
        [
            "A kernel that reads where it is, whose docs end with an example.",
            "PLACED",
            "h2 Examples",
            "Run it on two blocks.",
            "h2 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "gathered")?),
        [
            "A kernel on a grid whose docs end with an example.",
            "PLACED",
            "h2 Examples",
            "Run it on two threads.",
            "h2 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "headed")?),
        ["PLACED", "h2 Examples", "A kernel on a grid whose docs begin with a heading.", "h2 Safety", "TRUST"]
    );
    assert_eq!(
        tagged(docs("cpu", "titled")?),
        [
            "PLACED",
            "h2 Examples",
            "A kernel on a grid whose docs begin with a title that has a line of = under it.",
            "h2 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "listed")?),
        [
            "A kernel on a grid that names WORD, whose first heading is a # Safety in a list item.",
            "PLACED",
            "Item",
            "h2 Safety",
            "The kernel reads nothing.",
            "MEM",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "listed_title")?),
        [
            "A kernel on a grid whose first heading is a title with a line of = in a list item.",
            "PLACED",
            "Item",
            "h2 Title",
            "h2 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "quoted")?),
        [
            "A kernel on a grid whose first heading is a # Safety in a block quote.",
            "PLACED",
            "Quoted.",
            "h2 Safety",
            "The kernel reads nothing.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "quoted_code")?),
        [
            "A kernel on a grid whose first heading is a # Safety in a block quote, after a block quote of code.",
            "code",
            "PLACED",
            "h2 Safety",
            "The kernel reads nothing.",
        ]
    );
    assert_eq!(
        tagged(docs("cpu", "blocked")?),
        [
            "A kernel on a grid whose docs have a line of # in a code block before their first heading.",
            "# Not a heading",
            "PLACED",
            "h2 Examples",
            "Run it on two threads.",
            "h2 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "spread")?),
        [
            "A cooperative GPU kernel whose docs end with an example.",
            "GRID",
            "h5 Examples",
            "Launch it on one block.",
            "h5 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "titled")?),
        [
            "GRID",
            "h5 Launching",
            "A cooperative GPU kernel whose docs begin with a title that has a line of = under it.",
            "h5 Safety",
            "TRUST",
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "titled_safe")?),
        [
            "CHECKED",
            "h5 Launching",
            "A GPU kernel that is no unsafe fn, whose docs begin with a title that has a line of = under it.",
        ]
    );
    assert_eq!(
        tagged(docs("gpu", "rest")?),
        [
            "A GPU kernel that is no unsafe fn, whose docs end with an example.",
            "CHECKED",
            "h5 Examples",
            "Launch it on one block.",
        ]
    );
    Ok(())
}

/// The module's `LISTINGS` holds each x86 kernel's listing by its name, and an instance's by
/// its name and arguments, as `plus::<2>`, and a note that breaks lines shows them as spaces. A note and an ABI of
/// escapes, `\x41`, `\u{e9}` and `"sysv\x364"`, are what the escapes stand for. The fixture asserts each, name and
/// listing, as it builds.
#[test]
fn listings_holds_each_kernels_listing_by_its_name() -> Result {
    builds_quietly("listings")?;
    Ok(())
}

/// A NUL in a note is refused at the string, in a module of GPU kernels and in a module of x86 kernels, written by an
/// escape or as the character, in a plain string and in a raw one, as `ptx_str` and `x86_str` refuse it: the module's
/// path is not written in its place. Another control character is no trouble. The fixture has the NUL as `<NUL>`, which
/// the test writes as a NUL before Cargo builds it, for git takes a file with a NUL in it for a binary.
#[test]
fn a_nul_in_a_note_is_refused_at_the_string_in_a_module_of_either_machine() -> Result {
    let dir = written("nul_note")?;
    let lib = dir.join("src/lib.rs");
    fs::write(&lib, fs::read_to_string(&lib)?.replace("<NUL>", "\0"))?;
    let (built, said) = cargo_in(&["build"], &dir)?;
    assert!(!built, "Cargo built it");
    let message = "a NUL is not allowed in a note, on any machine: `ptxas` reads it as the end of the module";
    let mut want: Vec<String> = [9, 13, 17, 21, 25, 37, 41, 45, 49, 53]
        .iter()
        .map(|line| format!("src/lib.rs:{line}:14: error: {message}"))
        .collect();
    want.push("error: could not compile `nul_note` (lib) due to 10 previous errors".into());
    assert_eq!(said, want, "Cargo said:\n{}", said.join("\n"));
    Ok(())
}

/// `LISTINGS` holds the listings of the kernels `cfg` keeps, one for each instance of a kernel that
/// has them, and none of a kernel that `cfg` leaves out, by a `cfg` or by a `cfg_attr(..)`. The
/// fixture asserts, as it builds, which listings the module has with its feature and without it.
#[test]
fn listings_holds_what_cfg_keeps() -> Result {
    let dir = written("configured_listings")?;
    builds_quietly_in(&["build"], "configured_listings", &dir)?;
    builds_quietly_in(&["build", "--features", "more"], "configured_listings", &dir)?;
    Ok(())
}

/// A module of x86 kernels has `LISTINGS` whether its kernels compile or not, so Rust says nothing of the code that
/// names it, a glob's included: kernite's errors are the only ones. It holds the listing of each kernel that compiles
/// and `cfg` keeps, and of no other, and nothing where no kernel compiles. A module of GPU kernels alone has none,
/// so a glob of it beside one of a module with a `LISTINGS` of its own is not ambiguous. The fixture's consts assert
/// what each holds, which Rust evaluates beside kernite's errors.
#[test]
fn a_module_of_x86_kernels_has_listings_whether_its_kernels_compile_or_not() -> Result {
    refuses(
        "listings_uncompiled",
        &[
            "src/lib.rs:15:16: error: `nope` is not defined",
            "src/lib.rs:29:16: error: `nope` is not defined",
            "error: could not compile `listings_uncompiled` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

#[test]
fn a_kernel_that_does_not_compile_leaves_a_stub() -> Result {
    // Rust calls each stub, and a kernel calls two, and none of these calls is an error.
    refuses(
        "stubs",
        &[
            "src/lib.rs:8:13: error: `y` is not defined",
            "src/lib.rs:13:13: error: in `tile::<1>`: `y` is not defined",
            "src/lib.rs:13:13: error: in `tile::<2>`: `y` is not defined",
            "src/lib.rs:18:18: error: `y` is not defined",
            "src/lib.rs:32:28: error: `y` is not defined",
            "src/lib.rs:37:28: error: `y` is not defined",
            "error: could not compile `stubs` (lib) due to 6 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of GPU kernels holds what `cfg` keeps: a static, a function that kernels call or a kernel
/// that `cfg` leaves out is neither in its `PTX` nor among the names `Kernels::load` asks the driver
/// for, and what comes after it is where it was. Its `.version` and `.target` are the oldest that have
/// every instruction of the kernels and functions `cfg` keeps, though the kernel that calls a function
/// is left out. The fixture's tests run with each of its features and without; they assert which of the
/// module is in `PTX` and, on a machine with a GPU, load it and launch each kernel that is there.
#[test]
fn a_gpu_module_holds_what_cfg_keeps() -> Result {
    for features in ["", "more", "new", "more,new"] {
        let command = ["test", "--features", features];
        let printed = runs_quietly(&command, "configured_ptx")?;
        assert!(
            printed.contains("test result: ok. 5 passed"),
            "fixtures/configured_ptx.rs: {command:?} printed:\n{printed}"
        );
    }
    Ok(())
}

/// The room of a module's statics is that of the statics `cfg` keeps. The fixture has two tables of
/// constant memory that do not fit together, of which `cfg` keeps one; it builds under `deny(warnings)` without a word,
/// with the feature `new` and without, and its tests assert which table the module has and, on a machine with a GPU,
/// load it and read the table that is there.
#[test]
fn the_room_of_a_gpu_module_counts_the_statics_cfg_keeps() -> Result {
    for features in ["", "new"] {
        let command = ["test", "--features", features];
        let printed = runs_quietly(&command, "room")?;
        assert!(printed.contains("test result: ok. 2 passed"), "fixtures/room.rs: {command:?} printed:\n{printed}");
    }
    Ok(())
}

/// A static that does not fit beside those before it that `cfg` keeps is refused at its type, in the words
/// it has with no `cfg`; one that `cfg` leaves out takes no room, nor does one that is refused, so a
/// small table after it fits. Without the feature `new` the fixture's `plain` is refused alone, at its
/// second table; with it, so is `kept`, at its second table. `either` is not, whichever `cfg` leaves out,
/// `cfg_attr(..)` too. `slot` is refused at its static of global memory that the module has no room for, whose address
/// takes 8 bytes of constant memory, where its table leaves 7.
#[test]
fn a_static_with_no_room_beside_those_cfg_keeps_is_refused_at_its_type() -> Result {
    let constant = "this makes the module's constant memory 96000 bytes, and a module has 64 KB";
    let slot = "this makes the module's constant memory 65544 bytes, and a module has 64 KB";
    refuses(
        "room_refused",
        &[
            &format!("src/lib.rs:11:19: error: {constant}"),
            &format!("src/lib.rs:39:21: error: {slot}"),
            "error: could not compile `room_refused` (lib) due to 2 previous errors",
        ],
    )?;
    refuses_by(
        &["build", "--features", "new"],
        "room_refused",
        &[
            &format!("src/lib.rs:11:19: error: {constant}"),
            &format!("src/lib.rs:21:19: error: {constant}"),
            &format!("src/lib.rs:39:21: error: {slot}"),
            "error: could not compile `room_refused` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// A static of global memory that a module has no room for is outside it. The fixture has one of 6 GB, whose kernels
/// write and read its first byte and its last, and one beside a static that `cfg` leaves out; its tests assert how the
/// modules declare them and, on a machine with a GPU, load the first: where the GPU has the memory the kernels read
/// what they wrote, and where it has not the load is an error that names the static and its bytes.
#[test]
fn a_static_a_gpu_module_has_no_room_for_is_outside_it() -> Result {
    let printed = runs_quietly(&["test"], "outside")?;
    assert!(printed.contains("test result: ok. 3 passed"), "fixtures/outside.rs printed:\n{printed}");
    Ok(())
}

/// A kernel, a helper or a static that `cfg` leaves out says nothing of what is wrong with it, as
/// Rust says nothing of a function it leaves out: the crate builds without a word, under
/// `deny(warnings)`, and with the feature that keeps them each error is said where it is, in its
/// words, as for any kernel. The fixture leaves them out by `cfg`, by a `cfg` written raw, by a
/// `cfg_attr(..)` and by one in another, and by two `cfg`s, the second of which never holds. It
/// ends with consts under the feature that a kernel, a function and the length of a static read,
/// each under it too; with one that a helper reads, which has no `cfg`, for the kernel that calls
/// it, which has; and with a const a module of consts gives that only a kernel under it reads. Rust
/// never sees a kernel read them, so kernite names each under the `cfg` of the item that reads it,
/// a helper's under its caller's, and says nothing of it where that item is not, nor, with the
/// feature, any error of its own.
#[test]
fn what_cfg_leaves_out_says_nothing() -> Result {
    builds_quietly("configured")?;
    refuses_by(
        &["build", "--features", "cpu"],
        "configured",
        &[
            // The x86 kernels: `narrow`, `undefined`, `unknown`, `abi`, `safe`, each instance of `tile`,
            // `plain`, `together`, `taken`, the helper `help`, the static `EMPTY`, `conditional` and `nested`; and
            // nothing of `never`, which two `cfg`s leave out whatever the feature says.
            "src/lib.rs:17:45: error: SysV leaves the high bits of a `u32` as they were; take a usize or a u64",
            "src/lib.rs:28:23: error: `y` is not defined",
            "src/lib.rs:34:9: error: x86 has no instruction `frobnicate` that kernite knows",
            "src/lib.rs:39:23: error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \
             \"ptx-kernel\"` ones, for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \
             \"C\"` is none of these",
            &format!("src/lib.rs:45:36: error: {}", takes_pointer("*mut u64")),
            "src/lib.rs:53:13: error: in `tile::<1>`: `y` is not defined",
            "src/lib.rs:53:13: error: in `tile::<2>`: `y` is not defined",
            "src/lib.rs:58:7: error: `plain` takes no compile-time arguments, so it is compiled once, with no \
             `#[instances(..)]`",
            "src/lib.rs:67:23: error: `y` is not defined",
            "src/lib.rs:74:47: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:82:9: error: a kernel has no `while`: loops are labels and jumps, and `for` is unrolled",
            "src/lib.rs:87:23: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:92:23: error: `y` is not defined",
            "src/lib.rs:98:23: error: `y` is not defined",
            // The GPU kernels in the same order, the function `func` among them; then the compile-time arguments
            // of `taken` and `counted` named as a parameter of a launcher, which the module says after the rest.
            "src/lib.rs:119:28: error: `y` is not defined",
            "src/lib.rs:125:20: error: PTX has no instruction `frobnicate` that kernite knows",
            &format!("src/lib.rs:131:13: error: {BARRIER}"),
            "src/lib.rs:138:28: error: in `tile::<1>`: `y` is not defined",
            "src/lib.rs:138:28: error: in `tile::<2>`: `y` is not defined",
            "src/lib.rs:143:7: error: `plain` takes no compile-time arguments, so it is compiled once, with no \
             `#[instances(..)]`",
            "src/lib.rs:152:28: error: `y` is not defined",
            "src/lib.rs:176:28: error: `y` is not defined",
            "src/lib.rs:181:23: error: `global<[u32; 0]>` holds nothing",
            "src/lib.rs:186:28: error: `y` is not defined",
            "src/lib.rs:159:51: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:169:53: error: `__kernite_threads` names a parameter of `counted_blocks` as well",
            // A cooperative kernel whose method `k_blocks` has the name of a kernel of the module.
            "src/lib.rs:195:7: error: `#[cooperative]` gives `Kernels` a method `k_blocks`, which says how many \
             blocks a grid of `k` has at most, and a kernel or a static of the module is named `k_blocks` as well",
            "error: could not compile `configured` (lib) due to 27 previous errors",
        ],
    )?;
    Ok(())
}

/// What rests on all of a module's items together is said as it is for a module that has no `cfg`,
/// and so is an item kernite cannot read, the head of a function, which rests on no other: kernite
/// reads every item before it knows which `cfg` holds, as Rust parses every item before it does.
/// Each case in the fixture has a function that `cfg` leaves out.
#[test]
fn what_rests_on_all_the_items_is_said_whatever_cfg_leaves_out() -> Result {
    // The modules in order: `head`, `twice` and `blocks`.
    refuses(
        "configured_module",
        &[
            "src/lib.rs:9:43: error: a function's generics are values, as in `<const N: usize>`",
            "src/lib.rs:23:35: error: `k` names another function of the module as well",
            "src/lib.rs:31:7: error: `#[cooperative]` gives `Kernels` a method `k_blocks`, which says how many \
             blocks a grid of `k` has at most, and a kernel or a static of the module is named `k_blocks` as well",
            "error: could not compile `configured_module` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// A const `cfg` keeps that only what `cfg` leaves out reads is unused to Rust, which says so, as it
/// does of a const that nothing reads; with the kernel there it is used, and Rust says nothing.
#[test]
fn rust_finds_a_const_unused_that_only_what_cfg_leaves_out_reads() -> Result {
    let (built, said) = cargo(&["build"], "configured_unused")?;
    assert!(built, "fixtures/configured_unused.rs did not build");
    assert_eq!(said, ["src/lib.rs:6:11: warning: constant `N` is never used"]);
    builds_quietly_in(&["build", "--features", "cpu"], "configured_unused", &written("configured_unused")?)?;
    Ok(())
}

/// A kernel that `cfg` keeps names only what `cfg` keeps: where it names an item `cfg` leaves out, the name
/// is an error, said at the name, as Rust says it of a function it keeps that names one it leaves out. Rust
/// says it, "cannot find value", of what is Rust's own: a const, a static of the process's and an x86
/// kernel that takes no compile-time arguments, named in a kernel's body, in its `#[instances(..)]`, in its
/// directives and in the type or the value of a static; a const whose definition names one is Rust's alone,
/// and Rust says it once, there. kernite says it of what is not Rust's: a helper, an instance of an x86
/// kernel, an `extern "ptx-func"` function and a static of the GPU's. Each place a name is written is said
/// once, in a kernel of instances too. What a helper names is its caller's, as it is for a helper a helper
/// calls, and is said where `cfg` keeps the helper as well: a kept kernel that calls a helper `cfg` leaves
/// out is told of the helper alone, whatever the helper names, and one that calls a helper at two places,
/// one in a helper `cfg` leaves out, is told of what the helper names, once. A helper that calls itself, or
/// two that call each other, as long as a value known now says, are followed once: what they name is said
/// once for each place, however often the kernel runs them. A kept kernel that calls a pair `cfg` leaves
/// out is told of the helper it calls alone, and so is one that reaches a pair only through a helper `cfg`
/// leaves out, though the pair names a const `cfg` leaves out with that helper. Rust says nothing of a name it
/// cannot find in a module where kernite says an error, as each error is an item of the module. So Rust says
/// none of the names in the fixture's modules that have kernite's errors. The fixture's modules are, in order,
/// the x86 kernels Rust has names for, those it has none for, those that call helpers, the GPU's kernels, two
/// of which nothing is said: one whose kernels `cfg` leaves out with what they name, or keeps only where it
/// keeps that, and one that the features keep as they keep what it names; and the helpers that loop: one that
/// calls itself, a pair, a pair `cfg` leaves out, and a pair that only a helper `cfg` leaves out calls. Last
/// are three where kernite says no error. In the first two, Rust says the names in a helper and in one that
/// loops, on x86, and in the type of a static, a function, a helper, a kernel and a directive, on a GPU. Of the
/// third, nothing is said without `big`, with which the next test builds.
#[test]
fn a_kernel_that_cfg_keeps_is_told_at_each_name_that_cfg_leaves_out() -> Result {
    refuses(
        "configured_names",
        &[
            // kernite's, an item at a time, in the order of the source, and the places of an item likewise.
            &left_out("106:9", "seven", "calls_helper"),
            &left_out("95:9", "inner", "calls_through"),
            &left_out("116:17", "tile", "calls_instance"),
            &left_out("122:9", "seven", "calls_helper_of_instances"),
            &left_out("123:9", "seven", "calls_helper_of_instances"),
            &left_out("171:9", "left_out", "calls_left_out"),
            &left_out("175:9", "calls_twice", "calls_both_ways"),
            &left_out("205:17", "nine", "via"),
            &left_out("224:9", "left_out", "calls_left_out"),
            &left_out("229:21", "COUNT", "reads_static"),
            &left_out("235:17", "nine", "calls_function"),
            &left_out("242:17", "nine", "calls_function_of_instances"),
            &left_out("383:9", "tick", "calls_left_out_pair"),
            &left_out("411:9", "entry", "calls_entry"),
            // Rust's, a module at a time, in the order it reads what the macro writes: the items first, a
            // const's definition and the type and value of a static, then the names its kernels say, in
            // the order of the source. Only the modules where kernite says no error have them.
            &no_value("30:24", "SIZE"),
            &no_value("32:37", "LEN"),
            &no_value("34:37", "SIZE"),
            &no_value("44:23", "SIZE"),
            &no_value("53:22", "COUNT"),
            &no_value("59:17", "eight"),
            &no_value("63:17", "LIST"),
            &no_value("71:22", "COUNT"),
            &no_value("72:16", "SIZE"),
            &no_value("73:16", "SIZE"),
            &no_value("426:23", "FOUR"),
            &no_value("430:23", "STEP"),
            &no_value("455:37", "LEN"),
            &no_value("460:23", "SIZE"),
            &no_value("471:28", "SIZE"),
            &no_value("466:20", "SIZE"),
            &no_value("484:15", "SIZE"),
            "error: could not compile `configured_names` (lib) due to 31 previous errors",
        ],
    )?;
    Ok(())
}

/// What is told is judged by the conditions of both, the kernel's and the item's. With `big`, an item that
/// `big` and `wide` keep, and a helper under `cfg_attr(big, cfg(wide))`, are gone where `big` holds alone,
/// and the kernels that name them are told there, a kernel that `big` keeps and one that is always kept;
/// not where neither holds, nor where both do. Rust says the const's name, `WIDE`, in the last module, where
/// kernite says no error.
#[test]
fn a_name_is_told_where_the_kernel_is_kept_and_the_item_is_not() -> Result {
    refuses_by(
        &["build", "--features", "big"],
        "configured_names",
        &[
            &left_out("320:9", "six", "calls_six"),
            &left_out("324:9", "five", "calls_five"),
            &no_value("499:23", "WIDE"),
            "error: could not compile `configured_names` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// What `cfg` keeps of what the kernels name builds without a word, under `deny(warnings)`, and the x86
/// kernels run as they did: each writes through its pointer what it names, as the test the fixture holds
/// finds.
#[test]
fn what_cfg_keeps_of_what_a_kernel_names_builds_and_runs() -> Result {
    let printed = runs_quietly(&["test", "--features", "big,wide"], "configured_names")?;
    assert!(printed.contains("1 passed"), "fixtures/configured_names.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// A kernel of compile-time arguments and one on a grid that a feature leaves out with what they name, a static and an
/// x86 kernel, say nothing without it. With it, they build without a word, and run.
#[test]
fn kernels_of_instances_and_cooperative_ones_that_a_feature_leaves_out_say_nothing() -> Result {
    builds_quietly("configured_hidden")?;
    let printed = runs_quietly(&["test", "--features", "big"], "configured_hidden")?;
    assert!(printed.contains("1 passed"), "fixtures/configured_hidden.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// A static of more than 1 GiB is the linker's, so the crate builds as quickly as one with a small static, and under
/// `deny(warnings)` it says nothing, nor does rustdoc. To Rust it is a reference to the linker's memory, which takes
/// `#[used]` as a static in reach does. A kernel loads its address from the reference, and indexes it; the host reads
/// back each byte it wrote, the first and the last of 3 GiB, and the last of one of 2147483647 bytes, which as a static
/// of Rust's fails to link. The statics keep their visibility and their names, a raw one as well, and one that `cfg`
/// leaves out is not defined. A static of one byte is the linker's too, past reach beside one of 1 GiB that `cfg`
/// leaves out, which counts all the same, and the host reads back what a kernel wrote to it.
#[test]
fn a_static_past_rips_reach_is_the_linkers_and_a_kernel_reaches_it_by_its_address() -> Result {
    let printed = runs_quietly(&["test"], "far")?;
    assert!(printed.contains("2 passed"), "fixtures/far.rs ran its tests, and printed:\n{printed}");
    documents_quietly("far")?;
    Ok(())
}

/// A static of 1 GiB, the most that is in reach of `rip`, is Rust's own, and builds without a word: the linker takes
/// it, and a kernel names its last byte at a displacement, which the host reads back. A second of 1 GiB after it in the
/// module is past reach beside it, so it is the linker's, and the host reads back what a kernel wrote to it by its
/// address.
#[test]
fn a_static_of_a_gibibyte_is_in_reach_of_rip_and_the_linker_takes_it() -> Result {
    let printed = runs_quietly(&["test"], "near")?;
    assert!(printed.contains("2 passed"), "fixtures/near.rs ran its tests, and printed:\n{printed}");
    Ok(())
}

/// A kernel that names a static past `rip`'s reach at a displacement is kernite's error at the operand, which says to
/// take its address, and not the linker's, where the static is far for one before it that `cfg` leaves out; a kernel
/// that takes its address is no error.
#[test]
fn a_kernel_that_names_a_static_past_rips_reach_beside_others_at_a_displacement_is_refused() -> Result {
    let said = |place: &str| {
        format!(
            "src/lib.rs:{place}: error: x86 reaches memory of the module's past `rip`'s reach by its address, not at \
             a displacement from `rip`: `lea(p, [B])` puts the address of `B` in `p`, and `[p]` is what it holds"
        )
    };
    let lines = [
        said("16:17"),
        "error: could not compile `statics_together_refused` (lib) due to 1 previous error".to_string(),
    ];
    refuses("statics_together_refused", &lines.each_ref().map(String::as_str))?;
    Ok(())
}

/// A crate of the `dylib` kind with a static in reach of `rip` and one past it links, and a crate that links it,
/// `dylib_user`, calls the kernel and names each static in its test. A kernel names the first at a displacement from
/// `rip`, which the linker refuses to a symbol that a program may replace, as it may one that a shared object exports,
/// so kernite makes the static's symbol protected, which none replaces. The crate exports the second, the reference
/// that a kernel loads the address from, and keeps the memory to itself.
#[test]
fn a_dylib_with_statics_links_and_a_crate_that_uses_it_runs() -> Result {
    // The crate that links it finds it where `written` puts it.
    written("dylib")?;
    let printed = runs_quietly(&["test"], "dylib_user")?;
    assert!(printed.contains("1 passed"), "fixtures/dylib_user.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// Only Linux's linker defines a far static, as kernite writes it, so a crate checked for Windows is told so at each,
/// with what to do, of one byte too: the assembler of that system is not left to say it, in words of its own.
#[test]
fn a_static_past_rips_reach_is_refused_off_linux() -> Result {
    if std_here(WINDOWS) {
        let said = |place: &str, name: &str| {
            format!(
                "src/lib.rs:{place}: error: `{name}` is past what is in reach of `rip` beside the statics before it, \
                 and kernite defines such a static for Linux's linker alone: build for Linux, or make the statics \
                 smaller"
            )
        };
        let lines = [
            said("10:16", "BIG"),
            said("14:23", "r#type"),
            said("26:16", "EDGE"),
            said("69:16", "B"),
            "error: could not compile `far` (lib) due to 4 previous errors".to_string(),
        ];
        refuses_by(&["check", "--target", WINDOWS], "far", &lines.each_ref().map(String::as_str))?;
    }
    Ok(())
}

/// The symbol of a static past `rip`'s reach is the path of its module and its name, so two of one path and one name
/// are one symbol defined twice, which the assembler refuses: two modules of one name in two functions have one path.
#[test]
fn two_statics_past_rips_reach_of_one_path_and_one_name_are_refused() -> Result {
    let lines = [
        "error: symbol 'far_twice::m::BIG' is already defined",
        "error: could not compile `far_twice` (lib) due to 1 previous error",
    ];
    refuses("far_twice", &lines)?;
    Ok(())
}

/// An x86 kernel that reads where it is in a grid, along x, y and z, runs once for each thread of each block of its
/// launcher's grid, and each reads its own place, whichever of its numbers it names.
#[test]
fn an_x86_kernel_that_reads_where_it_is_runs_once_for_each_thread_of_each_block() -> Result {
    let printed = runs_quietly(&["test"], "grids_on_the_cpu")?;
    assert!(
        printed.contains("test result: ok. 4 passed"),
        "fixtures/grids_on_the_cpu.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A crate that keeps its x86 kernels only on x86-64, by `cfg(target_arch = "x86_64")`, builds for another
/// machine without a word, under `deny(warnings)`. Only x86-64 has `extern "sysv64"`, so each function the
/// macros write for a kernel goes with it, one for each instance as well. The fixture has a kernel whose code
/// holds a constant, one of compile-time arguments, and one of those whose instances hold a constant. For
/// x86-64 it keeps them, and they run.
#[test]
fn x86_kernels_that_cfg_leaves_out_say_nothing_for_another_machine() -> Result {
    checks_quietly_for_arm("other_machine")?;
    let printed = runs_quietly(&["test"], "other_machine")?;
    assert!(printed.contains("1 passed"), "fixtures/other_machine.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// So do x86 kernels that run on a grid, ones that wait at `bar.sync(0)`, a plain one, one whose code holds a constant
/// and one of compile-time arguments, in a crate that takes `kernite-cpu` on every machine. For x86-64 they run on a
/// grid.
#[test]
fn cooperative_x86_kernels_that_cfg_leaves_out_say_nothing_for_another_machine() -> Result {
    checks_quietly_for_arm("other_machine_grid")?;
    let printed = runs_quietly(&["test"], "other_machine_grid")?;
    assert!(printed.contains("1 passed"), "fixtures/other_machine_grid.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// So does an x86 kernel of compile-time arguments that kernite refuses: its stub has a function for each
/// instance, for the kernels that call one, and it goes with the kernel too. For x86-64 the kernel is kernite's
/// error for each instance, and nothing else.
#[test]
fn a_refused_x86_kernel_of_instances_that_cfg_leaves_out_says_nothing_for_another_machine() -> Result {
    checks_quietly_for_arm("other_machine_refused")?;
    refuses(
        "other_machine_refused",
        &[
            "src/lib.rs:10:13: error: in `tiles::<1>`: `v` is read before anything writes it",
            "src/lib.rs:10:13: error: in `tiles::<2>`: `v` is read before anything writes it",
            "error: could not compile `other_machine_refused` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// A module of GPU kernels needs `kernite-cuda` where `cfg` keeps one of its GPU items, and not where it leaves out
/// all: a feature that brings the crate, `cuda = ["dep:kernite-cuda"]`, can keep them, and the crate builds without the
/// feature, without a word, under `deny(warnings)`, and with it. A kernel, a function that kernels call, a static, a
/// kernel whose code meets its `expect(deprecated)` and a static whose data meets its own each make a module of their
/// own, under `cfg` and under `cfg_attr(.., cfg(..))`.
#[test]
fn a_feature_that_brings_kernite_cuda_can_keep_the_gpu_items() -> Result {
    let optional = [("kernite-cuda = {", "kernite-cuda = { optional = true,")];
    let dir = edited("configured_cuda", &optional)?;
    builds_quietly_in(&["build"], "configured_cuda", &dir)?;
    builds_quietly_in(&["build", "--features", "cuda"], "configured_cuda", &dir)?;
    Ok(())
}

/// A crate without `kernite-cuda` is told so once, where a module of GPU kernels is, and only where
/// `cfg` keeps one of its GPU items, which the features say. Each module of the fixture has its
/// GPU items under `a` and `b` in a form `cfg` takes them by, and the table has the modules that
/// are told so, for each set of features: a kernel under `a`; a kernel under `a`, written raw, and a
/// function under `b`; a kernel under two `cfg`s; a kernel under `cfg_attr(a, cfg(b))`, left out
/// only where `a` holds and `b` does not; one under a `cfg_attr(..)` in another, left out only where
/// both hold; a static under `b`; a kernel `cfg` does not touch and one under `a`; a GPU kernel
/// under `a` and an x86 kernel under `b`, which needs no crate.
#[test]
fn a_module_needs_kernite_cuda_where_cfg_keeps_one_of_its_gpu_items() -> Result {
    let dir = edited("configured_gpu", &[("kernite-cuda =", "# kernite-cuda =")])?;
    let [just_a, a_or_b, a_and_b, a_then_b, nested, static_b, always, mixed] = [6, 15, 31, 41, 51, 60, 68, 81];
    let cases: [(&[&str], &[u32]); 4] = [
        (&["build"], &[a_then_b, nested, always]),
        (&["build", "--features", "a"], &[just_a, a_or_b, nested, always, mixed]),
        (&["build", "--features", "b"], &[a_or_b, a_then_b, nested, static_b, always]),
        (&["build", "--features", "a,b"], &[just_a, a_or_b, a_and_b, a_then_b, static_b, always, mixed]),
    ];
    for (command, modules) in cases {
        let (built, said) = cargo_in(command, &dir)?;
        assert!(!built, "fixtures/configured_gpu.rs: {command:?} built");
        let mut lines: Vec<String> = modules
            .iter()
            .map(|line| {
                format!(
                    "src/lib.rs:{line}:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
                     which this crate does not have"
                )
            })
            .collect();
        lines.push(format!("error: could not compile `configured_gpu` (lib) due to {} previous errors", modules.len()));
        assert_eq!(said, lines, "fixtures/configured_gpu.rs: {command:?}: Cargo said:\n{}", said.join("\n"));
    }
    Ok(())
}

/// A module of kernels takes its consts by any path Rust has, and Rust sees them in it, those of
/// the module the path names: the fixture asserts, as it builds, which `STEP` each sees. A name may
/// be on the path twice, or be a raw name, and a module the path goes through may have a `sizes` of its own.
#[test]
fn consts_are_taken_by_any_path() -> Result {
    builds_quietly("paths")?;
    Ok(())
}

/// The kernels read the module's consts as values known now, and so does Rust: those of a
/// module of consts too, numbers, floats, `bool`s, arrays of them and expressions of these,
/// which Rust sees in the module of kernels that takes them. The fixture asserts, as it builds,
/// that a kernel reads what Rust does.
#[test]
fn the_kernels_read_the_consts_as_values_known_now_and_so_does_rust() -> Result {
    builds_quietly("values")?;
    Ok(())
}

#[test]
fn what_a_module_of_consts_hands_on_and_refuses() -> Result {
    // Its items in order, each past its doc: its own attribute passes; the const that is not `pub`
    // is refused for that, before kernite works it out; the `pub` one at the call kernite cannot
    // work out; then the function. None is handed on, so the module of kernels keeps a `STEP` of
    // its own and says nothing.
    refuses(
        "consts",
        &[
            "src/lib.rs:10:5: error: a const of a module of consts is `pub`, for the modules of kernels that take it \
             to see",
            "src/lib.rs:14:27: error: a call is a statement: an instruction or a helper, not a value",
            "src/lib.rs:17:5: error: a module of consts holds the consts kernels read, as `pub const E: usize = 16;`, \
             and nothing else",
            "error: could not compile `consts` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

#[test]
fn a_module_that_takes_consts_has_no_const_function_or_static_of_their_names() -> Result {
    // The function is refused at its name. The struct and the type are in Rust's other namespace,
    // which the `use` of the consts does not reach, and no kernel names them.
    refuses(
        "names",
        &[
            "src/lib.rs:20:35: error: `STEP` names one of the consts the module takes from `crate::sizes` as well",
            "error: could not compile `names` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

#[test]
fn kernels_that_compile_say_nothing() -> Result {
    builds_quietly("quiet")?;
    Ok(())
}

/// A GPU kernel's tuning directives, `#[maxntid(..)]`, `#[reqntid(..)]`, `#[minnctapersm(..)]` and
/// `#[maxnreg(..)]`, are the kernel's alone: Rust builds the crate without a word, though a const
/// is read by a directive alone, and the tests the fixture holds run each kernel on the GPU over the
/// blocks its directives allow, and over ones they refuse, which the launch says; and a kernel at the
/// edge of the registers a launch gives a block launches over its most threads, and not a step past
/// it. They skip where there is no GPU.
#[test]
fn a_gpu_kernel_runs_over_the_blocks_its_directives_allow() -> Result {
    let printed = runs_quietly(&["test"], "tuned")?;
    assert!(printed.contains("test result: ok. 3 passed"), "fixtures/tuned.rs ran its tests, and printed:\n{printed}");
    Ok(())
}

#[test]
fn the_macro_says_what_is_wrong_with_a_directive_where_it_is() -> Result {
    // A value is said at the value, and a kernel of instances once, for the first that is wrong. A
    // directive on a function that is no GPU kernel is said at the directive once, though two
    // kernels call the helper, and for the helper nothing calls.
    refuses(
        "directives",
        &[
            "src/lib.rs:8:15: error: 2048 threads are too many: a block has 1024 at most along x",
            "src/lib.rs:11:7: error: these sizes make 1056 threads: a block has 1024 at most in all",
            "src/lib.rs:15:7: error: a kernel has `#[maxntid(..)]` or `#[reqntid(..)]`, not both: its blocks have at \
             most these threads, or exactly these",
            "src/lib.rs:18:7: error: `#[minnctapersm(..)]` needs `#[maxntid(..)]` or `#[reqntid(..)]`: `ptxas` \
             ignores it where it does not know the threads of a block",
            "src/lib.rs:21:15: error: 16 registers are too few: `ptxas` gives a thread 24 at least, and raises a \
             smaller number to it",
            "src/lib.rs:25:15: error: in `tile::<2048>`: 2048 threads are too many: a block has 1024 at most along x",
            "src/lib.rs:31:7: error: `#[maxnreg(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`; `called` is a \
             function the kernels call, which runs as the kernel that calls it is launched",
            "src/lib.rs:34:7: error: `#[maxnreg(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`; `helper` is a \
             helper, inlined where it is called",
            "src/lib.rs:39:7: error: `#[maxnreg(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`; `never_called` \
             is a helper, inlined where it is called",
            "src/lib.rs:53:7: error: `#[maxntid(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`; `tile` is a \
             kernel for x86-64, which the process runs",
            "src/lib.rs:60:7: error: PTX has no `.maxnctapersm` from 2.1 on; `#[minnctapersm(..)]` gives the blocks \
             an SM should hold at once, at least",
            "src/lib.rs:66:7: error: `#[maxnreg(..)]` gives the most registers a thread may use, as in \
             `#[maxnreg(32)]`",
            "src/lib.rs:73:7: error: a kernel has one `#[maxnreg(..)]`",
            "src/lib.rs:79:15: error: `#[maxntid(..)]` gives whole numbers; this is an f32",
            "error: could not compile `directives` (lib) due to 14 previous errors",
        ],
    )?;
    Ok(())
}

/// A parameter named as a local the macro's Rust binds for itself, `__kernite_grid`, or as one it bound, `index`,
/// `grid`, `threads` or `shared`, is the kernel's own, and reaches it: Rust builds the module without a word, where the
/// launcher's own `index` hid it, and Rust said "unused variable: `index`". So is a compile-time argument, where no
/// launcher or method binds its name.
#[test]
fn a_kernels_parameters_keep_their_names_beside_those_the_macros_rust_binds() -> Result {
    builds_quietly("parameters")?;
    Ok(())
}

/// A const or a static in scope of a module of kernels is no matter to the Rust the macros write, though named as a
/// local it bound for itself before: consts named `__0`, `grid`, `threads`, `shared` and `cuda`, and a static named
/// `grid`, beside x86 kernels of each kind and GPU kernels of each kind, whose types name the consts, as a static's
/// does. Rust reads a binding named as a const in scope as that const, and refuses one named as a static, and said so
/// at the module's attribute. Rust builds each module without a word.
#[test]
fn a_const_or_a_static_in_scope_is_no_matter_to_the_rust_the_macros_write() -> Result {
    builds_quietly("consts_and_statics_in_scope")
}

/// A parameter named `_` is a number, a pointer or a slice the kernel is given and does not read, as it is in any Rust
/// function: in an x86 kernel, plain, of compile-time arguments, on a grid, and on a grid of arguments, and in a GPU
/// kernel the same, cooperative where x86's is on a grid. Rust builds the crate without a word, and the tests the
/// fixture holds run each kernel, the x86 kernels and the GPU kernels on the GPU: each reads the parameters after the
/// ones named `_` where the ABI puts them. The macros name each such parameter for Rust themselves, `__kernite_0`, and
/// a parameter or a compile-time argument of that name is the kernel's own.
#[test]
fn a_parameter_named_underscore_is_passed_and_not_read_in_a_kernel_of_whatever_kind_it_is() -> Result {
    let printed = runs_quietly(&["test"], "underscore")?;
    assert!(
        printed.contains("test result: ok. 2 passed"),
        "fixtures/underscore.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A kernel kernite refuses, with a number and a pointer named `_`, is kernite's error alone, where it is: Rust says
/// nothing at the module's attribute, for the stub the macros leave for the kernel takes them as the kernel does. So it
/// is for an x86 kernel, plain, of compile-time arguments, on a grid and on a grid of arguments, one whose `extern`
/// kernite does not know and one that is not `unsafe`; and for a GPU kernel, plain, of compile-time arguments,
/// cooperative and cooperative of arguments. In a module that gives a number's name another type, Rust says as well,
/// once, at the type of the number named `_`: it is not that number.
#[test]
fn a_kernel_kernite_refuses_with_a_parameter_named_underscore_is_kernites_error_alone() -> Result {
    let y = "error: `y` is not defined";
    let abi = "error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \"ptx-kernel\"` ones, \
               for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \"C\"` is none of these";
    let safe = format!("error: {}", takes_pointer("*const usize"));
    let kernite = [
        // The module of x86 kernels: a plain one, one of compile-time arguments, which kernite says once for each
        // instance, one on a grid and one on a grid of arguments; one whose `extern` it does not know, and one that is
        // not `unsafe`.
        ("17:13", y),
        ("22:13", "error: in `tiles::<1>`: `y` is not defined"),
        ("22:13", "error: in `tiles::<2>`: `y` is not defined"),
        ("27:13", y),
        ("33:13", "error: in `together_tiles::<1>`: `y` is not defined"),
        ("33:13", "error: in `together_tiles::<2>`: `y` is not defined"),
        ("36:23", abi),
        ("40:54", safe.as_str()),
        // The module of GPU kernels: the same four kinds.
        ("48:24", y),
        ("53:24", "error: in `tiles::<1>`: `y` is not defined"),
        ("53:24", "error: in `tiles::<2>`: `y` is not defined"),
        ("58:24", y),
        ("64:24", "error: in `together_tiles::<1>`: `y` is not defined"),
        ("64:24", "error: in `together_tiles::<2>`: `y` is not defined"),
        // The same kernels in the modules that take the names of `u64` and `u32` from the crate's `alias`.
        ("73:13", y),
        ("78:13", "error: in `tiles::<1>`: `y` is not defined"),
        ("78:13", "error: in `tiles::<2>`: `y` is not defined"),
        ("83:13", y),
        ("89:13", "error: in `together_tiles::<1>`: `y` is not defined"),
        ("89:13", "error: in `together_tiles::<2>`: `y` is not defined"),
        ("92:23", abi),
        ("96:54", safe.as_str()),
        ("106:24", y),
        ("111:24", "error: in `tiles::<1>`: `y` is not defined"),
        ("111:24", "error: in `tiles::<2>`: `y` is not defined"),
        ("116:24", y),
        ("122:24", "error: in `together_tiles::<1>`: `y` is not defined"),
        ("122:24", "error: in `together_tiles::<2>`: `y` is not defined"),
    ];
    // Where Rust says it, and of which number, at the type of the parameter named `_`: in each
    // kernel of the modules that rename a number, once, whatever the kernel is.
    let numbers = [
        ("72:44", "u64", "i64"),
        ("77:58", "u64", "i64"),
        ("81:47", "u64", "i64"),
        ("87:67", "u64", "i64"),
        ("92:43", "u64", "i64"),
        ("96:36", "u64", "i64"),
        ("105:48", "u32", "i32"),
        ("110:62", "u32", "i32"),
        ("115:51", "u32", "i32"),
        ("121:71", "u32", "i32"),
    ];
    let mut said: Vec<String> = kernite.map(|(at, what)| format!("src/lib.rs:{at}: {what}")).into();
    said.extend(numbers.map(|(at, number, found)| not_the_number(at, number, found)));
    said.push(format!("error: could not compile `underscore_refused` (lib) due to {} previous errors", said.len()));
    refuses("underscore_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A parameter's type means in every x86 kernel what it means in any function of the module, whether the kernel is
/// called as it is written, of compile-time arguments, or on a grid: `super::W`, `crate::W`, `self::W`, a `W` the
/// module takes from beside it or holds, and `super::super::W` where the module of kernels is nested. A GPU kernel's
/// launcher takes them as before. Rust builds the crate without a word, and the test the fixture holds runs each x86
/// kernel, which writes through its pointer. So does its doc test, from another crate.
#[test]
fn a_parameters_type_means_what_it_means_where_the_kernel_is_written() -> Result {
    let printed = runs_quietly(&["test"], "beside")?;
    let passed = printed.matches("1 passed").count();
    assert_eq!(passed, 2, "fixtures/beside.rs ran its test and its doc test, and printed:\n{printed}");
    Ok(())
}

/// A type in a kernel's parameters or return may name the kernel's compile-time arguments, as in any generic function,
/// in each instance of an x86 kernel: a pointer to an array of the length an argument gives, alone or in braces, a
/// result, in braces as well, a type of the crate's that takes it, with one argument, two and a `bool`, in a kernel on
/// a grid, and in one that calls an instance, of any arguments. A GPU kernel's launcher takes it as before. Rust builds
/// the crate without a word, and the tests the fixture holds run each x86 kernel, which writes through its pointer. So
/// does its doc test, from another crate.
#[test]
fn a_type_in_a_kernel_may_name_its_compile_time_arguments() -> Result {
    let printed = runs_quietly(&["test"], "argument_pointers")?;
    for passed in ["test result: ok. 10 passed", "test result: ok. 1 passed"] {
        assert!(
            printed.contains(passed),
            "fixtures/argument_pointers.rs ran its tests and its doc test, and printed:\n{printed}"
        );
    }
    Ok(())
}

/// Rust takes a compile-time argument in a type alone, `[u8; N]` or `[u8; { N }]`, and no expression
/// of it, `[u8; N + 1]`, in any generic function. The macro adds no refusal to Rust's: the error is
/// at the type as the kernel writes it, and said once, as is every error in a type of a kernel of
/// instances.
#[test]
fn an_expression_of_a_compile_time_argument_in_a_type_is_rusts_error() -> Result {
    refuses(
        "argument_expression",
        &[
            "src/lib.rs:8:68: error: generic parameters may not be used in const operations: cannot perform const \
             operation using `N`",
            "error: could not compile `argument_expression` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// A type that is not there, in the parameters or the result of an x86 kernel of instances, is Rust's
/// error, said once, at the type, as it is of any function: not again at the attribute, where the
/// instances' own copies of the type were, nor once for each instance. So is a result that is a pointer
/// to a type with no size, `*mut CStr`.
#[test]
fn an_error_in_a_type_of_a_kernel_of_instances_is_said_once() -> Result {
    refuses(
        "type_errors_instances",
        &[
            &not_found("7:69", "Missing"),
            &not_found("12:78", "Lost"),
            &size_unknown("18:86", "[i8]"),
            "error: could not compile `type_errors_instances` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// So is an error in a type of an x86 kernel on a grid, of instances and not: not again at the attribute, where its
/// launcher's instances had it.
#[test]
fn an_error_in_a_type_of_a_cooperative_kernel_is_said_once() -> Result {
    refuses(
        "type_errors_grid",
        &[
            &not_found("7:68", "Missing"),
            &not_found("12:49", "Absent"),
            "error: could not compile `type_errors_grid` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// The kernels that said it once already still do: a plain x86 kernel, in a parameter and in a
/// result, and a GPU kernel of instances.
#[test]
fn an_error_in_a_type_of_any_other_kernel_is_said_once() -> Result {
    refuses(
        "type_errors_others",
        &[
            &not_found("6:53", "Gone"),
            &not_found("10:62", "Away"),
            &not_found("19:71", "Elsewhere"),
            "error: could not compile `type_errors_others` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// A lint in a type of a kernel of instances, or of a kernel on a grid, is said once, at the type, at the level the
/// kernel sets: an error where it says `deny` or `forbid`, a warning where it says `warn`. Where it says `allow`, Rust
/// says nothing, as the kernels of `a_type_in_a_kernel_may_name_its_compile_time_arguments` show, and it says nothing
/// where the `allow` is in a `cfg_attr`. Where it says `expect`, Rust says nothing if the lint is in the type, and, if
/// not, that the expectation is unfulfilled, once, at the `expect`.
#[test]
fn a_lint_in_a_type_of_a_kernel_of_instances_is_said_once_at_the_level_the_kernel_sets() -> Result {
    let braces = "unnecessary braces around const expression";
    refuses(
        "type_lints",
        &[
            &format!("src/lib.rs:10:71: error: {braces}"),
            &format!("src/lib.rs:16:74: error: {braces}"),
            &format!("src/lib.rs:23:71: warning: {braces}"),
            "src/lib.rs:33:14: warning: this lint expectation is unfulfilled",
            "error: could not compile `type_lints` (lib) due to 2 previous errors; 2 warnings emitted",
        ],
    )?;
    Ok(())
}

/// A kernel takes a pointer to any type, as it takes one to a number: to an array, a pointer, a
/// tuple, a function's pointer, `fn(u32) -> u32`, or a type of the crate's with two arguments,
/// `Pair<u8, 2>`, whose comma ends no parameter, even when an argument is a function's pointer,
/// `Pair<fn() -> u8, 2>`, whose arrow closes no `<`; on a GPU, to an array as long as a
/// compile-time argument says, and to `f16` and `bf16`. Each kernel's launcher or call takes the
/// pointee as written, but for those two, which a launcher names as kernite-cuda does, and Rust
/// builds the module without a word.
#[test]
fn a_kernel_takes_a_pointer_to_any_type() -> Result {
    builds_quietly("pointers")?;
    Ok(())
}

/// A lifetime has no place in a kernel, and the macro hands one on as punctuation, where the lexer
/// of a string refuses it. A pointer to a type that names one, `*const [&'static str]` or
/// `*const (dyn core::fmt::Debug + 'static)`, which Rust passes in two registers, is refused at its
/// type in the lexer's words, not taken for one register, with the next parameter read from the
/// wrong one.
#[test]
fn a_pointer_to_a_type_with_a_lifetime_is_refused_at_its_type() -> Result {
    refuses(
        "lifetimes",
        &[
            "src/lib.rs:8:44: error: lifetimes and labels have no place in a kernel",
            "src/lib.rs:12:45: error: lifetimes and labels have no place in a kernel",
            "error: could not compile `lifetimes` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// A type that begins with a binder, `for<'a> fn(&'a u8)`, is read whole, as any other type is: it was once
/// taken for a type named `for` with an argument, and the reading stopped at the `fn`. A kernel that takes one
/// by value, or as the argument of a type, or returns one, is refused at the type, in its machine's words, on
/// x86 and on a GPU; the type is quoted as Rust writes it, with a space after the binder. A pointer to one is
/// refused in the lexer's words, as a pointer to any type with a lifetime is, and a pointer to a function's
/// type that has no binder, `*const fn(&u8)`, is taken.
#[test]
fn a_type_that_begins_with_a_binder_is_read_whole() -> Result {
    refuses(
        "binders",
        &[
            "src/lib.rs:10:47: error: a kernel takes pointers, 64-bit integers and floats, not `for<'a> fn(&'a u8)`",
            "src/lib.rs:14:48: error: a kernel takes pointers, 64-bit integers and floats, not `Option<for<'a> \
             fn(&'a u8)>`",
            "src/lib.rs:18:56: error: a kernel takes pointers, 64-bit integers and floats, not `Option<&dyn \
             for<'a> Fn(&'a u8)>`",
            "src/lib.rs:22:55: error: a kernel returns a float, an integer or a pointer, or never, `!`; not \
             `for<'a> fn(&'a u8)`",
            "src/lib.rs:26:49: error: lifetimes and labels have no place in a kernel",
            "src/lib.rs:30:64: error: lifetimes and labels have no place in a kernel",
            // The pointer to a function's type with no binder, at line 34, has no error: it is taken.
            "src/lib.rs:41:51: error: a GPU kernel takes pointers, integers and the floats `f16`, `bf16`, `f32` and \
             `f64`, not `for<'a> fn(&'a u8)`",
            "src/lib.rs:45:53: error: lifetimes and labels have no place in a kernel",
            "error: could not compile `binders` (lib) due to 8 previous errors",
        ],
    )?;
    Ok(())
}

/// A pointer to a type with no size, which Rust passes in two registers where a kernel's is one, is one error, at the
/// type, whatever the type is called. kernite tells `[f32]` and `str` by their text, `str` by its path too,
/// `core::primitive::str`, and says so in its words, on x86 and on a GPU. Rust tells the others, and says that the size
/// cannot be known: `CStr`, a name for `[f32]`, a struct of the crate's whose last field is one, and a tuple that ends
/// in `CStr`. It does so in a kernel of every kind: an x86 kernel, plain, of compile-time arguments, on a grid, and on
/// a grid of compile-time arguments, and a GPU kernel the same, cooperative where x86's is on a grid; for two such
/// pointers in a kernel, each, and for a pointer a kernel returns, plain or of compile-time arguments. A kernel kernite
/// refuses for another reason leaves a stub that asks Rust as well, so that it is two errors, kernite's and Rust's,
/// each where it is: an x86 kernel, plain, of compile-time arguments or on a grid, and one that returns a pointer; one
/// that is not `unsafe`; one whose `extern` kernite does not know; and a GPU kernel, plain or cooperative, and one that
/// returns a pointer, plain or of compile-time arguments. An array or a tuple that holds a type with no size, `[CStr;
/// 3]`, `(CStr, u8)` or `(u8, [CStr; 3])`, Rust refuses by itself, at the type, before it asks of the pointer: it says
/// so once, and nothing asks again, in a kernel of every kind, a pointer that a kernel returns too, so that the errors
/// Cargo counts are the lines it prints. One case has two, at two places: a kernel of compile-time arguments casts back
/// a pointer it returns, so for `(u8, [CStr; 3])` Rust says the array in the signature, and the tuple at the cast.
#[test]
fn a_pointer_to_a_type_with_no_size_is_refused_at_its_type() -> Result {
    // What kernite says, in the order of the kernels: the x86 module's, then the GPU's.
    let told = "error: a pointer to `[f32]` has two words, an address and a length or a table, \
                and a kernel's pointer has one";
    let told_str = "error: a pointer to `str` has two words, an address and a length or a table, \
                    and a kernel's pointer has one";
    let told_str_first = "error: in `str_path_tiles::<1>`: a pointer to `str` has two words, an address and a length \
                          or a table, and a kernel's pointer has one";
    let told_str_second = "error: in `str_path_tiles::<2>`: a pointer to `str` has two words, an address and a length \
                           or a table, and a kernel's pointer has one";
    let y = "error: `y` is not defined";
    let safe = format!("error: {}", takes_pointer("*const core::ffi::CStr"));
    let abi = "error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \"ptx-kernel\"` ones, \
               for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \"C\"` is none of these";
    let gives = "error: a GPU kernel returns nothing, not `*mut core::ffi::CStr`: it writes what it works out \
                 to memory";
    let gives_first = "error: in `returns_c_str_tiles::<1>`: a GPU kernel returns nothing, not \
                       `*mut core::ffi::CStr`: it writes what it works out to memory";
    let gives_second = "error: in `returns_c_str_tiles::<2>`: a GPU kernel returns nothing, not \
                        `*mut core::ffi::CStr`: it writes what it works out to memory";
    let kernite = [
        // `str` by its path: a plain kernel, one of compile-time arguments, one on a grid.
        ("36:47", told_str),
        ("41:67", told_str_first),
        ("41:67", told_str_second),
        ("46:56", told_str),
        ("85:44", told),
        ("111:23", y),
        ("116:23", "error: in `refused_tiles::<1>`: `y` is not defined"),
        ("116:23", "error: in `refused_tiles::<2>`: `y` is not defined"),
        ("121:23", y),
        ("125:23", y),
        ("130:23", "error: in `refused_returns_tiles::<1>`: `y` is not defined"),
        ("130:23", "error: in `refused_returns_tiles::<2>`: `y` is not defined"),
        ("133:36", safe.as_str()),
        ("137:23", abi),
        ("216:48", told),
        ("241:28", y),
        ("246:28", y),
        ("284:69", gives),
        ("289:89", gives_first),
        ("289:89", gives_second),
    ];
    // Where Rust says it, and of which type: at the pointer's type, in the order Rust says it.
    let sizes = [
        // An array of `CStr`, a tuple with `CStr` before its last field, and a tuple that ends in an array of `CStr`:
        // Rust refuses the types, before the pointers. In an x86 kernel: plain, of compile-time arguments, on a grid,
        // and one that returns a pointer, plain and of arguments.
        ("141:60", "[i8]"),
        ("146:80", "[i8]"),
        ("151:69", "[i8]"),
        ("156:82", "[i8]"),
        ("163:15", "[i8]"),
        ("168:63", "[i8]"),
        ("173:83", "[i8]"),
        ("178:72", "[i8]"),
        ("183:70", "[i8]"),
        ("189:24", "[i8]"),
        ("196:79", "[i8]"),
        ("201:92", "[i8]"),
        // The array of a tuple that a kernel of compile-time arguments returns a pointer to, in its
        // signature; the tuple is said below, where the pointer is cast back.
        ("208:22", "[i8]"),
        // And in a GPU kernel: plain, of compile-time arguments, cooperative, and cooperative of
        // compile-time arguments.
        ("249:62", "[i8]"),
        ("254:84", "[i8]"),
        ("259:71", "[i8]"),
        ("263:65", "[i8]"),
        ("268:85", "[i8]"),
        ("272:72", "[i8]"),
        ("279:22", "[i8]"),
        // `CStr`: a plain kernel, one of compile-time arguments, one on a grid.
        ("21:51", "[i8]"),
        ("26:71", "[i8]"),
        ("31:60", "[i8]"),
        // `Floats`, a name for `[f32]`.
        ("51:52", "[f32]"),
        ("56:72", "[f32]"),
        ("61:61", "[f32]"),
        // `Tail`, a struct whose last field is `[f32]`.
        ("66:50", "[f32]"),
        ("71:70", "[f32]"),
        ("76:59", "[f32]"),
        // Two pointers of one kernel, the second before the first, as Rust says them, and a pointer a
        // kernel returns, plain and of arguments.
        ("81:74", "[f32]"),
        ("81:49", "[i8]"),
        ("89:67", "[i8]"),
        ("94:87", "[i8]"),
        // A tuple that ends in `CStr`: a plain kernel, and one on a grid of arguments.
        ("99:51", "[i8]"),
        ("104:80", "[i8]"),
        // An x86 kernel kernite refuses: a plain one, one of arguments, one on a grid, a plain one and one of arguments
        // that return a pointer, one that is not `unsafe`, and one whose `extern` kernite does not know.
        ("110:53", "[i8]"),
        ("115:73", "[i8]"),
        ("119:62", "[i8]"),
        ("124:75", "[i8]"),
        ("129:93", "[f32]"),
        ("133:43", "[i8]"),
        ("137:48", "[i8]"),
        // The tuple of that kernel, where the pointer is cast back.
        ("208:17", "[i8]"),
        // A GPU kernel: a plain one, one of compile-time arguments, a cooperative one, and a
        // cooperative one of arguments.
        ("220:53", "[i8]"),
        ("225:72", "[f32]"),
        ("230:62", "[i8]"),
        ("236:81", "[f32]"),
        // A GPU kernel kernite refuses: a plain one, and a cooperative one.
        ("240:55", "[i8]"),
        ("245:64", "[i8]"),
        // And one that returns a pointer, plain and of compile-time arguments.
        ("284:74", "[i8]"),
        ("289:94", "[i8]"),
    ];
    let mut said: Vec<String> = kernite.map(|(at, what)| format!("src/lib.rs:{at}: {what}")).into();
    said.extend(sizes.map(|(at, ty)| size_unknown(at, ty)));
    let errors = kernite.len() + sizes.len();
    said.push(format!("error: could not compile `no_size` (lib) due to {errors} previous errors"));
    refuses("no_size", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A pointer to a type with no size is Rust's error at the type, whatever the type holds and whatever it is called, for
/// the macros ask Rust of each pointer, and not of a clause on its type. Two cases show it: a type with a `&` in it,
/// `(&u8, CStr)` or `GTail<[&u8]>`, which a `where` clause cannot hold; and `u8` in a module that takes it from the
/// crate, where it is a name for `[u8]` and kernite reads a number. Each is one error, at the type, in a kernel, plain,
/// of compile-time arguments, or on a grid on x86 and cooperative on a GPU.
#[test]
fn a_pointer_to_a_type_with_no_size_is_refused_whatever_it_holds_or_is_called() -> Result {
    let sizes = [
        // `(&u8, CStr)`, and `GTail<[&u8]>`: an x86 kernel, plain, of compile-time arguments, on a grid.
        ("20:51", "[i8]"),
        ("25:71", "[i8]"),
        ("30:60", "[i8]"),
        ("35:50", "[&u8]"),
        ("40:70", "[&u8]"),
        ("45:59", "[&u8]"),
        // `u8`, which the module takes from the crate.
        ("55:51", "[u8]"),
        ("60:65", "[u8]"),
        ("65:54", "[u8]"),
        // The same, in a GPU kernel.
        ("73:53", "[i8]"),
        ("78:73", "[i8]"),
        ("83:62", "[i8]"),
        ("87:52", "[&u8]"),
        ("92:72", "[&u8]"),
        ("97:61", "[&u8]"),
        // `u8`, in a GPU kernel too: the module's own `u8` is a name for a slice, and the Rust the
        // macros write names the primitives by their paths.
        ("106:53", "[u8]"),
        ("111:67", "[u8]"),
        ("116:56", "[u8]"),
    ];
    let mut said: Vec<String> = sizes.map(|(at, ty)| size_unknown(at, ty)).into();
    said.push(format!("error: could not compile `no_size_names` (lib) due to {} previous errors", sizes.len()));
    refuses("no_size_names", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A pointer to a type with a part that has no size, `*const (dyn Debug, u8)` or `*const [dyn Debug]`, is Rust's error,
/// said once, at the type, as it says it of a plain function's: in an x86 kernel, plain, of compile-time arguments, on
/// a grid, and on a grid of compile-time arguments, in one that returns the pointer, plain and of compile-time
/// arguments, and in a GPU kernel of each of the four kinds. Rust says it at the whole type, and of a closure's
/// parameter at the whole parameter, from its name to its type's last token. So a GPU kernel's launcher has a type that
/// begins and ends with the kernel's own tokens, and the closure that asks Rust of a pointer has a name at the type's
/// first: a GPU kernel's error was at the module's attribute in place of at the type, and an x86 kernel's beside it.
/// kernite tells a slice's pointer by what is written, and says that it has two words, at the type, beside Rust's. A
/// kernel of compile-time arguments that returns a pointer to the tuple casts it back, so for it Rust says the part
/// that has no size once more, at the tuple.
#[test]
fn a_pointer_to_a_type_with_a_part_that_has_no_size_is_rusts_error_once_at_its_type() -> Result {
    // What kernite says of a slice's pointer, in the order of the kernels: the x86 module's, then the GPU's. A kernel
    // of compile-time arguments, whose name ends in `tiles`, is told once for each of its instances.
    let words = "a pointer to `[dyn core::fmt::Debug]` has two words, an address and a length or a table, and a \
                 kernel's pointer has one";
    let kernite = [
        ("43:44", "slice"),
        ("48:64", "slice_tiles"),
        ("52:53", "slice_together"),
        ("58:73", "slice_together_tiles"),
        ("63:59", "slice_result"),
        ("68:79", "slice_result_tiles"),
        ("95:48", "slice"),
        ("100:68", "slice_tiles"),
        ("105:57", "slice_together"),
        ("111:77", "slice_together_tiles"),
    ];
    let mut said = vec![];
    for (at, kernel) in kernite {
        if kernel.ends_with("tiles") {
            said.extend([1, 2].map(|n| format!("src/lib.rs:{at}: error: in `{kernel}::<{n}>`: {words}")));
        } else {
            said.push(format!("src/lib.rs:{at}: error: {words}"));
        }
    }
    // Where Rust says it, at the type, in the order Rust says it.
    let at_type =
        |places: &[&str]| places.iter().map(|at| size_unknown(at, "(dyn Debug + 'static)")).collect::<Vec<_>>();
    // A plain function's: a tuple's pointer and a slice's.
    said.extend(at_type(&["8:24", "10:24"]));
    // An x86 kernel's tuple, and its slice: plain, of compile-time arguments, on a grid, on a grid of compile-time
    // arguments, and one that returns the pointer, plain and of compile-time arguments.
    said.extend(at_type(&["14:44", "19:64", "23:53", "29:73", "34:59", "39:79"]));
    said.extend(at_type(&["43:44", "48:64", "52:53", "58:73", "63:59", "68:79"]));
    // A GPU kernel's tuple, and its slice: plain, of compile-time arguments, cooperative, and cooperative of
    // compile-time arguments.
    said.extend(at_type(&["75:48", "80:68", "85:57", "91:77"]));
    said.extend(at_type(&["95:48", "100:68", "105:57", "111:77"]));
    // The cast of the pointer that the last x86 kernel of the tuple returns, at the tuple, and of the part itself.
    said.push(size_unknown("39:86", "dyn Debug"));
    let errors = said.len();
    said.push(format!("error: could not compile `no_size_parts` (lib) due to {errors} previous errors"));
    refuses("no_size_parts", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A pointer to a type with no size that kernite cannot tell by what is written, for an alias names it, `type Shown =
/// dyn Debug + Send;` or `type Bytes = [u8];`, is Rust's error that the size cannot be known, in its own words, at the
/// type, as it is for any type with no size, and once: in an x86 kernel, plain, of compile-time arguments, on a grid,
/// and on a grid of compile-time arguments, in a plain one that returns the pointer, and in two of compile-time
/// arguments that return one to each type; and in a GPU kernel of each of the four kinds. A plain function's pointer
/// has two words, and Rust says nothing of it. Two pointers to one type that a plain kernel takes have it said once, at
/// the first, and two to two types, at each. What Rust says in full, built as a person builds it, has no trait of the
/// macros' in it, no note that an error comes from a macro, and no change of the code suggested, as a `&` before the
/// type, which Rust's help for an argument of no size gives and a pointer does not need. The error was Rust's E0308 for
/// a trait object, in words of the macros' trait, and its note named the same trait for a slice.
#[test]
fn a_pointer_to_a_type_with_no_size_that_an_alias_names_is_rusts_error_at_its_type() -> Result {
    let shown = "(dyn Debug + Send + 'static)";
    // An x86 kernel: `read`, `write`, `different`'s two, `same`'s first, `tiles`, `together`, `together_tiles`,
    // `result`, `result_tiles`, `result_shown_tiles`; then a GPU kernel's, in the same order but for the last three.
    let sizes = [
        ("15:50", shown),
        ("19:49", "[u8]"),
        ("23:69", shown),
        ("23:91", "[u8]"),
        ("27:50", shown),
        ("32:65", shown),
        ("36:54", shown),
        ("42:74", shown),
        ("47:60", shown),
        ("52:78", "[u8]"),
        ("57:86", shown),
        ("64:54", shown),
        ("68:53", "[u8]"),
        ("72:73", shown),
        ("72:95", "[u8]"),
        ("76:54", shown),
        ("81:69", shown),
        ("86:58", shown),
        ("92:78", shown),
    ];
    let mut said: Vec<String> = sizes.map(|(at, ty)| size_unknown(at, ty)).into();
    said.push(format!("error: could not compile `no_size_alias` (lib) due to {} previous errors", sizes.len()));
    refuses("no_size_alias", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    let human = cargo_out("human", &["build"], &written("no_size_alias")?)?.stderr;
    let human = String::from_utf8(human)?;
    assert!(human.contains("error[E0277]"), "{human}");
    let words = ["Kernite", "kernite", "macro"];
    assert!(words.iter().all(|word| !human.contains(word)), "Rust says a word of the macros':\n{human}");
    assert!(human.lines().all(|line| !line.starts_with("help:")), "Rust suggests a change:\n{human}");
    Ok(())
}

/// A pointer to a type Rust refuses by itself, `NeedsCopy<String>` where the struct asks for an argument that is
/// `Copy`, is Rust's error, said once, at the type, as any type's is: in a kernel of every kind, and not again at the
/// module's attribute, nor once for each instance. So it is in an x86 kernel, plain, of compile-time arguments, on a
/// grid, and on a grid of compile-time arguments; in one that returns the pointer, plain or of compile-time arguments;
/// in one with two such pointers, each said at its own; in an x86 kernel kernite refuses, plain or of compile-time
/// arguments, where kernite's error comes first; and in a GPU kernel, plain, of compile-time arguments, cooperative,
/// and cooperative of compile-time arguments, and one kernite refuses.
#[test]
fn a_pointer_to_a_type_rust_refuses_by_itself_is_said_once_at_its_type() -> Result {
    let y = "error: `y` is not defined";
    // What kernite says, in the order of the kernels: the x86 module's, then the GPU's.
    let kernite = [
        ("51:23", y),
        ("56:23", "error: in `refused_tiles::<1>`: `y` is not defined"),
        ("56:23", "error: in `refused_tiles::<2>`: `y` is not defined"),
        ("83:28", y),
    ];
    // Where Rust says it, and of which type: at the pointer's type, in the order Rust says it.
    let bounds = [
        // An x86 kernel: plain, of compile-time arguments, on a grid, and on a grid of compile-time arguments.
        ("14:51", "String"),
        ("19:63", "String"),
        ("24:54", "String"),
        ("30:72", "String"),
        // One that returns the pointer, plain and of compile-time arguments.
        ("36:67", "String"),
        ("41:85", "String"),
        // One with two such pointers.
        ("46:49", "String"),
        ("46:83", "Vec<u8>"),
        // One kernite refuses: plain and of compile-time arguments.
        ("50:53", "String"),
        ("55:73", "String"),
        // A GPU kernel: plain, of compile-time arguments, cooperative, and cooperative of
        // compile-time arguments.
        ("62:53", "String"),
        ("67:69", "String"),
        ("72:56", "String"),
        ("78:76", "String"),
        // One kernite refuses.
        ("82:55", "String"),
    ];
    let mut said: Vec<String> = kernite.map(|(at, what)| format!("src/lib.rs:{at}: {what}")).into();
    said.extend(bounds.map(|(at, ty)| not_copy(at, ty)));
    let errors = kernite.len() + bounds.len();
    said.push(format!("error: could not compile `pointer_bound` (lib) due to {errors} previous errors"));
    refuses("pointer_bound", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A pointer to a type with a `_` in it, `*const [_; 3]` or `*mut (u8, _)`, is Rust's error alone: Rust does not allow
/// a `_` in a signature, and says so once, at the `_`. It does not say as well that it cannot tell the type the `_`
/// stands for, at the module's attribute or at the result, nor is the pointer asked whether it has a size. So it is in
/// an x86 kernel, plain, of compile-time arguments, on a grid, and one kernite refuses, where kernite's error comes
/// first; for a parameter, and for a result, `-> *const _` and `-> *mut (u8, _)`; and in a GPU kernel, plain, of
/// compile-time arguments, cooperative, and one kernite refuses. The result of an x86 kernel on a grid and a GPU
/// kernel's are kernite's error, and Rust says its own beside it, at the `_`, as it does of a plain kernel's. So is a
/// `_` in a result that is no pointer, `-> [_; 3]`, beside kernite's error, and a `_` that is an array's whole length,
/// `*const [u8; _]`, in an x86 kernel's parameter and result.
#[test]
fn a_placeholder_in_a_pointers_type_is_rusts_error_alone_at_the_placeholder() -> Result {
    let y = "error: `y` is not defined";
    // What kernite says, in the order of the kernels: the x86 module's, then the GPU's.
    let kernite = [
        (
            "47:69",
            "error: the threads of a kernel that runs on a grid return nothing: they write what they compute to memory",
        ),
        ("53:23", y),
        ("57:23", y),
        ("61:23", y),
        ("64:66", "error: a kernel returns a float, an integer or a pointer, or never, `!`; not `[_; 3]`"),
        ("85:63", "error: a GPU kernel returns nothing, not `*mut [_; 3]`: it writes what it works out to memory"),
        ("90:28", y),
    ];
    // Where Rust says it, and of what: at the `_`, in the order Rust says it.
    let holes = [
        // An x86 kernel: plain, with a parameter and with each result.
        ("12:52", "functions"),
        ("16:73", "return types"),
        ("20:81", "return types"),
        // Of compile-time arguments.
        ("25:66", "functions"),
        ("31:87", "return types"),
        ("37:95", "return types"),
        // Cooperative: a parameter, and a result, where kernite's error is beside Rust's.
        ("42:55", "functions"),
        ("47:76", "return types"),
        // One kernite refuses.
        ("52:54", "functions"),
        ("56:75", "return types"),
        ("60:83", "return types"),
        // A result that is no pointer.
        ("64:67", "return types"),
        // An array's whole length, `[u8; _]`: a parameter and a result.
        ("97:56", "functions"),
        ("101:78", "return types"),
        // A GPU kernel: plain, of compile-time arguments, cooperative, with a result, and one kernite
        // refuses.
        ("71:58", "methods"),
        ("76:74", "methods"),
        ("81:61", "methods"),
        ("85:69", "return types"),
        ("89:60", "methods"),
    ];
    let mut said: Vec<String> = kernite.map(|(at, what)| format!("src/lib.rs:{at}: {what}")).into();
    said.extend(holes.map(|(at, what)| not_allowed(at, what)));
    let errors = kernite.len() + holes.len();
    said.push(format!("error: could not compile `placeholder` (lib) due to {errors} previous errors"));
    refuses("placeholder", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A `_` is Rust's placeholder in a type, and is no placeholder where it is a pattern or a name, or the macro's
/// own: in a block, `[u8; { let _ = 1; 3 }]` or `Arr<{ let _ = 1; 3 }>`; in an array's length that is no block,
/// `[u8; if let Some(_) = Some(1) { 3 } else { 4 }]`, which is an expression; among a macro's arguments,
/// `[u8; len!(_)]`, `byte!(_)` or `byte!{ _ }`, which the macro drops; and as the name of a function pointer's
/// parameter, `fn(_: u8)`, or `fn(_: ::core::primitive::u8)` where the parameter's type is a path from the root.
/// Rust takes each of these types in a signature, so a kernel that gives back a pointer to one is a kernel: the
/// crate builds without a word, under `#![deny(warnings)]`, and the test the fixture holds calls each x86 kernel,
/// plain and of compile-time arguments, which gives its pointer back, and the second adds its argument to it
/// first. A kernel taken for one with a placeholder is a stub, which aborts.
#[test]
fn a_result_with_an_underscore_that_is_no_placeholder_is_a_kernel_that_runs() -> Result {
    let printed = runs_quietly(&["test"], "not_placeholder")?;
    assert!(
        printed.contains("test result: ok. 1 passed"),
        "fixtures/not_placeholder.rs ran its test, and printed:\n{printed}"
    );
    Ok(())
}

/// A result whose type holds a block among its arguments, `Arr<{ 3 }>`, is read whole as a parameter's type is: the
/// braces are a const argument, no body. Rust builds the crate and lints each pair of braces as it lints any, at the
/// braces, once, in a kernel that is plain, of compile-time arguments, whose block stands beside another argument or
/// in a type nested in another, and in a parameter and inside an array, which kernite read whole before. kernite says
/// nothing, and the tests the fixture holds call each x86 kernel: each that gives back a pointer gives back the one
/// it is given, moved by its argument if it has one, and the one that takes a pointer writes a byte through it.
#[test]
fn a_result_whose_type_holds_a_block_is_a_kernel_and_rust_lints_the_braces_alone() -> Result {
    let out = cargo_out("short", &["test", "--lib"], &written("block_result")?)?;
    let (said, printed) = (String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(&out.stdout));
    assert!(out.status.success(), "fixtures/block_result.rs: its tests failed:\n{said}\n{printed}");
    assert!(printed.contains("test result: ok. 2 passed"), "fixtures/block_result.rs ran no tests:\n{printed}");
    let braces = "unnecessary braces around const expression";
    let at = ["20:76", "25:90", "30:82", "34:89", "38:64", "42:77"];
    assert_eq!(
        said.lines().collect::<Vec<_>>(),
        at.map(|at| format!("src/lib.rs:{at}: warning: {braces}")),
        "fixtures/block_result.rs"
    );
    Ok(())
}

/// A kernel with a result that none of its kind may have, an x86 kernel on a grid or a GPU kernel, which give back
/// nothing, plain or of compile-time arguments, or an x86 kernel whose result is no number or pointer, is refused at
/// the result when its type holds a block, as it is when it holds none, in the words of its kind.
#[test]
fn a_result_its_kind_may_not_have_is_refused_at_the_result_when_its_type_holds_a_block() -> Result {
    let nothing = "the threads of a kernel that runs on a grid return nothing: they write what they compute to memory";
    let gpu = "a GPU kernel returns nothing, not `*const crate::Arr<{ 3 }>`: it writes what it works out to memory";
    refuses(
        "block_result_refused",
        &[
            &format!("src/lib.rs:16:64: error: {nothing}"),
            &format!("src/lib.rs:22:84: error: in `on_the_grid_tiles::<1>`: {nothing}"),
            &format!("src/lib.rs:22:84: error: in `on_the_grid_tiles::<2>`: {nothing}"),
            "src/lib.rs:28:59: error: a kernel returns a float, an integer or a pointer, or never, `!`; not \
             `crate::Arr<{ 3 }>`",
            &format!("src/lib.rs:36:62: error: {gpu}"),
            &format!("src/lib.rs:41:76: error: in `tiles::<1>`: {gpu}"),
            &format!("src/lib.rs:41:76: error: in `tiles::<2>`: {gpu}"),
            "error: could not compile `block_result_refused` (lib) due to 7 previous errors",
        ],
    )?;
    Ok(())
}

/// A kernel with a result that none of its kind may have, an x86 kernel on a grid or a GPU kernel, which give back
/// nothing, plain or of compile-time arguments, or an x86 kernel whose result is no number or pointer, is refused at
/// the result when its type is a macro in braces, `byte!{ _ }`, as it is when it holds a block or no macro, in the
/// words of its kind.
#[test]
fn a_result_its_kind_may_not_have_is_refused_at_the_result_when_its_type_is_a_macro_in_braces() -> Result {
    let nothing = "the threads of a kernel that runs on a grid return nothing: they write what they compute to memory";
    let gpu = "a GPU kernel returns nothing, not `*const byte! { _ }`: it writes what it works out to memory";
    refuses(
        "type_macro_refused",
        &[
            &format!("src/lib.rs:16:64: error: {nothing}"),
            &format!("src/lib.rs:22:84: error: in `on_the_grid_tiles::<1>`: {nothing}"),
            &format!("src/lib.rs:22:84: error: in `on_the_grid_tiles::<2>`: {nothing}"),
            "src/lib.rs:28:59: error: a kernel returns a float, an integer or a pointer, or never, `!`; not \
             `byte! { _ }`",
            &format!("src/lib.rs:36:62: error: {gpu}"),
            &format!("src/lib.rs:41:76: error: in `tiles::<1>`: {gpu}"),
            &format!("src/lib.rs:41:76: error: in `tiles::<2>`: {gpu}"),
            "error: could not compile `type_macro_refused` (lib) due to 7 previous errors",
        ],
    )?;
    Ok(())
}

/// The `!` of never follows the arrow, a keyword or a lifetime, and is no macro's: the braces after it are the body.
/// So a kernel whose result is a reference to never, `&'static !`, is refused at the result, a reference, and not for
/// the want of a body.
#[test]
fn a_result_that_is_a_reference_to_never_is_refused_at_the_result_and_its_braces_are_the_body() -> Result {
    refuses(
        "never_after_lifetime",
        &[
            "src/lib.rs:7:50: error: a kernel returns a float, an integer or a pointer, or never, `!`; not `&'static !`",
            "error: could not compile `never_after_lifetime` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// A pointer to a type with no size, a tuple that ends in `CStr` or a struct whose last field is a slice, is Rust's
/// error at the type, said once, if the type holds a `_` that is no placeholder, as it is if the type holds none: a
/// pattern in a block, in an array's length, the name of a function pointer's parameter, and an argument of a macro, as
/// the test of the results says. The macros ask Rust of the pointer, and do not take the `_` for a placeholder, which
/// Rust refuses alone. So it is in an x86 kernel, plain, of compile-time arguments and on a grid, and in a GPU kernel.
#[test]
fn a_pointer_with_no_size_and_an_underscore_that_is_no_placeholder_is_rusts_error_at_its_type() -> Result {
    let sizes = [
        // A pattern in a block, and an argument of a macro, in an array's length: an x86 kernel, plain, of compile-time
        // arguments and on a grid.
        ("32:51", "[i8]"),
        ("38:19", "[i8]"),
        ("45:60", "[i8]"),
        ("50:56", "[i8]"),
        ("55:76", "[i8]"),
        ("60:65", "[i8]"),
        // A pattern in an array's length, and a function pointer's parameter: a plain x86 kernel.
        ("66:19", "[i8]"),
        ("72:54", "[i8]"),
        // A pattern in a block that is a const argument, and a macro that gives the type: a plain x86 kernel.
        ("76:60", "[u8]"),
        ("80:56", "[i8]"),
        // And a GPU kernel, with each of the six.
        ("87:53", "[i8]"),
        ("91:58", "[i8]"),
        ("96:17", "[i8]"),
        ("102:56", "[i8]"),
        ("106:62", "[u8]"),
        ("110:58", "[i8]"),
    ];
    let mut said: Vec<String> = sizes.map(|(at, ty)| size_unknown(at, ty)).into();
    let errors = sizes.len();
    said.push(format!("error: could not compile `not_placeholder_no_size` (lib) due to {errors} previous errors"));
    refuses("not_placeholder_no_size", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Asking Rust whether each pointer has a size costs a crate no word, under `#![deny(warnings)]`: of a pointer to a
/// struct with a lifetime that is written without one, `*const Bar`, which a parameter takes, to `Option<&u8>`, to a
/// tuple with a reference; of a pointer a kernel returns; of a kernel that never returns; of a kernel deprecated, by
/// `#[deprecated]` or by `cfg_attr`, or configured out, by `#[cfg]` or by `cfg_attr`. So it does in an x86 kernel,
/// plain, of compile-time arguments, on a grid, and on a grid of compile-time arguments; and in a GPU kernel, plain, of
/// compile-time arguments and cooperative.
#[test]
fn a_kernel_with_a_pointer_builds_without_a_word_of_whatever_kind_it_is() -> Result {
    builds_quietly("pointer_checks")?;
    Ok(())
}

/// A generic is a value, so one that is a type is refused where it is: `<T>`, at the `T`, and `impl` in a
/// parameter's type or the result's, wherever in it, at the first `impl`: in a parameter it makes the function
/// generic over a type, and in the result it hides one. So it is by value, in a pointer's type and in a type
/// that holds one, in a parameter and in the result, for each kind of kernel, and for `impl ?Sized`, a pointer
/// to which Rust passes in two words. The macro writes nothing else for the module, so Rust says nothing of its
/// own, nor of a call to a kernel, and a kernel of instances is said once.
#[test]
fn a_generic_that_is_a_type_is_refused_at_its_token() -> Result {
    let generics =
        |place: &str| format!("src/lib.rs:{place}: error: a function's generics are values, as in `<const N: usize>`");
    refuses(
        "type_generics",
        &[
            &generics("8:37"),
            &generics("15:47"),
            &generics("23:63"),
            &generics("30:47"),
            &generics("39:63"),
            &generics("47:49"),
            &generics("57:63"),
            &generics("66:48"),
            &generics("73:57"),
            &generics("80:54"),
            &generics("87:48"),
            &generics("94:52"),
            &generics("101:53"),
            &generics("109:69"),
            &generics("116:50"),
            &generics("123:57"),
            &generics("130:54"),
            "error: could not compile `type_generics` (lib) due to 17 previous errors",
        ],
    )?;
    Ok(())
}

/// An `impl` makes a function generic in its parameters and its result alone. In the type of a variable, a
/// const or a static it is said as it was: the x86 target takes no such variable, Rust takes no `impl` in a
/// const's type, at the const and again at a kernel that reads it, and the PTX target takes no such memory.
#[test]
fn impl_in_the_type_of_a_variable_a_const_or_a_static_is_said_as_it_was() -> Result {
    refuses(
        "type_impls",
        &[
            "src/lib.rs:6:16: error: x86 variables are `gpr`, `ymm`, `xmm` and memory, \
             `local<..>` or `shared<..>`; not `impl Copy`",
            "src/lib.rs:22:30: error: this is an integer, not impl Copy",
            "src/lib.rs:31:15: error: memory holds `b8` to `b128`, `u8` to `u64`, `s8` to `s64`, `f16`, `f16x2`, \
             `bf16`, `bf16x2`, `tf32`, `f32` and `f64`; not `impl Copy`",
            "src/lib.rs:13:18: error[E0562]: `impl Trait` is not allowed in const types",
            "src/lib.rs:22:18: error[E0562]: `impl Trait` is not allowed in const types",
            "error: could not compile `type_impls` (lib) due to 5 previous errors",
        ],
    )?;
    Ok(())
}

/// A number's name that the module gives another type is Rust's error at the type, once: kernite reads the number the
/// name says, and the macros ask Rust whether the type is that number. The names are given by a `use` of a `pub type`
/// of the crate's root, and of a module of aliases, to the type of another number; in each parameter and result of an
/// x86 kernel, plain, of compile-time arguments or on a grid, and in each parameter of a GPU kernel the same,
/// cooperative where x86's is on a grid; and in the elements of an array by reference.
#[test]
fn a_number_named_as_another_type_is_refused_at_the_type_whatever_the_kernel_is() -> Result {
    let numbers = [
        // `u64` and `f64`, which the crate's root gives and a module takes by a `use`: `id` takes
        // a `u64`, and `twice` takes and gives back an `f64`.
        ("36:41", "u64", "u32"),
        ("40:44", "f64", "f32"),
        ("40:52", "f64", "f32"),
        // An x86 kernel, plain: a parameter of each number it takes.
        ("51:12", "f32", "f64"),
        ("52:12", "f64", "f32"),
        ("53:12", "usize", "isize"),
        ("54:12", "isize", "usize"),
        ("55:12", "u64", "i64"),
        ("56:12", "i64", "u64"),
        // The same, a result of each number it gives back, and `bool`.
        ("61:58", "f32", "f64"),
        ("62:58", "f64", "f32"),
        ("63:60", "usize", "isize"),
        ("64:60", "isize", "usize"),
        ("65:58", "u64", "i64"),
        ("66:58", "i64", "u64"),
        ("67:58", "u32", "i32"),
        ("68:58", "i32", "u32"),
        ("69:58", "u16", "i16"),
        ("70:58", "i16", "u16"),
        ("71:57", "u8", "i8"),
        ("72:57", "i8", "u8"),
        ("73:59", "bool", "u8"),
        // An x86 kernel of compile-time arguments: a parameter of each number.
        ("82:12", "f32", "f64"),
        ("83:12", "f64", "f32"),
        ("84:12", "usize", "isize"),
        ("85:12", "isize", "usize"),
        ("86:12", "u64", "i64"),
        ("87:12", "i64", "u64"),
        // A result of three of them.
        ("93:74", "f32", "f64"),
        ("95:73", "u8", "i8"),
        ("97:75", "bool", "u8"),
        // An x86 kernel on a grid, plain and of compile-time arguments.
        ("105:12", "f32", "f64"),
        ("106:12", "f64", "f32"),
        ("107:12", "usize", "isize"),
        ("108:12", "isize", "usize"),
        ("109:12", "u64", "i64"),
        ("110:12", "i64", "u64"),
        ("117:67", "f32", "f64"),
        ("117:75", "u64", "i64"),
        // A GPU kernel, plain: a parameter of each number it takes.
        ("128:12", "u8", "i8"),
        ("129:12", "u16", "i16"),
        ("130:12", "u32", "i32"),
        ("131:12", "u64", "i64"),
        ("132:12", "i8", "u8"),
        ("133:12", "i16", "u16"),
        ("134:12", "i32", "u32"),
        ("135:12", "i64", "u64"),
        ("136:12", "usize", "isize"),
        ("137:12", "isize", "usize"),
        ("138:12", "f32", "f64"),
        ("139:12", "f64", "f32"),
        // A GPU kernel of compile-time arguments, a cooperative one, and a cooperative one of arguments.
        ("144:69", "u8", "i8"),
        ("144:76", "f64", "f32"),
        ("148:58", "u32", "i32"),
        ("148:66", "f32", "f64"),
        ("153:78", "i64", "u64"),
        // A name for a type wider than the number: Rust would pass eight bytes where the kernel reads four.
        ("167:78", "u32", "u64"),
        // An array by reference of a number of another type.
        ("178:40", "f32", "f64"),
        ("178:59", "u8", "i8"),
    ];
    let mut said: Vec<String> = numbers.map(|(at, number, found)| not_the_number(at, number, found)).into();
    said.push(format!("error: could not compile `number_names` (lib) due to {} previous errors", numbers.len()));
    refuses("number_names", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// The same in kernels kernite refuses: kernite says what is wrong where it is, in the kernel, and
/// Rust says what it finds at the type, in the stub the macros leave for each, once.
#[test]
fn a_number_named_as_another_type_is_refused_at_the_type_in_a_kernel_kernite_refuses() -> Result {
    let pointer = format!("src/lib.rs:50:36: error: {}", takes_pointer("*const u8"));
    let kernite = [
        // An x86 kernel kernite refuses for a body that names a variable it has not: a plain one, one of compile-time
        // arguments, which it says once for each instance, one on a grid, and one on a grid of arguments.
        "src/lib.rs:23:13: error: `y` is not defined",
        "src/lib.rs:27:13: error: `y` is not defined",
        "src/lib.rs:32:13: error: in `tiles::<1>`: `y` is not defined",
        "src/lib.rs:32:13: error: in `tiles::<2>`: `y` is not defined",
        "src/lib.rs:37:13: error: `y` is not defined",
        "src/lib.rs:43:13: error: in `together_tiles::<1>`: `y` is not defined",
        "src/lib.rs:43:13: error: in `together_tiles::<2>`: `y` is not defined",
        // One whose `extern` it does not know, and one that is not `unsafe`.
        "src/lib.rs:46:23: error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \
         \"ptx-kernel\"` ones, for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \"C\"` \
         is none of these",
        &pointer,
        // A GPU kernel: a plain one, one of compile-time arguments, and a cooperative one.
        "src/lib.rs:60:24: error: `y` is not defined",
        "src/lib.rs:65:24: error: in `tiles::<1>`: `y` is not defined",
        "src/lib.rs:65:24: error: in `tiles::<2>`: `y` is not defined",
        "src/lib.rs:70:24: error: `y` is not defined",
    ];
    let numbers = [
        // An x86 kernel kernite refuses, plain: the parameters and the result, and a `bool`.
        ("22:44", "f32", "f64"),
        ("22:52", "usize", "isize"),
        ("22:62", "u64", "i64"),
        ("22:70", "f64", "f32"),
        ("26:49", "u64", "i64"),
        ("26:57", "bool", "u8"),
        // One of compile-time arguments, said once and not for each instance.
        ("31:60", "f32", "f64"),
        ("31:68", "u64", "i64"),
        ("31:76", "usize", "isize"),
        // One on a grid, and one on a grid of arguments.
        ("35:47", "f32", "f64"),
        ("35:55", "u64", "i64"),
        ("41:69", "f64", "f32"),
        // One whose `extern` kernite does not know, and one that is not `unsafe`.
        ("46:43", "u64", "i64"),
        ("46:51", "f64", "f32"),
        ("50:50", "f32", "f64"),
        ("50:58", "f32", "f64"),
        // A GPU kernel kernite refuses: a plain one, one of compile-time arguments and a cooperative one.
        ("59:48", "u32", "i32"),
        ("59:56", "f64", "f32"),
        ("59:64", "u8", "i8"),
        ("64:62", "u64", "i64"),
        ("69:51", "f32", "f64"),
    ];
    let mut said: Vec<String> = kernite.map(String::from).into();
    said.extend(numbers.map(|(at, number, found)| not_the_number(at, number, found)));
    said.push(format!("error: could not compile `number_names_refused` (lib) due to {} previous errors", said.len()));
    refuses("number_names_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A number's name that the module gives a type with no size, `u8` a slice, is Rust's error at the type: that it is not
/// the number, and that its size cannot be known. It is Rust's at the type alone. The code the macros write for the
/// kernel itself, an instance, a dispatcher or a launcher, takes the number and not the name, so it makes no value of
/// the type, which Rust would say has no size at the module's attribute, where nothing can be mended. So it is in an
/// x86 kernel with the number as its result or its parameter, and in a GPU kernel with it as a parameter: plain, of
/// compile-time arguments, on a grid on x86 and cooperative on a GPU, either of compile-time arguments too, and one
/// kernite refuses. A type with a size that is not `Copy`, `String`, is only that it is not the number, in an x86
/// kernel on a grid and in a GPU one.
#[test]
fn a_number_named_as_a_type_with_no_size_is_refused_at_the_type_and_not_at_the_attribute() -> Result {
    let mut said: Vec<String> =
        ["src/lib.rs:33:13: error: `y` is not defined", "src/lib.rs:60:24: error: `y` is not defined"]
            .map(String::from)
            .into();
    // Rust says of a type with no size that it is not the number, then that its size cannot be known.
    let slice = |at: &str, number: &str| {
        let found = format!("[{number}]");
        [not_the_number(at, number, &found), size_unknown(at, &found)]
    };
    // An x86 kernel with the number as its result: plain, of compile-time arguments and refused.
    said.extend(slice("23:52", "u8"));
    said.extend(slice("28:66", "u8"));
    said.extend(slice("32:54", "u8"));
    // An x86 kernel with the number as its parameter.
    said.extend(slice("36:48", "usize"));
    // A GPU kernel with the number as its parameter: plain, of compile-time arguments, cooperative and
    // refused.
    said.extend(slice("45:48", "u8"));
    said.extend(slice("50:62", "u8"));
    said.extend(slice("55:51", "u8"));
    said.extend(slice("59:50", "u8"));
    // An x86 kernel with the number as its parameter: of compile-time arguments, on a grid, on a grid of compile-time
    // arguments, and one on a grid whose number is a `String`.
    said.extend(slice("76:58", "usize"));
    said.extend(slice("80:47", "usize"));
    said.extend(slice("86:67", "usize"));
    said.push(not_the_number("91:44", "f64", "String"));
    // A GPU kernel with the number as its parameter: cooperative of compile-time arguments, and one whose
    // number is a `String`.
    said.extend(slice("104:71", "u8"));
    said.push(not_the_number("108:48", "u16", "String"));
    // Each line is said once, so the count is the lines' own.
    said.push(format!("error: could not compile `number_names_unsized` (lib) due to {} previous errors", said.len()));
    refuses("number_names_unsized", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A number written as a primitive's path, `core::primitive::u64`, is the number wherever a type is written, as Rust
/// has it: a module of kernels by the paths, in the four spellings Rust has, builds without a word, each kernel is
/// called as the same kernel by its names is, with the same result, and its listing, or its PTX but for the lines of
/// Rust it names, is the one of the kernel by its names. The tests the fixture holds run the kernels, the GPU ones on
/// the GPU, which they skip where there is none.
#[test]
fn a_kernel_typed_by_primitive_paths_builds_and_runs_as_the_kernel_typed_by_names() -> Result {
    let printed = runs_quietly(&["test"], "primitive_paths")?;
    assert!(
        printed.contains("test result: ok. 4 passed"),
        "fixtures/primitive_paths.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A constant named by a primitive's path, `core::primitive::u32::MAX`, is the constant its name gives, `u32::MAX`, as
/// Rust has it: in a const, a static's data, a compile-time argument, the values an instance lists, and a kernel's
/// operand, in the four spellings Rust has. A module of kernels by the paths builds without a word, each kernel is
/// called as the same kernel by the names is, with the same result, and its listing, or its PTX but for the lines of
/// Rust it names, is the one of the kernel by the names. The tests the fixture holds run the kernels, the GPU ones on
/// the GPU, which they skip where there is none.
#[test]
fn a_constant_named_by_primitive_paths_builds_and_gives_the_value_the_names_give() -> Result {
    let printed = runs_quietly(&["test"], "primitive_paths_values")?;
    assert!(
        printed.contains("test result: ok. 4 passed"),
        "fixtures/primitive_paths_values.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A constant of `core::f32::consts` or `core::f64::consts` named by Rust's own path, `std::f32::consts::LOG2_E`, in
/// the four spellings Rust has and with names written raw, and a float's own constant, `f64::EPSILON`, is Rust's
/// value, bit for bit: in a const, a static's data, a kernel's operand and a helper's, on x86 and on a GPU. Rust
/// builds the module without a word. So does a const of a module of consts that a module of kernels takes, in a module
/// that gives `std` another meaning: Rust reads the path where the consts are. The halves' constants, `f16::MAX` and
/// `bf16::EPSILON`, are kernite's own, which Rust is not asked of. The path without its root, `f32::consts::LOG2_E`, is
/// Rust's where the module has `use std::f32;`, and then kernite takes it too. The tests the fixture holds run the
/// kernels, the GPU ones on the GPU, which they skip where there is none.
#[test]
fn a_constant_named_by_rusts_path_builds_and_gives_the_value_rust_gives() -> Result {
    let printed = runs_quietly(&["test"], "consts_paths")?;
    assert!(
        printed.contains("test result: ok. 6 passed"),
        "fixtures/consts_paths.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A path to a constant that Rust has not is Rust's error alone, at the path: `f32::consts::LOG2_E`, which Rust has
/// only after `use std::f32;`, is "ambiguous associated type" in a const, a static's data and a kernel's operand, on
/// x86 and on a GPU, and in a helper two kernels call, which Rust says once. kernite takes the path for Rust to refuse
/// it, and says nothing.
#[test]
fn a_constant_path_without_its_root_is_rusts_error_alone_at_the_path() -> Result {
    let ambiguous = |at: &str| format!("src/lib.rs:{at}: error[E0223]: ambiguous associated type");
    let mut said: Vec<String> = ["9:29", "10:43", "14:24", "25:22", "41:46", "45:26", "50:20"].map(ambiguous).into();
    // Cargo counts each time Rust says it, and prints it once: the const's path is read again by the check that kernite
    // writes at it, and a helper's path is checked once for each of the two kernels that call it, in both modules.
    said.push(format!(
        "error: could not compile `consts_paths_refused` (lib) due to {} previous errors",
        said.len() + 3
    ));
    refuses("consts_paths_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A module that gives `std` another meaning, `use crate::fake as std;`, has Rust say that it cannot find `f32` in it,
/// at the name Rust cannot find, in each path to a constant that begins with `std`: in a const, a static's data and a
/// kernel's operand on x86 and on a GPU. It says nothing of `::std`, the crate whatever the module gives. kernite says
/// nothing.
#[test]
fn a_constant_path_through_a_std_the_module_gives_another_meaning_is_rusts_error_alone() -> Result {
    let missing =
        |at: &str| format!("src/lib.rs:{at}: error[E0433]: cannot find `f32` in `std`: could not find `f32` in `std`");
    let mut said: Vec<String> = ["14:34", "15:71", "22:27", "35:25"].map(missing).into();
    // Cargo counts each time Rust says it, and prints it once: the const's path is read again by the check that kernite
    // writes at it.
    said.push(format!("error: could not compile `consts_paths_std` (lib) due to {} previous errors", said.len() + 1));
    refuses("consts_paths_std", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A module that gives `std` or `core`, or `f32` or `f64`, a meaning of its own, `use crate::fake_std as std;`, where
/// the meaning has a constant of its own at the path, has Rust say, at the path, that it is not the constant kernite
/// takes, with the bits kernite took and the path that is: in a const, a static's data and a kernel's operand on x86,
/// and in a GPU's static's data and operand. So Rust says it of a const that kernite works out itself, as of an
/// operand, and of no path in a kernel that `cfg` leaves out. kernite says nothing else: it takes the constant that the
/// path names where nothing gives its names another meaning.
#[test]
fn a_constant_path_that_the_module_gives_a_constant_of_its_own_is_refused_at_the_path() -> Result {
    let refused = |(at, path, bits, write, module): (&str, &str, &str, &str, &str)| {
        format!(
            "src/lib.rs:{at}: error[E0080]: evaluation panicked: `{path}` is not Rust's constant, which kernite takes, \
             with the bits {bits}: a name in the path means another thing in this module; write `{write}`: evaluation \
             of `{module}::_::_` failed here"
        )
    };
    let (pi, e) = ("0x40490fdb", "0x4005bf0a8b145769");
    let (core_pi, core_e) = ("::core::f32::consts::PI", "::core::f64::consts::E");
    let said: Vec<String> = [
        // `std` on x86: a static's data, a const and an operand.
        ("37:43", "std::f64::consts::E", e, core_e, "std_x86"),
        ("36:27", "std::f32::consts::PI", pi, core_pi, "std_x86"),
        ("44:22", "std::f32::consts::PI", pi, core_pi, "std_x86"),
        // `std` on a GPU: a static's data and an operand.
        ("53:46", "std::f64::consts::E", e, core_e, "std_gpu"),
        ("57:20", "std::f32::consts::PI", pi, core_pi, "std_gpu"),
        // `f32`, which the module names a module of its own, on x86: a const and an operand; and on a GPU: an operand.
        ("68:27", "f32::consts::PI", pi, core_pi, "f32_x86"),
        ("75:22", "f32::consts::PI", pi, core_pi, "f32_x86"),
        ("86:20", "f32::consts::PI", pi, core_pi, "f32_gpu"),
        // `core` on x86: a const and an operand; and `f64`, which the module names a module of its own, on a GPU: an
        // operand.
        ("104:27", "core::f64::consts::E", e, core_e, "core_x86"),
        ("111:22", "core::f64::consts::E", e, core_e, "core_x86"),
        ("123:20", "f64::consts::E", e, core_e, "f64_gpu"),
    ]
    .map(refused)
    .into_iter()
    .chain(["error: could not compile `consts_paths_shadowed` (lib) due to 11 previous errors".to_string()])
    .collect();
    refuses("consts_paths_shadowed", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A path through the primitive, `core::primitive::f32::consts::PI`, is no path of Rust's: `core::primitive::f32` is
/// the type, which has no `consts`. Rust says "ambiguous associated type" of it, at the path, as it says of the path in
/// a const of its own: in a const, a static's data and a kernel's operand, on x86 and on a GPU, in a module that has
/// `use std::f32;`, which Rust's own path `f32::consts::PI` uses, and in one that has not. kernite takes the path as it
/// is written, for Rust to refuse it, and says nothing.
#[test]
fn a_path_through_the_primitive_is_rusts_error_alone_at_the_path() -> Result {
    let ambiguous = |at: &str| format!("src/lib.rs:{at}: error[E0223]: ambiguous associated type");
    let mut said: Vec<String> = ["8:24", "16:27", "17:43", "24:22", "32:46", "36:20"].map(ambiguous).into();
    // Cargo counts each time Rust says it, and prints it once: the const's path is read again by the check that kernite
    // writes at it.
    said.push(format!(
        "error: could not compile `consts_paths_primitive` (lib) due to {} previous errors",
        said.len() + 1
    ));
    refuses("consts_paths_primitive", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A path that names no constant kernite knows is kernite's error alone, at the path, and Rust is not asked of it: a
/// name the modules have not, a type that has none, one that Rust has, deprecated, in a module of the type,
/// `std::u32::MAX`, and a number's own constant that kernite has no value for, `f32::NAN`; in a kernel's operand on x86
/// and on a GPU, in a GPU static's data, and in a helper's.
#[test]
fn a_path_that_names_no_constant_kernite_knows_is_kernites_error_alone_at_the_path() -> Result {
    let unknown =
        |(at, path): (&str, &str)| format!("src/lib.rs:{at}: error: `{path}` is not a constant kernite knows");
    let mut said: Vec<String> = [
        // x86: a name, a type, a legacy path and a type's constant.
        ("12:16", "::core::f64::consts::NOPE"),
        ("18:16", "f16::consts::PI"),
        ("24:16", "std::u32::MAX"),
        ("30:16", "f32::NAN"),
        // A GPU: a static's data, a kernel's operand, and the helper that the second kernel calls.
        ("38:46", "::std::f64::consts::PHI"),
        ("47:20", "std::u32::MAX"),
        ("42:26", "core::f32::consts::INFINITY"),
    ]
    .map(unknown)
    .into();
    said.push(format!("error: could not compile `consts_paths_unknown` (lib) due to {} previous errors", said.len()));
    refuses("consts_paths_unknown", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A constant of the two modules that Rust has unstable, `std::f32::consts::SQRT_3`, is Rust's error alone, at the
/// path, that the library feature is unstable: in a const, a static's data and a kernel's operand, on x86 and on a GPU,
/// and in a helper two kernels call, which Rust says once. kernite takes the path, with the value Rust's nightly gives,
/// and says nothing.
#[test]
fn an_unstable_constant_is_rusts_error_alone_at_the_path() -> Result {
    let gated =
        |at: &str| format!("src/lib.rs:{at}: error[E0658]: use of unstable library feature `more_float_constants`");
    let mut said: Vec<String> = ["9:29", "10:43", "14:24", "25:22", "41:46", "45:26", "50:20"].map(gated).into();
    // Cargo counts each time Rust says it, and prints it once, as for `consts_paths_refused`.
    said.push(format!(
        "error: could not compile `consts_paths_unstable` (lib) due to {} previous errors",
        said.len() + 3
    ));
    refuses("consts_paths_unstable", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A module of consts is one Rust reads, as a module of kernels is, so kernite takes in it the paths that Rust refuses:
/// a path without its root, one through the primitive, and an unstable constant. Rust says what is wrong with each,
/// once, at the path, in the consts, and kernite says nothing, there or in the kernels, on x86 and on a GPU, that take
/// them.
#[test]
fn a_module_of_consts_takes_the_paths_rust_refuses_as_a_module_of_kernels_does() -> Result {
    refuses(
        "consts_paths_given",
        &[
            "src/lib.rs:10:31: error[E0658]: use of unstable library feature `more_float_constants`",
            "src/lib.rs:8:31: error[E0223]: ambiguous associated type",
            "src/lib.rs:9:30: error[E0223]: ambiguous associated type",
            "error: could not compile `consts_paths_given` (lib) due to 3 previous errors",
        ],
    )?;
    Ok(())
}

/// A path that the place does not take is kernite's error alone, at the type, in the words it has for the same type by
/// its name; a primitive is named by its name, and any other path is quoted as written. Rust says of a compile-time
/// argument's type what it says of the name, once, at the type: it is no type for a const generic. It says nothing of
/// a kernel kernite refuses, as it says nothing of the name. So it is of a compile-time argument, a parameter, a
/// result and a variable of an x86 kernel and a GPU kernel, in the four kinds of type: a primitive the place does not
/// take, a type of the crate's, a `type` of the crate's for `u64`, and a path that names no primitive.
#[test]
fn a_path_that_names_no_type_the_place_takes_is_kernites_error_alone_at_the_type() -> Result {
    let compile_time = |at: &str, ty: &str| {
        format!(
            "src/lib.rs:{at}: error: a function that names an ABI takes integers and `bool`s at compile time, as \
             Rust's const generics are; `{ty}` is neither"
        )
    };
    let x86_variable = |at: &str, ty: &str| {
        format!(
            "src/lib.rs:{at}: error: x86 variables are `gpr`, `ymm`, `xmm` and memory, `local<..>` or `shared<..>`; \
             not `{ty}`"
        )
    };
    let gpu_variable = |at: &str, ty: &str| {
        format!(
            "src/lib.rs:{at}: error: PTX variables are `pred`, `b8` to `b128`, `u8` to `u64`, `s8` to `s64`, `f16`, \
             `f16x2`, `bf16`, `bf16x2`, `tf32`, `f32` and `f64`, not `{ty}`"
        )
    };
    let forbidden = |at: &str, ty: &str| {
        format!("src/lib.rs:{at}: error: `{ty}` is forbidden as the type of a const generic parameter")
    };
    let mut said = vec![
        // x86, by the paths.
        compile_time("31:49", "f32"),
        compile_time("35:50", "crate::Word"),
        x86_takes("38:48", "", "str"),
        x86_takes("39:49", "", "char"),
        x86_takes("40:49", "", "u128"),
        x86_takes("41:49", "", "crate::Word"),
        x86_takes("42:49", "", "crate::Wide"),
        x86_takes("43:48", "", "core::primitive::u64::MAX"),
        x86_takes("44:47", "", "my::core::primitive::u64"),
        x86_takes("45:48", "", "core::primitive::f16"),
        x86_gives("46:75", "", "i128"),
        x86_variable("48:17", "str"),
        // x86, by the names.
        compile_time("58:49", "f32"),
        compile_time("62:50", "Word"),
        x86_takes("65:48", "", "str"),
        x86_takes("66:49", "", "char"),
        x86_takes("67:49", "", "u128"),
        x86_takes("68:49", "", "Word"),
        x86_takes("69:49", "", "Wide"),
        x86_gives("70:58", "", "i128"),
        x86_variable("72:17", "str"),
        // A GPU, by the paths.
        compile_time("80:53", "f32"),
        gpu_takes("83:52", "", "str"),
        gpu_takes("84:53", "", "char"),
        gpu_takes("85:53", "", "u128"),
        gpu_takes("86:53", "", "crate::Word"),
        gpu_takes("87:53", "", "crate::Wide"),
        gpu_takes("88:52", "", "core::primitive::f16"),
        gpu_returns("89:79", "", "i128"),
        gpu_variable("91:16", "char"),
        // A GPU, by the names.
        compile_time("101:53", "f32"),
        gpu_takes("104:52", "", "str"),
        gpu_takes("105:53", "", "char"),
        gpu_takes("106:53", "", "u128"),
        gpu_takes("107:53", "", "Word"),
        gpu_takes("108:53", "", "Wide"),
        gpu_returns("109:62", "", "i128"),
        gpu_variable("111:16", "char"),
        // Rust's, of a compile-time argument's type, by the paths and by the names.
        forbidden("31:52", "f32"),
        forbidden("35:53", "Word"),
        forbidden("58:52", "f32"),
        forbidden("62:53", "Word"),
        forbidden("80:56", "f32"),
        forbidden("101:56", "f32"),
    ];
    said.push(format!(
        "error: could not compile `primitive_paths_refused` (lib) due to {} previous errors",
        said.len()
    ));
    refuses("primitive_paths_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A reference with a lifetime to a primitive by its path, `&'static ::core::primitive::u8`, is `&'static u8` to
/// kernite: a lifetime's name begins no path, so the path after it is a primitive's, from the root or not. A kernel
/// takes no reference, so kernite refuses it in its own words, by the primitive's name, as it does the same type
/// written by the name, and Rust says no more. So it is of a lifetime that a binder declares,
/// `for<'a> fn(&'a ::std::primitive::u8) -> &'a ::std::primitive::u16`, on x86 and on a GPU.
#[test]
fn a_primitive_written_as_a_path_after_a_lifetime_is_the_primitive_in_kernites_error() -> Result {
    let mut said = vec![
        // x86, by the paths and by the names.
        x86_takes("9:45", "", "&'static u8"),
        x86_takes("10:44", "", "&'static u8"),
        x86_takes("11:44", "", "&'static u8"),
        x86_takes("12:44", "", "for<'a> fn(&'a u8) -> &'a u16"),
        x86_takes("13:50", "", "for<'a> fn(&'a u8) -> &'a u16"),
        // A GPU, by the paths and by the names.
        gpu_takes("19:49", "", "&'static str"),
        gpu_takes("20:48", "", "&'static str"),
        gpu_takes("21:48", "", "&'static str"),
    ];
    said.push(format!(
        "error: could not compile `primitive_paths_lifetimes` (lib) due to {} previous errors",
        said.len()
    ));
    refuses("primitive_paths_lifetimes", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A lifetime before a path from the root that is no primitive's, `&'static ::core::ffi::CStr`, keeps its space in
/// kernite's error, as it does before any other path, `&'static core::ffi::CStr`: for the parameter of an x86 kernel
/// and of a GPU kernel, and for a function type's parameter, `for<'a> fn(&'a ::core::ffi::CStr)`.
#[test]
fn a_lifetime_keeps_its_space_before_a_path_from_the_root_in_kernites_error() -> Result {
    let mut said = vec![
        // x86, by a path from the root and by one that is not, and in a function type's parameter.
        x86_takes("6:45", "", "&'static ::core::ffi::CStr"),
        x86_takes("10:44", "", "&'static core::ffi::CStr"),
        x86_takes("14:44", "", "for<'a> fn(&'a ::core::ffi::CStr)"),
        // A GPU.
        gpu_takes("21:49", "", "&'static ::core::ffi::CStr"),
    ];
    said.push(format!("error: could not compile `lifetime_root` (lib) due to {} previous errors", said.len()));
    refuses("lifetime_root", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A module that gives `core` or `std` another meaning, `use crate::fake as core;`, has Rust say that a number written
/// as its path is not the number, as it says it of the number's name that a module gives another type: at the type,
/// once, for each parameter and result of an x86 kernel and each parameter of a GPU kernel. A pointer's type is not
/// asked of, as it is not for the name, and a path from the root, `::core::primitive::u64`, is the crate `core`
/// whatever the module gives, so Rust says nothing of it.
#[test]
fn a_number_written_as_a_path_through_a_core_the_module_gives_another_meaning_is_rusts_error_at_the_type() -> Result {
    let mut said: Vec<String> = [
        // x86, by the paths: a parameter and a result, a float, and a float whose result is from the root.
        ("31:43", "u64", "u32"),
        ("31:68", "u64", "u32"),
        ("34:45", "f32", "f64"),
        // x86, by the names: the same.
        ("50:43", "u64", "u32"),
        ("50:51", "u64", "u32"),
        ("53:45", "f32", "f64"),
        ("53:53", "f32", "f64"),
        // A GPU by the paths and by the names: a parameter.
        ("66:47", "u32", "u64"),
        ("77:47", "u32", "u64"),
    ]
    .map(|(at, number, found)| not_the_number(at, number, found))
    .into();
    said.push(format!(
        "error: could not compile `primitive_paths_shadowed` (lib) due to {} previous errors",
        said.len()
    ));
    refuses("primitive_paths_shadowed", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// The types that a helper's or an `extern "ptx-func"` function's signature names are shown to Rust whole where a
/// kernel does not compile, when they are written as primitives' paths: `::core::primitive::u64` in a compile-time
/// argument, a parameter and a result, behind a pointer, in an array and in a tuple; and a path to a type of the
/// crate's, `crate::Word`. Rust says nothing of them, as it says nothing of the same types by their names. kernite
/// says its own error once for each module, at the kernel that does not compile. Some lists of compile-time
/// arguments end with a comma, which is no type to show Rust.
#[test]
fn rust_says_nothing_of_a_helper_or_a_function_typed_by_primitive_paths() -> Result {
    refuses(
        "primitive_paths_helpers",
        &[
            "src/lib.rs:16:13: error: `y` is not defined",
            "src/lib.rs:39:13: error: `y` is not defined",
            "src/lib.rs:59:28: error: `y` is not defined",
            "src/lib.rs:88:28: error: `y` is not defined",
            "error: could not compile `primitive_paths_helpers` (lib) due to 4 previous errors",
        ],
    )?;
    Ok(())
}

/// An x86 kernel takes and gives back no `f16`, which only a GPU has: kernite refuses it at the type, once for each
/// instance. Rust says no more. It does not say that its `f16` is unstable, as it says wherever the type is named,
/// though the macros leave a stub for the kernel. Nor does it say, at a call of the kernel, that the `f16` the kernel
/// gives back is not the number the caller reads. So it is in a parameter and in a result, of a kernel plain, of
/// compile-time arguments, on a grid, and on a grid of compile-time arguments, and at a call of each. So it is of a
/// `bf16`, which Rust has not.
#[test]
fn an_x86_kernel_that_takes_or_gives_back_a_half_is_kernites_error_alone() -> Result {
    let mut said = vec![];
    for (ty, [plain, tiles, together, together_tiles, result, tiles_result]) in [
        ("f16", ["8:44", "13:58", "17:47", "23:67", "28:53", "33:73"]),
        ("bf16", ["40:44", "45:58", "49:47", "55:67", "60:53", "65:73"]),
    ] {
        said.push(x86_takes(plain, "", ty));
        said.extend([1, 2].map(|n| x86_takes(tiles, &instance("tiles", n), ty)));
        said.push(x86_takes(together, "", ty));
        said.extend([1, 2].map(|n| x86_takes(together_tiles, &instance("together_tiles", n), ty)));
        said.push(x86_gives(result, "", ty));
        said.extend([1, 2].map(|n| x86_gives(tiles_result, &instance("tiles_result", n), ty)));
    }
    said.push(format!("error: could not compile `halves_refused` (lib) due to {} previous errors", said.len()));
    refuses("halves_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A pointer to an `f16` is a pointer, which an x86 kernel takes whatever it points to: kernite says
/// nothing of it, and Rust's word that its `f16` is unstable is the only one, said once, at the type, in
/// a kernel of every kind, in a parameter and in a result.
#[test]
fn a_pointer_to_an_f16_in_an_x86_kernel_is_rusts_error_alone() -> Result {
    let unstable = |place: &str| format!("src/lib.rs:{place}: error[E0658]: the type `f16` is unstable");
    refuses(
        "halves_pointers",
        &[
            &unstable("7:49"),
            &unstable("12:63"),
            &unstable("16:52"),
            &unstable("22:72"),
            &unstable("27:58"),
            &unstable("32:78"),
            "error: could not compile `halves_pointers` (lib) due to 6 previous errors",
        ],
    )?;
    Ok(())
}

/// A GPU kernel takes an `f16` and a `bf16`, by value and by pointer, written plain or raw, `r#f16`: Rust builds
/// the crate without a word, the launcher takes kernite-cuda's two, and the tests the fixture holds run each
/// kernel and read back what it wrote. They skip where there is no GPU.
#[test]
fn a_gpu_kernel_takes_the_halves_as_kernite_cuda_has_them() -> Result {
    let printed = runs_quietly(&["test"], "halves_gpu")?;
    assert!(
        printed.contains("test result: ok. 2 passed"),
        "fixtures/halves_gpu.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A GPU kernel with instructions of the families of `sm_100`, `sm_110` and `sm_120` alone: Rust builds the crate
/// without a word, and the fixture's test runs the kernel on a GPU of one of them, through its target, or sees the load
/// refuse the module on any other GPU. It skips where there is no GPU.
#[test]
fn a_gpu_kernel_of_a_familys_instructions_runs_on_the_family_alone() -> Result {
    let printed = runs_quietly(&["test"], "own_gpu")?;
    assert!(
        printed.contains("test result: ok. 1 passed"),
        "fixtures/own_gpu.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A type an x86 kernel takes or gives back that kernite refuses is kernite's error alone, at the type, once for each
/// instance: `f128`, an `f16` in an array, a tuple or behind a reference, `!` as a parameter, and a type with no size,
/// `[u64]`, `str` or `dyn Fn()`. Rust does not say that the type is unstable or has no size, as it says wherever the
/// type is named, though the macros leave a stub for the kernel. Nor does it say, at a call of the kernel, that a value
/// is not the type, or that the result is not the type the caller reads. So it is for a parameter, of a kernel plain,
/// of compile-time arguments, on a grid, and on a grid of compile-time arguments; for a result, of a kernel plain and
/// of compile-time arguments; and for several parameters, of which kernite says the first it refuses. A type of the
/// crate's is refused so too, alone or beside an `f16`, though the module imports it. So is a type with an `f16` and a
/// `!` deep in it, `Option<fn(Vec<f16>) -> !>`, and one a macro writes, `gone!()`, whose `!` is not the type. So is a
/// type that holds tokens that are no types, which the macros leave as written: a `!` that is an operator, in an
/// array's length, `[u8; !0usize & 3]` and `[u8; (1 != 2) as usize]`, or in a block, `Marker<{ !0usize & 3 }>`; and an
/// `f16` or an `f128` that is a name, among a macro's arguments, `named!(f16)`, as a function pointer's parameter,
/// `fn(f16: u8)`, or `fn(f16: ::core::primitive::u8)` where its type is a path from the root, as the first segment of a
/// path, `f128::X` for a module named so, and `f16::X` and `f128::X` where no module so named is in scope, as a later
/// segment of a path, `core::primitive::f16`, as the name of a macro, `f16!()`, or as the whole length of an array, a
/// const's name, `[u8; f16]`, which kernite says is not defined; of a kernel plain and of compile-time arguments.
/// kernite says the parameter's type `::core::primitive::u8` as it says `u8`, so both `fn` types are `fn(f16: u8)` in
/// its words. So is a type of the crate's named `f16` or `f128`, which the module imports, taken as `f16`, `f128`,
/// `[f16; 4]` or `self::f16`: Rust finds the type, so it does not call the import unused.
#[test]
fn an_x86_kernel_that_takes_or_gives_back_a_type_kernite_refuses_is_kernites_error_alone() -> Result {
    let mut said = vec![];
    for (ty, [plain, tiles, together, together_tiles]) in [
        ("f128", ["9:44", "14:58", "18:47", "24:67"]),
        ("[f16; 4]", ["32:44", "37:58", "41:47", "47:67"]),
        ("(f16, u64)", ["55:44", "60:58", "64:47", "70:67"]),
        ("&f16", ["78:44", "83:58", "87:47", "93:67"]),
        ("!", ["101:44", "106:58", "110:47", "116:67"]),
        ("[u64]", ["124:44", "129:58", "133:47", "139:67"]),
        ("str", ["147:44", "152:58", "156:47", "162:67"]),
        ("dyn Fn()", ["170:44", "175:58", "179:47", "185:67"]),
    ] {
        said.push(x86_takes(plain, "", ty));
        said.extend([1, 2].map(|n| x86_takes(tiles, &instance("tiles", n), ty)));
        said.push(x86_takes(together, "", ty));
        said.extend([1, 2].map(|n| x86_takes(together_tiles, &instance("together_tiles", n), ty)));
    }
    said.extend([
        x86_takes("195:52", "", "f128"),
        x86_takes("208:44", "", "Params"),
        x86_takes("219:44", "", "(Params, f16)"),
    ]);
    for (ty, [plain, tiles]) in [("f128", ["226:52", "231:66"]), ("[u64]", ["238:52", "243:66"])] {
        said.push(x86_gives(plain, "", ty));
        said.extend([1, 2].map(|n| x86_gives(tiles, &instance("tiles", n), ty)));
    }
    said.extend([x86_takes("251:44", "", "Option<fn(Vec<f16>) -> !>"), x86_takes("265:44", "", "gone!()")]);
    // kernite says an array's length as it works it out, a block as its source has it, and a parameter's colon
    // as Rust writes it.
    for (ty, [plain, tiles]) in [
        ("[u8; 3]", ["282:44", "287:58"]),
        ("[u8; 1]", ["295:44", "300:58"]),
        ("Marker<{ !0usize & 3 }>", ["310:44", "315:58"]),
        ("named!(f16)", ["323:44", "328:58"]),
        ("fn(f16: u8)", ["342:44", "347:58"]),
        ("f128::X", ["357:44", "362:58"]),
        ("f16::X", ["370:44", "375:58"]),
        ("f128::X", ["384:44", "389:58"]),
        ("f16!()", ["403:44", "408:58"]),
    ] {
        said.push(x86_takes(plain, "", ty));
        said.extend([1, 2].map(|n| x86_takes(tiles, &instance("tiles", n), ty)));
    }
    // A const the module does not hold is no value to kernite, which says so at the name.
    said.push("src/lib.rs:423:49: error: `f16` is not defined".to_string());
    // A type of the crate's named as an unstable type is, which the module imports, and what is written
    // beside it as a path or a parameter's name.
    for (ty, place) in [
        ("f16", "443:44"),
        ("f128", "453:44"),
        ("[f16; 4]", "463:44"),
        ("self::f16", "474:44"),
        ("core::primitive::f16", "482:44"),
        ("fn(f16: u8)", "491:44"),
    ] {
        said.push(x86_takes(place, "", ty));
    }
    said.push(format!("error: could not compile `types_refused` (lib) due to {} previous errors", said.len()));
    refuses("types_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A type a GPU kernel takes that kernite refuses is kernite's error alone, at the type, once for each instance:
/// `f128`, an `f16` in an array, `!`, and a type with no size, `[u64]` or `str`. Rust does not say that the type is
/// unstable or has no size, as it says wherever the type is named, though the macros leave a launcher for the kernel
/// that never runs. Nor does it say, at a call of the launcher, that a value is not the type. So it is for a kernel
/// plain, of compile-time arguments, on a grid, and on a grid of compile-time arguments; and for several parameters, of
/// which kernite says the first it refuses. A type of the crate's is refused so too, alone or beside an `f16`, though
/// the module imports it. So is a type that holds tokens that are no types, which the macros leave as written: `[u8;
/// !0usize & 3]`, `[u8; (1 != 2) as usize]`, `Marker<{ !0usize & 3 }>`, `named!(f16)`, `fn(f128: u8)`, `fn(f128:
/// ::core::primitive::u8)`, `f16::X` for a module named so, `f16::X` and `f128::X` where no module so named is in
/// scope, `core::primitive::f128`, `f16!()` for a macro named so, and `[u8; f128]`, whose `f128` is a const's name,
/// which kernite says is not defined. kernite says the parameter's type `::core::primitive::u8` as it says `u8`, so
/// both `fn` types are `fn(f128: u8)` in its words. So is a type of the crate's named `f16` or `f128`, which the module
/// imports, taken as `f128`, `[f16; 4]` or `self::f16`: Rust finds the type, so it does not call the import unused.
#[test]
fn a_gpu_kernel_that_takes_a_type_kernite_refuses_is_kernites_error_alone() -> Result {
    let mut said = vec![];
    for (ty, [plain, tiles, together, together_tiles]) in [
        ("f128", ["9:48", "14:62", "19:51", "25:71"]),
        ("[f16; 4]", ["32:48", "37:62", "42:51", "48:71"]),
        ("!", ["55:48", "60:62", "65:51", "71:71"]),
        ("[u64]", ["78:48", "83:62", "88:51", "94:71"]),
        ("str", ["101:48", "106:62", "111:51", "117:71"]),
    ] {
        said.push(gpu_takes(plain, "", ty));
        said.extend([1, 2].map(|n| gpu_takes(tiles, &instance("tiles", n), ty)));
        said.push(gpu_takes(together, "", ty));
        said.extend([1, 2].map(|n| gpu_takes(together_tiles, &instance("together_tiles", n), ty)));
    }
    said.extend([
        gpu_takes("126:56", "", "f128"),
        gpu_takes("139:48", "", "Params"),
        gpu_takes("150:48", "", "(Params, f16)"),
        gpu_takes("167:48", "", "[u8; 3]"),
        gpu_takes("175:48", "", "[u8; 1]"),
        gpu_takes("185:48", "", "Marker<{ !0usize & 3 }>"),
        gpu_takes("193:48", "", "named!(f16)"),
        gpu_takes("207:48", "", "fn(f128: u8)"),
        gpu_takes("217:48", "", "f16::X"),
        gpu_takes("226:48", "", "f16::X"),
        gpu_takes("234:48", "", "f128::X"),
        gpu_takes("248:48", "", "f16!()"),
        "src/lib.rs:263:53: error: `f128` is not defined".to_string(),
        gpu_takes("283:48", "", "f128"),
        gpu_takes("293:48", "", "[f16; 4]"),
        gpu_takes("304:48", "", "self::f16"),
        gpu_takes("312:48", "", "core::primitive::f128"),
        gpu_takes("321:48", "", "fn(f128: u8)"),
    ]);
    said.push(format!("error: could not compile `types_refused_gpu` (lib) due to {} previous errors", said.len()));
    refuses("types_refused_gpu", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A type kernite refuses, written raw, is kernite's error alone, at the type, once for each instance, as it is written
/// plain: Rust reads `r#f16` as `f16`, so it says no more of the one than of the other, and kernite quotes the type as
/// Rust reads it, `f16`. So are `[r#f16; 4]`, `r#f128`, a result `r#f16`, and a pointer to a type with no size, `*const
/// r#str` and `*mut [r#u64]`, in an x86 kernel and in a GPU kernel, plain, of compile-time arguments, on a grid on x86
/// and cooperative on a GPU, or both. So is a result that an x86 kernel on a grid or a GPU kernel may not have,
/// `r#f16`, `r#f128` or `r#u64`: the launcher hands the type to Rust, which reads it as it reads the one written plain.
#[test]
fn a_type_kernite_refuses_written_raw_is_kernites_error_alone() -> Result {
    let two = |place: &str, kernel: &str, ty: &str| {
        format!(
            "src/lib.rs:{place}: error: {kernel}a pointer to `{ty}` has two words, an address and a length or a \
             table, and a kernel's pointer has one"
        )
    };
    let mut said = vec![];
    for (ty, [plain, tiles, together, together_tiles]) in [
        ("f16", ["9:44", "14:58", "18:47", "24:67"]),
        ("[f16; 4]", ["41:44", "46:58", "50:47", "56:67"]),
        ("f128", ["64:44", "69:58", "73:47", "79:67"]),
    ] {
        said.push(x86_takes(plain, "", ty));
        said.extend([1, 2].map(|n| x86_takes(tiles, &instance("tiles", n), ty)));
        said.push(x86_takes(together, "", ty));
        said.extend([1, 2].map(|n| x86_takes(together_tiles, &instance("together_tiles", n), ty)));
        if ty == "f16" {
            said.push(x86_gives("29:53", "", ty));
            said.extend([1, 2].map(|n| x86_gives("34:73", &instance("tiles_result", n), ty)));
        }
    }
    said.push(two("87:43", "", "str"));
    said.extend([1, 2].map(|n| two("92:58", &instance("words", n), "[u64]")));
    said.push(gpu_takes("99:48", "", "f128"));
    said.extend([1, 2].map(|n| gpu_takes("104:62", &instance("tiles", n), "f128")));
    said.push(gpu_takes("109:51", "", "f128"));
    said.extend([1, 2].map(|n| gpu_takes("115:71", &instance("together_tiles", n), "f128")));
    said.extend([gpu_takes("122:48", "", "[f16; 4]"), two("126:47", "", "str")]);
    said.push(x86_gives("133:55", "", "f16"));
    said.extend([1, 2].map(|n| x86_gives("139:75", &instance("together_tiles", n), "f128")));
    said.push(gpu_returns("144:67", "", "f16"));
    said.extend([1, 2].map(|n| gpu_returns("149:79", &instance("gpu_tiles", n), "f128")));
    said.extend([gpu_returns("154:76", "", "u64"), grid_returns("158:62", "")]);
    said.push(format!("error: could not compile `types_refused_raw` (lib) due to {} previous errors", said.len()));
    refuses("types_refused_raw", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A type kernite refuses whose name is a keyword written raw, `r#dyn::Foo`, `r#mut` or `r#for<u8>`, is kernite's
/// error alone, at the type, once for each instance, with the keyword as written, for `r#mut` is a name and `mut` is
/// not. So is a pointer to `[r#mut]`, which has two words; and a pointer to `r#str` has two as well, quoted `str`,
/// for `str` is no keyword. Rust says nothing of the type, nor at a call of the kernel, which the crate's own
/// function makes.
#[test]
fn a_type_named_by_a_keyword_written_raw_that_kernite_refuses_is_kernites_error_alone() -> Result {
    let two = |place: &str, ty: &str| {
        format!(
            "src/lib.rs:{place}: error: a pointer to `{ty}` has two words, an address and a length or a table, \
             and a kernel's pointer has one"
        )
    };
    let variable = "src/lib.rs:51:17: error: x86 variables are `gpr`, `ymm`, `xmm` and memory, `local<..>` or \
                    `shared<..>`; not `r#mut`";
    let mut said = vec![x86_takes("28:43", "", "r#dyn::Foo"), x86_takes("32:43", "", "r#mut")];
    said.extend([1, 2].map(|n| x86_takes("37:58", &instance("tiles", n), "r#for<u8>")));
    said.extend([x86_takes("41:47", "", "r#mut"), x86_gives("46:53", "", "r#mut"), variable.to_string()]);
    said.extend([two("59:43", "[r#mut]"), two("63:43", "str"), gpu_takes("72:47", "", "r#dyn::Foo")]);
    said.extend([1, 2].map(|n| gpu_takes("77:62", &instance("tiles", n), "r#mut")));
    said.push(two("81:47", "[r#mut]"));
    said.push(format!("error: could not compile `keywords_refused` (lib) due to {} previous errors", said.len()));
    refuses("keywords_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Rust says of a type kernite refuses what it says of any function's signature, once, at the fault, beside
/// kernite's error at the type: a lifetime it cannot find, as for a result `&u64` with none to take, in a kernel
/// plain and of compile-time arguments, or for an `'a` that is not declared, on x86 and on a GPU, and so for
/// `'f16` and `'f128`, a lifetime's name that is no type; and a `_` in a result. A result `&u64` that a
/// parameter's lifetime serves is not one of these. So Rust says that an `f16` or an `f128` is unstable, where
/// kernite does not see it as a type, on x86 and on a GPU: one a macro writes, `half!()`, and one in an array's
/// length, `[u8; size_of::<f16>()]`. And Rust says that it expected a type and found a module, where a type is
/// written: `core::f16`, `[core::f128; 2]`, and an `f16` or an `f128` where the kernel's module imports a
/// module so named, alone or in an array. Rust says nothing at a call of any kernel.
#[test]
fn rust_says_of_a_type_kernite_refuses_what_it_says_of_any_signature() -> Result {
    let call = |place: &str| {
        format!("src/lib.rs:{place}: error: a call is a statement: an instruction or a helper, not a value")
    };
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said = vec![x86_gives("9:52", "", "&u64")];
    said.extend([1, 2].map(|n| x86_gives("14:66", &instance("tiles", n), "&u64")));
    said.extend([
        x86_takes("19:46", "", "&u64"),
        x86_gives("27:52", "", "_"),
        x86_takes("35:44", "", "&'a u64"),
        gpu_takes("43:48", "", "&'a u64"),
        x86_takes("51:44", "", "&'f16 u64"),
        gpu_takes("59:48", "", "&'f128 u64"),
        x86_takes("79:44", "", "half!()"),
        call("87:49"),
        gpu_takes("95:48", "", "wide!()"),
        call("103:53"),
        x86_takes("117:44", "", "core::f16"),
        x86_takes("128:44", "", "f16"),
        x86_takes("139:44", "", "[f16; 4]"),
        gpu_takes("147:48", "", "[core::f128; 2]"),
        gpu_takes("158:48", "", "f128"),
        gpu_takes("169:48", "", "[f16; 4]"),
    ]);
    said.extend([
        no_lifetime("9:52"),
        no_lifetime("14:66"),
        undeclared("35:45", "'a"),
        undeclared("43:49", "'a"),
        undeclared("51:45", "'f16"),
        undeclared("59:49", "'f128"),
        unstable("66:9", "f16"),
        unstable("87:59", "f16"),
        unstable("72:9", "f128"),
        unstable("103:63", "f128"),
        not_a_type("117:44", "core::f16"),
        not_a_type("128:44", "self::f16"),
        not_a_type("139:45", "self::f16"),
        not_a_type("147:49", "core::f128"),
        not_a_type("158:48", "self::f128"),
        not_a_type("169:49", "self::f16"),
        not_allowed("27:52", "return types"),
    ]);
    said.push(format!("error: could not compile `types_signature` (lib) due to {} previous errors", said.len()));
    refuses("types_signature", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// The result of a kernel that can have none, an x86 kernel's on a grid or a GPU kernel's, is kernite's error at its
/// type, and Rust sees that type as it sees the result of a plain x86 kernel, beside kernite's error: it says the same
/// words, once, at the same place. So Rust says that a pointer's type has no size, `*const CStr`, or lacks what the
/// type it holds needs, `*const NeedsCopy<String>`; that a `&` has no lifetime to take, or that its lifetime is not
/// declared, `&'a u64`; that a `_` is not allowed; that `core::f16` is a module, and that an `f128` is unstable. It
/// says nothing of `!` itself, nor of a pointer to it, `*const !`, a type Rust takes, nor of a pointer to an array of a
/// compile-time argument, `*const [u8; N]`, nor of a type that only an import names, `Ret`, which counts the import as
/// used, so that Rust does not warn that it is not. A `&` in the result of an x86 kernel on a grid or a GPU kernel
/// takes a lifetime from what its launcher takes, the grid or `self`, so Rust has none to ask for. A pointer of two
/// words to a trait that is not dyn compatible, `*mut dyn Copy`, is the one type Rust says of a plain kernel's result
/// and not of a launcher's: it is kernite's error alone there. A result of `()` is none, so those kernels are kernels,
/// and their launchers give back the `Result` of the launch. The functions that call each kernel as Rust calls it, with
/// `?`, `unwrap`, a `match` and a type for the result, get no word from Rust.
#[test]
fn rust_sees_the_result_a_kernel_cannot_have_as_it_sees_the_result_of_a_plain_kernel() -> Result {
    // What kernite says, in the order of the kernels: plain x86, x86 on a grid, x86 on a grid of compile-time
    // arguments, then the GPU kernels, plain, of compile-time arguments, and cooperative, and last the kernels with a
    // pointer to a trait object and with never.
    let mut said = vec![
        x86_gives("24:62", "", "&u64"),
        x86_gives("28:61", "", "&'a u64"),
        x86_gives("36:59", "", "core::f16"),
        x86_gives("44:59", "", "Ret"),
        grid_returns("53:57", ""),
        grid_returns("58:58", ""),
        x86_gives("63:62", "", "&u64"),
        x86_gives("68:61", "", "&'a u64"),
        grid_returns("73:58", ""),
        x86_gives("78:59", "", "core::f16"),
        grid_returns("83:57", ""),
        x86_gives("88:59", "", "Ret"),
    ];
    said.extend([1, 2].map(|n| grid_returns("99:71", &instance("size", n))));
    said.extend([1, 2].map(|n| grid_returns("106:74", &instance("array", n))));
    said.extend([1, 2].map(|n| x86_gives("112:73", &instance("import", n), "Ret")));
    said.extend([
        gpu_returns("123:68", "", "*mut core::ffi::CStr"),
        gpu_returns("127:69", "", "*mut NeedsCopy<String>"),
        gpu_returns("131:73", "", "&u64"),
        gpu_returns("135:72", "", "&'a u64"),
        gpu_returns("139:69", "", "*mut _"),
        gpu_returns("143:70", "", "core::f16"),
        gpu_returns("147:68", "", "*mut f128"),
        gpu_returns("151:70", "", "Ret"),
    ]);
    said.extend([1, 2].map(|n| gpu_returns("161:74", &instance("size", n), "*mut core::ffi::CStr")));
    said.extend([1, 2].map(|n| gpu_returns("166:77", &instance("array", n), "*mut [u8; N]")));
    said.extend([1, 2].map(|n| gpu_returns("171:76", &instance("import", n), "Ret")));
    said.extend([gpu_returns("181:68", "", "*mut core::ffi::CStr"), gpu_returns("186:70", "", "Ret")]);
    said.extend([
        two_words("212:59", "", "dyn Copy"),
        two_words("219:59", "", "dyn Copy"),
        gpu_returns("227:70", "", "*mut dyn Copy"),
        grid_returns("243:59", ""),
        grid_returns("248:60", ""),
        gpu_returns("256:71", "", "!"),
        gpu_returns("260:71", "", "*mut !"),
    ]);
    // What Rust says, in the order it says it. Each word it says of `plain` it says of `cpu` and of `gpu`, at the
    // same place in the result, but that a `&` has no lifetime to take, in `cpu` and `gpu`.
    said.extend([
        no_lifetime("24:62"),
        undeclared("28:62", "'a"),
        unstable("40:64", "f128"),
        undeclared("68:62", "'a"),
        unstable("83:64", "f128"),
        undeclared("135:73", "'a"),
        unstable("147:73", "f128"),
        not_a_type("36:59", "core::f16"),
        not_a_type("78:59", "core::f16"),
        not_a_type("143:70", "core::f16"),
        not_copy("20:65", "String"),
        not_allowed("32:65", "return types"),
        not_allowed("73:65", "return types"),
        not_dyn_compatible("212:64", "Copy"),
        not_allowed("139:74", "return types"),
        size_unknown("16:64", "[i8]"),
        size_unknown("53:64", "[i8]"),
        not_copy("58:65", "String"),
        size_unknown("99:78", "[i8]"),
        size_unknown("123:73", "[i8]"),
        not_copy("127:74", "String"),
        size_unknown("161:79", "[i8]"),
        size_unknown("181:73", "[i8]"),
    ]);
    said.push(format!("error: could not compile `result_kinds` (lib) due to {} previous errors", said.len()));
    refuses("result_kinds", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A helper is compiled where a kernel calls it, and an `extern "ptx-func"` function is a `.func` of the GPU's
/// module, so Rust sees neither. Where kernite says an error of an item, Rust is shown the types their
/// signatures name, as it sees a kernel's: a type of the crate's that only they name, `Ret`, is used, so Rust does
/// not call its `use` unused beside kernite's error, which is said once. So it is of a parameter, a result and a
/// compile-time argument, the second of two for a helper; of a type nested in a parameter, `[Ret; 2]`, `*const Ret`
/// or `Option<Ret>`; of a helper on x86 and on a GPU, called by a kernel of instances, which says its error for
/// each, or by a helper; and of a function of instances, which says its error for each. kernite says it at the
/// argument of the call of a helper, at the result of a helper that is called, and at the type of a function.
#[test]
fn rust_sees_the_types_a_helper_or_a_function_names_as_it_sees_a_kernels() -> Result {
    let gpr = "`x`: a gpr is seen as `gpr`, `r32`, `r16` or `r8`, not `Ret`";
    let func = "a function takes and returns PTX's types, as its variables are: `u32`, `f32`, `b64`; not `Ret`";
    let nothing = "a helper returns nothing; it writes the variables it is given";
    let generic = "a function that names an ABI takes integers and `bool`s at compile time, as Rust's const generics \
                   are; `Ret` is neither";
    let gpu = "`x`: PTX variables are `pred`, `b8` to `b128`, `u8` to `u64`, `s8` to `s64`, `f16`, `f16x2`, `bf16`, \
               `bf16x2`, `tf32`, `f32` and `f64`, not `Ret`";
    let said = |place: &str, kernel: &str, what: &str| format!("src/lib.rs:{place}: error: {kernel}{what}");
    // In the order of the modules: a helper's parameter, its result, its compile-time argument and the types nested
    // in its parameters, of which a call refuses the first; a helper of a kernel of instances, and a helper called
    // by a helper; then an `extern "ptx-func"` function's parameter, result, compile-time argument and
    // instances; last the GPU helper's parameter and result.
    let mut lines = vec![
        said("18:11", "", gpr),
        said("27:21", "", nothing),
        said("46:16", "", "this is an integer, not Ret"),
        said("68:15", "", "`x`: wants variables declared together; this is a variable"),
    ];
    lines.extend([1, 2].map(|n| said("85:11", &instance("k", n), gpr)));
    lines.extend([
        said("99:15", "", gpr),
        said("112:42", "", func),
        said("125:50", "", func),
        said("139:45", "", generic),
    ]);
    lines.extend([1, 2].map(|n| said("153:56", &instance("g", n), func)));
    lines.extend([said("171:11", "", gpu), said("180:21", "", nothing)]);
    lines.push(format!("error: could not compile `helper_imports` (lib) due to {} previous errors", lines.len()));
    refuses("helper_imports", &lines.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Rust says of the types a helper's or an `extern "ptx-func"` function's signature names only three things, in a
/// module where kernite says an error: that a lifetime is not declared, `&'a Ret`, in a parameter and in a result;
/// that a module is where a type is written, `core::f16` in a parameter and in a result, and `core`, a crate; and
/// what a macro writes, `half!()`, an `f16`, which is unstable. It says nothing of the types the language has, `gpr`,
/// `ymm`, `[gpr; N]` and `local<[u32; 4], 16>`; nor of a type it refuses by itself, or kernite does: `Ret` behind a
/// `&`, a `*const`, in an array, an `Option`, a `Box<dyn Tr>` and a `fn`, a `[u64]`, a `str`, a `dyn Tr`, an `f16`, an
/// `f128`, a `!`, a `Self` and a `_`; nor of a compile-time argument of a type kernite refuses. Rust says the three of
/// a helper no kernel calls too, of whose types kernite says nothing. kernite says its own once, at the type of each
/// function it refuses.
#[test]
fn rust_says_of_the_types_a_helper_or_a_function_names_what_it_says_of_any_signature() -> Result {
    let func = |place: &str, ty: &str| {
        format!(
            "src/lib.rs:{place}: error: a function takes and returns PTX's types, as its variables are: `u32`, \
             `f32`, `b64`; not `{ty}`"
        )
    };
    let generic = "src/lib.rs:115:56: error: a function that names an ABI takes integers and `bool`s at compile time, \
                   as Rust's const generics are; `Ret` is neither";
    // kernite's errors first, in the order of the items, and Rust says its own after them.
    let mut said = vec![
        "src/lib.rs:22:13: error: `y` is not defined".to_string(),
        "src/lib.rs:75:28: error: `y` is not defined".to_string(),
        func("98:51", "Ret"),
        func("102:54", "&'a Ret"),
        func("106:60", "core::f16"),
        func("110:53", "half!()"),
        generic.to_string(),
    ];
    said.extend([
        undeclared("41:21", "'a"),
        unstable("11:9", "f16"),
        undeclared("57:36", "'a"),
        undeclared("86:21", "'a"),
        undeclared("102:55", "'a"),
        not_a_type("45:18", "core::f16"),
        "src/lib.rs:49:17: error[E0573]: expected type, found crate `core`: not a type".to_string(),
        not_a_type("61:33", "core::f16"),
        not_a_type("90:18", "core::f16"),
        not_a_type("106:60", "core::f16"),
    ]);
    // Rust counts the `f16` of `half!()` for each signature that writes it, three, and prints it once.
    said.push(format!("error: could not compile `helper_types` (lib) due to {} previous errors", said.len() + 2));
    refuses("helper_types", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A module that builds shows Rust none of the types of its helpers and functions, so an import of the crate's that
/// nothing names is unused to Rust, which says so as it does of any import; and so is one that only a helper names
/// that no kernel calls, for a helper is compiled where it is called. One that a kernel names, as the type a pointer
/// it takes points to, is used, on x86 and on a GPU.
#[test]
fn a_module_that_builds_shows_rust_no_types_of_a_helper_or_a_function() -> Result {
    let (built, said) = cargo(&["build"], "helper_imports_unused")?;
    assert!(built, "fixtures/helper_imports_unused.rs did not build");
    let unused = |place: &str| format!("src/lib.rs:{place}: warning: unused import: `super::Ret`");
    assert_eq!(said, [unused("9:9"), unused("37:9"), unused("50:9")]);
    Ok(())
}

/// A function under `cfg` shows Rust its types where `cfg` keeps it and kernite says an error, there. The modules
/// are, in order: a helper that a kernel calls, both under `a`; a helper under `a` beside a kernel that does not
/// compile, kept; a helper kept beside a kernel under `a` that does not compile; an `extern "ptx-func"` function
/// under `a` beside a kernel that does not compile, kept; a helper under `a` beside a kernel under `b` that does not
/// compile; a helper under `a` beside a kernel that does not compile under `a` and another under `b`; and a helper
/// under `a` in a module that is two modules, which kernite says under no `cfg`. With no feature each import is unused
/// to Rust, for a function `cfg` leaves out names nothing, though the seventh module has its error. With `b` the
/// kernels that do not compile are kept, but no function that names `Ret` is kept in a module with an error, so every
/// import is unused. With `a` the fifth module has no error, and its import is unused, while the sixth has the error
/// of its kernel under `a`, which shows its helper though the kernel under `b` is left out; and the seventh shows its
/// helper, for `cfg` keeps it. With both every import is used, and kernite's errors are the only words.
#[test]
fn rust_sees_the_types_of_a_function_where_cfg_keeps_it_and_the_module_has_an_error() -> Result {
    let unused = |place: &str| format!("src/lib.rs:{place}: warning: unused import: `super::Ret`");
    let undefined = |place: &str| format!("src/lib.rs:{place}: error: `y` is not defined");
    let argument = "src/lib.rs:20:11: error: `x`: a gpr is seen as `gpr`, `r32`, `r16` or `r8`, not `Ret`".to_string();
    let result = "src/lib.rs:61:39: error: a function takes and returns PTX's types, as its variables are: `u32`, \
                  `f32`, `b64`; not `Ret`"
        .to_string();
    // What Cargo says with `features`, none if empty: kernite's errors, then Rust's warnings, then the count.
    let builds = |features: &str, mut said: Vec<String>, unused_at: &[&str], count: &str| -> Result<_> {
        said.extend(unused_at.iter().map(|at| unused(at)));
        said.push(format!("error: could not compile `helper_imports_configured` (lib) due to {count}"));
        let command: &[&str] = if features.is_empty() { &["build"] } else { &["build", "--features", features] };
        refuses_by(command, "helper_imports_configured", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
        Ok(())
    };
    let two = "src/lib.rs:118:12: error: a static is memory of the module's kernels: the GPU's, for PTX kernels, or \
               the process's, for x86 ones; and this module has both, so it is two modules, one of each kind of \
               kernel and the statics they name"
        .to_string();
    let all = ["11:9", "28:9", "43:9", "58:9", "73:9", "94:9", "116:9"];
    builds(
        "",
        vec![undefined("36:13"), undefined("66:28"), two.clone()],
        &all,
        "3 previous errors; 7 warnings emitted",
    )?;
    let said = vec![
        argument.clone(),
        undefined("36:13"),
        undefined("51:13"),
        result.clone(),
        undefined("66:28"),
        undefined("103:13"),
        two.clone(),
    ];
    builds("a", said, &["73:9"], "7 previous errors; 1 warning emitted")?;
    let said = vec![undefined("36:13"), undefined("66:28"), undefined("86:28"), undefined("108:13"), two.clone()];
    builds("b", said, &all, "5 previous errors; 7 warnings emitted")?;
    let said = vec![
        argument,
        undefined("36:13"),
        undefined("51:13"),
        result,
        undefined("66:28"),
        undefined("86:28"),
        undefined("103:13"),
        undefined("108:13"),
        two,
    ];
    builds("a,b", said, &[], "9 previous errors")?;
    Ok(())
}

/// A crate that forbids lints is told of helpers and of `extern "ptx-func"` functions in a module where kernite says
/// an error, and of nothing else, as Rust and Clippy are: what the macros write for Rust to see their types needs
/// no `allow`, and a `forbid(unused_imports)` is not tripped by the import that only they name.
#[test]
fn a_crate_that_forbids_lints_is_told_of_the_helpers_that_do_not_compile_and_of_nothing_else() -> Result {
    let lines = [
        "src/lib.rs:35:13: error: `y` is not defined",
        "src/lib.rs:43:48: error: a function takes and returns PTX's types, as its variables are: `u32`, `f32`, \
         `b64`; not `Ret`",
        "src/lib.rs:56:28: error: `y` is not defined",
        "error: could not compile `helper_imports_forbidden` (lib) due to 3 previous errors",
    ];
    refuses("helper_imports_forbidden", &lines)?;
    if clippy_here() {
        refuses_by(&["clippy"], "helper_imports_forbidden", &lines)?;
    }
    Ok(())
}

/// Rust is shown the types a helper's signature names where kernite says an error of the module as a whole, as it is
/// where kernite says one of an item: where the module is two modules; where an item of its own has the name of a
/// const it takes; where the module is refused at its attribute, which `consts = 5` is; and where it has an item
/// kernite cannot read, `bad<T>`. No kernel calls the helpers, so kernite says nothing of their types. The import that
/// only they name is used, so Rust does not call it unused beside the module's error, and Rust says nothing of the
/// language's types, `gpr`, `ymm`, `local<[u32; 4], 16>` and `r32`, which it cannot find. A module that takes its
/// consts from another is expanded after the rest, so its error is the last.
#[test]
fn rust_sees_the_types_a_helper_names_where_kernite_says_an_error_of_the_module_as_a_whole() -> Result {
    let attribute = format!("src/lib.rs:54:27: error: {REFUSED}");
    refuses(
        "helper_imports_whole",
        &[
            "src/lib.rs:18:12: error: a static is memory of the module's kernels: the GPU's, for PTX kernels, or the \
             process's, for x86 ones; and this module has both, so it is two modules, one of each kind of kernel and \
             the statics they name",
            &attribute,
            "src/lib.rs:79:12: error: a function's generics are values, as in `<const N: usize>`",
            "src/lib.rs:43:15: error: `STEP` names one of the consts the module takes from `crate::sizes` as well",
            "error: could not compile `helper_imports_whole` (lib) due to 4 previous errors",
        ],
    )?;
    Ok(())
}

/// Rust is shown the types a helper's signature names where the module is refused for a workspace named by what is
/// not a string: the error is the module's, at its attribute, and the import that only the helper names is used.
#[test]
fn rust_sees_the_types_a_helper_names_where_the_workspace_is_named_by_what_is_not_a_string() -> Result {
    let manifest = Path::new(ROOT).join("helper_imports_workspace/project/Cargo.toml");
    let error = format!(
        "src/lib.rs:9:1: error: `name` in `[workspace.metadata.kernite]` of {} is not a string: a workspace is named \
         by one, as `name = \"kernite\"`",
        manifest.display()
    );
    let count = "error: could not compile `helper_imports_workspace` (lib) due to 1 previous error";
    refuses("helper_imports_workspace", &[&error, count])?;
    Ok(())
}

/// Rust is shown the types a helper's signature names where a macro finds an error in writing the module, as it is
/// where kernite says one of an item: a compile-time argument named `__kernite_grid` beside the launcher, of an x86
/// kernel on a grid and of a GPU kernel; `__kernite_threads` and `__kernite_shared` beside the parameters of
/// `k_blocks`, the method of a cooperative GPU kernel; a `k_blocks` that a kernel and a static of the module are named
/// as well; statics with no room beside each other; and a name that `cfg` leaves out where the kernel that names it is
/// kept. Each module has a helper no kernel calls, whose parameter is `Ret`, a type of the crate's that nothing else
/// names, and another whose types are the language's, `gpr`, `ymm`, `local<[u32; 4], 16>` and `r32`. kernite's errors
/// are all the words: Rust does not call the import unused, and says nothing of the types it cannot find.
#[test]
fn rust_sees_the_types_a_helper_names_where_a_macro_finds_an_error_in_writing_the_module() -> Result {
    let grid = "names a parameter of the launcher as well";
    let blocks = "names a parameter of `k_blocks` as well";
    let twice = "`#[cooperative]` gives `Kernels` a method `k_blocks`, which says how many blocks a grid of `k` has at \
                 most, and a kernel or a static of the module is named `k_blocks` as well";
    let room = "this makes the module's constant memory 96000 bytes, and a module has 64 KB";
    let error = |place: &str, what: &str| format!("src/lib.rs:{place}: error: {what}");
    refuses(
        "helper_imports_macros",
        &[
            &error("25:43", &format!("`__kernite_grid` {grid}")),
            &error("45:47", &format!("`__kernite_grid` {grid}")),
            &error("65:47", &format!("`__kernite_threads` {blocks}")),
            &error("65:77", &format!("`__kernite_shared` {blocks}")),
            &error("82:7", twice),
            &error("103:7", twice),
            &error("112:19", room),
            &left_out("145:9", "g", "k"),
            "error: could not compile `helper_imports_macros` (lib) due to 8 previous errors",
        ],
    )?;
    Ok(())
}

/// Rust is shown the types a helper's signature names where the crate lacks a dependency the Rust the macros write
/// needs, as it is where kernite says an error of the module as a whole: a static of GPU kernels needs
/// `kernite-macros`, to count its room, and `kernite-cuda`, for its module; a static of x86 kernels and an x86 kernel
/// on a grid need `kernite-cpu`; and any other module of GPU kernels needs `kernite-cuda`. The crate names its
/// dependencies otherwise, `km`, `cuda` and `cpu`, so it has none of them. Each module has a helper no kernel calls,
/// whose parameter is `Ret`, a type of the crate's that nothing else names, and another whose types are the language's,
/// `gpr`, `ymm`, `local<[u32; 4], 16>` and `r32`. kernite's errors are all the words.
#[test]
fn rust_sees_the_types_a_helper_names_where_the_crate_lacks_a_dependency_the_macros_write() -> Result {
    let edits = [
        ("kernite-macros = {", "km = { package = \"kernite-macros\","),
        ("kernite-cuda = {", "cuda = { package = \"kernite-cuda\","),
        ("kernite-cpu = {", "cpu = { package = \"kernite-cpu\","),
    ];
    let (built, said) = cargo_in(&["build"], &edited("helper_imports_deps", &edits)?)?;
    assert!(!built, "fixtures/helper_imports_deps.rs built");
    assert_eq!(
        said,
        [
            "src/lib.rs:10:1: error: a static of GPU kernels needs a dependency named `kernite-macros`, which this \
             crate does not have",
            "src/lib.rs:10:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, which this \
             crate does not have",
            "src/lib.rs:33:16: error: a static of x86 kernels needs a dependency named `kernite-cpu`, which this \
             crate does not have",
            "src/lib.rs:60:35: error: an x86 kernel that runs on a grid needs a dependency named `kernite-cpu`, which \
             this crate does not have",
            "src/lib.rs:66:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, which this \
             crate does not have",
            "error: could not compile `helper_imports_deps` (lib) due to 5 previous errors",
        ]
    );
    Ok(())
}

/// Rust is silent about a name it cannot find only where an error is an item of the module, and the macros find each
/// error they write as an item, wherever it comes. Each module has a helper no kernel calls: `h` takes `Ret`, a type
/// of the crate's that nothing else names, and `language` the language's types. In the first, the error is the
/// module's as a whole, that it is two modules, right after the module's own attribute. In the second, it is a
/// kernel's, of an ABI kernite does not know, right after a kernel under `a`, whose `cfg` is not the error's. In the
/// third, it is Rust's own, in a type, and no item. The fourth builds: an item of its own,
/// `::std::thread_local! {..}`, is written as the macros write an error, and is none. Rust is shown the helpers'
/// types in the first two, so it does not call the import unused, and says nothing of the types it cannot find. In
/// the last two it is not, and says the import is unused.
#[test]
fn rust_sees_the_types_a_helper_names_wherever_the_error_a_macro_writes_is_an_item_of_the_module() -> Result {
    let two = "src/lib.rs:16:12: error: a static is memory of the module's kernels: the GPU's, for PTX kernels, or the \
               process's, for x86 ones; and this module has both, so it is two modules, one of each kind of kernel \
               and the statics they name";
    let abi = "src/lib.rs:54:23: error: kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \
               \"ptx-kernel\"` ones, for NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \
               \"C\"` is none of these";
    let lines = [
        two,
        abi,
        "src/lib.rs:61:17: error: an error of Rust's own",
        "src/lib.rs:59:9: warning: unused import: `super::Ret`",
        "src/lib.rs:78:9: warning: unused import: `super::Ret`",
        "error: could not compile `helper_imports_scan` (lib) due to 3 previous errors; 2 warnings emitted",
    ];
    refuses("helper_imports_scan", &lines)?;
    refuses_by(&["build", "--features", "a"], "helper_imports_scan", &lines)?;
    Ok(())
}

/// A GPU module whose statics have no room beside each other where `cfg` keeps both is told so at the type of the
/// second, by `__Room`, which counts the room of the statics Rust keeps. The helpers `cfg` keeps are shown to Rust
/// there too: `h` takes `Ret`, a type of the crate's that nothing else names, `lifetimes` a lifetime the module has
/// not declared, which Rust says, and `language` the language's types, of which it says nothing. Where the room is
/// right the module builds, and shows Rust none of them. Where a kernel that does not compile is kept, `broken`, the
/// module has an error of its own, and Rust says of the types once, beside both. The features: `a` and `b` keep a
/// static each, `c` keeps `h` and `lifetimes`, and `d` the kernel. `language` is always kept.
#[test]
fn rust_sees_the_types_a_helper_names_where_the_statics_have_no_room_and_cfg_keeps_the_helper() -> Result {
    let unused = "src/lib.rs:12:9: warning: unused import: `super::Ret`";
    let room = "src/lib.rs:18:19: error: this makes the module's constant memory 96000 bytes, and a module has 64 KB";
    let broken = "src/lib.rs:40:13: error: a bool is no operand";
    let lifetime = undeclared("26:22", "'a");
    let says = |features: &str, lines: &[&str], count: &str| -> Result<_> {
        let mut lines = lines.to_vec();
        let count = format!("error: could not compile `helper_imports_room` (lib) due to {count}");
        lines.push(&count);
        refuses_by(&["build", "--features", features], "helper_imports_room", &lines)?;
        Ok(())
    };
    // The room is right: the module builds, and shows Rust no helper.
    let (built, said) = cargo(&["build", "--features", "a,c"], "helper_imports_room")?;
    assert!(built, "fixtures/helper_imports_room.rs did not build with a,c");
    assert_eq!(said, [unused]);
    // The room is the only error, and `h` is left out: the import is unused.
    says("a,b", &[room, unused], "1 previous error; 1 warning emitted")?;
    // The room is the only error, and the helpers are kept: `__Room` shows Rust their types beside it.
    says("a,b,c", &[room, &lifetime], "2 previous errors")?;
    // The kernel is kept as well, and `h` is not: the import is unused.
    says("a,b,d", &[broken, room, unused], "2 previous errors; 1 warning emitted")?;
    // The kernel and the helpers are kept: Rust says of the types once.
    says("a,b,c,d", &[broken, room, &lifetime], "3 previous errors")?;
    // The kernel and the helpers are kept, and no static: the types are shown beside the kernel's error alone.
    says("c,d", &[broken, &lifetime], "2 previous errors")?;
    Ok(())
}

/// A compile-time argument named as the launcher's parameter, `__kernite_grid`, of a kernel on a grid that `cfg` keeps
/// under `a`, x86 or the GPU's, and one named as its `_blocks` method's, `__kernite_threads`, are errors the macros
/// find in writing the module, and are not said of a kernel that `cfg` leaves out. The helpers are under `b`: `h` takes
/// `Ret`, a type of the crate's that nothing else names, and `language` the language's types. Rust is shown their types
/// where the errors are said and the helpers are kept, so it does not call the import unused, and says nothing of the
/// types it cannot find; otherwise the import is unused.
#[test]
fn rust_sees_the_types_a_helper_names_where_cfg_keeps_the_error_the_macros_find_and_the_helper() -> Result {
    let unused = [
        "src/lib.rs:11:9: warning: unused import: `super::Ret`",
        "src/lib.rs:38:9: warning: unused import: `super::Ret`",
    ];
    let errors = [
        "src/lib.rs:26:43: error: `__kernite_grid` names a parameter of the launcher as well",
        "src/lib.rs:54:47: error: `__kernite_grid` names a parameter of the launcher as well",
        "src/lib.rs:54:74: error: `__kernite_threads` names a parameter of `g_blocks` as well",
    ];
    let says = |features: &str, lines: &[&str], count: &str| -> Result<_> {
        let mut lines = lines.to_vec();
        let count = format!("error: could not compile `helper_imports_clash` (lib) due to {count}");
        lines.push(&count);
        refuses_by(&["build", "--features", features], "helper_imports_clash", &lines)?;
        Ok(())
    };
    // The kernels are kept and the helpers are not: the import is unused.
    says("a", &[errors.as_slice(), unused.as_slice()].concat(), "3 previous errors; 2 warnings emitted")?;
    // The helpers are kept and the kernels are not: nothing is wrong, and the import is unused.
    let (built, said) = cargo(&["build", "--features", "b"], "helper_imports_clash")?;
    assert!(built, "fixtures/helper_imports_clash.rs did not build with b");
    assert_eq!(said, unused);
    // Both are kept: Rust is shown the types, and says nothing of them.
    says("a,b", &errors, "3 previous errors")?;
    Ok(())
}

/// A pointer to a type kernite refuses by value is said as it was. A pointer of one word is taken, whatever
/// it points to: Rust's word that an `f128` is unstable is the only one, said once, at the type, in a
/// parameter and in a result, on x86 and on a GPU. A pointer of two words, to a `[u64]`, is kernite's error
/// alone, at the pointer's type. Both are so in a kernel of every kind.
#[test]
fn a_pointer_to_a_type_kernite_refuses_by_value_is_said_as_it_was() -> Result {
    let two = |place: &str, kernel: &str| two_words(place, kernel, "[u64]");
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said = vec![two("33:44", "")];
    said.extend([1, 2].map(|n| two("38:58", &instance("tiles", n))));
    said.extend([two("42:47", ""), two("47:45", "")]);
    said.extend([1, 2].map(|n| two("52:65", &instance("tiles_result", n))));
    said.push(two("76:48", ""));
    said.extend([1, 2].map(|n| two("81:62", &instance("tiles", n))));
    said.push(two("86:51", ""));
    said.extend(
        ["7:49", "12:63", "16:52", "21:50", "21:64", "26:70", "26:84", "59:53", "64:67", "69:56"]
            .map(|place| unstable(place, "f128")),
    );
    said.push(format!("error: could not compile `types_pointers` (lib) due to {} previous errors", said.len()));
    refuses("types_pointers", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Asking Rust whether each number is that number costs a crate no word, under `#![deny(warnings)]`: a parameter of
/// each number, a result of each, of a kernel that never returns, and of parameters named as the locals the macros
/// write; of a kernel deprecated, by `#[deprecated]` or by `cfg_attr`, or configured out, by `#[cfg]` or by `cfg_attr`.
/// So it does in an x86 kernel, plain, of compile-time arguments, on a grid, and on a grid of compile-time arguments;
/// and in a GPU kernel, plain, of compile-time arguments and cooperative.
#[test]
fn a_kernel_with_numbers_builds_without_a_word_of_whatever_kind_it_is() -> Result {
    builds_quietly("number_checks")?;
    Ok(())
}

/// The closure that the launcher of an x86 kernel on a grid runs is the launcher's first, however many numbers the
/// kernel takes: Rust numbers the closures of a body in the order they come, and the names of the symbols hold the
/// numbers, so a question among the launcher's statements would change the names in the code of a release build. The
/// questions are in an item of their own. Needs `nm`, which says the symbols of the library, and skips without it.
#[test]
fn the_launcher_of_a_cooperative_kernel_that_takes_numbers_runs_its_first_closure() -> Result {
    builds_quietly("closure_names")?;
    let library = target_of("closure_names")?.join("debug/libclosure_names.rlib");
    let Ok(out) = Command::new("nm").arg("--demangle").arg(library).output() else {
        eprintln!("no nm here: skipped");
        return Ok(());
    };
    let symbols = String::from_utf8_lossy(&out.stdout);
    let ours: Vec<&str> = symbols.lines().filter(|s| s.contains("closure_names::")).collect();
    assert!(
        ours.iter().any(|s| s.ends_with(" T closure_names::cpu::together::{closure#0}")),
        "fixtures/closure_names.rs: `together` runs no first closure, and its library has:\n{}",
        ours.join("\n")
    );
    Ok(())
}

/// A module that takes the name of `u8`, `u32`, `str` or any number from elsewhere builds as one that
/// does not: the Rust the macros write names the primitives by their paths, `::core::primitive::u8`. So it is of the
/// constants a kernel names: a number's own, `u32::MAX`, which Rust is not asked of, as the number may be another type
/// there, and a module's, `std::f32::consts::PI`, which it is.
#[test]
fn a_module_that_gives_a_primitive_another_type_builds_as_one_that_does_not() -> Result {
    builds_quietly("primitive_names")?;
    Ok(())
}

/// A compile-time argument is no local, and no span of stable Rust keeps it apart from one of its
/// name: `__kernite_grid`, the launcher's, and `__kernite_threads` and `__kernite_shared`, of a cooperative kernel's
/// `_blocks`. Each is refused at its name, and nothing at the module's attribute, where Rust would say "expected
/// `Grid`, found `u32`", as the launcher or method never runs. So is a name written raw, `r#__kernite_grid`, which Rust
/// reads as `__kernite_grid`.
#[test]
fn a_compile_time_argument_named_as_the_launchers_parameters_is_refused_at_its_name() -> Result {
    refuses(
        "arguments",
        &[
            "src/lib.rs:27:47: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:38:47: error: `__kernite_threads` names a parameter of `k_blocks` as well",
            "src/lib.rs:49:47: error: `__kernite_shared` names a parameter of `k_blocks` as well",
            "src/lib.rs:59:43: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:70:43: error: `__kernite_grid` names a parameter of the launcher as well",
            "src/lib.rs:81:43: error: `__kernite_grid` names a parameter of the launcher as well",
            "error: could not compile `arguments` (lib) due to 6 previous errors",
        ],
    )?;
    Ok(())
}

/// A crate may forbid each lint the macro used to `allow`, and `deprecated`, and builds its kernels without a word.
#[test]
fn a_crate_that_forbids_lints_builds_its_kernels_without_a_word() -> Result {
    builds_quietly("forbidden")?;
    Ok(())
}

/// The same crate is told of a kernel that does not compile where it does not, and of nothing
/// else: its stub and its launcher, which never run, use what they take, and ask Rust the size of
/// each pointer they take or give back.
#[test]
fn a_crate_that_forbids_lints_is_told_of_a_kernel_that_does_not_compile_and_of_nothing_else() -> Result {
    // The modules given consts come last, and the second first: Rust expands them a step later.
    refuses(
        "forbidden_stubs",
        &[
            "src/lib.rs:23:13: error: `y` is not defined",
            "src/lib.rs:28:13: error: in `tile::<1>`: `y` is not defined",
            "src/lib.rs:28:13: error: in `tile::<2>`: `y` is not defined",
            "src/lib.rs:33:18: error: `y` is not defined",
            "src/lib.rs:40:28: error: `y` is not defined",
            "src/lib.rs:45:28: error: `y` is not defined",
            "src/lib.rs:76:18: error: `y` is not defined",
            "src/lib.rs:81:18: error: in `tile::<1>`: `y` is not defined",
            "src/lib.rs:81:18: error: in `tile::<2>`: `y` is not defined",
            "src/lib.rs:64:28: error: `y` is not defined",
            "src/lib.rs:69:28: error: `y` is not defined",
            "src/lib.rs:52:13: error: `y` is not defined",
            "src/lib.rs:57:18: error: `y` is not defined",
            "error: could not compile `forbidden_stubs` (lib) due to 13 previous errors",
        ],
    )?;
    Ok(())
}

/// The launcher of a cooperative kernel keeps the kernel's `expect` as written, so that one nothing
/// meets is refused once, where the kernel has it: `k_blocks` keeps no lint.
#[test]
fn the_launcher_keeps_a_kernels_expect_as_written() -> Result {
    refuses(
        "unmet",
        &[
            "src/lib.rs:10:14: error: this lint expectation is unfulfilled",
            "error: could not compile `unmet` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// A crate that forbids a lint a kernel expects is refused at the `expect`, of a cooperative GPU kernel, an x86 kernel
/// of instances and one on a grid: the launcher, or the function that picks an instance, keeps the `expect` as written,
/// and `k_blocks` keeps no lint. The function of each x86 instance has an `allow` for the `expect`, which Rust refuses
/// too, at the same place.
#[test]
fn a_crate_that_forbids_a_lint_a_kernel_expects_is_refused_at_the_expect() -> Result {
    let refused = |at: &str, level: &str| {
        format!(
            "src/lib.rs:{at}: error[E0453]: {level}(non_snake_case) incompatible with previous forbid: overruled by \
             previous forbid"
        )
    };
    refuses(
        "forbidden_expect",
        &[
            &refused("10:14", "expect"),
            &refused("18:14", "expect"),
            &refused("18:14", "allow"),
            &refused("24:14", "expect"),
            &refused("24:14", "allow"),
            "error: could not compile `forbidden_expect` (lib) due to 5 previous errors",
        ],
    )?;
    Ok(())
}

/// Clippy says "too many arguments" of a function of more than seven parameters wherever its tokens come from, and a
/// launcher takes `self` and the grid as well as the kernel's parameters: so each launcher allows it, and Clippy says
/// nothing of one of eight or nine, of each kind of kernel. It says nothing of the kernels that forbid lints either,
/// whose instances include `bool`s, nor of those that take or give back pointers, of every kind, which the macros ask
/// Rust the size of, nor of those that take parameters named `_`, which the macros name for Rust themselves. What it
/// says of a fixture's own kernels, that a public one has no `# Safety` and that a parameter is named `__0`, the
/// fixture allows: `clippy_tells_of_a_public_x86_kernel_with_no_safety_doc_at_the_kernel` holds the first.
#[test]
fn clippy_says_nothing_of_the_rust_the_macro_writes() -> Result {
    if clippy_here() {
        for name in [
            "many",
            "forbidden",
            "pointers",
            "pointer_checks",
            "number_checks",
            "primitive_names",
            "underscore",
            "docs_instructions",
            "calls",
        ] {
            let (done, said) = cargo(&["clippy", "--all-targets"], name)?;
            assert!(done && said.is_empty(), "fixtures/{name}.rs: Clippy {done}, and said:\n{}", said.join("\n"));
        }
    }
    Ok(())
}

/// That lint is the one a crate of kernels may not forbid: each launcher allows it, of however many
/// parameters, so Clippy refuses each module that has one, at its attribute.
#[test]
fn a_crate_of_kernels_may_not_forbid_clippys_too_many_arguments() -> Result {
    if clippy_here() {
        let (done, said) = cargo(&["clippy"], "many_forbidden")?;
        let allowed =
            "allow(clippy::too_many_arguments) incompatible with previous forbid: overruled by previous forbid";
        let lines = [
            format!("src/lib.rs:6:1: error[E0453]: {allowed}"),
            format!("src/lib.rs:14:1: error[E0453]: {allowed}"),
            "error: could not compile `many_forbidden` (lib) due to 2 previous errors".to_string(),
        ];
        assert!(!done && said == lines, "fixtures/many_forbidden.rs: Clippy said:\n{}", said.join("\n"));
    }
    Ok(())
}

/// A crate that forbids `unsafe_code` has kernels of slices and arrays of an aligned type, a struct of the module that
/// aligns an array of numbers, and calls them as it calls any function: the code the macro writes for one is no
/// `unsafe` of the crate's, and the kernel's docs have no `# Safety`, as any safe kernel's, but say the CPU features it
/// checks for.
#[test]
fn a_kernel_of_an_aligned_type_is_no_unsafe_fn_and_a_crate_that_forbids_unsafe_calls_it() -> Result {
    builds_quietly("aligned")?;
    let docs = documents_quietly("aligned")?.join("cpu");
    for f in ["scale", "second"] {
        let page = fs::read_to_string(docs.join(format!("fn.{f}.html")))?;
        let checks = page.contains("which it checks for each time it is called");
        assert!(!page.contains(">Safety</h2>") && !page.contains("unsafe fn") && checks, "the docs of `{f}`");
    }
    Ok(())
}

/// What Rust and kernite say of a struct that is no aligned type, where a kernel takes it: kernite says what is wrong
/// with a struct, or that the module has none of the name, at the type in the kernel's parameters, and Rust says of one
/// that it lays out other than the `#[repr(..)]`s written on it say, as `cfg_attr` makes it, or another that a `use` or
/// a `cfg` gives the name, where a kernel takes it.
#[test]
fn a_struct_that_is_no_aligned_type_is_refused_where_a_kernel_takes_it() -> Result {
    let hint = "an aligned type is a tuple struct of one array of Rust's numbers and an alignment: \
                `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`";
    let numbers = "a slice by reference holds Rust's numbers, `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32` \
                   and `f64`, or an aligned type of the module, \
                   `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`";
    let lines = [
        format!(
            "src/lib.rs:53:38: error: `Plain` has no `repr(align(..))`, which says what its address is a multiple of: \
             {hint}"
        ),
        format!("src/lib.rs:60:43: error: {numbers}; not `Nowhere`"),
        format!("src/lib.rs:67:40: error: {numbers}; not `Beside`"),
        "src/lib.rs:32:39: error[E0308]: mismatched types: expected an array with a size of 8, found one with a size \
         of 4"
            .to_string(),
        "src/lib.rs:39:40: error[E0308]: mismatched types: expected an array with a size of 8, found one with a size \
         of 4"
            .to_string(),
        "src/lib.rs:46:38: error[E0080]: evaluation panicked: `Cfg` is not laid out as kernite reads the module's \
         struct `Cfg`: aligned to 16 or its array's alignment, the greater, and as many bytes as its array, rounded up \
         to that: evaluation of `cpu::cfg::_` failed here"
            .to_string(),
        "error: could not compile `aligned_refused` (lib) due to 6 previous errors".to_string(),
    ];
    refuses("aligned_refused", &lines.each_ref().map(String::as_str))
}

/// Rust's `improper_ctypes_definitions` is the other lint a crate of kernels may not forbid, where a kernel takes a
/// slice: the function the macro writes for it allows it, so Rust refuses the crate at the module's attribute.
#[test]
fn a_crate_of_kernels_of_slices_may_not_forbid_improper_ctypes_definitions() -> Result {
    let (done, said) = cargo(&["build"], "slices_forbidden")?;
    let lines = [
        "src/lib.rs:6:1: error[E0453]: allow(improper_ctypes_definitions) incompatible with previous forbid: overruled \
         by previous forbid"
            .to_string(),
        "error: could not compile `slices_forbidden` (lib) due to 1 previous error".to_string(),
    ];
    assert!(!done && said == lines, "fixtures/slices_forbidden.rs: Rust said:\n{}", said.join("\n"));
    Ok(())
}

/// A name written raw, `r#type`, reaches Rust as written: a parameter's and a compile-time
/// argument's, in each kind of kernel that passes them on, a kernel's, a function's that a kernel
/// calls, a static's and a const's.
#[test]
fn names_written_raw_reach_rust_as_written() -> Result {
    builds_quietly("raw")?;
    Ok(())
}

/// A type's name written raw, `r#u64`, is the type Rust reads: Rust builds the crate without a word, an x86 kernel has
/// the listing of the same kernel written plain, and runs as it does, whether its types are numbers, floats, pointers,
/// a compile-time argument's, a variable's, or a static's, and the kernel is plain, of compile-time arguments or on a
/// grid; and a GPU kernel runs with the launcher Rust reads, and its static is read back as the type Rust reads.
#[test]
fn a_type_written_raw_is_the_type_rust_reads() -> Result {
    let printed = runs_quietly(&["test"], "raw_types")?;
    assert!(
        printed.contains("test result: ok. 4 passed"),
        "fixtures/raw_types.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A type named by a keyword written raw is the type Rust reads: a pointer to `r#dyn::Foo`, a struct of a module named
/// `dyn`, or to `r#mut<u64>`, a generic struct, has one word, as Rust has it, where a pointer to `dyn Foo` has two.
/// Rust builds the crate without a word, an x86 kernel has the listing of the kernel that names types of the same
/// layout by words that are no keywords, `dyn_::Foo` say, and runs as it does, whether the kernel is plain, of
/// compile-time arguments or on a grid, and a GPU kernel runs with the launcher Rust reads.
#[test]
fn a_type_named_by_a_keyword_written_raw_is_the_type_rust_reads() -> Result {
    let printed = runs_quietly(&["test"], "raw_keywords")?;
    assert!(
        printed.contains("test result: ok. 4 passed"),
        "fixtures/raw_keywords.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// An attribute kernite reads, written raw, is the attribute written plain: a kernel's `#[r#instances(..)]`, a GPU
/// kernel's `#[r#cooperative]`, `#[r#maxntid(..)]`, `#[r#reqntid(..)]`, `#[r#minnctapersm(..)]` and `#[r#maxnreg(..)]`,
/// and the module's `#[kernels(r#consts = ..)]`. Rust builds the crate without a word. An x86 module written so has the
/// listings of the one written plain, and runs as it does. A GPU module written so is the PTX of the one written plain,
/// has its launchers, `together_blocks` among them, and the driver holds a launch to its directives. A module given its
/// consts by `r#consts` reads them as one given them by `consts`.
#[test]
fn an_attribute_written_raw_is_the_attribute_written_plain() -> Result {
    let printed = runs_quietly(&["test"], "raw_attributes")?;
    assert!(
        printed.contains("test result: ok. 7 passed"),
        "fixtures/raw_attributes.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A raw string is a string for kernite, as it is for Rust, where kernite takes one: a note's text, `note(r#"a "b""#)`,
/// and a function's ABI, `extern r"sysv64"` and `extern r#"ptx-kernel"#`. Rust builds the crate without a word. An x86
/// module written so has the listings of the one written with plain strings, each note as its text says, and runs as it
/// does; a GPU module written so is the PTX of the one written with plain strings but for its lines, and its kernel
/// runs on a GPU.
#[test]
fn a_raw_string_is_a_string_for_a_note_and_for_an_abi() -> Result {
    let printed = runs_quietly(&["test"], "raw_strings")?;
    assert!(
        printed.contains("test result: ok. 5 passed"),
        "fixtures/raw_strings.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// An attribute kernite reads, written raw, is wrong as the plain one is: kernite's error alone, in the same words, at
/// the same column of a line of its own. So it is for an `#[r#instances]` with no list; two `#[r#instances(..)]`,
/// whichever way each is written, for the two are one attribute; an `#[r#cooperative(1)]`, which takes nothing; two
/// `#[r#cooperative]`; a directive with no list, `#[r#maxnreg]`; two of one directive; a directive PTX has no more,
/// `#[r#maxnctapersm(2)]`; a directive on a kernel for x86-64; and the module's own, `#[kernels(r#consts = 5)]`.
#[test]
fn an_attribute_written_raw_is_wrong_as_the_plain_one_is() -> Result {
    // The line of the attribute refused in each module of the fixture, the plain one first, then the raw one, and
    // for two of one the mixed one; the column of its name; and what is said.
    let cases: [(&[u32], u32, &str); 9] = [
        (&[8, 14], 7, "`#[instances(..)]` lists what a function is compiled for, as in `#[instances(4, 8)]`"),
        (&[21, 28, 35], 7, "a function has one `#[instances(..)]`, which lists each instance it is compiled for"),
        (&[41, 47], 7, "`#[cooperative]` takes nothing: it says that a GPU kernel's blocks wait for each other"),
        (&[54, 61, 68], 7, "a kernel has one `#[cooperative]`"),
        (&[74, 80], 7, "`#[maxnreg(..)]` gives the most registers a thread may use, as in `#[maxnreg(32)]`"),
        (&[87, 94, 101], 7, "a kernel has one `#[maxntid(..)]`"),
        (
            &[107, 113],
            7,
            "PTX has no `.maxnctapersm` from 2.1 on; `#[minnctapersm(..)]` gives the blocks an SM should hold at once, \
             at least",
        ),
        (
            &[119, 125],
            7,
            "`#[maxntid(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`; `k` is a kernel for x86-64, which the \
             process runs",
        ),
        (&[129, 134], 27, REFUSED),
    ];
    let mut said = vec![];
    for (lines, column, message) in cases {
        said.extend(lines.iter().map(|line| format!("src/lib.rs:{line}:{column}: error: {message}")));
    }
    said.push(format!("error: could not compile `raw_attributes_refused` (lib) due to {} previous errors", said.len()));
    refuses("raw_attributes_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// What kernite says of each `inline` that fixture `name` writes in an attribute, outside its comments, at the
/// `line:column` of the word, or of its `r#`, in the order of the fixture.
fn refused_inline(name: &str) -> Result<Vec<String>> {
    let mut said = vec![];
    for (line, code) in code_lines(name)? {
        if code.trim_start().starts_with("#[")
            && let Some(at) = code.find("inline")
        {
            let at = if code.get(..at).is_some_and(|before| before.ends_with("r#")) { at - 2 } else { at };
            said.push(format!(
                "src/lib.rs:{line}:{}: error: a helper is always inlined, and nothing else is: `#[inline]` changes \
                 nothing kernite compiles",
                at + 1
            ));
        }
    }
    Ok(said)
}

/// A function or a static with `#[inline]`, in any form, is kernite's error alone, once, at its `inline`, as the
/// module's other errors are: for a helper; an `extern "ptx-func"` function; an x86 kernel and a GPU kernel, plain, of
/// compile-time arguments, and on a grid on x86 and cooperative on a GPU, with the attribute before kernite's own and
/// after; and a static in the process's memory and one on the GPU, global and constant. Rust says nothing: not that an
/// x86 kernel's `#[inline]` is incompatible with `#[unsafe(naked)]`, and nothing of a launcher, of the function that
/// picks an instance, or of a static's method, where the attribute would go if the macros handed it on. Each item has
/// `#[inline(never)]`, which would win over the `#[inline(always)]` of the function that picks an instance, and an x86
/// kernel has each other way to write it: with an argument, as a value, written raw, and inside `cfg_attr(..)`,
/// whatever its condition.
#[test]
fn an_inline_attribute_is_kernites_error_alone() -> Result {
    let mut said = refused_inline("inline_refused")?;
    assert_eq!(said.len(), 31, "the fixture writes 31 attributes");
    said.push(format!("error: could not compile `inline_refused` (lib) due to {} previous errors", said.len()));
    refuses("inline_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A const with `#[inline]` is Rust's error, in its words, at its `inline`: the macros hand it to Rust as written, and
/// kernite says nothing of it.
#[test]
fn an_inline_attribute_on_a_const_is_rusts_error() -> Result {
    refuses(
        "inline_on_const",
        &[
            "src/lib.rs:6:7: error: the `inline` attribute cannot be used on constants",
            "error: could not compile `inline_on_const` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// An attribute on a static of GPU kernels that is not for memory on the GPU is kernite's error alone, once, at the
/// attribute's name, in the same words for each but the static's name, as written, and the attribute's, a raw one
/// plain. So it is for an attribute of a symbol: `#[unsafe(no_mangle)]`, `#[unsafe(export_name = ..)]`,
/// `#[unsafe(link_section = ..)]` and `#[used]`, which the static's method, `Kernels::COUNTS`, would have exported,
/// placed or kept as its own; for one of the host's code, `#[cold]` and `#[track_caller]`; and for any other: one of
/// Rust's, `#[must_use]`, `#[derive(..)]` and `#[repr(..)]`, one of a tool that is not `rustfmt`,
/// `#[clippy::cognitive_complexity = ..]`, and one that nothing reads. Rust says nothing, for the method is written
/// without the attribute: a use of it in Rust, outside the module, is no error. It is the same for the attribute
/// written raw; in a `cfg_attr(..)`, whatever its condition, beside one the method takes, and inside another
/// `cfg_attr(..)`; for each attribute of a static; and for a constant, which is memory on the GPU as global memory is.
/// A static that `cfg` leaves out says nothing.
#[test]
fn an_attribute_that_is_not_for_memory_on_the_gpu_is_kernites_error_alone() -> Result {
    // The line and the column of each attribute's name, the static it is on, as written, and the attribute's name.
    let refused: [(u32, u32, &str, &str); 22] = [
        (8, 14, "COUNTS", "no_mangle"),
        (14, 14, "COUNTS", "export_name"),
        (20, 14, "COUNTS", "link_section"),
        (26, 7, "COUNTS", "cold"),
        (32, 7, "COUNTS", "track_caller"),
        (38, 7, "COUNTS", "used"),
        (46, 7, "r#type", "used"),
        (49, 14, "RAW_UNSAFE", "no_mangle"),
        (52, 30, "HOLDS", "no_mangle"),
        (55, 23, "FALSE", "used"),
        (58, 63, "BESIDE", "used"),
        (61, 39, "NESTED", "cold"),
        (69, 7, "MUST_USE", "must_use"),
        (72, 7, "DERIVE", "derive"),
        (75, 7, "REPR", "repr"),
        (78, 7, "CLIPPY", "clippy::cognitive_complexity"),
        (81, 7, "UNKNOWN", "nothing_reads_this"),
        (90, 7, "MANY", "used"),
        (92, 7, "MANY", "cold"),
        (95, 7, "WEIGHTS", "used"),
        (103, 7, "HERE", "used"),
        (111, 7, "COUNTS", "used"),
    ];
    let mut said: Vec<String> = refused
        .iter()
        .map(|(line, column, name, attr)| {
            format!(
                "src/lib.rs:{line}:{column}: error: `{name}` is memory on the GPU, which `{attr}` is not for: a static \
                 of GPU kernels takes a doc, `cfg`, `deprecated`, the level of a lint, and a `rustfmt` attribute, \
                 alone or in a `cfg_attr(..)`"
            )
        })
        .collect();
    said.push(format!("error: could not compile `static_attrs_refused` (lib) due to {} previous errors", said.len()));
    refuses("static_attrs_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A static of GPU kernels gives its method, `Kernels::COUNTS`, each attribute it takes, and Rust says of the method
/// what the attribute makes it say. A module that denies `missing_docs` is told of no static that has a doc, written as
/// `///`, as `#[doc = ..]` and in a `cfg_attr(..)`, nor of one with `#[doc(hidden)]`, `#[allow(missing_docs)]`, alone
/// or in a `cfg_attr(..)`, or `#[expect(missing_docs)]`; it is told of one with none, at the static; of one whose
/// doc and level are in a `cfg_attr(..)` that does not hold, which Rust leaves out as it does of any item; and of none
/// that `cfg` leaves out, which has no method. The level that a static gives its method is Rust's for it: `#[warn(..)]`
/// is a warning, `#[deny(..)]` and `#[forbid(..)]` an error, and an `#[expect(..)]` that no lint meets a warning, at
/// the attribute. A deprecated static is told of at each use of its method, and a table with `#[rustfmt::skip]` is a
/// static as any is. A static of x86 kernels is a `static` of Rust's: it keeps `#[used]`, which a static of GPU kernels
/// refuses, and when it is deprecated it is told of at its use as a static is.
#[test]
fn a_static_of_gpu_kernels_gives_its_method_the_attributes_it_takes() -> Result {
    refuses(
        "static_attrs_kept",
        &[
            "src/lib.rs:125:84: error: use of deprecated static `cpu::OLD`: use `KEPT`",
            "src/lib.rs:125:38: error: use of deprecated method `kept::Kernels::OLD`: use `HERE`",
            "src/lib.rs:42:5: error: missing documentation for a method",
            "src/lib.rs:53:5: error: missing documentation for a method",
            "src/lib.rs:61:5: warning: missing documentation for a method",
            "src/lib.rs:68:5: error: missing documentation for a method",
            "src/lib.rs:75:5: error: missing documentation for a method",
            "src/lib.rs:81:14: warning: this lint expectation is unfulfilled",
            "error: could not compile `static_attrs_kept` (lib) due to 6 previous errors; 2 warnings emitted",
        ],
    )?;
    Ok(())
}

/// An attribute on a helper or an `extern "ptx-func"` function that is not for it is kernite's error alone, once, at
/// the attribute's name, in the same words for each but what the item is, its name, as written, and the attribute's, a
/// raw one plain, as it is on a static of GPU kernels: neither is a symbol of the host's nor a function of Rust's. So
/// it is for an attribute of a symbol, `#[unsafe(no_mangle)]`, `#[unsafe(export_name = ..)]`,
/// `#[unsafe(link_section = ..)]` and `#[used]`; for one of a function, `#[cold]` and `#[track_caller]`; and for any
/// other: one of Rust's, `#[must_use]`, `#[derive(..)]` and `#[repr(..)]`, one of a tool that is not `rustfmt`, and one
/// that nothing defines, `#[foo]`, of which Rust says "cannot find attribute `foo` in this scope" on a function of its
/// own. It is the same for the attribute written raw, on an item named raw; in a `cfg_attr(..)`, whatever its
/// condition, beside one the item takes, and inside another `cfg_attr(..)`; and for each attribute of an item. An item
/// that `cfg` leaves out says nothing. Rust says nothing of the attribute, which is not written to it, nor of a
/// kernel's call of the item.
#[test]
fn an_attribute_that_is_not_for_a_helper_or_a_gpu_function_is_kernites_error_alone() -> Result {
    // The line and the column of each attribute's name, the item it is on, as written, and the attribute's name.
    let helpers: [(u32, u32, &str, &str); 20] = [
        (9, 14, "no_mangle", "no_mangle"),
        (14, 14, "export_name", "export_name"),
        (19, 14, "link_section", "link_section"),
        (24, 7, "cold", "cold"),
        (29, 7, "track_caller", "track_caller"),
        (34, 7, "used", "used"),
        (41, 7, "r#type", "used"),
        (46, 14, "raw_unsafe", "no_mangle"),
        (51, 30, "holds", "no_mangle"),
        (56, 23, "false_condition", "used"),
        (61, 61, "beside", "used"),
        (66, 39, "nested", "cold"),
        (73, 7, "must_use", "must_use"),
        (78, 7, "derive", "derive"),
        (83, 7, "repr", "repr"),
        (88, 7, "clippy", "clippy::cognitive_complexity"),
        (93, 7, "unknown", "foo"),
        (101, 7, "many", "used"),
        (103, 7, "many", "cold"),
        (115, 7, "here", "used"),
    ];
    let functions: [(u32, u32, &str, &str); 8] = [
        (150, 7, "odd", "foo"),
        (155, 7, "must_use", "must_use"),
        (160, 14, "no_mangle", "no_mangle"),
        (165, 7, "r#type", "used"),
        (170, 23, "false_condition", "cold"),
        (176, 7, "many", "used"),
        (178, 7, "many", "cold"),
        (190, 7, "here", "used"),
    ];
    let said = |is: &str, found: &[(u32, u32, &str, &str)]| -> Vec<String> {
        found
            .iter()
            .map(|(line, column, name, attr)| {
                format!(
                    "src/lib.rs:{line}:{column}: error: `{name}` is {is}, which `{attr}` is not for: {is} takes a doc, \
                     `cfg`, `deprecated`, the level of a lint, and a `rustfmt` attribute, alone or in a `cfg_attr(..)`"
                )
            })
            .collect()
    };
    let mut lines = said("a helper", &helpers);
    lines.extend(said("an `extern \"ptx-func\"` function", &functions));
    lines.push(format!("error: could not compile `helper_attrs_refused` (lib) due to {} previous errors", lines.len()));
    refuses("helper_attrs_refused", &lines.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A helper and an `extern "ptx-func"` function take each attribute that says how Rust has them, and Rust says nothing
/// of any: a doc, written as `///`, as `#[doc = ..]`, as `#[doc(hidden)]` and in a `cfg_attr(..)`; `cfg`; `deprecated`,
/// alone, with a `since` and a `note`, and in a `cfg_attr(..)`; the level of a lint, `allow`, `warn`, `deny` and
/// `forbid`, and an `expect` that a use of a deprecated item meets; and `#[rustfmt::skip]`.
#[test]
fn a_helper_and_a_gpu_function_take_the_attributes_that_say_how_rust_has_them() -> Result {
    builds_quietly("helper_attrs_kept")?;
    Ok(())
}

/// Rust reads the `deprecated` of each helper and each `extern "ptx-func"` function as it reads a function of its own,
/// whether a kernel names it or not: a `deprecated` that is malformed is Rust's error at the attribute, in its words,
/// once. So it is for one in a `cfg_attr(..)` that holds, for two on an item, "multiple `deprecated` attributes", for
/// an item that a kernel names and one that `cfg` leaves out names too, and for an item that only a kernel under a
/// `cfg` names, whether the `cfg` holds or not. Rust says nothing of one that is not malformed, of one in a
/// `cfg_attr(..)` that does not hold, nor of an item that `cfg` leaves out. Cargo prints, of each module, the errors of
/// the items that no kernel names first, and those of the items that a kernel names after, for Rust reads their
/// `deprecated` where the kernel names them.
#[test]
fn rust_says_a_malformed_deprecated_of_a_helper_or_a_gpu_function_once_whether_a_kernel_names_it_or_not() -> Result {
    refuses(
        "helper_deprecated_malformed",
        &[
            "src/lib.rs:15:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:21:23: error[E0538]: malformed `deprecated` attribute input",
            "src/lib.rs:28:5: error: multiple `deprecated` attributes: help: remove this attribute",
            "src/lib.rs:53:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:9:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:59:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:101:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:107:23: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:126:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:95:7: error[E0538]: malformed `deprecated` attribute input",
            "src/lib.rs:132:7: error[E0539]: malformed `deprecated` attribute input",
            "error: could not compile `helper_deprecated_malformed` (lib) due to 11 previous errors",
        ],
    )?;
    Ok(())
}

/// Rust says a malformed `deprecated` of a helper or an `extern "ptx-func"` function once, and counts it once, though
/// kernels name the item at more than one place, as it does of a function of its own that is called at many: a helper
/// that another helper calls, which two kernels call (20:7); one that two kernels call, one of them of two instances
/// (8:7); one that a kernel calls twice (14:7); and a function that one kernel calls twice and another calls (64:7).
/// Cargo says them in the order of the first place that names each. The macros write the function that stands in for an
/// item once for all the places of a block, for where the build is incremental, as these are, Rust counts an error in a
/// `deprecated` once for each function that has it.
#[test]
fn rust_counts_a_malformed_deprecated_of_a_helper_or_a_gpu_function_once_though_kernels_name_it_at_many_places()
-> Result {
    refuses(
        "helper_deprecated_malformed_named_twice",
        &[
            "src/lib.rs:20:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:8:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:14:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:64:7: error[E0539]: malformed `deprecated` attribute input",
            "error: could not compile `helper_deprecated_malformed_named_twice` (lib) due to 4 previous errors",
        ],
    )?;
    Ok(())
}

/// Rust says a malformed `deprecated` once, at the attribute, but counts it once for each function that has it, where
/// the build is incremental, as these are: the function of each kernel, helper or function with a level whose code
/// names the item, the one of all the other places, and the launcher of a GPU kernel. A helper that two kernels and a
/// helper with a level name, and two kernels with none (9:7), counts four; a function that a kernel and a function with
/// a level name, and a kernel with none (60:7), counts three; and a GPU kernel whose address two kernels take (82:7)
/// counts two, for its launcher.
#[test]
fn rust_counts_a_malformed_deprecated_once_for_each_item_with_a_level_that_names_it_and_for_a_launcher() -> Result {
    refuses(
        "helper_deprecated_malformed_counted_more",
        &[
            "src/lib.rs:9:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:60:7: error[E0539]: malformed `deprecated` attribute input",
            "src/lib.rs:82:7: error[E0539]: malformed `deprecated` attribute input",
            "error: could not compile `helper_deprecated_malformed_counted_more` (lib) due to 9 previous errors",
        ],
    )?;
    Ok(())
}

/// An item of a module of kernels with no doc is told of by `missing_docs` at the item, as Rust tells of an item of
/// plain Rust, and not at the module's `#[kernite_macros::kernels]`: each of two statics of GPU kernels, which are
/// methods of `Kernels`; each static of x86 kernels, near `rip` and far from it; and each x86 kernel that the macros
/// write a function for, plain, giving back a number, a pointer or `()`, and of instances. A static or a kernel with a
/// doc is not told of, nor is a GPU kernel or an x86 kernel on a grid, whose launcher the macros write with a doc, nor
/// an x86 kernel that names a static of its module, whose safety contract they write as a doc, nor one whose code needs
/// a CPU feature past x86-64's own, `avx` here, an `unsafe fn` or not, plain or of instances, whose doc they write to
/// name the features.
#[test]
fn an_item_of_kernels_with_no_doc_is_told_of_at_the_item() -> Result {
    refuses(
        "missing_docs_at_item",
        &[
            "src/lib.rs:14:5: error: missing documentation for a method",
            "src/lib.rs:19:5: error: missing documentation for a method",
            "src/lib.rs:31:5: error: missing documentation for a static",
            "src/lib.rs:33:5: error: missing documentation for a static",
            "src/lib.rs:38:5: error: missing documentation for a function",
            "src/lib.rs:40:5: error: missing documentation for a function",
            "src/lib.rs:44:5: error: missing documentation for a function",
            "src/lib.rs:48:5: error: missing documentation for a function",
            "src/lib.rs:51:5: error: missing documentation for a function",
            "src/lib.rs:58:5: error: missing documentation for a function",
            "error: could not compile `missing_docs_at_item` (lib) due to 10 previous errors",
        ],
    )?;
    Ok(())
}

/// Clippy tells of a public x86 kernel whose docs have no `# Safety` at the kernel, as it tells of an `unsafe fn` of
/// Rust's own: a plain kernel, one that gives back a number, and one of instances. It says nothing of a kernel whose
/// docs have one, of a kernel that names a static of its module, plain or of instances, whose contract the macros write
/// as one, of a kernel that needs a CPU feature past x86-64's own, `avx` here, an `unsafe fn` or not, plain or of
/// instances, whose features the macros write into one, of a kernel on a grid, nor of a GPU kernel, whose launcher has
/// the macros'. Rust has a kernel that is no `unsafe fn` and needs a feature as unsafe to call where the caller does
/// not have it, so Clippy asks it for a `# Safety` as well.
#[test]
fn clippy_tells_of_a_public_x86_kernel_with_no_safety_doc_at_the_kernel() -> Result {
    if clippy_here() {
        let (done, said) = cargo(&["clippy"], "missing_safety_doc_at_item")?;
        let missing = "warning: unsafe function's docs are missing a `# Safety` section";
        let lines = [15, 18, 24].map(|line| format!("src/lib.rs:{line}:5: {missing}"));
        assert!(
            done && said == lines,
            "fixtures/missing_safety_doc_at_item.rs: Clippy {done}, and said:\n{}",
            said.join("\n")
        );
    }
    Ok(())
}

/// A use of a deprecated static or function by a kernel is told of once, at the use, as Rust tells of a use in a
/// function of its own: a static that one x86 kernel names, `ONCE`, once; `TWICE`, which a kernel names twice, at each
/// of the two places; a function that a kernel calls, `old`; and a static of GPU kernels that a kernel names, `COUNTS`,
/// which Rust tells of as a use of its method, `Kernels::COUNTS`. Rust says nothing at the module's attribute, where no
/// kernel writes a name, and nothing of the statics that no kernel names, `UNUSED` of each module. Cargo says once a
/// line that two errors share, so the count of five is what shows that no place is told of twice.
#[test]
fn a_kernels_use_of_a_deprecated_item_is_told_of_once_at_the_use() -> Result {
    refuses(
        "deprecated_uses",
        &[
            "src/lib.rs:40:17: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:34:17: error: use of deprecated static `cpu::ONCE`",
            "src/lib.rs:35:17: error: use of deprecated static `cpu::TWICE`: use `ONCE`",
            "src/lib.rs:38:17: error: use of deprecated static `cpu::TWICE`: use `ONCE`",
            "src/lib.rs:56:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "error: could not compile `deprecated_uses` (lib) due to 5 previous errors",
        ],
    )?;
    Ok(())
}

/// A use of a deprecated helper, `extern "ptx-func"` function or GPU kernel is told of at the name, once for each place
/// a kernel, a function or a helper writes it, as Rust tells of a use of a deprecated function of its own: Rust never
/// sees the code of any of them, so the macros write a function of the name and the `deprecated`, once for all the
/// places of a block, with a use at each, and Rust says its path, `cpu::_::touch`. On x86, `touch` is told of where
/// `names` calls it (53:9), at each of the two places in `twice` (62:9, 63:9), in `both`, a helper that two kernels
/// call, once (48:9), in `many`, which has two instances, once (79:9), and in `old`, a deprecated helper (43:9): Rust
/// tells of a use in a deprecated function as it does of any, but not of one in the item itself. `loud`, which
/// `cfg_attr` deprecates (54:9), `old` (56:9) and `r#type` (57:9) are told of at the call in `names`; `quiet`, which
/// `cfg_attr` does not, is not, nor is `unused`, which no kernel calls, nor `touch` in `gone`, which `cfg` leaves out.
/// On the GPU, `old` is told of at a call from a function (129:17), at a call from a kernel (136:17) and at the address
/// the kernel takes (137:21), `gcd` at the kernel's call (138:17) and not at its own, `bump`, a helper, at its call
/// (140:9), and `spent`, a kernel, at the address `run` takes (141:21).
#[test]
fn a_use_of_a_deprecated_helper_or_function_is_told_of_at_each_place() -> Result {
    refuses(
        "deprecated_helpers",
        &[
            "src/lib.rs:43:9: error: use of deprecated function `cpu::_::touch`: use `fresh`",
            "src/lib.rs:53:9: error: use of deprecated function `cpu::_::touch`: use `fresh`",
            "src/lib.rs:54:9: error: use of deprecated function `cpu::_::loud`",
            "src/lib.rs:56:9: error: use of deprecated function `cpu::_::old`",
            "src/lib.rs:57:9: error: use of deprecated function `cpu::_::r#type`",
            "src/lib.rs:62:9: error: use of deprecated function `cpu::_::touch`: use `fresh`",
            "src/lib.rs:63:9: error: use of deprecated function `cpu::_::touch`: use `fresh`",
            "src/lib.rs:48:9: error: use of deprecated function `cpu::_::touch`: use `fresh`",
            "src/lib.rs:79:9: error: use of deprecated function `cpu::_::touch`: use `fresh`",
            "src/lib.rs:129:17: error: use of deprecated function `gpu::_::old`: use `fresh`",
            "src/lib.rs:136:17: error: use of deprecated function `gpu::_::old`: use `fresh`",
            "src/lib.rs:137:21: error: use of deprecated function `gpu::_::old`: use `fresh`",
            "src/lib.rs:138:17: error: use of deprecated function `gpu::_::gcd`",
            "src/lib.rs:140:9: error: use of deprecated function `gpu::_::bump`",
            "src/lib.rs:141:21: error: use of deprecated function `gpu::_::spent`",
            "error: could not compile `deprecated_helpers` (lib) due to 15 previous errors",
        ],
    )?;
    Ok(())
}

/// A deprecated helper or `extern "ptx-func"` function is told of at a kernel that `cfg` keeps, though a kernel that
/// `cfg` leaves out names it before: the function that the macros write for the item, once for all the places of the
/// module, is there where the `cfg` of any place holds, and not where the first one's does.
#[test]
fn a_deprecated_item_is_told_of_at_a_kernel_that_cfg_keeps_though_one_it_leaves_out_names_it_first() -> Result {
    refuses(
        "deprecated_left_out_first",
        &[
            "src/lib.rs:22:9: error: use of deprecated function `cpu::_::old`",
            "src/lib.rs:45:17: error: use of deprecated function `gpu::_::old`",
            "error: could not compile `deprecated_left_out_first` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// A use of a deprecated x86 kernel of instances by a kernel is told of at the name, once for each place a kernel
/// writes an instance of it, as Rust tells of a use of a deprecated generic function of its own: a call of `old::<2>`;
/// of `old::<1>` and then `old::<2>`, two instances of one function; of `old::<2>` at two places; of the instance that
/// the kernel's own argument names, `old::<M>`, which a kernel of two instances writes at one place; and of an instance
/// of three arguments, a number, a `bool` and a negative number, `shapes::<4, false, -2>`. A place in a helper that two
/// kernels call, `old::<1>`, is told of once. Rust says nothing at the module's attribute, nor of `unused`, which no
/// kernel calls, nor of `rec`, which calls its own instance, as Rust does not tell of a use inside the item deprecated.
/// Cargo says once a line that two errors share, so the count, eight for eight lines, shows that no place is told of
/// twice.
#[test]
fn a_kernels_call_of_an_instance_of_a_deprecated_kernel_is_told_of_at_each_place() -> Result {
    refuses(
        "deprecated_instances",
        &[
            "src/lib.rs:26:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:31:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:32:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:37:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:38:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:44:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:49:14: error: use of deprecated function `cpu::old`: use `fresh`",
            "src/lib.rs:75:14: error: use of deprecated function `cpu::shapes`",
            "error: could not compile `deprecated_instances` (lib) due to 8 previous errors",
        ],
    )?;
    Ok(())
}

/// A kernel is a function, and Rust tells of a deprecated static at the first place each function writes it: `EACH` of
/// a kernel of two instances is two errors at its first place and one at the place after, and of a helper that two
/// kernels call, two at its one place: five under `deny`. Cargo says the two at a place as one line, so the count is
/// what shows them. It says the first places, those of the functions, before the later ones.
#[test]
fn a_deprecated_static_is_told_of_for_each_instance_and_each_kernel_that_calls_the_helper_that_names_it() -> Result {
    refuses(
        "deprecated_functions",
        &[
            "src/lib.rs:14:17: error: use of deprecated static `cpu::EACH`",
            "src/lib.rs:21:17: error: use of deprecated static `cpu::EACH`",
            "src/lib.rs:16:17: error: use of deprecated static `cpu::EACH`",
            "error: could not compile `deprecated_functions` (lib) due to 5 previous errors",
        ],
    )?;
    Ok(())
}

/// A kernel that allows `deprecated` is told of nothing, by Rust, at any place its code names a deprecated item, though
/// the crate denies the lint: a static at each of its places, a constant, a helper, an x86 kernel and an instance of
/// one, an x86 kernel of no compile-time arguments, which it calls, and on the GPU a static, a function, a helper and
/// the address of a kernel. So it is for a kernel of instances, whose code is a function for each, for one on a grid,
/// and for a kernel whose `allow` is in a `cfg_attr`.
#[test]
fn a_kernel_that_allows_a_lint_is_told_of_nothing_at_any_place_it_names_a_deprecated_item() -> Result {
    builds_quietly("levels_allowed")?;
    Ok(())
}

/// A kernel that raises a lint, by `warn`, `deny` or `forbid`, is told of at each place its code names a deprecated
/// item, as a warning or an error though the crate allows the lint: a static at each place, a constant, a helper, a
/// kernel it calls and the function of each instance of a kernel on x86, and on the GPU a function, a static and a
/// constant, of a kernel and of a cooperative one. `crate_level` sets no level, and Rust says nothing of it. The
/// kernel's level holds at no place in a helper: `names_after` is told of its own place of `BIG` and not of the
/// helper's. Cargo says once a line that two errors share, so the count has a second error for each first place of
/// `BIG` in `forbidden` and `team`, and of `leaf` in `forbidden`, which each of their two instances writes.
#[test]
fn a_kernel_that_raises_a_lint_is_told_of_at_each_place_it_names_a_deprecated_item_at_that_level() -> Result {
    refuses(
        "levels_raised",
        &[
            "src/lib.rs:44:17: warning: use of deprecated static `cpu::BIG`",
            "src/lib.rs:45:22: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:46:17: warning: use of deprecated static `cpu::BIG`",
            "src/lib.rs:48:9: warning: use of deprecated function `cpu::warned::_::touch`",
            "src/lib.rs:57:17: warning: use of deprecated static `cpu::BIG`",
            "src/lib.rs:70:14: error: use of deprecated function `cpu::leaf`",
            "src/lib.rs:65:17: error: use of deprecated static `cpu::BIG`",
            "src/lib.rs:66:22: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:67:17: error: use of deprecated static `cpu::BIG`",
            "src/lib.rs:69:9: error: use of deprecated function `cpu::denied::_::touch`",
            "src/lib.rs:71:14: error: use of deprecated function `cpu::leaf`",
            "src/lib.rs:80:17: error: use of deprecated static `cpu::BIG`",
            "src/lib.rs:81:22: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:82:9: error: use of deprecated function `cpu::forbidden::_::touch`",
            "src/lib.rs:84:14: error: use of deprecated function `cpu::leaf`",
            "src/lib.rs:83:14: error: use of deprecated function `cpu::leaf`",
            "src/lib.rs:78:17: error: use of deprecated static `cpu::BIG`",
            "src/lib.rs:94:17: error: use of deprecated static `cpu::BIG`",
            "src/lib.rs:95:22: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:96:9: error: use of deprecated function `cpu::team::_::touch`",
            "src/lib.rs:92:17: error: use of deprecated static `cpu::BIG`",
            "src/lib.rs:126:42: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:127:17: warning: use of deprecated function `gpu::Kernels::warned::_::old`",
            "src/lib.rs:135:42: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:136:17: error: use of deprecated function `gpu::Kernels::denied::_::old`",
            "src/lib.rs:145:42: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:146:17: error: use of deprecated function `gpu::Kernels::forbidden::_::old`",
            "src/lib.rs:126:29: warning: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:128:29: warning: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:135:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:137:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:145:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:147:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "error: could not compile `levels_raised` (lib) due to 27 previous errors; 9 warnings emitted",
        ],
    )?;
    Ok(())
}

/// A kernel that lowers a lint, by `warn`, or expects it, is told of at each place its code names a deprecated item,
/// where the crate denies the lint: of `warned` as a warning at each place, and of `expected` nothing, as each place
/// meets its expectation, on x86 and on the GPU. So it is of the first place of the static `BIG` in the x86 kernel of
/// instances `expected` and in `once`, on a grid, an operand of the function of each instance, which allows the lint
/// the kernel expects: `once` names `BIG` there alone. Of `unmet`, whose code names none, Rust says that its
/// expectation is unfulfilled, once, at the attribute. `crate_level` sets no level, and each place of it is an error.
#[test]
fn a_kernel_that_lowers_a_lint_or_expects_it_is_told_of_at_each_place_it_names_a_deprecated_item_at_that_level()
-> Result {
    refuses(
        "levels_lowered",
        &[
            "src/lib.rs:35:22: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:36:26: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:37:9: warning: use of deprecated function `cpu::warned::_::touch`",
            "src/lib.rs:25:22: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:26:26: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:27:9: error: use of deprecated function `cpu::_::touch`",
            "src/lib.rs:88:42: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:89:17: error: use of deprecated function `gpu::_::old`",
            "src/lib.rs:97:42: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:98:17: warning: use of deprecated function `gpu::Kernels::warned::_::old`",
            "src/lib.rs:88:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:90:29: error: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:97:29: warning: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:99:29: warning: use of deprecated method `gpu::Kernels::COUNTS`",
            "src/lib.rs:62:14: warning: this lint expectation is unfulfilled",
            "src/lib.rs:112:14: warning: this lint expectation is unfulfilled",
            "error: could not compile `levels_lowered` (lib) due to 7 previous errors; 9 warnings emitted",
        ],
    )?;
    Ok(())
}

/// The level a helper, or an `extern "ptx-func"` function, sets holds at each place its own code names a deprecated
/// item, and the level of the kernel that calls it does not reach in. Rust tells of `allows` nothing, though `plain`,
/// which calls it, sets no level and the crate denies the lint; of `warns` and `warns_bump` as a warning; and of `lets`
/// at each place, though `quiet`, which calls it, allows the lint: a function and a constant on x86, the static
/// `COUNTS`, which `quiet` names by an operand too, and on the GPU a function and a helper. Of `expects`, whose places
/// all meet its expectation, it tells nothing, and of `unmet`, whose code names none, that its expectation is
/// unfulfilled, once, at the attribute. `gone` is left out by `cfg`, on x86 and on the GPU, and Rust says nothing of
/// its expectation; nor of the expectation of `alone`, which no kernel calls, on x86 and on the GPU, nor of `hidden`,
/// which only a kernel that `cfg` leaves out calls: kernite reads a helper's code only where a kernel calls it. Of
/// `spare`, an `extern "ptx-func"` function that no kernel calls, it says that its expectation is unfulfilled.
#[test]
fn the_level_a_helper_sets_holds_at_each_place_in_its_code_and_the_level_of_its_kernel_does_not_reach_in() -> Result {
    refuses(
        "levels_helpers",
        &[
            "src/lib.rs:33:9: warning: use of deprecated function `cpu::_::touch`",
            "src/lib.rs:37:9: error: use of deprecated function `cpu::_::touch`",
            "src/lib.rs:38:22: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:70:17: error: use of deprecated static `cpu::COUNTS`",
            "src/lib.rs:108:9: warning: use of deprecated function `gpu::_::bump`",
            "src/lib.rs:143:17: warning: use of deprecated function `gpu::_::old`",
            "src/lib.rs:149:17: error: use of deprecated function `gpu::_::old`",
            "src/lib.rs:112:9: error: use of deprecated function `gpu::_::bump`",
            "src/lib.rs:47:14: warning: this lint expectation is unfulfilled",
            "src/lib.rs:160:14: warning: this lint expectation is unfulfilled",
            "src/lib.rs:165:14: warning: this lint expectation is unfulfilled",
            "error: could not compile `levels_helpers` (lib) due to 5 previous errors; 6 warnings emitted",
        ],
    )?;
    Ok(())
}

/// Rust cannot hold every level at the naked function of an x86 kernel. The first place a kernel's code names a static
/// is an operand of the function, which Rust tells of at the kernel's level where the kernel neither allows the lint
/// nor expects it, whichever helper's code the place is in: `warns_through` is told of the place in the helper `names`
/// as a warning, though the helper sets no level, and `through` of the place in `allows_names` as an error, though the
/// helper allows the lint. A plain kernel's function is the naked one, and `expects` is Rust's own error, in its words.
#[test]
fn rust_cannot_hold_every_level_at_the_naked_function_of_an_x86_kernel() -> Result {
    let no_expect = "error[E0736]: attribute incompatible with `#[unsafe(naked)]`: the `expect` attribute is \
                     incompatible with `#[unsafe(naked)]`";
    refuses(
        "levels_limits",
        &[
            &format!("src/lib.rs:37:7: {no_expect}"),
            "src/lib.rs:14:17: warning: use of deprecated static `cpu::BIG`",
            "src/lib.rs:20:17: error: use of deprecated static `cpu::BIG`",
            "error: could not compile `levels_limits` (lib) due to 2 previous errors; 1 warning emitted",
        ],
    )?;
    Ok(())
}

/// A kernel that Rust does not get the code of is told of at the level it sets at each place its code names a
/// deprecated item, as one it does: `plain` and `tiles` of x86 give back a type with a `_` in it, and `team` of x86 and
/// the GPU's `tiles` have an instance that does not compile. Each place is a warning though the crate allows the lint,
/// and Rust says its own error, kernite's or Rust's, beside them.
#[test]
fn a_kernel_rust_does_not_get_the_code_of_is_told_of_at_each_place_it_names_a_deprecated_item_at_its_level() -> Result {
    refuses(
        "levels_stubs",
        &[
            "src/lib.rs:39:22: error: in `team::<300>`: `mov` wants an integer of 8 bits; this is the integer 300",
            "src/lib.rs:61:30: error: in `tiles::<70000>`: `st.global.u16` wants 16 bits; 70000 does not fit them",
            "src/lib.rs:19:9: warning: use of deprecated function `cpu::plain::_::touch`",
            "src/lib.rs:20:22: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:27:9: warning: use of deprecated function `cpu::tiles::_::touch`",
            "src/lib.rs:28:22: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:37:9: warning: use of deprecated function `cpu::team::_::touch`",
            "src/lib.rs:38:22: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:59:17: warning: use of deprecated function `gpu::Kernels::tiles::_::old`",
            "src/lib.rs:60:30: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:18:65: error[E0121]: the placeholder `_` is not allowed within types on item \
                 signatures for return types: not allowed in type signatures",
            "src/lib.rs:26:79: error[E0121]: the placeholder `_` is not allowed within types on item \
                 signatures for return types: not allowed in type signatures",
            "error: could not compile `levels_stubs` (lib) due to 4 previous errors; 8 warnings emitted",
        ],
    )?;
    Ok(())
}

/// A static that allows a lint is told of nothing, by Rust, at any place its type or its data names a deprecated item,
/// though the crate denies the lint: on x86, a static in reach of `rip` and one far from it, and on the GPU, one in
/// constant memory and one in global memory. So it is of a static whose `allow` is in a `cfg_attr(..)`.
#[test]
fn a_static_that_allows_a_lint_is_told_of_nothing_at_any_place_it_names_a_deprecated_item() -> Result {
    builds_quietly("levels_statics_allowed")?;
    Ok(())
}

/// A static that raises a lint, by `warn`, `deny` or `forbid`, is told of at each place its type or its data names a
/// deprecated item, as a warning or an error though the crate allows the lint: on x86, a static in reach of `rip` and
/// one far from it, and on the GPU, one in constant memory and one in global memory. `CRATE` sets no level, and Rust
/// says nothing of it.
#[test]
fn a_static_that_raises_a_lint_is_told_of_at_each_place_it_names_a_deprecated_item_at_that_level() -> Result {
    refuses(
        "levels_statics_raised",
        &[
            "src/lib.rs:20:35: warning: use of deprecated constant `cpu::N`",
            "src/lib.rs:20:42: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:20:45: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:23:36: error: use of deprecated constant `cpu::N`",
            "src/lib.rs:23:43: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:23:46: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:26:37: error: use of deprecated constant `cpu::N`",
            "src/lib.rs:26:44: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:26:47: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:32:34: error: use of deprecated constant `cpu::FAR`",
            "src/lib.rs:51:38: warning: use of deprecated constant `gpu::N`",
            "src/lib.rs:51:45: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:51:48: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:54:37: error: use of deprecated constant `gpu::N`",
            "src/lib.rs:54:44: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:54:47: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:57:40: error: use of deprecated constant `gpu::N`",
            "src/lib.rs:57:47: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:57:50: error: use of deprecated constant `gpu::K`",
            "error: could not compile `levels_statics_raised` (lib) due to 13 previous errors; 6 warnings emitted",
        ],
    )?;
    Ok(())
}

/// A static that lowers a lint, by `warn`, or expects it, is told of at each place its type or its data names a
/// deprecated item, where the crate denies the lint: `WARNS` as a warning at each place, and `IN_DATA`, `IN_TYPE` and
/// the far `LONG` nothing, as each meets its expectation, on x86 and on the GPU. Of `UNMET`, whose type and data name
/// no deprecated item, Rust says that its expectation is unfulfilled, once, at the attribute, and of `GONE`, which
/// `cfg` leaves out, nothing. `CRATE` sets no level, and each place of it is an error.
#[test]
fn a_static_that_lowers_a_lint_or_expects_it_is_told_of_at_each_place_it_names_a_deprecated_item_at_that_level()
-> Result {
    refuses(
        "levels_statics_lowered",
        &[
            "src/lib.rs:25:35: warning: use of deprecated constant `cpu::N`",
            "src/lib.rs:25:42: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:25:45: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:40:35: error: use of deprecated constant `cpu::N`",
            "src/lib.rs:40:42: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:40:45: error: use of deprecated constant `cpu::K`",
            "src/lib.rs:80:38: error: use of deprecated constant `gpu::N`",
            "src/lib.rs:80:45: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:80:48: error: use of deprecated constant `gpu::K`",
            "src/lib.rs:65:38: warning: use of deprecated constant `gpu::N`",
            "src/lib.rs:65:45: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:65:48: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:33:14: warning: this lint expectation is unfulfilled",
            "src/lib.rs:73:14: warning: this lint expectation is unfulfilled",
            "error: could not compile `levels_statics_lowered` (lib) due to 6 previous errors; 8 warnings emitted",
        ],
    )?;
    Ok(())
}

/// A static in a crate that lacks the crate it needs, `kernite-cpu` for a static of x86 kernels and `kernite-cuda` for
/// one in the GPU's memory, is told of at the level it sets, at each place its data names a deprecated item, as it is
/// in a crate that has the crate: each `WARNS` is two warnings, though the crate allows the lint, beside kernite's
/// error, which says that the crate needs `kernite-cpu`, at the static, or `kernite-cuda`, at the module.
#[test]
fn a_static_in_a_crate_without_the_crate_it_needs_is_told_of_at_each_place_it_names_a_deprecated_item_at_its_level()
-> Result {
    let edits = [("kernite-cpu =", "# kernite-cpu ="), ("kernite-cuda =", "# kernite-cuda =")];
    let (built, said) = cargo_in(&["build"], &edited("levels_statics_missing", &edits)?)?;
    assert!(!built, "fixtures/levels_statics_missing.rs built");
    assert_eq!(
        said,
        [
            "src/lib.rs:12:16: error: a static of x86 kernels needs a dependency named `kernite-cpu`, \
             which this crate does not have",
            "src/lib.rs:21:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            "src/lib.rs:12:42: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:12:45: warning: use of deprecated constant `cpu::K`",
            "src/lib.rs:27:45: warning: use of deprecated constant `gpu::K`",
            "src/lib.rs:27:48: warning: use of deprecated constant `gpu::K`",
            "error: could not compile `levels_statics_missing` (lib) due to 2 previous errors; 4 warnings emitted",
        ]
    );
    Ok(())
}

/// A GPU kernel in a crate that lacks `kernite-cuda` is told of at the level it sets, at each place its code names a
/// deprecated item, as it is in a crate that has the crate, beside kernite's error, which says that the crate needs
/// `kernite-cuda`, at the module. The crate denies the lint: `warns` lowers it, so its place is a warning; `allows`
/// quiets it, and `expects` meets its `expect` with the place, so Rust says nothing of either; `crate_level` sets no
/// level, so its place is an error; `names_nothing` forbids the lint and names no item, so nothing is written for it,
/// and its `forbid` is not at the `warn` of the kernel after it; `gone` sets the level of a lint Rust does not know,
/// and `cfg` leaves it out where it keeps the others, so Rust says nothing of it. Rust tells of the same two places in
/// a build that has `kernite-cuda`.
#[test]
fn a_kernel_in_a_crate_without_kernite_cuda_is_told_of_at_each_place_it_names_a_deprecated_item_at_its_level() -> Result
{
    let (warns, crate_level) = (
        "src/lib.rs:20:30: warning: use of deprecated constant `gpu::K`",
        "src/lib.rs:34:30: error: use of deprecated constant `gpu::K`",
    );
    let (built, said) = cargo_in(&["build"], &written("levels_kernels_missing")?)?;
    assert!(!built, "fixtures/levels_kernels_missing.rs built");
    assert_eq!(
        said,
        [
            crate_level,
            warns,
            "error: could not compile `levels_kernels_missing` (lib) due to 1 previous error; 1 warning emitted"
        ]
    );
    let dir = edited("levels_kernels_missing", &[("kernite-cuda =", "# kernite-cuda =")])?;
    let (built, said) = cargo_in(&["build"], &dir)?;
    assert!(!built, "fixtures/levels_kernels_missing.rs built without kernite-cuda");
    assert_eq!(
        said,
        [
            "src/lib.rs:8:1: error: a module of GPU kernels needs a dependency named `kernite-cuda`, \
             which this crate does not have",
            crate_level,
            warns,
            "error: could not compile `levels_kernels_missing` (lib) due to 2 previous errors; 1 warning emitted",
        ]
    );
    Ok(())
}

/// A name Rust refuses written raw, `r#self`, `r#Self`, `r#super`, `r#crate` or `r#_`, is Rust's error in a module of
/// kernels, at each place it is written, in Rust's words, "`self` cannot be a raw identifier". Rust reads the name
/// before the macros run, and kernite says nothing. So it is for a variable, which the macros hand to kernite alone,
/// and for `*const r#super::Foo` and `*const r#Self`, where Rust adds what it says of them in plain Rust: that it
/// cannot find the type. An `r#` that no name follows, a parameter's, is the error of Rust's lexer, "found invalid
/// character; only `#` is allowed in raw string delimitation", which stops the crate.
#[test]
fn a_name_rust_refuses_raw_is_rusts_error_in_a_module_of_kernels() -> Result {
    let raw = |place: &str, name: &str| format!("src/lib.rs:{place}: error: `{name}` cannot be a raw identifier");
    let mut said = vec![];
    // A variable's kernel writes its name on three lines at one column: the `let`, the `mov` and the `ret`.
    for (name, line) in [("self", 8), ("Self", 14), ("super", 20), ("crate", 26), ("_", 32)] {
        said.extend((line..line + 3).map(|line| raw(&format!("{line}:13"), name)));
    }
    said.extend([raw("40:52", "super"), raw("40:76", "super"), raw("44:56", "Self"), raw("44:74", "Self")]);
    let no_foo = "error[E0425]: cannot find type `Foo` in module `super`: not found in `super`";
    let no_self = "error[E0411]: cannot find type `Self` in this scope: `Self` is only available in impls, traits, and \
                   type definitions";
    said.extend(["40:61", "40:85"].map(|place| format!("src/lib.rs:{place}: {no_foo}")));
    said.extend(["44:56", "44:74"].map(|place| format!("src/lib.rs:{place}: {no_self}")));
    said.push(format!("error: could not compile `raw_names_refused` (lib) due to {} previous errors", said.len()));
    refuses("raw_names_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    refuses(
        "raw_alone_refused",
        &[
            "src/lib.rs:5:45: error: found invalid character; only `#` is allowed in raw string delimitation: :",
            "error: could not compile `raw_alone_refused` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// A kernel's parameter named by a name Rust refuses raw is Rust's error at each place it is written, in its own words,
/// "`crate` cannot be a raw identifier", and nothing more, in a kernel of every kind: a GPU kernel, alone, of
/// compile-time arguments and cooperative; an x86 kernel, plain, of compile-time arguments and on a grid. The macros
/// name the parameter otherwise in all they write for Rust, so Rust is not told it again at the module's attribute,
/// where the macros would write it as text, and the parameter is neither bound beside the `&self` of a GPU kernel's
/// launcher, nor its `Self`.
#[test]
fn a_parameter_named_by_a_name_rust_refuses_raw_is_rusts_error_alone() -> Result {
    let mut said = refused_raw("raw_parameters_refused")?;
    assert_eq!(said.len(), 45, "the fixture writes 45 names raw");
    said.push(format!("error: could not compile `raw_parameters_refused` (lib) due to {} previous errors", said.len()));
    refuses("raw_parameters_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A compile-time argument named by a name Rust refuses raw is Rust's error at each place it is written, and nothing
/// more, in each kind of kernel that takes one: a GPU kernel, alone and cooperative; an x86 kernel, alone and on a
/// grid. So is it where a type names the argument, in a parameter and in a result, beside an argument and parameters
/// named otherwise, `__kernite_0` among them, and beside a parameter named `_`. The macros name the argument otherwise
/// in all they write for Rust: not again at the module's attribute, where they would write it as text to pick an
/// instance, and not bound beside the `&self` of a GPU kernel's launcher, nor its `Self`.
#[test]
fn a_compile_time_argument_named_by_a_name_rust_refuses_raw_is_rusts_error_alone() -> Result {
    let mut said = refused_raw("raw_arguments_refused")?;
    assert_eq!(said.len(), 64, "the fixture writes 64 names raw");
    said.push(format!("error: could not compile `raw_arguments_refused` (lib) due to {} previous errors", said.len()));
    refuses("raw_arguments_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A kernel that does not compile, with a parameter or a compile-time argument named by a name Rust refuses raw, is
/// kernite's error where it cannot prove the kernel safe, and Rust's at each place the parameter's or the argument's
/// name is written, and nothing more: the body that never runs and the launcher that never runs, which the macros write
/// for it, name each otherwise.
#[test]
fn a_kernel_kernite_refuses_with_a_name_rust_refuses_raw_is_kernites_error_and_rusts_alone() -> Result {
    let mut said = refused_raw("raw_names_in_stubs")?;
    assert_eq!(said.len(), 16, "the fixture writes 16 names raw");
    let generic = |name: &str| {
        format!(
            "`{name}` reaches memory by a generic address, which may be shared or local memory as well as global, and \
             kernite cannot prove that this is safe, so a kernel that does is an `unsafe fn`"
        )
    };
    let blocks = "the blocks of a grid run at once and wait for each other, and kernite cannot prove that they reach \
                  memory apart, so a `#[cooperative]` kernel is an `unsafe fn`";
    said.extend([
        format!("src/lib.rs:11:50: error: {}", takes_pointer("*const u64")),
        format!("src/lib.rs:16:69: error: in `of_arguments::<1>`: {}", takes_pointer("*mut u64")),
        format!("src/lib.rs:16:69: error: in `of_arguments::<2>`: {}", takes_pointer("*mut u64")),
        format!("src/lib.rs:20:46: error: {}", takes_pointer("*mut u64")),
        format!("src/lib.rs:29:12: error: {}", generic("st.u64")),
        format!("src/lib.rs:34:12: error: in `of_arguments::<1>`: {}", generic("st.u32")),
        format!("src/lib.rs:34:12: error: in `of_arguments::<2>`: {}", generic("st.u32")),
        format!("src/lib.rs:37:7: error: {blocks}"),
    ]);
    said.push(format!("error: could not compile `raw_names_in_stubs` (lib) due to {} previous errors", said.len()));
    refuses("raw_names_in_stubs", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A parameter named `self` or `Self`, written plain, is Rust's error as of a function that is no method, at the name,
/// once and alone, in a kernel of every kind: a GPU kernel, whose launcher is a method; an x86 kernel of instances,
/// whose parameter may be of a type that names its generic, and one on a grid, whose calls the macros write as text for
/// Rust to lex again; and a plain one, a naked function. Of `self` Rust says it is only allowed in associated
/// functions, and of one that is not the first parameter, that it is unexpected; of `Self`, that it is not found in
/// this scope. A kernel that `cfg` leaves out says nothing. So it is in a helper and in an `extern "ptx-func"`
/// function, for which the macros write no function, and with `mut` before the name: Rust does not say that patterns
/// are not allowed in a naked function's parameters, and of `mut Self` it says too, as of any function, that `mut` must
/// be followed by a named binding. Rust says nothing of the parameter's type: not that it cannot find a type of the
/// language, `gpr` or `shared<[u32; 4], 16>`, nor that a type kernite refuses, `f128` or `[u64]`, is unstable or has no
/// size, beside kernite's error; nor that a parameter beside it is unused.
#[test]
fn a_parameter_named_self_or_upper_self_is_rusts_error_at_the_name() -> Result {
    let only = "`self` parameter is only allowed in associated functions: not semantically valid as function parameter";
    let not_found = "cannot find unit struct, unit variant or constant `Self` in this scope: not found in this scope";
    refuses(
        "plain_self",
        &[
            "src/lib.rs:48:45: error: unexpected `self` parameter in function: must be the first parameter of an \
             associated function",
            "src/lib.rs:137:37: error: `mut` must be followed by a named binding",
            "src/lib.rs:72:43: error: a kernel takes pointers, 64-bit integers and floats, not `f128`",
            "src/lib.rs:76:43: error: a kernel takes pointers, 64-bit integers and floats, not `[u64]`",
            "src/lib.rs:83:47: error: a GPU kernel takes pointers, integers and the floats `f16`, `bf16`, `f32` and \
             `f64`, not `f128`",
            &format!("src/lib.rs:6:41: error: {only}"),
            &format!("src/lib.rs:21:51: error: {only}"),
            &format!("src/lib.rs:29:37: error: {only}"),
            &format!("src/lib.rs:37:37: error: {only}"),
            &format!("src/lib.rs:65:53: error: {only}"),
            &format!("src/lib.rs:72:37: error: {only}"),
            &format!("src/lib.rs:76:37: error: {only}"),
            &format!("src/lib.rs:83:41: error: {only}"),
            &format!("src/lib.rs:96:10: error: {only}"),
            &format!("src/lib.rs:115:10: error: {only}"),
            &format!("src/lib.rs:119:28: error: {only}"),
            &format!("src/lib.rs:126:37: error: {only}"),
            &format!("src/lib.rs:133:41: error: {only}"),
            &format!("src/lib.rs:13:41: error[E0531]: {not_found}"),
            &format!("src/lib.rs:41:37: error[E0531]: {not_found}"),
            &format!("src/lib.rs:100:10: error[E0531]: {not_found}"),
            &format!("src/lib.rs:137:41: error[E0531]: {not_found}"),
            "error: could not compile `plain_self` (lib) due to 22 previous errors",
        ],
    )?;
    Ok(())
}

/// A `mut` before a parameter's name is taken and means nothing, in a kernel of every kind, a helper and a GPU
/// function: Rust builds the crate without a word, under `#![deny(warnings)]`, where it said of a plain x86 kernel that
/// patterns are not allowed in a naked function's parameters, at the `mut`, and of a GPU kernel and of an x86 kernel of
/// instances that the variable does not need to be mutable. The tests the fixture holds run each kernel, the x86
/// kernels and the GPU kernels on the GPU: each does what it does without the `mut`. `mut self` and `mut Self` stay
/// Rust's error at the name, which the test above holds.
#[test]
fn a_mut_before_a_parameters_name_is_taken_and_means_nothing_in_a_function_of_every_kind() -> Result {
    let printed = runs_quietly(&["test"], "mut_parameters")?;
    assert!(
        printed.contains("test result: ok. 2 passed"),
        "fixtures/mut_parameters.rs ran its tests, and printed:\n{printed}"
    );
    Ok(())
}

/// A launcher the macros write goes to the current stream of its GPU, which `Stream::run` makes current for a closure,
/// and to the null stream where there is none, that of a kernel that is `unsafe` and that of one kernite proves safe:
/// the fixture's kernels, `waits` that spins on a flag, and `bump` and `sets`, the last of which writes the flag, are
/// launched on two streams, where `waits` sees the flag, and on a stream and the null stream, where it does not. Rust
/// builds the crate without a word, under `#![deny(warnings)]`.
#[test]
fn a_launcher_goes_to_the_current_stream_and_to_the_null_stream_where_there_is_none() -> Result {
    let printed = runs_quietly(&["test"], "streams")?;
    assert!(printed.contains("test result: ok. 1 passed"), "fixtures/streams.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// A launcher the macros write is recorded by `Stream::capture`, that of a kernel that is `unsafe` and that of one
/// kernite proves safe: the fixture's `bump` and `double`, which do not commute, are launched in a capture, and the
/// graph, launched three times, leaves the memory that the same launches one by one leave, `[22, 30, 38]`. Rust builds
/// the crate without a word, under `#![deny(warnings)]`.
#[test]
fn a_graph_of_two_launchers_does_what_their_launches_do_one_by_one() -> Result {
    let printed = runs_quietly(&["test"], "graphs")?;
    assert!(printed.contains("test result: ok. 1 passed"), "fixtures/graphs.rs ran its test, and printed:\n{printed}");
    Ok(())
}

/// The method that says how many blocks a cooperative GPU kernel's grid has at most, `k_blocks`,
/// keeps what the kernel says of lints by giving Rust nothing of the kernel's to lint: its name and
/// the compile-time arguments it takes are of the macro's span. Of the kernel's attributes it keeps
/// those of whether it is there, and nothing else. A name written raw, `r#doc`, is the name. Rust
/// builds each case without a word: a lint allowed, warned of or expected, of a compile-time
/// argument named in lower case or of a parameter, alone, after docs, in a `cfg_attr(..)` or in
/// two; a kernel left out, beside a method of the crate's own named `k_blocks`; one deprecated,
/// whose `k_blocks` a function calls and expects a warning of; a kernel that says what its code
/// needs, or its symbol; and one found in the docs by the name `k_blocks`. Where the kernel has
/// docs, plain or in a `cfg_attr(..)`, `k_blocks` has its own alone, and where the kernel is hidden
/// from the docs, so is `k_blocks`: whatever else the kernel's `doc(..)` says, in a `cfg_attr(..)`
/// or in two, or written by a macro. Where the kernel denies or forbids a lint, or warns of one its
/// module denies, Rust refuses the build, and says each lint of `n` once, at the launcher.
#[test]
fn a_cooperative_kernels_blocks_method_keeps_what_it_says_of_lints() -> Result {
    builds_quietly("blocks")?;
    let docs = documents_quietly("blocks")?;
    let page = |module: &str| -> Result<_> { Ok(fs::read_to_string(docs.join(module).join("struct.Kernels.html"))?) };
    // The docblock after `k_blocks`' anchor, as rustdoc writes it.
    let own = |module: &str| -> Result<Vec<String>> {
        let page = page(module)?;
        let (_, method) =
            page.split_once("id=\"method.k_blocks\"").ok_or_else(|| format!("{module} has no `k_blocks`"))?;
        let (_, block) = method.split_once("<div class=\"docblock\">").ok_or("`k_blocks` has no docs")?;
        Ok(block.split_once("</div>").ok_or("the docs do not end")?.0.lines().map(String::from).collect())
    };
    for module in ["listed", "conditional_docs_and_lint", "raw_names"] {
        let want = [
            format!(
                "<p>How many blocks a grid of <a href=\"struct.Kernels.html#method.k\" title=\"method \
                 blocks::{module}::Kernels::k\"><code>k</code></a> has at most, given the threads of each block"
            ),
            "and the bytes of the launch’s shared memory: as many as the GPU runs at once, for it runs".into(),
            "them all together.</p>".into(),
        ];
        assert_eq!(own(module)?, want, "{module}");
    }
    for module in ["hidden", "raw_hidden", "hidden_aliased", "conditional", "nested", "written", "written_in_cfg_attr"]
    {
        assert!(!page(module)?.contains("k_blocks"), "the docs of `{module}`'s `Kernels` show `k_blocks`");
    }
    refuses(
        "denied",
        &[
            "src/lib.rs:13:47: error: const parameter `n` should have an upper case name",
            "src/lib.rs:24:47: error: const parameter `n` should have an upper case name",
            "src/lib.rs:39:51: warning: const parameter `n` should have an upper case name",
            "error: could not compile `denied` (lib) due to 2 previous errors; 1 warning emitted",
        ],
    )?;
    Ok(())
}

/// An error in an attribute that `k_blocks` keeps is said once, where the kernel has it, and not
/// again where the macro is.
#[test]
fn an_error_in_an_attribute_k_blocks_keeps_is_said_once() -> Result {
    refuses(
        "malformed",
        &[
            "src/lib.rs:32:7: error[E0805]: malformed `cfg_attr` attribute input",
            "src/lib.rs:12:5: error: malformed `expect` attribute input",
            "src/lib.rs:22:23: error: malformed `expect` attribute input",
            "error: could not compile `malformed` (lib) due to 3 previous errors",
        ],
    )?;
    refuses(
        "twice",
        &[
            "src/lib.rs:9:5: error: multiple `deprecated` attributes: help: remove this attribute",
            "error: could not compile `twice` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// kernite says a block, the length of an array in a tuple and a macro's arguments with the spaces their source has,
/// as the messages of rustc write a block they do not work out: `Marker<{N*2}>` from `{N*2}`, `Marker<{ N * 2 }>` from
/// `{ N * 2 }` and `sum!(a+b)` from `sum!(a+b)`. A space, a line break or a comment is one space, so a block over
/// several lines, with a comment, is one line, even where each line starts on the column where the one before it ends.
/// It is so for a parameter and a result of an x86 kernel, and for a parameter of a GPU kernel. A block that a macro
/// builds from a fragment has a space where the macro's body and the fragment meet, `{ N * 2 }` from `{ N * $n }` and
/// `{N* 2 }` from `{N*$n}`, and the fragment `N + 1` has no brackets round it. A block that a macro is given whole, as
/// a fragment, is as the call has it, `{N*2}` from `{N*2}`. A punct that the stream says is joint to the next has
/// nothing after it, whatever the spans say: two fragments that are each a `<`, joint to the `,` after each at the
/// call, are `<<`.
#[test]
fn a_block_an_arrays_length_and_a_macros_arguments_are_said_as_their_source_has_them() -> Result {
    let mut said = vec![
        x86_takes("25:51", "", "Marker<{N*2}>"),
        x86_takes("29:51", "", "Marker<{ N * 2 }>"),
        x86_takes("33:51", "", "Marker<{N * 2}>"),
        x86_takes("38:12", "", "Marker<{ N * 2 }>"),
        x86_takes("47:59", "", "Marker<{N *2}>"),
        x86_takes("51:58", "", "Marker<{size_of::<Vec<u8>>()*2}>"),
        x86_takes("55:51", "", "(u8, [u8; N*2])"),
        x86_takes("59:51", "", "(u8, [u8; N * 2])"),
        x86_takes("63:51", "", "sum!(a+b)"),
        x86_takes("67:51", "", "sum!(a + b)"),
        x86_takes("71:51", "", "sum! {a+b}"),
        x86_gives("75:60", "", "Marker<{N*2}>"),
        x86_gives("79:60", "", "Marker<{ N * 2 }>"),
        gpu_takes("89:55", "", "Marker<{N*2}>"),
        gpu_takes("93:55", "", "Marker<{ N * 2 }>"),
        gpu_takes("97:55", "", "sum!(a+b)"),
        gpu_takes("101:55", "", "sum!(a + b)"),
    ];
    // The modules that `built!` writes, one for each call of it, at the same places in its body.
    for blocks in [
        ["{ N * 2 }", "{N* 2 }", "{ 2 }", "{ size_of::< u8 >() }", "{ N << 2 }"],
        ["{ N * N + 1 }", "{N* N + 1 }", "{ N + 1 }", "{ size_of::< [u8; N + 1] >() }", "{ N + 2 }"],
    ] {
        for (place, block) in ["113:53", "117:53", "121:52", "125:51", "129:55"].into_iter().zip(blocks) {
            said.push(x86_takes(place, "", &format!("Marker<{block}>")));
        }
    }
    said.extend([x86_takes("145:51", "", "sum!(a << b)"), x86_takes("149:53", "", "sum!(a < b)")]);
    // A block whose lines start where the one before ends, so that no column tells a line break from a space.
    said.push(x86_takes("165:12", "", "Marker<{ N * 2 }>"));
    // A block that a macro is given whole is as the call has it. One that it builds from the tokens it is given
    // has a space where its body and the tokens meet, though the body has none.
    said.extend([
        x86_takes("183:52", "", "Marker<{N*2}>"),
        x86_takes("183:52", "", "Marker<{ N * 2 }>"),
        x86_takes("201:53", "", "Marker<{ N*2 }>"),
        x86_takes("205:53", "", "Marker<{ N*2 }>"),
        x86_takes("201:53", "", "Marker<{ N * 2 }>"),
        x86_takes("205:53", "", "Marker<{ N * 2 }>"),
    ]);
    said.push(format!("error: could not compile `type_quotes` (lib) due to {} previous errors", said.len()));
    refuses("type_quotes", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A macro's fragment `$n:expr` is one operand where an x86 kernel reads it, as Rust reads it: `$n * 2` with `$n` as
/// `1 + 2` is 6, and not the 5 that `1 + 2 * 2` is. The fixture's kernels put a fragment of each operator of an
/// integer and of a bool known now before and after each operator, and before `as`, `.` and `..`, and give what Rust
/// gives for the same fragment worked out beside them. It is so for a fragment a macro passes on to another, whole or
/// as tokens, and under a `-`, for a number with a sign too.
#[test]
fn a_fragment_is_one_operand_in_an_x86_kernels_expression() -> Result {
    let printed = runs_quietly(&["test"], "fragments_operands")?;
    assert!(
        printed.contains("test result: ok. 42 passed"),
        "fixtures/fragments_operands.rs ran, and printed:\n{printed}"
    );
    Ok(())
}

/// A const of a module that a macro writes from a fragment is one value to Rust, which gets the module written back,
/// and to the kernel that reads it: `pub const C: u64 = $n * 2;` is 6 for both, as is an array's length, `[u64; $n * 2]`,
/// and an element of an array, of an array of arrays too. So it is for a fragment that holds a fragment, and for a
/// const in a module of its own that the kernels take by its path.
#[test]
fn a_const_built_from_a_fragment_is_one_value_to_rust_and_to_the_kernel() -> Result {
    let printed = runs_quietly(&["test"], "fragments_consts")?;
    assert!(printed.contains("test result: ok. 5 passed"), "fixtures/fragments_consts.rs ran, and printed:\n{printed}");
    Ok(())
}

/// A fragment is one operand, or one type, in the places besides an x86 kernel's expression and a const: a GPU
/// kernel's operand, where the PTX writes 6 for `$n * 2` and -3 for `-$n`, an array's length, `#[instances(..)]`, and,
/// for a `$t:ty`, a parameter's type, a result and an argument of a type, of an x86 kernel and of a GPU kernel.
#[test]
fn a_fragment_is_one_operand_or_one_type_in_each_place_kernite_reads_it() -> Result {
    let printed = runs_quietly(&["test"], "fragments_places")?;
    assert!(
        printed.contains("test result: ok. 12 passed"),
        "fixtures/fragments_places.rs ran, and printed:\n{printed}"
    );
    Ok(())
}

/// A fragment that is no group, `$i:ident` and `$t:tt`, and a literal of one token, a group of one, are read as they
/// were, and so is a fragment that no operator is next to or that holds none of its own.
#[test]
fn a_fragment_that_is_no_group_is_read_as_it_was() -> Result {
    let printed = runs_quietly(&["test"], "fragments_bare")?;
    assert!(printed.contains("test result: ok. 6 passed"), "fixtures/fragments_bare.rs ran, and printed:\n{printed}");
    Ok(())
}

/// An error at a fragment is said where the fragment is, in the call of the macro that has it. kernite's: at the name
/// that is not defined, the `x` of `x + 1`; at the operator that has no meaning between its operands, the `+` of
/// `1.5 + 2`; at the string; and at the `+` of `200 + 100`, which is out of range for a `u8`. Rust's, of the fragment as
/// a whole, where it starts: that `200 + 100` overflows a `u8`, and that `1u16 + 2` is no `u8`. A fragment is one
/// operand, so `1 - 1` under `10 / $n` is the division by zero it is for Rust, an array as long as `$n * 2`, which is
/// 6 for `1 + 2`, has no index 6, and a fragment where a `;` should be is told as one thing, `1 + 2`. A type that is a
/// fragment is said whole, `Wrap<Wrap<u8>>`, and, next to a result, as it was.
#[test]
fn an_error_at_a_fragment_is_said_where_the_fragment_is() -> Result {
    let said_at = |place: &str, message: &str| format!("src/lib.rs:{place}: error: {message}");
    let mut said = vec![
        said_at("20:19", "`x` is not defined"),
        said_at("21:21", "`+` has no meaning between an f32 and an integer"),
        said_at("22:18", "a string is no value here; `note(\"..\")` takes one"),
        said_at("29:27", "10 / 0 divides by zero"),
        said_at("44:22", "`v` has 6 variables; there is no [6]"),
        said_at("67:22", "300 is out of range for u8"),
        said_at("57:34", "this is a u16, not u8"),
        x86_takes("87:17", "", "&f16"),
        x86_takes("95:48", "", "Wrap<Wrap<[u8; 6]>>"),
        x86_takes("95:48", "", "Wrap<Wrap<u8>>"),
        // Rust's own word on the stray fragment, in the macro's body; kernite's is at the call.
        said_at(
            "123:27",
            "expected one of `.`, `;`, `?`, `}`, or an operator, found `expr` metavariable: expected one of `.`, \
             `;`, `?`, `}`, or an operator",
        ),
        said_at("130:22", "expected `;`, found `1 + 2`"),
        unstable("86:25", "f128"),
        unstable("87:18", "f16"),
        "src/lib.rs:67:18: error[E0080]: attempt to compute `200_u8 + 100_u8`, which would overflow: evaluation of \
         `too_wide::C` failed here"
            .to_string(),
        not_the_number("68:20", "u8", "u16"),
        size_unknown("116:31", "[i8]"),
    ];
    said.push(format!("error: could not compile `fragments_refused` (lib) due to {} previous errors", said.len()));
    refuses("fragments_refused", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A macro's fragment `$t:ty` of bounds, `dyn core::fmt::Debug + Send`, is one type to Rust behind a pointer or a
/// reference, `*const $t`, `*mut $t`, `&$t`, `&mut $t` and `&'static $t`, wherever the macros write it back: in a
/// parameter and in a result, of an x86 kernel, of a GPU kernel and of a helper, and in a type that holds it, a tuple,
/// an array, a function pointer or an argument of a type. kernite refuses each, for a pointer to a trait object has two
/// words and a kernel takes no reference, and names the type with the bounds in parentheses, as if they were written
/// so: `&(dyn core::fmt::Debug + Send)`. Rust says nothing of the fragment, as it says nothing of it in a macro that
/// does not call kernite: not that its `+` is ambiguous, as it says of `*const dyn Debug + Send` written out. Each is
/// also built with the bounds in parentheses, as written by hand: the errors are the same, in the same words, at the
/// same places, and Rust says nothing of the parentheses, which a pointer needs.
#[test]
fn a_fragment_of_bounds_behind_a_pointer_is_one_type_to_rust_wherever_the_macros_write_it_back() -> Result {
    // The fixture calls each macro with the fragment, then with the type in parentheses. kernite says the same of both,
    // in the words of the second: Cargo says a message once, however many calls make it, and counts each.
    let ty = "(dyn core::fmt::Debug + Send)";
    let mut said = vec![
        two_words("17:48", "", ty),
        two_words("20:48", "", ty),
        x86_takes("23:48", "", &format!("&{ty}")),
        x86_takes("26:48", "", &format!("&mut {ty}")),
        x86_takes("29:48", "", &format!("&'static {ty}")),
        two_words("46:56", "", ty),
        two_words("49:56", "", ty),
        x86_gives("52:56", "", &format!("&'static {ty}")),
        x86_gives("55:56", "", &format!("&'static mut {ty}")),
        x86_takes("58:48", "", "&u8"),
        x86_takes("61:48", "", "&u8"),
        two_words("76:52", "", ty),
        two_words("79:52", "", ty),
        gpu_takes("82:52", "", &format!("&{ty}")),
        gpu_takes("85:52", "", &format!("&mut {ty}")),
        gpu_takes("88:52", "", &format!("&'static {ty}")),
    ];
    let places = ["103:54", "106:54", "109:54", "112:54", "115:54"];
    let behind = ["*const ", "*mut ", "&", "&mut ", "&'static "];
    said.extend(places.into_iter().zip(behind).map(|(place, behind)| gpu_returns(place, "", &format!("{behind}{ty}"))));
    // A helper is shown to Rust where a kernel of its module does not compile, so each of these has one that does not.
    said.extend([two_words("131:48", "", ty), two_words("163:48", "", ty)]);
    said.extend([
        x86_takes("200:52", "", &format!("(u8, &'static {ty})")),
        x86_gives("203:60", "", &format!("[*const {ty}; 2]")),
        gpu_takes("206:59", "", &format!("fn(&mut {ty}) -> u8")),
        x86_takes("209:55", "", &format!("Wrap<&'static {ty}>")),
    ]);
    let errors = 2 * said.len();
    said.push(format!("error: could not compile `fragments_bounds` (lib) due to {errors} previous errors"));
    refuses("fragments_bounds", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A macro's fragment `$t:ty` of bounds, `dyn core::fmt::Debug + Send`, is one type to Rust as the result of a function
/// pointer, `fn() -> $t`, with no operator after it, wherever the macros write it back: in a parameter and in a result,
/// of an x86 kernel, of a GPU kernel and of a helper, and in a type that holds one, a tuple, an array and the parameter
/// of another function pointer; and as the result of a trait object's `Fn`, `*const (dyn Fn() -> $t)` and
/// `Box<dyn Fn() -> $t>`. kernite refuses each, and names the type with the bounds in parentheses, as if they were
/// written so: `fn() -> (dyn core::fmt::Debug + Send)`. Rust says nothing of the fragment, as it says nothing of it in
/// a macro that does not call kernite: not that its `+` is ambiguous, as it says of `fn() -> dyn Debug + Send` written
/// out. Each is also built with the bounds in parentheses, as written by hand: the errors are the same, in the same
/// words, at the same places, and Rust says that the parentheses are unnecessary, as it does of the same macros with no
/// kernel in them. A kernel that gives back a pointer to a type that has the bounds in an argument,
/// `*mut Wrap<dyn core::fmt::Debug + Send>`, builds: that `+` is no bounds of the pointer's own, and the macros open
/// the group after the arrow of its result, as they did.
#[test]
fn a_fragment_of_bounds_after_an_arrow_is_one_type_to_rust_wherever_the_macros_write_it_back() -> Result {
    // The fixture calls each macro with the fragment, then with the type in parentheses. kernite says the same of both,
    // in the words of the second: Cargo says a message once, however many calls make it, and counts each.
    let call = "fn() -> (dyn core::fmt::Debug + Send)";
    let mut said = vec![
        x86_takes("18:48", "", call),
        two_words("21:48", "", "(dyn Fn() -> (dyn core::fmt::Debug + Send))"),
        x86_takes("24:48", "", "Box<dyn Fn() -> (dyn core::fmt::Debug + Send)>"),
        x86_gives("39:56", "", call),
        gpu_takes("54:52", "", call),
        gpu_returns("57:54", "", call),
        x86_takes("73:48", "", call),
        x86_takes("96:52", "", &format!("(u8, {call})")),
        x86_gives("99:60", "", &format!("[{call}; 2]")),
        gpu_takes("102:59", "", &format!("fn({call}) -> u8")),
    ];
    let errors = 2 * said.len();
    // Rust's lint of the parentheses of the macro's own, `*const (dyn Fn() -> $t)`, which each call counts, and of
    // those that the second call of each macro has.
    for place in ["21:55", "32:32", "47:34", "65:18", "88:26", "114:24"] {
        said.push(format!("src/lib.rs:{place}: warning: unnecessary parentheses around type"));
    }
    said.push(format!(
        "error: could not compile `fragments_arrows` (lib) due to {errors} previous errors; 7 warnings emitted"
    ));
    refuses("fragments_arrows", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A macro's fragment `$t:ty` is named in kernite's errors as it is written, in no parentheses, where it is not the
/// bounds of a trait object behind a `&`, a pointer or an arrow: when the macros open it, `*const [$t]` with `$t` as
/// `u8`; when they keep it as one type, `&$t` and `*const $t` with `$t` as `Wrap<u8>`, or as
/// `Wrap<dyn core::fmt::Debug + Send>`, whose `+` is in an argument; as bounds in an argument of a type, `Wrap<$b>`,
/// where Rust reads a type that may have them; and after the arrow of a function pointer, `fn() -> $t`, with each of
/// the three.
#[test]
fn a_fragment_that_is_not_bounds_behind_a_pointer_or_after_an_arrow_is_named_as_it_is_written() -> Result {
    let mut said = vec![];
    for (call, ty) in ["u8", "Wrap<u8>", "Wrap<dyn core::fmt::Debug + Send>"].into_iter().enumerate() {
        said.push(two_words("19:52", "", &format!("[{ty}]")));
        said.push(gpu_returns("22:60", "", &format!("*const {ty}")));
        said.push(x86_takes("25:56", "", &format!("&{ty}")));
        // Each call has the same bounds in an argument of a type: Cargo says the error of it once.
        if call == 0 {
            said.push(x86_takes("28:55", "", "Wrap<dyn core::fmt::Debug + Send>"));
        }
        said.push(x86_takes("31:55", "", &format!("fn() -> {ty}")));
    }
    said.push("error: could not compile `fragments_unparenthesized` (lib) due to 15 previous errors".to_string());
    refuses("fragments_unparenthesized", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// The parentheses of the type a pointer points to are Rust's to lint in a kernel's parameter as they are in any
/// function's, in an x86 kernel, a GPU kernel and a plain function alike. Where the pointer needs them,
/// `*const (dyn Debug + Send)`, Rust says nothing of them: a GPU kernel's launcher writes the type as the argument of
/// `Ptr<..>`, where they are not needed, and leaves them out. Where it does not, `*const (dyn Debug)`, `*mut ([u8])`
/// and `*mut (u32)`, Rust says that they are unnecessary, once in each of the three. kernite's errors are of the
/// pointers to a trait object and to a slice, which have two words, and Rust says nothing else of them. A fragment in
/// the parentheses, `*const (dyn Fn() -> $t + Send)` with `$t` as `dyn Debug + Sync`, is one type to Rust: kernite's
/// error is all that is said of it, and has the bounds after the arrow in parentheses, as if they were written so. Two
/// bounds with no `dyn`, `*const (Debug + Send)`, are Rust's error in edition 2024, `E0782`, with no warning.
#[test]
fn the_parentheses_of_the_type_a_pointer_points_to_are_linted_in_a_gpu_kernel_as_in_a_plain_function() -> Result {
    let mut said = vec![];
    for (gpu, x86, ty) in [
        ("10:44", "17:40", "(dyn core::fmt::Debug + Send)"),
        ("28:44", "35:40", "(dyn core::fmt::Debug)"),
        ("46:44", "53:40", "([u8])"),
        ("84:52", "91:48", "(dyn Fn() -> (dyn core::fmt::Debug + Sync) + Send)"),
    ] {
        said.push(two_words(gpu, "", ty));
        said.push(two_words(x86, "", ty));
    }
    // Not one at `10:51`, the parentheses that the GPU kernel's pointer needs.
    for place in ["28:51", "35:47", "41:25", "46:49", "53:45", "59:23", "64:49", "71:45", "77:23"] {
        said.push(format!("src/lib.rs:{place}: warning: unnecessary parentheses around type"));
    }
    // Rust's, and no warning with it, for the two bounds with no `dyn`, in each of the three.
    for place in ["113:48", "119:26", "106:52"] {
        said.push(format!("src/lib.rs:{place}: error[E0782]: expected a type, found a trait"));
    }
    said.push(
        "error: could not compile `pointer_parens` (lib) due to 11 previous errors; 9 warnings emitted".to_string(),
    );
    refuses("pointer_parens", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A macro's fragment `$t:ty` behind a pointer that kernite takes is one type to Rust and to the kernel, with nothing
/// said of it: `crate::Wrap<u32>` and `fn(u8) -> u8` behind `*const` and `*mut`, in a parameter and in a result, of an
/// x86 kernel, of an instance of one and of a GPU kernel; bounds in the argument of a type, `*const Wrap<$t>` with `$t`
/// as `dyn core::fmt::Debug + Send`, which has a size whatever its argument has; and bounds behind a pointer in a type
/// of the module's own, `pub type Fat = *const $t;`, which has two words.
#[test]
fn a_fragment_behind_a_pointer_that_kernite_takes_is_one_type_to_rust_and_to_the_kernel() -> Result {
    let printed = runs_quietly(&["test"], "fragments_pointees")?;
    assert!(
        printed.contains("test result: ok. 4 passed"),
        "fixtures/fragments_pointees.rs ran, and printed:\n{printed}"
    );
    Ok(())
}

/// The docs of the instructions a kernel names are nothing to Rust: modules of x86 and of GPU kernels that name them
/// build, test and document without a word, each with a function that `cfg` leaves out and one that only a test keeps.
#[test]
fn the_docs_of_instructions_say_nothing_to_rust() -> Result {
    let dir = written("docs_instructions")?;
    builds_quietly_in(&["build"], "docs_instructions", &dir)?;
    builds_quietly_in(&["test", "--no-run"], "docs_instructions", &dir)?;
    documents_quietly("docs_instructions")?;
    Ok(())
}

/// Rust drops what holds the docs: the code rustc writes of modules of kernels that name instructions has the kernels,
/// and no function of an instruction and no word of a doc.
#[test]
fn the_docs_of_instructions_add_no_code() -> Result {
    let dir = written("docs_instructions")?;
    let ir = dir.join("code.ll");
    let (done, said) = cargo_in(&["rustc", "--lib", "--", &format!("--emit=llvm-ir={}", ir.display())], &dir)?;
    assert!(
        done && said.is_empty(),
        "fixtures/docs_instructions.rs: emitted {done}, and Cargo said:\n{}",
        said.join("\n")
    );
    let code = fs::read_to_string(&ir)?;
    assert!(code.contains("add_row") && code.contains("claim"), "the code has no kernel of the fixture");
    assert!(code.contains("axpy") && code.contains("neighbour"), "the code has no GPU kernel of the fixture");
    assert!(!code.contains("Intel's SDM") && !code.contains("PTX's ISA"), "the code has the words of a doc");
    let names = ["vaddps", "lock_bts", "cmovz", "vsubps", "vmulps"];
    for name in
        names.into_iter().chain(["ld_global_f32", "fma_rn_ftz_f32", "shfl_sync_bfly_b32", "sub_rn_f32", "mul_rn_f32"])
    {
        let defined = code.lines().filter(|line| line.starts_with("define") && line.contains(name)).count();
        assert_eq!(defined, 0, "the code defines a function of `{name}`");
    }
    Ok(())
}

/// A name x86 or the GPU has no instruction of has no doc, so its error is kernite's alone, once, and not Rust's as
/// well, which would say it cannot find a name: the instructions beside it that the machine has are documented.
#[test]
fn a_name_that_is_no_instruction_has_its_own_error_alone() -> Result {
    refuses(
        "docs_unknown",
        &[
            "src/lib.rs:11:9: error: x86 has no instruction `vaddpz` that kernite knows",
            "error: could not compile `docs_unknown` (lib) due to 1 previous error",
        ],
    )?;
    refuses(
        "docs_unknown_gpu",
        &[
            "src/lib.rs:9:18: error: PTX's `ld` has no `.globl` that kernite knows",
            "error: could not compile `docs_unknown_gpu` (lib) due to 1 previous error",
        ],
    )?;
    Ok(())
}

/// Kernels of one macro that take a fragment together have Rust say that a result with a `&` before the fragment has
/// no lifetime at the `&` of each, as it says it of kernels written out, and not at the `$t` of the first. It is so
/// for `$t:ty` as `u8`, as `[u8]`, as `dyn Send + Sync` and as `f16`, which Rust is given as `self::f16`, and for
/// `$t:path`, with a kernel that compiles between them; behind `&mut` and another `&`; where the `&` is not the first
/// token of the result, in `Option<..>`, a tuple and an array, and where the type ends at a `,` or a `;`; where tokens
/// are between the `&` and the fragment, `&dyn $t` and `&fn() -> $t`, whose arrow ends nothing; and where the type
/// ends at the `as` of a qualified path, `<&$t as Tr>::Out`. Where the last token of the type is the macro's,
/// `&Vec<$t>` and `&$t<u8>`, it is so too. Two fragments, `&$t` and `&$u`, are told as they were, and so is a pointer
/// to a type with no size, `*const $t` with `$t` as `CStr`, which Rust says once, in the call of the macro, where the
/// fragment is. A GPU kernel's `&` takes the lifetime of `self`, so Rust has none to ask for there.
#[test]
fn a_result_without_a_lifetime_is_said_at_the_ampersand_of_each_kernel_that_takes_the_same_fragment() -> Result {
    let gives = |places: &[&str], ty: &str| places.iter().map(|place| x86_gives(place, "", ty)).collect::<Vec<_>>();
    let both = |place: &str| {
        format!(
            "src/lib.rs:{place}: error[E0106]: missing lifetime specifiers: expected named lifetime parameter, \
             expected named lifetime parameter"
        )
    };
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said = vec![];
    for ty in ["&u8", "&[u8]", "&(dyn Send + Sync)", "&f16"] {
        said.extend(gives(&["9:60", "15:61", "18:60"], ty));
    }
    said.extend(gives(&["34:60", "37:61"], "&u8"));
    said.extend([
        x86_gives("52:62", "", "&mut u8"),
        x86_gives("55:60", "", "&&u8"),
        x86_gives("58:59", "", "Option<&u8>"),
        x86_gives("61:61", "", "(u8, &u8)"),
        x86_gives("64:61", "", "(&u8, u8)"),
        x86_gives("67:62", "", "[&u8; 3]"),
        x86_gives("70:61", "", "&fn() -> u8"),
        x86_gives("73:62", "", "&Vec<u8>"),
    ]);
    said.extend(gives(&["87:60", "90:61"], "&Vec<u8>"));
    said.extend(gives(&["103:60", "106:61"], "&dyn Send"));
    said.extend([
        x86_gives("119:60", "", "&u8"),
        x86_gives("122:61", "", "&u16"),
        gpu_returns("151:64", "", "&u8"),
        gpu_returns("154:65", "", "&u8"),
    ]);
    said.extend(gives(&["172:60", "175:61"], "<&u8 as crate::Tr>::Out"));
    // Cargo says a message once, however many calls make it, and counts each: the three kernels of `types!` are the
    // same places for each of its four types, and the two kernels of `pointers!` have the one fragment.
    let repeated = 3 * 3 + 1;
    said.extend(["9:60", "15:61", "18:60", "34:60", "37:61", "52:62"].map(no_lifetime));
    said.push(both("55:60"));
    said.extend(["58:66", "61:66", "64:62", "67:63", "70:61", "73:62"].map(no_lifetime));
    said.extend(["87:60", "90:61", "103:60", "106:61", "119:60", "122:61", "172:61", "175:62"].map(no_lifetime));
    said.push(size_unknown("145:21", "[i8]"));
    let errors = said.len() + repeated;
    said.push(format!("error: could not compile `fragments_shared` (lib) due to {errors} previous errors"));
    refuses("fragments_shared", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Kernels of one macro that take the same `$t` have Rust say that a result with a `&` before it has no lifetime at
/// the `&` of each, wherever the macro is defined: below its call, as a `#[macro_export]` macro called by its path is,
/// and in a file of its own, with two kernels and with one. Rust says it from the `&` to the last token of the type,
/// and where the macro is does not change where that starts.
#[test]
fn a_result_without_a_lifetime_is_said_at_the_ampersand_wherever_the_macro_is_defined() -> Result {
    let in_macros = |said: String| said.replacen("src/lib.rs", "src/macros.rs", 1);
    let said = [
        x86_gives("15:60", "", "&u8"),
        x86_gives("18:61", "", "Option<&u8>"),
        in_macros(x86_gives("5:60", "", "&u8")),
        in_macros(x86_gives("8:61", "", "Option<&u8>")),
        in_macros(x86_gives("19:59", "", "&u8")),
        no_lifetime("15:60"),
        no_lifetime("18:68"),
        in_macros(no_lifetime("5:60")),
        in_macros(no_lifetime("8:68")),
        in_macros(no_lifetime("19:59")),
        "error: could not compile `fragments_placed` (lib) due to 10 previous errors".to_string(),
    ];
    refuses("fragments_placed", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Kernels of one macro that take the same `$t:ident` have Rust say that a result with a `&` before it has no lifetime
/// at the `&` of each, as for a `$t:ty`, and not at the `$t` of the first: an ident arrives as a token of the call,
/// with no group round it. It is so for `&$t` and `&mut $t`, `&&$t` and `&dyn $t`; where the `&` is not the first token
/// of the result, in `Option<..>`, a tuple, whose last token the fragment is or is not, and an array; behind an arrow,
/// `&fn() -> $t`, and at the `as` of a qualified path; where the last token of the type is the macro's, `&Vec<$t>`, or
/// the first is the ident, `&$t<u8>`; and for an `f16`. A `$t:tt` is so too. A result written out, in a module of
/// kernels or in the body of a macro, `&u8`, `& u8`, `&mut u8`, `&dyn Send` and `(u8, &u8)`, has it at its `&`, as it
/// had: the ident of each is in its place, and kernite does not put it in parentheses. So has a result the call writes
/// whole, `&u8` as a `$r:ty`, a `$($r:tt)*` or two `tt`s, at the `&` of the call: the `&` and the ident are the call's,
/// and the token after them is the macro's. Of two `tt`s Rust says the second kernel's at its own `$a`. A GPU kernel's
/// `&` takes the lifetime of `self`, so Rust has none to ask for there. kernite's words are the same for each, with the
/// type as the kernel writes it.
#[test]
fn a_result_without_a_lifetime_is_said_at_the_ampersand_of_each_kernel_that_takes_the_same_ident() -> Result {
    let gives = |places: &[&str], ty: &str| places.iter().map(|place| x86_gives(place, "", ty)).collect::<Vec<_>>();
    let both = |place: &str| {
        format!(
            "src/lib.rs:{place}: error[E0106]: missing lifetime specifiers: expected named lifetime parameter, \
             expected named lifetime parameter"
        )
    };
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said = vec![];
    for ty in ["&u8", "&f16"] {
        said.extend(gives(&["11:60", "17:61", "20:60"], ty));
    }
    said.extend(gives(&["34:60", "37:61"], "&u16"));
    said.extend([
        x86_gives("52:62", "", "&mut u8"),
        x86_gives("55:60", "", "&&u8"),
        x86_gives("58:59", "", "Option<&u8>"),
        x86_gives("61:61", "", "(u8, &u8)"),
        x86_gives("64:61", "", "(&u8, u8)"),
        x86_gives("67:62", "", "[&u8; 3]"),
        x86_gives("70:61", "", "&fn() -> u8"),
        x86_gives("73:62", "", "&Vec<u8>"),
    ]);
    said.extend(gives(&["86:60", "89:61"], "&dyn Send"));
    said.extend(gives(&["107:60", "110:61"], "<&u8 as crate::Tr>::Out"));
    said.extend([gpu_returns("123:64", "", "&u8"), gpu_returns("126:65", "", "&u8")]);
    said.extend([
        x86_gives("138:52", "", "&u8"),
        x86_gives("141:53", "", "&u8"),
        x86_gives("144:52", "", "&mut u8"),
        x86_gives("147:53", "", "&dyn Send"),
        x86_gives("150:52", "", "(u8, &u8)"),
        x86_gives("159:60", "", "&u8"),
        x86_gives("162:61", "", "&u8"),
        x86_gives("165:60", "", "(u8, &u8)"),
    ]);
    // The call writes the whole result: its `&` is where each is said, of a `$r:ty` in two kernels and in one, of a
    // `$($r:tt)*`, and of two `tt`s, whose second kernel is said at its own `$a`.
    said.extend(["191:18", "204:18", "220:22", "236:15", "229:61"].map(|place| x86_gives(place, "", "&u8")));
    said.extend(gives(&["242:60", "245:61"], "&Vec<u8>"));
    // Cargo says a message once, however many calls make it, and counts each: the three kernels of `idents!` are the
    // same places for `u8` and for `f16`, and Rust says the error of each of the two kernels of `whole!` and of
    // `sequence!` at the same `&`, where kernite says its own once.
    let repeated = 5;
    said.extend(["11:60", "17:61", "20:60", "34:60", "37:61", "52:62"].map(no_lifetime));
    said.push(both("55:60"));
    said.extend(["58:66", "61:66", "64:62", "67:63", "70:61", "73:62", "86:60", "89:61"].map(no_lifetime));
    said.extend(["107:61", "110:62"].map(no_lifetime));
    said.extend(["138:52", "141:53", "144:52", "147:53", "150:57", "159:60", "162:61", "165:65"].map(no_lifetime));
    said.extend(["191:18", "204:18", "220:22", "236:15", "229:61"].map(no_lifetime));
    said.extend(["242:60", "245:61"].map(no_lifetime));
    let errors = said.len() + repeated;
    said.push(format!("error: could not compile `fragments_idents` (lib) due to {errors} previous errors"));
    refuses("fragments_idents", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Kernels of one macro that take the same `$t:ident` or `$t:tt` have Rust say that a result with a `&` before it has
/// no lifetime at the `&` of each, wherever the macro is defined, as for a `$t:ty`: below its call, as a
/// `#[macro_export]` macro called by its path is, and in a file of its own, with two kernels and with one. The ident
/// has the place of the call wherever the macro is, and that is not between the `&` and the token after it: in the same
/// file, before the macro or after it, or in another. A result the call writes whole, `&u8` as a `$r:ty`, has it at the
/// `&` of the call, with the macro in a file of its own: the `&` and the ident are the call's, and the token after them
/// is the macro's.
#[test]
fn a_result_without_a_lifetime_is_said_at_the_ampersand_of_an_ident_wherever_the_macro_is_defined() -> Result {
    let in_macros = |said: String| said.replacen("src/lib.rs", "src/macros.rs", 1);
    let said = [
        x86_gives("17:60", "", "&u8"),
        x86_gives("20:61", "", "Option<&u8>"),
        in_macros(x86_gives("5:60", "", "&u8")),
        in_macros(x86_gives("8:61", "", "Option<&u8>")),
        in_macros(x86_gives("19:59", "", "&u8")),
        x86_gives("37:60", "", "&u16"),
        x86_gives("40:61", "", "Option<&u16>"),
        in_macros(x86_gives("30:60", "", "&u16")),
        in_macros(x86_gives("33:61", "", "Option<&u16>")),
        x86_gives("48:18", "", "&u8"),
        no_lifetime("17:60"),
        no_lifetime("20:68"),
        in_macros(no_lifetime("5:60")),
        in_macros(no_lifetime("8:68")),
        in_macros(no_lifetime("19:59")),
        no_lifetime("37:60"),
        no_lifetime("40:68"),
        in_macros(no_lifetime("30:60")),
        in_macros(no_lifetime("33:68")),
        no_lifetime("48:18"),
        "error: could not compile `fragments_placed_idents` (lib) due to 21 previous errors".to_string(),
    ];
    refuses("fragments_placed_idents", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Kernels of one macro that take the last segment of a path, `&$a::$b`, have Rust say that a result with a `&` before
/// it has no lifetime at the `&` of each, as for a path written out, and not at the `$b` of the first: the last segment
/// is a token of the call, and no parentheses can go round one segment of a path. It is so where the macro is given the
/// first segment too and where it writes it, `&crate::$b`; behind `mut`; for a `$t:tt`; for three segments; for a raw
/// ident; where the `&` is in an `Option`, a tuple, behind a `dyn` or before a `Vec`; and where the macro is below its
/// call, as a `#[macro_export]` macro called by its path is, or in a file of its own. A path written out, in a module
/// of kernels or in the body of a macro, has it at its `&`, as it had. A GPU kernel's `&` takes the lifetime of `self`,
/// so Rust has none to ask for there. kernite's words are the same for each, with the type as the kernel writes it.
#[test]
fn a_result_without_a_lifetime_is_said_at_the_ampersand_of_each_kernel_that_takes_a_path() -> Result {
    let in_macros = |said: String| said.replacen("src/lib.rs", "src/macros.rs", 1);
    let gives =
        |places: &[(&str, &str)]| places.iter().map(|&(place, ty)| x86_gives(place, "", ty)).collect::<Vec<_>>();
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said = gives(&[
        ("24:60", "&crate::Local"),
        ("27:61", "&crate::Local"),
        ("30:60", "&crate::Local"),
        ("33:61", "&mut crate::Local"),
        ("36:60", "&crate::Local"),
        ("49:60", "&crate::Local"),
        ("52:61", "&crate::Local"),
        ("65:60", "&crate::inner::Deep"),
        ("68:61", "&crate::inner::Deep"),
        ("82:59", "Option<&crate::Tr>"),
        ("85:61", "(u8, &crate::Tr)"),
        ("88:61", "(&crate::Tr, u8)"),
        ("91:62", "&dyn crate::Tr"),
        ("94:62", "&Vec<crate::Tr>"),
    ]);
    said.extend([gpu_returns("107:64", "", "&crate::Local"), gpu_returns("110:65", "", "&crate::Local")]);
    said.extend(gives(&[("126:60", "&crate::Local"), ("129:61", "&crate::Local")]));
    said.extend(gives(&[("5:60", "&crate::Local"), ("8:61", "&crate::Local")]).into_iter().map(in_macros));
    said.extend(gives(&[
        ("141:52", "&crate::Local"),
        ("144:53", "&crate::Local"),
        ("147:52", "&mut crate::inner::Deep"),
        ("150:53", "&dyn crate::Tr"),
        ("159:60", "&crate::Local"),
        ("162:61", "&crate::inner::Deep"),
        ("176:60", "&crate::Local"),
        ("179:61", "&crate::Local"),
    ]));
    // Rust's are at the `&` of each, where the type does not begin with it, as in `Option<&$a::$b>`, too.
    said.extend(["24:60", "27:61", "30:60", "33:61", "36:60", "49:60", "52:61", "65:60", "68:61"].map(no_lifetime));
    said.extend(["82:66", "85:66", "88:62", "91:62", "94:62", "126:60", "129:61"].map(no_lifetime));
    said.extend(["5:60", "8:61"].map(|place| in_macros(no_lifetime(place))));
    said.extend(["141:52", "144:53", "147:52", "150:53", "159:60", "162:61", "176:60", "179:61"].map(no_lifetime));
    said.push("error: could not compile `fragments_paths` (lib) due to 54 previous errors".to_string());
    refuses("fragments_paths", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A body that the call gives, a `$b:block`, after a result with a `&` is the kernel's body, and no part of the type
/// behind the `&`. kernite reads each kernel and refuses each result at its `&`, and Rust says that the `&` has no
/// lifetime at the same place, as it says it of the same kernels written out: of two kernels that take a `$t:ident`, a
/// `$t:ty`, a `$t:tt`, a `$t:path`, or `&u8` written in the macro; of `&mut $t` and `&Vec<$t>`; and of a kernel before
/// one with no result, whose body is its own. A GPU kernel's `&` takes the lifetime of `self`, so Rust has none to ask
/// for there.
#[test]
fn a_body_the_call_gives_after_a_result_with_a_reference_is_the_kernels_body() -> Result {
    let gives = |places: &[&str], ty: &str| places.iter().map(|place| x86_gives(place, "", ty)).collect::<Vec<_>>();
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said = vec![];
    for places in [["12:60", "13:61"], ["24:60", "25:61"], ["36:60", "37:61"]] {
        said.extend(gives(&places, "&u8"));
    }
    said.extend([x86_gives("48:60", "", "&mut u8"), x86_gives("49:61", "", "&Vec<u8>")]);
    said.extend(gives(&["60:60"], "&u8"));
    said.extend([gpu_returns("72:69", "", "&u8"), gpu_returns("73:70", "", "&u8")]);
    said.extend(gives(&["84:60", "85:61", "96:60", "97:61"], "&u8"));
    let x86 = ["12:60", "13:61", "24:60", "25:61", "36:60", "37:61", "48:60", "49:61", "60:60"];
    said.extend(x86.into_iter().chain(["84:60", "85:61", "96:60", "97:61"]).map(no_lifetime));
    let errors = said.len();
    said.push(format!("error: could not compile `fragments_blocks` (lib) due to {errors} previous errors"));
    refuses("fragments_blocks", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Rust says that a result with a `&` before a body that the call gives has no lifetime at the `&` of each kernel of a
/// macro, wherever the macro is defined: below its call, as a `#[macro_export]` macro called by its path is, and in a
/// file of its own. It is so for `&u8` written in the macro and for a `$t:ident`, and kernite refuses each kernel at
/// the same `&`: the body has the place of the call, whoever wrote the type, so it tells nothing of where the ident is.
#[test]
fn a_result_without_a_lifetime_before_a_body_the_call_gives_is_said_at_its_ampersand_wherever_the_macro_is_defined()
-> Result {
    let in_macros = |said: String| said.replacen("src/lib.rs", "src/macros.rs", 1);
    let lib = ["17:60", "18:61", "28:60", "29:61"];
    let macros = ["5:60", "6:61", "15:60", "16:61"];
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said: Vec<String> = lib.iter().map(|place| x86_gives(place, "", "&u8")).collect();
    said.extend(macros.iter().map(|place| in_macros(x86_gives(place, "", "&u8"))));
    said.extend(lib.map(no_lifetime));
    said.extend(macros.map(|place| in_macros(no_lifetime(place))));
    said.push("error: could not compile `fragments_blocks_placed` (lib) due to 16 previous errors".to_string());
    refuses("fragments_blocks_placed", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// A body that the call gives after a pointer to a reference that names a lifetime, `*const &'static u8`, is the
/// kernel's body: the kernel is refused at its type, in the lexer's words, as the same kernel written out is, and the
/// body is not said to be missing.
#[test]
fn a_body_the_call_gives_after_a_pointer_to_a_reference_is_the_kernels_body() -> Result {
    refuses(
        "fragments_blocks_pointers",
        &[
            "src/lib.rs:9:51: error: lifetimes and labels have no place in a kernel",
            "src/lib.rs:18:43: error: lifetimes and labels have no place in a kernel",
            "error: could not compile `fragments_blocks_pointers` (lib) due to 2 previous errors",
        ],
    )?;
    Ok(())
}

/// A fragment that is a pair of parentheses of the user's, and ends the type behind a `&`, is Rust's to lint in a
/// kernel's result as in a plain function's. `&$t` with `$t` as `(u8)`, `(dyn Send)` and `([u8])` has Rust say that the
/// pair is unnecessary, where the user wrote it, in the call of the macro; as `(dyn Send + Sync)`, which a `&` needs,
/// it says nothing of it. Rust says that the `&` of each of two kernels that take the fragment has no lifetime, at its
/// own place, as it says it of two plain functions of another macro; kernite's error is of each kernel.
#[test]
fn the_parentheses_of_a_fragment_behind_a_reference_are_linted_in_a_kernel_as_in_a_plain_function() -> Result {
    let pairs = ["(u8)", "(dyn Send)", "([u8])", "(dyn Send + Sync)"];
    // kernite says its errors first, in the order of the kernels, and Rust says its own after them.
    let mut said: Vec<String> =
        pairs.iter().flat_map(|ty| ["10:60", "13:61"].map(|place| x86_gives(place, "", &format!("&{ty}")))).collect();
    said.extend(["10:60", "13:61", "28:38", "31:39"].map(no_lifetime));
    // Cargo says a message once, however many calls make it, and counts each: the two kernels of `kernels!` and the two
    // functions of `plain!` are the same places for each of the four types.
    let errors = said.len() + 3 * 4;
    // At the pair of each call that has a needless one, three of the four, and at none that a `+` needs.
    let warnings = ["20:23", "21:25", "22:24", "38:20", "39:22", "40:21"];
    said.extend(warnings.map(|place| format!("src/lib.rs:{place}: warning: unnecessary parentheses around type")));
    said.push(format!(
        "error: could not compile `fragments_parens` (lib) due to {errors} previous errors; {} warnings emitted",
        warnings.len()
    ));
    refuses("fragments_parens", &said.iter().map(String::as_str).collect::<Vec<_>>())?;
    Ok(())
}

/// Rust's help to return an owned value, for a result with a `&` that has no lifetime to take, takes out that `&` and
/// no more of the macro, `&mut` for a `&mut`, as it does for kernels written out. It is so for each kernel of the
/// fixtures above that has a fragment behind a `&`, `$t:ty`, `$t:path`, `$t:ident` or `$t:tt`: in a macro below its
/// call, in a file of its own, with a body the call gives, and for a `$t:ty` that is a pair of parentheses. Where the
/// call gives the `&`, as a `$a:tt` of `$a $t`, it takes out the `$a`, and as a part of `&u8`, the `&` in the call. The
/// number of helps is that of the kernels with one lifetime to find: where a result has two, `&&$t`, Rust offers no
/// owned value.
#[test]
fn rusts_help_to_return_an_owned_value_takes_out_the_ampersand_of_a_result_and_no_more() -> Result {
    let fixtures = [
        ("fragments_shared", 29),
        ("fragments_idents", 36),
        ("fragments_paths", 26),
        ("fragments_blocks", 13),
        ("fragments_blocks_placed", 8),
        ("fragments_placed", 5),
        ("fragments_placed_idents", 11),
        ("fragments_parens", 8),
    ];
    // A line is its words: Rust leaves the space after what it takes out, `&mut` say, or takes it out too.
    let words = |line: &str| line.split_whitespace().collect::<Vec<_>>().join(" ");
    for (name, count) in fixtures {
        let helps = owned_values(name)?;
        assert_eq!(helps.len(), count, "fixtures/{name}.rs: Rust's helps are {helps:#?}");
        for (before, after) in &helps {
            let takes = ["&mut", "&", "$a"].iter().any(|out| {
                let without = |at: usize| {
                    let (head, tail) = (before.get(..at), before.get(at + out.len()..));
                    format!("{}{}", head.unwrap_or_default(), tail.unwrap_or_default())
                };
                before.match_indices(out).any(|(at, _)| words(&without(at)) == words(after))
            });
            assert!(takes, "fixtures/{name}.rs: Rust's help takes `{before}` to `{after}`");
        }
    }
    Ok(())
}

/// A launcher the macros write that is no `unsafe fn` takes a slice the host registered for good,
/// `cuda.register(Vec::leak(v))`, as it takes a buffer: the slice is a `Unified<'static, u32>`, the kernel `bump` adds
/// 1 to each element, and the host reads the sums from the slice. Rust builds the crate without a word, under
/// `#![deny(warnings)]`.
#[test]
fn a_launcher_that_is_no_unsafe_fn_takes_a_slice_registered_for_good() -> Result {
    let printed = runs_quietly(&["test"], "registered")?;
    assert!(
        printed.contains("test result: ok. 1 passed"),
        "fixtures/registered.rs ran its test, and printed:\n{printed}"
    );
    Ok(())
}

/// A launcher the macros write that is no `unsafe fn` takes a buffer that `cuda.reserve` made, as it takes any buffer:
/// it is lent the elements the buffer has, as many as it was grown to, and refuses a count past them; the kernel `bump`
/// then runs over all of them after the buffer grows. Rust builds the crate without a word, under `#![deny(warnings)]`.
#[test]
fn a_launcher_that_is_no_unsafe_fn_takes_a_buffer_that_grew() -> Result {
    let printed = runs_quietly(&["test"], "reserved")?;
    assert!(
        printed.contains("test result: ok. 1 passed"),
        "fixtures/reserved.rs ran its test, and printed:\n{printed}"
    );
    Ok(())
}

/// GPU kernels that are no `unsafe fn` share their blocks' memory, declared and what the launch gives, and wait at
/// `bar.sync(0)`: each leaves what a scalar reference says, bit for bit, and a launch whose shared memory has no float
/// for each thread of a block is an error, with no kernel run. Rust builds the crate without a word, under
/// `#![deny(warnings)]` and `#![forbid(unsafe_code)]`.
#[test]
fn a_gpu_kernel_that_is_no_unsafe_fn_shares_its_blocks_memory_and_waits_at_barriers() -> Result {
    let printed = runs_quietly(&["test"], "safe_shared")?;
    assert!(
        printed.contains("test result: ok. 1 passed"),
        "fixtures/safe_shared.rs ran its test, and printed:\n{printed}"
    );
    Ok(())
}

/// x86 kernels that are no `unsafe fn` share their blocks' memory, declared and what the launch gives, and wait at
/// `bar.sync(0)`, as a GPU's do: each leaves what a scalar reference says, bit for bit, and a launch whose shared
/// memory has no number for each thread of a block is an error, with no kernel run. Rust builds the crate without a
/// word, under `#![deny(warnings)]` and `#![forbid(unsafe_code)]`.
#[test]
fn an_x86_kernel_that_is_no_unsafe_fn_shares_its_blocks_memory_and_waits_at_barriers() -> Result {
    let printed = runs_quietly(&["test"], "safe_shared_cpu")?;
    assert!(
        printed.contains("test result: ok. 1 passed"),
        "fixtures/safe_shared_cpu.rs ran its test, and printed:\n{printed}"
    );
    Ok(())
}

/// The calls of a graph, in each form that `calls!` takes, leave what they leave written by hand: functions, x86
/// kernels and GPU launchers, on memory whole, in parts and by address, with results that go to elements of memory.
/// Rust builds the crate without a word, under `#![deny(warnings)]`, and so does Clippy.
#[test]
fn calls_writes_the_calls_of_a_graph_in_each_form() -> Result {
    let printed = runs_quietly(&["test"], "calls")?;
    assert!(printed.contains("test result: ok. 11 passed"), "fixtures/calls.rs ran its tests, and printed:\n{printed}");
    Ok(())
}

/// What `calls!` cannot read as the calls of a graph is refused where it is, and the calls beside it are written, so
/// that Rust says of them what it has to say: of a place, a kernel or memory that there is not, of a call of the wrong
/// arguments, of memory that the call's place does not reach, and of a result that goes nowhere. Each is said at the
/// user's tokens.
#[test]
fn what_calls_refuses_and_what_rust_does_of_its_calls_is_said_where_it_is() -> Result {
    let graph = "`calls!` is given a graph and calls of it, as `g => cpu0: kernel(&x, n);`";
    let call = "a call of a graph is a place, a colon and the call, as `cpu0: kernel(&x, n)`";
    let result = "what a call returns goes to an element of memory, as in `cpu0: sums[0] = kernel(&x, n)`";
    let refused = [
        ("20:5", graph),
        ("21:14", graph),
        ("22:14", graph),
        ("24:9", call),
        ("25:15", call),
        ("26:15", call),
        ("27:9", call),
        ("28:15", call),
        ("29:15", call),
        ("30:15", call),
        ("31:15", call),
        ("32:9", call),
        ("33:15", result),
        ("34:15", result),
    ];
    let no_memory = "`Vec<f32>` is no memory of a graph's: the trait `kernite_graph::Memory` is not implemented for \
                     `Vec<f32>`";
    let no_owner = |of: &str| {
        format!(
            "the trait bound `Buffer<f32>: {of}` is not satisfied: the trait `{of}` is not implemented for `Buffer<f32>`"
        )
    };
    let (no_deref_mut, no_deref) = (no_owner("DerefMut"), no_owner("Deref"));
    let rusts = [
        ("42:22", "E0277", no_memory),
        ("42:13", "E0277", no_memory),
        ("43:22", "E0277", &no_deref_mut),
        ("43:15", "E0277", &no_deref),
        ("63:15", "E0425", "cannot find function `none` in this scope: not found in this scope"),
        ("65:15", "E0061", "this function takes 1 argument but 2 arguments were supplied"),
        (
            "68:20",
            "E0599",
            "no method named `part` found for struct `String` in the current scope: method not found in `String`",
        ),
        ("69:19", "E0308", "mismatched types: expected `&[f32]`, found `Mem<[f32]>`"),
        ("70:19", "E0308", "mismatched types: expected `&[f32]`, found `&[u64]`"),
        (
            "71:22",
            "E0277",
            "the trait bound `{integer}: RangeBounds<usize>` is not satisfied: the trait `RangeBounds<usize>` is not \
             implemented for `{integer}`",
        ),
        (
            "72:9",
            "E0277",
            "a call of a graph returns `()` or a `Result<(), E>`, and not `u64`: the trait `Outcome` is not \
             implemented for `u64`",
        ),
        ("73:22", "E0308", "mismatched types: expected `u64`, found `()`"),
        ("74:17", "E0308", "mismatched types: expected `usize`, found `bool`"),
        ("75:20", "E0599", "no method named `none` found for reference `&String` in the current scope"),
        (
            "76:9",
            "E0277",
            "the host does not reach `Buffer<f32>`: the trait `Hosted` is not implemented for `Buffer<f32>`",
        ),
        (
            "77:9",
            "E0277",
            "a call at `Cpu` does not reach `[Rc<f32>]`: the trait `Reach<Cpu>` is not implemented for `[Rc<f32>]`",
        ),
        ("78:19", "E0308", "mismatched types: expected `&[f32]`, found `&Part<&Buffer<f32>>`"),
        (
            "79:16",
            "E0529",
            "expected an array or slice, found `Part<&mut Buffer<f32>>`: pattern cannot match with input type \
             `Part<&mut Buffer<f32>>`",
        ),
        ("81:14", "E0308", "mismatched types: expected `&mut Graph<'_, _>`, found `Graph<'_>`"),
    ];
    let mut lines: Vec<String> = refused.map(|(at, said)| format!("src/lib.rs:{at}: error: {said}")).into();
    lines.extend([no_value("62:9", "cpu9"), no_value("64:20", "z"), no_value("67:13", "three")]);
    lines.extend(rusts.map(|(at, code, said)| format!("src/lib.rs:{at}: error[{code}]: {said}")));
    lines.push("error: could not compile `calls_refused` (lib) due to 37 previous errors".into());
    refuses("calls_refused", &lines.iter().map(String::as_str).collect::<Vec<_>>())
}

/// What a call borrows and moves is as a function's is, and Rust refuses in its own words, where it is: one memory lent
/// twice and written, a value that is gone after a run, what a method is called on that is gone before the graph, or
/// that a graph of `'static` does not outlast, the host's slice of memory held while the graph is written and run,
/// memory that is lent to a graph reached while that is there, what one thread alone reaches in a call at a CPU, and a
/// CPU of a graph twice.
#[test]
fn rust_refuses_what_calls_may_not_borrow_where_it_is() -> Result {
    let immutable = "as immutable because it is also borrowed as mutable: immutable borrow occurs here";
    let mutable = "as mutable because it is also borrowed as immutable: mutable borrow occurs here";
    let twice = "as mutable more than once at a time: second mutable borrow occurs here";
    let error = |code: &str, said: &str| format!("error[{code}]: {said}");
    let rusts = [
        (
            "97:30",
            error(
                "E0277",
                "`Rc<i32>` cannot be sent between threads safely: `Rc<i32>` cannot be sent between threads safely",
            ),
        ),
        ("33:33", error("E0502", &format!("cannot borrow `x` {mutable}"))),
        ("34:38", error("E0499", &format!("cannot borrow `x` {twice}"))),
        ("35:27", error("E0502", &format!("cannot borrow `x` {immutable}"))),
        (
            "44:30",
            error("E0596", "cannot borrow `x` as mutable, as it is not declared as mutable: cannot borrow as mutable"),
        ),
        ("44:42", error("E0502", &format!("cannot borrow `x` {immutable}"))),
        (
            "52:40",
            error(
                "E0507",
                "cannot move out of `__kernite_1`, a captured variable in an `FnMut` closure: captured outer variable, \
                 `__kernite_1` is moved here",
            ),
        ),
        ("61:30", error("E0597", "`adds` does not live long enough: borrowed value does not live long enough")),
        (
            "70:5",
            "error: lifetime may not live long enough: returning this value requires that `'1` must outlive `'static`"
                .into(),
        ),
        ("78:14", error("E0502", &format!("cannot borrow `g` {mutable}"))),
        ("79:5", error("E0502", &format!("cannot borrow `g` {mutable}"))),
        ("87:5", error("E0503", "cannot use `*x` because it was mutably borrowed: use of borrowed `*x`")),
        (
            "87:5",
            error(
                "E0506",
                "cannot assign to `x[_]` because it is borrowed: `x[_]` is assigned to here but it was already borrowed",
            ),
        ),
        ("104:44", error("E0499", &format!("cannot borrow `*cpu0` {twice}"))),
    ];
    let mut lines: Vec<String> = rusts.map(|(at, said)| format!("src/lib.rs:{at}: {said}")).into();
    lines.push("error: could not compile `calls_borrowed` (lib) due to 14 previous errors".into());
    refuses("calls_borrowed", &lines.iter().map(String::as_str).collect::<Vec<_>>())
}

/// A crate that does not depend on `kernite-graph`, or that renames it, is told at each `calls!`, by kernite and
/// not by Rust, which would say that `kernite_graph` is not found, at the macro.
#[test]
fn a_crate_without_kernite_graph_is_told_at_each_calls() -> Result {
    let renamed = ("kernite-graph = {", "graph = { package = \"kernite-graph\",");
    for edit in [("kernite-graph =", "# kernite-graph ="), renamed] {
        let (built, said) = cargo_in(&["build"], &edited("no_graph", &[edit])?)?;
        assert!(!built, "fixtures/no_graph.rs built");
        let needs = "`calls!` needs a dependency named `kernite-graph`, which this crate does not have";
        let lines = [
            format!("src/lib.rs:7:5: error: {needs}"),
            format!("src/lib.rs:8:5: error: {needs}"),
            "error: could not compile `no_graph` (lib) due to 2 previous errors".to_string(),
        ];
        assert_eq!(said, lines);
    }
    Ok(())
}
