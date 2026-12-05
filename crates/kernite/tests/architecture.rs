//! The dependency rule: each crate depends only on the layers inside it, and nothing depends
//! on a crate outside the workspace. Every crate must have a line here, so a new one cannot
//! join without its place being decided. Inside a crate, no modules use each other in a cycle.
//! The composition hands on only the language and the use cases, and the macro names only
//! those, `module`, `ptx_scope` and `ptx_room`. Every crate has a README.md with an example that
//! `examples/readmes` runs, a line in the README.md of the repository, and the text of its LICENSE.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// Each crate and the crates it may depend on.
const RULE: &[(&str, &[&str])] = &[
    ("kernite-core", &[]),
    ("kernite-lang", &[]),
    ("kernite-compile", &["kernite-core"]),
    ("kernite-build", &["kernite-lang", "kernite-compile"]),
    ("kernite-x86", &["kernite-core", "kernite-lang", "kernite-compile", "kernite-build"]),
    ("kernite-ptx", &["kernite-core", "kernite-lang", "kernite-compile", "kernite-build"]),
    // kernite-core and kernite-compile are dev-dependencies: the tests of PTX read the items of an
    // entry, and those of x86 compile what the builder wrote.
    ("kernite", &["kernite-core", "kernite-compile", "kernite-lang", "kernite-build", "kernite-x86", "kernite-ptx"]),
    ("kernite-macros", &["kernite"]),
    ("kernite-launch", &[]),
    ("kernite-cuda", &["kernite-launch"]),
    ("kernite-cpu", &["kernite-launch"]),
    ("kernite-graph", &["kernite-cuda", "kernite-cpu"]),
    ("kernite-graph-engine", &["kernite-cuda", "kernite-cpu", "kernite-graph"]),
];

/// The name of the package of the manifest at `path`.
fn package(path: &Path) -> Result<String> {
    let text = fs::read_to_string(path)?;
    let (mut name, mut section) = (None, "");
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            section = line.trim_matches(['[', ']']);
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        if section == "package" && key.trim() == "name" {
            name = Some(value.trim().trim_matches('"').to_string());
        }
    }
    Ok(name.ok_or("name gave None")?)
}

/// The folder of the workspace, two above this crate's folder, crates/kernite.
fn workspace() -> Result<PathBuf> {
    Ok(Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).ok_or("nth gave None")?.to_path_buf())
}

/// The name of the package of each crate in `parent`, `crates` or `examples`, by the name of its folder.
fn crates(parent: &str) -> Result<BTreeMap<String, String>> {
    let mut crates = BTreeMap::new();
    for dir in fs::read_dir(workspace()?.join(parent))? {
        let dir = dir?.path();
        let folder = dir.file_name().and_then(|name| name.to_str()).ok_or("file_name gave None")?;
        crates.insert(folder.to_string(), package(&dir.join("Cargo.toml"))?);
    }
    Ok(crates)
}

/// Each package of `lock`, a Cargo.lock's text, and the packages it depends on, of every kind.
/// However a manifest writes a dependency, cargo writes it in the lock in one form:
/// `[[package]]`, `name = "…"`, `dependencies = [`, one `"name",` a line, `]`.
fn locked(lock: &str) -> Result<Vec<(&str, Vec<&str>)>> {
    let mut packages = vec![];
    let mut lines = lock.lines().map(str::trim);
    while let Some(line) = lines.next() {
        match line.split_once(" = ") {
            Some(("name", name)) => packages.push((name.trim_matches('"'), vec![])),
            Some(("dependencies", _)) => {
                let deps = lines.by_ref().take_while(|l| *l != "]");
                packages.last_mut().ok_or("last_mut gave None")?.1 =
                    deps.map(|d| d.trim_end_matches(',').trim_matches('"')).collect();
            }
            _ => {}
        }
    }
    Ok(packages)
}

#[test]
fn every_crate_depends_only_inward() -> Result {
    // Cargo writes the lock before a test runs, each crate's dependencies as it resolved them.
    let lock = fs::read_to_string(workspace()?.join("Cargo.lock"))?;
    let packages = locked(&lock)?;
    let mut seen = vec![];
    for name in crates("crates")?.into_values() {
        let allowed =
            RULE.iter().find(|(n, _)| *n == name).ok_or_else(|| format!("{name} has no place in the rule"))?.1;
        let (_, deps) = packages
            .iter()
            .find(|(n, _)| *n == name)
            .ok_or_else(|| format!("{name} is in crates/ but not in Cargo.lock"))?;
        for dep in deps {
            assert!(allowed.contains(dep), "{name} depends on {dep}; it may depend on {allowed:?}");
        }
        seen.push(name);
    }
    for (name, _) in RULE {
        assert!(seen.iter().any(|s| s == name), "{name} is in the rule but not in crates/");
    }
    Ok(())
}

#[test]
fn no_crate_depends_on_anything_outside_the_workspace() -> Result {
    // The lock holds every package that the workspace's crates depend on, and every package those
    // depend on, whether from a registry, git or a path. Each is one of the workspace's crates,
    // those of crates/ and examples/.
    let mut members = vec![];
    for parent in ["crates", "examples"] {
        members.extend(crates(parent)?.into_values());
    }
    let lock = fs::read_to_string(workspace()?.join("Cargo.lock"))?;
    for (name, _) in locked(&lock)? {
        assert!(members.iter().any(|m| m == name), "a crate depends on {name}, from outside the workspace");
    }
    Ok(())
}

/// Each crate has a README.md in its folder, and in it an example to copy, in a block of Rust.
#[test]
fn every_crate_has_a_readme_with_an_example() -> Result {
    for (dir, name) in crates("crates")? {
        let path = workspace()?.join(format!("crates/{dir}/README.md"));
        let readme = fs::read_to_string(path).map_err(|_| format!("{name} has no README.md in crates/{dir}"))?;
        assert!(
            readme.lines().any(|l| l.starts_with("```rust")),
            "{name}'s crates/{dir}/README.md has no example; it needs a ```rust block"
        );
    }
    Ok(())
}

/// `examples/readmes` runs the example of each crate's README.md as a doctest: an item of its lib.rs
/// has the README.md for its docs.
#[test]
fn examples_readmes_runs_the_example_of_every_crates_readme() -> Result {
    let lib = fs::read_to_string(workspace()?.join("examples/readmes/src/lib.rs"))?;
    for (dir, name) in crates("crates")? {
        let docs = format!("#[doc = include_str!(\"../../../crates/{dir}/README.md\")]");
        assert!(
            lib.lines().any(|l| l.trim() == docs),
            "examples/readmes runs no example of {name}; its src/lib.rs needs an item with {docs}"
        );
    }
    Ok(())
}

/// The README.md of the repository lists the crates, a line each, linked to the crate's folder.
#[test]
fn the_readme_lists_every_crate_linked_to_its_folder() -> Result {
    let readme = fs::read_to_string(workspace()?.join("README.md"))?;
    for (dir, name) in crates("crates")? {
        let line = format!("- [`{name}`](crates/{dir})");
        assert!(
            readme.lines().any(|l| l.starts_with(&line)),
            "README.md's list of crates has no line for {name}; it needs one that starts with {line}"
        );
    }
    Ok(())
}

/// Each crate has the text of the repository's LICENSE in its folder, so that its package on crates.io carries it.
#[test]
fn every_crate_has_the_license() -> Result {
    let license = fs::read_to_string(workspace()?.join("LICENSE"))?;
    for (dir, name) in crates("crates")? {
        let text = fs::read_to_string(workspace()?.join(format!("crates/{dir}/LICENSE")));
        assert!(
            text.is_ok_and(|text| text == license),
            "{name} does not have the license's text; crates/{dir} needs LICENSE, a link to ../../LICENSE"
        );
    }
    Ok(())
}

#[test]
fn each_crates_dependencies_are_read_from_the_lock() -> Result {
    // A lock as cargo writes it. kernite-macros depends on kernite-x86 here, as it would by
    // `[dependencies.kernite-x86]` in its manifest, or by any other way of writing it.
    let lock = r#"# This file is automatically @generated by Cargo.
# It is not intended for manual editing.
version = 4

[[package]]
name = "kernite-core"
version = "0.1.0"

[[package]]
name = "kernite-macros"
version = "0.1.0"
dependencies = [
 "kernite",
 "kernite-x86",
]

[[package]]
name = "kernite-x86"
version = "0.1.0"
dependencies = [
 "kernite-core",
]
"#;
    let want = [
        ("kernite-core", vec![]),
        ("kernite-macros", vec!["kernite", "kernite-x86"]),
        ("kernite-x86", vec!["kernite-core"]),
    ];
    assert_eq!(locked(lock)?, want);
    Ok(())
}

/// Whether `c` can be part of a name.
fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

/// The code of `src`, a Rust file, as text: each comment, string and character a space, and each
/// item `#[cfg(test)]` is on left out, to the `;` or `}` that ends it.
fn code(src: &str) -> Result<String> {
    let mut out = String::new();
    let mut rest = src;
    while let Some(c) = rest.chars().next() {
        let hashes = rest.strip_prefix('r').map_or(0, |r| r.len() - r.trim_start_matches('#').len());
        let len = if rest.starts_with("//") {
            rest.find('\n').unwrap_or(rest.len())
        } else if rest.starts_with("/*") {
            // Comments nest: each `/*` waits for a `*/` of its own.
            let (mut depth, mut len) = (0, 0);
            loop {
                let here = rest.get(len..).ok_or("get gave None")?;
                if here.starts_with("/*") {
                    (depth, len) = (depth + 1, len + 2);
                } else if here.starts_with("*/") {
                    (depth, len) = (depth - 1, len + 2);
                } else {
                    len += here.chars().next().ok_or("next gave None")?.len_utf8();
                }
                if depth == 0 {
                    break len;
                }
            }
        } else if c == 'r' && rest.get(1 + hashes..).is_some_and(|r| r.starts_with('"')) {
            let end = format!("\"{}", "#".repeat(hashes));
            2 + hashes + rest.get(2 + hashes..).and_then(|r| r.find(&end)).ok_or("find gave None")? + end.len()
        } else if c == '"' {
            let mut chars = rest.char_indices().skip(1);
            loop {
                match chars.next().ok_or("next gave None")? {
                    (_, '\\') => _ = chars.next(),
                    (i, '"') => break i + 1,
                    _ => {}
                }
            }
        } else if c == '\'' {
            // A character, unless it is a lifetime or a label, as `'a` is.
            let mut then = rest.chars().skip(1);
            match (then.next(), then.next()) {
                (Some('\\'), _) => 4 + rest.get(3..).and_then(|r| r.find('\'')).ok_or("find gave None")?,
                (Some(x), Some('\'')) => 2 + x.len_utf8(),
                _ => 0,
            }
        } else {
            0
        };
        out.push(if len == 0 { c } else { ' ' });
        rest = rest.get(len.max(c.len_utf8())..).ok_or("get gave None")?;
    }
    let mut kept = String::new();
    let mut rest = out.as_str();
    while let Some((before, item)) = rest.split_once("#[cfg(test)]") {
        kept += before;
        let mut depth = 0;
        let end = item.find(|c: char| {
            depth += match c {
                '(' | '[' | '{' => 1,
                ')' | ']' | '}' => -1,
                _ => 0,
            };
            depth <= 0 && matches!(c, ';' | '}')
        });
        rest = item.get(end.ok_or("end gave None")? + 1..).ok_or("get gave None")?;
    }
    Ok(kept + rest)
}

/// The text after each `pat` in `text`, but not after one that is the end of a longer name: `use ` after `reuse` is
/// none.
fn after_each<'a>(text: &'a str, pat: &str) -> Result<Vec<&'a str>> {
    let mut all = vec![];
    for (at, _) in text.match_indices(pat) {
        let (before, after) = (text.get(..at), text.get(at + pat.len()..));
        let (before, after) = before.zip(after).ok_or("get gave None")?;
        if !before.ends_with(word) {
            all.push(after);
        }
    }
    Ok(all)
}

/// The modules each of a crate's modules uses: those it names after `crate::`, or after
/// `crate::{` and each `,` in those braces, and those it reaches by a name the crate's root takes
/// from them with `use`. `root` is the root's code, and `modules` each module's, by its name.
fn uses<'a>(root: &'a str, modules: &'a BTreeMap<String, String>) -> Result<BTreeMap<&'a str, BTreeSet<&'a str>>> {
    let module = |name: &str| modules.get_key_value(name).map(|(m, _)| m.as_str());
    // The module each name the root takes with `use` comes from.
    let mut taken = BTreeMap::new();
    for rest in after_each(root, "use ")? {
        let path = rest.split(';').next().ok_or("next gave None")?.trim_start().trim_start_matches("crate::");
        let Some(from) = module(path.split(|c: char| !word(c)).next().ok_or("next gave None")?) else { continue };
        for leaf in path.split([',', '{', '}']).filter(|l| !l.trim_end().ends_with("::")) {
            taken.extend(leaf.rsplit(|c: char| !word(c)).find(|w| !w.is_empty()).map(|name| (name, from)));
        }
    }
    let mut uses = BTreeMap::new();
    for (name, text) in modules {
        let used: &mut BTreeSet<&str> = uses.entry(name.as_str()).or_default();
        for rest in after_each(text, "crate::")? {
            // A name, or paths in braces, each of which starts with one.
            let (mut depth, mut starts) = (0, true);
            for (i, c) in rest.char_indices() {
                if starts && word(c) {
                    let from = rest.get(i..).ok_or("get gave None")?;
                    let named = from.split(|c: char| !word(c)).next().ok_or("next gave None")?;
                    used.extend(module(named).or_else(|| taken.get(named).copied()));
                }
                depth += match c {
                    '{' => 1,
                    '}' => -1,
                    _ => 0,
                };
                starts = depth == 1 && matches!(c, '{' | ',') || starts && c.is_whitespace();
                if depth == 0 && !starts {
                    break;
                }
            }
        }
        used.remove(name.as_str());
    }
    Ok(uses)
}

/// A cycle in `uses`, each module and the modules it uses: the modules in it in order, the first
/// again at the end.
fn cycle<'a>(uses: &BTreeMap<&'a str, BTreeSet<&'a str>>) -> Option<Vec<&'a str>> {
    // A module that uses none of those left is in no cycle, so it goes.
    let mut left = uses.clone();
    while let Some(m) = left.iter().find(|(_, used)| used.iter().all(|u| !left.contains_key(u))).map(|(m, _)| *m) {
        left.remove(m);
    }
    // Each module left uses one left: a walk from the first comes back to a module it has passed.
    let mut path = vec![*left.keys().next()?];
    while let Some(&next) = left.get(path.last()?).and_then(|used| used.iter().find(|u| left.contains_key(*u))) {
        if let Some(at) = path.iter().position(|&m| m == next) {
            return Some([path.get(at..)?, &[next]].concat());
        }
        path.push(next);
    }
    None
}

/// The files in `dir`, and in each directory in it.
fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut all = vec![];
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            all.extend(files(&path)?);
        } else {
            all.push(path);
        }
    }
    Ok(all)
}

/// The path and the code of each Rust file in `src`, a crate's directory of them.
fn sources(src: &Path) -> Result<Vec<(PathBuf, String)>> {
    let mut sources = vec![];
    for file in files(src)? {
        if file.extension().is_some_and(|e| e == "rs") {
            let text = code(&fs::read_to_string(&file)?)?;
            sources.push((file, text));
        }
    }
    Ok(sources)
}

#[test]
fn each_modules_uses_are_read_from_its_code() -> Result {
    // A crate whose modules a, b and c use each other in a cycle, which d uses. a uses b by a name
    // the root takes from b. It names c only in comments, in strings, and in a test whose
    // characters must not end it early.
    let root = code("pub use b::{one, inner::Two as Three};\nuse crate::c::Five;\nfn four() {}\n")?;
    let a = r###"use crate::{Three, four};
/// [`crate::c`]
fn f<'a>(s: &'a str) -> &'a str { /* crate::c /* crate::c */ crate::c */ s }
const S: [&str; 2] = ["crate::c \" crate::c", r##"crate::c " crate::c"##];
#[cfg(test)]
mod tests { const C: [char; 3] = ['}', '"', '\'']; use crate::c; }
"###;
    // b uses c by `$crate::`, and itself, which does not count. c uses a; the paths in a's braces
    // name a's items, not the root's. d uses c by a name the root takes with `use crate::`.
    let b = "macro_rules! m { () => { $crate::c::f() } }\nfn g() { crate::b::g() }\n";
    let c = "use crate::{a::{b, one}};\n";
    let d = "fn h() -> crate::Five { todo!() }\n";
    let mut modules = BTreeMap::new();
    for (m, text) in [("a", a), ("b", b), ("c", c), ("d", d)] {
        modules.insert(m.to_string(), code(text)?);
    }
    // Each module, and the one it uses.
    let graph = |pairs: &[(&'static str, &'static str)]| -> BTreeMap<_, _> {
        pairs.iter().map(|&(m, used)| (m, BTreeSet::from([used]))).collect()
    };
    let uses = uses(&root, &modules)?;
    assert_eq!(uses, graph(&[("a", "b"), ("b", "c"), ("c", "a"), ("d", "c")]));
    assert_eq!(cycle(&uses), Some(vec!["a", "b", "c", "a"]));
    // A module that uses a cycle is not part of it. Without a cycle there is none.
    assert_eq!(cycle(&graph(&[("a", "b"), ("b", "c"), ("c", "b")])), Some(vec!["b", "c", "b"]));
    assert_eq!(cycle(&graph(&[("a", "b")])), None);
    Ok(())
}

/// No crate's modules use each other in a cycle. A module's code is in its file, or in the files
/// of its directory, and not in those named tests.rs: a test may use what it tests.
#[test]
fn no_crates_modules_use_each_other_in_a_cycle() -> Result {
    let mut cycles = vec![];
    for (dir, name) in crates("crates")? {
        let src = workspace()?.join(format!("crates/{dir}/src"));
        let mut modules = BTreeMap::<String, String>::new();
        for (file, text) in sources(&src)? {
            if !file.ends_with("tests.rs") {
                let module = file
                    .strip_prefix(&src)?
                    .iter()
                    .next()
                    .ok_or("next gave None")?
                    .to_str()
                    .ok_or("to_str gave None")?;
                *modules.entry(module.trim_end_matches(".rs").to_string()).or_default() += &text;
            }
        }
        let root = modules.remove("lib").ok_or("remove gave None")?;
        if let Some(cycle) = cycle(&uses(&root, &modules)?) {
            let path = cycle[1..].join(", which uses ");
            cycles.push(format!("{name}'s modules use each other in a cycle: {} uses {path}", cycle[0]));
        }
    }
    assert!(cycles.is_empty(), "{}", cycles.join("\n"));
    Ok(())
}

/// The first name of each path that `code` writes after `prefix`: of the one path, or of each path
/// in the braces that follow, as in `use kernite::{lang::{self, Tree}, Given}`, which gives `lang`
/// and `Given` after `kernite::`, and `self` and `Tree` after `lang::`.
fn starts<'a>(code: &'a str, prefix: &str) -> Result<Vec<&'a str>> {
    let mut names = vec![];
    for rest in after_each(code, prefix)? {
        let first = |s: &'a str| -> Result<_> { Ok(s.split(|c: char| !word(c)).next().ok_or("next gave None")?) };
        let Some(group) = rest.strip_prefix('{') else {
            names.push(first(rest)?);
            continue;
        };
        let (mut depth, mut new) = (0, true);
        for (i, c) in group.char_indices() {
            match c {
                '{' => depth += 1,
                '}' if depth == 0 => break,
                '}' => depth -= 1,
                ',' if depth == 0 => new = true,
                c if new && word(c) => {
                    names.push(first(group.get(i..).ok_or("get gave None")?)?);
                    new = false;
                }
                _ => {}
            }
        }
    }
    Ok(names)
}

#[test]
fn what_kernite_hands_on_and_what_the_macro_names_are_read_from_their_code() -> Result {
    // A `pub use` of one line or of many, but not in a comment, and not `pub(crate)`.
    let lib = code(
        "//! pub use no::Comment;\npub use a::{\n    B,\n    C,\n};\npub use d as e;\npub(crate) use f::G;\nuse h::I;\n",
    )?;
    assert_eq!(starts(&lib, "pub use ")?, ["a", "d"]);
    assert_eq!(starts(&lib, "pub use a::")?, ["B", "C"]);
    // The path or each path in braces, not the names inside a path; not in a comment, in a string,
    // or after another name.
    let src = code(
        "use kernite::{lang::{self, Tree}, Given};\nuse kernite::lang::{constant as c};\n\
         fn f() { kernite::module(m); xkernite::no(); /* kernite::no */ \"kernite::no\"; kernite::lang::kernel(); }\n",
    )?;
    assert_eq!(starts(&src, "kernite::")?, ["lang", "Given", "lang", "module", "lang"]);
    assert_eq!(starts(&src, "lang::")?, ["self", "Tree", "constant", "kernel"]);
    Ok(())
}

/// kernite hands on the language and the use cases, which is what its callers need. The types of a
/// machine, of the allocator and of an instruction are none of those: whoever needs one depends on
/// the crate that has it.
#[test]
fn kernite_re_exports_only_the_language_and_the_use_cases() -> Result {
    for (file, code) in sources(&workspace()?.join("crates/kernite/src"))? {
        for from in starts(&code, "pub use ")? {
            assert!(
                ["kernite_lang", "kernite_build"].contains(&from),
                "{} hands on what `{from}` has; it may hand on kernite_lang's and kernite_build's only",
                file.display()
            );
        }
    }
    Ok(())
}

/// The macro writes Rust for what kernite has decided, and decides nothing. It names the language,
/// the use cases kernite hands on, `module`, which calls them, `ptx_scope`, and `ptx_room`, which
/// counts the room of the statics Rust keeps, once `cfg` has left out the rest. It calls none of
/// the language's functions that evaluate: `kernite::module` does that. `lang::instance` names an
/// instance and evaluates nothing, so it stays.
#[test]
fn the_macro_names_only_the_language_the_use_cases_ptx_scope_and_ptx_room() -> Result {
    let lib = sources(&workspace()?.join("crates/kernite/src"))?;
    let mut built = vec![];
    for (_, code) in &lib {
        built.extend(starts(code, "pub use kernite_build::")?);
    }
    let allowed = [&["lang", "module", "ptx_scope", "ptx_room"][..], &built].concat();
    for (file, code) in sources(&workspace()?.join("crates/macros/src"))? {
        for name in starts(&code, "kernite::")? {
            assert!(
                allowed.contains(&name),
                "{} names `kernite::{name}`; it may name the language, the use cases, `module`, `ptx_scope` and `ptx_room`",
                file.display()
            );
        }
        for name in starts(&code, "lang::")? {
            assert!(
                !["constant", "kernel", "instances", "memory"].contains(&name),
                "{} names `lang::{name}`, which evaluates; `kernite::module` does that",
                file.display()
            );
        }
    }
    Ok(())
}

/// `text` without each part that begins with `start` and ends at the first `end` outside braces.
fn without(text: &str, start: &str, end: char) -> Result<String> {
    let mut kept = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(start) {
        let (before, part) = rest.split_at_checked(at).ok_or("split_at_checked gave None")?;
        kept += before;
        let mut depth = 0;
        let stop = part.find(|c: char| {
            depth += match c {
                '{' => 1,
                '}' => -1,
                _ => 0,
            };
            depth == 0 && c == end
        });
        rest = part.get(stop.unwrap_or(part.len() - 1) + 1..).ok_or("get gave None")?;
    }
    Ok(kept + rest)
}

/// The code of `text`, that of a source with its strings and comments blank, without what the compiler runs: each
/// `const { .. }` block and each `const _: () = ..;` item, whose assertions fail the build.
fn without_compile_time(text: &str) -> Result<String> {
    without(&without(text, "const {", '}')?, "const _: () =", ';')
}

/// Code that is no test asserts nothing: a kernel or a caller that goes wrong is told so, by an error, and no
/// assertion stops a program. A test fails by asserting, in its own module or file; a check the compiler runs,
/// `const { assert!(..) }` or `const _: () = assert!(..);`, stays.
#[test]
fn no_code_that_is_no_test_asserts() -> Result {
    let macros = ["assert", "assert_eq", "assert_ne", "debug_assert", "debug_assert_eq", "debug_assert_ne"];
    let mut found = vec![];
    for parent in ["crates", "examples"] {
        for dir in crates(parent)?.into_keys() {
            let src = workspace()?.join(parent).join(&dir).join("src");
            if !src.is_dir() {
                continue;
            }
            for (file, text) in sources(&src)? {
                if file.ends_with("tests.rs") {
                    continue;
                }
                let text = without_compile_time(&text)?;
                // The text has no comments and no strings, so a line of it is not the line of the file: it is shown.
                for line in text.lines() {
                    for name in macros {
                        if let Some((before, _)) = line.split_once(&format!("{name}!"))
                            && !before.ends_with(word)
                        {
                            found.push(format!("{}: {}", file.strip_prefix(workspace()?)?.display(), line.trim()));
                        }
                    }
                }
            }
        }
    }
    assert!(found.is_empty(), "code that is no test asserts:\n{}", found.join("\n"));
    Ok(())
}

#[test]
fn what_the_compiler_runs_is_not_code_that_asserts() -> Result {
    let text = "const { assert!(N > 0) }\nfn f() { const { assert!(1 < 2, \"x\") }; }\nfn g() { assert!(true) }\n";
    assert_eq!(without_compile_time(text)?, "\nfn f() { ; }\nfn g() { assert!(true) }\n");
    let text = "const _: () = assert!(A == 0);\nconst _: () = {\n    assert!(B);\n    assert!(C);\n};\n\
                fn h() { assert!(D) }\n";
    assert_eq!(without_compile_time(text)?, "\n\nfn h() { assert!(D) }\n");
    Ok(())
}
