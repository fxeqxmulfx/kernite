//! The certificates of safe kernels, written where `KERNITE_CERTIFY` asks. The use cases of kernite-build hand each
//! certificate out with its compiled kernel, and what is written, and where, is decided here.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

use kernite_build::{ItemOut, Launcher, ModuleOut};
use kernite_lang::{Error, Fn, ItemKind, Value};

/// The environment variable that asks for the certificate of each safe kernel, in the directory it names, by its path
/// from the root; empty, it asks for none.
pub(crate) const CERTIFY: &str = "KERNITE_CERTIFY";

/// Writes `certificate`, of the kernel `name`, in the directory `dir` names, in a file named after the kernel and by
/// what it holds; or says why it cannot. An empty `dir` asks for none.
pub(crate) fn certify(dir: &Path, name: &str, certificate: &str) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    if !dir.is_absolute() {
        return Err(format!("`{CERTIFY}` is a path from the root, or unset, not {dir:?}"));
    }
    let mut hash = DefaultHasher::new();
    certificate.hash(&mut hash);
    let file: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(dir.join(format!("{file}-{:016x}.lean", hash.finish())), certificate))
        .map_err(|e| format!("cannot write the certificate of `{name}`, as `{CERTIFY}` asks: {e}"))
}

/// [`certify`] where the environment asks for it, if it does.
pub(crate) fn asked(name: &str, certificate: &str) -> Result<(), String> {
    std::env::var_os(CERTIFY).map_or(Ok(()), |dir| certify(Path::new(&dir), name, certificate))
}

/// [`asked`] of the instance of `f` for the compile-time arguments `args`, if it has a certificate; the error is at
/// `f`.
pub(crate) fn asked_of(f: &Fn, args: &[Value], certificate: Option<&str>) -> Result<(), Error> {
    match (certificate, std::env::var_os(CERTIFY)) {
        (Some(certificate), Some(dir)) => of(f, args, Path::new(&dir), certificate),
        _ => Ok(()),
    }
}

/// [`certify`] of the instance of `f` for the compile-time arguments `args`; the error is at `f`.
fn of(f: &Fn, args: &[Value], dir: &Path, certificate: &str) -> Result<(), Error> {
    let name = kernite_lang::instance(f, args)?;
    certify(dir, &name, certificate).map_err(|message| Error { span: f.span, message })
}

/// Writes, in `dir`, the certificate of each instance of each kernel of `made` that has one. A kernel whose certificate
/// cannot be written has the error among its own, at its name.
pub(crate) fn certified(made: &mut ModuleOut, dir: &Path) {
    for (item, out) in made.module.items.iter().zip(&mut made.items) {
        let ItemKind::Fn(f) = &item.kind else { continue };
        match out {
            ItemOut::Native(k) => {
                let found =
                    k.instances.iter().filter_map(|i| Some((i.args.as_slice(), i.naked.certificate.as_deref()?)));
                k.errors.extend(written(f, dir, found));
            }
            ItemOut::Device(d) => {
                let Some(Launcher::Of(launches)) = &d.launcher else { continue };
                let found = launches.iter().filter_map(|l| Some((l.args.as_slice(), l.certificate.as_deref()?)));
                d.errors.extend(written(f, dir, found));
            }
            _ => {}
        }
    }
}

/// The errors of writing, in `dir`, the certificate of each instance of `f` that `found` gives, with its compile-time
/// arguments.
fn written<'a>(f: &Fn, dir: &Path, found: impl Iterator<Item = (&'a [Value], &'a str)>) -> Vec<Error> {
    found.filter_map(|(args, certificate)| of(f, args, dir, certificate).err()).collect()
}
