//! Kernels written in place, as functions whose bodies are instructions over variables,
//! compiled to assembly that changes only when they do.
//!
//! The crates are layers, each depending only on the ones inside it
//! (`tests/architecture.rs` holds them to it):
//!
//! | layer | crate | what it knows |
//! |---|---|---|
//! | entities | `kernite-core` | programs over variables and over registers |
//! | language | `kernite-lang` | kernels in Rust's syntax: parsing, evaluation, the `Target` port |
//! | entity service | `kernite-compile` | the allocator: liveness, register allocation, spilling, the frame's layout; what proves a grid's kernel safe; the `Machine` and `Spill` ports; tested on a toy machine |
//! | use cases | `kernite-build` | what kernite does with a module: ABIs, its rules, compiling each function; the ports a machine implements; it depends on `kernite-lang` and `kernite-compile` |
//! | adapters | `kernite-x86`, `kernite-ptx` | x86-64: SysV, Intel syntax; PTX for NVIDIA GPUs |
//! | composition | `kernite`, this crate | which machine and syntax each kernel compiles with |
//! | delivery | `kernite-macros` | kernels as functions, `#[unsafe(naked)]`, or launched on a grid |
//! | runtime | `kernite-launch` | what a launch of a safe kernel must hold, and the check of it; it depends on no other crate |
//! | runtime | `kernite-cuda` | the CUDA driver a GPU kernel's launcher calls; it depends on `kernite-launch` |
//! | runtime | `kernite-cpu` | the threads an x86 kernel on a grid runs on, the CPUs they run on and the parts of slices they have, and the memory of a module of x86 kernels; it depends on `kernite-launch` |
//! | runtime | `kernite-graph` | a graph of calls: which waits for which, and the places they are made at; it depends on `kernite-cuda` and `kernite-cpu` |
//! | runtime | `kernite-graph-engine` | a machine's NUMA nodes, a graph's places on them, memory near each, and what the graph's runs take; it depends on `kernite-graph`, and on the two that that does |
//!
//! None of them has a dependency outside the workspace, and none iterates a hash map, so a
//! kernel's text is a function of its source alone.
//!
//! ```
//! let src = r#"
//!     pub unsafe extern "sysv64" fn sum8(xs: *const f32) -> f32 {
//!         let v: ymm;
//!         vmovups(v, [xs]);
//!         let high: ymm;
//!         vextractf128(high.xmm, v, 1);
//!         let sum: ymm;
//!         vaddps(sum.xmm, v.xmm, high.xmm);
//!         let pair: ymm;
//!         vmovhlps(pair.xmm, sum.xmm, sum.xmm);
//!         vaddps(sum.xmm, sum.xmm, pair.xmm);
//!         vmovshdup(pair.xmm, sum.xmm);
//!         vaddss(sum.xmm, sum.xmm, pair.xmm);
//!         ret(sum.xmm);
//!     }
//! "#;
//! let listing = kernite::x86_str(src, "sum8")?;
//! print!("{listing}");
//! # Ok::<(), String>(())
//! ```

pub use kernite_build::{
    Abi, Assembly, Call, Compiled, ConstItem, DeviceFnOut, DeviceOut, DeviceStatic, Documented, Failed, Given,
    HostStatic, ItemOut, Kept, Launcher, ModuleOut, Naked, NativeInstance, NativeOut, Owner, Quantity, Requirement,
    Sanitizer, When, Why, abi, consts, cooperative, function, instance, owner,
};
pub use kernite_lang as lang;

mod certificates;

use std::path::Path;

use kernite_build::{Absent, Backend, all, compile, one, prepare, statics};
use kernite_lang::{Fn, Module, Value};
use kernite_ptx::{Entry, Ptx, Static};
use kernite_x86::X86;
use kernite_x86::intel::Listing;
use kernite_x86::lang::Static as X86Static;

/// Kernel `f` of `module`, for x86-64 under SysV, for the compile-time arguments `args`: those
/// of one of its [`instances`](kernite_lang::instances), none for a kernel that takes none.
/// What goes wrong is placed where it can be mended: an instruction where it is called, a
/// register that ran out where its variable is declared. For an instance, it says which. A
/// kernel that reads where it is, `ctaid.x` say, waits at `bar.sync(0)` or has shared memory
/// runs on the threads of a grid. It may call the module's functions `extern "sysv64"`, and
/// each instance of one, but one that runs on a grid, which its listing names in
/// [`Listing::funcs`]. It names the module's memory, its statics, as [`x86_statics`] has them,
/// which its listing names in [`Listing::statics`]. Where `KERNITE_CERTIFY` names a directory, a safe kernel's
/// certificate is written there, or the error, at `f`, is why it cannot be.
pub fn x86(module: &Module, f: &Fn, args: &[Value]) -> Result<Compiled<Listing>, kernite_lang::Error> {
    let machine = X86::default();
    let compiled = compile(module, &prepare(module, &machine), &machine, f, args, &mut vec![])?;
    certificates::asked_of(f, args, machine.certificate(&compiled.code))?;
    Ok(compiled)
}

/// The statics of `module`, its memory in the process's, in order, for its x86 kernels to name
/// and Rust to lay out: each of Rust's numbers, holding what it says or zeros. Or why one is
/// none, where it can be mended: at its type, at what it holds, or at its name, if a listing
/// names a constant or a function so, `c0` or `f0`.
pub fn x86_statics(module: &Module) -> Vec<Result<Compiled<X86Static>, kernite_lang::Error>> {
    statics(module, &X86::default())
}

/// `module`, a module of kernels, compiled: each function `extern "sysv64"` for x86-64, as
/// [`x86`] has it, and each the GPU runs for PTX, as [`ptx`] has it, into one module the GPU
/// loads, with the statics each machine lays out as [`x86_statics`] and [`ptx_statics`] have
/// them. `scope` is the namespaces its GPU kernels are in, as [`ptx_scope`] writes them, and
/// `given` the consts it takes from a module of consts. Its GPU kernels name the lines of the source, whose span `i` is
/// in the file, line and column `places[i]`. What is wrong is said where it can be
/// mended, and each item of the module is what [`ModuleOut`] says, for whatever writes the
/// module out for Rust. A module that is `refused` whole, at its attribute, is not compiled, and
/// nothing is said of its items: each is what it is otherwise. With `sanitize`, its x86 kernels tell that sanitizer's
/// runtime of their accesses, as [`X86::sanitize`](kernite_x86::X86::sanitize) says. With `certify`, the certificate of
/// each safe kernel is written in that directory, by its path from the root, and none where it is empty: a kernel whose
/// certificate cannot be written has the error among its own.
pub fn module(
    module: Module,
    given: Option<Given>,
    refused: bool,
    scope: &str,
    places: Vec<(String, u32, u32)>,
    sanitize: Option<Sanitizer>,
    certify: Option<&Path>,
) -> ModuleOut {
    let mut made = kernite_build::module(module, given, refused, &X86 { sanitize }, &Ptx::new(scope, places));
    if let Some(dir) = certify {
        certificates::certified(&mut made, dir);
    }
    made
}

/// Kernel `name` of the module in `src`, for x86-64, or its instance `tile::<4>`; an error reads
/// `line:column: what`, a static's that does not compile among them, whatever the name. A `name` of
/// a function of an ABI kernite knows nothing of is the error at the ABI, as `ptx_str` says it; any
/// other that names no kernel the process runs is an error with no place, which says why: the GPU
/// runs the function, which `ptx_str` compiles; the function has no instance of that name; or no
/// kernel has it. Where `KERNITE_CERTIFY` names a directory, a safe kernel's certificate is written there, or the error
/// is, with no place, why it cannot be.
pub fn x86_str(src: &str, name: &str) -> Result<Listing, String> {
    let module = kernite_lang::parse(src).map_err(|e| e.at(src))?;
    let found = one(&module, &X86::default(), name).map_err(|e| e.at(src))?;
    let listing = found.map(|k| k.code).map_err(|absent| match absent {
        Absent::Gpu(f) => format!("`{f}` runs on the GPU: `ptx_str` compiles it"),
        Absent::Instance(f) => format!("`{f}` has no instance `{name}`"),
        Absent::Kernel => format!("no kernel `{name}`"),
    })?;
    if let Some(certificate) = X86::default().certificate(&listing) {
        certificates::asked(&kernite_lang::nfc(name), certificate)?;
    }
    Ok(listing)
}

/// Kernel `f` of `module`, in PTX, for the compile-time arguments `args`, those of one of its
/// [`instances`](kernite_lang::instances): its `.entry`, or for a function `extern "ptx-func"` its
/// `.func`, for [`kernite_ptx::module`] to put in a module. It may call the module's functions and
/// take their addresses and its kernels'. Nothing allocates its registers, which `ptxas`
/// does, but what allocation would find wrong that does not depend on the registers is found
/// here: a variable read before it is written, a jump to no label, control running off the
/// end. For an instance, it says which.
///
/// It is named in PTX, as the functions it names are, by its [`symbol`](kernite_ptx::symbol) in
/// `scope`, the namespaces [`ptx_scope`] writes: C++'s name for it, which the tools that read
/// PTX show. With no scope, `""`, one that takes no compile-time arguments is its own name.
/// It names the module's memory, its statics, as [`ptx_statics`] has them in `scope`. A kernel
/// that is [`cooperative`] may wait for its grid, `grid.sync()`. Where `KERNITE_CERTIFY` names a directory, a safe
/// kernel's certificate is written there, or the error, at `f`, is why it cannot be.
pub fn ptx(module: &Module, f: &Fn, args: &[Value], scope: &str) -> Result<Compiled<Entry>, kernite_lang::Error> {
    let machine = Ptx::new(scope, vec![]);
    let compiled = compile(module, &prepare(module, &machine), &machine, f, args, &mut vec![])?;
    certificates::asked_of(f, args, machine.certificate(&compiled.code))?;
    Ok(compiled)
}

/// `path`, the namespaces a module's PTX kernels are in for [`ptx`], each in the one before:
/// their names as C++ mangles them, `<length><name>` each.
pub fn ptx_scope(path: &[&str]) -> String {
    kernite_ptx::scope(path)
}

/// The statics of `module`, its memory in PTX, in order: each named by its
/// [`symbol`](kernite_ptx::symbol) in `scope`, as [`ptx`] names a kernel, for its kernels to name
/// and [`kernite_ptx::module`] to declare; or why it is none, where it can be mended: at its
/// type, or at what it holds. One that does not fit beside those before it in the constant memory a module has is none:
/// the module keeps them all. One of global memory that the module has no room for is outside it, and is the constant
/// memory that holds its address.
pub fn ptx_statics(module: &Module, scope: &str) -> Vec<Result<Compiled<Static>, kernite_lang::Error>> {
    statics(module, &Ptx::new(scope, vec![]))
}

/// Why each of `types`, those of the statics a module's PTX keeps, in order, as
/// [`DeviceStatic::ty`] has them, has no room in the module beside those before it that have, as
/// [`ptx_statics`] says of a module that keeps them all; `None` for each that has. Each is the type
/// of a static that was laid out; one that is the type of none has the error that says why, and
/// takes no room.
pub fn ptx_room(types: &[&str]) -> Vec<Option<String>> {
    let made: Vec<Result<Static, String>> = types.iter().map(|ty| Static::new("", "", ty)).collect();
    let statics: Vec<Static> = made.iter().filter_map(|s| s.as_ref().ok().cloned()).collect();
    let mut rooms = kernite_ptx::room(&statics).into_iter();
    made.into_iter().map(|s| s.err().or_else(|| rooms.next().flatten())).collect()
}

/// Every kernel `extern "ptx-kernel"` and function `extern "ptx-func"` of the module in
/// `src`, each instance of each, in one PTX module, in no scope, with its statics; an error
/// reads `line:column: what`. A helper's `#[instances(..)]` is one, and its `#[cooperative]`. Where `KERNITE_CERTIFY`
/// names a directory, the certificate of each safe kernel is written there, or the error is, with no place, why one
/// cannot be.
pub fn ptx_str(src: &str) -> Result<String, String> {
    let module = kernite_lang::parse(src).map_err(|e| e.at(src))?;
    let whole = all(&module, &Ptx::new("", vec![])).map_err(|e| e.at(src))?;
    for (name, certificate) in &whole.certificates {
        certificates::asked(name, certificate)?;
    }
    whole.module
}
