//! The use case for a module of kernels as a whole, whatever machines compile it: what each of
//! its items is once its kernels are compiled, for whatever writes the module out for Rust.

use std::cell::LazyCell;
use std::collections::BTreeMap;

use kernite_lang::{Error, Item, ItemKind, Mention, Module, Static};

use crate::classify::{abi_or_error, attributes, helper, must_be_unsafe};
use crate::function::stub;
use crate::present::{Refusal, said};
use crate::{
    Abi, Assembly, Backend, Call, Compiled, Device, DeviceFnOut, DeviceOut, Documented, Failed, Given, ItemOut, Launch,
    Launcher, ModuleOut, Naked, Native, NativeInstance, NativeOut, Owner, abi, compile, instance, owner, prepare,
};

/// `module`, given the consts `given` says, its kernels compiled: each function the process runs
/// by `native`, and each the GPU runs by `device` into one module the GPU loads. Its statics are
/// laid out by the machine whose memory they are, and by `native` for its kernels to name. No room
/// is counted for the GPU's: which of them the module keeps is for Rust to say, once it knows which
/// `cfg` holds, and [`Backend::room`](crate::Backend::room) counts the room of those. What is wrong
/// is said where it can be mended. A kernel the process runs is written for Rust to call when it is
/// an `unsafe fn`, its attributes hold, each of its instances compiled, and it names no static of
/// the GPU's. The GPU's module has the code of each instance that compiled, of each function the GPU
/// runs whose attributes hold; Rust launches a kernel of it when its attributes hold, it is an
/// `unsafe fn` if it is `#[cooperative]`, and each of its instances compiled. The GPU's module is
/// put together from what Rust keeps of them, and why it is none is said at the module's first
/// item that is the GPU's.
///
/// A `refused` module is one refused whole: at its attribute, with no consts given, or for an item
/// kernite cannot read, which leaves it the items kernite reads and the consts it is given. Nothing
/// of it is compiled, for the consts its kernels read may not be given, and nothing is said of its
/// items, nor of one of its own that has the name of a const given: that const is left out, as it
/// is in any module, and the item keeps the name. Each item is what it is otherwise, for Rust to
/// find it where it is named: a function the process runs is not written, with no instance; a
/// kernel the GPU runs is never launched; a static is laid out by none, and stands as its type has
/// it where that is worked out, as one whose value alone is wrong does. The GPU's module is empty,
/// at the module's first item that is the GPU's.
pub fn module<N: Native, D: Device>(
    mut module: Module,
    given: Option<Given>,
    refused: bool,
    native: &N,
    device: &D,
) -> ModuleOut {
    // Rust reads the module too, and says which paths it has.
    module.rust = true;
    let twice = given.as_ref().map_or_else(Vec::new, |given| take(&mut module, given));
    let before = given.map_or(0, |given| given.before);
    let whose = owner(&module);
    let process = whose == Ok(Owner::Process);
    let m = &module;
    // Each machine's statics and callees, worked out when something first needs them.
    let n = LazyCell::new(|| prepare(m, native));
    let d = LazyCell::new(|| prepare(m, device));
    // The statics are the process's or the GPU's. A refused module lays out none.
    let (mut host, mut gpu) = match (refused, process) {
        (true, _) => ([].iter(), [].iter()),
        (false, true) => (n.statics.iter(), [].iter()),
        (false, false) => ([].iter(), d.statics.iter()),
    };
    let (mut items, mut codes, mut symbols, mut first) = (vec![], vec![], vec![], None);
    // The item each code of the GPU's module is of, and each static.
    let (mut code_items, mut static_items) = (vec![], vec![]);
    // What compiling each instance of a function the process runs gave, so that none is compiled twice.
    let mut done = vec![];
    for item in &m.items {
        let f = match &item.kind {
            ItemKind::Const(_) if item.tokens.start < before => {
                items.push(ItemOut::Given);
                continue;
            }
            ItemKind::Const(_) | ItemKind::Struct(_) | ItemKind::Other => {
                items.push(ItemOut::Rust);
                continue;
            }
            ItemKind::Static(s) if process => {
                items.push(ItemOut::HostStatic(static_out(m, s, native, host.next(), |s| native.host_static(s))));
                continue;
            }
            ItemKind::Static(s) => {
                first.get_or_insert(s.span);
                let out = static_out(m, s, device, gpu.next(), |s| device.device_static(s));
                if out.is_ok() {
                    static_items.push(items.len());
                }
                items.push(ItemOut::DeviceStatic(out));
                continue;
            }
            ItemKind::Fn(f) => f,
        };
        let abi = match abi_or_error(f) {
            Ok(Some(abi)) => abi,
            Ok(None) => {
                items.push(ItemOut::Helper(if refused { vec![] } else { helper(m, f) }));
                continue;
            }
            Err(e) => {
                items.push(ItemOut::Unknown((!refused).then_some(e)));
                continue;
            }
        };
        // A refused module's kernels are not looked at: nothing of them is said or compiled.
        let not_unsafe = if refused { None } else { must_be_unsafe(f, abi) };
        let checked = if refused { Ok(vec![]) } else { attributes(f).and(kernite_lang::instances(m, f)) };
        let (said, listed) = match checked {
            Ok(listed) => (None, listed),
            Err(e) => (Some(e), vec![]),
        };
        let holds = !refused && said.is_none() && not_unsafe.is_none();
        let (count, mut errors, mut mentions) = (listed.len(), vec![], vec![]);
        if abi.native() {
            let mut instances = vec![];
            for args in listed {
                match compile(m, &n, native, f, &args, &mut done) {
                    Ok(k) => {
                        k.mentions.into_iter().for_each(|at| Mention::record(&mut mentions, at));
                        instances.push(NativeInstance { args, naked: native.naked(&k.code), calls: vec![] });
                    }
                    Err(e) => errors.push(e),
                }
            }
            // In a module of both kinds of kernel, the statics are the GPU's, which a kernel of
            // the process's does not reach, as the first of them says.
            let reaches = whose.is_ok() || instances.iter().all(|k| k.naked.statics.is_empty());
            let written = holds && errors.is_empty() && reaches;
            let params = instances.first().and_then(|k| kernite_lang::param_types(m, f, &k.args).ok());
            let params = params.unwrap_or_default();
            let mut listings = vec![];
            if written {
                for k in &mut instances {
                    k.calls = calls(m, &k.naked.funcs);
                    listings.push((kernite_lang::instance(f, &k.args).unwrap_or_default(), k.naked.text.clone()));
                }
            }
            let out = NativeOut {
                not_unsafe,
                said,
                params,
                instances,
                mentions,
                written,
                count,
                listings,
                touched: vec![],
                errors,
            };
            items.push(ItemOut::Native(out));
            continue;
        }
        // A function the GPU runs.
        first.get_or_insert(f.span);
        let mut compiled = vec![];
        for args in listed {
            match compile(m, &d, device, f, &args, &mut vec![]) {
                Ok(k) => {
                    k.mentions.into_iter().for_each(|at| Mention::record(&mut mentions, at));
                    compiled.push((args, k.code));
                }
                Err(e) => errors.push(e),
            }
        }
        let launches = abi == Abi::PtxKernel && holds && errors.is_empty();
        let mut launched = vec![];
        for (args, code) in compiled {
            if launches {
                launched.push(Launch { args, symbol: symbols.len(), requires: device.requires(&code) });
                symbols.push((codes.len(), device.symbol(&code)));
            }
            codes.push(code);
            code_items.push(items.len());
        }
        let launcher = (abi == Abi::PtxKernel).then_some(match launches {
            true => Launcher::Of(launched),
            false => Launcher::Never,
        });
        items.push(ItemOut::Device(DeviceFnOut { not_unsafe, said, errors, mentions, launcher }));
    }
    // Once every function the process runs is compiled, for a kernel to name the statics of the
    // functions it calls, which may come after it.
    if process {
        let touched = touched(m, &items);
        for (item, named) in items.iter_mut().zip(touched) {
            if let ItemOut::Native(out) = item {
                out.touched = named;
            }
        }
    }
    let loaded = first.map(|at| {
        let assembly = if refused { Assembly::default() } else { device.module(&codes, &d.made) };
        DeviceOut { assembly, at, symbols, code_items, static_items }
    });
    let instructions = documented(m, whose.as_ref().ok().copied(), native, device);
    let (given, owner) = if refused { (vec![], None) } else { (twice, whose.err()) };
    ModuleOut { module, given, owner, items, device: loaded, instructions }
}

/// Each instruction a function of `module` names that its machine has a doc of, with each place it is named, in the
/// order of the source. A function that names an ABI is the machine's whose it is, `native` for `extern "sysv64"`
/// and `device` for the rest; a helper, or a function of an ABI kernite compiles for none, is the module's owner's,
/// whose it is: none, if the module is two. A machine is asked once of each name.
fn documented<N: Native, D: Device>(module: &Module, whose: Option<Owner>, native: &N, device: &D) -> Vec<Documented> {
    let mut out: Vec<Documented> = vec![];
    // Where the doc of each name a machine was asked of is in `out`, by whether the machine is `native`; none if it has
    // no doc.
    let mut asked: BTreeMap<(bool, String), Option<usize>> = BTreeMap::new();
    for (i, item) in module.items.iter().enumerate() {
        let ItemKind::Fn(f) = &item.kind else { continue };
        let process = match (abi(f), whose) {
            (Some(abi), _) => abi.native(),
            (None, Some(whose)) => whose == Owner::Process,
            (None, None) => continue,
        };
        for named in kernite_lang::instructions(module, f) {
            let at = *asked.entry((process, named.name.clone())).or_insert_with(|| {
                let doc = if process { native.doc(&named.name) } else { device.doc(&named.name) };
                doc.map(|doc| {
                    out.push(Documented { name: named.name.clone(), doc, places: vec![] });
                    out.len() - 1
                })
            });
            if let Some(documented) = at.and_then(|at| out.get_mut(at)) {
                documented.places.extend(named.spans.iter().map(|&span| (i, span)));
            }
        }
    }
    out
}

/// Static `s` of `module` as an item of it comes out: `laid`, as `backend` laid it out, its memory
/// as `data` has it; or why it is none, and what stands for it. `laid` is none in a module refused
/// whole, which lays out none: the static has no error, and what stands for it.
fn static_out<B: Backend, T>(
    module: &Module,
    s: &Static,
    backend: &B,
    laid: Option<&Result<Compiled<B::Static>, Error>>,
    data: impl Fn(&B::Static) -> T,
) -> Result<Compiled<T>, Failed<T>> {
    let error = match laid {
        Some(Ok(c)) => return Ok(Compiled { code: data(&c.code), mentions: c.mentions.clone() }),
        Some(Err(error)) => Some(error.clone()),
        None => None,
    };
    Err(Failed { error, stub: stub(module, s, backend).map(|s| data(&s)) })
}

/// What an item of a module of consts is to the modules of kernels that take its consts.
#[derive(Debug, PartialEq)]
pub enum ConstItem {
    /// A const that is a value known now, which kernels may read.
    Given,
    /// A const that is no value known now, and why.
    Wrong(Error),
    /// An item that is no const.
    NotAConst,
}

/// What each item of `module`, a module of consts, is, in order: each const worked out on its
/// own, `pub` or not: only its tokens say which, and the macro reads them. Rust reads the module
/// too, as it reads a module of kernels.
pub fn consts(module: &Module) -> Vec<ConstItem> {
    let module = Module { rust: true, ..module.clone() };
    let item = |item: &Item| match &item.kind {
        ItemKind::Const(c) => kernite_lang::constant(&module, c).map_or_else(ConstItem::Wrong, |_| ConstItem::Given),
        _ => ConstItem::NotAConst,
    };
    module.items.iter().map(item).collect()
}

/// Leaves out of `module` each const `given` gives that an item of the module's own is named as
/// well, and says so at the module's own, which keeps the name.
fn take(module: &mut Module, given: &Given) -> Vec<Error> {
    let named = |item: &Item| match &item.kind {
        ItemKind::Const(c) => Some((c.name.clone(), c.span)),
        ItemKind::Fn(f) => Some((f.name.clone(), f.span)),
        ItemKind::Static(s) => Some((s.name.clone(), s.span)),
        ItemKind::Struct(_) | ItemKind::Other => None,
    };
    let (theirs, own): (Vec<&Item>, Vec<&Item>) =
        module.items.iter().partition(|item| item.tokens.start < given.before);
    let (mut errors, mut twice) = (vec![], vec![]);
    for (name, span) in own.into_iter().filter_map(named) {
        if theirs.iter().any(|&item| named(item).is_some_and(|(g, _)| g == name)) {
            errors.push(said(Refusal::GivenTwice { name: &name, from: &given.from }, span));
            twice.push(name);
        }
    }
    module
        .items
        .retain(|item| item.tokens.start >= given.before || named(item).is_none_or(|(g, _)| !twice.contains(&g)));
    errors
}

/// The statics of `module` each function the process runs names, by its index among `items`, in
/// the module's order: those the code of its instances names, those the functions that code
/// names or may reach name, and on.
fn touched(module: &Module, items: &[ItemOut]) -> Vec<Vec<String>> {
    // Each instance that compiled, by name, `gcd` or `tile::<4>`, and its code.
    let mut named: Vec<(String, &Naked)> = vec![];
    for (item, out) in module.items.iter().zip(items) {
        let (ItemKind::Fn(f), ItemOut::Native(out)) = (&item.kind, out) else { continue };
        for k in &out.instances {
            if let Ok(name) = kernite_lang::instance(f, &k.args) {
                named.push((name, &k.naked));
            }
        }
    }
    let statics: Vec<&str> = module
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Static(s) => Some(s.name.as_str()),
            _ => None,
        })
        .collect();
    let touched = |out: &NativeOut| {
        // Its instances' code, then that of the functions they name or may reach, and on.
        let mut reached: Vec<&Naked> = out.instances.iter().map(|k| &k.naked).collect();
        let mut at = 0;
        while let Some(&code) = reached.get(at) {
            for name in code.funcs.iter().chain(&code.reach) {
                if let Some(&(_, called)) = named.iter().find(|(n, _)| n == name)
                    && !reached.iter().any(|r| std::ptr::eq(*r, called))
                {
                    reached.push(called);
                }
            }
            at += 1;
        }
        statics
            .iter()
            .filter(|s| reached.iter().any(|code| code.statics.iter().any(|n| n == *s)))
            .map(|s| s.to_string())
            .collect()
    };
    items
        .iter()
        .map(|item| match item {
            ItemOut::Native(out) => touched(out),
            _ => vec![],
        })
        .collect()
}

/// Each function of `module` that `funcs` names, `gcd` or `tile::<4>`, as the code of an
/// instance names them: by the function's name, and the index of the instance among those its
/// `#[instances(..)]` lists, if it takes compile-time arguments or is no `unsafe fn`: such a
/// function is one that calls its instance, so the code calls the instance.
fn calls(module: &Module, funcs: &[String]) -> Vec<Call> {
    let call = |name: &String| {
        // A kernel calls only an instance its function lists, so `instance` finds it. A function
        // that takes no compile-time arguments and lists instances is wrong at its own item, and
        // `instance` refuses it: the call names it whole, as it names any function of none.
        let Ok(Some((g, _, k))) = instance(module, name) else {
            return Call { function: name.clone(), instance: None };
        };
        Call { function: g.name.clone(), instance: (!g.generics.is_empty() || !g.unsafe_fn).then_some(k) }
    };
    funcs.iter().map(call).collect()
}
