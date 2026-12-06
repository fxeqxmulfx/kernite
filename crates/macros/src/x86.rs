//! What x86 kernels become in Rust: naked functions and their safety contracts, the launchers
//! of those that run on a grid, stubs for those that do not compile, and the module's statics.

use std::collections::{BTreeMap, BTreeSet};

use proc_macro::{Delimiter, Group, Span, TokenStream, TokenTree};

use kernite::lang::{self, Fn, Value};
use kernite::{Call, HostStatic, Naked, NativeInstance, NativeOut};

use crate::cond::Cond;
use crate::rust::{
    Written, array_ref, attrs, body_at, by_line, cfg_of, clashes, depends_on, ending_at, error_under, given_back,
    gives_placeholder, hygienic, launcher_result, missing, naked_levels, name_after, name_at, never, number_name,
    parse, pick, pointer, position, primitive, probe, requirements_table, respan, result, section_ends, shared_indent,
    signature, span_of, stub, unnamed, value_params, visibility, within, written_params, x86_asks,
};

/// The crate the Rust of a static or a kernel that runs on a grid names.
const CPU: &str = "kernite-cpu";

/// The instances of an x86 kernel: the compile-time arguments of each, and the name of its function.
type Arms = [(Vec<Value>, String)];

/// `f` as an `#[unsafe(naked)]` function whose body is the listing of its one instance, and the statics its constants
/// are, in a hidden module beside it. For a function of compile-time arguments, each instance is such a function, of
/// the name [`instance_name`] gives it, and `f` is one that calls the instance its arguments pick. So is each instance
/// of a kernel that [runs on a grid](runs_on_grid), which takes the thread's place in the grid after `f`'s parameters,
/// and `f` is its [`grid_launcher`]. So is the instance of a kernel that is no `unsafe fn`, and `f` is the function
/// Rust calls without `unsafe`: `#[inline(always)]`, or where the code needs CPU features `#[inline]`, and it checks
/// that the CPU has them first, as [`checked`] says, and panics where it has not. An instance is a function of the
/// module of kernels, as
/// `f` is, and not of a module of its own. It takes what `f` takes, but a pointer or an array by reference is
/// `*const ()` or `*mut ()` to it, whatever it points to, and `f` casts the ones it passes on and the pointer it gets
/// back; and a number is the number in both, `::core::primitive::u64`, and not the name the kernel writes. So no type
/// of `f`'s is written twice: Rust reads each once, in `f`, where it means what it means in any function of the module,
/// `super::W` or `[u8; N]`, whose `N` is a compile-time argument, and a number's name in the questions `f` asks of it;
/// it says an error in one once, at the type, and lints it at the level `f` sets. Each instance names the functions of
/// `module` it calls by the operands [`callees`] gives, and its statics by those [`reached`] gives. Its safety contract
/// says that nothing else touches `named`, the module's memory, while it runs, and which CPU features the code needs. A
/// kernel that runs on a grid of a crate without `kernite-cpu` is [`x86_stub`]'s instead, with the error that says so,
/// and so is a kernel that gives back a type with a `_` in it, which is Rust's error alone. All this writes is under
/// `cfg`, `f`'s own, the module of its statics included: an instance is `extern "sysv64"`, which only x86-64 has, so a
/// crate that keeps `f` there alone builds for another machine. `at` says where `f` first writes the name of an item of
/// the module, for the operands to be written there. Its code ends at `f`'s name, for Rust to tell of `f` at `f`: see
/// [`ending_at`].
///
/// A lint is at the level `f` sets at each place its code names an item, as in a function of Rust's. `places` are the
/// places of `f`'s own that Rust is told of by a statement, and they are in the body of `f`, or of its launcher, in an
/// item of no name, where the level `f` sets holds, `expect` too. An operand is a place too, in the function of each
/// instance, which has the levels `f` sets, an `expect` as an `allow`, for Rust refuses `expect` on a naked function.
pub(crate) fn naked(
    module: &lang::Module,
    f: &Fn,
    k: &NativeOut,
    cfg: &TokenStream,
    top: &[TokenTree],
    at: &dyn std::ops::Fn(&str) -> Span,
    places: TokenStream,
) -> TokenStream {
    let (instances, named) = (&k.instances[..], &k.touched[..]);
    // Where the code of `f` ends, its name: see [`ending_at`].
    let end = span_of(name_after(&f.head, top));
    let hidden = format!("__kernite_{}", f.name);
    let grid = runs_on_grid(f);
    if (grid && !depends_on(CPU)) || gives_placeholder(f, top) {
        return x86_stub(f, instances.len(), named, cfg, top, places);
    }
    let mut out = TokenStream::new();
    let mut statics = vec![];
    let safe = !f.unsafe_fn;
    // A slice is two words, its address and its length, which Rust passes in two registers, but it is no type of a
    // function of the `sysv64` ABI, so a function that takes one calls the naked function that takes the two.
    let slices = written_params(f, top).iter().any(|p| array_ref(&p.ty).is_some_and(|(.., slice)| slice));
    if let [one] = instances
        && one.args.is_empty()
        && !grid
        && !safe
        && !slices
    {
        let listing = &one.naked;
        out.extend(contract(attrs(f, top), named, &needs(instances, safe), safe, end));
        out.extend(parse("#[unsafe(naked)]"));
        out.extend(signature(f, top));
        let code = asm(
            listing,
            &format!("{hidden}::C"),
            callees(module, &one.calls, top, at),
            reached(module, listing, top, at),
            probe(f, &k.params, top),
        );
        let mut body = unnamed(places);
        body.extend(code);
        out.extend([body_at(body, end)]);
        statics.push(("C".to_string(), listing));
    } else {
        // Each instance's parameters and their types: `f`'s, then the place of a kernel that runs on a grid. `f`
        // passes its own on by their names, before the colon, and a pointer cast.
        let (mut params, mut names) = (vec![], vec![]);
        for p in written_params(f, top) {
            let (ty, cast) = erased(&p.ty);
            params.push(format!("{}: {ty}", p.name));
            names.push(format!("{}{cast}", p.name));
            if array_ref(&p.ty).is_some_and(|(.., slice)| slice) {
                params.push("_: usize".to_string());
                names.push(format!("{}.len()", p.name));
            }
        }
        if grid {
            params.push("_: &::kernite_cpu::Place".to_string());
        }
        // Its result, which `f` casts back if it is a pointer.
        let ret = f.ret.as_ref().map_or(String::new(), |r| format!("-> {}", erased(within(top, &r.tokens)).0));
        let (mut arms, mut fns) = (vec![], TokenStream::new());
        for (k, instance) in instances.iter().enumerate() {
            let (listing, name) = (&instance.naked, instance_name(&f.name, k));
            let code = asm(
                listing,
                &format!("{hidden}::I{k}C"),
                callees(module, &instance.calls, top, at),
                reached(module, listing, top, at),
                None,
            );
            fns.extend(cfg.clone());
            fns.extend(naked_levels(attrs(f, top)));
            fns.extend(parse(&format!(
                "#[doc(hidden)]\n#[unsafe(naked)]\nunsafe extern \"sysv64\" fn {name}({}) {ret}",
                params.join(", ")
            )));
            fns.extend([TokenTree::Group(Group::new(Delimiter::Brace, code))]);
            statics.push((format!("I{k}C"), listing));
            arms.push((instance.args.clone(), name));
        }
        let (features, needs) = (features(instances), needs(instances, safe));
        if grid {
            let requires: Vec<(Vec<Value>, String)> = instances
                .iter()
                .map(|i| (i.args.clone(), requirements_table(&i.naked.requires, "::kernite_cpu")))
                .collect();
            // What each instance's blocks need, if the threads of any wait or share.
            let blocks: Vec<(Vec<Value>, String)> = instances
                .iter()
                .map(|i| {
                    let (own, align) = i.naked.block.unwrap_or((0, 1));
                    (i.args.clone(), format!("[{own}, {align}]"))
                })
                .collect();
            let blocks = instances.iter().any(|i| i.naked.block.is_some()).then_some(&blocks[..]);
            let launched = Some((&k.params[..], &arms[..], &requires[..], blocks));
            out.extend(grid_launcher(f, launched, (&features, &needs), named, cfg, top, places));
        } else {
            let mut docs = contract(attrs(f, top), named, &needs, safe, end);
            if safe && !features.is_empty() {
                docs = lead(docs, &checks(&features), end);
            }
            out.extend(docs);
            out.extend(parse(if safe && !features.is_empty() { "#[inline]" } else { "#[inline(always)]" }));
            // Rust warns of a slice in the signature of a `sysv64` function, which only Rust calls, as `f` is.
            if slices {
                out.extend(parse("#[allow(improper_ctypes_definitions)]"));
            }
            out.extend(signature(f, top));
            let mut body = x86_asks(f, &k.params, top);
            body.extend(unnamed(places));
            if safe && !features.is_empty() {
                body.extend(parse(&checked(&f.name, &features)));
            }
            let call = parse(&format!("({})({})", chosen(f, &arms, top), names.join(", ")));
            body.extend(result(f, top, call));
            out.extend([body_at(body, end)]);
        }
        out.extend(fns);
    }
    let mut items = String::new();
    let mut aligns: Vec<u32> = statics.iter().flat_map(|(_, l)| l.consts.iter().map(|c| c.align)).collect();
    aligns.sort();
    aligns.dedup();
    for a in &aligns {
        items += &format!("#[repr(C, align({a}))]\npub struct A{a}<T>(pub T);\n");
    }
    for (prefix, listing) in &statics {
        for (i, c) in listing.consts.iter().enumerate() {
            let bytes: Vec<String> = c.bytes.iter().map(u8::to_string).collect();
            items += &format!(
                "pub static {prefix}{i}: A{a}<[u8; {n}]> = A{a}([{bytes}]);\n",
                a = c.align,
                n = c.bytes.len(),
                bytes = bytes.join(", ")
            );
        }
    }
    if !items.is_empty() {
        out.extend(cfg.clone());
        out.extend(parse(&format!("#[doc(hidden)]\nmod {hidden} {{\n{items}}}\n")));
    }
    out
}

/// The body of a naked function whose code is `listing`'s, its constants the statics
/// `{statics}0`, `{statics}1` and on, the functions it calls by the operands `funcs`, and the
/// module's memory it names, which the operands `memory` give by the name of each static. The
/// types a plain kernel takes or gives back are asked of in `probe`, a `const` operand, which a
/// comment of the code names, as the code is all a naked function has.
fn asm(
    listing: &Naked,
    statics: &str,
    funcs: TokenStream,
    memory: TokenStream,
    probe: Option<TokenStream>,
) -> TokenStream {
    let mut asm = String::new();
    for line in &listing.code {
        asm += &format!("{line:?}, ");
    }
    if probe.is_some() {
        asm += "\"# {__kernite_sized}\", ";
    }
    for i in 0..listing.consts.len() {
        asm += &format!("c{i} = sym {statics}{i}, ");
    }
    let mut args = parse(&asm);
    args.extend(funcs);
    args.extend(memory);
    if let Some(block) = probe {
        args.extend(parse("__kernite_sized = const"));
        args.extend([TokenTree::Group(Group::new(Delimiter::Brace, block))]);
    }
    let mut out = parse("::core::arch::naked_asm!");
    out.extend([TokenTree::Group(Group::new(Delimiter::Parenthesis, args))]);
    out
}

/// `label = sym path,`, the operand of `naked_asm!` by which the code names `item`, an item of the
/// module that `top` holds. Where `cfg` leaves `item` out, `label = const 0,` is the operand instead:
/// the code is text, and names the item whether `cfg` keeps it or not. The error is said where the
/// kernel writes the name, and is not said here as well.
fn operand(label: &str, path: TokenStream, item: &lang::Item, top: &[TokenTree]) -> TokenStream {
    let mut sym = parse(&format!("{label} = sym"));
    sym.extend(path);
    sym.extend(parse(","));
    let kept = Cond::of(&cfg_of(item, top));
    // An item `cfg` never leaves out is named as it is.
    let (Some(then), Some(otherwise)) = (kept.guard(), kept.not().guard()) else { return sym };
    let mut out = then;
    out.extend(sym);
    out.extend(otherwise);
    out.extend(parse(&format!("{label} = const 0,")));
    out
}

/// The mentions of kernel `k` at which it first writes the name of each item that its code names by an operand: a
/// static, or a function of no compile-time arguments; the first that `own` says `k` writes itself, if it writes the
/// name at all, for the operand is in the function of each instance, where the levels of `k` hold, and not a helper's.
/// [`reached`] and [`callees`] write the operand at that place, in the function of each instance that names the item,
/// so Rust tells of the item there: a deprecated one say. `named` has Rust find the item at each other mention. None
/// where Rust does not get the code of `k`, which has no operand.
pub(crate) fn operands<'a>(k: &'a NativeOut, own: &dyn std::ops::Fn(&lang::Mention) -> bool) -> Vec<&'a lang::Mention> {
    if !k.written {
        return vec![];
    }
    let by_operand = |name: &String| {
        k.instances.iter().any(|one| {
            one.naked.statics.contains(name) || one.calls.iter().any(|c| c.instance.is_none() && c.function == *name)
        })
    };
    let mut firsts: Vec<&lang::Mention> = vec![];
    for m in k.mentions.iter().filter(|m| by_operand(&m.name)) {
        match firsts.iter_mut().find(|first| first.name == m.name) {
            None => firsts.push(m),
            Some(first) if own(m) && !own(first) => *first = m,
            Some(_) => {}
        }
    }
    firsts
}

/// What Rust reads for a use of `item`, an x86 kernel of compile-time arguments, by a kernel that names its instance of
/// `args` at `span`: `old::<2>`, the function that has the attributes of the kernel, so Rust tells of the use as it
/// tells of any use of a function of its own, a deprecated one at that place. The code of a kernel names the function
/// of the instance, which has none of them, and Rust has no name for the kernel alone, which it cannot work out the
/// arguments of.
pub(crate) fn instance_used(item: &lang::Item, args: &[Value], top: &[TokenTree], span: Span) -> Option<TokenStream> {
    let args: Vec<String> = args.iter().map(Value::to_string).collect();
    let mut path = TokenStream::from(name_at(item, top, span)?);
    path.extend(parse(&format!("::<{}>", args.join(", "))));
    Some(path)
}

/// The operands by which the code of `listing`, of a kernel of `module`, names each static it
/// names, which is the static's name in `module` as written, `COUNTS`, or `r#type`, whose
/// `{type}` in the code names it. Each is at the place `at` says the kernel first writes it.
fn reached(
    module: &lang::Module,
    listing: &Naked,
    top: &[TokenTree],
    at: &dyn std::ops::Fn(&str) -> Span,
) -> TokenStream {
    let mut out = TokenStream::new();
    for name in &listing.statics {
        let Some(item) = position(module, name).and_then(|i| module.items.get(i)) else { continue };
        let Some(path) = name_at(item, top, at(name)) else { continue };
        out.extend(operand(&path.to_string(), path.into(), item, top));
    }
    out
}

/// `docs`, a kernel's attributes, with its safety contract: what it says of `named`, the memory of the module's that
/// the kernel names, that nothing else touches it while the kernel runs, and, after it, what its code `needs`, as
/// [`needs`] says. A kernel that names no memory and needs nothing has none. Where the docs have no `# Safety`, the
/// contract is one of its own, at the end of the docs, which says first, of a kernel that is an `unsafe fn`, that it
/// trusts the pointers it is given; else its paragraphs are the last of the `# Safety` that the docs have, as
/// [`section_ends`] says. It is located at `at`, a token of the user's: Clippy leaves out the attributes of a macro,
/// and would ask the kernel for the `# Safety` that it has.
fn contract(docs: TokenStream, named: &[String], needs: &str, safe: bool, at: Span) -> TokenStream {
    if named.is_empty() && needs.is_empty() {
        return docs;
    }
    let mut docs = by_line(docs);
    let safety = section_ends(&docs).1;
    let space = " ".repeat(shared_indent(&docs));
    let own = safety.is_none();
    let mut first = String::new();
    if own && !safe {
        first += "The kernel trusts the pointers it is given: each must be to memory as long as the kernel reads and \
                  writes through it. ";
    }
    if !named.is_empty() {
        first += &format!("Nothing else touches the module's memory, {}, while it runs.", list(named));
    }
    let mut written = String::new();
    if own {
        written += &format!("#[doc = \"\"]\n#[doc = \"{space}# Safety\"]\n");
    }
    // A blank line after each paragraph, as before it, so that the docs' next line is no line of it.
    for paragraph in [first.as_str(), needs] {
        let paragraph = paragraph.trim();
        if !paragraph.is_empty() {
            written += &format!("#[doc = \"\"]\n#[doc = {:?}]\n#[doc = \"\"]\n", format!("{space}{paragraph}"));
        }
    }
    let end = safety.unwrap_or(docs.len());
    docs.splice(end..end, respan(parse(&written), at));
    docs.into_iter().collect()
}

/// `names` in words, each in backticks: `` `A` ``, `` `A` and `B` ``, `` `A`, `B` and `C` ``.
fn list(names: &[String]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| format!("`{n}`")).collect();
    match quoted.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        None => String::new(),
    }
}

/// Static `s` of a module of x86 kernels as Rust has it, as written but for its type and what it holds: `made`, a
/// `kernite_cpu::Global` of its elements at the multiple its type says, holding what it says or zeros; for a static
/// that did not compile, beside its error, `made` is the static as its type has it, holding zeros, if only what it
/// holds is wrong; if not, `None`, and a `kernite_cpu::Stub` stands for it, which leaves the type of its elements to
/// the code that uses it. In a crate without `kernite-cpu`, its type is [`missing`]'s, with the error that says so
/// after it, under `cfg`, the static's own. A far static, past `rip`'s reach, is a reference to memory that [`linked`]
/// defines past the code and data in reach of `rip`, and a static of an `extern` block declares: Rust would lay a
/// static of its own out among them, and make it in time and memory that grow with its size. The kernels load the
/// address from the reference. A crate of the `dylib` kind exports the reference, as it exports only the symbols that
/// Rust defines, which the memory is not. What each static holds, a far one's reference and a stub too, is in a block
/// with a `global_asm!` that makes its symbol protected: [`initializer`] says why. On a system that is not Linux, it is
/// an error at its name. In each case what it holds comes after the `places` of the static, those of its type and of
/// what it holds that name an item: [`assigned`] says why.
pub(crate) fn cpu_static(
    s: &lang::Static,
    made: Option<&HostStatic>,
    cfg: &TokenStream,
    top: &[TokenTree],
    places: TokenStream,
) -> TokenStream {
    // Its name as written, after `static`.
    let Some(name) = name_after(&s.vis, top) else { return TokenStream::new() };
    let far = made.filter(|m| m.far && depends_on(CPU));
    let mut out: TokenStream = within(top, &s.attrs).iter().cloned().collect();
    out.extend(within(top, &s.vis).iter().cloned());
    out.extend(parse("static"));
    out.extend([name.clone()]);
    if !depends_on(CPU) {
        let (ty, error) = missing(cfg, name.span(), "a static of x86 kernels", CPU);
        out.extend(parse(":"));
        out.extend(ty);
        out.extend(assigned(places, "[]"));
        out.extend(error);
        return out;
    }
    let global = |m: &HostStatic| format!("::kernite_cpu::Global<{}, {}, {}>", primitive(&m.elem), m.len, m.align);
    if let Some(m) = far {
        let sym = symbol(name);
        let memory = format!("__kernite_{sym}");
        out.extend(parse(&format!(": &{}", global(m))));
        out.extend(initializer(name, &format!("&{memory}"), places));
        let under = |attr: &str| cfg.clone().into_iter().chain(parse(attr)).collect::<TokenStream>();
        let mut declared = under(r#"#[cfg(target_os = "linux")]"#);
        declared.extend(linked(&sym, m));
        let message = format!(
            "`{name}` is past what is in reach of `rip` beside the statics before it, and kernite defines such a \
             static for Linux's linker alone: build for Linux, or make the statics smaller"
        );
        declared.extend(error_under(&under(r#"#[cfg(not(target_os = "linux"))]"#), name.span(), &message));
        declared.extend(cfg.clone());
        declared.extend(parse("unsafe extern \"C\""));
        let item = format!("#[link_name = concat!(module_path!(), \"::{sym}\")] safe static {memory}: {};", global(m));
        declared.extend([TokenTree::Group(Group::new(Delimiter::Brace, parse(&item)))]);
        declared.extend(out);
        return declared;
    }
    let (ty, value) = match made {
        Some(m) => {
            let ty = global(m);
            let value = match m.init.iter().all(|&b| b == 0) {
                true => format!("<{ty}>::zeroed()"),
                false => format!("<{ty}>::new([{}])", elements(m).join(", ")),
            };
            (ty, value)
        }
        None => ("::kernite_cpu::Stub".to_string(), "::kernite_cpu::Stub".to_string()),
    };
    out.extend(parse(&format!(": {ty}")));
    out.extend(initializer(name, &value, places));
    out
}

/// What the static `name` holds, `value`, after its `places`, in a block with a `global_asm!` that makes the symbol of
/// the static protected, on Linux. A symbol that a crate of the `dylib` kind exports is default, which a program may
/// replace, so the linker refuses a kernel's displacement from `rip` to it:
/// `relocation R_X86_64_PC32 cannot be used against symbol`. A protected symbol is exported as well, and the crate's
/// own kernels bind to the crate's own. The `global_asm!` names the static, which may be deprecated. Rust tells of no
/// use of a deprecated item inside the item itself, so the `global_asm!` is in the static's own initializer, and no
/// `allow` is written, which a crate that forbids `deprecated` would refuse. It ends the static, at its name: see
/// [`ending_at`].
fn initializer(name: &TokenTree, value: &str, places: TokenStream) -> TokenStream {
    let text = format!(
        "#[cfg(target_os = \"linux\")] mod __kernite_protected {{ \
         ::core::arch::global_asm!(\".protected {{}}\", sym super::{name}); }} {value}"
    );
    ending_at(assigned(places, &text), name.span())
}

/// `= { .. };`, what a static holds: the `places` of the static, in an item of no name, and then `value`. The block is
/// in the static, so Rust tells of each place at the level the static sets, as it does in a static of its own, and an
/// `expect` of the static is met by a place of it.
fn assigned(places: TokenStream, value: &str) -> TokenStream {
    let mut block = unnamed(places);
    block.extend(parse(value));
    let mut out = parse("=");
    out.extend([TokenTree::Group(Group::new(Delimiter::Brace, block))]);
    out.extend(parse(";"));
    out
}

/// The name of a static as the linker has it after the path of its module, which `module_path!` gives, for the statics
/// of two modules to be two: as written, but without the `r#` of a raw name.
fn symbol(name: &TokenTree) -> String {
    name.to_string().trim_start_matches("r#").to_string()
}

/// The `global_asm!` that defines `m`, a far static, as the symbol `name` after its module's path, in a section
/// `.lbss`, which ELF has for what an x86-64 program reaches by its address and no displacement: the linker places it
/// last, past the code and the rest of the data, which stay in reach of `rip`. It takes no room in the file, and is
/// zeros when the program starts. Its symbol is an object of its size, as a static of Rust's is, and hidden, which
/// keeps it out of the dynamic symbol table, so the linker resolves each reference to it.
fn linked(name: &str, m: &HostStatic) -> TokenStream {
    let sym = |before: &str, after: &str| format!(r#"concat!("{before}", module_path!(), "::{name}{after}")"#);
    let bytes = (m.len * m.size).next_multiple_of(m.align);
    parse(&format!(
        "::core::arch::global_asm!({}, \".balign {}\", {}, {}, {}, {}, {}, \".zero {bytes}\", \".popsection\");",
        sym(r#".pushsection \".lbss."#, r#"\",\"awl\",@nobits"#),
        m.align,
        sym(r#".globl \""#, r#"\""#),
        sym(r#".hidden \""#, r#"\""#),
        sym(r#".type \""#, r#"\", @object"#),
        sym(r#".size \""#, &format!(r#"\", {bytes}"#)),
        sym(r#"\""#, r#"\":"#),
    ))
}

/// What each element of `m` holds at first, as Rust writes it: `7u32`, `-1i8`, or a float by its
/// bits, `f32::from_bits(0x3f800000)`, so that it is the same bits.
fn elements(m: &HostStatic) -> Vec<String> {
    let size = m.size as usize;
    Vec::from_fn(m.len as usize, |i| {
        let bytes = m.init.get(i * size..(i + 1) * size).unwrap_or_default();
        let bits = bytes.iter().rev().fold(0, |bits, &byte| bits << 8 | u64::from(byte));
        // The bits as a signed number of the element's width.
        let signed = ((bits << (64 - 8 * size)) as i64) >> (64 - 8 * size);
        match m.elem.as_str() {
            t @ ("f32" | "f64") => format!("{}::from_bits({bits:#x})", primitive(t)),
            t if t.starts_with('i') => format!("{signed}{t}"),
            t => format!("{bits}{t}"),
        }
    })
}

/// The operands by which the code of an instance of a kernel of `module` names each function it
/// `calls`: a function of no compile-time arguments by its name as written, `r#fn` as well, and an
/// instance, `tile::<4>`, by the name [`instance_name`] gives the function [`naked`] makes of it. A function of no
/// compile-time arguments is at the place `at` says the kernel first writes its name.
fn callees(
    module: &lang::Module,
    calls: &[Call],
    top: &[TokenTree],
    at: &dyn std::ops::Fn(&str) -> Span,
) -> TokenStream {
    let mut out = TokenStream::new();
    for (i, call) in calls.iter().enumerate() {
        let Some(item) = position(module, &call.function).and_then(|j| module.items.get(j)) else { continue };
        let path = match (call.instance, name_at(item, top, at(&call.function))) {
            (Some(k), _) => parse(&instance_name(&call.function, k)),
            (None, Some(name)) => name.into(),
            (None, None) => continue,
        };
        out.extend(operand(&format!("f{i}"), path, item, top));
    }
    out
}

/// The name of the function that [`naked`] makes of instance `k` of the kernel `function` of
/// compile-time arguments. The code of a kernel that calls the instance names it by this name.
fn instance_name(function: &str, k: usize) -> String {
    format!("__kernite_{function}_I{k}")
}

/// `ty`, a type of `f`'s, as an instance writes it, and what `f` writes after a value of it to pass
/// it on: a pointer is `*const ()` or `*mut ()` to the instance, whatever it points to, and
/// `as *const ()` or `as *mut ()` in `f`, which is a cast and not a call, so that Rust says nothing
/// of the type it points to; an array or a slice by reference is the same, after a cast to the
/// pointer to it, `as *const _`, which Rust makes of a reference alone; a number is the primitive,
/// as it is in `f`, and nothing.
fn erased(ty: &[TokenTree]) -> (String, String) {
    match (pointer(ty), array_ref(ty)) {
        (Some((kind, _)), _) => (format!("*{kind} ()"), format!(" as *{kind} ()")),
        (_, Some((kind, ..))) => (format!("*{kind} ()"), format!(" as *{kind} _ as *{kind} ()")),
        (None, None) => (given_back(ty).to_string(), String::new()),
    }
}

/// The one of `arms` that `f`'s compile-time arguments [`pick`], as a Rust expression: the only one as it is, where it
/// takes no arguments. It picks the instance `f` calls, and what a launch of that one must hold.
fn chosen(f: &Fn, arms: &Arms, top: &[TokenTree]) -> String {
    match arms {
        [(args, kernel)] if args.is_empty() => kernel.clone(),
        _ => pick(f, arms, top),
    }
}

/// Whether the x86 kernel `f` runs on a grid its launcher starts: it reads where it is, `ctaid.x` say, its block's
/// threads wait at `bar.sync(0)` or it has shared memory. One that says `#[cooperative]`, which x86 has not, is
/// launched so too, for the one error to be the kernel's.
fn runs_on_grid(f: &Fn) -> bool {
    f.cooperative.is_some() || f.names_grid
}

/// The function that runs `f`, an x86 kernel that [runs on a grid](runs_on_grid), on the threads of a grid, of `f`'s
/// name and generics: it takes the grid, then `f`'s parameters, and each thread calls the instance for `f`'s
/// compile-time arguments, given its place in the grid. A pointer or a reference reaches the threads as the address it
/// is, which each makes a pointer again, as Rust's pointers do not cross threads, and a slice's length goes with it.
/// `kernels` are the types of `f`'s parameters, its instances, what a launch of each must hold, and what each of their
/// blocks needs, if the threads of any wait or share; without them it never runs, for a kernel that did not compile.
///
/// The launcher of an `unsafe fn` is an `unsafe fn`. Its safety contract says that nothing else touches `named`, the
/// module's memory, while the threads run, and, after it, what the kernels' code needs, as [`needs`] says: the last
/// paragraphs of the `# Safety` that `f`'s docs have, or in one of its own, at the end of the docs, as [`section_ends`]
/// says. The launcher of any other kernel is safe: it checks what kernite proved of the kernel, which a launch must
/// hold, and that the CPU has the `features` the code needs, before it runs.
///
/// Its paragraphs on the threads of the grid and the check come before the docs' first heading, so that no heading of
/// the user's has them. It binds `__kernite_grid` for itself, which a parameter of `f` may be named as well; a
/// compile-time argument may not, which is an error at its name, after the function, under `cfg`, `f`'s own; and the
/// function never runs, as one of a kernel that did not compile. In a crate without `kernite-cpu`, it takes any grid,
/// gives [`missing`]'s type, with the error that says so after it, and never runs. Its result is [`launcher_result`]'s.
/// Its body has the `places` of `f`'s code that Rust is told of by a statement, as [`naked`] says.
fn grid_launcher(
    f: &Fn,
    kernels: Option<(&[String], &Arms, &Arms, Option<&Arms>)>,
    (features, needs): (&[String], &str),
    named: &[String],
    cfg: &TokenStream,
    top: &[TokenTree],
    places: TokenStream,
) -> TokenStream {
    let clashes = clashes(f, cfg, &["__kernite_grid"], "the launcher", top);
    let kernels = if clashes.is_empty() { kernels } else { None };
    let end = span_of(name_after(&f.head, top));
    let mut docs = by_line(match f.unsafe_fn {
        true => attrs(f, top),
        false => contract(attrs(f, top), named, needs, true, end),
    });
    let (lead, safety) = section_ends(&docs);
    let space = " ".repeat(shared_indent(&docs));
    if f.unsafe_fn {
        let memory = match named {
            [] => String::new(),
            named => format!(" Nothing else touches the module's memory, {}, while they run.", list(named)),
        };
        // The contract is in the docs' `# Safety`, at its end; where they have none, in one of its own, at their end.
        let mut added = String::new();
        if safety.is_none() {
            added += &format!(
                "#[doc = \"\"]\n#[doc = \"{space}# Safety\"]\n#[doc = \"\"]\n#[doc = {:?}]\n#[doc = \"\"]\n",
                format!(
                    "{space}The kernel trusts the pointers it is given: each must be to memory as long as the kernel's \
                     threads read and write through it, which nothing else touches while they run.{memory}"
                )
            );
        } else if !memory.is_empty() {
            let memory = format!("{space}{}", memory.trim_start());
            added += &format!("#[doc = \"\"]\n#[doc = {memory:?}]\n#[doc = \"\"]\n");
        }
        if !needs.is_empty() {
            added += &format!("#[doc = \"\"]\n#[doc = {:?}]\n#[doc = \"\"]\n", format!("{space}{needs}"));
        }
        let end = safety.unwrap_or(docs.len());
        docs.splice(end..end, parse(&added));
    }
    // The grid's paragraphs come before the heading, so after the contract is added: that does not move it.
    let mut written = format!(
        "#[doc = \"\"]\n#[doc = \"{space}The kernel runs on a grid, as a GPU kernel does: once for each thread of each \
         block, given where it is, `ctaid` of `nctaid` and `tid` of `ntid`. A block's threads run at once, each on a \
         core, so that they can wait for each other at `bar.sync(0)`; no block waits for another. A block has at most \
         as many threads as the process runs at once, [`kernite_cpu::most`]: the CPUs the caller's thread may run on, \
         or fewer where a cgroup limits the process to fewer. More is an error.\"]\n#[doc = \"\"]\n"
    );
    if !f.unsafe_fn {
        let cpu = match features {
            [] => String::new(),
            [one] => format!("the CPU has `{one}`, past x86-64's own, which the kernel's code needs, "),
            more => format!("the CPU has {}, past x86-64's own, which the kernel's code needs, ", list(more)),
        };
        written += &format!(
            "#[doc = \"{space}The launch is checked first, and is an error that says what does not hold, with no \
             kernel run: {cpu}the grid runs along x and the axes whose index the kernel's addresses have, fewer than \
             2^32 threads along each, and the memory it is lent is as long as the kernel's reads and writes need.\"]\n\
             #[doc = \"\"]\n"
        );
    }
    docs.splice(lead..lead, parse(&written));
    let mut out: TokenStream = docs.into_iter().collect();
    // Clippy says "too many arguments" of a function of more than seven parameters wherever its
    // tokens come from, and the launcher takes the grid as well: so it allows that, and a crate of
    // kernels may not forbid `clippy::too_many_arguments`.
    out.extend(parse("#[allow(clippy::too_many_arguments)]"));
    // Its visibility, then `fn`, `unsafe` before it for an `unsafe fn`, and its name and generics as written.
    out.extend(visibility(f, top).iter().cloned());
    out.extend(parse(if f.unsafe_fn { "unsafe fn" } else { "fn" }));
    out.extend(top.get(f.head.end + 1..f.params_at).unwrap_or_default().iter().cloned());
    // Its types are `kernite_cpu`'s, but where the crate has none: any grid goes in, and the error,
    // said once, comes out.
    let (grid, result, missed) = match depends_on(CPU) {
        true => (
            parse("::kernite_cpu::Grid"),
            parse("::core::result::Result<(), ::kernite_cpu::Error>"),
            TokenStream::new(),
        ),
        false => {
            let name = span_of(name_after(&f.head, top));
            let (result, missed) = missing(cfg, name, "an x86 kernel that runs on a grid", CPU);
            (parse("impl ::core::marker::Sized"), result, missed)
        }
    };
    let mut params = hygienic("$__kernite_grid:", kernels.is_some());
    params.extend(grid);
    params.extend(parse(","));
    params.extend(value_params(f, top));
    out.extend([TokenTree::Group(Group::new(Delimiter::Parenthesis, params))]);
    out.extend(parse("->"));
    out.extend(launcher_result(f, top, result));
    let text = match kernels {
        Some((_, kernels, requires, blocks)) => {
            let blocks = blocks.map(|blocks| chosen(f, blocks, top));
            run_on_grid(f, chosen(f, kernels, top), chosen(f, requires, top), blocks, features, top)
        }
        None => format!("{}::core::unreachable!()", never(f, top)),
    };
    let mut body = x86_asks(f, kernels.map_or(&[], |(types, ..)| types), top);
    body.extend(unnamed(places));
    body.extend(hygienic(&text, kernels.is_some()));
    out.extend([TokenTree::Group(Group::new(Delimiter::Brace, body))]);
    out.extend(missed);
    out.extend(clashes);
    out
}

/// The statements of the [`grid_launcher`] of `f` that run the instance `kernel` on the threads of `__kernite_grid`:
/// for a kernel that is no `unsafe fn`, after the check that the CPU has the `features` its code needs and that the
/// launch holds `requires`. `blocks` is what each of its blocks needs, if its threads wait or share.
fn run_on_grid(
    f: &Fn,
    kernel: String,
    requires: String,
    blocks: Option<String>,
    features: &[String],
    top: &[TokenTree],
) -> String {
    // What each thread is given of the parameters.
    let (mut lets, mut args) = (String::new(), vec![]);
    // Each parameter's name, the number each is, or how many elements its slice has, and where its memory is, as the
    // check of a safe kernel takes them.
    let (mut names, mut values, mut addresses) = (vec![], vec![], vec![]);
    for (j, Written { name, ty, .. }) in written_params(f, top).into_iter().enumerate() {
        names.push(format!("{:?}", lang::unraw(&name.to_string())));
        let reference = array_ref(&ty);
        let kind = pointer(&ty).map(|(kind, _)| kind).or(reference.as_ref().map(|&(kind, ..)| kind));
        let Some(kind) = kind else {
            args.push(name.to_string());
            let integer = number_name(&ty).is_some_and(|n| !n.starts_with('f'));
            values.push(if integer { format!("{name} as ::core::primitive::i128") } else { "0".to_string() });
            addresses.push("0".to_string());
            continue;
        };
        let (_, cast) = erased(&ty);
        let address = format!("({name}{cast}).expose_provenance()");
        let again = if kind == "mut" { "_mut" } else { "" };
        args.push(format!("::core::ptr::with_exposed_provenance{again}({name})"));
        addresses.push(format!("{name} as ::core::primitive::u64"));
        if reference.is_some_and(|(.., slice)| slice) {
            lets += &format!("let ($__kernite_n{j}, {name}) = ({name}.len(), {address});\n");
            args.push(format!("$__kernite_n{j}"));
            values.push(format!("$__kernite_n{j} as ::core::primitive::i128"));
        } else {
            lets += &format!("let {name} = {address};\n");
            values.push("0".to_string());
        }
    }
    args.push("$__kernite_grid".to_string());
    let check = match f.unsafe_fn {
        true => String::new(),
        false => {
            let found: Vec<String> = features.iter().map(|n| format!("({n:?}, {})", detected(n))).collect();
            format!(
                "::kernite_cpu::holds(&$__kernite_grid, {:?}, &[{}], &[{}], &[{}], &[{}], {requires})?;\n",
                f.name,
                found.join(", "),
                names.join(", "),
                values.join(", "),
                addresses.join(", ")
            )
        }
    };
    let launch = match blocks {
        Some(blocks) => format!("::kernite_cpu::launch_meeting($__kernite_grid, {blocks}, "),
        None => "::kernite_cpu::launch($__kernite_grid, ".to_string(),
    };
    format!(
        "{lets}{check}{launch}move |$__kernite_grid: &::kernite_cpu::Place| unsafe {{ ({kernel})({}) }})",
        args.join(", ")
    )
}

/// The CPU features past x86-64's own the code of `instances` needs, each once, by name.
fn features(instances: &[NativeInstance]) -> Vec<String> {
    let mut features: Vec<String> = instances.iter().flat_map(|k| k.naked.needs.iter().cloned()).collect();
    features.sort();
    features.dedup();
    features
}

/// The paragraph that names what the code of `instances` needs: the CPU features past x86-64's own, as [`featured`]
/// says, and, where an instruction faults but at a multiple of its bytes, what the memory it reaches at an address
/// kernite does not check must be a multiple of. A safe kernel reaches no such address.
fn needs(instances: &[NativeInstance], safe: bool) -> String {
    let features = features(instances);
    let mut by: BTreeMap<(&Option<String>, u32), BTreeSet<&String>> = BTreeMap::new();
    for (pointer, bytes, name) in instances.iter().flat_map(|k| &k.naked.aligned) {
        by.entry((pointer, *bytes)).or_default().insert(name);
    }
    let mut needs = if features.is_empty() || safe { String::new() } else { featured(&features) };
    for ((pointer, bytes), names) in by {
        let of = pointer.as_ref().map_or(String::new(), |p| format!(" of `{p}` that"));
        let verb = if names.len() == 1 { "reaches" } else { "reach" };
        let names: Vec<String> = names.into_iter().cloned().collect();
        needs += &format!(
            " The memory{of} {} {verb} must be at a multiple of {bytes} bytes, as x86 faults otherwise.",
            list(&names)
        );
    }
    needs
}

/// The sentence of the safety contract of an `unsafe fn` that names the CPU `features`, past x86-64's own, which its
/// code needs, and which nothing checks for when it runs.
fn featured(features: &[String]) -> String {
    let noun = if let [_] = features { "feature" } else { "features" };
    format!("Needs the CPU {noun} {}, past x86-64's own, which nothing checks for when it runs.", list(features))
}

/// The paragraph of the docs of a kernel that is no `unsafe fn` that names the CPU `features`, past x86-64's own, which
/// its code needs: it checks for them each time it is called, and panics where the CPU has them not, as [`checked`]
/// says.
fn checks(features: &[String]) -> String {
    let (noun, them) = if let [_] = features { ("feature", "it") } else { ("features", "them") };
    format!(
        "Needs the CPU {noun} {}, past x86-64's own, which it checks for each time it is called: on a CPU that has \
         {them} not, it panics.",
        list(features)
    )
}

/// The statement that checks that the CPU has the `features` past x86-64's own that the code of `kernel` needs, as
/// `is_x86_feature_detected!` finds them, and panics where it has them not, for a kernel that is no `unsafe fn`: the
/// code would fault there. `std` finds them once and keeps what it found, so the check is a few loads.
fn checked(kernel: &str, features: &[String]) -> String {
    let found: Vec<String> = features.iter().map(|n| detected(n)).collect();
    let noun = if let [_] = features { "feature" } else { "features" };
    let message =
        format!("`{kernel}` needs the CPU {noun} {}, past x86-64's own, which this CPU has not got", list(features));
    format!("if !({}) {{ ::core::panic!({message:?}) }}", found.join(" && "))
}

/// Whether the CPU has the feature `name`, as `std` finds it.
fn detected(name: &str) -> String {
    format!("::std::arch::is_x86_feature_detected!({name:?})")
}

/// `docs`, an item's attributes, with `paragraph` at the end of the text before their first heading, as
/// [`section_ends`] says, so that no heading of the user's has it. The paragraph is located at `at`.
fn lead(docs: TokenStream, paragraph: &str, at: Span) -> TokenStream {
    let mut docs = by_line(docs);
    let lead = section_ends(&docs).0;
    let space = " ".repeat(shared_indent(&docs));
    let written = format!("#[doc = \"\"]\n#[doc = {:?}]\n#[doc = \"\"]\n", format!("{space}{paragraph}"));
    docs.splice(lead..lead, respan(parse(&written), at));
    docs.into_iter().collect()
}

/// `f`, an x86 kernel that does not compile, or that gives back a type with a `_` in it, or one
/// that runs on a grid in a crate without `kernite-cpu`, as a function that never runs: of `f`'s
/// signature, or of its launcher's, for one that runs on a grid. One of compile-time arguments has its
/// `instances` as functions too, named as [`naked`] would name them, for kernels that call one to
/// name. Its safety contract says what the kernel's would of `named`, the module's memory. Each
/// instance is under `cfg`, `f`'s own, as `f` is.
///
/// Its body has the `places` of `f`'s code that Rust is told of by a statement, as [`naked`] says.
pub(crate) fn x86_stub(
    f: &Fn,
    instances: usize,
    named: &[String],
    cfg: &TokenStream,
    top: &[TokenTree],
    places: TokenStream,
) -> TokenStream {
    if runs_on_grid(f) {
        return grid_launcher(f, None, (&[], ""), named, cfg, top, places);
    }
    let mut out = stub(f, top, places);
    if !f.generics.is_empty() {
        for k in 0..instances {
            let name = instance_name(&f.name, k);
            out.extend(cfg.clone());
            out.extend(parse(&format!(
                "#[doc(hidden)]\nunsafe extern \"sysv64\" fn {name}() {{ ::core::unreachable!() }}\n"
            )));
        }
    }
    out
}
