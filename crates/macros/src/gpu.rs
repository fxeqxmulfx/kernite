//! What GPU kernels become in Rust: `PTX`, the module they are, and `Kernels`, which loads it
//! on a GPU, with a method to launch each kernel and one to give each static's memory.

use proc_macro::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};

use kernite::lang::{self, Fn, Value};
use kernite::{Compiled, DeviceStatic, Failed, Launcher, Quantity, Requirement, Why};

use crate::cond::Cond;
use crate::rust::{
    self, LEVELS, Written, asks, attrs, body_at, by_line, carried, clashes, depends_on, ending_at, error_under, half,
    host, hygienic, launcher_result, levels, missing, name_after, name_at, never, number_name, number_type, parse,
    pick, pointer, primitive, ptr_type, quiet, refused, section_ends, shared_indent, site, span_of, unnamed,
    visibility, within, written_generics, written_params,
};

/// The crate the Rust of a module of GPU kernels names.
const CUDA: &str = "kernite-cuda";

/// Where the module's path goes in its PTX and in its kernels' names. A macro is not told
/// the module it is in, so `kernite_cuda::__named!` writes `module_path!()` there once Rust
/// knows it, as C++ mangles a namespace's names. It is a NUL, which the PTX holds nowhere else:
/// kernite refuses one in a note, the one place where a kernel's source could put one.
pub(crate) const HOLE: &str = "\0";

/// What a kernel's instance is: its compile-time arguments, none for a kernel that takes none; its index among the
/// names the driver is asked for, as an expression of Rust; and what a launch must hold for it, as the expression of
/// Rust that is a `&[::kernite_cuda::Requirement]`, which is empty for an `unsafe fn`.
struct Launched {
    args: Vec<Value>,
    index: String,
    requires: String,
}

/// A static of the GPU's as kernite compiled it; or why it is none, and what stands for it.
pub(crate) type Laid = Result<Compiled<DeviceStatic>, Failed<DeviceStatic>>;

/// `PTX`, the module the GPU kernels are, and `Kernels`, which loads it on a GPU and has a
/// method to launch each kernel by its name: of each instance, for a kernel of compile-time
/// arguments; one that never runs for a kernel that did not compile, a [`Launcher::Never`], each
/// instance by the index of its name in `symbols`. Each static of `memory` has a method
/// of its name too, which gives its memory on the GPU, or never runs, if it did not compile;
/// and each cooperative kernel has one that says how many blocks its grid has at most, unless
/// a kernel or a static has that name, which is an error where `at` says. A compile-time argument
/// named as a parameter of a launcher or of a `_blocks` method is an error too, at its name. Each
/// is written after the `impl`, as an item of the module. `ptx` is the module's
/// text in parts. Each part, each name in `symbols` and each static of `memory` is there where its
/// condition holds, for Rust puts the module together where it knows which `cfg` holds; the index
/// of a name is its place among those that are there. A crate without `kernite-cuda` has `PTX`
/// empty and a `Kernels` that is [`missing`]'s type, with the error said once, at the module: nothing
/// else is said of the code that loads it or launches a kernel. Both are there when any of the
/// module's GPU items is, `on_gpu` their conditions: a feature that brings `kernite-cuda` and keeps
/// them lets the crate build without the feature.
///
/// Each kernel of `launchers` has its `places`, those of its code that name an item of the module, in the body of its
/// launcher, where the level the kernel sets holds; so has each static of `memory`, those of its type and of what it
/// holds, in the body of its method. In a crate without `kernite-cuda`, which has neither, each has its places in an
/// item of no name with its levels, where its condition holds.
pub(crate) fn gpu(
    launchers: &[(&Fn, &Launcher, TokenStream, Cond)],
    symbols: &[(Cond, &str)],
    memory: &[(&lang::Static, &Laid, TokenStream, Cond)],
    ptx: &[(Cond, &str)],
    top: &[TokenTree],
    at: &dyn std::ops::Fn(lang::Span) -> Span,
    on_gpu: &[Cond],
) -> TokenStream {
    if !depends_on(CUDA) {
        let Some(gate) = Cond::any(on_gpu.iter().cloned()).guard() else { return TokenStream::new() };
        let (kernels, error) = missing(&gate, site(), "a module of GPU kernels", CUDA);
        let mut out = gate.clone();
        out.extend(parse("pub const PTX: &::core::primitive::str = \"\";"));
        out.extend(gate);
        out.extend(parse("pub type Kernels ="));
        out.extend(kernels);
        out.extend(parse(";"));
        out.extend(error);
        // No launcher or method holds the places of a kernel or of a static, so each has them in an item of no name
        // with its levels, where its condition holds.
        let of_kernels = launchers.iter().map(|(f, _, places, cond)| (levels(attrs(f, top), &LEVELS), places, cond));
        let of_statics = memory
            .iter()
            .map(|(s, _, places, cond)| (levels(within(top, &s.attrs).iter().cloned(), &LEVELS), places, cond));
        for (set, places, cond) in of_kernels.chain(of_statics) {
            if !places.is_empty()
                && let Some(guard) = cond.guard()
            {
                out.extend(guard);
                out.extend(set);
                out.extend(unnamed(places.clone()));
            }
        }
        return out;
    }
    // The module's variables: the statics that compiled, in order.
    let variables: Vec<(&Cond, &DeviceStatic)> =
        memory.iter().filter_map(|(_, m, _, c)| m.as_ref().ok().map(|m| (c, &m.code))).collect();
    let mut out = parse(
        "/// The module's GPU kernels, functions and statics that `cfg` keeps, in PTX, for the CUDA\n\
         /// driver to compile for the GPU it finds. Each is named as C++ names it in the\n\
         /// namespaces of the workspace, the crate and the module, with its compile-time\n\
         /// arguments, for the tools that read PTX to show:\n\
         /// `kernite::my_app::gpu::tile<(unsigned long)4>`.\n\
         pub const PTX: &::core::primitive::str =",
    );
    out.extend(named(ptx));
    out.extend(parse(
        ";\n\
         /// The module's GPU kernels that `cfg` keeps, loaded on a GPU: each is launched by the\n\
         /// method of its name, and the memory of each static is the `kernite_cuda::Global` the\n\
         /// method of its name gives.\n\
         pub struct Kernels {\n    module: ::kernite_cuda::Module,\n}\n\
         impl Kernels",
    ));
    // The names the driver finds the kernels and the statics by, those `cfg` keeps.
    let mut load = parse("const NAMES: &[&::core::primitive::str] = &");
    load.extend([listed(symbols.iter().map(|(c, s)| (c, named(&[(Cond::Always, s)]))))]);
    load.extend(parse(
        "; const GLOBALS: &[(&::core::primitive::str, ::core::option::Option<(::core::primitive::usize, \
         ::core::primitive::usize)>)] = &",
    ));
    load.extend([listed(variables.iter().map(|(c, m)| (*c, variable(m))))]);
    load.extend(parse(
        ";\n::core::result::Result::Ok(Kernels {\n\
         module: ::kernite_cuda::Module::load(__kernite_cuda, PTX, NAMES, GLOBALS)?,\n})",
    ));
    let mut methods = parse(
        "/// The kernels, compiled for the given `Cuda`'s GPU by its driver.\n\
         pub fn load(__kernite_cuda: &::kernite_cuda::Cuda) -> ::core::result::Result<Kernels, ::kernite_cuda::Error>",
    );
    methods.extend([TokenTree::Group(Group::new(Delimiter::Brace, load))]);
    // The index of the name of symbol `i` among the names that are there.
    let index = |i: usize| Cond::count(symbols.iter().take(i).map(|(c, _)| c));
    // The errors that follow the `impl`, as items of the module: those of a name that two methods have, and those of
    // a compile-time argument named as a parameter that a method binds for itself.
    let (mut errors, mut clashed) = (TokenStream::new(), TokenStream::new());
    let taken: Vec<&str> =
        launchers.iter().map(|(f, ..)| f.name.as_str()).chain(memory.iter().map(|(s, ..)| s.name.as_str())).collect();
    for (f, how, places, _) in launchers {
        let launched: Option<Vec<Launched>> = match how {
            Launcher::Never => None,
            Launcher::Of(l) => Some(
                l.iter()
                    .map(|l| Launched { args: l.args.clone(), index: index(l.symbol), requires: table(&l.requires) })
                    .collect(),
            ),
        };
        // The methods would be under the kernel's `cfg`, and so are their errors.
        let cfg = carried(attrs(f, top), false);
        let grid = clashes(f, &cfg, &["__kernite_grid"], "the launcher", top);
        methods.extend(launcher(f, launched.as_deref().filter(|_| grid.is_empty()), top, places.clone()));
        clashed.extend(grid);
        let Some(c) = &f.cooperative else { continue };
        let name = blocks_name(f);
        if taken.contains(&name.as_str()) {
            let message = format!(
                "`#[cooperative]` gives `Kernels` a method `{name}`, which says how many blocks a grid of `{}` has \
                 at most, and a kernel or a static of the module is named `{name}` as well",
                f.name
            );
            errors.extend(error_under(&cfg, at(c.span), &message));
            continue;
        }
        let threads = clashes(f, &cfg, &["__kernite_threads", "__kernite_shared"], &format!("`{name}`"), top);
        methods.extend(blocks(f, launched.as_deref().filter(|_| threads.is_empty()), top));
        clashed.extend(threads);
    }
    for (k, (s, laid, places, _)) in memory.iter().enumerate() {
        // Its index among the variables there are, those of the statics that compiled.
        let i = Cond::count(memory.iter().take(k).filter(|(_, m, ..)| m.is_ok()).map(|(.., c)| c));
        methods.extend(accessor(s, laid, i, top, places.clone()));
    }
    out.extend([TokenTree::Group(Group::new(Delimiter::Brace, methods))]);
    out.extend(clashed);
    out.extend(errors);
    out
}

/// The method that gives static `s`'s memory on the GPU, `laid`, by its index `i` among the module's variables, an
/// The method that gives static `s`'s memory on the GPU, `laid`, by its index `i` among the module's variables, an
/// expression, as the `kernite_cuda::Global` of the type of Rust's its elements are read as, or the error
/// `kernite_cuda::Module::global` gives; or one that never runs, for a static that did not compile: of the type its
/// elements are read as, if only what the static holds is wrong, and of any type if not. It has the attributes of the
/// static that [`taken`](rust::taken) says it takes. Its body has the `places` of the static's type and of what it
/// holds that name an item, where the level the static sets holds, as in a static of Rust's, `expect` too. It ends at
/// the static's name, for Rust to tell of the method at the static, as it tells of any item with no doc that a module
/// has: see [`ending_at`].
fn accessor(s: &lang::Static, laid: &Laid, i: String, top: &[TokenTree], places: TokenStream) -> TokenStream {
    // Its name as written, after `static`, where it is but of the macro's span: Rust lints the case
    // of a name the user wrote, and `COUNTS` is the name of a method, not of a static.
    let Some(mut name) = name_after(&s.vis, top).cloned() else { return TokenStream::new() };
    let at = name.span();
    name.set_span(at.resolved_at(site()));
    let mut out = rust::taken(within(top, &s.attrs).iter().cloned()).0;
    out.extend(within(top, &s.vis).iter().cloned());
    out.extend(parse("fn"));
    out.extend([name]);
    // A static that did not compile has no memory of its own, and its method never runs.
    let i = if laid.is_ok() { i } else { "0".to_string() };
    let global = |ty: &str| format!("::core::result::Result<::kernite_cuda::Global<'_, {ty}>, ::kernite_cuda::Error>");
    let signature = match read(laid) {
        Some(m) => format!("(&self) -> {}", global(&primitive(&m.host))),
        None => format!("<T: ::kernite_cuda::Plain>(&self) -> {}", global("T")),
    };
    out.extend(ending_at(parse(&signature), at));
    let mut code = unnamed(places);
    code.extend(parse(&format!("self.module.global({i})")));
    out.extend([body_at(code, at)]);
    out
}

/// The static, `laid`, whose elements the method that gives its memory reads as the type of Rust's they are: itself, or
/// what stands for it if only what it holds is wrong. None for a static that has none: its method is of any type.
fn read(laid: &Laid) -> Option<&DeviceStatic> {
    laid.as_ref().map_or_else(|failed| failed.stub.as_ref(), |m| Some(&m.code))
}

/// What Rust reads for a use of static `item`, `laid`, by a kernel that names it at `span`: the path of its method,
/// `Kernels::COUNTS`, which has the attributes of the static, so Rust tells of the use as it tells of any use of the
/// method, a deprecated one at that place. None where there is nothing to read: a crate without `kernite-cuda` has no
/// `Kernels`, and the method of a static that has no type is of any type, which Rust cannot work out from a path.
pub(crate) fn used(item: &lang::Item, laid: &Laid, top: &[TokenTree], span: Span) -> Option<TokenStream> {
    if !depends_on(CUDA) || read(laid).is_none() {
        return None;
    }
    let mut path = parse("Kernels::");
    path.extend([name_at(item, top, span)?]);
    Some(path)
}

/// The most pieces that `named` gives to a part. Rust stops a constant that takes 2 000 000 steps, and
/// `kernite_cuda::__named!` takes about 80 for each piece of a part, so a part of this many takes a sixth of them.
const PIECES: usize = 4096;

/// The most parts that a constant of `named`'s joins. Rust stops a constant that takes 2 000 000 steps, and
/// `kernite_cuda::__joined!` takes about 80 for each text, so a constant of this many takes about 5 000. A module of
/// more parts has a tree of more levels. For each level, rustc makes one more copy of the text as it works the
/// constants out; the program has one. Few modules have more than 64 parts.
const PARTS: usize = 64;

/// The constant that is the `parts` of a text joined, each under its condition, with the module's
/// path written where each [`HOLE`] is. A part of more than `PIECES` pieces is cut in parts of that
/// many, each but the last with an empty piece at its end, for the hole that follows its last
/// piece. A constant joins `PARTS` of the parts at most, and those constants are joined in a
/// [`tree`], so that no constant takes many steps, however many parts the module has.
fn named(parts: &[(Cond, &str)]) -> TokenStream {
    let mut cuts = vec![];
    for (cond, text) in parts {
        let Some(guard) = cond.guard() else { continue };
        let pieces: Vec<&str> = text.split(HOLE).collect();
        for (i, cut) in pieces.chunks(PIECES).enumerate() {
            let mut written: Vec<String> = cut.iter().map(|piece| format!("{piece:?}")).collect();
            if (i + 1) * PIECES < pieces.len() {
                written.push("\"\"".into());
            }
            cuts.push((guard.clone(), format!("[{}],", written.join(", "))));
        }
    }
    let call = |name: &str, args: TokenStream| {
        let mut out = parse(name);
        out.extend([TokenTree::Group(Group::new(Delimiter::Parenthesis, args))]);
        out
    };
    let group = |cuts: &[(TokenStream, String)]| {
        let mut list = TokenStream::new();
        for (guard, cut) in cuts {
            list.extend(guard.clone());
            list.extend(parse(cut));
        }
        let mut args = parse("::core::module_path!(),");
        args.extend([TokenTree::Group(Group::new(Delimiter::Bracket, list))]);
        call("::kernite_cuda::__named!", args)
    };
    let join = |texts: &[TokenStream]| {
        let mut args = TokenStream::new();
        for text in texts {
            args.extend(text.clone());
            args.extend(parse(","));
        }
        call("::kernite_cuda::__joined!", args)
    };
    tree(&cuts, PARTS, group, join)
}

/// The root of a tree of `fan` children to a node at most, whose leaves are `leaves`, in order: a node over leaves is
/// what `over_leaves` makes of `fan` of them, and a node over nodes what `over_nodes` makes of `fan` nodes, until one
/// node is left. That is the node over `leaves` for `fan` leaves or fewer, and the node over none for none. The `fan`
/// is 2 or more: at 1 each level has as many nodes as the one below it, so the loop never ends, and at 0 `chunks`
/// panics.
fn tree<L, N>(
    leaves: &[L],
    fan: usize,
    over_leaves: impl std::ops::Fn(&[L]) -> N,
    over_nodes: impl std::ops::Fn(&[N]) -> N,
) -> N {
    let mut nodes: Vec<N> = leaves.chunks(fan).map(&over_leaves).collect();
    while nodes.len() > 1 {
        nodes = nodes.chunks(fan).map(&over_nodes).collect();
    }
    nodes.pop().unwrap_or_else(|| over_leaves(&[]))
}

/// What `Module::load` is given of memory `m`: its name, as the constant `named` makes it, and the bytes of memory the
/// module has no room for and their alignment, `Some((bytes, align))`, or `None`.
fn variable(m: &DeviceStatic) -> TokenStream {
    let mut tuple = named(&[(Cond::Always, &m.symbol)]);
    tuple.extend(parse(&match m.outside {
        Some((bytes, align)) => format!(", ::core::option::Option::Some(({bytes}, {align}))"),
        None => ", ::core::option::Option::None".to_string(),
    }));
    TokenTree::Group(Group::new(Delimiter::Parenthesis, tuple)).into()
}

/// `elements` in brackets, each there where its condition holds.
fn listed<'a>(elements: impl Iterator<Item = (&'a Cond, TokenStream)>) -> TokenTree {
    let mut list = TokenStream::new();
    for (cond, element) in elements {
        let Some(guard) = cond.guard() else { continue };
        list.extend(guard);
        list.extend(element);
        list.extend(parse(","));
    }
    TokenTree::Group(Group::new(Delimiter::Bracket, list))
}

/// The method that launches `f` over a grid, each of its instances `launched`: its parameters those of `f`, a number as
/// the number and not the name the kernel writes; and its compile-time arguments those of `f`, which pick the instance.
/// An `unsafe fn` kernel's launcher is an `unsafe fn` and takes a pointer as the address on the GPU it is,
/// `::kernite_cuda::Ptr`; one that is not is safe: it takes the memory a pointer is to, `&impl Memory<T>` for a
/// `*const T` and `&mut impl MemoryMut<T>` for a `*mut T`, and checks on the host what kernite proved of the kernel,
/// which a launch must hold, before it launches. A cooperative kernel is launched cooperatively, every block of its
/// grid at once. The launcher binds `__kernite_grid` for itself, which a parameter of `f` may be named as well; a
/// compile-time argument may not, and `launched` is `None` for the launcher that never runs, as one of a kernel that
/// did not compile. Its result is [`launcher_result`]'s. Its body has the `places` of `f`'s code that name an item,
/// where the level `f` sets holds, as in a function of Rust's, `expect` too.
fn launcher(f: &Fn, launched: Option<&[Launched]>, top: &[TokenTree], places: TokenStream) -> TokenStream {
    let mut docs = by_line(attrs(f, top));
    let (lead, safety) = section_ends(&docs);
    let space = " ".repeat(shared_indent(&docs));
    // The paragraphs of the macros' own come before the docs' first heading, so that no heading of the user's has them,
    // with a blank line after each, as before it, so that the heading is not a line of it.
    let mut written = String::new();
    if f.cooperative.is_some() {
        written += &format!(
            "#[doc = \"\"]\n#[doc = \"{space}Every block of the grid runs at once, as `grid.sync()` needs, so a grid \
             of more blocks than [`{0}`](Self::{0}) says the GPU runs is an error.\"]\n#[doc = \"\"]\n",
            blocks_name(f)
        );
    }
    if !f.unsafe_fn {
        written += &format!(
            "#[doc = \"\"]\n#[doc = \"{space}The launch is checked first, and is an error that says what does not \
             hold, with no kernel run: the grid runs its threads along x alone, fewer than 2^32 of them; the \
             memory it is lent is as long as the kernel's reads and writes need; and it is at a multiple of the \
             bytes the kernel moves at once, where that is more than one number.\"]\n#[doc = \"\"]\n"
        );
    }
    docs.splice(lead..lead, parse(&written));
    // A launcher that is an `unsafe fn` has the macros' `# Safety`, at the end of the docs, where they have none.
    if f.unsafe_fn && safety.is_none() {
        docs.extend(parse(&format!(
            "#[doc = \"\"]\n#[doc = \"{space}# Safety\"]\n#[doc = \"\"]\n\
             #[doc = \"{space}The kernel trusts the pointers it is given: each must be to a buffer or to unified \
             memory of the GPU the kernels are loaded on, as long as the kernel reads and writes through it. From the \
             launch until the kernel is done, the host must hold no slice of memory the kernel writes, and no \
             slice it may write of memory the kernel reads. The host may hold atomics of any memory the kernel \
             reaches, and the kernel then reaches each of its elements by the element's size alone, as a race \
             of two sizes is outside PTX's memory model.\"]",
        )));
    }
    let mut out: TokenStream = docs.into_iter().collect();
    // Clippy says "too many arguments" of a function of more than seven parameters wherever its
    // tokens come from, and the launcher takes `self` and the grid as well: so it allows that, and
    // a crate of kernels may not forbid `clippy::too_many_arguments`.
    out.extend(parse("#[allow(clippy::too_many_arguments)]"));
    // Its visibility, then `fn`, `unsafe` before it for an `unsafe fn`, and its name and generics as written.
    out.extend(visibility(f, top).iter().cloned());
    out.extend(parse(if f.unsafe_fn { "unsafe fn" } else { "fn" }));
    out.extend(top.get(f.head.end + 1..f.params_at).unwrap_or_default().iter().cloned());
    let mut params = hygienic("&self, $__kernite_grid: ::kernite_cuda::Grid, ", launched.is_some());
    // What the body writes of the parameters: the memory lent for each pointer of a safe kernel, the parameters' names,
    // the number each is, or how many elements the memory has, where that memory is, and the arguments the driver is
    // given.
    let (mut lends, mut names, mut values, mut addresses, mut args) = (String::new(), vec![], vec![], vec![], vec![]);
    for (j, Written { head, name, ty }) in written_params(f, top).into_iter().enumerate() {
        params.extend(head);
        names.push(format!("{:?}", lang::unraw(&name.to_string())));
        match pointer(&ty) {
            Some((_, to)) if f.unsafe_fn => {
                // Its address, by a cast. A call of `arg` is generic over the type of the pointer, so Rust
                // would say an error in the type it points to again, at the call.
                args.push(format!("(&raw const {name}) as *const ::core::ffi::c_void"));
                values.push("0".to_string());
                addresses.push("0".to_string());
                params.extend(ptr_type(&ty, to));
            }
            Some((kind, to)) => {
                // The memory it is lent, for as long as the launch takes: its address and its elements.
                let as_mut = kind == "mut";
                let borrow = if as_mut { "&*" } else { "" };
                lends += &format!(
                    "let ($__kernite_p{j}, $__kernite_n{j}) = \
                     ::kernite_cuda::Memory::lend({borrow}{name}, &self.module)?; "
                );
                args.push(format!("::kernite_cuda::arg(&$__kernite_p{j})"));
                values.push(format!("$__kernite_n{j} as ::core::primitive::i128"));
                addresses.push(format!("$__kernite_p{j}.addr()"));
                params.extend(parse(if as_mut {
                    "&mut impl ::kernite_cuda::MemoryMut<"
                } else {
                    "&impl ::kernite_cuda::Memory<"
                }));
                params.extend(host(to));
                params.extend(parse(",>"));
            }
            None => {
                args.push(format!("::kernite_cuda::arg(&{name})"));
                // A number a condition may be over; a float is none.
                let integer = number_name(&ty).is_some_and(|n| !n.starts_with('f'));
                values.push(if integer { format!("{name} as ::core::primitive::i128") } else { "0".to_string() });
                addresses.push("0".to_string());
                params.extend(number_type(&ty).or_else(|| half(&ty)).unwrap_or_else(|| refused(&ty)));
            }
        }
        params.extend(parse(","));
    }
    out.extend([TokenTree::Group(Group::new(Delimiter::Parenthesis, params))]);
    out.extend(parse("->"));
    out.extend(launcher_result(f, top, parse("::core::result::Result<(), ::kernite_cuda::Error>")));
    let how = if f.cooperative.is_some() { "launch_cooperative" } else { "launch" };
    let never = format!("{}::core::unreachable!()", never(f, top));
    let mut checks = asks(f, top, host);
    checks.extend(unnamed(places));
    out.extend(body(f, launched, top, checks, &never, |index, requires| {
        let launch = format!("unsafe {{ self.module.{how}({index}, $__kernite_grid, &[{}]) }}", args.join(", "));
        if f.unsafe_fn {
            return launch;
        }
        format!(
            "{lends}::kernite_cuda::holds(&$__kernite_grid, {:?}, &[{}], &[{}], &[{}], {requires})?; {launch}",
            f.name,
            names.join(", "),
            values.join(", "),
            addresses.join(", ")
        )
    }));
    out
}

/// The method that says how many blocks a grid of `f`, a cooperative kernel, has at most, for each
/// of its instances `launched`: as many as the GPU runs at once, of so many threads and so much of
/// the launch's shared memory. It keeps what `f` says of whether it is there, and nothing else:
/// `cfg`, `deprecated` and `doc(hidden)`, each alone or in a `cfg_attr(..)`. It has docs of its
/// own, not those of `f`. The launcher alone keeps what `f` says of lints, of its code or of its
/// symbol, as `allow`, `target_feature` and `export_name` do. The method's name and generics are
/// where `f` has its own, but of the macro's span: Rust lints neither, and says a lint of a
/// compile-time argument once, at the launcher. The method binds `__kernite_threads` and `__kernite_shared` for itself,
/// which a compile-time argument of `f` may not be named, and `launched` is `None` for the method that never runs, as
/// one of a kernel that did not compile.
fn blocks(f: &Fn, launched: Option<&[Launched]>, top: &[TokenTree]) -> TokenStream {
    let mut out = parse(&format!(
        "/// How many blocks a grid of [`{0}`](Self::{0}) has at most, given the threads of each block\n\
         /// and the bytes of the launch's shared memory: as many as the GPU runs at once, for it runs\n\
         /// them all together.",
        f.name
    ));
    out.extend(carried(attrs(f, top), true));
    // Its visibility, then `fn`, its name and the generics of `f`: the name and the generics
    // where `f` has its own, for an error or a reader to find, but of the macro's span.
    out.extend(visibility(f, top).iter().cloned());
    out.extend(parse("fn"));
    let name = span_of(name_after(&f.head, top)).resolved_at(site());
    out.extend([TokenTree::Ident(Ident::new(&blocks_name(f), name))]);
    out.extend(quiet(written_generics(f, top)));
    out.extend(hygienic(
        "(&self, $__kernite_threads: ::core::primitive::u32, $__kernite_shared: ::core::primitive::u32) \
         -> ::core::result::Result<::core::primitive::u32, ::kernite_cuda::Error>",
        launched.is_some(),
    ));
    out.extend(body(f, launched, top, TokenStream::new(), "::core::unreachable!()", |index, _| {
        format!("self.module.resident({index}, $__kernite_threads, $__kernite_shared)")
    }));
    out
}

/// The name of the method that says how many blocks a grid of `f` has at most.
fn blocks_name(f: &Fn) -> String {
    format!("{}_blocks", f.name)
}

/// The body of a method of `f`, which does `then` with the index of the instance among `launched` its compile-time
/// arguments pick, and what a launch of it must hold, each as an expression; or `never`, for a kernel that did not
/// compile. The `checks` come first.
fn body(
    f: &Fn,
    launched: Option<&[Launched]>,
    top: &[TokenTree],
    mut checks: TokenStream,
    never: &str,
    then: impl std::ops::Fn(&str, &str) -> String,
) -> TokenStream {
    let body = match launched {
        Some([one]) if one.args.is_empty() => then(&one.index, &one.requires),
        Some(instances) => {
            let by = |of: fn(&Launched) -> &String| {
                let arms: Vec<(Vec<Value>, String)> =
                    instances.iter().map(|l| (l.args.clone(), of(l).clone())).collect();
                pick(f, &arms, top)
            };
            then(&by(|l| &l.index), &by(|l| &l.requires))
        }
        None => never.to_string(),
    };
    checks.extend(hygienic(&body, launched.is_some()));
    [TokenTree::Group(Group::new(Delimiter::Brace, checks))].into_iter().collect()
}

/// What a launch must hold, `requires`, as the expression of Rust that is the `&[::kernite_cuda::Requirement]` the
/// launcher checks; each a sum of terms, which are a factor and the quantities multiplied by it.
fn table(requires: &[Requirement]) -> String {
    if requires.is_empty() {
        return "&[]".to_string();
    }
    let quantity = |q: &Quantity| match q {
        Quantity::Threads => "::kernite_cuda::Quantity::Threads".to_string(),
        Quantity::Blocks => "::kernite_cuda::Quantity::Blocks".to_string(),
        Quantity::Param(i) => format!("::kernite_cuda::Quantity::Param({i})"),
        Quantity::Len(i) => format!("::kernite_cuda::Quantity::Len({i})"),
        Quantity::Shared => "::kernite_cuda::Quantity::Shared".to_string(),
    };
    let written: Vec<String> = requires
        .iter()
        .map(|r| {
            let terms: Vec<String> = r
                .terms
                .iter()
                .map(|(factor, quantities)| {
                    let each: Vec<String> = quantities.iter().map(quantity).collect();
                    format!("({factor}, &[{}])", each.join(", "))
                })
                .collect();
            let why = match r.why {
                Why::Fits => "Fits".to_string(),
                Why::Inside(i) => format!("Inside({i})"),
                Why::Apart(i) => format!("Apart({i})"),
                Why::Aligned(i, bytes) => format!("Aligned({i}, {bytes})"),
                Why::SharedInside => "SharedInside".to_string(),
            };
            format!("::kernite_cuda::Requirement {{ terms: &[{}], why: ::kernite_cuda::Why::{why} }}", terms.join(", "))
        })
        .collect();
    format!("{{ const __REQUIRES: &[::kernite_cuda::Requirement] = &[{}]; __REQUIRES }}", written.join(", "))
}

#[cfg(test)]
mod tests {
    use super::tree;

    /// What `tree` makes of leaves `0` to `n - 1`, written: `[0 1]` is a node over leaves, `(a b)` one over nodes.
    fn drawn(n: usize, fan: usize) -> String {
        let leaves: Vec<usize> = (0..n).collect();
        let over_leaves = |leaves: &[usize]| {
            let numbers: Vec<String> = leaves.iter().map(usize::to_string).collect();
            format!("[{}]", numbers.join(" "))
        };
        tree(&leaves, fan, over_leaves, |nodes| format!("({})", nodes.join(" ")))
    }

    #[test]
    fn leaves_of_one_node_are_the_node_and_more_are_joined_by_nodes_of_nodes() {
        // Three to a node: no leaves, a node's worth, one more than it, and again a node's nodes' worth and one more.
        assert_eq!(drawn(0, 3), "[]");
        assert_eq!(drawn(1, 3), "[0]");
        assert_eq!(drawn(3, 3), "[0 1 2]");
        assert_eq!(drawn(4, 3), "([0 1 2] [3])");
        assert_eq!(drawn(9, 3), "([0 1 2] [3 4 5] [6 7 8])");
        assert_eq!(drawn(10, 3), "(([0 1 2] [3 4 5] [6 7 8]) ([9]))");
    }

    /// A tree, from what `tree` is given to make one.
    #[derive(Clone, Debug)]
    enum Node {
        Leaves(Vec<usize>),
        Nodes(Vec<Node>),
    }

    /// The leaves of `node` in order, where the deepest are, and the most children any node has; the depth is where
    /// `node` is, and each leaf is where `depth` says.
    fn walked(node: &Node, depth: usize, leaves: &mut Vec<usize>, depths: &mut Vec<usize>, most: &mut usize) {
        match node {
            Node::Leaves(of) => {
                leaves.extend(of);
                depths.push(depth);
                *most = (*most).max(of.len());
            }
            Node::Nodes(of) => {
                *most = (*most).max(of.len());
                for node in of {
                    walked(node, depth + 1, leaves, depths, most);
                }
            }
        }
    }

    #[test]
    fn each_leaf_is_once_in_order_at_one_depth_under_nodes_of_no_more_than_fan_children() {
        for fan in 2..=5 {
            for n in 0..=400 {
                let leaves: Vec<usize> = (0..n).collect();
                let root =
                    tree(&leaves, fan, |leaves| Node::Leaves(leaves.to_vec()), |nodes| Node::Nodes(nodes.to_vec()));
                let (mut walked_leaves, mut depths, mut most) = (vec![], vec![], 0);
                walked(&root, 0, &mut walked_leaves, &mut depths, &mut most);
                assert_eq!(walked_leaves, leaves, "{n} leaves, {fan} to a node");
                assert!(most <= fan, "{n} leaves, {fan} to a node: a node has {most}");
                // The nodes over leaves are `n / fan` rounded up, and each level above has a `fan`th of the one below,
                // rounded up, until one is left: the fewest levels that `fan` to a node reach one node from.
                let (mut nodes, mut levels) = (n.div_ceil(fan).max(1), 0);
                while nodes > 1 {
                    (nodes, levels) = (nodes.div_ceil(fan), levels + 1);
                }
                assert!(depths.iter().all(|&depth| depth == levels), "{n} leaves, {fan} to a node: {depths:?}");
            }
        }
    }
}
