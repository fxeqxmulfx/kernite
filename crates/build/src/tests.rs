//! What kernite-build decides of a module's items, and what its use cases do, on modules the
//! language parses: the use cases on [`Echo`], a fake machine. Each kernel in them compiles, for
//! its machine, but those written to fail.

use std::cell::RefCell;
use std::collections::BTreeMap;

use kernite_lang::{Error, Fault, Fn, Guard, IntTy, Memory, Mention, Operand, Span, Target, Value, parse};

use crate::{
    Abi, Absent, Assembly, Backend, Call, Called, ConstItem, Device, DeviceOut, DeviceStatic, Done, Given, HostStatic,
    ItemOut, Kept, Launch, Launcher, ModuleOut, Naked, Native, NativeOut, Owner, Quantity, Refusal, Requirement,
    StaticError, Unfinished, When, Why, abi, all, compile, consts, cooperative, function, instance, module, one, owner,
    prepare, statics, taken, texts,
};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// An ABI is one kernite compiles for, by the name Rust writes it as, or none. Of them, the process
/// runs `extern "sysv64"` alone.
#[test]
fn an_abi_is_one_kernite_compiles_for() -> Result {
    let named = [("sysv64", Abi::Sysv64), ("ptx-kernel", Abi::PtxKernel), ("ptx-func", Abi::PtxFunc)];
    for (name, want) in named {
        assert_eq!(Abi::of(name), Some(want), "{name}");
    }
    for name in ["C", "Rust", "win64", "system", "ptx"] {
        assert_eq!(Abi::of(name), None, "{name}");
    }
    let native: Vec<Abi> = named.iter().map(|&(_, abi)| abi).filter(|abi| abi.native()).collect();
    assert_eq!(native, [Abi::Sysv64]);
    let src = "unsafe extern \"sysv64\" fn k(x: u64) -> u64 { ret(x); }\n\
               unsafe extern \"ptx-kernel\" fn g(x: *mut u32) { st.global.u32([x], 1); }\n\
               extern \"C\" fn c() {}\n\
               fn h() {}";
    let module = parse(src)?;
    let of = |name| -> Result<_> { Ok(abi(function(&module, name).ok_or("function gave None")?)) };
    assert_eq!([of("k")?, of("g")?, of("c")?, of("h")?], [Some(Abi::Sysv64), Some(Abi::PtxKernel), None, None]);
    Ok(())
}

/// The statics of a module whose kernels are x86's are the process's; those of a module of PTX
/// kernels, or of none, the GPU's. A module of both kinds of kernel and a static is two modules,
/// which its first static says.
#[test]
fn a_module_of_x86_kernels_owns_its_statics() -> Result {
    let x86 = "unsafe extern \"sysv64\" fn k(x: u64) -> u64 { ret(x); }";
    let gpu = "unsafe extern \"ptx-kernel\" fn g(x: *mut u32) { st.global.u32([x], 1); }";
    let (s, t) = ("static S: global<u32>;", "static T: constant<u32> = 1;");
    let whose = |items: &[&str]| -> Result<_> {
        let src = items.join("\n");
        Ok(owner(&parse(&src)?).map_err(|e| e.at(&src)))
    };
    assert_eq!(whose(&[x86, s, t])?, Ok(Owner::Process));
    assert_eq!(whose(&[gpu, s])?, Ok(Owner::Gpu));
    assert_eq!(whose(&[s])?, Ok(Owner::Gpu));
    // Both kinds, and no static for the x86 kernels to miss.
    assert_eq!(whose(&[x86, gpu])?, Ok(Owner::Gpu));
    let two = "a static is memory of the module's kernels: the GPU's, for PTX kernels, or the process's, for x86 \
               ones; and this module has both, so it is two modules, one of each kind of kernel and the statics they \
               name";
    assert_eq!(whose(&[x86, t, gpu, s])?, Err(format!("2:8: {two}")));
    Ok(())
}

/// `#[cooperative]` goes on a GPU kernel alone: an x86 kernel, a helper, or a function the kernels
/// call, that says it is refused where it says so. A function of an ABI kernite knows nothing of is
/// no kernel, whatever it says, and one that says nothing is not cooperative.
#[test]
fn a_cooperative_helper_is_refused() -> Result {
    let src = "#[cooperative] unsafe extern \"ptx-kernel\" fn k() { grid.sync(); }\n\
               #[cooperative] unsafe extern \"sysv64\" fn x() { bar.sync(0); ret(); }\n\
               #[cooperative] fn h() {}\n\
               #[cooperative] extern \"ptx-func\" fn f() {}\n\
               #[cooperative] extern \"C\" fn c() {}\n\
               unsafe extern \"ptx-kernel\" fn g(x: *mut u32) { st.global.u32([x], 1); }";
    let module = parse(src)?;
    let said = |name| -> Result<_> {
        Ok(cooperative(function(&module, name).ok_or("function gave None")?).map_err(|e| e.at(src)))
    };
    let not = "`#[cooperative]` goes on a GPU kernel whose blocks wait for each other, `extern \"ptx-kernel\"`";
    assert_eq!(said("k")?, Ok(true));
    let x86 = "`#[cooperative]` is a GPU kernel's: the threads of an x86 kernel's block wait for each other at \
               `bar.sync(0)`, so a kernel whose threads all wait says no attribute, and runs on a grid of one block, \
               `Grid::new(1, threads)`";
    assert_eq!(said("x")?, Err(format!("2:3: {x86}")));
    assert_eq!(said("h")?, Err(format!("3:3: {not}; `h` is a helper, inlined where it is called")));
    let called = "a function the kernels call, which runs as the kernel that calls it is launched";
    assert_eq!(said("f")?, Err(format!("4:3: {not}; `f` is {called}")));
    assert_eq!(said("c")?, Ok(false));
    assert_eq!(said("g")?, Ok(false));
    Ok(())
}

/// A name names a function that takes no compile-time arguments, or an instance of one, as
/// `tile::<4>` names `tile` for 4, the second it lists. A name of no function, or of no instance
/// its function has, names none.
#[test]
fn an_instance_is_found_by_its_name() -> Result {
    let tile =
        "#[instances(2, 4)] unsafe extern \"sysv64\" fn tile<const N: u64>(x: u64) -> u64 { add(x, N); ret(x); }";
    let src = format!("{tile}\nunsafe extern \"sysv64\" fn k(x: u64) -> u64 {{ ret(x); }}");
    let module = parse(&src)?;
    let found = |name| -> Result<_> { Ok(instance(&module, name)?.map(|(f, args, at)| (f.name.as_str(), args, at))) };
    assert_eq!(found("tile::<2>")?, Some(("tile", vec![Value::Int(2, Some(IntTy::U64))], 0)));
    assert_eq!(found("tile::<4>")?, Some(("tile", vec![Value::Int(4, Some(IntTy::U64))], 1)));
    assert_eq!(found("k")?, Some(("k", vec![], 0)));
    for none in ["tile::<3>", "tile", "k::<4>", "j"] {
        assert_eq!(found(none)?, None, "{none}");
    }
    Ok(())
}

/// A machine whose code is the text of what it was told, a line for each thing, in order: a
/// fake, which does the work with simpler rules than a machine's, and asserts nothing.
struct Echo;

/// A static as Echo lays it out: its name, and what its `global<..>` holds.
#[derive(Clone, Debug, PartialEq)]
struct Laid {
    name: String,
    held: String,
}

/// What Echo lays out as `name`, holding `held`.
fn laid(name: &str, held: &str) -> Laid {
    Laid { name: name.into(), held: held.into() }
}

/// The characters of what its statics hold that Echo has room for.
const ROOM: usize = 20;

/// What kernite says of a function of ABI `C`, which it compiles nothing for, at the ABI.
const ABI_C: &str = "kernite compiles `extern \"sysv64\"` kernels, for x86-64, and `extern \"ptx-kernel\"` ones, for \
                     NVIDIA GPUs, with the `extern \"ptx-func\"` functions they call; `extern \"C\"` is none of these";

/// Where each of `mentions` is in `src`, as `line:column: name`.
fn placed(src: &str, mentions: &[Mention]) -> Vec<String> {
    mentions.iter().map(|m| Error { span: m.span, message: m.name.clone() }.at(src)).collect()
}

/// A kernel as Echo writes it, and its code: its name, a line for each thing it was told, and
/// its variables, by name, with where each is declared, as `declared_at` tells it. A variable
/// is its place among them. Beside them, the statics it was told of, and the functions its body
/// names, those it may reach at an address, and the statics it names, each once, in the order
/// first named.
#[derive(Clone)]
struct Told {
    name: String,
    lines: Vec<String>,
    vars: Vec<String>,
    declared: Vec<(usize, Span)>,
    memory: Vec<String>,
    funcs: Vec<String>,
    reach: Vec<String>,
    statics: Vec<String>,
    /// Whether the kernel is no `unsafe fn`.
    safe: bool,
}

/// What Echo says the certificate of a kernel that is no `unsafe fn` is.
const CERTIFICATE: &str = "a certificate";

/// The certificate a launch of such a kernel holds.
fn certified() -> Option<String> {
    Some(CERTIFICATE.into())
}

thread_local! {
    /// The name of each kernel Echo was told to write on this thread, in order.
    static MADE: RefCell<Vec<String>> = const { RefCell::new(vec![]) };
}

impl Backend for Echo {
    type Kernel = Told;
    type Static = Laid;
    type Callee = Abi;
    type Code = Told;

    /// Refuses a name that starts with `taken`, a type that is not `global<..>`, and a value
    /// of 13. A static named `after` holds the names of the statics laid out before it, `A,B`.
    fn lay_out(&self, name: &str, memory: &Memory, before: &[Laid]) -> Result<Laid, StaticError> {
        if name.starts_with("taken") {
            return Err(StaticError::Name(format!("`{name}` is taken")));
        }
        let held = memory.ty.strip_prefix("global<").and_then(|ty| ty.strip_suffix('>'));
        let Some(held) = held else {
            return Err(StaticError::Type(format!("Echo lays out `global<..>` alone, not `{}`", memory.ty)));
        };
        if let Some(Value::Int(13, _)) = memory.value {
            return Err(StaticError::Value("Echo holds no 13".into()));
        }
        match name {
            "after" => Ok(laid(name, &before.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(","))),
            _ => Ok(laid(name, held)),
        }
    }

    /// Has room for [`ROOM`] characters of what its statics hold: one that would make more has
    /// none, and takes none.
    fn room(&self, statics: &[Laid]) -> Vec<Option<String>> {
        let mut taken = 0;
        statics
            .iter()
            .map(|s| {
                let all = taken + s.held.len();
                if all > ROOM {
                    return Some(format!("this makes {all} characters, and Echo has room for {ROOM}"));
                }
                taken = all;
                None
            })
            .collect()
    }

    /// Its kernels call each function of an ABI kernite compiles for, as that ABI.
    fn callee(&self, g: &Fn, _: &[String]) -> Option<Abi> {
        abi(g)
    }

    fn kernel(
        &self,
        f: &Fn,
        name: &str,
        args: &[Value],
        cooperative: bool,
        statics: &[Laid],
        callees: &[Called<Abi>],
    ) -> Told {
        MADE.with_borrow_mut(|made| made.push(name.into()));
        let listed = |args: &[Value]| args.iter().map(Value::to_string).collect::<Vec<_>>().join(", ");
        let mut lines = vec![format!("new {name}: {} [{}]", f.name, listed(args))];
        if cooperative {
            lines.push("cooperative".into());
        }
        lines.extend(statics.iter().map(|s| format!("memory {}", s.name)));
        for c in callees {
            lines.push(format!("callee {}: {} [{}] {:?}", c.name, c.function, listed(&c.args), c.callee));
        }
        let memory = statics.iter().map(|s| s.name.clone()).collect();
        Told {
            name: name.into(),
            lines,
            vars: vec![],
            declared: vec![],
            memory,
            funcs: vec![],
            reach: vec![],
            statics: vec![],
            safe: !f.unsafe_fn,
        }
    }

    /// Documents each instruction whose name starts with `doc.`, as Echo's.
    fn doc(&self, name: &str) -> Option<String> {
        name.strip_prefix("doc.").map(|word| format!("Echo's doc of {word}"))
    }

    /// The functions its body names, and those it may reach at an address.
    fn calls(&self, kernel: &Told) -> Vec<String> {
        kernel.funcs.iter().chain(&kernel.reach).cloned().collect()
    }

    /// Writes a line `done` with the names of the functions whose code it was given, in order, if it was given any.
    /// Fails for a variable named `fail_v`, which it blames, or one named `fail`, blaming none.
    fn finish(&self, mut kernel: Told, done: &[Done<Told>]) -> Result<Told, Unfinished> {
        let names: Vec<_> =
            done.iter().filter(|(_, compiled)| compiled.is_ok()).map(|(name, _)| name.as_str()).collect();
        if !names.is_empty() {
            kernel.lines.push(format!("done {}", names.join(", ")));
        }
        for (i, var) in kernel.vars.iter().enumerate() {
            let blamed = match var.as_str() {
                "fail_v" => Some(i),
                "fail" => None,
                _ => continue,
            };
            return Err(Unfinished::blaming(blamed, &kernel.declared, format!("`{var}` fails")));
        }
        Ok(kernel)
    }

    /// A kernel that is no `unsafe fn` has a certificate.
    fn certificate<'a>(&self, code: &'a Told) -> Option<&'a str> {
        code.safe.then_some(CERTIFICATE)
    }
}

impl Device for Echo {
    /// The statics, a line each, then the lines of each code, each line where its static or code
    /// is kept. No code kept is no module.
    fn module(&self, code: &[Told], statics: &[Laid]) -> Assembly {
        let line = |kept: Kept, line: &str| (When::Kept(kept), format!("{line}\n"));
        let mut parts: Vec<_> =
            statics.iter().enumerate().map(|(j, s)| line(Kept::Static(j), &format!("static {}", s.name))).collect();
        for (i, c) in code.iter().enumerate() {
            parts.extend(c.lines.iter().map(|l| line(Kept::Code(i), l)));
        }
        let kept = Vec::from_fn(code.len(), |i| When::Kept(Kept::Code(i)));
        Assembly {
            parts,
            refusals: vec![Refusal {
                when: When::Not(Box::new(When::Any(kept))),
                at: None,
                why: "nothing to load".into(),
            }],
        }
    }

    fn symbol(&self, code: &Told) -> String {
        code.name.clone()
    }

    /// A kernel that is no `unsafe fn` requires a grid of a block or more.
    fn requires(&self, code: &Told) -> Vec<Requirement> {
        match code.safe {
            true => {
                vec![Requirement { sums: vec![vec![(1, vec![Quantity::Blocks(0)]), (-1, vec![])]], why: Why::Fits }]
            }
            false => vec![],
        }
    }

    fn device_static(&self, s: &Laid) -> DeviceStatic {
        DeviceStatic { symbol: s.name.clone(), ty: format!("global<{}>", s.held), host: s.held.clone(), outside: None }
    }
}

/// Echo with docs of its own, to tell the two machines of a module apart: it documents each instruction whose name
/// starts with `doc.`, as Loud's.
struct Loud;

impl Backend for Loud {
    type Kernel = Told;
    type Static = Laid;
    type Callee = Abi;
    type Code = Told;

    fn lay_out(&self, name: &str, memory: &Memory, before: &[Laid]) -> Result<Laid, StaticError> {
        Echo.lay_out(name, memory, before)
    }

    fn callee(&self, g: &Fn, params: &[String]) -> Option<Abi> {
        Echo.callee(g, params)
    }

    fn kernel(
        &self,
        f: &Fn,
        name: &str,
        args: &[Value],
        cooperative: bool,
        statics: &[Laid],
        callees: &[Called<Abi>],
    ) -> Told {
        Echo.kernel(f, name, args, cooperative, statics, callees)
    }

    fn doc(&self, name: &str) -> Option<String> {
        name.strip_prefix("doc.").map(|word| format!("Loud's doc of {word}"))
    }

    fn finish(&self, kernel: Told, done: &[Done<Told>]) -> Result<Told, Unfinished> {
        Echo.finish(kernel, done)
    }
}

impl Device for Loud {
    fn module(&self, code: &[Told], statics: &[Laid]) -> Assembly {
        Echo.module(code, statics)
    }

    fn symbol(&self, code: &Told) -> String {
        Echo.symbol(code)
    }

    fn requires(&self, code: &Told) -> Vec<Requirement> {
        Echo.requires(code)
    }

    fn device_static(&self, s: &Laid) -> DeviceStatic {
        Echo.device_static(s)
    }
}

impl Native for Echo {
    /// The lines, and the listing they make, the functions the body names and may reach at an
    /// address, and the statics it names. It needs no feature, and reads no constant from
    /// memory.
    fn naked(&self, code: &Told) -> Naked {
        Naked {
            code: code.lines.clone(),
            text: code.lines.join("\n"),
            needs: vec![],
            consts: vec![],
            funcs: code.funcs.clone(),
            reach: code.reach.clone(),
            statics: code.statics.clone(),
            aligned: vec![],
            requires: vec![],
            block: None,
            certificate: code.safe.then(|| CERTIFICATE.into()),
        }
    }

    /// What the static holds, as one element of no bytes: Echo makes no memory.
    fn host_static(&self, s: &Laid) -> HostStatic {
        HostStatic { elem: s.held.clone(), size: 0, len: 1, align: 1, far: false, init: vec![] }
    }
}

impl Told {
    /// Variable `name`, declared by `line`.
    fn declare(&mut self, line: String, name: &str) -> usize {
        self.lines.push(line);
        self.vars.push(name.into());
        self.vars.len() - 1
    }
}

/// Echo's kernel writes each instruction by its name and its operands, and a view of a variable
/// is the variable. It takes each static it was told of as a variable of its name.
impl Target for Told {
    type Var = usize;

    fn param(&mut self, name: &str, ty: &str) -> Result<usize, String> {
        Ok(self.declare(format!("param {name} {ty}"), name))
    }

    fn result(&mut self, ty: &str) -> Result<(), String> {
        self.lines.push(format!("result {ty}"));
        Ok(())
    }

    fn var(&mut self, name: &str, ty: &str) -> Result<usize, String> {
        Ok(self.declare(format!("var {name} {ty}"), name))
    }

    fn global(&mut self, name: &str) -> Result<usize, String> {
        if !self.memory.iter().any(|m| m == name) {
            return Err(format!("`{name}` does not compile, so no kernel names it"));
        }
        self.statics.push(name.into());
        Ok(self.declare(format!("global {name}"), name))
    }

    fn view(&mut self, var: usize, _: &str) -> Result<usize, String> {
        Ok(var)
    }

    fn label(&mut self, label: u32) {
        self.lines.push(format!("label {label}"));
    }

    fn note(&mut self, text: &str) {
        self.lines.push(format!("note {text}"));
    }

    fn inst(&mut self, name: &str, args: &[Operand<usize>], _: Option<Guard<usize>>) -> Result<(), Fault> {
        for a in args {
            if let Operand::Func(f) | Operand::Code(f) = a
                && !self.funcs.contains(f)
            {
                self.funcs.push(f.clone());
            }
        }
        // The functions taken together last: a call at an address may reach each.
        if let Some(Operand::Vector(fs)) = args.last() {
            for f in fs {
                if let Operand::Func(f) = f
                    && !self.reach.contains(f)
                {
                    self.reach.push(f.clone());
                }
            }
        }
        let args: Vec<String> = args
            .iter()
            .map(|a| match a {
                Operand::Var(v) => self.vars[*v].clone(),
                Operand::Int(n) => n.to_string(),
                a => format!("{a:?}"),
            })
            .collect();
        self.lines.push(format!("inst {name} {}", args.join(" ")));
        Ok(())
    }

    fn end(&mut self) -> Result<(), String> {
        self.lines.push("end".into());
        Ok(())
    }

    fn declared_at(&mut self, var: usize, at: Span) {
        self.declared.push((var, at));
    }
}

/// Each static is laid out by the machine, one by one: Echo refuses the second, and the others
/// are laid out all the same. Each has where it named the module's items.
#[test]
fn each_static_is_laid_out_alone() -> Result {
    let src = "const N: usize = 4;\n\
               static A: global<[u32; N]>;\n\
               static B: global<u32> = 13;\n\
               static C: global<u32>;\n\
               static D: global<u32>;";
    let laid_out: Vec<_> = statics(&parse(src)?, &Echo)
        .into_iter()
        .map(|s| s.map(|s| (s.code, placed(src, &s.mentions))).map_err(|e| e.at(src)))
        .collect();
    assert_eq!(
        laid_out,
        [
            Ok((laid("A", "[u32; 4]"), vec!["2:24: N".to_string()])),
            Err("3:25: Echo holds no 13".into()),
            Ok((laid("C", "u32"), vec![])),
            Ok((laid("D", "u32"), vec![])),
        ]
    );
    Ok(())
}

/// A static the machine has no room for beside those before it that it has is none, placed at
/// its type, where it can be mended, and takes none: `C` makes more than Echo has room for, so
/// `D` is the one that fits, and `E` is not. A static that is not laid out, `F`, takes none
/// either, and its own error is said. `prepare` counts no room, for the statics a module keeps
/// are not for it to say: it has `C` and `E` laid out.
#[test]
fn a_static_with_no_room_beside_those_before_it_is_refused_at_its_type() -> Result {
    let src = "static A: global<[u32; 4]>;\n\
               static F: global<u32> = 13;\n\
               static B: global<[u32; 4]>;\n\
               static C: global<[u32; 4]>;\n\
               static D: global<u32>;\n\
               static E: global<u32>;";
    let module = parse(src)?;
    let refused: Vec<_> =
        statics(&module, &Echo).into_iter().map(|s| s.map(|s| s.code.name).map_err(|e| e.at(src))).collect();
    let full = |all: usize| format!("this makes {all} characters, and Echo has room for {ROOM}");
    assert_eq!(
        refused,
        [
            Ok("A".to_string()),
            Err("2:25: Echo holds no 13".into()),
            Ok("B".to_string()),
            Err(format!("4:11: {}", full(24))),
            Ok("D".to_string()),
            Err(format!("6:11: {}", full(22))),
        ]
    );
    let prepared = prepare(&module, &Echo);
    let all = [laid("A", "[u32; 4]"), laid("B", "[u32; 4]"), laid("C", "[u32; 4]"), laid("D", "u32"), laid("E", "u32")];
    assert_eq!(prepared.made, all);
    Ok(())
}

/// A static is laid out beside the statics before it that were laid out, in the module's order: not beside one the
/// machine refused, at its name or what it holds, nor one the language refused.
#[test]
fn a_static_is_laid_out_beside_the_statics_before_it_that_were_laid_out() -> Result {
    let src = "static A: global<u32>;\n\
               static taken_x: global<u32>;\n\
               static Z: global<u32> = 13;\n\
               static W: global<[u32; M]>;\n\
               static B: global<u32>;\n\
               static after: global<u32>;";
    let prepared = prepare(&parse(src)?, &Echo);
    assert_eq!(prepared.made, [laid("A", "u32"), laid("B", "u32"), laid("after", "A,B")]);
    Ok(())
}

/// Statics take their bytes together, each with the padding its alignment may need, one byte less than it, and a sum
/// past what a number holds stops at the most, which the machines that count so then refuse.
#[test]
fn statics_take_their_bytes_and_the_padding_of_their_alignments_together() {
    assert_eq!(taken([]), 0);
    assert_eq!(taken([(16, 1)]), 16);
    assert_eq!(taken([(16, 8)]), 16 + 7);
    assert_eq!(taken([(16, 8), (3, 4096), (1, 1)]), 16 + 7 + 3 + 4095 + 1);
    assert_eq!(taken([(u64::MAX, 1), (1, 1)]), u64::MAX);
    assert_eq!(taken([(u64::MAX - 3, 8)]), u64::MAX);
}

/// What Echo refuses of a static is placed where it can be mended: at its name, its type or
/// what it holds, as Echo says. What the language refuses is placed where the language says.
#[test]
fn a_static_that_does_not_lay_out_is_placed_where_it_can_be_mended() -> Result {
    let src = "static taken_x: global<u32>;\n\
               static Y: constant<u32>;\n\
               static Z: global<u32> = 13;\n\
               static W: global<[u32; M]>;";
    let refused: Vec<_> =
        statics(&parse(src)?, &Echo).into_iter().map(|s| s.map(|_| ()).map_err(|e| e.at(src))).collect();
    assert_eq!(
        refused,
        [
            Err("1:8: `taken_x` is taken".to_string()),
            Err("2:11: Echo lays out `global<..>` alone, not `constant<u32>`".into()),
            Err("3:25: Echo holds no 13".into()),
            Err("4:24: `M` is not defined".into()),
        ]
    );
    Ok(())
}

/// A static that does not compile has beside its error what stands for it in the code that names it:
/// itself as its type has it, holding zeros, if the language works its type out and the machine takes
/// its name and its type, whatever is wrong with what it holds. A name the machine refuses has none,
/// for it refuses the name before it reads the type, nor has a type the machine does not take or the
/// language cannot work out. The language reads what a static holds before the machine reads its name
/// and its type, so the error can be at what it holds while the machine refuses the name or the type
/// too: `taken_v` and `U` have none. The process's statics and the GPU's alike.
#[test]
fn a_static_whose_value_alone_is_wrong_stands_as_its_type_has_it() -> Result {
    let statics = "static taken_x: global<u32>;\n\
                   static Y: constant<u32>;\n\
                   static Z: global<u32> = 13;\n\
                   static V: global<[u32; 2]> = nope;\n\
                   static W: global<[u32; M]>;\n\
                   static taken_v: global<u32> = nope;\n\
                   static U: constant<u32> = nope;\n";
    // A module of statics alone is the GPU's.
    let device = |symbol: &str, held: &str| DeviceStatic {
        symbol: symbol.into(),
        ty: format!("global<{held}>"),
        host: held.into(),
        outside: None,
    };
    let mut stubs = vec![];
    for item in echoed(statics)?.items {
        let ItemOut::DeviceStatic(Err(failed)) = item else { return Err(format!("{item:?}").into()) };
        stubs.push((failed.error.ok_or("the failure has no error")?.at(statics), failed.stub));
    }
    let [taken, unread, refused, unknown, unworked, taken_unknown, unread_unknown] = &stubs[..] else {
        return Err(format!("{stubs:?}").into());
    };
    assert_eq!(taken, &("1:8: `taken_x` is taken".to_string(), None));
    assert_eq!(unread, &("2:11: Echo lays out `global<..>` alone, not `constant<u32>`".to_string(), None));
    assert_eq!(refused, &("3:25: Echo holds no 13".to_string(), Some(device("Z", "u32"))));
    assert_eq!(unknown, &("4:30: `nope` is not defined".to_string(), Some(device("V", "[u32; 2]"))));
    assert_eq!(unworked, &("5:24: `M` is not defined".to_string(), None));
    assert_eq!(taken_unknown, &("6:31: `nope` is not defined".to_string(), None));
    assert_eq!(unread_unknown, &("7:27: `nope` is not defined".to_string(), None));
    // With a kernel of the process's, they are the process's.
    let host = |held: &str| HostStatic { elem: held.into(), size: 0, len: 1, align: 1, far: false, init: vec![] };
    let src = format!("{statics}unsafe extern \"sysv64\" fn k(x: u64) {{ ret(x); }}");
    let mut stubs = vec![];
    for item in echoed(&src)?.items {
        match item {
            ItemOut::HostStatic(Err(failed)) => {
                stubs.push((failed.error.ok_or("the failure has no error")?.at(&src), failed.stub));
            }
            ItemOut::Native(_) => {}
            other => return Err(format!("{other:?}").into()),
        }
    }
    let [taken, unread, refused, unknown, unworked, taken_unknown, unread_unknown] = &stubs[..] else {
        return Err(format!("{stubs:?}").into());
    };
    assert_eq!(taken, &("1:8: `taken_x` is taken".to_string(), None));
    assert_eq!(unread, &("2:11: Echo lays out `global<..>` alone, not `constant<u32>`".to_string(), None));
    assert_eq!(refused, &("3:25: Echo holds no 13".to_string(), Some(host("u32"))));
    assert_eq!(unknown, &("4:30: `nope` is not defined".to_string(), Some(host("[u32; 2]"))));
    assert_eq!(unworked, &("5:24: `M` is not defined".to_string(), None));
    assert_eq!(taken_unknown, &("6:31: `nope` is not defined".to_string(), None));
    assert_eq!(unread_unknown, &("7:27: `nope` is not defined".to_string(), None));
    Ok(())
}

/// A kernel is told whether it is cooperative, each static laid out, and each instance of each
/// function the machine lets it call, each in the module's order, before its body is written. A
/// function whose instances are wrong has none. It has where it named the module's items.
#[test]
fn a_kernel_hears_of_its_statics_and_callees_in_order() -> Result {
    let src = "const ONE: u64 = 1;\n\
               static A: global<u32>;\n\
               #[instances(2, 4)] extern \"ptx-func\" fn tile<const N: u32>() {}\n\
               static B: global<u32> = 13;\n\
               fn h() {}\n\
               #[instances(1)] extern \"ptx-func\" fn once() {}\n\
               unsafe extern \"ptx-kernel\" fn g() {}\n\
               extern \"C\" fn c() {}\n\
               static C: global<[u32; 4]>;\n\
               #[cooperative] unsafe extern \"ptx-kernel\" fn k(x: u64) { add(x, ONE); }";
    let module = parse(src)?;
    let prepared = prepare(&module, &Echo);
    assert_eq!(prepared.made, [laid("A", "u32"), laid("C", "[u32; 4]")]);
    let k = compile(&module, &prepared, &Echo, function(&module, "k").ok_or("function gave None")?, &[], &mut vec![]);
    let told = k.map(|k| (k.code.lines, placed(src, &k.mentions)));
    let heard = [
        "new k: k []",
        "cooperative",
        "memory A",
        "memory C",
        "callee tile::<2>: tile [2] PtxFunc",
        "callee tile::<4>: tile [4] PtxFunc",
        "callee g: g [] PtxKernel",
        "callee k: k [] PtxKernel",
        "param x u64",
        "inst add x 1",
        "end",
    ];
    assert_eq!(told, Ok((heard.map(String::from).to_vec(), vec!["10:65: ONE".to_string()])));
    Ok(())
}

/// What Echo blames on a variable is placed where that variable is declared, and what it blames
/// on none, at the function.
#[test]
fn an_unfinished_kernel_is_blamed_where_its_variable_is_declared() -> Result {
    let src = "unsafe extern \"ptx-kernel\" fn k(x: u32) {\n\
               let fail_v: u32; let fail_v: u32;\n\
               }\n\
               unsafe extern \"ptx-kernel\" fn j() { let fail: u32; }";
    let module = parse(src)?;
    let prepared = prepare(&module, &Echo);
    let compiled = |name| -> Result<_> {
        let f = function(&module, name).ok_or("function gave None")?;
        Ok(compile(&module, &prepared, &Echo, f, &[], &mut vec![]).map(|_| ()).map_err(|e| e.at(src)))
    };
    assert_eq!(compiled("k")?, Err("2:5: `fail_v` fails".into()));
    assert_eq!(compiled("j")?, Err("4:31: `fail` fails".into()));
    Ok(())
}

/// What goes wrong in an instance's body, or in its code, says which instance it is. What goes
/// wrong in a function of no compile-time arguments does not, and neither does what is wrong
/// with the instance itself or with the function's `#[cooperative]`. What is wrong with the
/// instance is said before what is wrong with its `#[cooperative]`.
#[test]
fn an_instance_says_which_when_it_fails() -> Result {
    let src = "#[instances(2, 4)] unsafe extern \"ptx-kernel\" fn tile<const N: u32>() {\n\
               if N == 4 { nop(true); }\n\
               if N == 2 { let fail_v: u32; }\n\
               }\n\
               unsafe extern \"ptx-kernel\" fn k() { nop(true); }\n\
               #[cooperative] #[instances(1)] extern \"ptx-func\" fn f<const N: u32>() {}";
    let module = parse(src)?;
    let prepared = prepare(&module, &Echo);
    let compiled =
        |f, args: &[Value]| compile(&module, &prepared, &Echo, f, args, &mut vec![]).map(|_| ()).map_err(|e| e.at(src));
    let named = |name| -> Result<_> { Ok(instance(&module, name)?.ok_or("unwrap gave None")?) };
    let (tile, four, _) = named("tile::<4>")?;
    assert_eq!(compiled(tile, &four), Err("2:17: in `tile::<4>`: a bool is no operand".into()));
    let (_, two, _) = named("tile::<2>")?;
    assert_eq!(compiled(tile, &two), Err("3:17: in `tile::<2>`: `fail_v` fails".into()));
    let (k, none, _) = named("k")?;
    assert_eq!(compiled(k, &four), Err("5:31: `k` takes 0 compile-time arguments; this gives 1".into()));
    assert_eq!(compiled(k, &none), Err("5:41: a bool is no operand".into()));
    let (f, one, _) = named("f::<1>")?;
    assert_eq!(compiled(f, &[]), Err("6:53: `f` takes 1 compile-time arguments; this gives 0".into()));
    let not = "`#[cooperative]` goes on a GPU kernel whose blocks wait for each other, `extern \"ptx-kernel\"`; `f` is \
               a function the kernels call, which runs as the kernel that calls it is launched";
    assert_eq!(compiled(f, &one), Err(format!("6:3: {not}")));
    Ok(())
}

/// `one` compiles what a name names: a function the process runs that takes no compile-time
/// arguments, or an instance of one that does. A name that names none says why: the GPU runs the
/// function, whichever instance of it the name is; the function the process runs has no instance of
/// that name; or no function the process runs has the name: no function has it, or it is a
/// helper's. A name of a function that does not compile, whose `#[instances(..)]` is wrong, or of
/// an ABI kernite knows nothing of, whichever instance the name is of, is the error: at the ABI,
/// for the last. So is the first static that is not laid out, whatever the name. What it compiles
/// is told its function and its compile-time arguments, and the module's statics and callees. Once
/// it has compiled, what is wrong with the rest of the module is the error as well.
#[test]
fn one_says_why_a_name_finds_no_kernel() -> Result {
    let src = "#[instances(2, 4)] unsafe extern \"ptx-kernel\" fn tile<const N: u32>() {}\n\
               fn h() {}\n\
               unsafe extern \"sysv64\" fn k() {}\n\
               unsafe extern \"sysv64\" fn bad() { nop(true); }\n\
               #[instances(1)] unsafe extern \"sysv64\" fn once() {}\n\
               extern \"C\" fn c() {}\n\
               static A: global<u32>;";
    let module = parse(src)?;
    let found = |name| one(&module, &Echo, name).map(|k| k.map(|k| k.code.lines.join("\n"))).map_err(|e| e.at(src));
    let gpu = Absent::Gpu("tile");
    let absent = [
        ("j", Absent::Kernel),
        ("h", Absent::Kernel),
        ("tile", gpu),
        ("tile::<3>", gpu),
        ("tile::<4>", gpu),
        ("k::<2>", Absent::Instance("k")),
    ];
    for (name, why) in absent {
        assert_eq!(found(name), Ok(Err(why)), "{name}");
    }
    assert_eq!(found("bad"), Err("4:39: a bool is no operand".into()));
    // A function of an ABI kernite knows nothing of is the error at its ABI, as `all` has it, whichever instance the
    // name is of.
    for name in ["c", "c::<2>"] {
        assert_eq!(found(name), Err(format!("6:8: {ABI_C}")), "{name}");
    }
    let once = "`once` takes no compile-time arguments, so it is compiled once, with no `#[instances(..)]`";
    assert_eq!(found("once"), Err(format!("5:3: {once}")));
    // `k` compiles, but with `tile` and the static the module is two modules.
    assert!(found("k").err().ok_or("found gave Ok")?.starts_with("7:8: a static is memory of the module's kernels"));
    let refusing = [
        (format!("static B: global<u32> = 13;\nstatic T: constant<u32>;\n{src}"), "1:25"),
        (format!("{src}\nstatic B: global<u32> = 13;"), "8:25"),
    ];
    for (src, at) in refusing {
        let module = parse(&src)?;
        for name in ["k", "j", "bad", "once"] {
            let refused = one(&module, &Echo, name).map(|_| ()).map_err(|e| e.at(&src));
            assert_eq!(refused, Err(format!("{at}: Echo holds no 13")), "{name}");
        }
    }
    // Where the rest of the module is right, what a name names is compiled, and told the module.
    let src = "#[instances(2, 4)] unsafe extern \"sysv64\" fn tile<const N: u32>() {}\n\
               fn h() {}\n\
               unsafe extern \"sysv64\" fn k() {}\n\
               static A: global<u32>;";
    let module = parse(src)?;
    let found = |name| one(&module, &Echo, name).map(|k| k.map(|k| k.code.lines.join("\n"))).map_err(|e| e.at(src));
    let heard = "memory A\ncallee tile::<2>: tile [2] Sysv64\ncallee tile::<4>: tile [4] Sysv64\n\
                 callee k: k [] Sysv64\nend";
    assert_eq!(found("tile::<4>"), Ok(Ok(format!("new tile::<4>: tile [4]\n{heard}"))));
    assert_eq!(found("k"), Ok(Ok(format!("new k: k []\n{heard}"))));
    let absent = [
        ("j", Absent::Kernel),
        ("h", Absent::Kernel),
        ("tile", Absent::Instance("tile")),
        ("tile::<3>", Absent::Instance("tile")),
        ("k::<2>", Absent::Instance("k")),
    ];
    for (name, why) in absent {
        assert_eq!(found(name), Ok(Err(why)), "{name}");
    }
    Ok(())
}

/// `all` compiles each instance of each function the GPU runs, in the module's order, into one
/// module with the statics: a PTX kernel or function, but no `extern "sysv64"` one and none of
/// an ABI kernite knows nothing of. Each is told its function and its compile-time arguments. A
/// helper has no instance, but its `#[cooperative]` is the error, before its `#[instances(..)]`
/// and a later kernel's, and its `#[instances(..)]` is one. So is a kernel that does not
/// compile. The first static that is not laid out, or has no room, is the error before them all,
/// and a module the device refuses is refused as a whole. Once the device has made its module, a
/// module of both kinds of kernel and a static is the error, and so is a function of an ABI
/// kernite knows nothing of.
#[test]
fn all_compiles_each_instance_in_order() -> Result {
    let src = "static A: global<u32>;\n\
               #[instances(4, 2)] extern \"ptx-func\" fn tile<const N: u32>() {}\n\
               fn h() {}\n\
               unsafe extern \"ptx-kernel\" fn k() {}";
    let heard = "memory A\ncallee tile::<4>: tile [4] PtxFunc\ncallee tile::<2>: tile [2] PtxFunc\n\
                 callee k: k [] PtxKernel\nend";
    let codes = ["tile::<4>: tile [4]", "tile::<2>: tile [2]", "k: k []"].map(|line| format!("new {line}\n{heard}"));
    assert_eq!(all(&parse(src)?, &Echo).map(|whole| whole.module), Ok(Ok(format!("static A\n{}\n", codes.join("\n")))));
    let x86 = "unsafe extern \"sysv64\" fn x() {}";
    assert_eq!(all(&parse(x86)?, &Echo).map(|whole| whole.module), Ok(Err("nothing to load".into())));
    let not = "`#[cooperative]` goes on a GPU kernel whose blocks wait for each other, `extern \"ptx-kernel\"`; `h` is \
               a helper, inlined where it is called";
    let helper = "a helper is compiled where it is called, for what `::<..>` gives it there: `#[instances(..)]` lists \
                  what a function that names an ABI is compiled for";
    let two = "a static is memory of the module's kernels: the GPU's, for PTX kernels, or the process's, for x86 \
               ones; and this module has both, so it is two modules, one of each kind of kernel and the statics \
               they name";
    let failing = [
        (
            "#[cooperative] fn h() {}\nstatic B: global<u32> = 13;\nstatic T: constant<u32>;",
            "2:25: Echo holds no 13".into(),
        ),
        ("static A: global<u32>;\nstatic B: global<u32> = 13;", "2:25: Echo holds no 13".into()),
        (
            "static A: global<[u32; 4]>;\nstatic B: global<[u32; 4]>;\nstatic C: global<[u32; 4]>;",
            format!("3:11: this makes 24 characters, and Echo has room for {ROOM}"),
        ),
        (
            "#[cooperative] #[instances(1)] fn h() {}\nunsafe extern \"ptx-kernel\" fn k() { nop(true); }",
            format!("1:3: {not}"),
        ),
        ("#[instances(1)] fn h() {}", format!("1:3: {helper}")),
        ("unsafe extern \"ptx-kernel\" fn k() { nop(true); }", "1:41: a bool is no operand".into()),
        (
            "static A: global<u32>;\nunsafe extern \"sysv64\" fn x() {}\nunsafe extern \"ptx-kernel\" fn k() {}",
            format!("1:8: {two}"),
        ),
        ("unsafe extern \"ptx-kernel\" fn k() {}\nextern \"C\" fn c() {}", format!("2:8: {ABI_C}")),
    ];
    for (src, want) in failing {
        assert_eq!(all(&parse(src)?, &Echo).map(|whole| whole.module).map_err(|e| e.at(src)), Err(want));
    }
    Ok(())
}

/// The module in `src`, given no consts, its kernels compiled by Echo, the process's and the
/// GPU's alike.
fn echoed(src: &str) -> Result<ModuleOut> {
    Ok(module(parse(src)?, None, false, &Echo, &Echo))
}

/// Each item of a module comes out as what it is, in the module's order: Rust passes through, a
/// static is laid out or says why not, and a function is a helper, of an ABI kernite does not
/// know, the process's or the GPU's. A kernel the process runs whose `#[instances(..)]` is wrong
/// compiles nothing, and one whose instances do not all compile says why of each that does not,
/// in order; neither is written. A kernel the process runs holds the listings of its instances, in
/// order, and the code of the functions the GPU runs is in the module's order.
#[test]
fn a_module_s_items_come_out_in_order() -> Result {
    let src = "const ONE: u64 = 1;\n\
               const TWO: u64 = 2;\n\
               static A: global<[u32; 4]>;\n\
               static U: global<u32> = 13;\n\
               fn h() {}\n\
               extern \"C\" fn c() {}\n\
               unsafe extern \"sysv64\" fn k(x: u64) { add(x, ONE); add(x, TWO); }\n\
               #[instances(2, 4)] unsafe extern \"sysv64\" fn tile<const N: u64>(x: u64) { lea(x, [A]); }\n\
               #[instances(1)] unsafe extern \"sysv64\" fn once(x: u64) {}\n\
               #[instances(1, 2, 3)] unsafe extern \"sysv64\" fn half<const N: u64>(x: u64) {\n\
               if N >= 2 { lea(x, [U]); }\n\
               }\n\
               struct S;";
    let out = echoed(src)?;
    let [
        ItemOut::Rust,
        ItemOut::Rust,
        ItemOut::HostStatic(Ok(a)),
        ItemOut::HostStatic(Err(u)),
        ItemOut::Helper(h),
        ItemOut::Unknown(Some(c)),
        ItemOut::Native(k),
        ItemOut::Native(tile),
        ItemOut::Native(once),
        ItemOut::Native(half),
        ItemOut::Rust,
    ] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert_eq!(a.code, HostStatic { elem: "[u32; 4]".into(), size: 0, len: 1, align: 1, far: false, init: vec![] });
    assert_eq!(u.error.as_ref().ok_or("the failure has no error")?.at(src), "4:25: Echo holds no 13");
    assert!(h.is_empty() && c.at(src).starts_with("6:8: "));
    let args: Vec<_> = tile.instances.iter().map(|i| i.args.clone()).collect();
    assert_eq!(args, [[Value::Int(2, Some(IntTy::U64))], [Value::Int(4, Some(IntTy::U64))]]);
    assert!(k.written && tile.written);
    let listing = |name: &str, kernel: &NativeOut, i: usize| (name.to_string(), kernel.instances[i].naked.text.clone());
    assert_eq!(k.listings, [listing("k", k, 0)]);
    assert_eq!(tile.listings, [listing("tile::<2>", tile, 0), listing("tile::<4>", tile, 1)]);
    let once_said = "`once` takes no compile-time arguments, so it is compiled once, with no `#[instances(..)]`";
    assert_eq!(once.said.as_ref().map(|e| e.at(src)), Some(format!("9:3: {once_said}")));
    assert_eq!((once.count, once.instances.len(), once.errors.len(), once.written), (0, 0, 0, false));
    let half_said: Vec<_> = half.errors.iter().map(|e| e.at(src)).collect();
    assert_eq!(
        half_said,
        [
            "11:21: in `half::<2>`: `U` does not compile, so no kernel names it",
            "11:21: in `half::<3>`: `U` does not compile, so no kernel names it",
        ]
    );
    assert_eq!((half.said.is_none(), half.count, half.instances.len(), half.written), (true, 3, 1, false));
    assert!(out.given.is_empty() && out.owner.is_none() && out.device.is_none());
    let src = "static T: global<u32> = 13;\n\
               static B: global<u32>;\n\
               unsafe extern \"ptx-kernel\" fn g() {}\n\
               #[instances(1)] extern \"ptx-func\" fn f<const K: u32>() {}";
    let out = echoed(src)?;
    let [ItemOut::DeviceStatic(Err(t)), ItemOut::DeviceStatic(Ok(b)), ItemOut::Device(_), ItemOut::Device(_)] =
        &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert_eq!(t.error.as_ref().ok_or("the failure has no error")?.at(src), "1:25: Echo holds no 13");
    assert_eq!(
        b.code,
        DeviceStatic { symbol: "B".into(), ty: "global<u32>".into(), host: "u32".into(), outside: None }
    );
    let device = out.device.ok_or("device gave None")?;
    let text = device.assembly.whole()?;
    let made: Vec<_> = text.lines().filter(|line| !line.starts_with("callee ")).collect();
    assert_eq!(made, ["static B", "new g: g []", "memory B", "end", "new f::<1>: f [1]", "memory B", "end"]);
    Ok(())
}

/// The module in `src`, refused whole, by Echo.
fn refused(src: &str) -> Result<ModuleOut> {
    Ok(module(parse(src)?, None, true, &Echo, &Echo))
}

/// A module refused whole is not compiled, and nothing is said of its items, but each is what it is
/// otherwise, for Rust to find it where it is named. A function the process runs is not written and
/// has no instance, whatever is wrong with it; a helper, and a function of an ABI kernite does not
/// know, say nothing; a static is the process's, as the module's kernels are, and is laid out by none:
/// it stands as its type has it, as a static whose value alone is wrong does, if the language works its
/// type out and the machine takes it and its name, and as one of any type if not, `W`, whose `M` is
/// no const a refused module has.
#[test]
fn a_module_refused_whole_is_not_compiled_and_says_nothing() -> Result {
    let src = "const ONE: u64 = 1;\n\
               static A: global<[u32; 4]>;\n\
               static U: global<u32> = 13;\n\
               static W: global<[u32; M]>;\n\
               #[instances(1)] fn h() {}\n\
               extern \"C\" fn c() {}\n\
               unsafe extern \"sysv64\" fn k(x: u64) { add(x, ONE); }\n\
               #[cooperative] unsafe extern \"sysv64\" fn bare(x: u64) { add(x, ONE); }\n\
               #[instances(1)] unsafe extern \"sysv64\" fn once(x: u64) {}\n\
               #[instances(2, 4)] unsafe extern \"sysv64\" fn tile<const N: u64>(x: u64) { lea(x, [A]); }\n\
               struct S;";
    // Compiled, it has all that is said of it.
    let out = echoed(src)?;
    let [
        ItemOut::Rust,
        ItemOut::HostStatic(Ok(_)),
        ItemOut::HostStatic(Err(_)),
        ItemOut::HostStatic(Err(_)),
        ItemOut::Helper(h),
        ItemOut::Unknown(Some(_)),
        ItemOut::Native(k),
        ItemOut::Native(bare),
        ItemOut::Native(once),
        ItemOut::Native(tile),
        ItemOut::Rust,
    ] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(!h.is_empty() && bare.said.is_some() && once.said.is_some());
    assert!(k.written && tile.written && tile.instances.len() == 2);
    let out = refused(src)?;
    let [
        ItemOut::Rust,
        ItemOut::HostStatic(Err(a)),
        ItemOut::HostStatic(Err(u)),
        ItemOut::HostStatic(Err(w)),
        ItemOut::Helper(h),
        ItemOut::Unknown(None),
        ItemOut::Native(k),
        ItemOut::Native(bare),
        ItemOut::Native(once),
        ItemOut::Native(tile),
        ItemOut::Rust,
    ] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(h.is_empty());
    assert!(a.error.is_none() && u.error.is_none() && w.error.is_none());
    let host = |held: &str| HostStatic { elem: held.into(), size: 0, len: 1, align: 1, far: false, init: vec![] };
    assert_eq!((&a.stub, &u.stub, &w.stub), (&Some(host("[u32; 4]")), &Some(host("u32")), &None));
    for kernel in [k, bare, once, tile] {
        assert!(kernel.said.is_none() && kernel.errors.is_empty());
        assert_eq!((kernel.written, kernel.count, kernel.instances.len()), (false, 0, 0));
        assert!(kernel.mentions.is_empty() && kernel.listings.is_empty() && kernel.touched.is_empty());
    }
    assert!(out.given.is_empty() && out.owner.is_none() && out.device.is_none());
    Ok(())
}

/// A module of GPU kernels refused whole has no code and no static for the GPU to load: its module is
/// empty, at the first item that is the GPU's, where the same module compiled has them. A kernel is
/// never launched, and a function the kernels call is no kernel, as otherwise; nothing is said. A
/// static stands as its type has it, where it can, as in a module of the process's kernels.
#[test]
fn a_gpu_module_refused_whole_has_no_code_and_no_launcher() -> Result {
    let src = "fn h() {}\n\
               static T: global<u32> = 13;\n\
               static B: global<u32>;\n\
               static W: global<[u32; M]>;\n\
               unsafe extern \"ptx-kernel\" fn g() {}\n\
               extern \"ptx-kernel\" fn bare() {}\n\
               #[cooperative] unsafe extern \"ptx-kernel\" fn together() { grid.sync(); }\n\
               #[instances(1, 2)] extern \"ptx-func\" fn f<const K: u32>() {}";
    let compiled = echoed(src)?.device.ok_or("the module has no items that are the GPU's")?;
    assert!(!compiled.symbols.is_empty() && !compiled.code_items.is_empty() && !compiled.static_items.is_empty());
    let out = refused(src)?;
    let [
        ItemOut::Helper(_),
        ItemOut::DeviceStatic(Err(t)),
        ItemOut::DeviceStatic(Err(b)),
        ItemOut::DeviceStatic(Err(w)),
        ItemOut::Device(g),
        ItemOut::Device(bare),
        ItemOut::Device(together),
        ItemOut::Device(f),
    ] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(t.error.is_none() && b.error.is_none() && w.error.is_none());
    let global = |symbol: &str, held: &str| DeviceStatic {
        symbol: symbol.into(),
        ty: format!("global<{held}>"),
        host: held.into(),
        outside: None,
    };
    assert_eq!((&t.stub, &b.stub, &w.stub), (&Some(global("T", "u32")), &Some(global("B", "u32")), &None));
    for function in [g, bare, together, f] {
        assert!(function.not_unsafe.is_none() && function.said.is_none() && function.errors.is_empty());
        assert!(function.mentions.is_empty());
    }
    let launchers = [&g.launcher, &bare.launcher, &together.launcher, &f.launcher];
    assert_eq!(launchers, [&Some(Launcher::Never), &Some(Launcher::Never), &Some(Launcher::Never), &None]);
    let device = out.device.ok_or("the module has no items that are the GPU's")?;
    assert_eq!(device.at, compiled.at);
    assert_eq!(device.assembly, Assembly::default());
    assert!(device.symbols.is_empty() && device.code_items.is_empty() && device.static_items.is_empty());
    assert!(out.owner.is_none() && out.given.is_empty());
    Ok(())
}

/// A module refused whole is not said to be two modules, though it has both kinds of kernel and a
/// static: otherwise it is, so its statics are the GPU's and the kernels the process runs are not
/// written, as when it is refused.
#[test]
fn a_module_of_both_kinds_refused_whole_is_not_said_to_be_two() -> Result {
    let src = "static B: global<u32>;\n\
               unsafe extern \"sysv64\" fn x() {}\n\
               unsafe extern \"ptx-kernel\" fn k() {}";
    assert!(echoed(src)?.owner.is_some());
    let out = refused(src)?;
    assert!(out.owner.is_none());
    let [ItemOut::DeviceStatic(Err(b)), ItemOut::Native(x), ItemOut::Device(k)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(b.error.is_none());
    assert!(!x.written && x.instances.is_empty());
    assert_eq!(k.launcher, Some(Launcher::Never));
    Ok(())
}

/// A module counts no room for the GPU's statics, which of them it keeps is for Rust to say: each
/// that is laid out comes out with its type, for the macro to ask [`Backend::room`] of the types of
/// those `cfg` keeps. `statics` refuses `C`, which Echo has no room for beside `A` and `B`.
#[test]
fn a_module_counts_no_room_for_the_gpu_s_statics() -> Result {
    let src = "static A: global<[u32; 4]>;\nstatic B: global<[u32; 4]>;\nstatic C: global<[u32; 4]>;";
    let out = echoed(src)?;
    let mut types = vec![];
    for item in &out.items {
        let ItemOut::DeviceStatic(laid) = item else { return Err(format!("{item:?}").into()) };
        types.push(match laid {
            Ok(s) => Ok(s.code.ty.as_str()),
            Err(f) => Err(f.error.as_ref().ok_or("the failure has no error")?.at(src)),
        });
    }
    assert_eq!(types, ["global<[u32; 4]>"; 3].map(Ok));
    let refused = statics(&parse(src)?, &Echo)[2].as_ref().map(|_| ()).map_err(|e| e.at(src));
    assert_eq!(refused, Err(format!("3:11: this makes 24 characters, and Echo has room for {ROOM}")));
    Ok(())
}

/// Each item says where it names an item of its module, and the name, in the order of the source,
/// each place once. A kernel names items in its body, in the `#[instances(..)]` it lists and in a
/// helper it calls, in any of its instances: a place that more than one names is one place. The
/// name of a function it calls is a place, a helper's among them, whose body it runs as its own. An
/// `extern "ptx-func"` function names items the same way, and a static in its type and in what it
/// holds. A helper names nothing of its own, nor does a const: what its definition names is Rust's.
#[test]
fn an_item_has_the_places_it_names() -> Result {
    let src = "const A: u64 = 1;\n\
               const B: u64 = A + 1;\n\
               const C: u64 = 3;\n\
               const D: u64 = 4;\n\
               const E: usize = 2;\n\
               const F: u32 = 6;\n\
               const G: u64 = 7;\n\
               const L: u64 = 2;\n\
               static S: global<[u32; E]>;\n\
               static T: global<u32> = F;\n\
               fn help(x: gpr) { add(x, C); }\n\
               unsafe extern \"sysv64\" fn direct(x: u64) { add(x, B); }\n\
               unsafe extern \"sysv64\" fn through(x: u64) { help(x); }\n\
               #[instances(1, 2)] unsafe extern \"sysv64\" fn each<const N: u64>(x: u64) {\n\
               if N == 2 { add(x, D); }\n\
               }\n\
               #[instances(1, 2)] unsafe extern \"sysv64\" fn both<const N: u64>(x: u64) {\n\
               add(x, D);\n\
               if N == 2 { add(x, C); }\n\
               }\n\
               #[instances(L)] unsafe extern \"sysv64\" fn listed<const N: u64>(x: u64) { add(x, N); }\n\
               unsafe extern \"sysv64\" fn none(x: u64) { add(x, 1); }";
    // Each item that names an item of its module, by its name, with where it does.
    let named = |src: &str| -> Result<_> {
        let out = echoed(src)?;
        let mut named = vec![];
        for (item, made) in out.module.items.iter().zip(&out.items) {
            if !made.mentions().is_empty() {
                let name = item.name().ok_or("item gave no name")?;
                named.push(format!("{name}: {}", placed(src, made.mentions()).join(", ")));
            }
        }
        Ok(named)
    };
    assert_eq!(
        named(src)?,
        [
            "S: 9:24: E",
            "T: 10:25: F",
            "direct: 12:51: B",
            "through: 11:26: C, 13:45: help",
            "each: 15:20: D",
            "both: 18:8: D, 19:20: C",
            "listed: 21:13: L",
        ]
    );
    let src = "const A: u32 = 1;\n\
               const B: u32 = 2;\n\
               const C: usize = 4;\n\
               const D: u32 = 8;\n\
               static S: global<[u32; C]>;\n\
               fn aid(x: u32) { add(x, D); }\n\
               extern \"ptx-func\" fn f(x: u32) { add(x, B); aid(x); }\n\
               unsafe extern \"ptx-kernel\" fn g(x: u32) { add(x, A); call(f, x); }\n\
               #[instances(1, 2)] unsafe extern \"ptx-kernel\" fn h<const N: u32>(x: u32) {\n\
               add(x, B);\n\
               if N == 2 { add(x, A); }\n\
               }";
    assert_eq!(
        named(src)?,
        ["S: 5:24: C", "f: 6:25: D, 7:41: B, 7:45: aid", "g: 8:50: A, 8:59: f", "h: 10:8: B, 11:20: A"]
    );
    Ok(())
}

/// A const the module is given that an item of its own is named as too is left out, and the item
/// of its own says so, where it is named, in the order of its own items. What no name belongs to,
/// among the consts given, stays.
#[test]
fn a_const_given_twice_is_refused_at_the_module_s_own() -> Result {
    let src = "struct G;\n\
               const A: u64 = 1;\n\
               const W: u64 = 2;\n\
               const k: u64 = 5;\n\
               const STEP: u64 = 3;\n\
               const STEP: u64 = 4;\n\
               static A: global<u32>;\n\
               unsafe extern \"sysv64\" fn k(x: u64) { add(x, STEP); add(x, W); }";
    // The first five items are the consts given: the macro tells the parser how many tokens they
    // are, and the parser leaves an item of the module's own named as one of them to `module`.
    let before = kernite_lang::lex(src.split_once("const STEP: u64 = 4;").ok_or("split_once gave None")?.0)?.len();
    let parsed = kernite_lang::module(&kernite_lang::lex(src)?, before)?;
    let kept = [0, 2, 5, 6, 7].map(|i| parsed.items[i].tokens.clone());
    let out = module(parsed, Some(Given { before, from: "crate::sizes".into() }), false, &Echo, &Echo);
    let said: Vec<_> = out.given.iter().map(|e| e.at(src)).collect();
    assert_eq!(
        said,
        [
            "6:7: `STEP` names one of the consts the module takes from `crate::sizes` as well",
            "7:8: `A` names one of the consts the module takes from `crate::sizes` as well",
            "8:27: `k` names one of the consts the module takes from `crate::sizes` as well",
        ]
    );
    let tokens: Vec<_> = out.module.items.iter().map(|item| item.tokens.clone()).collect();
    assert_eq!(tokens, kept);
    let [ItemOut::Rust, ItemOut::Given, ItemOut::Rust, ItemOut::HostStatic(Ok(_)), ItemOut::Native(_)] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    Ok(())
}

/// A module refused whole that is given consts leaves out a const given that an item of its own is named as, as any
/// module does, but the item of its own says nothing: the error that can be mended first is the one it is refused for.
#[test]
fn a_module_refused_whole_says_nothing_of_an_item_named_as_a_const_given() -> Result {
    let src = "const STEP: u64 = 3;\n\
               unsafe extern \"sysv64\" fn STEP(x: u64) { ret(x); }\n\
               unsafe extern \"sysv64\" fn k(x: u64) { add(x, STEP); }";
    let before = kernite_lang::lex(src.split_once('\n').ok_or("split_once gave None")?.0)?.len();
    let given = || Some(Given { before, from: "crate::sizes".into() });
    let parse = || -> Result<_> { Ok(kernite_lang::module(&kernite_lang::lex(src)?, before)?) };
    for (refused, said) in [
        (false, vec!["2:27: `STEP` names one of the consts the module takes from `crate::sizes` as well"]),
        (true, vec![]),
    ] {
        let out = module(parse()?, given(), refused, &Echo, &Echo);
        assert_eq!(out.given.iter().map(|e| e.at(src)).collect::<Vec<_>>(), said, "refused: {refused}");
        let [ItemOut::Native(_), ItemOut::Native(_)] = &out.items[..] else {
            return Err(format!("{:?}", out.items).into());
        };
    }
    Ok(())
}

/// A kernel that is not an `unsafe fn` is refused where it is named, though it is compiled, if it is one that kernite
/// cannot prove safe: a kernel on the blocks of a grid, which wait for each other and which the GPU runs, is never
/// launched, though its code is in the GPU's module. Any other kernel is as safe as its machine proves it, which the
/// machine says. A function the kernels call promises Rust nothing, so it need not be one.
#[test]
fn a_kernel_that_is_not_unsafe_is_refused() -> Result {
    // An x86 kernel is its machine's to prove where it is compiled, on a grid or not.
    for src in [
        "extern \"sysv64\" fn k(x: u64) { add(x, 1); }",
        "extern \"sysv64\" fn k(x: u64) { mov(x, ctaid.x); }",
        "unsafe extern \"sysv64\" fn k(x: u64) { mov(x, ntid.z); }",
    ] {
        let out = echoed(src)?;
        let [ItemOut::Native(k)] = &out.items[..] else { return Err(format!("{:?}", out.items).into()) };
        assert!(k.written && k.listings.len() == 1, "{src}");
    }
    // A GPU kernel reads where it is as any may.
    let src = "extern \"ptx-kernel\" fn g() { mov.u32(x, ctaid.x); }";
    let out = echoed(src)?;
    let [ItemOut::Device(g)] = &out.items[..] else { return Err(format!("{:?}", out.items).into()) };
    assert!(g.not_unsafe.is_none());
    let src = "#[cooperative] extern \"ptx-kernel\" fn g() {}\nextern \"ptx-func\" fn f() {}";
    let out = echoed(src)?;
    let [ItemOut::Device(g), ItemOut::Device(f)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    let blocks = "the blocks of a grid run at once and wait for each other, and kernite cannot prove that they reach \
                  memory apart, so a `#[cooperative]` kernel is an `unsafe fn`";
    assert_eq!(g.not_unsafe.as_ref().map(|e| e.at(src)), Some(format!("1:3: {blocks}")));
    assert_eq!(g.launcher, Some(Launcher::Never));
    assert!(f.not_unsafe.is_none());
    let device = out.device.ok_or("device gave None")?;
    let text = device.assembly.whole()?;
    let made: Vec<_> = text.lines().filter(|line| line.starts_with("new ")).collect();
    assert_eq!(made, ["new g: g []", "new f: f []"]);
    assert!(device.symbols.is_empty());
    Ok(())
}

/// A kernel the GPU runs that is no `unsafe fn` is launched with what its machine says a launch must hold, of each of
/// its instances, and one that is an `unsafe fn` with none.
#[test]
fn a_safe_gpu_kernel_is_launched_with_what_its_machine_requires() -> Result {
    let src = "#[instances(2, 4)] extern \"ptx-kernel\" fn tile<const N: u32>() {}\n\
               unsafe extern \"ptx-kernel\" fn raw() {}";
    let out = echoed(src)?;
    let [ItemOut::Device(tile), ItemOut::Device(raw)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(tile.not_unsafe.is_none() && raw.not_unsafe.is_none());
    let grid = Requirement { sums: vec![vec![(1, vec![Quantity::Blocks(0)]), (-1, vec![])]], why: Why::Fits };
    let n = |n| vec![Value::Int(n, Some(IntTy::U32))];
    let want = Launcher::Of(vec![
        Launch { args: n(2), symbol: 0, requires: vec![grid.clone()], certificate: certified() },
        Launch { args: n(4), symbol: 1, requires: vec![grid], certificate: certified() },
    ]);
    assert_eq!(tile.launcher.as_ref(), Some(&want));
    let want = Launcher::Of(vec![Launch { args: vec![], symbol: 2, requires: vec![], certificate: None }]);
    assert_eq!(raw.launcher.as_ref(), Some(&want));
    Ok(())
}

/// The certificate of a safe kernel is handed out with its code: `all` names each instance that has one, a launch of
/// the GPU's has it, and so has each instance the process runs; a kernel that is an `unsafe fn` has none.
#[test]
fn a_safe_kernels_certificate_is_handed_out_with_its_code() -> Result {
    let gpu =
        "#[instances(2, 4)] extern \"ptx-kernel\" fn tile<const N: u32>() {}\nunsafe extern \"ptx-kernel\" fn raw() {}";
    let whole = all(&parse(gpu)?, &Echo).map_err(|e| e.at(gpu))?;
    let said = |name: &str| (name.to_string(), CERTIFICATE.to_string());
    assert_eq!(whole.certificates, [said("tile::<2>"), said("tile::<4>")]);
    let process = echoed("extern \"sysv64\" fn safe() {}\nunsafe extern \"sysv64\" fn raw() {}")?;
    let [ItemOut::Native(safe), ItemOut::Native(raw)] = &process.items[..] else {
        return Err(format!("{:?}", process.items).into());
    };
    let held = |k: &crate::NativeOut| k.instances.iter().map(|i| i.naked.certificate.clone()).collect::<Vec<_>>();
    assert_eq!((held(safe), held(raw)), (vec![certified()], vec![None]));
    Ok(())
}

/// A function of an ABI kernite compiles nothing for is refused where its ABI is named, and is
/// none of the GPU's.
#[test]
fn a_function_of_an_abi_kernite_does_not_know_is_refused() -> Result {
    let src = "unsafe extern \"C\" fn f() {}";
    let out = echoed(src)?;
    let [ItemOut::Unknown(Some(e))] = &out.items[..] else { return Err(format!("{:?}", out.items).into()) };
    assert_eq!(e.at(src), format!("1:15: {ABI_C}"));
    assert!(out.device.is_none());
    Ok(())
}

/// A helper is checked where it is called, but what is wrong with it whether it is called or not
/// is said where it is: a body that does not parse, an `#[instances(..)]`, then a
/// `#[cooperative]`, in that order.
#[test]
fn a_helper_says_what_is_wrong_with_it_whether_called_or_not() -> Result {
    let src = "#[cooperative] #[instances(1)] fn h() { let = 1; }\n\
               #[cooperative] fn g(x: gpr) { add(x, 1); }\n\
               unsafe extern \"sysv64\" fn k(x: u64) { g(x); }";
    let out = echoed(src)?;
    let [ItemOut::Helper(h), ItemOut::Helper(g), ItemOut::Native(k)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    let said = |errors: &[Error]| errors.iter().map(|e| e.at(src)).collect::<Vec<_>>();
    let not = |name| {
        format!(
            "`#[cooperative]` goes on a GPU kernel whose blocks wait for each other, `extern \"ptx-kernel\"`; `{name}` \
             is a helper, inlined where it is called"
        )
    };
    let helper = "a helper is compiled where it is called, for what `::<..>` gives it there: `#[instances(..)]` lists \
                  what a function that names an ABI is compiled for";
    assert_eq!(
        said(h),
        ["1:45: expected a name, found `=`".to_string(), format!("1:18: {helper}"), format!("1:3: {}", not("h"))]
    );
    assert_eq!(said(g), [format!("2:3: {}", not("g"))]);
    assert!(k.written);
    Ok(())
}

/// A kernel names the statics the code of its instances names, those the functions it calls name,
/// and on, in the module's order: though it calls a function declared after it, which names them
/// in another order. Of a function's instances, it names those of the one it calls alone. Two
/// kernels that call each other name the same, and a kernel is not written to name them.
#[test]
fn a_kernel_names_the_statics_its_callees_reach() -> Result {
    let src = "static A: global<u32>;\n\
               static B: global<u32>;\n\
               unsafe extern \"sysv64\" fn outer(x: u64) { call(inner, x); }\n\
               unsafe extern \"sysv64\" fn inner(x: u64) { lea(x, [B]); lea(x, [A]); }\n\
               unsafe extern \"sysv64\" fn top(x: u64) { call(outer, x); }\n\
               #[instances(2, 4)] unsafe extern \"sysv64\" fn tile<const N: u64>(x: u64) {\n\
               if N == 4 { lea(x, [B]); }\n\
               }\n\
               unsafe extern \"sysv64\" fn two(x: u64) { call(tile::<2>, x); }\n\
               unsafe extern \"sysv64\" fn four(x: u64) { call(tile::<4>, x); }\n\
               unsafe extern \"sysv64\" fn ping(x: u64) { call(pong, x); }\n\
               unsafe extern \"sysv64\" fn pong(x: u64) { call(ping, x); lea(x, [A]); }\n\
               #[instances(1, 2)] unsafe extern \"sysv64\" fn plain<const N: u64>(x: u64) {\n\
               lea(x, [A]); if N == 2 { nop(true); } }";
    let out = echoed(src)?;
    let [
        _,
        _,
        ItemOut::Native(outer),
        ItemOut::Native(inner),
        ItemOut::Native(top),
        ItemOut::Native(tile),
        ItemOut::Native(two),
        ItemOut::Native(four),
        ItemOut::Native(ping),
        ItemOut::Native(pong),
        ItemOut::Native(plain),
    ] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert_eq!(inner.instances[0].naked.statics, ["B", "A"]);
    assert_eq!(outer.touched, ["A", "B"]);
    assert_eq!(inner.touched, ["A", "B"]);
    assert_eq!(top.touched, ["A", "B"]);
    assert_eq!(tile.touched, ["B"]);
    assert!(two.touched.is_empty());
    assert_eq!(four.touched, ["B"]);
    assert_eq!(ping.touched, ["A"]);
    assert_eq!(pong.touched, ["A"]);
    assert!(plain.touched == ["A"] && !plain.written);
    Ok(())
}

/// A kernel names the statics of each function it may call at an address, those taken together
/// last, though its code names none of them: `idle` names none and `run` one, the last of the two.
/// A kernel that calls it by name names them as well.
#[test]
fn a_kernel_names_the_statics_of_the_functions_it_may_call_at_an_address() -> Result {
    let src = "static A: global<u32>;\n\
               static B: global<u32>;\n\
               unsafe extern \"sysv64\" fn idle() {}\n\
               unsafe extern \"sysv64\" fn run() { let p: gpr; lea(p, [A]); }\n\
               unsafe extern \"sysv64\" fn far() { let p: gpr; lea(p, [B]); }\n\
               unsafe extern \"sysv64\" fn either(fp: u64) { call(fp, (idle, run)); }\n\
               unsafe extern \"sysv64\" fn top(fp: u64) { call(either, fp); }";
    let out = echoed(src)?;
    let [_, _, _, ItemOut::Native(run), _, ItemOut::Native(either), ItemOut::Native(top)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    let naked = &either.instances[0].naked;
    assert!(naked.funcs.is_empty());
    assert_eq!(naked.reach, ["idle", "run"]);
    assert_eq!(run.touched, ["A"]);
    assert_eq!(either.touched, ["A"]);
    assert_eq!(top.touched, ["A"]);
    Ok(())
}

/// A kernel is finished after the functions it calls, with the code of each function of the module compiled so far, in
/// the order they were compiled: those its body names and those it may reach at an address, and each they call in turn.
/// Each is compiled once in the module, though `top` calls `leaf` twice, once through `middle`, and `uses` calls
/// `broken`, which does not compile. A function that does not compile is left out, as `broken` is for `uses`, and so
/// are those that wait for the kernel: itself, if it calls itself, and each that calls it, as `ping` and `pong` do for
/// each other.
#[test]
fn a_kernel_is_finished_with_the_code_of_the_functions_it_calls() -> Result {
    // `uses` calls `broken` before `broken`'s own place, where it is not compiled again.
    let src = "unsafe extern \"sysv64\" fn leaf(x: u64) {}\n\
               unsafe extern \"sysv64\" fn middle(x: u64) { call(leaf, x); }\n\
               unsafe extern \"sysv64\" fn top(x: u64) { call(middle, x); call(leaf, x); }\n\
               unsafe extern \"sysv64\" fn ping(x: u64) { call(pong, x); }\n\
               unsafe extern \"sysv64\" fn pong(x: u64) { call(ping, x); call(leaf, x); }\n\
               unsafe extern \"sysv64\" fn loops(x: u64) { call(loops, x); }\n\
               unsafe extern \"sysv64\" fn uses(x: u64) { call(broken, x); call(leaf, x); }\n\
               unsafe extern \"sysv64\" fn broken(x: u64) { let fail: u32; }\n\
               unsafe extern \"sysv64\" fn at(fp: u64) { call(fp, (leaf, middle)); }";
    let out = echoed(src)?;
    let mut given = vec![];
    for item in &out.items {
        let ItemOut::Native(f) = item else { return Err(format!("{item:?}").into()) };
        let code = f.instances.first().map(|instance| &instance.naked.code);
        given.push(code.and_then(|code| code.iter().find_map(|line| line.strip_prefix("done "))));
    }
    let want = [
        None,
        Some("leaf"),
        Some("leaf, middle"),
        Some("leaf, middle, top, pong"),
        Some("leaf, middle, top"),
        Some("leaf, middle, top, pong, ping"),
        Some("leaf, middle, top, pong, ping, loops"),
        None,
        Some("leaf, middle, top, pong, ping, loops, uses"),
    ];
    assert_eq!(given, want);
    let made = ["leaf", "middle", "top", "ping", "pong", "loops", "uses", "broken", "at"];
    assert_eq!(MADE.take(), made);
    Ok(())
}

/// In a module of both kinds of kernel and a static, the statics are the GPU's, as the first of
/// them says, and a kernel the process runs that names one, in any of its instances, does not
/// reach it, so it is not written. One that names none is written, and so is one of a module of
/// both kinds and no static, whose statics are the GPU's.
#[test]
fn an_x86_kernel_of_a_module_of_both_kinds_is_written_unless_it_names_a_static() -> Result {
    let src = "static S: global<u32>;\n\
               #[instances(1, 2, 3)] unsafe extern \"sysv64\" fn a<const N: u64>(x: u64) {\n\
               if N == 2 { lea(x, [S]); }\n\
               }\n\
               unsafe extern \"sysv64\" fn b(x: u64) { add(x, 1); }\n\
               unsafe extern \"ptx-kernel\" fn g() {}";
    let out = echoed(src)?;
    assert!(out.owner.is_some_and(|e| e.at(src).starts_with("1:8: a static is memory of the module's kernels")));
    let [ItemOut::DeviceStatic(Ok(_)), ItemOut::Native(a), ItemOut::Native(b), ItemOut::Device(_)] = &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(a.errors.is_empty() && a.touched.is_empty());
    assert_eq!(a.instances[1].naked.statics, ["S"]);
    assert_eq!((a.written, b.written), (false, true));
    let src = "unsafe extern \"sysv64\" fn c(x: u64) { add(x, 1); }\nunsafe extern \"ptx-kernel\" fn g() {}";
    let out = echoed(src)?;
    let [ItemOut::Native(c), ItemOut::Device(_)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    assert!(out.owner.is_none() && c.written);
    Ok(())
}

/// Rust launches each instance of each kernel the GPU runs by the index of its symbol, in the
/// module's order, and the symbol says which code of the module the instance is, where the code of
/// what is not launched counts as well. A kernel one of whose instances does not compile is never
/// launched, and takes no index, though the code of those that compile is in the GPU's module; it
/// says why of each that does not, in order. Nor is a kernel whose attributes are wrong, of which
/// nothing is compiled; each says what is wrong with it. A function the kernels call is not
/// launched.
#[test]
fn the_gpu_s_kernels_are_launched_by_index() -> Result {
    let src = "unsafe extern \"ptx-kernel\" fn k() {}\n\
               #[instances(2, 4)] unsafe extern \"ptx-kernel\" fn tile<const N: u32>() {}\n\
               #[instances(1)] extern \"ptx-func\" fn f<const N: u32>() {}\n\
               #[instances(1, 2, 3)] unsafe extern \"ptx-kernel\" fn half<const N: u32>() {\n\
               if N >= 2 { let fail_v: u32; }\n\
               }\n\
               unsafe extern \"ptx-kernel\" fn last() {}\n\
               #[instances(1)] unsafe extern \"ptx-kernel\" fn once() {}";
    let out = echoed(src)?;
    let mut functions = vec![];
    for item in &out.items {
        let ItemOut::Device(d) = item else { return Err(format!("{item:?}").into()) };
        functions.push(d);
    }
    let launchers: Vec<_> = functions.iter().map(|d| d.launcher.as_ref()).collect();
    let n = |n| vec![Value::Int(n, Some(IntTy::U32))];
    let one = |args, symbol| Launch { args, symbol, requires: vec![], certificate: None };
    let tile = Launcher::Of(vec![one(n(2), 1), one(n(4), 2)]);
    let want = [
        Some(&Launcher::Of(vec![one(vec![], 0)])),
        Some(&tile),
        None,
        Some(&Launcher::Never),
        Some(&Launcher::Of(vec![one(vec![], 3)])),
        Some(&Launcher::Never),
    ];
    assert_eq!(launchers, want);
    let [_, _, _, half, _, once] = &functions[..] else { return Err(format!("{:?}", out.items).into()) };
    let said = "`once` takes no compile-time arguments, so it is compiled once, with no `#[instances(..)]`";
    assert_eq!(once.said.as_ref().map(|e| e.at(src)), Some(format!("8:3: {said}")));
    let errors: Vec<_> = half.errors.iter().map(|e| e.at(src)).collect();
    assert_eq!(errors, ["5:17: in `half::<2>`: `fail_v` fails", "5:17: in `half::<3>`: `fail_v` fails"]);
    let device = out.device.ok_or("device gave None")?;
    // `last` is the sixth code, after `f::<1>` and `half::<1>`, which are not launched.
    let symbols = [(0, "k"), (1, "tile::<2>"), (2, "tile::<4>"), (5, "last")];
    assert_eq!(device.symbols, symbols.map(|(code, symbol)| (code, symbol.to_string())));
    let text = device.assembly.whole()?;
    let made: Vec<_> = text.lines().filter(|line| line.starts_with("new ")).collect();
    let all = [
        "k: k []",
        "tile::<2>: tile [2]",
        "tile::<4>: tile [4]",
        "f::<1>: f [1]",
        "half::<1>: half [1]",
        "last: last []",
    ];
    assert_eq!(made, all.map(|line| format!("new {line}")));
    Ok(())
}

/// Why the GPU's module is none is said at the module's first item that is the GPU's: a function
/// it runs, whatever is wrong with it, or a static of its memory. A helper, and a function of an
/// ABI kernite does not know, are not the GPU's.
#[test]
fn the_module_s_error_goes_at_its_first_gpu_item() -> Result {
    let said = |device: DeviceOut, src: &str| -> Result<_> {
        let message = device.assembly.whole().err().ok_or("whole gave Ok")?;
        Ok(Error { span: device.at, message }.at(src))
    };
    let src = "fn h() {}\n\
               extern \"C\" fn c() {}\n\
               #[instances(1)] extern \"ptx-kernel\" fn k() {}\n\
               unsafe extern \"ptx-kernel\" fn j() { let fail_v: u32; }";
    assert_eq!(said(echoed(src)?.device.ok_or("device gave None")?, src)?, "3:40: nothing to load");
    let src = "extern \"ptx-func\" fn f() { let fail_v: u32; }\nstatic A: global<u32>;\nstatic B: global<u32>;";
    assert_eq!(said(echoed(src)?.device.ok_or("device gave None")?, src)?, "1:22: nothing to load");
    let src = "static A: global<u32>;";
    let out = echoed(src)?;
    let [ItemOut::DeviceStatic(Ok(a))] = &out.items[..] else { return Err(format!("{:?}", out.items).into()) };
    assert_eq!(
        a.code,
        DeviceStatic { symbol: "A".into(), ty: "global<u32>".into(), host: "u32".into(), outside: None }
    );
    assert_eq!(said(out.device.ok_or("device gave None")?, src)?, "1:8: nothing to load");
    Ok(())
}

/// A function a kernel's code calls, or whose code it takes, as `[tile::<4>]`, is named once
/// however often the code names it: by its function and, for one that takes compile-time
/// arguments, by the index of the instance among those its `#[instances(..)]` lists, not by its
/// place among their values sorted, nor by its value. A kernel Rust does not get the code of names
/// none.
#[test]
fn a_call_reaches_the_instance_its_code_names() -> Result {
    let src = "unsafe extern \"sysv64\" fn step(x: u64) { add(x, 1); }\n\
               #[instances(4, 2)] unsafe extern \"sysv64\" fn tile<const N: u64>(x: u64) { add(x, N); }\n\
               unsafe extern \"sysv64\" fn twice(x: u64) { call(tile::<2>, x); call(step, x); }\n\
               unsafe extern \"sysv64\" fn address(x: u64) { lea(x, [tile::<4>]); lea(x, [tile::<4>]); }\n\
               extern \"sysv64\" fn safe(x: u64) { add(x, 1); }\n\
               unsafe extern \"sysv64\" fn user(x: u64) { call(safe, x); }\n\
               #[instances(1, 2)] unsafe extern \"sysv64\" fn plain<const N: u64>(x: u64) {\n\
               call(step, x); if N == 2 { nop(true); } }";
    let out = echoed(src)?;
    let [_, _, ItemOut::Native(twice), ItemOut::Native(address), _, ItemOut::Native(user), ItemOut::Native(plain)] =
        &out.items[..]
    else {
        return Err(format!("{:?}", out.items).into());
    };
    let call = |function: &str, instance| Call { function: function.into(), instance };
    assert_eq!(twice.instances[0].calls, [call("tile", Some(1)), call("step", None)]);
    assert_eq!(address.instances[0].calls, [call("tile", Some(0))]);
    // A kernel that is no `unsafe fn` is a function that calls its instance, which the code names.
    assert_eq!(user.instances[0].calls, [call("safe", Some(0))]);
    assert!(plain.instances[0].calls.is_empty() && !plain.written);
    Ok(())
}

/// A function that takes no compile-time arguments and lists instances is wrong at its own item,
/// which says so. A kernel that calls it still names it, whole, as it names any function of none.
#[test]
fn a_call_to_a_function_with_instances_it_cannot_have_names_it_whole() -> Result {
    let src = "#[instances(2)] unsafe extern \"sysv64\" fn g(x: u64) { add(x, 1); }\n\
               unsafe extern \"sysv64\" fn k(x: u64) { call(g, x); }";
    let out = echoed(src)?;
    let [ItemOut::Native(g), ItemOut::Native(k)] = &out.items[..] else {
        return Err(format!("{:?}", out.items).into());
    };
    let wrong = "1:3: `g` takes no compile-time arguments, so it is compiled once, with no `#[instances(..)]`";
    assert_eq!(g.said.as_ref().map(|e| e.at(src)), Some(wrong.into()));
    assert_eq!(k.instances[0].calls, [Call { function: "g".into(), instance: None }]);
    Ok(())
}

/// What `consts` says each item of `src`, a module of consts, is, in order: `given`, `not a const`, or why it is wrong.
fn consts_said(src: &str) -> Result<Vec<String>> {
    let said = consts(&parse(src)?)
        .iter()
        .map(|item| match item {
            ConstItem::Given => "given".to_string(),
            ConstItem::Wrong(e) => e.at(src),
            ConstItem::NotAConst => "not a const".to_string(),
        })
        .collect();
    Ok(said)
}

/// Each item of a module of consts is a const known now, a const that is not, with why, or no
/// const; a const is worked out on its own, `pub` or not, whichever of the consts it reads comes
/// first.
#[test]
fn a_module_of_consts_says_what_each_of_its_items_is() -> Result {
    let src = "#![allow(dead_code)]\n\
               pub const A: u64 = 3;\n\
               const B: u64 = A * 2;\n\
               pub const C: u64 = double(3);\n\
               pub const D: u64 = E + 1;\n\
               const E: u64 = 4;\n\
               pub const fn double(x: u64) -> u64 { 2 * x }";
    let call = "4:20: a call is a statement: an instruction or a helper, not a value";
    assert_eq!(consts_said(src)?, ["not a const", "given", "given", call, "given", "given", "not a const"]);
    Ok(())
}

/// Rust reads a module of consts as it reads a module of kernels, so a const that names a constant by a path Rust
/// refuses, one without its root or through the primitive, is a const known now, for Rust to say what is wrong with
/// the path; kernite refuses the path itself where it names no constant it knows.
#[test]
fn a_module_of_consts_takes_the_paths_rust_refuses_as_a_module_of_kernels_does() -> Result {
    let src = "pub const A: u64 = f32::consts::LOG2_E.to_bits() as u64;\n\
               pub const B: u64 = core::primitive::f32::consts::PI.to_bits() as u64;\n\
               pub const C: u64 = std::f32::consts::NOPE.to_bits() as u64;";
    assert_eq!(consts_said(src)?, ["given", "given", "3:20: `std::f32::consts::NOPE` is not a constant kernite knows"]);
    Ok(())
}

/// Each instruction a module's functions name that their machine has a doc of comes out with each place it is named, a
/// place for each word of its name, in the order of the source, whether it is a kernel that compiles or not, or in a
/// module refused whole. A function that names an ABI is its machine's, the process's for `extern "sysv64"` and the
/// GPU's for the others; a helper, or a function of an ABI kernite knows nothing of, is its module's owner's, which a
/// module of both kinds of kernel and a static has none of. An instruction its machine has no doc of comes out
/// nowhere, and one named by the machines both, with a doc of each.
#[test]
fn a_module_has_the_docs_of_the_instructions_its_functions_name() -> Result {
    let x86 = "unsafe extern \"sysv64\" fn k(x: u64) { doc.once(x); nodoc(x); doc.both(x); }\n";
    let gpu = "unsafe extern \"ptx-kernel\" fn g(x: *mut u32) { doc.both(x); doc.on.gpu(x); fail(x); }\n";
    let help = "fn help(x: u64) { doc.helper(x); }\nextern \"C\" fn c() { doc.other(); }\n";
    let told = |src: &str, out: ModuleOut| -> Vec<(String, String, Vec<String>)> {
        let at = |&(i, span): &(usize, Span)| {
            let message = out.module.items.get(i).and_then(|item| item.name()).unwrap_or_default().to_string();
            Error { span, message }.at(src)
        };
        out.instructions.iter().map(|d| (d.name.clone(), d.doc.clone(), d.places.iter().map(at).collect())).collect()
    };
    let one = |name: &str, doc: &str, places: &[&str]| {
        (name.to_string(), doc.to_string(), places.iter().map(|p| p.to_string()).collect::<Vec<_>>())
    };
    // A module of x86 kernels: the helper and the function of no ABI kernite knows are the process's.
    let src = format!("{help}{x86}");
    let out = module(parse(&src)?, None, false, &Echo, &Loud);
    assert_eq!(
        told(&src, out),
        [
            one("doc.helper", "Echo's doc of helper", &["1:19: help", "1:23: help"]),
            one("doc.other", "Echo's doc of other", &["2:21: c", "2:25: c"]),
            one("doc.once", "Echo's doc of once", &["3:39: k", "3:43: k"]),
            one("doc.both", "Echo's doc of both", &["3:62: k", "3:66: k"]),
        ]
    );
    // A module of both kinds of kernel: the GPU's, which the helper is of. The same name, `doc.both`, has a doc
    // of each machine, and no more place than its own.
    let src = format!("{help}{x86}{gpu}");
    let out = module(parse(&src)?, None, false, &Echo, &Loud);
    let all = told(&src, out);
    assert_eq!(
        all.iter().map(|(name, doc, _)| (name.as_str(), doc.as_str())).collect::<Vec<_>>(),
        [
            ("doc.helper", "Loud's doc of helper"),
            ("doc.other", "Loud's doc of other"),
            ("doc.once", "Echo's doc of once"),
            ("doc.both", "Echo's doc of both"),
            ("doc.both", "Loud's doc of both"),
            ("doc.on.gpu", "Loud's doc of on.gpu"),
        ]
    );
    assert_eq!(all[3].2, ["3:62: k", "3:66: k"]);
    assert_eq!(all[4].2, ["4:48: g", "4:52: g"]);
    // The refused module has them too, the code of none of them compiled.
    let out = module(parse(&src)?, None, true, &Echo, &Loud);
    assert_eq!(told(&src, out), all);
    // A module that is two: the kernels' are as they are, and the helper's, whose machine it is no one's, is none.
    let src = format!("{help}{x86}{gpu}static S: global<u32>;\n");
    let out = module(parse(&src)?, None, false, &Echo, &Loud);
    assert!(out.owner.is_some());
    let names: Vec<String> = out.instructions.iter().map(|d| d.name.clone()).collect();
    assert_eq!(names, ["doc.once", "doc.both", "doc.both", "doc.on.gpu"]);
    Ok(())
}

/// A table of texts is a line for each set of names, then ` : `, then the text, which goes on in the lines after it
/// that start with a space.
#[test]
fn a_table_of_texts_is_read_by_name() {
    let text = |names: &[(&'static str, &str)]| -> Result<BTreeMap<&'static str, String>, String> {
        Ok(names.iter().map(|&(name, text)| (name, text.to_string())).collect())
    };
    assert_eq!(texts("a : b.\n    c.\n"), text(&[("a", "b. c.")]));
    assert_eq!(texts("a b : c.\n\nd : e.\n"), text(&[("a", "c."), ("b", "c."), ("d", "e.")]));
    assert_eq!(texts("a b : c.\na : d.\n"), Err("`a` has two texts".into()));
    assert_eq!(texts("a b.\n"), Err("`a b.` has no ` : `".into()));
    assert_eq!(texts("  a.\n"), Err("`a.` goes on from no text".into()));
}
