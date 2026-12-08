//! A kernel or a function written out, and the module of them the driver loads.

use std::collections::BTreeSet;

use kernite_build::{Assembly, Kept, Refusal, Requirement, When};
use kernite_core::{Item, Program};
use kernite_lang::Span;

use crate::call::{Returns, formal, passed};
use crate::needs::Needs;
use crate::statics::{Memory, Static};
use crate::ty::Ty;

/// A PTX instruction as it is written, guard, operands and all, and where the source has what makes it: the
/// instruction, or the `fn`. The operands of the [`kernite_core::Inst`] it is the opcode of say what it reads and
/// writes, for the checks.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Op(pub String, pub(crate) Span);

/// A kernel's parameter: the type it is passed as, and the register it is loaded into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    /// The type of its register; the `.param` is of [`Param::passed`].
    pub ty: Ty,
    /// The register it is loaded into, by its name.
    pub reg: String,
    /// Whether it is a pointer, to be made a global address.
    pub pointer: bool,
}

impl Param {
    /// The type it is passed as, and loaded by `ld.param`, as [`passed`] has it.
    pub fn passed(&self) -> Ty {
        passed(self.ty)
    }
}

/// A kernel written in PTX, an `.entry` the host launches; or a function kernels call, a
/// `.func`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// What the source calls it, for messages: `saxpy`, or `tile::<4>` for an instance.
    pub name: String,
    /// Where its `fn` names it, where the loads of its parameters are.
    pub(crate) at: Span,
    /// The kernel as a program, for the checks: its name is its symbol in PTX, and each
    /// instruction's opcode is its PTX.
    pub program: Program<Op>,
    /// Its parameters, in order.
    pub params: Vec<Param>,
    /// Each variable's register, its name unique in the entry, and its type, by
    /// [`kernite_core::VReg::id`].
    pub regs: Vec<(String, Ty)>,
    /// The memory it declares, in order.
    pub memory: Vec<Memory>,
    /// The module's memory it names that is outside the module, each as the variable that holds its address, by
    /// [`kernite_core::VReg::id`], and the constant memory the module has that address in: it loads each before its
    /// body.
    pub outside: Vec<(usize, String)>,
    /// What it needs, above [`Needs::FLOOR`].
    pub needs: Needs,
    /// For a function, what it returns; `None` for a kernel.
    pub func: Option<Returns>,
    /// The functions it names, each once, by their symbols: those it calls, and those whose
    /// addresses it takes, which a module declares before it if they come after.
    pub calls: Vec<String>,
    /// Whether it takes the address of a function or a kernel, or calls through one.
    pub indirect: bool,
    /// The names ptxas 13.5 gives the parameters of the functions it makes of its instructions, each with the first
    /// instruction that has it: a kernel or a function may not have such a name beside it.
    pub helpers: Vec<(&'static str, String)>,
    /// For a kernel, its tuning directives as PTX writes them, `.maxntid 16, 16`, between its
    /// parameters and its body.
    pub directives: Vec<String>,
    /// For a kernel with no `unsafe`, what each launch must hold for it to be safe, which the host checks; none
    /// for an `unsafe` kernel or a function.
    pub requires: Vec<Requirement>,
    /// For a kernel, what its memory moves, a line for the listing to say before it, each of which is a comment; none
    /// for a kernel that moves no global memory, or a function. The first says that a kernel with no `unsafe` waits
    /// for the grids before it before it reaches global memory, where it is proved to.
    pub report: Vec<String>,
    /// For a kernel with no `unsafe`, its certificate, which Lean checks against the rules of `lean/`.
    pub certificate: Option<String>,
}

impl Entry {
    /// What it is called and passed: `.visible .entry` and its parameters, or `.func`, what
    /// it returns, and its parameters.
    fn head(&self) -> String {
        let name = &self.program.name;
        let mut out = match self.func {
            None => format!(".visible .entry {name}("),
            Some(Returns::Value(t)) => format!(".func (.param .{} {name}_retval) {name}(", formal(t).name()),
            Some(_) => format!(".func {name}("),
        };
        for (i, p) in self.params.iter().enumerate() {
            out += if i == 0 { "\n" } else { ",\n" };
            out += &format!("\t.param .{} {name}_param_{i}", self.passed(p).name());
        }
        out += "\n)";
        if self.func == Some(Returns::Never) {
            out += " .noreturn";
        }
        out
    }

    /// The type its parameter `p` is passed as: for a function, its [`formal`] type.
    fn passed(&self, p: &Param) -> Ty {
        match self.func {
            Some(_) => formal(p.ty),
            None => p.passed(),
        }
    }

    /// Its declaration, for a module that names it before it is defined.
    pub fn declaration(&self) -> String {
        self.head() + ";\n"
    }

    /// The `.entry` or the `.func`: its parameters, its directives, its registers, the loads of
    /// its parameters and of the addresses of memory outside the module into them, and its body.
    pub fn text(&self) -> String {
        self.lined(&[], &mut vec![])
    }

    /// [`Entry::text`], with a `.loc` before each instruction whose file, line or column is not that of the one before:
    /// `places` has them for each span of the source, by its number, and an instruction it has none for gets no `.loc`.
    /// A file comes by its number among `files`, from 1, and is put last of them if it is not one.
    fn lined<'a>(&self, places: &'a [(String, u32, u32)], files: &mut Vec<&'a str>) -> String {
        let name = &self.program.name;
        let mut last = None;
        let mut loc = |out: &mut String, at: Span| {
            let place = places.get(at.0 as usize);
            let Some((file, line, column)) = place.filter(|&place| last != Some(place)) else { return };
            let file = files.iter().position(|f| f == file).unwrap_or_else(|| {
                files.push(file);
                files.len() - 1
            });
            *out += &format!("\t.loc {} {line} {column}\n", file + 1);
            last = place;
        };
        let mut out: String = self.report.iter().map(|line| format!("// {line}\n")).collect();
        out += &(self.head() + "\n");
        for directive in &self.directives {
            out += &format!("{directive}\n");
        }
        out += "{\n";
        for ty in Ty::ALL.into_iter().filter(|t| t.decl() == *t) {
            let regs: Vec<String> =
                self.regs.iter().filter(|(_, t)| t.decl() == ty).map(|(reg, _)| format!("%{reg}")).collect();
            for some in regs.chunks(8) {
                out += &format!("\t.reg .{} {};\n", ty.name(), some.join(", "));
            }
        }
        for m in &self.memory {
            if let Some(bytes) = m.bytes {
                out += &format!("\t.{} .align {} .b8 {}[{bytes}];\n", m.space.word(), m.align, m.name);
            }
        }
        out += "\n";
        for (i, p) in self.params.iter().enumerate() {
            let reg = &p.reg;
            loc(&mut out, self.at);
            out += &format!("\tld.param.{} %{reg}, [{name}_param_{i}];\n", self.passed(p).name());
            if p.pointer {
                out += &format!("\tcvta.to.global.u64 %{reg}, %{reg};\n");
            }
        }
        for (reg, slot) in &self.outside {
            let Some((reg, _)) = self.regs.get(*reg) else { continue };
            loc(&mut out, self.at);
            out += &format!("\tld.const.u64 %{reg}, [{slot}];\n\tcvta.to.global.u64 %{reg}, %{reg};\n");
        }
        for item in &self.program.body {
            match item {
                Item::Label(l) => out += &format!("$L{}:\n", l.0),
                Item::Note(note) => out += &format!("\t// {note}\n"),
                Item::Inst(inst) => {
                    loc(&mut out, inst.op.1);
                    out += &format!("\t{}\n", inst.op.0);
                }
            }
        }
        out + "}\n"
    }
}

/// That the code at `i` is kept.
fn code(i: usize) -> When {
    When::Kept(Kept::Code(i))
}

/// The module's header: a part for each pair of what some of `entries` need most of PTX and of the GPU, each the
/// largest of theirs, and for each set of the GPUs with instructions of their own that have all such of some entries.
/// The part of what is kept is there, and no other: each thing kept is within the pair, and something kept needs each
/// of its values, but a 0, which nothing needs; and the set is of the GPUs that have each such instruction kept, and no
/// more. A pair that no entries reach has no part. A module of such instructions names the target of the first GPU of
/// the set, and after it, in a comment, `// or .version 8.8 .target sm_121f`, the other GPUs' targets, each with its
/// version: the driver runs it through the target of the GPU it runs on. Where the set is of no GPU, the module is
/// refused.
fn headers(entries: &[Entry], files: &[&str]) -> (Vec<(When, String)>, Vec<Refusal>) {
    // `ptxas` 13.5 reads the characters of a name as they are, up to the next `"`, with no escape, so that `"a\"b"` is
    // a syntax error, and refuses one past ASCII, as `é`, "Unexpected non-ASCII character encountered": each such is
    // written `?`, with each that is not printable.
    let named = |file: &str| file.replace(|c: char| !matches!(c, ' '..='~') || c == '"', "?");
    let files: String = (1..).zip(files).map(|(i, file)| format!(".file {i} \"{}\"\n", named(file))).collect();
    let needs: Vec<Needs> = entries.iter().map(|e| e.needs).collect();
    let values = |of: fn(&Needs) -> u32| {
        let mut all: Vec<u32> = needs.iter().map(of).chain([0]).collect();
        all.sort_unstable();
        all.dedup();
        all
    };
    // Each set of the GPUs that have every instruction of their own of some entries, with whether one of those is of
    // a GPU alone; and none, for entries of no such instruction.
    let mut owns: Vec<Option<(u8, bool)>> = vec![None];
    for n in &needs {
        let Some(own) = n.own else { continue };
        for k in 0..owns.len() {
            let joined = match owns.get(k).copied().flatten() {
                None => (own, n.alone),
                Some((bits, alone)) => (bits & own, alone || n.alone),
            };
            if !owns.contains(&Some(joined)) {
                owns.push(Some(joined));
            }
        }
    }
    let codes = |keep: &dyn Fn(&Needs) -> bool| -> Vec<When> {
        needs.iter().enumerate().filter(|(_, n)| keep(n)).map(|(i, _)| code(i)).collect()
    };
    let none = |keep: &dyn Fn(&Needs) -> bool| When::Not(Box::new(When::Any(codes(keep))));
    let (mut parts, mut refusals) = (vec![], vec![]);
    for own in owns {
        // What is kept has instructions of their own that the GPUs of `own` all have, and no other GPU does.
        let by_own = match own {
            None => none(&|n| n.own.is_some()),
            Some((bits, alone)) => {
                let lacks = |n: &Needs, b: u32| n.own.is_some_and(|o| o >> b & 1 == 0);
                let mut all = vec![
                    When::Any(codes(&|n| n.own.is_some())),
                    none(&|n| n.own.is_some_and(|o| o & bits != bits)),
                    if alone { When::Any(codes(&|n| n.alone)) } else { none(&|n| n.alone) },
                ];
                all.extend((0..u8::BITS).filter(|b| bits >> b & 1 == 0).map(|b| When::Any(codes(&|n| lacks(n, b)))));
                When::All(all)
            }
        };
        for ptx in values(|n| n.ptx) {
            for sm in values(|n| n.sm) {
                let (within, beyond): (Vec<_>, Vec<_>) =
                    needs.iter().enumerate().partition(|(_, n)| n.ptx <= ptx && n.sm <= sm);
                let reach = |value: u32, of: fn(&Needs) -> u32| -> Vec<When> {
                    within.iter().filter(|(_, n)| of(n) == value).map(|&(i, _)| code(i)).collect()
                };
                let (by_ptx, by_sm) = (reach(ptx, |n| n.ptx), reach(sm, |n| n.sm));
                if (ptx > 0 && by_ptx.is_empty()) || (sm > 0 && by_sm.is_empty()) {
                    continue;
                }
                let mut when = vec![When::Not(Box::new(When::Any(beyond.into_iter().map(|(i, _)| code(i)).collect())))];
                when.extend((ptx > 0).then_some(When::Any(by_ptx)));
                when.extend((sm > 0).then_some(When::Any(by_sm)));
                when.push(by_own.clone());
                let at = Needs { ptx, sm, own: own.map(|(bits, _)| bits), alone: own.is_some_and(|(_, alone)| alone) };
                let mut targets = at.targets().into_iter();
                let Some((version, target)) = targets.next() else {
                    let why = "kernite writes a module for the target of one GPU, and no GPU has every instruction \
                               that some GPUs alone have of the kernels and functions kept"
                        .to_string();
                    refusals.push(Refusal { when: When::All(when), at: None, why });
                    continue;
                };
                let others: String = targets.map(|(v, t)| format!("// or .version {v} .target {t}\n")).collect();
                let text = format!(
                    "// Written by kernite.\n\n.version {version}\n.target {target}\n{others}.address_size 64\n{files}"
                );
                parts.push((When::All(when), text));
            }
        }
    }
    (parts, refusals)
}

/// The PTX module of `entries`, kernels and functions, with `statics`, the module's memory, put
/// together from what the program keeps of them: whichever are kept, it is the module of those
/// alone. That is of the version and for the GPU the instructions of what is kept need, and no
/// newer: [`Needs::FLOOR`] if they need nothing more. The driver compiles it for the GPU it runs
/// on, which may be any as new as its `.target` or newer. Each is where it is among `entries`,
/// after a declaration of each it names that comes later; `statics` before them all, in order.
///
/// It is none if a static has a name in PTX that something else kept has. It counts no room:
/// [`room`](crate::room) does, of `statics` laid out.
pub fn module(entries: &[Entry], statics: &[Static]) -> Assembly {
    lined(entries, statics, &[])
}

/// [`module`], with the lines that `places` gives its instructions, by `.file` and `.loc`.
pub(crate) fn lined(entries: &[Entry], statics: &[Static], places: &[(String, u32, u32)]) -> Assembly {
    let mut files = vec![];
    let texts: Vec<String> = entries.iter().map(|e| e.lined(places, &mut files)).collect();
    let kept = |j: usize| When::Kept(Kept::Static(j));
    let (mut parts, mut refusals) = headers(entries, &files);
    // The names at the module's scope, and those of a kernel's or a function's parameters,
    // which a static's would hide there: PTX's own `WARP_SZ`, and what each name is, and whose.
    let mut names = vec![("WARP_SZ".to_string(), "PTX's own `WARP_SZ`".to_string(), When::always())];
    for (i, e) in entries.iter().enumerate() {
        let (symbol, name) = (&e.program.name, &e.name);
        names.push((symbol.clone(), format!("`{name}`"), code(i)));
        let params = (0..e.params.len()).map(|p| (format!("{symbol}_param_{p}"), format!("a parameter of `{name}`")));
        let returned = e.func.is_some().then(|| (format!("{symbol}_retval"), format!("what `{name}` returns")));
        let launched = e.memory.iter().filter(|m| m.bytes.is_none());
        let shared = launched.map(|m| (m.name.clone(), format!("the shared memory of `{name}`")));
        names.extend(params.chain(returned).chain(shared).map(|(n, what)| (n, what, code(i))));
    }
    for (j, s) in statics.iter().enumerate() {
        for (_, what, whose) in names.iter().filter(|(n, ..)| *n == s.memory.name) {
            let message = format!("`{}` is `{}` in PTX, as {what} is", s.name, s.memory.name);
            refusals.push(Refusal { when: When::All(vec![kept(j), whose.clone()]), at: None, why: message });
        }
        names.push((s.memory.name.clone(), format!("`{}`", s.name), kept(j)));
    }
    refusals.extend(clashes(entries));
    if !statics.is_empty() {
        parts.push((When::Any(Vec::from_fn(statics.len(), kept)), "\n".into()));
    }
    parts.extend(statics.iter().enumerate().map(|(j, s)| (kept(j), s.declaration())));
    let launched: Vec<(usize, &Memory)> = (entries.iter().enumerate())
        .flat_map(|(i, e)| e.memory.iter().filter(|m| m.bytes.is_none()).map(move |m| (i, m)))
        .collect();
    if !launched.is_empty() {
        parts.push((When::Any(launched.iter().map(|&(i, _)| code(i)).collect()), "\n".into()));
    }
    for (i, m) in launched {
        parts.push((code(i), format!(".extern .shared .align {} .b8 {}[];\n", m.align, m.name)));
    }
    // A function that a kernel or a function names, if it comes after, is declared before the first
    // of those kept that name it.
    for ((i, e), text) in entries.iter().enumerate().zip(texts) {
        for name in &e.calls {
            let first = entries.iter().enumerate().find(|(_, l)| l.program.name == *name);
            let Some((at, callee)) = first.filter(|&(at, _)| at > i) else { continue };
            let before = (entries.iter().enumerate().take(i))
                .filter(|(_, e)| e.calls.contains(name))
                .map(|(j, _)| code(j))
                .collect();
            let when = When::All(vec![code(i), code(at), When::Not(Box::new(When::Any(before)))]);
            parts.push((when, "\n".to_string() + &callee.declaration()));
        }
        parts.push((code(i), "\n".to_string() + &text));
    }
    Assembly { parts, refusals }
}

/// Why the module of `entries` is none where ptxas 13.5 crashes on it, a segfault, for the name of a kernel or a
/// function, each at the name.
///
/// ptxas makes a function of its own of some instructions, those that `+params=` in [`crate::forms::TABLE`] marks, and
/// names its parameters: `mask`, say. It compiles the kernels last to first, each with the functions it calls that none
/// before it did, and crashes where a kernel or a function of the module has such a name:
///
/// - on the first kernel that reaches an instruction that has the name, unless it is the last kernel, if the kernel
///   with the name, or one that calls the function with it, is that kernel or comes after it.
///
/// A module that takes the address of a function or a kernel, or calls through one, is compiled in an order that
/// follows no rule that was found. It is refused if it has the name, an instruction that has it, and a second kernel:
/// ptxas crashes on no module that is not refused so, in every one tried.
fn clashes(entries: &[Entry]) -> Vec<Refusal> {
    let kept = |i: usize| When::Kept(Kept::Code(i));
    let any = |of: &[usize]| When::Any(of.iter().map(|&i| kept(i)).collect());
    let position = |symbol: &str| entries.iter().position(|e| e.program.name == symbol);
    // What each entry reaches by calls, itself too.
    let reach: Vec<BTreeSet<usize>> = (0..entries.len())
        .map(|i| {
            let (mut seen, mut todo) = (BTreeSet::new(), vec![i]);
            while let Some(k) = todo.pop() {
                if seen.insert(k) {
                    todo.extend(entries.get(k).into_iter().flat_map(|e| &e.calls).filter_map(|c| position(c)));
                }
            }
            seen
        })
        .collect();
    let reaches = |from: usize, to: usize| reach.get(from).is_some_and(|r| r.contains(&to));
    let kernels: Vec<usize> =
        (0..entries.len()).filter(|&i| entries.get(i).is_some_and(|e| e.func.is_none())).collect();
    let takers: Vec<usize> = (0..entries.len()).filter(|&i| entries.get(i).is_some_and(|e| e.indirect)).collect();
    let names: BTreeSet<&str> = entries.iter().flat_map(|e| e.helpers.iter().map(|(name, _)| *name)).collect();
    let mut refusals = vec![];
    for name in names {
        let op_of = |user: usize| {
            let helpers = entries.get(user).map(|e| e.helpers.as_slice()).unwrap_or_default();
            helpers.iter().find(|(n, _)| *n == name).map(|(_, op)| op.as_str())
        };
        let users: Vec<usize> = (0..entries.len()).filter(|&i| op_of(i).is_some()).collect();
        // The first instruction that has the name, that the kernel `k` runs, itself or by a call.
        let running = |k: usize| users.iter().copied().find(|&u| reaches(k, u));
        let said = |holder: &Entry, user: usize| {
            let op = op_of(user).unwrap_or_default();
            format!(
                "`{}` is `{name}` in PTX, the name of a parameter of the function that ptxas 13.5 makes of `{op}`",
                holder.name
            )
        };
        for (h, holder) in entries.iter().enumerate().filter(|(_, e)| e.program.name == name) {
            let at = Some(holder.at);
            for &s in &kernels {
                let (Some(user), Some(kernel)) = (running(s), entries.get(s)) else { continue };
                let earlier: Vec<usize> = kernels.iter().copied().filter(|&k| k < s && running(k).is_some()).collect();
                let later: Vec<usize> = kernels.iter().copied().filter(|&k| k > s).collect();
                let reaching: Vec<When> = (kernels.iter().copied())
                    .filter(|&e| e >= s && reaches(e, h))
                    .map(|e| When::All(vec![kept(e), kept(h)]))
                    .collect();
                let when = When::All(vec![
                    When::Not(Box::new(any(&takers))),
                    kept(s),
                    When::Not(Box::new(any(&earlier))),
                    any(&later),
                    When::Any(reaching),
                ]);
                let why = format!(
                    "{}, which `{}` runs, and ptxas crashes, a segfault, on this module for it: rename `{}`",
                    said(holder, user),
                    kernel.name,
                    holder.name
                );
                refusals.push(Refusal { when, at, why });
            }
            // A second kernel is after one that is kept.
            let two = kernels.iter().map(|&k| {
                let after: Vec<usize> = kernels.iter().copied().filter(|&l| l > k).collect();
                When::All(vec![kept(k), any(&after)])
            });
            let when = When::All(vec![any(&takers), any(&users), kept(h), When::Any(two.collect())]);
            let why = format!(
                "{}, and ptxas compiles a module that takes the address of a function or a kernel in an order that \
                 kernite does not know, so it may crash, a segfault: rename `{}`",
                said(holder, users.first().copied().unwrap_or(h)),
                holder.name
            );
            refusals.push(Refusal { when, at, why });
        }
    }
    refusals
}
