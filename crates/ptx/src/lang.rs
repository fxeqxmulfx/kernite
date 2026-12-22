//! PTX as the language writes it: [`Kernel`] is the [`Target`] that checks each call against
//! the forms of [`crate::forms`], and writes the instruction out.
//!
//! The types are PTX's: `pred`; `b8` to `b128`, bits of no type in particular; `u8` to `u64`
//! and `s8` to `s64`; `f32` and `f64`; and the floats of 16 bits, `f16` and `bf16`, alone or
//! two together, `f16x2` and `bf16x2`, and `tf32`. An instruction is called by its PTX name,
//! words joined with dots, with the operands PTX writes: `add.rn.f32(acc, acc, x)`,
//! `setp.lt.u32(p, i, n)`, `ld.global.v4.f32((a, b, c, d), [p + 16])`.
//!
//! - A float `add`, `sub`, `mul`, `mad`, `fma`, `div`, `sqrt` or `rcp` says how it rounds,
//!   `.rn`, so that ptxas neither fuses nor approximates it: what it computes is what it says.
//! - An address is a variable and a displacement, `[p + 16]`; a generic or a global one is
//!   in 64 bits. A kernel's pointers arrive as global addresses, for `ld.global` and
//!   `st.global`.
//! - Memory the kernel declares is a variable too: `let tile: shared<[f32; 256], 16>` is 256
//!   `f32`s in shared memory at an address that is a multiple of 16, `shared<[f32]>` as many
//!   as the launch gives, and `local<[u32; 8]>` a thread's own. Its name is its address, for
//!   an instruction of its state space, as far as its end: `ld.shared.f32(v, [tile + 16])`.
//!   `mov.u32(a, tile)` puts the address in a variable, and `cvta.shared.u64(g, tile)` the
//!   generic one.
//! - Memory of the module's, a [`Static`] the kernel is let name by
//!   [`Kernel::module_memory`], is named so too: `static COUNTS: global<[u32; 16]>;` is 16
//!   words of global memory, `atom.global.add.u32(old, [COUNTS + 8], 1)`, and
//!   `static TABLE: constant<[f32; 4]> = [..];` four floats of constant memory, which the
//!   kernels only read, `ld.const.f32(w, [TABLE + 4])`. A global address is 64 bits,
//!   `mov.u64(a, COUNTS)`, and `cvta.global.u64(g, COUNTS)` the generic one; a constant one
//!   fits in 32, `mov.u32(a, TABLE)`.
//! - `mov` and `cvt` read the special registers: `tid.x`, `laneid`, `clock64`.
//! - `grid.sync()` waits until every thread of the grid has come to it, as CUDA's
//!   `grid.sync()` does, in a kernel the language marks `#[cooperative]`,
//!   [`Kernel::cooperative`], which every launch runs all at once. Each thread of the grid
//!   comes to it as often as the others, or the grid waits for ever. kernite refuses one under
//!   an `if`, and a jump around one is the kernel's to see to: every thread takes it, or none
//!   does.
//! - A mask of lanes known now, as `bar.warp.sync(2)` takes, may leave out lane 0 only where
//!   thread 0 does not run the instruction. Thread 0 is in lane 0, and PTX leaves the
//!   instruction undefined in a thread outside its mask. [`Ptx`](crate::Ptx) refuses one when
//!   it finishes the kernel, if no `if` guards the instruction and no `ret`, `exit`, `trap`,
//!   call or jump keeps thread 0 from it. A function kernels call is not looked at.
//! - Operands taken together are a tuple, `(a, b)`, or variables declared together; two
//!   results written at once are `p | q`; `_` is a result left unwritten, where PTX lets one
//!   be; `!p` is a predicate read inverted, and `-a` a source negated, where PTX negates one.
//! - A video instruction takes a part of a 32-bit variable, as PTX selects it: `a.b0` is its
//!   lowest byte, `a.h1` its high half, and `d.b310` three bytes of a result.
//! - A texture or a surface is its handle, the `u64` a kernel takes for a CUDA texture or
//!   surface object, in brackets with the coordinates in it, an array's layer first:
//!   `tex._2d.v4.f32.f32((r, g, b, a), [t, (x, y)])`, `sust.b.a1d.b32.trap([s, (i, x)], v)`,
//!   `suq.width.b32(w, [s])`.
//! - `if p { .. }` runs each instruction inside where `p`, a `pred`, holds, and `if !p` where
//!   it does not; a guarded `bra(label)` is a branch. `brx.idx(i, (a, b, c))` jumps to the
//!   label `i` picks of those taken together, through a table it declares before it.
//! - A kernel returns nothing: `ret()`, which the end of the body adds if control reaches it.
//!   A function kernels call, [`Kernel::func`], takes and returns PTX's types, `u32` and
//!   `f16x2` but not `pred`: `ret(v)` gives back what it returns, and one that never returns,
//!   `-> !`, ends each way out in `exit()`, `trap()` or a call of one that never returns.
//! - `call(r, f, (a, b))` calls the function `f`, of the prototype [`Kernel::callee`] gives,
//!   with `a` and `b`, and writes what it returns to `r`, or to nothing, `_`; `call(f, a)`
//!   passes one, and `call(f)` none. An argument is a variable of the parameter's type, as
//!   `ptxas` checks one, or a value. `mov.u64(fp, f)` puts the address of `f` in `fp`, which
//!   `call(r, fp, (a, b))` calls as the prototype the operands' types make, and
//!   `call(r, fp, (a, b), (f, g))` as one of the functions taken together last, checked
//!   against each.
//!
//! What an instruction needs of PTX and of the GPU, its [`Needs`], the kernel needs.

use std::collections::{BTreeMap, BTreeSet};

use kernite_build::{Requirement, Unfinished};
use kernite_compile::ENTERS_MIDDLE;
use kernite_core::Width::{W8, W16, W32, W64, W128};
use kernite_core::{
    Access, Arg, Base, Class, Flow, Inst, Item, Label, Mem, Operand, PReg, Program, RegInfo, Signature, VReg, Width,
};
use kernite_lang::{Fault, Guard, Operand as Given, Span, Target, with_article};

use crate::call::{NO_PRED, Prototype, Returns, fits_param, formal};
use crate::entry::{Entry, Op, Param};
use crate::forms::{self, Bound, Check, Count, Imm, Part, Role, Space, Spec, TyRef};
use crate::needs::Needs;
use crate::numbers::{self, Numbers, Record, Step};
use crate::safety;
use crate::statics::{Memory, Static, shape};
use crate::traffic;
use crate::ty::{Kind, Ty};
use crate::var::Var;

/// The line before a kernel with no `unsafe` that waits for the grids before it on its stream, by
/// `griddepcontrol.wait`, before each access of global memory, on every way to it: kernite-cuda's `Module::load` puts
/// no wait of its own first in such a kernel, which it starts early as it is.
const WAITS_FIRST: &str = "Waits for the grids before it, at griddepcontrol.wait, before it reaches global memory.";

/// Shared memory a kernel declares, at most, beside what the launch gives it: 48 KB.
const SHARED: u64 = 48 << 10;

/// Local memory a thread has, at most: 512 KB.
const LOCAL: u64 = 512 << 10;

/// What following a kernel's numbers gives: what its listing says its memory moves, what each launch of it must hold,
/// and its certificate.
type Followed = (Vec<String>, Vec<Requirement>, Option<String>);

/// A kernel being written in the language, for PTX.
pub struct Kernel {
    /// What the source calls it, for messages: `saxpy`, or `tile::<4>` for an instance. Its
    /// program is called by its symbol, as PTX names it.
    name: String,
    pub(crate) p: Program<Op>,
    params: Vec<Param>,
    regs: Vec<(String, Ty)>,
    taken: BTreeSet<String>,
    memory: Vec<Memory>,
    /// Each memory's variable, and its type as declared: `shared<[f32; 256], 16>`.
    declared: Vec<(String, String)>,
    /// The names memory has taken, with the kernel's own and its parameters'.
    named: BTreeSet<String>,
    /// The bytes of shared and of local memory declared so far, each aligned as declared.
    shared: u64,
    local: u64,
    partial: Vec<Partial>,
    needs: Needs,
    /// The tables declared so far: of labels `brx.idx` jumps through, of call targets, and
    /// prototypes.
    tables: usize,
    /// For a function, what it returns; `None` for a kernel.
    func: Option<Returns>,
    /// The functions it may name: each one it calls, and the kernels, whose addresses it
    /// takes.
    callees: Vec<Named>,
    /// Those it named, each once, by their symbols.
    calls: Vec<String>,
    /// Whether it took the address of one, or called through one.
    indirect: bool,
    /// The names ptxas gives the parameters of the functions it makes of the instructions, each once, with the first
    /// instruction that has it.
    helpers: Vec<(&'static str, String)>,
    /// The module's memory it may name.
    statics: Vec<Static>,
    /// The module's memory it names that is outside the module: the variable that holds the address of each, by
    /// [`VReg::id`], and the constant memory the module has that address in.
    outside: Vec<(usize, String)>,
    /// Whether every launch runs each block of its grid at once, so that it may wait for its
    /// grid.
    cooperative: bool,
    /// Its tuning directives as PTX writes them, `.maxntid 16, 16`.
    directives: Vec<String>,
    /// The registers a thread starts with, where its directives say them.
    registers: Option<i128>,
    /// Each variable the source declares in a register, and where: what goes wrong with it
    /// when the program is checked is placed there.
    pub(crate) decls: Vec<(VReg, Span)>,
    /// Where the instruction that `inst` is given next is, and its operands, as [`Target::inst_at`] tells.
    at: Span,
    operands_at: Vec<Span>,
    /// Where the `fn` names the kernel.
    pub(crate) start: Span,
    /// Each instruction of a kernel, by its place in the body, that has a mask of lanes known now
    /// leaving out lane 0 and no guard, with where it is and why it is refused if thread 0 runs it.
    pub(crate) masks: Vec<(usize, Span, String)>,
    /// Each instruction of a kernel, by its place in the body, where a thread may end or never
    /// come back while others go on: a guarded `ret`, `exit` or `trap`, or a call.
    pub(crate) leaves: Vec<usize>,
    /// What the kernel's numbers start from, its pointers, and what each launch must hold.
    numbers: Numbers,
    /// Each instruction and call of the body, by its item, as what follows its numbers reads it.
    records: BTreeMap<usize, Record>,
    /// Whether the kernel has no `unsafe`, and so is proved safe once it is all in.
    safe: bool,
}

/// What a kernel makes of a function or a kernel of its module, which it may name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Callee {
    /// A function `extern "ptx-func"`, which it calls, and which takes and gives back what the
    /// prototype says.
    Calls(Prototype),
    /// A kernel, whose address it takes for the GPU to launch it.
    Kernel,
    /// A function that does not compile, which says why where it is declared.
    Broken,
}

/// A function or a kernel that a kernel may name: by what the source calls it, as an operand
/// names it, and by its symbol in PTX; and what the kernel makes of it.
struct Named {
    name: String,
    symbol: String,
    callee: Callee,
}

/// A write under a guard, which leaves what was there where the guard does not hold. It is
/// taken for a write while nothing reads the variable but under the same guard: a read under
/// another, or after the guard changes, may find what was there before, so then the write
/// reads it too; unless a later write under the read's guard is what the read finds. A write
/// under the opposite guard, the other side of `if p { .. } else { .. }`, makes the two a
/// write on every path.
struct Partial {
    var: VReg,
    /// The guard, while it holds as it did; `None` once it is written again, or once control
    /// can come from elsewhere.
    side: Option<(VReg, bool)>,
    /// The instruction, by its place in the body, and the operand among its arguments.
    at: usize,
    arg: usize,
}

/// An instruction's operands written out: their text, what they read and write, what they need, the labels of a table
/// it jumps through, and the functions it names; and as they are written, how many are addresses so far, the bytes the
/// instruction reaches at once at each, and whether they are those in brackets, where a register is of the type the
/// form says, though `+wide` lets the others be wider.
#[derive(Default)]
struct Written {
    texts: Vec<String>,
    args: Vec<Arg<VReg>>,
    needs: Needs,
    table: Vec<u32>,
    funcs: Vec<String>,
    addrs: usize,
    reach: u64,
    inside: bool,
    /// Whether a mask of lanes known now leaves out lane 0.
    no_lane_0: bool,
    /// The register of a vector that an error is at, where it is at one, by position.
    part: Option<usize>,
}

/// Why operands are not those of a form.
enum Miss {
    /// There are too few or too many: it takes from the first to the second.
    Count(usize, usize),
    /// One is wrong: how many before it were right, whether it has the shape the form wants
    /// there, and what is wrong.
    At(usize, bool, Fault),
}

/// The variables `args` write, by their places among the kernel's.
fn written(args: &[Arg<VReg>]) -> Vec<u32> {
    let writes = |a: &Arg<VReg>| match (a.operand, a.access) {
        (Operand::Reg(r, _), Access::Write | Access::ReadWrite) => Some(r.id),
        _ => None,
    };
    args.iter().filter_map(writes).collect()
}

impl Kernel {
    /// An empty kernel called `name` in messages, and `symbol` in PTX: what
    /// [`symbol`](crate::symbol) writes for it.
    pub fn new(name: impl Into<String>, symbol: impl Into<String>) -> Self {
        let symbol = symbol.into();
        Kernel {
            name: name.into(),
            named: BTreeSet::from([symbol.clone()]),
            p: Program {
                name: symbol,
                signature: Signature { params: vec![], result: None },
                regs: vec![],
                params: vec![],
                results: vec![],
                pinned: vec![],
                body: vec![],
                slots: vec![],
                consts: vec![],
                funcs: vec![],
                statics: vec![],
            },
            params: vec![],
            regs: vec![],
            taken: BTreeSet::new(),
            memory: vec![],
            declared: vec![],
            shared: 0,
            local: 0,
            partial: vec![],
            needs: Needs::default(),
            tables: 0,
            func: None,
            callees: vec![],
            calls: vec![],
            indirect: false,
            helpers: vec![],
            statics: vec![],
            outside: vec![],
            cooperative: false,
            directives: vec![],
            registers: None,
            decls: vec![],
            at: Span::default(),
            operands_at: vec![],
            start: Span::default(),
            masks: vec![],
            leaves: vec![],
            numbers: Numbers::new(),
            records: BTreeMap::new(),
            safe: false,
        }
    }

    /// An empty function called `name` in messages, and `symbol` in PTX, which kernels call: a
    /// `.func`, which returns nothing until [`Target::result`] says what it returns.
    pub fn func(name: impl Into<String>, symbol: impl Into<String>) -> Self {
        let mut f = Kernel::new(name, symbol);
        f.named.insert(format!("{}_retval", f.p.name));
        f.func = Some(Returns::Nothing);
        f
    }

    /// Lets the kernel name `name`, which is `symbol` in PTX: a function it calls, or a kernel,
    /// whose address it takes for the GPU to launch it, as `callee` says.
    pub fn callee(&mut self, name: impl Into<String>, symbol: impl Into<String>, callee: Callee) {
        let symbol = symbol.into();
        self.named.insert(symbol.clone());
        self.callees.push(Named { name: name.into(), symbol, callee });
    }

    /// Lets the kernel name `s`, memory of the module's, by its name in the source, as it names
    /// memory it declares: in its state space, as far as its end.
    pub fn module_memory(&mut self, s: &Static) {
        self.named.insert(s.memory.name.clone());
        self.statics.push(s.clone());
    }

    /// Makes the kernel cooperative: every launch of it runs each block of its grid at once, so
    /// that the blocks may wait for each other, as `grid.sync()` waits. A GPU launches a kernel
    /// so from Pascal's on, `sm_60`, which the kernel needs.
    pub fn cooperative(&mut self) {
        self.cooperative = true;
        self.needs = self.needs.and(Needs { ptx: 50, sm: 60, ..Needs::default() });
    }

    /// Makes the kernel one with no `unsafe`, which kernite proves safe: an instruction that it cannot follow is an
    /// error where it is, one that it cannot prove safe an error once the kernel is all in, and what each launch must
    /// hold is in the [`Entry`].
    pub fn safe(&mut self) {
        self.safe = true;
    }

    /// The kernel as written, once [`kernite_compile::check`] has taken it: an error where a kernel with no `unsafe`
    /// cannot be proved safe.
    pub fn finish(mut self) -> Result<Entry, Unfinished> {
        // What a kernel's memory moves is said of the kernels, not of the functions they call, which are not proved
        // either.
        let (report, requires, certificate) = match self.func {
            None => self.followed()?,
            Some(_) => (vec![], vec![], None),
        };
        // The module's memory the module declares.
        let memory = self.memory.into_iter().filter(|m| matches!(m.space, Space::Shared | Space::Local)).collect();
        Ok(Entry {
            name: self.name,
            at: self.start,
            program: self.p,
            params: self.params,
            regs: self.regs,
            memory,
            outside: self.outside,
            needs: self.needs,
            func: self.func,
            calls: self.calls,
            indirect: self.indirect,
            helpers: self.helpers,
            directives: self.directives,
            requires,
            report,
            certificate,
        })
    }

    /// Follows the kernel's numbers, and proves it if it is to be proved safe: what the listing says its memory moves,
    /// what each launch of it must hold, and its certificate.
    fn followed(&mut self) -> Result<Followed, Unfinished> {
        let unfinished = |records: &BTreeMap<usize, Record>, item: Option<usize>, fault: Fault| {
            let at = item.and_then(|item| records.get(&item)).and_then(|record| match record {
                // At the operand that is at fault, if one is, as `kernite-lang` places a fault.
                Record::Inst { at, operands, .. } => {
                    Some(fault.arg.and_then(|arg| operands.get(arg)).copied().unwrap_or(*at))
                }
                Record::Call { .. } => None,
            });
            Unfinished { at, message: fault.message }
        };
        if let Some(start) = self.registers {
            crate::tuning::resized(&self.p, &self.records, start)
                .map_err(|(item, fault)| unfinished(&self.records, item, fault))?;
        }
        // The numbers the threads of a block have the same are those of items that they all run as often, which kernite
        // knows once it follows them: it follows the kernel again with the items it took for so that are not.
        let mut parted = BTreeSet::new();
        let (traced, parts) = loop {
            let traced = numbers::trace(&self.p, &self.numbers, &self.records, (self.safe, &parted))
                .map_err(|e| unfinished(&self.records, None, Fault::new(e.to_string())))?;
            let parts = match &traced {
                Ok(traced) if self.safe => Some(
                    safety::parts(&self.records, traced)
                        .map_err(|(item, fault)| unfinished(&self.records, item, fault))?,
                ),
                _ => None,
            };
            let uncommon = traced.as_ref().ok().zip(parts.as_ref()).map(|(t, p)| p.uncommon(t)).unwrap_or_default();
            if uncommon.is_empty() {
                break (traced, parts);
            }
            parted.extend(uncommon);
        };
        let mut certified = None;
        let report = match traced {
            Ok(traced) => {
                if let Some(parts) = parts {
                    let proved = safety::prove(&self.records, &traced, parts, &mut self.numbers, &self.memory);
                    certified = Some(proved.map_err(|(item, fault)| unfinished(&self.records, item, fault))?);
                }
                traffic::report(&self.numbers, &self.records, &traced)
            }
            Err(jump) if self.safe => {
                return Err(unfinished(&self.records, Some(jump), safety::cannot("bra", ENTERS_MIDDLE)));
            }
            Err(_) => traffic::entered(&self.records),
        };
        let numbers = std::mem::replace(&mut self.numbers, Numbers::new());
        let requires = if self.safe { numbers.conditions.requires() } else { vec![] };
        // A kernel proved to wait for the grids before it before it reaches global memory says so first, so that
        // kernite-cuda starts it early as it is.
        let early = certified.as_ref().is_some_and(|(certificate, _)| certificate.waits_first());
        let report = early.then(|| WAITS_FIRST.to_string()).into_iter().chain(report).collect();
        let certificate = certified.map(|(certificate, proof)| certificate.lean(&self.name, &proof, &requires, true));
        Ok((report, requires, certificate))
    }

    /// A new variable, its register named after it, as `ident` writes it: with `_` after a
    /// special register's name, and then a number if another has the name.
    fn new_var(&mut self, name: &str, ty: Ty) -> VReg {
        let class = match ty {
            Ty::Pred => Class::Pred,
            Ty::F32 => Class::Float,
            _ => Class::Gpr,
        };
        let id = self.p.regs.len() as u32;
        self.p.regs.push(RegInfo { class, name: name.to_string() });
        let base = crate::naming::ident(name);
        let base = if forms::reserved(&base) { format!("{base}_") } else { base };
        let (mut reg, mut k) = (base.clone(), 1);
        while self.taken.contains(&reg) {
            reg = format!("{base}_{k}");
            k += 1;
        }
        self.taken.insert(reg.clone());
        self.regs.push((reg, ty));
        VReg { id, class }
    }

    /// The name of `reg` in the text. `new_var` gives each variable one as it makes it, so none is left without.
    fn reg(&self, reg: VReg) -> &str {
        self.regs.get(reg.id as usize).map_or("", |r| r.0.as_str())
    }

    /// The memory a variable names by its number: what it is, its name and its type as declared; or why there is
    /// none.
    fn memory_at(&self, i: usize) -> Result<(&Memory, &str, &str), String> {
        match (self.memory.get(i), self.declared.get(i)) {
            (Some(m), Some((name, ty))) => Ok((m, name, ty)),
            _ => Err(format!("a variable names memory {i}, and the kernel declares {}", self.memory.len())),
        }
    }

    /// What an instruction under `guard` starts with: `@%p `, `@!%p `, or nothing.
    fn guarded(&self, guard: Option<(VReg, bool)>) -> String {
        match guard {
            Some((pred, negated)) => format!("@{}%{} ", if negated { "!" } else { "" }, self.reg(pred)),
            None => String::new(),
        }
    }

    /// Memory declared as `let name: ty`, where `ty` is `space<args>`: `shared<[f32; 256], 16>`.
    fn new_memory(&mut self, name: &str, ty: &str, space: Space) -> Result<Var, String> {
        let (elem, bytes, align) = shape(ty, space.word())?;
        if bytes.is_none() && space != Space::Shared {
            return Err(format!(
                "`{ty}` has no size, which only shared memory may leave to the launch: `local<[{}; 64]>`",
                elem.name()
            ));
        }
        if bytes.is_none()
            && let Some((_, (other, _))) = self.memory.iter().zip(&self.declared).find(|(m, _)| m.bytes.is_none())
        {
            return Err(format!(
                "`{name}` would start where `{other}` does, after the memory with a size: a kernel has one \
                 `shared<[T]>`, which the launch gives"
            ));
        }
        if let Some(n) = bytes {
            let (had, most) = match space {
                Space::Shared => (&mut self.shared, SHARED),
                _ => (&mut self.local, LOCAL),
            };
            let all = had.next_multiple_of(align).saturating_add(n);
            if all > most {
                return Err(match space {
                    Space::Shared => format!(
                        "this makes the kernel's shared memory {all} bytes; it declares {} KB at most, and has more \
                         as `shared<[{}]>`, which the launch gives",
                        most >> 10,
                        elem.name()
                    ),
                    _ => format!("this makes a thread's local memory {all} bytes, and a thread has {} KB", most >> 10),
                });
            }
            *had = all;
        }
        // PTX predefines `WARP_SZ`. Memory without a size is the module's, after the kernel,
        // named as C++ names a function's static.
        let base = match bytes {
            None => crate::naming::local(&self.p.name, name),
            Some(_) if name == "WARP_SZ" => format!("{name}_"),
            Some(_) => crate::naming::ident(name),
        };
        let (mut text, mut k) = (base.clone(), 1);
        while self.named.contains(&text) {
            text = format!("{base}_{k}");
            k += 1;
        }
        self.named.insert(text.clone());
        self.memory.push(Memory { name: text, space, align, bytes });
        self.declared.push((name.to_string(), ty.to_string()));
        Ok(Var::Mem(self.memory.len() - 1))
    }

    /// Notes that a thread may end at the instruction pushed next, or never come back from it,
    /// while others go on: a guarded `ret`, `exit` or `trap`, or a call, which may run one. Those
    /// of a kernel are kept; a function is not looked at.
    fn may_leave(&mut self) {
        if self.func.is_none() {
            self.leaves.push(self.p.body.len());
        }
    }

    /// What a kernel with no `unsafe`, if it is one, refuses of the instruction `i` where it is: an instruction that
    /// the proof does not follow, and local memory it declares, or the module's memory, which a kernel that names is an
    /// `unsafe fn`.
    fn refuse(&self, i: &Step) -> Result<(), Fault> {
        if !self.safe {
            return Ok(());
        }
        for (at, m) in i.args.iter().enumerate().filter_map(|(at, a)| Some((at, safety::memory(a)?))) {
            let what = match self.memory.get(m).map(|m| m.space) {
                Some(Space::Shared) => continue,
                Some(Space::Local) => "local memory, which kernite does not follow",
                _ => "memory of the module's, which every kernel and the host reach",
            };
            let v = self.declared.get(m).map_or("", |d| d.0.as_str());
            return Err(Fault::at(at, format!("`{v}` is {what}, so a kernel that names it is an `unsafe fn`")));
        }
        match safety::follows(&i.name, i.bound.form.op) {
            true => Ok(()),
            false => Err(safety::refused(&i.name, i.bound.form.op)),
        }
    }

    /// Adds the instruction, under the predicate `guard` if there is one, held or not; keeping
    /// account of the writes under guards.
    fn push(&mut self, line: String, args: Vec<Arg<VReg>>, guard: Option<(VReg, bool)>, flow: Flow) {
        let at = self.p.body.len();
        let side = guard;
        let reads: Vec<VReg> = args.iter().flat_map(Arg::reads).chain(guard.map(|(pred, _)| pred)).collect();
        // Where the guard holds, what a write under it left is what a read under it finds,
        // and nothing written before.
        let last: Vec<(VReg, usize)> = reads
            .iter()
            .filter_map(|&r| {
                Some((r, self.partial.iter().rposition(|w| w.var == r && w.side == side && side.is_some())?))
            })
            .collect();
        let body = &mut self.p.body;
        let mut k = 0;
        self.partial.retain(|w| {
            k += 1;
            let covered = last.iter().any(|&(r, j)| r == w.var && k <= j + 1);
            let stale = !covered && reads.contains(&w.var) && (w.side.is_none() || w.side != side);
            if stale
                && let Some(Item::Inst(inst)) = body.get_mut(w.at)
                && let Some(arg) = inst.args.get_mut(w.arg)
            {
                arg.access = Access::ReadWrite;
            }
            !stale
        });
        for (i, a) in args.iter().enumerate() {
            let Some(var) = a.writes() else { continue };
            match side {
                Some((pred, negated))
                    if !self.partial.iter().any(|w| w.var == var && w.side == Some((pred, !negated))) =>
                {
                    self.partial.push(Partial { var, side, at, arg: i });
                }
                _ => self.partial.retain(|w| w.var != var),
            }
            for w in &mut self.partial {
                if w.side.is_some_and(|(p, _)| p == var) {
                    w.side = None;
                }
            }
        }
        let implicit = guard.map(|(pred, _)| Arg { operand: Operand::Reg(pred, W32), access: Access::Read });
        self.p.body.push(Item::Inst(Inst {
            op: Op(line, self.at),
            args,
            implicit: implicit.into_iter().collect(),
            flow,
            clobbers: vec![],
        }));
    }

    /// `args` as the operands of `b`, the form of the instruction `name`.
    fn operands(&self, b: &Bound, name: &str, args: &[Given<Var>]) -> Result<Written, Miss> {
        let specs: Vec<&Spec> = b.form.operands.iter().filter(|s| s.when.is_none_or(|w| b.has(w))).collect();
        let least = specs.iter().filter(|s| !s.optional).count();
        if !(least..=specs.len()).contains(&args.len()) {
            return Err(Miss::Count(least, specs.len()));
        }
        let mut w = Written { reach: reach(b, args), ..Written::default() };
        for (i, (spec, a)) in specs.iter().zip(args).enumerate() {
            let text = self
                .operand(b, spec, a, name, &mut w)
                .map_err(|m| Miss::At(i, shaped(b, spec, a), Fault { part: w.part, ..Fault::at(i, m) }))?;
            w.texts.push(text);
            w.needs = w.needs.and(spec.needs);
        }
        // PTX leaves undefined an index past the labels, where ptxas 13.5 jumps to the first.
        if let Some(i) = specs.iter().position(|s| s.role == Role::Labels).and_then(|l| l.checked_sub(1))
            && let Some(&Given::Int(x)) = args.get(i)
            && !(0..w.table.len() as i128).contains(&x)
        {
            let m = match w.table.len() {
                1 => format!("`{name}` takes 0 here, the index of its one label; not {x}"),
                n => format!("`{name}` takes 0 to {} here, the index of one of its {n} labels; {x} is not one", n - 1),
            };
            return Err(Miss::At(i, true, Fault::at(i, m)));
        }
        // A policy's primary size is part of its total, as the ISA has it, and ptxas 13.5
        // refuses more known now.
        if b.form.op == "createpolicy"
            && let [.., Given::Int(primary), Given::Int(total)] = args
            && read_as(Ty::U32, *primary) > read_as(Ty::U32, *total)
        {
            let i = args.len() - 2;
            let m = format!("`{name}` takes a primary size here no more than the total, {total}; {primary} is more");
            return Err(Miss::At(i, true, Fault::at(i, m)));
        }
        if b.form.checks.contains(&Check::Neg) {
            let negs: Vec<usize> =
                specs.iter().zip(args).enumerate().filter(|(_, (s, _))| s.neg).map(|(i, _)| i).collect();
            let negated = |i: usize| matches!(args.get(i), Some(Given::Neg(_)));
            if let &[x, y, z] = negs.as_slice()
                && negated(x) != negated(y)
                && negated(z)
            {
                let m = format!("`{name}` negates `a * b`, as `-a` or `-b` does, or `c`; not both");
                return Err(Miss::At(z, true, Fault::at(z, m)));
            }
        }
        Ok(w)
    }

    /// `a` as the operand `spec` of `b`, written out, with what it reads and writes added to
    /// `w`; or what is wrong with it.
    fn operand(&self, b: &Bound, spec: &Spec, a: &Given<Var>, name: &str, w: &mut Written) -> Result<String, String> {
        match (spec.role, a) {
            (Role::Label, Given::Label(l)) => {
                w.args.push(Arg { operand: Operand::Label(Label(*l)), access: Access::Read });
                Ok(format!("$L{l}"))
            }
            // The table is declared before the instruction, under the name it has here.
            (Role::Labels, Given::Vector(labels)) => {
                if labels.is_empty() {
                    return Err(format!(
                        "`{name}` jumps to one of labels taken together, at least one; this holds none"
                    ));
                }
                for l in labels {
                    let Given::Label(l) = l else {
                        return Err(format!(
                            "`{name}` jumps to one of labels taken together; this holds {}",
                            self.given(l)
                        ));
                    };
                    w.table.push(*l);
                    w.args.push(Arg { operand: Operand::Label(Label(*l)), access: Access::Read });
                }
                Ok(format!("$T{}", self.tables))
            }
            (Role::Handle, Given::List(items)) => self.handle(b, spec, items, name, w),
            (Role::Handle, &Given::Mem(kernite_lang::Mem { base: Some(v), index: None, disp: 0 })) => {
                self.handle(b, spec, &[Given::Var(v)], name, w)
            }
            (Role::Addr(access), Given::Mem(m)) => self.address(b, m, access, name, w),
            (Role::Addr(_), Given::Data(_)) => Err(format!(
                "`{name}` takes an address that starts at a variable, as `[p + 4]`; this is memory holding a value \
                 known now"
            )),
            (Role::Func, Given::Func(f)) => self.address_of(f, w),
            (Role::Imm(imm), Given::Int(x)) => known(imm, *x, name),
            (Role::Dst | Role::Src, _) => self.value(b, spec, a, name, w),
            (_, Given::Data(_)) => Err(format!("`{name}` takes a value as it is: `1.5`, not `[1.5]`")),
            (_, a) => Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
        }
    }

    /// `a` as the register operand `spec`: one, a few together, or two written at once.
    fn value(&self, b: &Bound, spec: &Spec, a: &Given<Var>, name: &str, w: &mut Written) -> Result<String, String> {
        let Some((second, optional)) = &spec.second else {
            return self.several(b, spec, a, name, w);
        };
        match a {
            Given::Pair(x, y) => {
                let x = self.several(b, spec, x, name, w)?;
                let y = self.several(b, second, y, name, w)?;
                w.needs = w.needs.and(second.needs);
                if x == "_" && y == "_" {
                    return Err(format!("`{name}` writes one of the two at least: `p | _` or `_ | q`"));
                }
                Ok(format!("{x}|{y}"))
            }
            _ if *optional => self.several(b, spec, a, name, w),
            _ => Err(format!("`{name}` writes two results at once, `p | q`; this is {}", self.given(a))),
        }
    }

    /// `a` as `spec`, as many registers as it takes together: braced, as PTX writes a fragment
    /// even of one, `{%r1}`, which may be given as one, `d`, or as one taken together, `(d,)`.
    fn several(&self, b: &Bound, spec: &Spec, a: &Given<Var>, name: &str, w: &mut Written) -> Result<String, String> {
        let n = b.count(spec);
        let braced = matches!(spec.count, Count::Fixed(_));
        if n == 1 && !braced {
            // ptxas leaves a register of a vector unwritten, but not the one of a name with
            // neither `.v2` nor `.v4`.
            if spec.count == Count::Vec && matches!(a, Given::Special(s) if s == "_") {
                return Err(format!(
                    "`{name}` writes its one result; `_` stands for one of a vector's, as `.v2` and `.v4` write"
                ));
            }
            // Nor does it store a special register but of a vector.
            if let Given::Special(s) = a
                && let Some(r) = forms::sreg(s).filter(|_| spec.count == Count::Vec && spec.sreg)
            {
                return Err(format!(
                    "`{name}` stores a special register as one of a vector's, as `.v2` and `.v4` store; `mov.{}` \
                     puts `{s}` in a variable",
                    r.ty.name()
                ));
            }
            return self.one(b, spec, a, name, w);
        }
        let parts = match a {
            Given::Vector(parts) if parts.len() == n => parts.as_slice(),
            Given::Vector(_) => return Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
            _ if n == 1 => std::slice::from_ref(a),
            _ => return Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
        };
        // An array's index, the lead, ptxas checks apart, and takes no `f16x2` for it: "Array index in the 'tex'
        // instruction has unexpected type". It takes one for an integer in the rest, as anywhere, and refuses it beside
        // an operand that does not go with it: the rule below.
        let lane = typed(b, spec, name)?;
        let mut texts = vec![];
        for (k, part) in parts.iter().enumerate() {
            let slot = spec.lead.filter(|_| k == 0).unwrap_or(lane);
            texts.push(match spec.lead {
                Some(t) if k == 0 => {
                    let index = Spec {
                        ty: Some(TyRef::Fixed(t)),
                        exact: true,
                        sreg: spec.sreg || spec.lead_sreg,
                        ..spec.clone()
                    };
                    self.one(b, &index, part, name, w)?
                }
                _ => self.one(b, spec, part, name, w)?,
            });
            // `mov.u32(n, gridid)` reads 32 of the 64 bits of `gridid`, and a vector takes a special register whole.
            // ptxas 13.5 refuses one of more bits than the operands of a vector, in `mov`, `mma`, `wmma`, the
            // coordinates of a surface, and the coordinates and the offsets of a texture: "Arguments mismatch for
            // instruction", and "Incompatible elements of vector expression" after a variable of another size. It takes
            // one as the data of `st` and `sust`, which take a register of more bits, and after a value known now,
            // `(1, gridid)`, in `mov`, in the accumulator of `mma`, and in coordinates and offsets, as it checks each
            // operand against its neighbour alone, which looks like a bug of its own: kernite refuses it. `one` has
            // taken the operand: where the vector takes no special register, or the instruction writes it, `one` says
            // so, of `gridid` as of any.
            if let Given::Special(s) = part
                && let Some(r) = forms::sreg(s).filter(|r| r.narrowed(slot, false) && !wider(b, w))
            {
                w.part = Some(k);
                let bits = slot.bits();
                return Err(format!(
                    "`{name}` takes the operands of a vector of {bits} bits; this is `{s}`, which has {} bits, and \
                     `mov.u{bits}` puts {bits} of them in a variable",
                    r.ty.bits()
                ));
            }
        }
        // ptxas 13.5 takes the operands of a vector that go together, as `Seen::apart` says, in `st`, `ld`, `ldu`,
        // `mov`, `suld.b`, `sust.b`, `sust.p`, `ldmatrix` and `mma`. It checks each against its neighbour alone, and
        // takes `st.global.v4.b32 [%rd1], {%f1, %b1, %i1, %i1};`, an `f32` and a `u32` with a `b32` between, as it
        // takes `{%h1, %b1, %r1, %r1}`, an `f16x2` and a `u32` with one, and `{%f1, %b1, 1, 1}`: that looks like a bug
        // of its own, and kernite checks each against each before it. The lead, an array's index, ptxas checks apart.
        let seen: Vec<(usize, Seen)> = parts
            .iter()
            .zip(&texts)
            .enumerate()
            .skip(usize::from(spec.lead.is_some()))
            .filter_map(|(k, (p, text))| Some((k, Seen::of(p, text, lane)?)))
            .collect();
        // A half known now is written as its bits, an integer, and the error says so: it is no `f16` beside an `f16`.
        let named = |k: usize, end: &str| match parts.iter().zip(&texts).nth(k) {
            Some((p @ (Given::F16(_) | Given::Bf16(_)), text)) => {
                format!("{}, written as the integer {text}{end}", self.given(p))
            }
            Some((p, _)) => self.given(p),
            None => String::new(),
        };
        for (i, &(k, this)) in seen.iter().enumerate() {
            if let Some((j, why)) = seen.iter().take(i).find_map(|&(j, that)| Some((j, this.apart(that)?))) {
                w.part = Some(k);
                return Err(format!("`{name}` {why}; this is {} beside {}", named(k, ","), named(j, "")));
            }
        }
        if texts.iter().all(|t| t == "_") {
            return Err(format!("`{name}` writes one of them at least"));
        }
        if spec.one_var && parts.iter().all(is_value) {
            return Err(format!("`{name}` takes values known now among these only beside a variable"));
        }
        Ok(format!("{{{}}}", texts.join(", ")))
    }

    /// `a` as one register of `spec`: a variable, or what else `spec` lets it be.
    fn one(&self, b: &Bound, spec: &Spec, a: &Given<Var>, name: &str, w: &mut Written) -> Result<String, String> {
        if spec.role == Role::Dst && spec.ty.is_none() {
            return match a {
                Given::Special(s) if s == "_" => Ok("_".into()),
                _ => Err(format!("`{name}` gives back no result here, which it writes `_`")),
            };
        }
        let t = typed(b, spec, name)?;
        let write = spec.role == Role::Dst;
        let var = |reg: VReg, ty: Ty, w: &mut Written| {
            let access = if write { Access::Write } else { Access::Read };
            w.args.push(Arg { operand: Operand::Reg(reg, width(ty)), access });
            format!("%{}", self.reg(reg))
        };
        match a {
            Given::Var(v @ (Var::Reg { reg, ty } | Var::Part { reg, ty, .. })) => {
                let part = match v {
                    Var::Part { part, .. } => Some(*part),
                    _ => None,
                };
                match (spec.part, part) {
                    (None, Some(p)) => {
                        return Err(format!("`{name}` takes a whole variable here; this is a part of one, `.{p}`"));
                    }
                    (Some(sel), Some(p)) if !sel.takes(p) => {
                        return Err(format!("`{name}` takes {}; `.{p}` is not one", sel.what()));
                    }
                    _ => {}
                }
                let fits = |ty: Ty| if wider(b, w) { ty.fits_wide(t) } else { ty.fits(t) };
                // ptxas 13.5 takes an `f16x2` for an integer, and reads its 32 bits as a `u32`'s, unless the operand
                // is `exact`; and an `exact` one of bits takes a variable of bits alone, as a packed float of 8 bits
                // or fewer is kept in.
                let alone = spec.exact && t.kind() == Kind::Bit && ty.decl().kind() != Kind::Bit;
                if alone || (!fits(*ty) && !(*ty == Ty::F16x2 && !spec.exact && fits(Ty::U32))) {
                    return Err(format!(
                        "`{name}` wants {} variable; this is {}",
                        with_article(t.name()),
                        with_article(ty.name())
                    ));
                }
                let text = var(*reg, *ty, w);
                Ok(match part {
                    Some(p) => format!("{text}.{p}"),
                    None => text,
                })
            }
            Given::Var(Var::Mem(i)) => {
                let (m, v, _) = self.memory_at(*i)?;
                if !spec.memory || write {
                    let mov = if m.space == Space::Global { "mov.u64" } else { "mov.u32" };
                    return Err(format!(
                        "`{name}` takes no memory as an operand: `{mov}(a, {v})` puts the address of `{v}` in `a`, \
                         and `[{v}]` is what it holds"
                    ));
                }
                if b.space() != Space::Generic && b.space() != m.space {
                    return Err(format!(
                        "`{name}` takes the address of {} memory; `{v}` is {} memory",
                        b.space().noun(),
                        m.space.noun()
                    ));
                }
                // ptxas 13.5 refuses a global address in 32 bits: "32-Bit compilation is no
                // longer supported".
                if m.space == Space::Global && t.bits() != 64 {
                    return Err(format!(
                        "`{name}` puts a global address in {} bits; it is 64, `mov.u64(a, {v})`",
                        t.bits()
                    ));
                }
                Ok(m.name.clone())
            }
            Given::Special(s) if s == "_" => match spec.sink {
                true => Ok("_".into()),
                false => Err(format!("`{name}` has no result here that it may leave unwritten, `_`")),
            },
            Given::Special(s) => match forms::sreg(s) {
                None => match forms::beyond(s) {
                    Some(why) => Err(format!("`{s}` is a special register of PTX's that kernite does not read: {why}")),
                    None => Err(format!("`{s}` is not defined")),
                },
                Some(_) if write => {
                    Err(format!("`{name}` writes a variable; `{s}` is a special register, which it reads"))
                }
                Some(r) if !spec.sreg => Err(format!("`{name}` reads no special register; `mov.{}` does", r.ty.name())),
                Some(r) if !r.read_as(t, wider(b, w), spec.count != Count::One) => {
                    Err(format!("`{name}` reads {}; `{s}` is {}", with_article(t.name()), with_article(r.ty.name())))
                }
                Some(r) => {
                    w.needs = w.needs.and(r.needs);
                    Ok(format!("%{s}"))
                }
            },
            Given::Not(p) if spec.not && t == Ty::Pred => match **p {
                Given::Var(Var::Reg { reg, ty: Ty::Pred }) => Ok(format!("!{}", var(reg, Ty::Pred, w))),
                _ => Err(format!("`{name}` reads a predicate inverted, `!p`; this is {} inverted", self.given(p))),
            },
            Given::Not(_) => Err(format!("`{name}` takes no operand inverted")),
            Given::Neg(v) if spec.neg => match **v {
                // ptxas 13.5 refuses an `f16x2` negated for an integer: "Illegal argument to unary minus".
                Given::Var(Var::Reg { .. } | Var::Part { .. }) => {
                    let negated = Spec { exact: true, ..spec.clone() };
                    Ok(format!("-{}", self.one(b, &negated, v, name, w)?))
                }
                _ => Err(format!("`{name}` negates a variable, `-a`; this is {} negated", self.given(v))),
            },
            Given::Neg(_) => Err(format!("`{name}` takes no operand negated")),
            Given::Data(_) => Err(format!("`{name}` takes a value as it is: `1.5`, not `[1.5]`")),
            Given::Int(_) | Given::F32(_) | Given::F64(_) | Given::F16(_) | Given::Bf16(_)
                if write || spec.reg_only =>
            {
                Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a)))
            }
            Given::Int(x) if spec.fraction => match x {
                1 => int(t, 1, name),
                _ => Err(fraction(name, spec.step, x)),
            },
            Given::Int(x) => {
                let v = read_as(t, *x);
                if let Some((lo, hi)) = spec.range
                    && !(i128::from(lo)..=i128::from(hi)).contains(&v)
                {
                    return Err(format!("`{name}` takes {lo} to {hi} here; {x} is not one of them"));
                }
                if let Some(step) = spec.step
                    && v % i128::from(step) != 0
                {
                    return Err(format!("`{name}` takes a multiple of {step} here; {x} is not one"));
                }
                if let Some(mask) = spec.mask
                    && v & !i128::from(mask) != 0
                {
                    let x = if v < 0 { x.to_string() } else { format!("{v:#x}") };
                    return Err(format!("`{name}` takes no bits here but those of {mask:#x}; {x} has others"));
                }
                w.no_lane_0 |= spec.lanes && v & 1 == 0;
                int(t, *x, name)
            }
            Given::F32(x)
                if spec.fraction
                    && !(*x > 0.0 && *x <= 1.0 && spec.step.is_none_or(|n| (x * n as f32).fract() == 0.0)) =>
            {
                Err(fraction(name, spec.step, x))
            }
            Given::F32(x) => match t {
                Ty::F32 | Ty::B32 => Ok(format!("0f{:08X}", x.to_bits())),
                Ty::F64 => Err(format!("`{name}` wants an `f64`; {x} is an `f32`: `{x}f64`")),
                _ if t.kind() == Kind::Float => Err(half(t, name)),
                _ => Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
            },
            Given::F64(x) => match t {
                Ty::F64 | Ty::B64 => Ok(format!("0d{:016X}", x.to_bits())),
                Ty::F32 => Err(format!("`{name}` wants an `f32`; {x}f64 is an `f64`")),
                _ if t.kind() == Kind::Float => Err(half(t, name)),
                _ => Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
            },
            Given::F16(x) | Given::Bf16(x) => match t {
                Ty::B16 => Ok(format!("0x{x:04X}")),
                _ if t.kind() == Kind::Float => Err(half(t, name)),
                _ => Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
            },
            a => Err(format!("`{name}` wants {}; this is {}", describe(b, spec), self.given(a))),
        }
    }

    /// `items`, in brackets, as the texture or surface `spec` is: its handle, and the
    /// coordinates in it where it takes them.
    fn handle(
        &self,
        b: &Bound,
        spec: &Spec,
        items: &[Given<Var>],
        name: &str,
        w: &mut Written,
    ) -> Result<String, String> {
        if items.len() != spec.inner.len() {
            let these = match items.len() {
                1 => "1 operand".into(),
                n => format!("{n} operands"),
            };
            return Err(format!("`{name}` wants {}; this is {these} in brackets", describe(b, spec)));
        }
        w.inside = true;
        let texts: Result<Vec<String>, String> =
            spec.inner.iter().zip(items).map(|(s, a)| self.several(b, s, a, name, w)).collect();
        w.inside = false;
        Ok(format!("[{}]", texts?.join(", ")))
    }

    /// The address `m`, in the state space `b` names in its place.
    fn address(
        &self,
        b: &Bound,
        m: &kernite_lang::Mem<Var>,
        access: Access,
        name: &str,
        w: &mut Written,
    ) -> Result<String, String> {
        if m.index.is_some() {
            return Err(format!(
                "`{name}` takes an address of a variable and a displacement; work out `p + 4 * i` first, as \
                 `mad.wide.u32(a, i, 4, p)` does"
            ));
        }
        let space = b.spaces().get(w.addrs).copied().unwrap_or(Space::Generic);
        w.addrs += 1;
        let wide = b.wide(space);
        let (base, ty) = match m.base {
            // ptxas takes an address known now of local memory, `[256]`, as PTX's ISA has it;
            // but ptxas lays out local memory, for the kernel's variables and for its own, so
            // what lies at one is no variable's.
            None => {
                let bits = if wide { "a 64-bit" } else { "a" };
                return Err(format!("`{name}` takes an address that starts at {bits} variable"));
            }
            Some(Var::Mem(i)) => return self.symbol(i, m.disp, space, w.reach, access, name),
            Some(Var::Part { part, .. }) => {
                return Err(format!("`{name}` takes an address in a whole variable; this is a part of one, `.{part}`"));
            }
            Some(Var::Reg { reg, ty }) => (reg, ty),
        };
        if matches!(ty.decl().kind(), Kind::Float | Kind::Pred) {
            return Err(format!(
                "`{name}` takes an address in an integer variable; this is {}",
                with_article(ty.name())
            ));
        }
        if wide && ty.bits() != 64 {
            return Err(format!("`{name}` takes an address in a 64-bit variable; this is {}", with_article(ty.name())));
        }
        if !wide && !matches!(ty.bits(), 32 | 64) {
            return Err(format!("`{name}` takes an address in 32 bits or 64; this is {}", with_article(ty.name())));
        }
        let disp = i32::try_from(m.disp).map_err(|_| format!("{} bytes are too far for an address", m.disp))?;
        let mem = Mem { base: Base::Reg(base), index: None, disp, width: W32 };
        w.args.push(Arg { operand: Operand::Mem(mem), access });
        Ok(match disp {
            0 => format!("[%{}]", self.reg(base)),
            d => format!("[%{}+{d}]", self.reg(base)),
        })
    }

    /// The address `disp` bytes into memory `i`, where `name` reaches `size` bytes at once in
    /// `space`. PTX leaves undefined what reaches memory by its name but in its state space,
    /// and an address that is no multiple of the bytes reached at once; and what lies past the
    /// memory is not its.
    fn symbol(
        &self,
        i: usize,
        disp: i64,
        space: Space,
        size: u64,
        access: Access,
        name: &str,
    ) -> Result<String, String> {
        let (m, v, ty) = self.memory_at(i)?;
        let verb = match access {
            Access::Write => "writes",
            Access::ReadWrite => "reads and writes",
            Access::Read | Access::Ignored => "reads",
        };
        let (noun, word) = (m.space.noun(), m.space.word());
        match space {
            s if s == m.space => {}
            Space::Generic => {
                return Err(format!(
                    "`{name}` {verb} at a generic address; `{v}` is {noun} memory, which an instruction reaches by \
                     its name only as `.{word}`"
                ));
            }
            s => return Err(format!("`{name}` {verb} {} memory; `{v}` is {noun} memory", s.noun())),
        }
        let at = match disp {
            0 => format!("[{v}]"),
            d if d < 0 => format!("[{v} - {}]", d.unsigned_abs()),
            d => format!("[{v} + {d}]"),
        };
        if disp < 0 {
            return Err(format!("`{name}` {verb} at `{at}`, before `{v}` starts"));
        }
        if let Some(n) = m.bytes
            && disp.unsigned_abs() + size > n
        {
            return Err(format!("`{name}` {verb} {size} bytes at `{at}`, past the end of `{v}`, {n} bytes"));
        }
        if m.align < size {
            let stem = ty.trim_suffix('>');
            let stem = match stem.rsplit_once(", ") {
                Some((stem, align)) if align.parse::<u64>().is_ok() => stem,
                _ => stem,
            };
            return Err(format!(
                "`{name}` {verb} {size} bytes at once, at an address that is a multiple of {size}; `{v}` is at a \
                 multiple of {}: `{stem}, {size}>`",
                m.align
            ));
        }
        if !disp.unsigned_abs().is_multiple_of(size) {
            return Err(format!(
                "`{name}` {verb} {size} bytes at once, at an address that is a multiple of {size}; `{at}` is not one"
            ));
        }
        Ok(match disp {
            0 => format!("[{}]", m.name),
            d => format!("[{}+{d}]", m.name),
        })
    }

    /// The address of the function or the kernel `f`, which `mov` puts in a variable.
    fn address_of(&self, f: &str, w: &mut Written) -> Result<String, String> {
        let named = self.callee_of(f)?;
        match named.callee {
            Callee::Calls(_) => {}
            // A kernel's address is for the GPU to launch it, as CUDA's dynamic parallelism
            // does from Kepler's sm_35 on.
            Callee::Kernel => {
                w.needs = w.needs.and(Needs { ptx: 31, sm: 35, ..Needs::default() });
            }
            Callee::Broken => return Err(format!("`{f}` does not compile, so no kernel names it")),
        }
        w.funcs.push(named.symbol.clone());
        Ok(named.symbol.clone())
    }

    /// The function or the kernel `f`, which the kernel may name; or why it may name none
    /// such.
    fn callee_of(&self, f: &str) -> Result<&Named, String> {
        match self.callees.iter().find(|c| c.name == f) {
            Some(callee) => Ok(callee),
            None => Err(format!("`{f}` is no function of PTX's: a kernel calls those `extern \"ptx-func\"`")),
        }
    }

    /// The prototype of `f`, a function the kernel calls by its operand `at`, and its symbol;
    /// or why it calls no such function.
    fn called(&self, f: &str, at: usize) -> Result<(&Prototype, &str), Fault> {
        let named = self.callee_of(f).map_err(|m| Fault::at(at, m))?;
        match &named.callee {
            Callee::Calls(proto) => Ok((proto, &named.symbol)),
            Callee::Kernel => {
                Err(Fault::at(at, format!("`{f}` is a kernel, which the host launches; `call` calls a function")))
            }
            Callee::Broken => Err(Fault::at(at, format!("`{f}` does not compile, so no kernel calls it"))),
        }
    }

    /// `call`: of a function of the module by its name, `call(r, f, (a, b))`, or of the one
    /// at the address in a variable, `call(r, fp, (a, b))`, as the prototype its operands'
    /// types make, or as one of the functions taken together last, `call(fp, a, (f, g))`.
    fn call(&mut self, name: &str, args: &[Given<Var>], guard: Option<(VReg, bool)>) -> Result<(), Fault> {
        if name != "call" && name != "call.uni" {
            return Err(Fault::new(format!(
                "PTX's `call` is `call`, or `call.uni` where the threads of a warp all call the same function; not \
                 `{name}`"
            )));
        }
        let shape = "`call` is `call(f, (a, b))`, or `call(r, f, (a, b))` for a function that returns a value, \
                     `f` a function of the module or a variable that holds the address of one";
        let (rest, targets): (&[Given<Var>], Option<Vec<&str>>) = match args.split_last() {
            Some((Given::Vector(fs), rest)) if !fs.is_empty() && fs.iter().all(|f| matches!(f, Given::Func(_))) => {
                let targets = fs.iter().filter_map(|f| if let Given::Func(f) = f { Some(f.as_str()) } else { None });
                (rest, Some(targets.collect()))
            }
            _ => (args, None),
        };
        let at = rest.iter().position(|a| matches!(a, Given::Func(_)));
        let (result, (callee, called), passed) = match (at, rest) {
            (Some(0) | None, [f] | [f, _]) => (None, (0, f), rest.get(1)),
            (Some(1), [r, f] | [r, f, _]) | (None, [r, f, _]) => (Some(r), (1, f), rest.get(2)),
            (Some(i), _) if i < 2 => return Err(Fault::new(shape)),
            (Some(i), _) => return Err(Fault::at(i, shape)),
            (None, _) => return Err(Fault::new(shape)),
        };
        let passed: Vec<&Given<Var>> = match passed {
            None => vec![],
            Some(Given::Vector(xs)) => xs.iter().collect(),
            Some(a) => vec![a],
        };
        let at_args = callee + 1;
        let mut reads = vec![];
        let mut line = String::new();
        let (target, (r, a), table, flow) = match (called, &targets) {
            (Given::Func(f), None) => {
                let (proto, symbol) = self.called(f, callee)?;
                let texts = self.passing(f, proto, &passed, result, &mut reads, at_args)?;
                let flow = match (proto.returns, guard) {
                    (Returns::Never, None) => Flow::Return,
                    _ => Flow::Next,
                };
                let symbol = symbol.to_string();
                self.named_fn(&symbol);
                (symbol, texts, None, flow)
            }
            (Given::Func(f), Some(_)) => {
                return Err(Fault::at(
                    callee,
                    format!(
                        "`call` names the function it calls, `{f}`, or takes its address from a variable, of one \
                         of the functions taken together last; not both"
                    ),
                ));
            }
            (fp, targets) => {
                let fp = match fp {
                    Given::Var(Var::Reg { reg, ty })
                        if matches!(ty.decl().kind(), Kind::Bit | Kind::Unsigned | Kind::Signed)
                            && matches!(ty.bits(), 32 | 64) =>
                    {
                        reads.push(Arg { operand: Operand::Reg(*reg, width(*ty)), access: Access::Read });
                        format!("%{}", self.reg(*reg))
                    }
                    a => {
                        return Err(Fault::at(
                            callee,
                            format!(
                                "`call` calls a function by its name, or at the address in a 32- or 64-bit \
                                 integer variable; this is {}",
                                self.given(a)
                            ),
                        ));
                    }
                };
                // As `ptxas` has a call through a variable.
                self.needs = self.needs.and(Needs { ptx: 21, sm: 20, ..Needs::default() });
                match targets {
                    Some(targets) => {
                        let mut texts: Option<(&str, (String, String))> = None;
                        let mut never = true;
                        let mut symbols = vec![];
                        for t in targets {
                            let (proto, symbol) = self.called(t, args.len() - 1)?;
                            symbols.push(symbol.to_string());
                            never &= proto.returns == Returns::Never;
                            let mut some = vec![];
                            let these = self.passing(t, proto, &passed, result, &mut some, at_args)?;
                            match &texts {
                                Some((first, seen)) if *seen != these => {
                                    return Err(Fault::at(
                                        at_args,
                                        format!(
                                            "`{t}` takes other types than `{first}` does, which write a value known \
                                             now another way: put it in a variable first"
                                        ),
                                    ));
                                }
                                Some(_) => {}
                                None => {
                                    reads.append(&mut some);
                                    texts = Some((t, these));
                                }
                            }
                        }
                        for symbol in &symbols {
                            self.named_fn(symbol);
                        }
                        self.indirect = true;
                        line += &format!("$C{}: .calltargets {};\n\t", self.tables, symbols.join(", "));
                        let flow = if never && guard.is_none() { Flow::Return } else { Flow::Next };
                        let (_, texts) = texts.ok_or_else(|| Fault::new(shape))?;
                        let table = format!("$C{}", self.tables);
                        self.tables += 1;
                        (fp, texts, Some(table), flow)
                    }
                    None => {
                        let (r, a, proto) = self.prototype(&passed, result, &mut reads, at_args)?;
                        line += &format!("$P{}: .callprototype {proto};\n\t", self.tables);
                        let table = format!("$P{}", self.tables);
                        self.tables += 1;
                        (fp, (r, a), Some(table), Flow::Next)
                    }
                }
            }
        };
        let listed = line.len();
        line += &self.guarded(guard);
        // What it returns, the function, its arguments, and the table it is one of.
        line += name;
        line += " ";
        if !r.is_empty() {
            line += &format!("({r}), ");
        }
        line += &target;
        if !a.is_empty() || !r.is_empty() {
            line += &format!(", ({a})");
        }
        if let Some(table) = table {
            line += &format!(", {table}");
        }
        line += ";";
        if flow == Flow::Next {
            self.may_leave();
        }
        let passed = passed.into_iter().cloned().collect();
        let listed = line.get(listed..).unwrap_or_default().to_string();
        self.records.insert(self.p.body.len(), Record::Call { passed, line: listed });
        self.push(line, reads, guard, flow);
        Ok(())
    }

    /// `grid.sync()`, which waits until every thread of the grid has come to it: [`GRID_SYNC`],
    /// in a kernel that every launch runs all at once.
    fn grid_sync(&mut self, name: &str, args: &[Given<Var>], guard: Option<(VReg, bool)>) -> Result<(), Fault> {
        if name != "grid.sync" {
            return Err(Fault::new(format!("kernite's barrier for the grid is `grid.sync()`; not `{name}`")));
        }
        if !args.is_empty() {
            return Err(Fault::new(format!("`{name}` takes {}, not {}", counts(&[(0, 0)]), args.len())));
        }
        if self.func.is_some() {
            return Err(Fault::new(
                "`grid.sync()` goes in a `#[cooperative]` kernel, or in a helper inlined there: a function the \
                 kernels call may be called by a kernel that is not",
            ));
        }
        if !self.cooperative {
            return Err(Fault::new(format!(
                "`grid.sync()` waits for every block of the grid, which runs all at once only if `{}` is \
                 `#[cooperative]`",
                self.name
            )));
        }
        if guard.is_some() {
            return Err(Fault::new(
                "`grid.sync()` is for every thread of the grid, under no `if`: kernite writes it with no guard, and a \
                 kernel that wants it under a condition the same in every thread jumps around it",
            ));
        }
        let lines: Vec<String> = GRID_SYNC
            .iter()
            .enumerate()
            .map(|(i, line)| if i == 0 || line.starts_with('$') { line.to_string() } else { format!("\t{line}") })
            .collect();
        self.push(lines.join("\n"), vec![], None, Flow::Next);
        Ok(())
    }

    /// Notes that the kernel names the function of the symbol `f`.
    fn named_fn(&mut self, f: &str) {
        if !self.calls.iter().any(|c| c == f) {
            self.calls.push(f.to_string());
        }
    }

    /// The result and the arguments of a call of `f`, of `proto`, written out: the variable it
    /// writes, `_` or nothing, and the arguments joined, with what they read and write added to
    /// `args`. The arguments are the operand `at`.
    fn passing(
        &self,
        f: &str,
        proto: &Prototype,
        passed: &[&Given<Var>],
        result: Option<&Given<Var>>,
        args: &mut Vec<Arg<VReg>>,
        at: usize,
    ) -> Result<(String, String), Fault> {
        let r = match (proto.returns, result) {
            (Returns::Value(t), None) => {
                return Err(Fault::new(format!(
                    "`{f}` returns {}: `call(r, {f}, ..)` writes it to `r`, or `call(_, {f}, ..)` to nothing",
                    with_article(t.name())
                )));
            }
            (Returns::Value(t), Some(r)) => match r {
                Given::Var(Var::Reg { reg, ty }) if fits_param(*ty, t, true) => {
                    args.push(Arg { operand: Operand::Reg(*reg, width(*ty)), access: Access::Write });
                    format!("%{}", self.reg(*reg))
                }
                Given::Special(s) if s == "_" => "_".into(),
                Given::Var(Var::Reg { ty, .. }) => {
                    return Err(Fault::at(
                        0,
                        format!(
                            "`{f}` returns {}; this is {} variable",
                            with_article(t.name()),
                            with_article(ty.name())
                        ),
                    ));
                }
                r => {
                    return Err(Fault::at(
                        0,
                        format!(
                            "`{f}` returns {}, to a variable or `_`; this is {}",
                            with_article(t.name()),
                            self.given(r)
                        ),
                    ));
                }
            },
            (Returns::Nothing, Some(_)) => {
                return Err(Fault::at(0, format!("`{f}` returns nothing: `call({f}, ..)` calls it")));
            }
            (Returns::Never, Some(_)) => {
                return Err(Fault::at(0, format!("`{f}` never returns: `call({f}, ..)` calls it")));
            }
            (_, None) => String::new(),
        };
        if passed.len() != proto.params.len() {
            let takes = match proto.params.len() {
                0 => "no arguments".into(),
                1 => "1 argument".into(),
                n => format!("{n} arguments"),
            };
            return Err(Fault::at(at, format!("`{f}` takes {takes}, not {}", passed.len())));
        }
        let mut texts = vec![];
        for (k, (&t, a)) in proto.params.iter().zip(passed).enumerate() {
            let wants = match proto.params.len() {
                1 => format!("`{f}` takes {}", with_article(t.name())),
                _ => format!("`{f}` takes {} as argument {}", with_article(t.name()), k + 1),
            };
            texts.push(self.pass(t, &wants, a, true, args).map_err(|m| Fault::at(at, m))?);
        }
        Ok((r, texts.join(", ")))
    }

    /// The result and the arguments of a call through a prototype, written out as
    /// [`Kernel::passing`] writes them, and the prototype their types make.
    fn prototype(
        &self,
        passed: &[&Given<Var>],
        result: Option<&Given<Var>>,
        args: &mut Vec<Arg<VReg>>,
        at: usize,
    ) -> Result<(String, String, String), Fault> {
        let var = |a: &Given<Var>, at: usize, what: &str| match a {
            Given::Var(Var::Reg { ty: Ty::Pred, .. }) => Err(Fault::at(at, NO_PRED)),
            Given::Var(Var::Reg { reg, ty }) => Ok((*reg, *ty)),
            a => Err(Fault::at(
                at,
                format!(
                    "a call through a variable, as the prototype its operands' types make, {what} variables: this \
                     is {}; taking the functions it may call last, `call(r, fp, (a, b), (f, g))`, lets it be more",
                    self.given(a)
                ),
            )),
        };
        let (r, ret) = match result {
            Some(r) => {
                let (reg, ty) = var(r, 0, "writes")?;
                args.push(Arg { operand: Operand::Reg(reg, width(ty)), access: Access::Write });
                (format!("%{}", self.reg(reg)), format!("(.param .{} _) ", formal(ty).name()))
            }
            None => (String::new(), String::new()),
        };
        let (mut texts, mut params) = (vec![], vec![]);
        for a in passed {
            let (reg, ty) = var(a, at, "passes")?;
            args.push(Arg { operand: Operand::Reg(reg, width(ty)), access: Access::Read });
            texts.push(format!("%{}", self.reg(reg)));
            params.push(format!(".param .{} _", formal(ty).name()));
        }
        let proto = match (r.is_empty(), params.is_empty()) {
            (true, true) => "_ ".into(),
            _ => format!("{ret}_ ({})", params.join(", ")),
        };
        Ok((r, texts.join(", "), proto))
    }

    /// `a` as a value of type `t` passed to a function, if `call`, or given back from one, written out: a
    /// variable of a type that [`fits_param`] takes for `t`, or a value known now, as the type writes it;
    /// with what it reads added to `args`. `wants` says what it is to be.
    fn pass(
        &self,
        t: Ty,
        wants: &str,
        a: &Given<Var>,
        call: bool,
        args: &mut Vec<Arg<VReg>>,
    ) -> Result<String, String> {
        let not = |what: String| format!("{wants}; this is {what}");
        match a {
            Given::Var(Var::Reg { reg, ty }) if fits_param(*ty, t, call) => {
                args.push(Arg { operand: Operand::Reg(*reg, width(*ty)), access: Access::Read });
                Ok(format!("%{}", self.reg(*reg)))
            }
            Given::Int(x) => match t {
                Ty::F16 => Err(not(format!("the integer {x}: `{x}.0f16` is an `f16`"))),
                Ty::Bf16 => Err(not(format!("the integer {x}: `{x}.0bf16` is a `bf16`"))),
                _ => int(t, *x, "").map_err(|_| not(format!("the integer {x}"))),
            },
            Given::F32(x) => match t {
                Ty::F32 | Ty::B32 => Ok(format!("0f{:08X}", x.to_bits())),
                Ty::F64 => Err(not(format!("the f32 {x}: `{x}f64` is an `f64`"))),
                _ => Err(not(format!("the f32 {x}"))),
            },
            Given::F64(x) => match t {
                Ty::F64 | Ty::B64 => Ok(format!("0d{:016X}", x.to_bits())),
                _ => Err(not(format!("the f64 {x}"))),
            },
            Given::F16(x) if matches!(t, Ty::F16 | Ty::B16) => Ok(format!("0x{x:04X}")),
            Given::Bf16(x) if matches!(t, Ty::Bf16 | Ty::B16) => Ok(format!("0x{x:04X}")),
            Given::Func(f) => Err(not(format!("the function `{f}`: `mov.u64(a, {f})` puts its address in `a`"))),
            a => Err(not(self.given(a))),
        }
    }

    /// `ret(v)`, of a function that returns a value of type `t`: `v`, which it stores where the
    /// caller finds it, and then returns.
    fn give_back(&mut self, name: &str, t: Ty, args: &[Given<Var>], guard: Option<(VReg, bool)>) -> Result<(), Fault> {
        let (f, symbol) = (self.name.clone(), self.p.name.clone());
        let [a] = args else {
            return Err(Fault::new(format!("`{f}` returns {}, which `{name}(v)` gives back", with_article(t.name()))));
        };
        let mut reads = vec![];
        let wants = format!("`{f}` returns {}", with_article(t.name()));
        let text = self.pass(t, &wants, a, false, &mut reads).map_err(|m| Fault::at(0, m))?;
        let on = self.guarded(guard);
        let line = format!("{on}st.param.{} [{symbol}_retval], {text};\n\t{on}{name};", formal(t).name());
        let flow = if guard.is_none() { Flow::Return } else { Flow::Next };
        self.push(line, reads, guard, flow);
        Ok(())
    }

    /// What `a` is, for an error.
    fn given(&self, a: &Given<Var>) -> String {
        match a {
            Given::Var(Var::Reg { ty, .. }) => format!("{} variable", with_article(ty.name())),
            Given::Var(Var::Part { ty, part, .. }) => {
                format!("a part of {} variable, `.{part}`", with_article(ty.name()))
            }
            Given::Var(Var::Mem(i)) => match self.memory_at(*i) {
                Ok((m, v, _)) => format!("`{v}`, {} memory", m.space.noun()),
                Err(why) => why,
            },
            Given::Special(name) if name == "_" => "`_`".into(),
            Given::Special(name) => format!("`{name}`"),
            Given::Int(x) => format!("the integer {x}"),
            Given::F32(x) => format!("the float {x}"),
            Given::F64(x) => format!("the f64 {x}"),
            Given::F16(x) => format!("the f16 {}", kernite_lang::Value::F16(*x)),
            Given::Bf16(x) => format!("the bf16 {}", kernite_lang::Value::Bf16(*x)),
            Given::Mem(_) => "an address".into(),
            Given::Data(_) => "memory holding data".into(),
            Given::Sized(word, _) => format!("`{word}[..]`"),
            Given::Label(_) => "a label".into(),
            Given::Func(f) => format!("the function `{f}`"),
            Given::Code(f) => {
                format!("`[{f}]`, the code of `{f}` as x86 names it: `mov.u64(a, {f})` puts its address in `a`")
            }
            Given::Vector(vs) => format!("{} operands taken together", vs.len()),
            Given::Pair(..) => "two operands joined by `|`".into(),
            Given::Not(_) => "an operand inverted".into(),
            Given::Neg(_) => "an operand negated".into(),
            Given::List(items) => format!("{} operands in brackets", items.len()),
        }
    }
}

/// How many bytes `b` reaches at once at each address, of `args`: what it loads, stores or
/// works on, as `ld.v4.b32` 16 and `atom.f16x2` 4, and a fragment `wmma` loads or stores,
/// whose size each row is aligned to; what `cp.async` copies, as its third operand says; an
/// mbarrier's 8; a row of a matrix `ldmatrix` loads, 16; or 1, for what reaches no bytes in
/// particular.
fn reach(b: &Bound, args: &[Given<Var>]) -> u64 {
    match b.form.op {
        "ld" | "ldu" | "st" | "atom" | "red" | "wmma" => {
            b.form.data().and_then(|s| Some(b.scalar()? * b.count(s) as u64)).unwrap_or(1)
        }
        "mbarrier" => 8,
        "ldmatrix" => 16,
        "cp" if b.has("mbarrier") => 8,
        "cp" => match args.get(2) {
            Some(&Given::Int(n @ (4 | 8 | 16))) => n as u64,
            _ => 1,
        },
        _ => 1,
    }
}

/// Whether a register `w` writes next may be wider than the type of the form `b`, as `ld`, `st` and `cvt` take them:
/// the form says so, and the register is outside brackets.
fn wider(b: &Bound, w: &Written) -> bool {
    b.form.wide && !w.inside
}

/// Whether `a` is what `spec` is, but for what it holds: a few together where it takes a
/// few, an address where it takes one, memory where it takes memory.
fn shaped(b: &Bound, spec: &Spec, a: &Given<Var>) -> bool {
    match (spec.role, a) {
        (Role::Addr(_), Given::Mem(_))
        | (Role::Handle, Given::List(_) | Given::Mem(_))
        | (Role::Label, Given::Label(_))
        | (Role::Labels, Given::Vector(_))
        | (Role::Func, Given::Func(_))
        | (Role::Imm(_), Given::Int(_)) => true,
        (Role::Dst | Role::Src, Given::Var(v)) => matches!(v, Var::Mem(_)) == spec.memory,
        (Role::Dst | Role::Src, Given::Vector(parts)) => b.count(spec) == parts.len(),
        (Role::Dst | Role::Src, Given::Pair(..)) => spec.second.is_some(),
        (Role::Dst | Role::Src, Given::Mem(_) | Given::Label(_) | Given::Func(_)) => false,
        (Role::Dst | Role::Src, _) => b.count(spec) == 1,
        _ => false,
    }
}

/// The width of a register of type `t`, for what reads and writes it.
fn width(t: Ty) -> Width {
    match t.decl().bits() {
        8 => W8,
        16 => W16,
        64 => W64,
        128 => W128,
        _ => W32,
    }
}

/// Whether `a` is a value known now, as `7` or `1.5`, and not a variable.
fn is_value(a: &Given<Var>) -> bool {
    matches!(a, Given::Int(_) | Given::F32(_) | Given::F64(_) | Given::F16(_) | Given::Bf16(_))
}

/// What `ptxas` makes of an operand of a vector, by which it tells those that go together: a variable, of the type it
/// is declared as; a special register, of its size alone, and whether it is a part of a vector of them, as `tid.x` is
/// of `tid`; or a value known now, which is an integer, with no size, or a float, of the bits it is written in, in a
/// vector of bits, and a float with no size in a vector of floats.
#[derive(Clone, Copy)]
enum Seen {
    Reg(Ty),
    Special(u32, bool),
    Value(Option<u32>),
    Float,
}

impl Seen {
    /// What `ptxas` makes of `a`, which is written as `text`, in a vector of `lane`: nothing of `_`, or of what is no
    /// operand of a vector. A value known now in a vector of floats goes beside every operand that vector takes alone,
    /// a `b64` beside an `f32` too, but a part of a vector's special register. A float is written `0f3FC00000`, of 32
    /// bits, or `0d3FF8000000000000`, of 64, and an integer, or a half as its bits, is not.
    fn of(a: &Given<Var>, text: &str, lane: Ty) -> Option<Seen> {
        match a {
            Given::Var(Var::Reg { ty, .. }) => Some(Seen::Reg(ty.decl())),
            Given::Special(s) => forms::sreg(s).map(|r| Seen::Special(r.ty.bits(), s.contains('.'))),
            _ if is_value(a) && lane.kind() == Kind::Float => Some(Seen::Float),
            _ if is_value(a) => Some(Seen::Value(match text.get(..2) {
                Some("0f") => Some(32),
                Some("0d") => Some(64),
                _ => None,
            })),
            _ => None,
        }
    }

    /// Why `self` does not go with `other` in a vector, as the words of an error, if it does not, as ptxas 13.5 takes
    /// them. Those that have a size are of one: a variable, a special register, and, in a vector of bits, a float
    /// known now. In a vector of bits, ptxas refuses a float known now first beside a register of 64 bits,
    /// `{0f3FC00000, %d}`, and takes it elsewhere, `{%d, 0f3FC00000}`, which looks like a bug of its own, so kernite
    /// refuses it in every place. A variable goes with one of a type that goes with it: bits with any, an integer with
    /// an integer, and a float with itself. A special register goes with any variable of its size, as ptxas checks its
    /// size alone. A value known now goes with a variable as [`beside_value`] says, and with one of its own kind; a
    /// float in a vector of floats, which has no size, goes with every other operand. A part of a vector's special
    /// register goes with no value, but a whole one does: `(tid.x, 1)` is refused, and `(laneid, 1)` is not.
    fn apart(self, other: Seen) -> Option<&'static str> {
        use Seen::{Float, Reg, Special, Value};
        let size = |s: Seen| match s {
            Reg(t) => Some(t.bits()),
            Special(bits, _) => Some(bits),
            Value(float) => float,
            Float => None,
        };
        if let (Some(x), Some(y)) = (size(self), size(other))
            && x != y
        {
            return Some("takes the operands of a vector of one size");
        }
        let one = "takes the operands of a vector of one type, bits beside any and an integer beside an integer";
        match (self, other) {
            (Reg(x), Reg(y)) if !x.fits(y) => Some(one),
            (Reg(r), Value(float)) | (Value(float), Reg(r)) if !beside_value(r, float.is_some()) => Some(one),
            (Value(x), Value(y)) if x.is_some() != y.is_some() => Some(one),
            (Special(_, true), Value(_) | Float) | (Value(_) | Float, Special(_, true)) => {
                Some("takes no part of a special register beside a value known now, as `tid.x` is of `tid`")
            }
            _ => None,
        }
    }
}

/// Whether a variable of type `ty` goes beside a value known now in a vector of bits or of integers, a float or not,
/// whatever the size of either: bits go beside any, an integer beside an integer, and an `f32` or an `f64` beside a
/// float, as ptxas 13.5 takes them.
fn beside_value(ty: Ty, float: bool) -> bool {
    match ty.kind() {
        Kind::Bit => true,
        Kind::Float => float && matches!(ty, Ty::F32 | Ty::F64),
        _ => !float,
    }
}

/// The integer `x` as an operand of type `t`.
fn int(t: Ty, x: i128, name: &str) -> Result<String, String> {
    match t {
        // An integer is a predicate as PTX's ISA says, 0 false and the rest true; written as
        // 0 or 1, as ptxas 13.5 reads `set`'s and `setp`'s `c` in its low 32 bits alone.
        Ty::Pred => Ok(if x == 0 { "0" } else { "1" }.into()),
        Ty::F32 if (x as f32) as i128 == x => Ok(format!("0f{:08X}", (x as f32).to_bits())),
        Ty::F64 if (x as f64) as i128 == x => Ok(format!("0d{:016X}", (x as f64).to_bits())),
        Ty::F32 | Ty::F64 => Err(format!("`{name}` wants {}; {x} is not one", with_article(t.name()))),
        _ if t.kind() == Kind::Float => Err(half(t, name)),
        Ty::B128 => Err(format!("`{name}` takes a `b128` only from a variable")),
        _ => {
            let bits = t.bits();
            if !(-(1i128 << (bits - 1))..(1i128 << bits)).contains(&x) {
                return Err(format!("`{name}` wants {bits} bits; {x} does not fit them"));
            }
            // Past 2^63 as the 64 bits are, which ptxas reads the same.
            Ok((x as i64).to_string())
        }
    }
}

/// `x` as an integer of type `t` reads it, where it fits its bits: to an `s32`, 2^32 - 1 is
/// -1, and to a `u32`, -1 is 2^32 - 1.
fn read_as(t: Ty, x: i128) -> i128 {
    let bits = t.bits();
    match t.kind() {
        Kind::Unsigned if (-(1i128 << (bits - 1))..0).contains(&x) => x + (1i128 << bits),
        Kind::Signed if (1i128 << (bits - 1)..1i128 << bits).contains(&x) => x - (1i128 << bits),
        _ => x,
    }
}

/// Why `x` is no fraction for `name`, which takes a multiple of one over `step`, if any.
fn fraction(name: &str, step: Option<i64>, x: impl std::fmt::Display) -> String {
    let of = step.map(|n| format!(", a multiple of 1/{n}")).unwrap_or_default();
    format!("`{name}` takes a fraction here{of}, more than 0 and at most 1; {x} is not one")
}

/// Why `name` takes no value known now as its operand of type `t`, a float PTX keeps in bits.
fn half(t: Ty, name: &str) -> String {
    let fill = match t {
        Ty::F16 => "mov.b16(h, 1.5f16)",
        Ty::Bf16 => "mov.b16(h, 1.5bf16)",
        Ty::F16x2 => "mov.b32(h, (1.5f16, 2.0f16))",
        Ty::Bf16x2 => "mov.b32(h, (1.5bf16, 2.0bf16))",
        _ => "mov.b32(t, 1.5)",
    };
    format!("`{name}` takes {} only from a variable: `{fill}` puts one in it", with_article(t.name()))
}

/// The integer `x` as an operand that must be known now, of what `imm` lets it be.
fn known(imm: Imm, x: i128, name: &str) -> Result<String, String> {
    let fits = match imm {
        Imm::Bits(bits) => (0..1i128 << bits).contains(&x),
        Imm::Of(_) => imm.values().iter().any(|&v| i128::from(v) == x),
        Imm::Pow2(p) => x > 0 && x & (x - 1) == 0 && x <= 1 << p,
    };
    if fits {
        return Ok(x.to_string());
    }
    Err(match imm {
        Imm::Bits(bits) => {
            format!("`{name}` takes {bits} bits here, 0 to {}; {x} is not one of them", (1i64 << bits) - 1)
        }
        Imm::Of(_) => match imm.values().as_slice() {
            [n] => format!("`{name}` takes {n} here, the one value PTX has for it; not {x}"),
            [some @ .., last] => {
                let some: Vec<String> = some.iter().map(i64::to_string).collect();
                format!("`{name}` takes {} or {last} here; {x} is not one of them", some.join(", "))
            }
            [] => format!("`{name}` takes no value here; {x} is not one"),
        },
        Imm::Pow2(p) => format!("`{name}` takes a power of two here, 2^{p} at most; {x} is not one"),
    })
}

/// The type of the register `spec` is, which the table gives each; or that the instruction `name` has none for this
/// operand.
fn typed(b: &Bound, spec: &Spec, name: &str) -> Result<Ty, String> {
    spec.ty.and_then(|t| b.ty(t)).ok_or_else(|| format!("`{name}` has no type for this operand"))
}

/// What `spec` of `b` wants, for an error.
fn describe(b: &Bound, spec: &Spec) -> String {
    let t = spec.ty.and_then(|t| b.ty(t)).map(|t| t.name()).unwrap_or_default();
    let one = match spec.role {
        Role::Addr(_) => return "an address, as in `[p + 4]`".into(),
        Role::Label => return "a label".into(),
        Role::Labels => return "labels taken together, as `(a, b)`, for an index to pick one".into(),
        Role::Func => return "a function of the module, whose address it takes".into(),
        Role::Handle => {
            let what = match b.form.op {
                "cp" => "tensor-map's address",
                op if op.starts_with("su") => "surface's handle",
                _ => "texture's handle",
            };
            let Some(at) = spec.inner.get(1) else { return format!("a {what} in brackets, `[t]`") };
            let names = if at.lead.is_some() { ["i", "x", "y", "z"] } else { ["x", "y", "z", "w"] };
            let at = match b.count(at) {
                1 => names[0].to_string(),
                n => format!("({})", names.get(..n).unwrap_or_default().join(", ")),
            };
            return format!("a {what} and the coordinates in it, in brackets: `[t, {at}]`");
        }
        Role::Imm(_) => return "an integer known now".into(),
        Role::Dst if spec.sink && spec.ty.is_none() => "`_`".into(),
        Role::Dst if spec.sink => format!("{} variable to write, or `_`", with_article(t)),
        Role::Dst => format!("{} variable to write", with_article(t)),
        Role::Src if spec.memory => "memory the kernel declares, whose address it takes".into(),
        Role::Src if spec.reg_only => format!("{} variable", with_article(t)),
        Role::Src if spec.sreg => format!("{} variable, a value or a special register", with_article(t)),
        Role::Src => format!("{} variable or a value", with_article(t)),
    };
    match (b.count(spec), spec.lead) {
        (1, _) => one,
        (n, Some(lead)) => {
            let first =
                describe(b, &Spec { ty: Some(TyRef::Fixed(lead)), lead: None, count: Count::One, ..spec.clone() });
            match n - 1 {
                1 => format!("{n} operands taken together, {first} and then {one}"),
                rest => format!("{n} operands taken together, {first} and then {rest} each {one}"),
            }
        }
        (n, None) if spec.one_var => {
            format!("{n} operands taken together, each {one}, and values only beside a variable")
        }
        (n, None) => format!("{n} operands taken together, each {one}"),
    }
}

/// How many operands the forms take, `1 or 2 operands`, from each one's fewest and most.
fn counts(ranges: &[(usize, usize)]) -> String {
    let all: BTreeSet<usize> = ranges.iter().flat_map(|&(a, b)| a..=b).collect();
    let words: Vec<String> = all.iter().map(usize::to_string).collect();
    match words.as_slice() {
        [one] if one == "0" => "no operands".into(),
        [one] if one == "1" => "1 operand".into(),
        [one] => format!("{one} operands"),
        [first @ .., last] => format!("{} or {last} operands", first.join(", ")),
        [] => "no operands".into(),
    }
}

/// What `grid.sync()` is in PTX: a block of its own, whose registers and labels are its own,
/// in which thread 0 of each block of the grid adds to the grid's barrier once the block's
/// threads are all there, and waits for the barrier's top bit to turn over. The first block
/// adds 2^31 less one for each other block, and each other block 1, so the last to add turns
/// it, and leaves the low bits as they were, for the next. As CUDA's `grid.sync()` does, it
/// fences before it adds and after it waits, so that what the grid wrote before is seen
/// after: `membar.gl` and a volatile load, as Pascal has them, which newer GPUs take too.
///
/// The barrier is the second word of the workspace that the driver gives a cooperative launch,
/// at the address `%envreg1:%envreg2` give, high word first, as CUDA's cooperative groups read
/// it. A launch that is not cooperative finds none there, null, and traps; but only until the
/// context has had a cooperative one, whose workspace every launch finds after.
const GRID_SYNC: &[&str] = &[
    "{",
    ".reg .pred %others, %wait;",
    ".reg .b32 %t, %u, %add, %old;",
    ".reg .b64 %barrier;",
    "bar.sync 0;",
    "mov.u32 %t, %tid.x;",
    "mov.u32 %u, %tid.y;",
    "or.b32 %t, %t, %u;",
    "mov.u32 %u, %tid.z;",
    "or.b32 %t, %t, %u;",
    "setp.ne.u32 %others, %t, 0;",
    "@%others bra $Lgrid_done;",
    "mov.u32 %t, %envreg1;",
    "mov.u32 %u, %envreg2;",
    "mov.b64 %barrier, {%u, %t};",
    "setp.eq.u64 %wait, %barrier, 0;",
    "@%wait trap;",
    "add.u64 %barrier, %barrier, 4;",
    "mov.u32 %t, %nctaid.x;",
    "mov.u32 %u, %nctaid.y;",
    "mul.lo.u32 %t, %t, %u;",
    "mov.u32 %u, %nctaid.z;",
    "mul.lo.u32 %t, %t, %u;",
    "sub.u32 %add, 2147483649, %t;",
    "mov.u32 %t, %ctaid.x;",
    "mov.u32 %u, %ctaid.y;",
    "or.b32 %t, %t, %u;",
    "mov.u32 %u, %ctaid.z;",
    "or.b32 %t, %t, %u;",
    "setp.eq.u32 %wait, %t, 0;",
    "selp.b32 %add, %add, 1, %wait;",
    "membar.gl;",
    "atom.add.u32 %old, [%barrier], %add;",
    "$Lgrid_wait:",
    "ld.volatile.u32 %t, [%barrier];",
    "xor.b32 %t, %t, %old;",
    "setp.ge.s32 %wait, %t, 0;",
    "@%wait bra $Lgrid_wait;",
    "membar.gl;",
    "$Lgrid_done:",
    "bar.sync 0;",
    "}",
];

/// The types a variable may be, for an error about one that is none.
const TYPES: &str = "`pred`, `b8` to `b128`, `u8` to `u64`, `s8` to `s64`, `f16`, `f16x2`, `bf16`, `bf16x2`, \
                     `tf32`, `f32` and `f64`";

impl Target for Kernel {
    type Var = Var;

    fn param(&mut self, name: &str, ty: &str) -> Result<Var, String> {
        let pointer = self.func.is_none() && kernite_lang::pointer(ty)?;
        let t = match ty {
            _ if self.func.is_some() => {
                let t = crate::call::passable(ty)?;
                self.needs = self.needs.and(t.needs());
                t
            }
            _ if pointer => Ty::U64,
            "u8" => Ty::U8,
            "i8" => Ty::S8,
            "u16" => Ty::U16,
            "i16" => Ty::S16,
            "u32" => Ty::U32,
            "i32" => Ty::S32,
            "u64" | "usize" => Ty::U64,
            "i64" | "isize" => Ty::S64,
            "f16" => Ty::F16,
            "bf16" => Ty::Bf16,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            _ => {
                return Err(format!(
                    "a GPU kernel takes pointers, integers and the floats `f16`, `bf16`, `f32` and `f64`, not `{}`",
                    kernite_lang::as_written(ty)
                ));
            }
        };
        let reg = self.new_var(name, t);
        self.p.params.push((reg, PReg { class: reg.class, hw: 0 }));
        self.p.signature.params.push(reg.class);
        self.named.insert(format!("{}_param_{}", self.p.name, self.params.len()));
        self.numbers.param(name, reg, self.params.len(), ty, t);
        self.params.push(Param { ty: t, reg: self.reg(reg).to_string(), pointer });
        Ok(Var::Reg { reg, ty: t })
    }

    fn result(&mut self, ty: &str) -> Result<(), String> {
        if self.func.is_none() {
            return match ty {
                "()" => Ok(()),
                _ => Err(format!("a GPU kernel returns nothing, not `{ty}`: it writes what it works out to memory")),
            };
        }
        let returns = crate::call::returns(ty)?;
        match returns {
            Returns::Value(t) => self.needs = self.needs.and(t.needs()),
            // As `ptxas` has `.noreturn`.
            Returns::Never => self.needs = self.needs.and(Needs { ptx: 64, sm: 30, ..Needs::default() }),
            _ => {}
        }
        self.func = Some(returns);
        Ok(())
    }

    fn directives(&mut self, given: &[(&str, Vec<i128>)]) -> Result<(), (usize, Fault)> {
        (self.directives, self.registers) = crate::tuning::lines(given)?;
        // A cluster of blocks, which came with PTX 7.8 and Hopper's GPU, is the launch's: its blocks are those of
        // `cluster_nctarank`, and the grid has a multiple of them along x.
        if let Some(&n) = given.iter().find(|(name, _)| *name == "reqnctapercluster").and_then(|(_, v)| v.first()) {
            self.needs = self.needs.and(Needs { ptx: 78, sm: 90, ..Needs::default() });
            self.numbers.conditions.cluster(u32::try_from(n).unwrap_or(1));
        }
        Ok(())
    }

    fn var(&mut self, name: &str, ty: &str) -> Result<Var, String> {
        if ty.starts_with("shared<") {
            return self.new_memory(name, ty, Space::Shared);
        }
        if ty.starts_with("local<") {
            return self.new_memory(name, ty, Space::Local);
        }
        if ty.starts_with("global<") || ty.starts_with("constant<") {
            return Err(format!(
                "global and constant memory are the module's, which a static declares, as `static {name}: {ty};` \
                 beside the kernels: a kernel declares shared memory, `shared<..>`, and local, `local<..>`"
            ));
        }
        let Some(t) = Ty::parse(ty) else {
            return Err(format!("PTX variables are {TYPES}, not `{ty}`"));
        };
        self.needs = self.needs.and(t.needs());
        Ok(Var::Reg { reg: self.new_var(name, t), ty: t })
    }

    fn global(&mut self, name: &str) -> Result<Var, String> {
        let Some(s) = self.statics.iter().find(|s| s.name == name) else {
            return Err(format!("`{name}` does not compile, so no kernel names it"));
        };
        let (mut memory, declared, outside) = (s.memory.clone(), (s.name.clone(), s.ty.clone()), s.outside);
        // The module has the address of memory outside it, which the entry loads, and the kernel names it as it names
        // the register.
        if outside {
            let reg = self.new_var(name, Ty::U64);
            let slot = std::mem::replace(&mut memory.name, format!("%{}", self.reg(reg)));
            self.outside.push((reg.id as usize, slot));
        }
        self.memory.push(memory);
        self.declared.push(declared);
        Ok(Var::Mem(self.memory.len() - 1))
    }

    fn view(&mut self, v: Var, view: &str) -> Result<Var, String> {
        let ty = match v {
            Var::Reg { ty, .. } => ty,
            // As a helper's parameter, it is the part still.
            Var::Part { ty, part, .. } => {
                return match Ty::parse(view) {
                    Some(t) if ty.fits(t) => Ok(v),
                    _ => Err(format!("a part of {} variable, `.{part}`, is no `{view}`", with_article(ty.name()))),
                };
            }
            Var::Mem(i) => {
                let (_, name, ty) = self.memory_at(i)?;
                return match view == ty {
                    true => Ok(v),
                    false => Err(format!("`{name}` is memory, `{ty}`; it is no `{view}`")),
                };
            }
        };
        match Ty::parse(view) {
            Some(t) if ty.fits(t) => Ok(v),
            Some(t) => Err(format!("{} variable is no `{}`", with_article(ty.name()), t.name())),
            None if ["shared<", "local<", "global<", "constant<"].iter().any(|w| view.starts_with(w)) => {
                Err(format!("{} variable is no memory, `{view}`", with_article(ty.name())))
            }
            None => Err(format!("PTX variables are {TYPES}, not `{view}`")),
        }
    }

    /// A part of a 32-bit variable, `r.b0`, before the variable seen as a type: `r.b32` is
    /// its bytes 3 and 2, as a video instruction writes them.
    fn field(&mut self, v: Var, field: &str) -> Result<Var, String> {
        match (v, Part::parse(field)) {
            (Var::Reg { reg, ty }, Some(part)) if ty.bits() == 32 => Ok(Var::Part { reg, ty, part }),
            (Var::Reg { ty, .. }, Some(part)) if Ty::parse(field).is_none() => Err(format!(
                "a video instruction takes a part of a 32-bit variable, as `.{part}`; this is {}",
                with_article(ty.name())
            )),
            (Var::Part { part, .. }, Some(_)) => Err(format!("this is a part of a variable already, `.{part}`")),
            _ => self.view(v, field),
        }
    }

    fn label(&mut self, label: u32) {
        for w in &mut self.partial {
            w.side = None;
        }
        self.p.body.push(Item::Label(Label(label)));
    }

    fn note(&mut self, text: &str) {
        self.p.body.push(Item::note(text));
    }

    fn inst(&mut self, name: &str, args: &[Given<Var>], guard: Option<Guard<Var>>) -> Result<(), Fault> {
        let guard = match guard.map(|g| (g.pred, g.negated)) {
            None => None,
            Some((Var::Reg { reg, ty: Ty::Pred }, negated)) => Some((reg, negated)),
            Some((Var::Reg { ty, .. }, _)) => {
                return Err(Fault::new(format!(
                    "an instruction is guarded by a `pred`; this is {}",
                    with_article(ty.name())
                )));
            }
            Some((v, _)) => {
                let what = self.given(&Given::Var(v));
                return Err(Fault::new(format!("an instruction is guarded by a `pred`; this is {what}")));
            }
        };
        // A word before brackets names x86's memory's size; to PTX it is a name like any other.
        if let Some((i, word)) = args.iter().enumerate().find_map(|(i, a)| match a {
            Given::Sized(word, _) => Some((i, word)),
            _ => None,
        }) {
            return Err(Fault::at(i, format!("`{word}` is not defined")));
        }
        let op = name.split('.').next().unwrap_or_default();
        if self.safe && matches!(op, "call" | "grid") {
            return Err(safety::refused(name, op));
        }
        if op == "call" {
            return self.call(name, args, guard);
        }
        if op == "grid" {
            return self.grid_sync(name, args, guard);
        }
        let bound = forms::find(name).map_err(Fault::new)?;
        match (op, self.func) {
            ("ret", Some(Returns::Value(t))) => return self.give_back(name, t, args, guard),
            ("ret", Some(Returns::Never)) => {
                let f = &self.name;
                return Err(Fault::new(format!(
                    "`{f}` never returns, `-> !`: it ends each way out in `exit()`, `trap()` or a call of a \
                     function that never returns"
                )));
            }
            _ => {}
        }
        let (mut ranges, mut best, mut found) = (vec![], None::<(usize, bool, Fault)>, None);
        for b in &bound {
            match self.operands(b, name, args) {
                Ok(w) => {
                    found = Some((b, w));
                    break;
                }
                Err(Miss::Count(least, most)) => ranges.push((least, most)),
                Err(Miss::At(at, shape, fault)) => {
                    if best.as_ref().is_none_or(|(a, s, _)| (at, shape) > (*a, *s)) {
                        best = Some((at, shape, fault));
                    }
                }
            }
        }
        let Some((b, w)) = found else {
            return Err(match best {
                Some((.., fault)) => fault,
                None => Fault::new(format!("`{name}` takes {}, not {}", counts(&ranges), args.len())),
            });
        };
        let step = Step {
            name: name.to_string(),
            bound: b.clone(),
            args: args.to_vec(),
            guard,
            written: written(&w.args),
            reach: w.reach,
        };
        self.refuse(&step)?;
        if op == "setmaxnreg" && self.registers.is_none() {
            return Err(Fault::new(
                "`setmaxnreg` goes in a kernel with `#[maxnreg(..)]`, the registers a thread starts with: `ptxas` \
                 ignores it where it does not know them",
            ));
        }
        if op == "setmaxnreg" && guard.is_some() {
            return Err(Fault::new(
                "`setmaxnreg` goes under no `if`: `ptxas` holds the code after it to the fewest registers of the threads \
                 that run it and those that skip it, so a kernel jumps to the work of each warpgroup, on a way of its own",
            ));
        }
        let needs = self.needs.and(b.needs).and(w.needs);
        if needs.targets().is_empty() {
            let targets: Vec<String> = b.needs.targets().into_iter().map(|(_, t)| format!("`{t}`")).collect();
            return Err(Fault::new(format!(
                "`{name}` needs {}, and no GPU has it and each instruction before it that some GPUs alone have",
                targets.join(" or ")
            )));
        }
        self.needs = needs;
        for f in &w.funcs {
            self.named_fn(f);
            self.indirect = true;
        }
        for helper in b.params(|i| args.get(i).map(|a| matches!(a, Given::Var(_)))) {
            if !self.helpers.iter().any(|(h, _)| *h == helper) {
                self.helpers.push((helper, name.to_string()));
            }
        }
        let label = args.iter().find_map(|a| match a {
            Given::Label(l) => Some(Label(*l)),
            _ => None,
        });
        let flow = match (b.form.op, label, guard) {
            ("bra", Some(l), None) => Flow::Jump(l),
            ("bra", Some(l), Some(_)) => Flow::Branch(l),
            ("ret" | "exit" | "trap", _, None) => Flow::Return,
            _ if !w.table.is_empty() => {
                Flow::Table { to: w.table.iter().map(|&l| Label(l)).collect(), or_next: guard.is_some() }
            }
            _ => Flow::Next,
        };
        let mut line = String::new();
        if !w.table.is_empty() {
            let labels: Vec<String> = w.table.iter().map(|l| format!("$L{l}")).collect();
            line += &format!("$T{}: .branchtargets {};\n\t", self.tables, labels.join(", "));
            self.tables += 1;
        }
        line += &self.guarded(guard);
        line += name;
        if !w.texts.is_empty() {
            line += " ";
            line += &w.texts.join(", ");
        }
        line += ";";
        if w.no_lane_0 && guard.is_none() && self.func.is_none() {
            let message = format!(
                "`{name}` is run by thread 0, which is in lane 0; this mask leaves lane 0 out, and PTX leaves the \
                 instruction undefined in a thread outside its mask"
            );
            self.masks.push((self.p.body.len(), self.at, message));
        }
        if guard.is_some() && matches!(b.form.op, "ret" | "exit" | "trap") {
            self.may_leave();
        }
        let record = Record::Inst { step, line: line.clone(), at: self.at, operands: self.operands_at.clone() };
        self.records.insert(self.p.body.len(), record);
        self.push(line, w.args, guard, flow);
        Ok(())
    }

    fn end(&mut self) -> Result<(), String> {
        let open = match self.p.body.iter().rev().find(|item| !matches!(item, Item::Note(_))) {
            Some(Item::Inst(inst)) => inst.flow.falls_through(),
            _ => true,
        };
        if open {
            let f = &self.name;
            match self.func {
                Some(Returns::Value(t)) => {
                    return Err(format!(
                        "control reaches the end of `{f}`, which returns {}: `ret(v)` gives it back",
                        with_article(t.name())
                    ));
                }
                Some(Returns::Never) => {
                    return Err(format!(
                        "control reaches the end of `{f}`, which never returns, `-> !`: end each way out in \
                         `exit()`, `trap()` or a call of a function that never returns"
                    ));
                }
                _ => {
                    self.at = self.start;
                    self.push("ret;".into(), vec![], None, Flow::Return);
                }
            }
        }
        Ok(())
    }

    fn declared_at(&mut self, var: Var, at: Span) {
        if let Var::Reg { reg, .. } = var {
            self.decls.push((reg, at));
        }
    }

    fn inst_at(&mut self, at: Span, operands: &[Span]) {
        self.at = at;
        self.operands_at = operands.to_vec();
    }
}
