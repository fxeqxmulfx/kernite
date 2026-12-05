//! The data kernite-build and the machines hand on: plain values, whatever the machine.

use kernite_lang::{Error, Mention, Module, Span, Value};

use crate::Assembly;

/// A sanitizer a build asks for, whose runtime, LLVM's compiler-rt, which the program then links, the host's kernels
/// tell of their accesses of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sanitizer {
    /// AddressSanitizer, which reports an access of memory that is no live block's.
    Address,
    /// ThreadSanitizer, which reports two threads' accesses of one memory, one a write, that nothing orders.
    Thread,
}

/// A kernel compiled, or a static, and where it named the items of its module. Rust never sees
/// a kernel's body run, so whatever writes the module out for Rust has to say what it named.
#[derive(Clone, Debug, PartialEq)]
pub struct Compiled<T> {
    /// What it compiled to: its listing, its `.entry`, or the memory a static is.
    pub code: T,
    /// Where it named an item of its module, or a constant of a module of Rust's by its path.
    pub mentions: Vec<Mention>,
}

/// What compiling an instance of a function gave, by the instance's name: its code, or why it has none.
pub type Done<T> = (String, Result<Compiled<T>, Error>);

/// A static that does not compile: why not, and what stands for it in the code that names it.
#[derive(Debug)]
pub struct Failed<T> {
    /// Why it does not compile, where it can be mended; none in a refused module, which says nothing of
    /// its items.
    pub error: Option<Error>,
    /// The static as its type has it, holding zeros, if the language works its type out and the machine
    /// takes its name and its type, whatever it holds; else none.
    pub stub: Option<T>,
}

/// A kernel's code as `naked_asm!` takes it, for Rust to call in the process. Constant `i`'s
/// address reads `{ci}` in `code`, function `i`'s `{fi}`, and static `NAME`'s `{NAME}`: the
/// operands of `naked_asm!` that name them.
#[derive(Debug, PartialEq)]
pub struct Naked {
    /// The code, a line per instruction or label.
    pub code: Vec<String>,
    /// Its listing, for people and for snapshot files.
    pub text: String,
    /// The CPU features its instructions need past the machine's own, each once, in the order
    /// of their names, as Rust's `target_feature` writes them: `avx2`.
    pub needs: Vec<String>,
    /// The constants it reads, by index.
    pub consts: Vec<Bytes>,
    /// The functions it names, by index, each by what the source calls it: `gcd`, `tile::<4>`.
    pub funcs: Vec<String>,
    /// The functions a call at an address may reach, each once, by what the source calls it,
    /// `gcd` or `tile::<4>`. The code names none of them, so `funcs` does not.
    pub reach: Vec<String>,
    /// The statics it names, each by what the source calls it: `COUNTS`.
    pub statics: Vec<String>,
    /// What memory it reaches at an address kernite does not check must be a multiple of, where an instruction faults
    /// otherwise, and that of each function it may call: each the parameter the address is built on, if it is a pointer
    /// it takes, the bytes, and the instruction, each once.
    pub aligned: Vec<(Option<String>, u32, String)>,
}

/// A constant's bytes, and what its address is a multiple of.
#[derive(Debug, PartialEq)]
pub struct Bytes {
    /// The bytes, the lowest first.
    pub bytes: Vec<u8>,
    /// What its address is a multiple of, a power of two.
    pub align: u32,
}

/// A static of the process's memory, as Rust lays it out.
#[derive(Debug, PartialEq)]
pub struct HostStatic {
    /// The number each element is, by the language's name: `u32`.
    pub elem: String,
    /// The bytes of each element.
    pub size: u64,
    /// How many elements it has.
    pub len: u64,
    /// What its address is a multiple of, a power of two.
    pub align: u64,
    /// Whether it is past `rip`'s reach, beside the statics before it that are in reach, so that the linker places it
    /// in memory of its own, which the static refers to, and a kernel takes its address from the static.
    pub far: bool,
    /// What it holds until something writes it, as bytes, the lowest first; zeros past their
    /// end.
    pub init: Vec<u8>,
}

/// A static of the GPU's memory: its symbol, its type, the number the host reads its elements as, and whether the
/// module has room for it.
#[derive(Debug, PartialEq)]
pub struct DeviceStatic {
    /// The name the driver finds it by.
    pub symbol: String,
    /// Its type as the module declares it, with the values it names known now: `constant<[u32; 16]>`. For memory the
    /// module has no room for, which it declares as the constant memory that holds its address, that is
    /// `constant<u64>`.
    pub ty: String,
    /// The number the host reads each element as, by the language's name: `u32` for one PTX
    /// calls `b32` or `u32`, or `f16`.
    pub host: String,
    /// For memory the module has no room for, how many bytes the driver allocates for it when it loads the module, and
    /// at a multiple of what, and puts its address in what `symbol` names; `None` for memory in the module.
    pub outside: Option<(u64, u64)>,
}

/// The consts a module takes from a module of consts, `#[kernels(consts = crate::sizes)]`: its
/// first items, which its kernels read as they read its own.
pub struct Given {
    /// How many of the module's tokens are theirs.
    pub before: usize,
    /// The path of their module, as written: `crate::sizes`.
    pub from: String,
}

/// A module of kernels, its kernels compiled, for whatever writes it out for Rust: what each of
/// its items is, and what the module as a whole needs. A module that is refused whole is not
/// compiled: each of its items is what it is otherwise, and nothing is said of an item.
pub struct ModuleOut {
    /// The module, without each const given that an item of its own is named as too.
    pub module: Module,
    /// An error at each item of the module's own named as a const given is; none, in a refused
    /// module.
    pub given: Vec<Error>,
    /// Why the module is two, if it has both kinds of kernel and a static; none, in a refused
    /// module.
    pub owner: Option<Error>,
    /// What each item of `module` is, in order.
    pub items: Vec<ItemOut>,
    /// The module the GPU loads, if a static of the module's or a function of it is the GPU's;
    /// empty, in a refused module.
    pub device: Option<DeviceOut>,
    /// Each instruction its functions name that their machine has a doc of, with each place it is named. Rust
    /// never sees what an instruction is, so whatever writes the module out for it shows it each place, for an editor
    /// to show the doc there. A refused module has them too, found by reading its functions as they are written.
    pub instructions: Vec<Documented>,
}

/// An instruction that functions of a module name, which their machine has a doc of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Documented {
    /// Its name, as the machine writes it: `ld.global.f32`.
    pub name: String,
    /// Its doc.
    pub doc: String,
    /// Each place a function of the module names it, as the item that is the function and where a word of the name is
    /// written: a place for each word, in the order of the source.
    pub places: Vec<(usize, Span)>,
}

/// What an item of a module is, its kernels compiled.
#[derive(Debug)]
pub enum ItemOut {
    /// Rust, which passes through: a const of the module's own, or what kernite does not read.
    Rust,
    /// A const given, Rust's where its module is.
    Given,
    /// A static of the process's memory, as Rust lays it out, and where it named the module's items;
    /// or why it is none, and what stands for it. A refused module lays out none: each stands as its
    /// type has it, with no error.
    HostStatic(Result<Compiled<HostStatic>, Failed<HostStatic>>),
    /// A static of the GPU's memory, as the host reads it, and where it named the module's items; or
    /// why it is none, and what stands for it. The module the GPU loads has it. A refused module lays
    /// out none, as for the process's.
    DeviceStatic(Result<Compiled<DeviceStatic>, Failed<DeviceStatic>>),
    /// A helper, and what is wrong with it whether it is called or not: its body, its
    /// `#[instances(..)]`, then its attributes, `#[cooperative]` and the directives.
    Helper(Vec<Error>),
    /// A function of an ABI kernite compiles nothing for, which says so, unless its module is refused.
    Unknown(Option<Error>),
    /// A function the process runs; in a refused module, one that is not compiled: it has nothing
    /// to say, no instance, and is not written.
    Native(NativeOut),
    /// A function the GPU runs; in a refused module, one that is not compiled: it has nothing to
    /// say, and is never launched.
    Device(DeviceFnOut),
}

impl ItemOut {
    /// Where the item named an item of its module, or a constant of a module of Rust's by its path:
    /// a kernel's, in its body, in its `#[instances(..)]`, in its directives or in a helper it
    /// calls, and an `extern "ptx-func"` function's, in its body, whichever of the instances of
    /// either named them; a static's, in its type or what it holds. A helper has none of its own:
    /// the kernel or function that calls it named what it names. A const's definition is Rust's
    /// own, and the names in it are not the item's, but for the constants of a module of Rust's it
    /// names by a path: kernite takes their values for the item that names the const. Rust never
    /// sees these names, so whatever writes the item out for Rust says each at its place, where
    /// the item runs the code that has it.
    pub fn mentions(&self) -> &[Mention] {
        match self {
            ItemOut::HostStatic(Ok(s)) => &s.mentions,
            ItemOut::DeviceStatic(Ok(s)) => &s.mentions,
            ItemOut::Native(k) => &k.mentions,
            ItemOut::Device(k) => &k.mentions,
            _ => &[],
        }
    }
}

/// A function the process runs, compiled.
#[derive(Debug)]
pub struct NativeOut {
    /// Why it is not a kernel Rust may call: it is not an `unsafe fn`.
    pub not_unsafe: Option<Error>,
    /// What is wrong with its `#[instances(..)]`; then nothing of it is compiled.
    pub said: Option<Error>,
    /// The types of its parameters, worked out, as its first instance that compiled has them; none if none did.
    /// Whatever writes it out for Rust asks Rust there whether the elements of an aligned type, which no
    /// compile-time argument changes, are laid out as they were compiled.
    pub params: Vec<String>,
    /// Each instance that compiled, in order.
    pub instances: Vec<NativeInstance>,
    /// Where the instances that compiled named an item of the module, or a constant of a module of Rust's by its
    /// path.
    pub mentions: Vec<Mention>,
    /// Whether Rust gets its code: it is an `unsafe fn`, its attributes hold, each of its
    /// instances compiled, and it reaches the statics it names.
    pub written: bool,
    /// How many instances it lists, compiled or not; none if its attributes are wrong.
    pub count: usize,
    /// Each instance Rust gets the code of, by name, `tile::<4>`, and its listing, in order; none
    /// unless `written`.
    pub listings: Vec<(String, String)>,
    /// The statics its code names, those the functions it names or may reach at an address
    /// name, and on, in the module's order; none unless the process owns the statics.
    pub touched: Vec<String>,
    /// Why each instance that did not compile did not, in order.
    pub errors: Vec<Error>,
}

/// An instance of a function the process runs, compiled.
#[derive(Debug)]
pub struct NativeInstance {
    /// Its compile-time arguments; none for a function that takes none.
    pub args: Vec<Value>,
    /// Its code.
    pub naked: Naked,
    /// Each function its code names, `{fi}`, by index; none unless Rust gets its code.
    pub calls: Vec<Call>,
}

/// A function a kernel's code names, `{fi}`: by its name, and its instance's index among those
/// its `#[instances(..)]` lists, if it takes compile-time arguments or is no `unsafe fn`.
#[derive(Debug, PartialEq)]
pub struct Call {
    /// The function's name, `tile`.
    pub function: String,
    /// The instance's index in its function's `#[instances(..)]`; none for a function that takes no compile-time
    /// arguments and is an `unsafe fn`, which is the code of its own.
    pub instance: Option<usize>,
}

/// A function the GPU runs, compiled into the module it loads.
#[derive(Debug)]
pub struct DeviceFnOut {
    /// Why it is not a kernel Rust may launch: it is `#[cooperative]`, and not an `unsafe fn`.
    pub not_unsafe: Option<Error>,
    /// What is wrong with its `#[cooperative]` or its directives, else with its
    /// `#[instances(..)]`; then nothing of it is compiled.
    pub said: Option<Error>,
    /// Why each instance that did not compile did not, in order.
    pub errors: Vec<Error>,
    /// Where the instances that compiled named an item of the module, or a constant of a module of Rust's by its
    /// path.
    pub mentions: Vec<Mention>,
    /// How Rust launches it, if it is a kernel; none for a function the kernels call.
    pub launcher: Option<Launcher>,
}

/// How Rust launches a kernel of the GPU's.
#[derive(Debug, PartialEq)]
pub enum Launcher {
    /// Never: the kernel is `#[cooperative]` and not an `unsafe fn`, its attributes are wrong,
    /// or one of its instances did not compile.
    Never,
    /// Each instance, with the index of its symbol in [`DeviceOut::symbols`].
    Of(Vec<Launch>),
}

/// An instance of a kernel that Rust launches.
#[derive(Debug, PartialEq)]
pub struct Launch {
    /// Its compile-time arguments; none for a kernel that takes none.
    pub args: Vec<Value>,
    /// The index of its symbol in [`DeviceOut::symbols`].
    pub symbol: usize,
    /// What a launch must hold for a kernel that is no `unsafe fn` to be safe, which the host checks before the kernel
    /// runs; none for a kernel that is one.
    pub requires: Vec<Requirement>,
}

/// The module the GPU loads, put together from what the program keeps of the module's items.
pub struct DeviceOut {
    /// The module as the machine says it, for the program to put together.
    pub assembly: Assembly,
    /// Where the module's errors go: at the module's first item that is the GPU's, a static of
    /// its memory or a function it runs.
    pub at: Span,
    /// Each instance of each kernel Rust launches, by index: the code it is, by
    /// [`Kept::Code`](crate::Kept::Code), and its symbol.
    pub symbols: Vec<(usize, String)>,
    /// The item of the module that each of the assembly's code is of, by
    /// [`Kept::Code`](crate::Kept::Code): an instance of a function the GPU runs, in the order of
    /// the items.
    pub code_items: Vec<usize>,
    /// The item of the module that each of the assembly's statics is of, by
    /// [`Kept::Static`](crate::Kept::Static): a static of the GPU's memory that was laid out, in
    /// the order of the items.
    pub static_items: Vec<usize>,
}

/// A number a launch fixes, which a condition on the launch is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Quantity {
    /// How many threads each block has: the kernel's `ntid.x`.
    Threads,
    /// How many blocks the grid has: the kernel's `nctaid.x`.
    Blocks,
    /// The number that parameter `i` is, as the launch gives it.
    Param(usize),
    /// How many elements the memory has that pointer parameter `i` is lent.
    Len(usize),
}

/// What a condition on a launch keeps true of the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// No number the kernel works out wraps.
    Fits,
    /// Each element the kernel reaches of the memory of pointer parameter `i` is inside it.
    Inside(usize),
    /// No two threads write one element of the memory of pointer parameter `i`, and none reads one another writes.
    Apart(usize),
    /// Each load and store of the memory of pointer parameter `i` is at a multiple of the bytes it moves, the most of
    /// which is `.1`: the memory is at a multiple of them.
    Aligned(usize, u64),
}

/// A condition on a launch of a kernel that is no `unsafe fn`, which the host checks before the kernel runs: the sum of
/// its terms is not negative. A term is a factor and the quantities multiplied by it, none for a number alone. One
/// that is `Why::Aligned` has no terms: it says where the memory is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Requirement {
    /// The terms: each a factor, and the quantities multiplied by it.
    pub terms: Vec<(i128, Vec<Quantity>)>,
    /// What it keeps true.
    pub why: Why,
}
