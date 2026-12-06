# kernite

Kernels written where they are called, in Rust's syntax read as instructions over variables: compiled for x86-64
to assembly that changes only when they do, and for NVIDIA GPUs to PTX.

## A kernel

`#[kernite_macros::kernels]` on a module compiles each function in it that names an ABI. Its body is instructions,
called by name, over variables declared with a type and no value; kernite allocates the registers.

```rust
#[kernite_macros::kernels]
mod kernels {
    /// The sum of the eight floats at `xs`.
    pub extern "sysv64" fn sum8(xs: &[f32; 8]) -> f32 {
        let v: ymm;
        vmovups(v, [xs]);
        let high: ymm;
        vextractf128(high.xmm, v, 1);
        let sum: ymm;
        vaddps(sum.xmm, v.xmm, high.xmm);
        let pair: ymm;
        vmovhlps(pair.xmm, sum.xmm, sum.xmm);
        vaddps(sum.xmm, sum.xmm, pair.xmm);
        vmovshdup(pair.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, pair.xmm);
        ret(sum.xmm);
    }
}

/// `sum8` needs AVX, which it checks for when it is called, so any function calls it.
fn sum(xs: &[f32; 8]) -> f32 {
    kernels::sum8(xs)
}
```

`sum8` is a function of the signature it declares, and Rust calls it with no `unsafe`: kernite proves it safe, as "A
safe kernel" below says, and a kernel it cannot prove safe is an `unsafe fn`. Its body is the kernel in Intel syntax,
in an `#[unsafe(naked)]` function, and `kernels::LISTINGS` holds each kernel's listing for snapshots. Everything that is
not an instruction happens while the kernel compiles: `for` unrolls, `if` on a bool chooses, a function without an ABI
is a helper inlined where it is called, and `<const N: usize>` makes one generic. Each parameter and generic of a
function has a name of its own, but `_`. A parameter named `_` is given and not read, as in Rust, in a kernel of every
kind: the next parameter is read where the ABI puts it. Rust cannot pass `_` on, so the macros name it for Rust, and the
function Rust calls the kernel by takes it under that name. A generic kernel is compiled for each value its
`#[instances(1, 4)]` lists, each a kernel of its own, which Rust calls as it calls a generic function,
`kernels::dot::<4>(x, y, n)`; a value it does not list fails to build. A value known now holds at most 1048576 elements
in all, however its arrays nest, and a range as many. Each number, float and `bool` is an element, and so is each array
of none or one item, which costs memory of its own. A kernel declares at most 65536 variables, however its loops and
helpers repeat them. Working out a function takes at most 4194304 steps: each turn of a `for`, each instruction, call,
label or note, each number of a range, each item an array lists, as `[a, b]`, and each element of each `[x; n]`, of each
array a method makes, of each one copied from a name, as `let b: [u32; 4] = a;` and `for x in a` copy it, and of each
value an index takes or a note shows. A number read by name or worked out costs none of its own. Nesting is held to 64
levels, so that no kernel can run the compiler out of stack. Brackets, types, expressions, rows of `else if`s, consts
that name consts and a value's arrays each nest 64 deep at most, and each operator in `a + b + c` is a level of its
expression. A block, a `for` and an `if` are a level for what they hold, and count together with the expression inside
them, along the helpers that call one another. [`kernite-lang`](crates/lang/src/lib.rs) describes the language.

An integer known now is from -9223372036854775808 to 18446744073709551615 if it has no type, `200`, and from its type's
least to its greatest if it has one, `200u8`. A sum, a difference, a product, a quotient, a remainder or a negation that
is past it is an error at the operator, never a number that wrapped: `255 + 1` as a `u8` is "256 is out of range for
u8". A shift of an integer with a type drops the bits that leave its width, as Rust's does, `3 << 63` as a `u64` is
2^63, and so does a `!`: `!0` as a `u8` is 255. Those of one with no type are held to the range as the rest are:
`(3 << 63) as u64` is "27670116110564327424 is out of range for an integer". The work is done in 128 bits, and where
they cannot hold it, the error says that it overflows, with the operands:
`18446744073709551615 * 18446744073709551615` is "18446744073709551615 * 18446744073709551615 overflows". So is the
remainder of the least of a signed type by -1, `-128 % -1` of an `i8`, as in Rust, though it is 0: "-128 % -1
overflows". Its quotient is "128 is out of range for i8". A shift is by 0 to one less than the bits of what it shifts,
"a shift by 64 is not from 0 to 63".

A helper is always inlined, and nothing else is, so `#[inline]` changes nothing kernite compiles: kernite refuses it, in
every form, on a function or a static, at the `inline`. `#[inline(never)]`, `#[r#inline]` and
`#[cfg_attr(.., inline(always))]`, whatever the condition, are refused as `#[inline]` is, and Rust says none of its own.
On a const the attribute is Rust's, and Rust says what is wrong of it.

A type in a kernel's parameters or return means what it means in any function of the module: `super::W` is the `W`
beside the module of kernels, and `self::W` the one in it. It may name the kernel's compile-time arguments, as in any
generic function: in `fn arr<const N: usize>(p: *mut [u8; N])`, `arr::<2>` takes a pointer to two bytes. Rust takes the
argument in a type alone, `N` or `{ N }`, and no expression of it, `N + 1`. An error in a type is Rust's, a pointer's
among them, said once, at the type, in a kernel of every kind, and so is a lint, at the level the kernel's `allow`,
`warn`, `deny`, `forbid` or `expect` gives it: a kernel of instances, or one that runs on a grid, on x86 or on a GPU, is
no different from any function. Rust's lint of needless parentheses is one: `*mut ([u8])` has its warning, on x86 and on
a GPU as in a plain function, and `*const (dyn Debug + Send)`, where the pointer needs them, has none. The one exception
is a pointer that a kernel of instances gives back, which the next paragraph tells. A generic is a value: `<T>` is an
error at the `T`, and so is `impl` in a parameter's type or the result's, wherever in it, `x: impl Copy`,
`Option<impl Copy>` or `-> *mut impl Copy`, at the `impl`: in a parameter it makes the function generic over a type, and
in the result it hides one. kernite says both in the same words. The level of a lint holds at each name in the kernel's
code too, a deprecated item's, which a paragraph below tells.

A kernel's pointer to a type with a size, `*const T` or `*mut T`, is one register: `*const [usize; 3]` and
`*mut *const f32` are taken as `*const f32` is, on x86 and on a GPU. A pointer to a type with no size has two words, an
address and a length or a table, so it is an error at its type: take the address and the length as two parameters.
kernite tells a slice, a `str` or a `dyn`, or a tuple that ends in one, in parentheses or not, by what is written, and
says so in its words. Rust tells any other, whatever it holds and whatever it is called: `CStr`, `Floats` where
`type Floats = [f32];`, `Shown` where `type Shown = dyn Debug + Send;`, a struct of yours whose last field is a slice,
`(&u8, CStr)`. It says that the size cannot be known, at the type, for a pointer a kernel returns as well as for one it
takes, in a kernel of every kind. A type that Rust refuses by itself is its error alone, said once, at the type, in a
kernel of every kind: an argument that does not meet its struct's bound, `*const NeedsCopy<String>` where
`struct NeedsCopy<T: Copy>`, or an array or a tuple that holds a type with no size, `*const [CStr; 3]` or
`*const (CStr, u8)`. One case has two errors: in a kernel of instances, `-> *const (u8, [CStr; 3])` has Rust's error
twice, at `[CStr; 3]` and at the whole type. A type in a message is written as Rust writes it, `[usize; 3]` and
`fn(f16: u8)`. A block and the arguments of a macro are written as their source has them, as Rust writes a block it does
not work out: `Marker<{N*2}>` from `{N*2}`, `Marker<{ N * 2 }>` from `{ N * 2 }` and `m!(a+b)`. A run of spaces, line
breaks and comments is one space. The length of an array is worked out in the type of a parameter or a variable that is
an array, a reference to one or a name with arguments, and in those of its elements and arguments that are: with `N` as
3, `[usize; 6]` from `[usize;N*2]`, `&[usize; 6]` from `&[usize;N*2]` and `Wrap<[usize; 6]>` from `Wrap<[usize;N*2]>`.
In any other type, and in a result, it is written as its source has it: `(u8, [usize; N*2])` from `(u8,[usize;N*2])`.

A number's name in a kernel's parameters or return, `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `f32`, `f64` or
`bool`, means that number: `u64` is 64 bits. A module that gives the name another type, `pub type u64 = u32;` and a
`use` of it, would have Rust pass a `u32` where the listing reads 64 bits, so it is an error at the type. Rust says it,
once, in a kernel of every kind: it expected `u64` and found `u32`. A type with no size, `pub type u8 = [u8];`, adds
Rust's error that its size cannot be known, at the type too. Rust says nothing at the module's attribute.

A module may give the name of a primitive, `u8` or `str`, another type, and its kernels build as they do without, so
long as none takes or gives that name as a number: the Rust kernite writes names each primitive by its path,
`::core::primitive::u8`.

Rust names each primitive by a path as well as by its name, and kernite reads the path as the name:
`core::primitive::u64`, `::core::primitive::u64`, `std::primitive::u64` and `::std::primitive::u64` are all `u64`. A
name of the path written raw is the name Rust reads, so `r#core::primitive::u64` and `::core::primitive::r#u64` are
`u64` too. So it is for each of the 17 types of `core::primitive`: `bool`, `char`, `f32`, `f64`, `i8` to `i128`,
`isize`, `str`, `u8` to `u128` and `usize`. It holds wherever a type is written: the parameters and the result of a
kernel, a helper or an `extern "ptx-func"` function; the type of a compile-time argument,
`fn k<const N: core::primitive::u32>`; the type of a variable, a const or a static; and the type a cast is to. A kernel
written with the paths compiles to the listing, or the PTX, of the same kernel written with the names, and a message
says the name: `core::primitive::str` is `str` in it.

A path in a value that begins with a primitive's, and goes on by a name or none, is read from the primitive's name too:
`core::primitive::u32::MAX` is `u32::MAX`, `::std::primitive::f32::INFINITY` is `f32::INFINITY`, and
`core::primitive::f32::from_bits(..)` is `f32::from_bits(..)`. It holds wherever a value is written: a const, a static's
data, the length of an array, a compile-time argument, the values an instance lists, and the operand of an instruction,
on x86 and on a GPU. Here too a kernel compiles to the listing, or the PTX, it has with the names, and a message says
the name: `core::primitive::u32::NOPE` is `u32::NOPE` in "`u32::NOPE` is not a constant kernite knows".

kernite reads no other path as a primitive, and quotes it as written: `my::core::primitive::u64` and `crate::Word`,
which are paths to types of yours; `core::primitive::f16` and `core::primitive::f128`, which name no type, for
`core::primitive` has neither in the Rust kernite builds with; and, where a type is written,
`core::primitive::u64::MAX`, which names a constant. Nor does it read a name of yours as the type it stands for: `Word`
after `type Word = u64;` is quoted as `Word`. A place that takes no type of yours, a kernel's parameter say, refuses
each at the type, in the words it has for `Word`: "a kernel takes pointers, 64-bit integers and floats, not
`crate::Word`".

Rust is asked of the path as it is of the name, in a kernel's parameters and result. A module that gives `core` or `std`
another meaning, `use crate::fake as core;`, has Rust say, once, at the type, that it is not the number, as it does when
the module gives `u64` another type.

A value names a number's constants by a path, in a const, a static's data and the operand of an instruction, on x86 and
on a GPU. An integer has `MIN`, `MAX` and `BITS`: `u8::MAX`, `i64::MIN` and `usize::BITS`, of the ten integers kernite
has, `u8` to `u64`, `i8` to `i64`, `usize` and `isize`. `f32` and `f64` have `INFINITY`, `NEG_INFINITY`, `MAX`, `MIN`,
`MIN_POSITIVE` and `EPSILON`, with Rust's own values, and `f16` and `bf16` have the same six, with the bits that IEEE
754's rules give a float of their widths, 5 bits of exponent and 10 of fraction, and 8 and 7, for Rust has no such
floats to take them from. `core::f32::consts` and `core::f64::consts` have 27 constants, 21 that Rust has stable: `PI`,
`TAU`, `E`, `EULER_GAMMA`, `GOLDEN_RATIO`, `FRAC_PI_2`, `FRAC_PI_3`, `FRAC_PI_4`, `FRAC_PI_6`, `FRAC_PI_8`, `FRAC_1_PI`,
`FRAC_2_PI`, `FRAC_2_SQRT_PI`, `SQRT_2`, `FRAC_1_SQRT_2`, `LN_2`, `LN_10`, `LOG2_E`, `LOG10_E`, `LOG2_10` and `LOG10_2`;
and six that it has unstable, `SQRT_3`, `SQRT_5`, `FRAC_1_SQRT_2PI`, `FRAC_1_SQRT_3`, `FRAC_1_SQRT_5` and
`FRAC_1_SQRT_PI`. kernite names them as Rust does, by the path from `core` or `std`, `core::f32::consts::PI` or
`::std::f64::consts::LOG2_E`, with a name of the path written raw too, `std::r#f64::consts::r#E`. Each is Rust's own
value, bit for bit, and a kernel that names it compiles to the listing, or the PTX, of one that makes the same bits,
`f32::from_bits(0x40490fdb)`. Rust says of each of the six, at the path, "use of unstable library feature
`more_float_constants`", where the crate does not enable the feature, and kernite says nothing: its values are the bits
that Rust's nightly gives them.

In a module of kernels Rust holds each path to a constant to the bits kernite takes for it: kernite writes a check at
the path, in a const, a static's data and an operand, on x86 and on a GPU, and Rust runs it as it builds the module. A
module that gives a name in the path another meaning, `use crate::fake as std;`, where the meaning has a
`f32::consts::PI` of its own, has Rust's constant in kernite and its own in Rust, and Rust says, at the path,
"`std::f32::consts::PI` is not Rust's constant, which kernite takes, with the bits 0x40490fdb: a name in the path means
another thing in this module; write `::core::f32::consts::PI`". It says so of `std`, of `core`, and of an `f32` or an
`f64` that the module names a module of its own. Where the meaning has no constant at the path, Rust says what it says
of any path, that it cannot find `f32` in `std`, at the name, and kernite says nothing. Of a path that begins with
`::std` or `::core`, which name the crates whatever the module gives, Rust says nothing. A const of a module of consts
is Rust's where its module is, and holds nothing that gives `std` another meaning: a module of kernels that takes it is
asked nothing of its paths, whatever the module means by `std`.

The path without its root, `f32::consts::PI`, is Rust's only after `use std::f32;`: where the module has no such `use`,
Rust says "ambiguous associated type" at it, once for each place it is written. A path through the primitive,
`core::primitive::f32::consts::PI`, is no path of Rust's, `use std::f32;` or not, for `core::primitive::f32` is the
type, which has no `consts`: Rust says the same of it, as it is written. kernite takes both for Rust to refuse, and says
nothing, in a module of kernels and in a module of consts, and in the kernels that take its consts. No Rust reads the
text that `x86_str` and `ptx_str` are given, and kernite reads no `use`, so there it refuses the path without its root,
at its first token, and says the path to write: "`f32::consts::PI` is Rust's only after `use std::f32;`, which kernite
does not read: write `core::f32::consts::PI`". It refuses the path through the primitive as it is written:
"`core::primitive::f32::consts::PI` is not a constant kernite knows".

A path that names no constant kernite knows is kernite's error alone, at the path, and Rust is not asked of it:
"`std::f32::consts::NOPE` is not a constant kernite knows". So it is for a name that the two modules have not; a type
that has no `consts`, `f16::consts::PI`; a constant that Rust has in a module of its type too, `std::u32::MAX` or
`core::f32::MAX`; and a number's own constant that kernite has no value for, `f32::NAN`, `f64::DIGITS` or `u128::MAX`.
A number's own constant, `u32::MAX`, is not asked of Rust either: a module may give `u32` another type, and its kernels
build as they do without.

Any other type a kernel takes or gives back is kernite's error alone, at the type, once for each instance: `f128`,
`[f16; 4]`, `(f16, u64)`, `&f16`, `!` as a parameter, `[u64]`, `str`, `dyn Fn()`, an `f16` or a `bf16` on x86, or a type
of yours, whatever it is called: a type of the crate's named `f16` or `f128` is one, and Rust does not call its `use`
unused. Rust says nothing of the type beside it: not that it is unstable or has no size, as it says wherever the type is
named, and nothing at a call of the kernel, which the crate's own code makes as it makes any call. What Rust says of any
function's signature it still says: a lifetime it cannot find, as for a result `&u64` with none to take, on x86, or for
an `'a` not declared; a `_` in a result; and a module where a type is written. Rust expected a type and found a module
in `x: core::f16`, or in `[core::f128; 2]` on a GPU. It does so too for an `f16` or an `f128` where the kernel's module
imports a module so named, `use crate::f16;` with `x: f16` or `x: [f16; 4]`: Rust reads the name as the module. A
pointer to such a type is a pointer, and is said as above: `*mut f128` is Rust's error that `f128` is unstable, and
`*mut [u64]` is kernite's, for it has two words. An `f16` or an `f128` that kernite does not see as a type keeps Rust's
word that it is unstable, beside kernite's error: one that a macro writes, `half!()`, or one in an expression of the
type, as in an array's length, `[u8; size_of::<f16>()]`.

An x86 kernel that runs on a grid, and a GPU kernel, return nothing: a result is kernite's error, at the type.
Rust sees the type as it sees a plain x86 kernel's, and says what it says of any function's result, once, at the type,
in the same words. A pointer to a type with no size, `-> *const CStr`, has Rust say that the size cannot be known, and
`-> *const NeedsCopy<String>` that the bound is not met. A lifetime it cannot find, `-> &'a u64`, a `_`, `-> *const _`,
a module where a type is written, `-> core::f16`, and an `f128` behind a pointer, `-> *const f128`, are Rust's errors
beside kernite's. An import that only the result names is used, so Rust does not call it unused, and Rust says nothing
at a call of the kernel. A GPU kernel's launcher is a method, so the `&` of a result, `-> &u64`, takes the lifetime of
`self`, and Rust has none to ask for. A pointer of two words to a type Rust refuses by itself, `-> *mut dyn Copy`, is
kernite's error alone, though Rust says its own of a plain kernel's result. A result of `()` is no result, and no
error.

A helper is compiled where a kernel calls it, and an `extern "ptx-func"` function is a `.func` of the GPU's module, so
Rust sees neither. Where kernite finds any error in the module, Rust is shown the types of every helper and function of
the module, one that no kernel calls too: each compile-time argument's, each parameter's and the result's, as it sees a
kernel's. An import that only these types name is used, so Rust does not call `use super::Ret;` unused beside kernite's
error at `Ret`, which is said once: at the argument of a call of the helper, at the result of a helper that is called,
or at the type of a function. Rust says of the types only that a lifetime is not declared, `x: &'a Ret`; that a module
is where a type is written, `x: core::f16` or `x: core`; and what a macro writes, `x: half!()` with an `f16`, which is
unstable. It says the same of the types of a helper that no kernel calls, of which kernite says nothing. It says nothing
of a type it refuses by itself, `[u64]`, `f128` or `_`. In a module with an error of kernite's, it says nothing of any
name it cannot find, `gpr` or `local<[u32; 4], 16>` in these types, or a const that `cfg` leaves out, until the errors
are mended. A function's types are shown where `cfg` keeps the function and the error is said. A module that builds is
shown none of them, so an import that only a helper names is unused to Rust, which says so as it does of any import that
nothing names.

A helper and an `extern "ptx-func"` function are no symbol of the host's, nor a function of Rust's, so each takes the
attributes that say how Rust has it, and no other: a doc, `cfg`, `deprecated`, the level of a lint, `allow`, `warn`,
`deny`, `forbid` or `expect`, and a `rustfmt` attribute, each alone or in a `cfg_attr(..)`, whatever its condition.
kernite refuses any other, as an error at its name, which says that the item is a helper or an `extern "ptx-func"`
function, which the attribute is not for: `#[unsafe(no_mangle)]`, `#[unsafe(export_name = ..)]`,
`#[unsafe(link_section = ..)]` and `#[used]` are for a symbol of the host's, `#[cold]` and `#[track_caller]` for a
function of Rust's, `#[must_use]` and the rest of Rust's for an item of its own, and `#[foo]`, which nothing defines,
for none. Rust reads the `deprecated` of each as it reads a function of its own, though no kernel names it: a
`deprecated` that is malformed is Rust's error at the attribute.

A name written raw is the name Rust reads, in a type as in a value's name: `r#u64` is `u64`, `*const r#u8` is
`*const u8` and `[r#f32; 4]` is `[f32; 4]`, in a parameter, a result, a variable, a compile-time argument's type,
`<const N: r#u64>`, a const and a static. A kernel written so compiles to the listing, or the PTX, of the one written
plain, and the launcher of a GPU kernel that takes `r#f16` or `r#bf16` takes kernite-cuda's half, as it does for `f16`
and `bf16`. A type kernite refuses is refused as it is written plain: `r#f16`, `[r#f16; 4]` and `r#f128` are its error
alone, at the type, once for each instance, as `f16`, `[f16; 4]` and `f128` are, and it says the type as Rust reads it,
`f16` and not `r#f16`.

A keyword written raw is a name, and no keyword: `r#dyn::Foo` is a struct in a module named `dyn`, `r#mut<u64>` is a
generic struct named `mut`, and a pointer to `r#dyn::Foo` has one word, as Rust has it, where a pointer to `dyn Foo` has
two. So it is for every keyword Rust lets be written raw, `r#for`, `r#true` and `r#type` as `r#dyn`. A kernel that names
a type so compiles to the listing, or the PTX, of one that names types of the same layout by words that are no keywords,
`dyn_::Foo` say. An error says the keyword as it is written, `r#dyn::Foo` and `r#mut`: without its `r#` the word is the
keyword, and not the name.

An attribute of kernite's written raw is the attribute: a kernel's `#[r#instances(1, 2)]`, a GPU kernel's
`#[r#cooperative]`, `#[r#maxntid(..)]`, `#[r#reqntid(..)]`, `#[r#minnctapersm(..)]` and `#[r#maxnreg(..)]`, and a
module's `#[kernite_macros::kernels(r#consts = crate::model::sizes)]`. A kernel written so compiles to the listing, or
the PTX, of the one written plain. An attribute written raw is wrong as the plain one is: the same error, in the same
words, at its name, which starts at the same `line:column`, and Rust adds none of its own. So `#[r#maxnctapersm(..)]` is
refused as `#[maxnctapersm(..)]` is.

Five names cannot be written raw, as in Rust: `self`, `Self`, `super`, `crate` and `_`. In a module of kernels Rust
refuses one written so at each place, in its own words, "`self` cannot be a raw identifier", and an `r#` that no name
follows as well. Of a parameter or a compile-time argument so named it says that alone: the macros name it for Rust, as
they name a parameter `_`, and write the name no more. kernite refuses each where it reads a module from text, as
`kernite::x86_str` and `kernite::ptx_str` do: at its `r#`, "`self` cannot be written raw" and "`r#` comes before a
name, as in `r#u64`", wherever a name is written, an attribute's too. Any other name can be written raw, a weak keyword
or a reserved word as well, `r#union` and `r#gen`.

A `mut` before a parameter's name is taken and means nothing, in a function of every kind: an instruction may write any
variable, which Rust cannot see. So the macros write no `mut` for Rust, which would say that the variable does not need
to be mutable, and in a naked function that patterns are not allowed there.

A parameter named `self` or `Self`, written plain, is Rust's error as of any function that is no method, at the name,
and nothing more: that `self` is only allowed in associated functions, or is unexpected where it is not the first
parameter, or that `Self` is not found in this scope. So it is in a kernel of every kind, in a helper and in an
`extern "ptx-func"` function, with `mut` before the name too, of which Rust says no more than of a function's: before
`Self`, that `mut` must be followed by a named binding. The macros name it for Rust, as they name a parameter `_`, and
give Rust a function of its own that never runs, to say it in. That function has `_` in the place of each other
parameter, and each is of the type `()`, so Rust says nothing there of a type as written, that it cannot find `gpr` or
that `f128` is unstable, nor that a parameter is unused.

A space is what Rust reads as one: U+0009 to U+000D, U+0020, U+0085, U+200E, U+200F, U+2028 and U+2029, which Rust's
lexer calls Pattern_White_Space. Each other character that Unicode calls a space, U+00A0, U+1680, U+2000 to U+200A,
U+202F, U+205F or U+3000, is no space, as in Rust, and is refused at the character: "unexpected `\u{a0}`". A character
that is not printable ASCII is shown in that error as Rust shows it, `\u{a0}`, and one that is, as it is.

A name is what Rust reads as one: `_`, or a character that Unicode says starts an identifier, XID_Start, and then each
that goes on one, XID_Continue, in the Unicode 17.0.0 of Rust 1.100. So `a·b`, `a‿b` and an `e` with U+0301 after it are
names, and `a½` and `a²` are not: the name ends at the `a`, and the character after it is refused at the character,
"unexpected `\u{bd}`". `·` and U+0301 go on a name and start none, so `·a` is refused at the `·`. A name is read in NFC,
as Rust reads it, so each spelling of a name is that name: `café` with `é` as U+00E9 and with `e` and U+0301 is one
helper, one variable, one const or one kernel, which `x86_str` finds by its name in either spelling. Two functions so
named are refused as two of one spelling are, "`café` names another function of the module as well", and a listing
writes the name in NFC.

A string is plain or raw, as in Rust, wherever kernite takes one: a note's text, `note(r#"a "b""#)`, and the ABI of a
function, `extern r"sysv64"`. A raw string has no escapes, and ends at the first `"` that has as many `#` after it as
the string began with, so `r##"a "# b"##` holds a `"#`. A string that is never closed, plain or raw, is refused where it
starts: "this string is never closed". So is a raw string of more than 255 `#`, as Rust refuses it. A CRLF in a string,
plain or raw, is a LF, as Rust reads it. A CR that no LF follows is refused at the CR, as Rust refuses it, in a string,
plain or raw, and in a doc comment: "a CR on its own is not allowed in a string, as in Rust: write `\r`", "a CR on its
own is not allowed in a raw string, as in Rust" or "a CR on its own is not allowed in a doc comment, as in Rust". A
comment that is no doc comment takes it, as Rust does, and so does a string that writes it by the escape `\r`.

A plain string takes the escapes that Rust reads: `\n`, `\r`, `\t`, `\0`, `\\`, `\'` and `\"`; `\x41`, of two hex
digits, 7f at most; `\u{e9}`, of one to six hex digits in braces, with `_` allowed after the first, that make a
character; and a `\` that ends a line, which leaves out the line break and the spaces, tabs and line breaks after it, a
CR on its own too. So `note("caf\u{e9}")` shows `café`, and `extern "sysv\x364"` is `sysv64`. Any other escape is
refused at its `\`, as Rust refuses it, with one of three messages: "`\q` is no escape, as in Rust: a string has `\n`,
`\r`, `\t`, `\0`, `\\`, `\'`, `\"`, `\x41`, `\u{e9}` and a `\` that ends a line", "`\x` takes two hex digits, 7f at
most, as in Rust: write a greater character as `\u{80}`" or "`\u` takes one to six hex digits in braces, as `\u{e9}`, of
a character: not d800 to dfff, and 10ffff at most, as in Rust".

A note's text holds no NUL, on any machine, as `ptxas` reads a NUL as the end of the module. It is refused at the
string, whether the NUL is an escape of a plain string, `\0`, `\x00` or `\u{0}`, or the character itself, in a plain or
a raw string: "a NUL is not allowed in a note, on any machine: `ptxas` reads it as the end of the module".

A note shows a value by its name in braces, `note("acc {k}")`, and reads the name as `format!` does: it comes right
after the `{`, and spaces, as `char::is_whitespace` says, may come after it, before the `}`. So `{k }` shows `k`, and
`{ k}` is refused at the string: "a note's name comes right after its `{`, with no space before it: `{k}`". A note has
no arguments, so braces with no name in them, `{}` or `{ }`, are refused at the string too: "a note has no arguments for
`{}`: its braces hold a value's name, `{k}`". Any other character in the braces is refused at the string, the `:` of a
format too, `{k:x}`, for a note has none. It is shown as `format!` shows it, by `char::escape_debug`, so `§` as it is
and U+200E, which shows as nothing, as `\u{200e}`: "unexpected `\u{200e}` in the braces of a note, which hold a name and
then spaces". The name is not read in NFC, as `format!`'s is not: `{café}` with `é` as U+00E9 finds `café` declared in
either spelling, and `{café}` with `e` and U+0301 finds neither.

A macro's fragment is one operand, or one type, wherever kernite reads it, as Rust reads it. With `$n:expr` as `1 + 2`,
`$n * 2` is 6, and not the 5 that `1 + 2 * 2` is. It is so in a kernel's expression, on x86 and on a GPU, under a `-`,
in the length of an array, in `#[instances(..)]`, and in a const, which is 6 to Rust too. A `$t:ty` is one type in a
parameter's type, in a result and in an argument of a type, `*const Wrap<$t>`. It is one behind a pointer, a reference
or an arrow too: `*const $t` with `$t` as `dyn Debug + Send` is a pointer to one type, as `*const (dyn Debug + Send)`
is, and `fn() -> $t` a function pointer that gives back one, and Rust does not call the `+` of either ambiguous.
kernite's errors name such a type with its bounds in parentheses behind a pointer, a reference or an arrow,
`&(dyn Debug + Send)`, as if they were written so. Anywhere else, and for a fragment with no bounds of its own, they say
the fragment as it is written: `Wrap<dyn Debug + Send>`, `*const [u8]`. An error in a fragment is said where the
fragment is written, in the call of the macro. Rust says its error of the whole fragment where the fragment starts: that
`1u16 + 2` is no `u8`, at the `1u16`. Where kernels of one macro take the same `$t:ty`, `$t:path`, `$t:ident` or
`$t:tt`, a result with a `&` before it, `&$t`, `Option<&$t>` or `&$a::$t`, has Rust say, at the `&` of each, that it has
no lifetime to take, as for kernels written out, wherever the macro is defined, and whether it writes the body or its
call gives it, a `$b:block`. Its help to return an owned value takes out that `&`, and the `mut` after it, and no more
of the macro. An `$i:ident` or a `$t:tt`, a fragment that holds no operator, `u8::MAX` or `st.global`, and one that no
operator is next to, `let k = 2 + 3` as a `$s:stmt`, are read as they are written.

The kernels read the module's consts as values known now, and so does Rust. Consts that modules share, as a model's
CPU kernels and GPU kernels share its sizes, are a module of their own, which `#[kernite_macros::consts]` is on, and a
module of kernels takes them by its path, `#[kernite_macros::kernels(consts = crate::model::sizes)]`: its kernels read
them as the module's own, and Rust sees them there by a `use` the macro writes. A module of consts is the crate's own,
and holds `pub` consts of what kernels read, numbers, floats, `bool`s, arrays of them and expressions of these; a
module that takes them may not have a const, a function or a static of its own of one of their names. Each const,
function and static of a module has a name of its own.

kernite refuses a module of kernels whole, at its attribute, for an argument of `#[kernels]` that is not `consts =
path`, such as `consts = 5`, and for consts given in a crate with no dependency named `kernite-macros`. It says so once,
there, and the module stays. Each of its kernels is a stub, as one that does not compile is. Each of its statics is a
static of its type, holding zeros, if kernite works its type out and takes its name and its type, and one whose elements
are of any type if not. So Rust says nothing of the code that names the module's items, wherever it is, but for two
kinds of use, beside the refusal. A use that the type of the first kind of static does not fit is Rust's error, as it is
for a static that compiles. A use of the second kind that says no type for its elements has Rust ask for it. The module
is given no consts, so a type that reads one is of the second kind. kernite checks none of the items, so it says nothing
it would find in them, such as a kernel that must be `unsafe` and is not, an ABI it does not know, what a static holds,
or what compiling a kernel finds. It compiles nothing of the module, so a workspace `name` that is not a string is no
error at it. No room is counted for the statics, so a crate with no dependency named `kernite-macros` is not told it
needs one for them. What the macro finds in writing the module for Rust is said, as for any module: the dependency the
crate needs, `kernite-cuda` for a GPU item that `cfg` keeps and `kernite-cpu` for an x86 static or kernel on a grid; a
compile-time argument named as a parameter of a launcher or of a `_blocks` method, `__kernite_grid`, `__kernite_threads`
or `__kernite_shared`; and a GPU kernel or a static named as a cooperative kernel's `_blocks` method.

A module kernite cannot read is refused whole as well, and stays with every item kernite can read. A `const` or a
`static` it cannot read ends at its `;`, for its value may hold a `{..}`, as in `= { 1 };`. Any other item ends at its
first `;`, or at its first `{..}` outside `<..>`: a function at its body. The items after it are read as they are. If
items share a name, it knows one of them: a const before a function, a function before a static, else the first. If it
cannot read an item and reads no function that names an ABI, it knows no static, for the kernels say whose a static is,
the process's or the GPU's. If brackets nest too deep, it knows no item. Its items are as in a module refused at its
attribute, with two differences: the module is given the consts it takes, and kernite says nothing of an item of its own
that has the name of one. The error is said once, where it can be mended. If the module's attribute is refused too, that
refusal is said instead. So Rust says nothing of the code that names an item kernite knows, by a path, by a `use` or by
a glob, beside the error. Of a name kernite does not know, as that of an item it cannot read, Rust says nothing of a
path or a `use`, for the error is in the module. It cannot find the name by a glob or as a method of `Kernels`, as it
cannot find a name that no module has. A glob that finds none of what it names is unused, and Rust warns of it.

A path to a module of consts that Rust cannot find, as in `consts = crate::model::sizs`, is told once, by Rust, at the
name it cannot find. So is a path to a module with no `#[kernite_macros::consts]` on it, at the module's name: Rust says
the module has no `__kernite_consts`, which that attribute writes. Rust's error is an unresolved import, of the path as
the macro writes it, from a module of its own in the module of kernels. A path from `self`, `super` or a name is said
from there: `nope` is `super::super::nope`. A name after the first is said in the module before it, which the macro
names `__`, that module's name, `_` and a number: `crate::hidden::nope` is `__hidden_3::nope`. The macro cannot tell
that the path fails, for Rust finds the path after the macro runs. The module of kernels stays, with nothing in it. Rust
says nothing of the code that names its items by a path, wherever it is. A glob of the module brings in nothing, and
Rust warns of that alone. A `use` of an item by its name, `use crate::cpu::step;`, is Rust's error as well, for the
module has no `step` until the path is mended.

An argument of `#[consts]`, as in `#[consts(x)]`, is told where it is, and changes nothing else. The module is the one
it is without the argument: its other errors are said, and Rust says nothing of the code that names its consts, nor of
the modules of kernels that take them.

A function or a static that `cfg` leaves out says nothing, as Rust says nothing of a function it leaves out. A macro
runs before Rust knows which `cfg` holds, so kernite compiles each one, and puts each error it finds in one under the
same `#[cfg(..)]` or `#[cfg_attr(.., cfg(..))]`: a kernel that does not compile, or is not `unsafe` where it must be, a
helper, a static. Where `cfg` leaves them out, the crate builds without a word; where it keeps them, each error is said
where it is. A crate that keeps its x86 kernels on x86-64 alone, by `cfg(target_arch = "x86_64")`, builds for another
machine without a word, though only x86-64 has `extern "sysv64"`: each function kernite writes for a kernel is under the
kernel's `cfg` too, as one for each instance of a kernel of compile-time arguments or of one that runs on a grid.

A kernel names the items of its module that it uses: a const it reads, a static, a helper, a kernel or an
`extern "ptx-func"` function it calls. A kernel names an item in its body, in its `#[instances(..)]`, in its directives
or in a helper it calls; an `extern "ptx-func"` function names one in its body; a static, in its type or in what it
holds. A helper names nothing of its own: the kernel or function that calls it names what it names, where the helper
writes it, and only where `cfg` keeps the helper as well as the kernel. What a const names in its definition is Rust's
own, and not the kernel's.

A kernel that `cfg` keeps names only what `cfg` keeps. Where it names an item `cfg` leaves out, the name is an error,
said at the name, once for each place it is written, in a kernel of instances too. Rust never sees a kernel run, so
kernite says it. Of the items that are Rust's, a const, a static in the process's memory and an x86 kernel that takes no
compile-time arguments, kernite writes the name for Rust where the kernel writes it, under the kernel's `cfg`, and Rust
says what it says of any name it cannot find, `cannot find value`, in a module where kernite says no error. Of the rest,
which Rust has no item for, a helper, an instance of an x86 kernel, an `extern "ptx-func"` function and a static in the
GPU's memory, kernite says that `seven` is left out by `cfg` where `calls_seven`, which names it, is kept. Where `cfg`
leaves out the kernel too, or keeps the item wherever it keeps the kernel, nothing is said. A kept kernel that calls a
helper `cfg` leaves out, itself or through a helper `cfg` keeps, is told of the helper alone, whatever the helper names.
One that calls a helper at two places, one of them in a helper `cfg` leaves out, is told of what the helper names, once.
A const that `cfg` leaves out with every item that names it is not said of, and one that `cfg` keeps and only items
`cfg` leaves out name is unused to Rust, which says so as it does of any const that nothing names.

Rust tells of an item of a module of kernels that has no doc, where `missing_docs` is on, as it tells of an item of
plain Rust: at the item's `pub`, and not at the module's attribute. That holds of a static of x86 kernels, of a static
of GPU kernels, which Rust has as a method of `Kernels`, and of an x86 kernel. Clippy tells there too of a public x86
kernel that is an `unsafe fn` and whose docs have no `# Safety`, as it does of any public `unsafe fn`. Neither tells of
a GPU kernel or an x86 kernel that runs on a grid, whose launcher the macros write with a doc, a `# Safety` where it is
an `unsafe fn`, nor of an x86 kernel that names a static of its module, or that is an `unsafe fn` whose code needs a CPU
feature past x86-64's own, plain or of instances: the macros write its `# Safety` where its docs have none, and add to
the one they have.

The macros take a heading of the word Safety alone for the docs' `# Safety`: `Safety` or `SAFETY`, in emphasis or not,
of any level, written as Markdown has a heading, with `#`s or with a line of `=` or `-` under it, in a block quote or a
list item or not, as rustdoc reads the docs. The words in a sentence are no heading, nor is a title that says more, `#
Safety notes`, nor is a line of a code block, fenced or indented, or of a block of HTML. Clippy takes more for a `#
Safety`: a title that has the word among other text, `# Safety *now*`, a title of two lines, one of them the word, and a
title in a footnote or right after the definition of a link. Where it takes one that the macros do not, the docs have a
`# Safety` of the macros' own as well. What the macros add to the docs' `# Safety`, the sentence on the module's memory
and the CPU features, is its last paragraphs, before the next heading of its level or higher; where the docs have none,
the macros write a `# Safety` of their own at the end of the docs. A paragraph of theirs that is no part of a `#
Safety`, the grid an x86 kernel runs on and the launch of a safe GPU kernel that is checked first, comes at the end of
the text before the docs' first heading, so that no heading of the user's has it. Each paragraph of theirs has a blank
line after it, as before it, so that a title with a line of `=` under it, or a list, that comes next is not a line of
it. Each line of theirs has as many spaces before its text as the docs' lines of text share, as rustdoc counts them, a
space and a tab alike. rustdoc takes that much off each line of text, so docs indented as a module's code, as a `/** */`
in a module is, are not read as a block of code. None goes in a block quote or a list item, which it would end: a
heading in one is where its block begins, and what the macros add to a `# Safety` in one comes after the block, even
where the block has a heading after it. Where the docs end in a code block or a block of HTML that they leave open, what
the macros add comes after it. A doc of a macro's text, `#[doc = include_str!("..")]` say, the macros cannot read: they
take it for a line of text with no space before it. Where it holds more, a heading or a block that it leaves open, they
may read the docs otherwise than rustdoc does, and Clippy may tell of the kernel.

A deprecated item that a kernel names is told of by Rust at the name, once for each place the kernel writes it.
`lea(p, [COUNTS]);` of a deprecated static is a warning at `COUNTS`, with the note of the attribute, `call(v, old, ());`
of a deprecated x86 kernel is one at `old`, and `call(old::<2>, p);` of an instance of one that takes compile-time
arguments is one at `old` too, as a use of a generic function of Rust's is. A static in the GPU's memory is told of as a
use of its method, `Kernels::COUNTS`. Rust never sees the code of a helper, an `extern "ptx-func"` function or a GPU
kernel, so a deprecated one is told of as a use of a function of its name that kernite writes, and Rust says its path
with an `_`, `cpu::_::touch`: `touch(p);` of a helper, `call(v, gcd, (a, b));` and `mov.u64(fp, gcd);` of a function,
and `mov.u64(fp, run);` of a kernel are each a warning at the name, with the note of the attribute. A use inside the
deprecated item itself is not told of, as in Rust. Rust says nothing at the module's attribute, nor of an item that no
kernel names, but for an error in its `deprecated`, which Rust reads as it does of a function of its own: it says the
error once, at the attribute, whatever places name the item. An x86 kernel of instances is a function for each instance,
and the code of a helper is part of each x86 kernel that calls it. Where the build is incremental, as the dev profile's
is, Rust tells of the first place each function writes the name: once for each instance, and for a place in a helper,
once for each kernel that calls it. `old::<2>`, a helper, an `extern "ptx-func"` function and a GPU kernel are told of
once at each place, whatever instances of a kernel write it and whatever kernels call the helper it is in.

The level of a lint that a kernel sets holds at each of these places, as in a function of Rust's. `#[allow(deprecated)]`
on a kernel has Rust say nothing at any of them, on x86 and on a GPU; `warn`, `deny` and `forbid` make each a warning or
an error, though the crate allows the lint or denies it; and `expect` is met by each: Rust says nothing of them, and of
a kernel whose code names no deprecated item, that the expectation is unfulfilled, once, at the attribute. A GPU kernel
in a crate without `kernite-cuda` has its places at its level too, beside the error that says the crate needs it. Where
a kernel with a level calls a deprecated helper, GPU helper or `extern "ptx-func"` function, Rust says the kernel's name
in the path, `cpu::warned::_::touch`, as the function of the item's name is in the kernel's own function, one for all
the kernel's places. Where the build is incremental, Rust counts an error in the item's `deprecated` once for each
function that has it: the function of each kernel, helper or function with a level whose code names the item, the one of
all the other places that name it, and the launcher of a GPU kernel. A helper, a GPU helper and an `extern "ptx-func"`
function have a level of their own for their code, and the level of the kernel that calls them does not reach in:
`touch(p);` in a helper with `#[allow(deprecated)]` says nothing, whatever kernel calls it, and in one with no level it
is told of at the module's level, though the kernel allows the lint. A helper is compiled only where a kernel that `cfg`
keeps calls it, so Rust says nothing of the `expect` of a helper or a GPU helper that no such kernel calls, whatever its
code names; an `extern "ptx-func"` function is compiled whether a kernel calls it or not, and its `expect` holds as a
function's does.

One place does not have the level of its code: the first an x86 kernel writes the name of a static, or of a kernel that
takes no compile-time arguments. The name is an operand of the kernel's function, so Rust tells of it at the level of
the kernel, whichever code writes it: a place that only a helper writes first is told of at the kernel's level, or at
the module's where the kernel sets none, though the helper has a level of its own. Where the kernel allows the lint or
expects it, Rust says nothing of the operand, and the place has the level of its code. The function is naked, and Rust
takes no `expect` on a naked function: a plain x86 kernel with an `expect` is Rust's error, "the `expect` attribute is
incompatible with `#[unsafe(naked)]`". A kernel of instances, or one that runs on a grid, takes `expect`, as the
function of each instance allows the lint instead: where the crate forbids the lint, Rust says at the attribute that
neither the `expect` nor the `allow` can overrule the `forbid`.

The level of a lint that a static sets holds at each place its type or its data names an item, as in a static of Rust's:
a static of x86 kernels, in reach of `rip` or far from it, and a static in the GPU's memory. `#[allow(deprecated)]` on
`static S: global<[u8; N]> = [K, K];`, with `N` and `K` deprecated consts of the module, has Rust say nothing of any of
the three places, though the crate denies the lint. `warn`, `deny` and `forbid` make each a warning or an error, though
the crate allows the lint or denies it; and `expect` is met by each: Rust says nothing of them, and of a static whose
type and data name no deprecated item, that the expectation is unfulfilled, once, at the attribute. A static that sets
no level is told of at the module's level. A static in a crate without the crate it needs, `kernite-cpu` for one of x86
kernels and `kernite-cuda` for one in the GPU's memory, has its places at its level too, beside the error that says the
crate needs it.

A module holds what `cfg` keeps: Rust puts it together, where it knows which `cfg` holds. `LISTINGS` has the listing
of each x86 kernel that compiles and `cfg` keeps, and of no other. A module of x86 kernels has it whether its kernels
compile or not, so Rust says nothing of the code that names it, and it is empty where none compiles. A module of GPU
kernels alone has none. `PTX` has each GPU kernel, function and static that `cfg` keeps, for the PTX and the GPU that
the kernels and functions kept need, and `Kernels::load` asks the driver for the names of those alone.

kernite reads every item before Rust knows which `cfg` holds, as Rust parses every item before it does, so an item it
cannot read is said whatever `cfg` holds, as Rust says a syntax error in a function it leaves out: the head of a
function, as `fn k<T>()`, rests on no other item. What rests on all the items together is said whatever `cfg` leaves
out: a name that two items share, though each is under a `cfg` the other is not.

The x86 target knows every instruction of x86-64-v3 and ADX, in each form `llvm-mc` takes, all listed in one table,
[`forms`](crates/x86/src/forms.rs): x86-64's own on integers of 8 to 64 bits, SSE's to SSE4.2's as AVX writes them,
`vaddps` and not `addps`, and AVX's, AVX2's, FMA's, F16C's, BMI1's, BMI2's, LZCNT's, POPCNT's, MOVBE's and XSAVE's; and
ADX's `adcx` and `adox`, which are past x86-64-v3 and need the CPU feature `adx`: `adcx` adds with the carry flag and
writes it alone, and `adox` the overflow flag, so that a kernel runs two carry chains at once. It leaves out the
stack's, which is the frame's, the strings', `loop`, x87's, MMX's and the system's; and `vzeroupper` and `vzeroall`,
which clear registers whatever variables are in them, and clear no variable that is spilled: kernite writes `vzeroupper`
where a kernel needs it, and a kernel clears a variable with `zero`.

Some instructions name registers of their own, which a kernel does not: it gives a variable for each, after the
instruction's other operands, the high half of a pair first, as Intel writes it, and kernite places each variable in its
register:

- `mulx(hi, lo, b, a)` multiplies `b` by `a`, in `edx` or `rdx`, into `hi:lo`.
- `mul(b, hi, lo)`, and `imul` of one operand, multiply `lo`, in the accumulator, by `b` into `hi:lo`; at 8 bits
  `mul(b, x.r16)` multiplies the low byte of `x` into `x.r16`.
- `div(b, hi, lo)` and `idiv` divide `hi:lo` by `b`, and write the quotient to `lo` and the remainder to `hi`; at 8 bits
  `div(b, x.r16)` divides `x.r16`, and writes the quotient to its low byte and the remainder to the byte above.
- `cbw(x.r16)`, `cwde(x.r32)` and `cdqe(x)` widen a signed number in the accumulator; `cwd(d.r16, x.r16)`,
  `cdq(d.r32, x.r32)` and `cqo(d, x)` write the sign of `x` to each bit of `d`.
- A shift or a rotation by a count in a gpr gives it in its r8: `shl(x, n.r8)`, `shld(x, y, n.r8)`. kernite places it in
  `rcx`, and the listing names it, `cl`. The count is cut to its low 5 bits, 6 at 64 bits, and one of 0 changes no flag.
- `cmpxchg` and `lock.cmpxchg` compare with `al`, `ax`, `eax` or `rax`, and `cmpxchg8b` and `cmpxchg16b`, with `lock.`
  too, compare memory of 8 or 16 bytes with `edx:eax` or `rdx:rax` and, where they are equal, store `ecx:ebx` or
  `rcx:rbx` there, each a gpr of the width of the others: `lock.cmpxchg([p], new, old)`,
  `lock.cmpxchg16b([p], new_hi, new_lo, old_hi, old_lo)`.
- `cpuid(a, b, c, d)` writes what the CPU says of the leaf in `a` and the subleaf in `c` to all four, in `eax`, `ebx`,
  `ecx` and `edx`, each a gpr's r32.
- `rdtsc(hi.r32, lo.r32)` reads the time stamp into `hi:lo`, and `xgetbv(hi.r32, lo.r32, n.r32)`, which needs the CPU
  feature `xsave`, the extended control register that `n` names, XCR0 for 0; one the CPU has not stops the process with
  SIGSEGV.
- `lahf(x.r16)` writes the flags SF, ZF, AF, PF and CF to the high byte of `x`, in `ah`, and `sahf(x.r16)` writes them
  back from there. They need the CPU feature `lahfsahf`, which stable Rust cannot check where a kernel is called, so a
  kernel that has them is an `unsafe fn`, and its `# Safety` names the feature.
- `vpcmpistri(a, b, 0x0c, i.r32)` and `vpcmpistrm(a, b, 0x0c, m)` compare the strings in the xmms `a` and `b`, or at
  memory `b`, as the control byte says, into an index in `ecx` or a mask in `xmm0`. `vpcmpestri` and `vpcmpestrm` take
  the strings' lengths besides, of 32 bits, in `eax` and `edx`: `vpcmpestri(a, b, 0x0c, i.r32, la.r32, lb.r32)`. Bit 7
  of the control byte is reserved, and refused.
- `vmaskmovdqu(v, mask, [p])` stores each byte of `v` whose byte of `mask` has its high bit set, at the address, which
  kernite puts in `rdi`. A safe kernel keeps all 16 bytes inside a slice or an array, whatever the mask. It is a
  non-temporal store.

A gpr is `g`, or `g.r32`, `g.r16` or `g.r8`, and a write to `r16` or `r8` keeps the rest of it, as x86 does. kernite
places each of those variables as it places a call's argument, with a move to the register before the instruction where
it reads it, and one back after it where it writes it, each left out where the variable is in the register already; an
address goes to `rdi` by a move where it is one gpr, and else by `lea`. Neither changes the flags, so a `jne` may
follow. What an instruction leaves undefined, the flags after `mul` and `div` say, its doc says, which an editor shows.
`div` and `idiv` stop the process with SIGFPE where the divisor is 0 or the quotient does not fit, as `ud2` stops it
with SIGILL, so a safe kernel may have them.

Where the compare of a `cmpxchg` finds the operands unequal, the instruction writes what the memory held to the
registers it compared with, so `old` holds it after: a `cmpxchg8b` that finds them unequal clears the upper halves of
the gprs it loads, as a 32-bit write does, and one that finds them equal keeps them. An instruction that would write one
variable twice is an error: `cmpxchg(g, h, g)`, which writes the first operand and the accumulator,
`cmpxchg8b([p], c, b, g, g)`, which writes `edx` and `eax`, and `mul(b, g, g)`. `mulx(h, h, b, a)`, whose two written
operands are not registers of its own, writes the high half to `h`.

`cmpxchg16b` needs the CPU feature `cmpxchg16b`, and faults unless its memory is at a multiple of 16, as `vmovaps`,
`vmovdqa` and the other moves of aligned memory fault unless theirs is at a multiple of what they move. kernite holds
them to that where it can: in memory the kernel names, its stack, the module's, an array or a slice, which must be of a
type aligned so. A safe kernel reaches no other memory by them, so a kernel that does, through a pointer say, is an
`unsafe fn`, and its `# Safety` says what that memory must be a multiple of. Where the address is built on a pointer it
takes, it names the pointer: "The memory of `p` that `vmovaps` reaches must be at a multiple of 32 bytes". Where it is
built on none of them, on a copy of one say, or where a function the kernel calls reaches the memory, it names the
instruction alone.

Memory is as much as the other operands say, or, where an instruction's forms differ by that alone, as Intel's word
before the brackets says, `movzx(g.r32, byte[x])`, which kernite checks wherever it is given. An address is a base gpr,
an index gpr times 1, 2, 4 or 8, and a number, `[x + i * 4 + 8]`. The base may be left out, `[i * 4 + 8]`, and x86
writes it so, with a 32-bit displacement. A gpr that comes twice has its scales added, so `[x + x * 3]` is `[x * 4]`. A
gpr whose scales come to 0 is left out, so `[x + i * N]` is `[x]` where the const `N` is 0. With no base, a gpr times 3,
5 or 9 is that gpr added to itself times 2, 4 or 8, as x86 has it: `[i * 5]` is `[i + i * 4]`. Any other scale is an
error, `[x + i * 3]` or `[i * 6]`. A gather, `vpgatherdd(v, [x + i * 4], mask)`, has a vector of indices in `i`, and its
base may be left out too, `[i * 4]`. It takes its result, indices and mask in three registers, as x86 faults otherwise.
The listing's header and the function's `# Safety` name the CPU features a kernel needs, `# needs: avx, fma`, which
nothing checks for when it runs; and a kernel that loads MXCSR stores the caller's first and loads it back before it
returns, as SysV says. Where `llvm-mc` and GNU `as` are installed, a test hands them every form, with each integer the
least the form takes and the most: `llvm-mc` must take it, and GNU `as` must take it at the feature kernite says it
needs, without a warning, and refuse it at the features before.

An address's numbers are of 64 bits, signed, on x86 and on a GPU, where the address is worked out the same. One that
they do not hold is an error, "this address overflows", at the operator that leaves them:

- `[x + 9223372036854775807 + 9223372036854775807]`, at its second `+`;
- `[3 * (x + 4611686018427387904)]`, at its `*`;
- `[-(x + -9223372036854775808)]`, at its first `-`;
- `[x * 9223372036854775807 + x * 9223372036854775807]`, at its brackets, for the scales of a gpr that comes twice are
  added there.

An editor shows an instruction's doc where a kernel names it: hover at `vaddps` in rust-analyzer. The doc says what the
instruction does, in a sentence of kernite's own; each form it takes, as a kernel writes it, `vaddps(=ymm, ymm,
ymm/m256)`, with `=` before each operand it writes, `+` before each it reads and writes, and `~` before each it reads
nothing of; the CPU feature it needs; and where Intel's SDM says the rest. Each instruction of `forms` has a doc, and a
family's, `cmovz`, `vcmpltps` or `vfmadd231ps`, says its own condition, predicate or order. The macros write a doc as a
function that nothing calls, in a block of the module, and a `let _ = ..;` at each name that names it, under the `cfg`
of the item the name is in. So a doc adds no code and changes no listing and no error, and needs no `allow`: a name
that is no instruction has its own error and no doc, and a function that `cfg` leaves out has none for a name only it
names.

A kernel gives back its result as SysV does: `ret(g)` of a gpr for an integer, a `bool` or a pointer, which SysV has in
`rax`; `ret(v)` of a vector for a float, which it has in `xmm0`; and `ret()` for none. Any other `ret` is an error at
the `ret`, in a kernel and in a function of the module alike: `ret(v)` in one that gives back an integer, a `bool` or a
pointer, `ret(g)` in one that gives back a float, `ret()` in one that gives back a value, and `ret(g)` or `ret(v)` in
one that gives back nothing.

SysV passes an `f32` in the low 32 bits of a vector register and an `f64` in the low 64, and leaves the rest as the
caller had it, which may be different at each call. A call gives a float back so, and leaves the rest as its callee had
it. kernite holds each vector variable to how many of its low bits are the kernel's own: a float's 32 or 64 to begin
with, and all 256 of any other; and then what each instruction that writes it makes of it. An instruction that reads
more of it, on any way to the instruction, is an error at the instruction, which names the variable: `vmovups([p], x)`
of an `f32` `x` reads 128 bits of it and `vmovups([p], x.ymm)` 256, where `vmovss([p], x)` reads its 32. The variable is
whole once the kernel has written all of it, with `zero(x)`, a load, an instruction that computes all of an xmm or a
ymm, as `vaddps` does, or an idiom on one register. An idiom on one register gives the same bits whatever the register
holds, so it reads nothing of it and writes all of it, as `zero` and `ones` do, and may be the first to write a
variable: zero from `xor` and `sub` of a gpr's 64 or 32 bits and itself, and from `vxorps`, `vxorpd`, `vpxor`, `vpsub`
and `vpcmpgt` of a vector and itself; ones from `vpcmpeq`. A scalar instruction writes the float alone, and carries the
rest of its first source to the same place of its result: `vaddss(y, x, z)` leaves `y` the bits of `x` past the float,
where `vaddss(y, w, z)` makes all of `y` the kernel's own if `w` is. An instruction that carries bits does not read
them, and its result is the kernel's own as far as every bit it carries is: a move of a whole register, `vmovaps(y, x)`;
the logic of bits, `vandps(x, x, mask)`, with which Rust takes the absolute value of a float; a blend,
`vblendps(y, x, z, 1)` by a number, which takes each lane from one source, and `vblendvps(y, x, z, m)` by a register,
whose selector counts in whole lanes; and what a merge keeps: the rest of the first source of a scalar instruction, the
half that `vmovhps`, `vmovlps` and `vmovhlps` keep, the lanes that `vinsertps`, `vpinsrd` and `vinsertf128` leave, the
element of each half of its first source that `vunpcklpd` leaves in place, and of its second that `vunpckhpd` does, the
last element of the second source of `vunpckhps`, and the lanes of its result that a gather's mask leaves out. An
instruction that picks lanes by a number known now reads the lanes it picks and no more: `vextractps(g, x, 0)` and
`vpshufd(y, x, 0)` read 32 bits of `x`, and `vdpps(y, x, z, 0x11)`, which multiplies the first lanes alone, 32 of each.
One that takes part of each 128 bits reads as far as the last part it takes: `vunpcklps` and `vmovddup` the low 64 bits
of each, and `vmovsldup` and `vpmuludq` the even lanes, so 64 and 96 bits of an xmm, and 192 and 224 of a ymm. A
function of the module is held to it as a kernel is. A call reads each argument as far as its callee takes it, 32 bits
of an `f32` and 64 of an `f64`, so `call(r, scale, (x, n))` of an `f32` `x`, where `scale` takes an `f64`, is an error;
at an address with no functions given, it reads a float as the float, and any other vector as the call names it, an xmm
or all of a ymm, so `x.ymm` of a float is an error there. What a call gives back is the kernel's own as far as the call
would read it as an argument: 32 or 64 bits of a float that its callee gives back, and at an address with no functions
given, a float as the float, and any other vector as the call names it. `ret(v)` reads `v` as far as the kernel gives it
back, 32 bits of an `f32` and 64 of an `f64`, so `ret(x)` of an `f32` `x`, where the kernel gives back an `f64`, is an
error.

Stack memory a kernel declares is a variable, as a GPU kernel's local memory is: `let tables: local<[u32; 1024], 32>;`
is 4 KB of its frame at a multiple of 32, reached by its name, `mov(c.r32, [tables + b * 4])`, and `lea(p, [tables])`
takes its address. Until written, it holds whatever was there. kernite checks an address in it where the index is 0:
what it reaches lies inside, and `vmovaps` and `vmovdqa` reach it at a multiple of what they move; the index is the
kernel's to keep inside. A frame of more than a page is touched a page at a time on the way down, as Rust's functions
are, so that one past the end of the stack faults at the guard page there rather than reach past it: no byte of a frame
lies more than a page below memory the kernel has touched, those below the stack pointer counted. The stack pointer is 8
past a multiple of 16 on entry, as SysV says. A kernel that calls nothing, or whose calls are all jumps, keeps up to 128
bytes of a frame aligned to 16 or less below the stack pointer, in the red zone that SysV lets a function use without
moving the stack pointer, as rustc does of its own. A frame of 128 bytes or less, with the few bytes more that align it,
lies there whole, with no `sub rsp` or `add rsp`, and the slot of a frame of 8 bytes is at `[rsp - 8]`. A bigger one has
`sub rsp` move the stack pointer by what is past 128 bytes, or by the pages the kernel touches where they are more, and
`add rsp` take it back: a frame of 136 bytes has `sub rsp, 8`, its first word at `[rsp - 128]` and its last at `[rsp]`,
and one of 4097 bytes has `sub rsp, 4096` for the page the kernel touches, which leaves one byte below the stack
pointer. Linux, as SysV asks, runs a signal handler below the red zone, which it leaves as it is. On bare metal and
under UEFI an interrupt may write it, and rustc's `x86_64-unknown-none` and `x86_64-unknown-uefi` keep their own
functions out of it. kernite writes one listing for every target, so a kernel whose frame lies in part below the stack
pointer runs on those only where no interrupt writes the stack it runs on. A call writes its return address in the red
zone, so `sub rsp` makes the whole frame of a kernel that calls, aligned to 16 or less, with a few bytes more where a
call or the frame needs the stack pointer at a multiple of 16, and `add rsp` takes it down. Only a frame aligned past 16
keeps the caller's stack pointer in `rbp`: the kernel aligns the stack pointer with `and rsp`, and takes the frame down
by `mov rsp, rbp`.

A label that a jump after it goes back to is the top of a loop, and kernite writes `.p2align 5` before it, so that it is
at a multiple of 32 bytes: the loop that kernite writes to touch a frame of many pages too. No other label has one. A
kernel with a loop has `.p2align 6` as its first line, and so starts at a multiple of 64. rustc puts a naked function at
a multiple of 4 alone, and this raises the alignment of its section: wherever the linker puts the kernel, each of its
instructions is at the same place in a line of 64 bytes, and it runs as fast. A kernel that a call of its own makes jump
to itself, as one that `ret` follows does, has its top at its start, and `.p2align 6` there. A loop's top is padded with
no-ops that a kernel runs as it comes to the loop, and, for a loop inside another, once each turn of the outer one.

A small loop that crosses a line of 64 bytes is read twice a turn: on a Ryzen 5 5600H a loop of 20 bytes takes twice as
long there, which a top at a multiple of 32 holds off. A longer loop crosses lines wherever its top is, and its speed
can still turn on where, by how the CPU deals its instructions out to its schedulers. On the same Ryzen, the loop of
my-app's `count_bytes::<16>` that counts 16 bytes a turn takes 466 million cycles with its top at a multiple of 32, and
365 million with it 59 bytes past a line, where `diffuse`'s loops, with theirs 60 bytes past, take 16 percent more than
at a multiple of 32. No place is best for every loop, so kernite writes each top at a multiple of 32.

When the variables alive together do not fit in the registers, kernite spills one to a slot of the frame. It stores it
after an instruction that writes it only where a load of it follows before it is stored again, and loads it before an
instruction that reads it only where no register holds it. It spills, of the variable left without a register and those
holding the ones it could have, the one whose loads and stores are fewest for how long it is alive, one in a loop
counting ten times one outside, and spills again until all fit. The listing names each spill that keeps a slot, in its
header and at each load and store. Sixteen accumulators of `dot` and the load beside them take 17 of the 16 vector
registers, and two spill:

```
# dot::<16>(gpr, gpr, gpr) -> vec
# needs: avx, fma
# frame: 64 bytes aligned to 32, saves []
# acc15, spilled: 32 bytes at rsp
# acc14, spilled: 32 bytes at rsp + 32
...
    vmovups ymm14, ymmword ptr [rdi + 480]
    # acc15 reloaded
    vmovups ymm15, ymmword ptr [rsp]
    vfmadd231ps ymm15, ymm14, ymmword ptr [rsi + 480]
    # acc15 spilled
    vmovups ymmword ptr [rsp], ymm15
```

A store of a spilled variable leaves it in the register it stores from, and a load of it in the register it loads to,
and the kernel reads it there, with no load, until an instruction writes that register, a call changes what it holds of
the variable, or the variable is stored again from another register. A call changes the registers its callee writes, and
the upper half of each vector register if the callee runs `vzeroupper`, which holds no part of an xmm or a float. An
instruction that reads the variable and writes it too takes a `mov` from the register that holds it, and not a load.
Where two ways meet, at a label, a register holds the variable only if each way brings it there. A store is left out if
no way from it comes to a load of the variable before another store of it, and so is a slot that no move uses. After its
loop, `dot::<16>` reads `acc15` in `ymm15`, where the last turn left it, and does not load it.

A spill moves a register with `mov` or `vmovups`, which leave the flags as they were, so it may go between a comparison
and its jump, or between two links of a chain of `adc`, `adcx` or `adox`. Only when no spill makes room, as when one
instruction names more variables than there are registers, is it an error, which names the variables at the declaration
of the one that found none.

A kernel that reads where it is by a GPU's names, `ctaid` of `nctaid`, its block's place among the blocks, and `tid`
of `ntid`, its thread's among its block's, along `x`, `y` or `z`, runs on a grid as a GPU kernel does, and so does one
whose threads wait for each other at `bar.sync(0)` or that has shared memory, `shared<..>`: each says so by nothing
else. Where a thread is is memory, 8 bytes each, as in `mov(b, ctaid.x)` or `cmp(i, ntid.x)`. Such a kernel becomes
the function that launches it, which takes a [`kernite_cpu::Grid`](crates/cpu/src/lib.rs) and the kernel's
parameters, runs the kernel once for each thread of each block, and returns when all have ended:

```rust
#[kernite_macros::kernels]
mod kernels {
    /// `x[i] *= s` for each `i < n`, in blocks of 1024 floats of one thread each.
    pub unsafe extern "sysv64" fn scale(x: *mut f32, n: usize, s: f32) {
        let i: gpr;
        mov(i, ctaid.x);
        shl(i, 10);
        ..
    }
}

let blocks = x.len().div_ceil(1024);
unsafe { kernels::scale(kernite_cpu::Grid::new(blocks, 1), x.as_mut_ptr(), x.len(), 2.0)? };
```

A block's threads run at once, and no block waits for another. A kernel that calls a helper that names the grid names
it, as a GPU's does, for a helper is compiled where it is called; no kernel calls a kernel that does. Its place takes
the last integer register, so it takes five integers at most, a slice being two of them, and it returns nothing. One
that is no `unsafe fn` is proved safe, as [A safe kernel on a grid](#a-safe-kernel-on-a-grid) says, and so is one whose
threads wait or share. A thread that waits spins, so it needs a core: a block of more threads than the process
runs at once, `kernite_cpu::most()`, is an error, as a GPU's grid of more blocks than it runs at once is.

`bar.sync(0)` waits until every thread of the block has come to it, so that what each wrote before, every one of the
block reads after, as on a GPU:

```rust
#[kernite_macros::kernels]
mod kernels {
    /// `x[i] /= s` for each `i < n`, `s` the sum of `x`, on a grid of one block.
    pub unsafe extern "sysv64" fn normalize(x: *mut f32, sums: *mut f32, n: usize) {
        let c: gpr;
        mov(c, tid.x);
        .. // the sum of each chunk of the thread's into `sums`, a chunk every `ntid.x`
        bar.sync(0);
        .. // each thread adds the chunks' sums and divides its chunks by that
    }
}

let mut sums = vec![0.0; x.len().div_ceil(1024)];
unsafe { kernels::normalize(kernite_cpu::Grid::new(1, 4), x.as_mut_ptr(), sums.as_mut_ptr(), x.len())? };
```

A CPU's block differs from a GPU's in two ways. It has one barrier, `bar.sync(0)`, of all its threads; and a thread
that has returned is waited for still, where PTX's `bar.sync` waits for the threads that have not exited, so a thread
that returns while others wait for it leaves them waiting for ever. kernite refuses `bar.sync(0)` under an `if`, where a
thread might not come to it; a jump around it is the kernel's to see to: every thread of the block takes it, or none
does. It is code of the kernel's own, which calls nothing, a dissemination barrier: at each step, of 1, 2, 4 and so on
threads below the block's, a thread stores how many times it has come in a cache line that the thread so many past it,
round to the first, waits on, and then waits until its own line for the step holds as much, spinning with `pause`. So a
block of 6 threads waits in 3 steps and one of 12 in 4, and each line goes from one core to another once a wait. On a
Ryzen 5 5600H, of 6 cores of 2 CPUs each, its clock held at 3.3 GHz, a wait of a block placed one thread on each core
takes 33 ns on 2 threads, 112 on 3, 119 on 4 and 185 on 6; on 8 threads, two cores of which run two, it takes 181, and
on 12, two on each core, 284. Two threads of one core wait for each other in 23 ns. These are means of ten hot runs of
about 10 s, each within 5% of the same barrier written by hand as a kernel's helper.

A kernel whose threads all wait for each other runs on a grid of one block, `Grid::new(1, threads)`. `#[cooperative]`
is a GPU kernel's, whose blocks wait for each other, and an x86 kernel that says it is an error. So are `grid.sync()`,
`grid.thread` and `grid.threads`: each says what to write, `bar.sync(0)`, `tid.x` and `ntid.x`.

A block has shared memory, as a GPU's does: `let tile: shared<[f32; 256], 64>;` is 256 floats at a multiple of 64, and
`let run: shared<[f32]>;` is as many as the launch gives, `Grid::new(blocks, threads).with_shared(bytes)`. A kernel
reaches it by its name, `vmovss(v, [tile + i * 4])`, as stack memory, and every thread of its block reaches the same.
Blocks that run at once have memory apart, each variable at its alignment, and no cache line is in two blocks'. A block
finds there what the last that had it left, which PTX leaves undefined: a thread of the block writes it before any
reads it, with a `bar.sync(0)` between. An address past the end of a variable whose size kernite knows is refused, and
so is `vmovaps` at an address that kernite can tell is no multiple of 32, as for stack memory. The variables of a kernel
hold at most 2147483647 bytes together, the most an address reaches past their start, and a launch that asks for more
than the system gives is an error that says how much it asked for, with no block run. The memory is kept for the
caller's next launch, so a launch allocates none that one before it did. It costs what memory of the program's own
does: on the machine above, a thread fills 32 KB of shared memory and reads it back in 2.6 microseconds, and 32 KB that
it is given a pointer to in 2.7.

A block of x86 threads has the one barrier. PTX's others, of a count of threads, `bar.arrive` and `bar.red`, are the
GPU's hardware, and a CPU has them as instructions on memory that threads share, which a kernel writes for itself: they
are no part of kernite's. These are a barrier of `2^LOG` threads, whose two lines the block's thread 0 zeroes before a
`bar.sync(0)`, and its `popc`:

```rust
/// Counts the thread in at the barrier at `b`, of `2^LOG` threads: a line of how many have come, and a line of how many
/// times they were enough, which the last of them to come ends. `t` is the round it came in.
fn arrive<const LOG: u32>(b: gpr, t: gpr) {
    mov(t, 1);
    lock.xadd([b], t);
    let next: gpr;
    lea(next, [t + 1]);
    shr(t, LOG);
    test(next, (1 << LOG) - 1);
    jnz(going);
    lock.add(qword[b + 64], 1);
    label(going);
}

/// Waits until the barrier at `b` of `arrive` has ended round `t`.
fn wait_for(b: gpr, t: gpr) {
    label(wait);
    cmp([b + 64], t);
    ja(done);
    pause();
    jmp(wait);
    label(done);
}

/// Comes to the barrier at `b`, of `2^LOG` threads, with the predicate `p`, 0 or 1, waits for the rest of its round,
/// and gives in `d` how many of them said 1. The word at `b` holds how many have come in its lower half and what they
/// said in its upper half: the last of them to come stores the sum beside the rounds, zeroes the word for the next
/// round, which no thread comes to before the round has ended, and ends the round, so that the word never holds more
/// than the threads of one round, however many rounds there are.
fn popc<const LOG: u32>(b: gpr, p: gpr, d: gpr) {
    let (t, next): (gpr, gpr);
    mov(d, [b + 64]);
    mov(t, p);
    shl(t, 32);
    inc(t);
    mov(next, t);
    lock.xadd([b], t);
    add(next, t);
    test(next.r32, (1 << LOG) - 1);
    jnz(wait);
    shr(next, 32);
    mov([b + 72], next);
    mov(qword[b], 0);
    inc(d);
    mov([b + 64], d);
    mov(d, next);
    jmp(done);
    label(wait);
    pause();
    cmp([b + 64], d);
    jz(wait);
    mov(d, [b + 72]);
    label(done);
}
```

`arrive` then `wait_for` is a barrier of a count; a thread that `arrive`s may work before it waits. A barrier of a part
of a block's threads is one of a count, `1 << LOG` of them, which those threads come to.

A `kernite_cpu::Grid` is kernite-cuda's: `Grid::new(blocks, threads)`, or its `blocks` and `threads` along x, y and z.
`kernite_cpu::launch(grid, kernel)` runs a Rust closure once for each thread of each block, given its place, which says
`place.ctaid()` of `place.nctaid()` blocks and `place.tid()` of `place.ntid()` threads, along x, y and z. The closure
may borrow what the caller has, as each thread has ended its part when the launch returns, and a launch copies nothing,
and allocates nothing unless its blocks have more threads than one and are more than run at once.

The threads of a block run at once, as a barrier needs, on the grid's threads `n * k` to `n * k + n - 1`, for blocks of
`n`, so a grid placed on CPUs in order keeps them near each other. As many blocks run at once as the grid's threads have
room for, and threads past the last whole block wait. No block waits for another. One block, and each block of several
threads of a grid with no more of them than run at once, has its own threads, which take none from a count: block `k`
the grid's threads `n * k` to `n * k + n - 1`, in every launch. Else the threads take the blocks, each block's threads
together, the next as they end one: so it is with blocks of one thread each, however few, and with more blocks than run
at once, and a thread that the system has put aside holds back no block it has not taken, as the others take the rest.
The launch then takes itself back from the threads that have not come when no block is left. One that it has woken waits
for the next launch anew, spinning as the grid says, as the threads that ran its blocks do. A grid with no `on` runs on
as many threads as it has use for, `most()` at most. A block of more threads than the grid has CPUs, a grid of no
threads and one of more than `usize::MAX / 2` threads in all its blocks are errors, before any block runs, and a grid of
no blocks runs nothing. A block that panics ends the launch, once every block taken has ended, with its panic in the
caller, and no block is taken after it.

The grid's other threads are kept. The first launch from a thread starts them, each with the stack Rust gives a thread,
and the launches after it from that thread hand them the kernel and start none. On a Ryzen 5 5600H, of 6 cores of 2 CPUs
each, its clock held at 3.3 GHz, a launch of a kernel that returns at once costs 32 ns on one thread, which makes no
system call, and 0.16 microseconds on two and 0.24 on 6, placed one on each core, and 0.37 on 12, as the mean of ten hot
runs of 20 000 launches, the middle one of three. A grid whose threads the system places costs 0.18 microseconds on two,
0.23 on 6 and 0.44 on 12. A launch of a kernel whose block waits once at `bar.sync(0)`, placed one thread on each core
as far as there are cores, costs 0.19 microseconds on two threads, 0.32 on 3, 0.36 on 4, 0.46 on 6, 0.56 on 8 and 0.84
on 12, as the mean of ten hot runs of about 10 s. A kept thread with no kernel to run spins for 200 microseconds,
`kernite_cpu::SPIN`, for the next to come, and then sleeps, using no CPU, and the caller spins as long for each of the
others to end. A launch that comes 0.4 milliseconds after the last, and finds the threads asleep, costs 6.5
microseconds on two threads, 10 on 6 and 19 on 12, and 76, 90 and 410 when the machine has been idle for 2.4
milliseconds, as the system wakes its cores; these are medians of 400 launches. The threads end when the thread that
launched does.

A grid whose launches come further apart than 200 microseconds finds its threads asleep each time.
`kernite_cpu::Grid::new(1, cpus.len()).on(&cpus).spin(Duration::from_millis(10))` has its threads, the caller's too,
spin for 10 milliseconds in place of the 200 microseconds, so that a launch that comes within them finds the threads
awake. On 6 threads placed one on each core of the same machine, a launch of nothing that comes 0.4 milliseconds after
the last costs 0.31 microseconds with the spin, where back to back it costs 0.26, and 10 without; one that comes 5
milliseconds after costs 0.39, and 270 without. A launch of 96 chunks of 2 microseconds each, which takes 33 back to
back, takes 33 with the spin however far apart, and 41 and 260 without it, 0.4 and 5 milliseconds apart. These are
medians of 1 000 launches, the middle one of three runs; the slowest launch of nothing in a hundred, 5 milliseconds
after the last, took 1.2 to 1.4 microseconds with the spin and 570 without it, in the three runs. A spin costs CPU: each
kept thread uses its CPU for the spin after each launch that it runs a part of or that wakes it, whether another launch
comes or not. A grid that launches once an hour spends 10 milliseconds of the CPU of each kept thread on each launch,
and `Duration::ZERO` has its threads sleep at once. Such a grid also answers the jobs a GPU kernel asks while it runs,
as [On a GPU](#on-a-gpu) shows.

A thread of the grid that waits spinning, for the next launch, for the others to end or for its block's others to take
the next block, lets others run: after 4 000 pauses it gives its CPU, every 1 024 pauses after, to any other thread that
wants it, by `sched_yield`. So a thread of the system's, or of another process's, that runs on the CPU of a kept thread,
or of the caller, while it waits runs as if the grid's thread slept: on a Ryzen 5 5600H, it counts 97% to 98% of what it
counts alone, where beside a thread that did not give way it counted half. Where no other thread wants the CPU, the
waiting thread has it back at once: on 12 threads, a launch of nothing that comes 0.4 milliseconds after the last costs
0.83 microseconds in the middle and 1.5 at nine in ten, where one that did not give way cost 0.69 and 0.8. A launch that
comes while another thread has a CPU of the grid waits for the system to give it back, some milliseconds, but a launch
whose blocks are taken does not, as the other threads take them: on 6 threads, one of whose CPUs another thread has, 600
blocks of a thread of 10 microseconds each, 1 millisecond apart, end in 1.2 milliseconds, what they take on the other 5,
and one block of 6 threads that wait for each other in 2. A kernel's own wait at `bar.sync(0)` only pauses: it gives no
CPU away.

On 6 threads placed one on each core of the same machine, a launch of 6 blocks of a thread that do nothing, taken one at
a time, costs 0.48 microseconds back to back and 0.48 when it comes 100 microseconds after the last, where a launch of
one block of 6 threads costs 0.26 and 0.27. These are medians: the slowest launch of 6 blocks in a hundred costs 0.7 to
0.8 microseconds back to back and 2.7 to 3.1 when 100 apart, in three runs. A launch of 96 blocks of 2 microseconds
takes 33 microseconds.

A closure that `launch` runs has what its threads write in an atomic, or behind a lock, or the thread's own part of a
slice, which `kernite_cpu::launch_parts(grid, of, kernel)` gives it beside its place, with no `unsafe`: of
`blocks * threads` parts, part `block * threads + thread`. `Rows::new(&mut
x, width)` is a slice in rows, as many as are whole: `.by_columns(16)` splits it into parts of some columns of each row,
in whole units of 16, for vectors and cache lines to be of one thread, and `.by_rows(1)` into parts of some rows, where
each thread has as many units as another, or one more. A tuple of 8 at most gives each thread a tuple:

```rust
let of = (Rows::new(&mut y, 100).by_columns(16), Rows::new(&mut sums, 1).by_rows(1));
launch_parts(grid, of, |place, (mut y, mut sums)| {
    for row in y.rows() {
        let (to, columns) = (y.row_mut(row).unwrap_or_default(), y.columns());
        // ..
    }
})?;
```

A part's rows and columns have the numbers that they have in the whole, and `y.row_mut(row)` is the elements of a row in
the columns that the thread has, or none where the row is not its own. `rows.split_at_column(n)` is two, whose columns
are split each its own way. `Items::new(count, of)` are items for the threads to take, each with its own part: the loop
`for (item, part) in &items` takes the next when it has done with one, so that a thread which is put aside holds back
the items it has, and no others, and any number of slices' items are taken in one launch, one slice's after another's.
`rows.by_tiles(2, 48)` splits into tiles of 2 rows of 48 columns, of which item `i` has tile `i`, those of the first
rows first, and none past the last; `by_rows` and `by_columns` of as many units as items give each item a unit, and `()`
gives none a part. A split of another shape is a type that implements `Split`, which is an `unsafe trait`: its parts are
apart. rustc refuses a part of what one thread alone may reach, and the slice while its parts are there, which may be
after the launch, if a thread has left its part to its caller.

Where a grid's threads run is the system's to say, unless the caller places them. A `Grid::new(1, 4)` runs each thread
on any CPU the caller's thread may run on, and the system moves it from one to another as it likes. A
`kernite_cpu::Grid::new(1, 4).on(&[0, 2, 4, 6])` runs thread 0 on CPU 0, thread 1 on CPU 2, thread 2 on CPU 4 and thread
3 on CPU 6, each on its CPU alone, in every launch. On a Ryzen 5 5600H, whose CPUs 0 and 1 are the two threads of one
core, that is a thread a core. `kernite_cpu::cpus()` lists the CPUs to choose from: those the caller's thread may run
on, which `numactl --physcpubind` or `taskset` set for a process when they start it. `kernite_cpu::most()` counts them,
or fewer where a cgroup limits the process to fewer: under `systemd-run --user --scope -p CPUQuota=200%` it is 2, though
`cpus()` lists every CPU the thread may run on. Under `numactl --physcpubind=0-5` it is 6, a block of 7 threads is an
error, and so is a thread placed on CPU 6:
`thread 0 of the grid is placed on CPU 6, and the caller's thread may run on CPUs 0-5`. So is a CPU given to two
threads, since a thread that waits needs a CPU of its own. When a placement is an error, no kernel runs and no thread
moves.

The caller's thread is the grid's first. The first launch that places it puts it on the first CPU of the grid, and it
stays there, as the grid's other threads stay where they are placed, until a launch places them elsewhere, or places
none, which puts the caller's thread and every thread kept for it back on the CPUs the caller's thread could run on. A
thread the caller starts meanwhile starts on that one CPU, as a thread starts on the CPUs of its creator.
`kernite_cpu::cpus()` from that thread still lists the CPUs it could run on before, for
`Grid::new(1, 4).on(&cpus()?[..4])` to give the same grid in launch after launch. If the program moves the caller's
thread itself in between, kernite does not know: a launch that places it on the CPU kernite left it on does not move it.

A launch makes one call to the system for each thread it moves, and none when none moves, so a thousand launches of one
placement ask it nothing about CPUs. The first launch that places the caller's thread, and the first after one that
placed none, also asks once which CPUs the thread may run on. A thread that may run on one CPU alone shares it with one
that spins there, and a spin that no launch ends lasts as long as its grid said, 200 microseconds if it said none, so
a launch that moves threads first ends the spin of each kept thread on a CPU a thread moves to, and of each the system
places, however long it was to last: it sleeps until a launch wakes it. A launch that moves none ends no spin. Kept
threads of two callers that two placed grids put on one CPU share it while they spin, as any two threads on one CPU do:
a launch waits for its thread to get the CPU, and not for the other's spin to end.

A page of memory is on the NUMA node of the CPU that first writes it, if that node has room, whichever thread asked for
the buffer. `vec![0.0; n]`, for a large `n`, writes no page, so the first thread to write one gives it its node, and
`vec![1.0; n]` writes them all, so the caller's thread gives them its own. A grid's threads are near their memory, then,
if each writes its part of a buffer first, and a grid placed `on` the same CPUs keeps each by its part in the launches
after. A page is the least that has a node, so a part is near its thread but for the pages it shares with the parts next
to it.

kernite places no memory and sets no policy: to spread a buffer over the nodes, or keep it on one, run the process under
`numactl --interleave=all` or `--membind=1`. The system says which CPUs are on a node, and which are the threads of one
core, in `/sys/devices/system/node/node0/cpulist` and `/sys/devices/system/cpu/cpu0/topology/thread_siblings_list`, for
a program to read and give to `on`. At `bar.sync(0)` each thread waits on lines of its own, one for each step, so a
block whose threads are on two nodes passes a line between them at the steps whose threads are on both.

The kernel's parameters keep the names they are written with, but `_`, which the macros name for Rust. The launcher
names its grid `__kernite_grid`, and a compile-time argument may not be named so, for Rust cannot keep a const apart
from a parameter of its name: that is an error at its name. A crate with a kernel that runs on a grid needs a
dependency named `kernite-cpu` for it, not renamed in `Cargo.toml`. kernite says at the kernel when it has none.

A kernel calls the module's others, itself among them, as SysV calls a function: `call(g, gcd, (a, b))` moves `a` to
`rdi` and `b` to `rsi`, and `g` from `rax`, and is checked against what `gcd` takes and returns. A move to a register
that holds the value already, on every way to it, a jump back among them, is left out. So is the kernel's own move of
all of a variable, as wide as kernite moves it, which a paragraph below tells: `mov` of a gpr, and `vmovaps`, `vmovapd`,
`vmovups`, `vmovupd`, `vmovdqa` or `vmovdqu` of a vector. Its move of a variable to itself is left out where it moves
all of the register, a gpr's 64 bits or a ymm's 256, and stays where it moves less, which may change the rest:
`mov(x.r32, x.r32)` clears the upper half of the gpr, and `vmovaps(x, x)` of a float the upper lanes of its ymm. A value
that goes to two registers goes to each from the register that held it first, where the variable it comes from is read
after the move, so that no move waits for another. An instruction that only reads a value that a call or a `cmpxchg`
gave back reads it in the register it was given back in, where it is still there, and a move of one variable to another
into a register that nothing reads after is left out, the kernel's own too: after `lock.cmpxchg([x], m, n)`,
`mov([x + 8], n)` stores `rax`, and no move takes `n` back to its own register. A value that a call takes in the
register that holds it stays there, though the call takes it again: `x` in `rdi` stays there for `call(r, gcd, (x, x))`,
which moves it to `rsi`. One alive across the call stays there through it, if the call does not change that register.
`lea(fp, [gcd])` takes an address to call at, `call(g, fp, (a, b), (gcd, sum))`, checked against each function given. A
value alive across a call is kept in a register the call does not change. A call changes the registers its callee writes
and does not restore, and those of each function the callee calls, by name or at an address with the functions it may
reach given. kernite cannot check that the address is that of one of them, and trusts it: a value alive across the call
is kept in a register none of them changes, which another function may change. So `gcds`, which calls `gcd` in a loop,
keeps its values in registers `gcd` does not write, and saves none for its own caller. A call at an address with no
functions given may reach any function, and one that comes back to the function it is in, as `gcd`'s call of `gcd`,
reaches code that is not compiled yet: each changes every register SysV lets a callee change, so an integer alive across
it is kept in `rbx` or `r12` to `r15`, which every callee leaves as it was, and which the kernel saves for its own
caller, and a vector spills. A vector alive across any other call stays in a register none of the functions it may reach
writes, as an integer does. But a function that runs `vzeroupper` clears the upper half of every vector register, and
leaves the lower half: a vector of which an instruction after the call reads all, as one on all of a ymm does, spills,
and one of which the kernel reads the lower half alone, an xmm or a float, stays in its register. So does one whose
lower half the kernel writes before it reads all of it: an instruction that writes an xmm or a float clears the upper
half of its ymm, even one that reads it too, as an FMA does. A vector that an address takes its indices from counts as
read whole, though a gather of an xmm of indices reads its lower half alone. The stack pointer is a multiple of 16 at
each call. A kernel writes `vzeroupper` where it may have set the upper half of a vector register: before it returns, so
that the SSE code of its caller does not pay for it, and before it calls a function that may run SSE code, so that the
SSE code of the callee does not. It may have where, on some way to it, the kernel runs an instruction on all of a ymm,
or calls at an address with no functions given and passes all of a ymm or takes all of one back, with no `vzeroupper`
since. A call at an address with no functions given may run SSE code: the kernel does not know its callee. So may a call
that comes back to the function it is in through another of the module's: it reaches code that is not compiled yet. So
may a function of the module that makes such a call, or calls one of the module's that may, unless the call passes all
of a ymm or takes all of one back: its callee runs AVX instructions, and `vzeroupper` would clear the upper half of a
ymm it passes. A call of the function the kernel is in may where one of the kernel's other calls may. The instructions
of the module's other functions are AVX's, which pay nothing for an upper half set, and the kernel clears it before it
returns. kernite moves and spills a vector register as wide as an instruction uses its variable: as an xmm,
`vmovaps xmm0, xmm1`, where none uses it as all of a ymm, and else as all of a ymm, `vmovaps ymm0, ymm1`. A call of the
module's functions, by name or at an address with them given, passes a float and takes one back as an xmm:
`call(v.xmm, half, (x))` writes `v` as an instruction that writes an xmm does, though only the float of it is the
kernel's own. A call at an address with no functions given passes and takes back each vector as the call names it: an
xmm, or all of a ymm. A float, an `xmm` or the `.xmm` of a ymm says that its callee takes or gives back no ymm, and all
of a ymm that it does, as the type of a function pointer does in Rust. So a kernel of xmm registers alone writes no
`vzeroupper`, though it moves and spills them and calls functions, by name or at an address: each clears what it sets
before it returns. A call that `ret` follows at once is a jump: the kernel takes its frame down and writes `vzeroupper`
as `ret` does, and jumps to the callee, which returns to the kernel's caller. So `call(g, gcd, (a, b)); ret(g);` is a
loop in `gcd`: the stack does not grow. A label between the call and the `ret` leaves the `ret` for the other ways that
come to it, and an address to call at in a register the kernel saves goes first to `r11`, which taking the frame down
leaves as it is. The call stays a call where an instruction comes between it and the `ret`,
`call(r, gcd, (a, b)); add(r, 1); ret(r);`. It stays one too where the jump would not do what the call does: where the
kernel has taken the address of its stack memory, which the callee may use, and the frame the jump takes down holds; and
where it calls at an address with no functions given and takes all of a ymm back: the kernel's `vzeroupper`, as it takes
its frame down, runs before the callee sets the upper half of what it gives back. A jump that passes all of a ymm has no
`vzeroupper` before it: the callee, passed all of a ymm, clears the upper halves before it returns. A kernel that never
returns, `-> !`, ends each way out in `ud2()` or in a call of one that does not.

Memory of the module's is a `static` beside its kernels, in the process's memory, which each kernel names as it names
its own, and which keeps what they write from one call to the next: `static COUNTS: global<[u32; 16]>;` is 16 words the
kernels read and write, and `static WEIGHTS: constant<[f32; 4]> = [1.0, 0.5, 0.25, 2.0];` four floats they only read,
holding what it says until something writes it. A kernel reaches a static at a displacement from `rip`,
`vbroadcastf128(w, [WEIGHTS])`, and `lea(p, [COUNTS])` takes its address, for an index, `[p + i * 4]`. kernite checks an
address in it as it does one in stack memory, and refuses a write to constant memory. The host reads and writes each as
the module has it, a [`kernite_cpu::Global`](crates/cpu/src/global.rs) of Rust's type for its elements:
`kernels::COUNTS.read()`, `kernels::WEIGHTS.write(&[2.0; 4])`. Its elements are atomics, which the host loads and
stores, and a kernel's safety contract says that nothing else touches the memory of the module's it names while it runs,
nor any that the functions it calls name, whether it calls them by name or at an address. A module's statics are its
kernels': on the GPU for GPU kernels, so a module with kernels of both kinds and a static is an error, which says to
make it two. A crate with a static in a module of x86 kernels needs a dependency named `kernite-cpu` for it, not renamed
in `Cargo.toml`. kernite says at the static when it has none. A crate of the `dylib` kind may have such a static, which
it exports as it exports any: a program that links the crate names it as it names one of its own,
`my_lib::kernels::COUNTS`.

A static may be as big as a Rust type may be: its size, rounded up to its alignment, is less than 2^61 bytes. A kernel
names a static at a displacement from `rip`, 32 bits, signed, which reaches 2 GiB. The rest of the program's code and
data take room in those 2 GiB too, for the code reaches its data so, and the linker lays the statics out among that
data: so the statics of a module are in reach of `rip` up to 1073741824 bytes together, half of it, and a kernel names
each at a displacement. A static is in reach where it and the statics in reach before it in its module, each with the
padding its alignment may need, one byte less than it, are 1073741824 bytes at most:
`static A: global<[u8; 1073741824]>;` is in reach, and a second of 1 GiB after it is not. Every static counts, whatever
`cfg` keeps, so a static is in reach or not whichever features are on. The statics of other modules and the rest of the
program are the linker's to fit: it refuses a program where they do not fit in the 2 GiB. A static that is not in reach
is far, as one of more than 1073741824 bytes is, and a kernel names it only by its address: `lea(p, [BIG])` puts the
address in `p`, and `[p + i]` is the byte `i`. `lea(p, [BIG + 16])` is the address of the byte 16, for a displacement up
to 2147483647; a kernel indexes past that. Any other operand that names the static is an error, which says to take its
address. A far static takes none of the room in reach, so one after it may be in reach. It holds zeros at first, so a
value is an error, which says the host writes what it should hold.

A far static is the linker's, in the `.lbss` section of x86-64's ELF, which the linker lays out past the code and the
rest of the data, so that they stay in reach of `rip`. The section holds zeros and takes no room in the file, where Rust
makes a static of its own in time and memory that grow with its size, 6 milliseconds and 2 MiB for each MiB: a crate
with a static of 3 GiB builds as fast as a crate with one of 4 KiB. kernite defines it so on Linux alone, and refuses it
on another system, at its name. To Rust the static is a reference to that memory, a `&'static Global<..>`, which the
host uses as it uses a `Global`: `kernels::BIG.len()`. A kernel loads the address from it, as code for a
position-independent executable loads one from a slot. A crate of the `dylib` kind exports the reference, and keeps the
memory to itself, so a program that links the crate reaches the memory through it. The memory's symbol is the path of
its module and its name, as `module_path!` gives them, so two such statics of one path and one name in a program are one
symbol defined twice, which the assembler or the linker refuses: two modules of one name in two functions have one path,
and so do two versions of one crate.

## A safe kernel

An x86 kernel that is no `unsafe fn` is one kernite proves safe where it compiles it, and Rust calls it as it calls any
function, with no `unsafe`. It takes numbers, arrays by reference, `&[f32; 8]` for an array it reads and `&mut [f32; 8]`
for one it writes, and slices, `&[f32]` and `&mut [f32]`, and gives back a number, a pointer or nothing. An array holds
Rust's numbers, as stack memory does, or an aligned type, below, and is 2147483647 bytes at most, for a kernel reaches
each element at a displacement from the array's address, of 32 bits, signed; its length may be a compile-time argument,
`&[f32; N]`, or a const. Rust says an array is as long as its type says, and kernite checks each address the kernel
reaches in one as it checks one in stack memory: inside the array, at a displacement known now, and at the alignment its
instruction needs. So nothing is checked when the kernel runs, and there is nothing for the caller to promise. The code
of a safe kernel is that of the same kernel written with `unsafe` and a pointer for each array, and a pointer and a
count for each slice: kernite adds none.

```rust
#[kernite_macros::kernels]
mod kernels {
    /// The sum of the sixteen floats at `xs`: `sum8` of each half, added.
    pub extern "sysv64" fn sum16(xs: &[f32; 16]) -> f32 {
        let (low, high): (ymm, ymm);
        call(low.xmm, sum8, [xs]);
        call(high.xmm, sum8, [xs + 32]);
        vaddss(high.xmm, low.xmm, high.xmm);
        ret(high.xmm);
    }
}
```

A call passes an array of the callee's type, or a part of one: `[xs]` is `xs`, and `[xs + 32]` the array 32 bytes on,
which must lie inside `xs`, at a multiple of the callee's element size. The callee's length may be a compile-time
argument or a const as well: `sum::<4>` takes a `&[u64; 4]` and calls `sum::<2>` on each half. A write through `&[T; N]`
is an error, as one to constant memory is, and an array is passed to a callee that writes only from `&mut [T; N]`. A
kernel may call itself and the safe kernels of its module, and so reaches no memory but the arrays and slices it is
given and its own frames, which it touches a page at a time, so that an overflow of the stack faults at the guard page,
as above.

A slice is two registers: its address, in one, and its length in elements, in the next, which the kernel names `xs.len`.
It takes two of the six registers SysV passes integers in, so a kernel takes six integers in all, slices and numbers
together, and the function the macro writes takes the slice and passes its address and its length. A slice holds Rust's
numbers, as an array does, or an aligned type, below, and has any length, none too. It is at a multiple of its element's
alignment, which is its bytes for a number, as Rust lays it out, and kernite takes it to be at no more: `vmovaps` of a
`ymm`, which needs a multiple of 32, is an error in a slice of floats, where `vmovups` reads at any. kernite does not
know the length, so it proves each address the kernel reaches in the slice from the compares the kernel makes of an
index with `xs.len`:

```rust
#[kernite_macros::kernels]
mod kernels {
    /// The sum of the integers of `xs`.
    pub extern "sysv64" fn sum(xs: &[u64]) -> u64 {
        let (i, sum): (gpr, gpr);
        zero(i);
        zero(sum);
        label(top);
        cmp(i, xs.len);
        jae(done);
        add(sum, [xs + i * 8]);
        inc(i);
        jmp(top);
        label(done);
        ret(sum);
    }
}
```

The index is a gpr, scaled by the bytes of an element, `[xs + i * 8]`, with a displacement known now beside it if the
kernel wants, `[xs + i * 4 + 32]`. The address is inside the slice where, on every way to it, the compares have kept
`i + n` at or below `xs.len`, `n` the elements the instruction reaches from the index: one for the `add` above, eight
for a `vaddps` of a `ymm` of floats, so `lea(j, [i + 8])`, `cmp(j, xs.len)` and `ja(done)` keep eight. The displacement
counts in, and the last element it reaches is rounded up. An address with no index, `[xs + 4]`, is inside where `xs.len`
has been compared with 2 or more. None is before the start, which the index at 0 would reach: `[xs + i * 4 - 4]` is an
error, as it is in an array.

A compare is a `cmp` of a gpr with another or with a number known now, or a `test` of a gpr with itself, each gpr whole,
that a conditional jump or a `cmov` reads, with nothing between them but `mov`, `lea`, jumps and `cmov`s, which leave
the flags as they are. kernite follows both ways of the jump, and holds each way to what the compare says of the numbers
as unsigned ones: `jb`, `jae`, `ja`, `jbe`, `je` and `jne`, and their other names, say what they say, and a signed
condition, `jl` say, says nothing. It follows the numbers the kernel keeps in whole gprs: `mov` of a gpr or of a number
known now, `lea` of a gpr and a displacement, `add` and `sub` of a number known now, `inc`, `dec`, `zero` and `xor` of a
gpr with itself write a number it follows, and so does a `cmov` of a gpr, which is the one or the other as the compare
says: `mov(n, xs.len)` copies the length, and `cmp(n, ys.len)` then `cmova(n, ys.len)` make `n` the shorter of two. A
number below a length is far below 2^64, for Rust has no slice longer than `isize::MAX` bytes, so adding to it does not
wrap. Any other instruction that writes a gpr, or a part of one, and an `add`, a `sub`, an `inc`, a `dec` or a `lea`
that may wrap, makes it a number of any value until a compare says more. A loop has what holds on each way round it.

The length stays as the kernel was given it, for the compares are of it: `mov(n, xs.len)` copies it to a variable that
may change, and an instruction that writes `xs.len` is an error. A kernel passes no slice to a function it calls: the
callee takes the address and the length as two numbers, `*const f32` and `n: usize`, and is an `unsafe fn`.

A slice or an array of floats is at a multiple of 4, which no instruction that needs a multiple of 32 can rest on. A
kernel that needs one takes an aligned type instead of a number: a struct of its module that is a tuple of one array of
Rust's numbers and an alignment, and no more. Rust keeps each element at a multiple of the alignment, and kernite takes
it to be at that, and at no more:

```rust
#[kernite_macros::kernels]
mod kernels {
    /// Eight floats at a multiple of 32.
    #[repr(C, align(32))]
    pub struct F8(pub [f32; 8]);

    /// `s` times each float of `xs`, an `F8` at a time.
    pub extern "sysv64" fn scale(xs: &mut [F8], s: f32) {
        let (i, o): (gpr, gpr);
        let (v, k): (ymm, ymm);
        vbroadcastss(k, s);
        zero(i);
        label(top);
        cmp(i, xs.len);
        jae(done);
        lea(o, [i * 8]);
        vmovaps(v, [xs + o * 4]);
        vmulps(v, v, k);
        vmovaps([xs + o * 4], v);
        inc(i);
        jmp(top);
        label(done);
    }
}
```

The array holds Rust's numbers, and its length may be a const. The alignment is a power of 2 up to 2^29, written
`align(..)` among the struct's `#[repr(..)]`s, and the struct is not `packed`, which lays its field out at any address.
An element is as many bytes as its array, rounded up to a multiple of its alignment or of its array's, the greater, as
Rust lays it out: `F8` is 32 bytes, and an `F7` of seven floats aligned to 32 is 32 as well, 28 of them floats. kernite
reads the `#[repr(..)]`s as they are written, in the first struct of that name in the module, and the macro asks Rust to
check, where a kernel takes the type, that the type it names is laid out so: where a `cfg_attr` of Rust's moves it, or a
`use` or a `cfg` gives the name another type, Rust says so, at that type. A struct is Rust's as it is written, so one
that is no aligned type is said to be none where a kernel takes it, and by itself it is no error. A kernel takes the
struct of its own module only, by `&[F8]`, `&mut [F8]`, `&[F8; 4]` or `&mut [F8; 4]`, and not by value, by `&F8` or in a
slice of arrays, which no kernel takes of a number. A raw pointer, `*const F8`, is a pointer as any other is: the kernel
is an `unsafe fn`, and its caller promises that it is at a multiple of 32, as it promises that the pointer is to the
memory the kernel reaches. A GPU kernel takes no slice, so no aligned type either.

x86 scales an index by 1, 2, 4 or 8 and no more, so an element of more than 8 bytes, 12 or 32 say, is reached by a gpr
that holds its number times a count known now, and a scale that is left, which together are its bytes: `[xs + o * 4]`
for 32, `o` being 8 times the number. `lea(o, [i * 8])` makes `o` of `i`, so does `mov(o, i)` then `shl(o, 3)`, and so
does `imul(o, i, 8)`; `mov(p, o)` and `lea(p, [o * 2])` make a gpr of one that holds a multiple. kernite follows such a
gpr as it follows a number: it holds the multiple until the gpr or the number is written, where the two ways of a jump
meet it is what both ways say, and the compares of the number with `xs.len` prove the address as they do for numbers.
The multiple wraps in no address that is inside, for the number is below the length and a slice is no more than
`isize::MAX` bytes. A scale that does not divide the element's bytes is an error that says the scale to use, and the
count that goes with it.

What kernite cannot prove it refuses, at the first parameter, operand or call it cannot, and the error says that the
kernel is then an `unsafe fn`, which compiles as it always has, and which Rust calls in an `unsafe` block. A kernel is
an `unsafe fn` when it:

- takes a raw pointer, `*const f32`, which may point anywhere;
- reaches an array at an index in a register, `[xs + i * 4]`, or at an address it has taken, `lea(p, [xs])`, or at an
  address in a register, where kernite cannot keep it inside the array;
- reaches a slice at an index that no compare on every way to the address keeps below the length, at a vector of
  indices, or at an address it has taken, `lea(p, [xs])`, or writes the length of a slice, `dec(xs.len)`, which the
  compares rest on;
- reaches a bit of an array or a slice at an offset in a register, `bts([xs], i)`, which may lie anywhere in memory;
- makes a non-temporal store, `movnti([xs], g)` or `vmaskmovdqu(v, mask, [xs])`, which goes around the caches, and may
  return before an `sfence` or `mfence` orders it: Rust holds the store unfinished until one does, and what the caller
  does next races with it;
- names a static of the module's, which every kernel and the host reach;
- calls a kernel that is an `unsafe fn`, or calls at an address, which reaches a function kernite cannot name;
- gives a `bool` back, which must be 0 or 1, and kernite cannot prove that it is;
- waits at `bar.sync(0)` or has shared memory, and breaks a rule of [A safe kernel's shared memory on a
  grid](#a-safe-kernels-shared-memory-on-a-grid);
- reads where it is in a grid and reaches a slice where its threads would race, takes an array it writes, or works
  out round a loop a number that may wrap, as [A safe kernel on a grid](#a-safe-kernel-on-a-grid) says.

The code of a kernel may need CPU features past x86-64's own, as `sum8`'s `vmovups` of a `ymm` needs `avx`, and so does
a kernel that calls one that does. A safe kernel checks for them each time it is called, as `is_x86_feature_detected!`
finds them, and panics on a CPU that has them not, before any of its code runs: `` `sum8` needs the CPU feature `avx`,
past x86-64's own, which this CPU has not got ``. `std` finds the features once and keeps what it found, so the check is
a few loads and a jump that goes the same way each time. So any function calls the kernel with no `unsafe`, a crate that
forbids `unsafe_code` among them, whatever features it and the build have. The function it calls is not
`#[target_feature]`, which Rust would let only a function that has the features call with no `unsafe`, and the features
the build is configured with, `-C target-cpu=x86-64-v3`, would not count. The kernel's docs name the features, in a
paragraph the macros add at the end of the text before the first heading. A kernel on a grid checks them with the rest
of its launch, and the error says which it lacks. A kernel that is an `unsafe fn` checks nothing: what it needs is for
its caller to know. Its `# Safety` names the features: the macros write one where its docs have none, and add to the one
they have, and where they write it, it says first that the kernel trusts the pointers it is given.

A crate may `forbid(unsafe_code)` and have safe kernels, and call them: the Rust the macro writes for one is no
`unsafe` of the crate's.

## A safe kernel on a grid

A kernel that reads where it is, `ctaid.x` say, and is no `unsafe fn` is proved as [a GPU kernel](#a-safe-gpu-kernel)
is, and Rust launches it with no `unsafe`. Its launcher takes the memory as Rust has it, `&x` for a `&[f32]` and
`&mut y` for a `&mut [f32]`, and checks what the proof leaves for the launch before any thread runs. For the thread's
index in the grid, `ctaid.x * ntid.x + tid.x`:

```rust
#[kernite_macros::kernels]
mod kernels {
    /// `y[i] = a * x[i] + y[i]` for the thread's `i`, below `y.len`.
    pub extern "sysv64" fn saxpy(x: &[f32], y: &mut [f32], a: f32) {
        let i: gpr;
        let v: xmm;
        mov(i, ctaid.x);
        imul(i, ntid.x);
        add(i, tid.x);
        cmp(i, y.len);
        jae(done);
        vmulss(v, a, [x + i * 4]);
        vaddss(v, v, [y + i * 4]);
        vmovss([y + i * 4], v);
        label(done);
    }
}

kernels::saxpy(kernite_cpu::Grid::new(y.len().div_ceil(8), 8), &x, &mut y, 2.0)?;
```

kernite follows the kernel's gprs over its jumps and round its loops as whole numbers, as it follows [a GPU
kernel's](#a-safe-gpu-kernel): where the thread is, `ctaid.x`, `nctaid.x`, `tid.x` and `ntid.x`, the `u64` and `usize`
the kernel takes, the lengths of its slices and numbers known now, by `mov`, `movsxd`, `add`, `sub`, `inc`, `dec`,
`neg`, `imul`, `shl` by a number known now, `lea`, and `xor` or `sub` of a gpr with itself. A `cmp` of two of them, or a
`test` of one with itself, is a fact on each way of a conditional jump that reads it, with nothing between them but
`mov`, `lea`, jumps and `cmov`s, as in a kernel with no grid: `jb`, `jae`, `ja`, `jbe`, `je` and `jne`, and their other
names, say what they say. A signed jump, `jl` say, gives no fact, and neither does a `cmov`. A number that a loop
changes by the same step each round is what it was where the loop starts and the step times the rounds. What any other
instruction writes, a number that two ways leave different or that a loop changes otherwise, and a result that may wrap
past its 32 or 64 bits are not followed. A number that arithmetic works out round a loop, and that an address or a
compare reads, the compares keep from wrapping, with what the launch must hold for it; one that they do not is an error
at its instruction, and so is a loop that a jump enters in its middle. Then it proves each instruction that reaches a
slice by the facts on every way to it:

- the access is inside the slice, and what kernite cannot know of that is a condition on the launch,
  `x.len() >= y.len()` for `saxpy`;
- where the slice is `&mut`, no two threads write one element of it, and none reads one that another writes: each thread
  keeps to a part of its own, the same at every access, an element, a vector or a run of them at its index.

A matrix or a volume keeps its threads apart along two or three axes as on a GPU, by `ctaid.y` and `tid.y` beside x's. A
grid-stride loop, whose threads each take every `ntid.x * nctaid.x`th element from their own, is safe as on a GPU: each
round moves a thread's element by whole grids, `stride_saxpy` of [`examples/my-app`](examples/my-app/src/main.rs).

Any thread reads any element of a `&[f32]`, and of an array it takes, `&[f32; 8]`, which it may pass to a safe kernel
that reads it. An array it writes, `&mut [f32; 8]`, is an error, as every thread would write the same elements of it,
and so is a static of the module's. A condition may say how many threads or blocks the grid has: a kernel whose threads
all store at `[y]` is safe on a grid of one block of one thread. As on a GPU, a launch is refused only where no way
that kernite proved an access inside holds: an element of `y` at the thread's index in its block, of a kernel whose
threads past `n` end, is inside where the block has no more threads than `y` has elements, or where `n` is no more.

The launcher is a safe function, with the kernel's name and parameters after the grid. It checks that the grid runs
along x, and along y and z where an address has an index along them, fewer than 2^32 threads along each, and that each
condition holds, and no thread runs where one does not: the error is a `kernite_cpu::Error` that says which, as the
GPU's does: `` `saxpy` is safe on this launch only if `x.len() >= y.len()`, so that each element it reaches of `x` is
inside it, and that does not hold: `x.len()` is 3, `y.len()` is 4 ``. The code is that of the same kernel written as an
`unsafe fn` with a pointer and a length for each slice. `saxpy` needs `avx`, and the launcher checks that the CPU has it
first, with the rest.

What kernite cannot prove it refuses, at the instruction or the operand, and the error says that the kernel is then an
`unsafe fn`, as the GPU's does: `` `vmovss` writes at an address that is not only its thread's, and kernite cannot prove
that this is safe, so a kernel that does is an `unsafe fn` ``. `kernite_cpu::launch_parts`, above, is for what the proof
does not follow, as parts of rows and tiles of a slice, or items the threads take as they come.

### A safe kernel's shared memory on a grid

A safe kernel may use the shared memory of its blocks, as [a GPU kernel](#a-safe-kernels-shared-memory) may: the
variables it declares there, `let tile: shared<[u64; 256], 8>`, and what the launch gives, `shared<[u64]>`, and it may
wait at `bar.sync(0)`. It reaches a variable by its name and an index, `[tile + t * 8]`, `t` a gpr that kernite follows
as a number of the thread's, as it follows an index into a slice. No other address of shared memory is one kernite
follows: `lea(p, [tile])` is an error, and so is an index that is a vector, `vpgatherdd(v, [tile + i * 4], m)`. A move
that faults at an address that is no multiple of its bytes, `vmovaps` say, is at one from where the variable starts, and
the variable is aligned to them.

The rules are those of a GPU kernel, each proved by the same proof. Each access is inside its variable, by a compare, or
by the least and the most the index is over a block where it is the thread's or the block's alone, counted up or down,
as in `tile[ntid.x - 1 - tid.x]`. What kernite cannot know is a condition on the launch that the launcher checks, with
no thread run where it does not hold: that the variable has a number for each thread of a block, `256 >=
grid.threads[0]`, or that the launch gives the bytes for them, `grid.shared >= 8 * grid.threads[0]`, with
`Grid::with_shared(bytes)`; and that the block's threads run along x alone, as a GPU's do. In one phase between two
barriers no two threads of a block reach one byte of shared memory, one writing. Every thread of a block reaches each
barrier, and as often: a jump over `bar.sync(0)` that compares numbers that differ between the threads, `cmp(t, 4)` for
`t` the thread's `tid.x`, parts them until their ways come together again, and no barrier may be on the way, nor after a
`ret` that only some of them take; a jump that compares the block's index or numbers of the launch's, `cmp(h, n)` for
`h` the block's `ctaid.x`, takes a block's threads together, and may go round a barrier, or end them before it. The
error is at the access or the barrier, in the words of the GPU's: `` `mov` writes a word of shared memory that another
thread of its block may reach between the same barriers ``, and `` `bar.sync` is on the way of a jump that not every
thread of its block takes alike, so that they may not all reach it as often ``, or, where a way from the jump is a
`ret`, `` `bar.sync` comes after a guard that ends some threads of a block and not others, which would not reach it ``.
The barrier of an x86 block is code of the kernel's own, loops of waiting; the proof, and the certificate that
`KERNITE_CERTIFY` asks for, take it as one place that every thread passes, as a GPU's `bar.sync` is.

This one reverses each block's numbers of `x` into `y`, as many as the launch gives threads, with no `unsafe`; a thread
past the end of `x` stores 0, so that none ends before the barrier:

```rust
pub extern "sysv64" fn reverse(x: &[u64], y: &mut [u64]) {
    let tile: shared<[u64; 256], 8>;
    let (i, t, j, v): (gpr, gpr, gpr, gpr);
    mov(i, ctaid.x);
    imul(i, ntid.x);
    add(i, tid.x);
    mov(t, tid.x);
    zero(v);
    cmp(i, x.len);
    jae(own);
    mov(v, [x + i * 8]);
    label(own);
    mov([tile + t * 8], v);
    bar.sync(0);
    mov(j, ntid.x);
    sub(j, t);
    dec(j);
    mov(v, [tile + j * 8]);
    cmp(i, y.len);
    jae(done);
    mov([y + i * 8], v);
    label(done);
}
```

The code is that of the same kernel written with `unsafe` and pointers.
`a_safe_kernel_of_a_block_shares_its_memory_and_waits_at_its_barrier` in `tests/x86.rs` of `crates/kernite` holds each
rule here, and `fixtures/safe_shared_cpu.rs` of `crates/macros` runs this kernel and its like on the CPU's threads, bit
for bit against a scalar reference.

## AddressSanitizer

A build that asks for it has its x86 kernels checked by AddressSanitizer, on a stable toolchain: LLVM's compiler-rt,
linked into the program, reports a kernel's access past a heap block's end, or after it is freed, with the kernel by its
Rust name. Rust instruments no naked function, so kernite writes the checks itself: before each access through a pointer
of an `unsafe fn` kernel, a call of `__asan_loadN` or `__asan_storeN` with the address and the size. A masked move and a
gather check each lane their mask takes, and `bt`, `bts`, `btr` and `btc` at an offset in a register the operand the bit
is in. An address on the stack or of a static of the module's is not checked, and no access of a safe kernel's, which
kernite proves. A check keeps the flags, every register and every vector the kernel holds, so the kernel gives what it
does unchecked, more slowly.

Ask by `KERNITE_SANITIZE=address` in the build's environment, and link the runtime with clang:

```sh
KERNITE_SANITIZE=address CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang \
  RUSTFLAGS=-Clink-arg=-fsanitize=address cargo test --target x86_64-unknown-linux-gnu
```

`--target` keeps the runtime out of the build scripts and the proc macros, which run in the build. Cargo builds the
kernels again when `KERNITE_SANITIZE` changes, and the program needs nothing in its environment to run. The runtime
gives each block Rust allocates red zones, and Rust compiles no check of its own accesses on a stable toolchain.
`KERNITE_SANITIZE` is `address`, or `thread`, below; set to anything else, it is an error.

The runtime does more than the checks, and a program may need some of it off, in `ASAN_OPTIONS`:

- It guards a range of addresses that the CUDA driver needs, its shadow gap: without `protect_shadow_gap=0`, `cuInit`
  fails with `CUDA_ERROR_OUT_OF_MEMORY`, which `Cuda::count()` and `Cuda::new()` give.
- It reports, as the program ends, each block the program leaked, a slice leaked to lend or register it for good among
  them, unless `detect_leaks=0`.
- It takes `SIGSEGV` and `SIGFPE` to report them: a program that is to be stopped by a fault itself, at a stack's guard
  page say, needs `handle_segv=0:handle_sigfpe=0`.

Nsight Compute did not end here on a program built so and run with `protect_shadow_gap=0`, and held the GPU's counters
while it ran: profile a build that does not ask. A GPU kernel is not checked; NVIDIA's Compute Sanitizer checks it. A
test that compares a listing finds the checks in it.

So the tests of my-app, microgpt and matmul pass, the kernels of both machines run, as:

```sh
KERNITE_SANITIZE=address CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang \
  RUSTFLAGS=-Clink-arg=-fsanitize=address \
  ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0:handle_segv=0:handle_sigfpe=0 \
  cargo test --target x86_64-unknown-linux-gnu -p my-app -p microgpt -p matmul -- \
  --skip listings_match_their_snapshots --skip scale_is_scale_counted_with_a_pointer_and_a_count --skip ncu_counts
```

## LeakSanitizer

A program of kernels runs under LeakSanitizer on a stable toolchain, with LLVM's compiler-rt linked into it by clang,
and the runtime reports, as the program ends, each block it leaked, a slice it leaked to lend or register it for good
among them. It reports nothing of kernite's: not what the threads that a grid or a graph keeps hold, a graph's memory or
a module's statics, nor anything the CUDA driver keeps to the end, with the driver here, 620.70.10.

```sh
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang RUSTFLAGS=-Clink-arg=-fsanitize=leak \
  LSAN_OPTIONS=fast_unwind_on_malloc=0 cargo test --target x86_64-unknown-linux-gnu
```

`fast_unwind_on_malloc=0` has each report name the functions of the program that allocated the block: Rust's code keeps
no frame pointers, by which the fast unwinder finds them.

The runtime takes `SIGSEGV` and `SIGFPE` to report them, too: a program that is to be stopped by a fault itself, at a
stack's guard page say, needs `handle_segv=0:handle_sigfpe=0` in `LSAN_OPTIONS`.

A program run under Nsight Systems, `nsys`, or Nsight Compute, `ncu`, has libraries of the tool's put into it, which
keep blocks to its end that the runtime reports: the program fails, though it leaked nothing. A suppression names those
libraries alone, in a file that `LSAN_OPTIONS` gives by its whole path, `suppressions=/path/to/lsan.supp`:

```text
leak:libToolsInjection
leak:libcupti
leak:libcuda-injection
```

The first two are of nsys 2026.5 here, the last of ncu 2026.4. A suppression keeps out each block with a function of the
library on the stack that allocated it, and a leak of the program's own is still reported under either tool. With
`handle_segv=0:handle_sigfpe=0` and these, my-app's tests, one of which runs ncu, microgpt's and matmul's pass, and the
one report is of a slice that a test of my-app's leaks on purpose.

## ThreadSanitizer

A build that asks for it has ThreadSanitizer, LLVM's compiler-rt, report two threads whose x86 kernels reach one word,
one writing it, with nothing that orders them, each access with its kernel by its Rust name, on a stable toolchain.
kernite tells the runtime of each access of memory of every x86 kernel, the safe ones too, but of the stack: of a
pointer, a slice, an array or the module's memory. A load of 8 bytes or fewer at a multiple of them, which x86 makes
atomic, a locked instruction and an `xchg` with memory are atomics to it, which order what threads do as x86 does: in
such a build `bar.sync(0)` stores to its barrier's lines by `xchg`. kernite-cpu tells it that a launch's threads go
after what the caller did, and the caller after what they did; kernite-graph, that a call goes after those it waits for,
and a run's calls between what the caller does before it and after. So it reports nothing of threads that write each its
own part, count by `lock.xadd` or `lock.cmpxchg`, wait by loads for what another says by a locked instruction, wait at
`bar.sync(0)`, or run one launch after another, or the calls of a graph.

What it sees no part of it cannot order, so it may report what is no race:

- Rust code is not instrumented on a stable toolchain: the order that a `Mutex`, a channel or an atomic of Rust's makes
  is not seen, and two kernels that only that orders are reported.
- A store by `mov` is a plain store to it, though x86 orders it: a kernel that hands over to another by a flag it writes
  by `mov`, which the other waits for, is reported. Write the flag by `xchg` or a locked instruction.
- `mfence`, `lfence` and `sfence` order nothing to it.

Nor does it see what Rust reads and writes, or a GPU kernel's threads, which Compute Sanitizer's racecheck sees.

```sh
KERNITE_SANITIZE=thread CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang \
  RUSTFLAGS=-Clink-arg=-fsanitize=thread RUSTDOCFLAGS=-Clink-arg=-fsanitize=thread \
  TSAN_OPTIONS=ignore_interceptors_accesses=1 cargo test --target x86_64-unknown-linux-gnu
```

Without `ignore_interceptors_accesses=1`, the runtime reports what std copies between threads, whose order it does not
see. The kernels, kernite-cpu and kernite-graph are built again when `KERNITE_SANITIZE` changes.

## Valgrind

Valgrind runs a program of kernels built on a stable toolchain as any other, and sees every instruction its kernels
run, those of the kernels kernite proves too. Its memcheck reports a kernel's access past a heap block's end or after
the block is freed, and a branch of a kernel's on memory never written, which on nightly is MemorySanitizer's work, with
the kernel by its Rust name; its helgrind and DRD, two threads of a grid that store at one address. Cargo runs each test
under memcheck with a runner, and under `--tool=helgrind` or `--tool=drd` with it in the runner:

```sh
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER='valgrind --error-exitcode=99 --vex-guest-chase=no' cargo test
```

`--vex-guest-chase=no` has each report name the instruction it is about: without it, Valgrind's translator follows a
call into a kernel, and may say that the kernel's load is at the call. A GPU kernel runs as it does outside Valgrind,
which sees nothing of what runs on the GPU: NVIDIA's Compute Sanitizer does.

helgrind and DRD see the order that pthread's calls make, not an atomic's: not that of kernite-cpu's launches, of
`bar.sync(0)`, or of a kernel's own atomics. So on a grid each reports accesses of `launch` itself, whether or not its
kernels race, and may report two accesses of a kernel's that one of these orders. What they report of two accesses that
none orders is a race.

Valgrind 3.26.0 runs every instruction kernite writes but these, at which a kernel stops with SIGILL, after "unhandled
instruction bytes": `lea` into a register of 16 bits, and `vpcmpestri`, `vpcmpestrm`, `vpcmpistri` and `vpcmpistrm` at
an immediate other than 0x00 to 0x03, 0x08 to 0x0e, 0x10, 0x12 to 0x14, 0x18 to 0x1b, 0x30, 0x34, 0x38 to 0x3b, 0x40 to
0x42, 0x44 to 0x46, 0x4a, 0x4b, 0x62, 0x70 and 0x72. At an `rcl` or `rcr` by a count in `cl` that cuts to 0 but is not
0, it changes OF, which a CPU keeps. So my-app's tests pass under memcheck with no report, the GPU's among them, but
that of the shifts and rotations by `cl`, which fails; the ncu test is left out, as it is Nsight Compute's.

## What an x86 kernel's memory moves

Memory moves into the caches in lines of 64 bytes, each whole. A loop that reads 4 bytes of each line moves 16 times
the bytes it uses, and a load that goes from one line into the next takes two. The listing of an x86 kernel says what
its memory moves, in its header, so that a change that makes a kernel move more shows in review, as a spill does. It
says it for each load and store of every kernel, `unsafe` or not, and of each function, in the function's own listing. A
kernel that reaches no memory has no report. Not a byte of its code changes: the report is comments. For `dot::<4>` of
[`examples/my-app`](examples/my-app/src/main.rs), whose loop reads 4 times 32 bytes of each of `x` and `y`:

```
# A thread moves, in lines of 64 bytes:
#   x: vmovups xs, [x]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc0, xs, [y]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 32]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc1, xs, [y + 32]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 64]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc2, xs, [y + 64]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   x: vmovups xs, [x + 96]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   y: vfmadd231ps acc3, xs, [y + 96]: 32 bytes each time round, 128 on, may cross a line, every byte of each line used
#   x: each byte is read at most once
#   y: each byte is read at most once
```

The line of an access begins with the memory the access is of, as the kernel names it, `x: `: a pointer, an array, a
slice, stack memory, shared memory or a static, where kernite knows the one. It begins with the instruction where it
knows none. Then it says the bytes the instruction reaches. In a loop, it says them each time round the innermost loop
it is in, and how far on the address moves then: `32 on`, `4 back`, `` `4 * ld` bytes on `` where a register holds a
step that is the same each time round, or `the same each time round`. For each loop around that one it says how far the
address moves each time round it: `4096 on round the loop around it`, then `round the next`. An access that a jump may
skip moves its bytes `some times round`. `lea`, which takes an address, a prefetch and `clflush`, which move no value,
have no line, and neither have the reads of the grid, of `ctaid.x` say, and the code of `bar.sync(0)`, which are
kernite's own. An instruction that stores at an address it does not write out, `vmaskmovdqu`, has its line with that
address.

kernite follows the whole numbers a kernel works out in registers of 32 and 64 bits by `mov`, `movsxd`, `lea`, `add`,
`sub`, `inc`, `dec`, `neg`, `shl` by a number, `imul` and the idioms that zero a register, round the loops that add the
same to one each time round. A number of the grid, `ctaid.x` or `ntid.x` say, it follows as one that the kernel
does not change. Where it does not follow an address, the line says why:
``4 bytes each time round, at an address not followed, as `b` is a value loaded from memory``. It does not follow a
value loaded from memory, what a function returns, or what another instruction works out, ``what `shr` works out``;
one that depends on the way a thread came, that a loop does not change by one step each time round, as a step that
grows, or that goes on from where a loop left off: ``it goes on from where a loop inside left off`` of a loop inside the
one it does not follow the address round, and ``it goes on from where a loop before it left off`` of a loop that ended
before the access; an address that moves by a loop's number times itself, or a number too big to count. Where it is a
loop further out that it does not follow an address round, the line says `not followed round the loop around it`,
`the loops around it` or `those further out`. A gather, whose addresses its vector says, a bit at the offset a register
holds, `bts([q], i)`, which may lie anywhere, and a call passed the address of memory are not counted: `q: vpgatherdd v,
[q + o * 4], m: not counted, as a gather loads at the addresses its vector says, which kernite does not follow`, and `q:
call peek: not counted, as kernite does not follow a function a kernel calls`. A kernel with a loop that a jump enters
in its middle has one line only:
`kernite does not follow a loop that a jump enters in its middle: what its memory moves is not counted`.

A line says whether the access goes from one line into the next, as often as its address says it does: `crosses a line`
outside a loop, and `crosses a line each time round`, `each other time round`, `one time round in 4` or
`3 times round in 8` in one, or `may cross a line` where kernite does not know where in a line it starts. It says
nothing of one that never does, nor of an instruction that faults unless its address is a multiple of its bytes, as
`vmovaps` does. In a loop whose step is a number known now, and not 0, it says how much of the lines the loop moves
through it uses, with the accesses of the same memory that move alike: `every byte of each line used`,
`a sixteenth of each line used`, `3 quarters of each line used` or, where no word says it,
`1 of every 6 bytes of its lines used`. It says nothing of that for an access a jump may skip, nor where one that moves
alike may be skipped and the rest do not use every byte.

In a kernel that reads `tid.x` or waits at `bar.sync(0)`, a write says whether two threads of its block may write one
line, for such a line moves from core to core at each write. kernite tells it by how far apart the addresses of two
threads are whose numbers, `tid.x`, are one apart, with each write of the same memory that moves as it does. Numbers of
4 bytes at `out + t * 4`, for a thread `t`, are `16 threads of a block may write one line`, and 32 bytes at
`out + t * 32` are `2 threads of a block may write one line`. Where each thread writes lines of its own, as 64 bytes
at `out + t * 64` or a part of 4 096, it says nothing. An address that does not move with the thread, a counter's say,
is `every thread of a block may write one line`, and where the distance is not known now it says
`` threads of a block may write one line, `n` bytes apart ``. Where kernite cannot tell, the line says why,
`` not told whether two threads of a block write one line, as `counters` is a value loaded from memory ``: a number it
does not know, one that moves with `tid.y` or `tid.z`, a step that differs from thread to thread, an address that
moves with the thread's number times itself, or one that goes on from where a loop before the write left off, as a store
after the loop that counts `i` up has it: ``it goes on from where a loop before it left off``. A write at an address not
followed round a loop says that alone. Stack memory is each thread's own.

In a kernel that reads `ctaid.x`, a write also says whether two blocks may write one line, as the grid's threads run
blocks at once, those next to each other too. kernite tells it as for two threads of a block, by how far apart the
addresses of two blocks are whose `ctaid.x` are one apart, and says it after what it says of threads. Numbers of 4 bytes
at `out + b * 4`, for a block `b`, are `16 blocks may write one line`, and where each block writes lines of its own, as
64 bytes at `out + b * 64`, it says nothing. The rest it says with a block where it says a thread: `every block may
write one line`, `` blocks may write one line, `n` bytes apart `` and, say, `` not told whether two blocks write one
line, as it moves with `ctaid.y` ``. A block's threads are other numbers of it, as its `ctaid.y` is: where the address,
or a step round a loop, moves with `tid.x`, say, kernite does not tell, for it does not know how many threads the launch
gives a block. Shared memory is each block's own, no line of it in two blocks', so a write of it says nothing of blocks.

After them, for each pointer, array and slice the kernel loads from, a line says how many times at most a thread reads
a byte of it: `x: each byte is read at most once`, `twice` or `3 times`. kernite counts it where the loads are in one
loop or in none, and move alike, and else says why not, `x: not told how many times a byte is read, as ...`: a load of
it is not followed, or may be of another pointer, or it is passed to a function; its loads are in different loops, or
start apart or move by what kernite does not compare; a loop reads it again each time round; it moves by a step not
known now; or it is read in a loop in a loop.

What the report counts is what kernite takes as given:

- It counts what the addresses of one thread say, not what a cache holds, and not what another thread reads.
- Whether two threads of a block write one line, it tells by `tid.x` alone, and whether two blocks do, by `ctaid.x`. A
  thread's loops are taken to stay between where it starts and where the next thread does, a block's between where it
  starts and where the next block does, and memory to start at a line.
- A pointer is at a multiple of the bytes of what it points to, where that is a number, of 8 where it is a pointer, and
  else at any address; an array or a slice of its element's alignment; stack memory, shared memory and a static as they
  say. A value kernite does not follow, one loaded from memory say, is any number.
- How much of its lines a loop uses is counted as though the memory started at a line. Where it does not, the first and
  the last line of what the loop reads are used in part.
- Each pointer, array and slice is to memory of its own, which no other is to, and which the kernel reaches by no other
  address: an address loaded from memory is of none.
- A number the kernel works out does not wrap: a sum of 32 bits that goes past 2^32 is counted as the whole sum.
- A masked load or store reaches every element, whatever its mask holds.

A program holds a kernel to what the report says of a pointer by a test of its own, which reads the module's
`LISTINGS`. kernite has no item for it, as this function is all it takes:

```rust
/// Why the report of `kernel`, in its module's `listings`, does not say that each access of `pointer` uses every byte
/// of each line, and that no byte of it is read twice.
fn once(listings: &[(&str, &str)], kernel: &str, pointer: &str) -> Result<(), String> {
    let (_, listing) = listings.iter().find(|(name, _)| *name == kernel).ok_or("there is no such kernel")?;
    // The report is among the comments of the listing's header.
    let of = format!("#   {pointer}: ");
    let header = listing.lines().take_while(|line| line.starts_with('#'));
    let mut said = header.filter_map(|line| line.strip_prefix(&of)).peekable();
    said.peek().ok_or_else(|| format!("the report says nothing of `{pointer}`"))?;
    let used = |says: &str| says.ends_with(", every byte of each line used");
    let held = |says: &str| used(says) || says == "each byte is read at most once";
    said.find(|says| !held(says)).map_or(Ok(()), |says| Err(says.to_string()))
}
```

`once(held::LISTINGS, "sums", "q")` is `Ok` where each access of `q` is in a loop that uses every byte of each line
and no byte of `q` is read twice, and otherwise says what the report does:
`add sum, [q]: 4 bytes each time round, 64 on, a sixteenth of each line used`, say, or
`each byte is read at most twice`. It holds what the report counts, and takes as given what the report does. A test of
`examples/my-app` holds kernels of one module with it: one that reads `q` and `s` each byte once, in order; one that
reads `s` twice; and one that reads 4 bytes of `q` each 64 bytes.

## On a GPU

An `extern "ptx-kernel"` function is compiled to PTX. The module's kernels are one PTX module, `PTX`, which
`Kernels::load` hands to the CUDA driver; each kernel is then a method that launches it on a grid.
[`kernite-cuda`](crates/cuda/src/lib.rs) is the driver, opened when a GPU is asked for, so that a program built with
GPU kernels still runs where there is none. A crate with a module of GPU kernels needs a dependency named
`kernite-cuda`, not renamed in `Cargo.toml`, for the GPU items that `cfg` keeps: kernite says at the module when it has
none and one of them is kept. A feature can bring the crate and keep them, `cuda = ["dep:kernite-cuda"]`, and the crate
builds without the feature. A crate with a static in such a module needs a dependency named `kernite-macros` as well,
not renamed, for Rust to count the room of the statics `cfg` keeps: kernite says at the module when it has none and a
static is kept. A crate with a module of kernels given consts, of either kind, needs a dependency named
`kernite-macros` too, not renamed, for the module of consts to hand them on: kernite says at the module of kernels when
it has none and `cfg` keeps it.

```rust
#[kernite_macros::kernels]
mod gpu {
    /// `y[i] = a * x[i] + y[i]` for each `i < n`, rounded once.
    pub extern "ptx-kernel" fn saxpy(a: f32, x: *const f32, y: *mut f32, n: u32) {
        let (block, size, thread, i): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        ..
    }
}

let cuda = kernite_cuda::Cuda::new()?;
let kernels = gpu::Kernels::load(&cuda)?;
let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&y)?);
kernels.saxpy(kernite_cuda::Grid::new(n.div_ceil(256), 256), 2.0, &xs, &mut ys, n)?;
ys.read_into(&mut y)?;
```

`saxpy` is no `unsafe fn`: kernite proves that each thread reads and writes inside `x` and `y`, and writes only its own
element of `y`, as "A safe GPU kernel", below, says. Its launcher takes the memory, `&xs` to read and `&mut ys` to
write, and Rust calls it with no `unsafe`.

`write`, and `upload`, wait for the kernels launched before, but those of a stream apart, and return once the driver has
read the host's slice, which may change then: the words may not be on the GPU yet, as the driver may still copy them
there from memory of its own. That copy is the null stream's work, whichever stream is current: what the null stream and
a blocking stream are given after the call sees the words, and so does a `read`. A stream apart does not wait for them,
nor does `shrink`, below: `cuda.sync()` waits for them. `read` and `read_into` return once the words are in the host's
slice.

The driver here is NVIDIA's open kernel module 620.70.10 on Linux 7.0, as `/proc/driver/nvidia/version` says it.

A machine may have several GPUs. The GPUs are those the driver shows the program: all of the machine's, unless
`CUDA_VISIBLE_DEVICES` chooses which, and the driver numbers them from 0 in its order. `Cuda::count()` says how many
there are, and `Cuda::on(i)` takes GPU `i`; `Cuda::new()` is `Cuda::on(0)`. `Kernels::load(&cuda)` loads the kernels on
the GPU of `cuda`, and a buffer is on the GPU of the `Cuda` that made it.

An index past the last GPU is an error that says how many there are:
`cuDeviceGet: CUDA_ERROR_INVALID_DEVICE (101): invalid device ordinal: the driver shows 1 GPU, and none is numbered 1`.
Where there is no GPU, `Cuda::count()` is 0, and `Cuda::new()` says why: where there is no driver,
`dlopen: no CUDA driver: …`; where the machine has no GPU or `CUDA_VISIBLE_DEVICES` chooses none, the error `cuInit`
gives, `cuInit: CUDA_ERROR_NO_DEVICE (100): no CUDA-capable device is detected`. Where the driver fails any other way,
`Cuda::count()` is an error, as `Cuda::new()` is. A GPU that fails once taken is counted still: after a kernel faults,
say, and the program's handles are gone, `Cuda::new()` is the fault's error. So a program tells a machine with no GPU
from a GPU that fails by the count, and asks no error what it says:

```rust
use kernite_cuda::{Cuda, Error};

/// GPU 0, or `None` on a machine with no GPU. A GPU that fails is an error.
fn first_gpu() -> Result<Option<Cuda>, Error> {
    if Cuda::count()? == 0 {
        return Ok(None);
    }
    Cuda::new().map(Some)
}
```

A `Cuda`, and the buffers and `Kernels` made on it, are for the thread that made it. A thread takes the GPU it uses with
`Cuda::on`, and threads may take the same GPU. One thread may use the `Cuda` of each GPU in turn: each call, a launch, a
copy or `sync`, goes to the GPU of the `Cuda`, the buffer or the `Kernels` it is made on, whichever GPU the call before
it went to. A kernel is given the buffers of the GPU it runs on. The driver does a call's work in the context current on
the thread, so kernite-cuda keeps which GPU's it made current last. A call to that GPU asks the driver for nothing it
did not ask before, and a call to another GPU asks it once more, to make that GPU's current, `cuCtxSetCurrent`.

`to.copy_from(&from)` copies a buffer to one on another GPU, after the kernels launched before it on either GPU have
run, and before those launched after it on either run. Where the two GPUs have a link between them, it asks the driver
for peer access and the copy goes over the link; where they have none, the driver sends it through the host.

`cuda.memory()` is `(free, total)`: how many bytes of the GPU's memory nothing holds, and how many bytes the driver
gives programs on it, as `cuMemGetInfo_v2` says them. The total is the same each time. Every program holds some of the
GPU's memory, not this one alone, so the free bytes are true as they are asked, and a buffer made after may find fewer.
The call goes to the GPU of the `Cuda`, as each call does.

`cuda.reserve::<f32>(capacity)` is a buffer with no elements, and addresses reserved for `capacity` of them, which are
its own until it is dropped. The addresses take none of the GPU's memory. `cache.grow(len)` backs the elements it gains,
up to `len`, with memory at them: the elements it had stay where they were, the new ones are zero, as those of `alloc`
are, and its address, `ptr()`, is the same after as before, so a pointer to one of its elements is good for as long as
it has the element. The driver backs memory a granule at a time, 2 MiB on the GPU here, so a buffer of one element holds
2 MiB, and `cuda.memory()` falls by whole granules. A kernel, a copy and `read` take the buffer as they take any buffer,
and a launcher that is no `unsafe fn` is lent the elements it has, and none of the addresses past them. An error says
what is refused, and leaves the buffer as it was: `cuMemMap: a buffer reserved for 268435456 elements grown to
268435457` for a `len` past what it was reserved for; `cuMemMap: a buffer of 1000 elements grown to 10` for a `len`
below its elements; `cuMemMap: a buffer of 4 elements was not made by reserve, so it does not grow` for a buffer that
`alloc` or `upload` made, which has the memory it was made with; and the driver's own error, of `cuMemCreate`, for a GPU
that has not the memory for the growth. Not every GPU maps memory at addresses it reserves, so `reserve` asks the GPU
first, and says in these words where it cannot: `cuMemAddressReserve: the GPU cannot map memory at addresses it
reserves: its CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED is 0`.

`unsafe { cache.shrink(len) }` gives the memory of the elements from `len` on back to the GPU, a granule at a time, and
the buffer keeps its address. The elements it grows into again are zero, those of a granule it kept too. A `len` past
the elements it has is an error, `cuMemUnmap: a buffer of 10 elements shrunk to 1000`, and so is a buffer that `alloc`
made. `shrink` does not wait, so it is `unsafe`: no work that is queued or running on the GPU, on any stream, may reach
an element from `len` on, or it fails with `CUDA_ERROR_ILLEGAL_ADDRESS (700)`, as does each call after it, and a pointer
to those elements is not used again. The zeros that `grow` writes to the elements it gains, and the work of `write`,
`zero`, `cuda.copy`, `copy_from`, `copy_at`, `zero_at` and `write_at`, are such work until the GPU has done it: each may
return before then, `write` once the driver has read what it copies, and `cuda.sync()` waits for them. Dropping the
buffer waits for the kernels, as dropping any buffer does, then unmaps its memory and frees its addresses.

`unsafe { cache.move_split(at) }` puts the granules of a reserved buffer from element `at` on in the host's memory, and
those before them on the GPU: the split, which `cache.split()` says, is the first element of a granule at `at` or past
it. The host's memory is page-locked, at the buffer's addresses: the GPU's kernels reach it over the bus, and the host
at the same addresses. A granule that changes sides moves with what it holds, one at a time toward the new split: its
new memory is mapped at a granule of addresses that `reserve` reserves past the buffer's, the granule is copied there on
the current stream, which the call waits for, and the new memory takes the place of the old. Where the driver refuses a
step the split is that of the granules moved, and the granule keeps its memory. The granules that `grow` backs follow
the split, and the zeros of each of the host's are written alone, as the driver refuses a zeroing over two of them, or
over one and the GPU's memory. A copy over the split, by `read`, `write`, `copy_from` or `cuda.copy`, is made a side at
a time, as the driver ends the process on one over both sides from or to memory the host reaches: page-locked memory, a
slice of the host's, or the granules of a buffer in the host's memory. Not every GPU maps the host's memory at addresses
it reserves, so where the split first puts a granule there, `move_split` asks the GPU, and says in these words where it
cannot: `cuMemCreate: the GPU cannot map the host's memory at addresses it reserves: its
CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED is 0`. It is `unsafe` as `shrink` is: no work that is
queued or running on the GPU may reach a granule that moves, but the work the current stream was given before, nor may
the host. What `write` and `write_at` copy is the null stream's work: where the current stream is a stream apart, the
move does not wait for it, and `cuda.sync()` does.

`cuda.stream()` is a stream of the GPU: a queue of work that the GPU runs in order, beside the work of other streams.
The work of a GPU goes to its null stream unless the thread says another: a kernel is launched on the current stream of
its GPU, and `unsafe { stream.run(|| ..) }` makes `stream` the current stream of its GPU on the thread for the closure.
Each launch in the closure goes to `stream`, through whichever `Cuda` of the GPU makes it, by `Module::launch` or by a
launcher that kernite writes; so do `prefetch`, a copy, a zeroing, and the zeros that `alloc`, `managed`, `grow` and the
load of a module write. A `run` may be in a `run`. The stream that was current is current again when the closure
returns, or panics, and a stream of another GPU is current for that GPU alone. A stream is blocking: its work and the
null stream's wait for each other. So `copy_from` runs after the kernels that a stream was given before it, and before
those it is given after; and `read`, `write`, `host()`, `host_mut()`, and the drop of a buffer, of unified memory and of
a module, wait for the stream's work. The work of two streams does not wait for each other, and runs at once where the
GPU has room. `stream.sync()` waits for the work of that stream alone, and `cuda.sync()` for all of the GPU's. Dropping
a stream destroys it, and the work it holds runs on.

`cuda.stream_apart(urgent)` is a stream apart: its work and the null stream's do not wait for each other, and run at
once where the GPU has room, as two streams' do. So `read`, `write` and `copy_from` do not wait for its work, nor do the
zeros and the copies made outside a `run` of it, and an event recorded on the null stream does not stand for its work.
Nor does its work wait for what a `write` copies, which may still be on its way when `write` returns: `cuda.sync()`
waits for it, and so does an event recorded on the null stream after the `write`, which the stream apart can wait for.
`cuda.sync()`, `host()` and `host_mut()` wait for all of the GPU's work, and so for its. An urgent stream apart has the
GPU's greatest priority: where the kernels of several streams wait for room, the GPU starts the urgent stream's first.
It stops no kernel that runs, and its copies are not hastened.

`run` is `unsafe`, as kernite cannot see what the work of two streams reaches. Until the work that the closure launches
is done, work of another stream that may run beside it must write no memory that it reaches, and reach none that it
writes; the null stream's work, and `sync`, order the two. The null stream's work, what a `write` copies among it, does
not order a stream apart's: its `sync`, an event and `cuda.sync()` do, and the memory its work reaches, and the module
of its kernels, are dropped once that work is done. Each call in the closure is as safe as it is on the null stream. A
launch asks the driver for `cuLaunchKernel` alone, whichever stream is current: kernite finds the current stream in a
thread-local, which needs no call to the driver. That thread-local has no destructor, so a launch finds it as a thread
ends too, in the destructor of another thread-local.

`cuda.event()` is an event of the GPU: a point in the work of a stream, which the GPU reaches when it has done the work
before it. `event.record()` puts the event after the work that the current stream has been given so far, and does not
wait. `event.done()` says whether that work is done, and does not wait. `event.sync()` waits for the work the event
stands for, and for no more. `event.wait()` makes the work that the current stream is given after the call wait for that
work, and the host does not wait: that is how one stream waits for another, a kernel for what a kernel of another stream
writes, say. A record again makes the event stand for the work given by then, and for that alone. A record after a
`wait` does not change what the stream waits for: the `wait` was for the work the event stood for then. An event never
recorded stands for no work: it is done, and nothing waits for it. An event recorded on the null stream stands for the
work that every stream of the GPU but a stream apart was given before the record, as a stream is blocking. Dropping an
event destroys it and does not wait: the work goes on, and a stream that was made to wait for it still waits. `record`
and `wait` go to the current stream of the event's GPU, as a launch does. Each asks the driver for its own function and
no other, and finds the current stream with no call to the driver.

`cuda.timed_event()` is an event that times too. `later.duration_since(&earlier)` is the time from when the GPU reached
`earlier` to when it reached `later`, as its own clock says it, as a `Duration`. Both have been recorded, and the work
before both is done, which `sync` waits for; where one is not, the error is the driver's, `CUDA_ERROR_INVALID_HANDLE`
for an event never recorded and `CUDA_ERROR_NOT_READY` for one not done. A `later` that the GPU reached before `earlier`
is an error, as a `Duration` is not below zero: ask the one it reached later. The host may have recorded them in the
other order, for the GPU reaches an event when the work before it on its own stream is done. Events of two GPUs, whose
clocks are not one clock, are an error too, and the driver is not asked. An event made by `event()` does not time, and
costs the driver less to record: on the driver here, 0.7 microseconds a call against 2.1 microseconds for one that
times. It is an `Event`, and one made by `timed_event()` an `Event<Timed>`, so `duration_since` is for events that time,
and rustc refuses it for one that does not.

`duration_since` needs a driver of CUDA 12.8 (570) or later, which brought `cuEventElapsedTime_v2`. `Cuda::new()` opens
an older driver all the same, and `duration_since` says so when it is called, in the words of the loader: ``dlsym: the
driver has no `cuEventElapsedTime_v2`: libcuda.so.1: undefined symbol: cuEventElapsedTime_v2``.

`stream.capture(|| ..)` records the work of a stream, to run it again as often as it is asked, for the cost of one
launch: 1100 launches as one. It runs the closure as `run` does, with `stream` the current stream, and the driver
records each launch, copy and zeroing that the closure enqueues on `stream`, and runs none of them. The work that
`stream` was given before the capture runs as it did, and is no part of the record. The result is a `Graph`.
`unsafe { graph.launch() }` runs all the recorded work on the current stream of the graph's GPU, as a launch does: after
the work that stream was given before, and before the work it is given after. It returns once the work is queued, and a
launch of a graph runs after the launch of it before. A graph holds the arguments of its work as they were at the
capture, addresses and numbers alike, and not what the memory holds: the host may write new values to the memory, and
the next launch works on them, but a kernel that was given a count gets the capture's count at every launch. Dropping a
graph destroys it, and the work already launched runs to its end.

`capture` is safe, as nothing it records runs, and a drop in its closure still waits for the kernels that reach its
memory, as a paragraph below tells. `launch` is `unsafe`, as a graph reaches memory and kernels by addresses that
dropping them makes dangling, and the work of two streams may reach the same memory. Each memory that the recorded work
reaches, and each module whose kernels it launches, must be there until the work is done, and the contract of `run`
holds at each launch, with that of `Module::launch` for the host's slices of the memory. The driver cannot record every
call, and refuses the rest: a call that waits for the host or for the GPU, as `read` and `sync` do; a call that makes
memory; a wait for an event that was recorded before the capture; and a query of an event that was recorded in it. Of
the calls that make memory, it refuses those of the thread that captures alone. A call of another thread that waits for
the GPU as a whole, or enqueues work on the null stream, which waits for every stream, is refused too, as it would wait
for the stream that captures, and the capture is lost. The error of `capture` is the closure's, where the closure
returns one, and the driver's `cuStreamEndCapture: CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` where the closure goes on
after a refusal, as there is no graph of what the driver could not record. A panic in the closure goes on. In each case
the capture is ended and no graph is made, and the stream captures no more and takes work as it did before. A `capture`
on a stream that is capturing already is refused, and the capture that is on goes on.

A drop must wait for the GPU, or the driver would give memory back, or unload a module, under a kernel that reaches it.
While a capture of its thread is on, the driver refuses the drops of a buffer, of managed and page-locked memory, of a
slice registered, of a module and of a graph. While any capture is on, it refuses a wait for the GPU as a whole, which
the drops of a slice lent and of a reserved buffer make. A drop in the closure of `capture` does not skip its wait. It
ends each capture of its thread, makes its call, and begins each capture again, on its stream and in its mode, so that
what the closure enqueues after the drop is recorded, and does not run. The drop has lost the capture, as a refused call
does: `capture` gives no graph, and its error, where the closure returns `Ok`, is `cuStreamEndCapture:
CUDA_ERROR_STREAM_CAPTURE_INVALIDATED (901)`. Where the driver refuses to begin a capture again, what the closure
enqueues after the drop goes to the null stream, whose work is safe. A drop of another thread whose wait for the GPU as
a whole is refused, as that of a slice lent and that of a reserved buffer, has lost the capture with its first call, as
the `sync` of another thread does. It tries again, with a little time between the tries, until the capture is over, and
then it waits for the kernels. The drops of a buffer, of managed and page-locked memory, of a slice registered and of a
module, in another thread, are not refused: they wait for the kernels, and the capture goes on. Where no capture is on,
a drop makes its call once, as it always did. A capture that kernite did not begin, by the driver's
`cuStreamBeginCapture` on the thread of the drop, is one it cannot end: the drop tries its call again for ever, as the
driver refuses it until that capture ends, which only that thread can end.

`capture` needs a driver of CUDA 11.4 (470) or later, which brought `cuGraphInstantiateWithFlags`. `Cuda::new()` opens
an older driver all the same, and `capture` says so when it is called, before it asks the driver for anything, so that
no capture begins and the closure does not run: ``dlsym: the driver has no `cuGraphInstantiateWithFlags`:
libcuda.so.1: undefined symbol: cuGraphInstantiateWithFlags``.

`cuda.profile(|| ..)` tells NVIDIA's profilers which part of a program to profile, a region: what the closure does. It
runs the closure between the driver's `cuProfilerStart` and `cuProfilerStop`, and gives what the closure returns, a
`Result`, as `capture` does. A tool that is started to wait for the call profiles regions and nothing else. Nsight
Compute started with `--profile-from-start off` profiles the kernels that each region's closure launches. Nsight Systems
started with `--capture-range=cudaProfilerApi --capture-range-end=stop` holds what the GPU does while the first region's
closure runs, and no later region: with `--capture-range-end=repeat` it writes a report of each region instead, whose
names end `.1.nsys-rep`, `.2.nsys-rep` and so on.

A launch, and a copy that does not wait, only queue their work, and the GPU may run it after the closure ends, so a
closure that is to hold the work it enqueues waits for it, `cuda.sync()`, before it ends. A tool that was not told to
wait profiles from the start of the program. Nsight Systems then holds all of it, and Nsight Compute stops at the end of
the first closure, as it takes `cuProfilerStop` for the end of what it profiles, and goes on at the start of the next.
With no tool attached the two calls do nothing, and on a Ryzen 5 5600H with an RTX 3050 and driver 620.70.10, `profile`
costs 71 ns a region, as the mean of ten hot runs of 20 000.

A region inside a region does not end the outer one, and nor does the region of another thread. The driver has one
switch for the profilers of a GPU, which the first region of the GPU turns on and the last one to end turns off,
whichever threads they are of. A region of another GPU is one of its own, as the driver's calls work on the current
context, and `profile` makes this GPU's current for each. A closure that panics ends its region as the panic goes on.
The error of `profile` is the closure's, where the closure returns one, and else the driver's: where `cuProfilerStart`
fails the closure does not run, and where `cuProfilerStop` fails what the closure returned is dropped. In each case the
region is over, and the next one starts the profilers again.

A buffer is the GPU's own memory, which the host reaches by copies. Unified memory is reached by the host and by the
GPU's kernels at one address, with no copy, and it is of one of four kinds. `cuda.managed::<f32>(len)` is `len` zeros of
managed memory, which the driver moves to whichever of the host and the GPU touches it. `cuda.pinned::<f32>(len)` is
`len` zeros of page-locked memory, which stays in the host's memory, and a kernel reads and writes it across the bus.
`cuda.lend(&mut xs)` lends a slice of the host's own memory to the GPU, a `Vec`'s or a `Box`'s: a kernel reads and
writes its elements where they are, and the host has the slice back when it drops what `lend` returned.
`cuda.register(&mut xs)` page-locks a slice of the host's own memory where it is, a `Vec`'s or a `Box`'s: a kernel
reads and writes its elements across the bus, and the host has the slice back, unlocked, when it drops what `register`
returned. A kernel is given `memory.ptr()`, and the host reads and writes `memory.host()` and `memory.host_mut()`, which
are slices of it. The slices are at the address `ptr` gives, so a kernel for the CPU that is given a slice's pointer
works on the memory that a kernel for the GPU is given: [`examples/my-app`](examples/my-app/src/main.rs) makes managed
memory with `managed_uninit`, fills it with an x86 kernel, squares it with a PTX kernel and adds it up with an x86
kernel, bit for bit, with no copy.

The zeros cost. The GPU writes the zeros of managed memory, so the driver has each page at the GPU when the host first
writes it, and moves it back; the host writes the zeros of page-locked memory in a pass of its own, before its fill. The
GPU's zeros go to the current stream, as a launch does, and `managed` returns once they are queued. Memory that the host
or a kernel writes whole before anything reads it needs none: `cuda.managed_uninit::<f32>(len)` and
`cuda.pinned_uninit::<f32>(len)` leave the bytes as the driver does, and cost what `cuMemAllocManaged` and
`cuMemHostAlloc` do. They are `unsafe`, because the bytes may be those of memory freed before, which the driver hands
out again where a buffer beside it holds the page: the host or a kernel writes each element before anything reads it.
Memory that is read before it is all written is made with `managed` and `pinned`, which are safe.

A GPU does not do all four, so each asks the GPU first. Where the GPU cannot, the error says so in these words, and no
kernel is left to fault: `cuMemAllocManaged: the GPU cannot allocate managed memory: its
CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY is 0` for `managed` and `managed_uninit`, and `cuMemAllocManaged: GPU 1 cannot reach
managed memory while the host does: its CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS is 0` for them too;
`cuMemHostAlloc: the GPU cannot reach page-locked memory at the host's addresses: its
CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING is 0` for `pinned` and `pinned_uninit`; and `cuDeviceGetAttribute: the GPU cannot
reach pageable memory, a slice of the host's: its CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS is 0` for `lend`, which a
GPU with HMM can do; and `cuMemHostRegister: the GPU cannot page-lock memory the host has: its
CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED is 0`, or `cuMemHostRegister: the GPU cannot reach page-locked memory the
host has at the host's addresses: its CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM is 0`, for `register`.
Each error names the call it refuses, as `Error::call` does; `lend` makes no call of the driver's to refuse, so its
error names `cuDeviceGetAttribute`, which told that the GPU cannot.

Managed memory is every GPU's, so `managed` makes none where the driver shows a GPU that allocates it and cannot reach
it while the host does, whichever GPU `managed` is called on. Such a GPU, WSL2's say, faults the host on managed memory
while any of its work runs, a kernel, a copy or a zeroing, and the host may touch the memory then. The error names the
first such GPU by the number `Cuda::on` takes. `pinned` makes memory that such a GPU reaches at the host's addresses.
`managed` asks each GPU the driver shows whether it allocates managed memory, and a GPU that cannot reaches none, so it
does not stop `managed`. `CUDA_VISIBLE_DEVICES` leaves a GPU out of those the driver shows, and `managed` does not ask a
GPU that is left out.

The driver refuses to page-lock memory that is page-locked already, a slice that `register` has, or part of one:
`cuMemHostRegister: CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED (712): part or all of the requested memory range is
already mapped`. It refuses memory that it made, page-locked or managed: `cuMemHostRegister: CUDA_ERROR_INVALID_VALUE
(1): invalid argument`. A slice with no elements has no memory to lock, so `register` asks the driver neither to lock it
nor to unlock it.

The driver here faults a kernel on a lent element that has a guard page in its aligned 64 KiB, a page set with
`madvise(MADV_GUARD_INSTALL)`: the kernel fails with `CUDA_ERROR_ILLEGAL_ADDRESS (700)`, as does every call after it.
glibc 2.43 sets such a page below each thread's stack. So `lend` the memory of a `Vec`, a `Box` or an anonymous mapping,
and not an array on a thread's stack. The same kernel runs on an element that `register` has page-locked, so `register`
takes an array on a thread's stack too.

A mapping of a file is another matter for `register`. The driver here refuses a shared one on ext4, in the words it
refuses memory it made in: `cuMemHostRegister: CUDA_ERROR_INVALID_VALUE (1): invalid argument`. It takes a private one,
and Linux copies each page of it as the driver locks it, as the GPU may write it: a kernel's writes are in the
program's copies, and not in the file.

`host()` and `host_mut()` wait for every kernel launched on the GPU to finish, and say whether one failed, before they
lend the slice, so a slice taken after a launch is never under its kernel, and the host reads what a kernel wrote with
no `sync` of its own. The compiler refuses to take a pointer for a kernel while the host holds a slice it may write, as
`ptr` borrows the memory and `host_mut` borrows it mutably, and it refuses the host a touch of a slice that is lent or
registered, as `lend` and `register` borrow the slice. Dropping the memory waits for the kernels that use it, as
dropping a buffer does, and then frees it, or gives a slice lent back to the host, or unlocks a slice registered and
gives it back.

A host that must not wait for every kernel reaches the memory by calls that wait for none. `memory.atomics()` is the
memory as atomics of the same size and bits: `&[AtomicU32]` for `u32` and `f32`, `&[AtomicI32]` for `i32`,
`&[AtomicU64]` for `u64` and `f64`, and `&[AtomicI64]` for `i64`. The host and a kernel that run together hand over a
job and its answer by loads and stores of the scope of the whole system, in the order of the host's `Release` and
`Acquire`: a kernel stores by `st.release.sys` and loads by `ld.acquire.sys`, and what a side wrote before it stores a
number, the other sees once it loads that number. Where the GPU's `CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED` is
0, as it is on the one here, a read-modify-write on one side, `fetch_add` say, need not be atomic with one on the other,
so a hand-over is of loads and stores.

`atomics()` is safe. An atomic may change under the host, and any bits are a number, so no write of a kernel makes a
load of the host unsound. A store of the host is sound for a kernel too, even for one that is no `unsafe fn`, whose
launcher borrowed the memory for the launch alone. The host's atomic is of the element's size, and a kernel reaches an
element by its size, or by a vector of it, which PTX's memory model takes as one access for each element: kernite proves
that a kernel that is no `unsafe fn` reaches each element whole, by one access of its size, and the contract of an
`unsafe` launch, below, says that its kernel does. So a store of the host and an access of a kernel race, if they do,
over the same bytes and no others: PTX calls that a uniform-size data-race, and its axioms are sufficient to describe a
program that has only such races. They do not apply to a program that has a mixed-size one, a race of accesses that
overlap in part, which is why the atomics are of the element's own size alone. A kernel loads the old element or the
new.

The atomics borrow the memory mutably, as a slice of `T` is no atomic, and the memory must not change while a slice is
held. So, while they are held, rustc refuses every slice of the memory, `host()`, `host_mut()`, `host_now()` and
`host_now_mut()`, every launch of it that is no `unsafe fn`, one that only reads it too, and dropping it.

`unsafe { memory.host_now() }` and `unsafe { memory.host_now_mut() }` lend the slices that `host()` and `host_mut()`
lend, with no wait for the GPU, and with no `Result`, as no kernel's failure is asked. No work writes the memory while
the first is held, and none reaches it while the second is. A launch, a copy, `write_at`'s among them, `zero()` and the
zeros that `managed()` writes return before the GPU has done them, so the host knows that the work is done by a flag
that `atomics()` shows, an event, or the `sync` of the one stream the work was given on, while the kernels of other
streams run on. They are `unsafe`, as kernite cannot tell which work reaches which memory, and to follow it would cost
an event for each memory at each launch: where safety would cost speed, the call stays `unsafe`.

So a GPU kernel and a grid of kernite-cpu's hand work to each other while the kernel runs, as
[`examples/my-app`](examples/my-app/src/hand_off.rs) does. Its kernel writes a job to page-locked memory, then the job's
number by `st.release.sys`, and looks for the ack by `ld.acquire.sys`, with a `nanosleep.u32` between looks, a number of
looks at most, so that a host which does not answer does not hold it for ever. The host waits for the number by
`atomics()`, reads the job by them, runs it with `kernite_cpu::launch_parts` on a grid whose threads spin for the next
job, as [A kernel](#a-kernel) says of `.spin()`, writes the answer by `host_now_mut()`, and stores the ack by `Release`,
after which the kernel reads the answer. The thread that answers calls the driver for nothing from the kernel's launch
until the kernel has ended: a call of it may wait for the kernel, which waits for the answer, till its looks run out.
Another thread's `cuMemFree` does, for it waits for every kernel of the GPU, this one too, and holds a lock of the
driver's that the other calls wait for, `cuEventRecord` among them. So a thread of its own waits for the kernel to end,
by `sync` of a `Cuda::on` of its own, and says so in a flag that the answering thread reads now and then, so that it
does not wait for a job that a kernel which has ended will never ask. The example's kernel asks 1 000 jobs, one at a
time, each for the dots of 12 rows of a matrix of 256 floats a row, and each sum of a job's dots is the scalar
reference's, bit for bit, in a test of the example's. On a Ryzen 5 5600H, its clock held at 3.3 GHz, and an RTX 3050,
such a job takes 8 microseconds from the store of its number until the kernel sees the ack, where each is asked at once
after the last, and 15 where 400 microseconds pass between two: the medians of 950 jobs of a copy of the example's
kernel that reads the GPU's clock, the middle one of five runs.

A part of memory is some of its elements, borrowed. `xs.part(3..10)` is elements 3 to 9 of a buffer, or of unified
memory of `'static`: managed, page-locked, or a slice lent or registered for good, and `xs.part(3..)` is those from 3
on, as a slice's range is. A range that ends past the end, or before it starts, is `None`, as `at` is for an element
past the end. `xs.part_mut(3..10)` borrows the memory mutably, as `&mut xs[3..10]` borrows a slice, so rustc keeps the
host from touching the memory while the part lasts, and from taking another part of it, one that overlaps it or not. A
kernel that is no `unsafe fn`, and a copy, take a part as they take the memory, from its first element and for as many
elements as it has, so the launch checks `x.len() >= n` of the part's elements. The memory's own refusals hold for a
part of it: memory of another GPU, and a slice that `lend` lent, which no copy takes. A slice lent or registered for
less than for good has no part, as no copy takes it, nor a kernel that is no `unsafe fn`. The host reads and writes a
part of a buffer with `read`, `read_into` and `write`, which wait for the kernels launched before as a buffer's do, and
a slice of another length is an error that says it is a part:
`cuMemcpyHtoD: a part of a buffer of 4 elements written with 3`.

`cuda.copy(&mut to, &from)` copies the elements of `from` to `to`, and returns once the GPU has the copy queued, not
when it has done it. Each is a buffer, or unified memory that is managed, page-locked or registered for good, or a part
of one: a copy from `from.part(0..3)` to `to.part_mut(2..5)` copies elements 0 to 2 of `from` over elements 2 to 4 of
`to`. `to` is borrowed mutably, so rustc refuses a copy of memory onto itself. It refuses a copy from or to a slice
registered for less than for good too, as it refuses to lend one to a kernel that is no `unsafe fn`.
The driver tells from the two addresses where each is, so one call copies page-locked memory to a buffer, a buffer to
page-locked memory, and a buffer to a buffer. `zero()`, of a buffer, of unified memory and of a module's global, sets
every element to zero, and returns once the GPU has it queued too, as `grow` does for the zeros it writes. Each goes to
the current stream, as a launch does: after the work that stream was given before it, and before the work it is given
after. A copy in a `run` of a stream of its own runs beside the work of other streams, so a kernel on stream `a` that
waits for an element that a copy on stream `b` writes sees it. The host's calls that reach the memory wait for a copy
and for a zeroing as they wait for a kernel: `read`, `write`, `host()`, `host_mut()`, `cuda.sync()`, and dropping the
memory.

A copy that kernite refuses is refused before the driver is asked, and nothing is copied. Memory of another number of
elements is an error that says each length, `cuMemcpyAsync: memory of 4 elements copied from memory of 2`. So is memory
of another GPU, `cuMemcpyAsync: the memory is on another GPU than the copy is made on`, and `copy_from` copies a buffer
to one of another GPU, through the null stream. So is a slice that `lend` lent: the driver reads such a slice as the
call is made, before the work the stream was given earlier has run, and writes it only after the call has waited for the
stream, so its copy would not be queued in order. The error says so, and names `register`, which page-locks the same
slice where it is, and whose copies are queued in order, as those of page-locked and of managed memory are:
``cuMemcpyAsync: a slice that `lend` lent is not copied from or to, as the driver reads it when the call is made, and
writes it after the call waits for the stream: `register` page-locks the slice where it is, and its copies are queued in
order``. `read` and `write` take the host's own slice, and are done with it when they return. A zeroing of a slice that
`lend` lent is queued in order, as that of any other memory is.

A program that works its addresses out itself copies and zeros at them, through the `Ptr` that `Ptr::new(at)` makes of
an address. `cuda.copy_at(to, from, len)` copies `len` elements from `from` to `to`, and `cuda.zero_at(at, len)` sets
`len` elements to zero: each goes to the current stream, as `copy` and `zero` do. `cuda.write_at(to, data)` and
`cuda.read_at(from, out)` copy the host's slice as `write` and `read` do. kernite checks none of the addresses, so each
call is `unsafe`, and its contract is this: each address is of as many elements of the GPU's memory, or of the host's
that is page-locked, which last until the work is done; and no other work writes the elements until then, nor reads
those that the call writes. The zeros are of one buffer, and of a buffer that `reserve` made, of its GPU's memory or of
one granule of the host's, as `grow` writes them. A length of more bytes than there are addresses is refused, and the
driver is not asked: `cuMemcpyAsync: 18446744073709551615 elements of 4 bytes are more bytes than there are addresses`.

A pointer taken before the slice is `Copy`, and the compiler cannot refuse a launch on it, so the launch of a kernel
that is an `unsafe fn`, which takes pointers, is `unsafe`, and its contract is this: each pointer is to a buffer or to
unified memory of the GPU, as long as the kernel reads and writes through it; from the launch until the kernel is done,
the host holds no slice of memory the kernel writes, and no slice it may write of memory the kernel reads. The host may
hold atomics of any memory the kernel reaches, and the kernel then reaches each of its elements by the element's size
alone, as a race of two sizes is outside PTX's memory model. `Module::launch` says the contract in its `# Safety`, and
the macros write it as the `# Safety` of the launcher of a GPU kernel that is an `unsafe fn` and has none. The launcher
of a kernel that is no `unsafe fn` takes the memory, not a pointer, and has no contract for its caller to keep: "A safe
GPU kernel", below, says what it checks.

Managed memory is moved ahead of its use, and advised how it is used, over a range of its elements; a slice lent is
advised too, but not moved. `memory.prefetch(0..len, Location::Gpu)` moves them to the GPU, ahead of the kernels that
use them, on the stream the kernels are launched on; the places are `Gpu`, `Host`, `Numa(node)` and `NumaOfThread`.
`memory.advise(range, advice)` tells the driver that the range is `ReadMostly` or `NotReadMostly`, that it has a
`PreferredLocation(place)` or `NoPreferredLocation`, or that the GPU or the host is `AccessedBy` it or `NotAccessedBy`
it, which the driver may follow or not. `memory.placement(range)` says what the driver has of both: `read_mostly`,
`preferred`, `accessed_by` and `last_prefetch`, each only where every page of the range agrees, and `None` or empty
where they do not. The advice that names the GPU, a preferred location or an accessor, needs the GPU to reach managed
memory while the host does, as the driver asks of any memory. `managed` makes none for a GPU that cannot, so the error
says it of a slice lent alone: `cuMemAdvise: the GPU cannot reach managed memory while the host does: its
CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS is 0`.

`prefetch`, `advise` and `placement` need a driver of CUDA 12.2 (535) or later, which brought `cuMemPrefetchAsync_v2`,
`cuMemAdvise_v2` and the attributes of the preferred place and of the last prefetch. `Cuda::new()` opens an older driver
all the same, and each of the three says so when it is called, in the words of the loader: ``dlsym: the driver has no
`cuMemPrefetchAsync_v2`: libcuda.so.1: undefined symbol: cuMemPrefetchAsync_v2`` for `prefetch`, and the same of
`cuMemAdvise_v2` for `advise` and `placement`.

The driver prefetches managed memory alone, and tells the place of it alone, so `prefetch` and `placement` refuse
page-locked memory, made or registered, and a slice lent, and say why: `cuMemPrefetchAsync: the driver prefetches
managed memory alone: this is page-locked memory`, or `this is a slice lent`, and `cuMemRangeGetAttribute: the driver
tells the place of managed memory alone: this is a slice lent`. It advises managed memory, and pageable memory where the
GPU reaches it, which `lend` asked, so `advise` takes a slice lent as it takes managed memory, and refuses page-locked
memory, made or registered: `cuMemAdvise: the driver advises managed and pageable memory alone: this is page-locked
memory`.

A NUMA node does not touch memory, so it is refused as an accessor: `cuMemAdvise: only the GPU and the host access
memory, not a NUMA node`; and the driver refuses a node the host does not have: `cuMemPrefetchAsync:
CUDA_ERROR_INVALID_VALUE (1): invalid argument`. A range with no elements, or one past the end, is refused before the
driver is asked: `cuMemPrefetchAsync: the range 2..2 has no elements`, or `the range 3..5 goes past the end of the 4
elements`; `advise` and `placement` say it with their own calls.

The driver here takes a NUMA node as the preferred location, `PreferredLocation(Numa(node))` or
`PreferredLocation(NumaOfThread)`, and changes nothing: the memory prefers what it did before, the GPU, the host or no
place, and `preferred` says so. CUDA's header says the driver sets the node and says it back as a NUMA node, which this
one does not.

The driver works on whole pages, 4 KiB. A range reaches all of each page it touches, the rest of the page too, whether
it is the memory of the same buffer or of another. A managed buffer starts at a multiple of 512 bytes, not at a page, so
it shares the pages at its ends with the buffers beside it, and a range from a page to a page reaches just its own.

The driver here does not always clear the advice and the last prefetch of a buffer it frees, when threads use it at
once: a buffer made at that address may start with them, and `placement` says so. When one thread uses it, it clears
them. They are hints, so no value changes.

`saxpy` becomes the method that launches it, which takes the grid and then the kernel's parameters. They keep the names
they are written with, but `_`, which the macros name for Rust. The method names the grid `__kernite_grid`, and a
compile-time argument may not be named so, nor, on a cooperative kernel, `__kernite_threads` or `__kernite_shared`,
which are parameters of the method that says how many blocks its grid has at most, below. Rust cannot keep a const apart
from a parameter of its name: that is an error at its name.

A grid has as many blocks and threads as the GPU takes: at least 1 along each of x, y and z, and, from Kepler's `sm_30`
on, at most 2^31 - 1 blocks along x, 65535 along y and 65535 along z, and 1024 threads in a block, at most 1024 of them
along x, 1024 along y and 64 along z. A grid past one of these is an error that says which size is past which limit:
`cuLaunchKernel: CUDA_ERROR_INVALID_VALUE (1): invalid argument: the grid has 65536 blocks along y, and the GPU takes
65535 at most`, or, for a grid of none, `... the grid has 0 blocks along x, and the GPU takes 1 at least`. The driver
says no more than `CUDA_ERROR_INVALID_VALUE` of any of them, and kernite adds its sentence to that error alone: another,
such as `CUDA_ERROR_ILLEGAL_ADDRESS` from a kernel before it, is said as the driver says it.

A block has shared memory of the kernel's own, which it declares, `let tile: shared<[f32; 256], 16>;`, at most 48 KB,
and of the launch's beside it, `with_shared(bytes)`. Together they may be all the GPU gives a block, which
`Cuda::max_shared` says: 99 KB on an RTX 30, so that a launch gives a kernel of 20 KB of its own 79 KB. A block of more
is an error that says how much it has: `cuFuncSetAttribute: CUDA_ERROR_INVALID_VALUE (1): invalid argument: each block
has 102400 bytes of shared memory, 20480 of the kernel's and 81920 of the launch's, and the GPU takes 101376 at most`.
A cooperative launch says the same, and so does the method that says how many blocks its grid has at most, below. A
grid past more than one limit is told of the first of these: the blocks along x, y and z, the threads along x, y and z,
the threads in all, the shared memory, and last the kernel's `.maxntid` or `.reqntid`, below.

The PTX target knows every instruction of PTX's for the GPUs from Fermi, `sm_20`, to Ampere, `sm_86`, in each form
`ptxas` takes, [`forms`](crates/ptx/src/forms.rs), but the forms PTX deprecated, below, and one; and those of the GPUs
after it to Blackwell's `sm_121` that it has forms of so far: `NEWER` in the same file lists what it has none of yet,
and an error names the GPU each is for. Some instructions only some GPUs have: a family's, the GPUs of one major of
compute capability, from the one the target names on, as `sm_120f` names `sm_120` and `sm_121`, or one GPU's, as
`sm_120a`. Of these kernite writes those that `sm_120` and `sm_121` have, as `cvt.rn.f16x2.e2m1x2` and the `mma` of
`.block_scale`. A module with one runs only on the GPUs that have each, through the target of each, which no other GPU
runs: kernite writes the first as the module's `.target`, and the others after it in comments, `// or .version 8.8
.target sm_121f`, and [`Module::load`](crates/cuda/src/lib.rs) hands the driver the one of the GPU it loads on. A GPU of
none of them is an error that names them, and so is a kernel with instructions that no one GPU has all of.
`txq.force_unnormalized_coords` asks of a sampler apart
from its texture, in the independent mode, which kernite does not write: kernite writes no `.samplerref`, so the ISA
leaves the answer undefined. kernite checks each operand against the forms, and a `call`'s against what the function it
calls takes and returns. The operands of a vector, `(a, b)`, are of one size, and of types that go together, as `ptxas`
takes them: the same type, bits beside any, or an integer beside an integer. A value known now goes by its kind: an
integer beside bits and integers, `(i, 1)`, and a float beside bits, an `f32` and an `f64`, `(f, 1.5)`. An `f16` or a
`bf16` is written as its bits, and goes as an integer. In a vector of bits, a float has the size it is written in, 32
bits for `1.5` and 64 for `1.5f64`, and goes beside registers of that size. In a vector of floats, a value known now is
written as a float of the vector's type, and goes beside any operand the vector takes: `(f, 1)`, and `(q, 1.5)`, a `b64`
beside an `f32`, in `st.global.v2.f32`. A special register goes beside a register of any type of its size, `(f, tid.x)`,
as `ptxas` checks its size alone, and beside a value known now only as a whole one, `(laneid, 1)`: a part of a vector's,
as `tid.x` is of `tid`, takes none, `(tid.x, 1)`. A special register of more bits than the operands of the vector, as
`gridid` is, 64 bits in a vector of 32, `(gridid, 1)`, is an error in `mov`, `mma`, `wmma`, the coordinates of a
surface, and the coordinates and the offsets of a texture, as `ptxas` refuses it: `mov.u32(n, gridid)` puts 32 of its
bits in a variable. `ptxas` takes it after a value known now, `(1, gridid)`, in `mov`, in the accumulator of `mma`, and
in coordinates and offsets, as it checks each operand against the one before it alone, which looks like a bug of its
own: kernite refuses it there too. Any special register goes where a `cvt` to an integer reads an integer source, and
`st` and `sust` the data of their vector, as an integer, or bits, of no more bits than it has: `cvt.u32.u8(i, laneid)`,
`(laneid, laneid)` in a vector of 16 bits, and `(clock64, clock64)` in one of 32. An integer, or bits, of more bits is
an error, `cvt.u64.u64(u, laneid)` and `(laneid, laneid)` in a vector of 64, as `ptxas` refuses it. A special register
goes in a vector of floats too, by its size, as bits: `(f, tid.x)` and `(laneid, laneid)` in `st.global.v2.f32`,
`(d, gridid)` in `st.global.v2.f64`, and `[s, (f, tid.x)]` in the coordinates of `tex` and `tld4`, which take one of as
many bits as the float, and `st` one of more too, `(gridid, gridid)` in `st.global.v2.f32`. In a vector of floats,
`ptxas` takes one of bits the vector does not take after a float known now, `(1.5, gridid)` in the coordinates of `tex`
and `(1.5f64, laneid)` in `st.global.v2.f64`, as it takes `(1, gridid)` in a vector of 32 bits, and refuses it before
one: kernite refuses it in both. In a vector of floats, `ptxas` takes an integer variable of the float's size too,
beside no float: `(i, i)` as the data of `st.global.v2.f32`, as the result of `ld` and `ldu`, and in the coordinates and
the result of `tex` and `tld4`. It checks the operands of a vector against each other, and not against the instruction's
type, and refuses one alone, in `st.global.f32`, and one beside a float, `(f, i)`. That looks like a bug of its own:
kernite refuses it in every place. An `f32` beside a `u32`, or a `u16` beside a `u32`, is an error at the operand that
does not go with one before it, in `st`, `ld`, `ldu`, `mov`, `suld.b`, `sust.b`, `sust.p`, `ldmatrix` and `mma`, as
`ptxas` refuses it. So is an `f32` beside an integer known now in a vector of bits, `(f, 1)`, a `u64` beside `tid.x`, or
`tid.x` beside a value, in a vector that takes values or special registers. The layer of an array of textures, the first
of its vector, is apart: an integer beside floats. `ptxas` checks each operand against the one before it alone, and
takes `(f, b, i, i)`, an `f32` or an `f16x2` and a `u32` with a `b32` between, `(f, b, 1, 1)` and `(f, tid.x, i, i)`,
which looks like a bug of its own: kernite checks each against each before it, and refuses it. In a vector of bits,
`ptxas` refuses a float known now first beside a register of 64 bits, `(1.5, d)`, and takes it elsewhere, `(d, 1.5)` and
`(d, d, 1.5, d)`: kernite refuses it in every place. PTX keeps a `bf16`, `bf16x2` or `tf32` variable in a `b16` or `b32`
register, and kernite takes it wherever it takes one, as `ptxas` does: for an integer or a float of its size, in an
instruction, beside an `f16x2` in a vector, as an address, as an argument of a helper and of a call, as the address a
call calls at, as the result of a call, and in `ret`. `add.u32(i, b, i)` and `add.rn.f32(v, b, v)` write `b` as the
operand, with no `mov` beside it. `fma.rn.bf16x2(b, x, b, b)` takes a `tf32` or a `b32` for `x`, and no `u32`, `f32` or
`f16x2`, as `ptxas` takes none. Where `ptxas` takes more than PTX's ISA has, and reads it as the ISA reads the rest,
kernite takes it too: `sust.p` with a cache operation, as `sust.b` has, or an `mma` fragment `(a, 8)`, a value beside a
variable. An `f16x2` variable is one more, where an instruction takes a `u32` or an `s32` variable: `ptxas` reads its 32
bits as a `b32`'s, and so does kernite. `add.u32(i, h, n)` writes `h` as the operand, with no `mov` beside it, and
`vadd.u32.u32.u32(i, h.b0, n)` writes a part of it. kernite refuses it where `ptxas` does: negated, as an array's layer,
beside a register of another type in a vector, and in each operand the table marks with `~`, as the count of a shift, a
result of `clz`, a fragment of `mma`, the time of `nanosleep.u32`, and the last operand of `vadd4.u32.u32.u32.add`,
which `ptxas` makes a `dp4a` of. In a vector it is one only where each other operand goes with an `f16x2`: an `f16x2`, a
`b32`, `_` or a special register, `(h, tid.x)`, and no `u32`, `s32` or value known now, `(h, i)` or `(h, 1)`, as it is a
float of its own. kernite takes none in the vector of `tex.a2dms`: `ptxas` checks no type of its sample, and takes a
predicate there, which looks like a bug of its own. An instruction that wants an `f16x2` takes no integer, one that
wants an `f32` takes no `f16x2`, and none takes an `f16x2` for a predicate, where `ptxas` reads 32 bits, not one. A call
takes an `f16x2` for a `u32`, an `s32` or an `f32`, as an argument and as a result. `ret` gives one back for a `u32` or
an `s32`, not for an `f32`, as `ptxas` takes it. A function of an `f16x2`, a `bf16x2` or a `tf32`, whose `.param` is a
`.b32`, takes a variable of any type of 32 bits for it, writes one with its result, and gives back one with `ret`. Where
a value known now would be cut to fewer bits, by `ptxas` or by the instruction as the ISA has it, or is one the ISA
leaves undefined, kernite refuses it, and the table says so: `lop3`'s table is 8 bits, and `ptxas` takes a bigger one
and keeps its low 8; `shfl` reads its lane in the low 5 bits of `b`; and a barrier counts 1024 threads at most, the most
a CTA has. A mask of lanes, which names the threads of a warp that take part, may not leave out lane 0 where thread 0
runs the instruction: thread 0 is in lane 0, and the ISA leaves the instruction undefined in a thread outside its mask.
Thread 0 runs the instruction where no `if` guards it and no `ret`, `exit`, `trap`, call or jump keeps thread 0 from it.
kernite refuses a mask known now that leaves out lane 0 there, and takes one in a variable. It does not look inside a
function that kernels call. Where `ptxas` takes less, kernite does too: `st` stores a special register only as one of a
vector's, `cvt` reads none to a float or from one, `cvt.rzi.u32.f32(i, envreg0)`, and `mov.f32` and `mov.f64` read none,
not `envreg0`, a `b32`, for an `f32`: `mov.b32` and `cvt.u32.s32` read it. And kernite checks what `ptxas` leaves to the
program: that an access stays in the memory it names, at a multiple of the bytes it moves. Each form, and each of its
words, says the oldest version of PTX and the oldest GPU `ptxas` takes it at, back to PTX 1.0, which is at times older
than the ISA says: `ptxas` takes `ld.mmio.acquire` for `sm_70`, which the ISA has from `sm_75`. A module's `.version`
and `.target` are the oldest that have every instruction of its kernels and functions, those that `cfg` keeps, and never
older than PTX 3.0 and `sm_30`: the driver starts at most 65535 blocks along x of a module written for `sm_20` or
`sm_21`, Fermi's, whatever the GPU it runs on, and 2^31 - 1 of one written for `sm_30`. Where `ptxas` is installed, a
test hands it every form at what kernite says it needs, at the newest version for each GPU from its own to `sm_121`,
and for each newer GPU that `ptxas` 13.5 assembles for, `sm_75` to `sm_121`, which the driver compiles a module for when
it runs there, and `ptxas` must take it each time, and say nothing of it: a warning of `ptxas` fails the test as an error does, but the warning that it cannot size
the stack of a kernel with `alloca` or `stackrestore`, which size it as they run. At the version before and on the GPU
before, `ptxas` must refuse it. A form that only some GPUs have goes through the target of each, and `ptxas` must refuse
it through the target that every GPU from the first of them runs, `sm_120`, and through the targets of the other GPUs
with instructions of their own. PTX has no 5.1: 6.0 came after 5.0. `ptxas` 13.5 reads a module of 5.1 as one of 6.0,
but the ISA says nothing of what a module of 5.1 is, so kernite writes none: a module that needs 6.0 says 6.0. A test
hands `ptxas` a module of each version from 1.0 to the end of the major version after the newest, 10.9 now, and fails
where it reads a version that the tests of each form do not try, or does not read one that they do; 5.1 is the one it
reads and they do not try.

What the newest PTX and `ptxas` refuse, kernite refuses at every version of PTX. What they take, kernite takes for the
newest: an older `ptxas` or driver may refuse it, and kernite does not guarantee one. kernite refuses what PTX
deprecates, though the ISA still has it. PTX deprecated `shfl` and `vote` without `.sync` in 6.0, and from 6.4 `ptxas`
refuses them for `sm_70` and newer, where the threads of a warp need not run together; for the rest it takes them, and
warns, but says nothing of `vote.ballot.b32` in PTX 6.0 and 6.1, which looks like a bug. kernite refuses them whatever
the version of PTX and the GPU: `shfl.up.b32`, `shfl.down.b32`, `shfl.bfly.b32`, `shfl.idx.b32`, `vote.all.pred`,
`vote.any.pred`, `vote.uni.pred` and `vote.ballot.b32` are errors at their names, which say why, and name the form with
`.sync`, as `shfl.sync.idx.b32(i, n, 0, 31, 0xffff_ffff)`, whose last operand is a mask of lanes.

`ptxas` 13.5 crashes, a segfault, on a module that has a kernel or a function with a certain name, and kernite refuses
the module. For some instructions `ptxas` makes a function of its own, and names its parameters: `mask` for `shfl.sync`,
`vote.sync`, `match.any.sync`, `match.all.sync` and `bar.warp.sync`, with `arg0`, `arg1`, `arg2` or `parg` beside it;
`arg0` and `cnt` for a `barrier` that has no `.aligned`, where its id is a variable, or it has a count of threads, or it
is a `.red`; and `a0`, `c0`, `dst0` and the like for some `mma` and `wmma`. The crash comes where a kernel or a function
has such a name, where the first kernel that runs the instruction, itself or in a function it calls, is not the last,
and the name is that kernel's, or one after it, or a function's that one of them calls. So a kernel `mask` that has
`bar.warp.sync(0xffff_ffff)`, before a kernel `b`, is refused, and `b` before it is not, nor is `mask` before the kernel
that has the instruction. The error is at the name, and says which instruction makes the function and which kernel runs
it: "`mask` is `mask` in PTX, the name of a parameter of the function that ptxas 13.5 makes of `bar.warp.sync`, which
`mask` runs, and ptxas crashes, a segfault, on this module for it: rename `mask`". A module that takes the address of a
function or a kernel, or calls through one, is compiled in an order that kernite does not know, so it is refused if it
has the name, an instruction that has it and a second kernel, though `ptxas` may take it. A kernel of the macros is
named as C++ names it, `_ZN7project3gpu4maskE`, and is never refused for it.

An `extern "ptx-func"` function is a `.func` that the module's kernels and functions call, itself among them. It
takes and returns PTX's types, and `call(g, gcd, (a, b))` calls it by its name, or `call(g, fp, (a, b))` at the
address `mov.u64(fp, gcd)` put in `fp`. Each call is checked against what the function takes and returns, and a call
of one that never returns, `-> !`, ends its caller's path there. A helper, a function without an ABI, is inlined
instead, and leaves no call behind. `#[inline]` changes neither, and kernite refuses it on both.

`brx.idx(n, (a, b, c))` jumps to the label that `n` picks from its table, `a` where `n` is 0. A table has one label at
least: `brx.idx(n, ())` is an error at the table, as PTX's `.branchtargets` lists one label or more, and `ptxas`
refuses a list of none. An index known now is one of the labels, for PTX leaves a bigger one undefined:
`brx.idx(2, (a, b))` is an error at the index, "takes 0 to 1 here, the index of one of its 2 labels; 2 is not one".

An instruction's name is Rust's words: a word that starts with a digit takes a `_`, a `::` is `__`, and a keyword
takes `r#`, so `tex.2d` is `tex._2d`, `ld.global.L2::64B` is `ld.global.L2__64B`, and `cp.async` is `cp.r#async`. A
texture or a surface is its handle, the `u64` of a CUDA texture or surface object, in brackets with its coordinates:
`tex._2d.v4.f32.f32((r, g, b, a), [t, (x, y)])`.

An editor shows the doc of a PTX instruction where a kernel names it, as it does for x86: hover at any word of
`ld.global.f32(v, [p])` in rust-analyzer. The doc says what the instruction does, in a sentence of kernite's own; what
each word of its name means, in a phrase; each form it takes, as a kernel writes it, `ld.global.f32(=f32/_, [u64])`,
with `=` before each operand it writes, `+` before each it reads and writes, `%` before each that must be a variable,
`_` where a sink may stand, and the limits of a number known now, `u32[0,31]` or `#4|8|16`; the PTX and the GPU it
needs, when more than PTX 3.0 and `sm_30`, and `@7.5 sm_80` after a form that needs more than the first; and where
PTX's ISA says the rest. Each instruction of `forms` has a doc and each word of its name a phrase, which a test holds
the table to. `shfl` and `vote` without `.sync` have none, as kernite refuses them, and a name that is no instruction
has its own error and no doc. The macros write a doc as they write x86's, so it adds no code and changes no listing and
no error.

Memory a kernel declares is a variable: `let tile: shared<[f32; 256], 16>;` is 256 floats of shared memory at a
multiple of 16, reached by its name, `ld.shared.f32(v, [tile + 16])`, and `shared<[f32]>` is as many as the launch
gives, `Grid::new(blocks, threads).with_shared(bytes)`. A kernel's `f16` and `bf16`, which Rust has not, are
kernite-cuda's [`f16` and `bf16`](crates/cuda/src/half.rs): their bits, converted to and from `f32` as `cvt` converts
them.

Memory of the module's is a `static` beside its kernels, declared once in `PTX`, which each kernel names as it names its
own, and which keeps what they write from one launch to the next: `static COUNTS: global<[u32; 16]>;` is 16 words of
global memory, `red.global.add.u32([COUNTS + 8], 1)`, and `static WEIGHTS: constant<[f32; 4]> = [1.0, 0.5, 0.25, 2.0];`
four floats of constant memory, which the kernels only read, `ld.r#const.f32(w, [WEIGHTS + 4])`, holding what it says
until something writes it. The host reads and writes each as `Kernels` gives it, a [`Global`](crates/cuda/src/lib.rs) of
Rust's type for its elements: `kernels.COUNTS()?.read()?`, `kernels.WEIGHTS()?.write(&[2.0; 4])?`. An accessor is an
error only by a mistake of kernite's own: the module has not the memory it names, or not a whole number of its elements.
A module has 64 KB of constant memory, and kernite refuses a static that does not fit in it beside the statics before it
that fit, at its type. It takes no room, so a static after it may fit. The room is that of the statics `cfg` keeps: two
tables of 48000 bytes, one under `cfg(feature = "new")` and one under `cfg(not(feature = "new"))`, fit in a module, and
both under `cfg(feature = "new")` do not.

A module's global memory may be of any size that the GPU has the memory for. `ptxas` writes the size of a module's
global memory in 32 bits, and cuts a bigger one without a word, so a static of global memory that makes it 4 GB, its
bytes with those of the statics before it that are in the module, each with the padding its alignment may need, is
outside the module, `static BIG: global<[u8; 6442450944]>;` say: kernite-cuda allocates it, zeros, at its alignment,
when it loads the module, and frees it with the module. The zeros go to the current stream, as those of `alloc` do,
after the work that stream was given before, and the load does not wait for them. Every static counts, whatever `cfg`
keeps, so a static is in the module or outside it whichever features are on. A GPU that has not the memory is an error
at the load, which names the static. A kernel reaches it as it reaches a static in the module,
`st.global.u8([BIG + 6442450943], v)`, and at the same cost: it reads the address from the module's constant memory,
where the address of one in the module is read from the driver's, and its instructions are the same. It holds zeros, so
a value is an error. The host reads and writes it as it does a static in the module. Its address takes 8 bytes of the
64 KB.

A static is memory on the GPU, and no symbol or code of the host's, so the method that gives it has the attributes that
say how Rust has it, and no other: a doc, `cfg`, `deprecated`, the level of a lint, `allow`, `warn`, `deny`, `forbid` or
`expect`, and a `rustfmt` attribute, each alone or in a `cfg_attr(..)`, whatever its condition. kernite refuses any
other, as an error at its name, which says that the static is memory on the GPU, which the attribute is not for:
`#[unsafe(no_mangle)]`, `#[unsafe(export_name = ..)]`, `#[unsafe(link_section = ..)]` and `#[used]` are for a symbol of
the host's, `#[cold]` and `#[track_caller]` for its code, and the rest of Rust's for an item of its own. A static of x86
kernels is a `static` of Rust's, and its attributes are Rust's.

A kernel whose blocks wait for each other is `#[cooperative]`, and its `grid.sync()` waits until every thread of the
grid has come to it, as CUDA's does. The driver launches it cooperatively, every block of the grid at once, so what a
thread keeps in its registers, or a block in its shared memory, lasts across the wait, where two kernels would write it
to memory and read it back. Its grid has at most as many blocks as the GPU runs at once, which `Kernels` says by a
method of the kernel's name: `kernels.normalize_blocks(256, 0)?` for blocks of 256 threads and no shared memory from
the launch. A grid of more is an error, which says how many. Such a kernel needs a GPU from Pascal's on, `sm_60`, and
kernite refuses `grid.sync()` under an `if`, in an `extern "ptx-func"` function, or in a kernel that is not
cooperative. A jump around one is the kernel's to see to: every thread of the grid takes it, or none does.

A GPU kernel tells `ptxas` what its launches look like with PTX's tuning directives, spelled as `#[instances(..)]` and
`#[cooperative]` are. `#[maxntid(16, 16)]` is the most threads a block has, along x, then y and z: one size, two or
three. `#[reqntid(8, 8, 4)]` is the threads it has exactly. `#[minnctapersm(2)]`, beside either, is the blocks an SM
should hold at once, at least. `#[maxnreg(32)]` is the most registers a thread may use. Each gives whole numbers known
now, consts or the `N` of an instance, and the kernel's `.entry` says them as the ISA does, one to a line between its
parameters and its body: `.maxntid 16, 16`. kernite refuses what the ISA forbids and what `ptxas` would cut or ignore
without a word, as an error at the number or the name that is wrong:

- a size of 0, or past what a block has: 1024 threads along x and along y, 64 along z, and 1024 in all. `ptxas` ignores
  a `.maxntid` past 1024 threads, and takes `.reqntid 32, 33`, which no launch matches;
- `#[maxntid(..)]` with `#[reqntid(..)]`, which `ptxas` refuses;
- a directive twice: `ptxas` keeps the last, and says nothing of the first;
- `#[minnctapersm(..)]` without either, which `ptxas` ignores; more than 16 blocks; and blocks that make more than 32
  warps. An SM of some GPUs holds no more, and `ptxas` ignores the number on one. It counts the warps of the blocks, not
  their threads, a warp being 32 threads and the last of a block maybe fewer: 10 blocks of 96 threads make 30 warps, and
  10 of 97 make 40, which Turing's SM does not hold, though they are 970 threads and it holds 1024;
- `#[maxnreg(..)]` of fewer than 24 registers, which `ptxas` raises to 24, or more than 255, which it ignores; and more
  registers for the threads of a block than a launch gives it. A launch counts the registers of a thread by eights, 32
  threads to a warp, and the warps of a block by fours, and a block has 65536 at most: 255 registers for 256 threads
  are 256 * 32 * 8 = 65536, and for 257 threads 256 * 32 * 12 = 98304. `ptxas` does not lower `#[maxnreg(..)]` to fit
  the threads of a block: `#[maxntid(1024)]` alone gives the kernel the 64 registers that 1024 threads have, but it
  keeps `#[maxnreg(128)]` beside it, and a kernel that used them all could not launch;
- `#[maxnctapersm(..)]`, which PTX has not from 2.1 on, in any form and wherever it is written; and any other
  directive on what is no GPU kernel: a helper, an `extern "ptx-func"` function or an x86 kernel.

A launch over a block that the kernel's `#[maxntid(..)]` or `#[reqntid(..)]` refuses is an error that says the directive
and the threads, as a grid's does:
``... each block has 128 threads along x, and the kernel's `.reqntid 256` takes 256 exactly``, or
``... each block has 512 threads, and the kernel's `.maxntid 256` takes 256 at most``. The driver holds `.maxntid` to
the threads of a block in all, of any shape, and `.reqntid` to the size along each of x, y and z. It lets a block of one
thread through to a kernel of `.reqntid`, and starts the kernel's own threads in it. The error is the same for PTX
written by hand, and kernite reads its directive as the driver does: a comment is as a space, whatever it says, in the
head of the kernel as in a directive; the head may be written in each way the driver takes it, with the parameters or
without; a size may be written in each way PTX writes an integer, `128`, `0x80`, `0200` or `0b10000000`, with a `U`
after it if it likes, and the error says it as a number; and of two `.maxntid`, or of two `.reqntid`, the last is the
kernel's.

A kernel is named in PTX as C++ names a function in the namespaces of its workspace, its crate and its modules, so
that a profiler tells two crates' `saxpy` apart: `_ZN7kernite6my_app3gpu5saxpyE`, which `cu++filt`, Nsight and
`cuda-gdb` show as `kernite::my_app::gpu::saxpy`. An instance of a generic kernel is named as a template's,
`kernite::my_app::gpu::block_sums<(unsigned int)1024>`, and launched as Rust calls a generic method,
`kernels.block_sums::<1024>(grid, x, sums)`; the shared memory the launch gives is named as the kernel's static,
`kernite::my_app::gpu::reverse_runs::run`, and a static of the module's as a variable of its namespace,
`kernite::my_app::gpu::COUNTS`. The workspace's manifest is the one Cargo takes for the package. kernite reads a
relative `CARGO_HOME` from the directory rustc runs in, and Cargo from the one it was run in, which may be another.
The workspace is named as the directory of its manifest is, unless the manifest names it, as kernite's does, so that
a clone keeps the names wherever it is:

```toml
[workspace.metadata.kernite]
name = "kernite"
```

`name = ""` leaves the workspace out of the names: `my_app::gpu::saxpy`. A `name` that is not a string is an error at
the module. The error names the manifest. A package with no workspace's manifest is one of its own, named as the package
is.

`PTX` is a constant, so Rust works it out as it builds the crate, and again in each crate that names it. Rust stops a
constant that takes more than 2 000 000 steps, and its `long_running_const_eval` is an error unless the crate allows it.
kernite works the PTX out in many constants, each of few steps. A constant joins a few thousand pieces, a piece being
the text between two places the module's path goes in it, or a few dozen parts, a part being what a kernel, a function
or a static adds to the module, and those constants are joined by others, in a tree. Each piece is copied whole, in
steps that do not grow with its bytes. So a module of megabytes, with the path in it a hundred thousand times, or of
many kernels, builds in a crate that allows nothing, and so does each crate that names `PTX`.

## A safe GPU kernel

A GPU kernel that is no `unsafe fn` is one kernite proves safe where it compiles it, and Rust calls its launcher as it
calls any function, with no `unsafe`. The launcher takes memory where the kernel takes a pointer: `&xs` where the kernel
takes a `*const f32`, memory it reads, and `&mut ys` where it takes a `*mut f32`, memory it writes. The memory is a
`Buffer`, managed or page-locked memory, a slice the host lends or registers for good, `cuda.lend(Vec::leak(v))` or
`cuda.register(Vec::leak(v))`, or a part of one, `xs.part(3..10)` to read and `ys.part_mut(3..10)` to write. A slice
lent or registered for less is not, as a `mem::forget` of what `lend` or `register` gave would give it back to the host
while the kernel may still write it. Rust keeps the host from touching `ys` while the launcher has it, and from lending
the same memory twice; the kernel keeps what it is lent until it is done, so that `read`, `write`, `host` and dropping
the memory wait for the kernel first. What is left is the kernel's own threads, and kernite proves that they keep to
what they are lent:

- each load and store of global memory is of whole elements, one for each of its scalars, at an address worked out from
  one of the kernel's pointers, at a multiple of the bytes it moves, and inside the memory the launcher lent for it;
  where it moves more than one of the numbers its pointer is to at once, `ld.global.v4.f32` through a `*const f32`, the
  launch keeps the memory at a multiple of the bytes it moves; a load of memory lent to be read may go through the
  non-coherent cache, `ld.global.nc.f32` of a `*const f32`, which keeps what no thread of the kernel writes;
- no two threads write one address of global memory, and none reads what another may write: each thread writes only its
  own part of the memory, and reads of memory the kernel writes only that part;
- each load and store of a block's shared memory is inside it, no two threads of a block reach one byte of it between
  the same two barriers, one writing, and every thread of the block reaches each barrier, as "A safe kernel's shared
  memory", below, says;
- every thread of a block reaches each instruction at which the threads of a warp work together, `shfl.sync` say, as
  it reaches a barrier, with every lane of its warp, as "A safe kernel's warps", below, says.

What keeps the threads apart is the thread's index among the grid's, `ctaid.x * ntid.x + tid.x`, which `global_index`
works out in [`examples/my-app`](examples/my-app/src/gpu.rs), and what keeps it inside the memory is a compare: the
threads whose index is not below `n` end, `setp.ge.u32(past, i, n); if past { ret(); }`, and kernite knows that a thread
that goes on has `i < n`, as it does after any `ret`, `exit` or `trap` under an `if`. kernite follows whole numbers: the
thread's index in its block, the block's in its grid, the sizes of both, the kernel's integers and numbers known now, by
`mov`, `add`, `sub`, `mul`, `mad`, `shl` and `cvt` from 32 bits to 64, and the addresses that `mad.wide` and `add` make
of a pointer and a number. A whole number that a thread loads, with no guard, it follows as any number not below 0,
which the compares on it alone bound: a gather may read the row at an index it loaded where a compare keeps the index
below the rows, `if e >= rows { ret(); }`, as `gather_rows` of `fixtures/safe_gpu_loops.rs` of `crates/macros` does, and
the launch then holds that the memory has the rows. What it cannot know, because the launch gives it, is left as a
condition on the launch: that the memory lent for a pointer has the elements the kernel reaches, `x.len() >= n` for
`saxpy`; that a thread's part of the memory it writes holds its bytes; that the memory lent for a pointer the kernel
moves more than one of its numbers through at once is at a multiple of the most bytes it moves; and that no number the
kernel works out wraps. The launcher checks each of them, and the grid, before the kernel runs. An error says which does
not hold, as Rust writes it, with the value of each number in it, and no kernel runs: ``cuLaunchKernel: `saxpy` is safe
on this launch only if `x.len() >= n`, so that each element it reaches of `x` is inside it, and that does not hold:
`x.len()` is 999, `n` is 1000``.

Where kernite proves an access inside, or a number not to wrap, in more than one way, by a compare and by the grid's
shape say, the launch holds it where one of them holds, and an error says each. A store at `4 * tid.x` bytes into a
`shared<[u32; 64]>`, after `if i >= n { ret(); }` of the thread's index `i`, is inside where the block has 64 threads at
most or where `n` is 64 at most, and a launch that holds neither is refused: ``cuLaunchKernel: `tile_then_store` is safe
on this launch only if `64 >= grid.threads[0]` or `64 >= n`, so that each element it reaches of its shared memory is
inside it, and that does not hold: `grid.threads[0]` is 128, `n` is 1000``. kernite keeps at most 16 ways for each bound
it looks for, the least and the most an index is, say: a launch that holds none of those is refused, though a way past
the 16th would hold, as of an element that 17 compares keep inside. A compare that keeps threads apart on every launch,
as one of a matrix's column against the row's step, is not counted among the 16: kernite finds it with 16 other compares
of the column after it.

The proof holds each factor of a number in 127 bits and a sign, and does not follow a number that needs a
bigger one: the least of `-2^126 * ntid.x - 2^126 * tid.x` over a launch is `-2^127 * ntid.x + 2^126`, so an address
made of it is an error at the address, as for any number kernite does not follow.

The kernel may jump, with `bra`, under an `if` or not, and kernite proves it along each way: a load or a store is inside
the memory where the compares on every way to it keep it, so a compare that comes after it on one way round a loop keeps
nothing. A number that a loop changes by the same step each round, `add.u32(i, i, step)`, where the loop changes no part
of `step`, kernite follows as what it is where the loop starts and the step times the rounds; one that a loop changes
otherwise, or that two ways leave different, it follows no more. So a loop may count a number up or down below what the
launch gives, as a thread's dot product of its row does, over `k` below `m`, where `x.len() >= m`, and a loop may be
inside another. A grid-stride loop, whose threads each take every `ntid.x * nctaid.x`th element from their own, writes
only its thread's own: its rounds move each thread's part by whole parts of the grid, where a step of `ntid.x` alone
would meet the threads of other blocks. A number that arithmetic works out round a loop, and that an address or a
compare reads, the compares keep from wrapping, with what the launch must hold for it, `n + ntid.x * nctaid.x <= 2^32`
for the grid-stride loop; one that they do not is an error at its instruction.

Memory is at a multiple of the bytes of one of its numbers, as Rust lays it out, and kernite takes it to be at no more.
So a kernel that loads four floats with one `ld.global.v4.f32`, `scale4` of
[`examples/my-app`](examples/my-app/src/gpu.rs), asks the launch for its `x` to be at a multiple of 16 bytes, and one
that moves two, `.v2.f32`, for 8; one that moves one number at a time asks for no more than Rust gives. A `Buffer` is at
a multiple of 256 bytes, as the CUDA guides promise of what the driver allocates. Of a `Buffer<f32>`, the floats from
the fifth on, `xs.part(4..)`, are at a multiple of 16 bytes, and those from the second, `xs.part(1..)`, 4 bytes past
one; a slice the host lends is where the host has it. An error says where the memory is, and no kernel runs:
``cuLaunchKernel: `scale4` is safe on this launch only if `x` is at a multiple of 16 bytes, so that each load and store
of `x` is at a multiple of the bytes it moves, and that does not hold: `x` is at 0x7f6e4a000004, 4 bytes past a multiple
of 16``.

A kernel over a matrix keeps its threads apart along two axes, and one over a volume along three: the thread's row is
`ctaid.y * ntid.y + tid.y` and its column `ctaid.x * ntid.x + tid.x`, each below its length by a compare, and its
element is at `row * cols + col`. kernite tells such an address as a number of one digit for each axis, as in a number
written in several bases: along each axis the threads of a block are apart as along x, and a block's step holds theirs;
and what the axes before one add stays within one step of it, which the compares keep, `col < cols` here, or the steps
themselves do, as in `row * (ntid.x * nctaid.x) + col`. So a kernel that does not compare its column with the row's
step, or compares it with another number, `col < n`, writes at an address that is not only its thread's. A loop moves a
thread's part by whole grids along one axis, and what a loop moves along an axis before the last stays within the next
one's step too. An address with no index along an axis that another address has keeps its threads along that axis to
one, which the launch holds, `` `1 >= grid.threads[1]` ``.

The grid of a safe kernel runs along x, and along y and z where an address has an index along them, `tid.y` or `ctaid.y`
say, with fewer than 2^32 threads along each, so that `ctaid.x * ntid.x + tid.x` numbers each of them apart in 32 bits.
A grid with more than one block or thread along another axis is an error before the kernel runs, ``cuLaunchKernel:
`saxpy` is safe on a grid that runs along x alone, for kernite proves that its threads reach memory apart by their index
along x: the grid has 2 blocks along y``, and so is one of 2^32 threads or more, ``cuLaunchKernel: `saxpy` numbers its
threads in 32 bits, so its grid has fewer than 4294967296 of them: the grid has 16777216 blocks of 256 threads,
4294967296 in all``. Memory of another GPU than the kernels are loaded on is an error too, ``cuLaunchKernel: the memory
is on another GPU than the kernels are loaded on``. The code of a safe kernel is that of the same kernel written with
`unsafe`: kernite adds none to the kernel, and the launcher's checks run on the host.

Lean proves sound the rules of this section, of [A safe kernel](#a-safe-kernel) and of
[A safe kernel on a grid](#a-safe-kernel-on-a-grid), in [`lean/`](lean): a kernel that meets them reaches only inside
the memory it is lent, at the alignment its accesses need, and no two of its threads reach one byte where one of them
writes it, unless a barrier of their block is between.

That kernite's own code holds a kernel to the rules, Lean checks too, on request: with `KERNITE_CERTIFY` set to a
directory, by its path from the root, each safe kernel on a grid, and each safe x86 kernel off the grid that takes a
slice, writes there the certificate of what kernite proved of it, a module of Lean in a file named after the kernel,
`saxpy-1b2c3d4e5f607182.lean`. Empty, the variable asks for none; a path that is not from the root is an error at each
safe kernel, `` `KERNITE_CERTIFY` is a path from the root, or unset, not "certs" ``, for the folder a build runs in is
not the same for each crate. The kernels of a crate write theirs as it is built, Cargo building them again when the
variable changes, and those that `x86_str` and `ptx_str` compile as they compile. `lake env lean` run in `lean/` on a
certificate checks it: that every load and store of the memory a grid's kernel is lent, and of a block's shared memory,
and every address of an x86 kernel's in a slice, stays inside it, at its alignment, and that no two threads of a grid
race. A certificate that passes has its checks hold, and the theorems of `lean/` say that a kernel whose checks hold is
safe by the rules above; one that fails names the claim that does not hold, which is a bug of kernite's. Lean runs the
checks as compiled code, by `#eval`, and what its run says is trusted as Lean's compiler and runtime are: Lean's kernel
checks no theorem of the certificate itself, and `lean/`'s check of axioms does not see the run. What the certificate
says the kernel is, its instructions and what each does, is as kernite reads it: what Lean checks is the proof, not the
reading. It does not say what kernite checks as it reads the kernel, an address of an array, of the stack or of a static
at a number known now. A kernel's listing is the same, byte for byte, whether a certificate is asked for or not, and a
certificate that cannot be written is an error at the kernel, `` cannot write the certificate of `saxpy`, as
`KERNITE_CERTIFY` asks: `` and why, which in `x86_str` and `ptx_str` is an error with no place.

What kernite cannot prove it refuses: an instruction it does not follow where it is, and else, once the kernel is all
in, the first load, store or number it cannot prove, at its instruction or operand. The error says what kernite cannot
prove there, and that a kernel that does it is an `unsafe fn`, which compiles as it always has, and whose launcher takes
pointers, `xs.ptr()`, or `Ptr::new(at)` for an address `at` that the program works out, and is `unsafe`. A kernel is an
`unsafe fn` when it:

- writes at an address that is not only its thread's, `[y + (i + 1) * 4]`, or at an index it loaded, which another
  thread may have loaded too, or reads memory the kernel may write at one that is not, so that a thread may race with
  another;
- reaches an element at an index that no compare keeps below the memory's length, as an index it loaded and compared
  with nothing, or one that a compare keeps below it only after the access, on every way to it or on one way round a
  loop, or reaches memory before it starts, `[at - 4]`;
- works out, by arithmetic in a loop or on a number it loaded, a number that an address or a compare reads and that no
  compare keeps from wrapping, `add.u32(k, k, 1)` with a loop that ends only where `k == n`;
- reaches an address that kernite cannot follow to a pointer of the kernel's, as a number is, or one worked out from a
  loaded word; one that is not a multiple of the bytes it moves from its pointer, `ld.global.v4.f32` at
  `[x + i * 16 + 4]` or at `[x + i * 8]`, where a thread's part holds fewer bytes than it moves, part of an element,
  `ld.global.u16` through a `*const u32`, or more bytes by one access than the type its pointer is to has,
  `ld.global.u64` through a `*const u32`, as the host may store each element by its atomics while the kernel runs; or
  writes through a `*const` pointer, which is memory lent to be read;
- loads or stores more than plainly, `st.volatile.global.f32`, or through the non-coherent cache memory the kernel may
  write, `ld.global.nc.f32` of a `*mut f32`, or reaches memory by a generic address, `st.f32`, which may be shared or
  local memory, or any memory but global and shared;
- reaches a byte of shared memory that another thread of its block may reach between the same two barriers, one writing,
  or at an address kernite cannot follow to a variable, or one that is not a multiple of the bytes it moves;
- names local memory, or a static of the module's, which every kernel and the host reach;
- waits at another barrier than 0, or for a count of threads, `bar.sync(1)` or `bar.sync(0, n)`, or at a barrier under
  an `if`, after a thread of its block may have ended, or on the way of a jump that compares numbers that differ between
  the threads of a block, before its ways come together again;
- orders what threads write or waits for them in another way, `membar`, `fence`, `bar.arrive`, `bar.red`;
- works on the registers of the threads of a warp together where a thread of its block may not reach it, as a barrier
  may not be, or with a mask of lanes that leaves one out, `shfl.sync` of `0xffff`; moves the rows of a matrix of
  another shape than `.m8n8` of `.b16`, or at a generic address, by `ldmatrix` or `stmatrix`; or loads, stores or
  multiplies a matrix by `wmma`;
- reaches memory that other threads reach at once, as an atomic, `atom` and `red`, or `cp.async`, does;
- reaches a texture or a surface, jumps through a table of labels, `brx.idx`, or into a loop past its first
  instruction, or calls a function, `call`, which kernite does not follow;
- is `#[cooperative]`, whose blocks wait for each other, so that kernite cannot prove that they reach memory apart.

A crate may `forbid(unsafe_code)` and have safe GPU kernels, and launch them: the Rust the macro writes for a launcher
is no `unsafe` of the crate's.

### A safe kernel's shared memory

A safe kernel may use the shared memory of its blocks, the variables it declares there, `let tile: shared<[f32; 256],
16>`, and what the launch gives, `shared<[f32]>`, by `ld.shared` and `st.shared`, plain or `.weak`, and may wait at
`bar.sync(0)` and `barrier.sync(0)`, each with `.cta` or not, and the latter with `.aligned` or not. An address of
shared memory is worked out from a variable, as `mov.u32(base, tile)` and `mad.lo.u32(at, t, 4, base)` do, or is written
with its name, `[tile + 16]`. It is a multiple of the bytes the access moves from where the variable starts, and the
variable is aligned to them. A number, and an address loaded from memory, are none that kernite follows.

Each access is inside its variable. kernite proves so by a compare, or, where the index is the thread's or the block's
alone, counted up or down, `tile[ntid.x - 1 - tid.x]`, by the least and the most it is over a block. What it cannot know
is a condition on the launch: that the variable has an element for each thread of a block, `256 >= grid.threads[0]`, or
that the launch gives the bytes for them, `grid.shared >= 4 * grid.threads[0]`. The launcher checks it as it checks a
length, and an error says what does not hold: ``cuLaunchKernel: `reverse` is safe on this launch only if `256 >=
grid.threads[0]`, so that each element it reaches of its shared memory is inside it, and that does not hold:
`grid.threads[0]` is 512``. kernite keeps the threads of a block apart in shared memory along x alone, so a kernel that
reaches it launches with one thread along y and z in each block, however many blocks the grid has along them: `` `1 >=
grid.threads[1]` ``.

A barrier splits what a block's threads do into phases: what one of them did before it, the others see after it. In one
phase, no two threads of a block may reach one byte of shared memory, one writing. So each thread may write its own
float, `st.shared.f32([mine], v)`, wait at `bar.sync(0)`, and read the float of another, `ld.shared.f32(v, [mine + 4])`,
but not without the barrier, and no two threads may write one float, as `st.shared.f32([tile], v)` by each of them
would. kernite tells the threads apart by how their addresses move from one to the next, and by the compares that hold:
the threads under `setp.lt.u32(low, t, half); if low` are those below `half`, so that each level of a tree that adds the
upper half of a block to the lower is safe. An access of one variable meets none of another. A phase holds what the
threads of a block do on every way between its barriers, so two threads that jump to different places meet where one
writes what the other reaches.

Every thread of a block reaches each barrier, and as often. So a barrier is under no `if`, and no thread may have ended
before it, by a `ret`, `exit` or `trap` under a guard that compares numbers that differ between the threads of a block,
as `if past { ret(); }` for `past`, a thread's index not below `n`. A guard that compares the block's index or numbers
of the launch's ends a block's threads together. A kernel that waits at a barrier guards its accesses with `if` instead
of ending the threads past `n`. A jump that compares numbers that differ between the threads of a block parts them until
their ways come together again, and no barrier may be on the way: a loop that a thread's index counts, `k < tid.x`, has
none inside it, and may have one after it. A loop that every thread of a block goes round as often, as one that counts
to what the launch gives, may have one inside. A loop in which a jump parts them, one way going round it again while
another leaves it and comes back from an outer loop, is not one: they then count its rounds apart. Each round's phases
run on into the next round's: what a thread does after the last barrier of a round and before the first of the next is
one phase, so a round that writes and then reads what another thread wrote ends with a barrier too. A read of shared
memory and a write that may meet it across a round, with no barrier between, are refused, and so is a write at an
address that a loop moves, `tile[4 * t + k]`, which kernite does not tell apart from another thread's.

This one reverses each block's floats of `x` into `y`, as many as the launch gives threads, with no `unsafe`:

```rust
pub extern "ptx-kernel" fn reverse(x: *const f32, y: *mut f32, n: u32) {
    let tile: shared<[f32; 256], 16>;
    let (i, t, s, mine, j, base): (u32, u32, u32, u32, u32, u32);
    global_index(i);
    mov.u32(t, tid.x);
    mov.u32(s, ntid.x);
    let (at_x, at_y): (u64, u64);
    mad.wide.u32(at_x, i, 4, x);
    mad.wide.u32(at_y, i, 4, y);
    let inside: pred;
    setp.lt.u32(inside, i, n);
    let v: f32;
    mov.f32(v, 0.0);
    if inside {
        ld.global.f32(v, [at_x]);
    }
    mov.u32(base, tile);
    mad.lo.u32(mine, t, 4, base);
    st.shared.f32([mine], v);
    bar.sync(0);
    sub.u32(j, s, t);
    sub.u32(j, j, 1);
    mad.lo.u32(j, j, 4, base);
    ld.shared.f32(v, [j]);
    if inside {
        st.global.f32([at_y], v);
    }
}
```

`tests/safe_gpu.rs` of `crates/kernite` holds each rule here, `fixtures/safe_shared.rs` of `crates/macros` runs this
kernel and its like through the launch's memory on the GPU, and `fixtures/safe_gpu_loops.rs` rounds of exchanges between
barriers.

### A safe kernel's warps

A safe kernel may work on the registers of the threads of a warp together: by `shfl.sync`, `vote.sync`,
`match.sync`, `redux.sync` and `elect.sync`, each with a mask of all 32 lanes, `0xffffffff`; by `mma.sync` and
`movmatrix`; and by `ldmatrix` and `stmatrix` of `.m8n8` of `.b16`, in shared memory. PTX leaves such an instruction
undefined where a thread of the warp does not run it with the rest, so kernite proves of each what it proves of a
barrier: no guard is on it, no thread of its block may have ended before it, and it is on no way of a jump that parts
the threads of a block. So every thread of the block reaches it, and as often, and so every thread of its warp does.
The launch gives each block whole warps, a multiple of 32 threads, so that each lane has its thread, and one that does
not is refused: ``cuLaunchKernel: `warp_sums` works on the registers of the threads of a warp together, every one of
its 32, so each block of its grid has whole warps, a multiple of 32 threads: `grid.threads` is [48, 1, 1]``.

A thread whose index is past `n` keeps working with its warp, and stores nothing: `warp_sums` of
`fixtures/safe_gpu_loops.rs` of `crates/macros` adds the floats of each warp by shuffles, a thread past `n` adding 0,
and those below `n` store the sum under `if inside`. `ldmatrix` and `stmatrix` move the rows of a matrix between shared
memory and the registers of a warp, 16 bytes of a row at the address each thread gives, and kernite holds each row as
its thread's own load or store of shared memory, as "A safe kernel's shared memory" says. `.x1` and `.x2` take the rows
of 8 and 16 threads alone, but the address each other thread gives is held inside the variable too.

Lean proves it as it proves the barriers: the certificate of such a kernel lists where these instructions are, and
Lean checks that no block's threads part at one and that the launch gives whole warps, and proves that the barriers
that `Phases.lean` builds stand with them among the places they wait at, so that two threads of a block that end pass
the same of them, in turn.

## What a GPU kernel's memory moves

Memory serves the threads of a warp in sectors of 32 bytes, each moved whole. A warp whose threads each use 4 bytes of a
sector of their own moves 8 times the bytes it uses. The listing of a GPU kernel says what its global memory moves, in
comments before the kernel, so that a change that makes a kernel move more shows in review, as a spill does. It says it
for each load, store, atomic and copy of global memory, `ld`, `ldu`, `st`, `atom`, `red` and `cp.async`, of every
kernel, `unsafe` or not, and for each load and store of shared memory, as [Shared memory's banks](#shared-memorys-banks)
says. A kernel with neither has no report, and nor has a function it calls. A call that is passed an address of a
pointer of the kernel's has a line,
`x: call (%w), peek, (%at): not counted, as kernite does not follow a function a kernel calls`, and leaves that pointer
not told how many times a byte of it is read, whether the function loads from it or gives it back for a load to use. For
`saxpy` of [`examples/my-app`](examples/my-app/src/gpu.rs):

```
// A warp of 32 threads moves, in sectors of 32 bytes:
//   x: ld.global.f32 %xi, [%at_x]: 4 sectors for 128 bytes, all used
//   y: ld.global.f32 %yi, [%at_y]: 4 sectors for 128 bytes, all used
//   y: st.global.f32 [%at_y], %yi: 4 sectors for 128 bytes, all used
//   x: each byte is read at most once
//   y: each byte is read at most once
```

The line of an access begins with the pointer the access is of, as the kernel names it, `x: `, where kernite knows the
one: an access it does not count too, whose address is worked out from that pointer, round a loop too, and a call passed
the addresses of one pointer. It begins with the instruction where kernite knows no pointer of the access, or its
address is worked out from more than one, or a call is passed those of more than one. Then it says how many sectors the
warp reaches, how many bytes its threads use of them, each once though two threads reach it, and how much of the sectors
that is, in a word where one says it: `all`, `half`, `a quarter`, `an eighth`, `a sixteenth`, `a thirty-second`, or a
number of one, `11 sixteenths`. A thread that loads the first float of 8, `[x + i * 32]`, makes it
`32 sectors for 128 bytes, an eighth used`, and a warp that starts 4 bytes past a sector, `[x + i * 4 + 4]`, moves 5
sectors where 4 would do. The line of a pointer says how many times at most the launch reads a byte of it, `once`,
`twice` or `3 times`, and by whom where each thread alone does not: `by every block`, where the blocks read the same
bytes, `by every thread of a block`, `by every thread`. Not a byte of the code of the kernel changes: the report is
comments.

In a loop, a line says what the warp moves each time round the innermost loop its access is in, and how far on the
address moves then, as an x86 kernel's line does: `4 on`, `32 back`, `` `4 * n` bytes on `` where a register holds a
step the launch gives, or `the same each time round`. For each loop around that one it says how far the address moves
each time round it, `128 on round the loop around it`, and an access that a jump may skip moves its sectors
`some times round`:

```
//   x: ld.global.f32 %v, [%at]: 32 sectors for 128 bytes each time round, 4 on, an eighth used
//   x: ld.global.f32 %v, [%at]: 4 sectors for 128 bytes each time round, `4 * n` bytes on, all used
```

Where a warp starts in a sector may be another each time round, as `[x + (j + tid.x) * 4]` has it, which moves 4 bytes
on each time round: then the line gives the fewest sectors and the most,
`4 to 5 sectors for 128 bytes each time round, 4 on`, and says nothing of how much of them is used. The threads of a
warp are taken to be in the same round of each loop. kernite follows a loop as it follows an x86 kernel's, by the same
code: a number grows by one step each time round where each time round adds the same to it, by the instructions that
kernite follows outside a loop. Where it does not follow an address round a loop, the line says why: a number that does
not change by one step each time round, as one that is doubled; one that depends on the way a thread came; one that goes
on from where a loop left off, inside that loop or before the access; one loaded in the loop, which may be another each
time round; or a step from one thread to the next that changes each time round, as `j * tid.x` has it. A number already
not followed as it comes into a loop, which the loop only adds to, as `t >> 1` that grows by 4 each time round, says why
it was not. A kernel with a loop that a jump enters in its middle has one line only:
`kernite does not follow a loop that a jump enters in its middle: what its memory moves is not counted`. A load that no
way through the kernel comes to has no line. A `ret` under an `if` is no jump.

What the report counts is what kernite takes as given of a launch:

- A warp is 32 threads of consecutive `tid.x`, which run an access together. A block's threads are whole warps. A
  thread that a guard may stop is counted as if it ran the access, and so is one that has left a loop its warp goes
  round, and a copy as if it read all it copies, though its fourth operand may have it read fewer.
- A warp starts at a multiple of 32 bytes from its pointer where kernite knows no better, and it knows no better of the
  pointer, of `ntid.x`, of a number the launch gives, as `n` in `[x + (i + n) * 4]`, or of one loaded at one address, as
  below. It knows the bytes the kernel adds, `+ 4`. A warp whose start moves from one block to the next by bytes that
  are no multiple of 32, `[x + (ctaid.x + tid.x) * 4]`, is not counted, and says so.
- The threads of a warp that load at one address, which `tid.x` is no part of, load together, and so see the same
  number: `ld.global.s32(sl, [slots + ctaid.x * 4])`, after which the warp's floats at `[bank + sl * size + i * 4]` are
  `4 sectors for 128 bytes, all used`, as at a pointer. So it is with what `ld` or `ldu` loads from global, shared or
  constant memory, or at a generic address of a pointer's. What a thread loads at an address of its own, of local
  memory, or under a guard is its own. A number worked out from one loaded at one address is taken not to wrap, and so
  the signed instructions on it are followed as the unsigned, `cvt.s64.s32` and `mul.wide.s32`. No launch is told such a
  number, so no kernel with no `unsafe` reaches memory at an address that holds one. Two blocks, or two warps, may load
  one number or two, so a pointer whose loads' addresses hold one is not told how many times a byte of it is read. Tests
  of `crates/kernite/tests/traffic.rs` and `safe_gpu.rs` hold each of these.
- Sectors are as NVIDIA's CUDA C++ Best Practices Guide says memory serves a warp, and as Nsight Compute counts them,
  which PTX's ISA does not say. A test of `examples/my-app` runs kernels of the shapes of access that the listing counts
  under `ncu`, where `ncu` and a GPU are here, and holds `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` and its `_st`,
  `_atom` and `_red` to what the listing says, times the warps and, in a loop, the times round, and the requests, one
  for an instruction a warp runs, to the instructions. The GPU counts `ldu` and `cp.async` as loads. Stores, atomics and
  reductions are exact. A load is as many or fewer, by a sector for each warp at most, where the last sector of a warp's
  load is the first of the next warp's, and the GPU counts it once.
- Each pointer is to memory of its own, which no other pointer of the launch is to, and which the kernel reaches by no
  other address: one it loads from memory, or a number. A load at such an address is counted of no pointer, though it
  may reach the memory of one. A test of `crates/kernite/tests/traffic.rs` holds it, with a pointer, an address loaded
  from memory and a number, and the line each is told.
- A number the kernel works out does not wrap: `ctaid.x * ntid.x + tid.x` is less than 2^32, as kernite checks at the
  launch of a kernel it proves safe. One that wraps on every launch, `i - 1` where `i` may be 0, is not followed, in the
  first round of a loop as outside one; the rounds after are taken not to wrap. A test of the same file holds it, with
  `i + n`, `i - 1` and a number that counts down round a loop.

Where kernite does not follow an access to a pointer and a step of the thread's index, it does not count it, and says
why in its line, `not counted, as its address comes from what each thread loads from memory`, of a gather. The address
is not followed where it comes from what each thread loads from memory; where it is a pointer that is loaded, or one
worked out from a number loaded at one address by an instruction kernite does not work out, which the line calls
`a value loaded from memory`; where it comes from what a function returns, from an instruction under a guard, from
`tid.y` or from another instruction kernite does not work out; where it is a number, or a product of the thread's index
and the block's; where its step from one thread to the next is a number the launch gives, or one loaded from memory; and
where it is a generic address, which may be shared or local memory as well as global, or in memory the module declares.
The loads and stores of `wmma` are not counted yet: its line says
``not counted, as kernite does not count what `wmma.load` moves yet``. A pointer that a load is not counted of, or a
call is passed, is not told how many times a byte of it is read, and says so, as does one whose loads step differently,
whose loads start apart by a number the launch gives, whose loads' addresses hold a number loaded from memory, or
whose blocks may read the same bytes. Nor is a pointer with a load in a loop,
`a load of it is in a loop, and kernite does not know how many times a thread goes round it`; one whose loads a jump may
skip, in no loop, is told as if each ran. What reaches global memory and has no line: `prefetch`, `prefetchu`,
`applypriority` and `discard`, which move no value, and `tex`, `tld4`, `suld`, `sust` and `sured`, which reach it by a
handle that is no pointer of the kernel's. What reaches local or constant memory has no line either.

A program holds a kernel to what the report says of a pointer by a test of its own, which reads the module's `PTX`.
kernite has no item for it, as this function is all it takes, for a kernel with no generic parameter:

```rust
/// Why the report of `kernel`, in the module's `ptx`, does not say that each access of `pointer` uses all it moves,
/// and that no byte of it is read twice.
fn once(ptx: &str, kernel: &str, pointer: &str) -> Result<(), String> {
    // A kernel's `.entry` is named `_ZN`, then each part of its path as its length and its name, and then `E`: its own
    // name is the last part.
    fn named(line: &str) -> Option<&str> {
        let mut rest = line.strip_prefix(".visible .entry _ZN")?;
        let mut name = "";
        while let Some(digits) = rest.find(|c: char| !c.is_ascii_digit()).filter(|&n| n > 0) {
            let (length, after) = rest.split_at(digits);
            (name, rest) = after.split_at_checked(length.parse().ok()?)?;
        }
        rest.starts_with("E(").then_some(name)
    }
    // The report is the comments before the `.entry`.
    let lines: Vec<&str> = ptx.lines().collect();
    let at = lines.iter().position(|line| named(line) == Some(kernel)).ok_or("there is no such kernel")?;
    let report: Vec<&str> = lines.iter().take(at).rev().take_while(|line| line.starts_with("//")).copied().collect();
    let of = format!("//   {pointer}: ");
    let mut said = report.iter().rev().filter_map(|line| line.strip_prefix(&of)).peekable();
    said.peek().ok_or_else(|| format!("the report says nothing of `{pointer}`"))?;
    let more = said.find(|says| !says.ends_with(", all used") && *says != "each byte is read at most once");
    more.map_or(Ok(()), |says| Err(says.to_string()))
}
```

`once(held::PTX, "whole", "q")` is `Ok` where each access of `q` uses all it moves and no byte of `q` is read twice, and
otherwise says what the report does: `ld.global.f32 %v, [%from]: 32 sectors for 128 bytes, an eighth used`, say, or
`each byte is read at most twice`, or ``the report says nothing of `q` ``, of a pointer the kernel does not reach. It
holds what the report counts, and takes as given what the report does: an access of no pointer kernite knows is not one
of `q`'s. A test of `examples/my-app` holds kernels of one module with it: one that reads `q` once and whole; ones that
use an eighth of what they move, read a byte twice, load at an index they loaded, and load in a loop; one that reads
`q` once and `s` twice; and `x5whole`, whose `.entry` ends as `whole`'s does.

### Shared memory's banks

Shared memory is in 32 banks, a word of 4 bytes to a bank in turn, and what a warp's threads reach it serves in passes,
each of one word of each bank at most, however many threads reach that word. Threads whose words are in one bank wait
for each other: a tile of 32 by 32 floats read down a column, `tile[tid.x * 32 + j]`, passes 32 times, and a tile
padded to 33, `tile[tid.x * 33 + j]`, once. The listing says it for each load and store of shared memory, `ld`, `st`
and `ldmatrix`, of every kernel, after what its global memory moves:

```
// A warp of 32 threads reaches shared memory, in 32 banks of 4 bytes:
//   ld.shared.f32 %v, [%a]: 32 times through the banks, 31 bank conflicts
//   st.shared.f32 [%b], %v: once through the banks
```

A line begins with its instruction, as shared memory is no pointer of the kernel's. It says how many times the warp's
access passes through the banks and, where there are any, its bank conflicts; in a loop, each time round, and how far
the address moves then, `32 times through the banks each time round, 4 on, 31 bank conflicts`. 16 bytes a thread, side
by side, pass 4 times, and 8 bytes twice, with no conflict. The counts are those of an RTX 3050, `sm_86`, as Nsight
Compute counts them; PTX's ISA says nothing of banks, and another GPU may count otherwise. There:

- An access of 4 bytes a thread or fewer is served whole. One of 8 bytes is served as two halves of the warp, lanes 0
  to 15 and 16 to 31, and one of 16 bytes as four quarters, each by itself: a store of the same 8 bytes by every thread
  passes twice. A load serves two such parts, next to each other, as one where each of them passes twice at most: every
  thread's load of the same 8 bytes passes once.
- `ldmatrix` serves each matrix it loads by itself, the 8 threads of its rows.
- The bank conflicts are the passes of each part served by itself past the fewest that its words need, a pass for each
  32 of them.

kernite counts an access whose address is a step of the thread's index, in bytes, from a start that is the same for
each thread: `tile` and what a thread works out from it, as `mad.lo.u32(a, tid, 128, a)`, or an address that is a
number. A warp is 32 threads of consecutive `tid.x`, which all run the access, a thread that a guard may stop among
them. Where a warp starts changes nothing of an access of 4 bytes a thread or more, nor of `ldmatrix`, which are
aligned to their bytes; one of 1 or 2 bytes is counted where it passes as often wherever in a word the warp starts, and
else says so. Where kernite does not count an access, it says why in its line, as for global memory: its address comes
from what it does not follow, its step from one thread to the next is a number the launch gives, or `ldmatrix` takes a
generic address. A load or a store at a generic address has its line with global memory. Atomics and reductions of
shared memory, `atom` and `red`, and what `cp.async` copies into it, have no line.

A test of `examples/my-app` runs kernels of the shapes of access that the listing counts under `ncu`, where `ncu` and
a GPU are here, and holds `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` and `_st.sum`, and
`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` and `_st.sum`, to what the listing says, times the warps:
exactly.

## A GPU kernel's lines

The PTX of a module of GPU kernels names the line of the kernel's Rust that each instruction comes from, so that Compute
Sanitizer names the line of a bad access and Nsight Compute shows each line's cost beside its SASS. A `.file` names each
file the kernels are written in, one unless a macro of another file writes part of one, by the path that `file!()` gives
there: from the workspace's root, and as `--remap-path-prefix` remaps it, with each `"`, and each character that is not
printable ASCII, written `?`, as `ptxas` takes no other in a name. Before each instruction whose file, line or column is
not that of the one before, `.loc FILE LINE COLUMN` says where it is written: at the last word of its name, where
kernite's errors point, as `f32` of `ld.global.f32`; a guarded one at its own, not at its `if`; a helper's at the
helper's lines; and the loads of the parameters and the last `ret` at the kernel's name.

`ptxas` writes the same code with them as without. `kernite-cuda` asks the driver's compiler to keep them, by
`CU_JIT_GENERATE_LINE_INFO`: unasked, it drops them from a module of `.version 3.0`. Compute Sanitizer's memcheck then
says `in lib.rs:12` after the instruction of a bad access, and `ncu --page source --print-source cuda,sass` shows each
line of Rust with its SASS, where it runs in the folder the paths start from. `ptx_str` and `x86_str`, whose text is of
no file, write no lines, and an x86 kernel's listing names none.

## A graph of calls

A program of kernels on two sockets and a GPU has each wait for what it needs of the others, and for nothing else.
`kernite-graph` has it say so as a graph of calls. Each call is made at a place, the threads of some CPUs or a stream of
a GPU, and says what memory it reads and writes; which call waits for which follows. One graph has any kernels, and the
copies between them. For `fill` and `sum`, which are x86 kernels, and `times`, a GPU's, of [its
README](crates/graph/README.md):

```rust
let mut g = Graph::new();
let (cpu0, cpu1) = (g.cpu(Cpu::on(&[0, 1, 2, 3])?), g.cpu(Cpu::on(&[4, 5, 6, 7])?));
let gpu0 = g.queue(Gpu::new(&cuda));
let (mut x, mut y, mut a) = (g.memory(&mut x)?, g.memory(&mut y)?, g.memory(&mut a)?);
let mut sums = g.memory(vec![0; 2])?;
calls! { &mut g =>
    cpu0: cpu::fill(&mut x[..500], 1);
    cpu1: cpu::fill(&mut x[500..], 2);
    gpu0: cuda.copy(&mut a, &x);
    gpu0: kernels.times(Grid::new(4, 256), 3, &mut a, 1000);
    gpu0: cuda.copy(&mut y, &a);
    cpu0: sums[0] = cpu::sum(&y[..500]);
    cpu1: sums[1] = cpu::sum(&y[500..]);
}
g.run()?;
```

The two fills run at once. The first copy waits for both. The kernel waits for that copy, and the second copy for the
kernel, on the GPU, with no thread waiting. The two sums wait for the second copy, and run at once.

A call waits for each call before it that writes what it reads or writes, or reads what it writes, and for the calls
before it at its own place. It waits for no other. So the calls leave what they leave made one after another, in the
order they are written, and calls at two places run at once where they only read what they share, or reach parts of it
that do not overlap. The tests draw graphs at random, and hold each to its calls made one after another.

A graph is a value: `Graph::new()` has no calls, and places and memory join it. It has them to itself until it is
dropped, those that it is given, `g.cpu(cpu0)`, and those that it is lent, `g.cpu(&mut cpu0)`, which are free again
then. A graph that is lent nothing, and whose calls have borrowed nothing, is a `Graph<'static>`, which a struct has
beside its places and its memory. A place and memory are of their graph alone. Where a call is written at another
graph's place, or of another's memory, each run of the graph it was written to is an error that says so, and makes no
call: `the call at src/main.rs:20:9: the memory is another graph's`. A graph stays on its thread, and a place's grid is
one of `'static`, which a call has beside its memory.

`Cpu::on(&[0, 1, 2, 3])` is a place on these CPUs. The calls there are made one at a time, on a thread of the place's
own on the first of them, which ends when the place is dropped. `cpu0.grid(blocks, threads)` is such a grid with a
thread of its own on each of them, for a call to launch a kernel on,
`cpu0: unsafe { kernels::normalize(cpu0.grid(1, 4), &raw mut x, &raw mut sums, n) }`: the place's thread is the grid's
first, and the others are kept for it. Threads of the place that wait spin for 200 microseconds, and then sleep;
`Cpu::on(..)?.spin(time)` says another time. A launch on another grid moves the place's thread, as a launch moves the
thread that makes it, until the next one on the place's. What a launch on the grid refuses of its CPUs, `Cpu::on` does:
a CPU that the thread may not run on, one given twice, and none.

`Gpu::new(&cuda)` is a place on the null stream of a GPU, and `unsafe { Gpu::stream(&cuda)? }` is one on a stream of its
own, whose work runs beside that of other such streams, a copy each way beside kernels. The calls there are made in
order, on the thread that runs the graph. One gives the stream work, launches, copies and zeros, and has ended once the
GPU has done it. A call that waits for one at another stream of its own GPU is made before that has ended, and the GPU
does the waiting. A call at a CPU that waits for one at a GPU begins once the thread that runs the graph has seen that
it ended. A GPU wakes no thread, so that thread asks it again and again, and needs a CPU that no place has, the other
hyperthread of a place's core say. A launch of nothing on a grid of that CPU moves it there. `Gpu::stream` is `unsafe`,
as the graph does not see what a call reaches besides the graph's memory, a buffer in a `RefCell` that calls at two
streams borrow, say. `Queue` is what the queue of another device implements to be a place, of a graph that
`Graph::default()` gives.

`g.memory(x)` makes memory of what `x` dereferences to: a slice, of a `Vec` or lent as `&mut x[..]`, a `Buffer`,
`Unified` memory of `'static`, which a GPU and the host both reach, and `Common` memory, each in a `Box` or lent. Common
memory is of one type with a GPU and without, so that a graph is written once for both: `Common::new(Some(&cuda), n)?`
is page-locked memory, and `Common::new(None, n)?` the host's alone. A call at a CPU is lent slices, unified and common
memory, as slices, whose elements are `Send` and `Sync`. A call at a GPU is lent buffers, unified and common memory, as
the `Part`s of them that launchers and copies take, and slices, as they are when the call is made. Memory of another GPU
than the call is at is an error of the call, `the memory is on another GPU than the call is at`, and so is common memory
that no GPU reaches, `the memory is the host's alone`. Between two runs, `x.host(&g)?` is the host's slice of memory
that it reaches, and `x.host_mut(&g)?` one to write. Another graph's memory is an error: `the memory is another
graph's`. What no call writes need not be the graph's: a call has a reference to it.

`calls!` takes a call as a function's is written, after its place. `&x` lends it memory to read, and `&mut x` memory to
write: all of it, or the part that the brackets at its end say, `&x[..500]`, so `&mut layers[0][..]` is all of the
memory `layers[0]`. `&raw const x` and `&raw mut x[500..]` give it the address, for a kernel that is an `unsafe fn`, in
an `unsafe { .. }`. Any other argument is a value, worked out once, when the call is written, and copied for each run,
so its type is `Copy`. What a method is called on is borrowed when the call is written. A call returns nothing, or a
`Result<(), E>`, or a value that goes to an element of memory, `sums[0] = cpu::sum(&y[..500])`. Any function is called
so: `disk: file.read_exact_at(&mut x[..n], 0)` reads a file, beside the kernels where `disk` is a place of its own. The
graph, the places and the memory are any expressions. Rust checks a call as it checks a function's: it refuses one that
is lent one memory twice and writes it, `cpu0: copy(&x[..10], &mut x[10..])`, and says what is wrong at the tokens that
are. A part that ends past the end of its memory, or before it starts, is an error of the call when it is made: `a part
from element 500 up to 1001 of memory of 1000 elements`. A call that does more than call one function is written by
hand, as `calls!` writes it: `cpu0.call(&mut g, (x.part(..), y.part_mut(..)), |(x, y)| ..)`, with a tuple of tuples
where it has more than 12 parts. A crate that uses `calls!` needs a dependency named `kernite-graph`, not renamed in
`Cargo.toml`. kernite says so at each `calls!` when it has none.

`g.run()` makes the calls written so far, and returns once the last has ended. A graph is run as often as it is asked:
each run begins with the first call, and finds what the run before it left, and what the host wrote between the two. A
call that returns an error ends the run: no call begins after that, those that have begun run to their end, and the
run's error says where the call is written, `the call at src/main.rs:20:9: ..`. A call that panics ends it as well, and
the panic goes on in the thread that runs the graph. After either, the graph can be run again.

`g.clear()` drops the calls written so far. The places and the memory stay the graph's, and the memory is as the calls
have left it, for others to be written: those that load what the graph works on, each at the place that it is near, are
run once, and then come those that work on it.

`g.run_timed()` makes the calls as `g.run()` does, and gives a `Timing` for each, those of the calls that began first
first: where it is written, the name of the function that it is of, the number of its place, 0 for the first that joined
the graph, and when it began and ended, since the run began. `calls!` names a call, and one that is written by hand is
named by its place, `cpu0.named("sort").call(..)`, or not at all. A call at a GPU began when it was made, though the GPU
may begin its work later, and had ended when the thread that runs the graph saw that its work had. So the GPU marks the
end of each, where in `g.run()` it marks the end of those that another waits for.

On two Xeon E5-2680 v4 and a GTX 1050, as the median of 2000 runs, the middle of three measurements, a run of one call
at a CPU takes 0.6 microseconds, and one of 100 there 1.2. In a chain of calls at CPUs of the two sockets by turns, a
call takes 0.3 microseconds. A run of one launch at a GPU takes 5.2 microseconds, where the launch and `cuda.sync()`
take 5.1 by hand, and one of 100 takes 196, where they take 191. In a chain of launches of a kernel that does nothing
and calls at a CPU by turns, a call takes 1.8 microseconds, and in one of launches on two streams 2.3. To write a call
takes 0.6.

## A graph's engine

A program that has a machine to itself, a model's engine say, has a place of its graph on each socket, with a thread on
each core, and memory near each, as a core reads that of its own socket twice as fast as the other's.
`kernite-graph-engine` finds the sockets, makes the places, takes the memory, and adds up what the calls take:

```rust
let mut e = Engine::on(nodes::<2>()?, SPIN)?;
let mut x = e.near(|node| node.zeros::<f32>(1 << 20))?;
let [cpu0, cpu1] = e.cpus;
calls! { &mut e.graph =>
    cpu0: scale(cpu0, &mut x[0][..]);
    cpu1: scale(cpu1, &mut x[1][..]);
}
e.run()?;
```

`nodes::<2>()` is the machine as two nodes: its first two NUMA nodes, of those that have a CPU which the thread may run
on, or, where it has one, that in two parts, with as many cores as each other or one more. It is an error where a part
would have no core. A node has its number, its cores, each the CPUs of one, its hyperthreads, and the memory near them.
Where the system does not say which CPUs are of which node, they are of node 0, and where it does not say which are of
one core, each is a core. A program that wants fewer threads cuts the list of cores, `node.cores.truncate(8)`. One that
has a GPU takes a CPU of a node's for the thread that runs the graph, which is busy asking the GPU whether work of it
has ended: `node.spare()` is the other hyperthread of the last core, or that core, which the node then has no more.

`Engine::on(nodes, spin)` has a graph, `e.graph`, and a place of it on each node, `e.cpus`, with a thread on the first
CPU of each core, which waits spinning for `spin`. What else the graph has joins it as it joins any: memory, and a GPU,
`e.graph.queue(Gpu::new(&cuda))`.

`node.zeros::<f32>(n)`, `node.filled(n, value)` and `node.copied(&from)` take memory on a node, of elements of any type
that is `Copy`, and of numbers where they are zero. Each page of it is on the node, whichever thread writes it first,
and is one of 2 MiB, where the system has nodes and such pages. What is taken is a `Near`, a slice as a `Vec` is, and
memory of a graph's, by `g.memory(near)`: `e.near(|node| ..)` is memory of the engine's graph that is taken so on each
node. Two of them are a page apart or more, so that a CPU which reads one to its end fetches none of the next, and begin
at offsets in a page that differ, so that a CPU takes no read of one for a read of what it has just written of another,
which it tells first by the low 12 bits of their addresses.

A program asks the system for 256 MiB of a node at a time, or for more where one needs more, and has it as it writes it,
a page at a time. Memory of a node is of that node alone: where the node has no page left, the system ends the program.
So asking for more than the node has left is an error, where the system says: `3221250048 bytes on node 1, which has
1073741824 left`. A program that takes much, and writes it later, adds it up first, and holds it to what
`node.available()` says that the node can still give. The memory is the system's again once each `Near` of it is
dropped, and the node is, or was given other memory since.

`e.run()` runs the graph, and adds what its calls took to `e.profile`, if there is one: for each name of a call's, at
each place, how many calls there were, how long the place waited to begin each, from the end of the one before, and how
long they ran. Of calls at a GPU, which begin before those before them have ended, each runs from then on. Displayed, a
profile is a table of milliseconds a run, the names first whose calls took a place the longest.

## Examples

[`examples/my-app`](examples/my-app/src/main.rs) uses kernite as a crate outside it would: for the CPU `sum8`, a safe
function of an array, `dot` for one accumulator, for four and for sixteen, two of which spill, `count_bytes`, by tables
in its stack memory, `sum16`, a safe one too, which calls `sum8` for each half, `gcds`, a safe function of three slices,
which calls Stein's `gcd`, a safe function of two numbers, which calls itself, `histogram`, which counts in the module's
memory from call to call, `weigh`, by weights in its constant memory, `saxpy` and `stride_saxpy`, safe ones on the
threads of a grid, and `normalize` and `diffuse` on them, which compute what the GPU's do, bit for bit; and for the GPU
`saxpy`, a safe kernel, launched with no `unsafe`, `block_sums` for blocks of 256 threads and of 1024 and `reverse_runs`
in shared memory, `scale_f16`, written in place, a safe one too, `gcds`, which calls `gcd`, an `extern "ptx-func"`
function that calls itself, `histogram`, which counts in the module's global memory from launch to launch, and `weigh`,
by weights in its constant memory, with safe functions over them; and `matmul` on the tensor cores, by `cp.async`,
`ldmatrix` and `mma`, in a module of its own, since it needs an Ampere GPU, `sm_80`; and in another, for Pascal's,
`sm_60`, `normalize`, whose threads keep their floats in registers while the grid waits for every block's sum, and
`diffuse`, which takes any number of steps in one launch, the grid waiting between them; and in a fourth, for `sm_70`,
`ask`, whose jobs the CPU answers while it runs. One of its functions calls `gcds` at two places of the CPU and on the
GPU at once, as a graph, with the copies to the GPU and back. Its GPU modules are in files of their own, `gpu.rs`,
`ampere.rs`, `pascal.rs` and `hand_off.rs`, which `main.rs` takes by `include!`, so that each keeps its path and its PTX
names the lines of its own file. Its tests hold each kernel to a scalar reference that does the same float operations in
the same order, bit for bit, or the tensor cores, which add in an order of their own, to products of integers, exact in
any order; and its listings to [`snapshots/`](examples/my-app/snapshots/).

```
cargo run -p my-app
KERNITE_BLESS=1 cargo test -p my-app   # rewrites the snapshots after a deliberate change, for review
```

[`examples/microgpt`](examples/microgpt/src/main.rs) is Karpathy's
[microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95): a GPT of one layer that learns from
32,033 names to make up new ones. It runs on 25 kernels in x86 for the CPU, or on 25 in PTX for the GPU, and on a
plain Rust reference that does the same float operations in the same order; all three read the model's sizes and
`exp`'s constants from one module of consts. Its tests hold the three to each other bit for bit, one operation at a
time.

Its weights come from the same Mersenne Twister draws as Python's, and it trains on the same names in the same
order, so it prints what microgpt.py prints: the same twenty names, and the same loss at 998 of its 1000 steps. At
the other two the fourth decimal differs by one, where `f32` rounds differently from Python's `f64`. The tests hold
it to what Python drew and printed, in [`fixtures/`](examples/microgpt/fixtures/). It downloads the names on its
first run, as microgpt.py does.

```
cargo run --release -p microgpt              # the x86 kernels
cargo run --release -p microgpt -- gpu       # the PTX kernels, on the GPU
cargo run --release -p microgpt -- reference # plain Rust
```

[`examples/matmul`](examples/matmul/src/main.rs) multiplies matrices, `c = a b` into `f32`: `sgemm` in x86 on the
CPU's threads, `sgemm` in PTX on the GPU's cores, and `hgemm` from `f16`, for the tensor cores of an Ampere GPU,
`sm_80`, with an `n` and a `k` that are multiples of 8. Its tests hold each kernel to a scalar reference, bit for bit,
or `hgemm` to products of integers, exact in any order; and its listings to
[`snapshots/`](examples/matmul/snapshots/). It times them, in GFLOPS:

```
cargo run --release -p matmul -- cpu             # the x86 kernel, on 1, 6 and 12 threads, those the machine runs
cargo run --release -p matmul -- gpu 1024 4096   # the PTX kernels, on the GPU, at these sizes
```

## Layers

Each crate depends only on the layers inside it. `crates/kernite/tests/architecture.rs` checks this rule.

| layer | crate | what it knows |
|---|---|---|
| entities | `kernite-core` | programs over variables and over registers |
| language | `kernite-lang` | kernels in Rust's syntax: parsing, evaluation, the `Target` port |
| entity service | `kernite-compile` | the allocator: liveness, register allocation, spilling, the frame's layout; which items every path of a program runs; the whole numbers its variables hold, through its loops; what proves that a grid's threads keep to their memory, and the conditions it leaves on a launch; the `Machine` and `Spill` ports; tested on a toy machine |
| use cases | `kernite-build` | what kernite does with a module: ABIs, its rules, compiling each function; the ports a machine implements; depends on `kernite-lang` and `kernite-compile` |
| adapters | `kernite-x86`, `kernite-ptx` | x86-64: its instructions, SysV, Intel syntax; PTX for NVIDIA GPUs |
| composition | `kernite` | which machine and syntax each kernel compiles with |
| delivery | `kernite-macros` | kernels as functions: `#[unsafe(naked)]`, and the safe functions that call them; launchers of a grid's threads, or launchers of PTX; the calls of a graph, as `calls!` writes them |
| runtime | `kernite-launch` | what a launch of a safe kernel must hold, and the check of it; depends on no other crate |
| runtime | `kernite-cuda` | the CUDA driver: the GPUs, memory on each and how much of it is free, memory the host reaches too, even while kernels run, modules, launches, streams that launches, copies and zeroings go to, events that order and time them, graphs that record the work of a stream to launch it again, the part of a program that NVIDIA's profilers profile, copies between GPUs; `f16` and `bf16`; depends on `kernite-launch` |
| runtime | `kernite-cpu` | the threads of an x86 kernel's grid, the CPUs they run on and the parts of slices they have, and the memory of a module of x86 kernels; depends on `kernite-launch` |
| runtime | `kernite-graph` | a graph of calls: which waits for which, by the memory each reads and writes; the places they are made at, CPUs and a GPU's streams, and the `Queue` port of another device's; depends on `kernite-cuda` and `kernite-cpu` |
| runtime | `kernite-graph-engine` | a machine's NUMA nodes: their cores, a graph's places on them, memory near each; and what the graph's runs take; depends on `kernite-graph`, `kernite-cuda` and `kernite-cpu` |

## Guarantees

The output is deterministic:
- no crate depends on anything outside the workspace;
- clippy forbids hash maps and hash sets.

The Rust the macro writes needs no `allow` of a lint of Rust's but one, so a crate may `forbid` the others, `dead_code`
say, and build its kernels: Rust lints the names and the code a kernel is written with, and none that the macro adds. A
crate of kernels may not forbid two lints: Rust's `improper_ctypes_definitions` where an x86 kernel takes a slice, which
Rust says of a `sysv64` function that takes one, and which the function the macro writes for the kernel allows; and
Clippy's `too_many_arguments`, which Clippy says of a launcher of more than seven parameters, whoever wrote it, and
which each launcher allows.

Each name that the Rust the macro writes binds for itself starts with `__kernite_`, for Rust reads a binding named as a
const in scope as that const, and refuses one named as a static. So a module of kernels may have a const or a static of
any other name in scope, `grid` say.

Checking the generated kernels is for the crates that hold them: a snapshot of every listing, so that any change
to any layer that moves an instruction shows in review, and runs against scalar references, bit for bit, as in
the examples.

## Commands

```
./make.py check     # formatting, clippy, every test, and the docs
./make.py fmt       # formats every crate
./make.py sanitize  # the GPU's tests under each tool of Compute Sanitizer
./make.py publish   # publishes each crate crates.io lacks at its version, one at a time
```

`sanitize` runs what runs on the GPU under NVIDIA's Compute Sanitizer, once under each of its tools: memcheck with its
leak check, racecheck, initcheck and synccheck. It runs the tests and doctests of the crates and the examples that
launch on the GPU, and the macro fixtures', and fails on any report but those that tests make on purpose. An error of
the driver's that a test makes, memcheck lets pass for that test alone. One test of kernite-cuda's faults a kernel, and
another forgets a registration: memcheck runs each apart, with no leak check, which would report what they leave, and
the run of the first must report that kernel's fault and no other. `sanitize` says each, and why. Before them all, each
tool must report a fault that a kernel kernite compiles makes for it: a leak for memcheck, two threads' writes to a word
of shared memory with no barrier for racecheck, a read of memory never written for initcheck, and, for synccheck, a
thread at a `bar.warp.sync` whose mask leaves it out. A barrier that some threads of a block never reach is not such a
fault, and synccheck 2026.4.0.0 says nothing of it: where they end, the barrier lets the rest through, and where they
wait at a barrier of another number, the kernel waits for ever. A test that a tool cannot hold is left out of its runs,
which `sanitize` says with why: one that holds a kernel of one stream while another stream's must run, say, as a tool's
wait for one takes in both.

It needs a GPU, `systemd-run`, which holds each run to 8 GiB of memory, and Compute Sanitizer: `$COMPUTE_SANITIZER`,
`compute-sanitizer` on the path, or one in a toolkit under `/usr/local`. It takes about 35 minutes on this machine.

kernite builds with Rust 1.100 and later, as the workspace's `rust-version` says. `make.py` runs under
[uv](https://docs.astral.sh/uv/).
