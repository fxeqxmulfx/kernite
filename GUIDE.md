# kernite

Kernels written where they are called, in Rust's syntax read as instructions over variables: compiled for x86-64 to
assembly that changes only when they do, and for NVIDIA GPUs to PTX. This guide is for agents: each rule once, in the
fewest words. The errors say the rest, each where it can be mended.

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

- A kernel is a function of the signature it declares. One kernite proves safe, as [A safe kernel](#a-safe-kernel) says,
  is called with no `unsafe`; any other must be an `unsafe fn`. An x86 kernel's body is an `#[unsafe(naked)]` function
  in Intel syntax, and `kernels::LISTINGS` holds each listing, by name, for snapshots.
- What is not an instruction is worked out while the kernel compiles, "known now": `for` unrolls, `if` on a `bool`
  chooses, a function without an ABI is a helper, inlined where it is called and nowhere else, so `#[inline]` in any
  form is refused. `<const N: usize>` makes a kernel generic: it is compiled for each value `#[instances(1, 4)]` lists,
  and called as a generic function, `kernels::dot::<4>(x, y, n)`; a value it does not list fails to build.
  [`kernite-lang`](crates/lang/src/lib.rs) describes the language.
- A parameter named `_` is given and not read; the next is read where the ABI puts it. `mut` before a parameter means
  nothing. Each parameter and compile-time argument has a name of its own.
- Limits: a value known now holds 1048576 elements at most, however its arrays nest, and a range as many; a kernel
  declares 65536 variables at most; working out a function takes 4194304 steps at most, each turn, instruction, call,
  label, note, number of a range and element made or copied being one; nesting is 64 levels at most, of brackets, types,
  expressions and each of their operators, `else if`s, consts that name consts, arrays, and the blocks, `for`s and `if`s
  that hold them, along the helpers that call one another.
- An integer known now is from -2^63 to 2^64 - 1 if it has no type, `200`, and in its type's range if it has one,
  `200u8`. Arithmetic past the range is an error at the operator, never a wrap; it is worked in 128 bits. A shift of an
  integer with a type drops the bits that leave it, as Rust's, and `!` too; a shift is by 0 to its bits - 1.

### Types

- A type in a kernel's signature means what it means in any function of the module, `super::W` or `self::W`, and may
  name a compile-time argument alone, `N` or `{ N }`. Rust says each error and lint of a type once, at the type, as of
  any function, a kernel of instances or of a grid alike.
- A kernel takes pointers to sized types, each one register; `u8` to `u64`, `i8` to `i64`, `usize`, `isize`, `bool`,
  `f32` and `f64`, and on a GPU `f16` and `bf16`; and in a safe x86 kernel, arrays by reference and slices. It gives
  back one of those, or nothing. A pointer to a type with no size is an error: take the address and the length. A
  generic type, `<T>`, and `impl` are errors. Any other type is kernite's error at the type.
- A number's name means that number: a module that gives `u64` another type, and a kernel that takes or gives it, is an
  error at the type. kernite writes each primitive by its path, so such a module builds otherwise. A path to a
  primitive, `::core::primitive::u64` or `std::primitive::u64`, and a name written raw, `r#u64`, are the name.
- A value names `MIN`, `MAX` and `BITS` of the ten integers; `INFINITY`, `NEG_INFINITY`, `MAX`, `MIN`, `MIN_POSITIVE`
  and `EPSILON` of `f32`, `f64`, `f16` and `bf16`; and the 27 constants of `core::f32::consts` and `core::f64::consts`,
  by their path from `core` or `std`: Rust's 21 stable ones and `SQRT_3`, `SQRT_5`, `FRAC_1_SQRT_2PI`, `FRAC_1_SQRT_3`,
  `FRAC_1_SQRT_5` and `FRAC_1_SQRT_PI`, with the bits Rust's nightly gives them. Rust checks at each path that it means
  Rust's constant. `f32::consts::PI` needs Rust's `use std::f32;`; text that `x86_str` and `ptx_str` read writes
  `core::f32::consts::PI`. Any other path is "not a constant kernite knows".
- An x86 kernel on a grid and a GPU kernel give back nothing.

### Text

kernite reads text as Rust does: spaces and names as Unicode and Rust say, a name in NFC; `r#name` as the name, and a
keyword written raw as a name, but for `self`, `Self`, `super`, `crate` and `_`, which cannot be raw; strings plain and
raw, with Rust's escapes and its rules on CRs; a macro's fragment as one operand or one type, `$n * 2` with `$n` as
`1 + 2` being 6. Its attributes may be written raw, `#[r#instances(1, 2)]`. A note shows a value by its name in braces,
`note("acc {k}")`, with no space after the `{` and no format, and its text holds no NUL, which ends a module for
`ptxas`.

### Rust around the kernels

- The kernels read the module's consts as values known now, and so does Rust. Consts that modules share are a module of
  `pub` consts, of numbers, floats, `bool`s, arrays of them and expressions, with `#[kernite_macros::consts]` on it,
  which a module of kernels takes by `#[kernite_macros::kernels(consts = crate::model::sizes)]`: its kernels read them
  as its own, and it may have no item of one of their names. Each const, function and static of a module has a name of
  its own.
- A module kernite cannot read, or whose attribute is wrong, is refused once, where it can be mended, and stays with the
  items it can read: a stub for each kernel, and a static of zeros for each static whose type it knows. So Rust says
  nothing else of the code that names them.
- A macro runs before Rust knows which `cfg` holds, so kernite compiles every item and puts each error under the item's
  `cfg`. A kernel that `cfg` keeps and that names an item `cfg` leaves out is an error at the name. `LISTINGS` and `PTX`
  hold what `cfg` keeps. A name two items share is an error whatever `cfg` holds.
- A helper and an `extern "ptx-func"` function take a doc, `cfg`, `deprecated`, a lint's level and `rustfmt`, each in a
  `cfg_attr` or not, and no other attribute.
- Rust says of a deprecated item, and of any lint, at each name a kernel writes, at the level of the code that writes
  it: a kernel's, a helper's own or a static's, or the module's where it sets none. The first place an x86 kernel names
  a static, or a kernel with no compile-time arguments, has the kernel's level. A plain x86 kernel is a naked function,
  which takes no `expect`.
- Rust says of a public item with no doc where `missing_docs` is on, and Clippy of a public `unsafe fn` with no
  `# Safety`. The macros write each launcher's docs, and write or add to the `# Safety` of an `unsafe fn` that names
  module memory or needs CPU features: their paragraphs end the section, before the next heading of its level, or make
  one at the end of the docs. Their other paragraphs, a safe kernel's CPU features, a grid and a checked launch, end the
  text before the first heading. A heading of the word Safety alone is the `# Safety`, as rustdoc reads it.

## x86

The x86 target takes every instruction of x86-64-v3 and ADX, in each form `llvm-mc` takes, all in one table,
[`forms`](crates/x86/src/forms.rs): x86-64's own on 8 to 64 bits; SSE to SSE4.2 as AVX writes them, `vaddps` and not
`addps`; AVX, AVX2, FMA, F16C, BMI1, BMI2, LZCNT, POPCNT, MOVBE and XSAVE; and `adcx` and `adox`, which need `adx`. It
leaves out the stack's, the strings', `loop`, x87, MMX, the system's, and `vzeroupper` and `vzeroall`: kernite writes
`vzeroupper` itself, and a kernel clears a variable with `zero`. An editor shows each instruction's doc, hovering at its
name: what it does, each form as a kernel writes it, `vaddps(=ymm, ymm, ymm/m256)` (`=` written, `+` read and written,
`~` not read), and the CPU feature it needs.

An instruction that names registers of its own takes a variable for each, after its other operands, the high half first,
and kernite moves each to its register, with no change to the flags:

- `mulx(hi, lo, b, a)`; `mul(b, hi, lo)` and `imul` of one operand; at 8 bits `mul(b, x.r16)`.
- `div(b, hi, lo)` and `idiv`, the quotient to `lo` and the remainder to `hi`; at 8 bits `div(b, x.r16)`. A divisor of 0
  or a quotient that does not fit stops the process with SIGFPE, as `ud2` with SIGILL, so a safe kernel may have them.
- `cbw(x.r16)`, `cwde(x.r32)`, `cdqe(x)`; `cwd(d.r16, x.r16)`, `cdq(d.r32, x.r32)`, `cqo(d, x)`.
- A shift or a rotation by a gpr: `shl(x, n.r8)`, `shld(x, y, n.r8)`, in `cl`.
- `lock.cmpxchg([p], new, old)` and `cmpxchg`; `lock.cmpxchg16b([p], new_hi, new_lo, old_hi, old_lo)` and `cmpxchg8b`.
  Where unequal, `old` takes what memory held. `cmpxchg16b` needs `cmpxchg16b`.
- `cpuid(a, b, c, d)`; `rdtsc(hi.r32, lo.r32)`; `xgetbv(hi.r32, lo.r32, n.r32)`, which needs `xsave`.
- `lahf(x.r16)` and `sahf(x.r16)` need `lahfsahf`, which stable Rust cannot check, so a kernel with them is an
  `unsafe fn`.
- `vpcmpistri(a, b, 0x0c, i.r32)`, `vpcmpistrm(a, b, 0x0c, m)`, and `vpcmpestri` and `vpcmpestrm` with `la.r32, lb.r32`
  after; bit 7 of the control byte is refused.
- `vmaskmovdqu(v, mask, [p])`, a non-temporal store; a safe kernel keeps all 16 bytes inside.

An instruction that would write one variable twice, `mul(b, g, g)`, is an error. A gpr is `g`, `g.r32`, `g.r16` or
`g.r8`, and a write to `r16` or `r8` keeps the rest.

An address is `[base + index * 1, 2, 4 or 8 + displacement]`, each part optional; a gpr named twice has its scales
added, one whose scales come to 0 is left out, and with no base a scale of 3, 5 or 9 is the gpr and itself times 2, 4 or
8. Any other scale is an error, and so is a sum past 64 bits, signed. A gather's index is a vector, and it takes its
result, indices and mask in three registers. Memory is as big as the other operands say, or as the word before the
brackets says where forms differ by that alone, `movzx(g.r32, byte[x])`. An aligned move, `vmovaps`, `vmovdqa` or
`cmpxchg16b`, is held to its alignment in memory kernite knows; through a pointer the kernel is an `unsafe fn` whose
`# Safety` says it.

`ret(g)` gives back an integer, a `bool` or a pointer, `ret(v)` a float and `ret()` nothing; any other `ret` is an
error. A kernel that never returns, `-> !`, ends each way in `ud2()` or a call of one that does not. A kernel that loads
MXCSR saves the caller's and loads it back.

kernite holds each vector variable to the low bits that are the kernel's own, a float parameter's 32 or 64 and all 256
of any other, and refuses an instruction that may read more: `vmovups([p], x)` of an `f32` `x`, where `vmovss` reads its
32. A variable is whole once written whole: by `zero`, a load, an instruction on a whole register, or an idiom on one
register, which reads nothing of it, `vxorps`, `vpxor`, `vpsub` or `vpcmpgt` of itself and `xor` or `sub` of a gpr and
itself for zero, `vpcmpeq` of itself for ones. A scalar instruction carries the rest of its first source; moves, logic,
blends and merges carry what they carry, and an instruction that picks lanes reads those alone. A call reads and gives
back a float as wide as the float, and `ret(v)` reads as much as the kernel gives back.

Stack memory is a variable: `let tables: local<[u32; 1024], 32>;` is 4 KB of the frame at a multiple of 32, reached by
its name, `[tables + b * 4]`, and `lea(p, [tables])` takes its address. It holds whatever was there. An address at an
index of 0 is checked, and the index is the kernel's to keep inside. A frame of more than a page is touched a page at a
time, so an overflow faults at the guard page. A kernel that calls nothing keeps a frame of up to 128 bytes in the red
zone, which only Linux and its like leave alone.

A loop's top is at a multiple of 32, and a kernel with a loop at a multiple of 64. Where variables alive together do not
fit in the registers, kernite spills, to a slot, the one with the fewest loads and stores for how long it lives, one in
a loop counting ten times, by `mov` and `vmovups`, which keep the flags; the listing names each. An instruction that
names more variables than there are registers is an error.

A kernel calls the module's others, itself too, as SysV does: `call(g, gcd, (a, b))`, checked against what `gcd` takes
and gives. `lea(fp, [gcd])` takes an address to call, `call(g, fp, (a, b), (gcd, sum))`, with the functions it may reach
named, which kernite trusts. A value alive across a call is kept in a register that none of those writes; a call at an
address with no functions named may write every register SysV lets it. A call that `ret` follows at once is a jump.
kernite writes `vzeroupper` before a return and before a call that may run SSE code.

### Memory of a module

`static COUNTS: global<[u32; 16]>;` is memory of the process's, 16 words the kernels read and write, and `static
WEIGHTS: constant<[f32; 4]> = [1.0, 0.5, 0.25, 2.0];` four floats they only read; each keeps what it holds from call to
call. A kernel names one at a displacement from `rip`, `vbroadcastf128(w, [WEIGHTS])`, or takes its address,
`lea(p, [COUNTS])`. The host has each as a [`kernite_cpu::Global`](crates/cpu/src/global.rs) of its elements, which are
atomics: `kernels::COUNTS.read()`, `kernels::WEIGHTS.write(&[2.0; 4])`. A kernel that names one is an `unsafe fn`, whose
`# Safety` says that nothing else touches it while it runs. A module's statics are its kernels': one with x86 kernels,
GPU kernels and a static is an error. A module's statics in reach of `rip` hold 1 GiB at most together; one past that is
far, on Linux alone: zeros at first, laid out past the program's data, and named only by its address, `lea(p, [BIG])`. A
crate with a static or a kernel on a grid needs a dependency named `kernite-cpu`, not renamed.

## On a CPU's grid

A kernel that reads where it is by a GPU's names, `ctaid.x` of `nctaid.x` blocks and `tid.x` of `ntid.x` threads along
`x`, `y` and `z`, each 8 bytes of memory, `mov(b, ctaid.x)`, or that waits at `bar.sync(0)` or has shared memory, runs
on a grid, as a GPU kernel does. It becomes its launcher, which takes a [`kernite_cpu::Grid`](crates/cpu/src/lib.rs)
first, runs the kernel once for each thread of each block, and returns when all have ended, a `kernite_cpu::Error` where
it did not run. Its place takes the last integer register, so it takes five integers at most, a slice being two, and it
gives back nothing. A helper that reads where it is makes its kernel one of a grid, and no kernel calls one.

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

- A block's threads run at once, on the grid's threads `n * k` to `n * k + n - 1` for blocks of `n`, and no block waits
  for another. A block of more threads than the process runs at once, `kernite_cpu::most()`, is an error. A block that
  panics ends the launch, with its panic in the caller.
- `bar.sync(0)` waits for every thread of the block, as on a GPU, and is the one barrier: a thread that has returned is
  waited for still. It is refused under an `if`, and a jump around it is taken by every thread or none. Any other
  barrier is a kernel's own code on shared lines: [`arrive`, `wait_for` and `popc`](#a-barrier-of-a-count) below.
  `#[cooperative]`, `grid.sync()`, `grid.thread` and `grid.threads` are a GPU's, and refused.
- `let tile: shared<[f32; 256], 64>;` is shared memory of the block, at a multiple of 64, and `let run: shared<[f32]>;`
  as much as `Grid::new(blocks, threads).with_shared(bytes)` gives. A block finds what the last left there: a thread
  writes it before any reads it, with a barrier between. A kernel's shared memory is less than 2^31 bytes.
- `kernite_cpu::launch(grid, |place| ..)` runs a closure once for each thread, given `place.ctaid()`, `place.nctaid()`,
  `place.tid()` and `place.ntid()`. `kernite_cpu::launch_parts(grid, of, |place, part| ..)` gives each thread its own
  part of slices, with no `unsafe`: `Rows::new(&mut x, width)` split `.by_rows(n)`, `.by_columns(n)` or
  `.by_tiles(rows, columns)`, or in two by `.split_at_column(n)`; `Items::new(count, of)`, items the threads take as
  they come; a tuple of 8 at most; or a type of the `unsafe trait Split`. A part's rows and columns have their numbers
  in the whole.
- The grid's threads are kept from launch to launch, and the caller's thread is the first. A launch costs 0.2 to 0.8
  microseconds where they are awake. A kept thread spins `kernite_cpu::SPIN`, 200 microseconds, for the next launch and
  then sleeps, which makes the next cost 10 microseconds or more; `Grid::spin(duration)` sets the spin. A waiting thread
  gives its CPU away now and then, and keeps the CPU's units of vector multiplies on, which an x86-64 CPU turns off
  after some hundreds of microseconds of none, and then runs a kernel slowly for its first tens of microseconds:
  `kernite_cpu::pause()` is such a pause, for a wait of one's own.
- `Grid::new(1, 4).on(&[0, 2, 4, 6])` runs thread `i` on the `i`th CPU alone, in every launch; `kernite_cpu::cpus()`
  lists the CPUs the caller may run on, and a CPU not among them, or one given twice, is an error, with no kernel run.
  The caller's thread stays where a launch put it until one places it elsewhere, or places none. A page is on the NUMA
  node of the thread that first writes it, and kernite sets no policy: `numactl` does.
- The launcher names its grid `__kernite_grid`, which no compile-time argument may be named.

### A barrier of a count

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
```

`popc` is the same with each thread's predicate in the word's upper half: the last to come stores the sum beside the
rounds and zeroes the word for the next round.

## A safe kernel

An x86 kernel that is no `unsafe fn` is one kernite proves safe where it compiles it, so nothing is checked when it runs
but the CPU features its code needs, and its code is that of the same kernel written with pointers. It takes numbers,
arrays by reference, `&[f32; 8]` to read and `&mut [f32; 8]` to write, and slices, `&[f32]` and `&mut [f32]`, and gives
back a number, a pointer or nothing. An array or a slice holds Rust's numbers or an aligned type, below; an array is
2^31 - 1 bytes at most, and its length may be a compile-time argument or a const.

- An array is reached as stack memory is, each address checked: inside the array, at a displacement known now, and at
  the alignment its instruction needs. `[xs + i * 4]`, at an index in a register, is refused.
- A call passes an array or a part of one, `call(v, sum8, [xs + 32])`: `[xs + 32]` the array 32 bytes on, which must lie
  inside `xs`, at a multiple of the callee's element size. A kernel calls itself and the module's safe kernels, and
  passes no slice: a callee takes a pointer and a count, and is an `unsafe fn`.
- A slice is two registers: its address, in one, and its length in elements, in the next, `xs.len`, which the kernel
  reads: an instruction that writes `xs.len` is an error. A kernel takes six integers in all, a slice being two. It is
  at a multiple of its element's alignment and no more: `vmovaps` of a `ymm`, which needs a multiple of 32, is an error
  in a slice of floats.
- An address in a slice is `[xs + i * 4 + 32]`, a gpr scaled by the element's bytes and a displacement known now. The
  address is inside the slice where, on every way to it, the compares have kept `i + n` at or below `xs.len`, `n` the
  elements the instruction reaches from the index: `lea(j, [i + 8])`, `cmp(j, xs.len)` and `ja(done)` keep eight. The
  displacement counts in, and the last element it reaches is rounded up. `[xs + 4]` is inside where `xs.len` has been
  compared with 2 or more. None is before the start: `[xs + i * 4 - 4]` is an error.
- A prefetch, `prefetcht0([xs + i + 512])`, takes an address, with no size before the brackets, as `lea` does, and
  reaches no memory at it; x86 faults at no address a prefetch is given. So a safe kernel prefetches past a slice's
  end, or at an address in a gpr, with no compare. `clflush`, which faults where nothing is mapped, is checked as a
  load is.
- A compare is a `cmp` of two whole gprs or of one and a number known now, or a `test` of a gpr with itself, read by a
  conditional jump or a `cmov`, with only `mov`, `lea`, jumps and `cmov`s between. `jb`, `jae`, `ja`, `jbe`, `je` and
  `jne`, and their other names, say what they say, and a signed condition, `jl` say, says nothing.
- kernite follows the numbers in whole gprs: `mov` of a gpr or of a number known now, `lea` of a gpr and a displacement,
  `add` and `sub` of a number known now, `inc`, `dec`, `zero` and `xor` of a gpr with itself write a number it follows,
  and a `cmov` one or the other, as the compare says: `mov(n, xs.len)`, `cmp(n, ys.len)` and `cmova(n, ys.len)` make `n`
  the shorter. A number below a length does not wrap when added to. Any other write, `and`, `shr` or `imul` say, and
  arithmetic that may wrap make a number of any value, until a compare says more. A loop has what holds on each way
  round it.

```rust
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
```

An aligned type is a struct of the module that is a tuple of one array of Rust's numbers and an alignment, a power of 2
up to 2^29, and not `packed`: `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`. A kernel takes it by `&[F8]`,
`&mut [F8]`, `&[F8; 4]` or `&mut [F8; 4]`, and each element is at a multiple of the alignment, so `vmovaps` reaches it.
An element is its array's bytes rounded up to the greater alignment. Rust checks, where a kernel takes it, that it is
laid out so, and an element of more than 8 bytes is reached by a gpr that holds its number times a count known now, and
a scale that is left, which together are its bytes: `[xs + o * 4]` for 32, where `lea(o, [i * 8])` makes `o` of `i`, so
does `mov(o, i)` then `shl(o, 3)`, and so does `imul(o, i, 8)`. kernite follows the multiple as it follows a number. The
multiple wraps in no address that is inside, for the number is below the length and a slice is no more than `isize::MAX`
bytes.

A kernel is an `unsafe fn` where it:

- takes a raw pointer;
- reaches an array at an index in a register, or anything at an address it took, `lea(p, [xs])`, or in a register;
- reaches a slice at an index no compare keeps below its length, at a vector of indices, or writes its length;
- reaches a bit at an offset in a register, `bts([xs], i)`;
- makes a non-temporal store, `movnti` or `vmaskmovdqu`, which Rust would hold unfinished until a fence;
- names a static of the module's;
- calls an `unsafe fn` kernel, or calls at an address;
- gives back a `bool`, which kernite cannot prove 0 or 1;
- breaks a rule of a grid below.

A safe kernel whose code needs CPU features past x86-64's own, as `sum8`'s `vmovups` of a `ymm` needs `avx`, or that
calls one that does, checks for them each time it is called, by `is_x86_feature_detected!`, and panics where the CPU has
them not; the check is a few loads. So any function calls it with no `unsafe`, in a crate that forbids `unsafe_code`
too. Its docs name the features. An `unsafe fn` checks nothing: its `# Safety` names them. The macros' Rust is no
`unsafe` of the crate's, which may forbid `unsafe_code`.

## A safe kernel on a grid

A kernel on a grid that is no `unsafe fn` is proved as [a GPU kernel](#a-safe-gpu-kernel) is, and its launcher takes the
memory as Rust has it, `&x` for a `&[f32]` and `&mut y` for a `&mut [f32]`, and checks before any thread runs that the
CPU has the features the code needs and that the launch holds what the proof leaves to it.

```rust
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

kernels::saxpy(kernite_cpu::Grid::new(y.len().div_ceil(8), 8), &x, &mut y, 2.0)?;
```

- kernite follows gprs as whole numbers: `ctaid`, `nctaid`, `tid` and `ntid`, the kernel's `u64`s and `usize`s, the
  slices' lengths and numbers known now, through `mov`, `movsxd`, `add`, `sub`, `inc`, `dec`, `neg`, `imul`, `shl` by a
  number known now, `lea`, and `xor` or `sub` of a gpr and itself. A `cmp` of two of them, or a `test` of one with
  itself, is a fact on each way of a conditional jump that reads it; a signed jump and a `cmov` give none. A number a
  loop steps by the same amount each round is its start plus the step times the rounds. Anything else, two ways that
  differ, and a result that may wrap are not followed; a number worked out round a loop that an address or a compare
  reads, and no compare keeps from wrapping, is an error.
- For each instruction that reaches a slice, the access is inside the slice, and what kernite cannot know of that is a
  condition on the launch, `x.len() >= y.len()`; where the slice is `&mut`, no two threads write one element of it, and
  none reads one that another writes: each thread keeps to a part of its own, the same at every access, an element, a
  vector or a run at its index. Threads are apart along x, y and z by `ctaid` and `tid` as on a GPU, and a grid-stride
  loop is safe.
- Any thread reads any element of a `&[f32]` and of an array it takes, `&[f32; 8]`. An array it writes, and a static,
  are errors. A condition may limit the grid: a kernel whose threads all store at `[y]` is safe on one block of one
  thread.
- The launcher checks that the grid runs along x, and along y and z only where an address has an index along them, with
  fewer than 2^32 threads along each, and gives a `kernite_cpu::Error` that says what does not hold: `` `saxpy` is safe
  on this launch only if `x.len() >= y.len()`, so that each element it reaches of `x` is inside it, and that does not
  hold: `x.len()` is 3, `y.len()` is 4 ``.
- `kernite_cpu::launch_parts` is for what the proof does not follow: parts of rows, tiles, items as they come.

### A safe kernel's shared memory on a grid

A safe kernel may have shared memory, `let tile: shared<[u64; 256], 8>;` or what the launch gives, `shared<[u64]>`, and
wait at `bar.sync(0)`, under a GPU kernel's rules, proved by the same proof:

- It reaches a variable by its name and an index, `[tile + t * 8]`, `t` a gpr kernite follows; `lea(p, [tile])` and a
  vector index are errors. An aligned move is at a multiple of its bytes from the variable's start.
- Each access is inside, by a compare or by the least and most the index is over a block; what kernite cannot know is a
  condition the launcher checks: `256 >= grid.threads[0]`, `grid.shared >= 8 * grid.threads[0]`, and a block along x
  alone.
- Between two barriers no two threads of a block reach one byte, one writing.
- Every thread of a block reaches each barrier as often. A jump on a number that differs between the block's threads,
  `cmp(t, 4)` of `tid.x`, parts them until their ways meet, and no barrier may be on those ways, nor after a `ret` only
  some take. A jump on the block's index or the launch's numbers takes them together, and may go round a barrier or end
  them before it.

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

A thread past the end of `x` stores 0, so that none ends before the barrier.

## Sanitizers

No sanitizer is needed for a safe kernel, which its proof holds; these check `unsafe fn` kernels and the Rust around
them, on a stable toolchain, with LLVM's compiler-rt linked by clang. `KERNITE_SANITIZE` is `address` or `thread`, and
Cargo builds the kernels again when it changes.

- AddressSanitizer: kernite writes a call of `__asan_loadN` or `__asan_storeN` before each access through a pointer of
  an `unsafe fn` kernel, each lane of a masked move and a gather, keeping every register and the flags. The stack and
  the module's statics are not checked. A GPU kernel is Compute Sanitizer's.

  ```sh
  KERNITE_SANITIZE=address CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=clang \
    RUSTFLAGS=-Clink-arg=-fsanitize=address \
    ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=0:handle_segv=0:handle_sigfpe=0 \
    cargo test --target x86_64-unknown-linux-gnu
  ```

  `protect_shadow_gap=0` lets `cuInit` run; `detect_leaks=0` keeps leaked lent slices quiet; `handle_segv=0` and
  `handle_sigfpe=0` let a program be stopped by its own fault. Profile a build that does not ask.
- LeakSanitizer: `RUSTFLAGS=-Clink-arg=-fsanitize=leak LSAN_OPTIONS=fast_unwind_on_malloc=0`, with the same linker. It
  reports nothing of kernite's own. Under `nsys` or `ncu`, suppress `leak:libToolsInjection`, `leak:libcupti` and
  `leak:libcuda-injection` by a file that `suppressions=` names.
- ThreadSanitizer: `KERNITE_SANITIZE=thread`, `RUSTFLAGS` and `RUSTDOCFLAGS` of `-Clink-arg=-fsanitize=thread`,
  `TSAN_OPTIONS=ignore_interceptors_accesses=1`. kernite tells it of each access of every x86 kernel but the stack's;
  aligned loads of 8 bytes or fewer, locked instructions and `xchg` are atomics, and `bar.sync(0)` stores by `xchg`.
  kernite-cpu and kernite-graph tell it the order of launches and calls. It does not see Rust's own synchronization, a
  flag stored by `mov`, or fences, and may report those as races.
- Valgrind: `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER='valgrind --error-exitcode=99 --vex-guest-chase=no'`. memcheck
  sees every instruction kernels run; helgrind and DRD see no order but pthread's. Valgrind 3.26.0 stops at `lea` into
  16 bits and at some immediates of `vpcmp*str*`, and gets OF wrong after `rcl` or `rcr` by `cl` cut to 0.

## What an x86 kernel's memory moves

The header of each listing says, in comments, what each load and store moves in lines of 64 bytes, so that a change that
moves more shows in review: for `dot::<4>`, `x: vmovups xs, [x]: 32 bytes each time round, 128 on, may cross a line,
every byte of each line used`, and at the end `x: each byte is read at most once`.

- A line names the memory, `x: `, the instruction, the bytes, how far the address moves round the innermost loop and the
  loops around it, whether it crosses a line, and how much of each line the loop uses.
- kernite follows numbers in 32 and 64 bits by `mov`, `movsxd`, `lea`, `add`, `sub`, `inc`, `dec`, `neg`, `shl` by a
  number, `imul` and zero idioms, and a loop that adds the same each round. Where it does not follow an address, the
  line says why: a value loaded from memory, what `shr` works out, a step that grows, a gather, a call.
- In a kernel that reads `tid.x` or `ctaid.x`, a write says how many threads of a block, or blocks, may write one line,
  `16 threads of a block may write one line`, and nothing where each writes lines of its own.
- It counts one thread's addresses, memory starting at a line, each pointer to memory of its own, no wrap, and every
  lane of a masked access.

A test holds a kernel to its report with a function of its own; kernite has no item for it:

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

## On a GPU

An `extern "ptx-kernel"` function is compiled to PTX. The module's kernels are one PTX module, `PTX`, which
`Kernels::load` hands to the CUDA driver, and each kernel is a method that launches it, taking the grid and then the
kernel's parameters. [`kernite-cuda`](crates/cuda/src/lib.rs) opens the driver when a GPU is asked for, so a program
with GPU kernels runs where there is none. A crate with GPU items that `cfg` keeps needs a dependency named
`kernite-cuda`, not renamed, which a feature may bring, `cuda = ["dep:kernite-cuda"]`; one with a GPU static, or with a
module given consts, needs `kernite-macros` too.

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

`saxpy` is safe, as [A safe GPU kernel](#a-safe-gpu-kernel) says: its launcher takes `&xs` to read and `&mut ys` to
write, and Rust calls it with no `unsafe`. The driver here is NVIDIA's 620.70.10.

### kernite-cuda

- GPUs: `Cuda::count()`, 0 where there is none; `Cuda::on(i)`, numbered as `CUDA_VISIBLE_DEVICES` leaves them;
  `Cuda::new()` is `Cuda::on(0)`. A machine with no GPU is told by the count, not by an error's words. A `Cuda`, and
  what is made on it, is for its thread; threads may each take a GPU. Each call goes to its own GPU, and kernite-cuda
  switches the driver's context only where it changes.
- A buffer is the GPU's own memory: `alloc`, `upload`, `write`, `read`, `read_into`, `zero`. `write` and `upload` return
  once the driver has read the slice; the copy is the null stream's. `to.copy_from(&from)` copies to another GPU, over a
  link where there is one. `cuda.memory()` is `(free, total)`.
- `cuda.reserve::<f32>(capacity)` reserves addresses; `grow(len)` backs elements with zeros, a granule, 2 MiB, at a
  time, at the same address; `shrink(len)` waits for the GPU and gives them back; `unsafe { move_split(at) }` moves the
  granules from `at` on to page-locked host memory at the same addresses. Each asks the GPU first and says in words
  where it cannot.
- Streams: the null stream by default. `cuda.stream()` is a blocking stream, `cuda.stream_apart(urgent)` one that does
  not wait for the null stream, the urgent one first in priority. `unsafe { stream.run(|| ..) }` makes it current on the
  thread for its closure, for launches, copies and zeroings; it is `unsafe` as work of two streams must not race.
  `stream.sync()`, `cuda.sync()`.
- `cuda.copy_beside(to, from, &[(at, range), ..])` takes both memories, a `Buffer` or `Unified` of `'static`, `from`
  an `Rc` or `Arc` of one too, and copies each piece, elements `range` of `from` over `to`'s from `at` on, on a stream
  apart of its own after the null stream's work so far, beside what any stream is given after: a copy over the bus
  while kernels run. `done()`; `wait()` gives both back as `Settled`, which no work reaches: `host_mut()` waits for
  nothing, but for managed memory; `into_inner()` lends it again. `join()` gives both back at once, to the work the
  current stream is given after, which waits for the copy on the GPU. Dropping it waits for the copy, and gives its
  stream back for the next copy beside, which queues behind it there: none makes a stream once one is back.
- From Hopper's on, `sm_90`, `Module::load` writes `griddepcontrol.wait` first in each kernel of a module as kernite
  prints it, so that `launch` starts it early, by `cuLaunchKernelEx`, as the grid before it ends: a launch behind
  another costs ~0.2 µs less. Other PTX, and a driver before CUDA 12.0, launch as before. A kernel that kernite proved
  to wait on its own, [A safe kernel's early start](#a-safe-kernels-early-start), is as it is.
- Events: `cuda.event()`, `cuda.timed_event()`; `record()`, `done()`, `sync()`, `wait()`, which makes the current stream
  wait; `later.duration_since(&earlier)` of two timed events, which needs CUDA 12.8.
- `stream.capture(|| ..)` records the stream's work as a `Graph`, run by `unsafe { graph.launch() }` for the cost of one
  launch, with the arguments as captured. The driver refuses calls that wait or make memory in a capture; a drop in the
  closure loses the capture. It needs CUDA 11.4.
- `cuda.profile(|| ..)` is a region for `ncu --profile-from-start off` and `nsys --capture-range=cudaProfilerApi`.
- Unified memory, one address for host and GPU: `cuda.managed(len)`, `cuda.pinned(len)` (zeros), their `_uninit` forms,
  which are `unsafe`; `cuda.lend(&mut xs)`, a `Vec`'s or a `Box`'s slice reached where it is; and
  `cuda.register(&mut xs)`, page-locked where it is. A kernel is given `ptr()`; the host reads `host()` and
  `host_mut()`, which wait for every kernel of the GPU. Each asks the GPU first. Lend no array on a thread's stack.
- `cuda.freeze(owner, |o| &o[..])` page-locks the slice of what `owner` holds where it is, and keeps `owner` boxed until
  its drop has waited and unlocked it: `Memory` and no `MemoryMut`, so copies and safe kernels read it, or its
  `part(..)`, while threads read it through other clones of an `Arc`, with no wait.
- Without waiting: `memory.atomics()` gives the memory as atomics of each element's size, for a hand-over with a running
  kernel by `st.release.sys` and `ld.acquire.sys`; `unsafe { host_now() }` and `host_now_mut()` lend slices with no
  wait. [`hand_off.rs`](examples/my-app/src/hand_off.rs) has a GPU kernel hand jobs to a CPU grid while it runs.
- `xs.part(3..10)?` and `xs.part_mut(3..10)?` are elements of memory, taken by copies and safe launches as the memory
  is; a range past the end is an error that says it, `part: elements 3..10 of 8`. A part gives parts of itself the
  same way, `part.part_mut(1..4)?`, borrowing it: a graph's call, lent a part, takes the elements it works out as it
  runs.
- `Grid::of([blocks, 1, 1], [threads, 1, 1])` is a grid of counts as a program has them, `usize`: one past a `u32` is
  `u32::MAX`, which the launch refuses, where a cast would cut it short.
  `cuda.copy(&mut to, &from)` and `zero()` queue on the current stream; a slice lent is no copy's. `Ptr::new(at)` and
  `unsafe` `copy_at`, `zero_at`, `write_at` and `read_at` work at addresses.
- The launch of an `unsafe fn` kernel is `unsafe`: each pointer is to a buffer or unified memory as long as the kernel
  uses it, and the host holds no slice the kernel writes, nor one it may write of memory the kernel reads, until it is
  done; atomics of the memory are allowed, the kernel reaching each element by its size.
- Managed memory: `prefetch(range, Location::Gpu)` (`Host`, `Numa(node)`, `NumaOfThread`), `advise(range, advice)` and
  `placement(range)`, on whole 4 KiB pages; they need CUDA 12.2.
- The driver here, NVIDIA's 620.70.10, which tests of kernite-cuda hold:
  - it faults a kernel on a lent element that has a guard page in its aligned 64 KiB, a page set with
    `madvise(MADV_GUARD_INSTALL)`, as glibc 2.43 sets below each thread's stack, with
    `CUDA_ERROR_ILLEGAL_ADDRESS (700)`, and every call after it: `lend` a `Vec`'s, a `Box`'s or an anonymous mapping's
    memory, never a thread's stack; `register` takes a stack array too;
  - `register` refuses a shared mapping of a file on ext4, `cuMemHostRegister: CUDA_ERROR_INVALID_VALUE (1): invalid
    argument`, and takes a private one, which Linux copies page by page as the driver locks it, so a kernel's writes are
    in the program's copies and not in the file;
  - managed memory is worked on in whole pages of 4 KiB, and a managed buffer starts at a multiple of 512 bytes, so a
    range reaches the buffers beside it on the pages at its ends;
  - a buffer made at the address of one freed may start with its advice and last prefetch, where threads used it at
    once, which `placement` says; they are hints, so no value changes;
  - a NUMA node as the preferred location, `PreferredLocation(Numa(node))` or `PreferredLocation(NumaOfThread)`, changes
    nothing, and `preferred` says so, though CUDA's header says the driver sets the node.
- A grid is at least 1 and at most 2^31 - 1, 65535 and 65535 blocks along x, y and z, and 1024 threads a block, 1024,
  1024 and 64 along each. Shared memory is the kernel's, 48 KB at most, and the launch's, `with_shared(bytes)`, up to
  `Cuda::max_shared` together. An error says which limit a launch passes.

### PTX

- The target takes every instruction of PTX for `sm_20` to `sm_86` in each form `ptxas` takes,
  [`forms`](crates/ptx/src/forms.rs), and those it has forms of for the GPUs after, to `sm_121`; `NEWER` lists what it
  has not yet. A family's instruction is for the GPUs of one major from the one named, `sm_120f`, and a GPU's own for it
  alone, `sm_120a`. A module with one has each target that runs it, the first as its `.target` and the rest in comments,
  and `Module::load` gives the driver the one of its GPU; a kernel that needs two that no GPU has together is an error.
  A module's `.version` and `.target` are the oldest that have its instructions, at least PTX 3.0 and `sm_30`.
- Operands are checked against the forms, as `ptxas` checks them, with its bugs refused: a vector's operands are of one
  size and of types that go together; a value known now goes by its kind; a special register goes by its size; `bf16`,
  `bf16x2`, `tf32` and `f16x2` variables are `b16` or `b32` bits where an instruction takes those; a block-scaled
  `mma`'s a and b are variables of bits alone, `b32` and not `u32`, as `ptxas` takes them. A value `ptxas` or
  the instruction would cut, or that the ISA leaves undefined, is refused: `lop3`'s table is 8 bits, `shfl`'s lane 5. A
  mask of lanes known now must hold lane 0 where thread 0 runs the instruction. An access stays inside the memory it
  names, at a multiple of its bytes.
- kernite refuses what PTX deprecated: `shfl` and `vote` without `.sync`. It refuses a name that `ptxas` 13.5 crashes
  on, a parameter name of the function it makes of `shfl.sync`, `bar.warp.sync` or some `mma`, `mask` say, saying what
  to rename.
- An instruction's name is Rust's words: `tex.2d` is `tex._2d`, `ld.global.L2::64B` is `ld.global.L2__64B`, `cp.async`
  is `cp.r#async`. A texture or surface is its `u64` handle in brackets with its coordinates,
  `tex._2d.v4.f32.f32((r, g, b, a), [t, (x, y)])`. Hover shows the doc: `%` before an operand that must be a variable,
  `_` where a sink may stand, `u32[0,31]` the values one known now takes, `@7.5 sm_80` what a form needs.
- `brx.idx(n, (a, b, c))` jumps to the label `n` picks; a table has one label at least, and an index known now is one.
- An `extern "ptx-func"` function is a `.func`: `call(g, gcd, (a, b))`, or at `mov.u64(fp, gcd)`. A helper is inlined.
- `let tile: shared<[f32; 256], 16>;` is shared memory, `[tile + 16]`; `shared<[f32]>` is the launch's. `f16` and `bf16`
  are kernite-cuda's [halves](crates/cuda/src/half.rs).
- `static COUNTS: global<[u32; 16]>;` and `static WEIGHTS: constant<[f32; 4]> = [..];` are the module's, kept from
  launch to launch; the host has them as `kernels.COUNTS()?.read()?`. Constant memory is 64 KB a module, counting what
  `cfg` keeps. Global memory past 4 GB is outside the module, allocated as zeros at the load. A static's method takes
  the attributes a helper does.
- `#[cooperative]` launches every block at once, for `grid.sync()`, which `sm_60` and later have; its grid has at most
  `kernels.normalize_blocks(threads, shared)?` blocks. `grid.sync()` is refused under an `if` and outside such a kernel.
- `#[maxntid(16, 16)]`, `#[reqntid(8, 8, 4)]`, `#[minnctapersm(2)]`, `#[maxnreg(32)]` and `#[reqnctapercluster(2)]`
  are PTX's directives, refused where `ptxas` would refuse, cut or ignore them: a size of 0 or past a block's, `maxntid`
  with `reqntid`, one twice, `minnctapersm` without either or of more than 16 blocks or 32 warps, `maxnreg` below 24,
  past 255 or past what a block's threads get, a cluster of no block or of more than 8, and `maxnctapersm`. A launch
  outside them is an error.
- `setmaxnreg.dec.sync.aligned.u32(40)` leaves each thread of a warpgroup, four warps, 40 registers, and gives the rest
  to its block, and `.inc` waits until the block has as many as it takes: warps that multiply have more than those that
  load (`resize` of `fixtures/own_gpu.rs`). It goes in a kernel with `#[maxnreg(..)]`, the registers a thread starts
  with, or a helper inlined there: `ptxas` ignores it elsewhere. `ptxas` holds code to the fewest registers of any way
  to it, so each warpgroup's work is on a way of its own, past a jump: `setmaxnreg` is refused under an `if`. So is a
  `.dec` to more than a thread has on any way to it, an `.inc` to fewer, and what `ptxas` refuses, a `.dec` to more than
  the kernel's largest `.inc`. The warps of a warpgroup all run it, and wait for each other before the next, which
  kernite does not follow: the kernel is an `unsafe fn`.
- A kernel is named as C++ names a function of the namespaces of its workspace, crate and modules,
  `kernite::my_app::gpu::saxpy`, and an instance as a template's. `[workspace.metadata.kernite] name = "kernite"` names
  the workspace, and `""` leaves it out.
- `PTX` is a constant made of many small ones, so a module of megabytes builds with Rust's limit on a constant's steps.

## A safe GPU kernel

A GPU kernel that is no `unsafe fn` is one kernite proves safe where it compiles it; its launcher is called with no
`unsafe`, in a crate that forbids `unsafe_code` too. It takes any integer where the kernel takes one, a `usize` for a
`u32` say, and one the type does not hold is an error of the launch. It takes `&xs` where the kernel takes a
`*const f32`, memory it reads, and `&mut ys` where it takes a `*mut f32`, memory it writes: a `Buffer`, managed or
page-locked memory, a slice lent or registered for good, `cuda.lend(Vec::leak(v))` or `cuda.register(Vec::leak(v))`, or
a part, `xs.part(3..10)`, `ys.part_mut(3..10)`. A slice lent for less is refused: a `mem::forget` of the lend would give
it back while the kernel writes it. Rust keeps the host from touching `ys` while the launcher has it, and from lending
the same memory twice; the kernel keeps what it is lent until it is done: `read`, `write`, `host` and a drop wait for
it. kernite proves that:

- each load and store of global memory is of whole elements, one for each of its scalars, at an address worked out from
  one of the kernel's pointers, at a multiple of the bytes it moves, and inside the memory the launcher lent for it;
  `ld.global.nc` only of memory lent to be read;
- no two threads write one address, and none reads what another may write: each thread writes only its own part of the
  memory, and reads of memory the kernel writes only that part, but by atomics, below;
- shared memory, below: inside, no two threads of a block on one byte between two barriers, one writing, and every
  thread of a block reaches each barrier;
- warps, below: every thread of a block reaches each instruction its warp runs together, as a barrier.

A load or a store may take a cache eviction policy, `.L2::cache_hint`, that `createpolicy` makes: a policy reaches no
memory, `createpolicy.range` none at the address it takes either, and changes only how long L2 keeps bytes, never what
an access moves. Weights a kernel reads once, under `createpolicy.fractional.L2__evict_first.b64(policy, 1.0)`, leave L2
before what the kernels after it read again.

What keeps the threads apart is the thread's index, `ctaid.x * ntid.x + tid.x` (`global_index` of
[`examples/my-app`](examples/my-app/src/gpu.rs)), and what keeps it inside the memory is a compare: the threads whose
index is not below `n` end, `setp.ge.u32(past, i, n); if past { ret(); }`, and kernite knows that a thread that goes on
has `i < n`, as it does after any `ret`, `exit` or `trap` under an `if`.

- kernite follows whole numbers: the thread's index in its block, the block's in its grid, the sizes of both, the
  kernel's integers and numbers known now, by `mov`, `add`, `sub`, `mul`, `mad`, `shl` and `cvt` from 32 bits to 64, and
  the addresses that `mad.wide` and `add` make of a pointer and a number. A loaded whole number is any number not below
  0, bounded by compares on it alone: a gather at a loaded index `e` is safe after `if e >= rows { ret(); }`
  (`gather_rows` of `fixtures/safe_gpu_loops.rs` of `crates/macros`). So is an integer that another instruction on
  registers alone works out, `div`, `rem`, `and`, `shr` or `selp` say: `rem.u32(r, q, n)` then `if r >= n { ret(); }`,
  or `selp.u32(e, i, n, own)`, which sends a thread without `own` past the end, then `setp.lt.u32(inside, e, n)`; and one
  that two ways to a join leave different, a row loaded where `i < n` and `rows` where not, `mov.u32(e, rows); if past
  { bra(read); } ld.global.nc.u32(e, [at]); label(read);`, which `min.u32(r, e, rows)` then `if r > rows { .. }`
  bounds before a loop, once, for each round's reads. An address that two ways leave different is a number, of no
  pointer or variable that kernite follows. An `and` of a number known now bounds what it makes with no compare:
  `and.b32(k, t, 7)` is at most 7. A compare of a sum bounds each index it adds, as no number is below 0: where
  `tid.x + 4 * tid.y < 1`, each is 0.
- The compares on the way to a number keep it from wrapping below 0 too, and a compare's fact takes out a number of the
  launch's, with the thread's that it adds, where that leaves one that holds on every launch: the blocks past the
  first `split` that `if c < split { bra(first); }` sends on, `c` of `ctaid.z`, have `c - split`, and reach rows
  `128 * (c - split)` on, times `quads`, none of which is below 0 on any launch. Without it, a block of them is taken
  for the first, and the launch holds `quads >= 128 * quads * split`, which no launch of such blocks does.
- What only the launch gives is a condition on it, which the launcher checks before the kernel runs: that the memory
  lent for a pointer has the elements the kernel reaches, `x.len() >= n` for `saxpy`; that a thread's part holds its
  bytes; that memory a vector access moves through is at a multiple of its bytes; and that no number the kernel works
  out wraps. An error names each number: ``cuLaunchKernel: `saxpy` is safe on this launch only if `x.len() >= n`, so
  that each element it reaches of `x` is inside it, and that does not hold: `x.len()` is 999, `n` is 1000``.
- Where a bound holds in more than one way, by a compare or by the grid's shape, the launch holds it where one of them
  holds, and the error names each: `` `64 >= grid.threads[0]` or `64 >= n` ``. kernite keeps 16 ways a bound at most; a
  compare that keeps threads apart on every launch, a column against the row's step, is not counted among them.
- A condition that another says is not one of its own: of a kernel that reads `x[i]` and `x[2 * i + 1]` for `i` below
  `n`, the launch holds `x.len() >= 2 * n` alone, for a launch that holds it holds `x.len() >= n`; and of conditions of
  one bound or another, one whose every bound covers one of another's is left out. The accesses of an unrolled loop,
  each a step past the one before, so ask for one condition, and the launcher checks fewer. Lean proves, in
  `lean/Kernite/Bounds.lean`, that a launch that holds those kept holds those left out.
- A factor is held in 127 bits and a sign; a number that needs more is not followed.
- Jumps: a load or a store is inside the memory where the compares on every way to it keep it, so a compare after it on
  one way round a loop keeps nothing. A number that a loop changes by the same step each round, the step unchanged in
  the loop, kernite follows as what it is where the loop starts and the step times the rounds; any other number a loop
  changes is not followed, and one that two ways leave different is any number. Loops count up or down and nest. A
  grid-stride loop, `ntid.x * nctaid.x` a round, keeps each thread's part; a step of `ntid.x` alone does not. A number
  worked out round a loop that an address or a compare reads must be kept from wrapping by compares, with what the
  launch holds, `n + ntid.x * nctaid.x <= 2^32`; else it is an error at its instruction. So must one worked out from a
  number a thread loads or that kernite does not work out. One that only instructions kernite does not work out read
  may wrap, for what they give is any number: `mul.lo.u32(h, e, 0x9e37_79b1); shr.u32(h, h, 12)`. A loop's number that a
  compare keeps above another keeps an address that goes down with it below where it is there: the rows
  `row + rows - j` past `if j > row`, below `rows`.
- Memory is at a multiple of the bytes of one of its numbers, as Rust lays it out, and kernite takes it to be at no
  more. `ld.global.v4.f32` asks the launch for 16 bytes, `.v2.f32` for 8. A `Buffer` is at a multiple of 256;
  `xs.part(4..)` of a `Buffer<f32>` at 16, `xs.part(1..)` 4 past; a lent slice is where the host has it.
  ``cuLaunchKernel: `scale4` is safe on this launch only if `x` is at a multiple of 16 bytes, [..] `x` is at
  0x7f6e4a000004, 4 bytes past a multiple of 16``.
- A kernel over a matrix keeps its threads apart along two axes, and one over a volume along three: row
  `ctaid.y * ntid.y + tid.y`, column `ctaid.x * ntid.x + tid.x`, each under a compare, element `row * cols + col`.
  kernite tells such an address as a number of one digit for each index, as in a number written in several bases: the
  thread's along each axis, and the block's, apart, so that the block's may be past those of other axes, a token's
  `ctaid.x * per_token + row * cols + col` say; and what the digits before one add stays within its step, which the
  compares keep, `col < cols` here, or the steps themselves do, as in `row * (ntid.x * nctaid.x) + col`, or the launch
  holds, a block's step of `stride` past the `ntid.x` of its threads, `` `stride >= grid.threads[0]` ``. Each access
  says so by its own compares, and asks the launch only where they do not: the first 4 warps of blocks of 8, past
  `if tid.y >= 4 { ret(); }`, that write 4 warps' elements a block on one way and on another, ask nothing of it. A digit
  right past one along another axis, a thread's or a block's, asks that its step holds that one's whole grid, of an
  order whose steps rise: the rows `16 * ctaid.x + 4 * tid.z + tid.x` of blocks `[4][8][..]`, whose lanes `mma` parts,
  ask `` `4 >= grid.threads[0]` `` where no compare keeps `tid.x` below 4, and a token `ctaid.x` of `per` rows, of rows
  `32 * ctaid.y + tid.x`, asks `` `per >= 32 * grid.blocks[1]` `` where no compare keeps its rows below `per`. `col < n`
  with another `n` is an error. A loop moves a thread's part by whole grids of one digit, or by multiples of a step that
  holds what all of its digits add with the bytes of the access, the part's top: the greatest number that divides the
  factors of the loops that move it by no whole grid, which the numbers the same for each thread that it divides move it
  by too. A ring of rows of 128 floats that a loop writes the next of each round, `(row - j) * 128 + 32 * ctaid.x +
  tid.x` down from `row` and `(row + rows - j) * 128 + ..` round past row 0, keeps each thread's float apart where the
  compares keep the 4 blocks' 32 threads within a row; of rows of 64 it is refused. An address with no index along an
  axis that another address has keeps its threads along that axis to one, which the launch holds,
  `` `1 >= grid.threads[1]` ``; so does each address of a pointer with no index of the block's along an axis,
  `` `1 >= grid.blocks[0]` ``, or of the thread's, or the compares keep the threads that reach it to one index there:
  blocks that each do a part, the part of `ctaid.x == 8` past `ctaid.x >= 8` and `ctaid.x <= 8`, and the blocks of
  token 0 alone, past `ctaid.z >= 1`, along an axis it has no index of at all. A `setp.ne` that fails says nothing.
- The grid runs along x, and along y and z only where an address has an index along them, with fewer than 2^32 threads
  along each, so that `ctaid.x * ntid.x + tid.x` numbers each of them apart in 32 bits; memory of another GPU than the
  kernels' is refused. The code is that of the `unsafe` kernel: the checks run on the host.

Lean proves sound, in [`lean/`](lean), the rules of this section, of [A safe kernel](#a-safe-kernel) and of [A safe
kernel on a grid](#a-safe-kernel-on-a-grid): a kernel that meets them reaches only inside the memory it is lent, at the
alignment its accesses need, and no two of its threads reach one byte, one writing, with no barrier of their block
between, but two atomics that each reach its element whole.

`KERNITE_CERTIFY`, a path from the root, has each safe kernel on a grid and each safe x86 kernel that takes a slice
write there its certificate, a Lean module named after it, `saxpy-1b2c3d4e5f607182.lean`; empty asks for none, and a
relative path is an error at each safe kernel. Cargo builds the crate again when it changes; `x86_str` and `ptx_str`
write theirs as they compile. `lake lean` in `lean/` checks one: every access of a grid's kernel to its memory and
its shared memory, and every address of an x86 kernel in a slice, inside and aligned, and no race. A certificate that
fails names its claim, a bug of kernite's. The checks run by `#eval`, trusted as Lean's compiler is; the instructions
are as kernite reads them, and what it checks while reading, an address of an array, the stack or a static at a number
known now, is not in it. A listing is the same byte for byte with or without one; one that cannot be written is an error
at the kernel, `` cannot write the certificate of `saxpy`, as `KERNITE_CERTIFY` asks: `` and why.

What kernite cannot prove it refuses at the instruction or operand, saying what it cannot prove and that a kernel that
does it is an `unsafe fn`, whose launcher takes pointers, `xs.ptr()` or `Ptr::new(at)`, and is `unsafe`. A kernel is an
`unsafe fn` where it:

- writes at an address not only its thread's, `[y + (i + 1) * 4]`, or at a loaded index, or reads memory the kernel
  writes at one not its own;
- reaches an element no compare keeps below the length on every way before it, or before its memory, `[at - 4]`;
- works out round a loop, or from a loaded number or one of `div` and its like, a number an address or a compare reads
  that no compare keeps from wrapping, `add.u32(k, k, 1)` in a loop that ends only at `k == n`;
- reaches an address not followed to a pointer, or one at no multiple of its bytes from the pointer, `ld.global.v4.f32`
  at `[x + i * 16 + 4]`, part of an element, `ld.global.u16` of a `*const u32`, more than the element, `ld.global.u64`
  of a `*const u32`, or writes through a `*const` pointer;
- loads or stores `.volatile`, `.mmio`, `.nc` of memory it may write, or at a generic address, `st.f32`;
- reaches a byte of shared memory another thread of its block may reach between the same barriers, one writing, or at an
  address not followed to a variable, or not a multiple of its bytes;
- names local memory or a static of the module's;
- waits at a barrier but 0, for a count, `bar.sync(1)`, `bar.sync(0, n)`, under an `if`, after a thread may have ended,
  or on a way that parts the block's threads;
- waits in another way, `bar.arrive`, `bar.red`, or orders what is at an address, `fence.proxy.tensormap`;
- works on a warp's registers where a thread of its block may not reach it, or with a mask that leaves a lane out,
  `shfl.sync` of `0xffff`; `ldmatrix` or `stmatrix` of another shape than `.m8n8` of `.b16`, or at a generic address;
  `wmma`;
- copies by `cp.async`; or is atomic of a scope of a block or a cluster, `.cta`, in global memory, of another block's
  shared memory, `.shared::cluster`, by `.async`, or where a plain access may meet it, below;
- reaches a texture or a surface, jumps by `brx.idx` or into a loop past its first instruction, or `call`s;
- is `#[cooperative]`.

### A safe kernel's shared memory

A safe kernel may use the variables of its blocks' shared memory, `let tile: shared<[f32; 256], 16>`, and the launch's,
`shared<[f32]>`, by `ld.shared` and `st.shared`, plain or `.weak`, and wait at `bar.sync(0)` and `barrier.sync(0)`,
`.cta` or not, the latter `.aligned` or not, or at a barrier of another number to 15, `bar.sync(15)`. With no count,
each waits for every thread of the block, and as the threads pass the same barriers in turn (`Barriers.in_turn` of
`lean/Kernite/Phases.lean`), the block waits at one at a time, of one number. A barrier in a register, or a count, is
refused: ``waits at a barrier that no constant names, or for a count of threads``.

- An address is worked out from a variable, `mov.u32(base, tile)` then `mad.lo.u32(at, t, 4, base)`, or names it,
  `[tile + 16]`, at a multiple of the bytes it moves from the variable's start. A number or a loaded address is not
  followed.
- Each access is inside its variable, by a compare or, for an index of the thread's or block's alone, counted up or
  down, `tile[ntid.x - 1 - tid.x]`, by its least and most over a block. Else the launch holds it:
  `256 >= grid.threads[0]`, `grid.shared >= 4 * grid.threads[0]`.
- A barrier splits a block's work into phases. In one phase, no two threads of a block may reach one byte of shared
  memory, one writing: write your own float, `bar.sync(0)`, read another's. kernite tells threads apart by how their
  addresses step from one to the next and by the compares that hold: under `setp.lt.u32(low, t, half); if low`, the
  threads below `half`, so a tree reduction is safe. Along y and z too: `tile[32 * tid.y + tid.x]` is each thread's
  own where the launch holds a row no wider than the step between rows, `32 >= grid.threads[0]`, and a block of one
  thread along an axis a write does not move along, `1 >= grid.threads[2]`, unless a compare keeps its threads to one
  index there. Steps that are no multiples of the least, or of two signs, are refused, but where the compares keep
  each index of both accesses under a most: then kernite tries each difference of two threads' indices, 65536 at most,
  whatever the steps, and asks no width of the launch where all are apart, so that a padded
  tile, `tile[130 * tid.x + 16 * tid.z + tid.y + 8 * j]` under `tid.x < 4`, `tid.y < 8` and `tid.z < 8`, is each
  thread's own. Two accesses whose bytes are all on one side of the other's over the block's threads are apart, each a
  stage of a pipeline, say: where no compare keeps an index from the last thread of its block, the launch holds it,
  `576 >= 16 * grid.threads[0] + 64 * grid.threads[1]`, but not where a launch on which each is made by two threads
  along an axis either moves along would not: that is a race. Variables never meet, nor two accesses of one thread, as
  along each axis the block has one thread or the compares keep both to one index: under `setp.lt.u32(first, t, 1); if
  first`, the first thread may write `tile[t]` and read `tile[0]`. A phase is every way between its barriers.
- Every thread of a block reaches each barrier, and as often: no barrier under an `if`, nor after a `ret`, `exit` or
  `trap` guarded by a number that differs between the block's threads; guard accesses with `if` instead. A guard on the
  block's index or the launch's numbers ends a block together. A jump on a number that differs between threads parts
  them until their ways meet, and no barrier is on those ways: a loop counted by `tid.x` has none inside; one every
  thread goes round as often may. One way going round again while another leaves and comes back from an outer loop parts
  them. A round's phase runs on into the next round's, so a round that writes then reads another's word ends with a
  barrier. A write at an address a loop moves, `tile[4 * t + k]`, is refused.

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

`tests/safe_gpu.rs` of `crates/kernite` holds each rule; `fixtures/safe_shared.rs` and `fixtures/safe_gpu_loops.rs` of
`crates/macros` run such kernels on the GPU.

### A safe kernel's warps

A safe kernel may work on a warp's registers together: `shfl.sync`, `vote.sync`, `match.sync`, `redux.sync` and
`elect.sync` of mask `0xffffffff`; `mma.sync` and `movmatrix`; `ldmatrix` and `stmatrix` of `.m8n8` of `.b16` in shared
memory. Each is proved as a barrier is, of the threads of its warp: every thread of its warp reaches it, as often, in
turn: unguarded, after no thread of the warp may have ended, on no way that parts the warp. The launch gives whole
warps, a multiple of 32 threads a block, else ``cuLaunchKernel: `warp_sums` works on the registers of the threads of a
warp together, [..]: `grid.threads` is [48, 1, 1]``. A thread past `n` works on with its warp, adding 0, and stores
nothing (`warp_sums` of `fixtures/safe_gpu_loops.rs`). Each row `ldmatrix` and `stmatrix` move is its thread's own
access of shared memory, and the addresses `.x1` and `.x2` do not use are held inside too.

What `vote.sync.ballot.b32` answers the threads of its warp have the same, and what an instruction on registers alone
works out from it and from common numbers. A jump on a compare of it parts a block by warps, and no warp, of any shape:
`setp.eq.u32(none, lanes, 0)` leaves a loop once no lane of the warp has work, though other warps go on (`warp_kinds` of
`fixtures/safe_gpu_loops.rs`), and past `if none { bra(done); }` a warp skips together what none of its lanes needs.
What `vote.sync.any.pred` gives is no number, and is not followed.

A compare parts a block by warps, and no warp, where each warp is of one row: a compare of the index along x with a
multiple of 32 of what is the same for the threads of such a warp, as `setp.ge.u32(later, t, 32)` where `t` is `tid.x`;
or a compare of what is the same for them alone, as of `tid.y`. Past it, the warps that take one way work together as
every thread of a block does: the first warp of a block adds the warps' sums while the others jump past it
(`block_reduce` of `fixtures/safe_gpu_loops.rs`). The launch then gives whole warps along x, a multiple of 32 threads,
else ``cuLaunchKernel: `reduce` parts the threads of a block by warps, [..]: `grid.threads` is [16, 2, 1]``. A compare
with 16, or one that is not of the index, parts a warp: `` `shfl.sync.bfly.b32` is on the way of a jump that not every
thread of its warp takes alike, [..] ``. A barrier past such a compare is still refused, as a thread of its block does
not reach it.

Lean proves, in `lean/Kernite/Phases.lean`, that two threads of a warp of one row are on one side of 0 in such a
compare, so take one way from it, and that the warp's threads then pass the instructions of a warp's, with the
barriers, in turn, as a block's threads pass the barriers; it checks from the certificate the compares, where a warp
parts, and that the launch gives whole warps, along x where a compare parts a block by warps. It takes the threads of a
warp that vote in the same round of each loop to have the same answer, as PTX says, and checks that each such number is
given where the warp's threads all come as often, from numbers they have the same.

### A safe kernel's common numbers

A jump on a number that kernite does not work out parts the threads of a block, as each may have its own, and a
barrier past it is refused. One that every thread of the block has the same does not part them. kernite takes for such
a number, a common one,

- a plain load of the block's shared memory, `ld.shared`, at a place of its variable that is the same for its threads:
  a constant, or what is worked out from the block's index, the launch's numbers and common numbers;
- what an instruction on registers alone, as `div` or `mul.hi`, works out from such numbers;

where every thread of the block, and of its warp, runs it as often, in the same round of each loop around it:
unguarded, and on no way that parts them. The first thread loads a count of the block's work and puts it in shared
memory; past a barrier, each thread loads it there, and goes round a loop as often as it says, with a barrier in each
round (`counted_exchange` of `fixtures/safe_gpu_loops.rs`). A load at a place of each thread's own, a strong one,
`.relaxed`, one under a guard, or one on a way that parts the block gives a number of each thread's own, and a barrier
past a jump on it is refused as before: `` `bar.sync` is on the way of a jump that not every thread of its block takes
alike, [..] ``. kernite follows the kernel again where it took a number for a common one and its threads do not all
run the instruction that gives it as often.

Between two barriers no thread of a block writes what another reads (A safe kernel's shared memory), so the threads
that load one place there load the same bytes, and an instruction on registers gives the same for the same numbers.
That is what kernite trusts, as it trusts what a jump's compare is worked out from: `Grid.Decided` of
`lean/Kernite/Certificate.lean` takes threads of one block for which the numbers a common number is worked out from,
and the rounds of each loop around where it is given, are the same, to have it the same. Lean proves the rest, in
`lean/Kernite/Phases.lean`: that the threads of a block, or of a warp, run each instruction that gives one as often,
in turn, with the same numbers it is worked out from, so that they have it the same, and that a jump on it then takes
them one way, as a jump on the block's index does. It checks from the certificate where each is given, and what it is
worked out from.

### A safe kernel's atomics

A safe kernel may reach memory by atomics: `atom` and `red` of global or shared memory, and `ld` and `st` that are
`.relaxed`, `.acquire` or `.release`, which PTX calls strong, with any of their operations, `.add`, `.min`, `.exch`,
`.cas` and the rest, and orders, `.acq_rel` too. A fence, `membar.gl` or `fence.sc.gpu`, reaches no memory, and is safe.

- An atomic of global memory is of scope `.gpu` or `.sys`, or of none, which is `.gpu`: threads of two blocks are no
  atomics to each other at `.cta`, nor of two clusters at `.cluster`. One of shared memory is of any scope.
- An atomic is checked as a load or a store is: whole elements, at an address worked out from a pointer, at a multiple
  of the bytes it moves, inside the memory lent; `atom` and `red` write, so through a `*mut` pointer. A vector,
  `red.global.add.v4.f32`, is an atomic of each element, and asks the launch for its memory at a multiple of its bytes.
  What an atomic loads is any number, as a loaded one is, so a count's `atom.add` may give each thread a place of its
  own in memory that atomics alone reach (`append` of `fixtures/safe_gpu_loops.rs`).
- A pointer whose memory an atomic reaches is reached by atomics alone, each of whole elements, at a multiple of an
  element's bytes: the threads may then reach one element together, at any index the compares keep inside, a
  histogram's bin (`histogram` of `fixtures/safe_gpu_loops.rs`). A plain load or store of that memory is refused, as
  another thread's atomic may write it at once. A `*const` pointer that an atomic load reads is read as by any load.
- In shared memory, two atomics of as many bytes may reach one word between the same barriers: a block's threads add
  into one word by `red.shared.add.u32` (`block_sums`). A plain access of it there, or an atomic of other bytes, is
  refused.

Lean proves that where two threads reach one byte, one writing, with no barrier between in shared memory, both are
atomics that reach its element whole, which PTX's memory model orders: two morally strong accesses. The certificate
says which pointers atomics alone reach, and which accesses are atomic.

### A safe kernel's early start

kernite-cuda starts each kernel as the grid before it on its stream ends, and the kernel waits for that grid,
`griddepcontrol.wait`, before it reaches global memory: PTX returns from the wait once the grids before have ended and
what they wrote is seen. A safe kernel may wait on its own, after what reaches no global memory, its index and compares
say, and let the grids after it start, `griddepcontrol.launch_dependents`, which waits for nothing. Both need `sm_90`.

- Where a wait comes before each access of global memory, on every way to it, the listing says so over the `.entry`,
  `// Waits for the grids before it, at griddepcontrol.wait, before it reaches global memory.`, and `Module::load`
  puts no wait of its own first in it: what comes before its wait overlaps the grid before it (`add_one` of
  `fixtures/safe_gpu_loops.rs`).
- A wait under a guard waits for nothing kernite counts on. A kernel that may reach global memory before a wait, on
  one way, or that has no wait, is given a wait first as any other is.

Lean proves, in `lean/Kernite/Waited.lean`, that each access then has a wait before it on a thread's way from the entry,
and the certificate says where the kernel waits, and the places a wait comes before.

### A safe kernel's copies

A safe kernel may copy global memory to its blocks' shared memory, `cp.async.ca` of 4, 8 or 16 bytes and `cp.async.cg`
of 16, to `.shared` or `.shared::cta`, and wait for the copies: `cp.async.commit_group` puts those its thread started
since the last in a group, `cp.async.wait_group(n)` waits for each group but the last `n`, and `cp.async.wait_all`
commits and waits for all. They need `sm_80`. In a module of `#[kernite_macros::kernels]` the word is written raw,
`cp.r#async`, as `async` is Rust's keyword.

- A copy reads as a load does: whole elements inside the memory lent, at a multiple of the bytes it copies, and the
  launch holds the memory at a multiple of them where they are more than an element. It reads at a time kernite does
  not know, so from a `*const` pointer alone. It writes as a store of as many bytes does, inside its variable.
- A copy writes at any time until its thread waits for it. Until then no thread reaches its bytes: its own thread
  after the wait, another after the barrier after the wait, and the next round of a loop copies to them after the wait.
  A thread may read one group while a later one is in flight, after `cp.async.wait_group(1)`, where the later one does
  not copy to (`across` of `fixtures/safe_gpu_loops.rs`): at an address a constant apart, or all of whose bytes over
  the block are on one side of those of the copies, as two threads' are. A commit or a wait under a guard counts for
  nothing, and a thread ends with no copy in flight.

Lean proves, in `lean/Kernite/Copies.lean`, that each copy a thread has in flight, as its groups say, is one the
certificate says may be at the place the thread is at; that a thread that ends has none; and that no thread of its block
between the same barriers, nor a copy of another's, reaches a byte of one in flight, nor its own thread but where the
certificate says it is apart. The certificate says where the copies, commits and waits are, and the copies that may be
in flight at each place.

### A safe kernel's bulk copies

A safe kernel may copy global memory to its block's shared memory in bulk,
`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes`, which completes at an mbarrier of the block's, and
wait for the mbarrier, `mbarrier.try_wait.parity`. They need `sm_90`. The words are written `shared__cta` and
`mbarrier__complete_tx__bytes` (`tile_copy` of `fixtures/safe_gpu_loops.rs`):

```rust
let tile: shared<[f32; 256], 16>;
let bar: shared<[u64; 1], 8>;
setp.lt.u32(first, t, 1);
if first {
    mbarrier.init.shared__cta.b64([bar], 1);
}
fence.proxy.r#async.shared__cta();
bar.sync(0);
if first {
    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);
}
if first {
    cp.r#async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 1024, [bar]);
}
label(wait);
mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);
if !done {
    bra(wait);
}
ld.shared.f32(v, [mine]);
```

- An mbarrier is 8 bytes of a variable of shared memory that the instructions of mbarriers alone reach, at a constant
  place in it, a multiple of 8 bytes. One instruction sets it up, `mbarrier.init`, for one arrival, and in each of its
  rounds one arrives at it, `mbarrier.arrive.expect_tx`, expecting the bytes of the copies of the round. Each is of
  `.shared::cta`, an arrival `.release.cta` and a wait `.acquire.cta`, as they are with none.
- The first thread of a block, of index 0 along each axis, alone sets it up, arrives at it and copies, and sets it up
  at most once on its way: a compare keeps the rest from them, `setp.lt.u32(first, t, 1)` of `tid.x`. Along y and z the
  block has one thread, or a compare keeps the index to 0 as well. That thread fences what it set up,
  `fence.proxy.async.shared::cta`, `fence.proxy.async` or `fence.mbarrier_init.release.cluster`, and every instruction
  of the mbarrier comes after a barrier of the block that comes after both, on every way to it: else `` `mbarrier.
  arrive.expect_tx.shared::cta.b64` reaches an mbarrier on a way where no barrier comes after the first thread of its
  block sets it up, [..] ``.
- A copy reads, at a time kernite does not know, whole elements inside the memory of a `*const` pointer, from an address
  a multiple of 16 bytes from it, and the launch holds the memory at a multiple of 16 bytes. It writes some bytes, a
  multiple of 16, at a multiple of 16 bytes inside its variable, whose alignment is 16 or more; no two copies write one
  byte, and none an mbarrier. The launch holds the bytes that copies write, and mbarriers take, of its own shared
  memory, `shared<[f32], 16>`, as of any access of it: `grid.shared >= 1024`. No `cp.async` writes its variable:
  `` [..] copies to shared memory that a bulk copy writes as well, which kernite does not follow ``.
- Each thread waits for a round of the mbarrier, `mbarrier.try_wait.parity`, round a loop until the wait sees it
  complete, and out of it by a jump that the wait's result decides. The wait gives the parity of the round: 0 for the
  first, 1 for the next, and so on, as an even or an odd number of arrivals came before it on the thread's way, which
  must be one or the other on every way: `` `mbarrier.try_wait.parity.shared::cta.b64` waits for parity 0 of its
  mbarrier, where the round it waits for is of parity 1 ``. A loop that goes round an mbarrier's rounds goes round
  two of them, with a wait for each. A wait comes after an arrival of its round, and a wait that saw a round complete
  does not wait for it again.
- A copy writes until a wait sees its round complete: no thread reaches its variable but where such a wait comes
  before, and no thread ends before one, by a `ret` of its own or at the end of the kernel: `` `ret` ends its thread
  with a bulk copy, `cp.async.bulk`, in flight: [..] ``. In a round, a copy runs once, and the arrival expects the bytes
  of the round's copies: `` `mbarrier.arrive.expect_tx.shared::cta.b64` expects 1024 bytes of the copies that
  complete at its mbarrier, which copy 512 ``.
- An arrival or a copy arms the mbarrier for another round only past a barrier of the block that comes after the wait
  that saw the last complete: `` `mbarrier.arrive.expect_tx.release.cta.shared::cta.b64` arms its mbarrier for another
  round on a way where no barrier comes after the wait that saw the last complete ``.
- A copy writes by PTX's async proxy, and the threads reach what it wrote by the generic one, which a barrier alone does
  not order before the next copy: a load may still wait to read when its thread passes the barrier. So each thread that
  reaches what the copies write fences that, `fence.proxy.async.shared::cta` or `fence.proxy.async`, and then waits at a
  barrier, before another round is armed: else `` [..] arms its mbarrier for another round on a way where a thread
  reaches what its copies write with no fence, `fence.proxy.async.shared::cta`, and then a barrier after it ``.
- An mbarrier that has more than one arrival, or whose arrival or copy runs again on a thread's way, has rounds. Then
  every thread of the block comes to each of its arrivals and copies as often, in turn, as to a barrier, though the
  first thread alone runs them: else `` `mbarrier.arrive.expect_tx.release.cta.shared::cta.b64` is on the way of a
  jump that not every thread of its block takes alike, [..] ``. Each thread comes as often to where a wait goes on once
  it saw a round complete, and no other way comes there: `` `mbarrier.try_wait.parity.shared::cta.b64` goes on, once it
  sees a round of its mbarrier complete, to where another way comes as well ``.

An mbarrier of rounds may bring tile after tile to the same shared memory (`tile_rounds` of
`fixtures/safe_gpu_loops.rs`): each time round its loop, the first thread arms the mbarrier, every thread waits for
parity 0, reads its float and fences that, and all wait at a barrier; then the same again for parity 1, before the next
time round.

A block may ask to cancel the launch of a block of the grid that has not started,
`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128`, which needs `sm_100` and PTX
8.6. It writes its answer, 16 bytes, to shared memory as a copy does, and completes at an mbarrier, so kernite proves it
safe as one, with an arrival that expects its 16 bytes (`cancel_once` of `fixtures/safe_gpu_loops.rs`):

```rust
let answer: shared<[u64; 2], 16>;
if first {
    mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 16);
}
if first {
    clusterlaunchcontrol.try_cancel.r#async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);
}
label(wait);
mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);
if !done {
    bra(wait);
}
ld.shared.b128(r, [answer]);
clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, r);
```

- The answer is at a multiple of 16 bytes inside its variable, whose alignment is 16 or more: else `` `clusterlaunch
  control.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128` writes its answer outside its variable, or at
  an address that is no multiple of 16 bytes ``. An ask of the cluster's blocks, `.multicast::cluster::all`, is
  refused.
- `clusterlaunchcontrol.query_cancel.is_canceled.pred.b128` asks the answer, in a register, whether the ask canceled a
  launch: it writes its predicate alone. The threads of a block that load the answer have it the same, and so whether
  it canceled one, so a jump on it may pass a barrier (A safe kernel's common numbers).
- PTX leaves another ask undefined once one failed. A thread asks again only past a jump on whether the ask before
  canceled a launch, of what a load of its answer gave, that went the way where it did: `if !canceled { bra(finish) }`
  after `ld.shared.b128(r, [answer])` goes on where it did. The load comes after the ask on every way to the jump, and
  every ask writes its answer to one variable. Else `` [..] may ask to cancel a launch again on a thread's way that
  took no jump where the answer of the ask before said it canceled one, which PTX leaves undefined once an ask failed
  ``. Each round of the mbarrier is of the parity after the last, so a loop that asks round after round asks twice in a
  round of it, waiting for parity 0, then 1, and each thread fences its load of each answer (`cancel_all` of
  `fixtures/safe_gpu_loops.rs`).
- `clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128`, and of `y` and `z`, gives the index of the block
  whose launch the ask canceled, which PTX leaves undefined where it canceled none: on every way from the load of the
  answer that it asks of, a jump on whether the ask canceled one went the way where it did, else `` [..] asks for the
  block whose launch an ask canceled on a way from the load of its answer that took no jump where it said the ask
  canceled one, which PTX leaves undefined ``. The index is a number of each thread's own that the threads of a block
  have the same, which no compare bounds but one of its own: past a compare with `n`, the block does the work of block
  `b`, as `cancel_all` adds 1 at `b`. Two blocks may write one byte by atomics alone, as kernite does not know that
  the indices it gives two blocks differ.

PTX completes the mbarrier's phase once the arrival it expects has come and the copies have written the bytes it
expected, and a wait that sees it complete, `.acquire`, sees what they wrote. Its phases are of parity 0 and 1 in turn,
and a wait for a parity sees its phase complete once the mbarrier is in the phase after. Lean proves, in
`lean/Kernite/Mbarriers.lean`, `lean/Kernite/Rounds.lean` and `lean/Kernite/Certificate.lean`, the rest: that the
first thread of a block alone sets up, arrives and copies, and sets up at most once on its way; that on a thread's way
from the entry, an instruction of the mbarrier has a barrier before it that comes after the first thread set it up and
fenced; that each thread's way takes the machine of the mbarrier's rounds through steps its rules let it take, to an
access of a copy's variable only in a round that a wait saw complete; that a fence of the thread's for the async proxy
and then a barrier come between such an access and an arrival or a copy; that a copy in flight meets such a wait before
its thread ends; that the copies of one round write apart, and those of different mbarriers always, inside their
variable, and away from the mbarrier; and, where the mbarrier has rounds, that every thread of the block passes its
turns and the barriers in turn, and that the first thread runs each arrival and copy that it comes to. So the threads
are in one round at each barrier, and the first thread arms the next only once every thread saw the last complete and
reached no more of what it wrote. The certificate says where the mbarrier's instructions are, where each comes before,
and the rounds a thread may be in at each place. Lean proves as well that each ask to cancel a launch is a copy of an
mbarrier's, and that a thread's way from it to an ask, it or another, takes a way that the certificate says is where an
ask canceled one: a way of a jump on what a load of the variable every ask writes gave, which comes after each ask on
every way to the jump; and that each ask for the block whose launch one canceled comes past such a way of its load, on
every way from the load. That the jump goes that way where the answer the load gave says an ask canceled a launch, and
that the ask for the block asks of that answer, are what kernite reads of the kernel, which it trusts as it trusts what
a jump's compare is worked out from.

### A safe kernel's bulk stores

A safe kernel may copy its block's shared memory to global memory in bulk,
`cp.async.bulk.global.shared::cta.bulk_group`, commit the copies it started to a group, `cp.async.bulk.commit_group`,
and wait for the groups, `cp.async.bulk.wait_group.read` or `cp.async.bulk.wait_group`. They need `sm_90`. The words
are written `shared__cta` (`tile_store` of `fixtures/safe_gpu_loops.rs`):

```rust
st.shared.f32([mine], v);
fence.proxy.r#async.shared__cta();
bar.sync(0);
setp.lt.u32(first, t, 1);
if first {
    cp.r#async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);
}
cp.r#async.bulk.commit_group();
cp.r#async.bulk.wait_group.read(0);
```

- A copy writes whole elements inside the memory of a `*mut` pointer, from an address a multiple of 16 bytes from it,
  and the launch holds the memory at a multiple of 16 bytes. What other threads write is apart from it, as a store's
  is: where every thread copies the block's tile, a block has one thread. Its bytes are a number kernite knows, more
  than 0, and no other instruction reaches its pointer's memory: `` `ld.global.f32` reaches memory that a bulk copy,
  `cp.async.bulk`, writes, which that copy alone may reach ``.
- It reads as many bytes, from a multiple of 16 bytes inside a variable of shared memory whose alignment is 16 or more,
  which no copy writes, of `cp.async` or in bulk. It runs at most once on a thread's way: `` [..] may run again on a
  thread's way, round a loop ``.
- After each write of the variable, on every way, the writer's thread fences, `fence.proxy.async.shared::cta` or
  `fence.proxy.async`, before the block's barrier and before the copy: `` [..] copies from shared memory that a thread
  may write with no fence of its own after the write, [..] ``.
- A copy reads until its thread waits for its group, `cp.async.bulk.wait_group.read 0`, or `n` for all but the last `n`
  groups. The commit and the waits of `cp.async` count nothing of the bulk copies, nor theirs of `cp.async`'s. Its own
  thread writes nothing it reads before then, `` [..] may still read: `cp.async.bulk.wait_group.read` waits for it ``;
  another thread, nothing before the barrier after then. A thread may read it, and ends with no copy in flight.

PTX's async proxy reads a bulk copy's shared memory, and sees each write that a fence of the writer's thread,
`fence.proxy.async`, and then a barrier of the block or the copy itself come after; it reads until its thread waits for
its group, and what it writes to global memory is there when the grid ends. Lean proves, in `lean/Kernite/Copies.lean`
and `lean/Kernite/Certificate.lean`, the rest: that the groups of bulk copies are counted apart from `cp.async`'s, so a
copy in flight meets its wait before its thread ends; that no access of another thread meets it in flight, one of them
writing; that it writes its pointer's memory alone, at most once on a thread's way; that each write of what it reads is
fenced before each barrier and the copy; and that no copy writes what it reads.

### A safe kernel's clusters

A safe kernel may run its blocks in clusters of 1 to 8 along x, `#[reqnctapercluster(2)]`, and read the shared memory
of another block of its cluster. `cluster_ctarank` is a block's rank in its cluster, and `mapa.shared__cluster.u32`
gives the address in the block of a rank of a word of the kernel's shared memory. They need `sm_90`
(`cluster_swap` of `fixtures/safe_gpu_loops.rs`):

```rust
mov.u32(rank, cluster_ctarank);
sub.u32(other, 1, rank);
mapa.shared__cluster.u32(far, mine, other);
st.shared.f32([mine], v);
barrier.cluster.arrive.release.aligned();
barrier.cluster.wait.acquire.aligned();
ld.shared__cluster.f32(w, [far]);
barrier.cluster.arrive.release.aligned();
barrier.cluster.wait.acquire.aligned();
```

- A launch has whole clusters along x: `` `k` runs its blocks in clusters of 2 along x, `#[reqnctapercluster(2)]`, so
  its grid has a multiple of 2 blocks along x: `grid.blocks` is [7, 1, 1] ``.
- A barrier of the cluster is an arrival, `barrier.cluster.arrive`, right before a wait, `barrier.cluster.wait`, each
  `.release` and `.acquire` or with no word of its order, under no guard. Every thread of the cluster reaches it as
  often: a jump on a compare of `cluster_ctarank`, which the threads of a block take alike, keeps some of them from it,
  `` [..] is on the way of a jump that not every thread of its cluster takes alike, [..] ``. Its wait is a barrier of
  the block as well.
- A block reads another's by a plain load, `ld.shared::cluster`, at an address that `mapa` gives: whole elements inside
  a variable of the kernel's shared memory, at a multiple of their bytes, of a block whose rank is in its cluster,
  `` [..] reaches the shared memory of a block at a rank outside its cluster, whatever the launch is ``. A store or an
  atomic there is refused.
- A barrier of the cluster comes before the load on every way, so that the other block has started, and after it on
  every way to the end of its thread, so that the other block has not ended: `` [..] reads the shared memory of another
  block of its cluster on a way where no barrier of the cluster comes after it before its thread ends, so that the
  block may have ended ``.
- No thread of the cluster writes what it reads between the same barriers of the cluster, and no copy writes it.

PTX's memory model makes what a thread writes before its arrival seen by what each thread of the cluster reads after
its wait, and a block's shared memory is there from the block's start to its end. Lean proves, in
`lean/Kernite/Phases.lean` and `lean/Kernite/Certificate.lean`, the rest: that the threads of a cluster pass its
barriers in turn, as a block's threads pass the block's; that a load and each write of what it reads are past other
barriers of the cluster; that on its thread's way a barrier of the cluster is passed before the load and another after
it, which every thread of the other block passes as well; and that no copy writes what it reads.

### A safe kernel's writes

The certificate of a safe kernel on a grid, of the GPU's or of x86, says which memory the kernel writes each element of,
below a bound the launch gives: that of a `*mut` pointer, or a `&mut` slice, that each thread stores a whole element of
at its index along x, `ctaid.x * ntid.x + tid.x`. kernite looks for it in every such kernel, and the kernel, its listing
and its launch are as they were. For `saxpy` the certificate says `covers := [⟨2, 22, [⟨1, [.launch (.param 3)]⟩],
[..]⟩]`: each element of `y` below `n` is written, by the thread of its index, on a grid of as many threads along x.

- The store is the first plain one of the pointer at the index, `st.global.f32([at_y], v)` past
  `mad.wide.u32(at_y, i, 4, y)`; an atomic is not one.
- The bound is the first that holds of the numbers of the launch's that the kernel compares the index with, `n` of
  `if i >= n { ret(); }`, or of `if i < n` over the store, and the elements of the memory, `y.len`.
- No thread whose index is below the bound ends before the store: each place on its way there has a way on, and an end
  under a guard, `@p ret`, there ends only a thread whose index is not below the bound, as the way on from it says. A
  kernel that may end such a thread before the store, at `if i >= m { ret(); }` of another `m`, or under a guard that
  kernite does not follow, writes no memory each element of that the certificate says.

Lean proves, in `lean/Kernite/Certificate.lean`, `Grid.covered`: on any launch, for each element `i` below the bound
and below the threads of the grid along x, the grid has a thread whose index is `i`, and each way of it from the entry
to where it ends comes to the store, which writes element `i`. That an end under a guard ends its thread only where
what the way on from it says fails is what kernite trusts, as it trusts what a jump's compare says. A thread that never
ends writes nothing: the claim is of the threads that end.

## What a GPU kernel's memory moves

Memory serves a warp in sectors of 32 bytes. The comments before each kernel's `.entry` say what each `ld`, `ldu`, `st`,
`atom`, `red` and `cp.async` of global memory moves, for every kernel, `unsafe` or not, so that a change that moves more
shows in review; no code changes. For `saxpy`:

```
// A warp of 32 threads moves, in sectors of 32 bytes:
//   x: ld.global.f32 %xi, [%at_x]: 4 sectors for 128 bytes, all used
//   y: ld.global.f32 %yi, [%at_y]: 4 sectors for 128 bytes, all used
//   y: st.global.f32 [%at_y], %yi: 4 sectors for 128 bytes, all used
//   x: each byte is read at most once
//   y: each byte is read at most once
```

- A line names its pointer, `x: `, where kernite knows one, then the instruction, the sectors a warp reaches, the bytes
  used and the share: `all`, `half`, `a quarter` .. `a thirty-second`, `11 sixteenths`. `[x + i * 32]` is
  `32 sectors for 128 bytes, an eighth used`; `[x + i * 4 + 4]` moves 5 sectors. A pointer's line says how often a byte
  is read at most, `once`, `twice`, `3 times`, and by whom where not each thread alone: `by every block`,
  `by every thread of a block`, `by every thread`. A call passed a pointer's address is `x: call (%w), peek, (%at): not
  counted, as kernite does not follow a function a kernel calls`.
- In a loop: what moves each time round the innermost loop and how far the address moves, `4 on`, `32 back`,
  `` `4 * n` bytes on ``, `the same each time round`, then each outer loop, `128 on round the loop around it`, and
  `some times round` for an access a jump may skip. A warp whose start in a sector changes each round gives a range,
  `4 to 5 sectors for 128 bytes each time round, 4 on`. Loops are followed as an x86 kernel's are; where not, the line
  says why: a number that does not step evenly, depends on the way, goes on from where a loop left off, is loaded in the
  loop, or a thread-to-thread step that changes each round, `j * tid.x`. A loop a jump enters in its middle gives the
  one line `kernite does not follow a loop that a jump enters in its middle: what its memory moves is not counted`. A
  load no way reaches has no line; a guarded `ret` is no jump.
- Taken as given: a warp is 32 threads of consecutive `tid.x` that all run the access, guarded or not, and blocks are
  whole warps; a copy reads all it may; a warp starts at a multiple of 32 bytes from its pointer, past the bytes the
  kernel adds, unless kernite knows better (a start that moves by no multiple of 32 bytes from block to block is not
  counted, and says so); threads that load at one address with no `tid.x` in it see one number, so
  `[bank + sl * size + i * 4]` after `ld.global.s32(sl, [slots + ctaid.x * 4])` counts as at a pointer, and such a
  number does not wrap (signed instructions on it are followed as unsigned; no safe kernel reaches memory at it, and its
  pointer is not told how often a byte is read); each pointer is to memory of its own, reached by no other address; no
  worked-out number wraps, and one that wraps on every launch, `i - 1` with `i` 0, is not followed.
- Sectors are as NVIDIA's Best Practices Guide says and Nsight Compute counts: a test of `examples/my-app` holds
  `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `_st`, `_atom` and `_red` and the requests to the listing under
  `ncu`. Stores, atomics and reductions are exact; a load may count up to one sector a warp fewer, where warps share a
  sector.
- Not counted, with why: an address from what each thread loads (a gather), a loaded pointer
  (`a value loaded from memory`), a function's result, a guarded instruction, `tid.y`, an instruction not followed, a
  number, a product of the thread's and the block's index, a step the launch gives or loads, a generic address, memory
  the module declares, `wmma` (``not counted, as kernite does not count what `wmma.load` moves yet``). Such a pointer,
  and one with loads stepping differently, starting apart by a launch number, at loaded numbers, read by several blocks,
  or loaded in a loop (`a load of it is in a loop, and kernite does not know how many times a thread goes round it`), is
  not told how often a byte is read. No line: `prefetch`, `prefetchu`, `applypriority`, `discard`, textures and
  surfaces, local and constant memory.

A test holds a kernel to its report with a function of its own, reading the module's `PTX`; kernite has no item for it:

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

`once(held::PTX, "whole", "q")` is `Ok` where each access of `q` uses all it moves and no byte is read twice, else what
the report says: `ld.global.f32 %v, [%from]: 32 sectors for 128 bytes, an eighth used`,
`each byte is read at most twice`, or ``the report says nothing of `q` ``.

### Shared memory's banks

Shared memory is 32 banks of 4-byte words in turn; a warp's access passes once per word of a bank at most. A 32 by 32
float tile read down a column, `tile[tid.x * 32 + j]`, passes 32 times; padded to 33, once. The listing says so for each
`ld`, `st` and `ldmatrix` of shared memory, after global memory:

```
// A warp of 32 threads reaches shared memory, in 32 banks of 4 bytes:
//   ld.shared.f32 %v, [%a]: 32 times through the banks, 31 bank conflicts
//   st.shared.f32 [%b], %v: once through the banks
```

- In a loop: `32 times through the banks each time round, 4 on, 31 bank conflicts`. 16 bytes a thread side by side pass
  4 times, 8 bytes twice, with no conflict.
- The counts are an RTX 3050's, `sm_86`, as Nsight Compute counts: 4 bytes a thread or fewer is served whole, 8 bytes as
  two half-warps, 16 as four quarters; a load serves two neighbouring parts as one where each passes twice at most;
  `ldmatrix` serves each matrix's 8 rows alone; conflicts are the passes past the fewest the words need, one per 32. A
  test of `examples/my-app` holds `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum`, `_st.sum` and the
  `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_*` counters to the listing, exactly.
- Counted: an address that steps with the thread's index from a start the same for each thread, `tile` or a number. An
  access of 1 or 2 bytes is counted where it passes as often wherever in a word the warp starts. Not counted, with why:
  what is not followed, a step the launch gives, `ldmatrix` at a generic address. A generic load or store is counted
  with global memory; `atom`, `red` and `cp.async` into shared memory have no line.

## A GPU kernel's lines

A module's PTX names each instruction's line of Rust, for Compute Sanitizer and Nsight Compute. `.file` names each file
by `file!()`'s path, as `--remap-path-prefix` remaps it, with `"` and every byte that is not printable ASCII as `?`.
`.loc FILE LINE COLUMN` comes before each instruction whose place changes: the last word of its name, `f32` of
`ld.global.f32`; a guarded one at its own; a helper's at the helper's; the parameter loads and the last `ret` at the
kernel's name. `ptxas` writes the same code; kernite-cuda keeps the lines by `CU_JIT_GENERATE_LINE_INFO`, so memcheck
says `in lib.rs:12` and `ncu --page source --print-source cuda,sass` shows Rust beside SASS. `ptx_str` and `x86_str`
write none, nor does an x86 listing.

## A graph of calls

`kernite-graph` runs calls at places, the threads of some CPUs or a GPU's stream, each saying what memory it reads and
writes; which waits for which follows from that. One graph has any kernels and the copies between them (from [its
README](crates/graph/README.md)):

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

The fills run at once; the first copy waits for both; the kernel and the second copy wait on the GPU, with no thread
waiting; the sums wait for the second copy and run at once.

- A call waits for each call before it that writes what it reads or writes, or reads what it writes, and for the calls
  before it at its own place; for nothing else. The result is that of the calls made in order. The tests draw graphs at
  random and hold each to that.
- A call written gives a `Call`, of the graph's page alone, which a call written after it may be after as well as those
  it must wait for: `let set = gpu0.call(..); cpu1.after([set]).call(..)`, for what memory of the graph does not say,
  state a closure holds say. A wait more never lets two calls run at once that would not, and as a call is after calls
  written before it alone, none waits for one that waits for it. A call after one of another graph or page, or one that
  `g.clear()` dropped, fails each run of the page: `.. a call it is after is not of the page's calls`.
- `cpu0.labeled("qkv")`, or `labeled(format!("qkv of layer {layer}"))`, labels a call, and `calls!` labels each by its
  function. `g.calls()` lists the page's calls in order, each with its label, where it is written, its place and the
  calls of other places it waits for, none that another of them has; `g.dot()` draws them in Graphviz's DOT.
- A graph owns or borrows its places and memory, `g.cpu(cpu0)` or `g.cpu(&mut cpu0)`, until dropped; one that borrows
  nothing is `Graph<'static>`, for a struct. A place or memory of another graph makes each run fail with no call made:
  `the call at src/main.rs:20:9: the memory is another graph's`. A graph stays on its thread.
- A graph holds what its calls use, `Graph::new().with(model)`, and lends it them: `g.write(|model, g| ..)` writes calls
  whose closures borrow it, `let w = &model.weights; gpu0.call(g, &mut y, move |y| k.scale(.., &w.norm, y))`, in a graph
  of `'static`, which a struct has, with no `Rc` of each thing a call uses. `g.env()` reads it, `g.env_mut()` changes
  it, and drops the calls of each page first. Rust refuses a closure that keeps what `write` lends past it.
- `Cpu::on(&[0, 1, 2, 3])` makes calls one at a time on a thread of its own on the first CPU.
  `cpu0.grid(blocks, threads)` is a `'static` grid with a thread on each of its CPUs, the place's thread first, for a
  launch: `cpu0: unsafe { kernels::normalize(cpu0.grid(1, 4), &raw mut x, &raw mut sums, n) }`. Waiting threads spin 200
  µs, then sleep; `.spin(time)` changes it. A place's thread, as a grid's, keeps the vector units on as it spins.
  `Cpu::on` refuses a CPU the thread may not run on, one given twice, and none.
- `Gpu::new(&cuda)` is the null stream; `unsafe { Gpu::stream(&cuda)? }` a stream of its own, running beside the others
  (`unsafe`: the graph does not see memory outside it, as a buffer in a `RefCell`). Calls there are made in order on the
  graph's thread and have ended when the GPU has done their work; one waiting on another stream of the GPU is made at
  once and the GPU waits. A CPU call waiting on a GPU one begins when the graph's thread has seen it end: that thread
  polls, so give it a CPU no place has. `Queue` is the port another device implements, for `Graph::default()`.
- `g.memory(x)` takes a slice (of a `Vec`, or `&mut x[..]`), a `Buffer`, `'static` `Unified` memory, or `Common` memory,
  as it is, boxed or lent, `g.memory(cuda.alloc::<f32>(n)?)?`: what `Holds` memory, which another crate's owner
  implements as `DerefMut`. `Common::new(Some(&cuda), n)?` is page-locked, `Common::new(None, n)?` the host's alone, so
  one graph runs with a GPU or without. A CPU call is lent slices of `Send + Sync` elements; a GPU call is lent
  `Part`s, and slices. Errors: `the memory is on another GPU than the call is at`, `the memory is the host's alone`.
  Between runs, `x.host(&g)?` and `x.host_mut(&g)?`. Memory no call writes may stay outside the graph, by reference.
- `calls!`: `place: f(args)`. `&x` lends to read, `&mut x` to write, all or a part, `&x[..500]`; `&mut layers[0][..]` is
  all of `layers[0]`; `&raw const x`, `&raw mut x[500..]` give the address, for an `unsafe fn` kernel in `unsafe {}`.
  Other arguments are `Copy` values, worked out once when the call is written. The receiver of a method is borrowed
  then. A call returns `()`, `Result<(), E>`, or a value into an element, `sums[0] = cpu::sum(&y[..500])`. Any function
  is called so: `disk: file.read_exact_at(&mut x[..n], 0)`. Rust's borrow check holds the calls,
  `cpu0: copy(&x[..10], &mut x[10..])` is refused, at the tokens. A part past the memory is an error when the call is
  made: `a part from element 500 up to 1001 of memory of 1000 elements`. A call by hand:
  `cpu0.call(&mut g, (&x, y.part_mut(..4)), |(x, y)| ..)`, `&x` all of `x` to read and `&mut x` to write, nesting
  tuples past 12 parts. `y.part_mut(..).split_at(4)` is two parts of `y`, for one call
  to write both, or to read one, `Read::from(part)`, and write the other. The crate needs a dependency named `kernite-graph`, not renamed.
- `g.run()` makes the calls written so far and returns when the last has ended; each run starts from the first call, on
  what the last run and the host left. An error ends the run, the calls begun finish, and the error names the call:
  `the call at src/main.rs:20:9: ..`. A panic ends it too and goes on in the graph's thread. The graph runs again after
  either. An error of a labeled call says the label after where it is written, `the call at src/main.rs:20:9 (qkv of
  layer 3): ..`. `g.clear()` drops the calls of the page the graph is at and keeps places and memory, so loading calls
  run once and others are written after. `g.replace(&mut x, memory)?` drops the calls of each page, as
  `g.clear_pages()` does, then what `x` was, and `x` is `memory` from then, of its own length: a buffer made larger for
  a long input, and smaller after. Another graph's memory is an error that changes nothing. Lean proves, in
  [`lean/Kernite/Graph.lean`](lean/Kernite/Graph.lean), that a run's calls and the host reach only memory the graph
  holds, whatever a program does, pages and all.
- `g.turn(page)` turns to a page of calls, page 0 at first, and gives whether it has any: the graph keeps the calls of
  each page apart, those written go to the page it is at, and a run makes those alone, with the marks of its queues'
  calls that its first run made. So a program whose runs are of a few kinds writes each once, a decoder's step of each
  count of tokens say: `if !g.turn(tokens) { write(&mut g, tokens) } g.run()?`. A call of another graph's memory fails
  the runs of its page alone.
- `g.run_timed()` gives a `Timing` a call, in the order they began: where it is written, its label, its place's number,
  its begin and end since the run began. A GPU call begins when made and ends when the graph's thread saw its work
  end.
- On two Xeon E5-2680 v4 and a GTX 1050: a run of 1 CPU call 0.6 µs, of 100 1.2 µs; a call in a chain across sockets 0.3
  µs; a run of 1 GPU launch 5.2 µs (5.1 by hand), of 100 196 µs (191); launch and CPU call by turns 1.8 µs a call, two
  streams 2.3 µs; writing a call 0.6 µs.

## A graph's engine

`kernite-graph-engine` gives a program that has the machine to itself a place on each socket, a thread on each core, and
memory near each, and adds up what the calls take:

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

- `nodes::<2>()` is the first two NUMA nodes with a CPU the thread may run on, or the one node split in two by cores (an
  error where a part has none). A node has its number, its cores (each its CPUs), and its memory. With no NUMA facts,
  all CPUs are node 0; with no core facts, each CPU is a core. `node.cores.truncate(8)` uses fewer. `node.spare()` takes
  the last core's other hyperthread, or that core, for the thread that polls a GPU.
- `Engine::on(nodes, spin)` has `e.graph` and a place on each node, `e.cpus`, a thread on each core's first CPU,
  spinning `spin`. A GPU joins as any: `e.graph.queue(Gpu::new(&cuda))`.
- `node.zeros::<T>(n)`, `node.filled(n, value)`, `node.copied(&from)` take a `Near` on the node, whoever first writes
  it, in 2 MiB pages where there are; `T: Copy`, numbers for `zeros`. `g.memory(near)`, or `e.near(|node| ..)` for one
  on each node. Two `Near`s are a page apart and at different offsets in a page, against prefetch and 4K aliasing.
- The system is asked 256 MiB at a time, or more where needed, and backs it as written. A node that runs out ends the
  program, so asking past it is an error: `3221250048 bytes on node 1, which has 1073741824 left`; check
  `node.available()` before taking much to write later.
- `e.run()` adds to `e.profile`, if set, for each call name and place: count, wait before each, run time; displayed as
  milliseconds a run, longest first.

## Examples

- [`examples/my-app`](examples/my-app/src/main.rs) uses kernite as an outside crate would. CPU: safe `sum8`, `dot` with
  1, 4 and 16 accumulators (two spill), `count_bytes` by stack tables, safe `sum16` calling `sum8`, safe `gcds` of three
  slices calling Stein's recursive `gcd`, `histogram` in the module's memory, `weigh` by constant weights, safe `saxpy`
  and `stride_saxpy` on a grid, and `normalize` and `diffuse` matching the GPU's bit for bit. GPU: safe `saxpy`,
  `block_sums` of 256 and 1024 threads, `reverse_runs` in shared memory, safe `scale_f16`, `gcds` with a recursive
  `extern "ptx-func"` `gcd`, `histogram` in global memory, `weigh` in constant memory; `matmul` by `cp.async`,
  `ldmatrix` and `mma` for `sm_80`; `normalize` and `diffuse` cooperative for `sm_60`; `ask`, whose jobs the CPU answers
  while it runs, `sm_70`; and `gcds` on two CPU places and the GPU as one graph. GPU modules are files of their own,
  `include!`d, so PTX names their lines. Tests hold every kernel to a scalar reference bit for bit (tensor cores to
  integer products) and every listing to [`snapshots/`](examples/my-app/snapshots/).
- [`examples/microgpt`](examples/microgpt/src/main.rs) is Karpathy's
  [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95), a one-layer GPT on 32,033 names, on 25
  x86 kernels, 25 PTX kernels, and a Rust reference, all bit for bit, sizes and `exp`'s constants from one module of
  consts. It draws Python's Mersenne Twister weights and prints what microgpt.py prints: the same twenty names, the same
  loss at 998 of 1000 steps (at two the fourth decimal differs, `f32` against `f64`), held by
  [`fixtures/`](examples/microgpt/fixtures/).
- [`examples/matmul`](examples/matmul/src/main.rs): `sgemm` in x86 on the CPU's threads, `sgemm` in PTX, and `hgemm` of
  `f16` on `sm_80` tensor cores, `n` and `k` multiples of 8; held to scalar references and
  [`snapshots/`](examples/matmul/snapshots/), and timed in GFLOPS.

```
cargo run -p my-app
KERNITE_BLESS=1 cargo test -p my-app             # rewrites the snapshots after a deliberate change, for review
cargo run --release -p microgpt                  # x86; `-- gpu` for PTX, `-- reference` for plain Rust
cargo run --release -p matmul -- cpu             # on 1, 6 and 12 threads, those the machine runs
cargo run --release -p matmul -- gpu 1024 4096   # on the GPU, at these sizes
```

## Layers

Each crate depends only on the layers inside it; `crates/kernite/tests/architecture.rs` checks it.

| layer | crate | what it knows |
|---|---|---|
| entities | `kernite-core` | programs over variables and over registers |
| language | `kernite-lang` | kernels in Rust's syntax: parsing, evaluation, the `Target` port |
| entity service | `kernite-compile` | the allocator: liveness, registers, spills, the frame; which items every path runs; the whole numbers variables hold through loops; the proof that a grid's threads keep to their memory and the conditions it leaves on a launch; the `Machine` and `Spill` ports |
| use cases | `kernite-build` | a module: ABIs, its rules, compiling each function; the ports a machine implements |
| adapters | `kernite-x86`, `kernite-ptx` | x86-64: its instructions, SysV, Intel syntax; PTX |
| composition | `kernite` | which machine and syntax each kernel compiles with |
| delivery | `kernite-macros` | kernels as functions: `#[unsafe(naked)]` and the safe functions that call them, launchers of a grid or of PTX, `calls!` |
| runtime | `kernite-launch` | what a safe kernel's launch must hold, and its check; no dependency |
| runtime | `kernite-cuda` | the CUDA driver: GPUs, memory, unified memory, modules, launches, streams, events, graphs, profiling, peer copies; `f16`, `bf16` |
| runtime | `kernite-cpu` | an x86 grid's threads, their CPUs and parts of slices; a module's memory |
| runtime | `kernite-graph` | graphs of calls, CPU and GPU places, the `Queue` port |
| runtime | `kernite-graph-engine` | NUMA nodes, cores, places on them, near memory, profiles |
| kernels | `kernite-dense` | dense products of tokens each alone, the same bit for bit of any count of tokens; the exact most likely token of a vocabulary head |

## Guarantees

- Output is deterministic: no dependency outside the workspace; clippy forbids hash maps and sets.
- The macro's Rust needs no `allow` of a Rust lint but `improper_ctypes_definitions`, which the function it writes for
  an x86 kernel that takes a slice allows, and Clippy's `too_many_arguments`, which each launcher allows; a crate may
  `forbid` every other, `dead_code` say. Rust lints the kernel's names and code, none the macro adds.
- Every name the macro's Rust binds starts with `__kernite_`, so a module may have a const or static of any other name,
  `grid` say.
- Checking generated kernels is for the crates that hold them: snapshots of every listing, and runs against scalar
  references bit for bit.

## Commands

```
./make.py check     # formatting, clippy, every test, and the docs
./make.py fmt       # formats every crate
./make.py sanitize  # the GPU's tests under each tool of Compute Sanitizer
./make.py publish   # publishes each crate crates.io lacks at its version, one at a time
```

`sanitize` runs the GPU tests, doctests, examples and macro fixtures under memcheck (with leak check), racecheck,
initcheck and synccheck, and fails on any report but those tests make on purpose; it says each test it leaves out of a
tool, and why. First each tool must catch a fault of a kernite kernel made for it. synccheck 2026.4.0.0 does not report
a barrier some threads never reach. It needs a GPU, `systemd-run` (8 GiB a run), and Compute Sanitizer
(`$COMPUTE_SANITIZER`, `compute-sanitizer` on the path, or under `/usr/local`); about 35 minutes here.

kernite builds with Rust 1.100 and later, the workspace's `rust-version`. `make.py` runs under
[uv](https://docs.astral.sh/uv/).
