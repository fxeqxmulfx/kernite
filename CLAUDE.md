# kernite

kernite compiles kernels written in Rust's syntax, instructions over variables in a module that
`#[kernite_macros::kernels]` is on, to x86-64 assembly, as `#[unsafe(naked)]` functions in Intel syntax,
and to PTX for NVIDIA GPUs. [GUIDE.md](GUIDE.md) describes the language, the targets and the
guarantees: read it before changing what kernite does. It is written for agents, not people: each
rule once, in the fewest words, and a code block only for a form it shows nowhere else.

## Goals

Every change serves these ten.

1. **Zero cost.** A kernel runs as fast as the best code written by hand for it. kernite adds no
   check, copy or call at run time that the kernel does not ask for.
2. **Minimum code.** The least code that does the job: no rule written twice, no dead code, no
   type or function that only hands a value on. A change that deletes code beats one that adds
   it.
3. **The whole spec.** kernite takes all of each target's spec, x86-64-v3 and PTX's ISA, in every
   form, and refuses what the spec leaves undefined. Every rule GUIDE.md states has a test.
4. **Safe where it can be.** A kernel kernite can prove safe is called without `unsafe`, as in
   NVIDIA's cuda-oxide for SIMT, where each thread writes only its own part of the output. Where
   safety would cost speed, goal 10 grows the proof; where no proof can hold the fast form, zero
   cost wins: the call stays `unsafe`, and says why.
5. **Clean architecture.** Each layer depends only on the layers inside it, and a port belongs
   to the code that calls it. Every step leaves the architecture cleaner than it found it.
6. **The newest PTX.** What the newest PTX and `ptxas` refuse, kernite refuses at every version
   of PTX. What they take, kernite takes for the newest: an older `ptxas` or driver may refuse
   it, and kernite does not guarantee one. The code it writes keeps each module's `.version` the
   oldest that has its instructions.
7. **Nothing deprecated.** kernite refuses what a target deprecates, though its spec still has
   it: `shfl` and `vote` without `.sync`, which PTX deprecated in 6.0, say.
8. **Fast and deterministic tests.** A test gives the same result on every run, however busy or
   slow the machine is, and takes no longer than its work needs. It holds what happens, and in
   what order, by flags, barriers, events and what the system says of a thread: never how long a
   thing takes or how much CPU it uses, and it never sleeps for something to happen. A test whose
   result depends on timing is a bad test: it is rewritten, not given more room. What a thing
   costs is measured by a probe run alone, not by a test.
9. **Less public API, and more general.** The fewest public items that do the job, each as general
   as it can be: types, functions, macros, attributes, and the words the language adds to a
   target's. What a kernel or a program can write for itself, as fast and as safe, is an example
   in GUIDE.md, and no item. An item that a more general one covers, as fast and as safe, goes,
   and so does a second word for one thing. What a target's spec has is no API of kernite's: goal
   3 takes all of it.
10. **The proof grows with speed.** Where the fastest form of a kernel is one the proof cannot
    hold yet, the proof is extended, in Rust and in `lean/`, until it holds that form: a faster
    kernel is not written slower to be safe, nor `unsafe` to be fast. A form is measured first, by a
    probe run alone, and the proof grows only for one that is faster.

## Commands

- `./make.py check`: formatting, clippy on every target, every test, the docs, the Lean proofs of `lean/`, and Lean's
  check of the certificate of each safe kernel the tests build.
  Clippy and the docs run with Cargo's `build.warnings` set to deny: any warning fails the check, Cargo's own
  too, an unused dependency say. It passes before every commit. It takes a few minutes here.
- `./make.py fmt` formats every crate.
- `./make.py sanitize`: the tests and doctests that launch on the GPU, and the macro fixtures', under each tool of
  Compute Sanitizer, as GUIDE.md says. It needs a GPU, and takes about 35 minutes here.
- `./make.py publish` publishes each crate that crates.io lacks at its version, one at a time, those
  it needs first. Publishing is the user's call alone.
- While working: `cargo test -p <crate>`, or `cargo test -p kernite --test x86` (or `ptx`, `lang`) for
  the language through a target.
- `KERNITE_BLESS=1 cargo test -p my-app` (or `-p microgpt`) rewrites the snapshots of the listings,
  after a change to the generated code made on purpose, for the diff to be reviewed.
- Rust 1.100.0, edition 2024. `make.py` runs under [uv](https://docs.astral.sh/uv/), as every Python
  script does. A script kept as a file is Python, not shell.

## Layout

The crates are layers, each depending only on those inside it. GUIDE.md's "Layers" table says what
each knows. `crates/kernite/tests/architecture.rs` holds the rule of which may depend on which, of
every kind of dependency, and a new crate needs its line there. Change both when the crates change.
A new crate also needs a `README.md` with an example that `examples/readmes` runs, a line in the
list of crates in the repository's `README.md`, and a `LICENSE` that links to the repository's.
`architecture.rs` fails without them.

- `kernite-core`: programs over variables and over registers.
- `kernite-lang`: the language: tokens, the parser, values, the evaluator, and the `Target` port a machine
  implements.
- `kernite-compile`: the allocator: liveness, register allocation, spilling, and the frame's slots; the
  ports `Machine` and `Spill` a machine implements for it. It also says which items every path of a
  program runs, follows the whole numbers its variables hold through its loops, and proves that a
  grid's threads keep to their memory.
- `kernite-build`: what kernite does with a module of kernels, whatever machine compiles them: what
  its items are, the ports `Backend`, `Native` and `Device` a machine implements, and the use cases
  that call them. It depends on kernite-lang and kernite-compile.
- `kernite-x86`, `kernite-ptx`: each machine, `X86` and `Ptx`: its forms, the language's binding to it, its
  printer.
- `kernite`: which machine each kernel compiles with, `X86` or `Ptx`; kernite-build's use cases do the
  compiling. `kernite-macros`: the proc macros.
- `kernite-cuda`, `kernite-cpu`: what the generated code runs on: the CUDA driver, and an x86 grid's
  threads and module memory. Each depends on `kernite-launch` alone.
- `kernite-launch`: what a launch of a safe kernel must hold, and the check of it, which both make.
- `kernite-graph`: calls of kernels as a graph, at places on `kernite-cpu`'s threads and `kernite-cuda`'s
  streams, the two crates it depends on. `calls!`, which writes the calls, is kernite-macros'.
- `kernite-graph-engine`: a machine's NUMA nodes, a graph's places on them and memory near each, and what the
  graph's runs take. It depends on `kernite-graph`, and on the two that that does.
- `examples/my-app`, `examples/microgpt`, `examples/matmul`: kernite used as a crate outside it
  would be. Their tests hold each kernel to a scalar reference, bit for bit, and each listing to
  `snapshots/`.
- `lean/`: Lean 4 proofs that the rules kernite's proof of a safe kernel rests on are sound, and that a graph's calls
  and the host reach only memory the graph holds, each modeled beside the sentence of GUIDE.md it models. Core Lean
  only, at the toolchain `lean-toolchain` names. A rule added to the proof is added there too. `./make.py check`
  builds it, where no warning, `sorry` or axiom beyond Lean's own is taken.
- `examples/readmes`: runs the example of each crate's `README.md` and of the repository's as a
  doctest, all together, built against the crates as a crate of a user's is. kernite-cpu's,
  kernite-cuda's, kernite-graph's and kernite-graph-engine's cannot run in their own crates: they
  need kernite-macros, and `architecture.rs` lets none of them depend on it.

## Rules the code keeps

- The output is a function of the source alone. Clippy denies `HashMap` and `HashSet`, and nothing
  comes from outside the workspace: `Cargo.lock` has no `source =` line.
- The generated code changes only on purpose. Every listing in `examples/*/snapshots/` and
  `crates/kernite/tests/builder/` is compared byte for byte, and a refactor changes none of them.
- Errors are behaviour. Tests assert the text of many, and the `line:column` they point at; keep both.
  A new error says what is wrong where it can be mended, in GUIDE.md's words.
- What rustc can do, rustc does. The macros write the Rust so that rustc checks, works out and says
  all it can of it, whether a type is a number say, and kernite does none of it again. kernite does
  itself only what rustc cannot: reading a kernel and compiling it, and reading the text that
  `x86_str` and `ptx_str` are given, which no rustc reads.
- kernite supports only the newest Rust: the newest stable rustc, and a crate of the newest edition.
  An older rustc or edition may refuse the Rust the macros write: that is no finding, and no test
  builds with one.
- `unsafe_code` is forbidden everywhere but in kernite-cuda; in kernite-cpu's `affinity` module, which calls the C
  library to read and set the CPUs a thread may run on, in its `order` module, which calls ThreadSanitizer's runtime,
  in its `post` module, which lends a kernel that borrows from its caller to threads that outlast it, in its `split`
  module, which lends the threads of a launch parts of a slice, in its `Global::cells`, which reads the elements of a
  static kept as bytes for Rust to check at once, and in its test of where pages are, `tests/nodes.rs`; in
  kernite-graph's `cpu`, `gpu`, `graph`, `memory` and `queue` modules, which lend a graph's memory to calls on several
  threads and give the calls to threads that outlast it, and in its tests of a queue and a GPU, `tests/queue.rs` and
  `tests/gpu.rs`; in kernite-graph-engine's `near` module, which calls the C library to take memory on a NUMA node and
  gives it out, and in its test of which node memory is on, `tests/near.rs`; and in the examples, which call kernels.
  Each `unsafe` block says why it holds. kernite-cuda, kernite-cpu, kernite-graph and kernite-graph-engine keep lints of
  their own for this, as a workspace's lints cannot be eased for a part of a crate.
- Every public item has a doc comment: `missing_docs` warns, and `./make.py check` denies warnings.
- PTX: take what `ptxas` takes beyond PTX's ISA where it reads it as the ISA reads the rest. Refuse every
  value `ptxas` or the instruction would cut, every value the ISA leaves undefined, and anything that looks
  like a `ptxas` bug. A toolchain bug, a `ptxas` crash say, gets a sentence by the form in
  `crates/ptx/src/forms.rs`, naming the tool's version and the input.

## Tests

- Fakes or the real thing, never mocks. kernite-compile's `Toy` machine is a fake. The language's tests
  run on the real targets, through `kernite::x86_str` and `kernite::ptx_str`, in `crates/kernite/tests/`;
  kernite-lang may not depend on a target, even for its tests.
- A test kernel really compiles: each variable written before it is read, each operand one the machine takes.
- No sanitizer runs safe code. A kernel that kernite proves safe is held by its proof, and Rust with no `unsafe` by
  Rust: `./make.py sanitize` runs each tool over unsafe code alone, a kernel that is an `unsafe fn` and Rust's
  `unsafe`, and kernite writes no sanitizer's checks into a safe kernel.
- Tests that need `ptxas` (`$PTXAS`, the path, or `/usr/local/*/bin`), Nsight Compute's `ncu` (`$NCU`, the path, or
  `/usr/local/*/bin`, and the driver's leave to read the GPU's counters), Nsight Systems' `nsys` (`$NSYS`, the same),
  Compute Sanitizer (`$COMPUTE_SANITIZER`, the path, or `/usr/local/*/compute-sanitizer/compute-sanitizer`),
  `llvm-mc` (`$LLVM_MC`), GNU `as` (`$GNU_AS`), a clang with AddressSanitizer's, LeakSanitizer's or ThreadSanitizer's
  runtime (`$CLANG`, or the newest `/usr/lib/llvm-*/bin/clang` that has it), `strace` (`$STRACE`), Valgrind
  (`$VALGRIND`, or `valgrind` on the path), rust-analyzer (`$RUST_ANALYZER`, or the stable toolchain's, which the hover
  tests of kernite-macros ask what an editor shows), Lean's `lake` (`$LAKE`, the path, or `~/.elan/bin/lake`, for
  `lean/` and the tests of certificates) or a GPU skip where it is missing, and say so. This machine has them all: CUDA
  13.5 and an RTX 3050, `sm_86`, with 4 GB, whose counters a user may read.

## How to work here

- Change code in a git worktree of your own, under `.claude/worktrees/`, never in the main checkout,
  where the user and other sessions work. Reading the main checkout is fine.
- Commit after any progress: each piece that passes `./make.py check` gets its own commit. A message is
  a sentence of what kernite now does, in GUIDE.md's plain words, then a body that says what changed
  and why, wrapped at 72 columns, as `git log` shows, ending with the `Co-Authored-By` line.
- Don't push: that is the user's call. The reviewer merges into master what is ready, as REVIEWER.md
  says, and no one else does.
- Don't start a subagent, in any way: by the Agent tool, a workflow or a skill that starts one. Do
  all the work yourself, the searching and the reviewing too.
- Don't stop to ask. Choose the sensible default, say what you chose, and keep going. Ask only before
  something that cannot be undone or that leaves this machine.
- A crate's API may change where a task needs it. Make the least change that does the job, and keep
  no old form beside the new one.
- Write as GUIDE.md does: plain, short words, a value "known now" rather than at compile time, one
  thing a sentence. Doc comments, error messages and commit messages alike.

## Planning and review

Work is planned on [agent-kanban](.claude/skills/agent-kanban/SKILL.md), a task board in
`.kanban/board.db`, which git ignores. `agent-kanban guide` says how to use it.

- [DEVELOPER.md](DEVELOPER.md): a developer claims a task, does it on a branch of its own, and hands
  it in with evidence for each of its tests.
- [REVIEWER.md](REVIEWER.md): the reviewer merges it and approves it, or sends it back with what
  must change.

Each developer, and the reviewer, is a session of its own, which the user starts. They talk only
through the board: its tasks, hand-ins, verdicts and mail.

A bug found in kernite, in a review, a test or a task, becomes a task of its own on the board,
tagged `kernite`, with tests that show it, and a developer resolves it. The reviewer files it and
reviews the fix, and does not fix it. A developer who meets one outside its task does not fix it
there: its hand-in gives the smallest kernel that shows it, and any way around it the task took.

Notes for the work in hand, its design, plan and gate, live beside the board in `.kanban/notes/`,
never in the repository.

The reviewer merges only code that is 10/10, with nothing left to change. Anything less goes back
for polishing, with every finding listed at once, so that one more round can finish it.
