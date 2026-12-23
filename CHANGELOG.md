# Changelog

Every crate of kernite has the same version, and each release publishes all fourteen to crates.io. A release that may
break a crate built on the one before raises the minor version, as Cargo reads it: 0.6.0 may break what built with
0.5.0, and 0.3.2 may not break what built with 0.3.1. Unreleased is what master has that no release has yet, and a
release gives it its version.

## 0.11.0 (2026-12-23)

- Breaks: a safe GPU kernel whose mbarrier has rounds, tiles that bulk copies bring one after another to the same shared
  memory or asks to cancel a launch one after another, fences what it read of the last, `fence.proxy.async.shared::cta`,
  before the barrier that the next comes after. A bulk copy writes by PTX's async proxy, which a barrier alone does not
  order after the loads before it: on an RTX 5070 Ti, a kernel that waited at `bar.sync` alone gave wrong sums in 26 of
  78 launches beside other work, and in none with the fence. kernite proved such a kernel safe, and now refuses it:
  ``arms its mbarrier for another round on a way where a thread reaches what its copies write with no fence,
  `fence.proxy.async.shared::cta`, and then a barrier after it``.
- Breaks: a safe kernel's `cp.async` no longer copies to a variable that a bulk copy writes: it may still write past the
  fence and the barrier, beside the next bulk copy, which kernite did not see.
- kernite takes `setmaxnreg`, by which the warps of a block share out its registers as it runs, for the GPUs of
  `sm_100f`, `sm_110f` and `sm_120f`: `setmaxnreg.dec.sync.aligned.u32(40)` and `.inc`, in an `unsafe` kernel with
  `#[maxnreg(..)]`. It refuses one that PTX leaves undefined, a `.dec` to more registers than a thread has or an `.inc`
  to fewer, one that `ptxas` ignores, where it does not know how many a thread starts with, and one under an `if`, where
  `ptxas` would hold the warps that skip it to its registers as well.
- kernite-dense: `packed`, a module of `sm_90` with the fastest products of a prompt's tokens: `pack_rows` packs the
  BF16 rows once, as FP16 scaled by row, `pack_tokens` the tokens, and `gemm` multiplies them by FP16 sums, its stages
  filled by bulk copies. On an RTX 5070 Ti, with `pack_tokens` before each, 6656 rows of 2304 of 2048 tokens in 398 µs,
  158 TFLOPS, where `gemm_shared` took 733 µs, and of 512 tokens in 103 µs where it took 189; the error is a third of
  its, and a token's products are the same bit for bit in any batch.
- A safe GPU kernel: what `and` makes of a number known now, `and.b32(k, t, 7)`, is at most that number, with no
  compare; a compare of a sum bounds each index it adds, so that one, of `tid.x + 4 * tid.y`, tells the first thread of
  a block; and a bulk copy may write the launch's shared memory, `shared<[u32], 16>`, and an mbarrier be in it, which
  the launch holds to their bytes, `grid.shared >= 24576`. Each was refused.
- A safe GPU kernel: what `selp` chooses of whole numbers is any number, as what `div` works out is, which one compare
  bounds, whatever its predicate is of: `selp.u32(e, i, n, own)` then `setp.lt.u32(inside, e, n)` keeps out a load of
  the threads without `own`, where `own` is of several compares. It was refused.
- A safe GPU kernel: what `atom` gives a thread is any number, as GUIDE.md says it is, which a compare keeps inside
  memory: `atom.global.add.u32(place, [count], 1)`, and a store at `place` by an atomic, appends by a count. It was
  refused.
- A safe GPU kernel: the threads of a warp have what `vote.sync.ballot.b32` answers the same, and what registers alone
  work out from it, so that a jump on it parts no warp: a warp goes round a loop until none of its lanes has work, or
  skips what none needs, and `shfl.sync` and the rest may be on the way. It was refused.
- A safe GPU kernel: two accesses of shared memory that the compares keep apart ask nothing of the launch: of
  `tile[4 * tid.y + tid.x]` under `tid.x < 4` and `tid.y < 64`, a block of any width. The launch had to hold a row no
  wider than the step, `4 >= grid.threads[0]`.
- A safe GPU kernel: a number that only an instruction kernite does not work out reads may wrap, `mul.lo.u32(h, e,
  0x9e37_79b1)` that `shr.u32(h, h, 12)` cuts, as what that gives is any number. It was refused.
- kernite-dense: the feature `sm_80` builds `packed` for Ampere and the GPUs after it: `gemm` fills its stages by
  `cp.async` in place of bulk copies, and gives the same bits, in 1.16 times as long on an RTX 5070 Ti.
- kernite-graph: `Write::split_at` splits a part of memory in two, `x.part_mut(..).split_at(n)`, and `Read::from` makes
  a part that a call may write one that it only reads, so that one call reads a part of a memory and writes another.

## 0.10.1 (2026-12-13)

- A safe kernel's shared memory: two threads' accesses at addresses whose steps are not each past what the threads
  along the others add, a padded tile, `tile[130 * tid.x + 16 * tid.z + tid.y + 8 * j]`, are apart where they are for
  each difference of the threads' indices that the compares let them have, 65536 at most, where they were refused.
  Two accesses whose bytes over the block's threads are all on one side of the other's are apart where a compare keeps
  no index from the last thread of its block, as the launch holds, `576 >= 16 * grid.threads[0] + 64 *
  grid.threads[1]`, which the launcher checks, where they needed a compare, and where a launch on which each is made by
  two threads along each axis that either moves along holds it: so a pipeline's stages of the launch's shared memory
  are apart, and a thread's own read of one stage and its copies in flight to another.
- kernite-dense: `gemm_shared` multiplies the rows of `w` by tokens of `x` as `gemm` does, of blocks of 128 rows and
  128 tokens that stage both in shared memory, 3 steps of 32 values by `cp.async.ca`, and `ldmatrix`, each warp's
  copies between parts of its products: on an RTX 5070 Ti, 6656 rows of 2304 of 2048 tokens in 730 µs, 86 TFLOPS,
  where `gemm::<1>` took 955 µs of 6592, and 1024 rows in 126 µs where `gemm::<4>` takes 196 µs.
- kernite-cuda: `copy_beside` takes a stream that a copy beside before gave back by its drop, and queues behind
  what that one queued there, where it made a stream each time: the driver took 5 to 12 µs to make one, of the 34 µs
  that a copy of 4 pieces took to queue. A prompt of inkling-rs's that queues some 1600 copies beside its kernels took
  0.4% less time.

## 0.10.0 (2026-12-12)

- Breaks: a launcher's integer parameter is `impl Number<uN>`, so a value whose type Rust inferred from the parameter
  is written with its type, `s.parse::<u32>()?`; `Graph` has a third parameter, what it holds for its calls,
  `Graph<'env, Q, E = ()>`, and a place's `call` takes `&mut G`, `G: Writes<'e, Q>`, a graph or a `Writing`;
  kernite-cuda's `part` and `part_mut` give a `Result` in the place of an `Option`; `Graph::memory` and `replace` take
  what `Holds` memory, where they took a `DerefMut` to it.
- A GPU kernel's launcher takes any integer where the kernel takes an integer, `impl Number<u32>` for a `u32`: a
  `usize`, say, which the launch converts, and is an error where the type does not hold it, with no kernel run:
  ``cuLaunchKernel: `softcap` is given 4294967296 for `n`, which a u32 does not hold``, where `n as u32` cut it short. A
  float, a `bool` and a half are taken as before. What Rust inferred from the parameter's type it infers no more:
  `kernels.f(grid, s.parse()?)` is `s.parse::<u32>()?`.
- kernite-graph: a graph holds what its calls use, `Graph::new().with(model)`, and lends it them:
  `g.write(|model, g| ..)` writes calls whose closures borrow it, `&'e`, where a graph of `'static` took closures that
  borrow nothing, so that each call had an `Rc` of its own of what it used. The graph drops it after its calls;
  `g.env()` reads it, and `g.env_mut()` changes it once it has dropped the calls of each page. A call is written to a
  `Writing`, which `write` lends, as to a graph: `place.call(g, ..)` takes either, `G: Writes<'e, Q>`. No closure that
  `write` gives may keep the env, the `Writing`, or a call of what it borrows past `write`; rustc refuses each.
- kernite-graph: `&x` is all of memory `x` for a call to read, as `x.part(..)` is, and `&mut x` to write.
- kernite-graph: `g.memory(x)` and `g.replace(&mut m, x)` take a buffer, unified memory of `'static` and common memory
  as they are, `g.memory(cuda.alloc::<f32>(n)?)?`, where each was boxed: they take what `Holds` memory, a trait of the
  memory itself, a `Box` of it, a `Vec`, a `&mut`, and kernite-graph-engine's `Near`, which a type of another crate
  that lent memory as `DerefMut` implements as it implemented that. An array of its own holds none, since it would
  move: `` `[u32; 4]` holds no memory for a graph ``.
- kernite-cuda: `part` and `part_mut`, of a buffer, a part, a frozen or a unified memory, give a `Result` in the place
  of an `Option`: a range that ends past the end or before it starts is an `Error` of `part` or `part_mut` that says
  which elements of how many, `part: elements 3..10 of 8`, so that `xs.part(3..10)?` is what
  `xs.part(3..10).ok_or("past the end")?` was.
- kernite-cuda: `Grid::of(blocks, threads)` is a grid of `[usize; 3]` each, the counts a program works out: one past a
  `u32` is `u32::MAX`, which the launch refuses, ``cuLaunchKernel: `softcap` numbers its threads in 32 bits ..``, where
  `n as u32` cut it short.
- A safe GPU kernel may read at a number that two ways to a join leave different, where a compare bounds it: kernite
  follows it as any number not below 0, as it does a loaded one, where it took it for no number at all. A row loaded
  where a thread has one and a bound where not, joined, `min`, then compared, bounds each round's reads of a loop at
  once, where a load of it each round waited each round; an address that two ways leave different is still none that
  kernite follows. Lean's certificate already took such a number for one of its own, which each way to the join
  changes.
- kernite-graph: a call written gives a `Call`, by which one written after it waits for it as well as for those it must,
  `cpu1.after([set]).call(..)`, where no memory of the graph says that it must: a call that reads what a closure of
  another place's sets, say. A call is after calls written before it alone, so none waits for one that waits for it,
  and a wait more lets no calls run at once that would not; a call after one of another graph or page, or one that
  `clear` dropped, fails each run of its page. A call is labeled by `place.labeled(..)`, a `&'static str` or a
  `String`, `format!("qkv of layer {layer}")`, in the place of `place.named(..)`, which took a `&'static str` alone, and
  a `Timing` has the label, `label: Cow<'static, str>`, in the place of `name`. An error of a labeled call says the
  label, `the call at src/main.rs:20:9 (qkv of layer 3): ..`. `g.calls()` lists the calls of the page, in order, each
  with its label, where it is written, its place, and the calls of other places it waits for; `g.dot()` draws them in
  Graphviz's DOT. kernite-graph-engine's `Profile` adds up calls by their labels.
- kernite-dense, a crate of kernels of a model's decoder on NVIDIA GPUs, Ampere's and after, of `sm_80`: a BF16 matrix,
  as a checkpoint stores it, times tokens' f32 vectors each alone, normed by their rms or not, `gemv` on the CUDA cores
  and `gemv_mma` on the tensor cores, of 8 tokens as fast as one, each token's products the same bit for bit of any
  count of tokens; `gemm` of a prompt's tokens at once, of rows of any count of runs of 8 values, near the tensor cores'
  speed: a product of 6592 rows of 2304 values by 2048 tokens in 0.97 ms on an RTX 5070 Ti, 64 TFLOPS, where loads of a
  word at a time took 2.0 ms, and `gemm::<4>`, of 4 warps a block that split each row's values, of fewer: 64 rows of
  4608 values in 52 us, against 135 of a warp; `rms_norm`; and the most likely token of a vocabulary head, exact, as
  `softcap` and `argmax` give it of all the logits: a 6-bit sketch of the head, `sketch`, bounds each tile of 16 rows'
  logits, `sketch_input` and `screen`, `limit` keeps the tiles that may hold a token's greatest, `gemv_mma` sums theirs
  alone, and `best` picks it. A decoder that took them from its own crate of kernels decodes as fast: 119.0 tokens a
  second on an RTX 5070 Ti, against 118.9, and 389.6 where it takes 8 tokens each alone, against 389.4.
- Lean checks a certificate some 15 times as fast: `lean/` builds its modules as native code, `precompileModules`, which
  `lake lean` loads, where `lake env lean` ran each check in Lean's interpreter; and a certificate sets no limit of
  heartbeats, so that Lean reads a big kernel's whole. One of `gemv_mma` of kernite-dense took 87 seconds, against more
  than 1000, and 8 that Lean had refused at the limit pass. A sum that a launch must hold, one of a few, goes into a
  bound by the times of any of its products of a number of the launch's, not its first alone: of two such conditions
  kernite keeps the stronger, whose sum goes into the bound of the other's claim by another product, and Lean refused
  that claim of `gemv_mma` of two inputs, where kernite proved it.
- A safe GPU kernel may make a cache eviction policy, `createpolicy`, of each form, and load or store under one,
  `.L2::cache_hint`: a policy reaches no memory, `createpolicy.range` none at the address it takes either, and changes
  only how long L2 keeps bytes, never what an access moves. A decoder whose dense weights each token reads once, under
  `.L2::evict_first`, decoded 107.7 tokens a second on an RTX 5070 Ti, against 106.5, and its kernels that read little
  took less time: a short convolution 1.1 microseconds, against 1.4.
- A safe x86 kernel may prefetch at any address. `prefetcht0`, `prefetcht1`, `prefetcht2` and `prefetchnta` take an
  address, as `lea` does, and reach no memory at it, and x86 faults at no address a prefetch is given; so a kernel asks
  for a slice's bytes some way on, past its end too, with no compare, where the address had to lie inside the slice as
  a load's does. A prefetch's operand has no size before its brackets now, `prefetcht0([p])`, as `lea`'s has none.
  `clflush`, which faults where nothing is mapped, is checked as before. A kernel of NVFP4 experts that asks for the
  bytes 512 on as it reads each group's took 56 microseconds for one expert of a token on 13 cores of a Xeon E5-2680 v4,
  against 65, and one of MXFP8 experts 83, against 104.
- A safe kernel's loop may move a thread's part of memory by multiples of a step that holds what all of its digits add,
  the part's top, as a loop that writes the next row of a ring each round does, down from one row and round from the
  last past row 0: the top is the greatest number that divides the factors of the loops that move it by no whole grid of
  a digit, and the numbers the same for each thread that it divides move it by it too. A compare that keeps a loop's
  number above another keeps an address that goes down with it below where it is there, so that the rows of the ring
  round past row 0, `row + rows - j` past `if j > row`, ask the launch for `rows` rows and not for `row + rows`; and a
  compare that keeps the blocks that reach a pointer's memory to one index along an axis that its addresses have no
  index of keeps them apart along it, as it did along an axis that they have the thread's index of alone, so that the
  blocks of token 0 alone may keep a ring, past `if ctaid.z >= 1 { ret(); }`, where the launch was held to one block
  along z. A decoder's step of 8 tokens each alone wrote K and V into their caches and rings by a launch for each token,
  one after another, and writes them by one: 336 launches a step fewer, and 1.7% faster. Lean proves, in
  `lean/Kernite/Apart.lean`, that threads whose parts the loops move by multiples of the top reach no byte in common;
  its check of a certificate, `lean/Kernite/Certificate.lean`, takes each access's numbers that the top divides for such
  multiples, and its search, `lean/Kernite/Check.lean`, takes a loop's number above 0 out by a fact too, once and for a
  bound, where no thread's number below 0 is left, as kernite's does. A kernel that kernite proved before keeps its
  proof and what it asks.
- A wait that spins keeps the CPU's units of vector multiplies on: a kept thread's for its next launch, the caller's
  for its threads, a block's at a barrier, and a graph's place's, queue's and run's, by `kernite_cpu::pause()`, which is
  `spin_loop` and, on an x86-64 CPU with AVX, one 256-bit multiply. Such a CPU turns them off when no multiply has come
  for some hundreds of microseconds, and runs the next ones slowly until they are on again: on a Xeon E5-2680 v4, a
  launch of 14 threads took 92 microseconds when it came 0.2 ms after the last, and 117 when it came 4 ms after. A
  decoder whose NUMA nodes run a kernel of each token's missed experts between the GPU's took 114 microseconds for one
  where it takes 95 now, and decodes 1.4% faster. A 256-bit `xor` does not keep them on.
- A safe kernel's write whose digit along one axis, a thread's or a block's, is right past one along another, where no
  compare keeps that one within its step, asks the launch that its step holds that one's whole grid, of an order whose
  steps rise, where kernite asked it only of a block's step past its own threads': the rows
  `16 * ctaid.x + 4 * tid.z + tid.x` of blocks `[4][8][..]`, the lanes of the warps that `mma` parts, ask
  `` `4 >= grid.threads[0]` ``, and were refused on every launch, as were the rows `32 * ctaid.y + tid.x` of token
  `ctaid.x`, `per` apart, that no compare keeps below `per`, which ask `` `per >= 32 * grid.blocks[1]` ``. A kernel that
  kernite proved before keeps its proof and what it asks; Lean's check of a certificate proves each digit's step from
  the facts and the launch's conditions already, of any order.
- A safe kernel's number that no loop moves is kept from wrapping below 0 by the compares on the way to it too, and a
  compare's fact takes out a number of the launch's, with the thread's that it adds, where that leaves one that holds
  on every launch: of the blocks past the first `split` that `if c < split { bra(first); }` sends on, `c - split` and
  the rows from `128 * (c - split) * quads` on are not below 0. kernite took such a block for the first, by what the
  launch alone says of the number, and asked the launch for `quads >= 128 * quads * split`, which no launch of such
  blocks holds: a kernel of the attention of tokens each alone, whose blocks past `split` read the keys past a ring's
  end, was refused on every launch. The facts are searched only for a number that the launch may take below 0, and
  each leaf of the search tries the new step for a bound that holds on every launch alone, so no proof that held
  before costs more tries. Lean's check of a certificate proved each number from the facts already; its search,
  `lean/Kernite/Check.lean`, takes the new step too, once and only where no thread's number below 0 is left, as
  kernite's does, so that it checks a certificate in as many steps as before, and Lean proves that what it finds keeps
  to the rules of `Least`.
- An access of a pointer that another access reached first asks the launch for a block's step that holds its threads'
  only where its own compares do not keep what they add within the step, as the first access asks: blocks of 8 warps
  whose first 4 write 4 warps' elements a block, past `if tid.y >= 4 { ret(); }`, on two ways, asked
  `4 >= grid.threads[1]` at the second, and no launch of 8 warps ran. An attention's partials write a chunk's sums so,
  and an empty chunk's on a way of its own. Lean's check of a certificate proves each access's digits from its facts
  already.
- A graph keeps pages of calls: `g.turn(page)` turns to one and gives whether it has calls, those written go to the
  page the graph is at, a run makes that page's alone, and `g.clear()` drops those alone; `g.clear_pages()` drops each
  page's, as `g.replace` does. A program whose runs are of a few kinds writes each once: a decoder whose steps check 1
  to 8 tokens wrote its step again whenever the count changed, 2 to 3.5 ms of writing where its steps take 15 to 40.
  Lean proves, in `lean/Kernite/Graph.lean`, that a run's calls reach only memory that the graph holds whatever pages a
  program turns to.
- A safe kernel's launch checks no condition that another says: of `x.len() >= n` and `x.len() >= 2 * n`, the second
  alone, and of conditions of one bound or another, none whose every bound covers one of another's. Each access of an
  unrolled loop asked for a condition of its own: a kernel of attention that reads 32 keys a loop checked 194 on each
  launch, and checks 26, which takes a launch that the launcher's memory has not seen from 7.5 µs on the host to 6. Lean
  proves, in `lean/Kernite/Bounds.lean`, that a launch that holds those kept holds those left out.
- A safe GPU kernel may reach memory by atomics: `atom` and `red` of global or shared memory, and `ld` and `st` that
  are `.relaxed`, `.acquire` or `.release`, of scope `.gpu` or `.sys` in global memory; and order by `membar` and
  `fence`. A pointer whose memory an atomic reaches is reached by atomics alone, each of whole elements, at a multiple
  of an element's bytes, so the threads may reach one element together: a histogram's bin. In shared memory two
  atomics of as many bytes may reach one word between the same barriers. Lean proves, in `lean/Kernite/Grid.lean` and
  `lean/Kernite/Phases.lean`, that two accesses of one byte, one writing, are then atomics that each reach its element
  whole, as PTX's memory model asks of two morally strong, and the certificate says which accesses are atomic.
  kernite refused every atomic and fence.
- A safe GPU kernel may wait for the grids before it on its stream, `griddepcontrol.wait`, and let those after it
  start, `griddepcontrol.launch_dependents`. One that waits before each access of global memory, on every way to it,
  says so in a line over its `.entry`, and kernite-cuda's `Module::load` puts no wait of its own first in it: what it
  does before its wait, its index and compares say, overlaps the grid before it. Lean proves, in
  `lean/Kernite/Waited.lean`, that each access then has a wait before it on each thread's way, and checks it of each
  certificate that says so. kernite refused `griddepcontrol`, and the refusal of a barrier but 0 says "makes threads
  wait for each other", where it said "or orders what they write" as well.
- A safe GPU kernel may copy global memory to its shared memory, `cp.async.ca` and `.cg`, and wait for the copies, by
  `cp.async.commit_group`, `cp.async.wait_group` and `cp.async.wait_all`. A copy reads as a load does, from a `*const`
  pointer alone, and writes as a store does; no thread reaches its bytes until its thread waits for it, nor another
  thread until the barrier after that, and a thread may read one group while a later one is in flight. Lean proves, in
  `lean/Kernite/Copies.lean`, that the copies a thread has in flight are those the certificate says, that a thread ends
  with none, and that no access of another thread between the same barriers, nor of its own, meets one. kernite refused
  `cp.async`.
- A safe GPU kernel may copy global memory to its block's shared memory in bulk, `cp.async.bulk`, which completes at
  an mbarrier: the first thread of a block sets it up for one arrival, `mbarrier.init`, fences before a barrier of the
  block, arrives expecting the bytes of the copies, `mbarrier.arrive.expect_tx`, and copies; each thread waits for its
  first phase, `mbarrier.try_wait.parity`, before it reaches what they write. A GPU's access is at a multiple of all it
  moves, or of 16 bytes where it moves a multiple of 16, as `gpu_safe` of `lean/Kernite/Grid.lean` says now. Lean
  proves, in `lean/Kernite/Mbarriers.lean`, what the ways of each thread then are, and checks the mbarriers of each
  certificate. kernite refused mbarriers and `cp.async.bulk`.
- A thread that ends at the end of a kernel's body, at the `ret` that the compiler puts there, ends with no copy,
  `cp.async`, in flight, as at a `ret` of the kernel's own. kernite proved a kernel that ended so, where Lean's check of
  its certificate refused it.
- A safe GPU kernel may copy its block's shared memory to global memory in bulk,
  `cp.async.bulk.global.shared::cta.bulk_group`, commit the copies to groups of their own,
  `cp.async.bulk.commit_group`, and wait for them, `cp.async.bulk.wait_group` and `.read`. A copy writes as a store
  does, to memory that nothing else of the kernel reaches, at most once on a thread's way; it reads shared memory that
  no copy writes, and that each thread that writes fences, `fence.proxy.async`, before the barrier and the copy. No
  thread writes what it reads while it is in flight. Lean's `Copies.lean` counts the groups of each kind apart, and a
  copy races with an access of another thread only where one of them writes; `Certificate.lean` checks each copy's
  `Store`. kernite refused them.
- Two accesses of shared memory that the compares keep to one thread, along each axis one index or a block of one
  thread, meet no other thread's: the first thread may write `tile[t]` and read `tile[0]` between the same barriers.
  `Apart.one` of `lean/Kernite/Shared.lean` proves it. kernite refused them as a race.
- The copies in flight at a label are those at the instruction after it, in a certificate as in kernite's proof: Lean
  refused the certificate of a kernel with a copy, `cp.async`, in flight past a jump to the label after it.
- A GPU kernel may run its blocks in clusters, `#[reqnctapercluster(2)]`, of 1 to 8 blocks along x, which needs
  `sm_90`, and the launcher refuses a grid of no whole number of clusters. A safe one may wait at a barrier of its
  cluster, `barrier.cluster.arrive` right before `barrier.cluster.wait`, under no guard and reached by every thread of
  the cluster as often, and read the shared memory of another block of its cluster by a plain load,
  `ld.shared::cluster`, at an address that `mapa` gives, of a block whose rank `cluster_ctarank` keeps in the cluster:
  with a barrier of the cluster before it on every way and after it on every way to the end of its thread, of what no
  thread of the cluster writes between the same barriers of the cluster and no copy writes. Lean's `Barriers` of
  `lean/Kernite/Phases.lean` are of a cluster's threads as well, whose blocks are not alike, and
  `lean/Kernite/Certificate.lean` proves `ClusterSafe` of each certificate whose checks hold. `grid_atom` takes a
  special register's whole name, `cluster_ctarank` say, where it took its two parts. kernite refused `mapa`,
  `ld.shared::cluster` and the barriers in a safe kernel.
- A safe GPU kernel's mbarrier may go round after round, as a pipeline of bulk copies needs: each round the first
  thread arrives, `mbarrier.arrive.expect_tx`, expecting the bytes of the round's copies, and copies, and each thread
  waits at the parity of the arrivals it passed, 0 then 1, round a loop that goes round two rounds. An arrival or a copy
  arms the next round only past a barrier that comes after the wait that saw the last complete, with no access of what
  the copies write between; every thread of the block comes to each arrival and copy as often, in turn, and to where a
  wait goes on, which no other way comes to. The copies of one round write apart. Lean's `lean/Kernite/Rounds.lean`
  proves that a thread's way takes the machine of an mbarrier's rounds from the entry through the rounds the
  certificate says at each place, which its checks show closed over the ways, and `MbarrierSafe` says so of each
  mbarrier, with the turns among the places its block's `Barriers` wait at. kernite refused a second arrival at an
  mbarrier, and an arrival or a copy round a loop; a wait of the wrong parity says "waits for parity 1 of its
  mbarrier, where the round it waits for is of parity 0", where it said "waits for another phase of its mbarrier than
  the first".
- A safe GPU kernel may ask to cancel the launch of a block that has not started,
  `clusterlaunchcontrol.try_cancel`, which writes its answer, 16 bytes, to shared memory and completes at an mbarrier:
  kernite proves it safe as a copy in bulk. `clusterlaunchcontrol.query_cancel.is_canceled` asks the answer whether it
  canceled one, and `get_first_ctaid::x` the index of the block whose launch it canceled, past a jump on that which
  went the way where it did. A block asks again only past such a jump, so round a loop that it leaves where an ask
  canceled none, and does the work of each block whose launch it canceled. Lean's `Safe.cancels`, `canceled` and
  `ctaids` say so of each certificate whose checks hold, and a certificate says where they are. kernite refused
  `clusterlaunchcontrol`.
- A jump of a safe GPU kernel on a number that every thread of its block has the same, a common one, takes them one
  way, so a barrier may be past it: a plain load of shared memory at a place that is the same for them, and what an
  instruction on registers works out from such numbers, where they all run it as often, in the same round of each loop
  around it. A block may go round a loop with barriers in it as often as a count its first thread loads and shares,
  and jump on whether its ask to cancel a launch did. Lean's atom `.common` is such a number, which a certificate's
  `commons` says where each is given and what it is worked out from; `Grid.Decided` takes threads of one block that
  have those numbers the same to have it the same, and `Barriers.common` of `Phases.lean` proves the rest. kernite
  took each such number for one of each thread's own. kernite-compile's `unequal` takes the common numbers.
- The certificate of a safe kernel on a grid, of the GPU's or of x86, says which memory the kernel writes each element
  of below a bound: that of a pointer, or a slice, whose first plain store is of a whole element at the thread's index
  along x, `ctaid.x * ntid.x + tid.x`, where no thread whose index is below the bound ends before the store. The bound
  is one the kernel compares the index with, `n` of `if i >= n { ret(); }`, or the elements of the memory. Lean's
  `Grid.covered` proves that on any launch each element below the bound and the grid's threads along x has a thread of
  its index, each of whose ways to its end comes to the store, which writes it. The certificate says the ends under a
  guard, `@p ret`, and what the way past a guarded load or store says, as it said of a copy in bulk. The kernel, its
  listing and its launch are as they were.
- A safe GPU kernel may wait at a barrier of any number from 0 to 15, `bar.sync(15)`, with no count of threads: each
  waits for every thread of the block, which pass the same barriers in turn. The refusal of one in a register, or of a
  count, says "waits at a barrier that no constant names", where it said "at another barrier than 0".
- A safe GPU kernel's instructions of a warp's, `shfl.sync` say, are reached by every thread of their warp, as often,
  in turn, where every thread of their block reached them: past a compare that parts a block by warps, of the index
  along x with a multiple of 32, a block's first warp may add the warps' sums alone. The launch then gives whole warps
  along x, `Why::Rows`, which the launcher checks, and the refusal past a compare that parts a warp says "of its warp"
  where it said "of its block". Lean's `Barriers` of `lean/Kernite/Phases.lean` are of any peers, a block's threads or
  a warp's, and Lean proves that the threads of a warp of one row take one way from such a compare, and checks the
  compares of each certificate. `unequal` and `not_reached` take the threads they are of, `Peers::Block`, `Warp` or
  `Cluster`, and `Split` has what its way says.
- A safe kernel keeps its threads apart by a digit for each index of an address, the thread's along an axis and the
  block's, each anywhere among the rest: a kernel whose blocks along x are tokens, and whose threads along x are the
  columns of a token's rows, `ctaid.x * per_token + z * rows + row + tid.x`, is safe where the compares keep the rest
  below `per_token`. kernite took the thread's and the block's index along an axis for one digit, the block's step past
  all its threads, so that every other axis was past both, and refused such a kernel. That a block's step holds its
  threads is now what the launch holds where no compare says it, as before. Lean proves the rule, in
  `lean/Kernite/Apart.lean`, and checks each certificate by it.
- kernite-graph's `Graph::replace(&mut x, memory)` drops the calls, as `clear` does, then what `x` was, and `x` is
  `memory` from then, of its own length: a buffer made larger for a long input, and smaller after, say. Another
  graph's memory is an error that changes nothing. Lean proves, in `lean/Kernite/Graph.lean`, that whatever a program
  does, a run's calls and the host reach only memory that the graph holds. `Graph::memory` keeps memory whose base it
  could not take out of the numbers of the rest, where it took one past it.
- kernite-cuda's `Cuda::copy_beside(to, from, pieces)` copies pieces, each `(at, range)`: the elements `range` of
  `from` over those of `to` from `at` on, where it copied one range to the same elements; a piece past the end of
  either is refused, and nothing is copied. `Beside::join` gives the memory back at once, to the work that the current
  stream is given after, which the GPU has wait for the copy, where `wait` waits on the host. `from` may be an `Rc` or
  an `Arc` of memory, which others hold to read it as well: each is `Memory`, and no `MemoryMut`. This breaks a call
  of `copy_beside` with a range: `copy_beside(to, from, a..b)` is `copy_beside(to, from, &[(a, a..b)])`.
- A block-scaled `mma`, `kind::mxf4`, `kind::mxf4nvf4` or `kind::mxf8f6f4`, takes its a and b in variables of bits
  alone, `b32`: kernite took a `u32` or an `s32` for them, as it does for every other `mma` of floats of 8 bits or
  fewer, and `ptxas` refused the module, "Arguments mismatch".
- kernite-cuda page-locks memory that the host reads while the GPU does: `Cuda::freeze(owner, view)` locks the slice
  that `view` gives of what `owner` holds, where it is, an `Arc` of memory on a NUMA node say, and keeps `owner` until
  the drop has unlocked it. A `Frozen` is `Memory` but no `MemoryMut`, so nothing writes it, and threads read it
  through the `Arc`'s other clones with no wait, as copies from it run at the bus's speed: twice that of pageable memory
  here. `register` lends the GPU a slice that the host may not touch until it is dropped.

- kernite-cuda's `Part` gives parts of itself, of its range, `part.part(1..4)` and `part.part_mut(1..4)`, of a buffer
  and of unified memory, the second borrowing it mutably as a buffer's `part_mut` borrows the buffer; and says its
  `len`. A call of kernite-graph's is lent a `Part` of what its access names, so a call whose elements are known only
  as it runs, a copy to the rows of a position, say, took them in a call of its own for each.
- A safe GPU kernel's blocks may each do a part of the work: where the compares keep the block's index along an axis
  to one number at each write of a pointer, `ctaid.x == 8` past `ctaid.x >= 8` and `ctaid.x <= 8`, an address with no
  index of the block's along it needs no launch of one block there, as it needed, `1 >= grid.blocks[0]` (`Apart`); so
  for a thread's index. Each access of the pointer is kept to the same number, which its certificate gives, and Lean
  proves the rule. A `setp.ne` that fails says nothing still.
- A safe GPU kernel's blocks may reach shared memory in rows and columns: kernite tells two threads apart by an index
  of the steps of their address along x, y and z, `tile[32 * tid.y + tid.x]`, where each step is a multiple of the
  least, and the launch holds that each is past all that a block's threads add along the axes of smaller ones,
  `32 >= grid.threads[0]` (`SharedApart`), and that a block has one thread along an axis a write does not move along,
  unless a compare keeps the threads to one index there. A kernel that reached shared memory launched with one thread
  along y and z in each block. Lean proves the rule, for any order of the steps.
- kernite-cuda copies beside the GPU's other work, safely: `Cuda::copy_beside(to, from, range)` takes the two memories
  and copies the range on a stream apart of its own, after the work the null stream was given before, and beside what
  any stream is given after, which a copy on a stream needed `Stream::run`, `unsafe`, for. `Beside::wait` gives them
  back as `Settled`, which no work of the GPU reaches, so that the host writes page-locked memory with no wait for the
  kernels, where `Unified::host_mut` waits for all of them; dropping a `Beside` waits for its copy.
- A safe GPU kernel may reach memory at an integer that an instruction on registers alone works out and kernite does
  not follow, `div`, `rem`, `and` or `shr` say, where a compare bounds it: kernite follows it as any number not below
  0, as it does one a thread loads, which the compares on it alone bound and keep from wrapping. It refused such an
  address as one it could not follow. An address at a number that does not fit kernite's factors, or at the low bits
  that `cvt` keeps of a wider register, is refused for what it is now: at no multiple of its bytes that kernite knows,
  or worked out by arithmetic that no compare keeps from wrapping.
- kernite-cuda's `Buffer::shrink` is safe: where it gives a granule back it first waits for all the work the GPU was
  given, as `Cuda::sync` does, and returns the error of work that failed, with the buffer as it was. It was `unsafe`,
  as the driver unmaps at once, under work that may still reach the memory, so a crate that forbids `unsafe_code` could
  not give a reserved buffer's memory back. A shrink within the granules the buffer keeps waits for nothing.
- GUIDE.md is written for agents: each rule once, in the fewest words, a third as long as it was. What Lean's comments
  quote of it, it says word for word, and so the two functions `once` that the examples test against it.
- The crates export less. kernite-x86 has no `Asm`, the builder of programs in Rust, nor `Stream`, `Addr`, `Gpr`,
  `Xmm`, `Ymm`, `Slot`, `Src`, `Hint` and `Vector`, which it took: a kernel is written in the language. `SysV`, `Op`'s
  constants, `intel::taken`, `forms::{TABLE, Shape, Miss, choose, wanted, width_of, form, feature}`, `Kind::size`,
  `Kind::fits`, and the methods of `lang::Kernel` but `finish` and of `lang::Static` are kernite-x86's own. kernite
  re-exports no `Abi`, `DeviceFnOut`, `Documented`, `abi`, `cooperative` or `instance`, which kernite-build has; and
  kernite-ptx's `formal` and `Ty::fits_wide`, and kernite-build's `Abi::native`, are their crates' own.
- A safe x86 kernel whose code needs CPU features past x86-64's own checks that the CPU has them each time it is
  called, and panics where it has not, and its launcher on a grid checks them with the rest of the launch, in
  `kernite_cpu::holds`, which takes them: it was `#[target_feature]`, which Rust lets only a function that has the
  features call with no `unsafe`, so a crate that forbids `unsafe_code` could not call it. The kernel's docs say what
  it checks, and it has no `# Safety`.
- A jump of some threads of a block that comes after a guarded `ret` of the block's threads together, with no label
  between them, parts the threads only until its ways meet again, as one after a label does: kernite took the threads
  that end before the jump for ones that take its ways, and so refused a barrier after the place where they meet.
- A safe GPU kernel may work on the registers of the threads of a warp together, by `shfl.sync`, `vote.sync`,
  `match.sync`, `redux.sync` and `elect.sync` of all 32 lanes, and by `mma.sync` and `movmatrix`, and move the rows of a
  matrix of shared memory by `ldmatrix` and `stmatrix` of `.m8n8` of `.b16`: where every thread of its block reaches
  the instruction, as it reaches a barrier, and the launch gives each block whole warps, a multiple of 32 threads, which
  the launcher checks, `Why::Warps`. Lean checks such a kernel's certificate, which lists where those instructions are,
  as its barriers. `activemask` is an instruction of a thread's own.
- A safe GPU kernel may read the memory of a `*const` pointer through the non-coherent cache, `ld.global.nc`, and read
  at an index it loaded where a compare bounds it: kernite follows a whole number that a thread loads as any not below
  0, which the compares on it alone bound and keep from wrapping. A write at such an index is refused, as another
  thread may have loaded the same. The error of a number that may wrap says that no compare keeps it from wrapping,
  where it said that a loop may wrap it.
- kernite writes the atomics that Hopper added, which `sm_120` has too: `atom` and `red` that add `bf16`, two of them
  at once, and `f32` with `.noftz`; `exch` and `cas` of 128 bits; and of global memory, vectors of two, four or eight
  values, each changed as one step of its own: `add` of `f32`, and `add`, `min` and `max` of `f16`, `bf16` and their
  pairs.
- kernite writes what Hopper added that `sm_120` has too: the scope of a cluster and its shared memory,
  `.shared::cluster`, with `mapa`, `getctarank`, `barrier.cluster` and the fences of a cluster; `elect.sync` and
  `griddepcontrol`; `mbarrier` with `expect_tx`, `complete_tx` and `try_wait`; bulk copies and reductions by the async
  proxy, `cp.async.bulk` and `cp.reduce.async.bulk`, with their groups and the fences of the async proxy; `stmatrix`;
  and `add`, `min`, `max` and compares of `bf16` and of integers of 16 bits in pairs. Of `sm_100` and newer, `add`,
  `sub`, `mul` and `fma` of two `f32` at once, `.f32x2`, and `st.bulk`; of the families of `sm_100`, `sm_110` and
  `sm_120`, `ldmatrix` of bytes and of numbers of 6 and 4 bits, each loaded to a byte, and `stmatrix` of bytes; and of
  `sm_107f` and `sm_120f`, `add.sat` of a `u32` and of 16 bits in pairs, and of integers of 8 bits in fours. The table
  writes an address in shared memory whatever the name says, `[X:shared]`, as of a bulk copy's mbarrier, and a result
  that goes to `_` alone, `=_`, as `mbarrier.arrive` gives of another CTA's mbarrier.
- kernite writes the instructions of `sm_89` to `sm_121` that it has forms of, and of those that only some GPUs have,
  what `sm_120` and `sm_121` have: `cvt` to and from floats of 8 bits on `sm_89` and newer, and of 6 and 4 bits and
  `ue8m0x2` on the families of `sm_100`, `sm_110` and `sm_120`; `mma` of floats of 8 bits on `sm_89` and newer, of
  `.kind::f8f6f4` on those families, of 6 and 4 bits and of `.block_scale` on `sm_120` and `sm_121`; `ld` and `st` of
  256 bits in global memory on `sm_100` and newer; and Hopper's special registers of clusters. A module with an
  instruction of some GPUs alone names the target of each, `.target sm_120f` and `// or .version 8.8 .target
  sm_121f` after it, and `Module::load` hands the driver the one of the GPU it loads on, or says the module is not
  for it. `Needs` says which of these GPUs a kernel runs on, and `Needs::targets` its targets, for the `version` and
  `target` it had.
- What kernite writes assembles for each GPU that ptxas 13.5 knows, `sm_87` to `sm_121` too, where the driver
  compiles a module of an older target. So kernite refuses a special register among the coordinates of `tex.grad`
  that compares depth or takes four gradients, and in an `mma` or `wmma` of integers of 4 bits, of bits, and in some
  of 8 bits, where ptxas does for `sm_90` and newer; and a global address of 32 bits beside `.L2::cache_hint` in
  `cp.async`, which ptxas crashes on there.

## 0.9.0 (2026-12-06)

- my-app's kernels that kernite proves safe are safe kernels: `add_pairs`, `product_by_mulx` and `product_by_mul`
  take arrays by reference for pointers, and their callers need `unsafe` for a CPU feature alone.
- An x86 kernel that is no `unsafe fn` may use its block's shared memory and wait at `bar.sync(0)`: kernite proves it
  as a GPU block's, each access inside its variable, no two threads at one byte between two barriers with one
  writing, and every thread at each barrier. kernite-cpu's launcher checks what the launch must hold, the grid's
  shared bytes among it.
- `./make.py sanitize` runs each test and doctest that launches on the GPU under Compute Sanitizer's memcheck, with
  its leak check, racecheck, initcheck and synccheck, and fails on any report but those tests make on purpose. First
  each tool must report a fault made for it in a kernel that kernite compiles.
- The threads of an x86 kernel's block wait for each other at `bar.sync(0)` and share the block's memory, as a GPU's
  do: `let tile: shared<[f32; 256], 64>;`, or `shared<[f32]>` of the bytes `Grid::with_shared` gives. A kernel whose
  threads wait or share is an `unsafe fn`. A block has one barrier: a kernel makes PTX's others of shared memory and
  `lock.xadd`, as GUIDE.md shows.
- Breaks: `#[cooperative]`, `grid.sync()`, `grid.thread` and `grid.threads` are a GPU kernel's alone. An x86 kernel
  whose threads all wait for each other is one block, `tid.x` of `ntid.x` at `bar.sync(0)`, launched on
  `Grid::new(1, threads)`.
- A PTX module that ptxas 13.5 crashes on, a segfault, is refused at the name that does it: a kernel or a function named
  as a parameter of the function that ptxas makes of `shfl.sync`, `vote.sync`, `match.any.sync`, `match.all.sync`,
  `bar.warp.sync`, some `barrier` and some `mma`, `mask` or `arg0` say, where the first kernel that runs the
  instruction is not the last. A kernel of the macros is named in the workspace's namespace, and never has such a name.
- With `KERNITE_CERTIFY` set to a directory, by its path from the root, kernite writes the certificate of each safe
  kernel on a grid, and of each safe x86 kernel that takes a slice: a module of Lean that checks what kernite proved of
  the kernel against the rules that `lean/` proves sound. Empty, it asks for none. `./make.py check` has Lean check the
  certificate of each kernel its tests build. `kernite::module` takes the directory as its last argument.
- A launch of a safe kernel is refused only where no bound kernite proved an access by holds: one proved inside by
  the compares or by the grid's shape asks either, of the first 16 it finds, and the error says each. kernite-launch's
  `Requirement` has `sums`, one of which must hold, in place of `terms`.
- A safe kernel, on a GPU or a CPU, may run on a grid along y and z too: kernite proves its threads apart by their
  index along each axis, so that a thread of each row and column of a matrix writes its own element. Its launcher checks
  that the grid runs along no other axis, and that no index wraps. kernite-launch's `Quantity::Threads` and `Blocks`
  say the axis, and `Why` which axes the grid runs along.
- A thread of kernite-cpu's grid that waits spinning gives its CPU to any other thread that wants it, after 4 000
  pauses and every 1 024 after, so a thread that runs on a grid's CPU runs as if the grid's thread slept.
- A GPU kernel's listing says what each warp's access moves in a kernel that jumps too: in a loop, each time round, and
  how far it moves then, as an x86 kernel's says.
- A safe x86 kernel of many gprs that hold one number, 1024 copies of a length say, compiles within a second
  in a debug build, where proving its addresses took minutes: the proof keeps one bound for the gprs that differ by
  numbers known now.
- An x86 kernel that runs on a grid and is no `unsafe fn` is one kernite proves safe, by the proof a GPU kernel has:
  Rust launches it with no `unsafe`, lending it slices, and its launcher checks what the launch must hold. A grid kernel
  takes slices and arrays now, `unsafe` ones too. A new crate, `kernite-launch`, has the check that kernite-cuda and
  kernite-cpu share; each gives its `Quantity`, `Requirement` and `Why` out.
- A kept thread of an x86 grid spins for the next launch, as the grid says, after each launch that wakes it, though it
  runs no block of it: on a grid of one-thread blocks that the caller takes first, it no longer sleeps again at once,
  to be woken by the system for every launch.
- An x86 kernel's listing says, of each write of a kernel whose threads of a block, or whose blocks, may write one line
  of 64 bytes, how many may, or why kernite cannot tell, and follows the numbers of the grid, `ctaid.x` or
  `ntid.x` say.
- A GPU kernel that is no `unsafe fn` may loop and branch: kernite proves each load and store along every way, through
  the numbers kernite-compile follows round the loops, so that a grid-stride loop or a loop over a row is safe. A jump
  it cannot follow, `brx.idx`, a loop that a jump enters in its middle, and a number that a loop may wrap are refused.
- A GPU kernel that is no `unsafe fn` may use its blocks' shared memory and wait at `bar.sync(0)`: kernite proves each
  access of a shared variable inside it, that between two barriers no two threads of a block reach one byte with one
  writing, and that every thread of a block reaches each barrier. The launcher checks that the launch gives the shared
  memory the proof needs.
- A build with `KERNITE_SANITIZE=address`, linked by clang with `-fsanitize=address`, has each access through a pointer
  of an `unsafe` x86 kernel checked by AddressSanitizer, on a stable toolchain: an access past a heap block or after a
  free is reported with the kernel's name. `kernite_x86::X86` has a field `sanitize`, of kernite-build's new
  `Sanitizer`, which kernite gives out too and `kernite::module` takes.
- A build with `KERNITE_SANITIZE=thread`, linked by clang with `-fsanitize=thread`, has ThreadSanitizer report two
  threads of x86 kernels that nothing orders, on a stable toolchain: kernite-cpu's launches, `bar.sync(0)`, locked
  instructions and kernite-graph's calls order them.
- x86 kernels run under Valgrind on a stable toolchain: memcheck reports a kernel's access past a heap block or after a
  free, and a branch on memory never written, with the kernel's name; helgrind and DRD report two threads of a grid that
  store at one word. GUIDE.md names the instructions Valgrind 3.26.0 does not run, and how it gets `rcl` wrong.
- GUIDE.md gives what a launch on CPUs costs on a Ryzen 5 5600H, where it gave a Xeon's: 32 ns on one thread and 0.16 to
  0.37 microseconds on 2 to 12, back to back.
- kernite-cuda's `write` and `upload` say that they return once the driver has read the host's slice, when the words may
  not be on the GPU yet; `shrink`, a split's move on a stream apart and `Stream::run` name them among the work still
  running, which `cuda.sync()` waits for.
- A GPU kernel's listing says, for each load and store of shared memory and each `ldmatrix`, how many times a warp's
  access passes through the 32 banks, and its bank conflicts, as Nsight Compute counts them on an `sm_86` GPU.
- The top of each loop of an x86 kernel is at a multiple of 32 bytes, and a kernel with a loop starts at a multiple of
  64, so a small loop runs as fast wherever the linker puts it: one that crossed a line of 64 bytes took up to twice as
  long.
- A GPU kernel's PTX names the line of its Rust that each instruction comes from, by `.file` and `.loc`, so that Compute
  Sanitizer names the line of a bad access and Nsight Compute shows each line's cost beside its SASS. `ptxas` writes the
  same code, and kernite-cuda asks the driver to keep the lines. `ptx_str` and `x86_str`, of text of no file, write
  none.
- Breaks: kernite-ptx's `Ptx::new` and kernite's `module` take the place of each span of the source.
- An x86 kernel writes the last of x86-64-v3: `cpuid`, `rdtsc`, `xgetbv`, `lahf` and `sahf`, the string compares
  `vpcmpestri`, `vpcmpestrm`, `vpcmpistri` and `vpcmpistrm`, and `vmaskmovdqu`, each of its variables in the register it
  names, and the address of `vmaskmovdqu` in `rdi`. `lahf` and `sahf` need `lahfsahf`, which stable Rust cannot check,
  so a kernel that has them is an `unsafe fn`; `vzeroupper` and `vzeroall` stay out, as they clear registers whatever
  variables are in them.
- The listing of a GPU kernel begins the line of each access of global memory with the pointer it is of, `q:
  ld.global.f32 %v, [%a]: 4 sectors for 128 bytes, all used`, so that a program's own test holds a pointer to use all it
  moves and to read no byte twice, as GUIDE.md shows.
- A safe GPU kernel loads and stores two or four of its pointer's numbers at once, `ld.global.v4.f32` through a
  `*const f32`, and its launch checks that the memory lent for the pointer is at a multiple of the bytes it moves, as
  it checks the memory's length: an error says where the memory is, and no kernel runs.
- Breaks: kernite-cuda's `holds` takes where the memory lent for each parameter is, and `Why` of kernite and of
  kernite-cuda has `Aligned`.
- An x86 kernel takes a slice or an array of a type its module declares aligned, `#[repr(C, align(32))] pub struct
  F8(pub [f32; 8]);`, and a safe kernel moves its elements with `vmovaps`, as Rust keeps each at a multiple of 32.
  Rust is asked, where a kernel takes the type, whether it lays the type out as kernite read it.
- A safe x86 kernel reaches an element of more than 8 bytes by an index that `lea`, `shl` or `imul` makes a multiple
  of the element's number, and a scale that divides the element's bytes.
- Breaks: kernite-lang's `ItemKind` has `Struct`, and kernite-build's `NativeOut` has `params`.
- An x86 kernel writes `cmpxchg8b` and `cmpxchg16b`, and their `lock.` forms: it gives a variable for each register
  they name, the high half of a pair first, `lock.cmpxchg16b([p], new_hi, new_lo, old_hi, old_lo)`, and kernite
  places each in its register, saving `rbx` for the caller. `cmpxchg16b` needs the CPU feature of its name, and a
  safe kernel's reaches a slice or an array of a type aligned to 16.
- The refusal of an instruction that needs an aligned address says, of a slice or an array, that elements of a
  `#[repr(C, align(..))]` type mend it.
- The `# Safety` of an x86 kernel that is an `unsafe fn` says what multiple of bytes the memory its aligned moves reach
  through a pointer must be at, `vmovaps`, `vmovdqa`, the non-temporal moves and `cmpxchg16b`: "The memory of `p` that
  `vmovaps` reaches must be at a multiple of 32 bytes", naming the pointer where the address is built on one.
- kernite-cuda reads a kernel's `.maxntid` and `.reqntid` as the driver does, not in a comment and with a comment
  after them, so a refused launch names the directive the kernel has.
- An x86 kernel reads a value that a call or a `cmpxchg` gave back in the register it was given in, and a move into a
  register that nothing reads after is left out, the kernel's own too: `call(x, gcd, (x, y)); ret(x);` has no move
  after the call.
- `cuda.profile(|| ..)` tells NVIDIA's profilers which part of a program to profile: Nsight Compute started with
  `--profile-from-start off` profiles the kernels its closure launches alone, and Nsight Systems started with
  `--capture-range=cudaProfilerApi` holds what the GPU does while it runs. Regions may nest and run on several
  threads; the first starts the profilers and the last to end stops them.
- An x86 kernel writes ADX's `adcx` and `adox`, of 32 and 64 bits, of a gpr or of memory: `adcx` adds with the carry
  flag and writes it alone, and `adox` the overflow flag, so that a kernel runs two carry chains at once. They are past
  x86-64-v3, and a kernel that has them needs the CPU feature `adx`, which its listing and its `# Safety` name.
- An x86 kernel writes `mulx`, `mul`, `imul` of one operand, `div`, `idiv`, `cbw` to `cqo`, and the shifts and
  rotates by `cl`. It gives a variable for each register they name, after their other operands, the high half of a
  pair first, `mulx(hi, lo, b, a)`, `div(b, hi, lo)`, `shl(x, n.r8)`, and kernite places each in its register. A
  division faults with SIGFPE where x86 says, so a safe kernel may divide.
- kernite-cuda's `Cuda::count()` is 0 where there is no CUDA driver, as where the driver shows no GPU, and an error
  only where the driver fails, so that a program tells a machine with no GPU from a GPU that fails by the count, as
  GUIDE.md shows. kernite's own tests skip where it is 0, and a GPU that faults fails them.
- kernite-graph's example of `Common` memory takes the GPU only where `Cuda::count()` is more than 0, so that a GPU
  that fails is an error there and not taken as none; kernite-graph's, kernite-graph-engine's and the macros' tests
  skip only where there is no GPU, and a GPU that faults fails them.
- An x86 kernel that names where it is, `ctaid`, `nctaid`, `tid` or `ntid` along x, y or z, runs on a grid of blocks of
  threads as a GPU kernel does, with no attribute: its launcher takes a `kernite_cpu::Grid`, `Grid::new(blocks,
  threads)`, and each thread of each block runs it once. It is an `unsafe fn`; a safe kernel runs on a grid by
  `launch_parts`.
- kernite-cpu has one launch, of a grid of blocks of threads along x, y and z as kernite-cuda's `Grid` has them, and a
  `Place` gives `ctaid`, `nctaid`, `tid` and `ntid`. A launch of one block costs what `launch` cost, and one of blocks
  of a thread what `launch_blocks` cost.
- Breaks: kernite-cpu's `Grid::new` takes the blocks and the threads of each, `Grid::on` is a method of a grid,
  `launch_blocks` is gone, and `Place` has `ctaid`, `nctaid`, `tid` and `ntid` in place of `thread` and `threads`;
  kernite-graph's `Cpu::grid` takes the blocks and the threads.
- The listing of an `unsafe` GPU kernel counts what a warp moves at an address built on a number that its threads load
  at one address, a slot an expert's weights are found by, `bank + slot * size + i * 4`; where each thread loads its
  own, as a gather's index, the line says that it is not counted.
- GUIDE.md says how a program of kernels runs under LeakSanitizer on a stable toolchain, which reports its own leaks
  and none of kernite's, and which suppression keeps out what Nsight Systems' and Nsight Compute's libraries keep.
- The listing of an x86 kernel says, for each load and store through a pointer, the bytes it moves each time round
  each loop it is in and how far on the next are, whether it may cross a line of 64 bytes, and how much of each line
  it uses; and of each pointer, how many times at most a byte of it is read: so a program's own test holds a pointer
  to use all of each line and read no byte twice, as GUIDE.md shows.
- kernite-compile follows the whole numbers a program works out through its loops, `follow`, each as a step times the
  rounds of each loop around it, and kernite-ptx's numbers are its `Poly`.
- GUIDE.md names the driver its facts of the driver here hold on, NVIDIA's open kernel module 620.70.10, where one
  sentence still said 620.70.06, and gives what recording an event costs on it: 0.7 microseconds a call, and 2.1 for
  an event that times.

## 0.8.1 (2026-11-30)

- kernite-graph, a new crate, calls kernels as a graph: in one graph the calls of kernels at CPUs and GPUs, and the
  copies between them, each of which waits for those that write what it reaches, or reach what it writes, and for
  nothing else. kernite-macros' `calls!` writes the calls as calls of functions.
- `g.run_timed()` runs a graph and says of each call its name, where it is written, its place, and when it began and
  ended.
- kernite-graph's `Common::new(cuda, n)` is memory of the host's that a GPU reaches, or of the host's alone where there
  is none, and one type either way.
- `g.clear()` drops a graph's calls, for others to be written, and keeps its places and memory.
- kernite-graph-engine, a new crate, finds a machine's NUMA nodes, `nodes`, and has a graph with a place on each,
  `Engine::on(nodes, spin)`, memory near each and a profile of what the calls of its runs take.
- kernite-cpu's `launch` and `launch_blocks` take a kernel that borrows from its caller. A launch on 14 threads that the
  caller keeps costs 0.5 µs, and on 28 threads 2.6 µs, where they cost 4.6 µs and 14.4 µs.
- kernite-cpu's `launch_parts(grid, of, kernel)` gives each thread its own part of some slices, with no `unsafe`: some
  of the rows or of the columns, or tiles that the threads take as they are done.
- kernite-cuda's `Memory` gives the address of its first element, `ptr`, and says whether it is memory of a GPU,
  `is_on`. A `Cuda` is cloned, and two of one GPU are equal.

## 0.8.0 (2026-11-27)

- kernite-cuda makes a stream apart, `cuda.stream_apart(urgent)`: its work and the null stream's do not wait for each
  other, and an urgent one runs at the GPU's greatest priority.
- kernite-cuda puts the granules of a buffer that grows and shrinks, from element `at` on, in the host's page-locked
  memory at the same addresses, `unsafe { buffer.move_split(at) }`: the GPU's kernels reach them over the bus, and the
  host reaches them too.
- kernite-cuda copies and zeros at addresses that a program works out, `unsafe { cuda.copy_at(to, from, n) }`, and
  `zero_at`, `write_at` and `read_at`; `Ptr::new(addr)` makes the pointer an `unsafe` launch takes.
- kernite takes an idiom on one register as its first write, `vpxor(z, z, z)` say, as it takes `zero` and `ones`.
- Breaks: kernite-cuda's `Memory::reach` gives a third value, how many of the elements are before a buffer's split, as
  a copy over the split is made a side at a time: the driver ends the process on one over both sides from or to memory
  the host reaches.

## 0.7.0 (2026-11-26)

- kernite-cuda says how many bytes of a GPU's memory are free, and how many it has.
- kernite-cuda launches on a stream, and runs the work of two streams at once.
- kernite-cuda page-locks memory the host has, a `Vec`'s say, for kernels to reach until it is dropped.
- kernite-cuda makes a buffer on a GPU that grows and shrinks at the same addresses, `cuda.reserve::<T>(n)`.
- kernite-cuda orders the work of two streams with an event, and says the time between two events.
- kernite-cuda copies memory on a GPU, and zeros it, on the current stream without waiting.
- kernite-cuda writes the zeros of new memory on the current stream, not the null stream.
- kernite-cuda makes managed memory only where each GPU reaches it while the host does, which WSL2's does not.
- kernite-cuda records the work of a GPU stream as a graph, `stream.capture(..)`, and launches it, `unsafe`, as often
  as it is asked: 1100 launches as one.
- kernite-cuda's host reaches unified memory while kernels run, with no wait: as atomics, safe, `memory.atomics()`, and
  as a slice, `unsafe { memory.host_now() }`.
- kernite-cuda lends a part of a buffer or of unified memory, `xs.part(3..10)`, to a kernel or a copy.
- GUIDE.md names once the driver its facts of a driver hold on: NVIDIA's open kernel module 620.70.06, not 615.71.10.
- kernite-cuda's `Memory` names a slice registered for good too, and its `lend` and `reach` name only what they refuse.
- kernite builds the PTX of a module of megabytes, or of many kernels (GitHub issue 1).
- kernite finds a kernel's `# Safety` by its heading, as rustdoc does, and adds what it writes at the end of it.
- kernite-cpu's threads wait spinning for as long as their grid says, `Grid::on(&cpus).spin(d)`: a launch of twelve
  threads 5 ms after the last costs 2.5 microseconds, not 371.
- kernite-cpu runs a closure once for each block, on the threads of a grid, `launch_blocks(grid, n, kernel)`: a thread
  the system puts aside holds the launch back by the block it has, and by no other. A launch of twelve threads costs
  0.2 to 0.4 microseconds more for it, as each kept thread's queue now holds four launches at most.
- kernite writes x86's `cmpxchg` and `lock.cmpxchg` of each width, and places the variable they compare with in `rax`,
  as it places a call's arguments: `lock.cmpxchg([p], new, old)`.
- No number a user gives kernite makes it panic or wrap: an address that leaves 64 bits is an error at the operator,
  `this address overflows`, and a `brx.idx` of no labels is an error at its table.
- The listing of a GPU kernel says, before the kernel, how many sectors of 32 bytes a warp moves for each load,
  store, atomic and copy of global memory, and how many of their bytes it uses, and whether the launch reads any
  byte of a pointer twice: `ld.global.f32 %xi, [%at_x]: 4 sectors for 128 bytes, all used`. A test holds the counts
  to what `ncu` counts on the GPU.
- Breaks: a safe GPU kernel reaches each element whole, and kernite refuses `ld.global.u16` through a `*const u32`, as
  the host may store the whole element while the kernel runs; kernite-cuda's `Cuda::concurrent_managed_access` is gone,
  with the clause of an `unsafe` launch's contract it served; kernite-cuda's `Buffer::tail` and `View` are gone, as
  `xs.part(i..)` does what `tail(i)` did; kernite-x86's `Addr::plus` gives a `Result`, as `times` and `index` do, and
  its `forms::Kind` has `Acc`, the accumulator `cmpxchg` compares with; kernite-ptx's `Entry` has `report`, the lines
  that say what a kernel's memory moves.

## 0.6.0 (2026-11-22)

- kernite leaves out a move into a register that holds the value already, the kernel's own too, in each spelling.
- The macros write the CPU features an x86 kernel needs into its `# Safety`.
- Breaks: kernite-compile's `Spill` says what an instruction copies, by `copies`.

## 0.5.0 (2026-11-22)

- kernite proves a kernel safe where it can, and Rust calls it with no `unsafe`: an x86 kernel of numbers, of arrays
  by reference or of slices, and a GPU kernel in which each thread works on an element of its own.
- An editor shows the doc of an x86 or PTX instruction where a kernel names it.
- kernite panics by no code of its own: an error goes on by `?`.
- x86 code is as rustc writes it: a frame in the red zone, an xmm where no ymm is needed, `vzeroupper` only where an
  upper half is set, `rbp` only for a frame aligned past 16, and a spill stored and loaded only where it must be.
- Rust tells of a missing doc at the item, and of a deprecated item where a kernel names it.
- Breaks: what could panic gives a `Result` or an `Option`, `Module::global` and `at` say; a kernel proved safe is no
  `unsafe fn`; the ports gain `doc`, `requires` and `Spill::kept`.

## 0.4.0 (2026-11-19)

- kernite needs Rust 1.100.
- A value names Rust's float constants by Rust's own paths, `core::f32::consts::PI`, and Rust checks their bits.
- PTX is as `ptxas` 13.5 takes it: `shfl` and `vote` without `.sync`, which PTX deprecated, are refused, and an
  `f16x2`, a `bf16` and a special register are taken where `ptxas` takes them.
- x86: a value lives across a call in any register the call keeps, a call that `ret` follows is a jump, and a kernel
  writes `vzeroupper` only where it may have set an upper half.
- An x86 static past `rip`'s reach is taken by its address, and one of 3 GiB builds as fast as one of 4 KiB. A GPU
  static of 6 GB is allocated when its module loads.
- Strings and names are read as Rust reads them: raw strings, each escape, Unicode's spaces, and names in NFC.
- Breaks: kernite-cuda's `Module::load` takes the memory a module has no room for; kernite-build's `Backend` lays a
  static out beside those before it; kernite-core's clobbers say how much of a register a call changes.

## 0.3.2 (2026-11-05)

- kernite-macros' tests name their made-up folders under /home again. The API is 0.3.1's.

## 0.3.1 (2026-11-05)

- Each crate has a README, its page on crates.io, with an example that runs. The language is in GUIDE.md. The API is
  0.3.0's.

## 0.3.0 (2026-11-05)

- A type in a message is written as Rust writes it.
- A raw name, `r#u64`, a macro's fragment, and a primitive written as a path, `core::primitive::u64`, are read as Rust
  reads them.
- Breaks: kernite-lang's `Delim` has `None`, and kernite-build's `ItemOut` has no `failed`.

## 0.2.0 (2026-11-05)

- kernite-cuda: a thread takes any GPU the driver shows, a buffer is copied to another GPU, and managed and
  page-locked memory are reached by the host and by a kernel at one address.
- kernite-cpu: a grid's threads run on the CPUs the caller gives, one on each, and each page of its memory is on its
  thread's NUMA node.
- Fixes of bugs found in the first tasks: types read as Rust writes them, `cfg` in a module, PTX's tuning directives,
  and a launch that says which limit of the GPU it is past.
- examples/matmul multiplies matrices at 93 to 99% of OpenBLAS's speed on the CPU, and at 100 to 126% of cuBLAS's on
  the GPU.
- Breaks: kernite-cpu's `Grid` has a lifetime and `launch` takes the kernel by value; kernite-cuda's `join` takes the
  parts of a text; kernite-build's port lays a static out and gives back an `Assembly`.

## 0.1.0 (2026-11-03)

The first release. crates.io has a crate named kgen, the project's name until then, so it is kernite.

- Kernels in Rust's syntax, written where they are called: `#[kernite_macros::kernels]` on a module compiles each
  function in it that names an ABI. Its body is instructions over variables, and kernite allocates the registers, and
  spills where they run out.
- What is not an instruction happens while the kernel compiles: `for` unrolls, `if` chooses, a helper is inlined,
  `#[instances]` compiles a generic kernel for each value, and modules share consts.
- x86-64: each instruction of x86-64-v3 in each form, in `#[unsafe(naked)]` functions in Intel syntax; SysV calls,
  stack memory, a module's memory, and a cooperative grid on threads.
- PTX: the instructions from Pascal to Ampere as `ptxas` takes them, the tensor cores' too, each with the oldest PTX
  and GPU it needs; shared, local, global and constant memory, calls, and cooperative launches. kernite-cuda loads and
  launches them through the CUDA driver.
- An error points at the tokens at fault.

### Before 0.1.0

- 2026-09-27: kgen starts as x86 kernels of quantized weights, instructions over variables compiled without spills.
- 2026-10-25: the kernels go, and kgen is a language of its own, for x86-64 and for NVIDIA GPUs.
- 2026-11-03: the crates are layers, each depending only on those inside it.
