/-
A certificate of a safe kernel of a grid, GPU's or x86's: what kernite's proof found of each load and store of the
memory it is lent, written out of the kernel's program, which Lean checks here. A certificate that passes meets the
rules of `Grid.lean`, so that its kernel reaches only inside that memory, and no two threads of it reach one byte with
one of them writing, for each launch that holds what the launcher checks.

What the certificate says the kernel is, its flow, what each way says and each access's address, is the program's as
kernite reads it: what is checked here is what kernite proves of it.
-/
import Kernite.Check
import Kernite.Grid
import Kernite.Phases
import Kernite.Copies
import Kernite.Waited
import Kernite.Mbarriers
import Kernite.Rounds

namespace Kernite.Certificate
open Kernite Poly Check

/-- A way from one place to the next, with what holds on it. -/
structure Edge where
  src : Nat
  dst : Nat
  says : List Poly

/-- Whether the edge says that `p` is not below 0. -/
def Edge.saysAs (e : Edge) (p : Poly) : Bool := e.says.any fun q => isZero (sub q p)

/-- A load or a store of the memory a pointer parameter is lent. -/
structure Access where
  /-- What it is, for what is said of it. -/
  name : String
  place : Nat
  pointer : Nat
  offset : Poly
  bytes : Int
  need : Int
  write : Bool
  atomic : Bool

/-- What multiplies the thread's index in its block and the block's in its grid, along one axis. -/
structure Steps where
  thread : Poly
  block : Poly

/-- The part of a pointer's memory that a thread has for itself: `Frame` of `proof.rs`, but for the constant, which
each access says. -/
structure Part where
  shift : Poly
  x : Steps
  y : Steps
  z : Steps
  order : List Digit
  /-- The indices of a thread's or a block's that the offset has not, and that the compares keep to one number at each
  access, with that number. -/
  pins : List (Atom × Int)
  /-- A step above all of the digits, which what the offset has past them moves the part by multiples of; 0 where there
  is none. -/
  top : Int

/-- A number the kernel works out, which must not wrap past what `bits` bits hold, or below 0. -/
structure Worked where
  name : String
  place : Nat
  number : Poly
  bits : Nat

/-- An access of an array of a block's shared memory. -/
structure SharedAccess where
  name : String
  place : Nat
  reach : Reach
  /-- The whole address, from where the variable starts. -/
  address : Poly
  /-- The bytes of the variable. -/
  size : Poly
  /-- What the variable starts at a multiple of, and what the address must be one of. -/
  align : Int
  need : Int

/-- A place the threads of a block may part at: where their ways meet again, if they do before the end, and the places
on them before. -/
structure Jump where
  place : Nat
  join : Option Nat
  region : List Nat

/-- A load of the shared memory of a block of the kernel's cluster, `ld.shared::cluster` at an address that `mapa`
gave: what it reaches of the variable, as a load of the block's own would, the block's rank in the cluster, and the
places after it on some way with no barrier of the cluster between. -/
structure Remote where
  access : SharedAccess
  rank : Poly
  after : List Nat

/-- The barriers of the kernel's cluster and its loads of other blocks' shared memory: GUIDE.md, "A safe kernel's
clusters". -/
structure Cluster where
  /-- The places of the waits at the barrier of the cluster, `barrier.cluster.wait`, each right after an arrival. -/
  waits : List Nat := []
  /-- The places that the threads of a cluster may not all run as often. -/
  parted : List Nat := []
  /-- The barriers of the cluster that may be passed last before each place, by the place: `none` for the top. -/
  since : List (Nat × List (Option Nat)) := []
  /-- The loads of the shared memory of a block of the cluster. -/
  remote : List Remote := []

/-- Whether the kernel has a barrier of its cluster, or loads another block's shared memory. -/
def Cluster.used (t : Cluster) : Bool := !(t.waits.isEmpty && t.remote.isEmpty)

/-- What kernite proves of a block's barriers and shared memory: `unequal` and `races`. -/
structure Together where
  accesses : List SharedAccess := []
  /-- The places of the barriers. -/
  waits : List Nat := []
  /-- The places of the instructions at which the threads of a warp work together, `shfl.sync` say. -/
  warps : List Nat := []
  /-- For a place with two ways, the numbers its guard compares, if kernite follows them. -/
  decides : List (Nat × List Poly) := []
  /-- The numbers of their own that the threads of a block have the same, `.common k`, each with the numbers it is
  worked out from and the rounds of each loop around it: GUIDE.md, "A safe kernel's common numbers". -/
  commons : List (Nat × List Poly) := []
  /-- Those of `commons` that are the answer of a vote, `vote.sync.ballot`, or worked out from one, which the threads of
  its warp alone have the same: GUIDE.md, "A safe kernel's warps". -/
  votes : List Nat := []
  /-- Each loop, by its head's item, with its places. -/
  loops : List (Nat × List Nat) := []
  /-- The places that the threads of a block may not all run as often. -/
  parted : List Nat := []
  /-- The places that the threads of a warp may not all run as often, where they are not those of a block's. -/
  warpParted : Option (List Nat) := none
  /-- The places whose guard parts the threads of a block by warps, each with what it compares, the index along x and
  a multiple of 32: `Split` of `crates/compile/src/proof.rs`. -/
  splits : List (Nat × Poly) := []
  jumps : List Jump := []
  /-- The barriers a thread may have passed last at each place, the top of the kernel where it is none. -/
  since : List (Nat × List (Option Nat)) := []
  /-- The places of the copies of global memory to shared memory, `cp.async`. -/
  copies : List Nat := []
  /-- The places with no guard that commit the copies their thread started since the last to a group. -/
  commits : List Nat := []
  /-- The places with no guard that wait for each group but the last so many. -/
  groups : List (Nat × Nat) := []
  /-- The copies that may be in flight at each place, each by its place with the fewest groups after its own. -/
  pending : List (Nat × List (Nat × Int)) := []
  /-- The places of the copies of shared memory to global memory in bulk, `cp.async.bulk`, among `copies`, and those
  with no guard that commit their groups and wait for them. -/
  bulk : List Nat := []
  bulkCommits : List Nat := []
  bulkGroups : List (Nat × Nat) := []
  /-- The barriers of the cluster, and the loads of other blocks' shared memory. -/
  cluster : Cluster := {}

/-- Whether there is a barrier, an instruction of a warp's or shared memory to keep. -/
def Together.used (t : Together) : Bool := !(t.accesses.isEmpty && t.waits.isEmpty && t.warps.isEmpty) || t.cluster.used

/-- A copy of global memory to shared memory that completes at an mbarrier, `cp.async.bulk`: its place, and the bytes
it writes of a variable of shared memory, by its place among the kernel's, from `offset` bytes from its start; and the
variable's bytes, and what its address is a multiple of. `Bulk` of `crates/compile/src/certificate.rs`. -/
structure Bulk where
  place : Nat
  array : Nat
  offset : Int
  bytes : Int
  size : Poly
  align : Int

/-- An arrival at an mbarrier, `mbarrier.arrive.expect_tx`: its place, and the bytes it expects of the copies of its
round. `Arrival` of `crates/compile/src/certificate.rs`. -/
structure Arrival where
  place : Nat
  bytes : Int

/-- An mbarrier of a block's and the places of what reaches it, and what kernite found of the ways to them: `Mbarrier`
and `Flowed` of `crates/compile/src/certificate.rs`. The places that set it up, that fence what set up any, that fence
for the async proxy, its arrivals, its copies, and the waits for it; the ways a thread takes once a wait saw a round of
it complete, each with the parity the wait gave, and the places that end a thread. Then, on the ways that the first
thread of a block may take, the places that it is set up before, `inited`, and then fenced, `fenced`; on every way,
those that a barrier that the first thread comes to fenced comes before, `ready`; those a copy of it may be in flight
at; for each place that sets it up, arrives at it or copies, those that come after it on some way; and the rounds a
thread may be in at each place. -/
structure Mbarrier where
  array : Nat
  offset : Int
  inits : List Nat
  fences : List Nat
  proxies : List Nat
  arrives : List Arrival
  copies : List Bulk
  waits : List Nat
  completes : List (Nat × Nat × Nat)
  ends : List Nat
  inited : List Nat
  fenced : List Nat
  ready : List Nat
  flight : List Nat
  later : List (Nat × List Nat)
  rounds : List (Nat × List Round)

/-- The places that arm a round of the mbarrier: its arrivals and copies. -/
def Mbarrier.armed (m : Mbarrier) : List Nat := m.arrives.map (·.place) ++ m.copies.map (·.place)

/-- The places that the first thread of a block alone runs: those that set the mbarrier up, arrive at it and copy. -/
def Mbarrier.pinned (m : Mbarrier) : List Nat := m.inits ++ m.armed

/-- The places that reach the mbarrier once it is ready. -/
def Mbarrier.uses (m : Mbarrier) : List Nat := m.armed ++ m.waits

/-- The rounds that the certificate says a thread may be in at place `p`. -/
def Mbarrier.roundsAt (m : Mbarrier) (p : Nat) : List Round := (m.rounds.lookup p).getD []

/-- The bytes that the arrival of index `i` expects, if there is one. -/
def Mbarrier.expects (m : Mbarrier) (i : Nat) : Option Int := m.arrives[i]?.map (·.bytes)

/-- The bytes that the copies whose bits `issued` sets write, each by its index. -/
def Mbarrier.bytes (m : Mbarrier) (issued : Nat) : Int :=
  ((m.copies.zipIdx.filter fun (x : Bulk × Nat) => issued.testBit x.2).map fun (x : Bulk × Nat) => x.1.bytes).sum

/-- The place that every thread of a block passes of an instruction at place `p`: its item's, where a guard is on it. -/
def item (p : Nat) : Nat := p / 2 * 2

/-- The places that every thread of a block comes to as often, in turn, where the mbarrier has rounds: the items of its
arrivals and copies, and where a thread goes on once a wait saw a round complete. -/
def Mbarrier.turns (m : Mbarrier) : List Nat := m.armed.map item ++ m.completes.map (·.2.1)

/-- Whether copies `i` and `j` of the mbarrier may be of one round: both came in a round in which a wait sees it
complete. -/
def Mbarrier.together (m : Mbarrier) (i j : Nat) : Bool :=
  m.completes.any fun x => (m.roundsAt x.1).any fun r =>
    match r.stage with
    | .armed _ issued => issued.testBit i && issued.testBit j
    | _ => false

/-- Whether the way from place `u` to `w` is one that a thread takes once a wait saw a round of the mbarrier
complete. -/
def Mbarrier.completesAt (m : Mbarrier) (u w : Nat) : Bool := m.completes.any fun x => x.1 == u && x.2.1 == w

/-- A copy of shared memory to global memory in bulk, `cp.async.bulk.global.shared::cta.bulk_group`, at `place`, which
writes the memory of pointer `pointer` and reads shared variable `array`: GUIDE.md, "A safe kernel's bulk stores".
`later` are the places that come after it on some way; `fences` the places of the fences of the async proxy,
`fence.proxy.async`; and `unfenced` the places that come after a write of `array` on some way with no fence between. -/
structure Store where
  place : Nat
  pointer : Nat
  array : Nat
  later : List Nat
  fences : List Nat
  unfenced : List Nat

/-- An ask to cancel the launch of a block that has not started, `clusterlaunchcontrol.try_cancel`, at `place`:
GUIDE.md, "A safe kernel's bulk copies". `later` are the places that come after it on some way that takes no way of the
grid's `canceled`. -/
structure Ask where
  place : Nat
  later : List Nat

/-- A way, from `src` to `dst`, that a jump takes where what the load at `load` gave of an ask's answer says the ask
canceled a launch, `clusterlaunchcontrol.query_cancel.is_canceled`: GUIDE.md, "A safe kernel's bulk copies". For each
ask, by its place, `before` are the places that come after it on some way that does not come to the load. -/
structure Canceled where
  src : Nat
  dst : Nat
  load : Nat
  before : List (Nat × List Nat)

/-- An ask, at `place`, of the index of the block whose launch an ask canceled,
`clusterlaunchcontrol.query_cancel.get_first_ctaid`, of what the load at `load` gave of its answer: GUIDE.md, "A safe
kernel's bulk copies". `later` are the places that come after the load on some way that takes no way of `canceled`
of the load. -/
structure Ctaid where
  place : Nat
  load : Nat
  later : List Nat

/-- That the kernel writes each element of the memory of pointer `pointer` below `bound`, a number of the launch's:
GUIDE.md, "A safe kernel's writes". The access at `place` stores an element at the thread's index along x in the grid,
`ctaid.x * ntid.x + tid.x`, and no way from the entry comes to where a thread whose index is below `bound` ends but
past it, as `before` shows: the places after the entry on some way that takes neither it nor a way that says the index
is not below `bound`. -/
structure Covers where
  pointer : Nat
  place : Nat
  bound : Poly
  before : List Nat

/-- A certificate of a grid's kernel. Item `i` of its program is place `2 * i`, and what runs under its guard, if it is
an access with one, place `2 * i + 1`. -/
structure Grid where
  entry : Nat
  edges : List Edge
  /-- What holds at each place, where any compare says. -/
  facts : List (Nat × List Poly)
  pointers : List Pointer
  accesses : List Access
  parts : List (Nat × Part)
  /-- What the launcher checks of the launch's numbers. -/
  conditions : Conditions
  /-- And that the memory of these pointers is at a multiple of these bytes. -/
  laid : List (Nat × Int)
  /-- And that each block has whole warps, a multiple of 32 threads. -/
  whole : Bool := false
  /-- And that each block has whole warps along x, a multiple of 32 threads, so that each warp is of one row. -/
  rows : Bool := false
  numbers : List Worked
  together : Together := {}
  /-- The places of the waits for the grids before the kernel, `griddepcontrol.wait` that no guard may skip. -/
  grids : List Nat := []
  /-- Where the kernel waits for the grids before it before each access of global memory, the places that a wait comes
  before on every way to each: GUIDE.md, "A safe kernel's early start". -/
  waited : Option (List Nat) := none
  /-- The mbarriers: GUIDE.md, "A safe kernel's bulk copies". -/
  mbarriers : List Mbarrier := []
  /-- The copies of shared memory to global memory in bulk: GUIDE.md, "A safe kernel's bulk stores". -/
  stores : List Store := []
  /-- The copies of the mbarriers that ask to cancel the launch of a block that has not started,
  `clusterlaunchcontrol.try_cancel`, the ways where an ask canceled one, and the asks of the index of the block whose
  launch it canceled: GUIDE.md, "A safe kernel's bulk copies". -/
  cancels : List Ask := []
  canceled : List Canceled := []
  ctaids : List Ctaid := []
  /-- The ends under a guard, `@p ret`, each with what the way on from it says, if kernite follows the guard: a thread
  ends there where that fails, and goes on where it holds. -/
  stops : List (Nat × Option Poly) := []
  /-- The pointers whose memory the kernel writes each element of: GUIDE.md, "A safe kernel's writes". -/
  covers : List Covers := []

/-- The atoms that get new values on the way from place `u` to place `w`: kernite gives the number of its own that item
`at` gave variable `var` as `.moving (at * 2 ^ 32 + var)`, or `.common (at * 2 ^ 32 + var)` where it is one of
`commons`, which the threads of a block have the same. A loop's rounds change on each way to its head, the item
`head`; a number of its own on each way out of the item that gave it, and on each way to it, where it is a join's; and
one of `commons` on each way out of the item. -/
def changes (commons : List (Nat × List Poly)) (u w : Nat) : Atom → Bool
  | .rounds head => w == 2 * head
  | .moving k => (k / 2 ^ 32 == w / 2 || k / 2 ^ 32 == u / 2) && u / 2 != w / 2
  | .common k => (commons.lookup k).isSome && k / 2 ^ 32 == u / 2 && u / 2 != w / 2
  | _ => false

namespace Grid

variable (c : Grid)

def factsAt (n : Nat) : List Poly := (c.facts.lookup n).getD []

def flow : Flow Nat where
  entry := c.entry
  way u w := ∃ e ∈ c.edges, e.src = u ∧ e.dst = w
  says u w := (c.edges.filter fun e => e.src == u && e.dst == w).flatMap (·.says)
  changes u w a := Certificate.changes c.together.commons u w a = true

def pointer (p : Nat) : Pointer := c.pointers.getD p ⟨1, 1, false, false⟩

def kernel : Kernel Nat where
  flow := c.flow
  accesses x := ∃ a ∈ c.accesses, x = ⟨a.place, a.pointer, a.offset, a.bytes, a.need, a.write, a.atomic⟩
  pointers := c.pointer

end Grid

/-- The numbers of a launch, and 0 for each of a thread's. -/
def given (l : Launch) : Env := fun a => match a with | .launch q => l.numbers q | _ => 0

namespace Grid

variable (c : Grid)

/-- A launch that runs a thread and holds what the launcher checks. -/
structure Meets (l : Launch) : Prop where
  nonneg : ∀ q, 0 ≤ l.numbers q
  threads : ∀ d, 1 ≤ l.numbers (.threads d)
  blocks : ∀ d, 1 ≤ l.numbers (.blocks d)
  holds : c.conditions.Hold (given l)
  laid : ∀ p b, (p, b) ∈ c.laid → b ∣ l.base p
  whole : c.whole = true → 32 ∣ l.numbers (.threads 0) * l.numbers (.threads 1) * l.numbers (.threads 2)
  rows : c.rows = true → 32 ∣ l.numbers (.threads 0)

end Grid

theorem given_runs {c : Grid} {l : Launch} (meets : c.Meets l) : Runs (given l) := by
  refine ⟨fun a => ?_, fun a size => ?_⟩
  · cases a <;> first | exact meets.nonneg _ | exact Int.le_refl 0
  · cases a with
    | launch q =>
      cases q with
      | threads d => exact meets.threads d
      | blocks d => exact meets.blocks d
      | param i => simp [isSize] at size
      | len i => simp [isSize] at size
      | shared => simp [isSize] at size
      | cluster => simp [isSize] at size
    | thread d => simp [isSize] at size
    | rank => simp [isSize] at size
    | block d => simp [isSize] at size
    | rounds h => simp [isSize] at size
    | moving k => simp [isSize] at size
    | common k => simp [isSize] at size

theorem given_same {l : Launch} {v : Env} (gives : l.Gives v) : SameLaunch v (given l) := fun q => gives q

/-- What the conditions say of a launch's number holds for each thread of the launch. -/
theorem checked {c : Grid} {l : Launch} (meets : c.Meets l) {p : Poly}
    (is : implied c.conditions.sums p = true) {v : Env} (gives : l.Gives v) : 0 ≤ eval v p := by
  rw [eval_only (given_same gives) (implied_only is)]
  exact implied_sound is (given_runs meets) meets.holds.sums

/-- A bound the facts say of `p`, which is not below 0 for any thread of the launch. -/
theorem bounded {c : Grid} {l : Launch} (meets : c.Meets l) {facts : List Poly} {p : Poly}
    (is : proves facts c.conditions p = true) :
    ∃ r, Least facts p r ∧ ∀ v, l.Gives v → 0 ≤ eval v r := by
  obtain ⟨r, least, only, there⟩ := proves_least is (given_runs meets) meets.holds
  exact ⟨r, least, fun v gives => by rw [eval_only (given_same gives) only]; exact there⟩

/-! ## A thread's part -/

def Part.axis (f : Part) (d : Fin 3) : Steps := if d = 0 then f.x else if d = 1 then f.y else f.z

def threads (d : Fin 3) : Poly := atom (.launch (.threads d))

def blocks (d : Fin 3) : Poly := atom (.launch (.blocks d))

/-- The part a pointer has where kernite claims none: a thread's index along each axis, apart along each. No access is
checked against it. -/
def Part.whole : Part :=
  ⟨[], ⟨const 1, threads 0⟩, ⟨const 1, threads 1⟩, ⟨const 1, threads 2⟩,
    [(0, false), (0, true), (1, false), (1, true), (2, false), (2, true)], [], 0⟩

/-- The step of its digit `g`: what multiplies the block's index along `g.1` where `g.2`, and else the thread's. -/
def Part.step (f : Part) (g : Digit) : Poly := if g.2 then (f.axis g.1).block else (f.axis g.1).thread

/-- All that the threads or the blocks of a grid reach by digit `g`. -/
def Part.grid (f : Part) (g : Digit) : Poly :=
  if g.2 then mul (f.axis g.1).block (blocks g.1) else mul (f.axis g.1).thread (threads g.1)

/-- The part on a launch whose numbers `v` gives. -/
def Part.at (f : Part) (v : Env) : Frame where
  shift := eval v f.shift
  axes d := ⟨eval v (f.axis d).thread, eval v (f.axis d).block, isZero (f.axis d).thread, isZero (f.axis d).block,
    f.pins.lookup (.thread d), f.pins.lookup (.block d)⟩
  order := f.order
  top := f.top

/-- What a launch holds along `d` for the threads to keep to their parts: `Axis.Holds`; and the order has the digit of
each index along `d` whose step is not 0, and no other. -/
def axisOk (sums : List Poly) (f : Part) (d : Fin 3) : Bool :=
  let a := f.axis d
  launchOnly a.thread && launchOnly a.block &&
  (!isZero a.thread || implied sums (sub (const 1) (threads d)) || (f.pins.lookup (.thread d)).isSome) &&
  (!isZero a.block || implied sums (sub (const 1) (blocks d)) || (f.pins.lookup (.block d)).isSome) &&
  (decide ((d, false) ∈ f.order) == !isZero a.thread) && (decide ((d, true) ∈ f.order) == !isZero a.block)

def partOk (sums : List Poly) (f : Part) : Bool :=
  launchOnly f.shift && decide f.order.Nodup && [0, 1, 2].all (axisOk sums f)

theorem mem_three (d : Fin 3) : d ∈ ([0, 1, 2] : List (Fin 3)) := by
  revert d
  decide

theorem axisOk_of {sums : List Poly} {f : Part} (ok : partOk sums f = true) (d : Fin 3) : axisOk sums f d = true := by
  simp only [partOk, Bool.and_eq_true] at ok
  exact List.all_eq_true.1 ok.2 d (mem_three d)

theorem part_holds {c : Grid} {l : Launch} (meets : c.Meets l) {f : Part}
    (ok : partOk c.conditions.sums f = true) :
    (f.at (given l)).Holds (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d)) := by
  have gives : l.Gives (given l) := fun _ => rfl
  have nodup : f.order.Nodup := by
    simp only [partOk, Bool.and_eq_true, decide_eq_true_eq] at ok
    exact ok.1.2
  refine ⟨fun d => ?_, nodup, fun ⟨d, block⟩ => ?_⟩
  · have at_d := axisOk_of ok d
    simp only [axisOk, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq] at at_d
    obtain ⟨⟨⟨⟨_, thread⟩, block⟩, _⟩, _⟩ := at_d
    refine ⟨fun none => ⟨eval_isZero none, ?_⟩, fun none => ⟨eval_isZero none, ?_⟩⟩
    · simp only [Part.at] at none ⊢
      rcases thread with (not | one) | some_
      · simp [none] at not
      · refine Or.inl ?_
        have := checked meets one gives
        simp only [eval_sub, eval_const, threads, eval_atom] at this
        have is : given l (.launch (.threads d)) = l.numbers (.threads d) := rfl
        omega
      · exact Or.inr some_
    · simp only [Part.at] at none ⊢
      rcases block with (not | one) | some_
      · simp [none] at not
      · refine Or.inl ?_
        have := checked meets one gives
        simp only [eval_sub, eval_const, blocks, eval_atom] at this
        have is : given l (.launch (.blocks d)) = l.numbers (.blocks d) := rfl
        omega
      · exact Or.inr some_
  · have at_d := axisOk_of ok d
    simp only [axisOk, Bool.and_eq_true, beq_iff_eq] at at_d
    have is : decide ((d, block) ∈ f.order)
        = (if block then !isZero (f.axis d).block else !isZero (f.axis d).thread) := by
      cases block
      · exact at_d.1.2
      · exact at_d.2
    simp only [Part.at, Axis.has]
    constructor
    · intro inside
      cases block <;> simpa [decide_eq_true inside] using is.symm
    · intro some_
      have : (if block then !isZero (f.axis d).block else !isZero (f.axis d).thread) = true := by
        cases block <;> simpa using some_
      rw [this] at is
      exact of_decide_eq_true is

/-! ## What a loop adds -/

/-- The digit that a number a loop moves is whole grids of, the last of the order: the monomial's quotient by the
grid's only product. -/
def wholeOf (f : Part) (m : Monomial) : Option (Digit × Monomial) :=
  f.order.reverse.findSome? fun g =>
    match norm (f.grid g) with
    | [k] =>
      (without k.atoms m.atoms).bind fun rest =>
        if k.coef ≠ 0 ∧ m.coef % k.coef = 0 then some (g, ⟨m.coef / k.coef, rest⟩) else none
    | _ => none

/-- The grids of digit `g` that the loops move the offset by. -/
def rounds (f : Part) (offset : Poly) (g : Digit) : Poly :=
  (norm offset).filterMap fun m =>
    if m.atoms.any Atom.moves then
      (wholeOf f m).bind fun (digit, q) => if digit = g then some q else none
    else none

/-- What a thread adds to the offset by digit `g`, by its index. -/
def digit (f : Part) (g : Digit) : Poly := mul (f.step g) (atom (if g.2 then .block g.1 else .thread g.1))

/-- What it adds by `g` with what the loops move there. -/
def adds (f : Part) (offset : Poly) (g : Digit) : Poly := add (digit f g) (mul (f.grid g) (rounds f offset g))

/-- The sum of what a thread adds by the digits of `gs`. -/
def addsAlong (f : Part) (offset : Poly) : List Digit → Poly
  | [] => []
  | g :: gs => add (adds f offset g) (addsAlong f offset gs)

/-- What is left of the offset past the shift and what the thread adds. -/
def rest (f : Part) (offset : Poly) : Poly := norm (sub (sub offset f.shift) (addsAlong f offset f.order))

/-- Of what is left, what moves the part by multiples of its top step: each product of atoms whose factor it divides. -/
def lifted (f : Part) (offset : Poly) : Poly :=
  if f.top = 0 then [] else (rest f offset).filter fun m => !m.atoms.isEmpty && m.coef % f.top == 0

/-- What is left past that too: the bytes into its part, where a number. -/
def start (f : Part) (offset : Poly) : Poly := norm (sub (rest f offset) (lifted f offset))

/-- What moves the part by multiples of its top step is a multiple of it. -/
theorem lifted_dvd (f : Part) (offset : Poly) (v : Env) : f.top ∣ eval v (lifted f offset) := by
  apply dvd_eval
  intro m hm
  unfold lifted at hm
  split at hm
  · simp at hm
  · simp only [List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hm
    exact Int.dvd_of_emod_eq_zero hm.2.2

/-- The number `p` is, if it has no atom. -/
def constant (p : Poly) : Option Int :=
  match p with
  | [] => some 0
  | [m] => if m.atoms = [] then some m.coef else none
  | _ => none

theorem eval_constant {p : Poly} {k : Int} (h : constant p = some k) (v : Env) : eval v p = k := by
  unfold constant at h
  split at h
  · cases h; rfl
  · rename_i m
    split at h
    · rename_i none
      cases h
      simp [none, product]
    · cases h
  · cases h

/-- The splits of a list, into what is before an item, the item and what is after. -/
def splits {α : Type} : List α → List (List α × α × List α)
  | [] => []
  | d :: ds => ([], d, ds) :: (splits ds).map fun (b, e, a) => (d :: b, e, a)

theorem mem_splits {α : Type} {before after : List α} {d : α} {order : List α}
    (is : order = before ++ d :: after) : (before, d, after) ∈ splits order := by
  induction before generalizing order with
  | nil => subst is; simp [splits]
  | cons e before ih =>
    subst is
    simp only [List.cons_append, splits, List.mem_cons, List.mem_map, Prod.mk.injEq]
    exact Or.inr ⟨(before, d, after), ih rfl, rfl, rfl, rfl⟩

/-- Whether what the digits before each add stays within its step, on each launch that holds the conditions:
`Frame.Stacked`, but for the first digit, where nothing is before. -/
def stackedOk (facts : List Poly) (c : Conditions) (f : Part) (offset : Poly) : Bool :=
  f.order.head?.all fun first =>
    (splits f.order).all fun (before, g, _) =>
      before.isEmpty ||
        (proves facts c (addsAlong f offset before) &&
          proves facts c (sub (sub (f.step g) (f.step first)) (addsAlong f offset before)))

/-- Whether the bytes of an access, `at_` bytes into its part past what all the digits add, are within the part's top
step, where it has one, on each launch that holds the conditions: `Frame.Topped`. -/
def toppedOk (facts : List Poly) (c : Conditions) (f : Part) (offset : Poly) (at_ bytes : Int) : Bool :=
  f.top == 0 ||
    proves facts c (add (const at_) (addsAlong f offset f.order)) &&
      proves facts c (sub (const (f.top - at_ - bytes)) (addsAlong f offset f.order))

/-- An access of a pointer the kernel may write, in its thread's part. -/
def apartOk (facts : List Poly) (c : Conditions) (f : Part) (offset : Poly) (bytes : Int) : Bool :=
  f.order.isEmpty ||
    (constant (start f offset)).any fun at_ =>
      (f.order.head?.all fun first => decide (0 ≤ at_) && implied c.sums (sub (f.step first) (const (at_ + bytes)))) &&
        stackedOk facts c f offset && toppedOk facts c f offset at_ bytes

theorem eval_addsAlong (f : Part) (offset : Poly) (gs : List Digit) (v : Env) (add' : Digit → Int)
    (each : ∀ g ∈ gs, eval v (adds f offset g) = add' g) : eval v (addsAlong f offset gs) = (gs.map add').sum := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    simp only [addsAlong, eval_add, List.map_cons, List.sum_cons]
    rw [each g (by simp), ih fun e he => each e (by simp [he])]

/-- The step of a digit and its grid, where its axis's steps are numbers of the launch's alone. -/
theorem part_step (f : Part) {v w : Env} (same : SameLaunch v w) (g : Digit)
    (only : launchOnly (f.axis g.1).thread = true) (only' : launchOnly (f.axis g.1).block = true) :
    eval v (f.step g) = (f.at w).step g ∧ eval v (f.grid g) =
      (f.at w).step g * Digit.count (fun d => w (.launch (.threads d))) (fun d => w (.launch (.blocks d))) g := by
  obtain ⟨d, block⟩ := g
  have t := eval_only same only
  have b := eval_only same only'
  have one := same (.threads d)
  have other := same (.blocks d)
  cases block <;>
    simp [Part.step, Part.grid, Frame.step, Axis.step, Digit.count, Part.at, threads, blocks, t, b, one, other]

theorem apart_found {c : Grid} {l : Launch} (meets : c.Meets l) {f : Part}
    (ok : partOk c.conditions.sums f = true) {facts : List Poly} {offset : Poly} {bytes : Int}
    (is : apartOk facts c.conditions f offset bytes = true) :
    (f.at (given l)).order = [] ∨ ∃ at_, (f.at (given l)).Within at_ bytes
      ∧ ∀ v, v.Valid → l.Gives v → (∀ g ∈ facts, 0 ≤ eval v g) → ∃ loops : Digit → Int, ∃ q : Int,
        (f.at (given l)).Moves (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d)) loops
        ∧ (f.at (given l)).Stacked ((f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
        ∧ (f.at (given l)).Topped at_ bytes
          ((f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
        ∧ eval v offset = (f.at (given l)).address at_
          ((f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
          + (f.at (given l)).top * q := by
  simp only [apartOk, Bool.or_eq_true] at is
  rcases is with none | is
  · exact Or.inl (by simpa [Part.at] using none)
  obtain ⟨at_, found, is⟩ := any_get is
  rw [Bool.and_eq_true, Bool.and_eq_true] at is
  obtain ⟨⟨within, stacked⟩, topped⟩ := is
  have shift_only : launchOnly f.shift = true := by
    simp only [partOk, Bool.and_eq_true] at ok
    exact ok.1.1
  have axis_only : ∀ d, launchOnly (f.axis d).thread = true ∧ launchOnly (f.axis d).block = true := by
    intro d
    have at_d := axisOk_of ok d
    simp only [axisOk, Bool.and_eq_true] at at_d
    exact ⟨at_d.1.1.1.1.1, at_d.1.1.1.1.2⟩
  have gives : l.Gives (given l) := fun _ => rfl
  refine Or.inr ⟨at_, fun first head => ?_, fun v valid gives_v held => ?_⟩
  · simp only [Part.at] at head
    rw [head] at within
    simp only [Option.all_some, Bool.and_eq_true, decide_eq_true_eq] at within
    have room := checked meets within.2 gives
    simp only [eval_sub, eval_const] at room
    have step := (part_step f (v := given l) (w := given l) (fun _ => rfl) first (axis_only first.1).1
      (axis_only first.1).2).1
    exact ⟨within.1, by omega⟩
  · have same : SameLaunch v (given l) := given_same gives_v
    refine ⟨fun g => eval v (mul (f.grid g) (rounds f offset g)), eval v (lifted f offset) / f.top, ?_, ?_, ?_, ?_⟩
    all_goals
      have each : ∀ g, eval v (adds f offset g) = (f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d))
          (fun g => eval v (mul (f.grid g) (rounds f offset g))) g := by
        rintro ⟨d, block⟩
        have t := eval_only same (axis_only d).1
        have b := eval_only same (axis_only d).2
        cases block <;> simp [adds, digit, eval_add, eval_mul, eval_atom, Frame.adds, Frame.step, Axis.step, Part.step,
          Digit.index, Part.at, t, b]
    · intro g _
      have grid := (part_step f same g (axis_only g.1).1 (axis_only g.1).2).2
      exact ⟨eval v (rounds f offset g), by simp only [eval_mul, grid]; rfl⟩
    · intro first before g after head split
      simp only [Part.at] at head split
      simp only [stackedOk, head, Option.all_some] at stacked
      have this_ := List.all_eq_true.1 stacked (before, g, after) (mem_splits split)
      simp only [Bool.or_eq_true, Bool.and_eq_true, List.isEmpty_iff] at this_
      have steps : ∀ e, eval v (f.step e) = (f.at (given l)).step e := fun e =>
        (part_step f same e (axis_only e.1).1 (axis_only e.1).2).1
      rcases this_ with nothing | both
      · subst nothing
        have : g = first := by
          rw [split] at head
          simpa using head
        simp [this]
      · obtain ⟨r, least, is⟩ := bounded meets both.1
        obtain ⟨r', least', is'⟩ := bounded meets both.2
        have low := Int.le_trans (is v gives_v) (least_le valid held least)
        have high := Int.le_trans (is' v gives_v) (least_le valid held least')
        have sum := eval_addsAlong f offset before v _ fun e _ => each e
        rw [sum] at low
        simp only [eval_sub, sum, steps] at high
        exact ⟨low, by omega⟩
    · intro zero
      have top : (f.at (given l)).top = f.top := rfl
      have order : (f.at (given l)).order = f.order := rfl
      rw [top] at zero ⊢
      rw [order]
      simp only [toppedOk, Bool.or_eq_true, beq_iff_eq, zero, false_or, Bool.and_eq_true] at topped
      obtain ⟨r, least, is⟩ := bounded meets topped.1
      obtain ⟨r', least', is'⟩ := bounded meets topped.2
      have low := Int.le_trans (is v gives_v) (least_le valid held least)
      have high := Int.le_trans (is' v gives_v) (least_le valid held least')
      have sum := eval_addsAlong f offset f.order v _ fun e _ => each e
      simp only [eval_add, eval_sub, eval_const, sum] at low high
      omega
    · have value := eval_constant found v
      rw [start, eval_norm, eval_sub, rest, eval_norm] at value
      simp only [eval_sub] at value
      have sum := eval_addsAlong f offset f.order v _ fun e _ => each e
      have shift := eval_only same shift_only
      have lift := Int.mul_ediv_cancel' (lifted_dvd f offset v)
      simp only [Frame.address, Part.at] at sum ⊢
      omega

/-! ## Apart in shared memory -/

/-- Whether no atom of the shift is a thread's index, nor one that a loop moves: `Reach.Still`. -/
def still (r : Reach) : Bool :=
  r.shift.all fun m => m.atoms.all fun a => (match a with | .thread _ => false | _ => true) && !a.moves

/-- The three axes. -/
def axes : List (Fin 3) := [0, 1, 2]

theorem mem_axes (d : Fin 3) : d ∈ axes := by revert d; decide

/-- Whether, for each two axes along which `k` has steps in order, the launch holds the greater past all that the
threads of a block add along the other: `nested` of `proof.rs` makes each a condition. -/
def nested (sums : List Poly) (k : Axes Int) : Bool :=
  axes.all fun e => axes.all fun f => e == f || !decide (0 < k.get e) || !decide (k.get e ≤ k.get f) ||
    implied sums (sub (const (k.get f)) (mul (const (k.get e)) (threadsAlong e)))

/-- Whether along each axis where `k` has no step, a launch has one thread in a block, or the compares keep `a` and `b`
to one index, the same: `meet` of `proof.rs`. -/
def fixedAlong (sums : List Poly) (a b : Reach) (k : Axes Int) : Bool :=
  axes.all fun e => k.get e != 0 || implied sums (sub (const 1) (threadsAlong e)) ||
    (a.pinned e && b.pinned e && a.least.get e == b.least.get e)

/-- Whether the bytes of `a` are all on one side of those of `b`, by one of the ways `Ranges` has, on a launch that
holds `sums`: `ranges` of `proof.rs`. -/
def ranges (sums : List Poly) (a b : Reach) : Bool :=
  nonneg (sub b.start a.finish) || nonneg (sub a.start b.finish) || implied sums (sub b.start a.finish) ||
    implied sums (sub a.start b.finish)

/-- Whether `a` and `b` are apart by one of the ways `Apart` has, on a launch that holds `sums`: `meet` of `proof.rs`
says no. -/
def apart (sums : List Poly) (a b : Reach) : Bool :=
  a.array != b.array ||
    (axes.all fun e => implied sums (sub (const 1) (threadsAlong e)) ||
      (a.pinned e && b.pinned e && a.least.get e == b.least.get e)) ||
    (still a && still b &&
      ((decide (a.steps = b.steps) && (flat a.steps).any fun (u, k) => nested sums k && fixedAlong sums a b k &&
          (constant (norm (sub a.shift b.shift))).any fun d => distanceApart (a.line u k) (b.line u k) d) ||
        (decide (a.steps = b.steps) && fixedAlong sums a b a.steps &&
          (constant (norm (sub a.shift b.shift))).any fun d => boxApart a b d) ||
        ranges sums a b))

theorem still_of {r : Reach} (h : still r = true) : r.Still := by
  intro m hm a ha
  have := List.all_eq_true.1 (List.all_eq_true.1 h m hm) a ha
  cases a <;> simp_all

theorem ranges_of {sums : List Poly} {a b : Reach} (h : ranges sums a b = true) :
    Ranges (fun p => implied sums p = true) a b := by
  simp only [ranges, Bool.or_eq_true] at h
  rcases h with ((below | above) | below) | above
  · refine .below ⟨norm (sub b.start a.finish), fun v => by rw [eval_norm, eval_sub], fun m hm => ?_⟩
    simpa using List.all_eq_true.1 below m hm
  · refine .above ⟨norm (sub a.start b.finish), fun v => by rw [eval_norm, eval_sub], fun m hm => ?_⟩
    simpa using List.all_eq_true.1 above m hm
  · exact .below_held below
  · exact .above_held above

/-- Along each axis where `k` has no step, one thread, or one index that both are made at, as `fixedAlong` says. -/
theorem fixed_of {sums : List Poly} {a b : Reach} {k : Axes Int} (fixed : fixedAlong sums a b k = true) (e : Fin 3)
    (zero : k.get e = 0) : implied sums (sub (const 1) (threadsAlong e)) = true ∨
      (a.pinned e = true ∧ b.pinned e = true ∧ a.least.get e = b.least.get e) := by
  have := List.all_eq_true.1 fixed e (mem_axes e)
  simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, Bool.and_eq_true, beq_iff_eq] at this
  rcases this with (nonzero | one) | ⟨⟨pa, pb⟩, least⟩
  · exact absurd zero nonzero
  · exact Or.inl one
  · exact Or.inr ⟨pa, pb, least⟩

theorem apart_sound {sums : List Poly} {a b : Reach} (h : apart sums a b = true) :
    Apart (fun p => implied sums p = true) a b := by
  simp only [apart, Bool.or_eq_true, bne_iff_ne, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with (differ | one) | ⟨⟨stilla, stillb⟩, how⟩
  · exact .variables differ
  · refine .one fun e => ?_
    have := List.all_eq_true.1 one e (mem_axes e)
    simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at this
    rcases this with one | ⟨⟨pa, pb⟩, least⟩
    · exact Or.inl one
    · exact Or.inr ⟨pa, pb, least⟩
  have stills : a.Still ∧ b.Still := ⟨still_of stilla, still_of stillb⟩
  rcases how with (⟨steps, distance⟩ | ⟨⟨steps, fixed⟩, box⟩) | ranges
  · obtain ⟨⟨u, k⟩, flat', both⟩ := any_get distance
    simp only [Bool.and_eq_true] at both
    obtain ⟨⟨nest, fixed⟩, found⟩ := both
    obtain ⟨d, is, apart_⟩ := any_get found
    refine .distance stills d u k steps flat' (fun v => ?_) (fun e f ef pos le => ?_) (fixed_of fixed) apart_
    · have := eval_constant is v
      rwa [eval_norm, eval_sub] at this
    · have := List.all_eq_true.1 (List.all_eq_true.1 nest e (mem_axes e)) f (mem_axes f)
      simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true', decide_eq_false_iff_not] at this
      rcases this with ((same | not) | not) | is
      · exact absurd same ef
      · exact absurd pos not
      · exact absurd le not
      · exact is
  · obtain ⟨d, is, apart_⟩ := any_get box
    refine .box stills d steps (fun v => ?_) (fixed_of fixed) apart_
    have := eval_constant is v
    rwa [eval_norm, eval_sub] at this
  · exact .ranges stills (ranges_of ranges)

/-- The constant and the factor of `index`, a thread's or a block's, of a sum of those and of what it is less by, which
is not below 0, as no number is: what the sum is at most. -/
def linear (index : Atom) : Poly → Option (Int × Int)
  | [] => some (0, 0)
  | m :: p =>
    (linear index p).bind fun (c, k) =>
      if m.atoms = [] then some (c + m.coef, k)
      else if m.atoms = [index] then some (c, k + m.coef)
      else if m.coef ≤ 0 then some (c, k)
      else none

theorem eval_linear {index : Atom} {p : Poly} {c k : Int} (h : linear index p = some (c, k)) {v : Env}
    (valid : v.Valid) : eval v p ≤ c + k * v index := by
  induction p generalizing c k with
  | nil =>
    simp only [linear, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp
  | cons m p ih =>
    simp only [linear, Option.bind_eq_some_iff] at h
    obtain ⟨⟨c', k'⟩, rest, h⟩ := h
    have ih := ih rest
    rw [eval_cons]
    split at h
    · rename_i none
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      rw [none]
      simp only [product]
      grind
    · split at h
      · rename_i one
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        rw [one]
        simp only [product]
        grind
      · split at h
        · rename_i less
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          have := Int.mul_nonpos_of_nonpos_of_nonneg less (product_nonneg valid.nonneg m.atoms)
          omega
        · simp at h

/-- Whether a fact keeps `index` to `n` or more, which none need for 0, and another to `n` or less: `Proof::pinned`, as
`c + m index >= 0` keeps it at `-(c / m)` or more where `m` is above 0, and at `c / -m` or less where it is below. -/
def pinnedBy (facts : List Poly) (index : Atom) (n : Int) : Bool :=
  (n == 0 || facts.any fun f => (linear index (norm f)).any fun (c, m) => decide (0 < m) && -(c / m) == n) &&
    (facts.any fun f => (linear index (norm f)).any fun (c, m) => decide (m < 0) && c / -m == n)

theorem pinned_sound {facts : List Poly} {index : Atom} {n : Int} (h : pinnedBy facts index n = true) {v : Env}
    (valid : v.Valid) (held : ∀ f ∈ facts, 0 ≤ eval v f) : v index = n := by
  simp only [pinnedBy, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
  have value : ∀ f ∈ facts, ∀ c m, linear index (norm f) = some (c, m) → 0 ≤ c + m * v index := by
    intro f hf c m is
    have := held f hf
    have := eval_linear is valid
    rw [eval_norm] at this
    omega
  have least : n ≤ v index := by
    rcases h.1 with zero | low
    · have := valid.nonneg index
      omega
    obtain ⟨f, hf, low⟩ := List.any_eq_true.1 low
    obtain ⟨⟨c, m⟩, is, both⟩ := any_get low
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at both
    have := value f hf c m is
    have : -v index ≤ c / m := by
      refine (Int.le_ediv_iff_mul_le both.1).2 ?_
      have : -v index * m = -(m * v index) := by grind
      omega
    omega
  obtain ⟨g, hg, high⟩ := List.any_eq_true.1 h.2
  obtain ⟨⟨c', m'⟩, is', both'⟩ := any_get high
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at both'
  have most : v index ≤ c' / -m' := by
    have := value g hg c' m' is'
    refine (Int.le_ediv_iff_mul_le (by omega)).2 ?_
    have : v index * -m' = -(m' * v index) := by grind
    omega
  omega

/-- Whether the least and the most index along each axis of the threads that make `r` are what a fact says, or 0 and
none: `narrowed` of `SharedProved`. -/
def narrowed (facts : List Poly) (r : Reach) : Bool :=
  axes.all fun d =>
    (r.least.get d == 0 ||
      facts.any fun f => (linear (.thread d) (norm f)).any fun (c, m) => decide (0 < m) && r.least.get d == -(c / m)) &&
    ((r.most.get d).isNone ||
      facts.any fun f =>
        (linear (.thread d) (norm f)).any fun (c, m) => decide (m < 0) && r.most.get d == some (c / -m))

/-- What the steps `s` along the axes add to an address, for a thread. -/
def offsetOf (s : Axes Int) : Poly :=
  add (add (mul (const s.x) (atom (.thread 0))) (mul (const s.y) (atom (.thread 1))))
    (mul (const s.z) (atom (.thread 2)))

theorem dvd_eval {d : Int} {p : Poly} (h : ∀ m ∈ p, d ∣ m.coef) (v : Env) : d ∣ eval v p := by
  induction p with
  | nil => simp
  | cons m p ih =>
    rw [eval_cons]
    exact Int.dvd_add (Int.dvd_trans (h m List.mem_cons_self) (Int.dvd_mul_right _ _))
      (ih fun n hn => h n (List.mem_cons_of_mem _ hn))

/-! ## A kernel of a grid -/

namespace Grid

variable (c : Grid)

def part (p : Nat) : Part := (c.parts.lookup p).getD Part.whole

/-- Whether a way changes none of the atoms of `p`. -/
def keeps (e : Edge) (p : Poly) : Bool :=
  p.all fun m => m.atoms.all fun a => !Certificate.changes c.together.commons e.src e.dst a

/-- Whether each place has but what every way to it says, or had before it and keeps: `Facts`. -/
def factsOk : Bool :=
  (c.factsAt c.entry).isEmpty &&
    decide (c.edges.map fun e => (e.src, e.dst)).Nodup &&
    c.edges.all fun e =>
      (c.factsAt e.dst).all fun f => e.says.contains f || ((c.factsAt e.src).contains f && c.keeps e f)

/-- Whether the part of each pointer that may be written, but by atomics alone, holds. -/
def partsOk : Bool :=
  (List.range c.pointers.length).all fun p =>
    !(c.pointer p).writable || (c.pointer p).atomic || partOk c.conditions.sums (c.part p)

/-- The claims of each access, by what they are: `gpu` asks for whole elements besides, at a multiple of what is
moved. -/
def claims (gpu : Bool) (a : Access) : List (String × Bool) :=
  let p := c.pointer a.pointer
  let facts := c.factsAt a.place
  [(s!"{a.name} moves a byte or more", decide (0 < a.bytes)),
   (s!"{a.name} writes memory it may write", !a.write || p.writable),
   (s!"{a.name} is at a multiple of {a.need} bytes",
    (a.offset.all fun m => decide (a.need ∣ m.coef)) &&
      (decide (a.need ∣ p.align) || c.laid.any fun (q, b) => q == a.pointer && decide (a.need ∣ b))),
   (s!"{a.name} is inside from where its memory starts", proves facts c.conditions a.offset),
   (s!"{a.name} is inside to where its memory ends",
    proves facts c.conditions (sub (sub (lent a.pointer p.size) a.offset) (const a.bytes))),
   (s!"{a.name} is in its thread's part",
    !p.writable || p.atomic || (decide (a.pointer < c.pointers.length)
      && apartOk facts c.conditions (c.part a.pointer) a.offset a.bytes)),
   (s!"{a.name} is at the indices its part keeps to",
    !p.writable || p.atomic || (c.part a.pointer).pins.all fun (index, n) => pinnedBy facts index n),
   (s!"{a.name} is atomic, of whole elements at a multiple of an element's bytes, as each access of its memory",
    !p.atomic || (a.atomic && decide (p.size ∣ a.need) && decide (p.size ∣ a.bytes)))] ++
  if gpu then
    [(s!"{a.name} moves whole elements", decide (p.size ∣ a.bytes)),
     (s!"{a.name} is at a multiple of all it moves, or of 16 bytes where it moves a multiple of them",
      decide (a.need = a.bytes ∨ a.need = 16 ∧ 16 ∣ a.bytes))]
  else []

def wraps (n : Worked) : List (String × Bool) :=
  let facts := c.factsAt n.place
  [(s!"{n.name} is not below 0", proves facts c.conditions n.number),
   (s!"{n.name} fits in {n.bits} bits", proves facts c.conditions (sub (const (2 ^ n.bits - 1)) n.number))]

def successors (u : Nat) : List Nat := (c.edges.filter fun e => e.src == u).map (·.dst)

/-- The numbers that decide the way from `u`: none where there is one way, and those the certificate has. -/
def decidesAt (u : Nat) : Option (List Poly) :=
  if (c.successors u).length ≤ 1 then some [] else c.together.decides.lookup u

def inLoop (loop p : Nat) : Bool := ((c.together.loops.lookup loop).getD []).contains p

def isParted (p : Nat) : Bool := c.together.parted.contains p

def wait (p : Nat) : Bool := c.together.waits.contains p

def warp (p : Nat) : Bool := c.together.warps.contains p

/-- Whether the threads of a block have the common number `.common k` the same, and not those of a warp alone. -/
def ofBlock (k : Nat) : Bool := !c.together.votes.contains k

/-- Whether the threads of a block, where `blocks`, or else of a cluster, that part at the places `parted` alone and
have the common numbers the same that `shares` says, have the atom the same: `Atom.Same`. -/
def sameAtom (blocks : Bool) (shares : Nat → Bool) (parted : Nat → Bool) : Atom → Bool
  | .block _ | .rank => blocks
  | .common k => shares k
  | .launch _ => true
  | .rounds loop => !parted (2 * loop)
  | .thread _ | .moving _ => false

/-- Whether every thread of a block, where `blocks`, or else of a cluster, that parts at the places `parted` alone and
has the common numbers the same that `shares` says, takes the same way from `u`. -/
def alikeAt (blocks : Bool) (shares : Nat → Bool) (parted : Nat → Bool) (u : Nat) : Bool :=
  (c.decidesAt u).any fun ns => ns.all fun p => p.all fun m => m.atoms.all (sameAtom blocks shares parted)

/-- Whether every thread of a block takes the same way from `u`. -/
def blockAlikeAt (u : Nat) : Bool := c.alikeAt true c.ofBlock c.isParted u

/-- The places that the threads of a warp may not all run as often: those the certificate says, or else a block's. -/
def warpParted : List Nat := c.together.warpParted.getD c.together.parted

def isWarpParted (p : Nat) : Bool := c.warpParted.contains p

/-- Whether the threads of a warp of one row have the atom the same, besides those of a block: the index along y and
z. -/
def rowAtom : Atom → Bool
  | .block _ | .launch _ | .rank => true
  | .thread d => d.val != 0
  | .rounds _ | .moving _ | .common _ => false

/-- What a split compares besides the index along x: its terms but the index alone. -/
def restOf (f : Poly) : Poly := f.filter fun m => m.atoms != [.thread 0]

/-- Whether the guard at `u` parts the threads of a block by warps of one row alone: `f` is of numbers that the threads
of such a warp have the same, or is the index along x and a multiple of 32 of them, and of two ways from `u`, one says
that `f` is not below 0, and the other that it is. -/
def splitOk (u : Nat) (f : Poly) : Bool :=
  ((f.all fun m => m.atoms.all rowAtom) || isZero (sub f (add (atom (.thread 0)) (restOf f))) &&
    ((restOf f).all fun m => m.atoms.all rowAtom && decide (32 ∣ m.coef))) &&
    c.edges.all fun e => c.edges.all fun e' => !(e.src == u && e'.src == u && e.dst != e'.dst) ||
      e.saysAs f && e'.saysAs (sub (const (-1)) f) || e.saysAs (sub (const (-1)) f) && e'.saysAs f

/-- Whether every thread of a warp takes the same way from `u`: as every thread of a block does, of those that part at
the places a warp's threads do and have every common number the same, or as a split says. -/
def warpAlikeAt (u : Nat) : Bool :=
  c.alikeAt true (fun _ => true) c.isWarpParted u || (c.together.splits.lookup u).isSome

def jump (u : Nat) : Jump := (c.together.jumps.find? fun j => j.place == u).getD ⟨u, none, []⟩

/-- Whether the places on the ways from `u` are those its jump says, among the places `parted`: `parts`, `meets` and
`restarts`. -/
def jumpOk (parted : Nat → Bool) (u : Nat) : Bool :=
  let j := c.jump u
  let within := fun s => j.join == some s || j.region.contains s
  (c.successors u).all within &&
    (j.region.all fun r => (c.successors r).all within) &&
    (j.join.isNone || (!(c.successors u).isEmpty && j.region.all fun r => !(c.successors r).isEmpty)) &&
    j.region.all parted &&
    c.together.loops.all fun l =>
      !(c.inLoop l.1 u && j.join == some (2 * l.1) && j.region.any fun r => !c.inLoop l.1 r) || parted (2 * l.1)

def since (p : Nat) : List (Option Nat) := (c.together.since.lookup p).getD []

/-- Whether the common number `.common k`, worked out from the numbers `ns`, is worked out from numbers that the threads
of a warp have the same, and given on ways from places that they all run as often and leave alike, in loops whose
rounds are among `ns`; and one that no vote gives, so of a block's threads too. -/
def commonOk (k : Nat) (ns : List Poly) : Bool :=
  (ns.all fun p => p.all fun m => m.atoms.all fun a =>
    sameAtom true (fun _ => true) c.isWarpParted a && (!c.ofBlock k || sameAtom true c.ofBlock c.isParted a))
    && c.edges.all fun e => !Certificate.changes c.together.commons e.src e.dst (.common k) ||
      !c.isWarpParted e.src && c.warpAlikeAt e.src &&
        (!c.ofBlock k || !c.isParted e.src && c.blockAlikeAt e.src) &&
        c.together.loops.all fun l => !c.inLoop l.1 e.src || ns.contains (atom (.rounds l.1))

def barrierChecks : List (String × Bool) :=
  [("a loop is entered at its head", c.together.loops.all fun l =>
      c.edges.all fun e => !c.inLoop l.1 e.dst || c.inLoop l.1 e.src || e.dst == 2 * l.1),
   ("the places a block's threads part at keep their ways apart",
      c.edges.all fun e => c.blockAlikeAt e.src || c.jumpOk c.isParted e.src),
   ("no barrier is where a block's threads part", c.together.parted.all fun p => !c.wait p),
   ("the barriers passed last are those of every way", (c.since c.entry).contains none &&
      c.edges.all fun e => (if c.wait e.src then [some e.src] else c.since e.src).all (c.since e.dst).contains),
   ("each place has one access of shared memory at most", decide (c.together.accesses.map (·.place)).Nodup),
   ("the places a warp's threads part at keep their ways apart",
      c.edges.all fun e => c.warpAlikeAt e.src || c.jumpOk c.isWarpParted e.src),
   ("no barrier and no instruction of a warp's is where a warp's threads part",
      c.warpParted.all fun p => !c.wait p && !c.warp p),
   ("each compare that parts a block by warps compares the index along x with a multiple of 32",
      c.together.splits.all fun s => c.splitOk s.1 s.2),
   ("a block has whole warps where they work together", c.together.warps.isEmpty || c.whole),
   ("a block has whole warps along x where a compare parts it by warps", c.together.splits.isEmpty || c.rows),
   ("each number that the threads of a block, or of a warp, have the same is given where they all run as often and \
      leave alike, from numbers they have the same and the rounds of each loop around it",
      c.together.commons.all fun (k, ns) => c.commonOk k ns)]

def reachAt (x : Nat) : Option Reach := (c.together.accesses.find? fun a => a.place == x).map (·.reach)

def isCopy (p : Nat) : Bool := c.together.copies.contains p

def pendingAt (p : Nat) : List (Nat × Int) := (c.together.pending.lookup p).getD []

/-- What each place does of copies, as the certificate says. -/
def copying : Copying Nat where
  copy := c.isCopy
  commit p := c.together.commits.contains p
  wait p := c.together.groups.lookup p
  bulk p := c.together.bulk.contains p
  bulkCommit p := c.together.bulkCommits.contains p
  bulkWait p := c.together.bulkGroups.lookup p

/-- The barriers that may be passed last where the copy at `x` may be in flight. -/
def flightSince (x : Nat) : List (Option Nat) :=
  c.together.pending.flatMap fun e => if e.2.any (·.1 == x) then c.since e.1 else []

/-- GUIDE.md, "A safe kernel's copies", one by one. -/
def copyChecks : List (String × Bool) :=
  [("a copy is in flight after it until its thread waits for it, as every way says",
      c.edges.all fun e => (c.copying.step id e.src e.src (c.pendingAt e.src)).all fun x =>
        (c.pendingAt e.dst).any fun y => y.1 == x.1 && decide (y.2 ≤ x.2)),
   ("a thread has no copy in flight where it ends",
      c.together.pending.all fun e => e.2.isEmpty || !(c.successors e.1).isEmpty),
   ("no copy is where a thread ends", c.together.copies.all fun p => !(c.successors p).isEmpty),
   ("each copy in flight is a copy", c.together.pending.all fun e => e.2.all fun x => c.isCopy x.1),
   ("each copy writes the shared memory it says, and each in bulk to global memory reads it",
      c.together.copies.all fun p => (c.reachAt p).any fun r => r.write != c.together.bulk.contains p),
   ("a copy is apart from what another thread of its block reaches between the barriers it may be in flight between, \
     where one of them writes",
      c.together.copies.all fun x => (c.reachAt x).all fun r => c.together.accesses.all fun b =>
        c.isCopy b.place || !(c.flightSince x).any (c.since b.place).contains || !(r.write || b.reach.write) ||
          apart c.conditions.sums r b.reach),
   ("a copy is apart from what a copy of another thread of its block in flight between the same barriers reaches, \
     where one of them writes",
      c.together.copies.all fun x => (c.reachAt x).all fun r => c.together.copies.all fun y =>
        (c.reachAt y).all fun s => !(c.flightSince x).any (c.flightSince y).contains || !(r.write || s.write) ||
          apart c.conditions.sums r s),
   ("a thread reaches no byte that a copy of its own in flight reaches, where one of them writes",
      c.together.pending.all fun e => (c.reachAt e.1).all fun s => e.2.all fun x =>
        (c.reachAt x.1).all fun r => !(r.write || s.write) || ownApart r s ||
      still r && still s && ranges c.conditions.sums r s)]

/-- Whether `a` and `b` may be made between the same barriers, one writing, and not both atomic of one size. -/
def conflict (a b : SharedAccess) : Bool :=
  (a.reach.write || b.reach.write) && !(a.reach.atomic && b.reach.atomic && a.reach.bytes == b.reach.bytes) &&
    (c.since a.place).any (c.since b.place).contains

def sharedClaims (a : SharedAccess) : List (String × Bool) :=
  let facts := c.factsAt a.place
  let r := a.reach
  [(s!"{a.name} is at the address it says", isZero (sub a.address (add r.shift (offsetOf r.steps)))),
   (s!"{a.name} is inside from where its array starts", proves facts c.conditions a.address),
   (s!"{a.name} is inside to where its array ends",
    proves facts c.conditions (sub (sub a.size a.address) (const r.bytes))),
   (s!"{a.name} is at a multiple of {a.need} bytes",
    (a.address.all fun m => decide (a.need ∣ m.coef)) && decide (a.need ∣ a.align)),
   (s!"{a.name} is made by the threads it says", narrowed facts r),
   (s!"{a.name} is apart from what another thread of its block reaches between the same barriers",
    c.together.accesses.all fun b => !c.conflict a b || apart c.conditions.sums r b.reach),
   (s!"{a.name} is at a multiple of its bytes where it is atomic", !r.atomic || decide (a.need = r.bytes))]

/-- Where the kernel says it waits for the grids before it before each access of global memory: no wait comes before
the entry, each way to a waited place is from a wait or a waited place, and each access is at a waited place. -/
def earlyOk : Bool :=
  match c.waited with
  | none => true
  | some ws => !ws.contains c.entry &&
      c.edges.all (fun e => !ws.contains e.dst || c.grids.contains e.src || ws.contains e.src) &&
      c.accesses.all fun a => ws.contains a.place

/-- Whether the first thread of a block, of index 0 along each axis, may take the way `e`: it says nothing that fails
for it. -/
def firstMay (e : Edge) : Bool := !e.says.any failsFirst

/-- Whether no way comes back to place `p` once a way leaves it, as `later`, the places after it on some way, shows. -/
def onceIn (later : List Nat) (p : Nat) : Bool :=
  !later.contains p && c.edges.all fun e => !(e.src == p || later.contains e.src) || later.contains e.dst

/-- Whether no way comes back to place `p` once a way leaves it, as the places after it on some way, which the
certificate says of mbarrier `m`, show. -/
def onceAt (m : Mbarrier) (p : Nat) : Bool :=
  match m.later.lookup p with
  | some after => c.onceIn after p
  | none => false

/-- Whether mbarrier `m` has one round: one arrival, which runs at most once on a thread's way, as each copy does. -/
def single (m : Mbarrier) : Bool := m.arrives.length == 1 && m.armed.all (c.onceAt m)

/-- What the way from place `u` to `w` does of the rounds of mbarrier `m`: `event` of `Certificate::rounds` in
`crates/compile/src/certificate.rs`. -/
def event (m : Mbarrier) (u w : Nat) : Option Event :=
  match m.arrives.findIdx? (fun a => item a.place == u), m.copies.findIdx? (fun b => item b.place == u),
      m.completes.find? (fun x => x.1 == u && x.2.1 == w) with
  | some i, _, _ => some (.arrives i)
  | none, some i, _ => some (.copies i)
  | none, none, some x => some (.completes x.2.2)
  | none, none, none =>
    if c.wait u then some .barrier
    else if m.proxies.contains u then some .fences
    else if c.together.accesses.any fun a => a.place == u && m.copies.any (·.array == a.reach.array) then
      some .reaches
    else none

/-- The machine of the rounds of mbarrier `m` that a thread's way drives, as `Rounds.lean` has it. -/
def machine (m : Mbarrier) : Machine Nat Round where
  start := ⟨false, .fresh⟩
  step u w r := r.step m.expects m.bytes (c.single m) (c.event m u w)

/-- What the certificate claims of mbarrier `m`, each by what it is, and whether it holds. -/
def mbarrierClaims (m : Mbarrier) : List (String × Bool) :=
  let named := s!"the mbarrier at byte {m.offset} of variable {m.array}"
  [(s!"{named} is set up at one place", m.inits.length == 1),
   (s!"{named} is set up, arrived at and copied to by the first thread of a block alone",
    m.pinned.all fun p => (List.finRange 3).all fun d => pinnedBy (c.factsAt p) (.thread d) 0 ||
      proves (c.factsAt p) c.conditions (neg (atom (.thread d)))),
   (s!"{named} is set up at most once on a thread's way", m.inits.all (c.onceAt m)),
   (s!"on the first thread's ways, {named} is set up before each place it says",
    !m.inited.contains c.entry && c.edges.all fun e =>
      !firstMay e || !m.inited.contains e.dst || m.inits.contains e.src || m.inited.contains e.src),
   (s!"on the first thread's ways, {named} is set up and then fenced before each place it says",
    !m.fenced.contains c.entry && c.edges.all fun e =>
      !firstMay e || !m.fenced.contains e.dst || (m.fences.contains e.src && m.inited.contains e.src) ||
        m.fenced.contains e.src),
   (s!"{named} is reached after a barrier that the first thread comes to fenced, on every way",
    !m.ready.contains c.entry && (c.edges.all fun e =>
      !m.ready.contains e.dst || (c.wait e.src && m.fenced.contains e.src) || m.ready.contains e.src) &&
      m.uses.all m.ready.contains),
   (s!"each way of a thread from the entry takes {named} through the rounds that the certificate says",
    (m.roundsAt c.entry).contains (c.machine m).start && c.edges.all fun e =>
      (m.roundsAt e.src).all fun r => ((c.machine m).step e.src e.dst r).any (m.roundsAt e.dst).contains),
   (s!"each access of what {named}'s copies write is in a round that a wait saw complete",
    c.together.accesses.all fun a => !(m.copies.any (·.array == a.reach.array)) || (m.roundsAt a.place).all (·.seen)),
   (s!"where {named} has rounds, every thread of a block comes to each of its turns as often",
    c.single m || c.together.used && m.turns.all fun p => !c.isParted p),
   (s!"where {named} has rounds, no other way comes to where a wait that saw one complete goes on",
    c.single m || m.completes.all fun x => c.edges.all fun e =>
      e.dst != x.2.1 || m.completes.any fun y => y.1 == e.src && y.2.1 == x.2.1),
   (s!"where {named} has rounds, the first thread of a block runs each arrival and copy that it comes to",
    c.single m || m.armed.all fun p => p % 2 == 1 && c.edges.all fun e =>
      e.src != p - 1 || e.dst == p || !Grid.firstMay e),
   (s!"no thread ends with a copy that completes at {named} in flight",
    (c.edges.all fun e => !(m.copies.any (·.place == e.src) || m.flight.contains e.src) ||
      m.completesAt e.src e.dst || m.flight.contains e.dst) &&
      (m.flight ++ m.copies.map (·.place)).all fun p => !m.ends.contains p && c.edges.any (·.src == p)),
   (s!"{named}'s copies are inside their variables, at a multiple of 16 bytes",
    m.copies.all fun b => implied c.conditions.sums (sub b.size (const (b.offset + b.bytes))) &&
      decide (0 ≤ b.offset ∧ 16 ∣ b.offset ∧ 16 ∣ b.align ∧ 0 < b.bytes ∧ 16 ∣ b.bytes)),
   (s!"no other copy, `cp.async`, writes what {named}'s copies do",
    c.together.copies.all fun p => (c.reachAt p).all fun r => m.copies.all (·.array != r.array)),
   (s!"no access but {named}'s reaches its variable",
    (c.together.accesses.all fun a => a.reach.array != m.array) &&
      c.mbarriers.all fun n => n.copies.all (·.array != m.array))]

/-- The copies that complete at the mbarriers, each with the index of its mbarrier and its own among the mbarrier's
copies. -/
def bulks : List (Nat × Nat × Bulk) :=
  c.mbarriers.zipIdx.flatMap fun (x : Mbarrier × Nat) =>
    x.1.copies.zipIdx.map fun (y : Bulk × Nat) => (x.2, y.2, y.1)

/-- Whether two copies write no byte both, or are of one mbarrier and of no round together. -/
def bulksApart (a b : Nat × Nat × Bulk) : Bool :=
  a.2.2.array != b.2.2.array || decide (a.2.2.offset + a.2.2.bytes ≤ b.2.2.offset) ||
    decide (b.2.2.offset + b.2.2.bytes ≤ a.2.2.offset) ||
    a.1 == b.1 && !(c.mbarriers[a.1]?.any fun m => m.together a.2.1 b.2.1)

/-- Whether `later` has each place that comes after place `p` on a way that takes no way that `stop` says: the place
that each way from `p`, or from a place of `later`, comes to, but where `stop` says the way. -/
def closedFrom (later : List Nat) (p : Nat) (stop : Nat → Nat → Bool) : Bool :=
  c.edges.all fun e => !(e.src == p || later.contains e.src) || stop e.src e.dst || later.contains e.dst

/-- Whether the way from place `u` to `w` is one of `canceled`, where an ask canceled a launch, of the load at `load` if
it is given. -/
def canceledAt (load : Option Nat) (u w : Nat) : Bool :=
  c.canceled.any fun e => load.all (· == e.load) && e.src == u && e.dst == w

/-- Whether shared variable `a` has the answer of each ask to cancel a launch: each is a copy of an mbarrier's to it. -/
def answers (a : Nat) : Bool :=
  c.cancels.all fun p => c.mbarriers.any fun m => m.copies.any fun b => b.place == p.place && b.array == a

/-- What the certificate claims of the ask to cancel a launch `p`, `clusterlaunchcontrol.try_cancel`: that it is a copy
of an mbarrier's, and that no way from it comes to an ask, it or another, before it takes a way where an ask canceled
one, as PTX leaves another ask undefined once one failed. -/
def askClaim (p : Ask) : String × Bool :=
  (s!"the ask to cancel a launch at {p.place} is a copy of an mbarrier's, and no way from it comes to an ask but \
    past a way where one canceled a launch",
    c.mbarriers.any (fun m => m.copies.any (·.place == p.place)) && c.closedFrom p.later p.place (c.canceledAt none) &&
      c.cancels.all fun q => !p.later.contains q.place)

/-- What the certificate claims of the way `e` where an ask canceled a launch: that it is a way, that its load is of
the asks' answers, and that the load comes after each ask on each way from it to the jump. -/
def canceledClaim (e : Canceled) : String × Bool :=
  (s!"the way from {e.src} to {e.dst} where an ask canceled a launch is a way of the answer the asks write, which \
    place {e.load} loads after each ask on every way to the jump",
    c.edges.any (fun x => x.src == e.src && x.dst == e.dst) &&
      c.together.accesses.any (fun a => a.place == e.load && c.answers a.reach.array) &&
      c.cancels.all fun p => match e.before.lookup p.place with
        | some before => c.closedFrom before p.place (fun _ w => w == e.load) && !before.contains e.src
        | none => false)

/-- What the certificate claims of the ask `g` of the index of the block whose launch an ask canceled: that each way
from its load to it takes a way where the load says an ask canceled one, as PTX leaves it undefined where none did. -/
def ctaidClaim (g : Ctaid) : String × Bool :=
  (s!"the ask at {g.place} of the block whose launch an ask canceled comes past a way where the load at {g.load} \
    says it did, on each way from the load",
    c.closedFrom g.later g.load (c.canceledAt (some g.load)) && !g.later.contains g.place)

/-- The thread's index along x in the grid, `ctaid.x * ntid.x + tid.x`. -/
def index : Poly := [⟨1, [.block 0, .launch (.threads 0)]⟩, ⟨1, [.thread 0]⟩]

/-- Whether the way from place `u` to `w` leaves the store of `k` or comes to it, or says that the thread's index is not
below its bound. -/
def coverStop (k : Covers) (u w : Nat) : Bool :=
  u == k.place || w == k.place ||
    c.edges.any fun e => e.src == u && e.dst == w && e.says.any fun f => isZero (sub f (sub index k.bound))

/-- Whether a thread whose index is below the bound of `k` goes on at place `q`, wherever it comes to it: `q` has a way
on, and where it is an end under a guard, its way on says that the index is below the bound. -/
def goesOn (k : Covers) (q : Nat) : Bool :=
  c.edges.any (·.src == q) &&
    c.stops.all fun s => s.1 != q || s.2.any fun f => isZero (sub f (sub (sub k.bound index) (const 1)))

/-- What the certificate claims of the pointer `k` whose memory the kernel writes each element of: that the access at
its place stores an element of it, of the pointer's size, at the thread's index; that its bound is the launch's; and
that a thread whose index is below the bound goes on at each place after the entry on a way that has not come to the
store, or taken a way that says the index is not below the bound. -/
def coverClaim (k : Covers) : String × Bool :=
  (s!"each element of the memory of pointer {k.pointer} below its bound is written at place {k.place}",
    c.accesses.any (fun a => a.place == k.place && a.pointer == k.pointer && a.write && !a.atomic &&
      a.bytes == (c.pointer k.pointer).size && isZero (sub a.offset (times ⟨a.bytes, []⟩ index))) &&
    launchOnly k.bound && c.closedFrom k.before c.entry (c.coverStop k) &&
    (c.entry :: k.before).all fun q => q == k.place || c.goesOn k q)

/-- A thread's whole run, as `Walk` has it: the walk comes to where the thread ends, a place with no way on, or an end
under a guard where what its way on says fails. -/
def Whole (walk : List (Nat × Env)) : Prop :=
  ∀ q e, walk.getLast? = some (q, e) →
    (∀ w, ¬c.flow.way q w) ∨ ∃ s ∈ c.stops, s.1 = q ∧ s.2.all fun f => decide (eval e f < 0)

/-- What the certificate claims of its mbarriers. -/
def mbarrierChecks : List (String × Bool) :=
  c.mbarriers.flatMap c.mbarrierClaims ++
    [("no two bulk copies write one byte, of one mbarrier those of one round",
      decide (c.bulks.Pairwise fun a b => c.bulksApart a b = true))] ++
    (c.cancels.map c.askClaim ++ c.canceled.map c.canceledClaim ++ c.ctaids.map c.ctaidClaim)

/-- Whether place `p` writes shared variable `array`. -/
def writesAt (array p : Nat) : Bool :=
  c.together.accesses.any fun a => a.place == p && a.reach.array == array && a.reach.write

/-- What the certificate claims of the copy in bulk to global memory `s`, each by what it is, and whether it holds. -/
def storeClaims (s : Store) : List (String × Bool) :=
  let named := s!"the bulk copy at {s.place} to global memory"
  [(s!"{named} is a copy in bulk of the shared memory it reads",
    c.together.bulk.contains s.place && c.isCopy s.place && (c.reachAt s.place).any (·.array == s.array)),
   (s!"{named} writes the memory of its pointer alone",
    (c.accesses.any fun a => a.place == s.place && a.pointer == s.pointer && a.write) &&
      c.accesses.all fun a => a.pointer != s.pointer || a.place == s.place),
   (s!"{named} runs at most once on a thread's way", c.onceIn s.later s.place),
   (s!"each write of what {named} reads has a fence of its thread's after it before each barrier and {named}",
    (c.edges.all fun e => !(c.writesAt s.array e.src || s.unfenced.contains e.src) || s.fences.contains e.src ||
        s.unfenced.contains e.dst) &&
      (s.place :: c.together.waits).all fun q => !s.unfenced.contains q && !c.writesAt s.array q),
   (s!"no copy writes what {named} reads",
    (c.together.copies.all fun p => (c.reachAt p).all fun r => !r.write || r.array != s.array) &&
      c.mbarriers.all fun m => m.copies.all (·.array != s.array))]

def clusterWait (p : Nat) : Bool := c.together.cluster.waits.contains p

def isClusterParted (p : Nat) : Bool := c.together.cluster.parted.contains p

/-- Whether every thread of a cluster takes the same way from `u`. -/
def clusterAlikeAt (u : Nat) : Bool := c.alikeAt false (fun _ => false) c.isClusterParted u

def clusterSince (p : Nat) : List (Option Nat) := (c.together.cluster.since.lookup p).getD []

/-- GUIDE.md, "A safe kernel's clusters": the threads of a cluster reach each barrier of the cluster, and as often. -/
def clusterChecks : List (String × Bool) :=
  [("the places a cluster's threads part at keep their ways apart",
      c.edges.all fun e => c.clusterAlikeAt e.src || c.jumpOk c.isClusterParted e.src),
   ("no barrier of a cluster is where a cluster's threads part",
      c.together.cluster.parted.all fun p => !c.clusterWait p),
   ("the barriers of a cluster passed last are those of every way", (c.clusterSince c.entry).contains none &&
      c.edges.all fun e =>
        (if c.clusterWait e.src then [some e.src] else c.clusterSince e.src).all (c.clusterSince e.dst).contains)]

/-- What a load of another block's shared memory claims: GUIDE.md, "A safe kernel's clusters". -/
def remoteClaims (r : Remote) : List (String × Bool) :=
  let a := r.access
  let facts := c.factsAt a.place
  [(s!"{a.name} is a load", !a.reach.write),
   (s!"{a.name} is at the address it says", isZero (sub a.address (add a.reach.shift (offsetOf a.reach.steps)))),
   (s!"{a.name} is inside from where its array starts", proves facts c.conditions a.address),
   (s!"{a.name} is inside to where its array ends",
    proves facts c.conditions (sub (sub a.size a.address) (const a.reach.bytes))),
   (s!"{a.name} is at a multiple of {a.need} bytes",
    (a.address.all fun m => decide (a.need ∣ m.coef)) && decide (a.need ∣ a.align)),
   (s!"{a.name} reaches a block of its cluster",
    proves facts c.conditions r.rank &&
      proves facts c.conditions (sub (sub (atom (.launch .cluster)) (const 1)) r.rank)),
   (s!"no thread of its cluster writes what {a.name} reads between the same barriers of the cluster",
    c.together.accesses.all fun b => !(b.reach.write && b.reach.array == a.reach.array) ||
      (c.clusterSince a.place).all fun o => !(c.clusterSince b.place).contains o),
   (s!"no copy writes what {a.name} reads",
    (c.together.copies.all fun p => (c.reachAt p).all fun s => !s.write || s.array != a.reach.array) &&
      c.mbarriers.all fun m => m.copies.all (·.array != a.reach.array)),
   (s!"a barrier of its cluster comes before {a.name} on every way", !(c.clusterSince a.place).contains none),
   (s!"a barrier of its cluster comes after {a.name} on every way",
    !(c.successors a.place).isEmpty && (r.after.all fun p => c.clusterWait p || !(c.successors p).isEmpty) &&
      c.edges.all fun e => !(e.src == a.place || r.after.contains e.src && !c.clusterWait e.src) ||
        r.after.contains e.dst)]

/-- What the certificate claims, that `Grid.sound` says makes the kernel safe. -/
def safeChecks (gpu : Bool) : List (String × Bool) :=
  [("the facts are those that every way says", c.factsOk), ("each thread's part holds", c.partsOk),
    ("each access of global memory is after a wait for the grids before the kernel, on every way", c.earlyOk)] ++
    c.mbarrierChecks ++ c.stores.flatMap c.storeClaims ++ c.accesses.flatMap (c.claims gpu) ++
    c.numbers.flatMap c.wraps ++
    (if c.together.used then c.barrierChecks ++ c.copyChecks ++ c.together.accesses.flatMap c.sharedClaims else []) ++
    (if c.together.cluster.used then c.clusterChecks ++ c.together.cluster.remote.flatMap c.remoteClaims else [])

/-- Each claim of the certificate, by what it is, and whether it holds: what makes the kernel safe, and what it writes
each element of. -/
def checks (gpu : Bool) : List (String × Bool) := c.safeChecks gpu ++ c.covers.map c.coverClaim

/-- The threads that have the common number `.common n` the same: those of a warp, of a vote's answer, and else those of
a block. -/
def Sharers (n : Nat) (v w : Env) : Prop := if c.ofBlock n then SameBlock v w else Warp c.rows v w

/-- What the certificate assumes of each guard that parts its threads: those for which the numbers it compares are the
same go the same way. And of each number of its own that the threads of a block have the same: GUIDE.md, "A safe
kernel's common numbers". Threads of one block for which the numbers it is worked out from, and the rounds of each loop
around it, are the same have it the same past the way that gives it: an instruction on registers gives the same of the
same, and a load of shared memory at one address, in the same round of each loop, is between the same barriers, where
no thread writes what it reads. And threads of one warp have the answer of a vote that they make in the same round of
each loop the same: `vote.sync.ballot` gives each lane of its mask the one word of its lanes' predicates. -/
def Decided : Prop := (∀ u ns, c.together.decides.lookup u = some ns → ∀ v w v' x y x',
  Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u v w v' →
  Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u x y x' →
  (∀ p ∈ ns, eval v p = eval x p) → w = y) ∧
  ∀ n ns, c.together.commons.lookup n = some ns → ∀ u w v v' x x', c.flow.changes u w (.common n) →
    Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u v w v' →
    Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u x w x' →
    c.Sharers n v x → (∀ p ∈ ns, eval v p = eval x p) → v' (.common n) = x' (.common n)

end Grid

theorem facts_given {c : Grid} (ok : c.factsOk = true) : Facts c.flow c.factsAt := by
  simp only [Grid.factsOk, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨entry, _⟩, edges⟩ := ok
  refine ⟨by simpa [Grid.flow] using entry, fun u w way f hf => ?_⟩
  obtain ⟨e, he, rfl, rfl⟩ := way
  have := List.all_eq_true.1 (List.all_eq_true.1 edges e he) f hf
  simp only [Bool.or_eq_true, Bool.and_eq_true] at this
  rcases this with says | ⟨had, keeps⟩
  · refine Or.inr (List.mem_flatMap.2 ⟨e, List.mem_filter.2 ⟨he, by simp⟩, by simpa using says⟩)
  · refine Or.inl ⟨by simpa using had, fun m hm a ha changed => ?_⟩
    have := List.all_eq_true.1 (List.all_eq_true.1 keeps m hm) a ha
    simp only [Grid.flow] at changed
    rw [changed] at this
    simp at this

/-! ## Barriers and shared memory -/

theorem mem_successors {c : Grid} {u w : Nat} (way : c.flow.way u w) : w ∈ c.successors u := by
  obtain ⟨e, he, rfl, rfl⟩ := way
  exact List.mem_map.2 ⟨e, List.mem_filter.2 ⟨he, by simp⟩, rfl⟩

theorem alike_of {c : Grid} {blocks : Bool} {shares parted : Nat → Bool} {u : Nat}
    (is : c.alikeAt blocks shares parted u = true) (decides : Nat → Option (List Poly))
    (same : decides u = c.decidesAt u) :
    Alike blocks shares decides (2 * ·) (fun p => parted p = true) u := by
  obtain ⟨ns, found, all⟩ := any_get is
  refine ⟨ns, same ▸ found, fun p hp m hm a ha => ?_⟩
  have := List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 all p hp) m hm) a ha
  cases a with
  | block d => simpa [Grid.sameAtom, Atom.Same] using this
  | rank => simpa [Grid.sameAtom, Atom.Same] using this
  | launch q => trivial
  | rounds loop => simpa [Grid.sameAtom, Atom.Same] using this
  | thread d => simp [Grid.sameAtom] at this
  | moving k => simp [Grid.sameAtom] at this
  | common k => simpa [Grid.sameAtom, Atom.Same] using this

theorem jumpOk_region {c : Grid} {parted : Nat → Bool} {u : Nat} (ok : c.jumpOk parted u = true) {v : Nat}
    (within : Region c.flow u (c.jump u).join v) : v ∈ (c.jump u).region := by
  simp only [Grid.jumpOk, Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨first, on⟩, _⟩, _⟩, _⟩ := ok
  have into : ∀ s, (c.jump u).join ≠ some s →
      ((c.jump u).join == some s || (c.jump u).region.contains s) = true → s ∈ (c.jump u).region := by
    intro s not h
    simp only [Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at h
    exact h.resolve_left not
  induction within with
  | first way before => exact into _ before (List.all_eq_true.1 first _ (mem_successors way))
  | on _ way before ih => exact into _ before (List.all_eq_true.1 (List.all_eq_true.1 on _ ih) _ (mem_successors way))

/-- Every way from `u` that ends comes to where its jump says its ways meet. -/
theorem jumpOk_meets {c : Grid} {parted : Nat → Bool} {u j : Nat} (ok : c.jumpOk parted u = true)
    (join : (c.jump u).join = some j)
    (rest : List Nat) (ends : Ends c.flow (u :: rest)) : j ∈ rest := by
  simp only [Grid.jumpOk, Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨first, on⟩, goes⟩, _⟩, _⟩ := ok
  simp only [join, Option.isNone_some, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true'] at goes
  have walk : ∀ (rest : List Nat) (x : Nat), (x = u ∨ x ∈ (c.jump u).region) → Ends c.flow (x :: rest) →
      j ∈ rest := by
    intro rest
    induction rest with
    | nil =>
      intro x here ends
      have more : c.successors x ≠ [] := by
        rcases here with rfl | inside
        · simpa using goes.1
        · simpa using List.all_eq_true.1 goes.2 x inside
      obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ more
      obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
      obtain ⟨member, src⟩ := List.mem_filter.1 he
      exact absurd ⟨e, member, by simpa using src, rfl⟩ (ends.last x rfl e.dst)
    | cons y rest ih =>
      intro x here ends
      cases ends.path with
      | cons way path =>
        have next : ((c.jump u).join == some y || (c.jump u).region.contains y) = true := by
          rcases here with rfl | inside
          · exact List.all_eq_true.1 first y (mem_successors way)
          · exact List.all_eq_true.1 (List.all_eq_true.1 on x inside) y (mem_successors way)
        simp only [join, Bool.or_eq_true, beq_iff_eq, Option.some.injEq, List.contains_iff_mem] at next
        rcases next with rfl | inside
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (ih y (Or.inr inside) (Barriers.Ends.suffix ends (List.suffix_cons x _)))
  exact walk rest u (Or.inl rfl) ends

theorem used_lookup {c : Grid} {loop p : Nat} (is : c.inLoop loop p = true) :
    ∃ l ∈ c.together.loops, l.1 = loop := by
  unfold Grid.inLoop at is
  cases found : c.together.loops.lookup loop with
  | none => simp [found] at is
  | some ps =>
    obtain ⟨before, after, split, _⟩ := List.lookup_eq_some_iff.1 found
    exact ⟨(loop, ps), by rw [split]; simp, rfl⟩

/-- The barrier checks, one by one. -/
structure Grid.BarriersOk (c : Grid) : Prop where
  entered : (c.together.loops.all fun l =>
    c.edges.all fun e => !c.inLoop l.1 e.dst || c.inLoop l.1 e.src || e.dst == 2 * l.1) = true
  ways : (c.edges.all fun e => c.blockAlikeAt e.src || c.jumpOk c.isParted e.src) = true
  between : (c.together.parted.all fun p => !c.wait p) = true
  since : (c.since c.entry).contains none = true ∧
    (c.edges.all fun e => (if c.wait e.src then [some e.src] else c.since e.src).all (c.since e.dst).contains) = true
  nodup : (c.together.accesses.map (·.place)).Nodup
  warpWays : (c.edges.all fun e => c.warpAlikeAt e.src || c.jumpOk c.isWarpParted e.src) = true
  warpBetween : (c.warpParted.all fun p => !c.wait p && !c.warp p) = true
  splits : (c.together.splits.all fun s => c.splitOk s.1 s.2) = true
  whole : (c.together.warps.isEmpty || c.whole) = true
  rows : (c.together.splits.isEmpty || c.rows) = true
  commons : (c.together.commons.all fun (k, ns) => c.commonOk k ns) = true

theorem barriers_ok {c : Grid} (ok : c.barrierChecks.all Prod.snd = true) : c.BarriersOk := by
  simp only [Grid.barrierChecks, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true,
    decide_eq_true_eq] at ok
  obtain ⟨entered, ways, between, since, nodup, warpWays, warpBetween, splits, whole, rows, commons⟩ := ok
  exact ⟨entered, ways, between, since, nodup, warpWays, warpBetween, splits, whole, rows, commons⟩

/-- A place that not every thread that parts at `parted` alone takes the same way from has a way on. -/
theorem successors_of {c : Grid} {blocks : Bool} {shares parted : Nat → Bool} {u : Nat}
    (not : c.alikeAt blocks shares parted u = false) :
    c.successors u ≠ [] := by
  intro none
  simp [Grid.alikeAt, Grid.decidesAt, none] at not

/-- Where threads may part, the ways are as its jump says. -/
theorem jump_of_edges {c : Grid} {alike parted : Nat → Bool}
    (ways : (c.edges.all fun e => alike e.src || c.jumpOk parted e.src) = true) {u : Nat} (not : alike u = false)
    (more : c.successors u ≠ []) : c.jumpOk parted u = true := by
  obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ more
  obtain ⟨e, he, _⟩ := List.mem_map.1 hy
  obtain ⟨member, src⟩ := List.mem_filter.1 he
  have := List.all_eq_true.1 ways e member
  rw [show e.src = u by simpa using src, not] at this
  simpa using this

/-- Threads for which the numbers that decide the way from a place are the same go the same way. -/
theorem Grid.decided_at {c : Grid} (decided : c.Decided) : ∀ u ns, c.decidesAt u = some ns → ∀ v w v' x y x',
    Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u v w v' →
    Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u x y x' → (∀ p ∈ ns, eval v p = eval x p) → w = y := by
  intro u ns decides v w v' x y x' one other same
  unfold Grid.decidesAt at decides
  split at decides
  · rename_i short
    have first := mem_successors one.way
    have second := mem_successors other.way
    revert first second short
    generalize c.successors u = ways
    intro short first second
    match ways, short, first, second with
    | [a], _, first, second =>
      simp only [List.mem_singleton] at first second
      rw [first, second]
  · exact decided.1 u ns decides v w v' x y x' one other same

/-- An atom that a certificate says the threads that part at `parted` alone have the same is one they have the same. -/
theorem same_of {blocks : Bool} {shares parted : Nat → Bool} {a : Atom}
    (same : Grid.sameAtom blocks shares parted a = true) :
    Atom.Same blocks shares (2 * ·) (fun p => parted p = true) a := by
  cases a with
  | block d => simpa [Grid.sameAtom, Atom.Same] using same
  | rank => simpa [Grid.sameAtom, Atom.Same] using same
  | launch q => trivial
  | rounds loop => simpa [Grid.sameAtom, Atom.Same] using same
  | thread d => simp [Grid.sameAtom] at same
  | moving k => simp [Grid.sameAtom] at same
  | common k => simpa [Grid.sameAtom, Atom.Same] using same

/-- Of peers that part at `parted` alone and take the jumps `alike` alike, those that agree on what they have the same
have a common number that `shares` says is theirs alike past the way that gives it, where the certificate says that the
way is from a place that they all run as often and leave alike, and that the numbers it is worked out from are of atoms
they have the same. -/
theorem Grid.common_of {c : Grid} (decided : c.Decided) {peers : Env → Env → Prop} {shares parted alike : Nat → Bool}
    (sharers : ∀ v w n, shares n = true → peers v w → c.Sharers n v w)
    (claim : ∀ e ∈ c.edges, ∀ n ns, shares n = true → c.together.commons.lookup n = some ns →
      Certificate.changes c.together.commons e.src e.dst (.common n) = true →
      parted e.src = false ∧ alike e.src = true ∧
        ∀ p ∈ ns, ∀ m ∈ p, ∀ a ∈ m.atoms, Grid.sameAtom true shares parted a = true) :
    ∀ u w n, shares n = true → c.flow.way u w → c.flow.changes u w (.common n) → parted u = false ∧ alike u = true ∧
      ∀ v v' x x', Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u v w v' →
        Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u x w x' →
        (∀ a, Atom.Same true shares (2 * ·) (fun p => parted p = true) a → v a = x a) → peers v x →
        v' (.common n) = x' (.common n) := by
  intro u w n shared way changed
  obtain ⟨e, he, rfl, rfl⟩ := way
  have given : Certificate.changes c.together.commons e.src e.dst (.common n) = true := changed
  obtain ⟨ns, found⟩ : ∃ ns, c.together.commons.lookup n = some ns := by
    simp only [Certificate.changes, Bool.and_eq_true] at given
    exact Option.isSome_iff_exists.1 given.1.1
  obtain ⟨unparted, alike, same⟩ := claim e he n ns shared found given
  refine ⟨unparted, alike, fun v v' x x' one other agree peer => ?_⟩
  exact decided.2 n ns found e.src e.dst v v' x x' changed one other (sharers v x n shared peer) fun p hp =>
    eval_congr p fun m hm a ha => agree a (same_of (same p hp m hm a ha))

/-- What a certificate claims of a common number, of each way that gives it. -/
theorem Grid.common_claim {c : Grid} (ok : c.BarriersOk) {e : Edge} (he : e ∈ c.edges) {n : Nat} {ns : List Poly}
    (found : c.together.commons.lookup n = some ns)
    (changed : Certificate.changes c.together.commons e.src e.dst (.common n) = true) :
    (c.isWarpParted e.src = false ∧ c.warpAlikeAt e.src = true ∧
      ∀ p ∈ ns, ∀ m ∈ p, ∀ a ∈ m.atoms, Grid.sameAtom true (fun _ => true) c.isWarpParted a = true) ∧
    (c.ofBlock n = true → c.isParted e.src = false ∧ c.blockAlikeAt e.src = true ∧
      ∀ p ∈ ns, ∀ m ∈ p, ∀ a ∈ m.atoms, Grid.sameAtom true c.ofBlock c.isParted a = true) := by
  obtain ⟨before, after, split, _⟩ := List.lookup_eq_some_iff.1 found
  have member : (n, ns) ∈ c.together.commons := by rw [split]; simp
  have claim := List.all_eq_true.1 ok.commons (n, ns) member
  simp only [Grid.commonOk, Bool.and_eq_true] at claim
  obtain ⟨atoms, edges⟩ := claim
  have edge := List.all_eq_true.1 edges e he
  rw [changed] at edge
  simp only [Bool.not_true, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true'] at edge
  obtain ⟨⟨⟨warpParted, warpAlike⟩, which⟩, _⟩ := edge
  have same := fun p hp m hm a ha =>
    List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 atoms p hp) m hm) a ha
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at same
  refine ⟨⟨warpParted, warpAlike, fun p hp m hm a ha => (same p hp m hm a ha).1⟩, fun block => ?_⟩
  rw [block] at which
  simp only [Bool.not_true, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true'] at which
  exact ⟨which.1, which.2, fun p hp m hm a ha =>
    (same p hp m hm a ha).2.resolve_left (by simp [block])⟩

/-- A step keeps the numbers that no loop moves. -/
theorem Grid.step_kept {c : Grid} {inLoop : Nat → Nat → Prop} {u w : Nat} {v v' : Env}
    (step : Step c.flow (2 * ·) inLoop u v w v') {a : Atom} (still : a.moves = false) : v' a = v a :=
  step.kept a (fun loop is => by simp [is, Atom.moves] at still)
    (by cases a <;> simp_all [Grid.flow, Certificate.changes, Atom.moves])

/-- What a way's edge says holds after a thread's step on it. -/
theorem Grid.edge_said {c : Grid} {inLoop : Nat → Nat → Prop} {u w : Nat} {v v' : Env}
    (step : Step c.flow (2 * ·) inLoop u v w v') {e : Edge} (member : e ∈ c.edges) (src : e.src = u) (dst : e.dst = w)
    {p : Poly} (says : e.saysAs p = true) : 0 ≤ eval v' p := by
  obtain ⟨q, hq, zero⟩ := List.any_eq_true.1 says
  have holds := step.said q (List.mem_flatMap.2 ⟨e, List.mem_filter.2 ⟨member, by simp [src, dst]⟩, hq⟩)
  have := eval_isZero (v := v') zero
  simp only [eval_sub] at this
  omega

/-- GUIDE.md, "A safe kernel's warps": the threads of a warp of one row take one way from a guard that compares numbers
they have the same, or the index along x with a multiple of 32, as `splitOk` says, for they are on one side of 0 in
it, by `Warp.side`. -/
theorem Grid.split_way {c : Grid} (ok : c.BarriersOk) {u : Nat} {f : Poly} (split : c.together.splits.lookup u = some f)
    {inLoop : Nat → Nat → Prop} {v x v' x' : Env} {w y : Nat} (one : Step c.flow (2 * ·) inLoop u v w v')
    (other : Step c.flow (2 * ·) inLoop u x y x') (warp : Warp c.rows v x) : w = y := by
  obtain ⟨before, after, is, _⟩ := List.lookup_eq_some_iff.1 split
  have member : (u, f) ∈ c.together.splits := by rw [is]; simp
  have rows : c.rows = true := by
    have := ok.rows
    simp only [Bool.or_eq_true, List.isEmpty_iff] at this
    exact this.resolve_left (List.ne_nil_of_mem member)
  rw [rows] at warp
  have warp' : Warp true v' x' :=
    warp.still (fun _ moves => Grid.step_kept one moves) (fun _ moves => Grid.step_kept other moves)
  have checked := List.all_eq_true.1 ok.splits (u, f) member
  simp only [Grid.splitOk, Bool.and_eq_true, Bool.or_eq_true] at checked
  obtain ⟨form, ways⟩ := checked
  obtain ⟨_, ys, zs⟩ := Warp.index one.valid other.valid warp'
  -- The threads of the warp have the same numbers of the launch's, of the block's and the index along y and z.
  have rows_same : ∀ p : Poly, (∀ m ∈ p, m.atoms.all Grid.rowAtom = true) → eval v' p = eval x' p := fun p rows =>
    eval_congr _ fun m hm a ha => by
      have := List.all_eq_true.1 (rows m hm) a ha
      cases a with
      | block d => exact warp'.1 _ (by simp) rfl
      | rank => exact warp'.1 _ (by simp) rfl
      | launch q => exact warp'.1 _ (by simp) rfl
      | thread d =>
        obtain ⟨_ | _ | _ | n, h⟩ := d
        · simp [Grid.rowAtom] at this
        · exact ys
        · exact zs
        · omega
      | rounds _ => simp [Grid.rowAtom] at this
      | moving _ => simp [Grid.rowAtom] at this
      | common _ => simp [Grid.rowAtom] at this
  have side : 0 ≤ eval v' f ↔ 0 ≤ eval x' f := by
    rcases form with rows | ⟨form, rest⟩
    · rw [rows_same f fun m hm => List.all_eq_true.1 rows m hm]
    · have value : ∀ z, eval z f = z (.thread 0) + eval z (Grid.restOf f) := fun z => by
        have := eval_isZero (v := z) form
        simp only [eval_sub, eval_add, eval_atom] at this
        omega
      have rows : ∀ m ∈ Grid.restOf f, m.atoms.all Grid.rowAtom = true ∧ 32 ∣ m.coef := fun m hm => by
        have row := List.all_eq_true.1 rest m hm
        simp only [Bool.and_eq_true, decide_eq_true_eq] at row
        exact row
      have whole : 32 ∣ eval v' (Grid.restOf f) := dvd_eval (fun m hm => (rows m hm).2) v'
      rw [value, value, ← rows_same _ fun m hm => (rows m hm).1]
      exact Warp.side one.valid other.valid warp' whole
  apply Classical.byContradiction
  intro differ
  obtain ⟨e, he, src, dst⟩ := one.way
  obtain ⟨e', he', src', dst'⟩ := other.way
  have pair := List.all_eq_true.1 (List.all_eq_true.1 ways e he) e' he'
  have apart : (e.src == u && e'.src == u && e.dst != e'.dst) = true := by
    rw [src, src', dst, dst']
    simp [differ]
  rw [apart] at pair
  simp only [Bool.not_true, Bool.false_or, Bool.or_eq_true, Bool.and_eq_true] at pair
  rcases pair with ⟨first, second⟩ | ⟨first, second⟩
  · have a := Grid.edge_said one he src dst first
    have b := Grid.edge_said other he' src' dst' second
    simp only [eval_sub, eval_const] at b
    exact absurd (side.1 a) (by omega)
  · have a := Grid.edge_said one he src dst first
    have b := Grid.edge_said other he' src' dst' second
    simp only [eval_sub, eval_const] at a
    exact absurd (side.2 b) (by omega)

/-- The barriers of the threads that `peers` says that a certificate whose checks hold says: those that wait at the
places `wait`, which part at the places `parted` alone, as the jumps that are not `alike` say. -/
def Grid.peers (c : Grid) (ok : c.BarriersOk) (peers : Env → Env → Prop) (blocks : Bool)
    (wait shares parted alike : Nat → Bool)
    (same_way : ∀ u, alike u = true → ∀ v w v' x y x',
      Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u v w v' →
      Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u x y x' →
      (∀ a, Atom.Same blocks shares (2 * ·) (fun p => parted p = true) a → v a = x a) → peers v x → w = y)
    (jumps : ∀ u, alike u = false → c.jumpOk parted u = true) (between : ∀ p, parted p = true → wait p = false)
    (kin : ∀ v w, peers v w → (∀ q, v (.launch q) = w (.launch q)) ∧ (blocks = true → SameBlock v w))
    (symm : ∀ v w, peers v w → peers w v)
    (still : ∀ v w v' w', (∀ a, a.moves = false → v' a = v a) → (∀ a, a.moves = false → w' a = w a) → peers v w →
      peers v' w')
    (common : ∀ u w n, shares n = true → c.flow.way u w → c.flow.changes u w (.common n) → parted u = false ∧
      alike u = true ∧ ∀ v v' x x', Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u v w v' →
      Step c.flow (2 * ·) (fun loop p => c.inLoop loop p = true) u x w x' →
      (∀ a, Atom.Same blocks shares (2 * ·) (fun p => parted p = true) a → v a = x a) → peers v x →
      v' (.common n) = x' (.common n)) : Barriers c.flow peers blocks where
  wait := wait
  head := (2 * ·)
  inLoop loop p := c.inLoop loop p = true
  parted p := parted p = true
  alike u := alike u = true
  shares := shares
  same_way := same_way
  join u := (c.jump u).join
  entered u w loop way inside outside := by
    obtain ⟨e, he, rfl, rfl⟩ := way
    obtain ⟨l, member, rfl⟩ := used_lookup inside
    have := List.all_eq_true.1 (List.all_eq_true.1 ok.entered l member) e he
    simp only [Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq] at this
    rcases this with (no | had) | head
    · rw [inside] at no
      cases no
    · exact absurd had outside
    · exact head
  fixed u w a changed := by
    cases a <;> simp [Grid.flow, Certificate.changes, Atom.moves] at changed ⊢
  counted u loop _ := by simp [Grid.flow, Certificate.changes]
  common u w n same way changed := by
    obtain ⟨unparted, alike, agree⟩ := common u w n same way changed
    exact ⟨by simp [unparted], alike, agree⟩
  meets u j rest differ join ends := jumpOk_meets (jumps u (Bool.eq_false_iff.2 differ)) join rest ends
  parts u v differ within := by
    have jump := jumps u (Bool.eq_false_iff.2 differ)
    have inside := jumpOk_region jump within
    simp only [Grid.jumpOk, Bool.and_eq_true] at jump
    exact List.all_eq_true.1 jump.1.2 v inside
  restarts u loop differ inside join out := by
    have jump := jumps u (Bool.eq_false_iff.2 differ)
    obtain ⟨v, within, outside⟩ := out
    have member := jumpOk_region jump within
    simp only [Grid.jumpOk, Bool.and_eq_true] at jump
    obtain ⟨l, found, rfl⟩ := used_lookup inside
    have := List.all_eq_true.1 jump.2 l found
    simp only [Bool.or_eq_true, Bool.not_eq_true'] at this
    rcases this with no | parted
    · have yes : (c.inLoop l.1 u && (c.jump u).join == some (2 * l.1) &&
          (c.jump u).region.any fun r => !c.inLoop l.1 r) = true := by
        simp only [inside, join, beq_self_eq_true, Bool.true_and, List.any_eq_true, Bool.not_eq_true']
        exact ⟨v, member, by simpa using outside⟩
      rw [yes] at no
      cases no
    · exact parted
  none_between := between
  kin := kin
  symm := symm
  still := still


/-- The barriers of the threads of a block that a certificate whose checks hold says, where its guards are
`Decided`, of those that wait at the places `wait`, of which none parts the block. -/
def Grid.blockBarriers (c : Grid) (decided : c.Decided) (ok : c.BarriersOk) (wait : Nat → Bool)
    (between : ∀ p, c.isParted p = true → wait p = false) : Barriers c.flow :=
  c.peers ok SameBlock true wait c.ofBlock c.isParted c.blockAlikeAt
    (fun _ alike _ _ _ _ _ _ one other agree _ =>
      Alike.same_way (Grid.decided_at decided) (alike_of alike _ rfl) one other agree)
    (fun _ not => jump_of_edges ok.ways not (successors_of not)) between
    (fun _ _ block => ⟨fun _ => block _ (by simp) rfl, fun _ => block⟩) (fun _ _ block => block.symm)
    (fun _ _ _ _ kept kept' block => block.still kept kept')
    (Grid.common_of decided (fun _ _ _ shared block => by simpa [Grid.Sharers, shared] using block)
      fun _ he _ _ shared found changed => (Grid.common_claim ok he found changed).2 shared)

/-- No place that parts the threads of a block is a barrier. -/
theorem Grid.not_between {c : Grid} (ok : c.BarriersOk) (p : Nat) (parted : c.isParted p = true) :
    c.wait p = false := by
  have := List.all_eq_true.1 ok.between p (List.contains_iff_mem.1 parted)
  simpa using this

/-- The barriers of the threads of a block that a certificate whose checks hold says, where its guards are
`Decided`. -/
def Grid.barriers (c : Grid) (decided : c.Decided) (ok : c.BarriersOk) : Barriers c.flow :=
  c.blockBarriers decided ok c.wait (Grid.not_between ok)

/-- The barriers of the threads of a warp that a certificate whose checks hold says, where its guards are `Decided`:
the instructions of a warp's are among the places they wait at, and its splits are jumps they take the same way. -/
def Grid.warpBarriers (c : Grid) (decided : c.Decided) (ok : c.BarriersOk) : Barriers c.flow (Warp c.rows) :=
  c.peers ok (Warp c.rows) true (fun p => c.wait p || c.warp p) (fun _ => true) c.isWarpParted c.warpAlikeAt
    (fun _ alike _ _ _ _ _ _ one other agree warp => by
      simp only [Grid.warpAlikeAt, Bool.or_eq_true] at alike
      rcases alike with alike | split
      · exact Alike.same_way (Grid.decided_at decided) (alike_of alike _ rfl) one other agree
      · obtain ⟨f, is⟩ := Option.isSome_iff_exists.1 split
        exact Grid.split_way ok is one other warp)
    (fun u not => by
      have alike : c.alikeAt true (fun _ => true) c.isWarpParted u = false := by
        simp only [Grid.warpAlikeAt, Bool.or_eq_false_iff] at not
        exact not.1
      exact jump_of_edges ok.warpWays not (successors_of alike))
    (fun p parted => by
      have := List.all_eq_true.1 ok.warpBetween p (List.contains_iff_mem.1 parted)
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at this
      simp [this.1, this.2])
    (fun _ _ warp => ⟨fun _ => warp.1 _ (by simp) rfl, fun _ => warp.1⟩) (fun _ _ warp => warp.symm)
    (fun _ _ _ _ kept kept' warp => warp.still kept kept')
    (Grid.common_of decided (fun _ _ n _ warp => by unfold Grid.Sharers; split <;> first | exact warp.1 | exact warp)
      fun _ he _ _ _ found changed => (Grid.common_claim ok he found changed).1)

/-- Two threads of one block of a launch that holds what a certificate asks, which are of one 32 of the block's
threads in turn, are of one warp as `Warp` says. -/
theorem warp_of {c : Grid} {l : Launch} (meets : c.Meets l) {v w : Env} (gives : l.Gives v) (block : SameBlock v w)
    (same : blockIndex v / 32 = blockIndex w / 32) : Warp c.rows v w :=
  ⟨block, same, fun rows => by rw [gives (.threads 0)]; exact meets.rows rows⟩

/-- Each barrier that may be passed last at a place is among those the certificate says. -/
theorem since_mem {c : Grid} {decided : c.Decided} {ok : c.BarriersOk} {o : Option Nat} {x : Nat}
    (since : (c.barriers decided ok).Since o x) : o ∈ c.since x := by
  have step : ∀ u w, c.flow.way u w → ∀ o ∈ (if c.wait u then [some u] else c.since u), o ∈ c.since w := by
    intro u w way o member
    obtain ⟨e, he, rfl, rfl⟩ := way
    have := List.all_eq_true.1 (List.all_eq_true.1 ok.since.2 e he) o member
    simpa using this
  induction since with
  | top => simpa [Grid.flow] using ok.since.1
  | @passed b w barrier way =>
    have waits : c.wait b = true := barrier
    exact step b w way (some b) (by simp [waits])
  | @on o u w _ no way ih =>
    have waits : c.wait u = false := no
    exact step u w way o (by simpa [waits] using ih)

theorem reach_of {c : Grid} {x : Nat} {r : Reach} (is : c.reachAt x = some r) :
    ∃ a ∈ c.together.accesses, a.place = x ∧ a.reach = r := by
  simp only [Grid.reachAt, Option.map_eq_some_iff] at is
  obtain ⟨a, found, rfl⟩ := is
  exact ⟨a, List.mem_of_find?_eq_some found, by simpa using List.find?_some found, rfl⟩

theorem reach_at {c : Grid} (ok : c.BarriersOk) {a : SharedAccess} (member : a ∈ c.together.accesses) :
    c.reachAt a.place = some a.reach := by
  have one : ∀ l : List SharedAccess, (l.map (·.place)).Nodup → a ∈ l →
      (l.find? fun b => b.place == a.place) = some a := by
    intro l
    induction l with
    | nil => simp
    | cons b l ih =>
      intro nodup member
      simp only [List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and] at nodup
      rcases List.mem_cons.1 member with rfl | later
      · simp
      · have differ : b.place ≠ a.place := fun same => nodup.1 a later same.symm
        rw [List.find?_cons_of_neg (by simpa using differ)]
        exact ih nodup.2 later
  simp only [Grid.reachAt, one _ ok.nodup member, Option.map_some]

/-! ## Copies of global memory to shared memory -/

theorem way_of_mem {c : Grid} {u w : Nat} (h : w ∈ c.successors u) : c.flow.way u w := by
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 h
  obtain ⟨member, src⟩ := List.mem_filter.1 he
  exact ⟨e, member, by simpa using src, rfl⟩

theorem mem_pending {c : Grid} {p : Nat} {x : Nat × Int} (h : x ∈ c.pendingAt p) :
    ∃ l, (p, l) ∈ c.together.pending ∧ x ∈ l := by
  unfold Grid.pendingAt at h
  cases found : c.together.pending.lookup p with
  | none => simp [found] at h
  | some l =>
    obtain ⟨before, after, split, _⟩ := List.lookup_eq_some_iff.1 found
    exact ⟨l, by rw [split]; simp, by simpa [found] using h⟩

/-- Where no way goes on from `u`, `u` has no successor. -/
theorem no_successors {c : Grid} {u : Nat} (none : ∀ w, ¬c.flow.way u w) : (c.successors u).isEmpty = true := by
  cases hs : c.successors u with
  | nil => rfl
  | cons y _ => exact absurd (way_of_mem (by rw [hs]; exact List.mem_cons_self)) (none y)

/-- The copy checks, one by one. -/
structure Grid.CopiesOk (c : Grid) : Prop where
  closed : (c.edges.all fun e => (c.copying.step id e.src e.src (c.pendingAt e.src)).all fun x =>
    (c.pendingAt e.dst).any fun y => y.1 == x.1 && decide (y.2 ≤ x.2)) = true
  flightless : (c.together.pending.all fun e => e.2.isEmpty || !(c.successors e.1).isEmpty) = true
  goes_on : (c.together.copies.all fun p => !(c.successors p).isEmpty) = true
  flying : (c.together.pending.all fun e => e.2.all fun x => c.isCopy x.1) = true
  copied : (c.together.copies.all fun p => (c.reachAt p).any fun r => r.write != c.together.bulk.contains p) = true
  flight : (c.together.copies.all fun x => (c.reachAt x).all fun r => c.together.accesses.all fun b =>
    c.isCopy b.place || !(c.flightSince x).any (c.since b.place).contains || !(r.write || b.reach.write) ||
      apart c.conditions.sums r b.reach) = true
  flights : (c.together.copies.all fun x => (c.reachAt x).all fun r => c.together.copies.all fun y =>
    (c.reachAt y).all fun s => !(c.flightSince x).any (c.flightSince y).contains || !(r.write || s.write) ||
      apart c.conditions.sums r s) = true
  own : (c.together.pending.all fun e => (c.reachAt e.1).all fun s => e.2.all fun x =>
    (c.reachAt x.1).all fun r => !(r.write || s.write) || ownApart r s ||
      still r && still s && ranges c.conditions.sums r s) = true

theorem copies_ok {c : Grid} (ok : c.copyChecks.all Prod.snd = true) : c.CopiesOk := by
  simp only [Grid.copyChecks, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at ok
  obtain ⟨closed, flightless, goes_on, flying, copied, flight, flights, own⟩ := ok
  exact ⟨closed, flightless, goes_on, flying, copied, flight, flights, own⟩

/-- The copies that a certificate whose checks hold says. -/
def Grid.copiesOf (c : Grid) (ok : c.CopiesOk) : Copies c.flow where
  toCopying := c.copying
  pending := c.pendingAt
  closed u w way x a mem := by
    obtain ⟨e, he, rfl, rfl⟩ := way
    have := List.all_eq_true.1 (List.all_eq_true.1 ok.closed e he) (x, a) mem
    obtain ⟨y, hy, is⟩ := List.any_eq_true.1 this
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at is
    exact ⟨y.2, is.2, by rw [← is.1]; exact hy⟩
  ends u none := by
    have empty := no_successors none
    constructor
    · cases found : c.together.pending.lookup u with
      | none => simp [Grid.pendingAt, found]
      | some l =>
        obtain ⟨before, after, split, _⟩ := List.lookup_eq_some_iff.1 found
        have := List.all_eq_true.1 ok.flightless (u, l) (by rw [split]; simp)
        simp only [empty, Bool.not_true, Bool.or_false, List.isEmpty_iff] at this
        simp [Grid.pendingAt, found, this]
    · show c.isCopy u = false
      cases is : c.isCopy u with
      | false => rfl
      | true =>
        have := List.all_eq_true.1 ok.goes_on u (List.contains_iff_mem.1 is)
        simp [empty] at this

theorem flight_since {c : Grid} {x p : Nat} {a : Int} {o : Option Nat} (held : (x, a) ∈ c.pendingAt p)
    (since : o ∈ c.since p) : o ∈ c.flightSince x := by
  obtain ⟨l, member, inl⟩ := mem_pending held
  have flies : (l.any fun z => z.1 == x) = true := List.any_eq_true.2 ⟨(x, a), inl, by simp⟩
  exact List.mem_flatMap.2 ⟨(p, l), member, by simpa only [flies, ↓reduceIte] using since⟩

theorem copy_of_pending {c : Grid} (ok : c.CopiesOk) {x p : Nat} {a : Int} (held : (x, a) ∈ c.pendingAt p) :
    x ∈ c.together.copies := by
  obtain ⟨l, member, inl⟩ := mem_pending held
  exact List.contains_iff_mem.1 (List.all_eq_true.1 (List.all_eq_true.1 ok.flying _ member) _ inl)

/-- What a certificate whose checks hold says of its copies, as `Copies.lean` asks. -/
def Grid.copiesProved (c : Grid) {decided : c.Decided} {ok : c.BarriersOk} (copies : c.CopiesOk)
    (proved : SharedProved (c.barriers decided ok)) (reach : proved.reach = c.reachAt)
    (holds : proved.holds = fun p => implied c.conditions.sums p = true) : CopiesProved proved where
  toCopies := c.copiesOf copies
  copied x is := by
    have := List.all_eq_true.1 copies.copied x (List.contains_iff_mem.1 is)
    cases found : c.reachAt x with
    | none => simp [found] at this
    | some r => exact ⟨r, by rw [reach]; exact found⟩
  flight_free o x a p y r s held since since' access at_x at_y writes := by
    rw [reach] at at_x at_y
    obtain ⟨b, member, rfl, rfl⟩ := reach_of at_y
    have := List.all_eq_true.1 copies.flight x (copy_of_pending copies held)
    simp only [at_x, Option.all_some] at this
    have := List.all_eq_true.1 this b member
    have meets : ((c.flightSince x).any (c.since b.place).contains) = true :=
      List.any_eq_true.2 ⟨o, flight_since held (since_mem since), List.contains_iff_mem.2 (since_mem since')⟩
    have access : c.isCopy b.place = false := access
    simp only [access, meets, writes, Bool.not_true, Bool.false_or] at this
    rw [holds]
    exact apart_sound this
  flights_free o x a x' a' p q r s held held' since since' at_x at_y writes := by
    rw [reach] at at_x at_y
    have := List.all_eq_true.1 copies.flights x (copy_of_pending copies held)
    simp only [at_x, Option.all_some] at this
    have := List.all_eq_true.1 this x' (copy_of_pending copies held')
    have meets : ((c.flightSince x).any (c.flightSince x').contains) = true :=
      List.any_eq_true.2 ⟨o, flight_since held (since_mem since), List.contains_iff_mem.2
        (flight_since held' (since_mem since'))⟩
    simp only [at_y, Option.all_some, meets, writes, Bool.not_true, Bool.false_or] at this
    rw [holds]
    exact apart_sound this
  own x a y r s held at_x at_y writes := by
    rw [reach] at at_x at_y
    obtain ⟨l, member, inl⟩ := mem_pending held
    have := List.all_eq_true.1 copies.own _ member
    simp only [at_y, Option.all_some] at this
    have := List.all_eq_true.1 this _ inl
    simp only [at_x, Option.all_some, writes, Bool.not_true, Bool.false_or, Bool.or_eq_true, Bool.and_eq_true] at this
    rcases this with apart | ⟨⟨stills, stills'⟩, ranges⟩
    · exact Or.inl apart
    · rw [holds]
      exact Or.inr ⟨still_of stills, still_of stills', ranges_of ranges⟩

/-- What a certificate says of a block's barriers and shared memory. -/
structure SafeTogether (c : Grid) : Prop where
  /-- Each access of shared memory is inside its array, at its alignment. -/
  inside : ∀ l, c.Meets l → ∀ a ∈ c.together.accesses, ∀ v, Run c.flow a.place v → l.Gives v →
    0 ≤ a.reach.address v ∧ a.reach.address v + a.reach.bytes ≤ eval v a.size ∧
      a.need ∣ a.reach.address v ∧ a.need ∣ a.align
  /-- The barriers and the accesses are as `Phases.lean` asks, so that `shared_race_free` holds of them, on a launch
  that holds the conditions, as `checked` says; and the copies, `cp.async`, as `Copies.lean` asks, so that
  `copy_race_free`, `copies_race_free`, `own_race_free` and `flight_done` hold of them. -/
  barriers : c.Decided → ∃ k : Barriers c.flow, k.wait = c.wait ∧
    ∃ proved : SharedProved k, proved.reach = c.reachAt ∧ proved.holds = (fun p => implied c.conditions.sums p = true) ∧
      ∃ copies : CopiesProved proved, copies.toCopying = c.copying ∧ copies.pending = c.pendingAt
  /-- GUIDE.md, "A safe kernel's warps": "every thread of its warp reaches it, as often, in turn". The barriers that
  `Phases.lean` asks for, of the threads of a warp, `Warp` by `warp_of`, are there with the instructions of a warp's
  among the places they wait at: so, by `Barriers.same_barriers`, two threads of a warp that end pass the same of
  them, in turn, and by `Barriers.in_turn` neither has passed one that the other is not on its way to. -/
  warps : c.Decided → ∃ k : Barriers c.flow (Warp c.rows), ∀ p, k.wait p = (c.wait p || c.warp p)
  /-- And each block has whole warps, so that every lane of a warp has its thread. -/
  whole : ∀ l, c.Meets l → c.together.warps ≠ [] →
    32 ∣ l.numbers (.threads 0) * l.numbers (.threads 1) * l.numbers (.threads 2)
  /-- GUIDE.md, "A safe kernel's atomics": an atomic is at a multiple of its bytes, so that two of one size, which
  `shared_race_free` lets reach one byte, reach the same bytes, as PTX's memory model asks of two morally strong. -/
  atomics : ∀ a ∈ c.together.accesses, a.reach.atomic = true → a.need = a.reach.bytes

theorem safe_together {c : Grid} (facts : Facts c.flow c.factsAt) (ok : c.barrierChecks.all Prod.snd = true)
    (copies : c.copyChecks.all Prod.snd = true)
    (claims : ∀ a ∈ c.together.accesses, ∀ claim ∈ c.sharedClaims a, claim.2 = true) : SafeTogether c := by
  have ok := barriers_ok ok
  have copies := copies_ok copies
  have each : ∀ a ∈ c.together.accesses,
      isZero (sub a.address (add a.reach.shift (offsetOf a.reach.steps))) = true ∧
      proves (c.factsAt a.place) c.conditions a.address = true ∧
      proves (c.factsAt a.place) c.conditions (sub (sub a.size a.address) (const a.reach.bytes)) = true ∧
      ((a.address.all fun m => decide (a.need ∣ m.coef)) && decide (a.need ∣ a.align)) = true ∧
      narrowed (c.factsAt a.place) a.reach = true ∧
      (c.together.accesses.all fun b => !c.conflict a b || apart c.conditions.sums a.reach b.reach) = true ∧
      (!a.reach.atomic || decide (a.need = a.reach.bytes)) = true := by
    intro a member
    have := claims a member
    simp only [Grid.sharedClaims, List.forall_mem_cons] at this
    exact ⟨this.1, this.2.1, this.2.2.1, this.2.2.2.1, this.2.2.2.2.1, this.2.2.2.2.2.1, this.2.2.2.2.2.2.1⟩
  refine ⟨fun l meets a member v run gives => ?_, fun decided => ?_, fun decided => ?_, fun l meets some_ => ?_,
    fun a member atomic => ?_⟩
  · obtain ⟨says, low, high, aligned, _, _, _⟩ := each a member
    obtain ⟨r, least, is⟩ := bounded meets low
    obtain ⟨s, least', is'⟩ := bounded meets high
    obtain ⟨valid, held⟩ := facts_hold facts run
    have inside := shared_inside_sound valid held least least' (is v gives) (is' v gives)
    have address : eval v a.address = a.reach.address v := by
      have := eval_isZero (v := v) says
      simp only [offsetOf, eval_sub, eval_add, eval_mul, eval_const, eval_atom] at this
      simp only [Reach.address, index]
      omega
    simp only [Bool.and_eq_true, decide_eq_true_eq] at aligned
    rw [address] at inside
    refine ⟨inside.1, inside.2, ?_, aligned.2⟩
    rw [← address]
    exact dvd_eval (fun m hm => of_decide_eq_true (List.all_eq_true.1 aligned.1 m hm)) v
  · refine ⟨c.barriers decided ok, rfl, ⟨{
      reach := c.reachAt
      facts := c.factsAt
      given := facts
      narrowed := fun x r is d => ?_
      holds := fun p => implied c.conditions.sums p = true
      launched := fun p is v w still => eval_only (fun q => still (.launch q) rfl) (implied_only is)
      race_free := fun o x y r s since since' at_x at_y writes strong => ?_
    }, rfl, rfl, c.copiesProved copies _ rfl rfl, rfl, rfl⟩⟩
    · obtain ⟨a, member, rfl, rfl⟩ := reach_of is
      have := List.all_eq_true.1 (each a member).2.2.2.2.1 d (mem_axes d)
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at this
      obtain ⟨least, most⟩ := this
      constructor
      · rcases least with zero | found
        · exact Or.inl zero
        · obtain ⟨f, hf, is⟩ := List.any_eq_true.1 found
          obtain ⟨⟨k, m⟩, linear_, both⟩ := any_get is
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at both
          exact Or.inr ⟨f, hf, k, m, fun v ok => by rw [← eval_norm]; exact eval_linear linear_ ok, both.1, both.2⟩
      · rcases most with none | found
        · exact Or.inl (by simpa using none)
        · obtain ⟨f, hf, is⟩ := List.any_eq_true.1 found
          obtain ⟨⟨k, m⟩, linear_, both⟩ := any_get is
          simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at both
          exact Or.inr ⟨f, hf, k, m, fun v ok => by rw [← eval_norm]; exact eval_linear linear_ ok, both.1, both.2⟩
    · obtain ⟨a, member, rfl, rfl⟩ := reach_of at_x
      obtain ⟨b, member', rfl, rfl⟩ := reach_of at_y
      have := List.all_eq_true.1 (each a member).2.2.2.2.2.1 b member'
      have conflicting : c.conflict a b = true := by
        simp only [Grid.conflict, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true, List.contains_iff_mem,
          Bool.not_eq_true']
        refine ⟨⟨writes, ?_⟩, o, since_mem since, since_mem since'⟩
        cases ha : a.reach.atomic <;> cases hb : b.reach.atomic <;> simp_all
      rw [conflicting] at this
      exact apart_sound (by simpa using this)
  · exact ⟨c.warpBarriers decided ok, fun p => rfl⟩
  · have whole := ok.whole
    simp only [Bool.or_eq_true, List.isEmpty_iff] at whole
    rcases whole with none | whole
    · exact absurd none some_
    · exact meets.whole whole
  · have := (each a member).2.2.2.2.2.2
    simp only [atomic, Bool.not_true, Bool.false_or, decide_eq_true_eq] at this
    exact this

/-- What the first thread of a block does on each of its ways from the entry to place `b`: it passes a place that sets
the mbarrier up and goes on, and then a place that fences, and goes on. -/
def FirstFenced (c : Grid) (m : Mbarrier) (b : Nat) : Prop :=
  ∀ run : List (Nat × Env), Walk c.flow run → ∀ v, run.head? = some (c.entry, v) → (∀ d, v (.thread d) = 0) →
    (run.map Prod.fst).getLast? = some b →
    ∃ s y t, run.map Prod.fst = s ++ y :: t ∧ t ≠ [] ∧ y ∈ m.fences ∧ ∃ x w, [x, w] <:+: s ++ [y] ∧ x ∈ m.inits

/-- What a certificate says of an mbarrier: GUIDE.md, "A safe kernel's bulk copies". Each thread's way is as
`Mbarriers.lean` and `Rounds.lean` take it; and by PTX's mbarrier, as their headers say, the first thread of a block
sets it up and fences before the barrier before each use of it, which by `Barriers.in_turn` every thread of the block
passes. Each round's arrival expects the bytes that the copies of the round write, and a wait that sees the round
complete sees them. Where it has rounds, every thread of the block passes its turns and the barriers in turn, so that
the threads are in one round at each barrier: one arms the next only past a barrier that each passed once a wait saw
the last complete, and once it fenced what it reached of what the copies write, and reaches no more of it between that
barrier and the arrival or copy that arms it. -/
structure MbarrierSafe (c : Grid) (m : Mbarrier) : Prop where
  /-- One place sets it up. -/
  one : m.inits.length = 1
  /-- The first thread of a block alone sets it up, arrives at it and copies. -/
  first : ∀ l, c.Meets l → ∀ p ∈ m.pinned, ∀ v, Run c.flow p v → l.Gives v → ∀ d, v (.thread d) = 0
  /-- It sets it up at most once on a thread's way. -/
  once : ∀ p ∈ m.inits, ∀ pre post, Path c.flow (pre ++ p :: post) → p ∉ post
  /-- On a thread's way from the entry, a barrier comes before each use of it, one that the first thread comes to
  after it set it up and fenced. -/
  ready : ∀ pre p post, Path c.flow (pre ++ p :: post) → (pre ++ [p]).head? = some c.entry → p ∈ m.uses →
    ∃ b w, [b, w] <:+: pre ++ [p] ∧ c.wait b = true ∧ FirstFenced c m b
  /-- A thread's way from the entry takes the machine of its rounds to the end of the way, with no step that the
  rules refuse, in a round that the certificate says of the place it stops at. -/
  rounds : ∀ run, Path c.flow run → run.head? = some c.entry → ∀ p, run.getLast? = some p →
    ∃ r, (c.machine m).run (c.machine m).start run = some r ∧ r ∈ m.roundsAt p
  /-- On a thread's way from an access of what its copies write to an arrival or a copy, a fence of the thread's for the
  async proxy, by which a copy writes, comes, and then a barrier. -/
  refenced : ∀ pre p q rest, Path c.flow (pre ++ p :: q :: rest) → (pre ++ [p]).head? = some c.entry →
    c.event m p q = some .reaches → ∀ u w, [u, w] <:+ p :: q :: rest → Event.arms (c.event m u w) →
      Refenced (c.event m) (p :: q :: rest)
  /-- Each such round at an access of what its copies write is one that a wait saw complete. -/
  seen : ∀ a ∈ c.together.accesses, (∃ b ∈ m.copies, b.array = a.reach.array) → ∀ r ∈ m.roundsAt a.place,
    r.seen = true
  /-- Where it has one round, one arrival arms it, and that and each copy run at most once on a thread's way. -/
  single : c.single m = true → m.arrives.length = 1 ∧ ∀ p ∈ m.armed, ∀ pre post, Path c.flow (pre ++ p :: post) →
    p ∉ post
  /-- Where it has rounds, the barriers that `Phases.lean` asks for, of the threads of a block, are there with its
  turns among the places they wait at: so, by `Barriers.same_barriers`, two threads of a block that end pass the same
  of them, in turn, and by `Barriers.in_turn` neither has passed one that the other is not on its way to. -/
  turns : c.single m = false → c.Decided → ∃ k : Barriers c.flow, ∀ p, k.wait p = (c.wait p || m.turns.contains p)
  /-- And no way comes to where a wait that saw a round complete goes on but such a way. -/
  joined : c.single m = false → ∀ x ∈ m.completes, ∀ v, c.flow.way v x.2.1 →
    ∃ y ∈ m.completes, y.1 = v ∧ y.2.1 = x.2.1
  /-- And the first thread of a block runs each arrival and copy that it comes to: each is under a guard, and the way
  past it says what that thread does not hold. -/
  runs : c.single m = false → ∀ p ∈ m.armed, p % 2 = 1 ∧ ∀ w, c.flow.way (p - 1) w → w ≠ p →
    ¬FirstMay c.flow (p - 1) w
  /-- A wait that saw a round complete comes after each copy, on a thread's way to where it ends. -/
  waited : ∀ b ∈ m.copies, ∀ pre post, Path c.flow (pre ++ b.place :: post) →
    (∀ q, (b.place :: post).getLast? = some q → (∀ w, ¬c.flow.way q w) ∨ q ∈ m.ends) →
      ∃ u w, [u, w] <:+: b.place :: post ∧ m.completesAt u w = true
  /-- Its copies are inside their variables, at a multiple of 16 bytes. -/
  inside : ∀ l, c.Meets l → ∀ v, l.Gives v → ∀ b ∈ m.copies, b.offset + b.bytes ≤ eval v b.size ∧ 0 ≤ b.offset ∧
    16 ∣ b.offset ∧ 16 ∣ b.align ∧ 0 < b.bytes ∧ 16 ∣ b.bytes
  /-- No copy that `Copies.lean` follows, which its thread's fence and barrier may come before the end of, reaches what
  its copies write. -/
  uncopied : ∀ p ∈ c.together.copies, ∀ r, c.reachAt p = some r → ∀ b ∈ m.copies, b.array ≠ r.array
  /-- No access of shared memory reaches its variable, nor does a copy write it. -/
  alone : (∀ a ∈ c.together.accesses, a.reach.array ≠ m.array) ∧
    ∀ n ∈ c.mbarriers, ∀ b ∈ n.copies, b.array ≠ m.array

/-- No way of a grid's changes a thread's index. -/
theorem Grid.still (c : Grid) : ∀ u w d, ¬c.flow.changes u w (.thread d) := fun u w d changed => by
  simp [Grid.flow, changes] at changed

/-- A way that one edge says fails for the first thread of a block is one that it does not take. -/
theorem Grid.first_may {c : Grid} {u w : Nat} (may : FirstMay c.flow u w) {e : Edge} (he : e ∈ c.edges)
    (src : e.src = u) (dst : e.dst = w) : Grid.firstMay e = true := by
  simp only [Grid.firstMay, Bool.not_eq_true', List.any_eq_false]
  intro f hf
  have : f ∈ c.flow.says u w := by
    simp only [Grid.flow, List.mem_flatMap, List.mem_filter, Bool.and_eq_true, beq_iff_eq]
    exact ⟨e, ⟨he, src, dst⟩, hf⟩
  simp [may f this]

theorem head_prefix {α : Type} {s t : List α} {y : α} {l : List α} (eq : s ++ y :: t = l) :
    (s ++ [y]).head? = l.head? := by
  subst eq
  cases s <;> simp

/-- Where the certificate says that no way comes back to `p`, a thread's way passes it at most once. -/
theorem once_in {c : Grid} {later : List Nat} {p : Nat} (ok : c.onceIn later p = true) {pre post : List Nat}
    (path : Path c.flow (pre ++ p :: post)) : p ∉ post := by
  simp only [Grid.onceIn, Bool.and_eq_true] at ok
  let k : Later c.flow := {
    start := fun u _ => u = p
    stop := fun _ _ => False
    later := later.contains
    closed := fun u w way from_ _ => by
      obtain ⟨e, he, rfl, rfl⟩ := way
      have := List.all_eq_true.1 ok.2 e he
      have from' : (e.src == p || later.contains e.src) = true := by
        rcases from_ with is | after
        · simp [is]
        · have after : later.contains e.src = true := after
          simp only [after, Bool.or_true]
      rw [from'] at this
      simpa using this }
  exact k.once (fun _ => rfl) (fun _ _ stop => stop) (show later.contains p = false by simpa using ok.1) path

/-- Where the certificate says the places after `p` on a way that takes no way `stop` says, a thread's way from `p` to a
place that is not one of them takes such a way. -/
theorem passes_of {c : Grid} {later : List Nat} {p q : Nat} {stop : Nat → Nat → Bool}
    (ok : c.closedFrom later p stop = true) (not_later : later.contains q = false) {pre mid post : List Nat}
    (path : Path c.flow (pre ++ p :: mid ++ q :: post)) : ∃ u w, [u, w] <:+: p :: mid ++ [q] ∧ stop u w = true := by
  let k : Later c.flow := {
    start := fun u _ => u = p
    stop := fun u w => stop u w = true
    later := later.contains
    closed := fun u w way from_ stopped => by
      obtain ⟨e, he, rfl, rfl⟩ := way
      have := List.all_eq_true.1 ok e he
      have from' : (e.src == p || later.contains e.src) = true := by
        rcases from_ with is | after
        · simp [is]
        · have after : later.contains e.src = true := after
          simp only [after, Bool.or_true]
      simp only [from', Bool.not_true, Bool.false_or, Bool.or_eq_true] at this
      exact this.resolve_left stopped }
  exact k.passes (fun _ => rfl) not_later path

theorem mbarrier_safe {c : Grid} (facts : Facts c.flow c.factsAt) (ok : c.together.used = true → c.BarriersOk)
    {m : Mbarrier} (claims : ∀ claim ∈ c.mbarrierClaims m, claim.2 = true) : MbarrierSafe c m := by
  simp only [Grid.mbarrierClaims, List.forall_mem_cons] at claims
  obtain ⟨one, first, once, inited, fenced, ready, rounds, seen, turns, joined, runs, flight, inside, uncopied, alone,
    -⟩ := claims
  simp only [Bool.and_eq_true] at one first once inited fenced ready rounds seen flight inside alone
  -- The ways of the first thread, and of every thread, as `Mbarriers.lean` takes them.
  let ik : After c.flow (FirstMay c.flow) := {
    wait := fun u _ => m.inits.contains u = true
    after := m.inited.contains
    entry := by simpa [Grid.flow] using inited.1
    closed := fun u w way may after => by
      obtain ⟨e, he, rfl, rfl⟩ := way
      have after : m.inited.contains e.dst = true := after
      have := List.all_eq_true.1 inited.2 e he
      rw [Grid.first_may may he rfl rfl, after] at this
      simpa using this }
  let fk : After c.flow (FirstMay c.flow) := {
    wait := fun u _ => m.fences.contains u = true ∧ m.inited.contains u = true
    after := m.fenced.contains
    entry := by simpa [Grid.flow] using fenced.1
    closed := fun u w way may after => by
      obtain ⟨e, he, rfl, rfl⟩ := way
      have after : m.fenced.contains e.dst = true := after
      have := List.all_eq_true.1 fenced.2 e he
      rw [Grid.first_may may he rfl rfl, after] at this
      simpa using this }
  let rk : After c.flow (fun _ _ => True) := {
    wait := fun u _ => c.wait u = true ∧ m.fenced.contains u = true
    after := m.ready.contains
    entry := by simpa [Grid.flow] using ready.1.1
    closed := fun u w way _ after => by
      obtain ⟨e, he, rfl, rfl⟩ := way
      have after : m.ready.contains e.dst = true := after
      have := List.all_eq_true.1 ready.1.2 e he
      rw [after] at this
      simpa using this }
  have once_at : ∀ p, c.onceAt m p = true → ∀ pre post, Path c.flow (pre ++ p :: post) → p ∉ post := by
    intro p ok pre post path
    simp only [Grid.onceAt] at ok
    split at ok
    · exact once_in ok path
    · cases ok
  -- A thread's way from the entry takes the machine to its end, as the certificate's rounds are closed over the ways.
  have runs_to : ∀ run, Path c.flow run → run.head? = some c.entry → ∀ p, run.getLast? = some p →
      ∃ r, (c.machine m).run (c.machine m).start run = some r ∧ r ∈ m.roundsAt p := by
    intro run path head p last
    have closed : (c.machine m).Closed c.flow fun p r => r ∈ m.roundsAt p := by
      intro u w r way at_u
      obtain ⟨e, he, rfl, rfl⟩ := way
      have := List.all_eq_true.1 (List.all_eq_true.1 rounds.2 e he) r at_u
      obtain ⟨r', step, has⟩ := (Option.any_eq_true _ _).1 this
      exact ⟨r', step, List.contains_iff_mem.1 has⟩
    exact Machine.runs _ closed (List.contains_iff_mem.1 rounds.1) path head p last
  refine ⟨by simpa using one, ?_, fun p hp => once_at p (List.all_eq_true.1 once p hp), ?_, runs_to, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, fun l meets v gives b hb => ?_, ?_, ?_⟩
  · intro l meets p hp v run gives d
    have proven := List.all_eq_true.1 (List.all_eq_true.1 first p hp) d (List.mem_finRange d)
    obtain ⟨valid, held⟩ := facts_hold facts run
    rcases Bool.or_eq_true _ _ ▸ proven with pinned | proven
    · exact pinned_sound pinned valid held
    obtain ⟨r, least, is⟩ := bounded meets proven
    have below := least_le valid held least
    have := is v gives
    have := valid.nonneg (.thread d)
    simp only [eval_neg, eval_atom] at below
    omega
  · intro pre p post path start use
    have path' : Path c.flow ((pre ++ [p]) ++ post) := by simpa using path
    obtain ⟨b, w, inf, wait, fenced_b⟩ :=
      rk.before (Takes.prefix (Path.takes path')) start (by simp) (List.all_eq_true.1 ready.2 p use)
    refine ⟨b, w, inf, wait, fun run walk v head zero last => ?_⟩
    have takes := Walk.takes c.still walk v (by simp [head]) zero
    have start' : (run.map Prod.fst).head? = some c.entry := by simp [head]
    obtain ⟨y, z, ⟨s, t, eq⟩, fence, inited_y⟩ := fk.before takes start' last fenced_b
    have whole : (s ++ [y]) ++ z :: t = run.map Prod.fst := by rw [← eq]; simp
    have head' : (s ++ [y]).head? = some c.entry := by
      rw [head_prefix (show s ++ y :: (z :: t) = run.map Prod.fst by rw [← whole]; simp), start']
    rw [← whole] at takes
    obtain ⟨x, x', inf', init⟩ := ik.before (Takes.prefix takes) head' (by simp) inited_y
    have init : m.inits.contains x = true := init
    exact ⟨s, y, z :: t, by rw [← whole]; simp, by simp, by simpa using fence, x, x', inf', by simpa using init⟩
  · intro pre p q rest path start reaches u w last arms
    obtain ⟨r, ran, _⟩ :=
      runs_to _ path (by rw [← start]; cases pre <;> simp) _ (List.getLast?_eq_some_getLast (by simp))
    obtain ⟨_, on⟩ := Machine.run_drop _ ran
    exact Round.refenced (fun _ _ _ => rfl) reaches arms last on
  · intro a ha copied r hr
    have := List.all_eq_true.1 seen a ha
    have copies : (m.copies.any fun b => b.array == a.reach.array) = true := by
      obtain ⟨b, hb, same⟩ := copied
      exact List.any_eq_true.2 ⟨b, hb, by simp [same]⟩
    rw [copies, Bool.not_true, Bool.false_or] at this
    exact List.all_eq_true.1 this r hr
  · intro is
    simp only [Grid.single, Bool.and_eq_true, beq_iff_eq] at is
    exact ⟨is.1, fun p hp => once_at p (List.all_eq_true.1 is.2 p hp)⟩
  · intro multi decided
    simp only [multi, Bool.false_or, Bool.and_eq_true] at turns
    refine ⟨c.blockBarriers decided (ok turns.1) (fun p => c.wait p || m.turns.contains p) fun p parted => ?_,
      fun p => rfl⟩
    have not_turn : p ∉ m.turns := fun is => by
      have := List.all_eq_true.1 turns.2 p is
      rw [parted] at this
      cases this
    simp [Grid.not_between (ok turns.1) p parted, not_turn]
  · intro multi x hx v way
    simp only [multi, Bool.false_or] at joined
    obtain ⟨e, he, rfl, dst⟩ := way
    have := List.all_eq_true.1 (List.all_eq_true.1 joined x hx) e he
    simp only [dst, bne_self_eq_false, Bool.false_or, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at this
    exact this
  · intro multi p hp
    simp only [multi, Bool.false_or] at runs
    have := List.all_eq_true.1 runs p hp
    simp only [Bool.and_eq_true, beq_iff_eq] at this
    refine ⟨this.1, fun w way other may => ?_⟩
    obtain ⟨e, he, src, dst⟩ := way
    have each := List.all_eq_true.1 this.2 e he
    have may := Grid.first_may may he src dst
    simp only [src, dst, may, bne_self_eq_false, Bool.false_or, Bool.not_true, Bool.or_false, beq_iff_eq] at each
    exact other each
  · intro b hb pre post path ends
    let k : Later c.flow := {
      start := fun u _ => (m.copies.any fun b => b.place == u) = true
      stop := fun u w => m.completesAt u w = true
      later := m.flight.contains
      closed := fun u w way from_ stop => by
        obtain ⟨e, he, rfl, rfl⟩ := way
        have := List.all_eq_true.1 flight.1 e he
        have from' : ((m.copies.any fun b => b.place == e.src) || m.flight.contains e.src) = true := by
          rcases from_ with is | later
          · simp [is]
          · have later : m.flight.contains e.src = true := later
            simp only [later, Bool.or_true]
        have stop' : m.completesAt e.src e.dst = false := by simpa using stop
        rw [from', stop'] at this
        simpa using this }
    obtain ⟨u, w, inf, wait⟩ :=
      k.waited (fun _ => List.any_eq_true.2 ⟨b, hb, by simp⟩) path fun q last => by
        have away : q ∈ m.flight ++ m.copies.map (·.place) → False := fun mem => by
          have := List.all_eq_true.1 flight.2 q mem
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at this
          obtain ⟨e, he, src⟩ := List.any_eq_true.1 this.2
          rcases ends q last with none | is
          · exact none e.dst ⟨e, he, by simpa using src, rfl⟩
          · have mem : m.ends.contains q = true := List.contains_iff_mem.2 is
            rw [mem] at this
            simp at this
        refine ⟨?_, fun same => away (List.mem_append_right _ (List.mem_map.2 ⟨b, hb, same.symm⟩))⟩
        show m.flight.contains q = false
        cases is : m.flight.contains q
        · rfl
        · exact absurd (List.mem_append_left _ (by simpa using is)) away
    exact ⟨u, w, inf, wait⟩
  · have := List.all_eq_true.1 inside b hb
    simp only [Bool.and_eq_true, decide_eq_true_eq] at this
    have room := checked meets this.1 gives
    simp only [eval_sub, eval_const] at room
    exact ⟨by omega, this.2⟩
  · intro p hp r found b hb
    have := List.all_eq_true.1 uncopied p hp
    simp only [found, Option.all_some] at this
    simpa using List.all_eq_true.1 this b hb
  · refine ⟨fun a ha => by simpa using List.all_eq_true.1 alone.1 a ha, fun n hn b hb => ?_⟩
    simpa using List.all_eq_true.1 (List.all_eq_true.1 alone.2 n hn) b hb

/-- What a certificate says of a copy in bulk of shared memory to global memory: GUIDE.md, "A safe kernel's bulk
stores". By PTX's async proxy, the copy reads its shared memory at some time until its thread waits for its group, which
`Copies.lean` follows with the other copies, and sees each write of it that a fence of the writer's thread,
`fence.proxy.async`, and then a barrier of the block or the copy itself come after; and it writes its global memory,
which `Grid.lean` holds apart from the other threads' accesses, at some time until the grid ends. -/
structure StoreSafe (c : Grid) (s : Store) : Prop where
  /-- It is a copy in bulk of the shared memory it reads, which `Copies.lean` holds in flight. -/
  copy : s.place ∈ c.together.bulk ∧ s.place ∈ c.together.copies ∧ ∃ r, c.reachAt s.place = some r ∧ r.array = s.array
  /-- It writes its pointer's memory, which no other access reaches. -/
  alone : (∃ a ∈ c.accesses, a.place = s.place ∧ a.pointer = s.pointer ∧ a.write = true) ∧
    ∀ a ∈ c.accesses, a.pointer = s.pointer → a.place = s.place
  /-- It runs at most once on a thread's way, so that no two writes of one thread's to its memory are in flight. -/
  once : ∀ pre post, Path c.flow (pre ++ s.place :: post) → s.place ∉ post
  /-- On a thread's way from a write of what it reads to a barrier or to it, a fence of the thread's comes between. -/
  fenced : ∀ pre p post q, Path c.flow (pre ++ p :: post) → c.writesAt s.array p = true →
    (p :: post).getLast? = some q → (q = s.place ∨ q ∈ c.together.waits) →
      ∃ u w, [u, w] <:+: p :: post ∧ u ∈ s.fences
  /-- No copy writes what it reads. -/
  uncopied : (∀ p ∈ c.together.copies, ∀ r, c.reachAt p = some r → r.write = true → r.array ≠ s.array) ∧
    ∀ m ∈ c.mbarriers, ∀ b ∈ m.copies, b.array ≠ s.array

theorem store_safe {c : Grid} {s : Store} (claims : ∀ claim ∈ c.storeClaims s, claim.2 = true) : StoreSafe c s := by
  simp only [Grid.storeClaims, List.forall_mem_cons] at claims
  obtain ⟨copy, alone, once, fenced, uncopied, -⟩ := claims
  simp only [Bool.and_eq_true] at copy alone once fenced uncopied
  refine ⟨⟨by simpa using copy.1.1, by simpa [Grid.isCopy] using copy.1.2, ?_⟩, ⟨?_, ?_⟩,
    fun pre post path => once_in once path, ?_, ⟨?_, ?_⟩⟩
  · cases found : c.reachAt s.place with
    | none => simp [found] at copy
    | some r => exact ⟨r, rfl, by simpa [found] using copy.2⟩
  · obtain ⟨a, ha, is⟩ := List.any_eq_true.1 alone.1
    simp only [Bool.and_eq_true, beq_iff_eq] at is
    exact ⟨a, ha, is.1.1, is.1.2, is.2⟩
  · intro a ha same
    have := List.all_eq_true.1 alone.2 a ha
    simpa [same] using this
  · intro pre p post q path writes last at_
    let k : Later c.flow := {
      start := fun u _ => c.writesAt s.array u = true
      stop := fun u _ => s.fences.contains u = true
      later := s.unfenced.contains
      closed := fun u w way from_ stop => by
        obtain ⟨e, he, rfl, rfl⟩ := way
        have := List.all_eq_true.1 fenced.1 e he
        have from' : (c.writesAt s.array e.src || s.unfenced.contains e.src) = true := by
          rcases from_ with is | later
          · simp only [is, Bool.true_or]
          · have later : s.unfenced.contains e.src = true := later
            simp only [later, Bool.or_true]
        have stop' : s.fences.contains e.src = false := by simpa using stop
        rw [from', stop'] at this
        simpa using this }
    obtain ⟨u, w, inf, stop⟩ := k.waited (fun _ => writes) path fun q' last' => by
      obtain rfl : q = q' := Option.some.inj (last.symm.trans last')
      have := List.all_eq_true.1 fenced.2 q (by rcases at_ with rfl | mem <;> simp [*])
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at this
      exact ⟨this.1, fun same => by rw [same, writes] at this; simp at this⟩
    have stop : s.fences.contains u = true := stop
    exact ⟨u, w, inf, by simpa using stop⟩
  · intro p hp r found write same
    have := List.all_eq_true.1 uncopied.1 p hp
    simp [found, write, same] at this
  · intro m hm b hb same
    have := List.all_eq_true.1 (List.all_eq_true.1 uncopied.2 m hm) b hb
    simp [same] at this

/-! ## Clusters -/

structure Grid.ClusterOk (c : Grid) : Prop where
  ways : (c.edges.all fun e => c.clusterAlikeAt e.src || c.jumpOk c.isClusterParted e.src) = true
  between : (c.together.cluster.parted.all fun p => !c.clusterWait p) = true
  since : (c.clusterSince c.entry).contains none = true ∧
    (c.edges.all fun e =>
      (if c.clusterWait e.src then [some e.src] else c.clusterSince e.src).all (c.clusterSince e.dst).contains) = true

theorem cluster_ok {c : Grid} (ok : c.clusterChecks.all Prod.snd = true) : c.ClusterOk := by
  simp only [Grid.clusterChecks, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true] at ok
  obtain ⟨ways, between, top, since⟩ := ok
  exact ⟨ways, between, top, since⟩

/-- The barriers of the threads of a cluster that a certificate whose checks hold says, where its guards are `Decided`.
They are taken as those of the threads of a launch, which take a jump the same way where numbers of the launch's
decide it, and part where the block's index or its rank in its cluster does. -/
def Grid.clusterBarriers (c : Grid) (decided : c.Decided) (ok : c.BarriersOk) (cluster : c.ClusterOk) :
    Barriers c.flow SameLaunch false :=
  c.peers ok SameLaunch false c.clusterWait (fun _ => false) c.isClusterParted c.clusterAlikeAt
    (fun _ alike _ _ _ _ _ _ one other agree _ =>
      Alike.same_way (Grid.decided_at decided) (alike_of alike _ rfl) one other agree)
    (fun _ not => jump_of_edges cluster.ways not (successors_of not))
    (fun p parted => by
      have := List.all_eq_true.1 cluster.between p (List.contains_iff_mem.1 parted)
      simpa using this)
    (fun _ _ same => ⟨same, fun no => by cases no⟩) (fun _ _ same q => (same q).symm)
    (fun _ _ _ _ kept kept' same q => by rw [kept (.launch q) rfl, kept' (.launch q) rfl]; exact same q)
    (fun _ _ _ no => by cases no)

/-- Each barrier of the cluster that may be passed last at a place is among those the certificate says. -/
theorem cluster_since_mem {c : Grid} {decided : c.Decided} {ok : c.BarriersOk} {cluster : c.ClusterOk}
    {o : Option Nat} {x : Nat} (since : (c.clusterBarriers decided ok cluster).Since o x) : o ∈ c.clusterSince x := by
  have step : ∀ u w, c.flow.way u w → ∀ o ∈ (if c.clusterWait u then [some u] else c.clusterSince u),
      o ∈ c.clusterSince w := by
    intro u w way o member
    obtain ⟨e, he, rfl, rfl⟩ := way
    have := List.all_eq_true.1 (List.all_eq_true.1 cluster.since.2 e he) o member
    simpa using this
  induction since with
  | top => simpa [Grid.flow] using cluster.since.1
  | @passed b w barrier way =>
    have waits : c.clusterWait b = true := barrier
    exact step b w way (some b) (by simp [waits])
  | @on o u w _ no way ih =>
    have waits : c.clusterWait u = false := no
    exact step u w way o (by simpa [waits] using ih)

/-- Where every way from `u`, and from each place of `after` that `stop` does not hold at, goes on, and to a place of
`after`, each way from `u` to an end comes to a place that `stop` holds at. -/
theorem passes {g : Flow Nat} {stop : Nat → Bool} {after : List Nat} {u : Nat}
    (on : ∀ x, (x = u ∨ x ∈ after ∧ stop x = false) → ∃ y, g.way x y)
    (closed : ∀ x y, g.way x y → (x = u ∨ x ∈ after ∧ stop x = false) → y ∈ after) :
    ∀ run, Ends g (u :: run) → ∃ b ∈ run, stop b = true := by
  suffices each : ∀ run x, (x = u ∨ x ∈ after ∧ stop x = false) → Ends g (x :: run) → ∃ b ∈ run, stop b = true from
    fun run ends => each run u (Or.inl rfl) ends
  intro run
  induction run with
  | nil =>
    intro x from_ ends
    obtain ⟨y, way⟩ := on x from_
    exact absurd way (ends.last x rfl y)
  | cons y rest ih =>
    intro x from_ ends
    have way : g.way x y := by
      cases ends.path with
      | cons way _ => exact way
    cases stopped : stop y
    · obtain ⟨b, hb, is⟩ := ih y (Or.inr ⟨closed x y way from_, stopped⟩)
        (Barriers.Ends.suffix ends (List.suffix_cons x _))
      exact ⟨b, List.mem_cons_of_mem _ hb, is⟩
    · exact ⟨y, List.mem_cons_self, stopped⟩

/-- GUIDE.md, "A safe kernel's clusters": a load of another block's shared memory, as kernite proves it safe. -/
structure ClusterSafe (c : Grid) : Prop where
  /-- Each load of another block's shared memory is a load, inside its variable, at a multiple of its bytes, of a block
  of the cluster. -/
  inside : ∀ l, c.Meets l → ∀ r ∈ c.together.cluster.remote, ∀ v, Run c.flow r.access.place v → l.Gives v →
    r.access.reach.write = false ∧ 0 ≤ r.access.reach.address v ∧
      r.access.reach.address v + r.access.reach.bytes ≤ eval v r.access.size ∧
      r.access.need ∣ r.access.reach.address v ∧ r.access.need ∣ r.access.align ∧
      0 ≤ eval v r.rank ∧ eval v r.rank < l.numbers .cluster
  /-- No copy writes what such a load reads. -/
  uncopied : ∀ r ∈ c.together.cluster.remote,
    (∀ p ∈ c.together.copies, ∀ s, c.reachAt p = some s → s.write = true → s.array ≠ r.access.reach.array) ∧
      ∀ m ∈ c.mbarriers, ∀ b ∈ m.copies, b.array ≠ r.access.reach.array
  /-- The barriers of the cluster are as `Phases.lean` asks of the threads of a launch, so that, by
  `Barriers.same_barriers`, every thread of a cluster that ends passes the same of them, in turn. Of two threads that
  have passed as many of them, one at a load of another block's shared memory, the other writes nothing that the load
  reads. And a thread that ends comes to such a load having passed one of them, which every thread of its cluster
  reaches, so that each block of the cluster has started; and each thread of the cluster that ends passes one more,
  which the thread reaches only after the load, so that no block of the cluster has ended. -/
  barriers : c.Decided → ∃ k : Barriers c.flow SameLaunch false, k.wait = c.clusterWait ∧
    (∀ r ∈ c.together.cluster.remote, ∀ v w run run', k.Thread v run → k.Thread w run' → SameLaunch v w →
      ∀ i j (hi : i < run.length) (hj : j < run'.length),
      (k.passed ((run.map Prod.fst).take i)).length = (k.passed ((run'.map Prod.fst).take j)).length →
      run[i].1 = r.access.place → ∀ b, c.reachAt run'[j].1 = some b → b.array = r.access.reach.array →
        b.write = false) ∧
    (∀ r ∈ c.together.cluster.remote, ∀ v w run run', k.Thread v run → k.Thread w run' → SameLaunch v w →
      Ends c.flow (run.map Prod.fst) → Ends c.flow (run'.map Prod.fst) → ∀ i (hi : i < run.length),
      run[i].1 = r.access.place → 0 < (k.passed ((run.map Prod.fst).take i)).length ∧
        (k.passed ((run.map Prod.fst).take i)).length < (k.passed (run'.map Prod.fst)).length)

theorem cluster_safe {c : Grid} (facts : Facts c.flow c.factsAt) (ok : c.barrierChecks.all Prod.snd = true)
    (cluster : c.clusterChecks.all Prod.snd = true)
    (claims : ∀ r ∈ c.together.cluster.remote, ∀ claim ∈ c.remoteClaims r, claim.2 = true) : ClusterSafe c := by
  have ok := barriers_ok ok
  have cluster := cluster_ok cluster
  have each : ∀ r ∈ c.together.cluster.remote, let a := r.access;
      (!a.reach.write) = true ∧
      isZero (sub a.address (add a.reach.shift (offsetOf a.reach.steps))) = true ∧
      proves (c.factsAt a.place) c.conditions a.address = true ∧
      proves (c.factsAt a.place) c.conditions (sub (sub a.size a.address) (const a.reach.bytes)) = true ∧
      ((a.address.all fun m => decide (a.need ∣ m.coef)) && decide (a.need ∣ a.align)) = true ∧
      (proves (c.factsAt a.place) c.conditions r.rank &&
        proves (c.factsAt a.place) c.conditions (sub (sub (atom (.launch .cluster)) (const 1)) r.rank)) = true ∧
      (c.together.accesses.all fun b => !(b.reach.write && b.reach.array == a.reach.array) ||
        (c.clusterSince a.place).all fun o => !(c.clusterSince b.place).contains o) = true ∧
      ((c.together.copies.all fun p => (c.reachAt p).all fun s => !s.write || s.array != a.reach.array) &&
        c.mbarriers.all fun m => m.copies.all (·.array != a.reach.array)) = true ∧
      (!(c.clusterSince a.place).contains none) = true ∧
      (!(c.successors a.place).isEmpty && (r.after.all fun p => c.clusterWait p || !(c.successors p).isEmpty) &&
        c.edges.all fun e => !(e.src == a.place || r.after.contains e.src && !c.clusterWait e.src) ||
          r.after.contains e.dst) = true := by
    intro r member
    have := claims r member
    simp only [Grid.remoteClaims, List.forall_mem_cons] at this
    exact ⟨this.1, this.2.1, this.2.2.1, this.2.2.2.1, this.2.2.2.2.1, this.2.2.2.2.2.1, this.2.2.2.2.2.2.1,
      this.2.2.2.2.2.2.2.1, this.2.2.2.2.2.2.2.2.1, this.2.2.2.2.2.2.2.2.2.1⟩
  refine ⟨fun l meets r member v run gives => ?_, fun r member => ?_, fun decided => ?_⟩
  · obtain ⟨load, says, low, high, aligned, rank, _⟩ := each r member
    obtain ⟨p, least, is⟩ := bounded meets low
    obtain ⟨q, least', is'⟩ := bounded meets high
    simp only [Bool.and_eq_true] at rank aligned
    obtain ⟨s, least_rank, is_rank⟩ := bounded meets rank.1
    obtain ⟨t, most_rank, is_most⟩ := bounded meets rank.2
    obtain ⟨valid, held⟩ := facts_hold facts run
    have inside := shared_inside_sound valid held least least' (is v gives) (is' v gives)
    have address : eval v r.access.address = r.access.reach.address v := by
      have := eval_isZero (v := v) says
      simp only [offsetOf, eval_sub, eval_add, eval_mul, eval_const, eval_atom] at this
      simp only [Reach.address, index]
      omega
    have above := least_le valid held least_rank
    have below := least_le valid held most_rank
    have zero := is_rank v gives
    have zero' := is_most v gives
    simp only [eval_sub, eval_atom, eval_const] at below
    rw [gives .cluster] at below
    rw [address] at inside
    refine ⟨by simpa using load, inside.1, inside.2, ?_, of_decide_eq_true aligned.2, by omega, by omega⟩
    rw [← address]
    exact dvd_eval (fun m hm => of_decide_eq_true (List.all_eq_true.1 aligned.1 m hm)) v
  · obtain ⟨_, _, _, _, _, _, _, uncopied, _⟩ := each r member
    simp only [Bool.and_eq_true] at uncopied
    refine ⟨fun p hp s found write same => ?_, fun m hm b hb same => ?_⟩
    · have := List.all_eq_true.1 uncopied.1 p hp
      simp [found, write, same] at this
    · have := List.all_eq_true.1 (List.all_eq_true.1 uncopied.2 m hm) b hb
      simp [same] at this
  · let k := c.clusterBarriers decided ok cluster
    refine ⟨k, rfl, fun r member v w run run' first second same i j hi hj phase at_ b found array => ?_,
      fun r member v w run run' first second same ends ends' i hi at_ => ?_⟩
    · obtain ⟨_, _, _, _, _, _, apart, _⟩ := each r member
      obtain ⟨o, since, since'⟩ := Barriers.same_phase k first second same i j hi hj phase
      obtain ⟨a, ha, place, rfl⟩ := reach_of found
      have one := cluster_since_mem since
      have other := cluster_since_mem since'
      rw [at_] at one
      rw [← place] at other
      have := List.all_eq_true.1 apart a ha
      cases write : a.reach.write
      · rfl
      · rw [write, array] at this
        simp only [beq_self_eq_true, Bool.and_self, Bool.not_true, Bool.false_or] at this
        have := List.all_eq_true.1 this o one
        rw [List.contains_iff_mem.2 other] at this
        cases this
    · obtain ⟨_, _, _, _, _, _, _, _, started, later⟩ := each r member
      simp only [Bool.and_eq_true] at later
      obtain ⟨⟨goes, after_goes⟩, closed⟩ := later
      have hi' : i < (run.map Prod.fst).length := by simpa using hi
      have at' : (run.map Prod.fst)[i] = r.access.place := by simp [at_]
      have rest := List.drop_eq_getElem_cons hi'
      rw [at'] at rest
      have ends_from : Ends c.flow (r.access.place :: (run.map Prod.fst).drop (i + 1)) :=
        Barriers.Ends.suffix ends (rest ▸ List.drop_suffix i _)
      have on : ∀ x, (x = r.access.place ∨ x ∈ r.after ∧ c.clusterWait x = false) → ∃ y, c.flow.way x y := by
        intro x from_
        have more : (c.successors x).isEmpty = false := by
          rcases from_ with rfl | ⟨inside, no⟩
          · simpa using goes
          · have := List.all_eq_true.1 after_goes x inside
            simpa [no] using this
        obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ (by simpa using more)
        obtain ⟨e, he, rfl⟩ := List.mem_map.1 hy
        obtain ⟨member, src⟩ := List.mem_filter.1 he
        exact ⟨e.dst, e, member, by simpa using src, rfl⟩
      have step : ∀ x y, c.flow.way x y → (x = r.access.place ∨ x ∈ r.after ∧ c.clusterWait x = false) →
          y ∈ r.after := by
        intro x y way from_
        obtain ⟨e, he, rfl, rfl⟩ := way
        have := List.all_eq_true.1 closed e he
        rcases from_ with is | ⟨inside, no⟩
        · simpa [is] using this
        · have inside : r.after.contains e.src = true := List.contains_iff_mem.2 inside
          simp only [inside, no, Bool.not_false, Bool.and_true, Bool.or_true, Bool.not_true, Bool.false_or] at this
          exact List.contains_iff_mem.1 this
      obtain ⟨b, hb, wait⟩ := passes on step _ ends_from
      have whole : k.passed (run.map Prod.fst) =
          k.passed ((run.map Prod.fst).take i) ++ k.passed ((run.map Prod.fst).drop i) := by
        simp only [Barriers.passed, ← List.filter_append, List.take_append_drop]
      have more : 0 < (k.passed ((run.map Prod.fst).drop i)).length := by
        rw [rest]
        exact List.length_pos_of_mem (List.mem_filter.2 ⟨List.mem_cons_of_mem _ hb, wait⟩)
      have behind := ((k.in_turn first second same).2 ends').length_le
      rw [whole, List.length_append] at behind
      refine ⟨?_, by omega⟩
      have top : ∀ h, (run.map Prod.fst).head? = some h → k.Since none h := by
        intro h hh
        rw [List.head?_map, first.starts] at hh
        cases hh
        exact .top
      have since := k.since_last _ (Barriers.Goes.path k first.goes) none top i hi'
      rw [at'] at since
      cases last : (k.passed ((run.map Prod.fst).take i)).getLast? with
      | none =>
        rw [last] at since
        have := cluster_since_mem since
        exact absurd this (by simpa using started)
      | some x => exact List.length_pos_of_mem (List.mem_of_getLast? last)

/-- What a certificate says of a launch that holds what the launcher checks: its accesses are as `Grid.lean` asks, and
no number it works out wraps. -/
structure Safe (c : Grid) (gpu : Bool) : Prop where
  proved : ∀ l, c.Meets l → Nonempty (Proved c.kernel l)
  gpu_proved : gpu = true → ∀ l, c.Meets l → Nonempty (GpuProved c.kernel l)
  fits : ∀ l, c.Meets l → ∀ n ∈ c.numbers, ∀ v, Run c.flow n.place v → l.Gives v →
    eval v n.number % 2 ^ n.bits = eval v n.number
  together : c.together.used = true → SafeTogether c
  /-- Where the kernel says it waits for the grids before it, each access of global memory has a wait before it on a
  thread's way from the entry. -/
  early : c.waited.isSome = true → ∀ run, Path c.flow run → run.head? = some c.entry → ∀ i (h : i < run.length),
    (∃ a ∈ c.accesses, a.place = run[i]) → ∃ j, ∃ hj : j < i, c.grids.contains (run[j]'(Nat.lt_trans hj h)) = true
  /-- GUIDE.md, "A safe kernel's bulk copies": each mbarrier is as `MbarrierSafe` says, and no two of the copies that
  complete at them write one byte, of copies of one mbarrier those that may be of one round. -/
  mbarriers : (∀ m ∈ c.mbarriers, MbarrierSafe c m) ∧ c.bulks.Pairwise fun a b => c.bulksApart a b = true
  /-- GUIDE.md, "A safe kernel's bulk copies": each ask to cancel a launch, `clusterlaunchcontrol.try_cancel`, is a copy
  that completes at an mbarrier, and a thread's way from it to an ask, it or another, takes a way where one canceled a
  launch. -/
  cancels : ∀ p ∈ c.cancels, (∃ m ∈ c.mbarriers, ∃ b ∈ m.copies, b.place = p.place) ∧
    ∀ q ∈ c.cancels, ∀ pre mid post, Path c.flow (pre ++ p.place :: mid ++ q.place :: post) →
      ∃ e ∈ c.canceled, [e.src, e.dst] <:+: p.place :: mid ++ [q.place]
  /-- Each such way is a way, of a jump on what a load of the asks' answer gave, and the load comes after each ask on a
  thread's way from it to the jump. -/
  canceled : ∀ e ∈ c.canceled, c.flow.way e.src e.dst ∧
    (∃ a ∈ c.together.accesses, a.place = e.load ∧
      ∀ p ∈ c.cancels, ∃ m ∈ c.mbarriers, ∃ b ∈ m.copies, b.place = p.place ∧ b.array = a.reach.array) ∧
    ∀ p ∈ c.cancels, ∀ pre mid post, Path c.flow (pre ++ p.place :: mid ++ e.src :: post) →
      ∃ u, [u, e.load] <:+: p.place :: mid ++ [e.src]
  /-- Each ask of the index of the block whose launch an ask canceled,
  `clusterlaunchcontrol.query_cancel.get_first_ctaid`, comes after a way where the load of its answer says it did, on
  a thread's way from the load. -/
  ctaids : ∀ g ∈ c.ctaids, ∀ pre mid post, Path c.flow (pre ++ g.load :: mid ++ g.place :: post) →
    ∃ e ∈ c.canceled, e.load = g.load ∧ [e.src, e.dst] <:+: g.load :: mid ++ [g.place]
  /-- GUIDE.md, "A safe kernel's bulk stores": each copy in bulk to global memory is as `StoreSafe` says. -/
  stores : ∀ s ∈ c.stores, StoreSafe c s
  /-- GUIDE.md, "A safe kernel's clusters": the barriers of the cluster and the loads of another block's shared memory
  are as `ClusterSafe` says. -/
  clusters : c.together.cluster.used = true → ClusterSafe c

/-- The waits of a certificate that says the kernel waits for the grids before it, as `Waited.lean` takes them. -/
def Grid.waits (c : Grid) (ws : List Nat) (ok : c.earlyOk = true) (is : c.waited = some ws) : Waited c.flow where
  wait p := c.grids.contains p
  waited p := ws.contains p
  entry := by
    simp only [Grid.earlyOk, is, Bool.and_eq_true, Bool.not_eq_true'] at ok
    simpa [Grid.flow] using ok.1.1
  closed u w way into := by
    simp only [Grid.earlyOk, is, Bool.and_eq_true] at ok
    obtain ⟨e, he, rfl, rfl⟩ := way
    have := List.all_eq_true.1 ok.1.2 e he
    simp only [into, Bool.not_true, Bool.false_or, Bool.or_eq_true] at this
    exact this

theorem Grid.sound (c : Grid) (gpu : Bool) (holds : (c.checks gpu).all Prod.snd = true) : Safe c gpu := by
  have all : ∀ claim ∈ c.safeChecks gpu, claim.2 = true := fun claim hc =>
    List.all_eq_true.1 holds claim (List.mem_append_left _ hc)
  have facts : Facts c.flow c.factsAt := facts_given (all ("the facts are those that every way says", c.factsOk)
    (by simp [Grid.safeChecks]))
  have parts : c.partsOk = true := all ("each thread's part holds", c.partsOk) (by simp [Grid.safeChecks])
  simp only [Grid.partsOk] at parts
  have claim : ∀ a ∈ c.accesses, ∀ claim ∈ c.claims gpu a, claim.2 = true := fun a ha claim hc =>
    all claim (by
      simp only [Grid.safeChecks, List.mem_append, List.mem_flatMap]
      exact Or.inl (Or.inl (Or.inl (Or.inr ⟨a, ha, hc⟩))))
  have part_ok : ∀ p, (c.pointer p).writable = true → (c.pointer p).atomic = false →
      partOk c.conditions.sums (c.part p) = true := by
    intro p writable atomic
    by_cases inside : p < c.pointers.length
    · have := List.all_eq_true.1 parts p (List.mem_range.2 inside)
      simpa [writable, atomic] using this
    · have : c.pointer p = ⟨1, 1, false, false⟩ := by
        simp [Grid.pointer, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega : c.pointers.length ≤ p)]
      rw [this] at writable
      cases writable
  have proved : ∀ l, c.Meets l → ∃ proved : Proved c.kernel l, ∀ x, c.kernel.accesses x → ∀ a ∈ c.accesses,
      x = ⟨a.place, a.pointer, a.offset, a.bytes, a.need, a.write, a.atomic⟩ → ∀ claim ∈ c.claims gpu a,
        claim.2 = true := by
    intro l meets
    refine ⟨{
      facts := c.factsAt
      given := facts
      frame := fun p => (c.part p).at (given l)
      frames := fun p writable atomic => part_holds meets (part_ok p writable atomic)
      moved := fun x hx => ?_
      atomics := fun x hx atomic => ?_
      writes := fun x hx write => ?_
      aligned := fun x hx => ?_
      inside := fun x hx => ?_
      apart := fun x hx writable atomic => ?_
      pinned := fun x hx writable atomic v valid _ held => ?_
    }, fun x _ a ha _ => claim a ha⟩
    all_goals obtain ⟨a, ha, rfl⟩ := hx
    all_goals have claims := claim a ha
    all_goals simp only [Grid.claims, List.forall_mem_append, List.forall_mem_cons] at claims
    all_goals obtain ⟨⟨moved, writes, aligned, low, high, part, pins, atomics, _⟩, _⟩ := claims
    · exact of_decide_eq_true moved
    · simp only [Grid.kernel] at atomic
      simp only [atomic, Bool.not_true, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq] at atomics
      exact ⟨atomics.1.1, atomics.1.2, atomics.2⟩
    · simp only at write
      show (c.pointer a.pointer).writable = true
      simpa [write] using writes
    · simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at aligned
      refine ⟨fun m hm => of_decide_eq_true (List.all_eq_true.1 aligned.1 m hm), ?_⟩
      rcases aligned.2 with elements | checked_
      · exact Or.inl elements
      · obtain ⟨⟨q, b⟩, hq, is⟩ := List.any_eq_true.1 checked_
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at is
        exact Or.inr (Int.dvd_trans is.2 (is.1 ▸ meets.laid q b hq))
    · obtain ⟨r, least, is⟩ := bounded meets low
      obtain ⟨s, least', is'⟩ := bounded meets high
      exact ⟨r, s, least, least', is, is'⟩
    · simp only [Grid.kernel] at writable atomic
      simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true] at part
      exact apart_found meets (part_ok _ writable atomic) (part.resolve_left (by simp [writable, atomic])).2
    · simp only [Grid.kernel] at writable atomic
      simp only [Bool.or_eq_true, Bool.not_eq_true'] at pins
      have all := pins.resolve_left (by simp [writable, atomic])
      have at_ : ∀ (index : Atom) (n : Int), (c.part a.pointer).pins.lookup index = some n → v index = n := by
        intro index n found
        obtain ⟨before, after, split, _⟩ := List.lookup_eq_some_iff.1 found
        exact pinned_sound (List.all_eq_true.1 all (index, n) (by rw [split]; simp)) valid held
      exact fun d => ⟨fun n is => at_ (.thread d) n is, fun n is => at_ (.block d) n is⟩
  have together : c.together.used = true → SafeTogether c := by
    intro used
    have member : ∀ claim ∈ c.barrierChecks ++ c.copyChecks ++ c.together.accesses.flatMap c.sharedClaims,
        claim.2 = true := fun claim hc => all claim (by
          simp only [Grid.safeChecks, used, ↓reduceIte]
          exact List.mem_append_left _ (List.mem_append_right _ hc))
    exact safe_together facts
      (List.all_eq_true.2 fun claim hc => member claim (List.mem_append_left _ (List.mem_append_left _ hc)))
      (List.all_eq_true.2 fun claim hc => member claim (List.mem_append_left _ (List.mem_append_right _ hc)))
      fun a ha claim hc => member claim (List.mem_append_right _ (List.mem_flatMap.2 ⟨a, ha, hc⟩))
  have early : c.waited.isSome = true → ∀ run, Path c.flow run → run.head? = some c.entry → ∀ i (h : i < run.length),
      (∃ a ∈ c.accesses, a.place = run[i]) → ∃ j, ∃ hj : j < i, c.grids.contains (run[j]'(Nat.lt_trans hj h)) = true := by
    intro some_ run path start i h ⟨a, ha, place⟩
    obtain ⟨ws, is⟩ := Option.isSome_iff_exists.1 some_
    have ok : c.earlyOk = true :=
      all ("each access of global memory is after a wait for the grids before the kernel, on every way", c.earlyOk)
        (by simp [Grid.safeChecks])
    have at_ : ws.contains run[i] = true := by
      have ok' := ok
      simp only [Grid.earlyOk, is, Bool.and_eq_true] at ok'
      rw [← place]
      exact List.all_eq_true.1 ok'.2 a ha
    exact (c.waits ws ok is).waited_before path start i h at_
  have member : ∀ claim ∈ c.mbarrierChecks, claim.2 = true := fun claim hc => all claim (by
    simp only [Grid.safeChecks, List.mem_append]
    exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr hc))))))
  have mbarriers : (∀ m ∈ c.mbarriers, MbarrierSafe c m) ∧ c.bulks.Pairwise fun a b => c.bulksApart a b = true := by
    have ok : c.together.used = true → c.BarriersOk := fun used =>
      barriers_ok (List.all_eq_true.2 fun claim hc => all claim (by
        simp only [Grid.safeChecks, used, ↓reduceIte]
        exact List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hc)))))
    refine ⟨fun m hm => mbarrier_safe facts ok fun claim hc => member claim ?_, ?_⟩
    · simp only [Grid.mbarrierChecks, List.mem_append, List.mem_flatMap]
      exact Or.inl (Or.inl ⟨m, hm, hc⟩)
    · have := member _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_singleton_self _)))
      simpa using this
  have asked : ∀ claim ∈ c.cancels.map c.askClaim ++ c.canceled.map c.canceledClaim ++ c.ctaids.map c.ctaidClaim,
      claim.2 = true := fun claim hc => member claim (List.mem_append_right _ hc)
  have cancels : ∀ p ∈ c.cancels, (∃ m ∈ c.mbarriers, ∃ b ∈ m.copies, b.place = p.place) ∧
      ∀ q ∈ c.cancels, ∀ pre mid post, Path c.flow (pre ++ p.place :: mid ++ q.place :: post) →
        ∃ e ∈ c.canceled, [e.src, e.dst] <:+: p.place :: mid ++ [q.place] := by
    intro p hp
    have := asked (c.askClaim p) (by simp only [List.mem_append, List.mem_map]; exact Or.inl (Or.inl ⟨p, hp, rfl⟩))
    simp only [Grid.askClaim, List.any_eq_true, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, Bool.not_eq_true']
      at this
    obtain ⟨⟨⟨m, hm, b, hb, is⟩, closed⟩, none⟩ := this
    refine ⟨⟨m, hm, b, hb, is⟩, fun q hq pre mid post path => ?_⟩
    obtain ⟨u, w, inf, stop⟩ := passes_of closed (none q hq) path
    simp only [Grid.canceledAt, Option.all_none, Bool.true_and, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
      at stop
    obtain ⟨e, he, rfl, rfl⟩ := stop
    exact ⟨e, he, inf⟩
  have canceled : ∀ e ∈ c.canceled, c.flow.way e.src e.dst ∧
      (∃ a ∈ c.together.accesses, a.place = e.load ∧
        ∀ p ∈ c.cancels, ∃ m ∈ c.mbarriers, ∃ b ∈ m.copies, b.place = p.place ∧ b.array = a.reach.array) ∧
      ∀ p ∈ c.cancels, ∀ pre mid post, Path c.flow (pre ++ p.place :: mid ++ e.src :: post) →
        ∃ u, [u, e.load] <:+: p.place :: mid ++ [e.src] := by
    intro e he
    have := asked (c.canceledClaim e) (by
      simp only [List.mem_append, List.mem_map]; exact Or.inl (Or.inr ⟨e, he, rfl⟩))
    simp only [Grid.canceledClaim, Bool.and_eq_true, List.any_eq_true, beq_iff_eq, List.all_eq_true] at this
    obtain ⟨⟨⟨x, hx, src, dst⟩, a, ha, place, answers⟩, before⟩ := this
    refine ⟨⟨x, hx, src, dst⟩, ⟨a, ha, place, fun p hp => ?_⟩, fun p hp pre mid post path => ?_⟩
    · have := List.all_eq_true.1 answers p hp
      simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at this
      obtain ⟨m, hm, b, hb, at_, is⟩ := this
      exact ⟨m, hm, b, hb, at_, is⟩
    · have := before p hp
      split at this
      · simp only [Bool.and_eq_true, Bool.not_eq_true'] at this
        obtain ⟨u, w, inf, stop⟩ := passes_of this.1 this.2 path
        simp only [beq_iff_eq] at stop
        subst stop
        exact ⟨u, inf⟩
      · cases this
  have ctaids : ∀ g ∈ c.ctaids, ∀ pre mid post, Path c.flow (pre ++ g.load :: mid ++ g.place :: post) →
      ∃ e ∈ c.canceled, e.load = g.load ∧ [e.src, e.dst] <:+: g.load :: mid ++ [g.place] := by
    intro g hg pre mid post path
    have := asked (c.ctaidClaim g) (by simp only [List.mem_append, List.mem_map]; exact Or.inr ⟨g, hg, rfl⟩)
    simp only [Grid.ctaidClaim, Bool.and_eq_true, Bool.not_eq_true'] at this
    obtain ⟨u, w, inf, stop⟩ := passes_of this.1 this.2 path
    simp only [Grid.canceledAt, Option.all_some, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at stop
    obtain ⟨e, he, ⟨load, rfl⟩, rfl⟩ := stop
    exact ⟨e, he, load.symm, inf⟩
  have stores : ∀ s ∈ c.stores, StoreSafe c s := fun s hs => store_safe fun claim hc => all claim (by
    simp only [Grid.safeChecks, List.mem_append, List.mem_flatMap]
    exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨s, hs, hc⟩)))))
  have clusters : c.together.cluster.used = true → ClusterSafe c := by
    intro used
    have both : c.together.used = true := by simp [Together.used, used]
    have member : ∀ claim ∈ c.barrierChecks ++ c.copyChecks ++ c.together.accesses.flatMap c.sharedClaims ++
        (c.clusterChecks ++ c.together.cluster.remote.flatMap c.remoteClaims), claim.2 = true := fun claim hc =>
      all claim (by
        simp only [Grid.safeChecks, both, used, ↓reduceIte, List.mem_append] at hc ⊢
        rcases hc with ((barrier | copy) | shared) | clusters
        · exact Or.inl (Or.inr (Or.inl (Or.inl barrier)))
        · exact Or.inl (Or.inr (Or.inl (Or.inr copy)))
        · exact Or.inl (Or.inr (Or.inr shared))
        · exact Or.inr clusters)
    exact cluster_safe facts
      (List.all_eq_true.2 fun claim hc => member claim (by simp [hc]))
      (List.all_eq_true.2 fun claim hc => member claim (by simp [hc]))
      fun r hr claim hc => member claim (by
        simp only [List.mem_append, List.mem_flatMap]
        exact Or.inr (Or.inr ⟨r, hr, hc⟩))
  refine ⟨fun l meets => ⟨(proved l meets).choose⟩, fun is l meets => ?_, fun l meets n hn v run gives => ?_,
    together, early, mbarriers, cancels, canceled, ctaids, stores, clusters⟩
  · obtain ⟨base, _⟩ := proved l meets
    refine ⟨{ base with elements := fun x hx => ?_, whole := fun x hx => ?_ }⟩
    all_goals obtain ⟨a, ha, rfl⟩ := hx
    all_goals have claims := claim a ha
    all_goals simp only [Grid.claims, is, ↓reduceIte, List.forall_mem_append, List.forall_mem_cons] at claims
    all_goals obtain ⟨_, elements, whole, _⟩ := claims
    · exact of_decide_eq_true elements
    · exact of_decide_eq_true whole
  · have wraps : ∀ claim ∈ c.wraps n, claim.2 = true := fun claim hc => all claim (by
      simp only [Grid.safeChecks, List.mem_append, List.mem_flatMap]
      exact Or.inl (Or.inl (Or.inr ⟨n, hn, hc⟩)))
    simp only [Grid.wraps, List.forall_mem_cons] at wraps
    obtain ⟨r, least, is⟩ := bounded meets wraps.1
    obtain ⟨s, least', is'⟩ := bounded meets wraps.2.1
    obtain ⟨valid, held⟩ := facts_hold facts run
    exact fits_sound valid held least least' (is v gives) (is' v gives)

/-! ## The elements a kernel writes each of -/

/-- No way changes an atom but one that moves: a loop's rounds, and a number a way gives anew. -/
theorem changes_moves {commons : List (Nat × List Poly)} {u w : Nat} {a : Atom} (h : changes commons u w a = true) :
    a.moves = true := by
  cases a <;> simp_all [changes, Atom.moves]

/-- A number that the launch alone gives is the same where the launch's numbers are. -/
theorem eval_launchOnly {p : Poly} (only : launchOnly p = true) {v w : Env}
    (same : ∀ q, v (.launch q) = w (.launch q)) : eval v p = eval w p := by
  rw [← eval_norm v p, ← eval_norm w p]
  refine eval_congr _ fun m hm a ha => ?_
  have := List.all_eq_true.1 (List.all_eq_true.1 only m hm) a ha
  cases a <;> simp_all [Atom.varies]

theorem eval_index (v : Env) : eval v Grid.index = v (.block 0) * v (.launch (.threads 0)) + v (.thread 0) := by
  simp [Grid.index, eval, product]

/-- So is the thread's index along x in the grid. -/
theorem index_same {v w : Env} (same : ∀ a, a.moves = false → v a = w a) : eval v Grid.index = eval w Grid.index := by
  rw [eval_index, eval_index, same (.block 0) rfl, same (.launch (.threads 0)) rfl, same (.thread 0) rfl]

/-- A walk from a place after the entry on a way that has not come to the store of `k`, of a thread whose index is
below the bound, where the atoms that do not move are as `t` has them, comes to the store, if it is whole: it takes no
way that says the index is not below the bound, and it ends at no place where the thread goes on. -/
theorem cover_walk {c : Grid} {k : Covers} (closed : c.closedFrom k.before c.entry (c.coverStop k) = true)
    (on : (c.entry :: k.before).all (fun q => q == k.place || c.goesOn k q) = true) (bound : launchOnly k.bound = true)
    {t : Env} (below : eval t Grid.index < eval t k.bound) {walk : List (Nat × Env)} (way : Walk c.flow walk) :
    ∀ {p : Nat} {u : Env} {rest : List (Nat × Env)}, walk = (p, u) :: rest →
      (p == c.entry || k.before.contains p) = true → (∀ a, a.moves = false → u a = t a) → c.Whole walk →
      ∃ e ∈ walk, e.1 = k.place ∧ ∀ a, a.moves = false → e.2 a = t a := by
  have member : ∀ {p}, (p == c.entry || k.before.contains p) = true → p ∈ c.entry :: k.before := by
    intro p h
    simp only [Bool.or_eq_true, beq_iff_eq, List.contains_iff_mem] at h
    simpa [List.mem_cons] using h
  -- Where the atoms that do not move are as `t` has them, the index is below the bound.
  have under : ∀ {v : Env}, (∀ a, a.moves = false → v a = t a) → eval v Grid.index < eval v k.bound :=
    fun same => by rwa [index_same same, eval_launchOnly bound fun q => same (.launch q) rfl]
  induction way with
  | last x =>
    intro p u rest is from_ same whole
    simp only [List.cons.injEq] at is
    obtain ⟨rfl, -⟩ := is
    have here := List.all_eq_true.1 on p (member from_)
    simp only [Bool.or_eq_true, beq_iff_eq] at here
    rcases here with is | goes
    · exact ⟨(p, u), by simp, is, same⟩
    · exfalso
      simp only [Grid.goesOn, Bool.and_eq_true, List.any_eq_true, List.all_eq_true] at goes
      obtain ⟨⟨e, he, src⟩, stops⟩ := goes
      rcases whole p u rfl with ends | ⟨⟨q, fact⟩, hs, at_, fails⟩
      · exact ends e.dst ⟨e, he, by simpa using src, rfl⟩
      · have := stops ⟨q, fact⟩ hs
        simp only at at_
        subst at_
        simp only [bne_self_eq_false, Bool.false_or] at this
        cases fact with
        | none => simp at this
        | some f =>
        simp only [Option.any_some, Option.all_some, decide_eq_true_eq] at this fails
        have zero := eval_isZero (v := u) this
        simp only [eval_sub, const, eval, product] at zero
        have := under same
        omega
  | @cons p' w v v' rest' step valid kept said _ ih =>
    intro p u rest is from_ same whole
    simp only [List.cons.injEq, Prod.mk.injEq] at is
    obtain ⟨⟨rfl, rfl⟩, rfl⟩ := is
    have same' : ∀ a, a.moves = false → v' a = t a := fun a still => by
      rw [kept a fun changed => by
        have := changes_moves (show changes c.together.commons p' w a = true from changed)
        simp [this] at still]
      exact same a still
    obtain ⟨e, he, src, dst⟩ := step
    have next : (c.coverStop k p' w || k.before.contains w) = true := by
      have := List.all_eq_true.1 closed e he
      simp only [src, dst] at this
      rw [from_] at this
      simpa using this
    simp only [Bool.or_eq_true] at next
    rcases next with stop | later
    · simp only [Grid.coverStop, Bool.or_eq_true, beq_iff_eq, List.any_eq_true, Bool.and_eq_true] at stop
      rcases stop with (leaves | comes) | ⟨e', he', ⟨src', dst'⟩, f, hf, zero⟩
      · exact ⟨(p', v), by simp, leaves, same⟩
      · exact ⟨(w, v'), by simp, comes, same'⟩
      · exfalso
        have holds := said f (by
          simp only [Grid.flow, List.mem_flatMap, List.mem_filter, Bool.and_eq_true, beq_iff_eq]
          exact ⟨e', ⟨he', src', dst'⟩, hf⟩)
        have zero := eval_isZero (v := v') zero
        simp only [eval_sub] at zero
        have := under same'
        omega
    · obtain ⟨e, he, is, still⟩ := ih rfl (by rw [later, Bool.or_true]) same' (fun q x last => whole q x (by
        simpa [List.getLast?_cons_cons] using last))
      exact ⟨e, List.mem_cons_of_mem _ he, is, still⟩

/-- GUIDE.md, "A safe kernel's writes": what a certificate whose checks hold says of a pointer whose memory the kernel
writes each element of. The store at its place writes an element of the pointer's memory, not atomically, at the
thread's index along x in the grid, `ctaid.x * ntid.x + tid.x`. On each launch, for each element `i` below the bound and
below the threads of the grid along x, the grid has a block and a thread in it whose index is `i`; and each whole run of
such a thread, from the entry to where it ends, comes to the store, where the element it writes is `i`. -/
theorem Grid.covered (c : Grid) (gpu : Bool) (holds : (c.checks gpu).all Prod.snd = true) {k : Covers}
    (listed : k ∈ c.covers) :
    ∃ a ∈ c.accesses, a.place = k.place ∧ a.pointer = k.pointer ∧ a.write = true ∧ a.atomic = false ∧
      a.bytes = (c.pointer k.pointer).size ∧
      ∀ {v : Env}, v.Valid → ∀ {i : Int}, 0 ≤ i → i < eval v k.bound →
        i < v (.launch (.blocks 0)) * v (.launch (.threads 0)) →
        (∃ b t, 0 ≤ b ∧ b < v (.launch (.blocks 0)) ∧ 0 ≤ t ∧ t < v (.launch (.threads 0)) ∧
          b * v (.launch (.threads 0)) + t = i) ∧
        ∀ {walk : List (Nat × Env)} {u : Env}, Walk c.flow walk → walk.head? = some (c.entry, u) →
          (∀ q, u (.launch q) = v (.launch q)) → u (.block 0) * u (.launch (.threads 0)) + u (.thread 0) = i →
          c.Whole walk → ∃ e ∈ walk, e.1 = k.place ∧ eval e.2 a.offset = a.bytes * i := by
  have claim := List.all_eq_true.1 holds (c.coverClaim k) (by
    simp only [Grid.checks, List.mem_append, List.mem_map]
    exact Or.inr ⟨k, listed, rfl⟩)
  simp only [Grid.coverClaim, Bool.and_eq_true, List.any_eq_true, beq_iff_eq, Bool.not_eq_true'] at claim
  obtain ⟨⟨⟨⟨a, ha, ⟨⟨⟨⟨⟨place, pointer⟩, write⟩, atomic⟩, bytes⟩, offset⟩⟩, bound⟩, closed⟩, on⟩ := claim
  refine ⟨a, ha, place, pointer, write, atomic, bytes, fun {v} valid {i} lo below grid => ⟨?_, ?_⟩⟩
  · have threads : 0 < v (.launch (.threads 0)) := by
      have := valid.thread_lt 0
      have := valid.nonneg (.thread 0)
      omega
    refine ⟨i / v (.launch (.threads 0)), i % v (.launch (.threads 0)), Int.ediv_nonneg lo (Int.le_of_lt threads),
      (Int.ediv_lt_iff_lt_mul threads).2 grid, Int.emod_nonneg i (by omega), Int.emod_lt_of_pos i threads, ?_⟩
    exact Int.ediv_mul_add_emod i _
  · intro walk u way head launch index whole
    cases walk with
    | nil => simp at head
    | cons x rest =>
      simp only [List.head?_cons, Option.some.injEq] at head
      subst head
      have below' : eval u Grid.index < eval u k.bound := by
        rw [eval_index, index, eval_launchOnly bound launch]
        exact below
      obtain ⟨e, he, is, same⟩ := cover_walk closed on bound below' way rfl (by simp) (fun _ _ => rfl) whole
      refine ⟨e, he, is, ?_⟩
      have zero := eval_isZero (v := e.2) offset
      simp only [eval_sub, eval_times, product, Int.mul_one] at zero
      rw [index_same same, eval_index, index] at zero
      omega
end Kernite.Certificate
