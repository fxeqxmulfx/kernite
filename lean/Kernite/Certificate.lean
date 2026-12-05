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

namespace Kernite.Certificate
open Kernite Poly Check

/-- A way from one place to the next, with what holds on it. -/
structure Edge where
  src : Nat
  dst : Nat
  says : List Poly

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
  order : List (Fin 3)

/-- A number the kernel works out, which must not wrap past what `bits` bits hold, or below 0. -/
structure Worked where
  name : String
  place : Nat
  number : Poly
  bits : Nat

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
  numbers : List Worked

/-- The atoms that get new values on the way from place `u` to place `w`: kernite gives the number of its own that item
`at` gave variable `var` as `.moving (at * 2 ^ 32 + var)`. A loop's rounds change on each way to its head, the item
`head`, and a number of its own on each way out of the item that gave it, and on each way to it, where it is a join's. -/
def changes (u w : Nat) : Atom → Bool
  | .rounds head => w == 2 * head
  | .moving k => (k / 2 ^ 32 == w / 2 || k / 2 ^ 32 == u / 2) && u / 2 != w / 2
  | _ => false

namespace Grid

variable (c : Grid)

def factsAt (n : Nat) : List Poly := (c.facts.lookup n).getD []

def flow : Flow Nat where
  entry := c.entry
  way u w := ∃ e ∈ c.edges, e.src = u ∧ e.dst = w
  says u w := (c.edges.filter fun e => e.src == u && e.dst == w).flatMap (·.says)
  changes u w a := Certificate.changes u w a = true

def pointer (p : Nat) : Pointer := c.pointers.getD p ⟨1, 1, false⟩

def kernel : Kernel Nat where
  flow := c.flow
  accesses x := ∃ a ∈ c.accesses, x = ⟨a.place, a.pointer, a.offset, a.bytes, a.need, a.write⟩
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
    | thread d => simp [isSize] at size
    | block d => simp [isSize] at size
    | rounds h => simp [isSize] at size
    | moving k => simp [isSize] at size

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
  ⟨[], ⟨const 1, threads 0⟩, ⟨const 1, threads 1⟩, ⟨const 1, threads 2⟩, [0, 1, 2]⟩

/-- Its smallest step along `d`: a thread's, or a block's where it has no thread. -/
def Part.step (f : Part) (d : Fin 3) : Poly := if isZero (f.axis d).thread then (f.axis d).block else (f.axis d).thread

/-- All that the threads of a grid reach along `d`. -/
def Part.grid (f : Part) (d : Fin 3) : Poly :=
  if isZero (f.axis d).block then mul (f.axis d).thread (threads d) else mul (f.axis d).block (blocks d)

/-- The part on a launch whose numbers `v` gives. -/
def Part.at (f : Part) (v : Env) : Frame where
  shift := eval v f.shift
  axes d := ⟨eval v (f.axis d).thread, eval v (f.axis d).block, isZero (f.axis d).thread, isZero (f.axis d).block⟩
  order := f.order

def used (f : Part) (d : Fin 3) : Bool := !(isZero (f.axis d).thread && isZero (f.axis d).block)

/-- What a launch holds along `d` for the threads to keep to their parts: `Axis.Holds`. -/
def axisOk (sums : List Poly) (f : Part) (d : Fin 3) : Bool :=
  let a := f.axis d
  launchOnly a.thread && launchOnly a.block && nonneg a.thread &&
  (!isZero a.thread || implied sums (sub (const 1) (threads d))) &&
  (!isZero a.block || implied sums (sub (const 1) (blocks d))) &&
  (isZero a.thread || isZero a.block || implied sums (sub a.block (mul (threads d) a.thread))) &&
  (decide (d ∈ f.order) == used f d)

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
  refine ⟨fun d => ?_, nodup, fun d => ?_⟩
  · have at_d := axisOk_of ok d
    simp only [axisOk, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq] at at_d
    obtain ⟨⟨⟨⟨⟨⟨_, _⟩, factors⟩, thread⟩, block⟩, room⟩, _⟩ := at_d
    refine ⟨fun none => ⟨eval_isZero none, ?_⟩, fun none => ⟨eval_isZero none, ?_⟩,
      eval_nonneg_of (given_runs meets).nonneg factors, fun a b => ?_⟩
    · simp only [Part.at] at none
      have := checked meets (thread.resolve_left (by simp [none])) gives
      simp only [eval_sub, eval_const, threads, eval_atom] at this
      show l.numbers (.threads d) ≤ 1
      have is : given l (.launch (.threads d)) = l.numbers (.threads d) := rfl
      omega
    · simp only [Part.at] at none
      have := checked meets (block.resolve_left (by simp [none])) gives
      simp only [eval_sub, eval_const, blocks, eval_atom] at this
      show l.numbers (.blocks d) ≤ 1
      have is : given l (.launch (.blocks d)) = l.numbers (.blocks d) := rfl
      omega
    · simp only [Part.at] at a b
      have := checked meets (room.resolve_left (by simp [a, b])) gives
      simp only [eval_sub, eval_mul, threads, eval_atom] at this
      have is : given l (.launch (.threads d)) = l.numbers (.threads d) := rfl
      simp only [Part.at]
      rw [is] at this
      omega
  · have at_d := axisOk_of ok d
    simp only [axisOk, Bool.and_eq_true, beq_iff_eq] at at_d
    have is := at_d.2
    simp only [Part.at, Axis.used]
    have : used f d = !(isZero (f.axis d).thread && isZero (f.axis d).block) := rfl
    rw [this] at is
    constructor
    · intro inside
      simpa [decide_eq_true inside] using is.symm
    · intro some_
      rw [some_] at is
      exact of_decide_eq_true is

/-! ## What a loop adds -/

/-- The axis that a number a loop moves is whole grids of, the last of the order: the monomial's quotient by the grid's
only product. -/
def wholeOf (f : Part) (m : Monomial) : Option (Fin 3 × Monomial) :=
  f.order.reverse.findSome? fun d =>
    match norm (f.grid d) with
    | [g] =>
      (without g.atoms m.atoms).bind fun rest =>
        if g.coef ≠ 0 ∧ m.coef % g.coef = 0 then some (d, ⟨m.coef / g.coef, rest⟩) else none
    | _ => none

/-- The grids of axis `d` that the loops move the offset by. -/
def rounds (f : Part) (offset : Poly) (d : Fin 3) : Poly :=
  (norm offset).filterMap fun m =>
    if m.atoms.any Atom.moves then
      (wholeOf f m).bind fun (axis, q) => if axis = d then some q else none
    else none

/-- What a thread adds to the offset along `d`, by its indices. -/
def digit (f : Part) (d : Fin 3) : Poly :=
  add (mul (f.axis d).thread (atom (.thread d))) (mul (f.axis d).block (atom (.block d)))

/-- What it adds along `d` with what the loops move there. -/
def adds (f : Part) (offset : Poly) (d : Fin 3) : Poly := add (digit f d) (mul (f.grid d) (rounds f offset d))

/-- The sum of what a thread adds along the axes of `ds`. -/
def addsAlong (f : Part) (offset : Poly) : List (Fin 3) → Poly
  | [] => []
  | d :: ds => add (adds f offset d) (addsAlong f offset ds)

/-- What is left of the offset past the shift and what the thread adds: the bytes into its part, where it is a number. -/
def start (f : Part) (offset : Poly) : Poly := norm (sub (sub offset f.shift) (addsAlong f offset f.order))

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

/-- The splits of the order, into what is before an axis, the axis and what is after. -/
def splits : List (Fin 3) → List (List (Fin 3) × Fin 3 × List (Fin 3))
  | [] => []
  | d :: ds => ([], d, ds) :: (splits ds).map fun (b, e, a) => (d :: b, e, a)

theorem mem_splits {before after : List (Fin 3)} {d : Fin 3} {order : List (Fin 3)}
    (is : order = before ++ d :: after) : (before, d, after) ∈ splits order := by
  induction before generalizing order with
  | nil => subst is; simp [splits]
  | cons e before ih =>
    subst is
    simp only [List.cons_append, splits, List.mem_cons, List.mem_map, Prod.mk.injEq]
    exact Or.inr ⟨(before, d, after), ih rfl, rfl, rfl, rfl⟩

/-- Whether what the axes before each add stays within one of its steps: `Frame.Stacked`, but for the first axis, where
nothing is before. -/
def stackedOk (facts : List Poly) (f : Part) (offset : Poly) : Bool :=
  f.order.head?.all fun first =>
    (splits f.order).all fun (before, d, _) =>
      before.isEmpty ||
        (always facts (addsAlong f offset before) &&
          always facts (sub (sub (f.step d) (f.step first)) (addsAlong f offset before)))

/-- An access of a pointer the kernel may write, in its thread's part. -/
def apartOk (facts sums : List Poly) (f : Part) (offset : Poly) (bytes : Int) : Bool :=
  f.order.isEmpty ||
    (constant (start f offset)).any fun at_ =>
      (f.order.head?.all fun first => decide (0 ≤ at_) && implied sums (sub (f.step first) (const (at_ + bytes)))) &&
        stackedOk facts f offset

theorem eval_addsAlong (f : Part) (offset : Poly) (ds : List (Fin 3)) (v : Env) (add' : Fin 3 → Int)
    (each : ∀ d ∈ ds, eval v (adds f offset d) = add' d) : eval v (addsAlong f offset ds) = (ds.map add').sum := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    simp only [addsAlong, eval_add, List.map_cons, List.sum_cons]
    rw [each d (by simp), ih fun e he => each e (by simp [he])]

/-- Where an axis's grid is one product, what the loops add along it is whole grids of it. -/
theorem part_step (f : Part) {v w : Env} (same : SameLaunch v w) (d : Fin 3) (only : launchOnly (f.axis d).thread = true)
    (only' : launchOnly (f.axis d).block = true) :
    eval v (f.step d) = ((f.at w).axes d).step ∧ eval v (f.grid d) =
      ((f.at w).axes d).grid (w (.launch (.threads d))) (w (.launch (.blocks d))) := by
  have t := eval_only same only
  have b := eval_only same only'
  have one := same (.threads d)
  have other := same (.blocks d)
  refine ⟨?_, ?_⟩
  · by_cases none : isZero (f.axis d).thread = true <;> simp [Part.step, Axis.step, Part.at, none, t, b]
  · by_cases none : isZero (f.axis d).block = true <;>
      simp [Part.grid, Axis.grid, Part.at, none, threads, blocks, t, b, one, other]

theorem apart_found {c : Grid} {l : Launch} (meets : c.Meets l) {f : Part}
    (ok : partOk c.conditions.sums f = true) {facts : List Poly} {offset : Poly} {bytes : Int}
    (is : apartOk facts c.conditions.sums f offset bytes = true) :
    (f.at (given l)).order = [] ∨ ∃ at_, (f.at (given l)).Within at_ bytes
      ∧ ∀ v, v.Valid → l.Gives v → (∀ g ∈ facts, 0 ≤ eval v g) → ∃ loops : Fin 3 → Int,
        (∀ d ∈ (f.at (given l)).order,
          ((f.at (given l)).axes d).Moves (l.numbers (.threads d)) (l.numbers (.blocks d)) (loops d))
        ∧ (f.at (given l)).Stacked ((f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
        ∧ eval v offset = (f.at (given l)).address at_
          ((f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops) := by
  simp only [apartOk, Bool.or_eq_true] at is
  rcases is with none | is
  · exact Or.inl (by simpa [Part.at] using none)
  obtain ⟨at_, found, is⟩ := any_get is
  rw [Bool.and_eq_true] at is
  obtain ⟨within, stacked⟩ := is
  have shift_only : launchOnly f.shift = true := by
    simp only [partOk, Bool.and_eq_true] at ok
    exact ok.1.1
  have axis_only : ∀ d, launchOnly (f.axis d).thread = true ∧ launchOnly (f.axis d).block = true := by
    intro d
    have at_d := axisOk_of ok d
    simp only [axisOk, Bool.and_eq_true] at at_d
    exact ⟨at_d.1.1.1.1.1.1, at_d.1.1.1.1.1.2⟩
  have gives : l.Gives (given l) := fun _ => rfl
  refine Or.inr ⟨at_, fun first head => ?_, fun v valid gives_v held => ?_⟩
  · simp only [Part.at] at head
    rw [head] at within
    simp only [Option.all_some, Bool.and_eq_true, decide_eq_true_eq] at within
    have room := checked meets within.2 gives
    simp only [eval_sub, eval_const] at room
    have step := (part_step f (v := given l) (w := given l) (fun _ => rfl) first (axis_only first).1
      (axis_only first).2).1
    exact ⟨within.1, by omega⟩
  · have same : SameLaunch v (given l) := given_same gives_v
    refine ⟨fun d => eval v (mul (f.grid d) (rounds f offset d)), ?_, ?_, ?_⟩
    all_goals
      have each : ∀ d, eval v (adds f offset d) = (f.at (given l)).adds (fun d => v (.block d)) (fun d => v (.thread d))
          (fun d => eval v (mul (f.grid d) (rounds f offset d))) d := by
        intro d
        have t := eval_only same (axis_only d).1
        have b := eval_only same (axis_only d).2
        simp only [adds, digit, eval_add, eval_mul, eval_atom, Frame.adds, Axis.digit, Part.at, t, b]
    · intro d _
      have grid := (part_step f same d (axis_only d).1 (axis_only d).2).2
      have one : given l (.launch (.threads d)) = l.numbers (.threads d) := rfl
      have other : given l (.launch (.blocks d)) = l.numbers (.blocks d) := rfl
      rw [one, other] at grid
      exact ⟨eval v (rounds f offset d), by simp only [eval_mul, grid]⟩
    · intro first before d after head split
      simp only [Part.at] at head split
      simp only [stackedOk, head, Option.all_some] at stacked
      have this_ := List.all_eq_true.1 stacked (before, d, after) (mem_splits split)
      simp only [Bool.or_eq_true, Bool.and_eq_true, List.isEmpty_iff] at this_
      have steps : ∀ e, eval v (f.step e) = ((f.at (given l)).axes e).step := fun e =>
        (part_step f same e (axis_only e).1 (axis_only e).2).1
      rcases this_ with nothing | both
      · subst nothing
        have : d = first := by
          rw [split] at head
          simpa using head
        simp [this]
      · have low := always_holds both.1 valid held
        have high := always_holds both.2 valid held
        have sum := eval_addsAlong f offset before v _ fun e _ => each e
        rw [sum] at low
        simp only [eval_sub, sum, steps] at high
        exact ⟨low, by omega⟩
    · have value := eval_constant found v
      rw [start, eval_norm] at value
      simp only [eval_sub] at value
      have sum := eval_addsAlong f offset f.order v _ fun e _ => each e
      have shift := eval_only same shift_only
      simp only [Frame.address, Part.at] at sum ⊢
      omega

/-! ## A kernel of a grid -/

namespace Grid

variable (c : Grid)

def part (p : Nat) : Part := (c.parts.lookup p).getD Part.whole

/-- Whether a way changes none of the atoms of `p`. -/
def keeps (e : Edge) (p : Poly) : Bool := p.all fun m => m.atoms.all fun a => !Certificate.changes e.src e.dst a

/-- Whether each place has but what every way to it says, or had before it and keeps: `Facts`. -/
def factsOk : Bool :=
  (c.factsAt c.entry).isEmpty &&
    decide (c.edges.map fun e => (e.src, e.dst)).Nodup &&
    c.edges.all fun e =>
      (c.factsAt e.dst).all fun f => e.says.contains f || ((c.factsAt e.src).contains f && keeps e f)

/-- Whether the part of each pointer that may be written holds. -/
def partsOk : Bool :=
  (List.range c.pointers.length).all fun p => !(c.pointer p).writable || partOk c.conditions.sums (c.part p)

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
    !p.writable || (decide (a.pointer < c.pointers.length) && apartOk facts c.conditions.sums (c.part a.pointer) a.offset a.bytes))] ++
  if gpu then
    [(s!"{a.name} moves whole elements", decide (p.size ∣ a.bytes)),
     (s!"{a.name} is at a multiple of all it moves", decide (a.need = a.bytes))]
  else []

def wraps (n : Worked) : List (String × Bool) :=
  let facts := c.factsAt n.place
  [(s!"{n.name} is not below 0", proves facts c.conditions n.number),
   (s!"{n.name} fits in {n.bits} bits", proves facts c.conditions (sub (const (2 ^ n.bits - 1)) n.number))]

/-- Each claim of the certificate, by what it is, and whether it holds. -/
def checks (gpu : Bool) : List (String × Bool) :=
  [("the facts are those that every way says", c.factsOk), ("each thread's part holds", c.partsOk)] ++
    c.accesses.flatMap (c.claims gpu) ++ c.numbers.flatMap c.wraps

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

/-- What a certificate says of a launch that holds what the launcher checks: its accesses are as `Grid.lean` asks, and
no number it works out wraps. -/
structure Safe (c : Grid) (gpu : Bool) : Prop where
  proved : ∀ l, c.Meets l → Nonempty (Proved c.kernel l)
  gpu_proved : gpu = true → ∀ l, c.Meets l → Nonempty (GpuProved c.kernel l)
  fits : ∀ l, c.Meets l → ∀ n ∈ c.numbers, ∀ v, Run c.flow n.place v → l.Gives v →
    eval v n.number % 2 ^ n.bits = eval v n.number

theorem Grid.sound (c : Grid) (gpu : Bool) (holds : (c.checks gpu).all Prod.snd = true) : Safe c gpu := by
  have all : ∀ claim ∈ c.checks gpu, claim.2 = true := List.all_eq_true.1 holds
  have facts : Facts c.flow c.factsAt := facts_given (all ("the facts are those that every way says", c.factsOk)
    (by simp [Grid.checks]))
  have parts : c.partsOk = true := all ("each thread's part holds", c.partsOk) (by simp [Grid.checks])
  simp only [Grid.partsOk] at parts
  have claim : ∀ a ∈ c.accesses, ∀ claim ∈ c.claims gpu a, claim.2 = true := fun a ha claim hc =>
    all claim (by
      simp only [Grid.checks, List.mem_append, List.mem_flatMap]
      exact Or.inl (Or.inr ⟨a, ha, hc⟩))
  have part_ok : ∀ p, (c.pointer p).writable = true → partOk c.conditions.sums (c.part p) = true := by
    intro p writable
    by_cases inside : p < c.pointers.length
    · have := List.all_eq_true.1 parts p (List.mem_range.2 inside)
      simpa [writable] using this
    · have : c.pointer p = ⟨1, 1, false⟩ := by
        simp [Grid.pointer, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega : c.pointers.length ≤ p)]
      rw [this] at writable
      cases writable
  have proved : ∀ l, c.Meets l → ∃ proved : Proved c.kernel l, ∀ x, c.kernel.accesses x → ∀ a ∈ c.accesses,
      x = ⟨a.place, a.pointer, a.offset, a.bytes, a.need, a.write⟩ → ∀ claim ∈ c.claims gpu a, claim.2 = true := by
    intro l meets
    refine ⟨{
      facts := c.factsAt
      given := facts
      frame := fun p => (c.part p).at (given l)
      frames := fun p writable => part_holds meets (part_ok p writable)
      moved := fun x hx => ?_
      writes := fun x hx write => ?_
      aligned := fun x hx => ?_
      inside := fun x hx => ?_
      apart := fun x hx writable => ?_
    }, fun x _ a ha _ => claim a ha⟩
    all_goals obtain ⟨a, ha, rfl⟩ := hx
    all_goals have claims := claim a ha
    all_goals simp only [Grid.claims, List.forall_mem_append, List.forall_mem_cons] at claims
    all_goals obtain ⟨⟨moved, writes, aligned, low, high, part, _⟩, _⟩ := claims
    · exact of_decide_eq_true moved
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
    · simp only [Grid.kernel] at writable
      simp only [Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_true] at part
      exact apart_found meets (part_ok _ writable) (part.resolve_left (by simp [writable])).2
  refine ⟨fun l meets => ⟨(proved l meets).choose⟩, fun is l meets => ?_, fun l meets n hn v run gives => ?_⟩
  · obtain ⟨base, _⟩ := proved l meets
    refine ⟨{ base with elements := fun x hx => ?_, whole := fun x hx => ?_ }⟩
    all_goals obtain ⟨a, ha, rfl⟩ := hx
    all_goals have claims := claim a ha
    all_goals simp only [Grid.claims, is, ↓reduceIte, List.forall_mem_append, List.forall_mem_cons] at claims
    all_goals obtain ⟨_, elements, whole, _⟩ := claims
    · exact of_decide_eq_true elements
    · exact of_decide_eq_true whole
  · have wraps : ∀ claim ∈ c.wraps n, claim.2 = true := fun claim hc => all claim (by
      simp only [Grid.checks, List.mem_append, List.mem_flatMap]
      exact Or.inr ⟨n, hn, hc⟩)
    simp only [Grid.wraps, List.forall_mem_cons] at wraps
    obtain ⟨r, least, is⟩ := bounded meets wraps.1
    obtain ⟨s, least', is'⟩ := bounded meets wraps.2.1
    obtain ⟨valid, held⟩ := facts_hold facts run
    exact fits_sound valid held least least' (is v gives) (is' v gives)

end Kernite.Certificate
