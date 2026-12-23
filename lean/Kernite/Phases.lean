/-
The rules by which kernite's proof keeps a block's threads apart in time (`unequal` of `crates/compile/src/proof.rs`,
`parted` of `crates/compile/src/cfg.rs`, and `races`): GUIDE.md, "A safe kernel's shared memory", "Every thread of a
block reaches each barrier, and as often", and "In one phase, no two threads of a block may reach one byte of shared
memory, one writing".

A thread's run is the places it passes, with its numbers at each, from the entry as far as it has got: it may have
ended or not, and may never end. A jump is `Alike` where its way is decided by numbers that do not differ between the
threads of a block: no index, nothing loaded, and a loop's rounds only where no parted way may come to its head. The
threads of a block take one way from such a jump. From any other they may part, and no barrier is on the way before
their ways meet at `join`. So of two threads of a block, one has passed the barriers that the other has, in turn, and
maybe more. Those that end have passed the same. Two that have passed as many are in one phase, whether they end or not.

The same holds of the threads of a warp and the instructions at which they work together (GUIDE.md, "A safe kernel's
warps"): `Barriers` is of the threads that `peers` says, those of a block or of a warp, which agree on more numbers, and
take alike the jumps that its `alike` says.
-/
import Kernite.Apart
import Kernite.Flow
import Kernite.Shared

namespace Kernite
open Poly

variable {Place : Type} [DecidableEq Place]

/-- A way of a thread through the flow: each place it passes has a way to the next. -/
inductive Path (g : Flow Place) : List Place → Prop where
  | nil : Path g []
  | last (p : Place) : Path g [p]
  | cons {p q : Place} {rest : List Place} (way : g.way p q) (on : Path g (q :: rest)) : Path g (p :: q :: rest)

/-- A thread's whole run from a place: a path that ends at a place with no way on. -/
structure Ends (g : Flow Place) (run : List Place) : Prop where
  path : Path g run
  last : ∀ p, run.getLast? = some p → ∀ q, ¬g.way p q

/-- The places on the ways from `u` that have not come to `join`, where there is one. -/
inductive Region (g : Flow Place) (u : Place) (join : Option Place) : Place → Prop where
  | first {v : Place} (way : g.way u v) (before : join ≠ some v) : Region g u join v
  | on {v w : Place} (within : Region g u join v) (way : g.way v w) (before : join ≠ some w) : Region g u join w

/-! ## Jumps and loops -/

/-- An atom that the threads of a block have the same, where `blocks`, or else those of a cluster: the block's index
and its rank in its cluster, of a block's threads, a common number of theirs, one that `shares` says, the numbers of
the launch, and the rounds of a loop whose head they all run as often. GUIDE.md: "A guard that compares the block's
index or numbers of the launch's ends a block's threads together". -/
def Atom.Same (blocks : Bool) (shares : Nat → Bool) (head : Nat → Place) (parted : Place → Prop) : Atom → Prop
  | .block _ | .rank => blocks = true
  | .common n => shares n = true
  | .launch _ => True
  | .rounds loop => ¬parted (head loop)
  | .thread _ | .moving _ => False

/-- A jump that every thread of a block, or of a cluster where not `blocks`, takes the same way: one whose way numbers
decide that kernite follows, and each atom of them is the same for the threads, as `alike` of `unequal` says. -/
def Alike (blocks : Bool) (shares : Nat → Bool) (decides : Place → Option (List Poly)) (head : Nat → Place)
    (parted : Place → Prop) (u : Place) : Prop :=
  ∃ ns, decides u = some ns ∧ ∀ p ∈ ns, ∀ m ∈ p, ∀ a ∈ m.atoms, Atom.Same blocks shares head parted a

omit [DecidableEq Place] in
/-- Threads of one block are so either of either. -/
theorem SameBlock.symm {v w : Env} (block : SameBlock v w) : SameBlock w v := fun a not moves =>
  (block a not moves).symm

omit [DecidableEq Place] in
/-- Whether two threads are of one block is in the numbers that no loop moves. -/
theorem SameBlock.still {v w v' w' : Env} (kept : ∀ a, a.moves = false → v' a = v a)
    (kept' : ∀ a, a.moves = false → w' a = w a) (block : SameBlock v w) : SameBlock v' w' := fun a not moves => by
  rw [kept a moves, kept' a moves]
  exact block a not moves

/-- A thread's index in its block, x fastest, as PTX numbers them to make warps of 32. -/
def blockIndex (v : Env) : Int :=
  v (.thread 0) + v (.launch (.threads 0)) * (v (.thread 1) + v (.launch (.threads 1)) * v (.thread 2))

/-- Two threads of one warp: of one block, and of one 32 of its threads in turn; and where `rows`, of a launch whose
blocks have whole warps along x, so that a warp is of one row. -/
def Warp (rows : Bool) (v w : Env) : Prop :=
  SameBlock v w ∧ blockIndex v / 32 = blockIndex w / 32 ∧ (rows = true → 32 ∣ v (.launch (.threads 0)))

omit [DecidableEq Place] in
theorem Warp.symm {rows : Bool} {v w : Env} (warp : Warp rows v w) : Warp rows w v := by
  obtain ⟨block, same, whole⟩ := warp
  refine ⟨block.symm, same.symm, fun is => ?_⟩
  rw [← block _ (by simp) rfl]
  exact whole is

omit [DecidableEq Place] in
theorem Warp.still {rows : Bool} {v w v' w' : Env} (kept : ∀ a, a.moves = false → v' a = v a)
    (kept' : ∀ a, a.moves = false → w' a = w a) (warp : Warp rows v w) : Warp rows v' w' := by
  obtain ⟨block, same, whole⟩ := warp
  refine ⟨block.still kept kept', ?_, fun is => ?_⟩
  · simp only [blockIndex, kept (.thread 0) rfl, kept (.thread 1) rfl, kept (.thread 2) rfl,
      kept (.launch (.threads 0)) rfl, kept (.launch (.threads 1)) rfl, kept' (.thread 0) rfl, kept' (.thread 1) rfl,
      kept' (.thread 2) rfl, kept' (.launch (.threads 0)) rfl, kept' (.launch (.threads 1)) rfl]
    exact same
  · rw [kept _ rfl]
    exact whole is

/-- Of `a + q * r = b + q * s`, with `a` and `b` from 0 to below `q`: `a = b` and `r = s`. -/
theorem digits_eq {a b q r s : Int} (sum : a + q * r = b + q * s) (a0 : 0 ≤ a) (aq : a < q) (b0 : 0 ≤ b)
    (bq : b < q) : a = b ∧ r = s := by
  have zero : (a - b) + q * (r - s) = 0 := by rw [Int.mul_sub]; omega
  have := digits (by omega) (by omega) zero
  omega

omit [DecidableEq Place] in
/-- Two threads of a warp of one row, of a launch whose blocks have whole warps along x, have one index along y and z,
and along x one 32 of them. -/
theorem Warp.index {v w : Env} (valid : v.Valid) (valid' : w.Valid) (warp : Warp true v w) :
    v (.thread 0) / 32 = w (.thread 0) / 32 ∧ v (.thread 1) = w (.thread 1) ∧ v (.thread 2) = w (.thread 2) := by
  obtain ⟨block, same, whole⟩ := warp
  obtain ⟨q, rows⟩ := whole rfl
  have x : w (.launch (.threads 0)) = v (.launch (.threads 0)) := (block _ (by simp) rfl).symm
  have y : w (.launch (.threads 1)) = v (.launch (.threads 1)) := (block _ (by simp) rfl).symm
  have h0 := valid.thread_lt 0
  have h0' := valid'.thread_lt 0
  have h1 := valid.thread_lt 1
  have h1' := valid'.thread_lt 1
  rw [x] at h0'
  rw [y] at h1'
  have n0 := valid.nonneg (.thread 0)
  have n0' := valid'.nonneg (.thread 0)
  have n1 := valid.nonneg (.thread 1)
  have n1' := valid'.nonneg (.thread 1)
  simp only [blockIndex, x, y, rows] at same h0 h0'
  -- The 32s of a row: the index along x's, then q of them a row.
  have split : ∀ (t r : Int), (t + 32 * q * r) / 32 = t / 32 + q * r := fun t r => by
    rw [Int.mul_assoc]
    exact Int.add_mul_ediv_left t (q * r) (by decide : (32 : Int) ≠ 0)
  rw [split, split] at same
  obtain ⟨along, rest⟩ := digits_eq same (by omega) (by omega) (by omega) (by omega)
  obtain ⟨one, two⟩ := digits_eq rest n1 h1 n1' h1'
  exact ⟨along, one, two⟩

omit [DecidableEq Place] in
/-- Two threads of a warp of one row are on one side of 0 in their index along x and a multiple of 32 that both have
the same: a compare of the index along x with a multiple of 32 parts no warp of one row. -/
theorem Warp.side {v w : Env} (valid : v.Valid) (valid' : w.Valid) (warp : Warp true v w) {s : Int} (whole : 32 ∣ s) :
    (0 ≤ v (.thread 0) + s ↔ 0 ≤ w (.thread 0) + s) := by
  obtain ⟨along, _, _⟩ := warp.index valid valid'
  obtain ⟨m, rfl⟩ := whole
  have := valid.nonneg (.thread 0)
  have := valid'.nonneg (.thread 0)
  omega

/-- A thread's step from `u`, with its atoms as `v` has them, to `w`, where they are as `v'` has them: it keeps each
atom that the way does not change, and a loop's rounds, which are 0 where it comes into the loop at its head, and one
more where it goes round to the head again. -/
structure Step (g : Flow Place) (head : Nat → Place) (inLoop : Nat → Place → Prop) (u : Place) (v : Env) (w : Place)
    (v' : Env) : Prop where
  way : g.way u w
  valid : v'.Valid
  kept : ∀ a, (∀ loop, a ≠ .rounds loop) → ¬g.changes u w a → v' a = v a
  said : ∀ f ∈ g.says u w, 0 ≤ eval v' f
  into : ∀ loop, w = head loop → ¬inLoop loop u → v' (.rounds loop) = 0
  round : ∀ loop, w = head loop → inLoop loop u → v' (.rounds loop) = v (.rounds loop) + 1
  stays : ∀ loop, w ≠ head loop → v' (.rounds loop) = v (.rounds loop)

omit [DecidableEq Place] in
/-- Where the numbers that decide the way from each place, `decides`, decide it, the threads that agree on the numbers a
block's threads have the same take a jump that they make `Alike` the same way. -/
theorem Alike.same_way {g : Flow Place} {blocks : Bool} {shares : Nat → Bool}
    {decides : Place → Option (List Poly)} {head : Nat → Place} {inLoop : Nat → Place → Prop} {parted : Place → Prop}
    (decided : ∀ u ns, decides u = some ns → ∀ v w v' x y x', Step g head inLoop u v w v' →
      Step g head inLoop u x y x' → (∀ p ∈ ns, eval v p = eval x p) → w = y)
    {u : Place} (alike : Alike blocks shares decides head parted u) {v x v' x' : Env} {w y : Place}
    (one : Step g head inLoop u v w v') (other : Step g head inLoop u x y x')
    (agree : ∀ a, Atom.Same blocks shares head parted a → v a = x a) : w = y := by
  obtain ⟨ns, is, same⟩ := alike
  exact decided u ns is v w v' x y x' one other fun p hp => eval_congr p fun m hm a ha => agree a (same p hp m hm a ha)

/-- What kernite proves of a kernel's barriers, for the threads that `peers` says: those of a block, or of a warp. -/
structure Barriers (g : Flow Place) (peers : Env → Env → Prop := SameBlock) (blocks : Bool := true) where
  wait : Place → Bool
  /-- The head of each loop. -/
  head : Nat → Place
  /-- The places of each loop. -/
  inLoop : Nat → Place → Prop
  /-- The places that the peers may not all run as often: `apart` of `unequal`. -/
  parted : Place → Prop
  /-- The jumps that peers take the same way, as `alike` of `unequal` says: one whose way numbers that do not differ
  between them decide, `Alike`, or, of a warp's threads, one that compares the index along x with a multiple of 32. -/
  alike : Place → Prop
  /-- The common numbers that peers have the same: of a warp's threads, those of its block's and its votes' answers. -/
  shares : Nat → Bool
  /-- Peers that agree on the numbers that they have the same take such a jump the same way. -/
  same_way : ∀ u, alike u → ∀ v w v' x y x', Step g head inLoop u v w v' → Step g head inLoop u x y x' →
    (∀ a, Atom.Same blocks shares head parted a → v a = x a) → peers v x → w = y
  /-- Where the ways of a jump that is not alike meet again, if they do before the end. -/
  join : Place → Option Place
  /-- A loop is entered at its head: kernite refuses a jump into its middle. -/
  entered : ∀ u w loop, g.way u w → inLoop loop w → ¬inLoop loop u → w = head loop
  /-- A way changes only numbers that a loop moves or that kernite does not follow. -/
  fixed : ∀ u w a, g.changes u w a → a.moves = true
  /-- A way into a loop's head changes its rounds. -/
  counted : ∀ u loop, g.way u (head loop) → g.changes u (head loop) (.rounds loop)
  /-- GUIDE.md, "A safe kernel's common numbers": a way changes a common number that peers have the same only from a
  place that they all run as often, which they leave alike, and peers that agree on what they have the same there have
  it the same past it. -/
  common : ∀ u w n, shares n = true → g.way u w → g.changes u w (.common n) → ¬parted u ∧ alike u ∧ ∀ v v' x x',
    Step g head inLoop u v w v' → Step g head inLoop u x w x' →
    (∀ a, Atom.Same blocks shares head parted a → v a = x a) → peers v x → v' (.common n) = x' (.common n)
  /-- Every thread that takes a jump that is not alike, and ends, comes to where its ways meet. -/
  meets : ∀ u j rest, ¬alike u → join u = some j → Ends g (u :: rest) → j ∈ rest
  /-- GUIDE.md: "A jump that compares numbers that differ between the threads of a block parts them until their ways
  come together again", and a guard that ends some of them parts those that go on for good, with no `join`. -/
  parts : ∀ u v, ¬alike u → Region g u (join u) v → parted v
  /-- GUIDE.md: "A loop in which a jump parts them, one way going round it again while another leaves it and comes back
  from an outer loop, is not one: they then count its rounds apart." `parted` of `cfg.rs` marks the head of the loop
  that such a jump's ways meet at. -/
  restarts : ∀ u loop, ¬alike u → inLoop loop u → join u = some (head loop) →
    (∃ v, Region g u (join u) v ∧ ¬inLoop loop v) → parted (head loop)
  /-- GUIDE.md: "and no barrier may be on the way". -/
  none_between : ∀ v, parted v → wait v = false
  /-- Peers are threads of one launch, and where `blocks`, of one block, either of either, and what makes them so is
  numbers that no loop moves. -/
  kin : ∀ v w, peers v w → (∀ q, v (.launch q) = w (.launch q)) ∧ (blocks = true → SameBlock v w)
  symm : ∀ v w, peers v w → peers w v
  still : ∀ v w v' w', (∀ a, a.moves = false → v' a = v a) → (∀ a, a.moves = false → w' a = w a) → peers v w →
    peers v' w'

namespace Barriers

variable {g : Flow Place} {peers : Env → Env → Prop} {blocks : Bool} (k : Barriers g peers blocks)

/-- The barriers a run passes, in turn. -/
def passed (run : List Place) : List Place := run.filter k.wait

/-- The ways from a jump that have not met are in its region. -/
theorem region_of_path {u : Place} {join : Option Place} {rest : List Place} (path : Path g (u :: rest)) :
    ∀ x ∈ rest.takeWhile fun q => join != some q, Region g u join x := by
  -- Every place of a path that begins in the region, or with a way from the jump, before the join.
  have walk : ∀ (run : List Place), Path g run → (∀ h, run.head? = some h → join ≠ some h → Region g u join h) →
      ∀ x ∈ run.takeWhile fun q => join != some q, Region g u join x := by
    intro run path
    induction path with
    | nil => simp
    | last p =>
      intro first x hx
      simp only [List.takeWhile_cons, List.takeWhile_nil] at hx
      split at hx
      · rename_i before
        simp only [List.mem_singleton] at hx
        subst hx
        exact first x rfl (by simpa using before)
      · simp at hx
    | @cons p q rest way on ih =>
      intro first x hx
      rw [List.takeWhile_cons] at hx
      split at hx
      · rename_i before
        have here : Region g u join p := first p rfl (by simpa using before)
        rcases List.mem_cons.1 hx with rfl | later
        · exact here
        · refine ih (fun h hh ahead => ?_) x later
          simp only [List.head?_cons, Option.some.injEq] at hh
          subst hh
          exact .on here way ahead
      · simp at hx
  intro x hx
  cases path with
  | last => simp at hx
  | cons way on =>
    refine walk _ on (fun h hh ahead => ?_) x hx
    simp only [List.head?_cons, Option.some.injEq] at hh
    subst hh
    exact .first way ahead

omit [DecidableEq Place] in
theorem Path.tail {p : Place} {rest : List Place} (path : Path g (p :: rest)) : Path g rest := by
  cases path with
  | last => exact .nil
  | cons _ on => exact on

omit [DecidableEq Place] in
theorem Path.suffix {run later : List Place} (path : Path g run) (suffix : later <:+ run) : Path g later := by
  obtain ⟨before, rfl⟩ := suffix
  induction before with
  | nil => simpa using path
  | cons p before ih => exact ih (Path.tail path)

omit [DecidableEq Place] in
theorem Ends.suffix {run later : List Place} (ends : Ends g run) (suffix : later <:+ run) : Ends g later := by
  obtain ⟨before, rfl⟩ := suffix
  refine ⟨Path.suffix ends.path (List.suffix_append _ _), fun p last => ends.last p ?_⟩
  rw [List.getLast?_append, last]
  rfl

/-- The barriers a thread passes from a jump that is not alike are those from where its ways meet: there is none on the
way there. -/
theorem passed_from_join {u : Place} {rest : List Place} (path : Path g (u :: rest)) (differ : ¬k.alike u) :
    k.passed rest = k.passed (rest.dropWhile fun q => k.join u != some q) := by
  have quiet : (rest.takeWhile fun q => k.join u != some q).filter k.wait = [] := by
    rw [List.filter_eq_nil_iff]
    intro x hx
    simp [k.none_between x (k.parts u x differ (region_of_path path x hx))]
  conv => lhs; rw [← List.takeWhile_append_dropWhile (p := fun q => k.join u != some q) (l := rest)]
  simp only [passed, List.filter_append, quiet, List.nil_append]

/-- A thread that has not come to where the ways of a jump meet has passed no barrier since it. -/
theorem passed_none {u : Place} {rest : List Place} (path : Path g (u :: rest)) (differ : ¬k.alike u)
    (never : ∀ q ∈ rest, k.join u ≠ some q) : k.passed rest = [] := by
  have all : (rest.dropWhile fun q => k.join u != some q) = [] := by
    clear path
    induction rest with
    | nil => rfl
    | cons q rest ih =>
      rw [List.dropWhile_cons_of_pos (by simpa using never q (List.mem_cons_self ..))]
      exact ih fun x hx => never x (List.mem_cons_of_mem _ hx)
  rw [k.passed_from_join path differ, all]
  rfl

omit [DecidableEq Place] in
theorem passed_cons {x : Place} {a b : List Place} (ahead : k.passed a <+: k.passed b) :
    k.passed (x :: a) <+: k.passed (x :: b) := by
  simp only [passed, List.filter_cons] at ahead ⊢
  split
  · exact List.cons_prefix_cons.2 ⟨rfl, ahead⟩
  · exact ahead

/-! ## A thread's run -/

/-- The steps of a thread's run, with its numbers at each place. -/
inductive Goes : List (Place × Env) → Prop where
  | last (p : Place × Env) : Goes [p]
  | cons {u w : Place} {v v' : Env} {rest : List (Place × Env)} (step : Step g k.head k.inLoop u v w v')
      (on : Goes ((w, v') :: rest)) : Goes ((u, v) :: (w, v') :: rest)

/-- A thread's run so far, from the entry with its atoms as `v` has them, no loop gone round, and no number that the
threads of a block have the same given yet, which is 0 till then. It may go on from where it has got, and for good. -/
structure Thread (v : Env) (run : List (Place × Env)) : Prop where
  goes : k.Goes run
  starts : run.head? = some (g.entry, v)
  valid : v.Valid
  fresh : ∀ loop, v (.rounds loop) = 0
  clean : ∀ n, v (.common n) = 0

omit [DecidableEq Place] in
theorem Goes.path {run : List (Place × Env)} (goes : k.Goes run) : Path g (run.map Prod.fst) := by
  induction goes with
  | last p => exact .last _
  | cons step _ ih => exact .cons step.way ih

omit [DecidableEq Place] in
theorem Goes.suffix {run later : List (Place × Env)} (goes : k.Goes run) (suffix : later <:+ run)
    (some_left : later ≠ []) : k.Goes later := by
  obtain ⟨before, rfl⟩ := suffix
  induction before with
  | nil => simpa using goes
  | cons p before ih =>
    refine ih ?_
    cases rest : before ++ later with
    | nil => exact absurd (List.append_eq_nil_iff.1 rest).2 some_left
    | cons q rest' =>
      rw [List.cons_append, rest] at goes
      cases goes with
      | cons _ on => exact on

omit [DecidableEq Place] in
/-- A step keeps the numbers that no loop moves. -/
theorem still_kept {u w : Place} {v v' : Env} (step : Step g k.head k.inLoop u v w v') {a : Atom}
    (still : a.moves = false) : v' a = v a := by
  refine step.kept a (fun loop is => by simp [is, Atom.moves] at still) fun changed => ?_
  simp [k.fixed _ _ _ changed] at still

omit [DecidableEq Place] in
/-- Where a thread is at a place of its run, its numbers there are those of a run of the flow, and no loop has moved
those the launch and its place give it. -/
theorem Thread.at_ {v : Env} {run : List (Place × Env)} (thread : k.Thread v run) (i : Nat) (h : i < run.length) :
    Run g run[i].1 run[i].2 ∧ ∀ a, a.moves = false → run[i].2 a = v a := by
  have walk : ∀ (run : List (Place × Env)), k.Goes run → ∀ (u : Place) (e : Env), run.head? = some (u, e) →
      Run g u e → ∀ (i : Nat) (h : i < run.length),
        Run g run[i].1 run[i].2 ∧ ∀ a, a.moves = false → run[i].2 a = e a := by
    intro run goes
    induction goes with
    | last p =>
      intro u e head here i h
      simp only [List.head?_cons, Option.some.injEq] at head
      have : i = 0 := by simpa using h
      subst this head
      exact ⟨here, fun _ _ => rfl⟩
    | @cons u w v v' rest step _ ih =>
      intro u0 e head here i h
      simp only [List.head?_cons, Option.some.injEq, Prod.mk.injEq] at head
      obtain ⟨rfl, rfl⟩ := head
      cases i with
      | zero => exact ⟨here, fun _ _ => rfl⟩
      | succ i =>
        have on : Run g w v' := by
          refine .step here step.way step.valid (fun a unchanged => ?_) step.said
          cases a with
          | rounds loop =>
            refine step.stays loop fun at_head => unchanged ?_
            subst at_head
            exact k.counted _ _ step.way
          | thread d => exact step.kept _ (fun _ => by simp) unchanged
          | block d => exact step.kept _ (fun _ => by simp) unchanged
          | launch q => exact step.kept _ (fun _ => by simp) unchanged
          | moving n => exact step.kept _ (fun _ => by simp) unchanged
          | rank => exact step.kept _ (fun _ => by simp) unchanged
          | common n => exact step.kept _ (fun _ => by simp) unchanged
        obtain ⟨reached, still⟩ := ih w v' rfl on i (by simpa using h)
        refine ⟨by simpa using reached, fun a moves => ?_⟩
        rw [List.getElem_cons_succ, still a moves]
        exact still_kept k step moves
  exact walk run thread.goes g.entry v thread.starts (.start v thread.valid) i h

/-! ## Peers -/

/-- Two threads' numbers agree on every atom that peers have the same, and they are peers. -/
def Agrees (v w : Env) : Prop := (∀ a, Atom.Same blocks k.shares k.head k.parted a → v a = w a) ∧ peers v w

omit [DecidableEq Place] in
/-- Along the steps of a run through the places of `seg`, all parted, to the next, `j`, no number that is still changes,
no loop whose head is not parted is gone round before the step into `j`, and from a first place that changes no number
that the threads of a block have the same, none of those changes. -/
theorem along {j : Place} {tail : List (Place × Env)} {vj : Env} (seg : List (Place × Env)) :
    ∀ (x : Place) (e : Env), k.Goes ((x, e) :: seg ++ (j, vj) :: tail) →
      (∀ p ∈ seg, k.parted p.1) → (∀ w n, k.shares n = true → g.way x w → ¬g.changes x w (.common n)) →
      ∃ z ez, Step g k.head k.inLoop z ez j vj ∧ (∀ a, a.moves = false → ez a = e a)
        ∧ (∀ loop, ¬k.parted (k.head loop) → ez (.rounds loop) = e (.rounds loop))
        ∧ (∀ n, k.shares n = true → ez (.common n) = e (.common n))
        ∧ (z = x ∨ ∃ p ∈ seg, p.1 = z) := by
  induction seg with
  | nil =>
    intro x e goes _ _
    cases goes with
    | cons step _ => exact ⟨x, e, step, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, Or.inl rfl⟩
  | cons p seg ih =>
    obtain ⟨y, ey⟩ := p
    intro x e goes all quiet
    cases goes with
    | cons step on =>
      have parted_y : k.parted y := all (y, ey) (List.mem_cons_self ..)
      obtain ⟨z, ez, last, still, rounds, commons, which⟩ :=
        ih y ey on (fun q hq => all q (List.mem_cons_of_mem _ hq))
          fun w n same way changed => (k.common y w n same way changed).1 parted_y
      refine ⟨z, ez, last, fun a moves => ?_, fun loop same => ?_, fun n same => ?_, Or.inr ?_⟩
      · rw [still a moves]
        exact still_kept k step moves
      · rw [rounds loop same]
        exact step.stays loop fun is => same (is ▸ parted_y)
      · rw [commons n same]
        exact step.kept _ (fun _ => by simp) (quiet y n same step.way)
      · rcases which with rfl | ⟨q, hq, is⟩
        · exact ⟨(z, ey), List.mem_cons_self .., rfl⟩
        · exact ⟨q, List.mem_cons_of_mem _ hq, is⟩

omit [DecidableEq Place] in
/-- A way from outside a loop stays outside it, but at its head. -/
theorem outside {loop : Nat} {j : Place} {tail : List (Place × Env)} (at_head : j = k.head loop)
    (seg : List (Place × Env)) : ∀ (x : Place) (e : Env), k.Goes ((x, e) :: seg ++ tail) → ¬k.inLoop loop x →
      (∀ p ∈ seg, p.1 ≠ j) → ∀ p ∈ seg, ¬k.inLoop loop p.1 := by
  induction seg with
  | nil => simp
  | cons q seg ih =>
    obtain ⟨y, ey⟩ := q
    intro x e goes out never p hp
    cases goes with
    | cons step on =>
      have out_y : ¬k.inLoop loop y := fun inside =>
        never (y, ey) (List.mem_cons_self ..) (at_head ▸ k.entered x y loop step.way inside out)
      rcases List.mem_cons.1 hp with rfl | later
      · exact out_y
      · exact ih y ey on out_y (fun q hq => never q (List.mem_cons_of_mem _ hq)) p later

/-- What a thread's numbers that the threads of its block have the same are where it comes to where the ways of a jump
that is not alike meet: those it had at the jump, but for the rounds of a loop that begins there, which is one more
where the jump is in the loop, and 0 where it is not. -/
theorem at_join {u j : Place} {v vj : Env} {seg tail : List (Place × Env)}
    (goes : k.Goes ((u, v) :: seg ++ (j, vj) :: tail)) (differ : ¬k.alike u) (meet : k.join u = some j)
    (first : ∀ p ∈ seg, p.1 ≠ j) :
    (∀ a, a.moves = false → vj a = v a) ∧ (∀ loop, ¬k.parted (k.head loop) →
      (j ≠ k.head loop → vj (.rounds loop) = v (.rounds loop))
      ∧ (j = k.head loop → k.inLoop loop u → vj (.rounds loop) = v (.rounds loop) + 1)
      ∧ (j = k.head loop → ¬k.inLoop loop u → vj (.rounds loop) = 0))
      ∧ (∀ n, k.shares n = true → vj (.common n) = v (.common n)) := by
  -- The places of the segment are in the jump's region.
  have region : ∀ p ∈ seg, Region g u (k.join u) p.1 := by
    intro p hp
    have path := Goes.path k goes
    simp only [List.cons_append, List.map_cons, List.map_append] at path
    refine region_of_path path p.1 ?_
    rw [List.takeWhile_append_of_pos]
    · exact List.mem_append_left _ (List.mem_map_of_mem hp)
    · intro q hq
      obtain ⟨p', hp', rfl⟩ := List.mem_map.1 hq
      rw [meet]
      simpa using fun is : j = p'.1 => first p' hp' is.symm
  have parted : ∀ p ∈ seg, k.parted p.1 := fun p hp => k.parts u p.1 differ (region p hp)
  obtain ⟨z, ez, last, still, rounds, commons, which⟩ :=
    along k seg u v goes parted fun w n same way changed => differ (k.common u w n same way changed).2.1
  refine ⟨fun a moves => ?_, fun loop same => ⟨fun other => ?_, fun at_head inside => ?_, fun at_head out => ?_⟩,
    fun n same => ?_⟩
  · rw [still_kept k last moves, still a moves]
  · rw [last.stays loop other, rounds loop same]
  · have inside_z : k.inLoop loop z := by
      rcases which with rfl | ⟨p, hp, rfl⟩
      · exact inside
      · refine Classical.byContradiction fun out => same ?_
        exact k.restarts u loop differ inside (at_head ▸ meet) ⟨p.1, region p hp, out⟩
    rw [last.round loop at_head inside_z, rounds loop same]
  · have out_z : ¬k.inLoop loop z := by
      rcases which with rfl | ⟨p, hp, rfl⟩
      · exact out
      · exact outside k at_head seg u v goes out first p hp
    exact last.into loop at_head out_z
  · have quiet : ¬g.changes z j (.common n) := fun changed => by
      obtain ⟨unparted, alike, _⟩ := k.common z j n same last.way changed
      rcases which with rfl | ⟨p, hp, rfl⟩
      · exact differ alike
      · exact unparted (parted p hp)
    rw [last.kept _ (fun _ => by simp) quiet, commons n same]

/-- A run that comes to `j` is what is before the first time, and from there on. -/
theorem split_at {j : Place} (run : List (Place × Env)) (comes : j ∈ run.map Prod.fst) :
    ∃ seg vj tail, run = seg ++ (j, vj) :: tail ∧ (∀ p ∈ seg, p.1 ≠ j)
      ∧ (run.map Prod.fst).dropWhile (fun q => some j != some q) = j :: tail.map Prod.fst := by
  induction run with
  | nil => simp at comes
  | cons p run ih =>
    obtain ⟨x, e⟩ := p
    by_cases here : x = j
    · subst here
      exact ⟨[], e, run, rfl, by simp, by simp⟩
    · have later : j ∈ run.map Prod.fst := by
        rcases List.mem_cons.1 comes with is | later
        · exact absurd is.symm here
        · exact later
      obtain ⟨seg, vj, tail, split, never, dropped⟩ := ih later
      refine ⟨(x, e) :: seg, vj, tail, by rw [split]; rfl, fun p hp => ?_, ?_⟩
      · rcases List.mem_cons.1 hp with rfl | rest
        · exact here
        · exact never p rest
      · rw [List.map_cons, List.dropWhile_cons_of_pos (by simpa using fun is : j = x => here is.symm)]
        exact dropped

/-- Of two runs of threads of one block, from one place where they agree on the numbers that the threads of a block have
the same, one passes after it the barriers that the other does, in turn, and maybe more. Where the second run ends, it
is the one that may pass more. -/
theorem ahead (a b : List (Place × Env)) (u : Place) (v w : Env) (first : k.Goes ((u, v) :: a))
    (second : k.Goes ((u, w) :: b)) (agree : k.Agrees v w) :
    (k.passed (a.map Prod.fst) <+: k.passed (b.map Prod.fst) ∨ k.passed (b.map Prod.fst) <+: k.passed (a.map Prod.fst))
    ∧ (Ends g (u :: b.map Prod.fst) → k.passed (a.map Prod.fst) <+: k.passed (b.map Prod.fst)) := by
  induction h : a.length using Nat.strongRecOn generalizing a b u v w with
  | ind n ih =>
    subst h
    -- A run that has got no further than `u` has passed nothing since.
    cases a with
    | nil => exact ⟨Or.inl List.nil_prefix, fun _ => List.nil_prefix⟩
    | cons p a =>
      obtain ⟨x, vx⟩ := p
      cases b with
      | nil =>
        refine ⟨Or.inr List.nil_prefix, fun stop => ?_⟩
        cases first with
        | cons step _ => exact absurd step.way (stop.last u rfl _)
      | cons p' b =>
        obtain ⟨y, wy⟩ := p'
        by_cases alike : k.alike u
        · cases first with
          | cons one on =>
            cases second with
            | cons other on' =>
              have way : x = y := k.same_way u alike _ _ _ _ _ _ one other agree.1 agree.2
              subst way
              have next : k.Agrees vx wy := by
                refine ⟨fun a same => ?_, k.still _ _ _ _ (fun _ moves => still_kept k one moves)
                  (fun _ moves => still_kept k other moves) agree.2⟩
                cases a with
                | block d => rw [still_kept k one rfl, still_kept k other rfl]; exact agree.1 _ same
                | rank => rw [still_kept k one rfl, still_kept k other rfl]; exact agree.1 _ same
                | launch q => rw [still_kept k one rfl, still_kept k other rfl]; exact agree.1 _ same
                | thread d => exact absurd same id
                | moving n => exact absurd same id
                | common n =>
                  by_cases changed : g.changes u x (.common n)
                  · exact (k.common u x n same one.way changed).2.2 v vx w wy one other agree.1 agree.2
                  · rw [one.kept _ (fun _ => by simp) changed, other.kept _ (fun _ => by simp) changed]
                    exact agree.1 _ same
                | rounds loop =>
                  have had := agree.1 (.rounds loop) same
                  by_cases at_head : x = k.head loop
                  · by_cases inside : k.inLoop loop u
                    · rw [one.round loop at_head inside, other.round loop at_head inside, had]
                    · rw [one.into loop at_head inside, other.into loop at_head inside]
                  · rw [one.stays loop at_head, other.stays loop at_head, had]
              have later := ih a.length (by simp) a b x vx wy on on' next rfl
              exact ⟨later.1.imp k.passed_cons k.passed_cons,
                fun stop => k.passed_cons (later.2 (Ends.suffix stop (List.suffix_cons u _)))⟩
        · have path := Goes.path k first
          have path' := Goes.path k second
          simp only [List.map_cons (a := (u, v))] at path
          simp only [List.map_cons (a := (u, w))] at path'
          cases join : k.join u with
          | none =>
            have nothing := k.passed_none path alike (by simp [join])
            rw [nothing]
            exact ⟨Or.inl List.nil_prefix, fun _ => List.nil_prefix⟩
          | some j =>
            by_cases comes : j ∈ ((x, vx) :: a).map Prod.fst
            case neg =>
              have nothing := k.passed_none path alike fun q hq is => comes (by
                rw [join] at is
                exact Option.some.inj is ▸ hq)
              rw [nothing]
              exact ⟨Or.inl List.nil_prefix, fun _ => List.nil_prefix⟩
            by_cases comes' : j ∈ ((y, wy) :: b).map Prod.fst
            case neg =>
              have nothing := k.passed_none path' alike fun q hq is => comes' (by
                rw [join] at is
                exact Option.some.inj is ▸ hq)
              rw [nothing]
              exact ⟨Or.inr List.nil_prefix, fun stop => absurd (k.meets u j _ alike join stop) comes'⟩
            -- Both have come to where the ways meet, with numbers that agree, and go on from there.
            have joined := k.passed_from_join path alike
            have joined' := k.passed_from_join path' alike
            obtain ⟨seg, vj, tail, split, never, dropped⟩ := split_at ((x, vx) :: a) comes
            obtain ⟨seg', wj, tail', split', never', dropped'⟩ := split_at ((y, wy) :: b) comes'
            rw [join, dropped] at joined
            rw [join, dropped'] at joined'
            rw [split] at first
            rw [split'] at second
            have one := at_join k (u := u) (v := v) first alike join never
            have other := at_join k (u := u) (v := w) second alike join never'
            have next : k.Agrees vj wj := by
              refine ⟨fun a same => ?_, k.still _ _ _ _ one.1 other.1 agree.2⟩
              cases a with
              | block d => rw [one.1 _ rfl, other.1 _ rfl]; exact agree.1 _ same
              | rank => rw [one.1 _ rfl, other.1 _ rfl]; exact agree.1 _ same
              | launch q => rw [one.1 _ rfl, other.1 _ rfl]; exact agree.1 _ same
              | thread d => exact absurd same id
              | moving n => exact absurd same id
              | common n => rw [one.2.2 n same, other.2.2 n same]; exact agree.1 _ same
              | rounds loop =>
                have had := agree.1 (.rounds loop) same
                obtain ⟨away, round, into⟩ := one.2.1 loop same
                obtain ⟨away', round', into'⟩ := other.2.1 loop same
                by_cases at_head : j = k.head loop
                · by_cases inside : k.inLoop loop u
                  · rw [round at_head inside, round' at_head inside, had]
                  · rw [into at_head inside, into' at_head inside]
                · rw [away at_head, away' at_head, had]
            have shorter : tail.length < ((x, vx) :: a).length := by
              rw [split]
              simp only [List.length_append, List.length_cons]
              omega
            have goes : k.Goes ((j, vj) :: tail) :=
              Goes.suffix k first ((List.suffix_append seg _).trans (List.suffix_cons _ _)) (by simp)
            have goes' : k.Goes ((j, wj) :: tail') :=
              Goes.suffix k second ((List.suffix_append seg' _).trans (List.suffix_cons _ _)) (by simp)
            have later' : (j :: tail'.map Prod.fst) <:+ (u :: ((y, wy) :: b).map Prod.fst) :=
              (dropped' ▸ List.dropWhile_suffix _).trans (List.suffix_cons u _)
            have later := ih tail.length shorter tail tail' j vj wj goes goes' next rfl
            rw [joined, joined']
            exact ⟨later.1.imp k.passed_cons k.passed_cons,
              fun stop => k.passed_cons (later.2 (Ends.suffix stop later'))⟩

omit [DecidableEq Place] in
/-- Two peers start with the numbers the threads of a block have the same. -/
theorem starts_agree {v w : Env} {a b : List (Place × Env)} (first : k.Thread v a) (second : k.Thread w b)
    (peer : peers v w) : k.Agrees v w := by
  refine ⟨fun atom same => ?_, peer⟩
  have kin := k.kin v w peer
  cases atom with
  | block d => exact (kin.2 same) _ (by simp) rfl
  | rank => exact (kin.2 same) _ (by simp) rfl
  | launch q => exact kin.1 q
  | rounds loop => rw [first.fresh, second.fresh]
  | common n => rw [first.clean, second.clean]
  | thread d => exact absurd same id
  | moving n => exact absurd same id

/-- Of two peers, wherever each has got, one has passed the barriers that the other has, in turn, and maybe more. Where
the second has ended, it is the one that may have passed more. -/
theorem in_turn {v w : Env} {a b : List (Place × Env)} (first : k.Thread v a) (second : k.Thread w b)
    (block : peers v w) :
    (k.passed (a.map Prod.fst) <+: k.passed (b.map Prod.fst) ∨ k.passed (b.map Prod.fst) <+: k.passed (a.map Prod.fst))
    ∧ (Ends g (b.map Prod.fst) → k.passed (a.map Prod.fst) <+: k.passed (b.map Prod.fst)) := by
  have agree := starts_agree k first second block
  have head : ∀ {v : Env} {a : List (Place × Env)}, k.Thread v a → ∃ rest, a = (g.entry, v) :: rest := by
    intro v a thread
    cases a with
    | nil => exact absurd thread.starts (by simp)
    | cons p rest => exact ⟨rest, by rw [Option.some.inj (thread.starts)]⟩
  obtain ⟨a', rfl⟩ := head first
  obtain ⟨b', rfl⟩ := head second
  have rest := k.ahead a' b' g.entry v w first.goes second.goes agree
  exact ⟨rest.1.imp k.passed_cons k.passed_cons, fun stop => k.passed_cons (rest.2 stop)⟩

/-- GUIDE.md, "Every thread of a block reaches each barrier, and as often." Two peers that end pass the same barriers,
in turn. -/
theorem same_barriers {v w : Env} {a b : List (Place × Env)} (first : k.Thread v a) (second : k.Thread w b)
    (block : peers v w) (stop : Ends g (a.map Prod.fst)) (stop' : Ends g (b.map Prod.fst)) :
    k.passed (a.map Prod.fst) = k.passed (b.map Prod.fst) := by
  have one := (k.in_turn first second block).2 stop'
  have other := (k.in_turn second first (k.symm v w block)).2 stop
  exact one.eq_of_length (Nat.le_antisymm one.length_le other.length_le)

/-! ## Phases -/

/-- The places a thread may be at after the barrier `after`, or after the top where it is none, with no barrier passed
between: the accesses `races` compares are those of one such set. -/
inductive Since : Option Place → Place → Prop where
  | top : Since none g.entry
  | passed {b w : Place} (barrier : k.wait b = true) (way : g.way b w) : Since (some b) w
  | on {o : Option Place} {u w : Place} (before : Since o u) (no : k.wait u = false) (way : g.way u w) : Since o w

omit [DecidableEq Place] in
/-- Each place of a run is since the last barrier the run passed before it. -/
theorem since_last (run : List Place) (path : Path g run) (o : Option Place)
    (start : ∀ h, run.head? = some h → k.Since o h) (i : Nat) (h : i < run.length) :
    k.Since ((k.passed (run.take i)).getLast?.or o) run[i] := by
  induction i generalizing run o with
  | zero =>
    cases run with
    | nil => simp at h
    | cons p rest => simpa [passed] using start p rfl
  | succ i ih =>
    cases path with
    | nil => simp at h
    | last => simp at h
    | @cons p q rest way on =>
      have here := start p rfl
      have next : ∀ x, (q :: rest).head? = some x → k.Since (if k.wait p then some p else o) x := by
        intro x hx
        simp only [List.head?_cons, Option.some.injEq] at hx
        subst hx
        split
        · rename_i barrier
          exact .passed barrier way
        · rename_i no
          exact .on here (by simpa using no) way
      have := ih (q :: rest) on _ next (by simpa using h)
      simp only [List.take_succ_cons, List.getElem_cons_succ, passed, List.filter_cons] at this ⊢
      cases barrier : k.wait p
      · simpa only [barrier, Bool.false_eq_true, ↓reduceIte] using this
      · simp only [barrier, ↓reduceIte] at this ⊢
        rw [List.getLast?_cons]
        cases last : ((q :: rest).take i |>.filter k.wait).getLast? <;> simpa [last] using this

/-- Two peers that have passed as many barriers, at places `i` and `j` of their runs, are since one barrier: the one
that opened the phase both are in. -/
theorem same_phase {v w : Env} {a b : List (Place × Env)} (first : k.Thread v a) (second : k.Thread w b)
    (block : peers v w) (i j : Nat) (hi : i < a.length) (hj : j < b.length)
    (phase : (k.passed ((a.map Prod.fst).take i)).length = (k.passed ((b.map Prod.fst).take j)).length) :
    ∃ o, k.Since o a[i].1 ∧ k.Since o b[j].1 := by
  have prefixOf : ∀ (run : List Place) (n : Nat), k.passed (run.take n) <+: k.passed run := fun run n =>
    (List.take_prefix n run).filter _
  have one := prefixOf (a.map Prod.fst) i
  have other := prefixOf (b.map Prod.fst) j
  have same : k.passed ((a.map Prod.fst).take i) = k.passed ((b.map Prod.fst).take j) := by
    rcases (k.in_turn first second block).1 with behind | behind
    · rw [List.prefix_iff_eq_take.1 (one.trans behind), List.prefix_iff_eq_take.1 other, phase]
    · rw [List.prefix_iff_eq_take.1 one, List.prefix_iff_eq_take.1 (other.trans behind), phase]
  have top : ∀ {v : Env} {run : List (Place × Env)}, k.Thread v run →
      ∀ h, (run.map Prod.fst).head? = some h → k.Since none h := by
    intro v run thread h hh
    rw [List.head?_map, thread.starts] at hh
    cases hh
    exact .top
  have left := k.since_last _ (Goes.path k first.goes) none (top first) i (by simpa using hi)
  have right := k.since_last _ (Goes.path k second.goes) none (top second) j (by simpa using hj)
  rw [← same] at right
  rw [List.getElem_map] at left right
  exact ⟨_, left, right⟩

end Barriers

/-- What kernite proves of the accesses of shared memory of a kernel with `k`'s barriers: `Proof::shared` and
`races`. -/
structure SharedProved {g : Flow Place} (k : Barriers g) where
  /-- The access of shared memory at a place, if there is one. -/
  reach : Place → Option Reach
  facts : Place → List Poly
  given : Facts g facts
  /-- GUIDE.md: "the threads under `setp.lt.u32(low, t, half); if low` are those below `half`": `Proof::threads` takes
  the least and the most index along each axis of an access from a compare's fact, and else from 0 on. -/
  narrowed : ∀ x a, reach x = some a → ∀ d : Fin 3,
    (a.least.get d = 0
      ∨ ∃ f ∈ facts x, ∃ c m : Int, (∀ v, v.Valid → eval v f ≤ c + m * v (.thread d)) ∧ 0 < m ∧
        a.least.get d = -(c / m))
    ∧ (a.most.get d = none
      ∨ ∃ f ∈ facts x, ∃ c m : Int, (∀ v, v.Valid → eval v f ≤ c + m * v (.thread d)) ∧ m < 0 ∧
        a.most.get d = some (c / -m))
  /-- What a launch holds, of numbers of the launch's alone. -/
  holds : Poly → Prop
  launched : ∀ p, holds p → ∀ v w : Env, (∀ a, a.moves = false → v a = w a) → eval v p = eval w p
  /-- GUIDE.md: "In one phase, no two threads of a block may reach one byte of shared memory, one writing", but two
  atomics of one size: "A safe kernel's atomics". -/
  race_free : ∀ o x y a b, k.Since o x → k.Since o y → reach x = some a → reach y = some b →
    a.write = true ∨ b.write = true → ¬(a.atomic = true ∧ b.atomic = true ∧ a.bytes = b.bytes) → Apart holds a b

variable {g : Flow Place} {k : Barriers g}

omit [DecidableEq Place] in
theorem SharedProved.of [DecidableEq Place] (proved : SharedProved k) {x : Place} {a : Reach} {v : Env}
    (at_ : proved.reach x = some a) (run : Run g x v) : a.Of v := by
  obtain ⟨valid, held⟩ := facts_hold proved.given run
  refine ⟨fun d => ?_, fun d bound is => ?_⟩
  · obtain ⟨least, _⟩ := proved.narrowed x a at_ d
    rcases least with zero | ⟨f, hf, c, m, eq, above, is⟩
    · rw [zero]
      exact valid.nonneg _
    · rw [is]
      exact thread_least (eq v valid) (held f hf) above
  · obtain ⟨_, most⟩ := proved.narrowed x a at_ d
    rcases most with none | ⟨f, hf, c, m, eq, below, same⟩
    · rw [none] at is
      cases is
    · rw [same] at is
      cases is
      exact thread_most (eq v valid) (held f hf) below

/-- Two threads of a block, at places `i` and `j` of their runs between the same barriers, reach no byte of a variable
of shared memory both, where one of them writes, but by two atomics of one size: whether they end or not, as a race
needs no end. A block's threads that have passed other numbers of barriers are ordered by one: that is the barrier's
doing. The launch holds what the proof asks of it, as the launcher checks. -/
theorem shared_race_free (proved : SharedProved k) {v w : Env} {run run' : List (Place × Env)}
    (first : k.Thread v run) (second : k.Thread w run') (block : SameBlock v w)
    (launch : ∀ p, proved.holds p → 0 ≤ eval v p) (others : ∃ d, v (.thread d) ≠ w (.thread d))
    (i j : Nat) (hi : i < run.length) (hj : j < run'.length)
    (phase : (k.passed ((run.map Prod.fst).take i)).length = (k.passed ((run'.map Prod.fst).take j)).length)
    {a b : Reach} (x : proved.reach run[i].1 = some a) (y : proved.reach run'[j].1 = some b)
    (writes : a.write = true ∨ b.write = true) (same : a.array = b.array) :
    (a.address run[i].2 + a.bytes ≤ b.address run'[j].2 ∨ b.address run'[j].2 + b.bytes ≤ a.address run[i].2)
      ∨ (a.atomic = true ∧ b.atomic = true ∧ a.bytes = b.bytes) := by
  by_cases strong : a.atomic = true ∧ b.atomic = true ∧ a.bytes = b.bytes
  · exact Or.inr strong
  refine Or.inl ?_
  obtain ⟨o, since, since'⟩ := Barriers.same_phase k first second block i j hi hj phase
  obtain ⟨at_x, still⟩ := Barriers.Thread.at_ k first i hi
  obtain ⟨at_y, still'⟩ := Barriers.Thread.at_ k second j hj
  have valid := (facts_hold proved.given at_x).1
  have valid' := (facts_hold proved.given at_y).1
  have block' : SameBlock run[i].2 run'[j].2 := fun atom not moves => by
    rw [still atom moves, still' atom moves]
    exact block atom not moves
  have others' : ∃ d, run[i].2 (.thread d) ≠ run'[j].2 (.thread d) := by
    obtain ⟨d, differ⟩ := others
    exact ⟨d, by rw [still (.thread d) rfl, still' (.thread d) rfl]; exact differ⟩
  have launch' : ∀ p, proved.holds p → 0 ≤ eval run[i].2 p := fun p holds => by
    rw [proved.launched p holds _ v still]
    exact launch p holds
  exact shared_apart (proved.race_free o _ _ a b since since' x y writes strong) valid valid' block' launch'
    (proved.of x at_x) (proved.of y at_y) others' same

end Kernite
