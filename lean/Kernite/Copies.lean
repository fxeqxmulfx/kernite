/-
Copies of global memory to shared memory, `cp.async`, and of shared memory to global memory in bulk, `cp.async.bulk`
(`pending` of `crates/compile/src/cfg.rs` and `copies_meet` of `crates/compile/src/proof.rs`): GUIDE.md, "A safe
kernel's copies" and "A safe kernel's bulk stores". PTX's copy writes its bytes at some time from when its thread
starts it until the thread waits for it: `cp.async.commit_group` puts the copies the thread started since the last into
a group, `cp.async.wait_group n` waits for each group but the last `n`, and `cp.async.wait_all` commits and waits for
all. A copy in bulk reads its bytes of shared memory so, with groups of their own: `cp.async.bulk.commit_group` and
`cp.async.bulk.wait_group n`, or `.read`, which waits for the reads alone. So a copy reaches its shared memory at one of
the places of its thread's run where it is in flight, as the groups of its kind say: that is the model of when. A commit
or a wait under a guard counts for nothing: one that runs leaves no more in flight than one that is counted for
nothing, as it only gives each copy more groups after its own, or waits for some.

What is proved: on a thread's way from the entry, each copy it has in flight was started at a place before, and is
among those kernite says may be in flight at the place the thread is at, with no more groups after its own
(`flight_pending`); a thread that ends has none in flight (`flight_done`); two threads of a block, one with a copy in
flight and the other with an access, or a copy in flight, between the same barriers, one of them writing, reach no byte
both (`copy_race_free`, `copies_race_free`); and a thread's own access reaches no byte that its copy in flight does,
where one of them writes (`own_race_free`).
-/
import Kernite.Phases
import Kernite.Check

namespace Kernite
open Poly Check

variable {Place : Type}

/-- What each place does of copies: starts one, commits those its thread started since the last to a group, and waits
for each group but the last `n`; `cp.async.wait_all` is a commit and a wait for all. A copy in bulk, `cp.async.bulk`,
is of groups of their own, which `cp.async.bulk.commit_group` commits and `cp.async.bulk.wait_group` waits for. -/
structure Copying (Place : Type) where
  copy : Place → Bool
  commit : Place → Bool
  wait : Place → Option Nat
  /-- Whether the copy at a place is in bulk. -/
  bulk : Place → Bool := fun _ => false
  /-- The commits and the waits of the groups of copies in bulk. -/
  bulkCommit : Place → Bool := fun _ => false
  bulkWait : Place → Option Nat := fun _ => none

namespace Copying

variable (k : Copying Place)

/-- Whether `u` commits the copy at `c` to a group, of its kind. -/
def commits (c u : Place) : Bool := if k.bulk c then k.bulkCommit u else k.commit u

/-- The groups but the last that `u` waits for, of the kind of the copy at `c`. -/
def waits (c u : Place) : Option Nat := if k.bulk c then k.bulkWait u else k.wait u

/-- The groups after its own that the copy at `c` has once its thread passes `u`, of `a` before. -/
def bump (c u : Place) (a : Int) : Int := if k.commits c u then a + 1 else a

/-- Whether the copy at `c`, of `a` groups after its own, is still in flight once its thread passes `u`. -/
def keeps (c u : Place) (a : Int) : Bool :=
  match k.waits c u with
  | some n => decide (a < n)
  | none => true

/-- The copies in flight once a thread passes `u`, of those `s` in flight before it, each at the place `at_` says
with the groups after its own: and the one it starts at `u`, `new`, in none yet. -/
def step {β : Type} (at_ : β → Place) (u : Place) (new : β) (s : List (β × Int)) : List (β × Int) :=
  ((if k.copy u then [(new, -1)] else []) ++ s).filterMap fun (x : β × Int) =>
    if k.keeps (at_ x.1) u (k.bump (at_ x.1) u x.2) then some (x.1, k.bump (at_ x.1) u x.2) else none

theorem mem_step {β : Type} {at_ : β → Place} {u : Place} {new : β} {s : List (β × Int)} {x : β} {a : Int}
    (h : (x, a) ∈ k.step at_ u new s) : ∃ a₀, ((x, a₀) ∈ s ∨ (k.copy u = true ∧ x = new ∧ a₀ = -1)) ∧
      a = k.bump (at_ x) u a₀ ∧ k.keeps (at_ x) u (k.bump (at_ x) u a₀) = true := by
  simp only [step, List.mem_filterMap, List.mem_append] at h
  obtain ⟨⟨y, a₀⟩, mem, eq⟩ := h
  split at eq
  · rename_i keeps
    simp only [Option.some.injEq, Prod.mk.injEq] at eq
    obtain ⟨rfl, rfl⟩ := eq
    refine ⟨a₀, ?_, rfl, keeps⟩
    rcases mem with new' | old
    · split at new'
      · rename_i copies
        simp only [List.mem_singleton, Prod.mk.injEq] at new'
        exact Or.inr ⟨copies, new'.1, new'.2⟩
      · simp at new'
    · exact Or.inl old
  · cases eq

theorem bump_le {c u : Place} {a b : Int} (le : a ≤ b) : k.bump c u a ≤ k.bump c u b := by
  unfold bump
  split <;> omega

theorem keeps_of_le {c u : Place} {a b : Int} (le : a ≤ b) (keeps : k.keeps c u b = true) :
    k.keeps c u a = true := by
  unfold Copying.keeps at *
  split at keeps
  · simp only [decide_eq_true_eq] at keeps ⊢
    omega
  · simp

theorem mem_step_of {β : Type} {at_ : β → Place} {u : Place} {new : β} {s : List (β × Int)} {x : β} {a : Int}
    (from_ : (x, a) ∈ s ∨ (k.copy u = true ∧ x = new ∧ a = -1))
    (keeps : k.keeps (at_ x) u (k.bump (at_ x) u a) = true) : (x, k.bump (at_ x) u a) ∈ k.step at_ u new s := by
  simp only [step, List.mem_filterMap, List.mem_append]
  refine ⟨(x, a), ?_, by simp only [keeps, ↓reduceIte]⟩
  rcases from_ with old | ⟨copies, rfl, rfl⟩
  · exact Or.inr old
  · exact Or.inl (by simp [copies])

/-- The copies a thread has in flight before item `i` of its run, as the groups say: each by the item of the run it was
started at and its place, with the groups after its own. -/
def flight (run : List Place) : Nat → List ((Nat × Place) × Int)
  | 0 => []
  | i + 1 =>
    match run[i]? with
    | some u => k.step Prod.snd u (i, u) (flight run i)
    | none => flight run i

end Copying

/-- What kernite proves of the copies of a kernel: `pending` of `crates/compile/src/cfg.rs`, the copies that may be in
flight at each place, each with the fewest groups after its own that a way to it may have, `-1` where it is in none
yet. -/
structure Copies (g : Flow Place) extends Copying Place where
  pending : Place → List (Place × Int)
  /-- A way on keeps each copy in flight that the place it is from does, with as many groups after its own or fewer. -/
  closed : ∀ u w, g.way u w → ∀ c a, (c, a) ∈ toCopying.step id u u (pending u) → ∃ b ≤ a, (c, b) ∈ pending w
  /-- GUIDE.md: "a thread ends with no copy in flight". -/
  ends : ∀ u, (∀ w, ¬g.way u w) → pending u = [] ∧ copy u = false

theorem Path.way_at {g : Flow Place} {run : List Place} (path : Path g run) (i : Nat) (h : i + 1 < run.length) :
    g.way (run[i]'(by omega)) run[i + 1] := by
  induction path generalizing i with
  | nil => simp at h
  | last p => simp at h
  | @cons p q rest way on ih =>
    cases i with
    | zero => simpa using way
    | succ i =>
      simp only [List.getElem_cons_succ]
      exact ih i (by simp only [List.length_cons] at h ⊢; omega)

variable {g : Flow Place} (k : Copies g)

/-- Each copy a thread has in flight on its way through the flow, as the groups say, was started at a place before,
and is among those kernite says may be in flight at the place the thread is at, with no more groups after its own. -/
theorem Copies.flight_pending {run : List Place} (path : Path g run) :
    ∀ (i : Nat) (h : i < run.length), ∀ j c a, ((j, c), a) ∈ k.flight run i →
      j < i ∧ run[j]? = some c ∧ ∃ b ≤ a, (c, b) ∈ k.pending run[i] := by
  intro i
  induction i with
  | zero => intro _ j c a mem; simp [Copying.flight] at mem
  | succ i ih =>
    intro h j c a mem
    have hi : i < run.length := by omega
    have way := Path.way_at path i h
    simp only [Copying.flight, List.getElem?_eq_getElem hi] at mem
    obtain ⟨a₀, from_, rfl, keeps⟩ := k.toCopying.mem_step mem
    rcases from_ with old | ⟨copies, eq, rfl⟩
    · obtain ⟨before, at_, b, le, held⟩ := ih hi j c a₀ old
      obtain ⟨b', le', held'⟩ := k.closed _ _ way c (k.toCopying.bump c run[i] b)
        (k.toCopying.mem_step_of (Or.inl held) (k.toCopying.keeps_of_le (k.toCopying.bump_le le) keeps))
      exact ⟨by omega, at_, b', Int.le_trans le' (k.toCopying.bump_le le), held'⟩
    · simp only [Prod.mk.injEq] at eq
      obtain ⟨hj, hc⟩ := eq
      subst hj hc
      obtain ⟨b', le', held'⟩ := k.closed _ _ way run[j] (k.toCopying.bump run[j] run[j] (-1))
        (k.toCopying.mem_step_of (Or.inr ⟨copies, rfl, rfl⟩) keeps)
      exact ⟨by omega, List.getElem?_eq_getElem hi, b', le', held'⟩

/-- A thread whose run ends has waited for each copy it started. -/
theorem Copies.flight_done {run : List Place} (ends : Ends g run) : k.flight run run.length = [] := by
  cases h : run.length with
  | zero => rfl
  | succ m =>
    have hm : m < run.length := by omega
    have last : run.getLast? = some run[m] := by
      rw [List.getLast?_eq_getElem?]
      simp [h]
    have none := k.ends run[m] (ends.last run[m] last)
    have empty : k.flight run m = [] := by
      refine List.eq_nil_iff_forall_not_mem.2 fun ⟨⟨j, c⟩, a⟩ mem => ?_
      obtain ⟨_, _, b, _, held⟩ := k.flight_pending ends.path m hm j c a mem
      rw [none.1] at held
      cases held
    simp only [Copying.flight, List.getElem?_eq_getElem hm, empty, Copying.step, none.2]
    rfl

/-! ## A thread's own copies -/

/-- No atom of `p` is one that a loop moves. -/
def stillAtoms (p : Poly) : Bool := p.all fun m => m.atoms.all fun x => !x.moves

/-- `own_apart`: whether one thread's `a` and `b` reach apart wherever it makes each: of two variables, or at addresses
a constant apart that no loop moves, its index alike in both. -/
def ownApart (a b : Reach) : Bool :=
  a.array != b.array ||
    (a.steps == b.steps && stillAtoms a.shift && stillAtoms b.shift &&
      (norm (sub a.shift b.shift)).all (fun m => m.atoms.isEmpty) &&
      (decide (b.bytes ≤ eval (fun _ => 0) (sub a.shift b.shift)) ||
        decide (eval (fun _ => 0) (sub a.shift b.shift) + a.bytes ≤ 0)))

theorem eval_norm (v : Env) (p : Poly) : eval v (norm p) = eval v p := by
  simp only [norm, eval_nonzero, eval_collect]

/-- Where `ownApart` says so, a thread's two accesses, as `v` and `w` have its numbers where it makes each, which agree
but for what a loop moves, reach apart. -/
theorem ownApart_sound {a b : Reach} {v w : Env} (apart : ownApart a b = true)
    (same : ∀ x, x.moves = false → v x = w x) :
    a.array ≠ b.array ∨ a.address v + a.bytes ≤ b.address w ∨ b.address w + b.bytes ≤ a.address v := by
  unfold ownApart at apart
  by_cases arrays : a.array = b.array
  · simp only [arrays, bne_self_eq_false, Bool.false_or, Bool.and_eq_true, beq_iff_eq, Bool.or_eq_true,
      decide_eq_true_eq] at apart
    obtain ⟨⟨⟨⟨steps, still_a⟩, still_b⟩, constant⟩, far⟩ := apart
    refine Or.inr ?_
    have kept : ∀ p, stillAtoms p = true → eval v p = eval w p := fun p still =>
      eval_congr p fun m hm x hx => same x (by
        have := List.all_eq_true.1 (List.all_eq_true.1 still m hm) x hx
        simpa using this)
    have flat : ∀ u, eval u (sub a.shift b.shift) = eval (fun _ => 0) (sub a.shift b.shift) := fun u => by
      rw [← eval_norm u, ← eval_norm (fun _ => 0)]
      exact eval_congr _ fun m hm x hx => by
        have := List.all_eq_true.1 constant m hm
        simp only [List.isEmpty_iff] at this
        rw [this] at hx
        cases hx
    have threads : index a.steps v = index b.steps w := by
      rw [steps]
      simp only [index, same (.thread 0) rfl, same (.thread 1) rfl, same (.thread 2) rfl]
    have apart_by : a.address v - b.address w = eval (fun _ => 0) (sub a.shift b.shift) := by
      rw [← flat w, eval_sub, Reach.address, Reach.address, kept _ still_a, threads]
      omega
    omega
  · exact Or.inl arrays

/-! ## Races with copies in flight -/

/-- What kernite proves of the copies of a kernel with the barriers `k` and the accesses of shared memory `proved`:
`copies_meet`. -/
structure CopiesProved [DecidableEq Place] {k : Barriers g} (proved : SharedProved k) extends Copies g where
  /-- Each copy's place has its access of shared memory, which the copy writes, or reads where it is a copy in bulk
  to global memory. -/
  copied : ∀ c, copy c = true → ∃ r, proved.reach c = some r
  /-- GUIDE.md: "Until then no thread reaches its bytes": no other thread of its block between the barriers that a copy
  may be in flight between, but by a copy of its own, which reaches in flight, where one of them writes. -/
  flight_free : ∀ o c a x y r s, (c, a) ∈ pending x → k.Since o x → k.Since o y → copy y = false →
    proved.reach c = some r → proved.reach y = some s → (r.write || s.write) = true → Apart proved.holds r s
  /-- And no copy of its in flight in one of those phases. -/
  flights_free : ∀ o c a c' a' x y r s, (c, a) ∈ pending x → (c', a') ∈ pending y → k.Since o x → k.Since o y →
    proved.reach c = some r → proved.reach c' = some s → (r.write || s.write) = true → Apart proved.holds r s
  /-- And its own thread reaches no byte of a copy in flight, where one of them writes: one in another variable, or
  at an address a constant apart that no loop moves, or by their ranges over the threads of a block. -/
  own : ∀ c a y r s, (c, a) ∈ pending y → proved.reach c = some r → proved.reach y = some s →
    (r.write || s.write) = true → ownApart r s = true ∨ (r.Still ∧ s.Still ∧ Ranges proved.holds r s)

variable [DecidableEq Place] {b : Barriers g} {proved : SharedProved b}

omit [DecidableEq Place] in
theorem flight_at {v : Env} {run : List (Place × Env)} (thread : b.Thread v run) (k : Copies g) {t : Nat}
    (ht : t < run.length) {j : Nat} {c : Place} {a : Int} (flies : ((j, c), a) ∈ k.flight (run.map Prod.fst) t) :
    ∃ hj : j < run.length, run[j].1 = c ∧ ∃ a', (c, a') ∈ k.pending run[t].1 := by
  obtain ⟨before, at_, a', _, held⟩ :=
    k.flight_pending (Barriers.Goes.path b thread.goes) t (by simpa using ht) j c a flies
  have hj : j < run.length := by omega
  refine ⟨hj, ?_, a', by simpa using held⟩
  simpa [List.getElem?_eq_getElem hj] using at_

/-- Two threads of a block, one with a copy in flight at place `t` of its run, as the groups say, and the other at
place `i` of its run between the same barriers, where it makes an access, one of them writing, reach no byte both:
the copy's address is as its thread's numbers were where it started it. What a copy reaches of shared memory is in
flight. -/
theorem copy_race_free (cp : CopiesProved proved) {v w : Env} {run run' : List (Place × Env)}
    (first : b.Thread v run) (second : b.Thread w run') (block : SameBlock v w)
    (launch : ∀ p, proved.holds p → 0 ≤ eval v p) (others : ∃ d, v (.thread d) ≠ w (.thread d))
    (t i : Nat) (ht : t < run.length) (hi : i < run'.length)
    (phase : (b.passed ((run.map Prod.fst).take t)).length = (b.passed ((run'.map Prod.fst).take i)).length)
    {j : Nat} {c : Place} {a : Int} (flies : ((j, c), a) ∈ cp.flight (run.map Prod.fst) t)
    (access : cp.copy run'[i].1 = false)
    {r s : Reach} (x : proved.reach c = some r) (y : proved.reach run'[i].1 = some s) (same : r.array = s.array)
    (writes : (r.write || s.write) = true) :
    ∃ hj : j < run.length,
      r.address run[j].2 + r.bytes ≤ s.address run'[i].2 ∨ s.address run'[i].2 + s.bytes ≤ r.address run[j].2 := by
  obtain ⟨hj, started, a', held⟩ := flight_at first cp.toCopies ht flies
  obtain ⟨o, since, since'⟩ := Barriers.same_phase b first second block t i ht hi phase
  obtain ⟨at_x, still⟩ := Barriers.Thread.at_ b first j hj
  obtain ⟨at_y, still'⟩ := Barriers.Thread.at_ b second i hi
  have valid := (facts_hold proved.given at_x).1
  have valid' := (facts_hold proved.given at_y).1
  have block' : SameBlock run[j].2 run'[i].2 := fun atom not moves => by
    rw [still atom moves, still' atom moves]
    exact block atom not moves
  have others' : ∃ d, run[j].2 (.thread d) ≠ run'[i].2 (.thread d) := by
    obtain ⟨d, differ⟩ := others
    exact ⟨d, by rw [still (.thread d) rfl, still' (.thread d) rfl]; exact differ⟩
  have launch' : ∀ p, proved.holds p → 0 ≤ eval run[j].2 p := fun p holds => by
    rw [proved.launched p holds _ v still]
    exact launch p holds
  have x' : proved.reach run[j].1 = some r := by rw [started]; exact x
  exact ⟨hj, shared_apart (cp.flight_free o _ a' _ _ r s held since since' access x y writes) valid valid' block'
    launch'
    (proved.of x' at_x) (proved.of y at_y) others' same⟩

/-- Two threads of a block, each with a copy in flight at places of their runs between the same barriers, as the
groups say, one of them writing, reach no byte both. -/
theorem copies_race_free (cp : CopiesProved proved) {v w : Env} {run run' : List (Place × Env)}
    (first : b.Thread v run) (second : b.Thread w run') (block : SameBlock v w)
    (launch : ∀ p, proved.holds p → 0 ≤ eval v p) (others : ∃ d, v (.thread d) ≠ w (.thread d))
    (t i : Nat) (ht : t < run.length) (hi : i < run'.length)
    (phase : (b.passed ((run.map Prod.fst).take t)).length = (b.passed ((run'.map Prod.fst).take i)).length)
    {j j' : Nat} {c c' : Place} {a a' : Int} (flies : ((j, c), a) ∈ cp.flight (run.map Prod.fst) t)
    (flies' : ((j', c'), a') ∈ cp.flight (run'.map Prod.fst) i)
    {r s : Reach} (x : proved.reach c = some r) (y : proved.reach c' = some s) (same : r.array = s.array)
    (writes : (r.write || s.write) = true) :
    ∃ hj : j < run.length, ∃ hj' : j' < run'.length,
      r.address run[j].2 + r.bytes ≤ s.address run'[j'].2 ∨ s.address run'[j'].2 + s.bytes ≤ r.address run[j].2 := by
  obtain ⟨hj, started, e, held⟩ := flight_at first cp.toCopies ht flies
  obtain ⟨hj', started', e', held'⟩ := flight_at second cp.toCopies hi flies'
  obtain ⟨o, since, since'⟩ := Barriers.same_phase b first second block t i ht hi phase
  obtain ⟨at_x, still⟩ := Barriers.Thread.at_ b first j hj
  obtain ⟨at_y, still'⟩ := Barriers.Thread.at_ b second j' hj'
  have valid := (facts_hold proved.given at_x).1
  have valid' := (facts_hold proved.given at_y).1
  have block' : SameBlock run[j].2 run'[j'].2 := fun atom not moves => by
    rw [still atom moves, still' atom moves]
    exact block atom not moves
  have others' : ∃ d, run[j].2 (.thread d) ≠ run'[j'].2 (.thread d) := by
    obtain ⟨d, differ⟩ := others
    exact ⟨d, by rw [still (.thread d) rfl, still' (.thread d) rfl]; exact differ⟩
  have launch' : ∀ p, proved.holds p → 0 ≤ eval run[j].2 p := fun p holds => by
    rw [proved.launched p holds _ v still]
    exact launch p holds
  have x' : proved.reach run[j].1 = some r := by rw [started]; exact x
  have y' : proved.reach run'[j'].1 = some s := by rw [started']; exact y
  exact ⟨hj, hj', shared_apart (cp.flights_free o _ e _ e' _ _ r s held held' since since' x y writes) valid valid'
    block'
    launch' (proved.of x' at_x) (proved.of y' at_y) others' same⟩

/-- A thread's own access at place `t` of its run reaches no byte that a copy it has in flight there, as the groups
say, reaches, where one of them writes, but in another variable, on a launch that holds what `proved` says. -/
theorem own_race_free (cp : CopiesProved proved) {v : Env} {run : List (Place × Env)} (thread : b.Thread v run)
    (launch : ∀ p, proved.holds p → 0 ≤ eval v p) (t : Nat) (ht : t < run.length) {j : Nat} {c : Place} {a : Int}
    (flies : ((j, c), a) ∈ cp.flight (run.map Prod.fst) t)
    {r s : Reach} (x : proved.reach c = some r) (y : proved.reach run[t].1 = some s)
    (writes : (r.write || s.write) = true) :
    ∃ hj : j < run.length, r.array ≠ s.array ∨
      r.address run[j].2 + r.bytes ≤ s.address run[t].2 ∨ s.address run[t].2 + s.bytes ≤ r.address run[j].2 := by
  obtain ⟨hj, started, e, held⟩ := flight_at thread cp.toCopies ht flies
  obtain ⟨at_x, still⟩ := Barriers.Thread.at_ b thread j hj
  obtain ⟨at_y, still'⟩ := Barriers.Thread.at_ b thread t ht
  refine ⟨hj, ?_⟩
  rcases cp.own _ e _ r s held x y writes with apart | ⟨stills, stills', ranges⟩
  · exact ownApart_sound apart fun atom moves => by rw [still atom moves, still' atom moves]
  · have launch' : ∀ p, proved.holds p → 0 ≤ eval run[j].2 p := fun p holds => by
      rw [proved.launched p holds _ v still]
      exact launch p holds
    have x' : proved.reach run[j].1 = some r := by rw [started]; exact x
    exact Or.inr (ranges_sound ranges ⟨stills, stills'⟩ (facts_hold proved.given at_x).1
      (facts_hold proved.given at_y).1 (fun atom _ moves => by rw [still atom moves, still' atom moves]) launch'
      (proved.of x' at_x) (proved.of y at_y))

end Kernite
