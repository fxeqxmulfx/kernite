/-
Mbarriers, and the copies of global memory to shared memory that complete at them, `cp.async.bulk` (`mbarriers` of
`crates/ptx/src/safety.rs` and `Certificate::flowed` of `crates/compile/src/certificate.rs`): GUIDE.md, "A safe
kernel's bulk copies". PTX's mbarrier counts the arrivals of its phase, and the bytes of the copies that complete at it.
The first thread of a block sets one up for one arrival, `mbarrier.init`, and fences that,
`fence.proxy.async.shared::cta`, before a barrier of its block, past which every thread of the block may reach it. Its
first phase completes once one thread has arrived, `mbarrier.arrive.expect_tx`, and its copies have written the bytes
that the arrival expects; and a thread whose wait, `mbarrier.try_wait.parity` of the first phase, sees it complete sees
what they wrote. That is the model of when.

What is proved here is of the ways of the threads. On a thread's way from the entry, a place that a way that a wait
says comes before, on every way to it that the thread may take, has such a way before it (`After.before`). The first
thread of a block, of index 0 along each axis, takes no way that says what its index does not hold (`Walk.takes`): so
where the certificate says so, it sets an mbarrier up and fences before the barrier before each use of it, and each
thread has a wait that saw it complete before each access of what its copies write. A place that no way comes back to
runs at most once on a thread's way (`Later.once`), and a thread whose run ends has waited for each copy it made
(`Later.waited`).
-/
import Kernite.Phases

namespace Kernite
open Poly

variable {Place : Type}

/-! ## The first thread of a block -/

/-- Whether the atom is a thread's index in its block. -/
def Atom.isThread : Atom → Bool
  | .thread _ => true
  | _ => false

/-- Whether no thread of index 0 along each axis holds the fact `f`: each monomial of it has such an index or no atom,
and those of none add up to below 0. `fails_first` of `crates/compile/src/certificate.rs`. -/
def failsFirst (f : Poly) : Bool :=
  f.all (fun m => m.atoms.isEmpty || m.atoms.any Atom.isThread) && decide (eval (fun _ => 0) f < 0)

theorem product_zero {v : Env} {a : Atom} (zero : v a = 0) : ∀ {as : List Atom}, a ∈ as → product v as = 0
  | [], mem => by cases mem
  | b :: bs, mem => by
    simp only [product]
    rcases List.mem_cons.1 mem with rfl | mem
    · rw [zero, Int.zero_mul]
    · rw [product_zero zero mem, Int.mul_zero]

/-- Where a thread's index is 0 along each axis, a fact that `failsFirst` says fails is below 0. -/
theorem failsFirst_lt {v : Env} (first : ∀ d, v (.thread d) = 0) {f : Poly} (fails : failsFirst f = true) :
    eval v f < 0 := by
  simp only [failsFirst, Bool.and_eq_true, decide_eq_true_eq] at fails
  suffices same : eval v f = eval (fun _ => 0) f by rw [same]; exact fails.2
  have each := fails.1
  clear fails
  induction f with
  | nil => rfl
  | cons m p ih =>
    simp only [List.all_cons, Bool.and_eq_true, Bool.or_eq_true] at each
    simp only [eval, ih each.2]
    rcases each.1 with none | some
    · rw [List.isEmpty_iff.1 none]
      rfl
    · obtain ⟨a, mem, is⟩ := List.any_eq_true.1 some
      cases a with
      | thread d => rw [product_zero (first d) mem, product_zero (v := fun _ => 0) rfl mem]
      | _ => simp [Atom.isThread] at is

/-- A thread's way through the flow with its numbers at each place, each step as `Run` takes one. -/
inductive Walk (g : Flow Place) : List (Place × Env) → Prop where
  | last (p : Place × Env) : Walk g [p]
  | cons {u w : Place} {v v' : Env} {rest : List (Place × Env)} (way : g.way u w) (valid : v'.Valid)
      (kept : ∀ a, ¬g.changes u w a → v' a = v a) (said : ∀ f ∈ g.says u w, 0 ≤ eval v' f)
      (on : Walk g ((w, v') :: rest)) : Walk g ((u, v) :: (w, v') :: rest)

/-- A way through the flow each of whose steps `allowed` lets a thread take. -/
inductive Takes (g : Flow Place) (allowed : Place → Place → Prop) : List Place → Prop where
  | nil : Takes g allowed []
  | last (p : Place) : Takes g allowed [p]
  | cons {p q : Place} {rest : List Place} (way : g.way p q) (may : allowed p q) (on : Takes g allowed (q :: rest)) :
      Takes g allowed (p :: q :: rest)

/-- Whether a way says nothing that fails for the first thread of a block. -/
def FirstMay (g : Flow Place) (u w : Place) : Prop := ∀ f ∈ g.says u w, failsFirst f = false

/-- The first thread of a block, whose index no way changes, takes no way that says what fails for it. -/
theorem Walk.takes {g : Flow Place} (still : ∀ u w d, ¬g.changes u w (.thread d)) :
    ∀ {run : List (Place × Env)}, Walk g run → ∀ v, run.head?.map Prod.snd = some v → (∀ d, v (.thread d) = 0) →
      Takes g (FirstMay g) (run.map Prod.fst)
  | _, .last _, _, _, _ => .last _
  | _, .cons (v := v₀) (v' := v') way _ kept said on, v, start, first => by
    simp only [List.head?_cons, Option.map_some, Option.some.injEq] at start
    subst start
    have first' : ∀ d, v' (.thread d) = 0 := fun d => by rw [kept _ (still _ _ d)]; exact first d
    refine .cons way (fun f hf => ?_) (Walk.takes still on v' rfl first')
    cases fails : failsFirst f
    · rfl
    · exact absurd (said f hf) (Int.not_le.2 (failsFirst_lt first' fails))

theorem Path.takes {g : Flow Place} : ∀ {run : List Place}, Path g run → Takes g (fun _ _ => True) run
  | _, .nil => .nil
  | _, .last p => .last p
  | _, .cons way on => .cons way trivial (Path.takes on)

theorem Walk.path {g : Flow Place} : ∀ {run : List (Place × Env)}, Walk g run → Path g (run.map Prod.fst)
  | _, .last _ => .last _
  | _, .cons way _ _ _ on => .cons way (Walk.path on)

/-- What a way takes as far as a place, it takes. -/
theorem Takes.prefix {g : Flow Place} {allowed : Place → Place → Prop} :
    ∀ {pre post : List Place}, Takes g allowed (pre ++ post) → Takes g allowed pre
  | [], _, _ => .nil
  | [p], _, _ => .last p
  | p :: q :: rest, post, takes => by
    cases takes with
    | cons way may on => exact .cons way may (Takes.prefix (post := post) on)

/-- A way as far as a place is a way. -/
theorem Path.prefix {g : Flow Place} : ∀ {pre post : List Place}, Path g (pre ++ post) → Path g pre
  | [], _, _ => .nil
  | [p], _, _ => .last p
  | p :: q :: rest, post, path => by
    cases path with
    | cons way on => exact .cons way (Path.prefix (post := post) on)

/-- And from a place on. -/
theorem Path.drop {g : Flow Place} : ∀ {pre post : List Place}, Path g (pre ++ post) → Path g post
  | [], _, path => path
  | [_], [], _ => .nil
  | [_], _ :: _, path => by
    cases path with
    | cons _ on => exact on
  | _ :: q :: rest, post, path => by
    cases path with
    | cons _ on => exact Path.drop (pre := q :: rest) on

/-! ## What comes before on every way -/

/-- The places that a way that `wait` says comes before, on every way to each that `allowed` lets a thread take. -/
structure After (g : Flow Place) (allowed : Place → Place → Prop) where
  wait : Place → Place → Prop
  after : Place → Bool
  entry : after g.entry = false
  closed : ∀ u w, g.way u w → allowed u w → after w = true → wait u w ∨ after u = true

/-- On a way that a thread may take, a place that is after has a way that `wait` says before it, or the way starts at
one that is after. -/
theorem After.back {g : Flow Place} {allowed : Place → Place → Prop} (k : After g allowed) :
    ∀ {run : List Place}, Takes g allowed run → ∀ x, run.getLast? = some x → k.after x = true →
      (∃ u w, [u, w] <:+: run ∧ k.wait u w) ∨ ∃ p, run.head? = some p ∧ k.after p = true
  | _, .nil, _, last, _ => by simp at last
  | _, .last p, x, last, is => by
    simp only [List.getLast?_singleton, Option.some.injEq] at last
    subst last
    exact Or.inr ⟨_, rfl, is⟩
  | _, .cons (p := p) (q := q) (rest := rest) way may on, x, last, is => by
    rw [List.getLast?_cons_cons] at last
    rcases k.back on x last is with ⟨u, w, inf, wait⟩ | ⟨p', head, after⟩
    · exact Or.inl ⟨u, w, List.infix_cons inf, wait⟩
    · simp only [List.head?_cons, Option.some.injEq] at head
      subst head
      rcases k.closed p q way may after with wait | after'
      · exact Or.inl ⟨p, q, (List.prefix_append [p, q] rest).isInfix, wait⟩
      · exact Or.inr ⟨p, rfl, after'⟩

/-- On a thread's way from the entry, a place that is after has a way that `wait` says before it. -/
theorem After.before {g : Flow Place} {allowed : Place → Place → Prop} (k : After g allowed) {run : List Place}
    (takes : Takes g allowed run) (start : run.head? = some g.entry) {x : Place} (last : run.getLast? = some x)
    (is : k.after x = true) : ∃ u w, [u, w] <:+: run ∧ k.wait u w := by
  rcases k.back takes x last is with found | ⟨p, head, after⟩
  · exact found
  · rw [start, Option.some.injEq] at head
    subst head
    rw [k.entry] at after
    cases after

/-! ## What comes after on some way -/

/-- The places that a way that `start` says comes before on some way to each, with no way that `stop` says after it. -/
structure Later (g : Flow Place) where
  start : Place → Place → Prop
  stop : Place → Place → Prop
  later : Place → Bool
  closed : ∀ u w, g.way u w → (start u w ∨ later u = true) → ¬stop u w → later w = true

/-- On a way from a place whose ways out start, or that is later, each place after it is later, or a way that `stop`
says is on it. -/
theorem Later.go {g : Flow Place} (k : Later g) :
    ∀ {p : Place} {post : List Place}, Path g (p :: post) → (∀ w, k.start p w ∨ k.later p = true) →
      (∀ x ∈ post, k.later x = true) ∨ ∃ u w, [u, w] <:+: p :: post ∧ k.stop u w
  | _, [], _, _ => Or.inl fun _ mem => by cases mem
  | p, q :: rest, path, from_ => by
    cases path with
    | cons way on =>
      rcases Classical.em (k.stop p q) with stop | stop
      · exact Or.inr ⟨p, q, (List.prefix_append [p, q] rest).isInfix, stop⟩
      have later := k.closed p q way (from_ q) stop
      rcases Later.go k on fun _ => Or.inr later with all | ⟨u, w, inf, stop'⟩
      · exact Or.inl fun x mem => by
          rcases List.mem_cons.1 mem with rfl | mem
          · exact later
          · exact all x mem
      · exact Or.inr ⟨u, w, List.infix_cons inf, stop'⟩

/-- A place that is not after itself, where no way stops, runs at most once on a way: no way comes to it again. -/
theorem Later.once {g : Flow Place} (k : Later g) {p : Place}
    (start : ∀ w, k.start p w) (never : ∀ u w, ¬k.stop u w) (not_again : k.later p = false) {pre post : List Place}
    (path : Path g (pre ++ p :: post)) : p ∉ post := by
  intro mem
  rcases k.go (Path.drop path) (fun w => Or.inl (start w)) with all | ⟨_, _, _, stop⟩
  · rw [all p mem] at not_again
    cases not_again
  · exact never _ _ stop

/-- A way from a place whose ways out start to one that is not later passes a way that `stop` says. -/
theorem Later.passes {g : Flow Place} (k : Later g) {p q : Place} (start : ∀ w, k.start p w)
    (not_later : k.later q = false) {pre mid post : List Place} (path : Path g (pre ++ p :: mid ++ q :: post)) :
    ∃ u w, [u, w] <:+: p :: mid ++ [q] ∧ k.stop u w := by
  have whole : Path g (p :: mid ++ [q]) := by
    have on : Path g (p :: mid ++ q :: post) := Path.drop (pre := pre) (by simpa using path)
    exact Path.prefix (post := post) (by simpa using on)
  rcases k.go whole (fun w => Or.inl (start w)) with all | found
  · have := all q (by simp)
    rw [not_later] at this
    cases this
  · exact found

/-- A thread whose run ends at a place that is not later, nor one whose ways out start, passed a way that `stop` says
after each place it passed whose ways out start. -/
theorem Later.waited {g : Flow Place} (k : Later g) {p : Place}
    (start : ∀ w, k.start p w) {pre post : List Place} (path : Path g (pre ++ p :: post))
    (last : ∀ q, (p :: post).getLast? = some q → k.later q = false ∧ q ≠ p) :
    ∃ u w, [u, w] <:+: p :: post ∧ k.stop u w := by
  rcases k.go (Path.drop path) (fun w => Or.inl (start w)) with all | found
  · exfalso
    cases post with
    | nil => exact (last p rfl).2 rfl
    | cons q rest =>
      obtain ⟨q', is⟩ : ∃ q', (p :: q :: rest).getLast? = some q' := ⟨_, List.getLast?_eq_some_getLast (by simp)⟩
      have mem : q' ∈ q :: rest := by
        rw [List.getLast?_cons_cons] at is
        exact List.mem_of_getLast? is
      have := (last q' is).1
      rw [all q' mem] at this
      cases this
  · exact found

end Kernite
