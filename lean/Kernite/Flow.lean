/-
The rules by which kernite's proof follows a kernel along its jumps: what holds at an instruction is what every way to
it says (`facts` of `crates/compile/src/proof.rs`), and a number that a loop changes by one step each round is where
the loop starts and the step times the rounds (`follow` of `crates/compile/src/numbers.rs`).
-/
import Kernite.Bounds

namespace Kernite
open Poly

/-- The flow of a kernel: the ways from one place to the next, what each says holds on it, and the atoms that get new
values on it, as a loop's rounds do when it goes round. -/
structure Flow (Place : Type) where
  entry : Place
  way : Place → Place → Prop
  /-- GUIDE.md, "A safe GPU kernel": "a thread that goes on has `i < n`, as it does after any `ret`, `exit` or `trap`
  under an `if`", and what a conditional jump says on each of its ways; "A safe kernel on a grid": "A `cmp` of two of
  them, or a `test` of one with itself, is a fact on each way of a conditional jump that reads it". And what the way on
  from an `and` says, `and_says`. -/
  says : Place → Place → List Poly
  changes : Place → Place → Atom → Prop

/-- The facts that a place may be given: none at the entry, and else those that every way to it says, or had before it
and leaves the atoms of as they were. GUIDE.md, "A safe GPU kernel": "inside the memory where the compares on every way
to it keep it". -/
structure Facts {Place : Type} (g : Flow Place) (facts : Place → List Poly) : Prop where
  entry : facts g.entry = []
  way : ∀ u w, g.way u w → ∀ f ∈ facts w,
    (f ∈ facts u ∧ ∀ m ∈ f, ∀ a ∈ m.atoms, ¬g.changes u w a) ∨ f ∈ g.says u w

/-- A thread's run: it is at a place, with its atoms as `v` has them. Each way it takes keeps the atoms it does not
change, and what it says holds. Whatever the other threads do, a thread of a safe kernel takes only such a run, as it
reads no memory another may write. -/
inductive Run {Place : Type} (g : Flow Place) : Place → Env → Prop where
  | start (v : Env) (valid : v.Valid) : Run g g.entry v
  | step {u w : Place} {v v' : Env} (before : Run g u v) (way : g.way u w) (valid : v'.Valid)
      (kept : ∀ a, ¬g.changes u w a → v' a = v a) (said : ∀ f ∈ g.says u w, 0 ≤ eval v' f) : Run g w v'

/-- Where a thread is, its atoms are a thread's and the facts of the place hold. -/
theorem facts_hold {Place : Type} {g : Flow Place} {facts : Place → List Poly} (given : Facts g facts) {n : Place}
    {v : Env} (run : Run g n v) : v.Valid ∧ ∀ f ∈ facts n, 0 ≤ eval v f := by
  induction run with
  | start v valid => exact ⟨valid, by simp [given.entry]⟩
  | step _ way valid kept said ih =>
    refine ⟨valid, fun f hf => ?_⟩
    rcases given.way _ _ way f hf with ⟨had, same⟩ | now
    · rw [eval_congr f fun m hm a ha => kept a (same m hm a ha)]
      exact ih.2 f had
    · exact said f now

/-- GUIDE.md, "A safe GPU kernel": "An `and` of a number known now bounds what it makes with no compare". -/
theorem and_says (x known : Nat) : 0 ≤ (known : Int) - ((x &&& known : Nat) : Int) := by
  have : x &&& known ≤ known := Nat.and_le_right
  omega

/-- GUIDE.md, "A safe GPU kernel": "A number that a loop changes by the same step each round ... kernite follows as
what it is where the loop starts and the step times the rounds". -/
theorem loop_by_a_step {x : Nat → Int} {step : Int} (rounds : Nat) (each : ∀ k, k < rounds → x (k + 1) = x k + step) :
    x rounds = x 0 + step * rounds := by
  induction rounds with
  | zero => simp
  | succ n ih =>
    rw [each n (by omega), ih fun k hk => each k (by omega)]
    simp only [Int.natCast_add, Int.cast_ofNat_Int, Int.mul_add, Int.mul_one]
    omega

end Kernite
