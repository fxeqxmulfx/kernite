/-
A kernel that waits for the grids before it on its stream before it reaches global memory: GUIDE.md, "A safe kernel's
early start". kernite-cuda starts each kernel before the grids before it on its stream end: such a kernel as it is, and
any other with a `griddepcontrol.wait` put first. PTX's `griddepcontrol.wait` returns once those grids have ended and
what they wrote is seen, so that what a kernel reaches after it is as if the kernel had been started after them.

What is proved here is that a place that kernite says is waited, on every way to it, has a wait before it on each
thread's way from the entry, as a run is: `waited_before`.
-/
import Kernite.Phases

namespace Kernite

variable {Place : Type}

/-- What kernite proves of the waits for the grids before a kernel: `waited` of `crates/compile/src/cfg.rs`. -/
structure Waited (g : Flow Place) where
  /-- The places of the waits, `griddepcontrol.wait` that no guard may skip. -/
  wait : Place → Bool
  /-- The places that a wait comes before, on every way to each. -/
  waited : Place → Bool
  /-- No wait comes before the entry. -/
  entry : waited g.entry = false
  /-- A way to a waited place is from a wait or from a waited place. -/
  closed : ∀ u w, g.way u w → waited w = true → wait u = true ∨ waited u = true

variable {g : Flow Place} (k : Waited g)

/-- On a way through the flow, a waited place has a wait before it, or the way starts waited. -/
theorem Waited.back : ∀ {run : List Place}, Path g run → ∀ (i : Nat) (h : i < run.length),
    k.waited run[i] = true → (∃ j, ∃ hj : j < i, k.wait (run[j]'(Nat.lt_trans hj h)) = true) ∨
      ∃ h0 : 0 < run.length, k.waited (run[0]'h0) = true := by
  intro run path
  induction path with
  | nil => intro i h; simp at h
  | last p =>
    intro i h is
    simp only [List.length_singleton, Nat.lt_one_iff] at h
    subst h
    exact Or.inr ⟨by simp, is⟩
  | @cons p q rest way on ih =>
    intro i h is
    cases i with
    | zero => exact Or.inr ⟨by simp, is⟩
    | succ i =>
      rcases ih i (by simpa using h) (by simpa using is) with ⟨j, hj, wait⟩ | ⟨_, first⟩
      · exact Or.inl ⟨j + 1, by omega, by simpa using wait⟩
      · rcases k.closed p q way (by simpa using first) with wait | waited
        · exact Or.inl ⟨0, by omega, by simpa using wait⟩
        · exact Or.inr ⟨by simp, by simpa using waited⟩

/-- On a thread's way from the entry, a waited place has a wait before it. -/
theorem Waited.waited_before {run : List Place} (path : Path g run) (start : run.head? = some g.entry) (i : Nat)
    (h : i < run.length) (is : k.waited run[i] = true) :
    ∃ j, ∃ hj : j < i, k.wait (run[j]'(Nat.lt_trans hj h)) = true := by
  rcases k.back path i h is with before | ⟨h0, first⟩
  · exact before
  · have : run[0]'h0 = g.entry := by
      cases run with
      | nil => simp at h0
      | cons p rest => simpa using start
    rw [this, k.entry] at first
    cases first

end Kernite
