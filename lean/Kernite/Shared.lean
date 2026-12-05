/-
The rules by which kernite's proof keeps the threads of a block apart in their shared memory between two barriers
(`meet` of `crates/compile/src/proof.rs`, with `distance_apart`, `ranges_apart` and `Proof::threads`): GUIDE.md, "A
safe kernel's shared memory", "kernite tells the threads apart by how their addresses move from one to the next, and by
the compares that hold".
-/
import Kernite.Bounds

namespace Kernite
open Poly

/-- An access of a variable of shared memory by a thread: the address is `shift`, the same for each thread of a block,
and `step` times the thread's index along x, and that index is `least` or more, and `most` or less where `most` is
some. -/
structure Reach where
  /-- The variable. -/
  array : Nat
  shift : Poly
  step : Int
  bytes : Int
  write : Bool
  least : Int
  most : Option Int

/-- The first byte a thread whose atoms are as `v` has them reaches, from where the variable starts. -/
def Reach.address (r : Reach) (v : Env) : Int := eval v r.shift + r.step * v (.thread 0)

/-- A thread that makes the access `r` has an index that is one of those. -/
structure Reach.Of (r : Reach) (v : Env) : Prop where
  least : r.least ≤ v (.thread 0)
  most : ∀ k, r.most = some k → v (.thread 0) ≤ k

/-- No atom of the shift is the thread's index along x, nor one that a loop moves: GUIDE.md, "a write at an address
that a loop moves, `tile[4 * t + k]`, which kernite does not tell apart from another thread's". -/
def Reach.Still (r : Reach) : Prop := ∀ m ∈ r.shift, ∀ a ∈ m.atoms, a ≠ .thread 0 ∧ a.moves = false

/-- Two threads of one block: their atoms agree but for their indices and what a loop moves. -/
def SameBlock (v w : Env) : Prop := ∀ a, (∀ d, a ≠ .thread d) → a.moves = false → v a = w a

/-- GUIDE.md, "A safe kernel's shared memory": "so a kernel that reaches it launches with one thread along y and z in
each block". So two threads of a block agree on all but their index along x and what a loop moves. -/
theorem along_x {v w : Env} (valid : v.Valid) (valid' : w.Valid) (block : SameBlock v w)
    (one : ∀ d : Fin 3, d ≠ 0 → v (.launch (.threads d)) ≤ 1) :
    ∀ a, a ≠ .thread 0 → a.moves = false → v a = w a := by
  intro a other still
  refine Classical.byContradiction fun differ => differ (block a (fun d is => ?_) still)
  subst is
  have not : d ≠ 0 := fun zero => other (by rw [zero])
  have same : v (.launch (.threads d)) = w (.launch (.threads d)) := block _ (by simp) rfl
  have := one d not
  have := valid.thread_lt d
  have := valid'.thread_lt d
  have := valid.nonneg (.thread d)
  have := valid'.nonneg (.thread d)
  omega

/-! ## What a compare says of a thread's index -/

/-- `Proof::threads`: a fact `c + m * tid.x` with `m` below 0 keeps the index at `c / -m` or less. -/
theorem thread_most {v : Env} {c m : Int} {f : Poly} (is : eval v f = c + m * v (.thread 0)) (held : 0 ≤ eval v f)
    (below : m < 0) : v (.thread 0) ≤ c / -m := by
  refine (Int.le_ediv_iff_mul_le (by omega)).2 ?_
  have : v (.thread 0) * -m = -(m * v (.thread 0)) := by grind
  omega

/-- `Proof::threads`: a fact `c + m * tid.x` with `m` above 0 keeps the index at `-(c / m)` or more. -/
theorem thread_least {v : Env} {c m : Int} {f : Poly} (is : eval v f = c + m * v (.thread 0)) (held : 0 ≤ eval v f)
    (above : 0 < m) : -(c / m) ≤ v (.thread 0) := by
  have : -v (.thread 0) ≤ c / m := by
    refine (Int.le_ediv_iff_mul_le above).2 ?_
    have : -v (.thread 0) * m = -(m * v (.thread 0)) := by grind
    omega
  omega

/-! ## Apart by how far the addresses of two threads are -/

/-- Whether only one thread of a block makes the access. -/
def Reach.one (r : Reach) : Bool := r.most == some r.least

/-- `distance_apart`: whether `a` and `b`, whose addresses move by one step for each thread, and of which `a`'s is `d`
bytes past `b`'s for one thread, reach apart for each two threads of a block. -/
def distanceApart (a b : Reach) (d : Int) : Bool :=
  if a.step = 0 then
    !(decide (-a.bytes < d) && decide (d < b.bytes)) || (a.one && b.one && a.least == b.least)
  else
    -- The indices of the two threads apart: those the compares let each have, the other way about for a step below 0.
    let low := b.most.map (a.least - ·)
    let high := a.most.map (· - b.least)
    let step := if 0 < a.step then a.step else -a.step
    let from_ := if 0 < a.step then low else high.map (- ·)
    let to := if 0 < a.step then high else low.map (- ·)
    -- The `k` with `-a.bytes < d + step * k < b.bytes`.
    let first := (-a.bytes - d) / step + 1
    let last := (b.bytes - d - 1) / step
    let first := (from_.map (max first)).getD first
    let last := (to.map (min last)).getD last
    -- Apart where no `k` but 0, the same thread, is there.
    decide (last < first) || (decide (first = 0) && decide (last = 0))

/-- Where `distance_apart` says so, two threads that are `k` apart, one making `a` and the other `b`, reach apart. -/
theorem distance_sound {a b : Reach} {d i j : Int} (apart : distanceApart a b d = true)
    (i_low : a.least ≤ i) (i_high : ∀ m, a.most = some m → i ≤ m)
    (j_low : b.least ≤ j) (j_high : ∀ m, b.most = some m → j ≤ m)
    (others : i ≠ j) (low : -a.bytes < d + a.step * (i - j)) (high : d + a.step * (i - j) < b.bytes) : False := by
  unfold distanceApart at apart
  split at apart
  · rename_i still
    rw [still] at low high
    simp only [Int.zero_mul, Int.add_zero] at low high
    simp only [low, high, decide_true, Bool.and_self, Bool.not_true, Bool.false_or, Bool.and_eq_true, Reach.one,
      beq_iff_eq] at apart
    obtain ⟨⟨a_one, b_one⟩, same⟩ := apart
    have := i_high _ a_one
    have := j_high _ b_one
    omega
  · rename_i moves
    simp only at apart
    -- The step as one above 0, and how far apart the threads are along it.
    generalize hstep : (if 0 < a.step then a.step else -a.step) = step at apart
    generalize hk : (if 0 < a.step then i - j else j - i) = k
    generalize hfrom :
      (if 0 < a.step then b.most.map (a.least - ·) else (a.most.map (· - b.least)).map (- ·)) = from_ at apart
    generalize hto :
      (if 0 < a.step then a.most.map (· - b.least) else (b.most.map (a.least - ·)).map (- ·)) = to at apart
    have step_pos : 0 < step := by split at hstep <;> omega
    have product : step * k = a.step * (i - j) := by
      split at hstep <;> split at hk <;> first | omega | (subst hstep hk; grind)
    have k_from : ∀ x, from_ = some x → x ≤ k := by
      intro x hx
      split at hfrom <;> rename_i sign <;> subst hfrom <;> simp only [sign, ↓reduceIte] at hk
      · obtain ⟨m, hm, rfl⟩ := Option.map_eq_some_iff.1 hx
        have := j_high m hm
        omega
      · simp only [Option.map_map] at hx
        obtain ⟨m, hm, rfl⟩ := Option.map_eq_some_iff.1 hx
        have := i_high m hm
        simp only [Function.comp]
        omega
    have k_to : ∀ x, to = some x → k ≤ x := by
      intro x hx
      split at hto <;> rename_i sign <;> subst hto <;> simp only [sign, ↓reduceIte] at hk
      · obtain ⟨m, hm, rfl⟩ := Option.map_eq_some_iff.1 hx
        have := i_high m hm
        omega
      · simp only [Option.map_map] at hx
        obtain ⟨m, hm, rfl⟩ := Option.map_eq_some_iff.1 hx
        have := j_high m hm
        simp only [Function.comp]
        omega
    have k_first : (-a.bytes - d) / step + 1 ≤ k := by
      have : (-a.bytes - d) / step < k := by
        refine (Int.ediv_lt_iff_lt_mul step_pos).2 ?_
        have : k * step = step * k := Int.mul_comm _ _
        omega
      omega
    have k_last : k ≤ (b.bytes - d - 1) / step := by
      refine (Int.le_ediv_iff_mul_le step_pos).2 ?_
      have : k * step = step * k := Int.mul_comm _ _
      omega
    have first_le : (from_.map (max ((-a.bytes - d) / step + 1))).getD ((-a.bytes - d) / step + 1) ≤ k := by
      cases from_ with
      | none => simpa using k_first
      | some x =>
        have := k_from x rfl
        simp only [Option.map_some, Option.getD_some]
        omega
    have le_last : k ≤ (to.map (min ((b.bytes - d - 1) / step))).getD ((b.bytes - d - 1) / step) := by
      cases to with
      | none => simpa using k_last
      | some x =>
        have := k_to x rfl
        simp only [Option.map_some, Option.getD_some]
        omega
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at apart
    have zero : k = 0 := by omega
    split at hk <;> omega

/-! ## Apart by the ranges each reaches over a block -/

/-- The index a range is worked out with: the number, or the last of a block's threads where no compare says one. -/
def indexOr : Option Int → Poly
  | some k => const k
  | none => sub (atom (.launch (.threads 0))) (const 1)

/-- One past the greatest byte `a` reaches over its threads. -/
def Reach.finish (a : Reach) : Poly :=
  add (add a.shift (mul (const a.step) (indexOr (if 0 < a.step then a.most else some a.least)))) (const a.bytes)

/-- The least byte `b` reaches over its threads. -/
def Reach.start (b : Reach) : Poly :=
  add b.shift (mul (const b.step) (indexOr (if b.step < 0 then b.most else some b.least)))

/-- `ranges_apart`: every byte `a` reaches is before every byte `b` does, as what is between them is a sum none of whose
factors is below 0. -/
def RangesApart (a b : Reach) : Prop :=
  ∃ gap : Poly, (∀ v, eval v gap = eval v b.start - eval v a.finish) ∧ Nonneg gap

theorem index_le {v : Env} (valid : v.Valid) {bound : Option Int}
    (within : ∀ k, bound = some k → v (.thread 0) ≤ k) : v (.thread 0) ≤ eval v (indexOr bound) := by
  cases bound with
  | some k => simpa [indexOr] using within k rfl
  | none =>
    have := valid.thread_lt 0
    simp only [indexOr, eval_sub, eval_atom, eval_const]
    omega

theorem finish_le {a : Reach} {v : Env} (valid : v.Valid) (of : a.Of v) :
    a.address v + a.bytes ≤ eval v a.finish := by
  have : a.step * v (.thread 0) ≤ a.step * eval v (indexOr (if 0 < a.step then a.most else some a.least)) := by
    split
    · exact Int.mul_le_mul_of_nonneg_left (index_le valid of.most) (by omega)
    · exact Int.mul_le_mul_of_nonpos_left (by omega) (by simpa [indexOr] using of.least)
  simp only [Reach.address, Reach.finish, eval_add, eval_mul, eval_const]
  omega

theorem start_le {b : Reach} {v : Env} (valid : v.Valid) (of : b.Of v) : eval v b.start ≤ b.address v := by
  have : b.step * eval v (indexOr (if b.step < 0 then b.most else some b.least)) ≤ b.step * v (.thread 0) := by
    split
    · exact Int.mul_le_mul_of_nonpos_left (by omega) (index_le valid of.most)
    · exact Int.mul_le_mul_of_nonneg_left (by simpa [indexOr] using of.least) (by omega)
  simp only [Reach.address, Reach.start, eval_add, eval_mul, eval_const]
  omega

/-! ## The rule -/

/-- `meet` says no: two variables, or addresses that no loop moves, apart for each two threads by their distance, or by
their ranges. -/
inductive Apart (a b : Reach) : Prop where
  | variables (differ : a.array ≠ b.array)
  | distance (still : a.Still ∧ b.Still) (d : Int) (step : a.step = b.step)
      (is : ∀ v, eval v a.shift - eval v b.shift = d) (apart : distanceApart a b d = true)
  | below (still : a.Still ∧ b.Still) (ranges : RangesApart a b)
  | above (still : a.Still ∧ b.Still) (ranges : RangesApart b a)

/-- Two threads of one block that differ in their index along x, one making `a` and the other `b`, accesses that are
apart, reach no byte of one variable both. -/
theorem shared_apart {a b : Reach} {v w : Env} (apart : Apart a b) (valid : v.Valid) (valid' : w.Valid)
    (block : ∀ a, a ≠ .thread 0 → a.moves = false → v a = w a) (of : a.Of v) (of' : b.Of w)
    (others : v (.thread 0) ≠ w (.thread 0)) (same : a.array = b.array) :
    a.address v + a.bytes ≤ b.address w ∨ b.address w + b.bytes ≤ a.address v := by
  have shifts : ∀ r : Reach, r.Still → eval v r.shift = eval w r.shift := fun r still =>
    eval_congr _ fun m hm x hx => block x (still m hm x hx).1 (still m hm x hx).2
  have threads : v (.launch (.threads 0)) = w (.launch (.threads 0)) := block _ (by simp) rfl
  have index : ∀ k, eval v (indexOr k) = eval w (indexOr k) := fun k => by
    cases k <;> simp [indexOr, threads]
  have finish : ∀ r : Reach, r.Still → eval v r.finish = eval w r.finish := fun r still => by
    simp only [Reach.finish, eval_add, eval_mul, eval_const, shifts r still, index]
  have start : ∀ r : Reach, r.Still → eval v r.start = eval w r.start := fun r still => by
    simp only [Reach.start, eval_add, eval_mul, eval_const, shifts r still, index]
  cases apart with
  | variables differ => exact absurd same differ
  | distance still d step is apart =>
    refine Classical.byContradiction fun meet => ?_
    have moved : a.address v - b.address w = d + a.step * (v (.thread 0) - w (.thread 0)) := by
      have := is v
      have := shifts b still.2
      simp only [Reach.address, ← step]
      have : a.step * (v (.thread 0) - w (.thread 0)) = a.step * v (.thread 0) - a.step * w (.thread 0) := by grind
      omega
    exact distance_sound apart of.least of.most of'.least of'.most others (by omega) (by omega)
  | below still ranges =>
    obtain ⟨gap, is, factors⟩ := ranges
    have := eval_nonneg valid.nonneg factors
    have := is v
    have := finish_le valid of
    have := start_le valid' of'
    have := start b still.2
    omega
  | above still ranges =>
    obtain ⟨gap, is, factors⟩ := ranges
    have := eval_nonneg valid.nonneg factors
    have := is v
    have := finish_le valid' of'
    have := finish b still.2
    have := start_le valid of
    omega

/-- GUIDE.md, "A safe kernel's shared memory": "Each access is inside its variable". `Proof::shared` keeps an access of
`bytes` at `a` inside a variable of `size` bytes where what it is taken for, and the room after it, are not below 0. -/
theorem shared_inside_sound {v : Env} (h : v.Valid) {facts : List Poly} (held : ∀ f ∈ facts, 0 ≤ eval v f)
    {a size low high : Poly} {bytes : Int}
    (hlow : Least facts a low) (hhigh : Least facts (sub (sub size a) (const bytes)) high)
    (low_holds : 0 ≤ eval v low) (high_holds : 0 ≤ eval v high) :
    0 ≤ eval v a ∧ eval v a + bytes ≤ eval v size := by
  have below := least_le h held hlow
  have above := least_le h held hhigh
  simp only [eval_sub, eval_const] at above
  omega

end Kernite
