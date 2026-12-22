/-
The rules by which kernite's proof keeps the threads of a block apart in their shared memory between two barriers
(`meet` of `crates/compile/src/proof.rs`, with `flat`, `line`, `distance_apart`, `box_apart`, `ranges`, `gap` and
`Proof::threads`):
GUIDE.md, "A safe kernel's shared memory", "kernite tells threads apart by how their addresses step from one to the
next and by the compares that hold".
-/
import Kernite.Bounds

namespace Kernite
open Poly

/-- A thing along each axis of a block: x, y and z. -/
structure Axes (α : Type) where
  x : α
  y : α
  z : α
  deriving DecidableEq

/-- The one along axis `d`. -/
def Axes.get {α : Type} (a : Axes α) (d : Fin 3) : α :=
  match d.val with
  | 0 => a.x
  | 1 => a.y
  | _ => a.z

@[simp] theorem Axes.get_zero {α : Type} (a : Axes α) : a.get 0 = a.x := rfl
@[simp] theorem Axes.get_one {α : Type} (a : Axes α) : a.get 1 = a.y := rfl
@[simp] theorem Axes.get_two {α : Type} (a : Axes α) : a.get 2 = a.z := rfl

/-- An access of a variable of shared memory by a thread: the address is `shift`, the same for each thread of a block,
and the step along each axis times the thread's index along it; and the index along each axis is its `least` or more,
and its `most` or less where that is some. -/
structure Reach where
  /-- The variable. -/
  array : Nat
  shift : Poly
  steps : Axes Int
  bytes : Int
  write : Bool
  /-- Whether it is atomic: GUIDE.md, "A safe kernel's atomics". -/
  atomic : Bool
  least : Axes Int
  most : Axes (Option Int)

/-- What a thread whose atoms are as `v` has them adds to an address that moves by `k` along each axis. -/
def index (k : Axes Int) (v : Env) : Int := k.x * v (.thread 0) + k.y * v (.thread 1) + k.z * v (.thread 2)

/-- The first byte a thread whose atoms are as `v` has them reaches, from where the variable starts. -/
def Reach.address (r : Reach) (v : Env) : Int := eval v r.shift + index r.steps v

/-- A thread that makes the access `r` has an index along each axis that is one of those. -/
structure Reach.Of (r : Reach) (v : Env) : Prop where
  least : ∀ d, r.least.get d ≤ v (.thread d)
  most : ∀ d k, r.most.get d = some k → v (.thread d) ≤ k

/-- Whether the compares keep the threads that make `r` to one index along `d`. -/
def Reach.pinned (r : Reach) (d : Fin 3) : Bool := r.most.get d == some (r.least.get d)

/-- No atom of the shift is a thread's index, nor one that a loop moves: GUIDE.md, "A write at an address a loop moves,
`tile[4 * t + k]`, is refused." -/
def Reach.Still (r : Reach) : Prop := ∀ m ∈ r.shift, ∀ a ∈ m.atoms, (∀ d, a ≠ .thread d) ∧ a.moves = false

/-- Two threads of one block: their atoms agree but for their indices and what a loop moves. -/
def SameBlock (v w : Env) : Prop := ∀ a, (∀ d, a ≠ .thread d) → a.moves = false → v a = w a

/-! ## What a compare says of a thread's index -/

/-- `Proof::threads`: a fact `c + m * tid.x` with `m` below 0 keeps the index at `c / -m` or less, along each axis. -/
theorem thread_most {v : Env} {d : Fin 3} {c m : Int} {f : Poly} (is : eval v f ≤ c + m * v (.thread d))
    (held : 0 ≤ eval v f) (below : m < 0) : v (.thread d) ≤ c / -m := by
  refine (Int.le_ediv_iff_mul_le (by omega)).2 ?_
  have : v (.thread d) * -m = -(m * v (.thread d)) := by grind
  omega

/-- `Proof::threads`: a fact `c + m * tid.x` with `m` above 0 keeps the index at `-(c / m)` or more. -/
theorem thread_least {v : Env} {d : Fin 3} {c m : Int} {f : Poly} (is : eval v f ≤ c + m * v (.thread d))
    (held : 0 ≤ eval v f) (above : 0 < m) : -(c / m) ≤ v (.thread d) := by
  have : -v (.thread d) ≤ c / m := by
    refine (Int.le_ediv_iff_mul_le above).2 ?_
    have : -v (.thread d) * m = -(m * v (.thread d)) := by grind
    omega
  omega

/-! ## Apart by how far the addresses of two threads are -/

/-- The threads that make an access, by an index that tells them apart, as `distance_apart` takes them: the step of the
address for each, the bytes the access moves, and the least index, and the most where that is some. -/
structure Line where
  step : Int
  bytes : Int
  least : Int
  most : Option Int

/-- Whether only one thread of a block makes the access. -/
def Line.one (r : Line) : Bool := r.most == some r.least

/-- `distance_apart`: whether `a` and `b`, whose addresses move by one step for each thread, and of which `a`'s is `d`
bytes past `b`'s for one thread, reach apart for each two threads of a block. -/
def distanceApart (a b : Line) (d : Int) : Bool :=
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
theorem distance_sound {a b : Line} {d i j : Int} (apart : distanceApart a b d = true)
    (i_low : a.least ≤ i) (i_high : ∀ m, a.most = some m → i ≤ m)
    (j_low : b.least ≤ j) (j_high : ∀ m, b.most = some m → j ≤ m)
    (others : i ≠ j) (low : -a.bytes < d + a.step * (i - j)) (high : d + a.step * (i - j) < b.bytes) : False := by
  unfold distanceApart at apart
  split at apart
  · rename_i still
    rw [still] at low high
    simp only [Int.zero_mul, Int.add_zero] at low high
    simp only [low, high, decide_true, Bool.and_self, Bool.not_true, Bool.false_or, Bool.and_eq_true, Line.one,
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

/-! ## An index that tells the threads of a block apart -/

/-- `flat` of `proof.rs`: for an access whose address moves by `s` along the axes, the step of an index of its threads,
the one of `s` least far from 0 but 0, and what that index has along each axis, none below 0. -/
def flat (s : Axes Int) : Option (Int × Axes Int) :=
  match [s.x, s.y, s.z].filter (· != 0) with
  | [] => some (0, ⟨0, 0, 0⟩)
  | first :: rest => flatBy s (rest.foldl (fun m t => if t.natAbs < m.natAbs then t else m) first)
where
  /-- The index of step `u`, where each step is a multiple of it, none of the other sign. -/
  flatBy (s : Axes Int) (u : Int) : Option (Int × Axes Int) :=
    if [s.x, s.y, s.z].all fun t => t % u == 0 && decide (0 ≤ t / u) then some (u, ⟨s.x / u, s.y / u, s.z / u⟩)
    else none

theorem flat_sound {s : Axes Int} {u : Int} {k : Axes Int} (h : flat s = some (u, k)) :
    (∀ v, index s v = u * index k v) ∧ (∀ d, 0 ≤ k.get d) := by
  unfold flat at h
  split at h
  · rename_i none
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have : s.x = 0 ∧ s.y = 0 ∧ s.z = 0 := by
      have := List.filter_eq_nil_iff.1 none
      simp only [List.mem_cons, List.not_mem_nil, or_false, bne_iff_ne, ne_eq, Decidable.not_not] at this
      exact ⟨this _ (Or.inl rfl), this _ (Or.inr (Or.inl rfl)), this _ (Or.inr (Or.inr rfl))⟩
    refine ⟨fun v => ?_, fun d => ?_⟩
    · simp [index, this]
    · rcases d with ⟨_ | _ | _ | _, _⟩ <;> simp only [Axes.get] <;> omega
  · unfold flat.flatBy at h
    split at h
    · rename_i all
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, beq_iff_eq,
        decide_eq_true_eq] at all
      obtain ⟨⟨x, x'⟩, ⟨y, y'⟩, ⟨z, z'⟩⟩ := all
      have ex := Int.mul_ediv_cancel' (Int.dvd_of_emod_eq_zero x)
      have ey := Int.mul_ediv_cancel' (Int.dvd_of_emod_eq_zero y)
      have ez := Int.mul_ediv_cancel' (Int.dvd_of_emod_eq_zero z)
      refine ⟨fun v => ?_, fun d => ?_⟩
      · simp only [index]
        rw [Int.mul_add, Int.mul_add, ← Int.mul_assoc, ← Int.mul_assoc, ← Int.mul_assoc, ex, ey, ez]
      · rcases d with ⟨_ | _ | _ | _, _⟩ <;> simp only [Axes.get] <;> omega
    · cases h

/-- What a step `k`, not below 0, times the difference `δ` of two indices below `n` is, by the sign of `δ`. -/
theorem part_cases {k δ n : Int} (hk : 0 ≤ k) (lo : -(n - 1) ≤ δ) (hi : δ ≤ n - 1) :
    (δ = 0 ∧ k * δ = 0) ∨ (1 ≤ δ ∧ k ≤ k * δ ∧ k * δ ≤ k * n - k) ∨
      (δ ≤ -1 ∧ k * δ ≤ -k ∧ -(k * n - k) ≤ k * δ) := by
  have upper : k * δ ≤ k * n - k := by
    have := Int.mul_le_mul_of_nonneg_left hi hk
    have : k * (n - 1) = k * n - k := by rw [Int.mul_sub, Int.mul_one]
    omega
  have lower : -(k * n - k) ≤ k * δ := by
    have := Int.mul_le_mul_of_nonneg_left lo hk
    have : k * -(n - 1) = -(k * n - k) := by rw [Int.mul_neg, Int.mul_sub, Int.mul_one]
    omega
  rcases Int.lt_trichotomy δ 0 with neg | zero | pos
  · refine Or.inr (Or.inr ⟨by omega, ?_, lower⟩)
    have := Int.mul_le_mul_of_nonneg_left (show δ ≤ -1 by omega) hk
    rw [Int.mul_neg, Int.mul_one] at this
    exact this
  · exact Or.inl ⟨zero, by rw [zero, Int.mul_zero]⟩
  · refine Or.inr (Or.inl ⟨by omega, ?_, upper⟩)
    have := Int.mul_le_mul_of_nonneg_left (show 1 ≤ δ by omega) hk
    rw [Int.mul_one] at this
    exact this

/-- Three digits whose steps are in order, each past all that those before it add, as in a number written in several
bases: their sum is 0 only where each is. -/
theorem sorted_apart {ka kb kc da db dc na nb nc : Int} (ha : 0 ≤ ka) (ab : ka ≤ kb) (bc : kb ≤ kc)
    (ra : -(na - 1) ≤ da ∧ da ≤ na - 1) (rb : -(nb - 1) ≤ db ∧ db ≤ nb - 1) (rc : -(nc - 1) ≤ dc ∧ dc ≤ nc - 1)
    (fa : 0 < ka ∨ da = 0) (fb : 0 < kb ∨ db = 0) (fc : 0 < kc ∨ dc = 0)
    (nab : ka ≤ 0 ∨ ka * na ≤ kb) (nbc : kb ≤ 0 ∨ kb * nb ≤ kc)
    (others : da ≠ 0 ∨ db ≠ 0 ∨ dc ≠ 0) : ka * da + kb * db + kc * dc ≠ 0 := by
  have hb : 0 ≤ kb := by omega
  have hc : 0 ≤ kc := by omega
  rcases part_cases ha ra.1 ra.2 with a | a | a <;> rcases part_cases hb rb.1 rb.2 with b | b | b <;>
    rcases part_cases hc rc.1 rc.2 with c | c | c <;>
    · generalize ka * da = pa at *
      generalize kb * db = pb at *
      generalize kc * dc = pc at *
      generalize ka * na = qa at *
      generalize kb * nb = qb at *
      generalize kc * nc = qc at *
      omega

/-- Two threads of a block that differ along some axis have different indices, where each step past another is past all
that the threads of a block add along that one, and along an axis of no step, the two have one index. -/
theorem index_ne {k : Axes Int} {v w : Env} (valid : v.Valid) (valid' : w.Valid)
    (threads : ∀ d, v (.launch (.threads d)) = w (.launch (.threads d))) (nonneg : ∀ d, 0 ≤ k.get d)
    (nest : ∀ d e, d ≠ e → 0 < k.get d → k.get d ≤ k.get e → k.get d * v (.launch (.threads d)) ≤ k.get e)
    (fixed : ∀ d, k.get d = 0 → v (.thread d) = w (.thread d)) (others : ∃ d, v (.thread d) ≠ w (.thread d)) :
    index k v ≠ index k w := by
  have range : ∀ d, -(v (.launch (.threads d)) - 1) ≤ v (.thread d) - w (.thread d) ∧
      v (.thread d) - w (.thread d) ≤ v (.launch (.threads d)) - 1 := fun d => by
    have := valid.thread_lt d
    have := valid'.thread_lt d
    have := valid.nonneg (.thread d)
    have := valid'.nonneg (.thread d)
    have := threads d
    omega
  have zero : ∀ d, 0 < k.get d ∨ v (.thread d) - w (.thread d) = 0 := fun d => by
    have := nonneg d
    by_cases h : k.get d = 0
    · have := fixed d h
      omega
    · omega
  have nested : ∀ d e, d ≠ e → k.get d ≤ k.get e → k.get d ≤ 0 ∨ k.get d * v (.launch (.threads d)) ≤ k.get e :=
    fun d e differ le => by
      by_cases h : 0 < k.get d
      · exact Or.inr (nest d e differ h le)
      · exact Or.inl (by omega)
  have differ : ∀ d e f : Fin 3, d ≠ e → e ≠ f → d ≠ f →
      (v (.thread d) - w (.thread d) ≠ 0 ∨ v (.thread e) - w (.thread e) ≠ 0 ∨ v (.thread f) - w (.thread f) ≠ 0) :=
    fun d e f de ef df => by
      obtain ⟨g, hg⟩ := others
      have : g = d ∨ g = e ∨ g = f := by omega
      rcases this with rfl | rfl | rfl <;> omega
  -- The sum, as the digits of the three axes in the order of their steps.
  have sum : ∀ d e f : Fin 3, d ≠ e → e ≠ f → d ≠ f → k.get d ≤ k.get e → k.get e ≤ k.get f →
      index k v - index k w = k.get d * (v (.thread d) - w (.thread d)) + k.get e * (v (.thread e) - w (.thread e)) +
        k.get f * (v (.thread f) - w (.thread f)) → index k v ≠ index k w := fun d e f de ef df le le' is same =>
    sorted_apart (nonneg d) le le' (range d) (range e) (range f) (zero d) (zero e) (zero f) (nested d e de le)
      (nested e f ef le') (differ d e f de ef df) (by omega)
  have each : ∀ a b c : Int, ∀ x y z : Int,
      index k v - index k w = k.x * x + k.y * y + k.z * z →
      a = k.x * x → b = k.y * y → c = k.z * z → index k v - index k w = a + b + c := by
    intro a b c x y z is ha hb hc
    omega
  have diff : index k v - index k w = k.x * (v (.thread 0) - w (.thread 0)) + k.y * (v (.thread 1) - w (.thread 1)) +
      k.z * (v (.thread 2) - w (.thread 2)) := by
    simp only [index, Int.mul_sub]
    omega
  have gx : k.get 0 = k.x := rfl
  have gy : k.get 1 = k.y := rfl
  have gz : k.get 2 = k.z := rfl
  rcases Int.le_total k.x k.y with xy | yx <;> rcases Int.le_total k.y k.z with yz | zy <;>
    rcases Int.le_total k.x k.z with xz | zx
  all_goals first
    | exact sum 0 1 2 (by decide) (by decide) (by decide) (by rw [gx, gy]; omega) (by rw [gy, gz]; omega)
        (by rw [gx, gy, gz]; omega)
    | exact sum 0 2 1 (by decide) (by decide) (by decide) (by rw [gx, gz]; omega) (by rw [gz, gy]; omega)
        (by rw [gx, gy, gz]; omega)
    | exact sum 1 0 2 (by decide) (by decide) (by decide) (by rw [gy, gx]; omega) (by rw [gx, gz]; omega)
        (by rw [gx, gy, gz]; omega)
    | exact sum 1 2 0 (by decide) (by decide) (by decide) (by rw [gy, gz]; omega) (by rw [gz, gx]; omega)
        (by rw [gx, gy, gz]; omega)
    | exact sum 2 0 1 (by decide) (by decide) (by decide) (by rw [gz, gx]; omega) (by rw [gx, gy]; omega)
        (by rw [gx, gy, gz]; omega)
    | exact sum 2 1 0 (by decide) (by decide) (by decide) (by rw [gz, gy]; omega) (by rw [gy, gx]; omega)
        (by rw [gx, gy, gz]; omega)

/-- `line` of `proof.rs`: what a step `k` of an axis times the most index along it is, where that is some, and 0 for a
step of 0. -/
def mostTimes (k : Int) (most : Option Int) : Option Int := if k = 0 then some 0 else most.map (k * ·)

/-- `line` of `proof.rs`: the threads that make `r`, by the index whose step is `u` and that has `k` along each axis. -/
def Reach.line (r : Reach) (u : Int) (k : Axes Int) : Line where
  step := u
  bytes := r.bytes
  least := k.x * r.least.x + k.y * r.least.y + k.z * r.least.z
  most := (mostTimes k.x r.most.x).bind fun x => (mostTimes k.y r.most.y).bind fun y =>
    (mostTimes k.z r.most.z).map fun z => x + y + z

theorem times_le {k x least : Int} (nonneg : 0 ≤ k) (le : least ≤ x) : k * least ≤ k * x :=
  Int.mul_le_mul_of_nonneg_left le nonneg

theorem le_mostTimes {k x : Int} {most : Option Int} {m : Int} (nonneg : 0 ≤ k)
    (within : ∀ t, most = some t → x ≤ t) (is : mostTimes k most = some m) : k * x ≤ m := by
  unfold mostTimes at is
  split at is
  · rename_i zero
    cases is
    rw [zero, Int.zero_mul]
    exact Int.le_refl 0
  · obtain ⟨t, ht, rfl⟩ := Option.map_eq_some_iff.1 is
    exact Int.mul_le_mul_of_nonneg_left (within t ht) nonneg

theorem line_least {r : Reach} {v : Env} (of : r.Of v) {u : Int} {k : Axes Int} (nonneg : ∀ d, 0 ≤ k.get d) :
    (r.line u k).least ≤ index k v := by
  have := times_le (nonneg 0) (of.least 0)
  have := times_le (nonneg 1) (of.least 1)
  have := times_le (nonneg 2) (of.least 2)
  simp only [Axes.get_zero, Axes.get_one, Axes.get_two] at *
  simp only [Reach.line, index]
  omega

theorem line_most {r : Reach} {v : Env} (of : r.Of v) {u : Int} {k : Axes Int} (nonneg : ∀ d, 0 ≤ k.get d) :
    ∀ m, (r.line u k).most = some m → index k v ≤ m := by
  intro m is
  simp only [Reach.line, Option.bind_eq_some_iff, Option.map_eq_some_iff] at is
  obtain ⟨x, hx, y, hy, z, hz, rfl⟩ := is
  have := le_mostTimes (nonneg 0) (of.most 0) hx
  have := le_mostTimes (nonneg 1) (of.most 1) hy
  have := le_mostTimes (nonneg 2) (of.most 2) hz
  simp only [Axes.get_zero, Axes.get_one, Axes.get_two] at *
  simp only [index]
  omega

/-! ## Apart by the ranges each reaches over a block -/

/-- The index along `d` a range is worked out with: the number, or the last of a block's threads where no compare says
one. -/
def indexOr (d : Fin 3) : Option Int → Poly
  | some k => const k
  | none => sub (atom (.launch (.threads d))) (const 1)

/-- Along `d`, the index of the thread of `r` that reaches furthest up, if `up`, or down: `gap` of `proof.rs`. -/
def Reach.far (r : Reach) (up : Bool) (d : Fin 3) : Poly :=
  if (decide (0 < r.steps.get d) == up) && r.steps.get d != 0 then indexOr d (r.most.get d) else const (r.least.get d)

/-- What the threads of `r` that reach furthest up, or down, along each axis add to the address. -/
def Reach.along (r : Reach) (up : Bool) : Poly :=
  add (add (mul (const r.steps.x) (r.far up 0)) (mul (const r.steps.y) (r.far up 1)))
    (mul (const r.steps.z) (r.far up 2))

/-- One past the greatest byte `a` reaches over its threads. -/
def Reach.finish (a : Reach) : Poly := add (add a.shift (a.along true)) (const a.bytes)

/-- The least byte `b` reaches over its threads. -/
def Reach.start (b : Reach) : Poly := add b.shift (b.along false)

/-- `ranges` of `proof.rs`: every byte `a` reaches is before every byte `b` does, as what is between them is a sum none
of whose factors is below 0. -/
def RangesApart (a b : Reach) : Prop :=
  ∃ gap : Poly, (∀ v, eval v gap = eval v b.start - eval v a.finish) ∧ Nonneg gap

theorem index_le {v : Env} (valid : v.Valid) {d : Fin 3} {bound : Option Int}
    (within : ∀ k, bound = some k → v (.thread d) ≤ k) : v (.thread d) ≤ eval v (indexOr d bound) := by
  cases bound with
  | some k => simpa [indexOr] using within k rfl
  | none =>
    have := valid.thread_lt d
    simp only [indexOr, eval_sub, eval_atom, eval_const]
    omega

/-- Along each axis, what a thread of `r` adds is no more than the furthest up, and no less than the furthest down. -/
theorem far_bounds {r : Reach} {v : Env} (valid : v.Valid) (of : r.Of v) (d : Fin 3) :
    r.steps.get d * v (.thread d) ≤ r.steps.get d * eval v (r.far true d) ∧
      r.steps.get d * eval v (r.far false d) ≤ r.steps.get d * v (.thread d) := by
  have least := of.least d
  have most := index_le valid (of.most d)
  rcases Int.lt_trichotomy (r.steps.get d) 0 with neg | zero | pos
  · have up : r.far true d = const (r.least.get d) := by
      simp [Reach.far, show ¬0 < r.steps.get d by omega]
    have down : r.far false d = indexOr d (r.most.get d) := by
      simp [Reach.far, show ¬0 < r.steps.get d by omega, show r.steps.get d ≠ 0 by omega]
    rw [up, down, eval_const]
    exact ⟨Int.mul_le_mul_of_nonpos_left (by omega) least, Int.mul_le_mul_of_nonpos_left (by omega) most⟩
  · simp [zero]
  · have up : r.far true d = indexOr d (r.most.get d) := by
      simp [Reach.far, pos, show r.steps.get d ≠ 0 by omega]
    have down : r.far false d = const (r.least.get d) := by
      simp [Reach.far, pos]
    rw [up, down, eval_const]
    exact ⟨Int.mul_le_mul_of_nonneg_left most (by omega), Int.mul_le_mul_of_nonneg_left least (by omega)⟩

theorem finish_le {a : Reach} {v : Env} (valid : v.Valid) (of : a.Of v) :
    a.address v + a.bytes ≤ eval v a.finish := by
  have := (far_bounds valid of 0).1
  have := (far_bounds valid of 1).1
  have := (far_bounds valid of 2).1
  simp only [Axes.get_zero, Axes.get_one, Axes.get_two] at *
  simp only [Reach.address, Reach.finish, Reach.along, index, eval_add, eval_mul, eval_const]
  omega

theorem start_le {b : Reach} {v : Env} (valid : v.Valid) (of : b.Of v) : eval v b.start ≤ b.address v := by
  have := (far_bounds valid of 0).2
  have := (far_bounds valid of 1).2
  have := (far_bounds valid of 2).2
  simp only [Axes.get_zero, Axes.get_one, Axes.get_two] at *
  simp only [Reach.address, Reach.start, Reach.along, index, eval_add, eval_mul, eval_const]
  omega

/-- `ranges` of `proof.rs`: the bytes of `a` all before those of `b` over the threads of a block, or all after them, as
what is between them is a sum none of whose factors is below 0, or one that the launch holds, as `holds` says. -/
inductive Ranges (holds : Poly → Prop) (a b : Reach) : Prop where
  | below (ranges : RangesApart a b)
  | above (ranges : RangesApart b a)
  | below_held (gap : holds (sub b.start a.finish))
  | above_held (gap : holds (sub a.start b.finish))

/-- Where `Ranges` says so, a thread making `a` and a thread making `b`, whose atoms agree but for their indices and
what a loop moves, the same thread or not, reach apart, on a launch that holds what `holds` says. -/
theorem ranges_sound {holds : Poly → Prop} {a b : Reach} {v w : Env} (ranges : Ranges holds a b)
    (still : a.Still ∧ b.Still) (valid : v.Valid) (valid' : w.Valid) (block : SameBlock v w)
    (launch : ∀ p, holds p → 0 ≤ eval v p) (of : a.Of v) (of' : b.Of w) :
    a.address v + a.bytes ≤ b.address w ∨ b.address w + b.bytes ≤ a.address v := by
  have shift : eval v b.shift = eval w b.shift :=
    eval_congr _ fun m hm x hx => block x (still.2 m hm x hx).1 (still.2 m hm x hx).2
  have threads : ∀ d, v (.launch (.threads d)) = w (.launch (.threads d)) := fun d => block _ (by simp) rfl
  have index' : ∀ d k, eval v (indexOr d k) = eval w (indexOr d k) := fun d k => by
    cases k <;> simp [indexOr, threads]
  have far : ∀ up d, eval v (b.far up d) = eval w (b.far up d) := fun up d => by
    simp only [Reach.far]
    split <;> simp [index']
  have : eval v b.finish = eval w b.finish := by
    simp only [Reach.finish, Reach.along, eval_add, eval_mul, eval_const, shift, far]
  have : eval v b.start = eval w b.start := by
    simp only [Reach.start, Reach.along, eval_add, eval_mul, eval_const, shift, far]
  have := finish_le valid of
  have := start_le valid of
  have := finish_le valid' of'
  have := start_le valid' of'
  cases ranges with
  | below r =>
    obtain ⟨gap, is, factors⟩ := r
    have := eval_nonneg valid.nonneg factors
    have := is v
    omega
  | above r =>
    obtain ⟨gap, is, factors⟩ := r
    have := eval_nonneg valid.nonneg factors
    have := is v
    omega
  | below_held gap =>
    have := launch _ gap
    simp only [eval_sub] at this
    omega
  | above_held gap =>
    have := launch _ gap
    simp only [eval_sub] at this
    omega

/-! ## Apart for each difference of two threads' indices -/

/-- The numbers from `lo` to `hi`. -/
def span (lo hi : Int) : List Int := (List.range (hi - lo + 1).toNat).map fun i : Nat => lo + i

theorem mem_span {lo hi x : Int} (low : lo ≤ x) (high : x ≤ hi) : x ∈ span lo hi := by
  simp only [span, List.mem_map, List.mem_range]
  exact ⟨(x - lo).toNat, by omega, by omega⟩

/-- `box_apart` of `proof.rs`: along `d`, the differences of the index of a thread making `a` less that of one making
`b` that the compares let them have, where `a`'s address moves along `d`, and 0 where it does not; none where a compare
keeps neither from the last of its block. -/
def Reach.gaps (a b : Reach) (d : Fin 3) : Option (List Int) :=
  if a.steps.get d = 0 then some [0]
  else
    match a.most.get d, b.most.get d with
    | some m, some n => some (span (a.least.get d - n) (m - b.least.get d))
    | _, _ => none

theorem mem_gaps {a b : Reach} {v w : Env} (of : a.Of v) (of' : b.Of w) {d : Fin 3} {xs : List Int}
    (h : a.gaps b d = some xs) : ∃ x ∈ xs, (a.steps.get d = 0 ∧ x = 0) ∨ x = v (.thread d) - w (.thread d) := by
  unfold Reach.gaps at h
  split at h
  · rename_i zero
    cases h
    exact ⟨0, by simp, Or.inl ⟨zero, rfl⟩⟩
  · split at h
    · rename_i m n hm hn
      cases h
      have := of.least d
      have := of.most d m hm
      have := of'.least d
      have := of'.most d n hn
      exact ⟨_, mem_span (by omega) (by omega), Or.inr rfl⟩
    · simp at h

/-- `box_apart` of `proof.rs`: whether `a` and `b`, whose addresses move by `a`'s steps both, and of which `a`'s is `d`
bytes past `b`'s for one thread, reach apart for two threads of a block by each difference of their indices that `gaps`
has, but none along each axis. -/
def boxApart (a b : Reach) (d : Int) : Bool :=
  match a.gaps b 0, a.gaps b 1, a.gaps b 2 with
  | some xs, some ys, some zs => xs.all fun x => ys.all fun y => zs.all fun z =>
    (x == 0 && y == 0 && z == 0) || decide (d + a.steps.x * x + a.steps.y * y + a.steps.z * z + a.bytes ≤ 0) ||
      decide (b.bytes ≤ d + a.steps.x * x + a.steps.y * y + a.steps.z * z)
  | _, _, _ => false

/-- Where `boxApart` says so, two threads of a block that differ, one making `a` and the other `b`, of one index along
each axis that the steps do not move along, reach apart. -/
theorem box_sound {a b : Reach} {v w : Env} {d : Int} (apart : boxApart a b d = true) (steps : a.steps = b.steps)
    (is : eval v a.shift - eval w b.shift = d) (of : a.Of v) (of' : b.Of w)
    (fixed : ∀ e, a.steps.get e = 0 → v (.thread e) = w (.thread e)) (others : ∃ e, v (.thread e) ≠ w (.thread e)) :
    a.address v + a.bytes ≤ b.address w ∨ b.address w + b.bytes ≤ a.address v := by
  unfold boxApart at apart
  rcases h0 : a.gaps b 0 with _ | xs <;> rcases h1 : a.gaps b 1 with _ | ys <;>
    rcases h2 : a.gaps b 2 with _ | zs <;> simp only [h0, h1, h2, Bool.false_eq_true] at apart
  obtain ⟨x, hx, ex⟩ := mem_gaps of of' h0
  obtain ⟨y, hy, ey⟩ := mem_gaps of of' h1
  obtain ⟨z, hz, ez⟩ := mem_gaps of of' h2
  have := List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 apart x hx) y hy) z hz
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at this
  have fx := fixed 0
  have fy := fixed 1
  have fz := fixed 2
  simp only [Axes.get_zero, Axes.get_one, Axes.get_two] at ex ey ez fx fy fz
  have px : a.steps.x * x = a.steps.x * (v (.thread 0) - w (.thread 0)) := by
    rcases ex with ⟨zero, -⟩ | rfl
    · simp [zero]
    · rfl
  have py : a.steps.y * y = a.steps.y * (v (.thread 1) - w (.thread 1)) := by
    rcases ey with ⟨zero, -⟩ | rfl
    · simp [zero]
    · rfl
  have pz : a.steps.z * z = a.steps.z * (v (.thread 2) - w (.thread 2)) := by
    rcases ez with ⟨zero, -⟩ | rfl
    · simp [zero]
    · rfl
  have moved : a.address v - b.address w = d + a.steps.x * (v (.thread 0) - w (.thread 0)) +
      a.steps.y * (v (.thread 1) - w (.thread 1)) + a.steps.z * (v (.thread 2) - w (.thread 2)) := by
    simp only [Reach.address, index, ← steps, Int.mul_sub]
    omega
  rcases this with (⟨⟨rfl, rfl⟩, rfl⟩ | below) | above
  · have sx : v (.thread 0) = w (.thread 0) := by
      rcases ex with ⟨zero, -⟩ | is_x
      · exact fx zero
      · omega
    have sy : v (.thread 1) = w (.thread 1) := by
      rcases ey with ⟨zero, -⟩ | is_y
      · exact fy zero
      · omega
    have sz : v (.thread 2) = w (.thread 2) := by
      rcases ez with ⟨zero, -⟩ | is_z
      · exact fz zero
      · omega
    obtain ⟨e, differ⟩ := others
    have : e = 0 ∨ e = 1 ∨ e = 2 := by omega
    rcases this with rfl | rfl | rfl <;> contradiction
  · omega
  · omega

/-! ## The rule -/

/-- The threads of a block along `d`: a number of the launch's. -/
def threadsAlong (d : Fin 3) : Poly := atom (.launch (.threads d))

/-- Two threads of a block have one index along `e` where a block has one thread along it, on a launch that holds what
`holds` says, or where the compares keep the threads making `a` and `b` to one index there, the same. -/
theorem alike {holds : Poly → Prop} {a b : Reach} {v w : Env} {e : Fin 3} (valid : v.Valid) (valid' : w.Valid)
    (block : SameBlock v w) (launch : ∀ p, holds p → 0 ≤ eval v p) (of : a.Of v) (of' : b.Of w)
    (one : holds (sub (const 1) (threadsAlong e)) ∨
      (a.pinned e = true ∧ b.pinned e = true ∧ a.least.get e = b.least.get e)) :
    v (.thread e) = w (.thread e) := by
  rcases one with one | ⟨pa, pb, least⟩
  · have := launch _ one
    simp only [eval_sub, eval_const, threadsAlong, eval_atom] at this
    have := valid.thread_lt e
    have := valid'.thread_lt e
    have := valid.nonneg (.thread e)
    have := valid'.nonneg (.thread e)
    have : v (.launch (.threads e)) = w (.launch (.threads e)) := block _ (by simp) rfl
    omega
  · simp only [Reach.pinned, beq_iff_eq] at pa pb
    have := of.least e
    have := of.most e _ pa
    have := of'.least e
    have := of'.most e _ pb
    omega

/-- `meet` says no: two variables; one thread that makes both, as along each axis a block has one thread or both
accesses are made at one index; or addresses that no loop moves, apart for each two threads by their distance, by each
difference of their indices, or by their ranges. The distance is along an index that has, along each axis, a step that
is past all that the threads of a block add along the axes of smaller ones, as the launch holds, `holds` says; along an
axis of no step, of the distance or of each difference, one thread, or one index both accesses are made at. -/
inductive Apart (holds : Poly → Prop) (a b : Reach) : Prop where
  | variables (differ : a.array ≠ b.array)
  | one (along : ∀ e, holds (sub (const 1) (threadsAlong e)) ∨
      (a.pinned e = true ∧ b.pinned e = true ∧ a.least.get e = b.least.get e))
  | distance (still : a.Still ∧ b.Still) (d u : Int) (k : Axes Int) (steps : a.steps = b.steps)
      (flat : flat a.steps = some (u, k)) (is : ∀ v, eval v a.shift - eval v b.shift = d)
      (nest : ∀ e f, e ≠ f → 0 < k.get e → k.get e ≤ k.get f →
        holds (sub (const (k.get f)) (mul (const (k.get e)) (threadsAlong e))))
      (fixed : ∀ e, k.get e = 0 → holds (sub (const 1) (threadsAlong e)) ∨
        (a.pinned e = true ∧ b.pinned e = true ∧ a.least.get e = b.least.get e))
      (apart : distanceApart (a.line u k) (b.line u k) d = true)
  | box (still : a.Still ∧ b.Still) (d : Int) (steps : a.steps = b.steps)
      (is : ∀ v, eval v a.shift - eval v b.shift = d)
      (fixed : ∀ e, a.steps.get e = 0 → holds (sub (const 1) (threadsAlong e)) ∨
        (a.pinned e = true ∧ b.pinned e = true ∧ a.least.get e = b.least.get e))
      (apart : boxApart a b d = true)
  | ranges (still : a.Still ∧ b.Still) (ranges : Ranges holds a b)

/-- Two threads of one block that differ in their index along some axis, one making `a` and the other `b`, accesses
that are apart, reach no byte of one variable both, on a launch that holds what `holds` says. -/
theorem shared_apart {holds : Poly → Prop} {a b : Reach} {v w : Env} (apart : Apart holds a b) (valid : v.Valid)
    (valid' : w.Valid) (block : SameBlock v w) (launch : ∀ p, holds p → 0 ≤ eval v p) (of : a.Of v) (of' : b.Of w)
    (others : ∃ d, v (.thread d) ≠ w (.thread d)) (same : a.array = b.array) :
    a.address v + a.bytes ≤ b.address w ∨ b.address w + b.bytes ≤ a.address v := by
  have shifts : ∀ r : Reach, r.Still → eval v r.shift = eval w r.shift := fun r still =>
    eval_congr _ fun m hm x hx => block x (still m hm x hx).1 (still m hm x hx).2
  have threads : ∀ d, v (.launch (.threads d)) = w (.launch (.threads d)) := fun d => block _ (by simp) rfl
  cases apart with
  | variables differ => exact absurd same differ
  | one along =>
    obtain ⟨e, differ⟩ := others
    exact absurd (alike valid valid' block launch of of' (along e)) differ
  | distance still d u k steps flat' is nest fixed apart =>
    obtain ⟨scaled, nonneg⟩ := flat_sound flat'
    have unequal : index k v ≠ index k w := by
      refine index_ne valid valid' threads nonneg (fun e f ef pos le => ?_)
        (fun e zero => alike valid valid' block launch of of' (fixed e zero)) others
      have := launch _ (nest e f ef pos le)
      simp only [eval_sub, eval_const, eval_mul, threadsAlong, eval_atom] at this
      omega
    refine Classical.byContradiction fun meet => ?_
    have moved : a.address v - b.address w = d + u * (index k v - index k w) := by
      have := is v
      have := shifts b still.2
      have av : index a.steps v = u * index k v := scaled v
      have bw : index b.steps w = u * index k w := by rw [← steps]; exact scaled w
      simp only [Reach.address, av, bw, Int.mul_sub]
      omega
    have low := line_least (u := u) of nonneg
    have low' := line_least (u := u) of' nonneg
    exact distance_sound apart low (line_most (u := u) of nonneg) low' (line_most (u := u) of' nonneg) unequal
      (by simp only [Reach.line]; omega) (by simp only [Reach.line]; omega)
  | box still d steps is fixed apart =>
    refine box_sound apart steps ?_ of of' (fun e zero => alike valid valid' block launch of of' (fixed e zero)) others
    have := is v
    have := shifts b still.2
    omega
  | ranges still ranges => exact ranges_sound ranges still valid valid' block launch of of'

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
