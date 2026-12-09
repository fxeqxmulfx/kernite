/-
The rules by which kernite's proof (`crates/compile/src/proof.rs`) keeps each access of a thread inside its memory, at
its alignment, and each number it works out exact: the most and the least a number is over a launch, what a compare
says, what a number is taken for by the compares, and what is left for the launcher to check on the host.
-/
import Kernite.Poly

namespace Kernite
open Poly

/-! ## The most and the least over a launch -/

/-- The most an atom is over the threads of a launch: GUIDE.md, "A safe GPU kernel", "the thread's index in its block,
the block's in its grid, the sizes of both", and the block's rank in its cluster. -/
def upper : Atom → Poly
  | .thread d => sub (atom (.launch (.threads d))) (const 1)
  | .block d => sub (atom (.launch (.blocks d))) (const 1)
  | .rank => sub (atom (.launch .cluster)) (const 1)
  | a => atom a

/-- The most a product of atoms is, none of them moving. -/
def uppers : List Atom → Poly
  | [] => const 1
  | a :: as => mul (upper a) (uppers as)

/-- What a monomial is taken for in the most, or the least, a sum is: itself where no thread differs in it; 0 where
that is further the way asked; and else its factor times the most its atoms are, which a moving atom has none of. -/
def boundMonomial (high : Bool) (m : Monomial) : Option Poly :=
  if m.atoms.all (fun a => !a.varies) then some [m]
  else if decide (0 < m.coef) != high then some []
  else if m.atoms.any Atom.moves then none
  else some (mul (const m.coef) (uppers m.atoms))

/-- The most (`high`) or the least that `p` is over every thread of a launch: `bound` of `proof.rs`. -/
def bound (high : Bool) : Poly → Option Poly
  | [] => some []
  | m :: p => (boundMonomial high m).bind fun a => (bound high p).map fun b => add a b

theorem le_upper {v : Env} (h : v.Valid) {a : Atom} : v a ≤ eval v (upper a) := by
  cases a with
  | thread d => have := h.thread_lt d; simp [upper]; omega
  | block d => have := h.block_lt d; simp [upper]; omega
  | launch q => simp [upper]
  | rounds h => simp [upper]
  | moving k => simp [upper]
  | common k => simp [upper]
  | rank => have := h.rank_lt; simp [upper]; omega

theorem product_le_uppers {v : Env} (h : v.Valid) (as : List Atom) : product v as ≤ eval v (uppers as) := by
  induction as with
  | nil => simp [uppers, product]
  | cons a as ih =>
    simp only [uppers, eval_mul, product]
    exact Int.mul_le_mul (le_upper h) ih (product_nonneg h.nonneg as) (Int.le_trans (h.nonneg a) (le_upper h))

theorem boundMonomial_le {v : Env} (h : v.Valid) {high : Bool} {m : Monomial} {q : Poly}
    (hq : boundMonomial high m = some q) :
    if high then m.coef * product v m.atoms ≤ eval v q else eval v q ≤ m.coef * product v m.atoms := by
  have nonneg := product_nonneg h.nonneg m.atoms
  have most := product_le_uppers h m.atoms
  unfold boundMonomial at hq
  split at hq
  · cases hq; cases high <;> simp
  split at hq
  · rename_i differ
    cases hq
    cases high with
    | false =>
      have : 0 < m.coef := by simpa using differ
      simpa using Int.mul_nonneg (Int.le_of_lt this) nonneg
    | true =>
      have : m.coef ≤ 0 := by simpa using differ
      simpa using Int.mul_nonpos_of_nonpos_of_nonneg this nonneg
  split at hq
  · cases hq
  · rename_i same _
    cases hq
    cases high with
    | false =>
      have : m.coef ≤ 0 := by simpa using same
      simpa using Int.mul_le_mul_of_nonpos_left this most
    | true =>
      have : 0 < m.coef := by simpa using same
      simpa using Int.mul_le_mul_of_nonneg_left most (Int.le_of_lt this)

/-- The least that [`bound`] says is not more than the number is for any thread, and the most not less. -/
theorem bound_le {v : Env} (h : v.Valid) {high : Bool} {p q : Poly} (hq : bound high p = some q) :
    if high then eval v p ≤ eval v q else eval v q ≤ eval v p := by
  induction p generalizing q with
  | nil => cases hq; cases high <;> simp
  | cons m p ih =>
    simp only [bound, Option.bind_eq_some_iff, Option.map_eq_some_iff] at hq
    obtain ⟨a, ha, b, hb, rfl⟩ := hq
    have one := boundMonomial_le h ha
    have rest := ih hb
    cases high <;> simp only [Bool.false_eq_true, ↓reduceIte, eval_add, eval_cons] at one rest ⊢ <;> omega

/-! ## What a compare says -/

/-- How `setp` compares two numbers, as unsigned ones: GUIDE.md, "A safe GPU kernel", "what keeps it inside the memory
is a compare: the threads whose index is not below `n` end". -/
inductive Cmp where
  | lt | le | gt | ge | eq | ne

def Cmp.holds : Cmp → Int → Int → Bool
  | .lt, a, b => decide (a < b)
  | .le, a, b => decide (a ≤ b)
  | .gt, a, b => decide (b < a)
  | .ge, a, b => decide (b ≤ a)
  | .eq, a, b => decide (a = b)
  | .ne, a, b => decide (a ≠ b)

/-- A number not below 0 where `l c r` holds, if `taken`, and where it does not, if not: `Cmp::fact` of `proof.rs`.
`==` and `!=` say none. -/
def Cmp.fact (c : Cmp) (l r : Poly) (taken : Bool) : Option Poly :=
  match c, taken with
  | .lt, true | .ge, false => some (sub (sub r l) (const 1))
  | .le, true | .gt, false => some (sub r l)
  | .gt, true | .le, false => some (sub (sub l r) (const 1))
  | .ge, true | .lt, false => some (sub l r)
  | .eq, _ | .ne, _ => none

theorem Cmp.fact_sound {v : Env} {c : Cmp} {l r f : Poly} {taken : Bool}
    (said : c.holds (eval v l) (eval v r) = taken) (hf : c.fact l r taken = some f) : 0 ≤ eval v f := by
  cases c <;> cases taken <;> simp [Cmp.fact] at hf <;> subst hf <;> simp [Cmp.holds] at said ⊢ <;> omega

/-! ## Numbers taken out by the compares -/

/-- A multiplier that no thread makes negative: none of its factors is below 0. -/
def Nonneg (q : Poly) : Prop := ∀ m ∈ q, 0 ≤ m.coef

theorem eval_nonneg {v : Env} (h : ∀ a, 0 ≤ v a) {q : Poly} (hq : Nonneg q) : 0 ≤ eval v q := by
  induction q with
  | nil => simp
  | cons m q ih =>
    have one := Int.mul_nonneg (hq m (by simp)) (product_nonneg h m.atoms)
    have rest := ih fun n hn => hq n (by simp [hn])
    simp only [eval_cons]
    omega

/-- `r` is what `s` is taken for where `facts` hold: by the least it is over a launch; by taking a fact out of it some
times; by taking a monomial whose factor is not above 0 for its factor times the most its atoms are; or by writing it
another way that is the same number, as kernite's sums, which add like terms together, are. `least` of `proof.rs` is
one way to search these. GUIDE.md, "A safe GPU kernel": "kernite knows that a thread that goes on has `i < n`". -/
inductive Least (facts : List Poly) : Poly → Poly → Prop where
  | same {s s' r : Poly} (equal : ∀ v : Env, eval v s' = eval v s) (h : Least facts s' r) : Least facts s r
  | bound {s r : Poly} (h : bound false s = some r) : Least facts s r
  | fact {s r f q : Poly} (hf : f ∈ facts) (hq : Nonneg q) (h : Least facts (sub s (mul q f)) r) : Least facts s r
  | most {s r : Poly} (m : Monomial) (hm : m.coef ≤ 0) (still : m.atoms.any Atom.moves = false)
      (h : Least facts (add (sub s [m]) (mul (const m.coef) (uppers m.atoms))) r) : Least facts s r

theorem least_le {v : Env} (h : v.Valid) {facts : List Poly} (held : ∀ f ∈ facts, 0 ≤ eval v f) {s r : Poly}
    (least : Least facts s r) : eval v r ≤ eval v s := by
  induction least with
  | same equal _ ih => rw [← equal v]; exact ih
  | bound hb => simpa using bound_le h hb
  | fact hf hq _ ih =>
    have := Int.mul_nonneg (eval_nonneg h.nonneg hq) (held _ hf)
    simp only [eval_sub, eval_mul] at ih
    omega
  | most m hm _ _ ih =>
    have := Int.mul_le_mul_of_nonpos_left hm (product_le_uppers h m.atoms)
    simp only [eval_add, eval_sub, eval_mul, eval_const, eval_cons, eval_nil] at ih
    omega

/-! ## What holds on every launch -/

/-- A product with each count of threads or blocks, which is 1 at least where a thread runs, written as 1 and more:
the count it keeps is of those past the first. -/
def shiftedProduct : List Atom → Poly
  | [] => const 1
  | .launch (.threads d) :: as => mul (add (atom (.launch (.threads d))) (const 1)) (shiftedProduct as)
  | .launch (.blocks d) :: as => mul (add (atom (.launch (.blocks d))) (const 1)) (shiftedProduct as)
  | a :: as => mul (atom a) (shiftedProduct as)

def shift : Poly → Poly
  | [] => []
  | m :: p => add (mul (const m.coef) (shiftedProduct m.atoms)) (shift p)

/-- Each count of threads or blocks less 1: what `shift` takes it for. -/
def less (v : Env) : Env
  | .launch (.threads d) => v (.launch (.threads d)) - 1
  | .launch (.blocks d) => v (.launch (.blocks d)) - 1
  | a => v a

theorem eval_shiftedProduct (v : Env) (as : List Atom) : eval (less v) (shiftedProduct as) = product v as := by
  induction as with
  | nil => simp [shiftedProduct, product]
  | cons a as ih =>
    cases a with
    | launch q => cases q <;> simp [shiftedProduct, less, product, ih, Int.sub_add_cancel]
    | _ => simp [shiftedProduct, less, product, ih]

theorem eval_shift (v : Env) (p : Poly) : eval (less v) (shift p) = eval v p := by
  induction p with
  | nil => rfl
  | cons m p ih => simp [shift, eval_shiftedProduct, ih]

theorem less_nonneg {v : Env} (h : v.Valid) : ∀ a, 0 ≤ less v a := by
  intro a
  cases a with
  | launch q =>
    cases q with
    | threads d => have := h.thread_lt d; have := h.nonneg (.thread d); simp only [less]; omega
    | blocks d => have := h.block_lt d; have := h.nonneg (.block d); simp only [less]; omega
    | _ => exact h.nonneg _
  | _ => exact h.nonneg _

/-- `always` of `proof.rs`: a number none of whose factors is below 0, once each count of threads or blocks is taken
for 1 and as many more, is not below 0 on any launch that runs a thread. A condition that holds so is left out. -/
theorem always_nonneg {v : Env} (h : v.Valid) {p : Poly} (hp : Nonneg (shift p)) : 0 ≤ eval v p := by
  rw [← eval_shift v p]
  exact eval_nonneg (less_nonneg h) hp

/-- GUIDE.md, "A safe GPU kernel": "what the axes before one add stays within one step of it, which the compares keep,
`col < cols` here, or the steps themselves do". A number taken for one that holds on every launch, as `always` says,
is not below 0 for any thread. -/
theorem always_sound {v : Env} (h : v.Valid) {facts : List Poly} (held : ∀ f ∈ facts, 0 ≤ eval v f) {p r : Poly}
    (least : Least facts p r) (holds : Nonneg (shift r)) : 0 ≤ eval v p :=
  Int.le_trans (always_nonneg h holds) (least_le h held least)

/-- GUIDE.md, "A safe GPU kernel": "the launch holds it where one of them holds". Each bound the search keeps is one
`s` is taken for, so a launch that holds any of them has `s` not below 0. -/
theorem any_sound {v : Env} (h : v.Valid) {facts : List Poly} (held : ∀ f ∈ facts, 0 ≤ eval v f) {s : Poly}
    {bounds : List Poly} (found : ∀ r ∈ bounds, Least facts s r) (one : ∃ r ∈ bounds, 0 ≤ eval v r) :
    0 ≤ eval v s := by
  obtain ⟨r, among, holds⟩ := one
  exact Int.le_trans holds (least_le h held (found r among))

/-- `covers` of `proof.rs`: where `a` less `b` holds on every launch, a launch that holds `b` holds `a` too. So a
condition of one bound or another is left out where a launch holds what covers one of them anyway. -/
theorem covers_sound {v : Env} (h : v.Valid) {a b : Poly} (more : Nonneg (shift (sub a b))) (holds : 0 ≤ eval v b) :
    0 ≤ eval v a := by
  have := always_nonneg h more
  simp only [eval_sub] at this
  omega

/-- `strongest` of `proof.rs`: of conditions of one bound or another, `as` is left out where another, `bs`, has each of
its bounds covered by one of those of `as`, as `covers_sound` has it: a launch that holds one of `bs` holds one of
`as`. So is a condition of one bound alone that another covers, as `bs` and `as` of one bound each. -/
theorem either_covers_sound {v : Env} (h : v.Valid) {as bs : List Poly}
    (more : ∀ b ∈ bs, ∃ a ∈ as, Nonneg (shift (sub a b))) (holds : ∃ b ∈ bs, 0 ≤ eval v b) :
    ∃ a ∈ as, 0 ≤ eval v a := by
  obtain ⟨b, member, held⟩ := holds
  obtain ⟨a, among, cover⟩ := more b member
  exact ⟨a, among, covers_sound h cover held⟩

/-! ## What the launcher checks -/

/-- A number that no thread of a launch differs in, which is what a condition on the launch is over: GUIDE.md, "A safe
GPU kernel", "What it cannot know, because the launch gives it, is left as a condition on the launch". -/
def LaunchOnly (p : Poly) : Prop := ∀ m ∈ p, ∀ a ∈ m.atoms, a.varies = false

/-- Two threads of one launch give each number of the launch the same value. -/
def SameLaunch (v w : Env) : Prop := ∀ q, v (.launch q) = w (.launch q)

theorem eval_launchOnly {v w : Env} (same : SameLaunch v w) {p : Poly} (only : LaunchOnly p) :
    eval v p = eval w p := by
  refine eval_congr p fun m hm a ha => ?_
  cases a with
  | launch q => exact same q
  | thread d => exact absurd (only m hm _ ha) (by simp [Atom.varies])
  | block d => exact absurd (only m hm _ ha) (by simp [Atom.varies])
  | rounds h => exact absurd (only m hm _ ha) (by simp [Atom.varies])
  | moving k => exact absurd (only m hm _ ha) (by simp [Atom.varies])
  | rank => exact absurd (only m hm _ ha) (by simp [Atom.varies])
  | common k => exact absurd (only m hm _ ha) (by simp [Atom.varies])

/-- `g * q + c >= 0` is `q + floor(c / g) >= 0`: how kernite writes each condition once. -/
theorem need_divided {g q c : Int} (hg : 0 < g) : 0 ≤ g * q + c ↔ 0 ≤ q + c / g := by
  have key := Int.le_ediv_iff_mul_le (a := -q) (b := c) hg
  rw [Int.neg_mul, Int.mul_comm] at key
  omega

/-- Of two conditions that differ in their constant alone, the one with the least says both. -/
theorem need_least {q c c' : Int} (le : c ≤ c') (holds : 0 ≤ q + c) : 0 ≤ q + c' := by omega

/-! ## Inside the memory -/

/-- The bytes of the memory that pointer parameter `p` is lent, whose elements are `size` bytes each: GUIDE.md, "A safe
GPU kernel", "inside the memory the launcher lent for it". -/
def lent (p : Nat) (size : Int) : Poly := [⟨size, [.launch (.len p)]⟩]

/-- GUIDE.md, "A safe GPU kernel": "that the memory lent for a pointer has the elements the kernel reaches,
`x.len() >= n` for `saxpy`". An access of `bytes` at `a` bytes from a pointer is inside its memory where what `a` and
the room after the access are taken for are not below 0: `Proof::inside` of `proof.rs`. -/
theorem inside_sound {v : Env} (h : v.Valid) {facts : List Poly} (held : ∀ f ∈ facts, 0 ≤ eval v f)
    {a low high : Poly} {p : Nat} {size bytes : Int}
    (hlow : Least facts a low) (hhigh : Least facts (sub (sub (lent p size) a) (const bytes)) high)
    (low_holds : 0 ≤ eval v low) (high_holds : 0 ≤ eval v high) :
    0 ≤ eval v a ∧ eval v a + bytes ≤ size * v (.launch (.len p)) := by
  have below := least_le h held hlow
  have above := least_le h held hhigh
  simp only [eval_sub, eval_const, lent, eval_cons, eval_nil, product, Int.mul_one, Int.add_zero] at above
  omega

/-! ## Numbers that do not wrap -/

/-- GUIDE.md, "A safe GPU kernel": "that no number the kernel works out wraps". A number that arithmetic of `bits`
bits works out is what the register holds where what it and the room above it are taken for are not below 0:
`Conditions::fits` of `proof.rs`. -/
theorem fits_sound {v : Env} (h : v.Valid) {facts : List Poly} (held : ∀ f ∈ facts, 0 ≤ eval v f)
    {p low high : Poly} {bits : Nat}
    (hlow : Least facts p low) (hhigh : Least facts (sub (const (2 ^ bits - 1)) p) high)
    (low_holds : 0 ≤ eval v low) (high_holds : 0 ≤ eval v high) : eval v p % 2 ^ bits = eval v p := by
  have below := least_le h held hlow
  have above := least_le h held hhigh
  simp only [eval_sub, eval_const] at above
  exact Int.emod_eq_of_lt (by omega) (by omega)

/-- GUIDE.md, "A safe GPU kernel": "kernite follows whole numbers ... by `mov`, `add`, `sub`, `mul`, `mad`, `shl`". A
register holds what arithmetic of its width makes: of numbers it holds exactly, the exact sum, difference and product,
taken by the width, which is the exact one where that fits. -/
theorem register_arithmetic (a b m : Int) :
    ((a % m) + (b % m)) % m = (a + b) % m ∧ ((a % m) - (b % m)) % m = (a - b) % m
      ∧ ((a % m) * (b % m)) % m = (a * b) % m :=
  ⟨(Int.add_emod a b m).symm, (Int.sub_emod a b m).symm, (Int.mul_emod a b m).symm⟩

/-! ## Alignment and whole elements -/

/-- GUIDE.md, "A safe GPU kernel": "at a multiple of the bytes it moves". A pointer's memory is at a multiple of
`align` bytes, and each factor of the offset is a multiple of the bytes moved, which `align` is too. -/
theorem aligned_sound {v : Env} {base align moved : Int} {offset : Poly} (laid : align ∣ base)
    (asked : moved ∣ align) (factors : ∀ m ∈ offset, moved ∣ m.coef) : (base + eval v offset) % moved = 0 :=
  Int.emod_eq_zero_of_dvd (Int.dvd_add (Int.dvd_trans asked laid) (dvd_eval offset factors))

/-- GUIDE.md, "A safe GPU kernel": "of whole elements, one for each of its scalars". An address at a multiple of the
bytes moved, which are whole elements of `size` bytes, is at the start of an element. -/
theorem whole_elements {size moved offset : Int} (elements : size ∣ moved) (at_one : moved ∣ offset) :
    size ∣ offset := Int.dvd_trans elements at_one

/-! ## The threads of the grid -/

/-- GUIDE.md, "A safe GPU kernel": "so that `ctaid.x * ntid.x + tid.x` numbers each of them apart in 32 bits". -/
theorem grid_numbers_apart {threads b t b' t' : Int} (t_low : 0 ≤ t) (t_high : t < threads) (t'_low : 0 ≤ t')
    (t'_high : t' < threads) (same : b * threads + t = b' * threads + t') : b = b' ∧ t = t' := by
  have pos : 0 < threads := by omega
  have div : ∀ x y : Int, 0 ≤ y → y < threads → (x * threads + y) / threads = x := by
    intro x y low high
    rw [Int.add_comm, Int.add_mul_ediv_right _ _ (by omega), Int.ediv_eq_zero_of_lt low high, Int.zero_add]
  have blocks : b = b' := by rw [← div b t t_low t_high, same, div b' t' t'_low t'_high]
  subst blocks
  exact ⟨rfl, by omega⟩

theorem grid_numbers_fit {threads blocks b t : Int} (t_low : 0 ≤ t) (t_high : t < threads) (b_low : 0 ≤ b)
    (b_high : b < blocks) (grid : threads * blocks ≤ 2 ^ 32 - 1) :
    0 ≤ b * threads + t ∧ b * threads + t < 2 ^ 32 := by
  have pos : 0 ≤ threads := by omega
  have low := Int.mul_nonneg b_low pos
  have high : (b + 1) * threads ≤ blocks * threads := Int.mul_le_mul_of_nonneg_right (by omega) pos
  rw [Int.add_mul, Int.one_mul, Int.mul_comm blocks] at high
  omega

end Kernite
