/-
How Lean checks what kernite proved of one kernel, which kernite writes as a certificate on request: numbers as one
form, so that two of them are told alike; whether a number is not below 0 where the facts of a place hold, which is
searched for as `least` of `crates/compile/src/proof.rs` does, and checked by the rules of `Bounds.lean`; and whether
the conditions that the launcher checks say it. A certificate's checks are run as compiled code, by `#eval`: where they
all hold, this library's theorems, `Grid.sound` and `Registers.proved`, say that the kernel is safe, but Lean's kernel
checks no theorem of the certificate itself, and what its run says is trusted as Lean's compiler and runtime are.
-/
import Kernite.Bounds

namespace Kernite
open Poly

deriving instance DecidableEq for Monomial

namespace Check

theorem any_get {α : Type} {p : α → Bool} {o : Option α} (h : o.any p = true) : ∃ x, o = some x ∧ p x = true := by
  cases o with
  | none => simp at h
  | some x => exact ⟨x, rfl, by simpa using h⟩

/-! ## One form -/

/-- Where an atom comes among the atoms of a product. -/
def key : Atom → Nat × Nat
  | .thread d => (0, d.val)
  | .block d => (1, d.val)
  | .launch (.threads d) => (2, d.val)
  | .launch (.blocks d) => (3, d.val)
  | .launch (.param i) => (4, i)
  | .launch (.len i) => (5, i)
  | .launch .shared => (6, 0)
  | .rounds h => (7, h)
  | .moving k => (8, k)
  | .launch .cluster => (9, 0)
  | .rank => (10, 0)
  | .common k => (11, k)

def before (a b : Atom) : Bool := (key a).1 < (key b).1 || ((key a).1 == (key b).1 && (key a).2 ≤ (key b).2)

def insertAtom (a : Atom) : List Atom → List Atom
  | [] => [a]
  | b :: as => if before a b then a :: b :: as else b :: insertAtom a as

def sortAtoms : List Atom → List Atom
  | [] => []
  | a :: as => insertAtom a (sortAtoms as)

/-- `m` added to the term of `p` that has its atoms, or after them all. -/
def insertTerm (m : Monomial) : Poly → Poly
  | [] => [m]
  | n :: p => if m.atoms = n.atoms then ⟨m.coef + n.coef, n.atoms⟩ :: p else n :: insertTerm m p

def collect : Poly → Poly
  | [] => []
  | m :: p => insertTerm ⟨m.coef, sortAtoms m.atoms⟩ (collect p)

/-- `p` with the atoms of each product in order, one term for each product, and none whose factor is 0. -/
def norm (p : Poly) : Poly := (collect p).filter fun m => m.coef != 0

theorem product_insert (v : Env) (a : Atom) (as : List Atom) :
    product v (insertAtom a as) = v a * product v as := by
  induction as with
  | nil => rfl
  | cons b as ih =>
    unfold insertAtom
    split
    · rfl
    · simp only [product, ih]
      exact Int.mul_left_comm _ _ _

theorem product_sort (v : Env) (as : List Atom) : product v (sortAtoms as) = product v as := by
  induction as with
  | nil => rfl
  | cons a as ih => rw [sortAtoms, product_insert, ih]; rfl

theorem eval_insertTerm (v : Env) (m : Monomial) (p : Poly) :
    eval v (insertTerm m p) = m.coef * product v m.atoms + eval v p := by
  induction p with
  | nil => rfl
  | cons n p ih =>
    unfold insertTerm
    split
    · rename_i same
      simp only [eval_cons, same, Int.add_mul]
      omega
    · simp only [eval_cons, ih]
      omega

theorem eval_collect (v : Env) (p : Poly) : eval v (collect p) = eval v p := by
  induction p with
  | nil => rfl
  | cons m p ih => simp only [collect, eval_insertTerm, product_sort, ih, eval_cons]

theorem eval_nonzero (v : Env) (p : Poly) : eval v (p.filter fun m => m.coef != 0) = eval v p := by
  induction p with
  | nil => rfl
  | cons m p ih =>
    rw [List.filter_cons]
    split
    · simp only [eval_cons, ih]
    · rename_i zero
      have : m.coef = 0 := by simpa using zero
      simp only [eval_cons, ih, this, Int.zero_mul, Int.zero_add]

@[simp] theorem eval_norm (v : Env) (p : Poly) : eval v (norm p) = eval v p := by
  rw [norm, eval_nonzero, eval_collect]

/-- Whether `p` is 0, whatever its atoms are. -/
def isZero (p : Poly) : Bool := (norm p).isEmpty

theorem eval_isZero {v : Env} {p : Poly} (h : isZero p = true) : eval v p = 0 := by
  have : norm p = [] := by simpa [isZero] using h
  rw [← eval_norm, this]
  rfl

/-- Whether no factor of `p` is below 0. -/
def nonneg (p : Poly) : Bool := (norm p).all fun m => decide (0 ≤ m.coef)

theorem eval_nonneg_of {v : Env} (h : ∀ a, 0 ≤ v a) {p : Poly} (hp : nonneg p = true) : 0 ≤ eval v p := by
  rw [← eval_norm]
  refine eval_nonneg h fun m hm => ?_
  simpa using List.all_eq_true.1 hp m hm

/-- Whether no thread differs in `p` from another. -/
def launchOnly (p : Poly) : Bool := (norm p).all fun m => m.atoms.all fun a => !a.varies

theorem eval_only {v w : Env} (same : SameLaunch v w) {p : Poly} (only : launchOnly p = true) :
    eval v p = eval w p := by
  rw [← eval_norm v, ← eval_norm w]
  refine eval_launchOnly same fun m hm a ha => ?_
  simpa using List.all_eq_true.1 (List.all_eq_true.1 only m hm) a ha

/-! ## What the launcher checks says -/

/-- Whether the atom is how many threads a block has, or how many blocks the grid has, which is 1 at least in any launch
that runs a thread. -/
def isSize : Atom → Bool
  | .launch (.threads _) | .launch (.blocks _) => true
  | _ => false

/-- What is 1 less than each size of `v`. -/
def lessOne (v : Env) : Env := fun a => if isSize a then v a - 1 else v a

/-- The product of `as`, where each size is 1 more than what the atom stands for. -/
def shiftedProduct : List Atom → Poly
  | [] => const 1
  | a :: as => mul (if isSize a then add (atom a) (const 1) else atom a) (shiftedProduct as)

/-- `p` as a number of what is 1 less than each size: `always` of `proof.rs`. -/
def shifted : Poly → Poly
  | [] => []
  | m :: p => add (mul (const m.coef) (shiftedProduct m.atoms)) (shifted p)

theorem eval_shiftedProduct (v : Env) (as : List Atom) :
    eval (lessOne v) (shiftedProduct as) = product v as := by
  induction as with
  | nil => simp [shiftedProduct, product]
  | cons a as ih =>
    simp only [shiftedProduct, eval_mul, ih, product]
    congr 1
    cases size : isSize a <;> simp [lessOne, size]

theorem eval_shifted (v : Env) (p : Poly) : eval (lessOne v) (shifted p) = eval v p := by
  induction p with
  | nil => rfl
  | cons m p ih => simp only [shifted, eval_add, eval_mul, eval_const, eval_shiftedProduct, ih, eval_cons]

/-- The numbers of a launch that runs a thread: none below 0, and no size below 1. -/
structure Runs (v : Env) : Prop where
  nonneg : ∀ a, 0 ≤ v a
  sizes : ∀ a, isSize a = true → 1 ≤ v a

/-- Whether `p` is not below 0 on any launch that runs a thread. -/
def holds (p : Poly) : Bool := nonneg (shifted p)

theorem holds_sound {v : Env} (runs : Runs v) {p : Poly} (is : holds p = true) : 0 ≤ eval v p := by
  rw [← eval_shifted]
  refine eval_nonneg_of (fun a => ?_) is
  unfold lessOne
  split
  · rename_i size
    have := runs.sizes a size
    omega
  · exact runs.nonneg a

/-- How many times `s`, a sum the launcher checks, goes into `p`, by each of its products that is of an atom: the
launcher's own sum is one of `p`'s bound in a whole number of times, but one that covers it, of a smaller number by
some product, goes into it by another. -/
def ratios (p s : Poly) : List Int :=
  (norm s).filterMap fun m =>
    if m.atoms.isEmpty then none else
      ((norm p).find? fun n => n.atoms == m.atoms).bind fun n =>
        if n.coef % m.coef = 0 then some (n.coef / m.coef) else none

/-- Whether `p`, a number of the launch's alone, is not below 0 wherever no sum of `sums` is, on a launch that runs a
thread: as it is so whatever the launch is, or as it is less some times one of them, once or as often as the sum goes
into it. `need` of `proof.rs` makes each condition so. -/
def implied (sums : List Poly) (p : Poly) : Bool :=
  launchOnly p && (holds p || sums.any fun s =>
    holds (sub p s) || (ratios p s).any fun g => decide (0 ≤ g) && holds (sub p (mul (const g) s)))

theorem implied_sound {sums : List Poly} {p : Poly} (is : implied sums p = true) {v : Env} (runs : Runs v)
    (checked : ∀ s ∈ sums, 0 ≤ eval v s) : 0 ≤ eval v p := by
  simp only [implied, Bool.and_eq_true, Bool.or_eq_true] at is
  rcases is.2 with always_ | by_one
  · exact holds_sound runs always_
  · obtain ⟨s, hs, one⟩ := List.any_eq_true.1 by_one
    rw [Bool.or_eq_true] at one
    rcases one with once | times
    · have rest := holds_sound runs once
      simp only [eval_sub] at rest
      have := checked s hs
      omega
    · obtain ⟨g, _, both⟩ := List.any_eq_true.1 times
      simp only [Bool.and_eq_true, decide_eq_true_eq] at both
      have rest := holds_sound runs both.2
      simp only [eval_sub, eval_mul, eval_const] at rest
      have := Int.mul_nonneg both.1 (checked s hs)
      omega

theorem implied_only {sums : List Poly} {p : Poly} (is : implied sums p = true) : launchOnly p = true := by
  simp only [implied, Bool.and_eq_true] at is
  exact is.1

/-! ## What the facts say -/

/-- The atoms of `k` less those of `j`, if it has them all: `without` of `proof.rs`. -/
def without : List Atom → List Atom → Option (List Atom)
  | [], k => some k
  | a :: j, k => if k.contains a then without j (k.erase a) else none

/-- What `m` is `g` times, where that is a product of atoms that no thread differs in, times a factor above 0. -/
def divide (m g : Monomial) : Option Monomial :=
  (without g.atoms m.atoms).bind fun rest =>
    if rest.all (fun a => !a.varies) && decide (g.coef ≠ 0) && decide (m.coef % g.coef = 0)
        && decide (0 < m.coef / g.coef)
    then some ⟨m.coef / g.coef, rest⟩ else none

theorem divide_pos {m g q : Monomial} (h : divide m g = some q) : 0 < q.coef := by
  simp only [divide, Option.bind_eq_some_iff] at h
  obtain ⟨rest, _, h⟩ := h
  split at h
  · rename_i all
    simp only [Bool.and_eq_true, decide_eq_true_eq] at all
    cases h
    exact all.2
  · cases h

/-- Whether a fact that has the monomial `m` takes it out of `s`, leaving a number that `next` takes. -/
def out (facts : List Poly) (next : Poly → Bool) (s : Poly) (m : Monomial) : Bool :=
  facts.any fun f => f.any fun g => (divide m g).any fun q => next (norm (sub s (mul [q] f)))

/-- Whether `s` is taken for a number that `wanted` takes, taking `depth` facts or most monomials of a thread's out of
it at most: the first of a thread's numbers with a factor below 0 is taken out by each fact that has it, or else for the
most its atoms are; and where no thread's is left, each of the launch's numbers with a factor below 0 is taken out once
by each fact that has it, for a bound, as `whole` of `Search` of `proof.rs` takes one for a bound that holds on every
launch, and each of a loop's numbers with a factor above 0 by each fact that has it, for a bound, as `above` of `Search`
takes the first. -/
def search (facts : List Poly) (wanted : Poly → Bool) : Nat → Poly → Bool
  | 0, s => (bound false s).any wanted
  | depth + 1, s =>
    (bound false s).any wanted ||
      ((s.find? fun m => decide (m.coef < 0) && m.atoms.any Atom.varies).any fun m =>
        out facts (search facts wanted depth) s m ||
        (decide (m.coef ≤ 0) && !m.atoms.any Atom.moves &&
          search facts wanted depth (norm (add (sub s [m]) (mul (const m.coef) (uppers m.atoms)))))) ||
      (s.find? fun m => decide (m.coef < 0) && m.atoms.any Atom.varies).isNone &&
        (s.any (fun m => decide (m.coef < 0) && out facts (fun s => (bound false s).any wanted) s m) ||
          s.any fun m => decide (0 < m.coef) && m.atoms.any Atom.moves &&
            out facts (fun s => (bound false s).any wanted) s m)

/-- Taking the monomial `m` out of `s` by a fact that has it, as [`out`] does, keeps to the rules of `Least`. -/
theorem out_sound {facts : List Poly} {wanted next : Poly → Bool}
    (ih : ∀ s : Poly, next s = true → ∃ r, Least facts s r ∧ wanted r = true) {s : Poly} {m : Monomial}
    (h : out facts next s m = true) : ∃ r, Least facts s r ∧ wanted r = true := by
  unfold out at h
  obtain ⟨f, hf, h⟩ := List.any_eq_true.1 h
  obtain ⟨g, _, h⟩ := List.any_eq_true.1 h
  obtain ⟨q, divided, h⟩ := any_get h
  obtain ⟨r, least, is⟩ := ih _ h
  refine ⟨r, .fact (f := f) (q := [q]) hf (fun n hn => ?_) (.same (fun v => ?_) least), is⟩
  · simp only [List.mem_singleton] at hn
    rw [hn]
    exact Int.le_of_lt (divide_pos divided)
  · rw [eval_norm]

/-- A bound that `wanted` takes, the rules of `Least` say. -/
theorem bound_sound {facts : List Poly} {wanted : Poly → Bool} {s : Poly} (h : (bound false s).any wanted = true) :
    ∃ r, Least facts s r ∧ wanted r = true := by
  obtain ⟨r, found, is⟩ := any_get h
  exact ⟨r, .bound found, is⟩

/-- What [`search`] finds, the rules of `Least` say. -/
theorem search_sound {facts : List Poly} {wanted : Poly → Bool} (depth : Nat) :
    ∀ s : Poly, search facts wanted depth s = true → ∃ r, Least facts s r ∧ wanted r = true := by
  induction depth with
  | zero => exact fun _ => bound_sound
  | succ depth ih =>
    intro s h
    simp only [search, Bool.or_eq_true, Bool.and_eq_true] at h
    rcases h with (h | h) | h
    · exact bound_sound h
    · obtain ⟨m, _, h⟩ := any_get h
      rw [Bool.or_eq_true] at h
      rcases h with h | h
      · exact out_sound ih h
      · simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
        obtain ⟨r, least, is⟩ := ih _ h.2
        exact ⟨r, .most m h.1.1 h.1.2 (.same (fun v => by rw [eval_norm]) least), is⟩
    · rcases h.2 with h | h
      · obtain ⟨m, _, h⟩ := List.any_eq_true.1 h
        simp only [Bool.and_eq_true] at h
        exact out_sound (next := fun s => (bound false s).any wanted) (fun _ => bound_sound) h.2
      · obtain ⟨m, _, h⟩ := List.any_eq_true.1 h
        simp only [Bool.and_eq_true] at h
        exact out_sound (next := fun s => (bound false s).any wanted) (fun _ => bound_sound) h.2

/-- How many facts a number may take: `DEPTH` of `proof.rs`. -/
def depth : Nat := 8

/-- What the launcher checks of a launch's numbers: that no sum of `sums` is below 0, and that one at least of the sums
of each of `either` is not. -/
structure Conditions where
  sums : List Poly
  either : List (List Poly)

/-- A launch that holds them. -/
structure Conditions.Hold (c : Conditions) (v : Env) : Prop where
  sums : ∀ s ∈ c.sums, 0 ≤ eval v s
  either : ∀ one ∈ c.either, ∃ s ∈ one, 0 ≤ eval v s

/-- Whether the facts say that `p` is not below 0 on each launch that holds the conditions: for one bound of it that the
sums say, or for one for each sum of one of `either`, whichever holds. -/
def proves (facts : List Poly) (c : Conditions) (p : Poly) : Bool :=
  search facts (implied c.sums) depth (norm p) ||
    c.either.any fun one => one.all fun s => search facts (implied (s :: c.sums)) depth (norm p)

/-- Whether the facts say that `p` is not below 0, whatever the launch is. -/
def always (facts : List Poly) (p : Poly) : Bool := search facts nonneg depth (norm p)

/-- On each launch that holds the conditions there is a bound of `p` that the facts say, which is not below 0 there. -/
theorem proves_least {facts : List Poly} {c : Conditions} {p : Poly} (h : proves facts c p = true) {v : Env}
    (runs : Runs v) (checked : c.Hold v) :
    ∃ r, Least facts p r ∧ launchOnly r = true ∧ 0 ≤ eval v r := by
  simp only [proves, Bool.or_eq_true] at h
  rcases h with h | h
  · obtain ⟨r, least, is⟩ := search_sound _ _ h
    exact ⟨r, .same (fun v => eval_norm v p) least, implied_only is, implied_sound is runs checked.sums⟩
  · obtain ⟨one, member, each⟩ := List.any_eq_true.1 h
    obtain ⟨s, hs, holds_⟩ := checked.either one member
    obtain ⟨r, least, is⟩ := search_sound _ _ (List.all_eq_true.1 each s hs)
    refine ⟨r, .same (fun v => eval_norm v p) least, implied_only is, implied_sound is runs fun t ht => ?_⟩
    rcases List.mem_cons.1 ht with rfl | rest
    · exact holds_
    · exact checked.sums t rest

theorem always_holds {facts : List Poly} {p : Poly} (h : always facts p = true) {v : Env} (valid : v.Valid)
    (held : ∀ f ∈ facts, 0 ≤ eval v f) : 0 ≤ eval v p := by
  obtain ⟨r, least, is⟩ := search_sound _ _ h
  have below := least_le valid held least
  have := eval_nonneg_of valid.nonneg is
  rw [eval_norm] at below
  omega

/-- The names of the claims that fail, for `#eval` to say. -/
def report (checks : List (String × Bool)) : IO Unit :=
  let failed := checks.filterMap fun c => if c.2 then none else some c.1
  unless failed.isEmpty do throw (IO.userError s!"refused: {"; ".intercalate failed}")

end Check
end Kernite
