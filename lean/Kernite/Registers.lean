/-
A certificate of a safe x86 kernel that reads its slices off the grid: what kernite's proof found of each address in a
slice, written out of the kernel's instructions, which Lean checks here against the rules of `X86.lean`. A certificate
that passes proves that the kernel reaches only inside the slices it is given.

What the certificate says each instruction does to the gprs, and where each address is, is the program's as kernite
reads it: what is checked here is what kernite proves of it. The gprs are those kernite follows, node 0 the number 0,
and three more past them for the flags of the last compare: the two numbers it compared, and 1 where the flags are
still its.
-/
import Kernite.Check
import Kernite.X86

namespace Kernite.Registers
open Kernite Kernite.X86

/-- What an instruction does to the gprs that kernite follows. -/
inductive Op where
  /-- `a = value`. -/
  | set (a : Nat) (value : Int)
  /-- `a = b + c`, as numbers that wrap. -/
  | copy (a b : Nat) (c : Int)
  /-- `a = b * k`, as numbers that wrap. -/
  | times (a b : Nat) (k : Int)
  /-- The gprs may hold any number. -/
  | forget (gprs : List Nat)
  /-- `a = b` where the flags say the condition, and else `a` stays; none for a condition kernite does not follow. -/
  | cmov (rel : Option Rel) (a b : Nat)
  /-- The flags are those of comparing `a` with `b`. -/
  | compare (a b : Nat)
  /-- The flags are those of comparing `a` with a number known now. -/
  | compareWith (a : Nat) (value : Int)
  /-- The flags are none that kernite follows. -/
  | clobber

/-- What `rel` holds where it does not. -/
def not : Rel → Rel
  | .eq => .ne
  | .ne => .eq
  | .lt => .ge
  | .le => .gt
  | .gt => .le
  | .ge => .lt

theorem not_holds (rel : Rel) (x y : Int) : (not rel).holds x y = !rel.holds x y := by
  cases rel <;> simp only [not, Rel.holds] <;> grind

/-- What an instruction of `n` gprs does, where `r` are they before and `r'` after: `n` and `n + 1` are the numbers the
flags compare, and `n + 2` is 1 or more where the flags are still a compare's. -/
def Does (n : Nat) : Op → Regs → Regs → Prop
  | .set a value, r, r' => r' a = value % words ∧ ∀ x, x ≠ a → r' x = r x
  | .copy a b c, r, r' => r' a = (r b + c) % words ∧ ∀ x, x ≠ a → r' x = r x
  | .times a b k, r, r' => r' a = (r b * k) % words ∧ ∀ x, x ≠ a → r' x = r x
  | .forget gprs, r, r' => ∀ x, x ∉ gprs → r' x = r x
  | .cmov rel a b, r, r' =>
    (r' a = r a ∨ r' a = r b) ∧
      (∀ rel', rel = some rel' → 1 ≤ r (n + 2) → r' a = if rel'.holds (r n) (r (n + 1)) then r b else r a) ∧
      ∀ x, x ≠ a → r' x = r x
  | .compare a b, r, r' =>
    r' n = r a ∧ r' (n + 1) = r b ∧ r' (n + 2) = 1 ∧ ∀ x, x ≠ n → x ≠ n + 1 → x ≠ n + 2 → r' x = r x
  | .compareWith a value, r, r' =>
    r' n = r a ∧ r' (n + 1) = value % words ∧ r' (n + 2) = 1 ∧ ∀ x, x ≠ n → x ≠ n + 1 → x ≠ n + 2 → r' x = r x
  | .clobber, r, r' => r' (n + 2) = 0 ∧ ∀ x, x ≠ n + 2 → r' x = r x

/-- Each of an instruction's operations in turn. -/
inductive Runs (n : Nat) : List Op → Regs → Regs → Prop where
  | done (r : Regs) : Runs n [] r r
  | next {op : Op} {ops : List Op} {r r' r'' : Regs} (valid : r'.Valid) (does : Does n op r r')
      (rest : Runs n ops r' r'') : Runs n (op :: ops) r r''

/-! ## What is known, tabulated -/

/-- What is known of the nodes below `m`, worked out once: the rules of `X86.lean` make functions of functions, which
would work out each bound again and again. It is what it tabulates. -/
def table (m : Nat) (s : Known) : Known :=
  let bounds := Array.ofFn (n := m * m) fun i => s.bound (i.val / m) (i.val % m)
  let scaled := Array.ofFn (n := m) fun i => s.scaled i.val
  { bound := fun x y =>
      if h : x < m ∧ y < m then
        bounds[x * m + y]'(by
          have : (x + 1) * m ≤ m * m := Nat.mul_le_mul_right m h.1
          rw [Nat.add_mul] at this
          simp only [bounds, Array.size_ofFn]
          omega)
      else s.bound x y
    scaled := fun x => if h : x < m then scaled[x]'(by simpa [scaled] using h) else s.scaled x
    dead := s.dead }

theorem table_eq (m : Nat) (s : Known) : table m s = s := by
  have bound : (table m s).bound = s.bound := by
    funext x y
    simp only [table]
    split
    · rename_i h
      have row : (x * m + y) / m = x := by
        rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt h.2, Nat.add_zero]
      have column : (x * m + y) % m = y := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h.2]
      simp only [Array.getElem_ofFn, row, column]
    · rfl
  have scaled : (table m s).scaled = s.scaled := by
    funext x
    simp only [table]
    split
    · simp only [Array.getElem_ofFn]
    · rfl
  have dead : (table m s).dead = s.dead := rfl
  cases s
  cases h : table m _
  simp_all

/-- `State::close`, tabulated after each node. -/
def closed (m : Nat) (s : Known) : Known :=
  let all := (List.range m).foldl (fun t k => table m (t.through k)) s
  { all with dead := all.dead || (List.range m).any fun x => (all.bound x x).any fun c => decide (c < 0) }

theorem closed_eq (m : Nat) (s : Known) : closed m s = s.close m := by
  have step : (fun t k => table m (t.through k)) = Known.through := by
    funext t k
    rw [table_eq]
  simp only [closed, Known.close, step]

/-! ## Each operation -/

/-- Whether the flags are still a compare's, as `s` says. -/
def flagged (n : Nat) (s : Known) : Bool := (s.bound 0 (n + 2)).any fun c => decide (c ≤ -1)

theorem flagged_sound {n : Nat} {s : Known} {r : Regs} (sat : Sat s r) (is : flagged n s = true) : 1 ≤ r (n + 2) := by
  obtain ⟨c, had, below⟩ := any_some is
  have := sat.bound _ _ _ had
  have := sat.valid.zero
  simp only [decide_eq_true_eq] at below
  omega

/-- Whether `b + c` does not wrap, as `s` says. -/
def fits (s : Known) (b : Nat) (c : Int) : Bool :=
  c == 0 ||
    (decide (0 < c) && (s.bound b 0).any fun u => decide (u ≤ words - 1 - c)) ||
    (decide (c < 0) && (s.bound 0 b).any fun u => decide (u ≤ c))

theorem fits_sound {s : Known} {r : Regs} (sat : Sat s r) {b : Nat} {c : Int} (is : fits s b c = true) :
    (r b + c) % words = r b + c := by
  simp only [fits, Bool.or_eq_true, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq] at is
  rcases is with (zero | ⟨pos, found⟩) | ⟨neg, found⟩
  · rw [zero, Int.add_zero]
    exact Int.emod_eq_of_lt (sat.valid.low b) (sat.valid.high b)
  · obtain ⟨u, had, le⟩ := any_some found
    simp only [decide_eq_true_eq] at le
    exact no_wrap sat (Or.inl ⟨by omega, had, le⟩)
  · obtain ⟨u, had, le⟩ := any_some found
    simp only [decide_eq_true_eq] at le
    exact no_wrap sat (Or.inr ⟨neg, had, le⟩)

/-- `a = b + c`, where it does not wrap, `b` may be `a`: `State::assign`. -/
def assign (s : Known) (a b : Nat) (c : Int) : Known :=
  if fits s b c then (if a = b then s.shift a c else s.copy a b c) else s.forget a

theorem assign_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a b : Nat} {c : Int} (is : r' a = (r b + c) % words)
    (kept : ∀ x, x ≠ a → r' x = r x) (valid : r'.Valid) : Sat (assign s a b c) r' := by
  unfold assign
  split
  · rename_i no_wrapping
    have exact_ : r' a = r b + c := by rw [is, fits_sound sat no_wrapping]
    split
    · rename_i same
      exact shift_sound sat (by rw [exact_, same]) kept valid
    · rename_i other
      exact copy_sound sat (Ne.symm other) exact_ kept valid
  · exact forget_sound sat kept valid

/-- What a flagged compare `rel` says, if the flags are still its. -/
def refined (n : Nat) (s : Known) (rel : Rel) : Known := if flagged n s then s.refine rel n (n + 1) 0 else s

theorem refined_sound {n : Nat} {s : Known} {r : Regs} (sat : Sat s r) {rel : Rel}
    (said : 1 ≤ r (n + 2) → rel.holds (r n) (r (n + 1)) = true) : Sat (refined n s rel) r := by
  unfold refined
  split
  · rename_i is
    exact refine_sound sat (by rw [Int.add_zero]; exact said (flagged_sound sat is))
  · exact sat

/-- What is known where a condition holds, which says nothing if kernite does not follow it. -/
def taken (n : Nat) (s : Known) : Option Rel → Known
  | some rel => refined n s rel
  | none => s

theorem taken_sound {n : Nat} {s : Known} {r : Regs} (sat : Sat s r) {rel : Option Rel}
    (said : ∀ rel', rel = some rel' → 1 ≤ r (n + 2) → rel'.holds (r n) (r (n + 1)) = true) :
    Sat (taken n s rel) r := by
  cases rel with
  | none => exact sat
  | some rel => exact refined_sound sat (said rel rfl)

/-- Forgets each of `gprs`. -/
def forgotten (m : Nat) (s : Known) : List Nat → Known
  | [] => s
  | a :: gprs => forgotten m (table m (s.forget a)) gprs

theorem forgotten_sound {r' : Regs} (valid : r'.Valid) (m : Nat) (gprs : List Nat) :
    ∀ {s : Known} {r : Regs}, Sat s r → (∀ x, x ∉ gprs → r' x = r x) → Sat (forgotten m s gprs) r' := by
  induction gprs with
  | nil =>
    intro s r sat kept
    have same : r' = r := funext fun x => kept x (by simp)
    exact same ▸ sat
  | cons a gprs ih =>
    intro s r sat kept
    -- The gprs with `a` as it is after, and the rest as before.
    let middle : Regs := fun x => if x = a then r' a else r x
    have middle_valid : middle.Valid := by
      refine ⟨?_, fun x => ?_, fun x => ?_⟩
      · show (if 0 = a then r' a else r 0) = 0
        split
        · rename_i zero
          rw [← zero]
          exact valid.zero
        · exact sat.valid.zero
      · show 0 ≤ (if x = a then r' a else r x)
        split
        · exact valid.low a
        · exact sat.valid.low x
      · show (if x = a then r' a else r x) < words
        split
        · exact valid.high a
        · exact sat.valid.high x
    simp only [forgotten, table_eq]
    refine ih (r := middle) (forget_sound sat (a := a) (fun x other => ?_) middle_valid) (fun x not => ?_)
    · simp [middle, other]
    · by_cases at_a : x = a
      · simp [middle, at_a]
      · simp only [middle, at_a, ↓reduceIte]
        exact kept x (by simp [at_a, not])

/-- What is known after an operation, of what is known before it, where the flags of `n` gprs are at `n`. -/
def after (n : Nat) (s : Known) : Op → Known
  | .set a value => s.set a (value % words)
  | .copy a b c => assign s a b c
  | .times a b k => s.times a b k
  | .forget gprs => forgotten (n + 3) s gprs
  | .cmov rel a b =>
    if a = b then s
    else (table (n + 3) ((table (n + 3) (taken n s rel)).copy a b 0)).join
      (table (n + 3) (taken n s (rel.map not)))
  | .compare a b =>
    let one := table (n + 3) ((forgotten (n + 3) s [n, n + 1, n + 2]).copy n a 0)
    (table (n + 3) (one.copy (n + 1) b 0)).set (n + 2) 1
  | .compareWith a value =>
    let one := table (n + 3) ((forgotten (n + 3) s [n, n + 1, n + 2]).copy n a 0)
    (table (n + 3) (one.set (n + 1) (value % words))).set (n + 2) 1
  | .clobber => s.set (n + 2) 0

/-- Whether `a` is a gpr that an operation may write: not node 0, which is the number 0. -/
def gpr (n a : Nat) : Bool := decide (0 < a) && decide (a < n)

/-- Whether the gprs an operation names are kernite's, so that the flags' are none of them, and node 0, the number 0, is
not written. -/
def named (n : Nat) : Op → Bool
  | .set a _ | .times a _ _ => gpr n a
  | .copy a b _ => gpr n a && decide (b < n)
  | .forget gprs => gprs.all (gpr n)
  | .cmov _ a b => gpr n a && decide (b < n)
  | .compare a b => decide (a < n) && decide (b < n)
  | .compareWith a _ => decide (a < n)
  | .clobber => true

theorem after_sound {n : Nat} {s : Known} {r r' : Regs} (sat : Sat s r) (valid : r'.Valid) {op : Op}
    (is_named : named n op = true) (does : Does n op r r') : Sat (after n s op) r' := by
  cases op with
  | set a value => exact set_sound sat does.1 does.2 valid
  | copy a b c => exact assign_sound sat does.1 does.2 valid
  | times a b k => exact times_sound sat does.1 does.2 valid
  | forget gprs => exact forgotten_sound valid _ gprs sat does
  | cmov rel a b =>
    simp only [named, gpr, Bool.and_eq_true, decide_eq_true_eq] at is_named
    obtain ⟨either, said, kept⟩ := does
    simp only [after, table_eq]
    split
    · rename_i same
      have unchanged : r' = r := funext fun x => by
        by_cases at_a : x = a
        · rw [at_a]
          rcases either with is | is
          · exact is
          · rw [is, same]
        · exact kept x at_a
      exact unchanged ▸ sat
    · rename_i other
      have stayed : r' a = r a → r' = r := fun is => funext fun x => by
        by_cases at_a : x = a
        · rw [at_a, is]
        · exact kept x at_a
      have moved : r' a = r b → ∀ t, Sat t r → Sat (t.copy a b 0) r' := fun is t sat =>
        copy_sound sat (Ne.symm other) (by rw [is, Int.add_zero]) kept valid
      refine join_sound ?_
      by_cases flags : ∃ rel', rel = some rel' ∧ 1 ≤ r (n + 2)
      · obtain ⟨rel', is_rel, flagged⟩ := flags
        have chosen := said rel' is_rel flagged
        cases holds : rel'.holds (r n) (r (n + 1))
        · rw [holds] at chosen
          refine Or.inr ((stayed (by simpa using chosen)) ▸ taken_sound sat fun rel'' is _ => ?_)
          simp only [is_rel, Option.map_some, Option.some.injEq] at is
          rw [← is, not_holds, holds]
          rfl
        · rw [holds] at chosen
          refine Or.inl (moved (by simpa using chosen) _ (taken_sound sat fun rel'' is _ => ?_))
          rw [is_rel] at is
          exact Option.some.inj is ▸ holds
      · have unflagged : ∀ rel'', (∀ x, rel'' = some x → ∃ y, rel = some y) → Sat (taken n s rel'') r :=
          fun rel'' both => taken_sound sat fun x is one => by
            obtain ⟨y, found⟩ := both x is
            exact absurd ⟨y, found, one⟩ flags
        rcases either with is | is
        · exact Or.inr (stayed is ▸ unflagged _ fun x is => by
            cases found : rel with
            | none => simp [found] at is
            | some y => exact ⟨y, rfl⟩)
        · exact Or.inl (moved is _ (unflagged _ fun x is => ⟨x, is⟩))
  | compare a b =>
    simp only [named, Bool.and_eq_true, decide_eq_true_eq] at is_named
    obtain ⟨first, second, third, kept⟩ := does
    have forgot : Sat (forgotten (n + 3) s [n, n + 1, n + 2]) r' := by
      refine forgotten_sound valid _ _ sat fun x not => ?_
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at not
      exact kept x not.1 not.2.1 not.2.2
    have a_kept : r' a = r a := kept a (by omega) (by omega) (by omega)
    have b_kept : r' b = r b := kept b (by omega) (by omega) (by omega)
    have one : Sat ((forgotten (n + 3) s [n, n + 1, n + 2]).copy n a 0) r' :=
      copy_sound forgot (b := a) (by omega) (by rw [first, a_kept, Int.add_zero]) (fun _ _ => rfl) valid
    have two := copy_sound one (a := n + 1) (b := b) (c := 0) (by omega) (by rw [second, b_kept, Int.add_zero])
      (fun _ _ => rfl) valid
    simp only [after, table_eq]
    exact set_sound two third (fun _ _ => rfl) valid
  | compareWith a value =>
    simp only [named, decide_eq_true_eq] at is_named
    obtain ⟨first, second, third, kept⟩ := does
    have forgot : Sat (forgotten (n + 3) s [n, n + 1, n + 2]) r' := by
      refine forgotten_sound valid _ _ sat fun x not => ?_
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at not
      exact kept x not.1 not.2.1 not.2.2
    have a_kept : r' a = r a := kept a (by omega) (by omega) (by omega)
    have one : Sat ((forgotten (n + 3) s [n, n + 1, n + 2]).copy n a 0) r' :=
      copy_sound forgot (b := a) (by omega) (by rw [first, a_kept, Int.add_zero]) (fun _ _ => rfl) valid
    simp only [after, table_eq]
    exact set_sound (set_sound one second (fun _ _ => rfl) valid) third (fun _ _ => rfl) valid
  | clobber => exact set_sound sat (value := 0) does.1 does.2 valid

/-- The nodes an operation writes. -/
def writes (n : Nat) : Op → List Nat
  | .set a _ | .times a _ _ | .copy a _ _ | .cmov _ a _ => [a]
  | .forget gprs => gprs
  | .compare _ _ | .compareWith _ _ => [n, n + 1, n + 2]
  | .clobber => [n + 2]

theorem unwritten {n : Nat} {op : Op} {r r' : Regs} (does : Does n op r r') {x : Nat} (not : x ∉ writes n op) :
    r' x = r x := by
  cases op with
  | set a value => exact does.2 x (by simpa [writes] using not)
  | copy a b c => exact does.2 x (by simpa [writes] using not)
  | times a b k => exact does.2 x (by simpa [writes] using not)
  | forget gprs => exact does x not
  | cmov rel a b => exact does.2.2 x (by simpa [writes] using not)
  | compare a b =>
    simp only [writes, List.mem_cons, List.not_mem_nil, or_false, not_or] at not
    exact does.2.2.2 x not.1 not.2.1 not.2.2
  | compareWith a value =>
    simp only [writes, List.mem_cons, List.not_mem_nil, or_false, not_or] at not
    exact does.2.2.2 x not.1 not.2.1 not.2.2
  | clobber => exact does.2 x (by simpa [writes] using not)

/-! ## A certificate -/

/-- What kernite says is known at a place, `State` of `bounds.rs`: the gprs that differ by numbers known now are of one
class, `places`, each `(gpr, class, how far above its number)`; `bounds` is the most a class's number less another's
is; `scaled` `(a, b, m)` says that `a` is `m` times `b`; and `flags` `(a, b, k)` that the flags are those of comparing
`a` with `b + k`. -/
structure Claim where
  dead : Bool := false
  places : List (Nat × Nat × Int) := []
  bounds : List (Nat × Nat × Int) := []
  scaled : List (Nat × Nat × Int) := []
  flags : Option (Nat × Nat × Int) := none

def Claim.placed (c : Claim) (a : Nat) : Option (Nat × Int) := c.places.lookup a

/-- The most that class `p`'s number less class `q`'s is. -/
def Claim.of (c : Claim) (p q : Nat) : Option Int :=
  if p = q then some 0 else (c.bounds.find? fun b => b.1 == p && b.2.1 == q).map (·.2.2)

/-- The most that gpr `a` less gpr `b` is, as `State::at` says. -/
def Claim.at (c : Claim) (a b : Nat) : Option Int :=
  match c.placed a, c.placed b with
  | some (p, i), some (q, j) => (c.of p q).map (· + i - j)
  | _, _ =>
    if a = b then some 0 else
    -- Each number is as far above `b` at most as above 0.
    match c.placed a, c.placed 0 with
    | some (p, i), some (q, j) => (c.of p q).map (· + i - j)
    | _, _ => none

/-- What the flags of comparing `a` with `b + k` say of the three nodes past the gprs. -/
def Claim.flagged (n : Nat) (c : Claim) (x y : Nat) : Option Int :=
  match c.flags with
  | none => none
  | some (a, b, k) =>
    if (x = n ∧ y = a) ∨ (x = a ∧ y = n) then some 0
    else if x = n + 1 ∧ y = b then some k
    else if x = b ∧ y = n + 1 then some (-k)
    else if x = 0 ∧ y = n + 2 then some (-1)
    else none

def Claim.known (n : Nat) (c : Claim) : Known where
  bound x y :=
    if x = y then some 0
    else if x < n ∧ y < n then c.at x y
    else if x < n + 3 ∧ y < n + 3 then c.flagged n x y
    else none
  scaled a := if a < n + 3 then (c.scaled.lookup a) else none
  dead := c.dead

/-- Whether what `c` claims follows from what `post` knows, of the nodes below `m`. -/
def follows (n : Nat) (c : Claim) (post : Known) : Bool :=
  post.dead || (!c.dead &&
    ((List.range (n + 3)).all fun x => (List.range (n + 3)).all fun y =>
      match (c.known n).bound x y with
      | some k => (post.bound x y).any fun o => decide (o ≤ k)
      | none => true) &&
    (List.range (n + 3)).all fun a =>
      match (c.known n).scaled a with
      | some m => post.scaled a == some m
      | none => true)

theorem follows_sound {n : Nat} {c : Claim} {post : Known} {r : Regs} (sat : Sat post r)
    (ok : follows n c post = true) : Sat (c.known n) r := by
  simp only [follows, sat.alive, Bool.false_or, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true,
    List.mem_range] at ok
  obtain ⟨⟨alive, bounds⟩, scaled⟩ := ok
  refine ⟨alive, sat.valid, fun x y k h => ?_, fun a b m h => ?_⟩
  · by_cases same : x = y
    · simp only [Claim.known, same, ↓reduceIte, Option.some.injEq] at h
      rw [same]
      omega
    by_cases inside : x < n + 3 ∧ y < n + 3
    · have := bounds x inside.1 y inside.2
      rw [h] at this
      obtain ⟨o, had, le⟩ := any_some this
      have := sat.bound _ _ _ had
      simp only [decide_eq_true_eq] at le
      omega
    · simp only [Claim.known, same, ↓reduceIte, inside] at h
      split at h
      · rename_i both
        exact absurd ⟨by omega, by omega⟩ inside
      · cases h
  · by_cases inside : a < n + 3
    · have := scaled a inside
      rw [h] at this
      exact sat.scaled _ _ _ (by simpa using this)
    · simp only [Claim.known, inside, ↓reduceIte] at h
      cases h

/-- A way from one instruction to the next, and the condition that holds on it, if a jump's. -/
structure Edge where
  here : Nat
  there : Nat
  holds : Option Rel := none

/-- A slice's shape: the bytes of an element, what its address is a multiple of, the gpr of its length, and whether
the kernel may write it. -/
structure Shape where
  size : Int
  align : Int
  len : Nat
  writable : Bool

structure Certificate where
  /-- The gprs kernite follows, the number 0 among them as node 0. -/
  gprs : Nat
  entry : Nat
  ops : List (List Op)
  edges : List Edge
  claims : List Claim
  slices : List Shape
  accesses : List (Access Nat)

namespace Certificate
variable (c : Certificate)

def claim (u : Nat) : Claim := c.claims.getD u { dead := true }

def opsAt (u : Nat) : List Op := c.ops.getD u []

/-- The slice `s`, or past them all, one whose length is in a node that nothing writes. -/
def shape (s : Nat) : Shape := c.slices.getD s ⟨1, 1, c.gprs + 3, false⟩

/-- The kernel's start: what Rust gives it, its slices no longer than memory. -/
def start : Known :=
  c.slices.foldl (fun s x => table (c.gprs + 3) (s.limit x.len 0 (isizeMax / x.size))) Known.start

/-- What is known after the instruction at `u`, on a way where `rel` holds. -/
def post (u : Nat) (rel : Option Rel) : Known :=
  let m := c.gprs + 3
  let after := (c.opsAt u).foldl (fun s op => table m (after c.gprs s op))
    (table m (closed m ((c.claim u).known c.gprs)))
  closed m (table m (taken c.gprs after rel))

/-- Each way keeps what the claim at its end says. -/
def edgeOk (e : Edge) : Bool := follows c.gprs (c.claim e.there) (c.post e.here e.holds)

/-- The instructions name gprs alone, and write no slice's length: GUIDE.md, "A safe kernel", "an instruction that
writes `xs.len` is an error". -/
def opsOk (ops : List Op) : Bool :=
  ops.all fun op => named c.gprs op && (writes c.gprs op).all fun a => !(c.slices.any fun s => s.len == a)

/-- Each address is inside its slice: GUIDE.md, "A safe kernel". -/
def accessOk (x : Access Nat) : Bool :=
  let k := (c.claim x.place).known c.gprs
  let s := c.shape x.slice
  decide (0 < x.count) && decide (0 < x.scale) && decide (x.count * x.scale = s.size) &&
    decide (x.need ∣ s.align) && decide (x.need ∣ s.size) && decide (x.need ∣ x.disp) &&
    (!x.write || s.writable) &&
    (k.dead ||
      (decide (x.count = 1 ∧ x.number = x.index) || k.scaled x.index == some (x.number, x.count)) &&
        (k.bound x.number s.len).any fun b =>
          let n := (x.disp + x.bytes + s.size - 1) / s.size
          decide (b ≤ -n) && decide (0 < n) && decide (0 ≤ x.disp) && decide (x.disp + x.bytes ≤ n * s.size))

def checks : List (String × Bool) :=
  [("each slice's elements have bytes", c.slices.all fun s => decide (0 < s.size)),
    ("what is claimed at the start holds as the kernel starts",
      follows c.gprs (c.claim c.entry) (closed (c.gprs + 3) c.start))] ++
  (c.edges.map fun e => (s!"what is claimed after instruction {e.here} holds at {e.there}", c.edgeOk e)) ++
  (c.ops.zipIdx.map fun (ops, u) => (s!"instruction {u} writes no length", c.opsOk ops)) ++
  c.accesses.zipIdx.map fun (x, i) => (s!"address {i}, at instruction {x.place}, is inside its slice", c.accessOk x)

/-! ## What a passing certificate proves -/

/-- The kernel the certificate says, where its slices are at `base` and have `elements`. -/
def kernel (base elements : Nat → Int) : X86.Kernel Nat where
  entry := c.entry
  step u r w r' := ∃ e ∈ c.edges, e.here = u ∧ e.there = w ∧ Runs c.gprs (c.opsAt u) r r' ∧
    ∀ rel, e.holds = some rel → 1 ≤ r' (c.gprs + 2) → rel.holds (r' c.gprs) (r' (c.gprs + 1)) = true
  slices s :=
    { base := base s, size := (c.shape s).size, align := (c.shape s).align, len := (c.shape s).len,
      elements := elements s, writable := (c.shape s).writable }
  accesses x := x ∈ c.accesses

/-- A gpr that no operation writes is kept. -/
theorem runs_keeps {n : Nat} {ops : List Op} {r r' : Regs} (runs : Runs n ops r r') {x : Nat}
    (not : ∀ op ∈ ops, x ∉ writes n op) : r' x = r x := by
  induction runs with
  | done => rfl
  | next _ does _ ih =>
    rw [ih fun op there => not op (List.mem_cons_of_mem _ there), unwritten does (not _ List.mem_cons_self)]

/-- Instructions that pass keep each length, and leave the node past the flags' alone. -/
theorem lengths_kept {c : Certificate} {ops : List Op} (ok : c.opsOk ops = true) {r r' : Regs}
    (runs : Runs c.gprs ops r r') (s : Nat) : r' (c.shape s).len = r (c.shape s).len := by
  refine runs_keeps runs fun op here written => ?_
  have op_ok := List.all_eq_true.1 ok op here
  simp only [Bool.and_eq_true] at op_ok
  cases found : c.slices[s]? with
  | none =>
    have is : (c.shape s).len = c.gprs + 3 := by simp [shape, List.getD, found]
    rw [is] at written
    have names := op_ok.1
    cases op <;> simp [writes, named, gpr] at written names <;> try omega
    all_goals
      have := names _ written
      omega
  | some x =>
    have is : c.shape s = x := by simp [shape, List.getD, found]
    have := List.all_eq_true.1 op_ok.2 _ written
    simp only [Bool.not_eq_true', List.any_eq_false, beq_iff_eq] at this
    exact this x (List.mem_of_getElem? found) (by rw [is])

theorem opsOk_sound {c : Certificate} {ops : List Op} (ok : c.opsOk ops = true) :
    ∀ {s : Known} {r r' : Regs}, Sat s r → Runs c.gprs ops r r' →
      Sat (ops.foldl (fun s op => table (c.gprs + 3) (after c.gprs s op)) s) r' := by
  induction ops with
  | nil =>
    intro s r r' sat runs
    cases runs
    exact sat
  | cons op ops ih =>
    intro s r r' sat runs
    simp only [opsOk, List.all_cons, Bool.and_eq_true] at ok
    cases runs with
    | next valid does rest =>
      have one := after_sound sat valid ok.1.1 does
      exact ih (by simpa [opsOk] using ok.2) (s := table (c.gprs + 3) (after c.gprs s op))
        (by rw [table_eq]; exact one) rest

theorem start_holds {c : Certificate} {r : Regs} (valid : r.Valid)
    (short : ∀ x ∈ c.slices, 0 < x.size ∧ r x.len * x.size ≤ isizeMax) : Sat c.start r := by
  have all : ∀ (shapes : List Shape) (s : Known), Sat s r →
      (∀ x ∈ shapes, 0 < x.size ∧ r x.len * x.size ≤ isizeMax) →
      Sat (shapes.foldl (fun s x => table (c.gprs + 3) (s.limit x.len 0 (isizeMax / x.size))) s) r := by
    intro shapes
    induction shapes with
    | nil => exact fun _ sat _ => sat
    | cons x shapes ih =>
      intro s sat short
      have here := short x (by simp)
      have below : r x.len ≤ isizeMax / x.size := (Int.le_ediv_iff_mul_le here.1).2 here.2
      have zero := valid.zero
      exact ih (table (c.gprs + 3) (s.limit x.len 0 (isizeMax / x.size)))
        (by rw [table_eq]; exact limit_sound sat (by omega)) fun y there => short y (by simp [there])
  exact all c.slices Known.start (start_sound valid) short

theorem post_sound {c : Certificate} {u : Nat} {rel : Option Rel} {r r' : Regs}
    (sat : Sat ((c.claim u).known c.gprs) r) (ok : c.opsOk (c.opsAt u) = true) (runs : Runs c.gprs (c.opsAt u) r r')
    (said : ∀ rel', rel = some rel' → 1 ≤ r' (c.gprs + 2) → rel'.holds (r' c.gprs) (r' (c.gprs + 1)) = true) :
    Sat (c.post u rel) r' := by
  have closed_ : Sat (table (c.gprs + 3) (closed (c.gprs + 3) ((c.claim u).known c.gprs))) r := by
    rw [table_eq, closed_eq]
    exact close_sound sat _
  have went := opsOk_sound ok closed_ runs
  simp only [post]
  rw [closed_eq, table_eq]
  exact close_sound (taken_sound went said) _

/-- What a certificate that passes says of the kernel: what `X86.Proved` asks, so that `x86_safe` holds. -/
def proved (ok : ∀ check ∈ c.checks, check.2 = true) (base elements : Nat → Int) :
    X86.Proved (c.kernel base elements) := by
  have sizes : ∀ s, 0 < (c.shape s).size := by
    intro s
    have all := ok ("each slice's elements have bytes", c.slices.all fun s => decide (0 < s.size)) (by simp [checks])
    simp only [shape]
    cases found : c.slices[s]? with
    | none => simp [List.getD, found]
    | some x =>
      have := List.all_eq_true.1 all x (List.mem_of_getElem? found)
      simpa [List.getD, found] using this
  have every : ∀ u, c.opsOk (c.opsAt u) = true := by
    intro u
    simp only [opsAt]
    cases found : c.ops[u]? with
    | none => simp [List.getD, found, opsOk]
    | some ops =>
      have member : (ops, u) ∈ c.ops.zipIdx := by
        rw [List.mem_zipIdx_iff_getElem?]
        exact found
      have := ok (s!"instruction {u} writes no length", c.opsOk ops) (by
        refine List.mem_append_left _ (List.mem_append_right _ (List.mem_map.2 ⟨(ops, u), member, rfl⟩)))
      simpa [List.getD, found] using this
  have access : ∀ x ∈ c.accesses, c.accessOk x = true := by
    intro x here
    obtain ⟨i, found⟩ := List.mem_iff_getElem?.1 here
    have member : (x, i) ∈ c.accesses.zipIdx := by
      rw [List.mem_zipIdx_iff_getElem?]
      exact found
    exact ok (s!"address {i}, at instruction {x.place}, is inside its slice", c.accessOk x)
      (List.mem_append_right _ (List.mem_map.2 ⟨(x, i), member, rfl⟩))
  refine
    { known := fun u => (c.claim u).known c.gprs
      first := fun r given => ?_
      each := fun u r w r' step sat => ?_
      lengths := fun u r w r' step s => ?_
      writes := fun x here write => ?_
      index := fun x here alive => ?_
      inside := fun x here alive => ?_
      scale := fun x here => ?_
      aligned := fun x here => ?_ }
  · have start := ok ("what is claimed at the start holds as the kernel starts",
      follows c.gprs (c.claim c.entry) (closed (c.gprs + 3) c.start)) (by simp [checks])
    refine follows_sound (post := closed (c.gprs + 3) c.start) ?_ start
    rw [closed_eq]
    refine close_sound (start_holds given.valid fun x here => ?_) _
    obtain ⟨s, found⟩ := List.mem_iff_getElem?.1 here
    have is : c.shape s = x := by simp [shape, List.getD, found]
    have length := given.length s
    have short := given.short s
    simp only [kernel, is] at length short
    refine ⟨is ▸ sizes s, ?_⟩
    rw [length]
    exact short
  · obtain ⟨e, here, rfl, rfl, runs, said⟩ := step
    have edge := ok (s!"what is claimed after instruction {e.here} holds at {e.there}", c.edgeOk e)
      (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _
        (List.mem_map.2 ⟨e, here, rfl⟩))))
    exact follows_sound (post_sound sat (every _) runs said) edge
  · obtain ⟨e, _, rfl, rfl, runs, _⟩ := step
    exact lengths_kept (every _) runs s
  · have := access x here
    simp only [accessOk, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at this
    obtain ⟨⟨_, written⟩, _⟩ := this
    show (c.shape x.slice).writable = true
    simpa [write] using written
  · have := access x here
    simp only [accessOk, Bool.and_eq_true, Bool.or_eq_true] at this
    obtain ⟨_, dead | ⟨which, _⟩⟩ := this
    · exact absurd (alive.symm.trans dead) Bool.false_ne_true
    · simpa using which
  · have := access x here
    simp only [accessOk, Bool.and_eq_true, Bool.or_eq_true] at this
    obtain ⟨_, dead | ⟨_, found⟩⟩ := this
    · exact absurd (alive.symm.trans dead) Bool.false_ne_true
    · obtain ⟨b, had, rest⟩ := any_some found
      simp only [Bool.and_eq_true, decide_eq_true_eq] at rest
      obtain ⟨⟨⟨below, pos⟩, disp⟩, fits⟩ := rest
      exact ⟨b, _, had, below, pos, disp, fits⟩
  · have := access x here
    simp only [accessOk, Bool.and_eq_true, decide_eq_true_eq] at this
    obtain ⟨⟨⟨⟨⟨⟨⟨count, scale⟩, product⟩, _⟩, _⟩, _⟩, _⟩, _⟩ := this
    exact ⟨count, scale, product⟩
  · have := access x here
    simp only [accessOk, Bool.and_eq_true, decide_eq_true_eq] at this
    obtain ⟨⟨⟨⟨⟨_, align⟩, size⟩, disp⟩, _⟩, _⟩ := this
    exact ⟨align, size, disp⟩

end Certificate

/-- Where a certificate passes, its kernel is safe: `x86_safe` says what that is. -/
def report (c : Certificate) : IO Unit := Check.report c.checks

end Kernite.Registers
