/-
A safe x86 kernel, as GUIDE.md's "A safe kernel" states it: what kernite keeps of the gprs along a kernel's flow
(`crates/x86/src/bounds.rs`), and that an address it takes to be inside a slice or an array is inside it, at the
alignment its instruction needs. A safe x86 kernel with no grid runs on one thread, and what `launch_parts` gives each
thread of a grid rustc keeps apart, so there is no race for kernite to rule out. The threads of a safe kernel of a grid
are apart as `Grid.lean` says.
-/

namespace Kernite.X86

/-- The number of values a gpr has. -/
def words : Int := 2 ^ 64

/-- What each gpr that kernite follows holds, by its node. Node 0 is the number 0. -/
abbrev Regs := Nat → Int

structure Regs.Valid (r : Regs) : Prop where
  zero : r 0 = 0
  low : ∀ a, 0 ≤ r a
  high : ∀ a, r a < words

/-- What is known of the gprs at a place: `bound a b` is the most that `a - b` is, `scaled a = (b, m)` says that `a`
is `m` times `b`, as numbers that wrap, and `dead` that what is known contradicts itself, so that no run comes there:
`State` of `bounds.rs`, whose `at` says `bound`. It keeps one bound for the gprs that differ by numbers known now, as
copies do, and what it says of each pair of them is the same. -/
structure Known where
  bound : Nat → Nat → Option Int
  scaled : Nat → Option (Nat × Int)
  dead : Bool

structure Sat (s : Known) (r : Regs) : Prop where
  alive : s.dead = false
  valid : r.Valid
  bound : ∀ a b c, s.bound a b = some c → r a - r b ≤ c
  scaled : ∀ a b m, s.scaled a = some (b, m) → r a = (m * r b) % words

/-- What is known as a kernel starts, `State::new`: that each gpr is a number from 0 up. -/
def Known.start : Known where
  bound a b := if a = b ∨ a = 0 then some 0 else none
  scaled _ := none
  dead := false

theorem start_sound {r : Regs} (valid : r.Valid) : Sat Known.start r := by
  refine ⟨rfl, valid, fun a b c h => ?_, fun a b m h => by simp [Known.start] at h⟩
  simp only [Known.start] at h
  split at h
  · rename_i which
    cases h
    rcases which with rfl | rfl
    · omega
    · have := valid.low b
      have := valid.zero
      omega
  · cases h

/-! ## Bounds that follow from bounds -/

/-- The sum of two bounds, which is none if either is. -/
def plus : Option Int → Option Int → Option Int
  | some a, some b => some (a + b)
  | _, _ => none

/-- The lesser of two bounds, none being greater than any. -/
def least : Option Int → Option Int → Option Int
  | some a, some b => some (if a ≤ b then a else b)
  | some a, none => some a
  | none, b => b

/-- The greater of two bounds, none being greater than any. -/
def most : Option Int → Option Int → Option Int
  | some a, some b => some (if a ≤ b then b else a)
  | _, _ => none

theorem plus_eq_some {a b : Option Int} {c : Int} (h : plus a b = some c) :
    ∃ x y, a = some x ∧ b = some y ∧ x + y = c := by
  cases a <;> cases b <;> simp [plus] at h
  exact ⟨_, _, rfl, rfl, h⟩

/-- `a - b <= c`, and all that follows: `State::limit`. A bound no number keeps makes the state dead. GUIDE.md, "A
safe kernel": "on every way to it, the compares have kept `i + n` at or below `xs.len`". -/
def Known.limit (s : Known) (a b : Nat) (c : Int) : Known :=
  if s.dead || (s.bound a b).any (fun o => decide (o ≤ c)) then s
  else if (s.bound b a).any (fun o => decide (o + c < 0)) then { s with dead := true }
  else { s with bound := fun x y => least (s.bound x y) (plus (plus (s.bound x a) (some c)) (s.bound b y)) }

theorem any_some {p : Int → Bool} {o : Option Int} (h : o.any p = true) : ∃ c, o = some c ∧ p c = true := by
  cases o with
  | none => simp at h
  | some c => exact ⟨c, rfl, by simpa using h⟩

/-- A bound that is the lesser of two holds where each of the two does. -/
theorem least_holds {a b : Option Int} {x z : Int} (first : ∀ o, a = some o → x ≤ o) (second : ∀ n, b = some n → x ≤ n)
    (h : least a b = some z) : x ≤ z := by
  cases a with
  | none => exact second z (by simpa [least] using h)
  | some o =>
    cases b with
    | none => exact first z (by simpa [least] using h)
    | some n =>
      have one := first o rfl
      have other := second n rfl
      simp only [least, Option.some.injEq] at h
      split at h <;> omega

theorem limit_sound {s : Known} {r : Regs} (sat : Sat s r) {a b : Nat} {c : Int} (holds : r a - r b ≤ c) :
    Sat (s.limit a b c) r := by
  unfold Known.limit
  split
  · exact sat
  split
  · rename_i contradicts
    obtain ⟨o, had, below⟩ := any_some contradicts
    have := sat.bound _ _ _ had
    simp only [decide_eq_true_eq] at below
    omega
  refine ⟨sat.alive, sat.valid, fun x y z h => ?_, sat.scaled⟩
  refine least_holds (fun o old => sat.bound _ _ _ old) (fun w hw => ?_) h
  obtain ⟨u, v, hu, hv, sum⟩ := plus_eq_some hw
  obtain ⟨p, q, hp, hq, sum'⟩ := plus_eq_some hu
  cases hq
  have first := sat.bound _ _ _ hp
  have last := sat.bound _ _ _ hv
  omega

/-! ## All that follows -/

/-- What follows from the bounds by way of node `k`. -/
def Known.through (s : Known) (k : Nat) : Known :=
  { s with bound := fun x y => least (s.bound x y) (plus (s.bound x k) (s.bound k y)) }

/-- All that follows from the bounds of the nodes below `n`, as the shortest ways between them say, and `dead` where
that has a node below itself: `State::close`, which a state that `join` or `widen` made has before it is used. -/
def Known.close (s : Known) (n : Nat) : Known :=
  let all := (List.range n).foldl Known.through s
  { all with dead := all.dead || (List.range n).any fun x => (all.bound x x).any fun c => decide (c < 0) }

theorem through_sound {s : Known} {r : Regs} (sat : Sat s r) (k : Nat) : Sat (s.through k) r := by
  refine ⟨sat.alive, sat.valid, fun x y z h => ?_, sat.scaled⟩
  refine least_holds (fun o old => sat.bound _ _ _ old) (fun w hw => ?_) h
  obtain ⟨u, v, hu, hv, sum⟩ := plus_eq_some hw
  have first := sat.bound _ _ _ hu
  have last := sat.bound _ _ _ hv
  omega

theorem close_sound {s : Known} {r : Regs} (sat : Sat s r) (n : Nat) : Sat (s.close n) r := by
  have all : ∀ (nodes : List Nat) (s : Known), Sat s r → Sat (nodes.foldl Known.through s) r := by
    intro nodes
    induction nodes with
    | nil => exact fun _ sat => sat
    | cons k nodes ih => exact fun s sat => ih _ (through_sound sat k)
  have sat := all (List.range n) s sat
  refine ⟨?_, sat.valid, sat.bound, sat.scaled⟩
  simp only [Known.close, sat.alive, Bool.false_or, List.any_eq_false]
  intro x _ below
  obtain ⟨c, had, negative⟩ := any_some below
  have := sat.bound _ _ _ had
  simp only [decide_eq_true_eq] at negative
  omega

/-! ## Writes -/

/-- All of `a` taken out of what is known. -/
def Known.cleared (s : Known) (a : Nat) : Known where
  bound x y := if x = a ∧ y = a then some 0 else if x = a ∨ y = a then none else s.bound x y
  scaled x := if x = a then none else (s.scaled x).filter fun m => m.1 != a
  dead := s.dead

theorem cleared_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a : Nat} (kept : ∀ x, x ≠ a → r' x = r x)
    (valid : r'.Valid) : Sat (s.cleared a) r' := by
  refine ⟨sat.alive, valid, fun x y c h => ?_, fun x y m h => ?_⟩
  · simp only [Known.cleared] at h
    split at h
    · rename_i both
      cases h; rw [both.1, both.2]; omega
    split at h
    · cases h
    · rename_i other
      rw [kept x fun e => other (Or.inl e), kept y fun e => other (Or.inr e)]
      exact sat.bound _ _ _ h
  · simp only [Known.cleared] at h
    split at h
    · cases h
    · rename_i other
      simp only [Option.filter_eq_some_iff, bne_iff_ne] at h
      rw [kept x other, kept y h.2]
      exact sat.scaled _ _ _ h.1

/-- All of `a` forgotten, which is a number of any value, from 0 up as a gpr is: `State::forget`. GUIDE.md, "A safe
kernel", "Any other instruction that writes a gpr, or a part of one, and an `add`, a `sub`, an `inc`, a `dec` or a `lea`
that may wrap, makes it a number of any value". -/
def Known.forget (s : Known) (a : Nat) : Known := (s.cleared a).limit 0 a 0

theorem forget_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a : Nat} (kept : ∀ x, x ≠ a → r' x = r x)
    (valid : r'.Valid) : Sat (s.forget a) r' := by
  have zero := valid.zero
  have low := valid.low a
  exact limit_sound (cleared_sound sat kept valid) (by omega)

/-- GUIDE.md, "A safe kernel": "`mov` of a gpr or of a number known now ... `zero` and `xor` of a gpr with itself
write a number it follows". -/
def Known.set (s : Known) (a : Nat) (value : Int) : Known := ((s.forget a).limit a 0 value).limit 0 a (-value)

theorem set_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a : Nat} {value : Int} (is : r' a = value)
    (kept : ∀ x, x ≠ a → r' x = r x) (valid : r'.Valid) : Sat (s.set a value) r' := by
  have zero := valid.zero
  refine limit_sound (limit_sound (forget_sound sat kept valid) (by omega)) (by omega)

/-- What `a` is as a multiple: itself once, if it is no multiple of another. -/
def Known.scaledOf (s : Known) (a : Nat) : Nat × Int := (s.scaled a).getD (a, 1)

theorem scaledOf_sound {s : Known} {r : Regs} (sat : Sat s r) (b : Nat) :
    r b = ((s.scaledOf b).2 * r (s.scaledOf b).1) % words := by
  unfold Known.scaledOf
  cases h : s.scaled b with
  | none => simpa using (Int.emod_eq_of_lt (sat.valid.low b) (sat.valid.high b)).symm
  | some m => exact sat.scaled _ _ _ h

/-- `a = b + c` of another gpr `b`, where that does not wrap, which keeps what `b` is a multiple of where `c` is 0:
`State::assign`. GUIDE.md, "A safe kernel", "`mov` of a gpr ... `lea` of a gpr and a displacement", and "`mov(o, i)`
then `shl(o, 3)`". -/
def Known.copy (s : Known) (a b : Nat) (c : Int) : Known :=
  let moved := ((s.forget a).limit a b c).limit b a (-c)
  if c = 0 ∧ (s.scaledOf b).1 ≠ a then
    { moved with scaled := fun x => if x = a then some (s.scaledOf b) else moved.scaled x }
  else moved

theorem copy_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a b : Nat} {c : Int} (other : b ≠ a)
    (is : r' a = r b + c) (kept : ∀ x, x ≠ a → r' x = r x) (valid : r'.Valid) : Sat (s.copy a b c) r' := by
  have same := kept b other
  have moved : Sat (((s.forget a).limit a b c).limit b a (-c)) r' :=
    limit_sound (limit_sound (forget_sound sat kept valid) (by omega)) (by omega)
  unfold Known.copy
  split
  · rename_i multiple
    refine ⟨moved.alive, moved.valid, moved.bound, fun x y m h => ?_⟩
    simp only at h
    split at h
    · rename_i at_a
      have root : (s.scaledOf b).1 = y := by rw [Option.some.inj h]
      have times : (s.scaledOf b).2 = m := by rw [Option.some.inj h]
      rw [at_a, is, multiple.1, Int.add_zero, scaledOf_sound sat b, root, times, kept y (root ▸ multiple.2)]
    · exact moved.scaled _ _ _ h
  · exact moved

/-- `a += c`, where that does not wrap: what is known of `a` moves with it. GUIDE.md, "A safe kernel", "`add` and `sub`
of a number known now, `inc`, `dec`". -/
def Known.shift (s : Known) (a : Nat) (c : Int) : Known where
  bound x y :=
    if x = a ∧ y ≠ a then plus (s.bound x y) (some c)
    else if y = a ∧ x ≠ a then plus (s.bound x y) (some (-c))
    else s.bound x y
  scaled x := if x = a then none else (s.scaled x).filter fun m => m.1 != a
  dead := s.dead

theorem shift_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a : Nat} {c : Int} (is : r' a = r a + c)
    (kept : ∀ x, x ≠ a → r' x = r x) (valid : r'.Valid) : Sat (s.shift a c) r' := by
  refine ⟨sat.alive, valid, fun x y z h => ?_, fun x y m h => ?_⟩
  · simp only [Known.shift] at h
    split at h
    · rename_i moved
      obtain ⟨u, v, hu, hv, sum⟩ := plus_eq_some h
      cases hv
      have := sat.bound _ _ _ hu
      rw [moved.1, kept y moved.2, is]; rw [moved.1] at this; omega
    split at h
    · rename_i moved
      obtain ⟨u, v, hu, hv, sum⟩ := plus_eq_some h
      cases hv
      have := sat.bound _ _ _ hu
      rw [moved.1, kept x moved.2, is]; rw [moved.1] at this; omega
    · rename_i first second
      have := sat.bound _ _ _ h
      by_cases at_a : x = a
      · have also : y = a := Classical.byContradiction fun no => first ⟨at_a, no⟩
        rw [at_a, also] at this ⊢; omega
      · have not : y ≠ a := fun e => second ⟨e, at_a⟩
        rw [kept x at_a, kept y not]; exact this
  · simp only [Known.shift] at h
    split at h
    · cases h
    · rename_i other
      simp only [Option.filter_eq_some_iff, bne_iff_ne] at h
      rw [kept x other, kept y h.2]
      exact sat.scaled _ _ _ h.1

/-- An addition keeps its number exact where the bounds keep it from wrapping, as `State::assign` asks: above, that `b`
is not more than the most a gpr holds less `c`, and below, that it is `-c` at least. -/
theorem no_wrap {s : Known} {r : Regs} (sat : Sat s r) {b : Nat} {c u : Int}
    (fits : (0 ≤ c ∧ s.bound b 0 = some u ∧ u ≤ words - 1 - c) ∨ (c < 0 ∧ s.bound 0 b = some u ∧ u ≤ c)) :
    (r b + c) % words = r b + c := by
  have low := sat.valid.low b
  have high := sat.valid.high b
  have zero := sat.valid.zero
  rcases fits with ⟨pos, had, le⟩ | ⟨neg, had, le⟩
  · have := sat.bound _ _ _ had
    exact Int.emod_eq_of_lt (by omega) (by omega)
  · have := sat.bound _ _ _ had
    exact Int.emod_eq_of_lt (by omega) (by omega)

/-! ## Multiples -/

/-- `a = b * k`, as numbers that wrap where they may: GUIDE.md, "A safe kernel", "`lea(o, [i * 8])` makes `o` of `i`,
so does `mov(o, i)` then `shl(o, 3)`, and so does `imul(o, i, 8)`". -/
def Known.times (s : Known) (a b : Nat) (k : Int) : Known :=
  let (root, m) := s.scaledOf b
  { s.forget a with scaled := fun x => if x = a ∧ root ≠ a then some (root, m * k) else (s.forget a).scaled x }

theorem times_sound {s : Known} {r r' : Regs} (sat : Sat s r) {a b : Nat} {k : Int} (is : r' a = (r b * k) % words)
    (kept : ∀ x, x ≠ a → r' x = r x) (valid : r'.Valid) : Sat (s.times a b k) r' := by
  have forgot := forget_sound sat kept valid
  refine ⟨forgot.alive, valid, forgot.bound, fun x y m h => ?_⟩
  simp only [Known.times] at h
  split at h
  · rename_i now
    cases h
    obtain ⟨rfl, other⟩ := now
    rw [is, kept _ other, scaledOf_sound sat b, Int.mul_assoc]
    have := (Int.mul_emod ((s.scaledOf b).2 * r (s.scaledOf b).1) k words).symm
    rw [Int.mul_emod, Int.emod_emod_of_dvd _ (Int.dvd_refl _), ← Int.mul_emod]
    congr 1
    grind
  · exact forgot.scaled _ _ _ h

/-! ## Compares -/

/-- How a condition compares the first of two numbers with the second, as unsigned numbers: GUIDE.md, "A safe kernel",
"`jb`, `jae`, `ja`, `jbe`, `je` and `jne`, and their other names, say what they say, and a signed condition, `jl` say,
says nothing". -/
inductive Rel where
  | eq | ne | lt | le | gt | ge

def Rel.holds : Rel → Int → Int → Bool
  | .eq, x, y => decide (x = y)
  | .ne, x, y => decide (x ≠ y)
  | .lt, x, y => decide (x < y)
  | .le, x, y => decide (x ≤ y)
  | .gt, x, y => decide (y < x)
  | .ge, x, y => decide (y ≤ x)

/-- What flags of comparing `a` with `b + k` say on a way where `rel` holds: `State::refine`. -/
def Known.refine (s : Known) (rel : Rel) (a b : Nat) (k : Int) : Known :=
  match rel with
  | .eq => (s.limit a b k).limit b a (-k)
  | .lt => s.limit a b (k - 1)
  | .le => s.limit a b k
  | .gt => s.limit b a (-k - 1)
  | .ge => s.limit b a (-k)
  | .ne =>
    -- Not equal says more where `a` is known to be on one side of `b + k`.
    if (s.bound b a).any (fun c => decide (c ≤ -k)) then s.limit b a (-k - 1)
    else if (s.bound a b).any (fun c => decide (c ≤ k)) then s.limit a b (k - 1)
    else s

theorem refine_sound {s : Known} {r : Regs} (sat : Sat s r) {rel : Rel} {a b : Nat} {k : Int}
    (said : rel.holds (r a) (r b + k) = true) : Sat (s.refine rel a b k) r := by
  cases rel <;> simp only [Rel.holds, decide_eq_true_eq] at said <;> simp only [Known.refine]
  case eq => exact limit_sound (limit_sound sat (by omega)) (by omega)
  case lt => exact limit_sound sat (by omega)
  case le => exact limit_sound sat (by omega)
  case gt => exact limit_sound sat (by omega)
  case ge => exact limit_sound sat (by omega)
  case ne =>
    split
    · rename_i below
      obtain ⟨c, had, le⟩ := any_some below
      have := sat.bound _ _ _ had
      simp only [decide_eq_true_eq] at le
      exact limit_sound sat (by omega)
    split
    · rename_i above
      obtain ⟨c, had, le⟩ := any_some above
      have := sat.bound _ _ _ had
      simp only [decide_eq_true_eq] at le
      exact limit_sound sat (by omega)
    · exact sat

/-! ## Where ways meet -/

/-- What holds on either of two ways, the whole of the other where one is dead: `State::join`. GUIDE.md, "A safe
kernel", "where the two ways of a jump meet it is what both ways say", and a `cmov`, "which is the one or the other as
the compare says". -/
def Known.join (s t : Known) : Known :=
  if s.dead then t
  else if t.dead then s
  else
    { bound := fun x y => most (s.bound x y) (t.bound x y)
      scaled := fun x => (s.scaled x).filter fun m => t.scaled x == some m
      dead := false }

theorem join_sound {s t : Known} {r : Regs} (either : Sat s r ∨ Sat t r) : Sat (s.join t) r := by
  unfold Known.join
  split
  · rename_i dead
    exact either.resolve_left fun sat => by simp [sat.alive] at dead
  split
  · rename_i dead
    exact either.resolve_right fun sat => by simp [sat.alive] at dead
  refine ⟨rfl, either.elim (·.valid) (·.valid), fun x y c h => ?_, fun x y m h => ?_⟩
  · simp only at h
    cases first : s.bound x y with
    | none => rw [first] at h; simp [most] at h
    | some p =>
      cases second : t.bound x y with
      | none => rw [first, second] at h; simp [most] at h
      | some q =>
        rw [first, second] at h
        simp only [most, Option.some.injEq] at h
        rcases either with sat | sat
        · have := sat.bound _ _ _ first
          split at h <;> omega
        · have := sat.bound _ _ _ second
          split at h <;> omega
  · simp only [Option.filter_eq_some_iff, beq_iff_eq] at h
    exact either.elim (fun sat => sat.scaled _ _ _ h.1) (fun sat => sat.scaled _ _ _ h.2)

/-- What a loop keeps of what its head had, once another way comes round to it: each bound that the way keeps, and
none that it does not, so that a bound changes only so many times; the whole of the other where one is dead:
`State::widen`. GUIDE.md, "A safe kernel", "A loop has what holds on each way round it". -/
def Known.widen (old new : Known) : Known :=
  if new.dead then old
  else if old.dead then new
  else
    { bound := fun x y => (old.bound x y).filter fun o => (new.bound x y).any fun n => decide (n ≤ o)
      scaled := fun x => (old.scaled x).filter fun m => new.scaled x == some m
      dead := false }

theorem widen_sound {old new : Known} {r : Regs} (either : Sat old r ∨ Sat new r) : Sat (old.widen new) r := by
  unfold Known.widen
  split
  · rename_i dead
    exact either.resolve_right fun sat => by simp [sat.alive] at dead
  split
  · rename_i dead
    exact either.resolve_left fun sat => by simp [sat.alive] at dead
  refine ⟨rfl, either.elim (·.valid) (·.valid), fun x y c h => ?_, fun x y m h => ?_⟩
  · simp only [Option.filter_eq_some_iff] at h
    obtain ⟨had, kept⟩ := h
    obtain ⟨n, now, le⟩ := any_some kept
    simp only [decide_eq_true_eq] at le
    rcases either with sat | sat
    · exact sat.bound _ _ _ had
    · have := sat.bound _ _ _ now; omega
  · simp only [Option.filter_eq_some_iff, beq_iff_eq] at h
    exact either.elim (fun sat => sat.scaled _ _ _ h.1) (fun sat => sat.scaled _ _ _ h.2)

/-! ## Along the kernel -/

/-- A run of the kernel: from its entry, each step goes to a place with the gprs as the instructions leave them. -/
inductive Run {Place : Type} (entry : Place) (begins : Regs → Prop)
    (step : Place → Regs → Place → Regs → Prop) : Place → Regs → Prop where
  | start (r : Regs) (at_entry : begins r) : Run entry begins step entry r
  | step {u w : Place} {r r' : Regs} (before : Run entry begins step u r) (went : step u r w r') :
      Run entry begins step w r'

/-- What is said of each place holds wherever a run is, if it holds at the entry and each step keeps it. The rules
above are how each step does. -/
theorem known_holds {Place : Type} {entry : Place} {begins : Regs → Prop} {step : Place → Regs → Place → Regs → Prop}
    {said : Place → Known} (first : ∀ r, begins r → Sat (said entry) r)
    (each : ∀ u r w r', step u r w r' → Sat (said u) r → Sat (said w) r') {n : Place} {r : Regs}
    (run : Run entry begins step n r) : Sat (said n) r := by
  induction run with
  | start r at_entry => exact first r at_entry
  | step _ went ih => exact each _ _ _ _ went ih

/-! ## Inside a slice -/

/-- The most bytes Rust has in a slice: `isize::MAX`. -/
def isizeMax : Int := 2 ^ 63 - 1

/-- GUIDE.md, "A safe kernel": "The address is inside the slice where, on every way to it, the compares have kept
`i + n` at or below `xs.len`, `n` the elements the instruction reaches from the index ... The displacement counts in,
and the last element it reaches is rounded up ... None is before the start". -/
theorem slice_inside {s : Known} {r : Regs} (sat : Sat s r) {index len : Nat} {c n size disp bytes : Int}
    (kept : s.bound index len = some c) (enough : c ≤ -n) (size_pos : 0 < size) (disp_low : 0 ≤ disp)
    (covers : disp + bytes ≤ n * size) :
    0 ≤ r index * size + disp ∧ r index * size + disp + bytes ≤ r len * size := by
  have below := sat.bound _ _ _ kept
  have low := Int.mul_nonneg (sat.valid.low index) (Int.le_of_lt size_pos)
  have high : (r index + n) * size ≤ r len * size :=
    Int.mul_le_mul_of_nonneg_right (by omega) (Int.le_of_lt size_pos)
  rw [Int.add_mul] at high
  omega

/-- An address with no index: GUIDE.md, "A safe kernel", "inside where `xs.len` has been compared with 2 or more". -/
theorem slice_start_inside {s : Known} {r : Regs} (sat : Sat s r) {len : Nat} {c n size disp bytes : Int}
    (kept : s.bound 0 len = some c) (enough : c ≤ -n) (size_pos : 0 < size) (disp_low : 0 ≤ disp)
    (covers : disp + bytes ≤ n * size) : 0 ≤ disp ∧ disp + bytes ≤ r len * size := by
  have := slice_inside sat kept enough size_pos disp_low covers
  rw [sat.valid.zero] at this
  omega

/-- GUIDE.md, "A safe kernel": "an element of more than 8 bytes ... is reached by a gpr that holds its number times a
count known now, and a scale that is left, which together are its bytes ... The multiple wraps in no address that is
inside, for the number is below the length and a slice is no more than `isize::MAX` bytes". -/
theorem scaled_index {s : Known} {r : Regs} (sat : Sat s r) {o i len : Nat} {count scale size c n : Int}
    (multiple : s.scaled o = some (i, count)) (together : count * scale = size) (count_nonneg : 0 ≤ count)
    (scale_pos : 0 < scale) (kept : s.bound i len = some c) (enough : c ≤ -n) (n_pos : 0 < n)
    (slice : r len * size ≤ isizeMax) : r o * scale = r i * size := by
  have below := sat.bound _ _ _ kept
  have i_low := sat.valid.low i
  have is := sat.scaled _ _ _ multiple
  have count_le : count ≤ size := by
    have := Int.mul_le_mul_of_nonneg_left (show 1 ≤ scale by omega) count_nonneg
    omega
  have fits : count * r i < words := by
    have first := Int.mul_le_mul_of_nonneg_right count_le i_low
    have second := Int.mul_le_mul_of_nonneg_left (show r i ≤ r len by omega) (Int.le_trans count_nonneg count_le)
    rw [Int.mul_comm size (r len)] at second
    unfold isizeMax at slice
    unfold words
    omega
  rw [is, Int.emod_eq_of_lt (Int.mul_nonneg count_nonneg i_low) fits, Int.mul_assoc, Int.mul_comm (r i),
    ← Int.mul_assoc, together, Int.mul_comm]

/-- A number below a length is far below 2^64, "so adding to it does not wrap": GUIDE.md, "A safe kernel". -/
theorem below_a_length_fits {i len c : Int} (below : i + 1 ≤ len) (slice : len ≤ isizeMax) (c_le : c ≤ isizeMax)
    (low : 0 ≤ i + c) : (i + c) % words = i + c := by
  unfold isizeMax at slice c_le
  unfold words
  exact Int.emod_eq_of_lt low (by omega)

/-! ## Arrays, alignment and calls -/

/-- GUIDE.md, "A safe kernel": "inside the array, at a displacement known now, and at the alignment its instruction
needs". Rust keeps an array and each element of a slice at a multiple of `align`, which a number's bytes are, and an
aligned type says. -/
theorem aligned {base index size disp align need : Int} (laid : align ∣ base) (asked : need ∣ align)
    (stride : need ∣ size) (displaced : need ∣ disp) : (base + (index * size + disp)) % need = 0 :=
  Int.emod_eq_zero_of_dvd
    (Int.dvd_add (Int.dvd_trans asked laid) (Int.dvd_add (Int.dvd_trans stride (Int.dvd_mul_left _ _)) displaced))

/-- GUIDE.md, "A safe kernel": "`[xs + 32]` the array 32 bytes on, which must lie inside `xs`, at a multiple of the
callee's element size". What a callee reaches of the part it is passed is inside the array the caller has. -/
theorem part_inside {whole part from_ disp bytes : Int} (from_low : 0 ≤ from_) (fits : from_ + part ≤ whole)
    (disp_low : 0 ≤ disp) (inside : disp + bytes ≤ part) :
    0 ≤ from_ + disp ∧ from_ + disp + bytes ≤ whole := by omega

/-- GUIDE.md, "A safe kernel": "inside the array, at a displacement known now". -/
theorem array_inside {base disp bytes size : Int} (disp_low : 0 ≤ disp) (inside : disp + bytes ≤ size) :
    base ≤ base + disp ∧ base + disp + bytes ≤ base + size := by omega

/-! ## A kernel -/

/-- A slice a kernel is given: where its memory is, the bytes of an element and what each is at a multiple of, the
gpr that holds its length in elements, and that length. -/
structure Slice where
  base : Int
  size : Int
  align : Int
  len : Nat
  elements : Int
  writable : Bool

/-- An instruction's address in a slice, `[xs + index * scale + disp]`, where it moves `bytes` and needs a multiple of
`need`. The element's number is in the gpr `number`, and `index` holds `count` times it. -/
structure Access (Place : Type) where
  place : Place
  slice : Nat
  index : Nat
  number : Nat
  count : Int
  scale : Int
  disp : Int
  bytes : Int
  need : Int
  write : Bool

structure Kernel (Place : Type) where
  entry : Place
  step : Place → Regs → Place → Regs → Prop
  slices : Nat → Slice
  accesses : Access Place → Prop

/-- What Rust gives a kernel of its slices. -/
structure Given {Place : Type} (k : Kernel Place) (r : Regs) : Prop where
  valid : r.Valid
  /-- GUIDE.md, "A safe kernel": "A slice is two registers: its address, in one, and its length in elements, in the
  next". -/
  length : ∀ s, r (k.slices s).len = (k.slices s).elements
  /-- "Rust has no slice longer than `isize::MAX` bytes". -/
  short : ∀ s, (k.slices s).elements * (k.slices s).size ≤ isizeMax
  /-- "It is at a multiple of its element's alignment". -/
  laid : ∀ s, (k.slices s).align ∣ (k.slices s).base

/-- What kernite proves of a kernel. -/
structure Proved {Place : Type} (k : Kernel Place) where
  known : Place → Known
  /-- What is known as the kernel starts: each gpr is a number from 0 up, and each length is as short as Rust's. -/
  first : ∀ r, Given k r → Sat (known k.entry) r
  each : ∀ u r w r', k.step u r w r' → Sat (known u) r → Sat (known w) r'
  /-- GUIDE.md, "A safe kernel": "an instruction that writes `xs.len` is an error". -/
  lengths : ∀ u r w r', k.step u r w r' → ∀ s, r' (k.slices s).len = r (k.slices s).len
  /-- A write is of a `&mut` slice: "A write through `&[T; N]` is an error, as one to constant memory is". -/
  writes : ∀ x, k.accesses x → x.write = true → (k.slices x.slice).writable = true
  /-- The index holds `count` times the element's number, which is below the length by the elements reached. Where no
  run comes, as what is known there says by being dead, `State::holds` takes every address. -/
  index : ∀ x, k.accesses x → (known x.place).dead = false → (x.count = 1 ∧ x.number = x.index)
    ∨ (known x.place).scaled x.index = some (x.number, x.count)
  inside : ∀ x, k.accesses x → (known x.place).dead = false → ∃ c n,
    (known x.place).bound x.number (k.slices x.slice).len = some c ∧ c ≤ -n ∧ 0 < n
    ∧ 0 ≤ x.disp ∧ x.disp + x.bytes ≤ n * (k.slices x.slice).size
  /-- GUIDE.md, "A safe kernel": "a count known now, and a scale that is left, which together are its bytes". -/
  scale : ∀ x, k.accesses x → 0 < x.count ∧ 0 < x.scale ∧ x.count * x.scale = (k.slices x.slice).size
  aligned : ∀ x, k.accesses x → x.need ∣ (k.slices x.slice).align ∧ x.need ∣ (k.slices x.slice).size
    ∧ x.need ∣ x.disp

/-- The first byte that `x` reaches, where the gprs are `r`. -/
def Access.address {Place : Type} (x : Access Place) (k : Kernel Place) (r : Regs) : Int :=
  (k.slices x.slice).base + (r x.index * x.scale + x.disp)

/-- A safe x86 kernel reaches only inside the slices it is given, at the alignment each instruction needs, and writes
only those it may. -/
theorem x86_safe {Place : Type} {k : Kernel Place} (proved : Proved k) {r0 r : Regs} (given : Given k r0)
    {x : Access Place} (access : k.accesses x) (run : Run k.entry (· = r0) k.step x.place r) :
    (k.slices x.slice).base ≤ x.address k r
      ∧ x.address k r + x.bytes
          ≤ (k.slices x.slice).base + (k.slices x.slice).elements * (k.slices x.slice).size
      ∧ x.address k r % x.need = 0 ∧ (x.write = true → (k.slices x.slice).writable = true) := by
  have sat : Sat (proved.known x.place) r :=
    known_holds (fun r is => proved.first r (by rw [is]; exact given)) proved.each run
  have length : r (k.slices x.slice).len = (k.slices x.slice).elements := by
    have kept : ∀ {place : Place} {r : Regs}, Run k.entry (· = r0) k.step place r →
        r (k.slices x.slice).len = r0 (k.slices x.slice).len := by
      intro place r run
      induction run with
      | start r is => rw [is]
      | step _ went ih => rw [proved.lengths _ _ _ _ went, ih]
    rw [kept run, given.length]
  obtain ⟨c, n, bound, enough, n_pos, disp_low, covers⟩ := proved.inside x access sat.alive
  obtain ⟨count_pos, scale_pos, together⟩ := proved.scale x access
  have size_pos : 0 < (k.slices x.slice).size := by rw [← together]; exact Int.mul_pos count_pos scale_pos
  have element : r x.index * x.scale = r x.number * (k.slices x.slice).size := by
    rcases proved.index x access sat.alive with ⟨one, same⟩ | multiple
    · rw [one, Int.one_mul] at together
      rw [same, together]
    · exact scaled_index sat multiple together (Int.le_of_lt count_pos) scale_pos bound enough n_pos
        (by rw [length]; exact given.short _)
  have at_index := slice_inside sat bound enough size_pos disp_low covers
  rw [length] at at_index
  obtain ⟨need_align, need_size, need_disp⟩ := proved.aligned x access
  unfold Access.address
  rw [element]
  exact ⟨by omega, by omega, aligned (given.laid _) need_align need_size need_disp, proved.writes x access⟩

end Kernite.X86
