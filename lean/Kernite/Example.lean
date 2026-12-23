/-
That what the theorems ask can be had: `saxpy` of GUIDE.md meets each rule on every launch that holds its conditions,
so [`gpu_safe`] and [`grid_safe`] say of it what they say, as they do of a kernel over a matrix along two axes, and
the accesses of shared memory of its `reverse` meet those of [`shared_race_free`]. A theorem whose conditions nothing
meets would say nothing.
-/
import Kernite.Grid
import Kernite.Phases
import Kernite.X86

namespace Kernite.Example
open Kernite Poly

/-- The thread's index among the grid's, `ctaid.x * ntid.x + tid.x`. -/
def index : Poly := [⟨1, [.block 0, .launch (.threads 0)]⟩, ⟨1, [.thread 0]⟩]

/-- `n - i - 1`, not below 0 where `i < n`. -/
def below : Poly := sub (sub (atom (.launch (.param 0))) index) (const 1)

/-- `4 * i`, the bytes to the thread's float. -/
def offset : Poly := mul (const 4) index

/-- Where a thread is: before the compare of its index with `n`, or past it. -/
def flow : Flow Bool where
  entry := false
  way u w := u = false ∧ w = true
  says _ _ := [below]
  changes _ _ _ := False

/-- `ld` of `x[i]`, `ld` and `st` of `y[i]`: pointer 0 is `x`, read, and pointer 1 `y`, written. -/
def saxpy : Kernel Bool where
  flow := flow
  accesses a := a = ⟨true, 0, offset, 4, 4, false, false⟩ ∨ a = ⟨true, 1, offset, 4, 4, false, false⟩
    ∨ a = ⟨true, 1, offset, 4, 4, true, false⟩
  pointers p := ⟨4, 4, p == 1, false⟩

/-- An axis an offset has no index of. -/
def unused : Axis := ⟨0, 0, true, true, none, none⟩

/-- Each thread's part of `y` is its float: a digit of the thread's index along x, and one of the block's. -/
def part (l : Launch) : Frame :=
  ⟨0, fun d => if d = 0 then ⟨4, 4 * l.numbers (.threads 0), false, false, none, none⟩ else unused,
    [(0, false), (0, true)], 0⟩

/-- A launch that holds what the launcher checks: `x.len() >= n` and `y.len() >= n`, and a grid along x alone. -/
structure Holds (l : Launch) : Prop where
  x : l.numbers (.param 0) ≤ l.numbers (.len 0)
  y : l.numbers (.param 0) ≤ l.numbers (.len 1)
  along : ∀ d : Fin 3, d ≠ 0 → l.numbers (.threads d) ≤ 1 ∧ l.numbers (.blocks d) ≤ 1

theorem part_holds {l : Launch} (holds : Holds l) :
    (part l).Holds (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d)) where
  axes d := by
    by_cases x : d = 0
    · subst x
      exact ⟨by simp [part], by simp [part]⟩
    · have is : (part l).axes d = unused := by simp [part, x]
      rw [is]
      exact ⟨fun _ => ⟨rfl, Or.inl (holds.along d x).1⟩, fun _ => ⟨rfl, Or.inl (holds.along d x).2⟩⟩
  once := by simp [part]
  used := by
    rintro ⟨d, block⟩
    by_cases x : d = 0
    · subst x
      cases block <;> simp [part, Axis.has]
    · cases block <;> simp [part, x, unused, Axis.has]

def room (p : Nat) : Poly := mul (const 4) (sub (atom (.launch (.len p))) (atom (.launch (.param 0))))

theorem inside {l : Launch} (holds : Holds l) (p : Nat) (which : p = 0 ∨ p = 1) :
    ∃ low high, Least [below] offset low
      ∧ Least [below] (sub (sub (lent p 4) offset) (const 4)) high
      ∧ (∀ v, l.Gives v → 0 ≤ eval v low) ∧ (∀ v, l.Gives v → 0 ≤ eval v high) := by
  have only : bound false (room p) = some (room p) := by rfl
  refine ⟨[], room p, .bound (by rfl), ?_, by simp, fun v gives => ?_⟩
  · -- Four times the compare's fact taken out of the room after the access leaves `4 * (len - n)`.
    refine .fact (f := below) (q := const 4) (by simp) (by simp [Nonneg, const]) (.same ?_ (.bound only))
    intro v
    simp only [room, lent, offset, below, index, eval_sub, eval_mul, eval_const, eval_atom, eval_cons, eval_nil,
      product]
    grind
  · simp only [room, eval_mul, eval_const, eval_sub, eval_atom, gives (.len p), gives (.param 0)]
    rcases which with rfl | rfl
    · have := holds.x; omega
    · have := holds.y; omega

def proved {l : Launch} (holds : Holds l) : GpuProved saxpy l where
  facts place := if place then [below] else []
  given := ⟨rfl, fun u w way f hf => by
    obtain ⟨rfl, rfl⟩ := way
    exact Or.inr hf⟩
  frame _ := part l
  frames _ _ _ := part_holds holds
  pinned _ _ _ _ _ _ _ _ d := by
    constructor <;> intro c h <;> by_cases x : d = 0 <;> simp [part, unused, x] at h
  moved x access := by
    rcases access with rfl | rfl | rfl <;> decide
  atomics x access atomic := by
    rcases access with rfl | rfl | rfl <;> simp [saxpy] at atomic
  elements x access := by
    rcases access with rfl | rfl | rfl <;> exact Int.dvd_refl 4
  writes x access write := by
    rcases access with rfl | rfl | rfl <;> simp_all [saxpy]
  aligned x access := by
    have factors : ∀ m ∈ offset, (4 : Int) ∣ m.coef := by decide
    rcases access with rfl | rfl | rfl <;> exact ⟨factors, Or.inl (Int.dvd_refl 4)⟩
  whole x access := by
    rcases access with rfl | rfl | rfl <;> exact Or.inl rfl
  inside x access := by
    rcases access with rfl | rfl | rfl
    · exact inside holds 0 (Or.inl rfl)
    · exact inside holds 1 (Or.inr rfl)
    · exact inside holds 1 (Or.inr rfl)
  apart x access writable _ := by
    have part4 : ∃ start, (part l).Within start 4 ∧ ∀ v : Env, v.Valid → l.Gives v →
        (∀ f ∈ (if true then [below] else []), 0 ≤ eval v f) → ∃ loops : Digit → Int, ∃ q : Int,
          (part l).Moves (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d)) loops
          ∧ (part l).Stacked ((part l).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
          ∧ (part l).Topped start 4 ((part l).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
          ∧ eval v offset = (part l).address start ((part l).adds (fun d => v (.block d)) (fun d => v (.thread d))
            loops) + (part l).top * q := by
      refine ⟨0, fun first head => ?_, fun v valid gives _ =>
        ⟨fun _ => 0, 0, fun _ _ => ⟨0, by simp⟩, ?_, fun none => (none rfl).elim, ?_⟩⟩
      · cases head
        simp [part, Frame.step, Axis.step]
      · -- Before the block's digit is the thread's, which stays within a block's step.
        intro first before g after head is
        cases head
        have below := valid.thread_lt 0
        have least := valid.nonneg (.thread 0)
        rw [gives (.threads 0)] at below
        match before, is with
        | [], is => cases is; simp
        | [_], is =>
          cases is
          simp only [part, Frame.adds, Frame.step, Axis.step, Digit.index, List.map_cons, List.map_nil,
            List.sum_cons, List.sum_nil, ↓reduceIte, Bool.false_eq_true]
          omega
        | _ :: _ :: rest, is => cases rest <;> simp [part] at is
      · simp only [offset, index, part, Frame.address, Frame.adds, Frame.step, Axis.step, Digit.index, eval_mul,
          eval_const, eval_cons, eval_nil, product, gives (.threads 0), List.map_cons, List.map_nil, List.sum_cons,
          List.sum_nil, ↓reduceIte, Bool.false_eq_true, Int.mul_zero, Int.add_zero]
        grind
    rcases access with rfl | rfl | rfl <;> exact Or.inr part4

/-! ## A matrix along two axes -/

/-- The thread's column and its row among the grid's, `ctaid * ntid + tid` along x and along y. -/
def column : Poly := index

def row : Poly := [⟨1, [.block 1, .launch (.threads 1)]⟩, ⟨1, [.thread 1]⟩]

/-- `cols - column - 1` and `rows - row - 1`, not below 0 where the column and the row are below the matrix's. -/
def in_cols : Poly := sub (sub (atom (.launch (.param 0))) column) (const 1)

def in_rows : Poly := sub (sub (atom (.launch (.param 1))) row) (const 1)

/-- `4 * (row * cols + column)`, the bytes to the thread's element. -/
def element : Poly := mul (const 4) (add (mul row (atom (.launch (.param 0)))) column)

/-- GUIDE.md, "A safe GPU kernel": "A kernel over a matrix keeps its threads apart along two axes". Each thread past the
compares stores its element of pointer 0. -/
def matrix : Kernel Bool where
  flow := ⟨false, fun u w => u = false ∧ w = true, fun _ _ => [in_cols, in_rows], fun _ _ _ => False⟩
  accesses a := a = ⟨true, 0, element, 4, 4, true, false⟩
  pointers _ := ⟨4, 4, true, false⟩

/-- Along x a thread's step is 4 bytes, and along y a row's. -/
def tiled (l : Launch) : Frame :=
  ⟨0, fun d => if d = 0 then ⟨4, 4 * l.numbers (.threads 0), false, false, none, none⟩
    else if d = 1 then
      ⟨4 * l.numbers (.param 0), 4 * l.numbers (.param 0) * l.numbers (.threads 1), false, false, none, none⟩
    else unused, [(0, false), (0, true), (1, false), (1, true)], 0⟩

/-- A launch that holds what the launcher checks: `y.len() >= rows * cols`, and a grid along x and y alone. -/
structure Fits (l : Launch) : Prop where
  cols : 0 ≤ l.numbers (.param 0)
  len : l.numbers (.param 1) * l.numbers (.param 0) ≤ l.numbers (.len 0)
  along : l.numbers (.threads 2) ≤ 1 ∧ l.numbers (.blocks 2) ≤ 1

theorem tiled_holds {l : Launch} (fits : Fits l) :
    (tiled l).Holds (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d)) where
  axes d := by
    have cases : d = 0 ∨ d = 1 ∨ d = 2 := by omega
    rcases cases with rfl | rfl | rfl
    · exact ⟨by simp [tiled], by simp [tiled]⟩
    · exact ⟨by simp [tiled], by simp [tiled]⟩
    · exact ⟨fun _ => ⟨rfl, Or.inl fits.along.1⟩, fun _ => ⟨rfl, Or.inl fits.along.2⟩⟩
  once := by simp [tiled]
  used := by
    rintro ⟨d, block⟩
    have cases : d = 0 ∨ d = 1 ∨ d = 2 := by omega
    rcases cases with rfl | rfl | rfl <;> cases block <;> simp [tiled, unused, Axis.has]

/-- What a column's digit is within: a row's step, as `col < cols` keeps it, which `always` proves. -/
theorem column_in_row {v : Env} (valid : v.Valid) (held : ∀ f ∈ [in_cols, in_rows], 0 ≤ eval v f) :
    0 ≤ eval v (mul (const 4) column)
      ∧ eval v (mul (const 4) column) ≤ 4 * v (.launch (.param 0)) - 4 := by
  have low := always_sound valid held (p := mul (const 4) column) (r := []) (.bound (by rfl)) (by simp [Nonneg, shift])
  have rest := always_sound valid held (p := sub (sub (mul (const 4) (atom (.launch (.param 0)))) (const 4))
      (mul (const 4) column)) (r := [])
    (.fact (f := in_cols) (q := const 4) (by simp) (by simp [Nonneg, const])
      (.same (s' := []) (fun v => by
        simp only [in_cols, column, index, eval_sub, eval_mul, eval_const, eval_atom, eval_cons, eval_nil, product]
        grind) (.bound rfl)))
    (by simp [Nonneg, shift])
  simp only [eval_sub, eval_mul, eval_const, eval_atom] at rest low ⊢
  omega

theorem matrix_proved {l : Launch} (fits : Fits l) : Nonempty (GpuProved matrix l) := by
  -- `4 * (len - rows * cols)`, what is left of the room after an access once the compares are taken out.
  let room := mul (const 4)
    (sub (atom (.launch (.len 0))) (mul (atom (.launch (.param 1))) (atom (.launch (.param 0)))))
  have inside : ∃ low high, Least [in_cols, in_rows] element low
      ∧ Least [in_cols, in_rows] (sub (sub (lent 0 4) element) (const 4)) high
      ∧ (∀ v, l.Gives v → 0 ≤ eval v low) ∧ (∀ v, l.Gives v → 0 ≤ eval v high) := by
    refine ⟨[], room, .bound (by rfl), ?_, by simp, fun v gives => ?_⟩
    · refine .fact (f := in_rows) (q := mul (const 4) (atom (.launch (.param 0)))) (by simp)
        (by simp [Nonneg, mul, times, const, atom, add])
        (.fact (f := in_cols) (q := const 4) (by simp) (by simp [Nonneg, const])
          (.same (s' := room) (fun v => ?_) (.bound (by rfl))))
      simp only [room, lent, element, row, column, index, in_cols, in_rows, eval_sub, eval_mul, eval_add, eval_const,
        eval_atom, eval_cons, eval_nil, product]
      grind
    · simp only [room, eval_mul, eval_const, eval_sub, eval_atom, gives (.len 0), gives (.param 0), gives (.param 1)]
      have := fits.len
      omega
  refine ⟨{
    facts := fun place => if place then [in_cols, in_rows] else []
    given := ⟨rfl, fun u w way f hf => by
      obtain ⟨rfl, rfl⟩ := way
      exact Or.inr hf⟩
    frame := fun _ => tiled l
    frames := fun _ _ _ => tiled_holds fits
    pinned := fun _ _ _ _ _ _ _ _ d => by
      constructor <;> intro c h <;> rcases (show d = 0 ∨ d = 1 ∨ d = 2 by omega) with rfl | rfl | rfl <;>
        simp [tiled, unused] at h
    moved := fun x access => by cases access; decide
    atomics := fun x access atomic => by cases access; simp [matrix] at atomic
    elements := fun x access => by cases access; exact Int.dvd_refl 4
    writes := fun _ _ _ => rfl
    aligned := fun x access => by
      cases access
      have factors : ∀ m ∈ element, (4 : Int) ∣ m.coef := by decide
      exact ⟨factors, Or.inl (Int.dvd_refl 4)⟩
    whole := fun x access => by cases access; exact Or.inl rfl
    inside := fun x access => by cases access; exact inside
    apart := fun x access _ _ => by
      cases access
      refine Or.inr ⟨0, fun first head => ?_, fun v valid gives held =>
        ⟨fun _ => 0, 0, fun _ _ => ⟨0, by simp⟩, ?_, fun none => (none rfl).elim, ?_⟩⟩
      · cases head
        simp [tiled, Frame.step, Axis.step]
      · -- Before the block's digit along x is the thread's, and before the row's the column's, which stays within a
        -- row, as `col < cols` keeps it.
        intro first before g after head is
        cases head
        have := column_in_row valid held
        rw [eval_mul, eval_const, gives (.param 0)] at this
        have column : eval v column = v (.block 0) * l.numbers (.threads 0) + v (.thread 0) := by
          simp only [Example.column, index, eval_cons, eval_nil, product, gives (.threads 0)]
          grind
        have t0 := valid.thread_lt 0
        have t1 := valid.thread_lt 1
        have n0 := valid.nonneg (.thread 0)
        have n1 := valid.nonneg (.thread 1)
        rw [gives (.threads 0)] at t0
        rw [gives (.threads 1)] at t1
        have cols := fits.cols
        match before, is with
        | [], is => cases is; simp
        | [_], is =>
          cases is
          simp only [tiled, Frame.adds, Frame.step, Axis.step, Digit.index, List.map_cons, List.map_nil,
            List.sum_cons, List.sum_nil, ↓reduceIte, Bool.false_eq_true]
          omega
        | [_, _], is =>
          cases is
          simp only [tiled, Frame.adds, Frame.step, Axis.step, Digit.index, List.map_cons, List.map_nil,
            List.sum_cons, List.sum_nil, ↓reduceIte, Bool.false_eq_true, column] at this ⊢
          have nb := valid.nonneg (.block 0)
          have := Int.mul_nonneg (show 0 ≤ 4 * l.numbers (.threads 0) by omega) nb
          grind
        | [_, _, _], is =>
          cases is
          simp only [tiled, Frame.adds, Frame.step, Axis.step, Digit.index, List.map_cons, List.map_nil,
            List.sum_cons, List.sum_nil, ↓reduceIte, Bool.false_eq_true, column] at this ⊢
          have nb := valid.nonneg (.block 0)
          have := Int.mul_nonneg (show 0 ≤ 4 * l.numbers (.threads 0) by omega) nb
          have := Int.mul_nonneg (show 0 ≤ 4 * l.numbers (.param 0) by omega) n1
          have := Int.mul_le_mul_of_nonneg_left (show v (.thread 1) ≤ l.numbers (.threads 1) - 1 by omega)
            (show 0 ≤ 4 * l.numbers (.param 0) by omega)
          grind
        | _ :: _ :: _ :: _ :: rest, is => cases rest <;> simp [tiled] at is
      · simp only [element, row, Example.column, index, tiled, Frame.address, Frame.adds, Frame.step, Axis.step,
          Digit.index, eval_mul, eval_add, eval_const, eval_atom, eval_cons, eval_nil, product, gives (.threads 0),
          gives (.threads 1), gives (.param 0), List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, ↓reduceIte,
          Bool.false_eq_true, Int.mul_zero, Int.add_zero]
        simp
        grind }⟩

/-! ## Shared memory between barriers -/

/-- GUIDE.md's `reverse`: a thread writes `tile[tid.x]`, waits at the barrier, reads `tile[ntid.x - 1 - tid.x]`, and
ends. -/
def reverse : Flow (Fin 4) where
  entry := 0
  way u w := w.val = u.val + 1
  says _ _ := []
  changes _ _ _ := False

/-- Each place of `reverse` has one way on, which every thread takes, and it has no loop. -/
def waits : Barriers reverse where
  wait p := p == 1
  head _ := 0
  inLoop _ _ := False
  parted _ := False
  alike _ := True
  shares _ := true
  join _ := none
  same_way u _ _ w _ _ y _ one other _ _ := by
    have : w.val = u.val + 1 := one.way
    have : y.val = u.val + 1 := other.way
    exact Fin.ext (by omega)
  entered _ _ _ _ inside := inside.elim
  fixed _ _ _ changed := changed.elim
  counted u _ way := by
    have : (0 : Fin 4).val = u.val + 1 := way
    simp at this
  common _ _ _ _ _ changed := changed.elim
  meets _ _ _ differ := absurd trivial differ
  parts _ _ differ := absurd trivial differ
  restarts _ _ differ := absurd trivial differ
  none_between _ parted := parted.elim
  kin _ _ block := ⟨fun _ => block _ (by simp) rfl, fun _ => block⟩
  symm _ _ block := block.symm
  still _ _ _ _ kept kept' block := block.still kept kept'

def written : Reach := ⟨0, const 0, ⟨4, 0, 0⟩, 4, true, false, ⟨0, 0, 0⟩, ⟨none, none, none⟩⟩

def mirrored : Reach :=
  ⟨0, mul (const 4) (sub (atom (.launch (.threads 0))) (const 1)), ⟨-4, 0, 0⟩, 4, false, false, ⟨0, 0, 0⟩, ⟨none, none, none⟩⟩

/-! ## A barrier in a loop -/

/-- A loop that counts to what the launch gives, with a barrier in it: place 0 is the entry, place 1 the loop's head,
which compares the rounds with parameter 0, place 2 the barrier, from which it goes round, and place 3 the end. -/
def counting : Flow (Fin 4) where
  entry := 0
  way u w := u = 0 ∧ w = 1 ∨ u = 1 ∧ (w = 2 ∨ w = 3) ∨ u = 2 ∧ w = 1
  says u w :=
    if u = 1 ∧ w = 2 then [sub (sub (atom (.launch (.param 0))) (atom (.rounds 0))) (const 1)]
    else if u = 1 ∧ w = 3 then [sub (atom (.rounds 0)) (atom (.launch (.param 0)))]
    else []
  changes _ w a := w = 1 ∧ a = .rounds 0

/-- What decides a way of `counting`, the rounds and the parameter at its head, is the same for a block's threads, as
none of its places is parted. -/
theorem counted_alike (u : Fin 4) :
    Alike true (fun _ => true)
      (fun u => some (if u = (1 : Fin 4) then [atom (.rounds 0), atom (.launch (.param 0))] else []))
      (fun loop => if loop = 0 then (1 : Fin 4) else 0) (fun _ => False) u := by
  refine ⟨_, rfl, ?_⟩
  split <;> simp [atom, Atom.Same]

/-- The rounds and the parameter decide the way from `counting`'s head, and nothing decides it from another place, which
has one way. -/
theorem counted_decided : ∀ u ns,
    (fun u => some (if u = (1 : Fin 4) then [atom (.rounds 0), atom (.launch (.param 0))] else [])) u = some ns →
    ∀ v w v' x y x', Step counting (fun loop => if loop = 0 then 1 else 0) (fun loop p => loop = 0 ∧ (p = 1 ∨ p = 2))
      u v w v' → Step counting (fun loop => if loop = 0 then 1 else 0) (fun loop p => loop = 0 ∧ (p = 1 ∨ p = 2))
      u x y x' → (∀ p ∈ ns, eval v p = eval x p) → w = y := by
  intro u ns is v w v' x y x' one other same
  have ways := one.way
  have ways' := other.way
  simp only [counting] at ways ways'
  by_cases at_head : u = 1
  · subst at_head
    cases is
    have rounds := same (atom (.rounds 0)) (by simp)
    have count := same (atom (.launch (.param 0))) (by simp)
    simp only [eval_atom] at rounds count
    -- Neither way goes round, so each leaves the rounds and the count as they were.
    have kept : ∀ {v w v'}, Step counting (fun loop => if loop = 0 then 1 else 0)
        (fun loop p => loop = 0 ∧ (p = 1 ∨ p = 2)) (1 : Fin 4) v w v' → w = 2 ∨ w = 3 →
        v' (.rounds 0) = v (.rounds 0) ∧ v' (.launch (.param 0)) = v (.launch (.param 0)) := by
      intro v w v' step which
      have not : w ≠ 1 := by rcases which with rfl | rfl <;> decide
      exact ⟨step.stays 0 (by simpa using not), step.kept _ (by simp) (by simp [counting, not])⟩
    have two : w = 2 ∨ w = 3 := by simpa using ways
    have two' : y = 2 ∨ y = 3 := by simpa using ways'
    obtain ⟨r, c⟩ := kept one two
    obtain ⟨r', c'⟩ := kept other two'
    have said := one.said
    have said' := other.said
    rcases two with rfl | rfl <;> rcases two' with rfl | rfl <;> try rfl
    all_goals
      simp [counting] at said said'
      omega
  · have : u = 0 ∨ u = 2 := by
      rcases ways with ⟨h, _⟩ | ⟨h, _⟩ | ⟨h, _⟩
      · exact Or.inl h
      · exact absurd h at_head
      · exact Or.inr h
    rcases this with rfl | rfl <;> simp_all [counting]

/-- GUIDE.md: "A loop that every thread of a block goes round as often, as one that counts to what the launch gives,
may have one inside". Its head's compare is alike, its rounds being no head of a parted way. -/
def counted : Barriers counting where
  wait p := p == 2
  head loop := if loop = 0 then 1 else 0
  inLoop loop p := loop = 0 ∧ (p = 1 ∨ p = 2)
  parted _ := False
  shares _ := true
  alike := Alike true (fun _ => true)
    (fun u => some (if u = (1 : Fin 4) then [atom (.rounds 0), atom (.launch (.param 0))] else []))
    (fun loop => if loop = 0 then (1 : Fin 4) else 0) (fun _ => False)
  same_way _ alike _ _ _ _ _ _ one other agree _ := Alike.same_way counted_decided alike one other agree
  join _ := none
  entered u w loop way inside out := by
    obtain ⟨rfl, inside⟩ := inside
    simp only [counting] at way
    rcases way with ⟨rfl, rfl⟩ | ⟨rfl, rfl | rfl⟩ | ⟨rfl, rfl⟩ <;> simp_all
  fixed _ _ a changed := by
    obtain ⟨_, rfl⟩ := changed
    rfl
  common _ _ _ _ _ changed := by
    obtain ⟨_, is⟩ := changed
    cases is
  counted u loop way := by
    by_cases first : loop = 0
    · simp [counting, first]
    · simp only [first, ↓reduceIte, counting] at way
      rcases way with ⟨_, h⟩ | ⟨_, h | h⟩ | ⟨_, h⟩ <;> simp at h
  meets u _ _ differ := absurd (counted_alike u) differ
  parts u _ differ := absurd (counted_alike u) differ
  restarts u _ differ := absurd (counted_alike u) differ
  none_between _ parted := parted.elim
  kin _ _ block := ⟨fun _ => block _ (by simp) rfl, fun _ => block⟩
  symm _ _ block := block.symm
  still _ _ _ _ kept kept' block := block.still kept kept'

/-- The places before the barrier are since the top, and those past it since the barrier. -/
theorem since {o : Option (Fin 4)} {p : Fin 4} (here : waits.Since o p) :
    (p.val ≤ 1 → o = none) ∧ (2 ≤ p.val → o = some 1) := by
  induction here with
  | top => simp [reverse]
  | @passed b w barrier way =>
    have at_barrier : b = 1 := by simpa [waits] using barrier
    have : w.val = b.val + 1 := way
    subst at_barrier
    exact ⟨fun early => by simp at this; omega, fun _ => rfl⟩
  | @on o u w before no way ih =>
    have not_barrier : u.val ≠ 1 := fun at_one => by
      have : u = 1 := Fin.ext at_one
      subst this
      simp [waits] at no
    have : w.val = u.val + 1 := way
    exact ⟨fun _ => ih.1 (by omega), fun _ => ih.2 (by omega)⟩

def shared : SharedProved waits where
  reach p := if p = 0 then some written else if p = 2 then some mirrored else none
  facts _ := []
  given := ⟨rfl, by simp⟩
  narrowed x a here d := by
    split at here
    · cases here
      exact ⟨Or.inl (by rcases d with ⟨_ | _ | _ | _, _⟩ <;> rfl), Or.inl (by rcases d with ⟨_ | _ | _ | _, _⟩ <;> rfl)⟩
    split at here
    · cases here
      exact ⟨Or.inl (by rcases d with ⟨_ | _ | _ | _, _⟩ <;> rfl), Or.inl (by rcases d with ⟨_ | _ | _ | _, _⟩ <;> rfl)⟩
    · cases here
  -- A grid along x alone, which the launcher checks.
  holds p := p = sub (const 1) (atom (.launch (.threads 1))) ∨ p = sub (const 1) (atom (.launch (.threads 2)))
  launched p one v w still := by
    rcases one with rfl | rfl <;> simp [still _ (rfl : Atom.moves (.launch _) = false)]
  race_free o x y a b first second x_at y_at writes _ := by
    have place : ∀ p r, (if p = (0 : Fin 4) then some written else if p = 2 then some mirrored else none) = some r →
        p = 0 ∧ r = written ∨ p = 2 ∧ r = mirrored := by
      intro p r here
      split at here
      · exact Or.inl ⟨‹_›, by cases here; rfl⟩
      split at here
      · exact Or.inr ⟨‹_›, by cases here; rfl⟩
      · cases here
    rcases place x a x_at with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> rcases place y b y_at with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · -- Each thread's own word: 4 bytes apart for each thread.
      have still : written.Still := by simp [Reach.Still, written, const]
      refine .distance ⟨still, still⟩ 0 4 ⟨1, 0, 0⟩ rfl rfl (by simp [written]) (fun e f ef pos le => ?_)
        (fun e zero => ?_) (by decide)
      · rcases e with ⟨_ | _ | _ | _, he⟩ <;> rcases f with ⟨_ | _ | _ | _, hf⟩ <;>
          simp only [Axes.get] at pos le <;> first | omega | exact absurd rfl ef
      · rcases e with ⟨_ | _ | _ | _, he⟩
        · simp [Axes.get] at zero
        · exact Or.inl (Or.inl rfl)
        · exact Or.inl (Or.inr rfl)
        · omega
    · -- The write is before the barrier and the read past it.
      have early := (since first).1 (by decide)
      have late := (since second).2 (by decide)
      rw [early] at late
      cases late
    · have early := (since second).1 (by decide)
      have late := (since first).2 (by decide)
      rw [early] at late
      cases late
    · simp [mirrored] at writes

end Kernite.Example

namespace Kernite.X86.Example
open Kernite.X86

/-- GUIDE.md's `sum` of a slice of integers: at place 1 it compares `i` with the length, and at place 2, past `jae`,
it adds `[xs + i * 8]` and goes round. Gpr 1 is `xs.len`, and gpr 2 is `i`. -/
def step (u : Nat) (r : Regs) (w : Nat) (r' : Regs) : Prop :=
  r'.Valid ∧ (u = 0 ∧ w = 1 ∧ (∀ a, a ≠ 2 → r' a = r a)
    ∨ u = 1 ∧ w = 2 ∧ r 2 < r 1 ∧ r' = r
    ∨ u = 2 ∧ w = 1 ∧ ∀ a, a ≠ 2 → r' a = r a)

def sum (xs : Slice) : Kernel Nat where
  entry := 0
  step := step
  slices _ := { xs with size := 8, align := 8, len := 1, writable := false }
  accesses x := x = ⟨2, 0, 2, 2, 1, 8, 0, 8, 8, false⟩

/-- Past the compare, `i - xs.len <= -1`. -/
def known (place : Nat) : Known := if place = 2 then Known.start.limit 2 1 (-1) else Known.start

def proved (xs : Slice) : Proved (sum xs) where
  known := known
  first r given := by simpa [known, sum] using start_sound given.valid
  each u r w r' went sat := by
    obtain ⟨valid, ways⟩ := went
    rcases ways with ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, below, rfl⟩ | ⟨rfl, rfl, _⟩
    · exact start_sound valid
    · show Sat (Known.start.limit 2 1 (-1)) r'
      exact limit_sound (start_sound valid) (by omega)
    · exact start_sound valid
  lengths u r w r' went s := by
    obtain ⟨_, ways⟩ := went
    rcases ways with ⟨_, _, kept⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, kept⟩
    · exact kept 1 (by decide)
    · rfl
    · exact kept 1 (by decide)
  writes x access write := by cases access; cases write
  index x access _ := by cases access; exact Or.inl ⟨rfl, rfl⟩
  inside x access _ := by
    cases access
    exact ⟨-1, 1, rfl, by decide, by decide, by decide, by simp [sum]⟩
  scale x access := by cases access; exact ⟨by decide, by decide, by simp [sum]⟩
  aligned x access := by cases access; simp [sum]

end Kernite.X86.Example
