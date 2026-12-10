/-
The rule by which kernite's proof keeps the threads of a grid apart (`Proof::apart` of `crates/compile/src/proof.rs`):
each thread has a part of its own of a pointer's memory, the same for every access to it. Its offset is a number of one
digit for each index whose step it has, the thread's along an axis or the block's, as in a number written in several
bases, and the loops move it by whole grids of a digit, or by multiples of a step above all of its digits. GUIDE.md,
"A safe GPU kernel": "kernite tells such an address as a number of one digit for each index".
-/

namespace Kernite

/-- A digit of a thread's part of a pointer's memory: of the thread's index in its block along axis `.1`, or of the
block's in its grid where `.2`. -/
abbrev Digit := Fin 3 × Bool

/-- One axis of a thread's part of a pointer's memory, on one launch: what multiplies the thread's index in its block
along it, and the block's in its grid. `noThread` and `noBlock` say that kernite has the number 0 there, not a number
that a launch may make 0. -/
structure Axis where
  thread : Int
  block : Int
  noThread : Bool
  noBlock : Bool
  /-- The index of the thread along the axis, and of the block, that compares keep each thread that reaches the memory
  to, where they do. -/
  threadAt : Option Int
  blockAt : Option Int

/-- The step of its digit of the block's index, where `block`, or of the thread's: what one more of the index adds. -/
def Axis.step (a : Axis) (block : Bool) : Int := if block then a.block else a.thread

/-- Whether the offset has the index of the digit, the block's where `block`, or the thread's. -/
def Axis.has (a : Axis) (block : Bool) : Bool := if block then !a.noBlock else !a.noThread

/-- What a launch holds along an axis. GUIDE.md, "A safe GPU kernel": "along each axis the threads of a block are apart
as along x". -/
structure Axis.Holds (a : Axis) (threads blocks : Int) : Prop where
  /-- A block has one thread along an axis whose thread's index the offset has not, or the compares keep the threads
  that reach the memory to one index there. -/
  no_thread : a.noThread = true → a.thread = 0 ∧ (threads ≤ 1 ∨ a.threadAt.isSome)
  /-- And the grid one block along one whose block's index it has not, or the compares keep them to one. -/
  no_block : a.noBlock = true → a.block = 0 ∧ (blocks ≤ 1 ∨ a.blockAt.isSome)

/-- The thread at `t` of its block and the block at `b` are at the indices that the compares keep them to. -/
def Axis.Pinned (a : Axis) (b t : Int) : Prop := (∀ c, a.threadAt = some c → t = c) ∧ (∀ c, a.blockAt = some c → b = c)

/-- Two threads that reach the memory have one index along an axis that the offset has no index of. -/
theorem Axis.Holds.same {a : Axis} {threads blocks b t b' t' : Int} (holds : a.Holds threads blocks)
    (pin : a.Pinned b t) (pin' : a.Pinned b' t') (b_low : 0 ≤ b) (b_high : b < blocks) (t_low : 0 ≤ t)
    (t_high : t < threads) (b'_low : 0 ≤ b') (b'_high : b' < blocks) (t'_low : 0 ≤ t') (t'_high : t' < threads) :
    (a.noThread = true → t = t') ∧ (a.noBlock = true → b = b') := by
  refine ⟨fun none => ?_, fun none => ?_⟩
  · rcases (holds.no_thread none).2 with one | some_
    · omega
    · obtain ⟨c, is⟩ := Option.isSome_iff_exists.1 some_
      rw [pin.1 c is, pin'.1 c is]
  · rcases (holds.no_block none).2 with one | some_
    · omega
    · obtain ⟨c, is⟩ := Option.isSome_iff_exists.1 some_
      rw [pin.2 c is, pin'.2 c is]

/-- A number between `-radix` and `radix` that with a multiple of `radix` makes 0 is 0, as the multiple is. -/
theorem digits {radix d k : Int} (low : -radix < d) (high : d < radix) (zero : d + radix * k = 0) :
    d = 0 ∧ k = 0 := by
  have pos : 0 ≤ radix := by omega
  rcases Int.lt_trichotomy k 0 with neg | rfl | more
  · have := Int.mul_le_mul_of_nonneg_left (show k ≤ -1 by omega) pos
    omega
  · omega
  · have := Int.mul_le_mul_of_nonneg_left (show 1 ≤ k by omega) pos
    omega

/-- A step times a number that is not 0 is the step or more, one way or the other. -/
theorem step_or_more {step n : Int} (nonneg : 0 ≤ step) (not : n ≠ 0) : step ≤ step * n ∨ step * n ≤ -step := by
  rcases Int.lt_or_gt_of_ne not with neg | more
  · have := Int.mul_le_mul_of_nonneg_left (show n ≤ -1 by omega) nonneg
    omega
  · have := Int.mul_le_mul_of_nonneg_left (show 1 ≤ n by omega) nonneg
    omega

/-- A step times the indices that differ, of `count` of them, and the whole rounds of them: it is 0 only where neither
differs, and else the step or more, one way or the other. -/
theorem one_index {step count i i' k k' : Int} (positive : 0 < step) (low : 0 ≤ i) (high : i < count)
    (low' : 0 ≤ i') (high' : i' < count) {d : Int} (is : d = step * ((i - i') + count * (k - k'))) :
    (d = 0 → i = i') ∧ (d = 0 ∨ step ≤ d ∨ d ≤ -step) := by
  by_cases zero : (i - i') + count * (k - k') = 0
  · have := (digits (by omega) (by omega) zero).1
    rw [zero, Int.mul_zero] at is
    exact ⟨fun _ => by omega, Or.inl is⟩
  · have := step_or_more (Int.le_of_lt positive) zero
    exact ⟨fun none => by omega, Or.inr (by omega)⟩

/-- Two numbers written in digits along the same steps, whose lower digits stay within each step with room for the
bytes after them, are apart where they differ in a digit: by the highest that differs, which is by its step or more. -/
theorem nested {α : Type} {step add add' : α → Int} {bytes bytes' : Int} (axes : List α) :
    ∀ lower lower' : Int,
    (∀ before d after, axes = before ++ d :: after →
      0 ≤ lower + (before.map add).sum ∧ lower + (before.map add).sum + bytes ≤ step d) →
    (∀ before d after, axes = before ++ d :: after →
      0 ≤ lower' + (before.map add').sum ∧ lower' + (before.map add').sum + bytes' ≤ step d) →
    (∀ d ∈ axes, add d = add' d ∨ step d ≤ add d - add' d ∨ step d ≤ add' d - add d) →
    (∃ d ∈ axes, add d ≠ add' d) →
    lower + (axes.map add).sum + bytes ≤ lower' + (axes.map add').sum
      ∨ lower' + (axes.map add').sum + bytes' ≤ lower + (axes.map add).sum := by
  induction axes with
  | nil => intro _ _ _ _ _ differ; simp at differ
  | cons d rest ih =>
    intro lower lower' fits fits' apart differ
    simp only [List.map_cons, List.sum_cons]
    by_cases higher : ∃ e ∈ rest, add e ≠ add' e
    · have := ih (lower + add d) (lower' + add' d)
        (fun before e after is => by
          have := fits (d :: before) e after (by rw [is]; rfl)
          simp only [List.map_cons, List.sum_cons] at this
          omega)
        (fun before e after is => by
          have := fits' (d :: before) e after (by rw [is]; rfl)
          simp only [List.map_cons, List.sum_cons] at this
          omega)
        (fun e he => apart e (List.mem_cons_of_mem _ he)) higher
      omega
    · -- The digits past `d` are the same, so `d` is the highest that differs.
      have same : rest.map add = rest.map add' := List.map_congr_left fun e he =>
        Classical.byContradiction fun not => higher ⟨e, he, not⟩
      have here : add d ≠ add' d := by
        obtain ⟨e, he, not⟩ := differ
        rcases List.mem_cons.1 he with rfl | later
        · exact not
        · exact absurd ⟨e, later, not⟩ higher
      have first := fits [] d rest rfl
      have first' := fits' [] d rest rfl
      have := apart d (List.mem_cons_self ..)
      simp only [List.map_nil, List.sum_nil, Int.add_zero] at first first'
      rw [same]
      omega

/-- The part of a pointer's memory that a thread has for itself, on one launch: its offset is `shift`, the same for each
thread, and a digit for each index of `order`, which is from the digit whose step is the smallest; and, where `top` is
not 0, a multiple of `top`, a step that holds what all of the digits add. -/
structure Frame where
  shift : Int
  axes : Fin 3 → Axis
  order : List Digit
  top : Int

/-- The step of digit `g`: what one more of its index adds. -/
def Frame.step (f : Frame) (g : Digit) : Int := (f.axes g.1).step g.2

/-- What a launch holds for each thread to have a part of its own, on a grid of `blocks d` blocks of `threads d` along
each axis `d`. An axis the offset has no index of has one thread: GUIDE.md, "A safe GPU kernel": "An address with no
index along an axis that another address has keeps its threads along that axis to one, which the launch holds". -/
structure Frame.Holds (f : Frame) (threads blocks : Fin 3 → Int) : Prop where
  axes : ∀ d, (f.axes d).Holds (threads d) (blocks d)
  once : f.order.Nodup
  used : ∀ g : Digit, g ∈ f.order ↔ (f.axes g.1).has g.2 = true

/-- That the `bytes` at `start` bytes into a part are within the step of its first digit, if it has one. -/
def Frame.Within (f : Frame) (start bytes : Int) : Prop :=
  ∀ first, f.order.head? = some first → 0 ≤ start ∧ start + bytes ≤ f.step first

/-- GUIDE.md, "A safe GPU kernel": "and what the digits before one add stays within its step": from 0 to its step less
the first's. -/
def Frame.Stacked (f : Frame) (add : Digit → Int) : Prop :=
  ∀ first before g after, f.order.head? = some first → f.order = before ++ g :: after →
    0 ≤ (before.map add).sum ∧ (before.map add).sum ≤ f.step g - f.step first

/-- Where the thread whose digits are `add` reaches, `start` bytes into its part. -/
def Frame.address (f : Frame) (start : Int) (add : Digit → Int) : Int := f.shift + start + (f.order.map add).sum

/-- The thread at `t d` of its block and the block at `b d` are at the indices that the compares keep them to. -/
def Frame.Pinned (f : Frame) (b t : Fin 3 → Int) : Prop := ∀ d, (f.axes d).Pinned (b d) (t d)

/-- The index of digit `g` of the thread at `t d` of its block, and the block at `b d`, along each axis `d`. -/
def Digit.index (b t : Fin 3 → Int) (g : Digit) : Int := if g.2 then b g.1 else t g.1

/-- How many indices digit `g` has, on a grid of `blocks d` blocks of `threads d` along each axis `d`. -/
def Digit.count (threads blocks : Fin 3 → Int) (g : Digit) : Int := if g.2 then blocks g.1 else threads g.1

/-- What the thread at `t d` of its block, and the block at `b d`, adds to the offset by each digit, with what the loops
move there. -/
def Frame.adds (f : Frame) (b t : Fin 3 → Int) (loops : Digit → Int) : Digit → Int :=
  fun g => f.step g * Digit.index b t g + loops g

/-- GUIDE.md, "A safe GPU kernel": "A loop moves a thread's part by whole grids of one digit". -/
def Frame.Moves (f : Frame) (threads blocks : Fin 3 → Int) (loops : Digit → Int) : Prop :=
  ∀ g ∈ f.order, ∃ k, loops g = f.step g * Digit.count threads blocks g * k

/-- GUIDE.md, "A safe GPU kernel": "or by multiples of a step that holds what all of its digits add": the bytes at
`start` into the part, past what the digits add by `add`, are within the frame's top step, where it has one. -/
def Frame.Topped (f : Frame) (start bytes : Int) (add : Digit → Int) : Prop :=
  f.top ≠ 0 → 0 ≤ start + (f.order.map add).sum ∧ start + (f.order.map add).sum + bytes ≤ f.top

/-- Two threads that differ along an axis differ in a digit the offset has, as they have one index along each other. -/
theorem Frame.Holds.differ_used {f : Frame} {threads blocks : Fin 3 → Int} (holds : f.Holds threads blocks) {d : Fin 3}
    {b t b' t' : Int} (range : 0 ≤ b ∧ b < blocks d ∧ 0 ≤ t ∧ t < threads d)
    (range' : 0 ≤ b' ∧ b' < blocks d ∧ 0 ≤ t' ∧ t' < threads d) (pin : (f.axes d).Pinned b t)
    (pin' : (f.axes d).Pinned b' t') (differ : b ≠ b' ∨ t ≠ t') :
    ∃ block, (d, block) ∈ f.order ∧ (if block then b else t) ≠ (if block then b' else t') := by
  have same := (holds.axes d).same pin pin' range.1 range.2.1 range.2.2.1 range.2.2.2 range'.1 range'.2.1 range'.2.2.1
    range'.2.2.2
  rcases differ with differ | differ
  · refine ⟨true, (holds.used (d, true)).2 ?_, by simpa using differ⟩
    cases none : (f.axes d).noBlock
    · simp [Axis.has, none]
    · exact absurd (same.2 none) differ
  · refine ⟨false, (holds.used (d, false)).2 ?_, by simpa using differ⟩
    cases none : (f.axes d).noThread
    · simp [Axis.has, none]
    · exact absurd (same.1 none) differ

/-- Two threads of a grid, each reaching bytes within its own part, reach no byte in common, whatever their loops
add. -/
theorem apart_sound {f : Frame} {threads blocks b t b' t' : Fin 3 → Int} {loops loops' : Digit → Int}
    {start start' bytes bytes' : Int} (holds : f.Holds threads blocks) (moved : 0 < bytes')
    (inside : f.Within start bytes) (inside' : f.Within start' bytes')
    (moves : f.Moves threads blocks loops) (moves' : f.Moves threads blocks loops')
    (stacked : f.Stacked (f.adds b t loops)) (stacked' : f.Stacked (f.adds b' t' loops'))
    (range : ∀ d, 0 ≤ b d ∧ b d < blocks d ∧ 0 ≤ t d ∧ t d < threads d)
    (range' : ∀ d, 0 ≤ b' d ∧ b' d < blocks d ∧ 0 ≤ t' d ∧ t' d < threads d)
    (pin : f.Pinned b t) (pin' : f.Pinned b' t') (others : ∃ d, b d ≠ b' d ∨ t d ≠ t' d) :
    f.address start (f.adds b t loops) + bytes ≤ f.address start' (f.adds b' t' loops')
      ∨ f.address start' (f.adds b' t' loops') + bytes' ≤ f.address start (f.adds b t loops) := by
  obtain ⟨d, differ⟩ := others
  obtain ⟨block, used, differs⟩ := holds.differ_used (range d) (range' d) (pin d) (pin' d) differ
  obtain ⟨first, head⟩ : ∃ first, f.order.head? = some first := by
    cases order : f.order with
    | nil => rw [order] at used; simp at used
    | cons first _ => exact ⟨first, rfl⟩
  have at_first := inside first head
  have at_first' := inside' first head
  -- Each digit's step is the first's or more, which holds the bytes of an access.
  have steps : ∀ g ∈ f.order, 0 < f.step g := by
    intro g hg
    obtain ⟨before, after, is⟩ := List.append_of_mem hg
    have := stacked first before g after head is
    omega
  have each : ∀ g ∈ f.order,
      (f.adds b t loops g = f.adds b' t' loops' g → Digit.index b t g = Digit.index b' t' g)
      ∧ (f.adds b t loops g = f.adds b' t' loops' g
        ∨ f.step g ≤ f.adds b t loops g - f.adds b' t' loops' g
        ∨ f.step g ≤ f.adds b' t' loops' g - f.adds b t loops g) := by
    rintro ⟨e, blk⟩ hg
    obtain ⟨k, hk⟩ := moves _ hg
    obtain ⟨k', hk'⟩ := moves' _ hg
    have low_high : 0 ≤ Digit.index b t (e, blk) ∧ Digit.index b t (e, blk) < Digit.count threads blocks (e, blk)
        ∧ 0 ≤ Digit.index b' t' (e, blk) ∧ Digit.index b' t' (e, blk) < Digit.count threads blocks (e, blk) := by
      obtain ⟨b_low, b_high, t_low, t_high⟩ := range e
      obtain ⟨b'_low, b'_high, t'_low, t'_high⟩ := range' e
      cases blk <;> simp only [Digit.index, Digit.count, Bool.false_eq_true, ↓reduceIte] <;> omega
    have eq : f.adds b t loops (e, blk) - f.adds b' t' loops' (e, blk) = f.step (e, blk)
        * ((Digit.index b t (e, blk) - Digit.index b' t' (e, blk))
          + Digit.count threads blocks (e, blk) * (k - k')) := by
      simp only [Frame.adds, hk, hk']
      grind
    have := one_index (steps _ hg) low_high.1 low_high.2.1 low_high.2.2.1 low_high.2.2.2 eq
    exact ⟨fun same => this.1 (by omega), by omega⟩
  have fits : ∀ (add : Digit → Int) (start bytes : Int), f.Stacked add →
      (0 ≤ start ∧ start + bytes ≤ f.step first) → ∀ before g after, f.order = before ++ g :: after →
      0 ≤ start + (before.map add).sum ∧ start + (before.map add).sum + bytes ≤ f.step g := by
    intro add start bytes stacked at_first before g after is
    have := stacked first before g after head is
    omega
  have := nested (step := f.step) f.order start start' (fits _ start bytes stacked at_first)
    (fits _ start' bytes' stacked' at_first') (fun g hg => (each g hg).2)
    ⟨(d, block), used, fun same => differs ((each (d, block) used).1 same)⟩
  unfold Frame.address
  omega

/-- Two threads of a grid, each reaching bytes within its own part moved by a multiple of the top step, `q` and `q'`,
reach no byte in common: where the multiples differ, by the top or more, which holds what the digits add; and else as
`apart_sound` says. -/
theorem apart_topped {f : Frame} {threads blocks b t b' t' : Fin 3 → Int} {loops loops' : Digit → Int}
    {start start' bytes bytes' q q' : Int} (holds : f.Holds threads blocks) (moved : 0 < bytes')
    (inside : f.Within start bytes) (inside' : f.Within start' bytes')
    (moves : f.Moves threads blocks loops) (moves' : f.Moves threads blocks loops')
    (stacked : f.Stacked (f.adds b t loops)) (stacked' : f.Stacked (f.adds b' t' loops'))
    (topped : f.Topped start bytes (f.adds b t loops)) (topped' : f.Topped start' bytes' (f.adds b' t' loops'))
    (range : ∀ d, 0 ≤ b d ∧ b d < blocks d ∧ 0 ≤ t d ∧ t d < threads d)
    (range' : ∀ d, 0 ≤ b' d ∧ b' d < blocks d ∧ 0 ≤ t' d ∧ t' d < threads d)
    (pin : f.Pinned b t) (pin' : f.Pinned b' t') (others : ∃ d, b d ≠ b' d ∨ t d ≠ t' d) :
    f.address start (f.adds b t loops) + f.top * q + bytes ≤ f.address start' (f.adds b' t' loops') + f.top * q'
      ∨ f.address start' (f.adds b' t' loops') + f.top * q' + bytes'
        ≤ f.address start (f.adds b t loops) + f.top * q := by
  have same := apart_sound holds moved inside inside' moves moves' stacked stacked' range range' pin pin' others
  by_cases equal : f.top * q = f.top * q'
  · omega
  · have zero : f.top ≠ 0 := fun z => equal (by rw [z, Int.zero_mul, Int.zero_mul])
    obtain ⟨low, high⟩ := topped zero
    obtain ⟨low', high'⟩ := topped' zero
    have pos : 0 < f.top := by omega
    have differ : q - q' ≠ 0 := fun d => equal (by rw [show q = q' by omega])
    have far := step_or_more (Int.le_of_lt pos) differ
    rw [Int.mul_sub] at far
    unfold Frame.address
    omega

end Kernite
