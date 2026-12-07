/-
The rule by which kernite's proof keeps the threads of a grid apart (`Proof::apart` of `crates/compile/src/proof.rs`):
each thread has a part of its own of a pointer's memory, the same for every access to it. Its offset is a number of one
digit for each axis whose indices it has, as in a number written in several bases, and the loops move it by whole grids
along an axis. GUIDE.md, "A safe GPU kernel": "kernite tells such an address as a number of one digit for each axis, as
in a number written in several bases".
-/

namespace Kernite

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

/-- Whether the offset has an index along the axis. -/
def Axis.used (a : Axis) : Bool := !(a.noThread && a.noBlock)

/-- The smallest step along it: a thread's, or a block's where the offset has no thread. -/
def Axis.step (a : Axis) : Int := if a.noThread then a.block else a.thread

/-- All that the threads of a grid of `blocks` blocks of `threads` along it reach. -/
def Axis.grid (a : Axis) (threads blocks : Int) : Int := if a.noBlock then a.thread * threads else a.block * blocks

/-- What the thread at `t` of its block, and the block at `b`, adds to the offset along the axis, with what the loops
move there. -/
def Axis.digit (a : Axis) (b t loops : Int) : Int := a.thread * t + a.block * b + loops

/-- What a launch holds along an axis. GUIDE.md, "A safe GPU kernel": "along each axis the threads of a block are apart
as along x, and a block's step holds theirs". -/
structure Axis.Holds (a : Axis) (threads blocks : Int) : Prop where
  /-- A block has one thread along an axis whose thread's index the offset has not, or the compares keep the threads
  that reach the memory to one index there. -/
  no_thread : a.noThread = true → a.thread = 0 ∧ (threads ≤ 1 ∨ a.threadAt.isSome)
  /-- And the grid one block along one whose block's index it has not, or the compares keep them to one. -/
  no_block : a.noBlock = true → a.block = 0 ∧ (blocks ≤ 1 ∨ a.blockAt.isSome)
  /-- A thread's step is not less than 0 whatever the launch is. -/
  nonneg : 0 ≤ a.thread
  room : a.noThread = false → a.noBlock = false → threads * a.thread ≤ a.block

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

/-- GUIDE.md, "A safe GPU kernel": "A loop moves a thread's part by whole grids along one axis". -/
def Axis.Moves (a : Axis) (threads blocks loops : Int) : Prop := ∃ k, loops = a.grid threads blocks * k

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

/-- Along an axis whose smallest step is above 0, what two threads of the grid add to the offset is the same only where
they are at one place along it, and else differs by that step or more, whatever their loops move. -/
theorem Axis.apart {a : Axis} {threads blocks b t b' t' loops loops' : Int} (holds : a.Holds threads blocks)
    (positive : 0 < a.step) (b_low : 0 ≤ b) (b_high : b < blocks) (t_low : 0 ≤ t) (t_high : t < threads)
    (b'_low : 0 ≤ b') (b'_high : b' < blocks) (t'_low : 0 ≤ t') (t'_high : t' < threads)
    (pin : a.Pinned b t) (pin' : a.Pinned b' t')
    (moves : a.Moves threads blocks loops) (moves' : a.Moves threads blocks loops') :
    (a.digit b t loops = a.digit b' t' loops' → b = b' ∧ t = t')
      ∧ (a.digit b t loops = a.digit b' t' loops' ∨ a.step ≤ a.digit b t loops - a.digit b' t' loops'
        ∨ a.step ≤ a.digit b' t' loops' - a.digit b t loops) := by
  have same := holds.same pin pin' b_low b_high t_low t_high b'_low b'_high t'_low t'_high
  obtain ⟨k, rfl⟩ := moves
  obtain ⟨k', rfl⟩ := moves'
  unfold Axis.digit Axis.grid
  unfold Axis.step at positive ⊢
  cases noThread : a.noThread with
  | true =>
    -- The threads have one index along it, so the blocks differ, by a block's step.
    have zero := (holds.no_thread noThread).1
    have one := same.1 noThread
    simp only [noThread, ↓reduceIte] at positive ⊢
    have noBlock : a.noBlock = false := by
      cases is : a.noBlock with
      | false => rfl
      | true => have := (holds.no_block is).1; omega
    simp only [noBlock, Bool.false_eq_true, ↓reduceIte, zero, Int.zero_mul, Int.zero_add]
    have eq : a.block * b + a.block * blocks * k - (a.block * b' + a.block * blocks * k')
        = a.block * ((b - b') + blocks * (k - k')) := by grind
    have := one_index positive b_low b_high b'_low b'_high eq
    exact ⟨fun same => ⟨this.1 (by omega), by omega⟩, by omega⟩
  | false =>
    simp only [noThread, Bool.false_eq_true, ↓reduceIte] at positive ⊢
    cases noBlock : a.noBlock with
    | true =>
      -- The blocks have one index along it, so the threads differ, by a thread's step.
      have zero := (holds.no_block noBlock).1
      have one := same.2 noBlock
      simp only [↓reduceIte, zero, Int.zero_mul, Int.add_zero]
      have eq : a.thread * t + a.thread * threads * k - (a.thread * t' + a.thread * threads * k')
          = a.thread * ((t - t') + threads * (k - k')) := by grind
      have := one_index positive t_low t_high t'_low t'_high eq
      exact ⟨fun same => ⟨by omega, this.1 (by omega)⟩, by omega⟩
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have room := holds.room noThread noBlock
      have block_nonneg : 0 ≤ a.block := Int.le_trans (Int.mul_nonneg (by omega) (by omega)) room
      -- How many blocks apart the two are, with the rounds of the grid.
      have eq : a.thread * t + a.block * b + a.block * blocks * k
            - (a.thread * t' + a.block * b' + a.block * blocks * k')
          = a.thread * (t - t') + a.block * ((b - b') + blocks * (k - k')) := by grind
      by_cases same_block : (b - b') + blocks * (k - k') = 0
      · have blocks_same := (digits (by omega) (by omega) same_block).1
        rw [same_block, Int.mul_zero, Int.add_zero] at eq
        by_cases same_thread : t - t' = 0
        · rw [same_thread, Int.mul_zero] at eq
          exact ⟨fun _ => ⟨by omega, by omega⟩, by omega⟩
        · have := step_or_more (Int.le_of_lt positive) same_thread
          exact ⟨fun same => by omega, by omega⟩
      · -- A block's step holds all that its threads add, and the step of one of them more.
        have apart := step_or_more block_nonneg same_block
        have most := Int.mul_le_mul_of_nonneg_left (show t - t' ≤ threads - 1 by omega) (Int.le_of_lt positive)
        have least := Int.mul_le_mul_of_nonneg_left (show -(threads - 1) ≤ t - t' by omega) (Int.le_of_lt positive)
        rw [Int.mul_neg] at least
        have all : a.thread * (threads - 1) = threads * a.thread - a.thread := by grind
        exact ⟨fun same => by omega, by omega⟩

/-- Two numbers written in digits along the same steps, whose lower digits stay within each step with room for the
bytes after them, are apart where they differ in a digit: by the highest that differs, which is by its step or more. -/
theorem nested {step add add' : Fin 3 → Int} {bytes bytes' : Int} (axes : List (Fin 3)) :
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
thread, and a digit for each axis of `order`, which is from the axis whose steps are the smallest. -/
structure Frame where
  shift : Int
  axes : Fin 3 → Axis
  order : List (Fin 3)

/-- What a launch holds for each thread to have a part of its own, on a grid of `blocks d` blocks of `threads d` along
each axis `d`. An axis the offset has no index of has one thread: GUIDE.md, "A safe GPU kernel": "An address with no
index along an axis that another address has keeps its threads along that axis to one, which the launch holds". -/
structure Frame.Holds (f : Frame) (threads blocks : Fin 3 → Int) : Prop where
  axes : ∀ d, (f.axes d).Holds (threads d) (blocks d)
  once : f.order.Nodup
  used : ∀ d, d ∈ f.order ↔ (f.axes d).used = true

/-- That the `bytes` at `start` bytes into a part are within the smallest step of its first axis, if it has one. -/
def Frame.Within (f : Frame) (start bytes : Int) : Prop :=
  ∀ first, f.order.head? = some first → 0 ≤ start ∧ start + bytes ≤ (f.axes first).step

/-- GUIDE.md, "A safe GPU kernel": "and what the axes before one add stays within one step of it": from 0 to its step
less the first's. -/
def Frame.Stacked (f : Frame) (add : Fin 3 → Int) : Prop :=
  ∀ first before d after, f.order.head? = some first → f.order = before ++ d :: after →
    0 ≤ (before.map add).sum ∧ (before.map add).sum ≤ (f.axes d).step - (f.axes first).step

/-- Where the thread whose digits are `add` reaches, `start` bytes into its part. -/
def Frame.address (f : Frame) (start : Int) (add : Fin 3 → Int) : Int := f.shift + start + (f.order.map add).sum

/-- The thread at `t d` of its block and the block at `b d` are at the indices that the compares keep them to. -/
def Frame.Pinned (f : Frame) (b t : Fin 3 → Int) : Prop := ∀ d, (f.axes d).Pinned (b d) (t d)

/-- What the thread at `t d` of its block, and the block at `b d`, adds to the offset along each axis `d`, with what the
loops move there. -/
def Frame.adds (f : Frame) (b t loops : Fin 3 → Int) : Fin 3 → Int := fun d => (f.axes d).digit (b d) (t d) (loops d)

/-- Two threads that differ along an axis differ in one the offset has, as they have one index along each other. -/
theorem Frame.Holds.differ_used {f : Frame} {threads blocks : Fin 3 → Int} (holds : f.Holds threads blocks) {d : Fin 3}
    {b t b' t' : Int} (range : 0 ≤ b ∧ b < blocks d ∧ 0 ≤ t ∧ t < threads d)
    (range' : 0 ≤ b' ∧ b' < blocks d ∧ 0 ≤ t' ∧ t' < threads d) (pin : (f.axes d).Pinned b t)
    (pin' : (f.axes d).Pinned b' t') (differ : b ≠ b' ∨ t ≠ t') : d ∈ f.order := by
  refine (holds.used d).2 (Classical.byContradiction fun not => ?_)
  simp only [Axis.used, Bool.not_eq_true, Bool.not_eq_false', Bool.and_eq_true] at not
  have same := (holds.axes d).same pin pin' range.1 range.2.1 range.2.2.1 range.2.2.2 range'.1 range'.2.1 range'.2.2.1
    range'.2.2.2
  have := same.1 not.1
  have := same.2 not.2
  omega

/-- Two threads of a grid, each reaching bytes within its own part, reach no byte in common, whatever their loops
add. -/
theorem apart_sound {f : Frame} {threads blocks b t loops b' t' loops' : Fin 3 → Int}
    {start start' bytes bytes' : Int} (holds : f.Holds threads blocks) (moved : 0 < bytes')
    (inside : f.Within start bytes) (inside' : f.Within start' bytes')
    (moves : ∀ d ∈ f.order, (f.axes d).Moves (threads d) (blocks d) (loops d))
    (moves' : ∀ d ∈ f.order, (f.axes d).Moves (threads d) (blocks d) (loops' d))
    (stacked : f.Stacked (f.adds b t loops)) (stacked' : f.Stacked (f.adds b' t' loops'))
    (range : ∀ d, 0 ≤ b d ∧ b d < blocks d ∧ 0 ≤ t d ∧ t d < threads d)
    (range' : ∀ d, 0 ≤ b' d ∧ b' d < blocks d ∧ 0 ≤ t' d ∧ t' d < threads d)
    (pin : f.Pinned b t) (pin' : f.Pinned b' t') (others : ∃ d, b d ≠ b' d ∨ t d ≠ t' d) :
    f.address start (f.adds b t loops) + bytes ≤ f.address start' (f.adds b' t' loops')
      ∨ f.address start' (f.adds b' t' loops') + bytes' ≤ f.address start (f.adds b t loops) := by
  obtain ⟨d, differ⟩ := others
  have used := holds.differ_used (range d) (range' d) (pin d) (pin' d) differ
  obtain ⟨first, head⟩ : ∃ first, f.order.head? = some first := by
    cases order : f.order with
    | nil => rw [order] at used; simp at used
    | cons first _ => exact ⟨first, rfl⟩
  have at_first := inside first head
  have at_first' := inside' first head
  -- Each axis's smallest step is the first's or more, which holds the bytes of an access.
  have steps : ∀ e ∈ f.order, 0 < (f.axes e).step := by
    intro e he
    obtain ⟨before, after, is⟩ := List.append_of_mem he
    have := stacked first before e after head is
    omega
  have each : ∀ e ∈ f.order,
      (f.adds b t loops e = f.adds b' t' loops' e → b e = b' e ∧ t e = t' e)
      ∧ (f.adds b t loops e = f.adds b' t' loops' e
        ∨ (f.axes e).step ≤ f.adds b t loops e - f.adds b' t' loops' e
        ∨ (f.axes e).step ≤ f.adds b' t' loops' e - f.adds b t loops e) := by
    intro e he
    obtain ⟨b_low, b_high, t_low, t_high⟩ := range e
    obtain ⟨b'_low, b'_high, t'_low, t'_high⟩ := range' e
    exact Axis.apart (holds.axes e) (steps e he) b_low b_high t_low t_high b'_low b'_high t'_low t'_high
      (pin e) (pin' e) (moves e he) (moves' e he)
  have fits : ∀ (add : Fin 3 → Int) (start bytes : Int), f.Stacked add →
      (0 ≤ start ∧ start + bytes ≤ (f.axes first).step) → ∀ before e after, f.order = before ++ e :: after →
      0 ≤ start + (before.map add).sum ∧ start + (before.map add).sum + bytes ≤ (f.axes e).step := by
    intro add start bytes stacked at_first before e after is
    have := stacked first before e after head is
    omega
  have := nested (step := fun e => (f.axes e).step) f.order start start' (fits _ start bytes stacked at_first)
    (fits _ start' bytes' stacked' at_first') (fun e he => (each e he).2)
    ⟨d, used, fun same => by
      have := (each d used).1 same
      omega⟩
  unfold Frame.address
  omega

end Kernite
