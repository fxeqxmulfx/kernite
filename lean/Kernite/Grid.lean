/-
A safe kernel of a grid: a GPU kernel, as GUIDE.md's "A safe GPU kernel" states it, and an x86 kernel that reads where
it is, as its "A safe kernel on a grid" states it. What kernite proves of each of their loads and stores of the memory
they are lent, what the launcher checks, and that then every thread, on every way, reaches only inside that memory, and
no two threads reach one byte where one writes it; a GPU's at its alignment too.

A pointer is one of a GPU kernel's, or a slice or an array of an x86 kernel's, whose elements are the slice's, and
which a `&mut` makes writable. A thread of a grid is its block's place in the grid and its own in its block, each
along x, y and z: `ctaid.x` and `tid.x`, `ctaid.y` and `tid.y`.

A thread's numbers here are the exact ones, `eval v`: each address is where a pointer's memory starts and one of them,
and the compares of a run hold of them. The registers hold those numbers, as kernite refuses a number whose working
out may wrap past what its register holds, or below 0: `register_arithmetic` and `fits_sound` of `Bounds.lean`. So an
x86 unsigned compare of two registers compares the numbers they hold.

A safe kernel's threads read no memory another thread may write, but by an atomic, whose number a thread takes as any
that it may load, so each thread's run is its own: whatever order the GPU or the CPUs run them in, they reach what
[`Run`] says. Two atomics of a scope of the whole grid, each of whole elements, are morally strong in PTX's memory
model where they reach one element, so no race: where both reach a byte, both reach its element whole.
-/
import Kernite.Apart
import Kernite.Flow

namespace Kernite
open Poly

/-- What a pointer parameter points to: GUIDE.md, "A safe GPU kernel", "`&xs` where the kernel takes a `*const f32`,
memory it reads, and `&mut ys` where it takes a `*mut f32`, memory it writes", and "A safe kernel on a grid", "`&x`
for a `&[f32]` and `&mut y` for a `&mut [f32]`". -/
structure Pointer where
  /-- The bytes of an element. -/
  size : Int
  /-- The bytes Rust keeps it at a multiple of: those of a number, and those an x86 slice's aligned type says. -/
  align : Int
  writable : Bool
  /-- Whether every access of its memory is atomic: GUIDE.md, "A safe kernel's atomics", "a pointer whose memory an
  atomic reaches is reached by atomics alone". -/
  atomic : Bool

/-- A load or a store of the memory a kernel is lent: GUIDE.md, "A safe GPU kernel", "each load and store of global
memory", and "A safe kernel on a grid", "each instruction that reaches a slice". -/
structure Access (Place : Type) where
  place : Place
  pointer : Nat
  /-- The bytes from where the pointer points. -/
  offset : Poly
  /-- The bytes it moves. -/
  bytes : Int
  /-- The bytes its address must be a multiple of: a GPU's moves at a multiple of them, and so does an x86 instruction
  that faults elsewhere, as `vmovaps` does; the rest, 1. -/
  need : Int
  write : Bool
  /-- Whether it is atomic, of a scope of the whole grid: GUIDE.md, "A safe kernel's atomics". -/
  atomic : Bool

structure Kernel (Place : Type) where
  flow : Flow Place
  accesses : Access Place → Prop
  pointers : Nat → Pointer

/-- One launch of a kernel: its numbers, and where the memory lent for each pointer is. GUIDE.md, "A safe kernel on a
grid", "checks that the grid runs along x, and along y and z where an address has an index along them, fewer than 2^32
threads along each, and that each condition holds": a launch is one that the launcher lets run. -/
structure Launch where
  numbers : Quantity → Int
  base : Nat → Int

/-- That an atom of a thread's is as the launch gives it, if the launch does. -/
def Launch.Gives (l : Launch) (v : Env) : Prop := ∀ q, v (.launch q) = l.numbers q

/-- The bytes of the memory lent for pointer `p`. -/
def Launch.bytes {Place : Type} (l : Launch) (k : Kernel Place) (p : Nat) : Int :=
  (k.pointers p).size * l.numbers (.len p)

/-- What Rust keeps of the memory a launcher is given. -/
structure Lent {Place : Type} (k : Kernel Place) (l : Launch) : Prop where
  /-- GUIDE.md, "A safe GPU kernel": "Memory is at a multiple of the bytes of one of its numbers, as Rust lays it
  out", and "A safe kernel": "It is at a multiple of its element's alignment". -/
  laid : ∀ p, (k.pointers p).align ∣ l.base p
  /-- GUIDE.md, "A safe GPU kernel": "Rust keeps the host from touching `ys` while the launcher has it, and from
  lending the same memory twice": memory the kernel writes is no other pointer's, as Rust lends an x86 kernel a
  `&mut` slice. -/
  once : ∀ p q, p ≠ q → (k.pointers p).writable = true →
    l.base p + l.bytes k p ≤ l.base q ∨ l.base q + l.bytes k q ≤ l.base p

/-- What kernite proves of a kernel of a grid, for a launch whose conditions hold. -/
structure Proved {Place : Type} (k : Kernel Place) (l : Launch) where
  facts : Place → List Poly
  given : Facts k.flow facts
  /-- The part of each pointer's memory that a thread has for itself. -/
  frame : Nat → Frame
  frames : ∀ p, (k.pointers p).writable = true → (k.pointers p).atomic = false →
    (frame p).Holds (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d))
  /-- Each access moves a byte or more. -/
  moved : ∀ x, k.accesses x → 0 < x.bytes
  /-- GUIDE.md, "A safe kernel's atomics": "a pointer whose memory an atomic reaches is reached by atomics alone, each
  of whole elements, at a multiple of an element's bytes". -/
  atomics : ∀ x, k.accesses x → (k.pointers x.pointer).atomic = true →
    x.atomic = true ∧ (k.pointers x.pointer).size ∣ x.need ∧ (k.pointers x.pointer).size ∣ x.bytes
  /-- GUIDE.md, "A safe GPU kernel": "writes through a `*const` pointer" is an `unsafe fn`'s, and an x86 kernel writes
  no `&[f32]`. -/
  writes : ∀ x, k.accesses x → x.write = true → (k.pointers x.pointer).writable = true
  /-- GUIDE.md, "A safe GPU kernel": "at a multiple of the bytes it moves", and "A safe kernel": "`vmovaps` of a
  `ymm`, which needs a multiple of 32, is an error in a slice of floats". Each factor of the offset is a multiple of
  what the access needs, and the memory is at one, as its elements are or the launcher checks. -/
  aligned : ∀ x, k.accesses x → (∀ m ∈ x.offset, x.need ∣ m.coef)
    ∧ (x.need ∣ (k.pointers x.pointer).align ∨ x.need ∣ l.base x.pointer)
  /-- GUIDE.md, "A safe GPU kernel": "and inside the memory the launcher lent for it", and "A safe kernel on a grid",
  "the access is inside the slice, and what kernite cannot know of that is a condition on the launch". The conditions
  `low` and `high` are over the launch alone, and the launcher checks them. -/
  inside : ∀ x, k.accesses x → ∃ low high, Least (facts x.place) x.offset low
    ∧ Least (facts x.place) (sub (sub (lent x.pointer (k.pointers x.pointer).size) x.offset) (const x.bytes)) high
    ∧ (∀ v, l.Gives v → 0 ≤ eval v low) ∧ (∀ v, l.Gives v → 0 ≤ eval v high)
  /-- GUIDE.md, "A safe GPU kernel": "each thread writes only its own part of the memory, and reads of memory the
  kernel writes only that part", and "A safe kernel on a grid", "where the slice is `&mut`, no two threads write one
  element of it, and none reads one that another writes". Where the offset has no index, the grid has one thread. Else,
  where the facts of the place hold, it is the thread's digits: GUIDE.md, "A safe GPU kernel": "which the compares keep,
  `col < cols` here, or the steps themselves do", and past them a multiple of the top: "or by multiples of a step that
  holds what all of its digits add". -/
  apart : ∀ x, k.accesses x → (k.pointers x.pointer).writable = true → (k.pointers x.pointer).atomic = false →
    (frame x.pointer).order = [] ∨ ∃ start, (frame x.pointer).Within start x.bytes
      ∧ ∀ v, v.Valid → l.Gives v → (∀ f ∈ facts x.place, 0 ≤ eval v f) → ∃ loops : Digit → Int, ∃ q : Int,
        (frame x.pointer).Moves (fun d => l.numbers (.threads d)) (fun d => l.numbers (.blocks d)) loops
        ∧ (frame x.pointer).Stacked ((frame x.pointer).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
        ∧ (frame x.pointer).Topped start x.bytes
          ((frame x.pointer).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops)
        ∧ eval v x.offset = (frame x.pointer).address start
          ((frame x.pointer).adds (fun d => v (.block d)) (fun d => v (.thread d)) loops) + (frame x.pointer).top * q
  /-- GUIDE.md, "A safe GPU kernel": "or the compares keep the threads that reach it to one index there". -/
  pinned : ∀ x, k.accesses x → (k.pointers x.pointer).writable = true → (k.pointers x.pointer).atomic = false →
    ∀ v, v.Valid → l.Gives v →
    (∀ f ∈ facts x.place, 0 ≤ eval v f) → (frame x.pointer).Pinned (fun d => v (.block d)) (fun d => v (.thread d))

/-- What kernite proves of a GPU kernel besides. -/
structure GpuProved {Place : Type} (k : Kernel Place) (l : Launch) extends Proved k l where
  /-- GUIDE.md, "A safe GPU kernel": "of whole elements, one for each of its scalars". -/
  elements : ∀ x, k.accesses x → (k.pointers x.pointer).size ∣ x.bytes
  /-- A GPU's access is at a multiple of all that it moves; or of 16 bytes, where it moves a multiple of them, as a bulk
  copy, `cp.async.bulk`, reads: GUIDE.md, "A safe kernel's bulk copies". -/
  whole : ∀ x, k.accesses x → x.need = x.bytes ∨ x.need = 16 ∧ 16 ∣ x.bytes

/-- The same thread of the grid: the same block of it and the same index there, along each axis. -/
def SameThread (v w : Env) : Prop := ∀ d, v (.block d) = w (.block d) ∧ v (.thread d) = w (.thread d)

/-- A thread, with its atoms as `v` has them, reaches `x` on this launch. -/
structure Reaches {Place : Type} (k : Kernel Place) (l : Launch) (v : Env) (x : Access Place) : Prop where
  access : k.accesses x
  run : Run k.flow x.place v
  launch : l.Gives v

/-- The first byte that a thread reaches. -/
def Access.address {Place : Type} (x : Access Place) (l : Launch) (v : Env) : Int := l.base x.pointer + eval v x.offset

variable {Place : Type} {k : Kernel Place} {l : Launch}

/-- An access at `address` of `bytes` reaches whole elements of pointer `p`'s memory: it starts at a multiple of an
element's bytes, and moves a multiple of them. PTX takes an atomic of a vector as one of each element, and two atomics
that reach one element, each whole, are morally strong in its memory model where both are of a scope of the grid. -/
def Whole (k : Kernel Place) (p : Nat) (address bytes : Int) : Prop :=
  (k.pointers p).size ∣ address ∧ (k.pointers p).size ∣ bytes

theorem grid_inside (proved : Proved k l) {v : Env} {x : Access Place} (reach : Reaches k l v x) :
    l.base x.pointer ≤ x.address l v ∧ x.address l v + x.bytes ≤ l.base x.pointer + l.bytes k x.pointer := by
  obtain ⟨valid, held⟩ := facts_hold proved.given reach.run
  obtain ⟨low, high, hlow, hhigh, low_holds, high_holds⟩ := proved.inside x reach.access
  have := inside_sound valid held hlow hhigh (low_holds v reach.launch) (high_holds v reach.launch)
  rw [reach.launch (.len x.pointer)] at this
  unfold Access.address Launch.bytes
  omega

theorem grid_aligned (proved : Proved k l) (memory : Lent k l) {v : Env} {x : Access Place}
    (reach : Reaches k l v x) : x.address l v % x.need = 0 := by
  obtain ⟨factors, base⟩ := proved.aligned x reach.access
  have base : x.need ∣ l.base x.pointer := by
    rcases base with elements | checked
    · exact Int.dvd_trans elements (memory.laid _)
    · exact checked
  exact aligned_sound base (Int.dvd_refl _) factors

theorem grid_race_free (proved : Proved k l) (memory : Lent k l) {v w : Env} {x y : Access Place}
    (first : Reaches k l v x) (second : Reaches k l w y) (others : ¬SameThread v w)
    (writes : x.write = true ∨ y.write = true) :
    (x.address l v + x.bytes ≤ y.address l w ∨ y.address l w + y.bytes ≤ x.address l v)
      ∨ (x.atomic = true ∧ y.atomic = true ∧ Whole k x.pointer (x.address l v) x.bytes
        ∧ Whole k y.pointer (y.address l w) y.bytes) := by
  by_cases same : x.pointer = y.pointer
  · have writable : (k.pointers x.pointer).writable = true := by
      rcases writes with one | other
      · exact proved.writes x first.access one
      · rw [same]; exact proved.writes y second.access other
    have writable' : (k.pointers y.pointer).writable = true := same ▸ writable
    -- Atomics of whole elements, each at a multiple of an element's bytes, reach each element whole or not at all.
    by_cases atomic : (k.pointers x.pointer).atomic = true
    · obtain ⟨xa, xneed, xsize⟩ := proved.atomics x first.access atomic
      obtain ⟨ya, yneed, ysize⟩ := proved.atomics y second.access (same ▸ atomic)
      have at_x := Int.dvd_trans xneed (Int.dvd_of_emod_eq_zero (grid_aligned proved memory first))
      have at_y := Int.dvd_trans yneed (Int.dvd_of_emod_eq_zero (grid_aligned proved memory second))
      exact Or.inr ⟨xa, ya, ⟨at_x, xsize⟩, ⟨at_y, ysize⟩⟩
    have atomic : (k.pointers x.pointer).atomic = false := by simpa using atomic
    have atomic' : (k.pointers y.pointer).atomic = false := same ▸ atomic
    refine Or.inl ?_
    obtain ⟨valid, held⟩ := facts_hold proved.given first.run
    obtain ⟨valid', held'⟩ := facts_hold proved.given second.run
    obtain ⟨d, differ⟩ : ∃ d, v (.block d) ≠ w (.block d) ∨ v (.thread d) ≠ w (.thread d) :=
      Classical.byContradiction fun none => others fun d =>
        ⟨Classical.byContradiction fun not => none ⟨d, Or.inl not⟩,
          Classical.byContradiction fun not => none ⟨d, Or.inr not⟩⟩
    have range : ∀ u : Env, u.Valid → l.Gives u → ∀ d, 0 ≤ u (.block d) ∧ u (.block d) < l.numbers (.blocks d)
        ∧ 0 ≤ u (.thread d) ∧ u (.thread d) < l.numbers (.threads d) := by
      intro u valid gives d
      refine ⟨valid.nonneg _, ?_, valid.nonneg _, ?_⟩
      · rw [← gives (.blocks d)]; exact valid.block_lt d
      · rw [← gives (.threads d)]; exact valid.thread_lt d
    -- The offset has an index along the axis they differ along.
    have pin := proved.pinned x first.access writable atomic v valid first.launch held
    have pin' := proved.pinned y second.access writable' atomic' w valid' second.launch held'
    rw [← same] at pin'
    have used := (proved.frames _ writable atomic).differ_used (range v valid first.launch d)
      (range w valid' second.launch d) (pin d) (pin' d) differ
    have order : (proved.frame x.pointer).order ≠ [] := fun none => by
      obtain ⟨_, used, _⟩ := used
      rw [none] at used
      simp at used
    obtain ⟨start, within, at_x⟩ := (proved.apart x first.access writable atomic).resolve_left order
    obtain ⟨start', within', at_y⟩ := (proved.apart y second.access writable' atomic').resolve_left (same ▸ order)
    obtain ⟨loops, q, moves, stacked, topped, eq⟩ := at_x v valid first.launch held
    obtain ⟨loops', q', moves', stacked', topped', eq'⟩ := at_y w valid' second.launch held'
    rw [← same] at within' moves' stacked' topped' eq'
    have := apart_topped (q := q) (q' := q') (proved.frames _ writable atomic) (proved.moved y second.access) within
      within' moves moves'
      stacked stacked' topped topped' (range v valid first.launch) (range w valid' second.launch) pin pin' ⟨d, differ⟩
    unfold Access.address
    rw [← same, eq, eq']
    omega
  · refine Or.inl ?_
    have a := grid_inside proved first
    have b := grid_inside proved second
    have pos := proved.moved x first.access
    have pos' := proved.moved y second.access
    have disjoint : l.base x.pointer + l.bytes k x.pointer ≤ l.base y.pointer
        ∨ l.base y.pointer + l.bytes k y.pointer ≤ l.base x.pointer := by
      rcases writes with one | other
      · exact memory.once _ _ same (proved.writes x first.access one)
      · exact (memory.once _ _ (Ne.symm same) (proved.writes y second.access other)).symm
    omega

/-- A safe kernel of a grid, a GPU's or an x86 one, reaches only inside the memory it is lent, at the alignment each
access needs, and no two of its threads reach one byte where one of them writes it, however they are run, but by two
atomics, each of whole elements, which PTX's memory model orders. -/
theorem grid_safe (proved : Proved k l) (memory : Lent k l) {v w : Env} {x y : Access Place}
    (first : Reaches k l v x) (second : Reaches k l w y) :
    (l.base x.pointer ≤ x.address l v ∧ x.address l v + x.bytes ≤ l.base x.pointer + l.bytes k x.pointer)
    ∧ x.address l v % x.need = 0
    ∧ (¬SameThread v w → x.write = true ∨ y.write = true →
        (x.address l v + x.bytes ≤ y.address l w ∨ y.address l w + y.bytes ≤ x.address l v)
        ∨ (x.atomic = true ∧ y.atomic = true ∧ Whole k x.pointer (x.address l v) x.bytes
          ∧ Whole k y.pointer (y.address l w) y.bytes)) :=
  ⟨grid_inside proved first, grid_aligned proved memory first,
    fun others writes => grid_race_free proved memory first second others writes⟩

/-- A safe GPU kernel does too, each access at a multiple of the bytes it moves, or of 16 bytes where it moves a
multiple of them. -/
theorem gpu_safe (proved : GpuProved k l) (memory : Lent k l) {v w : Env} {x y : Access Place}
    (first : Reaches k l v x) (second : Reaches k l w y) :
    (l.base x.pointer ≤ x.address l v ∧ x.address l v + x.bytes ≤ l.base x.pointer + l.bytes k x.pointer)
    ∧ (x.address l v % x.bytes = 0 ∨ x.address l v % 16 = 0 ∧ 16 ∣ x.bytes)
    ∧ (¬SameThread v w → x.write = true ∨ y.write = true →
        (x.address l v + x.bytes ≤ y.address l w ∨ y.address l w + y.bytes ≤ x.address l v)
        ∨ (x.atomic = true ∧ y.atomic = true ∧ Whole k x.pointer (x.address l v) x.bytes
          ∧ Whole k y.pointer (y.address l w) y.bytes)) := by
  obtain ⟨inside, aligned, apart⟩ := grid_safe proved.toProved memory first second
  refine ⟨inside, ?_, apart⟩
  rcases proved.whole x first.access with same | sixteen
  · exact Or.inl (same ▸ aligned)
  · exact Or.inr ⟨sixteen.1 ▸ aligned, sixteen.2⟩

end Kernite
