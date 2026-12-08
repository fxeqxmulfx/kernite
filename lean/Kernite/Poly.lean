/-
The whole numbers that kernite's proof reasons about: a sum of products of atoms, each with its factor, as `Poly` of
`crates/compile/src/numbers.rs` holds one, over the atoms of `crates/compile/src/proof.rs`.
-/
namespace Kernite

/-- A number that a launch fixes: GUIDE.md, "A safe GPU kernel", "the sizes of both, the kernel's integers". -/
inductive Quantity where
  /-- The threads of a block along axis `d`, 0 for x, 1 for y and 2 for z: `ntid.x` say. -/
  | threads (d : Fin 3)
  /-- The blocks of the grid along axis `d`: `nctaid.x` say. -/
  | blocks (d : Fin 3)
  /-- The number that a parameter is. -/
  | param (i : Nat)
  /-- The elements of the memory that a pointer parameter is lent. -/
  | len (i : Nat)
  /-- The bytes of shared memory the launch gives each block. -/
  | shared
  /-- The blocks of a cluster: `%cluster_nctarank`, 1 for a kernel that declares none. -/
  | cluster
  deriving DecidableEq

/-- An atom of a number. -/
inductive Atom where
  /-- The thread's index in its block along axis `d`, `tid.x` say. -/
  | thread (d : Fin 3)
  /-- The block's index in its grid along axis `d`, `ctaid.x` say. -/
  | block (d : Fin 3)
  /-- A number the launch gives, the same for every thread. -/
  | launch (q : Quantity)
  /-- How many times a loop has gone round, for a thread in it or past it: `Round` and `Rounds` of `numbers.rs`. -/
  | rounds (loop : Nat)
  /-- A number kernite does not follow, one loaded say: a thread may have any. -/
  | moving (k : Nat)
  /-- The block's rank in its cluster, `%cluster_ctarank`: the same for the threads of a block. -/
  | rank
  /-- A number kernite does not follow that the threads of a block have the same each time they run the instruction
  that gives it, as it gives it: one loaded from shared memory at an address that is the same for them, or worked out
  from such numbers alone. -/
  | common (k : Nat)
  deriving DecidableEq

/-- Whether the threads of a launch may differ in the atom. -/
def Atom.varies : Atom → Bool
  | .thread _ | .block _ | .rounds _ | .moving _ | .rank | .common _ => true
  | .launch _ => false

/-- Whether the atom is one that has no greatest value the launch says. -/
def Atom.moves : Atom → Bool
  | .rounds _ | .moving _ | .common _ => true
  | _ => false

/-- What each atom is, for one thread at one time. -/
abbrev Env := Atom → Int

/-- What every thread's numbers are: none is below 0, as a register's are not, along each axis a thread's index is
below the threads of a block and a block's below the blocks of the grid, and a block's rank in its cluster is below
the blocks of a cluster. -/
structure Env.Valid (v : Env) : Prop where
  nonneg : ∀ a, 0 ≤ v a
  thread_lt : ∀ d, v (.thread d) < v (.launch (.threads d))
  block_lt : ∀ d, v (.block d) < v (.launch (.blocks d))
  rank_lt : v .rank < v (.launch .cluster)

/-- A factor times a product of atoms. -/
structure Monomial where
  coef : Int
  atoms : List Atom

/-- A sum of monomials. -/
abbrev Poly := List Monomial

namespace Poly

/-- What the product of `as` is where the atoms are as `v` says. -/
def product (v : Env) : List Atom → Int
  | [] => 1
  | a :: as => v a * product v as

/-- What `p` is where the atoms are as `v` says. -/
def eval (v : Env) : Poly → Int
  | [] => 0
  | m :: p => m.coef * product v m.atoms + eval v p

def const (c : Int) : Poly := [⟨c, []⟩]

def atom (a : Atom) : Poly := [⟨1, [a]⟩]

def neg (p : Poly) : Poly := p.map fun m => ⟨-m.coef, m.atoms⟩

def add (p q : Poly) : Poly := List.append p q

def sub (p q : Poly) : Poly := add p (neg q)

/-- `m` times `q`. -/
def times (m : Monomial) (q : Poly) : Poly := q.map fun n => ⟨m.coef * n.coef, m.atoms ++ n.atoms⟩

def mul : Poly → Poly → Poly
  | [], _ => []
  | m :: p, q => add (times m q) (mul p q)

@[simp] theorem eval_nil (v : Env) : eval v [] = 0 := rfl

@[simp] theorem eval_cons (v : Env) (m : Monomial) (p : Poly) :
    eval v (m :: p) = m.coef * product v m.atoms + eval v p := rfl

@[simp] theorem eval_add (v : Env) (p q : Poly) : eval v (add p q) = eval v p + eval v q := by
  induction p with
  | nil => simp [add]
  | cons m p ih =>
    simp only [add, List.append_eq, List.cons_append, eval_cons] at ih ⊢
    omega

@[simp] theorem eval_neg (v : Env) (p : Poly) : eval v (neg p) = -eval v p := by
  induction p with
  | nil => simp [neg]
  | cons m p ih =>
    simp only [neg, List.map_cons, eval_cons, Int.neg_mul] at ih ⊢
    omega

@[simp] theorem eval_sub (v : Env) (p q : Poly) : eval v (sub p q) = eval v p - eval v q := by
  simp [sub, Int.sub_eq_add_neg]

@[simp] theorem eval_const (v : Env) (c : Int) : eval v (const c) = c := by
  simp [const, product]

@[simp] theorem eval_atom (v : Env) (a : Atom) : eval v (atom a) = v a := by
  simp [atom, product]

theorem product_append (v : Env) (as bs : List Atom) : product v (as ++ bs) = product v as * product v bs := by
  induction as with
  | nil => simp [product]
  | cons a as ih => simp [product, ih, Int.mul_assoc]

theorem eval_times (v : Env) (m : Monomial) (q : Poly) :
    eval v (times m q) = m.coef * product v m.atoms * eval v q := by
  induction q with
  | nil => simp [times]
  | cons n q ih =>
    simp only [times, List.map_cons, eval_cons, product_append] at ih ⊢
    rw [ih]
    grind

@[simp] theorem eval_mul (v : Env) (p q : Poly) : eval v (mul p q) = eval v p * eval v q := by
  induction p with
  | nil => simp [mul]
  | cons m p ih => simp [mul, eval_times, ih, Int.add_mul]

theorem product_nonneg {v : Env} (h : ∀ a, 0 ≤ v a) (as : List Atom) : 0 ≤ product v as := by
  induction as with
  | nil => simp [product]
  | cons a as ih => exact Int.mul_nonneg (h a) ih

/-- What `p` is depends on its atoms alone. -/
theorem eval_congr {v w : Env} (p : Poly) (h : ∀ m ∈ p, ∀ a ∈ m.atoms, v a = w a) : eval v p = eval w p := by
  have products : ∀ as : List Atom, (∀ a ∈ as, v a = w a) → product v as = product w as := by
    intro as
    induction as with
    | nil => intro _; rfl
    | cons a as ih =>
      intro h
      simp only [product]
      rw [h a (by simp), ih fun b hb => h b (by simp [hb])]
  induction p with
  | nil => rfl
  | cons m p ih =>
    simp only [eval_cons]
    rw [products m.atoms (h m (by simp)), ih fun n hn => h n (by simp [hn])]

/-- A number whose factors `d` divides each is a multiple of `d`, whatever its atoms are. -/
theorem dvd_eval {v : Env} {d : Int} (p : Poly) (h : ∀ m ∈ p, d ∣ m.coef) : d ∣ eval v p := by
  induction p with
  | nil => simp
  | cons m p ih =>
    simp only [eval_cons]
    refine Int.dvd_add ?_ (ih fun n hn => h n (by simp [hn]))
    exact Int.dvd_trans (h m (by simp)) (Int.dvd_mul_right _ _)

end Poly
end Kernite
