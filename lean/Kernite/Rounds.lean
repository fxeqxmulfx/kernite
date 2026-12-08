/-
The rounds of an mbarrier (`Certificate::flowed` of `crates/compile/src/certificate.rs`): GUIDE.md, "A safe kernel's
bulk copies". An mbarrier may go round after round: the first thread of a block arms each round, arriving at it,
`mbarrier.arrive.expect_tx`, and copying, `cp.async.bulk`, and each thread waits for it to complete,
`mbarrier.try_wait.parity`, at the parity of the arrivals it passed. PTX's mbarrier completes a phase once its arrival
came and its copies wrote the bytes that the arrival expects; its phases go 0, 1, 0, 1, and a wait for parity `p` sees
the phase of that parity complete once the phase the mbarrier is in is of the other. That is the model of when.

What is proved here is of the ways of the threads. Each thread's way drives a machine of a few states, a `Round`, one
step for each way it takes, which refuses a way that the rules do not let it take: an arrival or a copy that arms a
round before a barrier came after the wait that saw the last complete, or after a thread reached what the copies write
past that barrier; a copy twice in one round; a wait of another parity than its round's, or for a round with no
arrival; and an access of what the copies write before a wait saw them complete. The certificate says the states a
thread may be in at each place; where they are closed over the ways (`Machine.Closed`), each thread's way from the
entry is one the machine takes to its end, in a state the certificate says of the place it stops at
(`Machine.runs`).
-/
import Kernite.Phases

namespace Kernite

variable {Place State : Type}

/-! ## A machine that a thread's way drives -/

/-- A machine that a thread's way drives: its state at the entry, and the state after each way, or none where the rules
refuse the way in that state. -/
structure Machine (Place State : Type) where
  start : State
  step : Place → Place → State → Option State

/-- The state that a way from a place takes the machine to from `s`, or none where it refuses a step. -/
def Machine.run (m : Machine Place State) : State → List Place → Option State
  | s, [] => some s
  | s, [_] => some s
  | s, p :: q :: rest => (m.step p q s).bind fun s' => m.run s' (q :: rest)

/-- States at each place that the ways keep: from a state at a place, each way out goes to one at the place after. -/
def Machine.Closed (m : Machine Place State) (g : Flow Place) (at_ : Place → State → Prop) : Prop :=
  ∀ u w s, g.way u w → at_ u s → ∃ s', m.step u w s = some s' ∧ at_ w s'

/-- From a state that a place has, a way takes the machine to one that the last place of the way has. -/
theorem Machine.run_at (m : Machine Place State) {g : Flow Place} {at_ : Place → State → Prop}
    (closed : m.Closed g at_) : ∀ {run : List Place} {p : Place} {s : State}, Path g (p :: run) → at_ p s →
      ∃ s', m.run s (p :: run) = some s' ∧ at_ ((p :: run).getLast (by simp)) s'
  | [], _, s, _, at_p => ⟨s, rfl, at_p⟩
  | q :: rest, p, s, .cons way on, at_p => by
      obtain ⟨s', step, at_q⟩ := closed p q s way at_p
      obtain ⟨s'', run, at_last⟩ := Machine.run_at m closed on at_q
      exact ⟨s'', by simp [Machine.run, step, run], by simpa using at_last⟩

/-- So a way from the entry, where the entry has the machine's start, never takes a step that the rules refuse, and
the state at its end is one the certificate says of its last place. -/
theorem Machine.runs (m : Machine Place State) {g : Flow Place} {at_ : Place → State → Prop}
    (closed : m.Closed g at_) (start : at_ g.entry m.start) {run : List Place} (path : Path g run)
    (head : run.head? = some g.entry) : ∀ p, run.getLast? = some p → ∃ s, m.run m.start run = some s ∧ at_ p s := by
  intro p last
  cases run with
  | nil => simp at head
  | cons e rest =>
    simp only [List.head?_cons, Option.some.injEq] at head
    subst head
    obtain ⟨s, ran, at_end⟩ := Machine.run_at m closed path start
    refine ⟨s, ran, ?_⟩
    rw [List.getLast?_eq_some_getLast (by simp)] at last
    simp only [Option.some.injEq] at last
    rw [← last]
    exact at_end

/-! ## The rounds of an mbarrier -/

/-- Where a thread is in the rounds of an mbarrier: before its first arrival or copy, `fresh`; with a round armed, the
arrival that came, by its index, if one did, and the copies that did, a bit of each by its index, `armed`; past a wait
that saw the round complete, `done`; and past a barrier after that, with whether it reached what the copies write
since, `spent`. -/
inductive Stage where
  | fresh
  | armed (arrival : Option Nat) (issued : Nat)
  | done
  | spent (reached : Bool)
  deriving DecidableEq, Repr

/-- A thread's stage in the rounds of an mbarrier, and whether it passed an odd number of its arrivals. -/
structure Round where
  odd : Bool
  stage : Stage
  deriving DecidableEq, Repr

/-- What a way does of an mbarrier's rounds: arrives at it, by the arrival's index; copies, by the copy's index; goes
on from a wait that saw a round complete, of the parity the wait gave; passes a barrier of the block; or comes from an
access of what its copies write. -/
inductive Event where
  | arrives (i : Nat)
  | copies (i : Nat)
  | completes (parity : Nat)
  | barrier
  | reaches
  deriving DecidableEq, Repr

/-- Whether a wait saw the thread's round complete. -/
def Round.seen (r : Round) : Bool :=
  match r.stage with
  | .done | .spent _ => true
  | _ => false

/-- The round a thread is in past a way that does `event` from round `r`, if the rules let it take the way: `step` of
`Mbarrier` in `crates/compile/src/certificate.rs`. `expects` gives the bytes that each arrival expects, by its index,
and `bytes` those that the copies whose bits are set write. An mbarrier of one round, `single`, of one arrival that runs
at most once on a thread's way, as each of its copies does, completes no round but the first, of parity 0, which a
thread may wait for though it passed no arrival. -/
def Round.step (expects : Nat → Option Int) (bytes : Nat → Int) (single : Bool) (r : Round) :
    Option Event → Option Round
  | none => some r
  | some (.arrives i) =>
    match r.stage with
    | .fresh | .spent false => some ⟨!r.odd, .armed (some i) 0⟩
    | .armed none issued => some ⟨!r.odd, .armed (some i) issued⟩
    | _ => none
  | some (.copies i) =>
    if i < 64 then
      match r.stage with
      | .fresh | .spent false => some ⟨r.odd, .armed none (1 <<< i)⟩
      | .armed a issued => if issued.testBit i then none else some ⟨r.odd, .armed a (issued ||| 1 <<< i)⟩
      | _ => none
    else none
  | some (.completes parity) =>
    match r.stage with
    | .armed (some a) issued =>
      if expects a == some (bytes issued) && (parity == 0) == r.odd then some ⟨r.odd, .done⟩ else none
    | .done => if (parity == 0) == r.odd then some r else none
    | .fresh => if single && parity == 0 then some ⟨r.odd, .done⟩ else none
    | _ => none
  | some .barrier =>
    match r.stage with
    | .fresh | .armed .. => some r
    | .done | .spent _ => some ⟨r.odd, .spent false⟩
  | some .reaches =>
    match r.stage with
    | .done => some r
    | .spent _ => some ⟨r.odd, .spent true⟩
    | _ => none

end Kernite
