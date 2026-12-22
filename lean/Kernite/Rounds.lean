/-
The rounds of an mbarrier (`Certificate::flowed` of `crates/compile/src/certificate.rs`): GUIDE.md, "A safe kernel's
bulk copies". An mbarrier may go round after round: the first thread of a block arms each round, arriving at it,
`mbarrier.arrive.expect_tx`, and copying, `cp.async.bulk`, and each thread waits for it to complete,
`mbarrier.try_wait.parity`, at the parity of the arrivals it passed. PTX's mbarrier completes a phase once its arrival
came and its copies wrote the bytes that the arrival expects; its phases go 0, 1, 0, 1, and a wait for parity `p` sees
the phase of that parity complete once the phase the mbarrier is in is of the other. A thread reaches memory by PTX's
generic proxy and a copy writes it by the async proxy, and PTX orders the first before the second only where a fence of
the async proxy is on the way between them: a barrier alone does not. That is the model of when.

What is proved here is of the ways of the threads. Each thread's way drives a machine of a few states, a `Round`, one
step for each way it takes, which refuses a way that the rules do not let it take: an arrival or a copy that arms a
round before a barrier came after the wait that saw the last complete, or after a thread reached what the copies write
with no fence of the async proxy, `fence.proxy.async`, and then a barrier after it; a copy twice in one round; a wait of
another parity than its round's, or for a round with no arrival; and an access of what the copies write before a wait
saw them complete. The certificate says the states a thread may be in at each place; where they are closed over the ways
(`Machine.Closed`), each thread's way from the entry is one the machine takes to its end, in a state the certificate
says of the place it stops at (`Machine.runs`). And where a way takes the machine from an access of what the copies
write to an arrival or a copy, a fence of the async proxy and then a barrier are on it (`Round.refenced`).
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
arrival that came, by its index, if one did, and the copies that did, a bit of each by its index, `armed`; and past a
wait that saw the round complete, `seen`: whether a barrier came after the wait, `passed`; whether the thread reached
what the copies write with no fence of the async proxy and then a barrier after, `reached`; and whether it did with no
such fence after, `unfenced`. -/
inductive Stage where
  | fresh
  | armed (arrival : Option Nat) (issued : Nat)
  | seen (passed reached unfenced : Bool)
  deriving DecidableEq, Repr

/-- A thread's stage in the rounds of an mbarrier, and whether it passed an odd number of its arrivals. -/
structure Round where
  odd : Bool
  stage : Stage
  deriving DecidableEq, Repr

/-- What a way does of an mbarrier's rounds: arrives at it, by the arrival's index; copies, by the copy's index; goes
on from a wait that saw a round complete, of the parity the wait gave; passes a barrier of the block; fences what the
thread reached for the async proxy; or comes from an access of what its copies write. -/
inductive Event where
  | arrives (i : Nat)
  | copies (i : Nat)
  | completes (parity : Nat)
  | barrier
  | fences
  | reaches
  deriving DecidableEq, Repr

/-- Whether a wait saw the thread's round complete. -/
def Round.seen (r : Round) : Bool :=
  match r.stage with
  | .seen .. => true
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
    | .fresh | .seen true false _ => some ⟨!r.odd, .armed (some i) 0⟩
    | .armed none issued => some ⟨!r.odd, .armed (some i) issued⟩
    | _ => none
  | some (.copies i) =>
    if i < 64 then
      match r.stage with
      | .fresh | .seen true false _ => some ⟨r.odd, .armed none (1 <<< i)⟩
      | .armed a issued => if issued.testBit i then none else some ⟨r.odd, .armed a (issued ||| 1 <<< i)⟩
      | _ => none
    else none
  | some (.completes parity) =>
    match r.stage with
    | .armed (some a) issued =>
      if expects a == some (bytes issued) && (parity == 0) == r.odd then some ⟨r.odd, .seen false false false⟩
      else none
    | .seen false .. => if (parity == 0) == r.odd then some r else none
    | .fresh => if single && parity == 0 then some ⟨r.odd, .seen false false false⟩ else none
    | _ => none
  | some .barrier =>
    match r.stage with
    | .seen _ _ unfenced => some ⟨r.odd, .seen true unfenced unfenced⟩
    | _ => some r
  | some .fences =>
    match r.stage with
    | .seen passed reached _ => some ⟨r.odd, .seen passed reached false⟩
    | _ => some r
  | some .reaches =>
    match r.stage with
    | .seen passed .. => some ⟨r.odd, .seen passed true true⟩
    | _ => none

/-! ## From an access to the next round -/

/-- Whether a way does what arms a round: arrives, or copies. -/
def Event.arms : Option Event → Prop
  | some (.arrives _) | some (.copies _) => True
  | _ => False

/-- Whether a barrier is on a way through the flow, where `event` says what each step of it does. -/
def Barred (event : Place → Place → Option Event) (run : List Place) : Prop :=
  ∃ b b', [b, b'] <:+: run ∧ event b b' = some .barrier

/-- Whether a fence of the async proxy is on a way through the flow, and then a barrier. -/
def Refenced (event : Place → Place → Option Event) (run : List Place) : Prop :=
  ∃ s f f' t, run = s ++ f :: f' :: t ∧ event f f' = some .fences ∧ Barred event (f' :: t)

theorem Barred.cons {event : Place → Place → Option Event} {p : Place} {run : List Place} (on : Barred event run) :
    Barred event (p :: run) := by
  obtain ⟨b, b', inf, is⟩ := on
  exact ⟨b, b', List.infix_cons inf, is⟩

theorem Refenced.cons {event : Place → Place → Option Event} {p : Place} {run : List Place}
    (on : Refenced event run) : Refenced event (p :: run) := by
  obtain ⟨s, f, f', t, eq, is, barred⟩ := on
  exact ⟨p :: s, f, f', t, by rw [eq]; rfl, is, barred⟩

theorem Refenced.barred {event : Place → Place → Option Event} {run : List Place} (on : Refenced event run) :
    Barred event run := by
  obtain ⟨s, f, f', t, eq, _, b, b', ⟨x, y, inf⟩, is⟩ := on
  exact ⟨b, b', ⟨s ++ f :: x, y, by rw [eq, ← inf]; simp⟩, is⟩

/-- From a round in which a thread reached what the copies write, a way that takes the machine to an arrival or a copy
has a barrier on it, and where no fence came since, a fence before that. -/
theorem Round.cleared {expects : Nat → Option Int} {bytes : Nat → Int} {single : Bool}
    {event : Place → Place → Option Event} {m : Machine Place Round}
    (steps : ∀ u w r, m.step u w r = r.step expects bytes single (event u w)) {u w : Place}
    (arms : Event.arms (event u w)) :
    ∀ {run : List Place} {odd passed unfenced : Bool} {r : Round}, [u, w] <:+ run →
      m.run ⟨odd, .seen passed true unfenced⟩ run = some r →
        if unfenced then Refenced event run else Barred event run
  | [], _, _, _, _, last, _ => by simp at last
  | [_], _, _, _, _, last, _ => by have := last.length_le; simp at this
  | p :: q :: rest, odd, passed, unfenced, r, last, ran => by
    simp only [Machine.run, steps] at ran
    obtain ⟨r', step, on⟩ := Option.bind_eq_some_iff.1 ran
    -- What the way does is none that arms, which the machine refuses here, so the one that arms is after it.
    have after : ¬Event.arms (event p q) → [u, w] <:+ q :: rest := fun not => by
      rcases List.suffix_cons_iff.1 last with eq | after
      · simp only [List.cons.injEq] at eq
        exact absurd (eq.1 ▸ eq.2.1 ▸ arms) not
      · exact after
    cases is : event p q with
    | none =>
      rw [is] at step
      simp only [Round.step, Option.some.injEq] at step
      subst step
      have := Round.cleared steps arms (after (by simp [is, Event.arms])) on
      split at this <;> simp_all [Refenced.cons, Barred.cons]
    | some e =>
      rw [is] at step
      cases e with
      | arrives i => cases passed <;> simp [Round.step] at step
      | copies i => cases passed <;> simp [Round.step] at step
      | completes parity =>
        have same : r' = ⟨odd, .seen passed true unfenced⟩ := by
          cases passed <;> simp [Round.step] at step
          exact step.2.symm
        subst same
        have := Round.cleared steps arms (after (by simp [is, Event.arms])) on
        split at this <;> simp_all [Refenced.cons, Barred.cons]
      | barrier =>
        cases unfenced with
        | false => exact ⟨p, q, (List.prefix_append [p, q] rest).isInfix, is⟩
        | true =>
          simp only [Round.step, Option.some.injEq] at step
          subst step
          exact (Round.cleared steps arms (after (by simp [is, Event.arms])) on).cons
      | fences =>
        simp only [Round.step, Option.some.injEq] at step
        subst step
        have barred : Barred event (q :: rest) := Round.cleared steps arms (after (by simp [is, Event.arms])) on
        cases unfenced with
        | false => exact barred.cons
        | true => exact ⟨[], p, q, rest, rfl, is, barred⟩
      | reaches =>
        simp only [Round.step, Option.some.injEq] at step
        subst step
        have fenced : Refenced event (q :: rest) := Round.cleared steps arms (after (by simp [is, Event.arms])) on
        cases unfenced with
        | false => exact fenced.barred.cons
        | true => exact fenced.cons

/-- A way that takes the machine from an access of what the copies write to an arrival or a copy has a fence of the
async proxy on it, and then a barrier. -/
theorem Round.refenced {expects : Nat → Option Int} {bytes : Nat → Int} {single : Bool}
    {event : Place → Place → Option Event} {m : Machine Place Round}
    (steps : ∀ u w r, m.step u w r = r.step expects bytes single (event u w)) {p q u w : Place} {rest : List Place}
    {r r' : Round} (reaches : event p q = some .reaches) (arms : Event.arms (event u w))
    (last : [u, w] <:+ p :: q :: rest) (ran : m.run r (p :: q :: rest) = some r') :
    Refenced event (p :: q :: rest) := by
  simp only [Machine.run, steps, reaches] at ran
  obtain ⟨r₁, step, on⟩ := Option.bind_eq_some_iff.1 ran
  have after : [u, w] <:+ q :: rest := by
    rcases List.suffix_cons_iff.1 last with eq | after
    · simp only [List.cons.injEq] at eq
      rw [eq.1, eq.2.1, reaches] at arms
      exact arms.elim
    · exact after
  cases stage : r.stage <;> simp [Round.step, stage] at step
  subst step
  exact (Round.cleared steps arms after on : Refenced event (q :: rest)).cons

/-- What a way takes the machine through, its end takes it through. -/
theorem Machine.run_drop (m : Machine Place State) : ∀ {pre : List Place} {p : Place} {post : List Place}
    {s s' : State}, m.run s (pre ++ p :: post) = some s' → ∃ s₁, m.run s₁ (p :: post) = some s'
  | [], _, _, s, _, ran => ⟨s, ran⟩
  | [e], p, post, s, _, ran => by
    simp only [List.cons_append, List.nil_append, Machine.run] at ran
    obtain ⟨s₁, _, on⟩ := Option.bind_eq_some_iff.1 ran
    exact ⟨s₁, on⟩
  | e :: e' :: pre, p, post, s, _, ran => by
    simp only [List.cons_append, Machine.run] at ran
    obtain ⟨_, _, on⟩ := Option.bind_eq_some_iff.1 ran
    exact Machine.run_drop m (pre := e' :: pre) on

end Kernite
