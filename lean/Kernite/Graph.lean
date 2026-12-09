/-
The memory of a graph of calls, kernite-graph's `Graph`: what a run's calls and the host reach of it is memory that the
graph holds, never memory that it has dropped. GUIDE.md, "A graph of calls": "A graph owns or borrows its places and
memory, `g.cpu(cpu0)` or `g.cpu(&mut cpu0)`, until dropped", "`g.replace(&mut x, memory)?` drops the calls of each
page, as `g.clear_pages()` does, then what `x` was, and `x` is `memory` from then", and "`g.turn(page)` turns to a page
of calls, which the graph keeps apart from the others".

A graph holds each memory it is given in a box, by number, the number of its `Mem`, which is no `Clone`: the program
has one `Mem` of each. A call written is lent what its `Mem` reaches then, `Mem::part`. A box is named by its number
and by how many times the memory of that number was replaced before it was made. Two boxes that the names tell apart
are apart in Rust too: the box that takes another's place is made while the graph still holds that other.
-/

namespace Kernite.Graphs

/-- What is written to a page of a graph: of each call, the number of the memory it is lent and the box that was then;
and whether a call is of another graph's memory, which makes each run of the page fail with no call made
(`Graph::refused`). -/
structure Page where
  calls : List (Nat × Nat)
  refused : Bool

/-- A graph: of each memory number, the box it holds, as the times that memory was replaced before; the page it is at,
and what is written to it; and the other pages, by number, with what is written to each (`Graph::pages`). -/
structure Graph where
  held : List Nat
  calls : List (Nat × Nat)
  refused : Bool
  page : Nat
  pages : List (Nat × Page)

/-- A `Mem`: the graph whose it is, its number there, and the box it reaches. -/
structure Handle where
  graph : Nat
  number : Nat
  box : Nat

/-- A program's graphs, by number, and its `Mem`s. -/
structure World where
  graphs : List Graph
  handles : List Handle

/-- What a program does: makes a graph; gives graph `g` memory, which it takes where the memory has a base
(`Memory::base`), `ok`; writes a call at `g` lent the memory of `Mem` `h`; clears the page of `g`; turns `g` to page
`p`; clears each page of `g`; and replaces the memory of `h` with memory given to `g`. A run and the host change no
memory of the graph's: they reach it. -/
inductive Op
  | new
  | memory (g : Nat) (ok : Bool)
  | call (g h : Nat)
  | clear (g : Nat)
  | turn (g p : Nat)
  | clearPages (g : Nat)
  | replace (g h : Nat) (ok : Bool)

/-- What graph `G` is at page `p`: the pages it keeps hold the one it leaves, and that page's calls are those it had,
of a page it keeps, and none of another (`Graph::turn`, which keeps no page of nothing written: that holds nothing). -/
def Graph.turn (G : Graph) (p : Nat) : Graph :=
  let kept := (G.page, ⟨G.calls, G.refused⟩) :: G.pages.filter (fun k => k.1 != p)
  match G.pages.find? (fun k => k.1 == p) with
  | some k => { G with calls := k.2.calls, refused := k.2.refused, page := p, pages := kept }
  | none => { G with calls := [], refused := false, page := p, pages := kept }

/-- What a program is after `op`. `Graph::memory` holds the box at the number it gives, the next, and only where the
memory has a base; `Graph::replace` refuses another graph's memory, and memory with no base, before it changes anything.
-/
def step (w : World) : Op → World
  | .new => { w with graphs := w.graphs ++ [⟨[], [], false, 0, []⟩] }
  | .memory g ok =>
    match w.graphs[g]?, ok with
    | some G, true =>
      { graphs := w.graphs.set g { G with held := G.held ++ [0] }, handles := w.handles ++ [⟨g, G.held.length, 0⟩] }
    | _, _ => w
  | .call g h =>
    match w.graphs[g]?, w.handles[h]? with
    | some G, some x =>
      if x.graph = g then { w with graphs := w.graphs.set g { G with calls := G.calls ++ [(x.number, x.box)] } }
      else { w with graphs := w.graphs.set g { G with refused := true } }
    | _, _ => w
  | .clear g =>
    match w.graphs[g]? with
    | some G => { w with graphs := w.graphs.set g { G with calls := [], refused := false } }
    | none => w
  | .turn g p =>
    match w.graphs[g]? with
    | some G => if p = G.page then w else { w with graphs := w.graphs.set g (G.turn p) }
    | none => w
  | .clearPages g =>
    match w.graphs[g]? with
    | some G => { w with graphs := w.graphs.set g { G with calls := [], refused := false, pages := [] } }
    | none => w
  | .replace g h ok =>
    match w.graphs[g]?, w.handles[h]?, ok with
    | some G, some x, true =>
      if x.graph = g then
        match G.held[x.number]? with
        | some v => { graphs := w.graphs.set g ⟨G.held.set x.number (v + 1), [], false, G.page, []⟩,
                      handles := w.handles.set h { x with box := v + 1 } }
        | none => w
      else w
    | _, _, _ => w

/-- The program has made nothing yet. -/
def World.empty : World := ⟨[], []⟩

/-- What a run of a graph lends its calls, those of the page it is at: nothing where one is refused, as the run fails
before it makes any. -/
def Graph.reach (G : Graph) : List (Nat × Nat) := if G.refused then [] else G.calls

/-- A call of graph `G`, of the page it is at or of another it keeps, is lent `c`. -/
def Graph.lends (G : Graph) (c : Nat × Nat) : Prop := c ∈ G.calls ∨ ∃ k ∈ G.pages, c ∈ k.2.calls

/-- What holds of a program: each call of a graph, of each page, is lent the box that the graph holds at its number,
each `Mem` reaches the box its graph holds at its number, and no two `Mem`s are of one memory of one graph. -/
structure Safe (w : World) : Prop where
  calls : ∀ (g : Nat) (G : Graph), w.graphs[g]? = some G → ∀ c, G.lends c → G.held[c.1]? = some c.2
  handles : ∀ (i : Nat) (x : Handle), w.handles[i]? = some x →
    ∃ G : Graph, w.graphs[x.graph]? = some G ∧ G.held[x.number]? = some x.box
  apart : ∀ (i j : Nat) (x y : Handle), w.handles[i]? = some x → w.handles[j]? = some y → x.graph = y.graph →
    x.number = y.number → i = j

theorem lt_of_some {α} {l : List α} {i : Nat} {a : α} (h : l[i]? = some a) : i < l.length :=
  (List.getElem?_eq_some_iff.1 h).1

/-- What an element of a list with one more is. -/
theorem of_append {α} {l : List α} {a b : α} {i : Nat} (h : (l ++ [a])[i]? = some b) :
    l[i]? = some b ∨ (i = l.length ∧ b = a) := by
  by_cases lt : i < l.length
  · exact .inl (by rwa [List.getElem?_append_left lt] at h)
  · rw [List.getElem?_append_right (by omega)] at h
    have : i - l.length = 0 := by
      cases e : i - l.length with
      | zero => rfl
      | succ n => rw [e] at h; simp at h
    rw [this] at h
    simp at h
    exact .inr ⟨by omega, h.symm⟩

/-- What an element of a list with one element set is. -/
theorem of_set {α} {l : List α} {a b : α} {i j : Nat} (h : (l.set i a)[j]? = some b) :
    (i = j ∧ b = a) ∨ (i ≠ j ∧ l[j]? = some b) := by
  rw [List.getElem?_set] at h
  by_cases e : i = j
  · simp only [e, ite_true] at h
    split at h
    · exact .inl ⟨e, (Option.some.inj h).symm⟩
    · cases h
  · simp only [e, ite_false] at h
    exact .inr ⟨e, h⟩

/-- The graph that the program sets at `g` is there, and the others are as they were. -/
theorem of_set_graph {l : List Graph} {g k : Nat} {G' H : Graph} (h : (l.set g G')[k]? = some H) :
    (g = k ∧ H = G') ∨ (g ≠ k ∧ l[k]? = some H) := of_set h

theorem set_graph {l : List Graph} {g : Nat} {G G' : Graph} (h : l[g]? = some G) : (l.set g G')[g]? = some G' :=
  List.getElem?_set_self (lt_of_some h)

theorem set_other {α} {l : List α} {g k : Nat} {a : α} (ne : g ≠ k) : (l.set g a)[k]? = l[k]? :=
  List.getElem?_set_ne ne

theorem Safe.empty : Safe World.empty where
  calls g G h := by simp [World.empty] at h
  handles i x h := by simp [World.empty] at h
  apart i j x y h := by simp [World.empty] at h

/-- Each graph's memory where the graph that `g` is has its own changed to `G'`, which holds what `G` holds, and its
calls, those that were and others that are lent what it holds. -/
theorem Safe.change {w : World} (safe : Safe w) {g : Nat} {G G' : Graph} (at_g : w.graphs[g]? = some G)
    (held : G'.held = G.held) (calls : ∀ c, G'.lends c → G.held[c.1]? = some c.2) :
    Safe { w with graphs := w.graphs.set g G' } where
  calls k H h c c_in := by
    rcases of_set_graph h with ⟨_, rfl⟩ | ⟨_, h⟩
    · rw [held]; exact calls c c_in
    · exact safe.calls k H h c c_in
  handles i x h := by
    obtain ⟨H, at_x, holds⟩ := safe.handles i x h
    by_cases e : g = x.graph
    · subst e
      rw [at_g] at at_x
      cases at_x
      exact ⟨G', set_graph at_g, by rw [held]; exact holds⟩
    · exact ⟨H, by rw [set_other e]; exact at_x, holds⟩
  apart := safe.apart

theorem Safe.step {w : World} (safe : Safe w) (op : Op) : Safe (step w op) := by
  cases op with
  | new =>
    simp only [Graphs.step]
    refine ⟨fun k H h c c_in => ?_, fun i x h => ?_, safe.apart⟩
    · rcases of_append h with h | ⟨_, rfl⟩
      · exact safe.calls k H h c c_in
      · rcases c_in with c_in | ⟨_, k_in, _⟩
        · cases c_in
        · cases k_in
    · obtain ⟨H, at_x, holds⟩ := safe.handles i x h
      exact ⟨H, by rw [List.getElem?_append_left (lt_of_some at_x)]; exact at_x, holds⟩
  | memory g ok =>
    simp only [Graphs.step]
    split
    · rename_i G at_g
      have lt := lt_of_some at_g
      refine ⟨fun k H h c c_in => ?_, fun i x h => ?_, fun i j x y hx hy same_g same_n => ?_⟩
      · rcases of_set_graph h with ⟨rfl, rfl⟩ | ⟨_, h⟩
        · have := safe.calls _ G at_g c c_in
          rw [List.getElem?_append_left (lt_of_some this)]
          exact this
        · exact safe.calls k H h c c_in
      · rcases of_append h with h | ⟨_, rfl⟩
        · obtain ⟨H, at_x, holds⟩ := safe.handles i x h
          by_cases e : g = x.graph
          · subst e
            rw [at_g] at at_x
            cases at_x
            exact ⟨_, set_graph at_g, by rw [List.getElem?_append_left (lt_of_some holds)]; exact holds⟩
          · exact ⟨H, by rw [set_other e]; exact at_x, holds⟩
        · exact ⟨_, set_graph at_g, List.getElem?_concat_length⟩
      · -- A `Mem` made now is of a number past those of the graph's others.
        have past : ∀ (k : Nat) (z : Handle), w.handles[k]? = some z → z.graph = g → z.number < G.held.length := by
          intro k z h e
          obtain ⟨H, at_z, holds⟩ := safe.handles k z h
          rw [e, at_g] at at_z
          cases at_z
          exact lt_of_some holds
        rcases of_append hx with hx | ⟨ix, rfl⟩ <;> rcases of_append hy with hy | ⟨iy, rfl⟩
        · exact safe.apart i j x y hx hy same_g same_n
        · have := past i x hx same_g
          simp at same_n
          omega
        · have := past j y hy same_g.symm
          simp at same_n
          omega
        · omega
    · exact safe
  | call g h =>
    simp only [Graphs.step]
    split
    · rename_i G x at_g at_h
      split
      · rename_i e
        refine safe.change at_g rfl fun c c_in => ?_
        rcases c_in with c_in | in_page
        · rcases List.mem_append.1 c_in with c_in | c_in
          · exact safe.calls g G at_g c (.inl c_in)
          · simp at c_in
            subst c_in
            obtain ⟨H, at_x, holds⟩ := safe.handles h x at_h
            rw [e, at_g] at at_x
            cases at_x
            exact holds
        · exact safe.calls g G at_g c (.inr in_page)
      · exact safe.change at_g rfl (safe.calls g G at_g)
    · exact safe
  | clear g =>
    simp only [Graphs.step]
    split
    · rename_i G at_g
      refine safe.change at_g rfl fun c c_in => ?_
      rcases c_in with c_in | in_page
      · cases c_in
      · exact safe.calls g G at_g c (.inr in_page)
    · exact safe
  | turn g p =>
    simp only [Graphs.step]
    split
    · rename_i G at_g
      split
      · exact safe
      · refine safe.change at_g (by unfold Graph.turn; split <;> rfl) fun c c_in => ?_
        have lent := safe.calls g G at_g c
        -- The page the graph leaves, and those it keeps, were the graph's.
        have kept : ∀ k ∈ (G.page, (⟨G.calls, G.refused⟩ : Page)) :: G.pages.filter (fun k => k.1 != p),
            c ∈ k.2.calls → G.held[c.1]? = some c.2 := by
          intro k k_in c_in
          rcases List.mem_cons.1 k_in with rfl | k_in
          · exact lent (.inl c_in)
          · exact lent (.inr ⟨k, (List.mem_filter.1 k_in).1, c_in⟩)
        unfold Graph.turn at c_in
        split at c_in
        · rename_i k found
          rcases c_in with c_in | ⟨k', k_in, c_in⟩
          · exact lent (.inr ⟨k, List.mem_of_find?_eq_some found, c_in⟩)
          · exact kept k' k_in c_in
        · rcases c_in with c_in | ⟨k', k_in, c_in⟩
          · cases c_in
          · exact kept k' k_in c_in
    · exact safe
  | clearPages g =>
    simp only [Graphs.step]
    split
    · rename_i G at_g
      refine safe.change at_g rfl fun c c_in => ?_
      rcases c_in with c_in | ⟨_, k_in, _⟩
      · cases c_in
      · cases k_in
    · exact safe
  | replace g h ok =>
    simp only [Graphs.step]
    split
    · rename_i G x at_g at_h
      split
      · rename_i e
        split
        · rename_i v at_v
          refine ⟨fun k H hk c c_in => ?_, fun i y hy => ?_, fun i j y z hy hz same_g same_n => ?_⟩
          · rcases of_set_graph hk with ⟨_, rfl⟩ | ⟨_, hk⟩
            · rcases c_in with c_in | ⟨_, k_in, _⟩
              · cases c_in
              · cases k_in
            · exact safe.calls k H hk c c_in
          · rcases of_set hy with ⟨rfl, rfl⟩ | ⟨ne, was⟩
            · exact ⟨_, by rw [e]; exact set_graph at_g, List.getElem?_set_self (lt_of_some at_v)⟩
            · obtain ⟨H, at_y, holds⟩ := safe.handles i y was
              by_cases eg : g = y.graph
              · subst eg
                rw [at_g] at at_y
                cases at_y
                -- Another `Mem` of the graph is of another number than the one replaced.
                have : x.number ≠ y.number := fun same => ne (safe.apart h i x y at_h was e same)
                exact ⟨_, set_graph at_g, by rw [set_other this]; exact holds⟩
              · exact ⟨H, by rw [set_other eg]; exact at_y, holds⟩
          · -- The `Mem`s are of the graphs and numbers they were.
            have was : ∀ (k : Nat) (u : Handle), (w.handles.set h { x with box := v + 1 })[k]? = some u →
                ∃ u' : Handle, w.handles[k]? = some u' ∧ u'.graph = u.graph ∧ u'.number = u.number := by
              intro k u hu
              rcases of_set hu with ⟨rfl, rfl⟩ | ⟨_, hu⟩
              · exact ⟨x, at_h, rfl, rfl⟩
              · exact ⟨u, hu, rfl, rfl⟩
            obtain ⟨y', hy', gy, ny⟩ := was i y hy
            obtain ⟨z', hz', gz, nz⟩ := was j z hz
            exact safe.apart i j y' z' hy' hz' (by rw [gy, gz]; exact same_g) (by rw [ny, nz]; exact same_n)
        · exact safe
      · exact safe
    · exact safe

/-- Whatever a program does, each call of each graph, of each page, is lent the box that the graph holds at its number,
each `Mem` reaches the box that its graph holds at its number, and no two `Mem`s are of one memory of one graph. -/
theorem safe (ops : List Op) : Safe (ops.foldl step World.empty) := by
  suffices ∀ w, Safe w → Safe (ops.foldl step w) from this _ Safe.empty
  induction ops with
  | nil => exact fun _ safe => safe
  | cons op ops more => exact fun w safe => more _ (safe.step op)

/-- A run lends its calls, of the page its graph is at, only boxes that their graph holds: not one that `replace`
dropped, which is of a number that the graph holds a later box of, whatever pages the graph turned to. -/
theorem run_reaches_held (ops : List Op) {g : Nat} {G : Graph}
    (at_g : (ops.foldl step World.empty).graphs[g]? = some G) : ∀ c ∈ G.reach, G.held[c.1]? = some c.2 := by
  intro c c_in
  unfold Graph.reach at c_in
  split at c_in
  · cases c_in
  · exact (safe ops).calls g G at_g c (.inl c_in)

/-- The host reaches by a `Mem`, between runs, `Mem::host`, the box that its graph holds. -/
theorem host_reaches_held (ops : List Op) {i : Nat} {x : Handle}
    (at_i : (ops.foldl step World.empty).handles[i]? = some x) :
    ∃ G : Graph, (ops.foldl step World.empty).graphs[x.graph]? = some G ∧ G.held[x.number]? = some x.box :=
  (safe ops).handles i x at_i

end Kernite.Graphs
