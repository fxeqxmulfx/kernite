/-
The build fails where a theorem of `Kernite` rests on an axiom beyond Lean's own three, as one left unproved by `sorry`
rests on `sorryAx`: what `#print axioms` would say of each.
-/
import Lean
import Kernite.Certificate
import Kernite.Example
import Kernite.Graph
import Kernite.Phases
import Kernite.Registers
import Kernite.X86

open Lean Elab Command

elab "#check_axioms" : command => do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut checked := 0
  let ours := env.constants.toList.filter fun (name, _) => name.getRoot == `Kernite
  for (name, info) in ours do
    if info matches .axiomInfo _ then throwError "`{name}` is an axiom"
    let axioms ← liftCoreM <| collectAxioms name
    for a in axioms do
      unless allowed.contains a do throwError "`{name}` rests on `{a}`"
    checked := checked + 1
  if checked == 0 then throwError "no declaration of `Kernite` was checked"

#check_axioms
