/-
The rules that kernite's proof of a safe kernel rests on, each modeled beside the sentence of GUIDE.md it models, and
proved sound: a kernel that meets them reaches only inside the memory it is lent, at the alignment its accesses need,
and no two threads of it reach one byte with one of them writing, unless a barrier of their block is between.

What is proved here are the rules. That kernite's Rust code applies them to a kernel as they say is what a kernel's
certificate shows, which `Certificate` checks for a grid's kernel and `Registers` for one off the grid: kernite writes
one for each safe kernel it is asked to. Lean runs a certificate's checks as compiled code, and that they hold is
trusted as its compiler is: the theorems here say what follows, and none is stated of the certificate itself.

`Graph` models the memory of a graph of kernite-graph's, which a run lends its calls on several threads: whatever a
program does, a run's calls and the host reach only memory that the graph holds, never memory that it has dropped.
-/
import Kernite.Poly
import Kernite.Bounds
import Kernite.Flow
import Kernite.Apart
import Kernite.Shared
import Kernite.Phases
import Kernite.Copies
import Kernite.Waited
import Kernite.Mbarriers
import Kernite.Rounds
import Kernite.Grid
import Kernite.X86
import Kernite.Check
import Kernite.Certificate
import Kernite.Registers
import Kernite.Example
import Kernite.Graph
import Kernite.Axioms
