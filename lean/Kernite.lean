/-
The rules that kernite's proof of a safe kernel rests on, each modeled beside the sentence of GUIDE.md it models, and
proved sound: a kernel that meets them reaches only inside the memory it is lent, at the alignment its accesses need,
and no two threads of it reach one byte with one of them writing, unless a barrier of their block is between.

What is proved here are the rules. That kernite's Rust code applies them to a kernel as they say is not.
-/
import Kernite.Poly
import Kernite.Bounds
import Kernite.Flow
import Kernite.Apart
import Kernite.Shared
import Kernite.Phases
import Kernite.Grid
import Kernite.X86
import Kernite.Example
import Kernite.Axioms
