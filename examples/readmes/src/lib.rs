//! Each crate's README and the repository's, their examples run as doctests, built against the
//! crates as a crate of a user's is: `cargo test -p readmes --doc`.

#[cfg(doctest)]
#[doc = include_str!("../../../crates/core/README.md")]
struct KerniteCore;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/lang/README.md")]
struct KerniteLang;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/compile/README.md")]
struct KerniteCompile;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/build/README.md")]
struct KerniteBuild;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/x86/README.md")]
struct KerniteX86;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/ptx/README.md")]
struct KernitePtx;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/kernite/README.md")]
struct Kernite;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/macros/README.md")]
struct KerniteMacros;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/launch/README.md")]
struct KerniteLaunch;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/cuda/README.md")]
struct KerniteCuda;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/cpu/README.md")]
struct KerniteCpu;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/graph/README.md")]
struct KerniteGraph;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/graph-engine/README.md")]
struct KerniteGraphEngine;

#[cfg(doctest)]
#[doc = include_str!("../../../crates/dense/README.md")]
struct KerniteDense;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct Repository;
