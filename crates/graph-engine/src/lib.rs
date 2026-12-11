//! An engine of kernels: a graph of calls, at places on a machine's NUMA nodes, each with a thread on each of its
//! node's cores and with memory near them, and what the graph's runs take. It is kernite-graph's for a program that has
//! a machine to itself, a model's engine say: the graph has the calls, and the engine what they are made with.
//!
//! - [`nodes`] gives the machine's NUMA nodes, or parts of them: the cores of each, and the memory that it can still
//!   give.
//! - [`Node::zeros`], [`Node::filled`] and [`Node::copied`] take memory on a node, [`Near`] its cores, in pages of 2
//!   MiB.
//! - An [`Engine`] has a [`Graph`](kernite_graph::Graph), and a place on each of some nodes. It is a value, as the
//!   graph is, and what else the graph has joins it as it joins any: a GPU, say.
//! - A [`Profile`] is what the calls of its runs have taken, at each place, by the functions that they are of.
//!
//! ```
//! use kernite_cpu::{Rows, SPIN, launch_parts};
//! use kernite_graph_engine::{Engine, Profile, nodes};
//!
//! let mut e = Engine::on(nodes::<1>()?, SPIN)?;
//! // Near each place, 4 rows of 1000.
//! let mut x = e.near(|node| node.zeros::<f32>(4000))?;
//! for (p, (at, x)) in e.cpus.iter().copied().zip(&mut x).enumerate() {
//!     // Each thread of the place writes some columns of each row, in whole cache lines.
//!     let threads = e.nodes[p].cpus().len();
//!     at.labeled("bump").call(&mut e.graph, x.part_mut(..), move |x| {
//!         launch_parts(at.grid(threads, 1), Rows::new(x, 1000).by_columns(16), |_, mut x| {
//!             for row in x.rows() {
//!                 x.row_mut(row).unwrap_or_default().iter_mut().for_each(|x| *x += p as f32 + 1.0);
//!             }
//!         })
//!     });
//! }
//! e.profile = Some(Profile::default());
//! for _ in 0..3 {
//!     e.run()?;
//! }
//! assert_eq!(x[0].host(&e.graph)?, [3.0; 4000]);
//! println!("{}", e.profile.take().unwrap_or_default());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Memory of a node is the system's to give, by calls of the C library's. They are in `near`, with what gives the
//! memory out, which is all the `unsafe` here: each block says why it holds.

mod engine;
// The module that the crate's lints let have `unsafe` in it.
#[allow(unsafe_code)]
mod near;
mod nodes;
mod profile;

pub use engine::Engine;
pub use near::Near;
pub use nodes::{Node, nodes};
pub use profile::{Profile, Taken};
