//! A graph of calls of kernels. Each call is made at a place, the threads of some CPUs or a stream of a GPU, and says
//! what memory it reads and writes. It waits for the calls before it that write what it reaches, or reach what it
//! writes, and for no other, so the rest run at once. One graph has any kernels, of `cpu0`, `cpu1` and `gpu0` say, and
//! the copies between them.
//!
//! - [`Cpu`] is a place on CPUs of the host's, those of a socket say, and [`Gpu`] one on a stream of a GPU. [`Queue`]
//!   is what the queue of another device implements to be one.
//! - A [`Graph`] is a value, which places and memory join, calls are written to, and which is [run](Graph::run), as
//!   often as it is asked.
//! - [`Mem`] is memory of a graph's: a slice of the host's, a buffer of a GPU's, or memory that both reach. A call
//!   reaches the parts of it that it says, [`x.part(..half)`](Mem::part) to read and
//!   [`y.part_mut(half..)`](Mem::part_mut) to write, `&x` and `&mut y` all of it, and is lent them as a function is, so
//!   rustc checks how it borrows them.
//! - A graph holds what its calls use and no call writes, a model's weights say, [`Graph::with`], and
//!   [`Graph::write`] lends it to the calls it writes, so that a graph of `'static`, which a struct has, needs no `Rc`
//!   of each thing a call uses.
//!
//! kernite-macros' `calls!` writes a call of a graph as the call of a function is written:
//!
//! ```ignore
//! let mut g = Graph::new();
//! let (cpu0, cpu1, gpu0) = (g.cpu(cpu0), g.cpu(cpu1), g.queue(gpu0));
//! let (mut x, mut y, mut a) = (g.memory(&mut x)?, g.memory(&mut y)?, g.memory(&mut a)?);
//! let mut sums = g.memory(vec![0; 2])?;
//! calls! { &mut g =>
//!     cpu0: cpu::fill(&mut x[..half], 1);
//!     cpu1: cpu::fill(&mut x[half..], 2);
//!     gpu0: cuda.copy(&mut a, &x);
//!     gpu0: kernels.times(grid, 3, &mut a, n);
//!     gpu0: cuda.copy(&mut y, &a);
//!     cpu0: sums[0] = cpu::sum(&y[..half]);
//!     cpu1: sums[1] = cpu::sum(&y[half..]);
//! }
//! g.run()?;
//! ```
//!
//! What it writes for a call, and what a program writes by hand for one that does more than call a function, is
//! [`CpuPlace::call`] or [`QueuePlace::call`], which is given the parts and a closure:
//!
//! ```
//! use kernite_graph::{Cpu, Graph};
//!
//! let cpus = kernite_cpu::cpus()?;
//! let mut g = Graph::new();
//! let (cpu0, cpu1) = (g.cpu(Cpu::on(&cpus[..1])?), g.cpu(Cpu::on(&cpus[cpus.len() - 1..])?));
//! let (mut x, mut y, mut sums) = (g.memory(vec![0; 1000])?, g.memory(vec![5; 1000])?, g.memory(vec![0; 2])?);
//! // These two run at once.
//! cpu0.call(&mut g, x.part_mut(..500), |x| x.fill(1));
//! cpu1.call(&mut g, x.part_mut(500..), |x| x.fill(2));
//! // Each of these waits for the one that filled what it reads, of the other place.
//! cpu0.call(&mut g, (x.part(500..), y.part_mut(..500)), |(x, y)| y.copy_from_slice(x));
//! cpu1.call(&mut g, (x.part(..500), y.part_mut(500..)), |(x, y)| y.copy_from_slice(x));
//! // And each of these, of the place that wrote what it reads, for none.
//! cpu0.call(&mut g, (y.part(..500), sums.part_mut(..1)), |(y, sum)| sum[0] = y.iter().sum());
//! cpu1.call(&mut g, (y.part(500..), sums.part_mut(1..)), |(y, sum)| sum[0] = y.iter().sum());
//! g.run()?;
//! assert_eq!(sums.host(&g)?, [1000, 500]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The program says where each call is made and what is copied where: the graph decides neither. It makes each call as
//! soon as it may, and the calls leave what they leave made one after another.
//!
//! A graph lends one memory to calls on several threads at once, by parts that rustc does not see are apart, and gives
//! them to threads that outlast it, which Rust has no types for. So the modules that do it have `unsafe`, and each
//! block says why it holds. What keeps two calls apart is the plan, in safe code of its own.

mod calls;
// The modules that the crate's lints let have `unsafe` in them.
#[allow(unsafe_code)]
mod cpu;
mod error;
#[allow(unsafe_code)]
mod gpu;
#[allow(unsafe_code)]
mod graph;
#[allow(unsafe_code)]
mod memory;
mod plan;
mod progress;
#[allow(unsafe_code)]
mod queue;

pub use calls::{Call, Listed};
pub use cpu::Cpu;
pub use error::{AnyError, Error};
pub use gpu::{Common, Gpu};
pub use graph::{Calling, CpuPlace, Graph, Own, QueuePlace, Writes, Writing};
pub use memory::{Access, Holds, Hosted, Mem, Memory, Outcome, Reach, Read, Write};
#[doc(hidden)]
pub use memory::{Arg, Receiver};
pub use progress::Timing;
pub use queue::Queue;
