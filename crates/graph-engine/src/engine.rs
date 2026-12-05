//! The engine.

use std::time::Duration;

use kernite_graph::{Cpu, CpuPlace, Error, Graph, Mem};

use crate::near::Near;
use crate::nodes::{Node, all};
use crate::profile::Profile;

/// A graph, and a place of it on each of `N` nodes, with a thread on each of the node's cores and memory near them.
///
/// Its fields are its parts: calls are written to the graph at the places, and other places and memory join that. A GPU
/// is one more place, whose runs a thread needs a CPU for that no place has, which [`Node::spare`] takes from a node:
///
/// ```no_run
/// use kernite_cuda::Cuda;
/// use kernite_graph::Gpu;
/// use kernite_graph_engine::{Engine, nodes};
///
/// let mut nodes = nodes::<2>()?;
/// let cpu = nodes[1].spare().ok_or("no CPU for the thread that runs the graph")?;
/// let mut e = Engine::on(nodes, kernite_cpu::SPIN)?;
/// kernite_cpu::launch(kernite_cpu::Grid::new(1, 1).on(&[cpu]), |_| ())?;
/// let cuda = Cuda::new()?;
/// let ([cpu0, cpu1], gpu0) = (e.cpus, e.graph.queue(Gpu::new(&cuda)));
/// # Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
/// ```
pub struct Engine<const N: usize> {
    /// The graph.
    pub graph: Graph<'static>,
    /// The place on each node. They are the graph's first places, in order.
    pub cpus: [CpuPlace; N],
    /// The nodes.
    pub nodes: [Node; N],
    /// What the runs since it was put here have taken: none if they are not timed. A run that is timed costs a clock's
    /// reading before each call and one after.
    pub profile: Option<Profile>,
}

impl<const N: usize> Engine<N> {
    /// An engine with a place on each of `nodes`, whose threads spin for `spin` while they wait, as [`Cpu::spin`] says,
    /// and then sleep. Their CPUs are as [`Cpu::on`] takes them: those that this thread may run on, and no CPU of one
    /// twice. A node of no core is an error.
    pub fn on(nodes: [Node; N], spin: Duration) -> Result<Engine<N>, Error> {
        let mut graph = Graph::new();
        let cpus = nodes.iter().map(|node| Ok(graph.cpu(Cpu::on(&node.cpus())?.spin(spin))));
        let cpus = all(cpus.collect::<Result<_, Error>>()?)?;
        Ok(Engine { graph, cpus, nodes, profile: None })
    }

    /// Memory of the graph's near each place, which `take` takes of its node, as `|node| node.zeros::<f32>(1000)`.
    pub fn near<T: 'static>(
        &mut self,
        take: impl FnMut(&Node) -> Result<Near<T>, Error>,
    ) -> Result<[Mem<[T]>; N], Error> {
        let near = self.nodes.iter().map(take).map(|near| self.graph.memory(near?));
        all(near.collect::<Result<_, Error>>()?)
    }

    /// Runs the graph, as [`Graph::run`] does, and adds what its calls took to the profile, if there is one.
    pub fn run(&mut self) -> Result<(), Error> {
        match &mut self.profile {
            None => self.graph.run(),
            Some(profile) => {
                profile.add(&self.graph.run_timed()?);
                Ok(())
            }
        }
    }
}
