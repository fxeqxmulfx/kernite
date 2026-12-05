//! The machine's NUMA nodes: the cores of each, and the memory that it can still give.

use std::fs;
use std::sync::Arc;

use kernite_cuda::Plain;
use kernite_graph::Error;

use crate::near::{self, Near, Pool};

/// A NUMA node of the machine, a socket say, or a part of one: cores, and the memory that is nearest to them. A copy of
/// it is the same node.
#[derive(Clone)]
pub struct Node {
    /// The cores, each the CPUs of one, its hyperthreads, in order. An engine has a thread on the first of each.
    pub cores: Vec<Vec<usize>>,
    /// The memory.
    pool: Arc<Pool>,
}

/// A node's number, and its cores.
type Cores = (usize, Vec<Vec<usize>>);

/// The machine as `N` nodes, for the places of an engine: the first `N` of its NUMA nodes, or, where it has fewer, each
/// of them in as many parts as another, or one more, with as many cores as another of its node's parts, or one more.
/// They have the CPUs that this thread may run on, and a NUMA node that has none of these is none.
///
/// Where the system does not say which CPUs are of which node, they are of node 0, and where it does not say which are
/// of one core, each is a core.
///
/// ```
/// let [node] = kernite_graph_engine::nodes()?;
/// println!("node {}, of {} cores: {:?}", node.number(), node.cores.len(), node.cores);
/// # Ok::<(), kernite_graph::Error>(())
/// ```
pub fn nodes<const N: usize>() -> Result<[Node; N], Error> {
    let here = kernite_cpu::cpus().map_err(Error::of)?;
    let parts = parts(numa_nodes(&here, &|path| fs::read_to_string(path).ok()), N).map_err(Error::of)?;
    all(parts.into_iter().map(|(number, cores)| Node { cores, pool: Arc::new(Pool::new(number)) }).collect())
}

/// `items`, one for each of `N` nodes.
pub(crate) fn all<T, const N: usize>(items: Vec<T>) -> Result<[T; N], Error> {
    items.try_into().map_err(|items: Vec<T>| Error::of(format!("{} items for {N} nodes", items.len())))
}

/// The NUMA nodes of the CPUs `here`, and the cores of these, as `read` gives a file of the system's.
fn numa_nodes(here: &[usize], read: &dyn Fn(&str) -> Option<String>) -> Vec<Cores> {
    let listed_in = |path: &str| read(path).as_deref().and_then(listed).unwrap_or_default();
    let of_here = |path: &str| listed_in(path).into_iter().filter(|cpu| here.contains(cpu)).collect::<Vec<_>>();
    let online = listed_in("/sys/devices/system/node/online").into_iter();
    let nodes = online.map(|node| (node, of_here(&format!("/sys/devices/system/node/node{node}/cpulist"))));
    let mut nodes: Vec<(usize, Vec<usize>)> = nodes.filter(|(_, cpus)| !cpus.is_empty()).collect();
    if nodes.is_empty() {
        nodes.push((0, here.to_vec()));
    }
    // A core is listed at the first of its CPUs.
    let core = |cpu: usize| {
        let core = of_here(&format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"));
        let core = if core.contains(&cpu) { core } else { vec![cpu] };
        (core.first() == Some(&cpu)).then_some(core)
    };
    nodes.into_iter().map(|(node, cpus)| (node, cpus.into_iter().filter_map(core).collect())).collect()
}

/// `count` nodes of `all`: the first, or, where they are fewer, parts of each.
fn parts(all: Vec<Cores>, count: usize) -> Result<Vec<Cores>, String> {
    let of = all.len();
    if of >= count {
        return Ok(all.into_iter().take(count).collect());
    }
    let mut parts = vec![];
    for (i, (node, cores)) in all.into_iter().enumerate() {
        let count = count * (i + 1) / of - count * i / of;
        let each = cores.len() / count;
        if each == 0 {
            return Err(format!("{count} places on node {node}, which has {} cores", cores.len()));
        }
        // The first so many have one more.
        let more = cores.len() % count;
        let mut cores = cores.into_iter();
        parts.extend((0..count).map(|part| (node, cores.by_ref().take(each + usize::from(part < more)).collect())));
    }
    Ok(parts)
}

/// The numbers that a list of the system's has, `0-3,28,40-41`, in order; none if it is not one.
fn listed(list: &str) -> Option<Vec<usize>> {
    let mut numbers = vec![];
    for run in list.trim().split(',').filter(|run| !run.is_empty()) {
        let (first, last) = run.split_once('-').unwrap_or((run, run));
        numbers.extend(first.parse::<usize>().ok()?..=last.parse().ok()?);
    }
    Some(numbers)
}

impl Node {
    /// The node's number, as the system has it.
    pub fn number(&self) -> usize {
        self.pool.node
    }

    /// The CPUs of the threads that an engine has on the node: the first of each core.
    pub fn cpus(&self) -> Vec<usize> {
        self.cores.iter().filter_map(|core| core.first().copied()).collect()
    }

    /// Takes a CPU from the node, for the thread that runs a graph which has a GPU to be on, as that thread asks the
    /// GPU again and again whether work of it has ended. It is the other hyperthread of the last core, or that core,
    /// where it has one. None if it is the node's only core.
    ///
    /// ```
    /// use kernite_cpu::Grid;
    /// use kernite_graph_engine::{Engine, nodes};
    ///
    /// let mut nodes = nodes::<1>()?;
    /// let cpu = nodes[0].spare();
    /// let e = Engine::on(nodes, kernite_cpu::SPIN)?;
    /// // The engine's threads are on their CPUs: a launch of nothing puts this one on its own.
    /// if let Some(cpu) = cpu {
    ///     kernite_cpu::launch(Grid::new(1, 1).on(&[cpu]), |_| ())?;
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn spare(&mut self) -> Option<usize> {
        let others = self.cores.len().checked_sub(1)?;
        match self.cores.last_mut() {
            Some(core) if core.len() > 1 => core.pop(),
            _ if others > 0 => self.cores.pop()?.pop(),
            _ => None,
        }
    }

    /// Takes memory on the node for `len` elements, all zero. Each page is on this node, where the system has nodes,
    /// whichever thread writes it first, and is one of 2 MiB, where it has such.
    ///
    /// Two that are taken are a page apart or more, so that a CPU which reads one to its end fetches none of the next,
    /// and begin at offsets in a page that differ, so that a CPU takes no read of one for a read of what it has just
    /// written of another, which it tells first by the low 12 bits of their addresses.
    ///
    /// It is an error if the system has to be asked for more than the node has [left](Node::available), where it says.
    ///
    /// ```
    /// use kernite_graph::{Cpu, Graph};
    ///
    /// let [node] = kernite_graph_engine::nodes()?;
    /// let mut g = Graph::new();
    /// let cpu0 = g.cpu(Cpu::on(&node.cpus())?);
    /// let mut x = g.memory(node.zeros::<f32>(1000)?)?;
    /// cpu0.call(&mut g, x.part_mut(500..), |x| x.fill(1.0));
    /// g.run()?;
    /// assert_eq!(x.host(&g)?.iter().sum::<f32>(), 500.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn zeros<T: Plain>(&self, len: usize) -> Result<Near<T>, Error> {
        self.pool.zeros(len)
    }

    /// Takes memory on the node for `len` elements, each `value`, as [`zeros`](Node::zeros) takes it.
    pub fn filled<T: Copy>(&self, len: usize, value: T) -> Result<Near<T>, Error> {
        self.pool.filled(len, value)
    }

    /// Takes memory on the node for the elements of `from`, as [`zeros`](Node::zeros) takes it, and copies them there.
    pub fn copied<T: Copy>(&self, from: &[T]) -> Result<Near<T>, Error> {
        self.pool.copied(from)
    }

    /// The bytes of memory that the node can still give: what is free, and what the system has files in, which it gives
    /// up for a program. None if it does not say.
    ///
    /// Memory that is [taken](Node::zeros) on a node is of that node alone, and is the program's as it is first
    /// written: where the node has none left then, the system ends the program. So a program that takes much asks
    /// first.
    pub fn available(&self) -> Option<usize> {
        near::available(self.number())
    }
}

#[cfg(test)]
mod tests {
    use super::{Cores, Node, listed, nodes, numa_nodes, parts};

    type Result<T = (), E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

    /// The NUMA nodes of the CPUs `here`, of a system whose files are `files`.
    fn of(here: &[usize], files: &[(&str, &str)]) -> Vec<Cores> {
        numa_nodes(here, &|path: &str| {
            let file = files.iter().find(|(name, _)| path == format!("/sys/devices/system/{name}"));
            file.map(|(_, text)| format!("{text}\n"))
        })
    }

    /// `count` cores of one CPU each, from CPU `first` on.
    fn cores(first: usize, count: usize) -> Vec<Vec<usize>> {
        (first..first + count).map(|cpu| vec![cpu]).collect()
    }

    /// Two nodes, of two cores of two hyperthreads each, and one that has no CPU; and what a thread has of them that
    /// may run on some.
    #[test]
    fn nodes_have_the_cores_of_the_cpus_that_the_thread_may_run_on() {
        let files = [
            ("node/online", "0-1,3"),
            ("node/node0/cpulist", "0-1,4-5"),
            ("node/node1/cpulist", "2-3,6-7"),
            ("node/node3/cpulist", ""),
            ("cpu/cpu0/topology/thread_siblings_list", "0,4"),
            ("cpu/cpu1/topology/thread_siblings_list", "1,5"),
            ("cpu/cpu2/topology/thread_siblings_list", "2,6"),
            ("cpu/cpu3/topology/thread_siblings_list", "3,7"),
            ("cpu/cpu4/topology/thread_siblings_list", "0,4"),
            ("cpu/cpu5/topology/thread_siblings_list", "1,5"),
            ("cpu/cpu6/topology/thread_siblings_list", "2,6"),
            ("cpu/cpu7/topology/thread_siblings_list", "3,7"),
        ];
        let all: Vec<usize> = (0..8).collect();
        let both = [(0, vec![vec![0, 4], vec![1, 5]]), (1, vec![vec![2, 6], vec![3, 7]])];
        assert_eq!(of(&all, &files), both);
        assert_eq!(of(&[1, 4, 5, 6], &files), [(0, vec![vec![1, 5], vec![4]]), (1, vec![vec![6]])]);
        assert_eq!(of(&[2, 3], &files), [(1, vec![vec![2], vec![3]])]);
    }

    /// A system that says nothing of its nodes has one, and one that says nothing of its cores has one for each CPU. A
    /// list that is none says nothing.
    #[test]
    fn a_system_that_does_not_say_has_one_node_and_a_core_for_each_cpu() {
        let alone = [(0, vec![vec![3], vec![5]])];
        assert_eq!(of(&[3, 5], &[]), alone);
        assert_eq!(of(&[3, 5], &[("node/online", "none")]), alone);
        assert_eq!(of(&[3, 5], &[("node/online", "0"), ("node/node0/cpulist", "0-2,7")]), alone);
        let of_others =
            [("cpu/cpu3/topology/thread_siblings_list", "0"), ("cpu/cpu5/topology/thread_siblings_list", "?")];
        assert_eq!(of(&[3, 5], &of_others), alone);
    }

    #[test]
    fn a_list_of_the_systems_is_numbers_and_runs_of_them() {
        assert_eq!(listed("0-3,28,40-41\n"), Some(vec![0, 1, 2, 3, 28, 40, 41]));
        assert_eq!(listed("\n"), Some(vec![]));
        for none in ["x", "1-", "-1", "1,x", "1-2-3"] {
            assert_eq!(listed(none), None, "{none}");
        }
    }

    /// As many nodes as are asked for are the first, and more are parts of each, with as many cores as another or one
    /// more.
    #[test]
    fn more_nodes_than_the_machine_has_are_parts_of_its_own() -> Result {
        let two = || vec![(0, cores(0, 5)), (2, cores(8, 4))];
        assert_eq!(parts(two(), 0)?, []);
        assert_eq!(parts(two(), 1)?, [(0, cores(0, 5))]);
        assert_eq!(parts(two(), 2)?, two());
        assert_eq!(parts(two(), 3)?, [(0, cores(0, 5)), (2, cores(8, 2)), (2, cores(10, 2))]);
        let four = [(0, cores(0, 3)), (0, cores(3, 2)), (2, cores(8, 2)), (2, cores(10, 2))];
        assert_eq!(parts(two(), 4)?, four);
        assert_eq!(parts(vec![(0, cores(0, 3))], 3)?, [(0, cores(0, 1)), (0, cores(1, 1)), (0, cores(2, 1))]);
        assert_eq!(parts(vec![(7, cores(0, 1))], 2), Err("2 places on node 7, which has 1 cores".into()));
        Ok(())
    }

    /// The thread that runs a graph is on the other hyperthread of the last core, and once that is taken, or where
    /// there is none, on the last core, if the node has another.
    #[test]
    fn the_cpu_that_a_node_spares_is_of_its_last_core() -> Result {
        let [mut node] = nodes()?;
        node.cores = vec![vec![0, 4], vec![1, 5]];
        assert_eq!((node.spare(), &node.cores[..]), (Some(5), &[vec![0, 4], vec![1]][..]));
        assert_eq!(node.cpus(), [0, 1]);
        assert_eq!((node.spare(), &node.cores[..]), (Some(1), &[vec![0, 4]][..]));
        assert_eq!((node.spare(), &node.cores[..]), (Some(4), &[vec![0]][..]));
        assert_eq!((node.spare(), node.spare()), (None, None));
        assert_eq!(node.cpus(), [0]);
        node.cores = vec![];
        assert_eq!(node.spare(), None);
        Ok(())
    }

    /// The nodes of this machine have each CPU that the thread may run on, in one core, however many they are asked to
    /// be.
    #[test]
    fn the_nodes_of_this_machine_have_each_of_its_cpus_once() -> Result {
        let all = kernite_cpu::cpus()?;
        let cpus = |nodes: &[Node]| {
            let mut cpus: Vec<usize> = nodes.iter().flat_map(|node| &node.cores).flatten().copied().collect();
            cpus.sort();
            cpus
        };
        let numa = super::numa_nodes(&all, &|path| std::fs::read_to_string(path).ok());
        let [one] = nodes()?;
        assert_eq!((one.number(), &one.cores), (numa[0].0, &numa[0].1));
        if numa.len() <= 2 && numa.iter().all(|(_, cores)| cores.len() > 1) {
            assert_eq!(cpus(&nodes::<2>()?), all);
        }
        Ok(())
    }
}
