//! An engine on this machine's nodes: where its threads are, the memory near its places, and its runs, with a profile
//! and without.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use kernite_cpu::{Grid, Rows, SPIN, launch, launch_parts};
use kernite_graph::Gpu;
use kernite_graph_engine::{Engine, Node, Profile, nodes};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// The CPUs that this thread may run on, as the system lists them, if it does.
fn allowed() -> Option<String> {
    let status = fs::read_to_string("/proc/thread-self/status").ok()?;
    let list = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    Some(list.trim().to_string())
}

/// A place is on each node, with a thread on the first CPU of each of its cores.
#[test]
fn an_engine_has_a_thread_on_each_core_of_each_node() -> Result {
    let Some(_) = allowed() else {
        eprintln!("the system does not say which CPUs a thread may run on: skipped");
        return Ok(());
    };
    let mut nodes = nodes::<1>()?;
    let cores = nodes[0].cores.len().min(3);
    nodes[0].cores.truncate(cores);
    let spin = Duration::from_micros(7);
    let mut e = Engine::on(nodes, spin)?;
    let ([cpu0], ran) = (e.cpus, Arc::new(Mutex::new(vec![])));
    let threads = e.nodes[0].cpus().len();
    assert_eq!(cpu0.grid(1, threads), Grid::new(1, threads).on(&e.nodes[0].cpus()).spin(spin));
    let of_call = Arc::clone(&ran);
    cpu0.call(&mut e.graph, (), move |()| {
        launch(cpu0.grid(1, threads), |place| {
            of_call.lock().unwrap_or_else(PoisonError::into_inner).push((place.tid()[0], allowed()));
        })
    });
    e.run()?;
    let mut ran = ran.lock().unwrap_or_else(PoisonError::into_inner).clone();
    ran.sort();
    let cpus = e.nodes[0].cpus();
    let want: Vec<_> = cpus.iter().enumerate().map(|(thread, cpu)| (thread, Some(cpu.to_string()))).collect();
    assert_eq!(ran, want, "the threads, each on its CPU");
    Ok(())
}

/// Nodes of one CPU each, the first of the machine's and the last, which are one where it has one.
fn two() -> Result<[Node; 2]> {
    let [first] = nodes()?;
    let (cpus, mut two) = (kernite_cpu::cpus()?, [first.clone(), first]);
    for (node, cpu) in two.iter_mut().zip([cpus.first(), cpus.last()]) {
        node.cores = vec![vec![*cpu.ok_or("no CPU")?]];
    }
    Ok(two)
}

/// Each place has its memory, all zero, of as many elements as its node was asked for, which its calls write and the
/// host reads.
#[test]
fn each_place_has_memory_near_it() -> Result {
    let mut e = Engine::on(two()?, SPIN)?;
    let (mut asked, mut x) = (0, e.near(|node| node.zeros::<u32>(node.cores.len() * 8))?);
    let y = e.near(|node| {
        asked += 1;
        node.filled(asked, asked as u16)
    })?;
    for (p, (at, x)) in e.cpus.iter().copied().zip(&mut x).enumerate() {
        at.call(&mut e.graph, x.part_mut(2..), move |x| {
            launch_parts(at.grid(1, 1), Rows::new(x, 3).by_rows(1), |_, mut x| {
                for row in x.rows() {
                    x.row_mut(row).unwrap_or_default().fill((10 * p + row) as u32);
                }
            })
        });
    }
    e.run()?;
    let [a, b] = &x;
    assert_eq!(a.host(&e.graph)?, [0, 0, 0, 0, 0, 1, 1, 1]);
    assert_eq!(b.host(&e.graph)?, [0, 0, 10, 10, 10, 11, 11, 11]);
    let [a, b] = &y;
    assert_eq!((a.host(&e.graph)?, b.host(&e.graph)?), (&[1][..], &[2, 2][..]));
    let refused = e.near(|node| node.zeros::<u8>(usize::MAX)).err().map(|e| e.to_string());
    assert_eq!(refused.as_deref(), Some("no memory has so much room"));
    Ok(())
}

/// A run makes the graph's calls, and adds what they took to the profile, if there is one.
#[test]
fn a_run_is_added_to_the_profile_if_there_is_one() -> Result {
    let mut e = Engine::on(two()?, Duration::ZERO)?;
    let ([cpu0, cpu1], made) = (e.cpus, Arc::new(AtomicUsize::new(0)));
    for (at, name) in [(cpu0, "a"), (cpu1, "b"), (cpu0, "a")] {
        let made = Arc::clone(&made);
        at.labeled(name).call(&mut e.graph, (), move |()| _ = made.fetch_add(1, SeqCst));
    }
    e.run()?;
    assert!(e.profile.is_none());
    e.profile = Some(Profile::default());
    e.run()?;
    e.run()?;
    let profile = e.profile.take().ok_or("no profile")?;
    e.run()?;
    assert_eq!((made.load(SeqCst), profile.runs), (12, 2));
    let mut calls: Vec<(&str, Vec<u32>)> = profile
        .calls
        .iter()
        .map(|(label, taken)| (&**label, taken.iter().map(|taken| taken.calls).collect()))
        .collect();
    calls.sort();
    assert_eq!(calls[0].0, "a");
    assert_eq!((calls[0].1[0], &calls[1]), (4, &("b", vec![0, 2])));

    // A run that fails is an error, and is not added.
    e.profile = Some(Profile::default());
    cpu1.call(&mut e.graph, (), |()| Err("no"));
    assert!(e.run().is_err_and(|e| e.to_string().ends_with(": no")));
    assert_eq!(e.profile.map(|profile| profile.runs), Some(0));
    Ok(())
}

/// A node of no core has no place, and a CPU that is one's twice none either: the errors are those of a `Cpu`.
#[test]
fn a_node_of_no_core_is_an_error() -> Result {
    let [mut node] = nodes()?;
    let cpu = node.cpus()[0];
    node.cores = vec![vec![cpu], vec![cpu]];
    let twice = Engine::on([node.clone()], SPIN).err().ok_or("a place of one CPU twice")?.to_string();
    let want = kernite_graph::Cpu::on(&[cpu, cpu]).err().ok_or("a place of one CPU twice")?.to_string();
    assert_eq!(twice, want);
    node.cores = vec![];
    let none = Engine::on([node], SPIN).err().ok_or("a place of no CPU")?.to_string();
    let want = kernite_graph::Cpu::on(&[]).err().ok_or("a place of no CPU")?.to_string();
    assert_eq!(none, want);
    Ok(())
}

/// A GPU joins the engine's graph as it joins any, and reaches what its places do by common memory.
#[test]
fn a_gpu_is_one_more_place_of_the_graph() -> Result {
    if kernite_cuda::Cuda::count()? == 0 {
        eprintln!("no GPU: skipped");
        return Ok(());
    }
    let cuda = kernite_cuda::Cuda::new()?;
    let mut e = Engine::on(nodes::<1>()?, SPIN)?;
    let ([cpu0], gpu0) = (e.cpus, e.graph.queue(Gpu::new(&cuda)));
    let mut x = e.graph.memory(Box::new(kernite_graph::Common::<u32>::new(Some(&cuda), 100)?))?;
    let mut a = e.graph.memory(Box::new(cuda.alloc::<u32>(100)?))?;
    let of_call = cuda.clone();
    cpu0.call(&mut e.graph, x.part_mut(..), |x| x.fill(3));
    gpu0.labeled("up").call(&mut e.graph, (x.part(..), a.part_mut(..)), move |(x, mut a)| of_call.copy(&mut a, &x));
    e.profile = Some(Profile::default());
    e.run()?;
    let profile = e.profile.ok_or("no profile")?;
    let up = profile.calls.iter().find(|(label, _)| *label == "up").ok_or("no call is labeled so")?;
    assert_eq!(up.1.iter().map(|taken| taken.calls).collect::<Vec<_>>(), [0, 1]);
    Ok(())
}
