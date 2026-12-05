//! Which node memory is on. The test asks Linux with `move_pages`, which the C library has no function for, so it makes
//! the call itself, in an `unsafe` block, the only `unsafe` here.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![allow(unsafe_code)]

use std::ffi::{c_int, c_long};
use std::{io, ptr, thread};

use kernite_cpu::{Grid, launch};
use kernite_graph_engine::{Near, Node, nodes};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

// The C library's way into the system's calls, for the one it has no function for.
unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}

/// The number of `move_pages` on x86-64.
const MOVE_PAGES: c_long = 279;

/// The size of a page on x86-64.
const PAGE: usize = 4096;

/// The nodes that the pages of `near` are on, or the system's error, if it does not say.
fn nodes_of(near: &Near<u8>) -> io::Result<Vec<c_int>> {
    let bytes = near.as_ptr_range();
    let pages: Vec<usize> = (bytes.start.addr() / PAGE * PAGE..bytes.end.addr()).step_by(PAGE).collect();
    let mut nodes = vec![0; pages.len()];
    // SAFETY: with no nodes to move to, the call only says where the pages are. It reads `pages.len()` addresses from
    // `pages` and writes as many numbers to `nodes`, which have room for them, and it reads no page.
    let said = unsafe {
        let (count, to) = (pages.len() as c_long, ptr::null::<c_int>());
        syscall(MOVE_PAGES, 0 as c_long, count, pages.as_ptr(), to, nodes.as_mut_ptr(), 0 as c_long)
    };
    if said == 0 { Ok(nodes) } else { Err(io::Error::last_os_error()) }
}

/// Memory of `node` that a thread on the first CPU of `on` writes first.
fn written(node: &Node, on: &Node) -> Result<Near<u8>> {
    let cpus = on.cpus();
    let write = || -> Result<Near<u8>> {
        launch(Grid::new(1, 1).on(cpus.get(..1).ok_or("a node of no core")?), |_| ())?;
        Ok(node.filled(10 * PAGE, 1)?)
    };
    thread::scope(|s| s.spawn(write).join()).map_err(|_| "the thread panicked")?
}

/// Each page is on its node, whichever node the thread is on that first writes it. Where the machine has one node, the
/// test says that it skipped what needs two.
#[test]
fn memory_is_on_its_node_whichever_thread_writes_it_first() -> Result {
    let of_machine = match nodes::<2>() {
        Ok(two) => two,
        // It has one core.
        Err(_) => {
            let [one] = nodes()?;
            [one.clone(), one]
        }
    };
    for node in &of_machine {
        for on in &of_machine {
            match nodes_of(&written(node, on)?) {
                Ok(nodes) => {
                    let want = vec![node.number() as c_int; nodes.len()];
                    assert_eq!(nodes, want, "the nodes of pages that node {} wrote", on.number());
                }
                Err(e) => {
                    eprintln!("the system does not say which node a page is on, for {e}: skipped");
                    return Ok(());
                }
            }
        }
    }
    let [a, b] = &of_machine;
    if a.number() == b.number() {
        eprintln!(
            "this machine has one NUMA node, so no page could be on another: skipped, for want of two NUMA nodes"
        );
    }
    Ok(())
}
