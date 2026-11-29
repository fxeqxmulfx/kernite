//! When memory on a node is the system's again. The test is alone in its process, for no other to take the addresses
//! that it has given back.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs;
use std::ops::Range;

use kernite_graph_engine::nodes;

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// How many of the bytes at `addresses` are mapped.
fn mapped(addresses: &Range<usize>) -> Result<usize> {
    let maps = fs::read_to_string("/proc/self/maps")?;
    let mapped = maps.lines().filter_map(|line| {
        let (from, to) = line.split_whitespace().next()?.split_once('-')?;
        let (from, to) = (usize::from_str_radix(from, 16).ok()?, usize::from_str_radix(to, 16).ok()?);
        Some(to.min(addresses.end).saturating_sub(from.max(addresses.start)))
    });
    Ok(mapped.sum())
}

/// Memory is the system's again, all of it, once each piece of it is dropped, and the last copy of the node that it was
/// taken of, or once that has taken other memory.
#[test]
fn memory_is_the_systems_again_once_its_pieces_and_its_nodes_are_dropped() -> Result {
    let [node] = nodes()?;
    // Each is of memory of its own, as it is more than what the system gives at once.
    let bytes = 300 << 20;
    let take = || -> Result<_> {
        let near = node.zeros::<u8>(bytes)?;
        let at = near.as_ptr_range();
        Ok((near, at.start.addr()..at.end.addr()))
    };
    let ((a, of_a), (b, of_b)) = (take()?, take()?);
    assert_eq!((mapped(&of_a)?, mapped(&of_b)?), (bytes, bytes));
    drop(a);
    assert_eq!((mapped(&of_a)?, mapped(&of_b)?), (0, bytes), "the node has taken other memory since");
    let (other, c) = (node.clone(), node.zeros::<u8>(1)?);
    drop((node, b));
    assert_eq!(mapped(&of_b)?, bytes, "a piece and a node are there");
    drop(other);
    assert_eq!(mapped(&of_b)?, bytes, "a piece is there");
    drop(c);
    assert_eq!(mapped(&of_b)?, 0, "none is there");
    Ok(())
}
