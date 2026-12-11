//! The calls written to a graph: what a program holds of one, to write others after it, and the list of a page's, each
//! with what it waits for.

use std::fmt::Write as _;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A call written to a graph, as [`CpuPlace::call`](crate::CpuPlace::call) gives it: what a call written after it may
/// be [after](crate::CpuPlace::after), and what [`Graph::calls`](crate::Graph::calls) lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Call {
    /// The calls it is one of: those of a page of a graph, from when it had none, and of no other.
    pub(crate) sheet: u64,
    /// Its place, by its number in the graph.
    pub(crate) place: usize,
    /// How many calls there are at its place up to it, it counted: none of a call that is refused.
    pub(crate) calls: usize,
}

/// A number that no other sheet of calls has, of any graph.
pub(crate) fn sheet() -> u64 {
    static SHEETS: AtomicU64 = AtomicU64::new(0);
    SHEETS.fetch_add(1, Relaxed)
}

/// A call of a graph, as [`Graph::calls`](crate::Graph::calls) lists it.
#[derive(Clone, Debug)]
pub struct Listed<'g> {
    /// The call.
    pub call: Call,
    /// Its label: what [`CpuPlace::labeled`](crate::CpuPlace::labeled) or `calls!` gave it, or nothing.
    pub label: &'g str,
    /// Where it is written.
    pub at: &'static Location<'static>,
    /// The number of its place: how many joined the graph before it.
    pub place: usize,
    /// The calls of other places that it waits for, a place's last first: none that one of them, or the call before it
    /// at its place, has waited for, as that has ended by then.
    pub waits: Vec<Call>,
}

/// `listed` in Graphviz's DOT: a cluster of each place's calls, each by its label and where it is written, in their
/// order, and an arrow to each from the calls it waits for.
pub(crate) fn dot(listed: &[Listed]) -> String {
    let id = |call: &Call| format!("\"{}.{}\"", call.place, call.calls);
    let mut places: Vec<usize> = listed.iter().map(|listed| listed.place).collect();
    places.sort_unstable();
    places.dedup();
    let mut out = String::from("digraph {\n");
    for place in places {
        _ = writeln!(out, "    subgraph cluster_{place} {{\n        label = \"place {place}\";");
        let mut before = None;
        for listed in listed.iter().filter(|listed| listed.place == place) {
            let text = match listed.label {
                "" => listed.at.to_string(),
                label => format!("{label}\n{}", listed.at),
            };
            _ = writeln!(out, "        {} [label = \"{}\"];", id(&listed.call), escaped(&text));
            if let Some(before) = before {
                _ = writeln!(out, "        {} -> {} [style = dotted];", id(before), id(&listed.call));
            }
            before = Some(&listed.call);
        }
        out.push_str("    }\n");
    }
    for listed in listed {
        for wait in &listed.waits {
            _ = writeln!(out, "    {} -> {};", id(wait), id(&listed.call));
        }
    }
    out.push_str("}\n");
    out
}

/// `text` as a string of DOT's, in its quotes.
fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}
