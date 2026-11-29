//! What Rust refuses of the calls of a graph by how they borrow and move what they are given: each where it is.

use std::rc::Rc;

use kernite_graph::{Cpu, Error, Graph};
use kernite_macros::calls;

fn one(_: &[f32]) {}

fn two(_: &[f32], _: &mut [f32]) {}

fn both(_: &mut [f32], _: &mut [f32]) {}

fn sum(_: &[f32]) -> f32 {
    0.0
}

fn named(_: &[f32], _: String) {}

struct Adds(f32);

impl Adds {
    fn to(&self, x: &mut [f32]) {
        x[0] += self.0;
    }
}

/// A call that is lent one memory twice, and writes it.
pub fn lent_twice(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    let mut g = Graph::new();
    let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
    calls! { &mut g =>
        cpu0: two(&x[..3], &mut x[3..]);
        cpu0: both(&mut x[..3], &mut x[3..]);
        cpu0: x[0] = sum(&x[1..]);
    }
    g.run()
}

/// A memory written to that is read.
pub fn not_mutable(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    let mut g = Graph::new();
    let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
    calls! { &mut g => cpu0: x[0] = sum(&x[1..1]); }
    g.run()
}

/// A value that is gone after the first run.
pub fn moved(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    let mut g = Graph::new();
    let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
    calls! { &mut g => cpu0: named(&x, String::new()); }
    g.run()
}

/// What a method is called on that is gone before the graph is.
pub fn gone(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    let mut g = Graph::new();
    let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
    let adds = Adds(1.0);
    calls! { &mut g => cpu0: adds.to(&mut x); }
    g.run()
}

/// What a method is called on that a graph of `'static` does not outlast.
pub fn lent_for_good(cpu0: Cpu, x: Vec<f32>, adds: &Adds) -> Result<Graph<'static>, Error> {
    let mut g = Graph::new();
    let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
    calls! { &mut g => cpu0: adds.to(&mut x); }
    Ok(g)
}

/// The host's slice of a memory, held while its graph is written, and while it is run.
pub fn held(cpu0: Cpu, x: Vec<f32>) -> Result<f32, Error> {
    let mut g = Graph::new();
    let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
    let host = x.host(&g)?;
    calls! { &mut g => cpu0: one(&x); }
    g.run()?;
    Ok(host[0])
}

/// Memory that is lent to a graph, reached by the host while the graph is there.
pub fn reached(x: &mut [f32]) -> Result<(), Error> {
    let mut g = Graph::new();
    let of_x = g.memory(&mut *x)?;
    x[0] = 1.0;
    println!("{}", of_x.len());
    g.run()
}

/// What no thread but this one may reach, in a call at a CPU.
pub fn not_send(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    let shared = Rc::new(0);
    let mut g = Graph::new();
    let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
    calls! { &mut g => cpu0: (|_: &[f32]| drop(Rc::clone(&shared)))(&x); }
    g.run()
}

/// A graph's CPU, at once another's.
pub fn at_two(cpu0: &mut Cpu) {
    let mut g = Graph::new();
    let (a, b) = (g.cpu(&mut *cpu0), g.cpu(&mut *cpu0));
    a.call(&mut g, (), |()| ());
    b.call(&mut g, (), |()| ());
}
