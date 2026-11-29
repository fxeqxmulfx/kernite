//! What Rust refuses of the calls of a graph by how they borrow and move what they are given: each where it is.

use std::rc::Rc;

use kernite_macros::calls;
use kernite_scheduler::{Cpu, CpuPlace, Error, graph};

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
pub fn lent_twice(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
    graph(|g| {
        let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
        calls! { g =>
            cpu0: two(&x[..3], &mut x[3..]);
            cpu0: both(&mut x[..3], &mut x[3..]);
            cpu0: x[0] = sum(&x[1..]);
        }
        g.run()
    })
}

/// A memory written to that is read.
pub fn not_mutable(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
    graph(|g| {
        let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
        calls! { g => cpu0: x[0] = sum(&x[1..1]); }
        g.run()
    })
}

/// A value that is gone after the first run.
pub fn moved(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
    graph(|g| {
        let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
        calls! { g => cpu0: named(&x, String::new()); }
        g.run()
    })
}

/// What a method is called on that is gone before the graph is.
pub fn gone(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
    graph(|g| {
        let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
        let adds = Adds(1.0);
        calls! { g => cpu0: adds.to(&mut x); }
        g.run()
    })
}

/// The host's slice of a memory, held while its graph is written.
pub fn held(cpu0: &mut Cpu, x: &mut [f32]) -> Result<f32, Error> {
    graph(|g| {
        let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
        let host = x.host(g);
        calls! { g => cpu0: one(&x); }
        Ok(host[0])
    })
}

/// A graph's place, out of the graph.
pub fn kept(cpu0: &mut Cpu) -> Option<CpuPlace<'_, '_>> {
    let mut place = None;
    graph(|g| place = Some(g.cpu(cpu0)));
    place
}

/// A graph's memory, in another graph's call.
pub fn of_another(cpu0: &'static mut Cpu, cpu1: &'static mut Cpu, x: &'static mut [f32]) -> Result<(), Error> {
    graph(|g| {
        let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
        graph(|h| {
            let cpu1 = h.cpu(cpu1);
            calls! { h => cpu1: one(&x); }
            h.run()
        })?;
        calls! { g => cpu0: one(&x); }
        g.run()
    })
}

/// A graph's place, in another graph.
pub fn at_another(cpu0: &'static mut Cpu, cpu1: &'static mut Cpu) -> Result<(), Error> {
    graph(|g| {
        let cpu0 = g.cpu(cpu0);
        graph(|h| {
            h.cpu(cpu1);
            cpu0.call(h, (), |()| ());
            h.run()
        })?;
        g.run()
    })
}

/// What no thread but this one may reach, in a call at a CPU.
pub fn not_send(cpu0: &mut Cpu, x: &mut [f32]) -> Result<(), Error> {
    let shared = Rc::new(0);
    graph(|g| {
        let (cpu0, x) = (g.cpu(cpu0), g.memory(x)?);
        calls! { g => cpu0: (|_: &[f32]| drop(Rc::clone(&shared)))(&x); }
        g.run()
    })
}

/// A graph's CPU, at once another's.
pub fn at_two(cpu0: &mut Cpu) {
    graph(|g| {
        let (a, b) = (g.cpu(cpu0), g.cpu(cpu0));
        a.call(g, (), |()| ());
        b.call(g, (), |()| ());
    });
}
