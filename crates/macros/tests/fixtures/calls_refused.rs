//! What `calls!` refuses, and what Rust does of the calls it writes: each where it is.

use std::rc::Rc;

use kernite_graph::{Cpu, Error, Gpu, Graph};
use kernite_macros::calls;

fn one(_: &[f32]) {}

fn gives(_: &[f32]) -> u64 {
    0
}

fn adds(_: &[f32], _: f32, _: &mut [f32]) {}

/// What is no call of a graph.
pub fn no_calls(cpu0: Cpu, x: Vec<f32>) -> Result<(), Error> {
    let mut g = Graph::new();
    let (cpu0, mut x) = (g.cpu(cpu0), g.memory(x)?);
    calls! {}
    calls! { &mut g }
    calls! { &mut g; cpu0: one(&x); }
    calls! { &mut g =>
        one(&x);
        cpu0: one;
        cpu0: one[&x];
        cpu0::one(&x);
        cpu0: one(&x)?;
        cpu0: { one(&x) };
        cpu0: unsafe { one(&x); one(&x) };
        cpu0: unsafe {};
        : one(&x);
        cpu0: x = gives(&x);
        cpu0: x[0] += gives(&x);
    }
    g.run()
}

/// Memory of a graph's that is none, and what dereferences to none.
pub fn no_memory(x: &mut Vec<f32>, a: kernite_cuda::Buffer<f32>) -> Result<(), Error> {
    let mut g = Graph::new();
    let _ = g.memory(x)?;
    let _ = g.memory(a)?;
    g.run()
}

/// What Rust finds wrong in a call, of its names and its types.
pub fn no_names_or_types(
    cpu0: Cpu,
    gpu0: Gpu,
    x: Vec<f32>,
    y: Vec<u64>,
    r: Vec<Rc<f32>>,
    b: &mut kernite_cuda::Buffer<f32>,
) -> Result<(), Error> {
    let text = String::new();
    let mut g = Graph::new();
    let (cpu0, gpu0) = (g.cpu(cpu0), g.queue(gpu0));
    let (mut x, mut y, r) = (g.memory(x)?, g.memory(y)?, g.memory(r)?);
    let mut b = g.memory(b)?;
    calls! { &mut g =>
        cpu9: one(&x);
        cpu0: none(&x);
        cpu0: one(&z);
        cpu0: one(&x, 3);
        cpu0: adds(&x,
            three, &mut x);
        cpu0: one(&text);
        cpu0: one(x);
        cpu0: one(&y);
        cpu0: one(&x[0]);
        cpu0: gives(&x);
        cpu0: y[0] = one(&x);
        cpu0: y[true] = gives(&x);
        cpu0: text.none(&x);
        cpu0: one(&b);
        cpu0: (|_: &[Rc<f32>]| ())(&r);
        gpu0: one(&b);
        gpu0: b[0] = gives(&x);
    }
    calls! { g => cpu0: one(&x); }
    g.run()
}
