# kernite-graph-engine

kernite-graph-engine is what an engine of kernels has beside its graph of calls: the machine's NUMA nodes, a place of
the graph on each, with a thread on each of the node's cores, memory near each place, and a profile of what the calls of
its runs take. The graph is `kernite-graph`'s. A crate of kernels adds it, beside `kernite-macros`, for a program that
has a machine to itself, a model's engine say.

```sh
cargo add kernite-macros kernite-cpu kernite-graph kernite-graph-engine
```

```rust
use kernite_cpu::{Rows, SPIN, launch_parts};
use kernite_graph::CpuPlace;
use kernite_graph_engine::{Engine, Profile, nodes};
use kernite_macros::calls;

#[kernite_macros::kernels]
mod cpu {
    /// `x[i] += v` for each element of `x`, wrapping.
    pub extern "sysv64" fn raise(x: &mut [u32], v: u64) {
        let i: gpr;
        zero(i);
        label(top);
        cmp(i, x.len);
        jae(done);
        add([x + i * 4], v.r32);
        inc(i);
        jmp(top);
        label(done);
    }

    /// The sum of `x`, wrapping.
    pub extern "sysv64" fn sum(x: &[u32]) -> u64 {
        let (i, s): (gpr, gpr);
        zero(i);
        zero(s);
        label(top);
        cmp(i, x.len);
        jae(done);
        add(s.r32, [x + i * 4]);
        inc(i);
        jmp(top);
        label(done);
        ret(s);
    }
}

/// `cpu::raise`, of each element of `x`: each thread of the place has its own part, in whole cache lines.
fn raise(at: CpuPlace, threads: usize, x: &mut [u32], v: u64) -> Result<(), kernite_cpu::Error> {
    let len = x.len();
    let each = Rows::new(x, len).by_columns(16);
    launch_parts(at.grid(threads, 1), each, |_, mut x| cpu::raise(x.row_mut(0).unwrap_or_default(), v))
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // A place on the machine's first NUMA node. An engine of two sockets has `nodes::<2>()`, and a place on each.
    let mut e = Engine::on(nodes::<1>()?, SPIN)?;
    // Near each place, a million elements, all zero.
    let mut x = e.near(|node| node.zeros::<u32>(1_000_000))?;
    let mut sums = e.graph.memory(vec![0; e.cpus.len()])?;
    for (p, (cpu, x)) in e.cpus.iter().copied().zip(&mut x).enumerate() {
        let threads = e.nodes[p].cpus().len();
        calls! { &mut e.graph =>
            cpu: raise(cpu, threads, &mut x[..], p as u64 + 1);
            cpu: sums[p] = cpu::sum(&x[..]);
        }
    }
    e.profile = Some(Profile::default());
    for _ in 0..10 {
        e.run()?;
    }
    assert_eq!(sums.host(&e.graph)?, [10_000_000]);
    // What `raise` and `sum` took at each place.
    println!("{}", e.profile.take().unwrap_or_default());
    Ok(())
}
```

The language, the targets and the guarantees are in
[GUIDE.md](https://github.com/fxeqxmulfx/kernite/blob/master/GUIDE.md), and the API is in
[the docs](https://docs.rs/kernite-graph-engine).
