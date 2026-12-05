//! What the listing of a GPU kernel says a warp moves, held to what the GPU counts. Each kernel of `shapes` reaches
//! memory in a shape of its own: `x` and `y` at its threads' indexes in the grid, round a loop, or shared memory.
//! NVIDIA's profiler, `ncu`, runs them and counts the sectors of 32 bytes that their loads, stores, atomics and
//! reductions of global memory take, the requests that ask for them, and the times their loads and stores of shared
//! memory pass through the banks, with the conflicts. Each count is what the listing says of a warp, times the warps of
//! the grid, and in a loop, times the rounds: exactly, but for the loads of `overlap`, whose warps share a sector that
//! the GPU may count once.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use kernite_cuda::{Cuda, Grid, Ptr};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// Kernels that each reach `x` and `y`, a thread at its index among all the grid's, as the kernel says: in the shape of
/// its address. They are `unsafe fn`s, as every kernel of `*const u8` and `*mut u8` is that reads floats there: what a
/// warp moves is the same for a kernel kernite proves safe.
#[kernite_macros::kernels]
mod shapes {
    /// Each thread its own float: a warp's 128 bytes are in 4 sectors, all used.
    pub unsafe extern "ptx-kernel" fn unit(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        let v: f32;
        ld.global.f32(v, [from]);
        st.global.f32([to], v);
    }

    /// The first float of each 8: a sector a thread, 32 of them, of which an eighth is used.
    pub unsafe extern "ptx-kernel" fn spread(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 32, x);
        mad.wide.u32(to, i, 32, y);
        let v: f32;
        ld.global.f32(v, [from]);
        st.global.f32([to], v);
    }

    /// The same float for every thread: one sector, for the 4 bytes they all use.
    pub unsafe extern "ptx-kernel" fn same(x: *const u8, y: *mut u8) {
        let v: f32;
        ld.global.f32(v, [x]);
        st.global.f32([y], v);
    }

    /// Two floats a thread, at once: 8 sectors for the warp's 256 bytes, all used.
    pub unsafe extern "ptx-kernel" fn pairs(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 8, x);
        mad.wide.u32(to, i, 8, y);
        let (a, b): (f32, f32);
        ld.global.v2.f32((a, b), [from]);
        st.global.v2.f32([to], (a, b));
    }

    /// Four floats a thread, at once: 16 sectors for the warp's 512 bytes, all used.
    pub unsafe extern "ptx-kernel" fn quads(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 16, x);
        mad.wide.u32(to, i, 16, y);
        let (a, b, c, d): (f32, f32, f32, f32);
        ld.global.v4.f32((a, b, c, d), [from]);
        st.global.v4.f32([to], (a, b, c, d));
    }

    /// Each thread the float after its own, in a block of one warp, which starts 512 bytes after the block before it:
    /// the warp starts 4 bytes past a sector, so its 128 bytes are in 5, and no other warp has one of them.
    pub unsafe extern "ptx-kernel" fn past(x: *const u8, y: *mut u8) {
        let (block, thread): (u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(thread, tid.x);
        let (from, to): (u64, u64);
        mad.wide.u32(from, block, 512, x);
        mad.wide.u32(to, block, 512, y);
        mad.wide.u32(from, thread, 4, from);
        mad.wide.u32(to, thread, 4, to);
        let v: f32;
        ld.global.f32(v, [from + 4]);
        st.global.f32([to + 4], v);
    }

    /// Each thread the float after its own, the warps of a block one after another: a warp starts 4 bytes past a
    /// sector, so its 128 bytes are in 5, and the last is the first of the warp after it.
    pub unsafe extern "ptx-kernel" fn overlap(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        let v: f32;
        ld.global.f32(v, [from + 4]);
        st.global.f32([to + 4], v);
    }

    /// The floats of a block of 32 threads, from the last to the first: the same 4 sectors, all used. A block is one
    /// warp.
    pub unsafe extern "ptx-kernel" fn back(x: *const u8, y: *mut u8) {
        let (block, size, thread, last, i): (u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        sub.u32(last, 31, thread);
        mad.lo.u32(i, block, size, last);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        let v: f32;
        ld.global.f32(v, [from]);
        st.global.f32([to], v);
    }

    /// Each thread its own byte: 32 bytes are one sector, all used.
    pub unsafe extern "ptx-kernel" fn bytes(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 1, x);
        mad.wide.u32(to, i, 1, y);
        let v: u8;
        ld.global.u8(v, [from]);
        st.global.u8([to], v);
    }

    /// Each thread its own half: 64 bytes in 2 sectors, all used.
    pub unsafe extern "ptx-kernel" fn halves(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 2, x);
        mad.wide.u32(to, i, 2, y);
        let v: u16;
        ld.global.u16(v, [from]);
        st.global.u16([to], v);
    }

    /// Each thread its own double: 256 bytes in 8 sectors, all used.
    pub unsafe extern "ptx-kernel" fn doubles(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 8, x);
        mad.wide.u32(to, i, 8, y);
        let v: f64;
        ld.global.f64(v, [from]);
        st.global.f64([to], v);
    }

    /// The same float for every thread, which `ldu` loads for a warp that reads one address: one sector, for the 4
    /// bytes they all use.
    pub unsafe extern "ptx-kernel" fn uniform(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let to: u64;
        mad.wide.u32(to, i, 4, y);
        let v: f32;
        ldu.global.f32(v, [x]);
        st.global.f32([to], v);
    }

    /// Each thread adds 1 to its own word of `x`, and stores what the word was: the atomic's 128 bytes are in 4
    /// sectors, all used.
    pub unsafe extern "ptx-kernel" fn atoms(x: *mut u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        let old: u32;
        atom.global.add.u32(old, [from], 1);
        st.global.u32([to], old);
    }

    /// Every thread adds 1 to the same word of `x`, as a counter does: a sector for the warp, for the 4 bytes it
    /// reaches.
    pub unsafe extern "ptx-kernel" fn counts(x: *mut u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let to: u64;
        mad.wide.u32(to, i, 4, y);
        let old: u32;
        atom.global.add.u32(old, [x], 1);
        st.global.u32([to], old);
    }

    /// Each thread adds 1 to its own word of `x`, as `red` does, which gives nothing back; and stores a word to `y`.
    pub unsafe extern "ptx-kernel" fn reduces(x: *mut u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        red.global.add.u32([from], 1);
        st.global.u32([to], i);
    }

    /// Each thread copies its own word of `x` into shared memory with `cp.async`, and stores it to `y`.
    pub unsafe extern "ptx-kernel" fn copies(x: *const u8, y: *mut u8) {
        let tile: shared<[u32; 128], 16>;
        let (i, t, s): (u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(s, tile);
        mad.lo.u32(s, t, 4, s);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        cp.r#async.ca.shared.global([s], [from], 4);
        cp.r#async.wait_all();
        let v: u32;
        ld.shared.u32(v, [s]);
        st.global.u32([to], v);
    }

    /// A tile of 32 by 32 floats of shared memory, stored and loaded down a column: every thread's float is in one
    /// bank. A barrier after each store of these kernels keeps ptxas from handing what is stored to the load after it,
    /// with no load at all.
    pub unsafe extern "ptx-kernel" fn column(x: *const u8, y: *mut u8) {
        let tile: shared<[f32; 1056], 16>;
        let a: u32;
        mov.u32(a, tile);
        of_thread::<128>(a);
        let v: f32;
        mov.f32(v, 1.0);
        st.shared.f32([a], v);
        bar.sync(0);
        ld.shared.f32(v, [a]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 4, y);
        st.global.f32([to], v);
    }

    /// The same along a row of the tile, where the threads' floats are side by side.
    pub unsafe extern "ptx-kernel" fn row(x: *const u8, y: *mut u8) {
        let tile: shared<[f32; 1056], 16>;
        let a: u32;
        mov.u32(a, tile);
        of_thread::<4>(a);
        let v: f32;
        mov.f32(v, 1.0);
        st.shared.f32([a], v);
        bar.sync(0);
        ld.shared.f32(v, [a]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 4, y);
        st.global.f32([to], v);
    }

    /// The same down a column of a tile padded to 33: each thread's float is in a bank of its own.
    pub unsafe extern "ptx-kernel" fn padded(x: *const u8, y: *mut u8) {
        let tile: shared<[f32; 1056], 16>;
        let a: u32;
        mov.u32(a, tile);
        of_thread::<132>(a);
        let v: f32;
        mov.f32(v, 1.0);
        st.shared.f32([a], v);
        bar.sync(0);
        ld.shared.f32(v, [a]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 4, y);
        st.global.f32([to], v);
    }

    /// 16 bytes a thread, side by side, and down a column.
    pub unsafe extern "ptx-kernel" fn wide(x: *const u8, y: *mut u8) {
        let tile: shared<[f32; 1056], 16>;
        let (a, c): (u32, u32);
        mov.u32(a, tile);
        of_thread::<16>(a);
        mov.u32(c, tile);
        of_thread::<128>(c);
        let (p, q, r, s): (f32, f32, f32, f32);
        ld.global.v4.f32((p, q, r, s), [x]);
        st.shared.v4.f32([a], (p, q, r, s));
        bar.sync(0);
        ld.shared.v4.f32((p, q, r, s), [a]);
        st.shared.v4.f32([c], (p, q, r, s));
        bar.sync(0);
        ld.shared.v4.f32((p, q, r, s), [c]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 16, y);
        st.global.v4.f32([to], (p, q, r, s));
    }

    /// 8 bytes a thread: side by side, every thread's the same, down a column, and 32 bytes apart, where the two halves
    /// of a warp's loads are not served as one.
    pub unsafe extern "ptx-kernel" fn doubled(x: *const u8, y: *mut u8) {
        let tile: shared<[f32; 2048], 16>;
        let (a, b, c, d): (u32, u32, u32, u32);
        mov.u32(a, tile);
        of_thread::<8>(a);
        mov.u32(b, tile);
        of_thread::<0>(b);
        mov.u32(c, tile);
        of_thread::<128>(c);
        mov.u32(d, tile);
        of_thread::<32>(d);
        let v: f64;
        ld.global.f64(v, [x]);
        st.shared.f64([a], v);
        bar.sync(0);
        ld.shared.f64(v, [a]);
        st.shared.f64([b], v);
        bar.sync(0);
        ld.shared.f64(v, [b]);
        st.shared.f64([c], v);
        bar.sync(0);
        ld.shared.f64(v, [c]);
        st.shared.f64([d], v);
        bar.sync(0);
        ld.shared.f64(v, [d]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 8, y);
        st.global.f64([to], v);
    }

    /// Bytes: side by side, and down a column.
    pub unsafe extern "ptx-kernel" fn narrow(x: *const u8, y: *mut u8) {
        let tile: shared<[u8; 4096], 16>;
        let (a, c): (u32, u32);
        mov.u32(a, tile);
        of_thread::<1>(a);
        mov.u32(c, tile);
        of_thread::<128>(c);
        let v: u32;
        ld.global.u8(v, [x]);
        st.shared.u8([a], v);
        bar.sync(0);
        ld.shared.u8(v, [a]);
        st.shared.u8([c], v);
        bar.sync(0);
        ld.shared.u8(v, [c]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 4, y);
        st.global.u32([to], v);
    }

    /// `ldmatrix` of 4 matrices whose rows are side by side, of 2 whose rows are 32 bytes apart, and of 1 down a
    /// column.
    pub unsafe extern "ptx-kernel" fn matrices(x: *const u8, y: *mut u8) {
        let tile: shared<[f32; 1024], 16>;
        let (a, b, c): (u32, u32, u32);
        mov.u32(a, tile);
        of_thread::<16>(a);
        mov.u32(b, tile);
        of_thread::<32>(b);
        mov.u32(c, tile);
        of_thread::<128>(c);
        let (p, q, r, s, e, f, g): (u32, u32, u32, u32, u32, u32, u32);
        ldmatrix.sync.aligned.m8n8.x4.shared.b16((p, q, r, s), [a]);
        ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16((e, f), [b]);
        ldmatrix.sync.aligned.m8n8.x1.shared.b16(g, [c]);
        let (i, to): (u32, u64);
        global_index(i);
        mad.wide.u32(to, i, 32, y);
        st.global.v4.u32([to], (p, q, r, s));
        st.global.v4.u32([to + 16], (e, f, g, g));
    }

    /// Moves `a` on by this thread's `tid.x` times `STEP` bytes.
    fn of_thread<const STEP: u32>(a: u32) {
        let t: u32;
        mov.u32(t, tid.x);
        mad.lo.u32(a, t, STEP, a);
    }

    /// The slot at `ma`, which the threads of a warp load alike, and then each thread's float of that slot of `bank`:
    /// one sector for the slot, and the warp's 128 bytes in 4.
    pub unsafe extern "ptx-kernel" fn slotted(ma: *const u8, bank: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let slot: s32;
        ld.global.s32(slot, [ma]);
        let (wide, base, from, to): (u64, u64, u64, u64);
        cvt.u64.s32(wide, slot);
        mul.lo.u64(wide, wide, 4096);
        add.u64(base, bank, wide);
        mad.wide.u32(from, i, 4, base);
        mad.wide.u32(to, i, 4, y);
        let v: f32;
        ld.global.f32(v, [from]);
        st.global.f32([to], v);
    }

    /// A row of 8 floats of `x` for each thread, a float each time round: 32 sectors a warp each round, an eighth used.
    pub unsafe extern "ptx-kernel" fn along(x: *const u8, y: *mut u8) {
        let i: u32;
        global_index(i);
        let (from, to): (u64, u64);
        mad.wide.u32(from, i, 32, x);
        mad.wide.u32(to, i, 4, y);
        let (v, sum): (f32, f32);
        mov.f32(sum, 0);
        let (j, more): (u32, pred);
        mov.u32(j, 0);
        label(next);
        ld.global.f32(v, [from]);
        add.rn.f32(sum, sum, v);
        add.u64(from, from, 4);
        add.u32(j, j, 1);
        setp.lt.u32(more, j, 8);
        if more {
            bra(next);
        }
        st.global.f32([to], sum);
    }

    /// A column of 8 rows of `n` floats of `x` for each thread, a row each time round: 4 sectors a warp each round, all
    /// used.
    pub unsafe extern "ptx-kernel" fn down(x: *const u8, y: *mut u8, n: u32) {
        let i: u32;
        global_index(i);
        let (from, to, row): (u64, u64, u64);
        mad.wide.u32(from, i, 4, x);
        mad.wide.u32(to, i, 4, y);
        mul.wide.u32(row, n, 4);
        let (v, sum): (f32, f32);
        mov.f32(sum, 0);
        let (j, more): (u32, pred);
        mov.u32(j, 0);
        label(next);
        ld.global.f32(v, [from]);
        add.rn.f32(sum, sum, v);
        add.u64(from, from, row);
        add.u32(j, j, 1);
        setp.lt.u32(more, j, 8);
        if more {
            bra(next);
        }
        st.global.f32([to], sum);
    }

    /// The index of this thread among all the grid's.
    fn global_index(i: u32) {
        let (block, size, thread): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
    }
}

/// What a launch of a kernel of `shapes` is: the kernels and the pointers it takes.
type Launch = fn(&shapes::Kernels, Grid, Ptr<u8>, Ptr<u8>) -> std::result::Result<(), kernite_cuda::Error>;

/// A kernel of `shapes` and how it runs.
struct Shape {
    name: &'static str,
    /// The threads of each of its blocks, whole warps.
    threads: u32,
    /// Whether the last sector of a warp is the first of the next: ncu may count a load of it once, and fewer sectors
    /// than the listing says, but never more.
    shares: bool,
    /// How many times each thread goes round the kernel's loop, if it has one.
    rounds: u64,
    launch: Launch,
}

/// Each kernel of `shapes`. A grid is `BLOCKS` blocks of its threads. A block of `back` and of `past` is one warp, as
/// their kernels say.
fn launches() -> [Shape; 26] {
    macro_rules! shape {
        ($kernel:ident, $threads:expr, $shares:expr) => {
            Shape {
                name: stringify!($kernel),
                threads: $threads,
                shares: $shares,
                rounds: 1,
                launch: |kernels, grid, x, y| {
                    // SAFETY: `x` and `y` are the buffers of `run`, which hold 32 bytes for each thread of the grid
                    // and 4 more, as much as the widest kernel reaches, and last until `run` has waited for the kernel.
                    unsafe { kernels.$kernel(grid, x, y) }
                },
            }
        };
    }
    [
        shape!(unit, 128, false),
        shape!(spread, 128, false),
        shape!(same, 128, false),
        shape!(pairs, 128, false),
        shape!(quads, 128, false),
        shape!(past, 32, false),
        shape!(overlap, 128, true),
        shape!(back, 32, false),
        shape!(bytes, 128, false),
        shape!(halves, 128, false),
        shape!(doubles, 128, false),
        shape!(uniform, 128, false),
        shape!(atoms, 128, false),
        shape!(counts, 128, false),
        shape!(reduces, 128, false),
        shape!(copies, 128, false),
        shape!(column, 32, false),
        shape!(row, 32, false),
        shape!(padded, 32, false),
        shape!(wide, 32, false),
        shape!(doubled, 32, false),
        shape!(narrow, 32, false),
        shape!(matrices, 32, false),
        Shape {
            name: "slotted",
            threads: 128,
            shares: false,
            rounds: 1,
            launch: |kernels, grid, x, y| {
                // SAFETY: as `shape!` says; `run` has zeroed `x`, so `slotted` loads slot 0 of it, and reads the first
                // 4 bytes of `x` for each thread of the grid.
                unsafe { kernels.slotted(grid, x, x, y) }
            },
        },
        Shape {
            name: "along",
            threads: 128,
            shares: false,
            rounds: 8,
            // SAFETY: as `shape!` says; `along` reads 32 bytes of `x` for each thread of the grid.
            launch: |kernels, grid, x, y| unsafe { kernels.along(grid, x, y) },
        },
        Shape {
            name: "down",
            threads: 128,
            shares: false,
            rounds: 8,
            // SAFETY: as `shape!` says; `down` reads 8 rows of as many floats as the grid has threads, 32 bytes for
            // each.
            launch: |kernels, grid, x, y| unsafe { kernels.down(grid, x, y, BLOCKS * 128) },
        },
    ]
}

/// The blocks of a grid.
const BLOCKS: u32 = 16;

/// Runs each kernel of `shapes` once, on its own grid of whole warps, and waits for it.
fn run() -> Result {
    let cuda = Cuda::new()?;
    let kernels = shapes::Kernels::load(&cuda)?;
    let threads = launches().iter().map(|s| s.threads).max().unwrap_or(0);
    let bytes = 32 * usize::try_from(BLOCKS * threads)? + 4;
    let (mut x, y) = (cuda.alloc::<u8>(bytes)?, cuda.alloc::<u8>(bytes)?);
    for shape in launches() {
        // Some kernels add into `x`, and `slotted` takes its slot from it.
        x.zero()?;
        (shape.launch)(&kernels, Grid::new(BLOCKS, shape.threads), x.ptr(), y.ptr())?;
        cuda.sync()?;
    }
    Ok(())
}

/// The kinds of access of global memory that the GPU counts apart, each by the name its metrics have and the
/// instructions of the listing that it counts: a copy by `cp.async` is counted with the loads, as is `ldu`.
const KINDS: [(&str, &[&str]); 4] =
    [("ld", &["ld", "ldu", "cp"]), ("st", &["st"]), ("atom", &["atom"]), ("red", &["red"])];

/// What the listing says of a kernel's accesses of global memory of each kind: how many it has, and how many sectors a
/// warp moves in all of them, once each, or each time round its loop.
type Moved = BTreeMap<&'static str, (u64, u64)>;

/// What the listing says of a kernel: of its accesses of global memory outside its loop, and of those in it, each time
/// round, and of its loads, `ld`, and stores, `st`, of shared memory, the times a warp passes through the banks and the
/// conflicts.
#[derive(Debug, Default)]
struct Said {
    moved: Moved,
    looped: Moved,
    banked: BTreeMap<&'static str, (u64, u64)>,
}

/// The times a line says a warp's access passes through the banks, and the conflicts: `once through the banks`, or
/// `8 times through the banks, 4 bank conflicts`.
fn banks(says: &str) -> Option<(u64, u64)> {
    let (times, rest) = says.split_once(" through the banks")?;
    let times = match times {
        "once" => 1,
        "twice" => 2,
        times => times.strip_suffix(" times")?.parse().ok()?,
    };
    let conflicts = match rest.strip_prefix(", ") {
        Some(conflicts) => conflicts.split_whitespace().next()?.parse().ok()?,
        None => 0,
    };
    Some((times, conflicts))
}

/// What the listing of `shapes` says of each kernel, by the kernel's name in the listing: the report that comes before
/// its `.entry`, an access to a line, as `1 sector for 4 bytes`, `4 sectors for 128 bytes, all used` and `once through
/// the banks` say it.
fn said() -> Result<BTreeMap<String, Said>> {
    let mut said = BTreeMap::new();
    let mut report: Vec<&str> = vec![];
    for line in shapes::PTX.lines() {
        if let Some(entry) = line.strip_prefix(".visible .entry ") {
            let name = entry.split('(').next().ok_or("an entry has no name")?;
            let mut kernel = Said::default();
            for line in report.iter().filter_map(|l| l.strip_prefix("//   ")) {
                // A line begins with its pointer, `x: `, where kernite knows it.
                let word = |text: &str| text.chars().all(|c| c.is_alphanumeric() || c == '_');
                let access = line.split_once(": ").filter(|(start, _)| word(start)).map_or(line, |(_, rest)| rest);
                let Some((instruction, count)) = access.split_once(": ") else { continue };
                let op = instruction.split_whitespace().find(|word| !word.starts_with('@')).unwrap_or("");
                let op = op.split('.').next().unwrap_or("");
                if let Some((times, conflicts)) = banks(count) {
                    let (all, in_conflict) = kernel.banked.entry(if op == "st" { "st" } else { "ld" }).or_default();
                    (*all, *in_conflict) = (*all + times, *in_conflict + conflicts);
                    continue;
                }
                // The lines of a pointer, `x: each byte is read at most once`, have no instruction.
                let Some((kind, _)) = KINDS.iter().find(|(_, ops)| ops.contains(&op)) else { continue };
                let sectors: u64 = count
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or_else(|| format!("{name}: `{access}` is not counted"))?;
                let moved = if count.contains("each time round") { &mut kernel.looped } else { &mut kernel.moved };
                let (accesses, all) = moved.entry(kind).or_default();
                *accesses += 1;
                *all += sectors;
            }
            said.insert(name.to_string(), kernel);
        }
        if line.starts_with("//") {
            report.push(line);
        } else {
            report.clear();
        }
    }
    Ok(said)
}

/// The fields of a line of CSV, in which a field is in quotes where it has commas.
fn fields(line: &str) -> Vec<String> {
    let mut fields = vec![String::new()];
    let mut quoted = false;
    for c in line.chars() {
        match (c, quoted) {
            ('"', _) => quoted = !quoted,
            (',', false) => fields.push(String::new()),
            (c, _) => {
                if let Some(field) = fields.last_mut() {
                    field.push(c);
                }
            }
        }
    }
    fields
}

/// What `ncu` counted of a launch: the warps of its grid, and each metric's value.
#[derive(Debug, Default)]
struct Counted {
    warps: u64,
    metrics: BTreeMap<String, u64>,
}

/// The dimensions in `(x, y, z)`, multiplied.
fn volume(dims: &str) -> Result<u64> {
    let dims = dims.trim_matches(|c| c == '(' || c == ')');
    dims.split(',').try_fold(1, |all, d| -> Result<u64> { Ok(all * d.trim().parse::<u64>()?) })
}

/// What `ncu` counted, from the CSV of its details page, by the name of the kernel: one launch of each.
fn counted(csv: &str) -> Result<BTreeMap<String, Counted>> {
    let mut lines = csv.lines().filter(|l| l.starts_with('"'));
    let header = fields(lines.next().ok_or("ncu printed no table")?);
    let column =
        |name: &str| header.iter().position(|h| h == name).ok_or_else(|| format!("ncu has no `{name}` column"));
    let (kernel, block, grid) = (column("Kernel Name")?, column("Block Size")?, column("Grid Size")?);
    let (metric, value) = (column("Metric Name")?, column("Metric Value")?);
    let mut all: BTreeMap<String, Counted> = BTreeMap::new();
    for line in lines {
        let row = fields(line);
        let get = |at: usize| row.get(at).map(String::as_str).ok_or("a row of ncu's is short");
        let launched = all.entry(get(kernel)?.to_string()).or_default();
        launched.warps = volume(get(grid)?)? * volume(get(block)?)?.div_ceil(32);
        launched.metrics.insert(get(metric)?.to_string(), get(value)?.replace(',', "").parse()?);
    }
    Ok(all)
}

/// The metric that counts what `what` says of the loads, `op` being `ld`, or the stores, `st`, of shared memory: the
/// times they pass through the banks, `what` being `wavefronts`, or the conflicts, `what` being `conflicts`.
fn banked_metric(what: &str, op: &str) -> String {
    match what {
        "wavefronts" => format!("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{op}.sum"),
        _ => format!("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{op}.sum"),
    }
}

/// The metric that counts the sectors, `what` being `sectors`, or the requests, `what` being `requests`, that the L1
/// serves for accesses of global memory of the kind `kind`.
fn metric(what: &str, kind: &str) -> String {
    format!("l1tex__t_{what}_pipe_lsu_mem_global_op_{kind}.sum")
}

/// What the test sets, for it to run the kernels, in the process `ncu` runs, and not start `ncu` again.
const PROFILED: &str = "MY_APP_PROFILED";

/// Nsight Compute's `ncu`, if CUDA is here: `$NCU`, or on the path, or in a toolkit under `/usr/local`.
fn ncu() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("NCU") {
        return Some(p.into());
    }
    if Command::new("ncu").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return Some("ncu".into());
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir("/usr/local")
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path().join("bin/ncu"))
        .filter(|p| p.exists())
        .collect();
    found.sort();
    found.pop()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Kernels that a program holds to their report, as GUIDE.md shows: `whole` reads each byte of `q` once and uses
    /// all it moves, as `beside` does, which reads `s` twice. Each of the others does not.
    #[kernite_macros::kernels]
    mod held {
        /// Each thread its own float of `q`, read twice, in a kernel whose `.entry` ends as `whole`'s does,
        /// `5wholeE`, and comes before it.
        pub unsafe extern "ptx-kernel" fn x5whole(q: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (from, to): (u64, u64);
            mad.wide.u32(from, i, 4, q);
            mad.wide.u32(to, i, 4, out);
            let (v, w): (f32, f32);
            ld.global.f32(v, [from]);
            ld.global.f32(w, [from]);
            add.rn.f32(v, v, w);
            st.global.f32([to], v);
        }

        /// Each thread its own float of `q`.
        pub unsafe extern "ptx-kernel" fn whole(q: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (from, to): (u64, u64);
            mad.wide.u32(from, i, 4, q);
            mad.wide.u32(to, i, 4, out);
            let v: f32;
            ld.global.f32(v, [from]);
            st.global.f32([to], v);
        }

        /// The first float of each 8 of `q`.
        pub unsafe extern "ptx-kernel" fn eighth(q: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (from, to): (u64, u64);
            mad.wide.u32(from, i, 32, q);
            mad.wide.u32(to, i, 4, out);
            let v: f32;
            ld.global.f32(v, [from]);
            st.global.f32([to], v);
        }

        /// Each thread its own float of `q`, read twice.
        pub unsafe extern "ptx-kernel" fn twice(q: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (from, to): (u64, u64);
            mad.wide.u32(from, i, 4, q);
            mad.wide.u32(to, i, 4, out);
            let (v, w): (f32, f32);
            ld.global.f32(v, [from]);
            ld.global.f32(w, [from]);
            add.rn.f32(v, v, w);
            st.global.f32([to], v);
        }

        /// The float of `q` at the index that each thread loads from `s`.
        pub unsafe extern "ptx-kernel" fn indexed(q: *const u8, s: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (index, from, to): (u64, u64, u64);
            mad.wide.u32(index, i, 4, s);
            mad.wide.u32(to, i, 4, out);
            let n: u32;
            ld.global.u32(n, [index]);
            mad.wide.u32(from, n, 4, q);
            let v: f32;
            ld.global.f32(v, [from]);
            st.global.f32([to], v);
        }

        /// Each thread its own float of `q`, which it loads anew each of 4 rounds of a loop.
        pub unsafe extern "ptx-kernel" fn looped(q: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (from, to): (u64, u64);
            mad.wide.u32(from, i, 4, q);
            mad.wide.u32(to, i, 4, out);
            let (v, sum): (f32, f32);
            mov.f32(sum, 0);
            let (left, more): (u32, pred);
            mov.u32(left, 4);
            label(again);
            ld.global.f32(v, [from]);
            add.rn.f32(sum, sum, v);
            sub.u32(left, left, 1);
            setp.ne.u32(more, left, 0);
            if more {
                bra(again);
            }
            st.global.f32([to], sum);
        }

        /// Each thread its own float of `q` and of `s`, which it reads twice.
        pub unsafe extern "ptx-kernel" fn beside(q: *const u8, s: *const u8, out: *mut u8) {
            let i: u32;
            global_index(i);
            let (from, other, to): (u64, u64, u64);
            mad.wide.u32(from, i, 4, q);
            mad.wide.u32(other, i, 4, s);
            mad.wide.u32(to, i, 4, out);
            let (v, w, x): (f32, f32, f32);
            ld.global.f32(v, [from]);
            ld.global.f32(w, [other]);
            ld.global.f32(x, [other]);
            fma.rn.f32(v, v, w, x);
            st.global.f32([to], v);
        }

        /// This thread's index among all the grid's.
        fn global_index(i: u32) {
            let (block, size, thread): (u32, u32, u32);
            mov.u32(block, ctaid.x);
            mov.u32(size, ntid.x);
            mov.u32(thread, tid.x);
            mad.lo.u32(i, block, size, thread);
        }
    }

    // `once`, as GUIDE.md shows it.
    include!("once.rs");

    /// GUIDE.md shows `once` as it is tested, word for word.
    #[test]
    fn the_guide_shows_once_word_for_word() {
        let shown = format!("```rust\n{}```\n", include_str!("once.rs"));
        assert!(include_str!("../../../GUIDE.md").contains(&shown), "GUIDE.md shows another `once`");
    }

    /// A program holds the pointers it names to the report its listing has, with `once`, which reads the module's `PTX`
    /// alone: a kernel that moves more is refused with the line that says so, each kernel of the module by itself.
    #[test]
    fn a_program_holds_a_pointer_to_use_all_it_moves_and_read_no_byte_twice() {
        let once = |kernel, pointer| once(held::PTX, kernel, pointer);
        let refused = |says: &str| Err(says.to_string());
        assert_eq!(once("x5whole", "q"), refused("each byte is read at most twice"));
        assert_eq!(once("whole", "q"), Ok(()));
        assert_eq!(once("whole", "out"), Ok(()));
        let eighth = "ld.global.f32 %v, [%from]: 32 sectors for 128 bytes, an eighth used";
        assert_eq!(once("eighth", "q"), refused(eighth));
        assert_eq!(once("twice", "q"), refused("each byte is read at most twice"));
        let indexed =
            "ld.global.f32 %v, [%from]: not counted, as its address comes from what each thread loads from memory";
        assert_eq!(once("indexed", "q"), refused(indexed));
        let looped = "not told how many times a byte is read, as a load of it is in a loop, and kernite does not know \
                      how many times a thread goes round it";
        assert_eq!(once("looped", "q"), refused(looped));
        assert_eq!(once("beside", "q"), Ok(()));
        assert_eq!(once("beside", "s"), refused("each byte is read at most twice"));
    }

    /// What each kernel of `shapes` moves, as the listing says, is what `ncu` counts of the GPU, times the warps.
    /// Nsight Compute runs this test again, with `PROFILED` set, to run the kernels.
    #[test]
    fn ncu_counts_what_the_listing_says_a_warp_moves() -> Result {
        if std::env::var_os(PROFILED).is_some() {
            return run();
        }
        let Some(ncu) = ncu() else {
            eprintln!("no ncu here: skipped; set NCU to run it");
            return Ok(());
        };
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let log = std::env::temp_dir().join(format!("my-app-ncu-{}.csv", std::process::id()));
        let metrics: Vec<String> = KINDS
            .iter()
            .flat_map(|(kind, _)| [metric("sectors", kind), metric("requests", kind)])
            .chain(["ld", "st"].iter().flat_map(|op| [banked_metric("wavefronts", op), banked_metric("conflicts", op)]))
            .collect();
        // Two ncu take turns at a GPU's counters, by a lock each keeps under `TMPDIR`, `/tmp` where none is set: with
        // two directories, as of two checks that each set their own, one of them fails instead. A turn leaves out ncu's
        // start, so one may fail with the locks in one place too.
        let mut ncu = Command::new(ncu);
        ncu.env_remove("TMPDIR")
            .args(["--csv", "--page", "details", "--print-kernel-base", "mangled", "--metrics", &metrics.join(",")])
            .arg("--log-file")
            .arg(&log)
            .arg(std::env::current_exe()?)
            .args(["--exact", "traffic::tests::ncu_counts_what_the_listing_says_a_warp_moves", "--nocapture"])
            .env(PROFILED, "1");
        let (status, said_by_ncu, csv) = loop {
            let out = ncu.output()?;
            // With `--log-file`, what ncu says of itself goes to the log alone, not to stdout or stderr.
            let csv = std::fs::read_to_string(&log).unwrap_or_default();
            let said = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr) + csv.as_str();
            if !said.contains("a driver resource was unavailable") {
                break (out.status, said.into_owned(), csv);
            }
            // Straight to stderr, which the harness does not hold back: a wait that goes on says why.
            writeln!(std::io::stderr(), "traffic: ncu says a driver resource was unavailable: running it again")?;
        };
        if said_by_ncu.contains("ERR_NVGPUCTRPERM") {
            eprintln!("ncu may not read the GPU's counters here: skipped. {said_by_ncu}");
            return Ok(());
        }
        assert!(status.success(), "{said_by_ncu}");
        std::fs::remove_file(&log)?;
        let (said, counted) = (said()?, counted(&csv)?);
        for Shape { name, threads, shares, rounds, .. } in launches() {
            let (entry, kernel) = said
                .iter()
                .find(|(k, _)| k.ends_with(&format!("{}{name}E", name.len())))
                .ok_or_else(|| format!("the listing has no kernel {name}"))?;
            let ncu = counted.get(entry).ok_or_else(|| format!("ncu did not count {name}"))?;
            assert_eq!(ncu.warps, u64::from(BLOCKS) * u64::from(threads / 32), "{name}: the grid's warps");
            assert!(!kernel.moved.is_empty(), "{name}: the listing says nothing of its accesses");
            assert_eq!(kernel.looped.is_empty(), rounds == 1, "{name}: what the listing says of its loop");
            for op in ["ld", "st"] {
                let got = |what| {
                    let metric = banked_metric(what, op);
                    ncu.metrics.get(&metric).copied().ok_or_else(|| format!("ncu has no {metric} of {name}"))
                };
                let (times, conflicts) = kernel.banked.get(op).copied().unwrap_or_default();
                assert_eq!(got("wavefronts")?, times * ncu.warps, "{name}: passes of {op} through the banks");
                assert_eq!(got("conflicts")?, conflicts * ncu.warps, "{name}: bank conflicts of {op}");
            }
            for (kind, _) in KINDS {
                let got = |what: &str| {
                    let metric = metric(what, kind);
                    ncu.metrics.get(&metric).copied().ok_or_else(|| format!("ncu has no {metric} of {name}"))
                };
                let (once, moved) = kernel.moved.get(kind).copied().unwrap_or_default();
                let (each, round) = kernel.looped.get(kind).copied().unwrap_or_default();
                let (accesses, sectors) = (once + rounds * each, moved + rounds * round);
                let (loaded, most) = (got("sectors")?, sectors * ncu.warps);
                if shares && kind == "ld" {
                    // A warp has one sector that is the first of the warp after it, which the GPU may serve once
                    // for both.
                    let least = most - ncu.warps;
                    assert!(
                        (least..=most).contains(&loaded),
                        "{name}: sectors loaded: {loaded}, not {least} to {most}"
                    );
                } else {
                    assert_eq!(loaded, most, "{name}: sectors of {kind}");
                }
                assert_eq!(got("requests")?, accesses * ncu.warps, "{name}: requests of {kind}");
            }
        }
        Ok(())
    }
}
