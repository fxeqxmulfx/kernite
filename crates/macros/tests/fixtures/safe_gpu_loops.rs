//! GPU kernels that are no `unsafe fn` and jump: a loop whose step is the grid's threads, a thread's dot product of its
//! row of a matrix with a vector, a store only where what the thread loaded says, a gather of rows at the indices the
//! threads load, rows that the lanes of blocks that `mma` parts write, the sums of each warp's floats by shuffles,
//! rounds that exchange a block's numbers through its shared memory between barriers, one of which reads all of a
//! block's in a loop, and one that goes round as often as a count that the block's first thread loads and shares, a
//! histogram, places to append values to and a block's sums by atomics, a chain of kernels that each wait for the one before on their own, tiles of
//! shared memory that copies fill, tiles that a bulk copy brings, which each thread waits for at an mbarrier, tiles
//! that one brings round after round, blocks that each ask once to cancel the launch of another, and blocks that do the
//! work of each block whose launch they cancel, round after round. Each is held to a scalar reference, bit for bit, on
//! the GPU, or to what the hardware promises.

#![forbid(unsafe_code)]

#[kernite_macros::kernels]
pub mod gpu {
    /// `y[i] = a * x[i] + y[i]` for each `i < n`, rounded once, by however few threads: each takes every one of the
    /// grid's threads'th from its own.
    pub extern "ptx-kernel" fn stride_saxpy(a: f32, x: *const f32, y: *mut f32, n: u32) {
        let (i, step, threads, blocks): (u32, u32, u32, u32);
        global_index(i);
        mov.u32(threads, ntid.x);
        mov.u32(blocks, nctaid.x);
        mul.lo.u32(step, threads, blocks);
        let past: pred;
        label(top);
        setp.ge.u32(past, i, n);
        if past {
            bra(done);
        }
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let (xi, yi): (f32, f32);
        ld.global.f32(xi, [at_x]);
        ld.global.f32(yi, [at_y]);
        fma.rn.f32(yi, a, xi, yi);
        st.global.f32([at_y], yi);
        add.u32(i, i, step);
        bra(top);
        label(done);
    }

    /// `y[r]`, for each `r < rows`, the dot product of row `r` of `a`, of `m` floats, and `x`.
    pub extern "ptx-kernel" fn matvec(a: *const f32, x: *const f32, y: *mut f32, rows: u32, m: u32) {
        let r: u32;
        global_index(r);
        let past: pred;
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        let (row, k, e): (u32, u32, u32);
        mul.lo.u32(row, r, m);
        let sum: f32;
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(top);
        let end: pred;
        setp.ge.u32(end, k, m);
        if end {
            bra(done);
        }
        add.u32(e, row, k);
        let (at_a, at_x): (u64, u64);
        mad.wide.u32(at_a, e, 4, a);
        mad.wide.u32(at_x, k, 4, x);
        let (av, xv): (f32, f32);
        ld.global.f32(av, [at_a]);
        ld.global.f32(xv, [at_x]);
        fma.rn.f32(sum, av, xv, sum);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        let at_y: u64;
        mad.wide.u32(at_y, r, 4, y);
        st.global.f32([at_y], sum);
    }

    /// `y[i] = x[i]` for each `i < n` where `x[i]` is more than 0.
    pub extern "ptx-kernel" fn positives(x: *const f32, y: *mut f32, n: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        let v: f32;
        ld.global.f32(v, [at_x]);
        let not: pred;
        setp.le.f32(not, v, 0.0);
        if not {
            bra(done);
        }
        mad.wide.u32(at_y, i, 4, y);
        st.global.f32([at_y], v);
        label(done);
    }

    /// `y[i]` is what thread `i` of each block of 256 has after `rounds` rounds of an exchange through the block's
    /// shared memory, from `x[i]`: each round it writes its number, waits, takes the number of the thread opposite,
    /// waits at barrier 1, and adds `1`. Every thread of a block goes round as often.
    pub extern "ptx-kernel" fn exchange(x: *const u32, y: *mut u32, n: u32, rounds: u32) {
        let tile: shared<[u32; 256]>;
        let (t, s, i, j, base, mine, k, v): (u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        global_index(i);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        sub.u32(j, s, t);
        sub.u32(j, j, 1);
        mad.lo.u32(j, j, 4, base);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        mov.u32(v, 0);
        if inside {
            ld.global.u32(v, [at_x]);
        }
        mov.u32(k, 0);
        let past: pred;
        label(top);
        setp.ge.u32(past, k, rounds);
        if past {
            bra(done);
        }
        st.shared.u32([mine], v);
        bar.sync(0);
        ld.shared.u32(v, [j]);
        barrier.sync.aligned(1);
        add.u32(v, v, 1);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        if inside {
            st.global.u32([at_y], v);
        }
    }

    /// `y[i]` is what thread `i` of each block of 256 has after its block's rounds of the exchange of `exchange`,
    /// from `x[i]`: `counts[b]` rounds for block `b`, and `most` at most. The first thread of the block loads the count
    /// and puts it in shared memory; past a barrier, each thread loads it there, so that every thread of the block has
    /// it the same and goes round as often.
    pub extern "ptx-kernel" fn counted_exchange(x: *const u32, counts: *const u32, y: *mut u32, n: u32, most: u32) {
        let tile: shared<[u32; 256]>;
        let count: shared<[u32; 1]>;
        let (t, s, i, j, base, mine, k, v, r): (u32, u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        global_index(i);
        let (at_x, at_y, at_count): (u64, u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        mov.u32(r, ctaid.x);
        mad.wide.u32(at_count, r, 4, counts);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        sub.u32(j, s, t);
        sub.u32(j, j, 1);
        mad.lo.u32(j, j, 4, base);
        let (inside, first, past): (pred, pred, pred);
        setp.lt.u32(inside, i, n);
        mov.u32(v, 0);
        if inside {
            ld.global.u32(v, [at_x]);
        }
        setp.lt.u32(first, t, 1);
        if first {
            ld.global.u32(r, [at_count]);
        }
        if first {
            st.shared.u32([count], r);
        }
        bar.sync(0);
        ld.shared.u32(r, [count]);
        mov.u32(k, 0);
        label(top);
        setp.ge.u32(past, k, most);
        if past {
            bra(done);
        }
        setp.ge.u32(past, k, r);
        if past {
            bra(done);
        }
        st.shared.u32([mine], v);
        bar.sync(0);
        ld.shared.u32(v, [j]);
        barrier.sync.aligned(1);
        add.u32(v, v, 1);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        if inside {
            st.global.u32([at_y], v);
        }
    }

    /// `y[i]` is thread `i`'s number after `rounds` rounds of a tiled loop over its block, from `x[i]`: each round it
    /// writes its number to the block's shared memory, waits, adds up those of all of the block's threads, waits, and
    /// adds their sum to its own.
    pub extern "ptx-kernel" fn tiled(x: *const u32, y: *mut u32, n: u32, rounds: u32) {
        let tile: shared<[u32; 256]>;
        let (t, s, i, j, base, mine, at, k, v, w, sum): (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(s, ntid.x);
        global_index(i);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        mov.u32(v, 0);
        if inside {
            ld.global.u32(v, [at_x]);
        }
        mov.u32(k, 0);
        let past: pred;
        label(top);
        setp.ge.u32(past, k, rounds);
        if past {
            bra(done);
        }
        st.shared.u32([mine], v);
        bar.sync(0);
        mov.u32(sum, 0);
        mov.u32(j, 0);
        label(each);
        let over: pred;
        setp.ge.u32(over, j, s);
        if over {
            bra(next);
        }
        mad.lo.u32(at, j, 4, base);
        ld.shared.u32(w, [at]);
        add.u32(sum, sum, w);
        add.u32(j, j, 1);
        bra(each);
        label(next);
        bar.sync(0);
        add.u32(v, v, sum);
        add.u32(k, k, 1);
        bra(top);
        label(done);
        if inside {
            st.global.u32([at_y], v);
        }
    }

    /// Row `ids[t]` of `x`, of `cols` floats, into row `t` of `y`, for each `t < n` whose index is below `rows`: each
    /// thread loads the index of its row, along y, and moves the float of its column, along x, both through the
    /// non-coherent cache, as the kernel writes neither `ids` nor `x`.
    pub extern "ptx-kernel" fn gather_rows(ids: *const u32, x: *const f32, y: *mut f32, n: u32, rows: u32, cols: u32) {
        let (c, t, e): (u32, u32, u32);
        let (block, size, thread): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(c, block, size, thread);
        mov.u32(block, ctaid.y);
        mov.u32(size, ntid.y);
        mov.u32(thread, tid.y);
        mad.lo.u32(t, block, size, thread);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, t, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, t, 4, ids);
        ld.global.nc.u32(e, [at]);
        setp.ge.u32(past, e, rows);
        if past {
            ret();
        }
        let (k, j): (u32, u32);
        mad.lo.u32(k, e, cols, c);
        mad.lo.u32(j, t, cols, c);
        let (from, to): (u64, u64);
        mad.wide.u32(from, k, 4, x);
        mad.wide.u32(to, j, 4, y);
        let v: f32;
        ld.global.nc.f32(v, [from]);
        st.global.f32([to], v);
    }

    /// Of `rows` rows of `cols` floats each, row `r` of `x` into row `r` of `y` for each `r` below `split`, and of
    /// each past it, row `r - split`, as a ring's rows start again past its end: block `r` along y, each thread the
    /// float of its column along x. A row past `split` takes its own way, on which `r >= split` holds, so that
    /// `r - split` is not below 0 on any launch.
    pub extern "ptx-kernel" fn wrap_rows(x: *const f32, y: *mut f32, split: u32, rows: u32, cols: u32) {
        let (c, r, e): (u32, u32, u32);
        mov.u32(c, tid.x);
        mov.u32(r, ctaid.y);
        let past: pred;
        setp.ge.u32(past, c, cols);
        if past {
            ret();
        }
        setp.ge.u32(past, r, rows);
        if past {
            ret();
        }
        let (from, to, v): (u64, u64, f32);
        mad.lo.u32(e, r, cols, c);
        mad.wide.u32(to, e, 4, y);
        setp.lt.u32(past, r, split);
        if past {
            bra(before);
        }
        let back: u32;
        sub.u32(back, r, split);
        mad.lo.u32(e, back, cols, c);
        mad.wide.u32(from, e, 4, x);
        ld.global.nc.f32(v, [from]);
        st.global.f32([to], v);
        ret();
        label(before);
        mad.wide.u32(from, e, 4, x);
        ld.global.nc.f32(v, [from]);
        st.global.f32([to], v);
    }

    /// Of each block `b` along y below `n`, the floats of its first 2 warps, `[32][..]`, of `x` into `y`, at `64 b..`,
    /// and negated where `negate` is not 0, each of its own way: the warps past the first 2 leave first, and the
    /// compare they leave by keeps the threads of both ways apart, as the block's step holds those 2 warps' alone.
    pub extern "ptx-kernel" fn first_warps(x: *const f32, y: *mut f32, negate: u32, n: u32) {
        let (t, w, b, e): (u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(w, tid.y);
        mov.u32(b, ctaid.y);
        let past: pred;
        setp.ge.u32(past, t, 32);
        if past {
            ret();
        }
        setp.ge.u32(past, w, 2);
        if past {
            ret();
        }
        setp.ge.u32(past, b, n);
        if past {
            ret();
        }
        mad.lo.u32(e, w, 32, t);
        mad.lo.u32(e, b, 64, e);
        let (from, to, v): (u64, u64, f32);
        mad.wide.u32(from, e, 4, x);
        mad.wide.u32(to, e, 4, y);
        ld.global.nc.f32(v, [from]);
        setp.ne.u32(past, negate, 0);
        if past {
            bra(negated);
        }
        st.global.f32([to], v);
        ret();
        label(negated);
        neg.f32(v, v);
        st.global.f32([to], v);
    }

    /// Of each of 8 columns, `tid.y`, the rows of `x`, `rows` floats each, twice, into `y`, 16 a block, as the lanes of
    /// a block `[4][8][..]` that `mma` parts have them: row `16 ctaid.x + 4 tid.z + tid.x` of the block's, of each
    /// thread below 16. The thread's index along z is a digit right past the one along x, which no compare keeps
    /// within its step of 4, so the launch holds that it holds the threads along x.
    pub extern "ptx-kernel" fn lane_rows(x: *const f32, y: *mut f32, rows: u32) {
        let (c, g, r, row, e): (u32, u32, u32, u32, u32);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(r, tid.z);
        mad.lo.u32(r, r, 4, c);
        let past: pred;
        setp.ge.u32(past, r, 16);
        if past {
            ret();
        }
        mov.u32(row, ctaid.x);
        mad.lo.u32(row, row, 16, r);
        setp.ge.u32(past, row, rows);
        if past {
            ret();
        }
        mad.lo.u32(e, g, rows, row);
        let (from, to, v): (u64, u64, f32);
        mad.wide.u32(from, e, 4, x);
        mad.wide.u32(to, e, 4, y);
        ld.global.nc.f32(v, [from]);
        add.rn.f32(v, v, v);
        st.global.f32([to], v);
    }

    /// The sum of the floats of `x` of each warp, into each of its threads' elements of `y`, for each below `n`: the
    /// threads of a warp add theirs by shuffles, each a step of a butterfly, so that each has the sum. A thread past
    /// `n` adds 0, and stores nothing, as no thread of a warp may leave before the rest.
    pub extern "ptx-kernel" fn warp_sums(x: *const f32, y: *mut f32, n: u32) {
        let i: u32;
        global_index(i);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let (v, w): (f32, f32);
        mov.f32(v, 0.0);
        if inside {
            ld.global.nc.f32(v, [at_x]);
        }
        shfl.sync.bfly.b32(w, v, 16, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 8, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 4, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 2, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 1, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        if inside {
            st.global.f32([at_y], v);
        }
    }

    /// `counts[b]` gains 1 for each `i < n` where `x[i]` is `b`, below `bins`: threads that load one bin add to it
    /// together, by an atomic, as nothing but atomics reach `counts`.
    pub extern "ptx-kernel" fn histogram(x: *const u32, counts: *mut u32, n: u32, bins: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_x, at_c): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        let b: u32;
        ld.global.nc.u32(b, [at_x]);
        let out: pred;
        setp.ge.u32(out, b, bins);
        if out {
            ret();
        }
        mad.wide.u32(at_c, b, 4, counts);
        red.global.add.u32([at_c], 1);
    }

    /// Each `x[i]`, `i < n`, of `least` or more, into a place of its own of `y`, from 0 up, in any order, and how many
    /// into `count[0]`, which is 0 before: what an atomic gives a thread, no other thread is given, so it is the place
    /// that the thread's value goes to, by an atomic store, as a compare alone says where the place is.
    pub extern "ptx-kernel" fn append(x: *const u32, y: *mut u32, count: *mut u32, n: u32, least: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        let (v, place): (u32, u32);
        ld.global.nc.u32(v, [at_x]);
        setp.lt.u32(past, v, least);
        if past {
            ret();
        }
        atom.global.add.u32(place, [count], 1);
        setp.ge.u32(past, place, n);
        if past {
            ret();
        }
        mad.wide.u32(at_y, place, 4, y);
        st.relaxed.gpu.global.u32([at_y], v);
    }

    /// `sums[b]`, the sum of `x[i]` for each `i < n` of block `b`, which its threads add into a word of shared memory
    /// by atomics between two barriers; and `total[0]` gains it, by an atomic of the block's first thread.
    pub extern "ptx-kernel" fn block_sums(x: *const u32, sums: *mut u32, total: *mut u32, n: u32) {
        let tile: shared<[u32; 1], 4>;
        let (i, t, v): (u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        let (later, inside): (pred, pred);
        setp.gt.u32(later, t, 0);
        setp.lt.u32(inside, i, n);
        if later {
            bra(zeroed);
        }
        st.shared.u32([tile], 0);
        label(zeroed);
        bar.sync(0);
        mov.u32(v, 0);
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        if inside {
            ld.global.nc.u32(v, [at]);
        }
        red.shared.add.u32([tile], v);
        bar.sync(0);
        if later {
            ret();
        }
        ld.shared.u32(v, [tile]);
        mov.u32(t, ctaid.x);
        mad.wide.u32(at, t, 4, sums);
        st.global.u32([at], v);
        red.global.add.u32([total], v);
    }

    /// `y[i] = 2 * x[i]` for each `i < n`, through the shared memory of a block of 256 threads at most: the first
    /// thread of each block sets up the mbarrier `bar` for one arrival, and fences; past the block's barrier it arrives
    /// at it expecting 1024 bytes, and copies the block's 256 floats of `x` to `tile` by one bulk copy,
    /// `cp.async.bulk`, which completes at it. Each thread waits until it does, and reads its float of `tile`.
    pub extern "ptx-kernel" fn tile_copy(x: *const f32, y: *mut f32, n: u32) {
        let tile: shared<[f32; 256], 16>;
        let bar: shared<[u64; 1], 8>;
        let (i, t, b, base, mine): (u32, u32, u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(b, ctaid.x);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, b, 1024, x);
        mad.wide.u32(at_y, i, 4, y);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        let first: pred;
        setp.lt.u32(first, t, 1);
        if first {
            mbarrier.init.shared__cta.b64([bar], 1);
        }
        fence.proxy.r#async.shared__cta();
        bar.sync(0);
        if first {
            mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);
        }
        if first {
            cp.r#async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 1024, [bar]);
        }
        let done: pred;
        label(wait);
        mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);
        if !done {
            bra(wait);
        }
        let v: f32;
        ld.shared.f32(v, [mine]);
        add.rn.f32(v, v, v);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        if inside {
            st.global.f32([at_y], v);
        }
    }

    /// `y[j] = x[256 * k + t] + x[256 * (k + 1) + t]` for thread `t` of block `b`, of 256 threads at most, each time
    /// `r` below `n` that it goes round its loop, where `k = 2 * (b * n + r)` and `j` is the thread's index in the grid
    /// past `r` times the grid's threads, if that is below `m`. The first thread of each block sets up one mbarrier,
    /// `bar`, and each time round arms it for two rounds, each time arriving and copying a tile of 256 floats of `x` to
    /// `tile` in bulk; each thread waits for the first round, of parity 0, reads its float, fences that for the async
    /// proxy and waits at the block's barrier, so that the second, of parity 1, copies to `tile` again; and does so again
    /// before the next time.
    pub extern "ptx-kernel" fn tile_rounds(x: *const f32, y: *mut f32, n: u32, m: u32) {
        let tile: shared<[f32; 256], 16>;
        let bar: shared<[u64; 1], 8>;
        let (t, b, base, mine, r, q, k, e): (u32, u32, u32, u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(b, ctaid.x);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        let first: pred;
        setp.lt.u32(first, t, 1);
        if first {
            mbarrier.init.shared__cta.b64([bar], 1);
        }
        fence.proxy.r#async.shared__cta();
        bar.sync(0);
        let (at_x, at_z, at_y): (u64, u64, u64);
        let (v, w): (f32, f32);
        let (done, stop, inside): (pred, pred, pred);
        let (i, j, step, threads, blocks): (u32, u32, u32, u32, u32);
        global_index(i);
        mov.u32(threads, ntid.x);
        mov.u32(blocks, nctaid.x);
        mul.lo.u32(step, threads, blocks);
        mov.u32(j, i);
        mov.u32(r, 0);
        label(round);
        setp.ge.u32(stop, r, n);
        if stop {
            bra(end);
        }
        mad.lo.u32(q, b, n, r);
        add.u32(k, q, q);
        mad.wide.u32(at_x, k, 1024, x);
        add.u32(e, k, 1);
        mad.wide.u32(at_z, e, 1024, x);
        if first {
            mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 1024);
        }
        if first {
            cp.r#async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_x], 1024, [bar]);
        }
        label(wait0);
        mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);
        if !done {
            bra(wait0);
        }
        ld.shared.f32(v, [mine]);
        fence.proxy.r#async.shared__cta();
        bar.sync(1);
        if first {
            mbarrier.arrive.expect_tx.release.cta.shared__cta.b64(_, [bar], 1024);
        }
        if first {
            cp.r#async.bulk.shared__cta.global.mbarrier__complete_tx__bytes([tile], [at_z], 1024, [bar]);
        }
        label(wait1);
        mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 1);
        if !done {
            bra(wait1);
        }
        ld.shared.f32(w, [mine]);
        fence.proxy.r#async.shared__cta();
        bar.sync(2);
        mad.wide.u32(at_y, j, 4, y);
        add.rn.f32(v, v, w);
        setp.lt.u32(inside, j, m);
        if inside {
            st.global.f32([at_y], v);
        }
        add.u32(j, j, step);
        add.u32(r, r, 1);
        bra(round);
        label(end);
    }

    /// `y[i] = 2 * x[i]` for each `i`, or 0 past `n`, through the shared memory of a block of 256 threads at most: each
    /// thread puts its float in `tile` and fences it for the async proxy; past the block's barrier, the first thread
    /// copies the block's 256 floats to `y` by one bulk copy, `cp.async.bulk`, and waits until the copy has read them.
    pub extern "ptx-kernel" fn tile_store(x: *const f32, y: *mut f32, n: u32) {
        let tile: shared<[f32; 256], 16>;
        let (i, t, b, base, mine): (u32, u32, u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(b, ctaid.x);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, b, 1024, y);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        let (v, inside): (f32, pred);
        mov.f32(v, 0.0);
        setp.lt.u32(inside, i, n);
        if inside {
            ld.global.nc.f32(v, [at_x]);
        }
        add.rn.f32(v, v, v);
        st.shared.f32([mine], v);
        fence.proxy.r#async.shared__cta();
        bar.sync(0);
        let first: pred;
        setp.lt.u32(first, t, 1);
        if first {
            cp.r#async.bulk.global.shared__cta.bulk_group([at_y], [tile], 1024);
        }
        cp.r#async.bulk.commit_group();
        cp.r#async.bulk.wait_group.read(0);
    }

    /// `y[i] = x[j]` for each `i < n`, or 0 where `j` is past `n`, `j` being `i`'s index in the other block of its
    /// cluster: the blocks run in clusters of 2, and each thread puts its float of `x` in its word of `tile`; past a
    /// barrier of the cluster, it reads the word of its index in the other block's `tile`, as `mapa` gives its address,
    /// and the cluster waits at a barrier again before its blocks may end.
    #[reqnctapercluster(2)]
    pub extern "ptx-kernel" fn cluster_swap(x: *const f32, y: *mut f32, n: u32) {
        let tile: shared<[f32; 256], 4>;
        let (i, t, base, mine): (u32, u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        let (rank, other, far): (u32, u32, u32);
        mov.u32(rank, cluster_ctarank);
        sub.u32(other, 1, rank);
        mapa.shared__cluster.u32(far, mine, other);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let (v, inside): (f32, pred);
        mov.f32(v, 0.0);
        setp.lt.u32(inside, i, n);
        if inside {
            ld.global.nc.f32(v, [at_x]);
        }
        st.shared.f32([mine], v);
        barrier.cluster.arrive.release.aligned();
        barrier.cluster.wait.acquire.aligned();
        let w: f32;
        ld.shared__cluster.f32(w, [far]);
        barrier.cluster.arrive.release.aligned();
        barrier.cluster.wait.acquire.aligned();
        if inside {
            st.global.f32([at_y], w);
        }
    }

    /// `y[i]`, how many different words of `x` the threads of thread `i`'s warp have, for each `i < n`: round after
    /// round the warp's threads that still have one vote, the last of them gives its own to all, and those that have
    /// the same are done, until none is left. Each warp goes round as often as it has different words.
    pub extern "ptx-kernel" fn warp_kinds(x: *const u32, y: *mut u32, n: u32) {
        let (i, v, one, lanes, lane, kinds): (u32, u32, u32, u32, u32, u32);
        global_index(i);
        let (inside, left, none): (pred, pred, pred);
        setp.lt.u32(inside, i, n);
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        mov.u32(v, 0);
        if inside {
            ld.global.nc.u32(v, [at_x]);
        }
        mov.u32(kinds, 0);
        setp.lt.u32(left, i, n);
        label(kind);
        vote.sync.ballot.b32(lanes, left, 0xffffffff);
        setp.eq.u32(none, lanes, 0);
        if none {
            bra(counted);
        }
        bfind.u32(lane, lanes);
        shfl.sync.idx.b32(one, v, lane, 31, 0xffffffff);
        setp.ne.and.u32(left, v, one, left);
        add.u32(kinds, kinds, 1);
        bra(kind);
        label(counted);
        if inside {
            st.global.u32([at_y], kinds);
        }
    }

    /// `y[b]`, the sum of `x[i]` for each `i < n` of block `b`, of 1024 threads at most: each warp adds its threads'
    /// floats by shuffles, and each thread puts its warp's sum in shared memory; past a barrier, the first warp adds
    /// the warps' sums by shuffles, while the others jump past it, and its first thread stores the block's.
    pub extern "ptx-kernel" fn block_reduce(x: *const f32, y: *mut f32, n: u32) {
        let tile: shared<[f32; 1024], 4>;
        let (i, t, size, base, mine, theirs, first): (u32, u32, u32, u32, u32, u32, u32);
        global_index(i);
        mov.u32(t, tid.x);
        mov.u32(size, ntid.x);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (v, w): (f32, f32);
        mov.f32(v, 0.0);
        if inside {
            ld.global.nc.f32(v, [at]);
        }
        shfl.sync.bfly.b32(w, v, 16, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 8, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 4, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 2, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 1, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        mov.u32(base, tile);
        mad.lo.u32(mine, t, 4, base);
        st.shared.f32([mine], v);
        bar.sync(0);
        let (later, warp): (pred, pred);
        setp.ge.u32(later, t, 32);
        if later {
            bra(summed);
        }
        mul.lo.u32(first, t, 32);
        setp.lt.u32(warp, first, size);
        mad.lo.u32(theirs, t, 128, base);
        mov.f32(v, 0.0);
        if warp {
            ld.shared.f32(v, [theirs]);
        }
        shfl.sync.bfly.b32(w, v, 16, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 8, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 4, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 2, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        shfl.sync.bfly.b32(w, v, 1, 31, 0xffffffff);
        add.rn.f32(v, v, w);
        label(summed);
        setp.gt.u32(later, t, 0);
        if later {
            ret();
        }
        mov.u32(t, ctaid.x);
        mad.wide.u32(at, t, 4, y);
        st.global.f32([at], v);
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


/// A kernel that waits for the grids before it on its stream after it works out its index, and lets those after it start
/// first: kernite-cuda starts it as the grid before it ends, as it is, with no wait of its own put first. A module of its
/// own, as `griddepcontrol` needs `sm_90`.
#[kernite_macros::kernels]
pub mod early {
    /// `y[i] = x[i] + 1` for each `i < n`, once the grids before it on its stream have ended.
    pub extern "ptx-kernel" fn add_one(x: *const f32, y: *mut f32, n: u32) {
        let (i, block, size, thread): (u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        griddepcontrol.launch_dependents();
        griddepcontrol.wait();
        let v: f32;
        ld.global.f32(v, [at_x]);
        add.rn.f32(v, v, 1.0);
        st.global.f32([at_y], v);
    }
}

/// A kernel that copies global memory to shared memory, `cp.async`, and waits for the copies before the barrier before
/// it reads what other threads copied. A module of its own, as `cp.async` needs `sm_80`.
#[kernite_macros::kernels]
pub mod copies {
    /// `y[i] = x[j] + x[j + n]` for each `i < n`, where `j` is the index of the thread across the block from `i`'s:
    /// each thread copies its two floats to two tiles of shared memory, in two groups, and reads the first tile while
    /// the second may be in flight.
    pub extern "ptx-kernel" fn across(x: *const f32, y: *mut f32, n: u32) {
        let first: shared<[f32; 256], 16>;
        let second: shared<[f32; 256], 16>;
        let (i, block, size, thread, i1): (u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
        let (at_x, at_x1, at_y): (u64, u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        add.u32(i1, i, n);
        mad.wide.u32(at_x1, i1, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let (b0, b1, m0, m1, j0, j1): (u32, u32, u32, u32, u32, u32);
        mov.u32(b0, first);
        mov.u32(b1, second);
        mad.lo.u32(m0, thread, 4, b0);
        mad.lo.u32(m1, thread, 4, b1);
        sub.u32(j0, size, thread);
        sub.u32(j0, j0, 1);
        mad.lo.u32(j1, j0, 4, b1);
        mad.lo.u32(j0, j0, 4, b0);
        let inside: pred;
        setp.lt.u32(inside, i, n);
        if inside {
            cp.r#async.ca.shared.global([m0], [at_x], 4);
        }
        cp.r#async.commit_group();
        if inside {
            cp.r#async.ca.shared.global([m1], [at_x1], 4);
        }
        cp.r#async.commit_group();
        let (v, w): (f32, f32);
        cp.r#async.wait_group(1);
        bar.sync(0);
        ld.shared.f32(v, [j0]);
        cp.r#async.wait_group(0);
        bar.sync(0);
        ld.shared.f32(w, [j1]);
        add.rn.f32(v, v, w);
        if inside {
            st.global.f32([at_y], v);
        }
    }
}

/// A kernel whose first thread of each block asks to cancel the launch of a block that has not started, and whose
/// threads each store whether it did. A module of its own, as `clusterlaunchcontrol` needs `sm_100`.
#[kernite_macros::kernels]
pub mod cancels {
    /// `y[i]` is 1 where the block of thread `i` canceled the launch of another, and 0 where it did not, for each
    /// `i < n`: its first thread sets up an mbarrier, `bar`, arrives at it expecting the 16 bytes of the answer, and
    /// asks; each thread waits for it to complete and asks the answer, in `answer`, whether the ask canceled one.
    pub extern "ptx-kernel" fn cancel_once(y: *mut u32, n: u32) {
        let answer: shared<[u64; 2], 16>;
        let bar: shared<[u64; 1], 8>;
        let (i, block, size, thread, v): (u32, u32, u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
        let at_y: u64;
        mad.wide.u32(at_y, i, 4, y);
        let (first, done, canceled, inside): (pred, pred, pred, pred);
        setp.lt.u32(first, thread, 1);
        if first {
            mbarrier.init.shared__cta.b64([bar], 1);
        }
        fence.proxy.r#async.shared__cta();
        bar.sync(0);
        if first {
            mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 16);
        }
        if first {
            clusterlaunchcontrol.try_cancel.r#async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);
        }
        label(wait);
        mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);
        if !done {
            bra(wait);
        }
        let r: b128;
        ld.shared.b128(r, [answer]);
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, r);
        selp.u32(v, 1, 0, canceled);
        setp.lt.u32(inside, i, n);
        if inside {
            st.global.u32([at_y], v);
        }
    }

    /// `y[b]` gains 1 from each thread of the block that does the work of block `b`, for each `b < n`: each block does
    /// its own, then asks to cancel the launch of another, round after round, and does the work of each block whose
    /// launch it canceled, until an ask cancels none. A round of its loop asks twice, as the rounds of the mbarrier are
    /// of parity 0 and 1 in turn, each past a fence of the read of the answer before and a barrier.
    pub extern "ptx-kernel" fn cancel_all(y: *mut u32, n: u32) {
        let answer: shared<[u64; 2], 16>;
        let bar: shared<[u64; 1], 8>;
        let (t, b): (u32, u32);
        let r: b128;
        let at: u64;
        let (first, done, canceled, inside): (pred, pred, pred, pred);
        mov.u32(t, tid.x);
        setp.lt.u32(first, t, 1);
        if first {
            mbarrier.init.shared__cta.b64([bar], 1);
        }
        fence.proxy.r#async.shared__cta();
        bar.sync(0);
        mov.u32(b, ctaid.x);
        setp.lt.u32(inside, b, n);
        mad.wide.u32(at, b, 4, y);
        if inside {
            red.global.add.u32([at], 1);
        }
        label(top);
        bar.sync(0);
        if first {
            mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 16);
        }
        if first {
            clusterlaunchcontrol.try_cancel.r#async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);
        }
        label(wait0);
        mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 0);
        if !done {
            bra(wait0);
        }
        ld.shared.b128(r, [answer]);
        fence.proxy.r#async.shared__cta();
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, r);
        if !canceled {
            bra(finish);
        }
        clusterlaunchcontrol.query_cancel.get_first_ctaid__x.b32.b128(b, r);
        setp.lt.u32(inside, b, n);
        mad.wide.u32(at, b, 4, y);
        if inside {
            red.global.add.u32([at], 1);
        }
        bar.sync(0);
        if first {
            mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 16);
        }
        if first {
            clusterlaunchcontrol.try_cancel.r#async.shared__cta.mbarrier__complete_tx__bytes.b128([answer], [bar]);
        }
        label(wait1);
        mbarrier.try_wait.parity.shared__cta.b64(done, [bar], 1);
        if !done {
            bra(wait1);
        }
        ld.shared.b128(r, [answer]);
        fence.proxy.r#async.shared__cta();
        clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, r);
        if !canceled {
            bra(finish);
        }
        clusterlaunchcontrol.query_cancel.get_first_ctaid__x.b32.b128(b, r);
        setp.lt.u32(inside, b, n);
        mad.wide.u32(at, b, 4, y);
        if inside {
            red.global.add.u32([at], 1);
        }
        bra(top);
        label(finish);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::{cancels, copies, early, gpu};

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    /// GPU 0 and the kernels; or `None` on a machine with no GPU, after a line that says the test is skipped.
    fn first_gpu() -> Result<Option<(Cuda, gpu::Kernels)>> {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(None);
        }
        let cuda = Cuda::new()?;
        let kernels = gpu::Kernels::load(&cuda)?;
        Ok(Some((cuda, kernels)))
    }

    /// Pseudo-random floats in [-1, 1), the same for the same seed.
    fn floats(n: usize, mut s: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    #[test]
    fn a_grid_stride_loop_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        // Fewer threads than elements, so that each goes round many times; and more, so that some go round none.
        for (blocks, threads, n) in [(3, 64, 10_000u32), (2, 32, 63), (4, 128, 100_000)] {
            let (x, mut y) = (floats(n as usize, 1), floats(n as usize, 2));
            let want: Vec<f32> = x.iter().zip(&y).map(|(&x, &y)| 0.5f32.mul_add(x, y)).collect();
            let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&y)?);
            kernels.stride_saxpy(Grid::new(blocks, threads), 0.5, &xs, &mut ys, n)?;
            ys.read_into(&mut y)?;
            assert_eq!(bits(&y), bits(&want), "{blocks} blocks of {threads}, {n}");
        }
        Ok(())
    }

    #[test]
    fn a_dot_product_of_each_row_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        for (rows, m) in [(300u32, 37u32), (1, 1000), (1000, 1), (5, 0)] {
            let (a, x) = (floats(rows as usize * m as usize, 3), floats(m as usize, 4));
            let want: Vec<f32> = (0..rows as usize)
                .map(|r| x.iter().enumerate().fold(0.0, |sum, (k, &x)| a[r * m as usize + k].mul_add(x, sum)))
                .collect();
            let (a_s, x_s, mut ys) = (cuda.upload(&a)?, cuda.upload(&x)?, cuda.alloc::<f32>(rows as usize)?);
            kernels.matvec(Grid::new(rows.div_ceil(256), 256), &a_s, &x_s, &mut ys, rows, m)?;
            let mut y = vec![f32::NAN; rows as usize];
            ys.read_into(&mut y)?;
            assert_eq!(bits(&y), bits(&want), "{rows} rows of {m}");
        }
        Ok(())
    }

    #[test]
    fn a_branch_on_a_loaded_value_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let n = 5000u32;
        let (x, mut y) = (floats(n as usize, 5), floats(n as usize, 6));
        let want: Vec<f32> = x.iter().zip(&y).map(|(&x, &y)| if x > 0.0 { x } else { y }).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&y)?);
        kernels.positives(Grid::new(n.div_ceil(256), 256), &xs, &mut ys, n)?;
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        Ok(())
    }

    /// Each block goes round as often as its count, `most` at most, which its first thread loads and the others take
    /// from shared memory past a barrier, with barriers in each round.
    #[test]
    fn rounds_that_a_block_counts_in_shared_memory_are_their_reference() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (threads, n, most) = (256u32, 1000u32, 6u32);
        let counts = [3u32, 0, 8, 5];
        let x: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let want: Vec<u32> = (0..n)
            .map(|i| {
                let (block, t) = (i / threads, i % threads);
                let rounds = counts.get(block as usize).copied().unwrap_or(0).min(most);
                let from = if rounds % 2 == 1 { block * threads + (threads - 1 - t) } else { i };
                x.get(from as usize).copied().unwrap_or(0).wrapping_add(rounds)
            })
            .collect();
        let (xs, cs, mut ys) = (cuda.upload(&x)?, cuda.upload(&counts)?, cuda.alloc::<u32>(n as usize)?);
        kernels.counted_exchange(Grid::new(counts.len() as u32, threads), &xs, &cs, &mut ys, n, most)?;
        let mut y = vec![0u32; n as usize];
        ys.read_into(&mut y)?;
        assert_eq!(y, want);
        Ok(())
    }

    #[test]
    fn rounds_that_exchange_through_shared_memory_are_their_reference() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        for (blocks, threads, n, rounds) in [(4u32, 256u32, 1000u32, 5u32), (3, 100, 300, 0), (1, 1, 1, 7)] {
            let x: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
            // After an even number of exchanges a thread has its own number again, after an odd one the opposite's,
            // which a block that has not the threads for it takes as 0; and each round adds 1.
            let want: Vec<u32> = (0..n)
                .map(|i| {
                    let (block, t) = (i / threads, i % threads);
                    let from = if rounds % 2 == 1 { block * threads + (threads - 1 - t) } else { i };
                    x.get(from as usize).copied().unwrap_or(0).wrapping_add(rounds)
                })
                .collect();
            let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<u32>(n as usize)?);
            kernels.exchange(Grid::new(blocks, threads), &xs, &mut ys, n, rounds)?;
            let mut y = vec![0u32; n as usize];
            ys.read_into(&mut y)?;
            assert_eq!(y, want, "{blocks} blocks of {threads}, {rounds} rounds");
        }
        Ok(())
    }

    #[test]
    fn a_tiled_loop_over_shared_memory_is_its_reference() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        for (blocks, threads, n, rounds) in [(4u32, 256u32, 1000u32, 5u32), (3, 100, 300, 0), (1, 1, 1, 7)] {
            let x: Vec<u32> = (0..n).map(|i| i.wrapping_mul(2_654_435_761)).collect();
            // A block's numbers, a thread's own 0 where `x` has none for it, each round with the block's sum added.
            let want: Vec<u32> = (0..blocks)
                .flat_map(|block| {
                    let first = (block * threads) as usize;
                    let mut own: Vec<u32> =
                        (0..threads as usize).map(|t| x.get(first + t).copied().unwrap_or(0)).collect();
                    for _ in 0..rounds {
                        let sum = own.iter().fold(0u32, |sum, &v| sum.wrapping_add(v));
                        own.iter_mut().for_each(|v| *v = v.wrapping_add(sum));
                    }
                    own
                })
                .take(n as usize)
                .collect();
            let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<u32>(n as usize)?);
            kernels.tiled(Grid::new(blocks, threads), &xs, &mut ys, n, rounds)?;
            let mut y = vec![0u32; n as usize];
            ys.read_into(&mut y)?;
            assert_eq!(y, want, "{blocks} blocks of {threads}, {rounds} rounds");
        }
        Ok(())
    }

    /// What the loops reach is checked before the kernel runs, as for a kernel that does not jump.
    #[test]
    fn a_gather_of_rows_at_loaded_indices_is_its_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (rows, cols) = (50u32, 33usize);
        let x = floats(rows as usize * cols, 7);
        // Some indices are past the rows, and leave their row of `y` as it was.
        let ids: Vec<u32> = (0..70).map(|t| t * 37 % 60).collect();
        let n = ids.len();
        let mut y = floats(n * cols, 8);
        let want: Vec<f32> = (0..n * cols)
            .map(|i| match ids[i / cols] {
                e if e < rows => x[e as usize * cols + i % cols],
                _ => y[i],
            })
            .collect();
        let (id_s, xs, mut ys) = (cuda.upload(&ids)?, cuda.upload(&x)?, cuda.upload(&y)?);
        let grid =
            Grid { blocks: [(cols as u32).div_ceil(32), (n as u32).div_ceil(4), 1], threads: [32, 4, 1], shared: 0 };
        kernels.gather_rows(grid, &id_s, &xs, &mut ys, n as u32, rows, cols as u32)?;
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        // A launch past `x`'s rows is refused.
        let error =
            kernels.gather_rows(grid, &id_s, &xs, &mut ys, n as u32, rows + 1, cols as u32).err().ok_or("launched")?;
        assert!(error.to_string().contains("`x.len()` is 1650"), "{error}");
        Ok(())
    }

    /// Blocks of 4 warps write the floats of their first 2, both as they are and negated, where the launch does not
    /// hold that a block's step holds all of its threads'.
    #[test]
    fn the_first_warps_of_a_block_write_their_floats_each_way() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let n = 5u32;
        let x = floats(64 * n as usize, 11);
        let xs = cuda.upload(&x)?;
        for negate in [0, 1] {
            let want: Vec<f32> = x.iter().map(|&v| if negate == 0 { v } else { -v }).collect();
            let mut ys = cuda.upload(&floats(want.len(), 12))?;
            let grid = Grid { blocks: [1, n, 1], threads: [32, 4, 1], shared: 0 };
            kernels.first_warps(grid, &xs, &mut ys, negate, n)?;
            let mut y = vec![0.0; want.len()];
            ys.read_into(&mut y)?;
            assert_eq!(bits(&y), bits(&want), "negate {negate}");
        }
        Ok(())
    }

    /// Blocks `[4][8][4]`, and `[4][8][8]` whose threads past 16 rows leave, write each row of each column, bit for
    /// bit, of 40 rows, the last block's short; one of 8 threads along x, which its 4 a step along z do not hold, is
    /// refused.
    #[test]
    fn the_lanes_of_blocks_that_mma_parts_write_their_rows() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let rows = 40u32;
        let x = floats(8 * rows as usize, 13);
        let want: Vec<f32> = x.iter().map(|&v| v + v).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.upload(&floats(want.len(), 14))?);
        for warps in [4, 8] {
            let grid = Grid { blocks: [rows.div_ceil(16), 1, 1], threads: [4, 8, warps], shared: 0 };
            kernels.lane_rows(grid, &xs, &mut ys, rows)?;
            let mut y = vec![0.0; want.len()];
            ys.read_into(&mut y)?;
            assert_eq!(bits(&y), bits(&want), "{warps} warps");
        }
        let grid = Grid { blocks: [rows.div_ceil(16), 1, 1], threads: [8, 8, 2], shared: 0 };
        let error = kernels.lane_rows(grid, &xs, &mut ys, rows).err().ok_or("launched")?;
        let said = "only if `4 >= grid.threads[0]`, so that no two threads write one element of `y`";
        assert!(error.to_string().contains(said), "{error}");
        Ok(())
    }

    /// The rows past `split` start from the first again, on any launch whose `x` holds them: a launch with no rows
    /// before `split` holds no more than one with all.
    #[test]
    fn rows_that_start_again_past_a_split_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (rows, cols) = (40u32, 33usize);
        let x = floats(rows as usize * cols, 9);
        let xs = cuda.upload(&x)?;
        for split in [0, 1, 17, 40] {
            let want: Vec<f32> = (0..rows as usize * cols)
                .map(|i| match (i / cols) as u32 {
                    r if r < split => x[i],
                    r => x[(r - split) as usize * cols + i % cols],
                })
                .collect();
            let mut ys = cuda.upload(&floats(rows as usize * cols, 10))?;
            let grid = Grid { blocks: [1, rows, 1], threads: [cols as u32, 1, 1], shared: 0 };
            kernels.wrap_rows(grid, &xs, &mut ys, split, rows, cols as u32)?;
            let mut y = vec![0.0; want.len()];
            ys.read_into(&mut y)?;
            assert_eq!(bits(&y), bits(&want), "split {split}");
        }
        Ok(())
    }

    #[test]
    fn the_sums_of_each_warp_by_shuffles_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let n = 1000;
        let x = floats(n, 9);
        // Each step adds the float of the lane whose index differs in one bit, in the order the kernel does.
        let mut want = vec![];
        for warp in x.chunks(32) {
            let mut sums: Vec<f32> = (0..32).map(|l| warp.get(l).copied().unwrap_or(0.0)).collect();
            for bit in [16, 8, 4, 2, 1] {
                sums = (0..32).map(|l| sums[l] + sums[l ^ bit]).collect();
            }
            want.extend(&sums[..warp.len()]);
        }
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<f32>(n)?);
        kernels.warp_sums(Grid::new((n as u32).div_ceil(128), 128), &xs, &mut ys, n as u32)?;
        let mut y = vec![f32::NAN; n];
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        // A block of part of a warp is refused.
        let error = kernels.warp_sums(Grid::new(1, 48), &xs, &mut ys, 48).err().ok_or("launched")?;
        assert!(error.to_string().contains("a multiple of 32 threads: `grid.threads` is [48, 1, 1]"), "{error}");
        Ok(())
    }

    /// The sums of 32 lanes, each lane's in the order a butterfly of shuffles adds them.
    fn butterfly(mut sums: Vec<f32>) -> Vec<f32> {
        for bit in [16, 8, 4, 2, 1] {
            sums = (0..32).map(|l| sums[l] + sums[l ^ bit]).collect();
        }
        sums
    }

    /// The first warp of each block sums the sums of its warps, past a compare of the index along x with 32 that the
    /// other warps jump at, on a launch whose blocks have whole warps along x, each of one row.
    #[test]
    fn the_sums_of_each_block_by_its_first_warp_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (n, threads) = (100_000, 256);
        let x = floats(n, 17);
        let blocks = n.div_ceil(threads);
        let want: Vec<f32> = (0..blocks)
            .map(|b| {
                let lane = |w: usize, l: usize| x.get(b * threads + w * 32 + l).copied().unwrap_or(0.0);
                let warp = |w: usize| butterfly((0..32).map(|l| lane(w, l)).collect());
                let warps: Vec<Vec<f32>> = (0..threads / 32).map(warp).collect();
                // Lane `l` of the first warp takes what lane 0 of warp `l` put in shared memory: 0 past the warps.
                butterfly((0..32).map(|l| warps.get(l).map_or(0.0, |w| w[0])).collect())[0]
            })
            .collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<f32>(blocks)?);
        kernels.block_reduce(Grid::new(blocks as u32, threads as u32), &xs, &mut ys, n as u32)?;
        let mut y = vec![f32::NAN; blocks];
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        Ok(())
    }

    /// Each thread's count is that of the different words of its warp, of warps of one word, of some and of 32.
    #[test]
    fn warps_that_vote_go_round_until_none_of_their_threads_has_work_left() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let n = 128 * 40 - 5usize;
        let word = |i: usize| (i as u32).wrapping_mul(0x9e37_79b1) >> 8 & ((1 << (i / 32 % 9)) - 1);
        let x: Vec<u32> = (0..n).map(word).collect();
        let kinds = |warp: &[u32]| warp.iter().collect::<std::collections::BTreeSet<_>>().len() as u32;
        let want: Vec<u32> = x.chunks(32).flat_map(|warp| vec![kinds(warp); warp.len()]).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<u32>(n)?);
        kernels.warp_kinds(Grid::new((n as u32).div_ceil(128), 128), &xs, &mut ys, n as u32)?;
        assert_eq!(ys.read()?, want);
        assert!(want.contains(&1) && want.iter().any(|&k| k > 20));
        Ok(())
    }

    /// Each block's tile comes to its shared memory by one bulk copy, which each thread waits for at the block's
    /// mbarrier; a launch whose `x` has no whole tile for each block is refused.
    #[test]
    fn tiles_that_bulk_copies_bring_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (n, threads) = (100_000usize, 256usize);
        let blocks = n.div_ceil(threads);
        let x = floats(blocks * threads, 23);
        let want: Vec<f32> = x.iter().take(n).map(|v| v + v).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<f32>(n)?);
        kernels.tile_copy(Grid::new(blocks as u32, threads as u32), &xs, &mut ys, n as u32)?;
        let mut y = vec![f32::NAN; n];
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        let short = cuda.upload(&x[..n])?;
        let error = kernels.tile_copy(Grid::new(blocks as u32, threads as u32), &short, &mut ys, n as u32);
        assert!(error.is_err(), "a launch with no whole tile for its last block ran");
        Ok(())
    }

    /// Each block's mbarrier goes round after round, two each time round the loop, each bringing a tile to the same
    /// shared memory; a launch whose `x` has no whole tile for each round is refused.
    #[test]
    fn tiles_that_an_mbarrier_brings_round_after_round_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (blocks, threads, n) = (64usize, 256usize, 8usize);
        let m = blocks * threads * n;
        let x = floats(2 * m, 37);
        let at = |i: usize| x.get(i).copied().unwrap_or(f32::NAN);
        let want: Vec<f32> = (0..m)
            .map(|j| {
                let (r, b, t) = (j / (blocks * threads), j % (blocks * threads) / threads, j % threads);
                let k = 2 * (b * n + r);
                at(threads * k + t) + at(threads * (k + 1) + t)
            })
            .collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<f32>(m)?);
        kernels.tile_rounds(Grid::new(blocks as u32, threads as u32), &xs, &mut ys, n as u32, m as u32)?;
        let mut y = vec![f32::NAN; m];
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        let short = cuda.upload(&x[..2 * m - 1])?;
        let error = kernels.tile_rounds(Grid::new(blocks as u32, threads as u32), &short, &mut ys, n as u32, m as u32);
        assert!(error.is_err(), "a launch with no whole tile for its last round ran");
        Ok(())
    }

    /// Each block's tile goes from its shared memory to `y` by one bulk copy, which its first thread waits to have
    /// read; a launch whose `y` has no whole tile for each block is refused.
    #[test]
    fn tiles_that_bulk_copies_store_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (n, threads) = (100_000usize, 256usize);
        let blocks = n.div_ceil(threads);
        let x = floats(n, 29);
        let want: Vec<f32> = (0..blocks * threads).map(|i| x.get(i).map_or(0.0, |v| v + v)).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<f32>(blocks * threads)?);
        kernels.tile_store(Grid::new(blocks as u32, threads as u32), &xs, &mut ys, n as u32)?;
        let mut y = vec![f32::NAN; blocks * threads];
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        let mut short = cuda.alloc::<f32>(n)?;
        let error = kernels.tile_store(Grid::new(blocks as u32, threads as u32), &xs, &mut short, n as u32);
        assert!(error.is_err(), "a launch with no whole tile of `y` for its last block ran");
        Ok(())
    }

    /// Each block of a cluster of 2 reads the other's tile from its shared memory; a launch of an odd number of blocks,
    /// which is no whole number of clusters, is refused.
    #[test]
    fn tiles_that_the_blocks_of_a_cluster_swap_are_their_reference_bit_for_bit() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (n, threads) = (100_000usize, 256usize);
        let blocks = n.div_ceil(threads).next_multiple_of(2);
        let x = floats(n, 31);
        let want: Vec<f32> = (0..n).map(|i| x.get(i ^ threads).copied().unwrap_or(0.0)).collect();
        let (xs, mut ys) = (cuda.upload(&x)?, cuda.alloc::<f32>(n)?);
        kernels.cluster_swap(Grid::new(blocks as u32, threads as u32), &xs, &mut ys, n as u32)?;
        let mut y = vec![f32::NAN; n];
        ys.read_into(&mut y)?;
        assert_eq!(bits(&y), bits(&want));
        let error = kernels.cluster_swap(Grid::new(blocks as u32 - 1, threads as u32), &xs, &mut ys, n as u32);
        let error = error.err().ok_or("a launch of no whole number of clusters ran")?;
        assert!(error.to_string().contains("runs its blocks in clusters of 2 along x"), "{error}");
        Ok(())
    }

    #[test]
    fn a_launch_of_a_kernel_that_loops_is_checked_before_it_runs() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (xs, mut ys) = (cuda.alloc::<f32>(100)?, cuda.alloc::<f32>(99)?);
        let error = kernels.stride_saxpy(Grid::new(1, 32), 1.0, &xs, &mut ys, 100).err().ok_or("launched")?;
        assert!(error.to_string().contains("`y.len()` is 99, `n` is 100"), "{error}");
        let (a, x, mut y) = (cuda.alloc::<f32>(59)?, cuda.alloc::<f32>(6)?, cuda.alloc::<f32>(10)?);
        let error = kernels.matvec(Grid::new(1, 32), &a, &x, &mut y, 10, 6).err().ok_or("launched")?;
        assert!(error.to_string().contains("`a.len()` is 59"), "{error}");
        Ok(())
    }

    #[test]
    fn a_histogram_by_atomics_is_its_reference() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let bins = 37u32;
        // Many threads of a warp add to one bin, and some values are past the bins.
        let x: Vec<u32> = (0..100_000u32).map(|t| t.wrapping_mul(2_654_435_761) >> 26).collect();
        let mut want = vec![0u32; bins as usize];
        for &b in x.iter().filter(|&&b| b < bins) {
            want[b as usize] += 1;
        }
        let (xs, mut counts) = (cuda.upload(&x)?, cuda.upload(&vec![0u32; bins as usize])?);
        kernels.histogram(Grid::new((x.len() as u32).div_ceil(256), 256), &xs, &mut counts, x.len() as u32, bins)?;
        let mut got = vec![0u32; bins as usize];
        counts.read_into(&mut got)?;
        assert_eq!(got, want);
        let error = kernels.histogram(Grid::new(1, 32), &xs, &mut counts, 32, bins + 1).err().ok_or("launched")?;
        assert!(error.to_string().contains("`counts.len()` is 37"), "{error}");
        Ok(())
    }

    #[test]
    fn values_appended_by_an_atomic_count_are_those_of_the_reference() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let x: Vec<u32> = (0..100_000u32).map(|t| t.wrapping_mul(2_654_435_761) >> 8).collect();
        let (n, least) = (x.len() as u32, 1 << 23);
        let mut want: Vec<u32> = x.iter().copied().filter(|&v| v >= least).collect();
        let (xs, mut ys, mut count) = (cuda.upload(&x)?, cuda.upload(&vec![0u32; x.len()])?, cuda.upload(&[0u32])?);
        kernels.append(Grid::new(n.div_ceil(256), 256), &xs, &mut ys, &mut count, n, least)?;
        assert_eq!(count.read()?, [want.len() as u32]);
        // The first places, in any order, and nothing past them.
        let mut got = ys.read()?;
        assert!(got.split_off(want.len()).iter().all(|&v| v == 0));
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want);
        Ok(())
    }

    #[test]
    fn sums_by_atomics_of_shared_and_global_memory_are_their_reference() -> Result {
        let Some((cuda, kernels)) = first_gpu()? else { return Ok(()) };
        let (n, threads) = (10_000u32, 128u32);
        let blocks = n.div_ceil(threads);
        let x: Vec<u32> = (0..n).map(|t| t.wrapping_mul(2_654_435_761) >> 20).collect();
        let want: Vec<u32> = x.chunks(threads as usize).map(|c| c.iter().sum()).collect();
        let (xs, mut sums) = (cuda.upload(&x)?, cuda.upload(&vec![0u32; blocks as usize])?);
        let mut total = cuda.upload(&[0u32])?;
        kernels.block_sums(Grid::new(blocks, threads), &xs, &mut sums, &mut total, n)?;
        let (mut got, mut all) = (vec![0u32; blocks as usize], [0u32]);
        sums.read_into(&mut got)?;
        total.read_into(&mut all)?;
        assert_eq!(got, want);
        assert_eq!(all[0], want.iter().sum::<u32>());
        Ok(())
    }

    /// Each thread adds two floats that the thread across its block copied to shared memory: the waits and the barriers
    /// keep each read after the copy of what it reads.
    #[test]
    fn a_kernel_that_copies_to_shared_memory_is_its_reference_bit_for_bit() -> Result {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = Cuda::new()?;
        let kernels = copies::Kernels::load(&cuda)?;
        let n = 1 << 20;
        let x = floats(2 * n, 13);
        let mut y = cuda.alloc::<f32>(n)?;
        kernels.across(Grid::new(n as u32 / 256, 256), &cuda.upload(&x)?, &mut y, n as u32)?;
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let j = i / 256 * 256 + 255 - i % 256;
                x[j] + x[j + n]
            })
            .collect();
        let mut got = vec![0.0; n];
        y.read_into(&mut got)?;
        assert_eq!(bits(&got), bits(&want));
        Ok(())
    }

    /// Each block that runs asks once to cancel the launch of a block that has not started: each it canceled never
    /// ran, so as many blocks never stored as asks canceled one, and the threads of a block store the same answer.
    #[test]
    fn each_launch_that_a_block_canceled_never_ran() -> Result {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = Cuda::new()?;
        let kernels = cancels::Kernels::load(&cuda)?;
        let (blocks, threads) = (4096usize, 256usize);
        let n = blocks * threads;
        let mut y = cuda.upload(&vec![2u32; n])?;
        kernels.cancel_once(Grid::new(blocks as u32, threads as u32), &mut y, n as u32)?;
        let mut got = vec![0u32; n];
        y.read_into(&mut got)?;
        let mut counts = [0usize; 3];
        for block in got.chunks(threads) {
            let first = block.first().copied().unwrap_or(3);
            assert!(block.iter().all(|&v| v == first), "the threads of a block stored different answers");
            *counts.get_mut(first as usize).ok_or("a block stored no answer of 0 or 1")? += 1;
        }
        let [kept, canceled, never] = counts;
        assert_eq!(canceled, never, "{kept} blocks canceled none, {canceled} one, and {never} never ran");
        Ok(())
    }

    /// The work of each block is done once, by it or by the block that canceled its launch, however many blocks the GPU
    /// runs at once: each thread of the block that does it adds 1.
    #[test]
    fn the_work_of_each_block_is_done_once_by_it_or_by_the_block_that_canceled_its_launch() -> Result {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = Cuda::new()?;
        let kernels = cancels::Kernels::load(&cuda)?;
        let (blocks, threads) = (4096u32, 256u32);
        let mut y = cuda.upload(&vec![0u32; blocks as usize])?;
        kernels.cancel_all(Grid::new(blocks, threads), &mut y, blocks)?;
        let mut got = vec![0u32; blocks as usize];
        y.read_into(&mut got)?;
        let wrong: Vec<(usize, u32)> = got.iter().copied().enumerate().filter(|&(_, v)| v != threads).collect();
        assert!(wrong.is_empty(), "{} blocks' work was not done once, as {:?}", wrong.len(), wrong.get(..8));
        Ok(())
    }

    /// Each launch reads what the one before it wrote, while kernite-cuda starts it as that one ends: the wait of its
    /// own, after its index, keeps it from reading too soon.
    #[test]
    fn a_chain_of_kernels_that_wait_on_their_own_is_its_reference_bit_for_bit() -> Result {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = Cuda::new()?;
        let kernels = early::Kernels::load(&cuda)?;
        let n = 1 << 20;
        let start = floats(n, 11);
        let (mut a, mut b) = (cuda.upload(&start)?, cuda.alloc::<f32>(n)?);
        let grid = Grid::new((n as u32).div_ceil(256), 256);
        for _ in 0..100 {
            kernels.add_one(grid, &a, &mut b, n as u32)?;
            kernels.add_one(grid, &b, &mut a, n as u32)?;
        }
        let want: Vec<f32> = start.iter().map(|&v| (0..200).fold(v, |v, _| v + 1.0)).collect();
        let mut got = vec![0.0; n];
        a.read_into(&mut got)?;
        assert_eq!(bits(&got), bits(&want));
        Ok(())
    }
}
