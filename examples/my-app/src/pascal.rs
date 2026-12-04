/// The kernels whose blocks wait for each other, `#[cooperative]`, which a GPU from Pascal's
/// on, `sm_60`, launches all at once, in a module of their own: a module's `.target` is the
/// newest any of its kernels needs, and `gpu`'s load on older GPUs.
#[kernite_macros::kernels]
mod pascal {
    /// How many floats each thread of `normalize` keeps in its registers.
    pub const K: u32 = 4;

    /// `x[i] /= s` for each `i < n`, `s` the sum of `x`, in one launch of blocks of 256
    /// threads, where it would take two kernels if the grid could not wait: one for the sum,
    /// and the floats to memory and back before the other divides them. Each thread loads `K`
    /// floats, `x[256 (K b + k) + t]` for each `k < K`, 0 past `n`, and keeps them in its
    /// registers; their sum, in order, goes in a tree in the block's shared memory, as in
    /// `gpu::block_sums`, and the block's to `sums[b]`. The grid waits; then the block's first
    /// thread adds the blocks' sums, in order, and each thread divides its floats by that,
    /// rounded once.
    ///
    /// An `unsafe fn`: it is `#[cooperative]`, and its blocks wait for each other, so that kernite cannot prove
    /// that they reach memory apart.
    #[cooperative]
    pub unsafe extern "ptx-kernel" fn normalize(x: *mut f32, sums: *mut f32, n: u32) {
        let tile: shared<[f32; 256], 16>;
        let (t, b, i, j, mine): (u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(b, ctaid.x);
        mad.lo.u32(i, b, 256 * K, t);
        let (at, inside): (u64, pred);
        mad.wide.u32(at, i, 4, x);
        let v: [f32; K];
        for k in 0..K {
            mov.f32(v[k], 0);
            add.u32(j, i, 256 * k);
            setp.lt.u32(inside, j, n);
            if inside {
                ld.global.f32(v[k], [at + 1024 * k]);
            }
        }

        note("the thread's sum, then the block's, in a tree");
        let (s, w): (f32, f32);
        mov.f32(s, v[0]);
        for k in 1..K {
            add.rn.f32(s, s, v[k]);
        }
        mov.u32(mine, tile);
        mad.lo.u32(mine, t, 4, mine);
        st.shared.f32([mine], s);
        let lower: pred;
        for half in [128, 64, 32, 16, 8, 4, 2, 1] {
            bar.sync(0);
            setp.lt.u32(lower, t, half);
            if lower {
                ld.shared.f32(w, [mine + 4 * half]);
                add.rn.f32(s, s, w);
                st.shared.f32([mine], s);
            }
        }
        let (others, to): (pred, u64);
        setp.ne.u32(others, t, 0);
        if !others {
            mad.wide.u32(to, b, 4, sums);
            st.global.f32([to], s);
        }
        grid.sync();

        note("the first thread adds the blocks' sums, in order, for the others to read");
        if others {
            bra(added);
        }
        let (blocks, more): (u32, pred);
        mov.u32(blocks, nctaid.x);
        mov.f32(s, 0);
        mov.u64(to, sums);
        label(next);
        ld.global.f32(w, [to]);
        add.rn.f32(s, s, w);
        add.u64(to, to, 4);
        sub.u32(blocks, blocks, 1);
        setp.ne.u32(more, blocks, 0);
        if more {
            bra(next);
        }
        st.shared.f32([tile], s);
        label(added);
        bar.sync(0);
        ld.shared.f32(s, [tile]);
        for k in 0..K {
            add.u32(j, i, 256 * k);
            setp.lt.u32(inside, j, n);
            if inside {
                div.rn.f32(v[k], v[k], s);
                st.global.f32([at + 1024 * k], v[k]);
            }
        }
    }

    /// `steps` steps of heat spreading along the `n` floats of `x`, in one launch of blocks of
    /// 256 threads, where it would take a launch a step: in each, each float becomes
    /// `x[i] + (x[i - 1] - x[i]) / 4 + (x[i + 1] - x[i]) / 4` of the floats before, each
    /// operation rounded once, an end's missing neighbour as warm as the end. Each thread keeps
    /// its float in a register, and writes it for its neighbours to `x` and to `y` by turns,
    /// the one they are not reading; the grid waits between steps. `y` is as long as `x`.
    ///
    /// An `unsafe fn`: it is `#[cooperative]`, and its threads read what their neighbours wrote, so that kernite
    /// cannot prove that they reach memory apart.
    #[cooperative]
    pub unsafe extern "ptx-kernel" fn diffuse(x: *mut f32, y: *mut f32, n: u32, steps: u32) {
        let (i, j): (u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(j, tid.x);
        mad.lo.u32(i, i, 256, j);
        let (outside, end, more): (pred, pred, pred);
        setp.ge.u32(outside, i, n);
        let (from, to, at): (u64, u64, u64);
        mov.u64(from, x);
        mov.u64(to, y);
        let (v, l, r): (f32, f32, f32);
        mov.f32(v, 0);
        if !outside {
            mad.wide.u32(at, i, 4, x);
            ld.global.f32(v, [at]);
        }
        setp.eq.u32(end, steps, 0);
        if end {
            bra(done);
        }

        label(step);
        note("a thread past `n` has no float, and only waits");
        if outside {
            bra(wrote);
        }
        mad.wide.u32(at, i, 4, from);
        mov.f32(l, v);
        mov.f32(r, v);
        setp.ne.u32(end, i, 0);
        if end {
            ld.global.f32(l, [at - 4]);
        }
        add.u32(j, i, 1);
        setp.ne.u32(end, j, n);
        if end {
            ld.global.f32(r, [at + 4]);
        }
        sub.rn.f32(l, l, v);
        mul.rn.f32(l, l, 0.25);
        sub.rn.f32(r, r, v);
        mul.rn.f32(r, r, 0.25);
        add.rn.f32(v, v, l);
        add.rn.f32(v, v, r);
        mad.wide.u32(at, i, 4, to);
        st.global.f32([at], v);
        label(wrote);
        grid.sync();
        mov.u64(at, from);
        mov.u64(from, to);
        mov.u64(to, at);
        sub.u32(steps, steps, 1);
        setp.ne.u32(more, steps, 0);
        if more {
            bra(step);
        }

        label(done);
        if !outside {
            mad.wide.u32(at, i, 4, x);
            st.global.f32([at], v);
        }
    }
}
