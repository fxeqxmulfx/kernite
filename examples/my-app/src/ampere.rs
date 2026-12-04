/// The kernels for the tensor cores of Ampere's GPUs and newer, `sm_80`, in a module of their
/// own: a module's `.target` is the newest any of its kernels needs, and `gpu`'s load on
/// older GPUs.
#[kernite_macros::kernels]
mod ampere {
    /// `c = a b` in `f32`, of `a`, rows of `k` halves, and `b`, `k` rows of `n`, given as its
    /// transpose `bt`, `n` rows of `k`: a warp a block, for 16 rows by 8 columns of `c`. It
    /// takes 16 of `k` at a time: `cp.async` copies them of the tile's rows of `a` and of `bt`
    /// from global memory to shared, with no register between; `ldmatrix` loads each thread's
    /// fragments of them; and `mma` multiplies them, adding to the tile in `f32`. `n` must be
    /// a multiple of 8, and `k` a positive multiple of 16.
    ///
    /// An `unsafe fn`: its tiles are in shared memory, its threads wait for each other at a barrier, and the threads
    /// of a warp load and multiply together.
    pub unsafe extern "ptx-kernel" fn matmul(a: *const f16, bt: *const f16, c: *mut f32, n: u32, k: u32) {
        let a_tile: shared<[f16; 256], 16>;
        let b_tile: shared<[f16; 128], 16>;
        let (lane, tiles, row, col, i, j): (u32, u32, u32, u32, u32, u32);
        mov.u32(lane, tid.x);
        note("the tile's first row and column");
        mov.u32(i, ctaid.x);
        shr.u32(tiles, n, 3);
        div.u32(row, i, tiles);
        rem.u32(col, i, tiles);
        shl.b32(row, row, 4);
        shl.b32(col, col, 3);

        note("what each thread copies: half a row, 8 halves, of `a`'s, and of `bt`'s if one of 16");
        let (half, at_a, at_b, to_a, to_b): (u32, u64, u64, u32, u32);
        and.b32(half, lane, 1);
        shl.b32(half, half, 3);
        shr.u32(i, lane, 1);
        add.u32(j, i, row);
        mad.lo.u32(j, j, k, half);
        mad.wide.u32(at_a, j, 2, a);
        add.u32(j, i, col);
        mad.lo.u32(j, j, k, half);
        mad.wide.u32(at_b, j, 2, bt);
        mov.u32(to_a, a_tile);
        mad.lo.u32(to_a, lane, 16, to_a);
        mov.u32(to_b, b_tile);
        mad.lo.u32(to_b, lane, 16, to_b);
        let copies_b: pred;
        setp.lt.u32(copies_b, lane, 16);

        note("the row each thread gives `ldmatrix`: of the four 8 by 8 of `a`'s, and the two of `bt`'s");
        let (from_a, from_b): (u32, u32);
        and.b32(i, lane, 15);
        shr.u32(j, lane, 4);
        mov.u32(from_a, a_tile);
        mad.lo.u32(from_a, i, 32, from_a);
        mad.lo.u32(from_a, j, 16, from_a);
        and.b32(i, lane, 7);
        shr.u32(j, lane, 3);
        and.b32(j, j, 1);
        mov.u32(from_b, b_tile);
        mad.lo.u32(from_b, i, 32, from_b);
        mad.lo.u32(from_b, j, 16, from_b);

        let (d0, d1, d2, d3): (f32, f32, f32, f32);
        mov.f32(d0, 0);
        mov.f32(d1, 0);
        mov.f32(d2, 0);
        mov.f32(d3, 0);
        let (a0, a1, a2, a3, b0, b1): (b32, b32, b32, b32, b32, b32);
        let more: pred;
        label(step);
        cp.r#async.cg.shared.global([to_a], [at_a], 16);
        if copies_b {
            cp.r#async.cg.shared.global([to_b], [at_b], 16);
        }
        cp.r#async.wait_all();
        bar.sync(0);
        ldmatrix.sync.aligned.m8n8.x4.shared.b16((a0, a1, a2, a3), [from_a]);
        ldmatrix.sync.aligned.m8n8.x2.shared.b16((b0, b1), [from_b]);
        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32(
            (d0, d1, d2, d3),
            (a0, a1, a2, a3),
            (b0, b1),
            (d0, d1, d2, d3),
        );
        note("before the next copies overwrite what the other threads load");
        bar.sync(0);
        add.u64(at_a, at_a, 32);
        add.u64(at_b, at_b, 32);
        sub.u32(k, k, 16);
        setp.ne.u32(more, k, 0);
        if more {
            bra(step);
        }

        note("each thread's two of row `lane / 4` from column `2 (lane % 4)`, and the two 8 rows below");
        shr.u32(i, lane, 2);
        add.u32(i, i, row);
        and.b32(j, lane, 3);
        shl.b32(j, j, 1);
        add.u32(j, j, col);
        mad.lo.u32(i, i, n, j);
        let at_c: u64;
        mad.wide.u32(at_c, i, 4, c);
        st.global.v2.f32([at_c], (d0, d1));
        mad.lo.u32(i, n, 8, i);
        mad.wide.u32(at_c, i, 4, c);
        st.global.v2.f32([at_c], (d2, d3));
    }
}
