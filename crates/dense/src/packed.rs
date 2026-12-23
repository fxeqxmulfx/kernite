//! The products of a prompt's tokens and a matrix that are packed for them: `pack_rows` packs the BF16 rows, once;
//! `pack_tokens` the f32 tokens, before their product; and `gemm` multiplies them. On an RTX 5070 Ti, `pack_tokens` and
//! `gemm` took 0.54 to 0.69 of the time that [`gemm_shared`](crate::kernels::Kernels::gemm_shared) took of the same
//! shape, and came nearer the exact products.
//!
//! Each row and token is packed as FP16, times the power of two that takes its greatest magnitude to 8 or more and
//! below 16, so that no sum of 192 products is past what FP16 holds; and `scales` keeps what undoes it. A BF16 value
//! that it takes to `2^-17` or more is exact, and an f32 one that it takes to `2^-14` or more is rounded to 11 bits. A
//! token's products are the same bit for bit whatever tokens are beside it, and wherever it is among them.
//!
//! Packed, 128 rows, or tokens, are a panel, of `rounds` rounds of 192 values each: `cols.div_ceil(192)` of them, 1 at
//! least, zeros past the columns, and past the last row. A panel takes 48 KB a round, `12288 rounds` words, and 128
//! scales.
//!
//! The PTX is of `sm_90`, as bulk copies need, so the kernels run on Hopper and the GPUs after it. Built with the
//! crate's feature `sm_80`, `gemm` fills its stages by `cp.async`, for Ampere and the GPUs after it: the same bits, in
//! 1.16 times as long on an RTX 5070 Ti.

/// What fills the stages of `gemm`.
#[cfg(not(feature = "sm_80"))]
#[kernite_macros::consts]
mod stages {
    /// Whether bulk copies do, which need `sm_90`, or `cp.async`.
    pub const BULK: bool = true;
}

/// What fills the stages of `gemm`.
#[cfg(feature = "sm_80")]
#[kernite_macros::consts]
mod stages {
    /// Whether bulk copies do, which need `sm_90`, or `cp.async`.
    pub const BULK: bool = false;
}

/// The kernels, as functions that launch them, and their module of PTX, which [`Kernels::load`](kernels::Kernels::load)
/// loads on a GPU.
#[kernite_macros::kernels(consts = crate::packed::stages)]
pub mod kernels {
    /// Packs row `row` of the `many` rows of `from`, of `runs` runs of 8 values, f32 where `F32` and else BF16, as row
    /// `ctaid.x` of `W` of group `ctaid.y` of panel `ctaid.z`, by a block of 2 threads along y. A step of 16 values of
    /// a panel, 4 KB, has the groups one after another, of each its rows' first 8 values and then their last 8: so the
    /// 32 rows of 16 bytes that a warp's `ldmatrix` reads, for fragments of 16 values, are side by side, in no bank
    /// twice.
    fn pack<const F32: bool, const W: u32>(
        from: u64,
        packed: u64,
        scales: u64,
        row: u32,
        runs: u32,
        rounds: u32,
        many: u32,
    ) {
        let greatest: shared<[u32; 1]>;
        let (i, j, panel, t, half, size): (u32, u32, u32, u32, u32, u32);
        let (pair, pairs, q, e, most, bits): (u32, u32, u32, u32, u32, u32);
        let past: pred;
        let to: u64;
        let v: [f32; 8];
        mov.u32(i, ctaid.x);
        mov.u32(j, ctaid.y);
        setp.ge.u32(past, i, W);
        if past {
            ret();
        }
        setp.ge.u32(past, j, 128 / W);
        if past {
            ret();
        }
        mov.u32(panel, ctaid.z);
        mov.u32(t, tid.x);
        mov.u32(half, tid.y);
        mov.u32(size, ntid.x);
        mul.lo.u32(pairs, rounds, 12);
        // The greatest magnitude of the row, as its bits, of the thread's runs and then of the block's.
        mov.u32(most, 0);
        mov.u32(pair, t);
        label(measuring);
        setp.ge.u32(past, pair, pairs);
        if past {
            bra(measured);
        }
        mad.lo.u32(q, pair, 2, half);
        read_run::<F32>(v, from, row, q, runs, many);
        for k in 0..8 {
            mov.b32(bits, v[k]);
            and.b32(bits, bits, 0x7fff_ffff);
            max.u32(most, most, bits);
        }
        add.u32(pair, pair, size);
        bra(measuring);
        label(measured);
        let first: pred;
        setp.lt.u32(first, t, 1);
        setp.ge.u32(past, half, 1);
        if past {
            bra(cleared);
        }
        if first {
            st.shared.u32([greatest], 0);
        }
        label(cleared);
        bar.sync(0);
        red.shared.max.u32([greatest], most);
        bar.sync(0);
        ld.shared.u32(most, [greatest]);
        // The power of two that takes it to 8 or more and below 16, and its inverse; of one below 2^-107, as 0 is,
        // 2^110.
        let (scale, inverse): (f32, f32);
        shr.u32(most, most, 23);
        max.u32(most, most, 20);
        sub.u32(bits, 257, most);
        shl.b32(bits, bits, 23);
        mov.b32(scale, bits);
        sub.u32(bits, most, 3);
        shl.b32(bits, bits, 23);
        mov.b32(inverse, bits);
        mad.lo.u32(e, panel, 128 / W, j);
        mad.lo.u32(e, e, W, i);
        mad.wide.u32(to, e, 4, scales);
        setp.ge.u32(past, half, 1);
        if past {
            bra(kept);
        }
        if first {
            st.global.f32([to], inverse);
        }
        label(kept);
        let h: [f16x2; 4];
        setp.ge.u32(past, half, 2);
        if past {
            bra(written);
        }
        mov.u32(pair, t);
        label(writing);
        setp.ge.u32(past, pair, pairs);
        if past {
            bra(written);
        }
        mad.lo.u32(q, pair, 2, half);
        read_run::<F32>(v, from, row, q, runs, many);
        for k in 0..4 {
            mul.rn.f32(v[2 * k], v[2 * k], scale);
            mul.rn.f32(v[2 * k + 1], v[2 * k + 1], scale);
            cvt.rn.f16x2.f32(h[k], v[2 * k + 1], v[2 * k]);
        }
        mad.lo.u32(e, panel, pairs, pair);
        mad.lo.u32(e, e, 128 / W, j);
        mad.lo.u32(e, e, 2, half);
        mad.lo.u32(e, e, W, i);
        mad.wide.u32(to, e, 16, packed);
        st.global.v4.b32([to], (h[0], h[1], h[2], h[3]));
        add.u32(pair, pair, size);
        bra(writing);
        label(written);
    }

    /// The 8 values of run `q` of row `row` of `from`, into `v`: 0 past its `runs`, and past the `many` rows.
    fn read_run<const F32: bool>(v: [f32; 8], from: u64, row: u32, q: u32, runs: u32, many: u32) {
        let e: u32;
        let past: pred;
        let at: u64;
        for k in 0..8 {
            mov.f32(v[k], 0.0);
        }
        setp.ge.u32(past, row, many);
        if past {
            bra(read);
        }
        setp.ge.u32(past, q, runs);
        if past {
            bra(read);
        }
        mad.lo.u32(e, row, runs, q);
        if F32 {
            mad.wide.u32(at, e, 32, from);
            ld.global.nc.v4.f32((v[0], v[1], v[2], v[3]), [at]);
            ld.global.nc.v4.f32((v[4], v[5], v[6], v[7]), [at + 16]);
        } else {
            let b: [u32; 4];
            let (low, high): (bf16, bf16);
            mad.wide.u32(at, e, 16, from);
            ld.global.nc.v4.u32((b[0], b[1], b[2], b[3]), [at]);
            for k in 0..4 {
                mov.b32((low, high), b[k]);
                cvt.f32.bf16(v[2 * k], low);
                cvt.f32.bf16(v[2 * k + 1], high);
            }
        }
        label(read);
    }

    /// Packs `rows` rows of `runs` runs of 8 BF16 values, `w[r][c]`, two a word, into `packed` and `scales`, by a grid
    /// of `[8, 16, rows.div_ceil(128)]` blocks of `[n, 2, 1]` threads, of which those past the `12 rounds`th along x
    /// have nothing to pack.
    pub extern "ptx-kernel" fn pack_rows(
        w: *const u32,
        packed: *mut u32,
        scales: *mut f32,
        runs: u32,
        rounds: u32,
        rows: u32,
    ) {
        // Row `i = 2 c + k` of group `j = 2 (4 z + p) + h` is row `4 c + 2 h + k + 16 z + 32 (ctaid.z + p nctaid.z)`:
        // so a thread of `gemm` has 4 rows of a token side by side, and its tiles a whole grid apart.
        let (i, j, n, e, row): (u32, u32, u32, u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(j, ctaid.y);
        mov.u32(row, ctaid.z);
        mov.u32(n, nctaid.z);
        shl.b32(n, n, 4);
        shl.b32(row, row, 5);
        and.b32(e, j, 6);
        mad.lo.u32(row, e, n, row);
        and.b32(e, j, 9);
        mad.lo.u32(row, e, 2, row);
        and.b32(e, i, 6);
        mad.lo.u32(row, e, 2, row);
        and.b32(e, i, 1);
        add.u32(row, row, e);
        pack::<false, 8>(w, packed, scales, row, runs, rounds, rows);
    }

    /// Packs `tokens` tokens of `runs` runs of 8 floats, `x[t][c]`, into `packed` and `scales`, by a grid of
    /// `[16, 8, tokens.div_ceil(128)]` blocks of `[n, 2, 1]` threads, as [`pack_rows`] packs rows: 2048 of 2304, by 144
    /// threads along x, in 18 us.
    pub extern "ptx-kernel" fn pack_tokens(
        x: *const f32,
        packed: *mut u32,
        scales: *mut f32,
        runs: u32,
        rounds: u32,
        tokens: u32,
    ) {
        // Row `i = 8 h + g` of group `j = 4 e + z` is token `g + 8 z + 32 (ctaid.z + (2 e + h) nctaid.z)`, for the
        // same.
        let (i, j, n, e, token): (u32, u32, u32, u32, u32);
        mov.u32(i, ctaid.x);
        mov.u32(j, ctaid.y);
        mov.u32(token, ctaid.z);
        mov.u32(n, nctaid.z);
        shl.b32(n, n, 2);
        shl.b32(token, token, 5);
        and.b32(e, i, 8);
        mad.lo.u32(token, e, n, token);
        shl.b32(n, n, 2);
        and.b32(e, j, 4);
        mad.lo.u32(token, e, n, token);
        and.b32(e, j, 3);
        mad.lo.u32(token, e, 8, token);
        and.b32(e, i, 7);
        add.u32(token, token, e);
        pack::<true, 16>(x, packed, scales, token, runs, rounds, tokens);
    }

    /// Adds the two sums that `t` holds as f16 to `a` and `b`.
    fn add_halves(t: f16x2, a: f32, b: f32) {
        let (low, high): (f16, f16);
        let (l, h): (f32, f32);
        mov.b32((low, high), t);
        cvt.f32.f16(l, low);
        cvt.f32.f16(h, high);
        add.rn.f32(a, a, l);
        add.rn.f32(b, b, h);
    }

    /// Copies quarter `S` of the round at `from`, 3 steps of the tokens' panel and of the rows', 12 KB each, to the
    /// stage at `to`, the rows' past the tokens': by the first thread of the block, whose copies complete at the
    /// mbarrier at `bar`, or by each of its 256, 96 bytes a thread, which it waits for.
    fn copy<const S: usize>(first: pred, from: [u64; 2], to: u32, bar: u32) {
        if BULK {
            if first {
                mbarrier.arrive.expect_tx.shared__cta.b64(_, [bar], 24576);
            }
            for a in 0..2 {
                if first {
                    cp.r#async.bulk.shared__cta.global.mbarrier__complete_tx__bytes(
                        [to + 12288 * a as u32],
                        [from[a] + 12288 * S as u32],
                        12288,
                        [bar],
                    );
                }
            }
        } else {
            let (c, g, z, k, e): (u32, u32, u32, u32, u32);
            let past: pred;
            let at: u64;
            mov.u32(c, tid.x);
            mov.u32(g, tid.y);
            mov.u32(z, tid.z);
            setp.ge.u32(past, c, 4);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, g, 32);
            if past {
                bra(copied);
            }
            setp.ge.u32(past, z, 2);
            if past {
                bra(copied);
            }
            mad.lo.u32(k, g, 4, c);
            mad.lo.u32(k, z, 128, k);
            mad.lo.u32(e, k, 16, to);
            for a in 0..2 {
                mad.wide.u32(at, k, 16, from[a]);
                for j in 0..3 {
                    let (to_j, from_j) = ((12288 * a + 4096 * j) as u32, (12288 * S + 4096 * j) as u32);
                    cp.r#async.ca.shared.global([e + to_j], [at + from_j], 16);
                }
            }
            label(copied);
            cp.r#async.commit_group();
        }
    }

    /// The block's threads are done with what they read of a stage, and with the copies to the other where they made
    /// them.
    fn wait() {
        if BULK {
            fence.proxy.r#async.shared__cta();
        } else {
            cp.r#async.wait_all();
        }
        bar.sync(0);
    }

    /// Waits for the bulk copies of quarter `S` of a round, of parity `S / 2` of the mbarrier at `bar`, and adds its
    /// products to the sums `t`, of the tokens at `ax` and the rows at `aw`. At one step in 12, which hangs on a tile's
    /// rows alone, for a token's sums to be the same of any batch, its sums go to `acc`: 192 products of 256 at most
    /// are within what FP16 holds.
    fn multiply<const S: usize>(bar: u32, ax: u32, aw: u32, t: [f16x2; 32], acc: [f32; 64]) {
        if BULK {
            let done: pred;
            label(copying);
            mbarrier.try_wait.parity.shared__cta.b64(done, [bar], (S / 2) as u32);
            if !done {
                bra(copying);
            }
        }
        let (xf, wf): ([f16x2; 8], [f16x2; 4]);
        for j in 0..3 {
            for n in 0..2 {
                let (f, a) = (4 * n, (2048 * n + 4096 * j) as u32);
                ldmatrix.sync.aligned.m8n8.x4.shared.b16((xf[f], xf[f + 1], xf[f + 2], xf[f + 3]), [ax + a]);
            }
            for p in 0..4 {
                ldmatrix
                    .sync
                    .aligned
                    .m8n8
                    .x4
                    .shared
                    .b16((wf[0], wf[1], wf[2], wf[3]), [aw + (512 * p + 4096 * j) as u32]);
                for n in 0..2 {
                    for h in 0..2 {
                        let v = 4 * p + 2 * n + h;
                        let (k, f) = (2 * v, 4 * n);
                        if (3 * S + j + 2 * p + h) % 12 == 0 {
                            for i in 0..2 {
                                add_halves(t[k + i], acc[2 * (k + i)], acc[2 * (k + i) + 1]);
                                mov.b32(t[k + i], 0);
                            }
                        }
                        mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16(
                            (t[k], t[k + 1]),
                            (xf[f], xf[f + 1], xf[f + 2], xf[f + 3]),
                            (wf[2 * h], wf[2 * h + 1]),
                            (t[k], t[k + 1]),
                        );
                    }
                }
            }
        }
    }

    /// Quarters `S` and `S + 1` of a round, each from its stage, and then the copies to it of the quarter two after, of
    /// the round at `from`: once each thread has waited for the block to be done with the stage, [`wait`].
    fn turn<const S: usize>(
        first: pred,
        from: [u64; 2],
        stage: [u32; 2],
        bar: [u32; 2],
        ax: [u32; 2],
        aw: [u32; 2],
        t: [f16x2; 32],
        acc: [f32; 64],
    ) {
        for s in 0..2 {
            multiply::<{ S + s }>(bar[s], ax[s], aw[s], t, acc);
            wait();
            copy::<{ (S + s + 2) % 4 }>(first, from, stage[s], bar[s]);
        }
    }

    /// `y[t][r]`, the product of token t of `x` and row r of `w`, for each token below `tokens` and row below
    /// `4 quads`, of what [`pack_tokens`] and [`pack_rows`] packed of `rounds` rounds: by a grid of
    /// `[rows.div_ceil(128), tokens.div_ceil(128), 1]` blocks of `[4, 32, 2]` threads, of the launch's 24576 bytes of
    /// shared memory at least.
    ///
    /// A block has a panel of each, and two stages of a quarter round, 3 steps of 16 values: the block multiplies one
    /// while the copies of the next fill the other. A warp has 32 tokens and 64 rows, of which its tensor core
    /// adds FP16 products to FP16 sums, and each tile's sums go to f32 ones every 12 steps. On an RTX 5070 Ti, with
    /// `pack_tokens` before each, 6656 rows of 2304 of 2048 tokens took 398 us, 158 TFLOPS, where [`gemm_shared`] took
    /// 737, and of 512 tokens 106 where it took 195; the error is a third of its, whose tokens are rounded to BF16.
    ///
    /// [`gemm_shared`]: crate::kernels::Kernels::gemm_shared
    #[reqntid(4, 32, 2)]
    #[minnctapersm(2)]
    pub extern "ptx-kernel" fn gemm(
        w: *const u32,
        w_scales: *const f32,
        x: *const u32,
        x_scales: *const f32,
        y: *mut f32,
        rounds: u32,
        quads: u32,
        tokens: u32,
    ) {
        let near: shared<[u32; 6144], 16>;
        let far: shared<[u32], 16>;
        let (c, g, z, bx, by, e, k, r): (u32, u32, u32, u32, u32, u32, u32, u32);
        let (first, past): (pred, pred);
        mov.u32(c, tid.x);
        mov.u32(g, tid.y);
        mov.u32(z, tid.z);
        mov.u32(bx, ctaid.x);
        mov.u32(by, ctaid.y);
        // Each stage and its mbarrier, and where the thread's fragments are in it: of the tokens, and of the rows.
        let (stage, bar, ax, aw): ([u32; 2], [u32; 2], [u32; 2], [u32; 2]);
        mov.u32(stage[0], near);
        mov.u32(stage[1], far);
        mad.lo.u32(k, g, 4, c);
        mad.lo.u32(e, z, 128, k);
        setp.lt.u32(first, e, 1);
        if BULK {
            let bars: shared<[u64; 2], 8>;
            for s in 0..2 {
                mov.u32(bar[s], bars);
                add.u32(bar[s], bar[s], 8 * s as u32);
                if first {
                    mbarrier.init.shared__cta.b64([bar[s]], 1);
                }
            }
            wait();
        } else {
            for s in 0..2 {
                mov.u32(bar[s], 0);
            }
        }
        setp.ge.u32(past, 0, rounds);
        if past {
            ret();
        }
        and.b32(e, g, 7);
        mad.lo.u32(e, e, 4, c);
        mad.lo.u32(e, z, 128, e);
        for s in 0..2 {
            mad.lo.u32(aw[s], e, 16, stage[s]);
            add.u32(aw[s], aw[s], 12288);
            mad.lo.u32(ax[s], k, 16, stage[s]);
        }
        // Where the round is in the panels of the block, of tokens and of rows, 48 KB a round of each.
        let from: [u64; 2];
        let start: [u32; 2];
        mul.lo.u32(start[0], by, rounds);
        mul.lo.u32(start[1], bx, rounds);
        mad.wide.u32(from[0], start[0], 49152, x);
        mad.wide.u32(from[1], start[1], 49152, w);
        let (t, acc): ([f16x2; 32], [f32; 64]);
        for i in 0..32 {
            mov.b32(t[i], 0);
        }
        for i in 0..64 {
            mov.f32(acc[i], 0.0);
        }
        copy::<0>(first, from, stage[0], bar[0]);
        if !BULK {
            wait();
        }
        copy::<1>(first, from, stage[1], bar[1]);
        turn::<0>(first, from, stage, bar, ax, aw, t, acc);
        // Round r, as quarters 2 and 3 of the one before are on their way.
        mov.u32(r, 1);
        label(each_round);
        setp.ge.u32(past, r, rounds);
        if past {
            bra(last);
        }
        add.u32(e, start[0], r);
        mad.wide.u32(from[0], e, 49152, x);
        add.u32(e, start[1], r);
        mad.wide.u32(from[1], e, 49152, w);
        turn::<2>(first, from, stage, bar, ax, aw, t, acc);
        turn::<0>(first, from, stage, bar, ax, aw, t, acc);
        add.u32(r, r, 1);
        bra(each_round);
        label(last);
        multiply::<2>(bar[0], ax[0], aw[0], t, acc);
        if !BULK {
            wait();
        }
        multiply::<3>(bar[1], ax[1], aw[1], t, acc);
        for i in 0..32 {
            add_halves(t[i], acc[2 * i], acc[2 * i + 1]);
        }
        // What undoes the scales of the thread's 4 rows of each of 4 tiles, and of its 4 tokens; and `out[4 (p + 4 n)]`
        // on, the products of the rows of tile p and token n.
        let (us, vs, out): ([f32; 16], [f32; 4], [f32; 64]);
        let at: u64;
        and.b32(k, g, 24);
        add.u32(k, k, g);
        mad.lo.u32(e, by, 128, k);
        mad.wide.u32(at, e, 4, x_scales);
        for n in 0..4 {
            ld.global.nc.f32(vs[n], [at + (256 * (n / 2) + 32 * (n % 2)) as u32]);
        }
        mad.lo.u32(e, bx, 2, z);
        mad.lo.u32(e, e, 32, c);
        mad.wide.u32(at, e, 8, w_scales);
        for i in 0..8 {
            ld.global.nc.v2.f32((us[2 * i], us[2 * i + 1]), [at + 32 * i as u32]);
        }
        for p in 0..4 {
            for n in 0..4 {
                for h in 0..2 {
                    for i in 0..2 {
                        let o = 16 * n + 4 * p + 2 * h + i;
                        mul.rn.f32(out[o], acc[4 * (4 * p + 2 * (n / 2) + h) + 2 * (n % 2) + i], us[4 * p + 2 * h + i]);
                        mul.rn.f32(out[o], out[o], vs[n]);
                    }
                }
            }
        }
        // The tiles of each token, a grid's width apart: each round writes the first, and moves the others down.
        let (col, start_col, wx, wy, nr, mr, token): (u32, u32, u32, u32, u32, u32, u32);
        mov.u32(wx, nctaid.x);
        shl.b32(wx, wx, 3);
        mad.lo.u32(start_col, bx, 2, z);
        mad.lo.u32(start_col, start_col, 4, c);
        mov.u32(wy, nctaid.y);
        shl.b32(wy, wy, 5);
        mad.lo.u32(token, by, 32, g);
        mov.u32(nr, 0);
        // None stores but the lanes of a block of `[4][32][2]`.
        setp.ge.u32(past, c, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, g, 32);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, z, 2);
        if past {
            bra(stored);
        }
        label(each_token);
        setp.ge.u32(past, nr, 4);
        if past {
            bra(stored);
        }
        setp.ge.u32(past, token, tokens);
        if past {
            bra(stored);
        }
        mov.u32(col, start_col);
        mov.u32(mr, 0);
        label(each_quad);
        setp.ge.u32(past, mr, 4);
        if past {
            bra(quads_stored);
        }
        setp.ge.u32(past, col, quads);
        if past {
            bra(quads_stored);
        }
        mad.lo.u32(e, token, quads, col);
        mad.wide.u32(at, e, 16, y);
        st.global.v4.f32([at], (out[0], out[1], out[2], out[3]));
        for i in 0..12 {
            mov.f32(out[i], out[i + 4]);
        }
        add.u32(col, col, wx);
        add.u32(mr, mr, 1);
        bra(each_quad);
        label(quads_stored);
        for i in 0..48 {
            mov.f32(out[i], out[i + 16]);
        }
        add.u32(token, token, wy);
        add.u32(nr, nr, 1);
        bra(each_token);
        label(stored);
    }
}
