/// A GPU kernel that hands jobs to the CPU and waits for each answer while it runs, as an engine's decode hands over
/// the work of a layer that its GPU does not hold: `answer_asks`, in `main.rs`, answers them. In a module of its own,
/// as `ld.acquire.sys` and `st.release.sys` need `sm_70`, and `gpu`'s kernels load on older GPUs.
#[kernite_macros::kernels]
mod hand_off {
    /// `jobs` jobs, `i` from 1, one at a time, each for the dots of `rows` rows of a matrix, from row `5 i mod span`
    /// on, with `x`, whose float `k` of `width` is `((31 i + k) mod 1024) / 1024`. For each, the kernel writes that row
    /// to `job[1]` and `x` from `job[2]` on, then `i` to `job[0]` by `st.release.sys`, which the host waits for. Then
    /// it looks at `ack` by `ld.acquire.sys`, with a `nanosleep` between, until it holds `i`, which the host stores
    /// once `dots` holds the job's `rows` dots, and writes their sum, added in their order, to `sums[i - 1]`. Where
    /// `ack` does not hold `i` after `looks` looks, it writes `i` to `gave_up` and ends. `rows`, `width`, `jobs` and
    /// `span` are each 1 or more.
    ///
    /// An `unsafe fn`: it stores and loads more than plainly, and the host reads and writes its memory while it runs.
    #[reqntid(1)]
    pub unsafe extern "ptx-kernel" fn ask(
        job: *mut u32,
        ack: *const u32,
        dots: *const f32,
        sums: *mut f32,
        gave_up: *mut u32,
        jobs: u32,
        width: u32,
        rows: u32,
        span: u32,
        looks: u64,
    ) {
        let (i, k, n): (u32, u32, u32);
        let (at, left): (u64, u64);
        let (v, sum): (f32, f32);
        let yes: pred;
        mov.u32(i, 1);

        label(next);
        note("x, then the first row, then the job's number, which releases both to the host");
        mov.u32(k, 0);
        label(fill);
        mad.lo.u32(n, i, 31, k);
        and.b32(n, n, 1023);
        cvt.rn.f32.u32(v, n);
        mul.rn.f32(v, v, 0.0009765625);
        mad.wide.u32(at, k, 4, job);
        st.global.f32([at + 8], v);
        add.u32(k, k, 1);
        setp.lt.u32(yes, k, width);
        if yes {
            bra(fill);
        }
        mul.lo.u32(n, i, 5);
        rem.u32(n, n, span);
        st.global.u32([job + 4], n);
        st.release.sys.global.u32([job], i);

        note("the ack, which the host stores once the dots are written");
        mov.u64(left, looks);
        label(look);
        ld.acquire.sys.global.u32(n, [ack]);
        setp.eq.u32(yes, n, i);
        if yes {
            bra(answered);
        }
        sub.u64(left, left, 1);
        setp.eq.u64(yes, left, 0);
        if yes {
            bra(late);
        }
        nanosleep.u32(200);
        bra(look);

        label(answered);
        mov.f32(sum, 0.0);
        mov.u32(k, 0);
        label(each);
        mad.wide.u32(at, k, 4, dots);
        ld.global.f32(v, [at]);
        add.rn.f32(sum, sum, v);
        add.u32(k, k, 1);
        setp.lt.u32(yes, k, rows);
        if yes {
            bra(each);
        }
        sub.u32(n, i, 1);
        mad.wide.u32(at, n, 4, sums);
        st.global.f32([at], sum);
        add.u32(i, i, 1);
        setp.le.u32(yes, i, jobs);
        if yes {
            bra(next);
        }
        ret();

        label(late);
        st.release.sys.global.u32([gave_up], i);
    }
}
