/// The GPU kernels, for NVIDIA GPUs: a thread each element.
#[kernite_macros::kernels]
mod gpu {
    /// `y[i] = a * x[i] + y[i]` for each `i < n`, rounded once.
    pub extern "ptx-kernel" fn saxpy(a: f32, x: *const f32, y: *mut f32, n: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 4, x);
        mad.wide.u32(at_y, i, 4, y);
        let (xi, yi): (f32, f32);
        ld.global.f32(xi, [at_x]);
        ld.global.f32(yi, [at_y]);
        fma.rn.f32(yi, a, xi, yi);
        st.global.f32([at_y], yi);
    }

    /// `y[i] = a * x[i]` for each `i < 4 * quads`, rounded once: a thread for each four floats, which it loads and
    /// stores at once, `ld.global.v4.f32`. So `x` and `y` are each at a multiple of 16 bytes, which a launch checks
    /// before the kernel runs, as it checks that they have the `4 * quads` floats.
    pub extern "ptx-kernel" fn scale4(a: f32, x: *const f32, y: *mut f32, quads: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, quads);
        if past {
            ret();
        }
        let (at_x, at_y): (u64, u64);
        mad.wide.u32(at_x, i, 16, x);
        mad.wide.u32(at_y, i, 16, y);
        let v: [f32; 4];
        ld.global.v4.f32((v[0], v[1], v[2], v[3]), [at_x]);
        for j in 0..4 {
            mul.rn.f32(v[j], v[j], a);
        }
        st.global.v4.f32([at_y], (v[0], v[1], v[2], v[3]));
    }

    /// `sums[b]`, the sum of the `N` floats of `x` from `N b`: a block of `N` threads each,
    /// adding in a tree in the shared memory it declares, half as many threads each level.
    /// `N` is a power of two, compiled for 256 and for 1024, as many threads as a block has.
    ///
    /// An `unsafe fn`: its tree is in shared memory, and its threads wait for each other at a barrier.
    #[instances(256, 1024)]
    pub unsafe extern "ptx-kernel" fn block_sums<const N: u32>(x: *const f32, sums: *mut f32) {
        let tile: shared<[f32; N], 16>;
        let (t, b, i, mine): (u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(b, ctaid.x);
        mad.lo.u32(i, b, N, t);
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (v, w): (f32, f32);
        ld.global.f32(v, [at]);
        mov.u32(mine, tile);
        mad.lo.u32(mine, t, 4, mine);
        st.shared.f32([mine], v);
        let lower: pred;
        for half in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
            if half < N {
                bar.sync(0);
                setp.lt.u32(lower, t, half);
                if lower {
                    ld.shared.f32(w, [mine + 4 * half]);
                    add.rn.f32(v, v, w);
                    st.shared.f32([mine], v);
                }
            }
        }
        setp.eq.u32(lower, t, 0);
        if lower {
            mad.wide.u32(at, b, 4, sums);
            st.global.f32([at], v);
        }
    }

    /// Each block's run of floats of `x`, a thread each, reversed in place through the shared
    /// memory the launch gives: 4 bytes a thread.
    ///
    /// An `unsafe fn`: shared memory is one its threads reach together, and they wait for each other at a barrier.
    pub unsafe extern "ptx-kernel" fn reverse_runs(x: *mut f32) {
        let run: shared<[f32]>;
        let (t, n, i, j, base): (u32, u32, u32, u32, u32);
        mov.u32(t, tid.x);
        mov.u32(n, ntid.x);
        global_index(i);
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let v: f32;
        ld.global.f32(v, [at]);
        mov.u32(base, run);
        mad.lo.u32(j, t, 4, base);
        st.shared.f32([j], v);
        bar.sync(0);
        sub.u32(j, n, t);
        sub.u32(j, j, 1);
        mad.lo.u32(j, j, 4, base);
        ld.shared.f32(v, [j]);
        st.global.f32([at], v);
    }

    /// `x[i] *= a` for each `i < n`, in `f16`, rounded once.
    pub extern "ptx-kernel" fn scale_f16(x: *mut f16, a: f16, n: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 2, x);
        let v: f16;
        ld.global.b16(v, [at]);
        mul.rn.f16(v, v, a);
        st.global.b16([at], v);
    }

    /// `g[i]`, the greatest common divisor of `a[i]` and `b[i]`, for each `i < n`, by `gcd`.
    ///
    /// An `unsafe fn`: it calls `gcd`, a function kernite does not follow.
    pub unsafe extern "ptx-kernel" fn gcds(a: *const u32, b: *const u32, g: *mut u32, n: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let (at_a, at_b, at_g): (u64, u64, u64);
        mad.wide.u32(at_a, i, 4, a);
        mad.wide.u32(at_b, i, 4, b);
        mad.wide.u32(at_g, i, 4, g);
        let (x, y, d): (u32, u32, u32);
        ld.global.u32(x, [at_a]);
        ld.global.u32(y, [at_b]);
        call(d, gcd, (x, y));
        st.global.u32([at_g], d);
    }

    /// The greatest common divisor of `a` and `b` by Euclid's algorithm, a call of itself a
    /// step: a `.func`, which the GPU calls, not a helper, inlined, since nothing could inline
    /// a call that recurses as deep as the values it is given.
    extern "ptx-func" fn gcd(a: u32, b: u32) -> u32 {
        let done: pred;
        setp.eq.u32(done, b, 0);
        if done {
            ret(a);
        }
        let (r, g): (u32, u32);
        rem.u32(r, a, b);
        call(g, gcd, (b, r));
        ret(g);
    }

    /// How many of the integers `histogram` has seen fall in each of 16 bins, by their top four
    /// bits: memory of the module's, kept on the GPU from one launch to the next.
    pub static COUNTS: global<[u32; 16]>;

    /// What `weigh` multiplies each float by, by its place in a run of four: in constant
    /// memory, which every thread reads and the host writes.
    pub static WEIGHTS: constant<[f32; 4]> = [1.0, 0.5, 0.25, 2.0];

    /// Adds each `x[i]`, `i < n`, to its bin of `COUNTS`, the one its top four bits say.
    ///
    /// An `unsafe fn`: `COUNTS` is memory of the module's, which every kernel and the host reach, and the threads
    /// add to a bin at once, atomically.
    pub unsafe extern "ptx-kernel" fn histogram(x: *const u32, n: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let bin: u32;
        ld.global.u32(bin, [at]);
        shr.u32(bin, bin, 28);
        mov.u64(at, COUNTS);
        mad.wide.u32(at, bin, 4, at);
        red.global.add.u32([at], 1);
    }

    /// `x[i] *= WEIGHTS[i % 4]` for each `i < n`, rounded once.
    ///
    /// An `unsafe fn`: `WEIGHTS` is memory of the module's, which every kernel and the host reach.
    pub unsafe extern "ptx-kernel" fn weigh(x: *mut f32, n: u32) {
        let i: u32;
        global_index(i);
        let past: pred;
        setp.ge.u32(past, i, n);
        if past {
            ret();
        }
        let at: u64;
        mad.wide.u32(at, i, 4, x);
        let (v, w): (f32, f32);
        ld.global.f32(v, [at]);
        let weight: u32;
        and.b32(weight, i, 3);
        let table: u32;
        mov.u32(table, WEIGHTS);
        mad.lo.u32(weight, weight, 4, table);
        ld.r#const.f32(w, [weight]);
        mul.rn.f32(v, v, w);
        st.global.f32([at], v);
    }

    /// The index of this thread among all of the grid's.
    fn global_index(i: u32) {
        let (block, size, thread): (u32, u32, u32);
        mov.u32(block, ctaid.x);
        mov.u32(size, ntid.x);
        mov.u32(thread, tid.x);
        mad.lo.u32(i, block, size, thread);
    }
}
