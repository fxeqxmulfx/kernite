//! Kernels that need CPU features past x86-64's own, three, two, one and none, whose `# Safety` says which, after the
//! memory of the module's that a kernel names, and then, where an instruction faults but at a multiple of its bytes,
//! what the memory it reaches at an address kernite does not check must be a multiple of. A generic kernel's says
//! those of every instance, each once, in the order of their names; a grid's kernel's launcher's, those of the kernel;
//! and the `# Safety` that a kernel's docs have is followed by them, with no second heading.

#[kernite_macros::kernels]
pub mod kernels {
    /// A word of the module's memory that a kernel names.
    pub static WORD: global<u64>;

    /// How many bits of `x` are set, lead and trail, summed.
    pub unsafe extern "sysv64" fn bits(x: u64) -> u64 {
        let sum: gpr;
        let count: gpr;
        popcnt(sum, x);
        lzcnt(count, x);
        add(sum, count);
        tzcnt(count, x);
        add(sum, count);
        ret(sum);
    }

    /// `y += a * x`, eight floats at once.
    pub unsafe extern "sysv64" fn axpy(y: *mut f32, a: *const f32, x: *const f32) {
        let scale: ymm;
        let sum: ymm;
        vbroadcastss(scale, [a]);
        vmovups(sum, [y]);
        vfmadd231ps(sum, scale, [x]);
        vmovups([y], sum);
    }

    /// How many bits of the integer at `x` are set.
    ///
    /// # Safety
    ///
    /// `x` points at an integer.
    pub unsafe extern "sysv64" fn counted(x: *const u64) -> u64 {
        let n: gpr;
        mov(n, [x]);
        popcnt(n, n);
        ret(n);
    }

    /// How many bits of `x` are set.
    pub unsafe extern "sysv64" fn ones(x: u64) -> u64 {
        popcnt(x, x);
        ret(x);
    }

    /// How many bits of `WORD` are set.
    pub unsafe extern "sysv64" fn word_bits() -> u64 {
        let n: gpr;
        mov(n, [WORD]);
        popcnt(n, n);
        ret(n);
    }

    /// `x` and one.
    pub unsafe extern "sysv64" fn next(x: u64) -> u64 {
        add(x, 1);
        ret(x);
    }

    /// How many zeros lead `x`, or how many of its bits are set.
    #[instances(1, 2)]
    pub unsafe extern "sysv64" fn pick<const N: u64>(x: u64) -> u64 {
        if N == 1 {
            lzcnt(x, x);
        } else {
            popcnt(x, x);
        }
        ret(x);
    }

    /// How many bits of `x` are set, or how many zeros lead it, when `N` is 2.
    #[instances(1, 2, 3)]
    pub unsafe extern "sysv64" fn count<const N: u64>(x: u64) -> u64 {
        if N == 2 {
            lzcnt(x, x);
        } else {
            popcnt(x, x);
        }
        ret(x);
    }

    /// The low half of the pair at `p`, 16 bytes at a multiple of 16, read in one atomic step.
    pub unsafe extern "sysv64" fn pair(p: *mut u64) -> u64 {
        let (high, low): (gpr, gpr);
        zero(high);
        zero(low);
        lock.cmpxchg16b([p], high, low, high, low);
        ret(low);
    }

    /// Eight floats of `p`, 32 bytes at once, to `out`.
    pub unsafe extern "sysv64" fn loaded(p: *const f32, out: *mut f32) {
        let v: ymm;
        vmovaps(v, [p]);
        vmovups([out], v);
    }

    /// The pair at `q` set to `p`'s two words where it holds the two after them, and, at `i`, two words of `p` more.
    pub unsafe extern "sysv64" fn swaps(p: *const u64, q: *mut u64, i: usize) {
        let (v, w): (xmm, xmm);
        vmovdqa(v, [p]);
        vmovaps(w, [i * 8 + p]);
        vmovdqa(v, [p + 32]);
        vpaddq(v, v, w);
        let (a, b, c, d): (gpr, gpr, gpr, gpr);
        mov(a, [p + 16]);
        mov(b, [p + 24]);
        mov(c, a);
        mov(d, b);
        lock.cmpxchg16b([q], b, a, d, c);
        vmovntdq([q + 32], v);
    }

    /// What `p` holds, 16 bytes and then 32, as `N` says, through a copy of it.
    #[instances(16, 32)]
    pub unsafe extern "sysv64" fn widths<const N: u64>(p: *const f32, out: *mut f32) {
        let q: gpr;
        mov(q, p);
        if N == 16 {
            let v: xmm;
            vmovaps(v, [p]);
            vmovaps(v, [q]);
            vmovups([out], v);
        } else {
            let v: ymm;
            vmovaps(v, [p]);
            vmovups([out], v);
        }
    }

    /// Calls `loaded`.
    pub unsafe extern "sysv64" fn calling(p: *const f32, out: *mut f32) {
        call(loaded, (p, out));
    }

    /// Four floats of memory kernite checks, aligned: a slice, a static and the stack.
    pub unsafe extern "sysv64" fn kept(xs: &[Four]) {
        let v: xmm;
        let slot: local<[f32; 4], 16>;
        vmovaps(v, [xs]);
        vmovaps([slot], v);
        vmovaps(v, [slot]);
        vmovaps([FOUR], v);
    }

    /// Four floats.
    #[repr(C, align(16))]
    pub struct Four(pub [f32; 4]);

    /// Four floats of the module's memory that a kernel names.
    pub static FOUR: global<[f32; 4], 16>;

    /// How many bits are set of the word at `x`, once every thread of the grid is there.
    #[cooperative]
    pub unsafe extern "sysv64" fn together(x: *mut u64) {
        grid.sync();
        let v: xmm;
        vmovdqa(v, [x]);
        let g: gpr;
        mov(g, [x]);
        popcnt(g, g);
        mov([x], g);
    }
}
