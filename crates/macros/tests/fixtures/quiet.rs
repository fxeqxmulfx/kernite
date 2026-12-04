//! Kernels of each kind that compile, in private modules, where Rust says what is never used:
//! it builds them without a word.

/// Each x86 kernel, called as Rust calls it.
pub fn on_the_cpu(x: *mut u32) -> Result<u64, kernite_cpu::Error> {
    unsafe {
        cpu::together(kernite_cpu::Grid::new(1, 1), x)?;
        Ok(cpu::step(1) + cpu::tile::<2>(1) + cpu::COUNTS.read()[0] as u64)
    }
}

/// Each GPU kernel, launched as Rust launches it.
pub fn on_the_gpu(kernels: &gpu::Kernels, x: kernite_cuda::Ptr<f32>) -> Result<u32, kernite_cuda::Error> {
    unsafe {
        kernels.scale(kernite_cuda::Grid::new(1, 1), x, 2.0)?;
        kernels.tile::<2>(kernite_cuda::Grid::new(1, 1), x)?;
        kernels.together(kernite_cuda::Grid::new(1, 1), x)?;
        kernels.tuned(kernite_cuda::Grid::new(1, 64), x)?;
    }
    kernels.COUNTS()?.write(&[0; 4])?;
    let _: kernite_cuda::Global<'_, kernite_cuda::f16> = kernels.F16S()?;
    let _: kernite_cuda::Global<'_, kernite_cuda::bf16> = kernels.BF16S()?;
    kernels.together_blocks(32, 0)
}

#[kernite_macros::kernels]
mod cpu {
    /// Read by a kernel alone.
    const STEP: u64 = 3;

    /// Read by a static alone.
    const LEN: usize = 4;

    /// Read by `#[instances(..)]` alone.
    const TWO: u64 = 2;

    pub static COUNTS: global<[u32; LEN]>;

    pub unsafe extern "sysv64" fn step(x: u64) -> u64 {
        add(x, STEP);
        ret(x);
    }

    #[instances(1, TWO)]
    pub unsafe extern "sysv64" fn tile<const N: u64>(x: u64) -> u64 {
        add(x, N);
        ret(x);
    }

    #[cooperative]
    pub unsafe extern "sysv64" fn together(x: *mut u32) {
        grid.sync();
        let counts: gpr;
        lea(counts, [COUNTS]);
        mov(dword[x], 1);
    }
}

#[kernite_macros::kernels]
mod gpu {
    /// Read by a kernel alone.
    const SCALE: f32 = 2.0;

    /// Read by a static alone.
    const LEN: usize = 4;

    /// Read by `#[instances(..)]` alone.
    const TWO: u32 = 2;

    /// Read by a directive alone.
    const THREADS: u32 = 64;

    pub static COUNTS: global<[u32; LEN]>;
    pub static F16S: global<[f16; 2]>;
    pub static BF16S: global<[bf16; 2]>;

    pub unsafe extern "ptx-kernel" fn scale(x: *mut f32, a: f32) {
        let v: f32;
        ld.global.f32(v, [x]);
        mul.rn.f32(v, v, a);
        mul.rn.f32(v, v, SCALE);
        st.global.f32([x], v);
    }

    #[instances(1, TWO)]
    pub unsafe extern "ptx-kernel" fn tile<const N: u32>(x: *mut f32) {
        let at: u64;
        mov.u64(at, COUNTS);
        red.global.add.u32([at], N);
    }

    #[cooperative]
    pub unsafe extern "ptx-kernel" fn together(x: *mut f32) {
        grid.sync();
    }

    #[maxntid(THREADS)]
    #[minnctapersm(2)]
    #[maxnreg(32)]
    pub unsafe extern "ptx-kernel" fn tuned(x: *mut f32) {
        let at: u64;
        mov.u64(at, COUNTS);
        red.global.add.u32([at], 1);
    }
}
