//! A GPU kernel with instructions that only some GPUs have: it converts two floats to a pair of 4-bit floats, of the
//! GPUs of the families of `sm_100`, `sm_110` and `sm_120`, and the pair back to two halves. Its module names the
//! target of each of these GPUs, and the load hands the driver the one of the GPU it loads on. The tests run it, or,
//! on a GPU of none of these, see the load refuse it. They skip where there is no GPU.

#[kernite_macros::kernels]
pub mod gpu {
    /// Converts `a` and `b` to a pair of `e2m1`, rounded to the nearest and held to the largest, 6, and writes the pair
    /// back as two halves at `out`, `a`'s the upper.
    pub unsafe extern "ptx-kernel" fn fp4(out: *mut u32, a: f32, b: f32) {
        let q: b8;
        let h: f16x2;
        cvt.rn.satfinite.e2m1x2.f32(q, a, b);
        cvt.rn.f16x2.e2m1x2(h, q);
        st.global.b32([out], h);
    }

    /// The first warpgroup of a block of two gives up registers, which the second waits for and takes, more than any
    /// thread starts with. A thread of the first writes `xs[tid.x]` at `out[tid.x]`, and one of the second, which holds
    /// 150 words of `xs` at once, from `xs[tid.x]` on, 256 apart, the sum of their products in pairs, the first by the
    /// last.
    #[reqntid(256)]
    #[maxnreg(128)]
    pub unsafe extern "ptx-kernel" fn resize(xs: *const u32, out: *mut u32) {
        let (first, t, sum): (pred, u32, u32);
        let (x, y): (u64, u64);
        mov.u32(t, tid.x);
        mad.wide.u32(x, t, 4, xs);
        mad.wide.u32(y, t, 4, out);
        setp.lt.u32(first, t, 128);
        if first {
            bra(gives);
        }
        setmaxnreg.inc.sync.aligned.u32(216);
        let v: [u32; 150];
        for k in 0..150 {
            ld.global.u32(v[k], [x + 1024 * k]);
        }
        mov.u32(sum, 0);
        for k in 0..150 {
            mad.lo.u32(sum, v[k], v[149 - k], sum);
        }
        st.global.u32([y], sum);
        ret();
        label(gives);
        setmaxnreg.dec.sync.aligned.u32(40);
        ld.global.u32(sum, [x]);
        st.global.u32([y], sum);
    }
}

#[cfg(test)]
mod tests {
    use kernite_cuda::{Cuda, Grid};

    use super::gpu;

    /// The GPUs that have the conversions, through their family's targets.
    const OWN: [u32; 6] = [100, 103, 107, 110, 120, 121];

    #[test]
    fn a_kernel_of_a_familys_instructions_runs_on_a_gpu_of_the_family_alone() -> Result<(), Box<dyn std::error::Error>> {
        if Cuda::count()? == 0 {
            eprintln!("no GPU: skipped");
            return Ok(());
        }
        let cuda = Cuda::new()?;
        if !OWN.contains(&cuda.sm()) {
            let refused = gpu::Kernels::load(&cuda).err().ok_or("the load of a module of other GPUs' targets gave Ok")?;
            let want = format!(
                "cuModuleLoadDataEx: the module is for sm_100f, sm_103f, sm_107f, sm_110f, sm_120f, sm_121f alone, and \
                 the GPU is sm_{}",
                cuda.sm()
            );
            assert_eq!(refused.to_string(), want);
            return Ok(());
        }
        let kernels = gpu::Kernels::load(&cuda)?;
        let out = cuda.alloc::<u32>(1)?;
        // 100 is held to 6, 0x4600 as a half, and -1.4 rounds to -1.5, 0xbe00.
        // SAFETY: the kernel writes one word to the buffer, which holds one, and the launch has ended when it is read.
        unsafe { kernels.fp4(Grid::new(1, 1), out.ptr(), 100.0, -1.4)? };
        cuda.sync()?;
        assert_eq!(out.read()?[0], 0x4600_be00);
        let xs: Vec<u32> = (0..256 * 150_u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
        let (given, sums) = (cuda.upload(&xs)?, cuda.alloc::<u32>(256)?);
        // SAFETY: a thread reads 150 words of `given` at most, 256 apart from its own on, and writes its own of `sums`,
        // which holds one for each, and the launch has ended when it is read.
        unsafe { kernels.resize(Grid::new(1, 256), given.ptr(), sums.ptr())? };
        cuda.sync()?;
        let want = |i: usize| match i {
            ..128 => xs[i],
            _ => (0..150).fold(0, |s: u32, k| s.wrapping_add(xs[i + 256 * k].wrapping_mul(xs[i + 256 * (149 - k)]))),
        };
        assert_eq!(sums.read()?, (0..256).map(want).collect::<Vec<_>>());
        Ok(())
    }
}
