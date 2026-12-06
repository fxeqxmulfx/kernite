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
        Ok(())
    }
}
