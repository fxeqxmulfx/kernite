//! x86 kernels that run on a grid, which only an x86-64 build keeps, in a crate that takes kernite-cpu on
//! every machine: ones that wait at `bar.sync(0)`, a plain one, one whose code holds a constant, and one of
//! compile-time arguments, and one that reads where it is. Checked for another machine, which has no
//! `extern "sysv64"`, the crate says nothing; built for x86-64, it keeps the kernels, and they run on a
//! grid.
#![deny(warnings)]

#[kernite_macros::kernels]
pub mod cpu {
    #[cfg(target_arch = "x86_64")]
    pub unsafe extern "sysv64" fn together(p: *mut u64) {
        bar.sync(0);
        mov(qword[p], 3);
    }

    #[cfg(target_arch = "x86_64")]
    pub unsafe extern "sysv64" fn quarter(x: *mut f32) {
        bar.sync(0);
        let v: ymm;
        vbroadcastss(v, [0.25]);
        vmovups([x], v);
    }

    #[cfg(target_arch = "x86_64")]
    #[instances(1, 2)]
    pub unsafe extern "sysv64" fn tiles<const N: u64>(p: *mut u64) {
        bar.sync(0);
        mov(qword[p], N);
    }

    #[cfg(target_arch = "x86_64")]
    pub unsafe extern "sysv64" fn count(p: *mut u64) {
        let n: gpr;
        mov(n, nctaid.x);
        mov(qword[p], n);
    }
}

#[cfg(test)]
mod tests {
    /// Each kernel runs on a grid, and writes through its pointer what it holds.
    #[test]
    fn the_kernels_run_where_cfg_keeps_them() -> Result<(), Box<dyn std::error::Error>> {
        let (x, p) = (&mut [0.0f32; 8], &mut 0u64);
        // SAFETY: `x` is the eight floats a kernel writes, and `p` the u64 the others do.
        unsafe {
            super::cpu::together(kernite_cpu::Grid::new(1, 1), p)?;
            assert_eq!(*p, 3);
            super::cpu::quarter(kernite_cpu::Grid::new(1, 1), x.as_mut_ptr())?;
            assert_eq!(*x, [0.25; 8]);
            super::cpu::tiles::<2>(kernite_cpu::Grid::new(1, 1), p)?;
            assert_eq!(*p, 2);
            super::cpu::count(kernite_cpu::Grid::new(1, 1), p)?;
            assert_eq!(*p, 1);
        }
        Ok(())
    }
}
