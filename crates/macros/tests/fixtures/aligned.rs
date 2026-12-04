//! A crate that forbids `unsafe_code` has x86 kernels that are no `unsafe fn`, of slices and arrays of a struct that
//! aligns an array of floats, `F4`, and calls them as it calls any function: the code the macro writes for one is no
//! `unsafe` of the crate's. Rust keeps each `F4` at a multiple of 16, which `vmovaps` of an `xmm` needs, and each
//! kernel knows it from the type.

#![forbid(unsafe_code)]

#[kernite_macros::kernels]
pub mod cpu {
    /// Four floats at a multiple of 16.
    #[repr(C, align(16))]
    pub struct F4(pub [f32; 4]);

    /// `s` times each float of `xs`, an `F4` at a time: 16 bytes is more than x86 scales an index by, so `o` is twice
    /// the number of the `F4`, and the address scales it by the 8 that is left.
    pub extern "sysv64" fn scale(xs: &mut [F4], s: f32) {
        let (i, o): (gpr, gpr);
        let (v, k): (xmm, xmm);
        vshufps(k, s, s, 0);
        zero(i);
        label(top);
        cmp(i, xs.len);
        jae(done);
        lea(o, [i * 2]);
        vmovaps(v, [xs + o * 8]);
        vmulps(v, v, k);
        vmovaps([xs + o * 8], v);
        inc(i);
        jmp(top);
        label(done);
    }

    /// The first float of the second `F4` of `xs`.
    pub extern "sysv64" fn second(xs: &[F4; 2]) -> f32 {
        let v: xmm;
        vmovaps(v, [xs + 16]);
        ret(v);
    }
}

/// The first float of the second `F4`, by a function that has AVX, which the kernel needs: a call of a safe function.
#[target_feature(enable = "avx")]
pub fn second_of(xs: &[cpu::F4; 2]) -> f32 {
    cpu::second(xs)
}
