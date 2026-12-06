//! Rust refuses a call of a kernel that is an `unsafe fn` outside an `unsafe` block, whatever CPU features the function
//! that calls it has. A safe kernel that needs the CPU feature `avx` checks for it when it is called, so that any
//! function calls it, one that has `avx` or not.

#[kernite_macros::kernels]
pub mod cpu {
    /// The first of the four floats at `xs`.
    pub extern "sysv64" fn first(xs: &[f32; 4]) -> f32 {
        let v: xmm;
        vmovss(v, [xs]);
        ret(v);
    }

    /// The same, by `first`, which it calls: it needs `avx` as well.
    pub extern "sysv64" fn again(xs: &[f32; 4]) -> f32 {
        let v: xmm;
        call(v, first, [xs]);
        ret(v);
    }

    /// The first of the four integers at `xs`.
    pub unsafe extern "sysv64" fn load(xs: *const u64) -> u64 {
        let x: gpr;
        mov(x, [xs]);
        ret(x);
    }
}

/// A function with no features calls both.
pub fn without(xs: &[f32; 4]) -> f32 {
    cpu::first(xs) + cpu::again(xs)
}

/// So does a function that has `avx`.
#[target_feature(enable = "avx")]
pub fn with(xs: &[f32; 4]) -> f32 {
    cpu::first(xs) + cpu::again(xs)
}

/// A kernel that is an `unsafe fn` is called with `unsafe`, whatever the function that calls it has.
#[target_feature(enable = "avx")]
pub fn loads(xs: &[u64; 4]) -> u64 {
    cpu::load(xs.as_ptr())
}
