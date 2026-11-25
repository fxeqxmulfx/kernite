//! A type that Rust lays out other than kernite reads it, as a `cfg_attr` makes a struct, or a `use` or a `cfg` gives
//! its name another, and a kernel that takes a struct that is no aligned type, a type the module does not declare, and
//! one it declares in another module: Rust says of the first, and kernite of the rest, where a kernel takes the type.

#[kernite_macros::kernels]
pub mod cpu {
    /// Rust aligns it to 64, as the `cfg_attr` says, which kernite does not read: only Rust does.
    #[cfg_attr(all(), repr(align(64)))]
    #[repr(C, align(16))]
    pub struct Cfg(pub [f32; 4]);

    /// No alignment.
    pub struct Plain(pub [f32; 4]);

    /// What kernite reads, and Rust leaves out: Rust's `Used` is `Beside`, by the `use`.
    #[cfg(any())]
    #[repr(C, align(16))]
    pub struct Used(pub [f32; 8]);

    pub use super::Beside as Used;

    /// What kernite reads, the first of the two, and Rust leaves out.
    #[cfg(any())]
    #[repr(C, align(16))]
    pub struct Twice(pub [f32; 8]);

    /// What Rust takes.
    #[repr(C, align(16))]
    pub struct Twice(pub [f32; 4]);

    /// The first float of `xs`, or 0.
    pub extern "sysv64" fn used(xs: &[Used]) -> f32 {
        let v: xmm;
        zero(v);
        ret(v);
    }

    /// The first float of `xs`, or 0.
    pub extern "sysv64" fn twice(xs: &[Twice]) -> f32 {
        let v: xmm;
        zero(v);
        ret(v);
    }

    /// The first float of `xs`, or 0.
    pub extern "sysv64" fn cfg(xs: &[Cfg]) -> f32 {
        let v: xmm;
        zero(v);
        ret(v);
    }

    /// The first float of `xs`, or 0.
    pub extern "sysv64" fn plain(xs: &[Plain]) -> f32 {
        let v: xmm;
        zero(v);
        ret(v);
    }

    /// The first float of `xs`, or 0.
    pub extern "sysv64" fn undeclared(xs: &[Nowhere]) -> f32 {
        let v: xmm;
        zero(v);
        ret(v);
    }

    /// The first float of `xs`, or 0.
    pub extern "sysv64" fn outside(xs: &[Beside]) -> f32 {
        let v: xmm;
        zero(v);
        ret(v);
    }
}

/// Declared beside the module, so kernite does not read it.
#[repr(C, align(16))]
pub struct Beside(pub [f32; 4]);
