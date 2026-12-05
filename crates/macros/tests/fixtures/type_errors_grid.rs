//! x86 kernels on a grid, of instances and not, whose types name a type that is not there.
//! Rust says each once, at the type, as it does of any function.

#[kernite_macros::kernels]
pub mod cpu {
    #[instances(2, 3)]
    pub unsafe extern "sysv64" fn together<const N: usize>(p: *mut Missing) {
        bar.sync(0);
        mov(byte[p], N);
    }

    pub unsafe extern "sysv64" fn alone(p: *mut Absent) {
        bar.sync(0);
        mov(byte[p], 1);
    }
}
