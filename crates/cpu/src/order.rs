//! What orders the threads of kernite-cpu and of kernite-graph, told to ThreadSanitizer's runtime where the build asks
//! for it, `KERNITE_SANITIZE=thread`: on a stable toolchain Rust's atomics tell it nothing. Elsewhere, no code.

#[cfg(thread_sanitized)]
unsafe extern "C" {
    // Safe with any pointer: the runtime takes it as the name of what is ordered and reads nothing there. The build
    // links the runtime, as GUIDE.md's command says.
    safe fn __tsan_acquire(at: *const u8);
    safe fn __tsan_release(at: *const u8);
}

/// What this thread did happens before what a thread does after an [`acquire`] of `at` that comes after this.
#[inline(always)]
pub fn release<T>(at: &T) {
    #[cfg(thread_sanitized)]
    __tsan_release(std::ptr::from_ref(at).cast());
    #[cfg(not(thread_sanitized))]
    let _ = at;
}

/// What each thread did before a [`release`] of `at` that came before this happens before what this thread does next.
#[inline(always)]
pub fn acquire<T>(at: &T) {
    #[cfg(thread_sanitized)]
    __tsan_acquire(std::ptr::from_ref(at).cast());
    #[cfg(not(thread_sanitized))]
    let _ = at;
}
