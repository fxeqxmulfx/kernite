//! A workspace is named as the directory of its `Cargo.toml` is. This crate is a workspace of its
//! own, in a directory `project`, so its GPU kernels are `project::named::gpu::k` and
//! `project::named::gpu::mask`, as Rust checks as it builds. `mask` is the name of a parameter of the
//! function that ptxas 13.5 makes of `bar.warp.sync`, and ptxas crashes on a kernel with that name in
//! PTX: no kernel has it here, as each is named in its workspace's namespace.

#[kernite_macros::kernels]
mod gpu {
    /// Waits for the warp.
    pub unsafe extern "ptx-kernel" fn mask() {
        bar.warp.sync(0xffffffff);
    }

    /// Writes 1 to `x`.
    pub unsafe extern "ptx-kernel" fn k(x: *mut u32) {
        st.global.u32([x], 1);
    }
}

/// Whether the PTX of the kernels has `needle`.
const fn has(needle: &[u8]) -> bool {
    let ptx = gpu::PTX.as_bytes();
    let mut at = 0;
    while at + needle.len() <= ptx.len() {
        let mut i = 0;
        while i < needle.len() && ptx[at + i] == needle[i] {
            i += 1;
        }
        if i == needle.len() {
            return true;
        }
        at += 1;
    }
    false
}

const _: () = {
    assert!(has(b".entry _ZN7project5named3gpu1kE("), "the kernel is not named project::named::gpu::k");
    assert!(has(b".entry _ZN7project5named3gpu4maskE("), "the kernel is not named project::named::gpu::mask");
};
