//! A module of kernels in a file of its own, and one whose kernel two files write.

#[kernite_macros::kernels]
pub mod kernels {
    pub unsafe extern "ptx-kernel" fn one(p: *mut u32) {
        st.global.u32([p], 1);
    }
}

crate::framed! {
    st.global.u32([p], 2);
}

#[test]
fn a_module_in_a_file_of_its_own_names_it_as_file_does() {
    let ptx = kernels::PTX;
    assert!(ptx.contains(&format!("\n.file 1 \"{}\"\n", file!())), "{ptx}");
    assert_eq!(ptx.matches(".file ").count(), 1, "{ptx}");
}

/// A kernel that a macro of another file writes names the file of each part of it, each by a `.file` of its own.
#[test]
fn a_kernel_that_two_files_write_names_each() {
    let ptx = framed::PTX;
    let files = format!("\n.file 1 \"{}\"\n.file 2 \"{}\"\n", crate::ROOT, file!());
    assert!(ptx.contains(&files), "{ptx}");
    assert_eq!(
        crate::placed(ptx, "5store"),
        [
            "1:84:47 ld.param.u64",
            "1:84:47 cvta.to.global.u64",
            "1:85:27 st.global.u32",
            "2:11:15 st.global.u32",
            "1:84:47 ret;",
        ]
    );
}
