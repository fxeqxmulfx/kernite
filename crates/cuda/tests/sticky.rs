//! An error of a launch that is not about its grid is said as the driver says it, whatever the
//! grid, and the host's slice of unified memory, which waits for the kernel, says it too. Once the
//! program's handles are gone, a new one is refused with that error, and a test that asks for the GPU
//! fails, where one on a machine with none is skipped. A test of its own, as a program of its own: a
//! kernel that faults leaves the GPU's context failed for every call after it, which would fail the
//! driver's other tests if they shared its process.

use kernite_cuda::{Grid, Module, arg};

mod common;
use common::gpu;

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// `fault` writes at address 0, where the GPU has no memory.
const FAULT: &str = "
.version 3.0
.target sm_30
.address_size 64

.visible .entry fault(.param .u64 unused_param)
{
	.reg .u64 %zero;
	.reg .u32 %one;

	mov.u64 %zero, 0;
	mov.u32 %one, 1;
	st.global.u32 [%zero], %one;
	ret;
}
";

#[test]
fn an_error_of_a_launch_that_is_not_about_its_grid_is_said_as_the_driver_says_it() -> Result {
    let Some(cuda) = gpu() else { return Ok(()) };
    let module = Module::load(&cuda, FAULT, &["fault"], &[])?;
    let out = cuda.alloc::<u32>(1)?;
    let unified = cuda.pinned::<u32>(1)?;
    let at = out.ptr();
    // SAFETY: `fault` takes a pointer and does not read it. The launch starts, and the kernel
    // fails on the GPU, which this test is for.
    unsafe { module.launch(0, Grid::new(1, 1), &[arg(&at)]) }?;
    let failed = cuda.sync().err().ok_or("sync gave Ok")?;
    assert!(failed.message.starts_with("CUDA_ERROR_ILLEGAL_ADDRESS"), "{failed}");
    assert_eq!(unified.host().err().ok_or("host gave Ok")?, failed);
    // Every launch after it returns that error, and says no more of a grid the GPU does not take.
    let grid = |blocks, threads| Grid { blocks, threads, shared: 0 };
    let grids = [grid([1, 65536, 1], [1, 1, 1]), grid([1, 1, 1], [1025, 1, 1]), grid([0, 1, 1], [1, 1, 1])];
    for grid in grids {
        // SAFETY: as above.
        let e = unsafe { module.launch(0, grid, &[arg(&at)]) }.err().ok_or("value gave Ok")?;
        assert_eq!(e.message, failed.message, "{grid:?}");
        if cuda.cooperative() {
            // SAFETY: as above.
            let e = unsafe { module.launch_cooperative(0, grid, &[arg(&at)]) }.err().ok_or("value gave Ok")?;
            assert_eq!(e.message, failed.message, "{grid:?}, cooperatively");
        }
    }
    // With the handles gone, the driver refuses to give the context again, and a test that asks for the GPU after this
    // one fails: it does not skip as though there were none.
    drop((cuda, module, out, unified));
    let after = kernite_cuda::Cuda::new().err().ok_or("new gave Ok")?;
    assert_eq!((after.call, &after.message), ("cuDevicePrimaryCtxRetain", &failed.message), "{after}");
    assert!(std::panic::catch_unwind(gpu).is_err(), "skipped, though a GPU failed: {after}");
    Ok(())
}
