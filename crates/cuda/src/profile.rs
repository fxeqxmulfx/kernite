//! The profiled region: the part of a program that NVIDIA's profilers profile.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use super::{Cuda, Driver, Error};

/// How many regions are open on each GPU, by the address of its context, in all threads. The driver has one switch
/// for what the profilers see of a context: `cuProfilerStart` turns it on and `cuProfilerStop` turns it off, whichever
/// region turned it on, so a region that ended while another was open would turn it off under the other. The first
/// region of a GPU turns it on, and the last one to end turns it off. A GPU with no region open has no entry.
static OPEN: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

impl Cuda {
    /// Runs `region` and gives what it gives, with the profilers told to profile what the program does on this GPU
    /// while it runs, and not before or after. Nsight Compute started with `--profile-from-start off` profiles the
    /// kernels each region launches, and no other. Nsight Systems started with `--capture-range=cudaProfilerApi
    /// --capture-range-end=stop` holds what the GPU does while the first region runs, and nothing before or after, so a
    /// program's later regions are in no report; with `repeat` for `stop` it writes a report of each region. A tool
    /// that was not told to wait profiles from the start of the program: Nsight Systems holds all of it, and Nsight
    /// Compute stops at the end of the first region, as `cuProfilerStop` is the end of what it profiles, and goes on at
    /// the start of the next. With no tool attached the two calls of the driver that tell it do nothing.
    ///
    /// A region inside a region does not end the outer one, nor does a region of another thread on the same GPU: the
    /// driver is told to start where the first region of the GPU begins, and to stop where the last one ends, whichever
    /// threads they are of. A region of another GPU is one of its own: the driver's start and stop work on the context
    /// that is current, and `profile` makes this GPU's current for each. Where `region` panics, the region ends as the
    /// panic goes on.
    ///
    /// The error is `region`'s, if it returns one, and else the driver's: where `cuProfilerStart` fails, `region` does
    /// not run, and where `cuProfilerStop` fails, what `region` gave is dropped. Either way the region is over. A
    /// launch, and a copy that does not wait, only queue their work, which may run after `region` ends, so a region
    /// that is to hold the work it enqueues waits for it, with [`Cuda::sync`], before it ends.
    ///
    /// ```no_run
    /// # use kernite_cuda::Cuda;
    /// let cuda = Cuda::new()?;
    /// // The warm-up and the set-up are here, which a tool told to wait for a region leaves out.
    /// cuda.profile(|| {
    ///     // The kernels to profile are launched here.
    ///     cuda.sync()
    /// })?;
    /// # Ok::<(), kernite_cuda::Error>(())
    /// ```
    ///
    /// Each tool is told to wait for a region by its flags:
    ///
    /// ```sh
    /// ncu --profile-from-start off ./app
    /// # The first region alone, in one report:
    /// nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop ./app
    /// # Each region, in a report of its own:
    /// nsys profile --capture-range=cudaProfilerApi --capture-range-end=repeat ./app
    /// ```
    pub fn profile<R>(&self, region: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
        let mut open = Open::begin(&self.driver)?;
        let worked = region();
        let ended = open.end();
        let value = worked?;
        ended?;
        Ok(value)
    }
}

/// A region that is open on a GPU, which ends when it is dropped if it is open still: a region whose closure panics
/// ends as the panic goes on.
struct Open<'a> {
    driver: &'a Driver,
    on: bool,
}

impl<'a> Open<'a> {
    /// Opens a region on `driver`'s GPU: the driver is told to start if none is open there.
    fn begin(driver: &'a Driver) -> Result<Open<'a>, Error> {
        let api = driver.current()?;
        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        let count = open.get(&driver.context.addr()).copied().unwrap_or(0);
        if count == 0 {
            // SAFETY: it takes nothing, and works on the current context, which `current` made this GPU's.
            api.check("cuProfilerStart", unsafe { (api.profiler_start)() })?;
        }
        open.insert(driver.context.addr(), count + 1);
        Ok(Open { driver, on: true })
    }

    /// Ends the region, if it is open: the driver is told to stop if it was the last open on the GPU. The region is
    /// ended whether or not the driver says it, so that the count is right.
    fn end(&mut self) -> Result<(), Error> {
        if !self.on {
            return Ok(());
        }
        self.on = false;
        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        let count = open.get(&self.driver.context.addr()).copied().unwrap_or(1);
        if count > 1 {
            open.insert(self.driver.context.addr(), count - 1);
            return Ok(());
        }
        open.remove(&self.driver.context.addr());
        // The region may have made another GPU's context current, as the calls of a GPU do.
        let api = self.driver.current()?;
        // SAFETY: as `begin`'s.
        api.check("cuProfilerStop", unsafe { (api.profiler_stop)() })
    }
}

impl Drop for Open<'_> {
    fn drop(&mut self) {
        // The error is no one's to take: a region that is open here was left by a panic, which goes on.
        let _ = self.end();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::mpsc;
    use std::thread;

    use super::super::CuResult;
    use super::super::tests::{WORKING_IN, ask, asked, gpu_replacing};
    use super::*;

    type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

    thread_local! {
        /// Whether the fake driver refuses `cuProfilerStart`, and whether it refuses `cuProfilerStop`.
        static REFUSE: Cell<(bool, bool)> = const { Cell::new((false, false)) };
    }

    /// The fake driver's `cuProfilerStart`: it says the context it works in, and is `CUDA_ERROR_INVALID_CONTEXT` if
    /// `REFUSE` says.
    unsafe extern "C" fn start() -> CuResult {
        ask(format!("start the profilers in {}", WORKING_IN.get()));
        if REFUSE.get().0 { 201 } else { 0 }
    }

    /// The fake driver's `cuProfilerStop`: the same.
    unsafe extern "C" fn stop() -> CuResult {
        ask(format!("stop the profilers in {}", WORKING_IN.get()));
        if REFUSE.get().1 { 201 } else { 0 }
    }

    /// A GPU of the fake driver whose primary context is `context`, which takes the two calls of a region. The count
    /// of the regions open is the process's, and the tests run beside each other, so each takes a context of its own.
    fn gpu(context: usize) -> Result<Cuda> {
        REFUSE.set((false, false));
        gpu_replacing(context, |api| {
            api.profiler_start = start;
            api.profiler_stop = stop;
        })
    }

    /// What a driver that refuses a call says of it.
    const INVALID: &str = "CUDA_ERROR_INVALID_CONTEXT (201): invalid device context";

    /// A region tells the driver to start, runs its closure, tells it to stop, and gives what the closure gave.
    #[test]
    fn a_region_starts_the_profilers_before_its_closure_and_stops_them_after_and_gives_what_it_gave() -> Result {
        let cuda = gpu(401)?;
        let value = cuda.profile(|| {
            ask("the region".to_string());
            Ok(42)
        })?;
        assert_eq!(value, 42);
        assert_eq!(asked(), ["start the profilers in 401", "the region", "stop the profilers in 401"]);
        Ok(())
    }

    /// A region inside a region does not end the outer one: the driver is told to start once, at the outer region's
    /// start, and to stop once, at its end.
    #[test]
    fn a_region_inside_a_region_does_not_end_the_outer_one() -> Result {
        let cuda = gpu(402)?;
        cuda.profile(|| {
            ask("outer".to_string());
            cuda.profile(|| {
                ask("inner".to_string());
                cuda.profile(|| Ok(()))
            })?;
            ask("outer again".to_string());
            Ok(())
        })?;
        let want = ["start the profilers in 402", "outer", "inner", "outer again", "stop the profilers in 402"];
        assert_eq!(asked(), want);
        Ok(())
    }

    /// A region whose closure panics ends as the panic goes on, and leaves none open: the next region tells the driver
    /// to start again.
    #[test]
    fn a_region_that_panics_ends_and_the_panic_goes_on() -> Result {
        let cuda = gpu(403)?;
        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            cuda.profile(|| -> std::result::Result<(), Error> { panic::resume_unwind(Box::new("the region panics")) })
        }));
        assert_eq!(caught.err().and_then(|p| p.downcast::<&str>().ok()).as_deref(), Some(&"the region panics"));
        let want = ["start the profilers in 403", "stop the profilers in 403"];
        assert_eq!(asked(), want);
        cuda.profile(|| Ok(()))?;
        assert_eq!(asked(), want, "none was left open");
        Ok(())
    }

    /// Regions of two threads on one GPU are one for the driver: it is told to start where the first begins, and to
    /// stop where the last ends, which is the first's here. The second thread's region begins and ends inside it, and
    /// its end does not stop the profilers.
    #[test]
    fn regions_of_two_threads_on_one_gpu_start_the_driver_once_and_stop_it_once() -> Result {
        let (begun, wait_for_it) = mpsc::channel();
        let (ended, wait_for_that) = mpsc::channel();
        let first = thread::spawn(move || -> Result<Vec<String>> {
            let cuda = gpu(404)?;
            cuda.profile(|| {
                begun.send(()).map_err(|_| Error::new("send", "the second thread is gone".into()))?;
                wait_for_that.recv().map_err(|_| Error::new("recv", "the second thread is gone".into()))
            })?;
            Ok(asked())
        });
        let second = thread::spawn(move || -> Result<Vec<String>> {
            wait_for_it.recv()?;
            let cuda = gpu(404)?;
            cuda.profile(|| Ok(()))?;
            ended.send(())?;
            Ok(asked())
        });
        let (first, second) = (first.join(), second.join());
        let (first, second) = (first.map_err(|_| "a thread panicked")??, second.map_err(|_| "a thread panicked")??);
        assert_eq!(first, ["start the profilers in 404", "stop the profilers in 404"], "the first thread's driver");
        assert!(second.is_empty(), "the second thread's driver was asked for nothing: {second:?}");
        Ok(())
    }

    /// A region of one GPU is not a region of another: each GPU's driver is told to start at its first region, and to
    /// stop at its last, in its own context.
    #[test]
    fn a_region_of_each_gpu_is_its_own() -> Result {
        let (first, second) = (gpu(405)?, gpu(406)?);
        first.profile(|| {
            second.profile(|| {
                ask("both".to_string());
                Ok(())
            })?;
            first.profile(|| Ok(()))
        })?;
        let want = [
            "start the profilers in 405",
            "start the profilers in 406",
            "both",
            "stop the profilers in 406",
            "stop the profilers in 405",
        ];
        assert_eq!(asked(), want);
        Ok(())
    }

    /// A closure that works on another GPU leaves that GPU's context current, and the region stops the profilers in
    /// the context of its own.
    #[test]
    fn a_region_stops_the_profilers_in_its_own_gpus_context_after_work_on_another() -> Result {
        let (first, second) = (gpu(407)?, gpu(408)?);
        first.profile(|| second.event().map(drop))?;
        let want = [
            "start the profilers in 407",
            "create event 0x1000 with flags 2 in 408",
            "destroy event 0x1000 in 408",
            "stop the profilers in 407",
        ];
        assert_eq!(asked(), want);
        Ok(())
    }

    /// Where the driver refuses to start, the region does not run and none is open: the error is the driver's, and
    /// the next region tells the driver to start again.
    #[test]
    fn a_start_the_driver_refuses_runs_no_closure_and_leaves_no_region_open() -> Result {
        let cuda = gpu(409)?;
        REFUSE.set((true, false));
        let mut ran = false;
        let refused = cuda.profile(|| {
            ran = true;
            Ok(())
        });
        assert_eq!(refused.err().map(|e| (e.call, e.message)), Some(("cuProfilerStart", INVALID.to_string())));
        assert!(!ran, "the closure ran");
        assert_eq!(asked(), ["start the profilers in 409"]);
        REFUSE.set((false, false));
        cuda.profile(|| Ok(()))?;
        assert_eq!(asked(), ["start the profilers in 409", "stop the profilers in 409"]);
        Ok(())
    }

    /// Where the driver refuses to stop, the error is the driver's, and what the closure gave is dropped; the region
    /// is over all the same, and the next one tells the driver to start again.
    #[test]
    fn a_stop_the_driver_refuses_is_the_error_of_the_region_and_ends_it() -> Result {
        let cuda = gpu(410)?;
        REFUSE.set((false, true));
        let refused = cuda.profile(|| Ok(7));
        assert_eq!(refused.err().map(|e| (e.call, e.message)), Some(("cuProfilerStop", INVALID.to_string())));
        let want = ["start the profilers in 410", "stop the profilers in 410"];
        assert_eq!(asked(), want);
        REFUSE.set((false, false));
        cuda.profile(|| Ok(()))?;
        assert_eq!(asked(), want, "the refused stop ended the region");
        Ok(())
    }

    /// Where the closure fails, the region ends, and its error is the closure's, though the driver refuses the stop
    /// too.
    #[test]
    fn the_error_of_a_closure_is_the_error_of_its_region_and_ends_it() -> Result {
        let cuda = gpu(411)?;
        let own = Error::new("cuLaunchKernel", "its own".to_string());
        let failed = cuda.profile(|| Err::<(), _>(own.clone()));
        assert_eq!(failed.err(), Some(own.clone()));
        let want = ["start the profilers in 411", "stop the profilers in 411"];
        assert_eq!(asked(), want);
        REFUSE.set((false, true));
        let failed = cuda.profile(|| Err::<(), _>(own.clone()));
        assert_eq!(failed.err(), Some(own), "the closure's error, not the stop's");
        assert_eq!(asked(), want);
        Ok(())
    }
}
