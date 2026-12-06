//! The profiled region, under NVIDIA's profilers, on a GPU, if there is one. Each test that needs a tool runs itself
//! again under it, as a program that launches `adds_one` and `doubles` in a region, and skips where there is no tool:
//! Nsight Compute, `ncu`, which `$NCU` is, or the path, or a toolkit under `/usr/local`; and Nsight Systems, `nsys`,
//! which `$NSYS` is, or the same. Nsight Compute reads the GPU's counters, which a driver as NVIDIA ships it lets an
//! admin alone do: where it may not, its tests skip. The driver's option `NVreg_RestrictProfilingToAdminUsers=0`, or
//! root, lets them run. What the tool says it profiled is what the region held. The last test needs none: a region
//! with no tool attached runs its closure and gives its value.

use std::io::{self, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, PoisonError};
use std::{env, fs};

use kernite_cuda::{Buffer, Cuda, Error, Grid, Module, Ptr, arg};

mod common;
mod gpu;
use gpu::{ADDS_ONE, DOUBLES, cuda, load};

type Result<T = (), E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// The variable that names the program a process run under a tool runs, one of `launches`'s.
const PROGRAM: &str = "KERNITE_CUDA_PROFILED";

/// What the tests hold while a tool runs, one at a time: on an RTX 5070 Ti with CUDA 13.5, Nsight Systems told to
/// repeat now and then leaves the launch of the second region out of its second report while Nsight Compute profiles
/// beside it.
static TOOL: Mutex<()> = Mutex::new(());

/// The program of the process this is, if a tool runs it.
fn program() -> Option<String> {
    env::var(PROGRAM).ok()
}

/// Launches `kernel`, `ADDS_ONE` or `DOUBLES`, over the four words at `words`, one thread each, on the current stream.
fn change(module: &Module, kernel: usize, words: Ptr<u32>) -> Result<(), Error> {
    let n = 4u32;
    // SAFETY: the kernel is given what its `.param`s are: the address of four words of the GPU's memory that the test
    // holds, and 4 as a `u32`. It writes those words alone, and no test holds a slice of them.
    unsafe { module.launch(kernel, Grid::new(1, n), &[arg(&words), arg(&n)]) }
}

/// The four words that the kernels work on.
fn words(cuda: &Cuda) -> Result<Buffer<u32>> {
    let mut words = cuda.alloc::<u32>(4)?;
    words.write(&[0, 1, 2, 3])?;
    Ok(words)
}

/// What the process a tool runs does, as its program says. A region waits for the kernels it launches, as its doc says
/// it should, for them to run inside it.
///
/// - `plain`: `adds_one`, a region that holds `doubles`, `adds_one`.
/// - `twice`: `adds_one`, a region that holds `doubles`, `adds_one`, a region that holds `doubles`, `adds_one`.
/// - `nested`: `adds_one`, a region that holds `doubles`, a region of its own that holds `adds_one`, and `doubles`
///   again, then `adds_one`.
/// - `panics`: `adds_one`, a region that holds `doubles` and then panics, caught, then `adds_one`.
fn launches(program: &str) -> Result {
    let Some((cuda, _alone)) = cuda() else { return Ok(()) };
    let module = load(&cuda)?;
    let words = words(&cuda)?;
    let (adds, doubles) = (|| change(&module, ADDS_ONE, words.ptr()), || change(&module, DOUBLES, words.ptr()));
    adds()?;
    match program {
        "plain" | "twice" => {
            cuda.profile(|| {
                doubles()?;
                cuda.sync()
            })?;
            if program == "twice" {
                adds()?;
                cuda.profile(|| {
                    doubles()?;
                    cuda.sync()
                })?;
            }
        }
        "nested" => {
            cuda.profile(|| {
                doubles()?;
                cuda.profile(|| {
                    adds()?;
                    cuda.sync()
                })?;
                doubles()?;
                cuda.sync()
            })?;
        }
        "panics" => {
            let caught = panic::catch_unwind(AssertUnwindSafe(|| {
                cuda.profile(|| -> Result<(), Error> {
                    doubles()?;
                    cuda.sync()?;
                    panic::resume_unwind(Box::new("the region panics"))
                })
            }));
            assert!(caught.is_err(), "the panic did not go on");
        }
        other => return Err(format!("the program {other} is none of the four").into()),
    }
    adds()?;
    cuda.sync()?;
    Ok(())
}

/// Where a tool is: `$variable`, or `name` on the path, or in a toolkit under `/usr/local`; none where there is none,
/// after a line that says so.
fn tool(variable: &str, name: &str) -> Option<PathBuf> {
    let found = env::var_os(variable).map(PathBuf::from).or_else(|| {
        if Command::new(name).arg("--version").output().is_ok_and(|o| o.status.success()) {
            return Some(name.into());
        }
        let mut found: Vec<PathBuf> = fs::read_dir("/usr/local")
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path().join("bin").join(name))
            .filter(|p| p.exists())
            .collect();
        found.sort();
        found.pop()
    });
    if found.is_none() {
        eprintln!("no {name} here: skipped; set {variable} to run it");
    }
    found
}

/// What `ncu` says where it cannot have the GPU's counters: another `ncu` has them, or is starting beside it.
const BUSY: &str = "a driver resource was unavailable";

/// Runs the test `name` again as `program`, under `tool` with `flags` before it, and says what the tool printed: the
/// test's output too, which holds the kernels the tool profiled. It runs it once more each time the tool says `BUSY`.
/// None where there is no GPU, or where the tool may not read its counters, after a line that says so.
fn again(tool: &mut Command, flags: &[&str], name: &str, program: &str) -> Result<Option<String>> {
    tool.args(flags)
        .arg(env::current_exe()?)
        .args(["--exact", name, "--test-threads=1", "--nocapture"])
        .env(PROGRAM, program);
    let (run, said) = loop {
        let run = tool.output()?;
        let said = format!("{}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
        if !said.contains(BUSY) {
            break (run, said);
        }
        // Straight to stderr, which the harness does not hold back: a wait that goes on says why.
        writeln!(io::stderr(), "{name}: ncu says {BUSY}: running it again")?;
    };
    if said.contains("no GPU: skipped") {
        eprintln!("no GPU: skipped");
        return Ok(None);
    }
    if said.contains("ERR_NVGPUCTRPERM") {
        eprintln!("{} may not read the GPU's counters here: skipped. {said}", tool.get_program().display());
        return Ok(None);
    }
    assert!(run.status.success(), "{} failed:\n{said}", tool.get_program().display());
    Ok(Some(said))
}

/// The kernels Nsight Compute profiled when the test `name` ran again as `program`, in the order it launched them, by
/// name: one line says `==PROF== Profiling` and the name in quotes for each. It was told to profile from the start of
/// the program, or not to. None where there is no tool or no GPU.
fn profiled(name: &str, program: &str, from_start: bool) -> Result<Option<Vec<String>>> {
    let Some(ncu) = tool("NCU", "ncu") else { return Ok(None) };
    let metric = ["--metrics", "gpu__time_duration.sum"];
    let flags =
        if from_start { metric.to_vec() } else { ["--profile-from-start", "off"].into_iter().chain(metric).collect() };
    // Two ncu take turns at a GPU's counters, by a lock each keeps under `TMPDIR`, `/tmp` where none is set: with two
    // directories, as of two checks that each set their own, one of them fails instead. A turn leaves out ncu's start,
    // so one may fail with the locks in one place too, and `again` runs it again.
    let _turn = TOOL.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(said) = again(Command::new(ncu).env_remove("TMPDIR"), &flags, name, program)? else { return Ok(None) };
    let kernels =
        said.split("==PROF== Profiling \"").skip(1).filter_map(|rest| Some(rest.split('"').next()?.to_string()));
    Ok(Some(kernels.collect()))
}

/// A report that Nsight Systems made: its file's name, and the kernels it holds, each with the number of its launches,
/// by name.
type Report = (String, Vec<(String, usize)>);

/// The reports that Nsight Systems made when the test `name` ran again as `program`, in the order of their names. It
/// captured the whole run, or, ended as `end` says, `stop` or `repeat`, what regions hold. None where there is no tool
/// or no GPU.
fn launched(name: &str, program: &str, end: Option<&str>) -> Result<Option<Vec<Report>>> {
    let Some(nsys) = tool("NSYS", "nsys") else { return Ok(None) };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    // A report of a run before is not one of this run's.
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    fs::create_dir_all(&dir)?;
    let report = dir.join("report");
    let report = report.to_str().ok_or("the path of the report is not text")?;
    let mut flags =
        vec!["profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true", "-o", report];
    let end = end.map(|end| format!("--capture-range-end={end}"));
    if let Some(end) = &end {
        flags.extend(["--capture-range=cudaProfilerApi", end]);
    }
    let turn = TOOL.lock().unwrap_or_else(PoisonError::into_inner);
    if again(&mut Command::new(&nsys), &flags, name, program)?.is_none() {
        return Ok(None);
    }
    drop(turn);
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir)? {
        names.push(entry?.file_name().to_string_lossy().into_owned());
    }
    names.retain(|n| n.ends_with(".nsys-rep"));
    names.sort();
    let reports = names.into_iter().map(|n| Ok((n.clone(), kernels_in(&nsys, &dir.join(n))?)));
    Ok(Some(reports.collect::<Result<_>>()?))
}

/// The kernels in a report of Nsight Systems, each with the number of its launches, by name.
fn kernels_in(nsys: &Path, report: &Path) -> Result<Vec<(String, usize)>> {
    let run = Command::new(nsys)
        .args(["stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--force-export=true"])
        .arg(report)
        .output()?;
    let stats = String::from_utf8_lossy(&run.stdout);
    let errors = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{} stats {} failed:\n{stats}{errors}", nsys.display(), report.display());
    // A row says the time, and the launches of a kernel, and its name last: the header's third field is no number.
    let mut kernels: Vec<(String, usize)> = stats
        .lines()
        .filter_map(|row| {
            let fields: Vec<&str> = row.splitn(9, ',').collect();
            Some((fields.get(8)?.to_string(), fields.get(2)?.parse().ok()?))
        })
        .collect();
    kernels.sort();
    Ok(kernels)
}

/// A report named `name` that holds each of `kernels` once.
fn holds(name: &str, kernels: &[&str]) -> Report {
    (name.to_string(), kernels.iter().map(|k| (k.to_string(), 1)).collect())
}

#[test]
fn nsight_compute_told_to_profile_from_a_region_profiles_the_kernel_it_holds_alone() -> Result {
    let name = "nsight_compute_told_to_profile_from_a_region_profiles_the_kernel_it_holds_alone";
    if let Some(program) = program() {
        return launches(&program);
    }
    let Some(kernels) = profiled(name, "plain", false)? else { return Ok(()) };
    assert_eq!(kernels, ["doubles"]);
    Ok(())
}

#[test]
fn nsight_compute_told_to_profile_from_the_start_stops_at_the_end_of_the_region() -> Result {
    let name = "nsight_compute_told_to_profile_from_the_start_stops_at_the_end_of_the_region";
    if let Some(program) = program() {
        return launches(&program);
    }
    // The launch before the region is profiled, and the launch after it is not: the end of a region is
    // `cuProfilerStop`, which Nsight Compute takes as the end of profiling until the next `cuProfilerStart`, whether it
    // was told to profile from the start or not.
    let Some(kernels) = profiled(name, "plain", true)? else { return Ok(()) };
    assert_eq!(kernels, ["adds_one", "doubles"]);
    Ok(())
}

#[test]
fn a_region_after_a_region_profiles_again_for_nsight_compute_told_to_profile_from_the_start_or_not() -> Result {
    let name = "a_region_after_a_region_profiles_again_for_nsight_compute_told_to_profile_from_the_start_or_not";
    if let Some(program) = program() {
        return launches(&program);
    }
    // Told to profile from a region, it profiles each region's kernel and no other. Told to profile from the start, it
    // profiles the launch before the first region too, and starts again at the second region.
    let Some(kernels) = profiled(name, "twice", false)? else { return Ok(()) };
    assert_eq!(kernels, ["doubles", "doubles"], "from a region");
    let Some(kernels) = profiled(name, "twice", true)? else { return Ok(()) };
    assert_eq!(kernels, ["adds_one", "doubles", "doubles"], "from the start");
    Ok(())
}

#[test]
fn a_region_inside_a_region_does_not_stop_nsight_compute() -> Result {
    let name = "a_region_inside_a_region_does_not_stop_nsight_compute";
    if let Some(program) = program() {
        return launches(&program);
    }
    // The three launches in the outer region are profiled, those in the inner and those after it, and no other.
    let Some(kernels) = profiled(name, "nested", false)? else { return Ok(()) };
    assert_eq!(kernels, ["doubles", "adds_one", "doubles"]);
    Ok(())
}

#[test]
fn a_region_that_panics_stops_nsight_compute_as_the_panic_goes_on() -> Result {
    let name = "a_region_that_panics_stops_nsight_compute_as_the_panic_goes_on";
    if let Some(program) = program() {
        return launches(&program);
    }
    let Some(kernels) = profiled(name, "panics", false)? else { return Ok(()) };
    assert_eq!(kernels, ["doubles"]);
    Ok(())
}

#[test]
fn nsight_systems_told_to_capture_from_a_region_holds_the_launch_in_it_alone() -> Result {
    let name = "nsight_systems_told_to_capture_from_a_region_holds_the_launch_in_it_alone";
    if let Some(program) = program() {
        return launches(&program);
    }
    let Some(reports) = launched(name, "plain", Some("stop"))? else { return Ok(()) };
    assert_eq!(reports, [holds("report.nsys-rep", &["doubles"])]);
    Ok(())
}

#[test]
fn nsight_systems_told_to_stop_at_a_regions_end_holds_the_first_region_alone() -> Result {
    let name = "nsight_systems_told_to_stop_at_a_regions_end_holds_the_first_region_alone";
    if let Some(program) = program() {
        return launches(&program);
    }
    // The second region's launch of `doubles` is in no report.
    let Some(reports) = launched(name, "twice", Some("stop"))? else { return Ok(()) };
    assert_eq!(reports, [holds("report.nsys-rep", &["doubles"])]);
    Ok(())
}

#[test]
fn nsight_systems_told_to_repeat_writes_a_report_of_each_region() -> Result {
    let name = "nsight_systems_told_to_repeat_writes_a_report_of_each_region";
    if let Some(program) = program() {
        return launches(&program);
    }
    let Some(reports) = launched(name, "twice", Some("repeat"))? else { return Ok(()) };
    assert_eq!(reports, [holds("report.1.nsys-rep", &["doubles"]), holds("report.2.nsys-rep", &["doubles"])]);
    Ok(())
}

#[test]
fn nsight_systems_told_to_capture_the_run_holds_every_launch() -> Result {
    let name = "nsight_systems_told_to_capture_the_run_holds_every_launch";
    if let Some(program) = program() {
        return launches(&program);
    }
    let Some(reports) = launched(name, "plain", None)? else { return Ok(()) };
    let kernels = vec![("adds_one".to_string(), 2), ("doubles".to_string(), 1)];
    assert_eq!(reports, [("report.nsys-rep".to_string(), kernels)]);
    Ok(())
}

/// A region where no tool is attached runs its closure once and gives its value, and so does the one after it.
#[test]
fn a_region_with_no_tool_attached_runs_its_closure_and_gives_its_value() -> Result {
    let Some((cuda, _alone)) = cuda() else { return Ok(()) };
    let mut ran = Vec::new();
    for i in [7u32, 8] {
        let got = cuda.profile(|| {
            ran.push(i);
            Ok::<_, Error>(i * 2)
        })?;
        assert_eq!(got, i * 2);
    }
    assert_eq!(ran, [7, 8]);
    Ok(())
}
