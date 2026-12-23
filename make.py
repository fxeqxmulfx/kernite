#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Everything this repository runs, one target each.

    ./make.py check                 formatting, clippy, every test, the docs, the Lean proofs and certificates
    ./make.py fmt                   formats every crate
    ./make.py sanitize              the tests under the host's sanitizers, and the GPU's under Compute Sanitizer's
    ./make.py publish               publishes each crate crates.io lacks at its version, one at a time

An argument NAME=VALUE sets a variable in the environment of everything the targets run.
With no target, the targets are listed.
"""

import glob
import graphlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# What examples/my-app takes by `include!`, which `cargo fmt` does not see: rustfmt formats these by their paths.
INCLUDED = [f"examples/my-app/src/{name}.rs" for name in ["ampere", "gpu", "hand_off", "once", "once_x86", "pascal"]]
RUSTFMT = ["rustfmt", "--edition", "2024"]

# The Lean project that proves sound the rules kernite's proof of a safe kernel rests on.
LEAN = ROOT / "lean"

# Compute Sanitizer's tools, and the flags `sanitize` gives each past those it gives them all.
TOOLS = {
    # The errors that calls of the driver's give. By default, `extended`, the report adds the driver's own log of each,
    # which no suppression takes out.
    "memcheck": ["--report-api-errors", "explicit"],
    # Compute Sanitizer 2026.4.0.0 crashes the program with SIGSEGV where racecheck, by its default report, `analysis`,
    # finds a hazard in shared memory of a kernel whose module was unloaded before the call that waits for the kernel:
    # one in which 64 threads of a block write the same word, its module unloaded straight after the launch, say. It
    # reports the hazards themselves without a crash.
    "racecheck": ["--racecheck-report", "hazard"],
    "initcheck": [],
    "synccheck": [],
}

# The packages whose tests and doctests launch on the GPU; kernite-macros' fixtures do too, from its `messages` test.
ON_GPU = ["kernite-cuda", "kernite-graph", "kernite-graph-engine", "my-app", "microgpt", "matmul", "readmes"]

# The seconds a run under a tool may take before it is ended, which only a hang takes.
RUN = 3600

# The scope each such run is held in, with what it starts: ended where they grow past 8 GiB, with no swap, or run past
# RUN seconds.
SCOPE = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=8G", "-p", "MemorySwapMax=0", "-p",
         f"RuntimeMaxSec={RUN}"]

# How many frames of the host's stack a suppression looks through for a test's: the deepest seen here are 24.
DEPTH = 40

# The host's sanitizers that clang links into each test as LLVM's runtime, by `-fsanitize=` the name: the runtime's name in
# LLVM, the variable that gives it its options, those it takes, and what `KERNITE_SANITIZE` is where kernite writes the
# checks. Each also leaves to a test the faults it is to be stopped by, as GUIDE.md says.
HOST = {
    # It guards the addresses that the CUDA driver needs, and reports as the test ends each block it leaked on purpose.
    "address": ("asan", "ASAN_OPTIONS", "protect_shadow_gap=0:detect_leaks=0", "address"),
    # It reports what std copies between threads, whose order it does not see.
    "thread": ("tsan", "TSAN_OPTIONS", "ignore_interceptors_accesses=1", "thread"),
    # It reports the blocks that Nsight's libraries keep to the end of a program they are put in, which `LSAN` leaves out.
    "leak": ("lsan", "LSAN_OPTIONS", f"suppressions={ROOT}/target/lsan.supp", None),
}
LSAN = ["leak:libToolsInjection", "leak:libcupti", "leak:libcuda-injection"]
TRIPLE = "x86_64-unknown-linux-gnu"

# The tools of Valgrind, which it runs a test under as its runner.
VALGRIND = ["memcheck", "helgrind", "drd"]

# The tests that a tool cannot hold: `sanitize` leaves them out of those tools' runs, and says why.
LEFT_OUT = [
    (list(TOOLS), "a wait of one stream's under a tool takes in the kernel that another stream's holds", [
        "a_record_after_a_wait_does_not_change_what_the_stream_waits_for",
        "a_stream_that_waits_for_an_event_runs_after_the_work_it_stands_for_and_one_that_does_not_wait_does_not",
        "a_wait_for_an_event_never_recorded_waits_for_nothing_and_a_dropped_event_is_still_waited_for",
        "host_now_reads_what_one_stream_wrote_while_a_kernel_of_another_runs_and_host_waits_for_both",
        "a_stream_waits_for_its_own_work_alone"]),
    (["initcheck"], "initcheck's copy or zeroing waits for the kernel before it, which these hold till it is back", [
        "a_copy_runs_after_the_kernel_before_it_and_before_the_kernel_after_it_for_each_kind_of_memory",
        "zero_and_copy_from_run_before_the_work_a_stream_was_given_after_them",
        "zero_and_copy_from_run_after_the_work_a_stream_was_given_before_them",
        "a_copy_of_64_mib_to_and_from_each_kind_of_memory_is_queued_and_bit_for_bit",
        "a_copy_of_a_part_to_a_part_is_queued_and_copies_the_elements_of_the_parts_alone",
        "a_growth_returns_before_the_gpu_has_written_its_zeros",
        "zero_and_copy_from_return_before_the_gpu_has_done_their_work"]),
    (["memcheck", "initcheck"], "their drop of a stream waits for its work, which a kernel holds till it is back", [
        "the_work_of_a_stream_runs_on_when_the_stream_is_dropped"]),
    (list(TOOLS), "a tool has loaded the CUDA driver before they ask for it", [
        "the_driver_is_opened_when_a_gpu_is_asked_for", "count_and_on_say_what_the_driver_shows_the_program"]),
    (list(TOOLS), "they run ncu, nsys or compute-sanitizer, which run beside no tool", [
        "nsight", "ncu_counts", "the_tools_that_watch"]),
    (list(TOOLS), "LeakSanitizer reports the blocks that the tool's own library keeps", [
        "leaksanitizer_reports_a_leak_of_the_programs_and_none_of_kernites"]),
    (["racecheck"], "racecheck takes more than 8 GiB for it, 27 GB seen", [
        "a_kernel_of_nothing_past_sm_20_starts_every_grid_the_gpu_takes"]),
    (["address", "thread"], "Nsight Compute does not end on a program built so", ["nsight", "ncu_counts"]),
    (["address", "thread"], "their listings say the checks that the build asks for", [
        "listings_match_their_snapshots", "scale_is_scale_counted_with_a_pointer_and_a_count"]),
    (["thread"], "its kernel hands over by a flag that it writes by `mov`, which ThreadSanitizer takes for a plain store", [
        "a_kernel_makes_other_barriers_of_shared_memory"]),
    (["leak"], "they lend or register a slice for good, which they leak, and a test of kernite-x86's leaks what `parse` names", [
        "a_copy_of_64_mib_to_and_from_each_kind_of_memory_is_queued_and_bit_for_bit",
        "a_copy_of_a_part_to_a_part_is_queued_and_copies_the_elements_of_the_parts_alone",
        "a_copy_runs_after_the_kernel_before_it_and_before_the_kernel_after_it_for_each_kind_of_memory",
        "a_slice_that_lend_lent_is_not_copied_from_or_to_and_the_error_says_what_to_do",
        "a_zeroing_in_a_run_runs_after_the_kernel_there_that_writes_it_and_returns_before_it_is_done",
        "a_slice_lent_is_handed_over_as_page_locked_memory_is",
        "a_slice_registered_is_handed_over_as_page_locked_memory_is",
        "a_kernel_reads_and_writes_a_part_of_each_kind_of_unified_memory_and_no_other_element_changes",
        "a_part_past_the_end_is_none_and_one_at_the_end_is_not",
        "the_driver_refuses_memory_that_is_registered_already_or_that_it_made",
        "a_slice_that_lend_lent_is_not_copied_from_or_to_and_one_that_register_locked_is",
        "managed_and_page_locked_memory_are_copied_and_managed_memory_is_zeroed_by_the_driver",
        "unified_memory_of_another_gpu_is_neither_copied_from_or_to_nor_lent_to_a_kernel",
        "work_on_buffers_goes_on_beside_a_slice_of_managed_memory_where_there_can_be_one_and_where_not",
        "a_launch_of_four_floats_at_once_is_refused_for_memory_not_at_a_multiple_of_16_bytes",
        "a_table_that_is_no_table_says_which_line_and_why",
        "the_table_parses_and_names_each_instruction_once_per_form"]),
]

# The tests of kernite-cuda's that memcheck runs apart, with no leak check, as no suppression takes out what they leave
# on purpose: the test's file, its name, the kernel it faults, if any, and why it runs so. Compute Sanitizer suppresses
# no fault of a kernel's, so the run of a test that makes one must report that one, and no other.
APART = [
    ("unified", "the_driver_refuses_memory_that_is_registered_already_or_that_it_made", None,
     "it forgets a registration on purpose, which the leak check would report"),
    ("sticky", "an_error_of_a_launch_that_is_not_about_its_grid_is_said_as_the_driver_says_it", "fault",
     "its kernel `fault` faults on purpose, which leaks all it has not freed: its run must report that fault alone"),
]

# The errors of the driver's calls that tests make on purpose, by the function of a test's that is on each one's stack
# in the host: the test, or, where it makes them on a thread of its own, the helper that thread runs. Each is a call
# and the error it gives, without `CUDA_ERROR_`, with `*` for a call the tool names as a function of Rust.
ON_PURPOSE = {
    "a_call_of_another_thread_that_waits_for_the_gpu_or_uses_the_null_stream_loses_the_capture": [
        "cuCtxSynchronize STREAM_CAPTURE_UNSUPPORTED", "cuMemsetD8Async STREAM_CAPTURE_IMPLICIT",
        "cuStreamEndCapture STREAM_CAPTURE_INVALIDATED"],
    "a_call_that_waits_or_makes_memory_or_waits_for_work_outside_is_refused_and_the_capture_is_over": [
        "cuCtxSynchronize STREAM_CAPTURE_UNSUPPORTED", "cuEventQuery CAPTURED_EVENT",
        "cuEventSynchronize CAPTURED_EVENT", "cuMemAlloc_v2 STREAM_CAPTURE_UNSUPPORTED",
        "cuMemcpyDtoH_v2 STREAM_CAPTURE_IMPLICIT", "cuMemcpyHtoD_v2 STREAM_CAPTURE_IMPLICIT",
        "cuStreamEndCapture STREAM_CAPTURE_INVALIDATED", "cuStreamSynchronize STREAM_CAPTURE_UNSUPPORTED",
        "cuStreamWaitEvent STREAM_CAPTURE_ISOLATION"],
    "a_capture_on_a_stream_that_is_capturing_is_refused_and_the_capture_that_is_on_goes_on": [
        "cuStreamBeginCapture_v2 ILLEGAL_STATE"],
    "a_drop_in_a_capture_waits_for_the_kernel_for_each_kind_of_memory_and_for_a_module_and_loses_the_capture": [
        "cuCtxSynchronize STREAM_CAPTURE_UNSUPPORTED", "cuMemFreeHost STREAM_CAPTURE_UNSUPPORTED",
        "cuMemFree_v2 STREAM_CAPTURE_UNSUPPORTED", "cuMemHostUnregister STREAM_CAPTURE_UNSUPPORTED",
        "cuModuleUnload STREAM_CAPTURE_UNSUPPORTED", "cuStreamEndCapture STREAM_CAPTURE_INVALIDATED"],
    "drops_in_another_thread": ["* STREAM_CAPTURE_INVALIDATED", "* STREAM_CAPTURE_UNSUPPORTED"],
    "a_gpu_is_taken_by_its_index_and_a_missing_one_is_an_error_that_says_how_many_there_are": [
        "cuDeviceGet INVALID_DEVICE"],
    "a_gpu_that_has_not_the_memory_the_module_has_no_room_for_is_an_error_naming_it": ["cuMemAlloc_v2 OUT_OF_MEMORY"],
    "a_kernel_the_module_has_not_is_named": ["cuModuleGetFunction NOT_FOUND"],
    "memory_the_module_has_not_is_named": ["cuModuleGetGlobal_v2 NOT_FOUND"],
    "ptx_the_driver_will_not_compile_is_logged": ["cuModuleLoadDataEx INVALID_PTX"],
    "the_driver_loads_no_kernel_whose_sizes_have_a_product_past_128_bits": ["cuModuleLoadDataEx INVALID_PTX"],
    **dict.fromkeys([
        "a_launch_the_directives_refuse_says_the_directive_and_the_threads",
        "a_gpu_kernel_with_attributes_written_raw_runs_over_the_blocks_its_directives_allow",
        "a_launch_is_refused_naming_the_directive_in_each_way_the_driver_takes_the_head_of_a_kernel",
        "a_launch_is_refused_naming_the_directive_the_driver_reads_not_one_in_a_comment",
        "a_launch_is_refused_naming_the_directive_whose_sizes_are_written_as_the_driver_takes_them",
        "a_launch_is_refused_naming_the_last_directive_where_a_kernel_says_it_twice",
        "a_launch_over_a_block_the_kernel_refuses_says_the_directive_and_the_threads",
        "a_launch_over_a_grid_the_gpu_does_not_take_says_which_size_is_past_which_limit",
        "a_launch_that_is_refused_is_an_error_of_its_call",
        "the_driver_starts_65535_blocks_of_a_module_for_fermi_and_more_of_one_for_kepler"],
        ["cuLaunchKernel INVALID_VALUE"]),
    **dict.fromkeys([
        "a_cooperative_launch_over_a_block_the_kernel_refuses_says_it_too",
        "a_cooperative_launch_over_a_grid_the_gpu_does_not_take_says_it_too"],
        ["cuLaunchCooperativeKernel INVALID_VALUE"]),
    **dict.fromkeys([
        "a_cooperative_launch_has_at_most_the_blocks_the_gpu_runs_at_once", "diffuse_is_its_reference_bit_for_bit",
        "normalize_is_its_reference_bit_for_bit"], ["cuLaunchCooperativeKernel COOPERATIVE_LAUNCH_TOO_LARGE"]),
    **dict.fromkeys([
        "a_kernel_with_shared_memory_of_its_own_is_given_the_launchs_beside_it",
        "a_launch_gives_the_shared_memory_it_says",
        "a_launch_past_the_shared_memory_the_gpu_gives_a_block_says_how_much_the_block_has",
        "the_first_size_past_is_said_whether_it_is_the_grids_or_the_shared_memorys",
        "the_kernels_block_is_said_after_the_gpus_limits_and_the_shared_memory"], ["cuFuncSetAttribute INVALID_VALUE"]),
    "a_numa_node_the_host_does_not_have_is_refused_by_the_driver": [
        "cuMemAdvise_v2 INVALID_VALUE", "cuMemPrefetchAsync_v2 INVALID_VALUE"],
    "a_shared_mapping_of_a_file_is_refused_and_a_private_one_is_taken_with_its_pages_copied": [
        "cuMemHostRegister_v2 INVALID_VALUE"],
    "the_driver_refuses_memory_that_is_registered_already_or_that_it_made": [
        "cuMemHostRegister_v2 HOST_MEMORY_ALREADY_REGISTERED", "cuMemHostRegister_v2 INVALID_VALUE"],
    "the_driver_faults_a_kernel_on_a_lent_element_with_a_guard_page_in_its_64_kib_and_not_on_a_registered_one": [
        "cuCtxSynchronize ILLEGAL_ADDRESS", "cuModuleUnload ILLEGAL_ADDRESS"],
    "an_error_of_a_launch_that_is_not_about_its_grid_is_said_as_the_driver_says_it": [
        "cuCtxSynchronize ILLEGAL_ADDRESS", "cuDevicePrimaryCtxRetain ILLEGAL_ADDRESS",
        "cuLaunchCooperativeKernel ILLEGAL_ADDRESS", "cuLaunchKernel ILLEGAL_ADDRESS",
        "cuMemFreeHost ILLEGAL_ADDRESS", "cuMemFree_v2 ILLEGAL_ADDRESS", "cuModuleUnload ILLEGAL_ADDRESS"],
    "a_kernel_at_the_edge_of_the_registers_a_launch_gives_launches_over_its_most_threads": [
        "cuLaunchKernel LAUNCH_OUT_OF_RESOURCES"],
    "the_module_loads_where_the_gpu_has_the_memory_of_the_static_outside_it": ["cuMemAlloc_v2 OUT_OF_MEMORY"],
    "two_events_say_the_time_between_them_and_it_is_an_error_where_it_has_none_to_say": [
        "cuEventElapsedTime_v2 INVALID_HANDLE", "cuEventElapsedTime_v2 NOT_READY"],
}

TARGETS = {}


def target(name: str):
    """Registers a target; the first line of its docstring is its line in `help`."""
    def register(fn):
        TARGETS[name] = fn
        return fn
    return register


def sh(cmd: list, env: dict | None = None, capture: bool = False, echo: bool = True, cwd: Path | None = None,
       status: int = 0) -> str:
    """Runs cmd, in cwd if one is given, in a process group of its own, killed if this script ends first. cmd ending
    with another status than `status` ends this script. Returns what it printed, stderr included, when capture is
    set."""
    if echo:
        print(shlex.join([*(f"{k}={v}" for k, v in (env or {}).items()), *map(str, cmd)]))
    sys.stdout.flush()
    out = subprocess.PIPE if capture else None
    child = subprocess.Popen(cmd, env=dict(os.environ, **(env or {})), stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT if capture else None, text=True, process_group=0, cwd=cwd)
    try:
        said, _ = child.communicate()
    except BaseException:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        raise
    if child.returncode != status:
        print(said or "", end="")
        sys.exit(f"{shlex.join(map(str, cmd))}: status {child.returncode}")
    return said or ""


@target("help")
def usage():
    """this list"""
    width = max(map(len, TARGETS))
    for name, fn in TARGETS.items():
        print(f"  ./make.py {name:<{width}} {fn.__doc__.splitlines()[0]}")


@target("check")
def check():
    """formatting, clippy, every test, the docs, the Lean proofs and each test kernel's certificate, with no warning"""
    # `build.warnings` denies every warning of a build, Cargo's own too, an unused dependency say, where `-D warnings`
    # reaches only the compiler's, clippy's and rustdoc's. It is on these two command lines and not in the environment,
    # which the fixture builds of `cargo test` would see. It goes after the subcommand: Cargo does not hand on a
    # `--config` put before it to `cargo clippy`, which then warns and passes.
    deny = ["--config", 'build.warnings="deny"']
    sh(["cargo", "fmt", "--check"])
    sh([*RUSTFMT, "--check", *INCLUDED])
    sh(["cargo", "clippy", "-q", "--all-targets", *deny])
    # Each safe kernel the tests and doctests build writes its certificate, for `certify`. The directory is a new one
    # each run, so that Cargo builds again each crate whose kernels read the variable.
    certificates = ROOT / "target/certificates"
    shutil.rmtree(certificates, ignore_errors=True)
    asked = {"KERNITE_CERTIFY": str(certificates / str(time.time_ns()))}
    sh(["cargo", "test", "-q", "--all-targets"], env=asked)
    # The kernels of kernite-dense's `packed` that its feature `sm_80` builds, for Ampere.
    ampere = ["-p", "kernite-dense", "--features", "sm_80"]
    sh(["cargo", "clippy", "-q", "--all-targets", *ampere, *deny])
    sh(["cargo", "test", "-q", "--test", "packed", *ampere], env=asked)
    # Rustdoc checks the error code of a `compile_fail,E0502` doctest only as a nightly build, which `RUSTC_BOOTSTRAP=1`
    # makes it: on stable it passes the doctest on any error, a typo's too. The doctests alone run so: the other tests,
    # and the crates their fixtures build, see the stable rustc a user has, and a nightly words some errors otherwise.
    # Cargo leaves the variable out of a build's fingerprint, so nothing is built twice.
    sh(["cargo", "test", "-q", "--doc"], env={**asked, "RUSTC_BOOTSTRAP": "1"})
    sh(["cargo", "doc", "-q", "--no-deps", "--workspace", *deny])
    elan = Path.home() / ".elan/bin/lake"
    lake = os.environ.get("LAKE") or shutil.which("lake") or (elan if elan.exists() else None)
    if lake is None:
        print("no lake here: skipped; set LAKE to run it")
        return
    # Builds lean/, where a warning, a `sorry` say, and a theorem that rests on an axiom beyond Lean's own fail, and
    # the shared library of its native code, which each `lake lean` of `certify` loads: built here, not by many of them
    # at once. elan takes the toolchain that `lean-toolchain` names where lake runs.
    sh([lake, "build", "-q", "--wfail", "Kernite", "Kernite:shared"], cwd=LEAN)
    certify(lake, certificates)


def certify(lake: str | Path, certificates: Path):
    """Checks with Lean, a few at a time, each certificate in certificates, and fails on one Lean refuses."""
    files = sorted(certificates.rglob("*.lean"))
    print(f"lake lean, of {len(files)} certificates")
    if not files:
        sys.exit("no kernel wrote a certificate")

    # `lake lean` loads lean/'s modules as the native code the build compiled, where `lake env lean` interprets them.
    def checked(file: Path) -> subprocess.CompletedProcess:
        return subprocess.run([lake, "lean", file], cwd=LEAN, capture_output=True, text=True)

    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        refused = [(file, said) for file, said in zip(files, pool.map(checked, files)) if said.returncode]
    for file, said in refused:
        print(f"{file.name}: {said.stdout}{said.stderr}")
    if refused:
        sys.exit(f"Lean refused {len(refused)} of {len(files)} certificates")


@target("fmt")
def fmt():
    """formats every crate"""
    sh(["cargo", "fmt"])
    sh([*RUSTFMT, *INCLUDED])


@target("sanitize")
def sanitize():
    """the tests under the host's sanitizers, and the GPU's under each tool of Compute Sanitizer, with no report

    The host's are AddressSanitizer, ThreadSanitizer and LeakSanitizer, which clang links in as LLVM's runtime, and each
    tool of Valgrind: every test of the workspace runs under each, but those that it cannot hold, which are left out of
    its run by name. A tool that this machine lacks is said, and its run skipped. Compute Sanitizer's tools run what runs
    on the GPU. A report fails it, but one of an error of the driver's that a test makes on purpose, and so does a run
    that grows past 8 GiB of memory."""
    start = time.monotonic()
    host()
    tool = compute_sanitizer()
    sh([tool, "--version"])
    # Each tool reports the fault it watches for in a kernel that kernite compiles: fixtures/tools.rs, which says so
    # once all four have.
    said = sh([*SCOPE, "cargo", "test", "-q", "-p", "kernite-macros", "--test", "messages", "the_tools_that_watch",
               "--", "--nocapture"], env={"COMPUTE_SANITIZER": tool}, capture=True)
    print(said, end="")
    if "no GPU: skipped" in said:
        sys.exit("sanitize checks what runs on a GPU, and the driver shows none")
    if not all(part in said for part in ["each tool reported its fault", "ok. 1 passed"]):
        sys.exit("sanitize: the run above should pass one test, in which each tool reports its fault")
    packages = [arg for name in ON_GPU for arg in ("-p", name)]
    sh(["cargo", "test", "-q", "--no-run", *packages, "-p", "kernite-macros"])
    suppressions = ROOT / "target/on-purpose.xml"
    suppressions.write_text(on_purpose())
    for name, flags in TOOLS.items():
        flags = ["--tool", name, *flags, "--suppressions", str(suppressions)]
        left = left_out(name)
        apart = APART if name == "memcheck" else []
        for _, test, _, why in apart:
            print(f"{name} runs {test} apart, with no leak check: {why}")
        skips = [arg for test in left + [test for _, test, _, _ in apart] for arg in ("--skip", test)]
        leaks = ["--leak-check", "full"] if name == "memcheck" else []
        under(tool, flags + leaks, packages, ["--test-threads=1", *skips])
        under(tool, flags + leaks, ["-p", "kernite-macros", "--test", "messages"], skips)
        for file, test, fault, _ in apart:
            under(tool, flags, ["-p", "kernite-cuda", "--test", file], ["--exact", test], fault)
    print(f"sanitize: no report, {time.monotonic() - start:.0f} s")


def left_out(name: str) -> list[str]:
    """The tests that the run under `name` leaves out, after a line that says each and why."""
    left = []
    for tools, why, tests in LEFT_OUT:
        if name in tools:
            print(f"{name} leaves out {', '.join(tests)}: {why}")
            left += tests
    return left


def host() -> None:
    """Runs every test of the workspace under each of the host's sanitizers, and under each tool of Valgrind where this
    machine has it, as GUIDE.md says to build and run them. A report ends the run, and prints."""
    (ROOT / "target").mkdir(exist_ok=True)
    (ROOT / "target/lsan.supp").write_text("".join(f"{line}\n" for line in LSAN))
    triple = TRIPLE.upper().replace("-", "_")
    for name, (runtime, variable, options, asks) in HOST.items():
        if (clang := clang_with(runtime)) is None:
            print(f"{name}: no clang here has LLVM's runtime for it: skipped; set CLANG to run it")
            continue
        flags = f"-Clink-arg=-fsanitize={name}"
        env = {f"CARGO_TARGET_{triple}_LINKER": clang, "RUSTFLAGS": flags, "RUSTDOCFLAGS": flags,
               variable: f"{options}:handle_segv=0:handle_sigfpe=0"}
        if asks:
            env["KERNITE_SANITIZE"] = asks
        every_test(name, env)
    valgrind = os.environ.get("VALGRIND") or shutil.which("valgrind")
    if valgrind is None:
        print("valgrind: no Valgrind here: skipped; set VALGRIND to run it")
    for tool in VALGRIND if valgrind else []:
        runner = f"{valgrind} --tool={tool} --error-exitcode=99 --vex-guest-chase=no"
        every_test(f"valgrind {tool}", {f"CARGO_TARGET_{triple}_RUNNER": runner})


def every_test(name: str, env: dict) -> None:
    """`cargo test` over the workspace, built for the host's triple in a target directory of its own, with the tests that
    the run under `name` leaves out skipped, in a SCOPE; its environment is `env`."""
    skips = [arg for test in left_out(name) for arg in ("--skip", test)]
    sh([*SCOPE, "cargo", "test", "-q", "--target", TRIPLE, "--target-dir", f"target/{name.split()[0]}", "--workspace",
        "--", *skips], env=env)


def clang_with(runtime: str) -> str | None:
    """`$CLANG`; or the clang of the newest LLVM in /usr/lib that has `runtime`'s library; or `None`."""
    if given := os.environ.get("CLANG"):
        return given
    library = f"lib/clang/*/lib/linux/libclang_rt.{runtime}-x86_64.a"
    have = [(int(llvm.name.removeprefix("llvm-")), llvm) for llvm in Path("/usr/lib").glob("llvm-[0-9]*")
            if next(llvm.glob(library), None)]
    return str(max(have)[1] / "bin/clang") if have else None


def under(tool: str, flags: list, cargo: list, tests: list, fault: str | None = None) -> None:
    """`cargo test` with `cargo`, and its tests with `tests`: every process it starts is under `tool` with `flags`, in a
    SCOPE of their own. Where `fault` names a kernel, its test passes and the tool reports one error, a fault of that
    kernel's."""
    start = time.monotonic()
    said = sh([*SCOPE, tool, *flags, "--require-cuda-init=no", "--error-exitcode", "1", "cargo", "test", "-q", *cargo,
               "--", *tests], capture=bool(fault), status=int(bool(fault)))
    print(said, end="")
    if fault and not all(part in said for part in [f"at {fault}+", "ERROR SUMMARY: 1 error\n", "ok. 1 passed"]):
        sys.exit(f"sanitize: the run above should pass its test and report one fault, of the kernel `{fault}`")
    print(f"{time.monotonic() - start:.0f} s")


def on_purpose() -> str:
    """The suppressions of the errors in ON_PURPOSE: a record for each place the function may be at in the host's stack,
    as a record's frames are matched one for one from the innermost."""
    records = []
    for function, errors in ON_PURPOSE.items():
        named = f".*[^0-9]{len(function)}{function}.*"
        for call, error in map(str.split, errors):
            api = "" if call == "*" else f"<api>{call}</api>"
            for depth in range(DEPTH):
                frames = "".join(f"<frame><func>{func}</func></frame>" for func in [".*"] * depth + [named])
                records.append(f"<record><kind>Api</kind><what>{api}<error>CUDA_ERROR_{error}</error></what>"
                               f"<hostStack>{frames}</hostStack></record>")
    body = "\n".join(records)
    return f'<?xml version="1.0" encoding="utf-8"?>\n<ComputeSanitizerOutput>\n{body}\n</ComputeSanitizerOutput>\n'


def compute_sanitizer() -> str:
    """Compute Sanitizer: `$COMPUTE_SANITIZER`, or `compute-sanitizer` on the path or in a toolkit under /usr/local;
    where there is none, the end of this script, which says where it looked."""
    if given := os.environ.get("COMPUTE_SANITIZER"):
        if os.access(given, os.X_OK):
            return given
        sys.exit(f"no Compute Sanitizer: COMPUTE_SANITIZER is {given}, which is no program")
    if found := shutil.which("compute-sanitizer"):
        return found
    toolkits = "/usr/local/*/compute-sanitizer/compute-sanitizer"
    if found := glob.glob(toolkits):
        return max(found, key=Path)
    sys.exit(f"no Compute Sanitizer: none on the path, nor at {toolkits}; COMPUTE_SANITIZER names another")


@target("publish")
def publish():
    """publishes each crate crates.io lacks at its version, one at a time, those it needs first

    A dry run of them all comes first, so that none goes up unless each builds as crates.io will have it.
    A run that crates.io stops, at its limit of uploads say, goes on where it stopped when run again."""
    packages = json.loads(sh(["cargo", "metadata", "-q", "--no-deps", "--format-version", "1"], capture=True,
                             echo=False))["packages"]
    versions = {p["name"]: p["version"] for p in packages if p["publish"] != []}
    needs = {p["name"]: [d["name"] for d in p["dependencies"] if d["name"] in versions]
             for p in packages if p["name"] in versions}
    left = [c for c in graphlib.TopologicalSorter(needs).static_order() if not published(c, versions[c])]
    if not left:
        print("crates.io has every crate at its version")
        return
    sh(["cargo", "publish", "--dry-run", *(arg for c in left for arg in ("-p", c))])
    for c in left:
        sh(["cargo", "publish", "-p", c])


def published(crate: str, version: str) -> bool:
    """Whether crates.io has this version of the crate, as its index says."""
    name = crate.lower()
    folder = {1: "1", 2: "2", 3: f"3/{name[0]}"}.get(len(name), f"{name[:2]}/{name[2:4]}")
    try:
        with urllib.request.urlopen(f"https://index.crates.io/{folder}/{name}") as index:
            return any(json.loads(line)["vers"] == version for line in index)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def main(args: list[str]) -> None:
    sys.stdout.reconfigure(line_buffering=True)
    for sig in signal.SIGTERM, signal.SIGHUP:
        signal.signal(sig, lambda signum, _: sys.exit(128 + signum))
    os.chdir(ROOT)
    names = []
    for arg in args:
        name, eq, value = arg.partition("=")
        if eq and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            os.environ[name] = value
        elif arg in TARGETS:
            names.append(arg)
        else:
            sys.exit(f"no target {arg!r}; ./make.py help lists them")
    for name in names or ["help"]:
        TARGETS[name]()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        sys.exit(130)
