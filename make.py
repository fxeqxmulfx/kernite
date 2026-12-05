#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Everything this repository runs, one target each.

    ./make.py check                 formatting, clippy, every test, the docs, the Lean proofs and certificates
    ./make.py fmt                   formats every crate
    ./make.py publish               publishes each crate crates.io lacks at its version, one at a time

An argument NAME=VALUE sets a variable in the environment of everything the targets run.
With no target, the targets are listed.
"""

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

TARGETS = {}


def target(name: str):
    """Registers a target; the first line of its docstring is its line in `help`."""
    def register(fn):
        TARGETS[name] = fn
        return fn
    return register


def sh(cmd: list, env: dict | None = None, capture: bool = False, echo: bool = True, cwd: Path | None = None) -> str:
    """Runs cmd, in cwd if one is given, in a process group of its own, killed if this script ends first. cmd failing
    ends this script with its status. Returns what it printed, stderr included, when capture is set."""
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
    if child.returncode:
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
    # Builds lean/, where a warning, a `sorry` say, and a theorem that rests on an axiom beyond Lean's own fail. elan
    # takes the toolchain that `lean-toolchain` names where lake runs.
    sh([lake, "build", "-q", "--wfail"], cwd=LEAN)
    certify(lake, certificates)


def certify(lake: str | Path, certificates: Path):
    """Checks with Lean, a few at a time, each certificate in certificates, and fails on one Lean refuses."""
    files = sorted(certificates.rglob("*.lean"))
    print(f"lake env lean, of {len(files)} certificates")
    if not files:
        sys.exit("no kernel wrote a certificate")

    def checked(file: Path) -> subprocess.CompletedProcess:
        return subprocess.run([lake, "env", "lean", file], cwd=LEAN, capture_output=True, text=True)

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
