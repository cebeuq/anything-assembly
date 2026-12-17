#!/usr/bin/env python3
"""Build everything the Qwen4-35B-A3B example runs: PTX -> cubins -> libqwen4_spec.so.

    python build.py                       # generate the PTX, assemble it, compile the engine
    python build.py --skip-gen            # assemble the .ptx files as they are on disk
    python build.py --only-cpp            # just the C++ engine
    python build.py --check-zero-spills   # also fail if any kernel spills registers to memory

Needs ptxas (CUDA toolkit or the nvidia-cuda-nvcc-cu12 wheel; AASM_PTXAS_BIN overrides the search), and for the
engine g++ with cuda.h (CUDA_HOME or CUDA_PATH; CXX overrides the compiler). Every step runs even when an earlier one
failed; the exit code is 1 if anything did.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Use the repo's own anything_assembly when this file is still inside the repo; a copied-out folder works without it.
_parents = Path(__file__).resolve().parents
if len(_parents) > 2 and (_parents[2] / "src" / "anything_assembly").is_dir():
    sys.path.insert(0, str(_parents[2] / "src"))

HERE = Path(__file__).resolve().parent
ARCH = "sm_86"
# generator -> the PTX it writes
GENERATORS = {
    "gen_ptx_sm86.py": "kernels_core_sm86.ptx",
    "gen_ptx_ops_sm86.py": "kernels_ops_sm86.ptx",
    "gen_ptx_batch_sm86.py": "kernels_batch_sm86.ptx",
    "gen_ptx_dflash_sm86.py": "kernels_dflash_sm86.ptx",
    "gen_ptx_prefill_sm86.py": "kernels_prefill_sm86.ptx",
}
ENGINE_SRC, ENGINE_LIB = "qwen4_spec_engine.cpp", "libqwen4_spec.so"

# The generators assemble their own PTX when ptxas is on PATH. Hide it from them: build.py does that step itself, once,
# and records the register counts.
_RUN_GENERATOR = """
import runpy, shutil, sys
which = shutil.which
shutil.which = lambda name, *a, **k: None if name == "ptxas" else which(name, *a, **k)
sys.path.insert(0, sys.argv[2])
script = sys.argv[1]
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
"""


def find_tool(name):
    """AASM_<NAME>_BIN, PATH, the usual CUDA folders, then pip packages."""
    try:
        from anything_assembly.worker.physics import find_tool as shared
        return shared(name)
    except ImportError:
        pass
    override = os.environ.get("AASM_" + name.upper() + "_BIN")
    if override:
        return override if os.access(override, os.X_OK) else None
    return shutil.which(name) or next(
        (str(d / "bin" / name) for d in cuda_dirs() if os.access(d / "bin" / name, os.X_OK)), None)


def cuda_dirs():
    dirs = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda", "/opt/cuda"]
    return [Path(d) for d in dirs if d and Path(d).is_dir()]


# ---------------------------------------------------------------- PTX

def generate(name):
    """Run one generator. Returns an error message or None."""
    script, ptx = HERE / name, HERE / GENERATORS[name]
    if not script.is_file():
        return f"{name} does not exist"
    started = time.time()
    r = subprocess.run([sys.executable, "-c", _RUN_GENERATOR, str(script), str(HERE)], cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        return f"{name} failed with exit code {r.returncode}:\n{(r.stdout + r.stderr).strip()}"
    # 2 s of slack: some file systems store whole seconds
    if not ptx.is_file() or ptx.stat().st_mtime < started - 2:
        return f"{name} ran but did not write {ptx.name}"
    return None


_KERNEL = re.compile(r"Compiling entry function '([^']+)'")
_PROPERTIES = re.compile(r"Function properties for '?([\w$.]+)'?")
_SPILL = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")
_REGS = re.compile(r"Used (\d+) registers")
_SMEM = re.compile(r"(\d+) bytes smem")
_ENTRY = re.compile(r"\.visible\s+\.entry\s+([\w$.%]+)")
_SPILL_WARNING = re.compile(r"warning\b.*\bspill\w*\b", re.IGNORECASE)


def visible_entries(source):
    source = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    return set(_ENTRY.findall(source))


def parse_ptxas(log):
    """{kernel: {registers, spill_store_bytes, spill_load_bytes, smem_bytes}} from ptxas -v -warn-spills."""
    kernels, cur = {}, None
    for line in log.splitlines():
        m = _KERNEL.search(line) or _PROPERTIES.search(line)
        if m:
            cur = kernels.setdefault(m[1], {"registers": None, "spill_store_bytes": None, "spill_load_bytes": None, "smem_bytes": 0})
            continue
        if cur is None or "spilled to local memory" in line:   # the warning repeats the numbers of the next info line
            continue
        if m := _SPILL.search(line):
            cur["spill_store_bytes"], cur["spill_load_bytes"] = int(m[1]), int(m[2])
        if m := _REGS.search(line):
            cur["registers"] = int(m[1])
            s = _SMEM.search(line)
            cur["smem_bytes"] = int(s[1]) if s else 0
    return kernels


def assemble(ptxas, ptx_name, check_zero_spills=False):
    """Assemble one PTX file. Returns a dict with ok, kernels, seconds, error."""
    ptx = HERE / ptx_name
    cubin = ptx.with_suffix(".cubin")
    tmp = ptx.with_suffix(".tmp.cubin")
    if not ptx.is_file():
        return {"ok": False, "error": f"{ptx_name} does not exist"}
    t0 = time.perf_counter()
    try:
        expected = visible_entries(ptx.read_text())
        r = subprocess.run([ptxas, f"-arch={ARCH}", "-O3", "-v", "-warn-spills", str(ptx), "-o", str(tmp)],
                           capture_output=True, text=True)
        log = r.stdout + "\n" + r.stderr
        if r.returncode != 0:
            return {"ok": False, "error": f"ptxas failed on {ptx_name} (exit code {r.returncode}):\n{log.strip()}"}
        kernels = parse_ptxas(log)
        missing = sorted(expected - kernels.keys())
        if not expected or missing:
            return {"ok": False, "error": f"{ptx_name}: missing ptxas entries: {', '.join(missing) or 'no visible entries'}"}
        unread = [k for k, v in kernels.items() if v["registers"] is None or v["spill_store_bytes"] is None]
        if not kernels or unread:
            return {"ok": False, "error": f"cannot read ptxas's register or spill report for {ptx_name}: {unread or 'no kernels'}"}
        if check_zero_spills:
            spills = spilling(kernels)
            warnings = [line.strip() for line in log.splitlines() if _SPILL_WARNING.search(line)]
            if spills or warnings:
                why = f"{', '.join(spills)} spill registers" if spills else "\n".join(warnings)
                return {"ok": False, "error": f"{ptx_name}: {why}", "kernels": kernels, "spill_warnings": warnings}
        os.replace(tmp, cubin)
    finally:
        tmp.unlink(missing_ok=True)
    return {"ok": True, "cubin": cubin.name, "seconds": round(time.perf_counter() - t0, 1), "kernels": kernels}


def spilling(kernels):
    return {k: v for k, v in kernels.items() if v["spill_store_bytes"] or v["spill_load_bytes"]}


# ---------------------------------------------------------------- SASS profile

def profile_cubin(path):
    """The shared profiler's report, from the package or the aasm command. None when neither is there."""
    for module in ("anything_assembly.primitives.sass_hmma", "anything_assembly.cli"):
        try:
            fn = __import__(module, fromlist=["profile_cubin_local"]).profile_cubin_local
        except (ImportError, AttributeError):
            continue
        return fn(path)
    aasm = shutil.which("aasm")
    if aasm is None:
        return None
    r = subprocess.run([aasm, "sass-profile", str(path), "--json"], capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"ok": False, "error": (r.stderr or r.stdout).strip()[-400:] or f"exit code {r.returncode}"}


def profile_summary(path):
    rep = profile_cubin(path)
    if rep is None:
        return None
    if not rep.get("ok"):
        return {"ok": False, "error": rep.get("error", "no reason given")}
    return {"ok": True, "kernel_count": rep.get("kernel_count"), "arch": rep.get("cubin_arch"), "sha256": rep.get("cubin_sha256"),
            "instructions": sum(s["insn_count"] for s in rep.get("sections", {}).values()),
            "hmma": rep.get("hmma_summary") or None, "nvdisasm_available": rep.get("nvdisasm_available")}


# ---------------------------------------------------------------- engine

def compile_engine():
    """Returns a dict with ok, command, error."""
    src, lib, tmp = HERE / ENGINE_SRC, HERE / ENGINE_LIB, HERE / "libqwen4_spec.tmp.so"
    if not src.is_file():
        return {"ok": False, "error": f"{ENGINE_SRC} does not exist"}
    cxx = shutil.which(os.environ.get("CXX") or "g++")
    if cxx is None:
        return {"ok": False, "error": "no C++ compiler: install g++ or set CXX"}
    cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", "-Wall", "-Wno-unused-result"]
    cmd += [f"-I{d / 'include'}" for d in cuda_dirs() if (d / "include" / "cuda.h").is_file()][:1]
    cmd += [str(src), "-o", str(tmp)]
    # libcuda.so comes with the driver; the toolkit has a stub to link against on hosts without one
    cmd += [f"-L{p}" for d in cuda_dirs() for p in (d / "lib64", d / "lib64" / "stubs") if p.is_dir()]
    cmd += ["-lcuda"]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            return {"ok": False, "command": cmd, "error": f"{' '.join(cmd)}\nexit code {r.returncode}:\n{(r.stdout + r.stderr).strip()[-6000:]}"}
        os.replace(tmp, lib)   # a process that has the old library loaded keeps it
    finally:
        tmp.unlink(missing_ok=True)
    return {"ok": True, "command": cmd, "seconds": round(time.perf_counter() - t0, 1),
            "warnings": [x for x in r.stderr.splitlines() if "warning:" in x]}


# ---------------------------------------------------------------- command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-gen", action="store_true", help="do not run the generators, use the .ptx files on disk")
    ap.add_argument("--skip-cpp", action="store_true", help="do not compile the engine")
    ap.add_argument("--only-cpp", action="store_true", help="compile the engine and nothing else")
    ap.add_argument("--check-zero-spills", action="store_true", help="fail if any kernel spills registers")
    ap.add_argument("--jobs", type=int, default=min(len(GENERATORS), os.cpu_count() or 1), metavar="N",
                    help="generators and ptxas runs at a time (default: %(default)s)")
    ap.add_argument("--report", metavar="FILE", help="write registers, spills, profiles and errors as JSON")
    args = ap.parse_args(argv)
    if args.only_cpp and (args.skip_cpp or args.check_zero_spills):
        ap.error("--only-cpp assembles no kernels, so it excludes --skip-cpp and --check-zero-spills")
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")

    errors, report = [], {"arch": ARCH, "cubins": {}}

    def fail(msg):
        errors.append(msg)
        print(f"ERROR: {msg}", file=sys.stderr, flush=True)

    if not args.only_cpp:
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            stale = set()
            if not args.skip_gen:
                for (name, ptx), err in zip(GENERATORS.items(), pool.map(generate, GENERATORS)):
                    if err:
                        stale.add(ptx)   # do not assemble an old PTX as if it were the new one
                        fail(err)
                    else:
                        print(f"generated {ptx}", flush=True)
            todo = [p for p in GENERATORS.values() if p not in stale]
            ptxas = find_tool("ptxas")
            if ptxas is None:
                fail("ptxas not found: install the CUDA toolkit or the nvidia-cuda-nvcc-cu12 wheel, or set AASM_PTXAS_BIN. No cubin was built.")
                todo = []
            for ptx, res in zip(todo, pool.map(lambda p: assemble(ptxas, p, args.check_zero_spills), todo)):
                report["cubins"][ptx] = res
                if not res["ok"]:
                    fail(res["error"])
                    continue
                ks, spills = res["kernels"], spilling(res["kernels"])
                top = max(ks, key=lambda k: ks[k]["registers"])
                print(f"{res['cubin']}: {len(ks)} kernels in {res['seconds']} s, at most {ks[top]['registers']} registers ({top}), "
                      f"{len(spills)} spilling", flush=True)
                for k, v in spills.items():
                    print(f"  SPILL {k}: {v['spill_store_bytes']} bytes stored, {v['spill_load_bytes']} bytes loaded, {v['registers']} registers")
                prof = res["profile"] = profile_summary(HERE / res["cubin"])
                if prof is None:
                    print("  no SASS profile: anything_assembly and the aasm command are not installed")
                elif not prof["ok"]:
                    fail(f"SASS profile of {res['cubin']}: {prof['error']}")
                else:
                    print(f"  {prof['instructions']} instructions" + (f", HMMA {json.dumps(prof['hmma'])[:300]}" if prof["hmma"] else "")
                          + ("" if prof["nvdisasm_available"] else " (no nvdisasm: control words only)"))

    if not args.skip_cpp:
        res = report["engine"] = compile_engine()
        if res["ok"]:
            print(f"{ENGINE_LIB}: compiled in {res['seconds']} s, {len(res['warnings'])} warnings")
            for w in res["warnings"]:
                print("  " + w)
        else:
            fail(res["error"])

    report["errors"] = errors
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(f"FAILED: {len(errors)} error(s)" if errors else "build OK", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
