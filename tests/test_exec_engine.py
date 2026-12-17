"""Native engine tests. Only a C11 compiler and the Python stdlib are needed."""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

RUNNER = Path(__file__).resolve().parents[1] / "runner"
CC = ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(RUNNER)]
LIBS = ["-ldl", "-lpthread", "-lm"]
IMAGE = bytes(range(127))  # exercises full blocks and two-block SHA padding
DIGEST = hashlib.sha256(IMAGE).hexdigest()

HARNESS = r"""
#include "aasm_exec_internal.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    unsigned char raw[65536];
    size_t n = fread(raw, 1, sizeof(raw), stdin);
    aasm_spec *s = NULL;
    if (aasm_abi_version() != AASM_ABI_VERSION) return 3;
    int rc = aasm_parse_spec(raw, n, argc == 1, &s);
    if (rc) {
        puts(aasm_last_error_v1());
        return rc == AASM_E_SPEC && !s ? 1 : 2;
    }
    for (uint32_t i = 0; i < s->buffer_count; i++) {
        const aasm_buffer *b = s->buffers + i;
        printf("%s %zu %zu\n", b->name, b->slice_bytes, b->bytes);
    }
    aasm_spec_free(s);
    if (argc > 1 && argv[1][0] == 'p') {
        aasm_plan_v1 *p;
        unsigned char image[127];
        for (unsigned i = 0; i < sizeof(image); i++) image[i] = (unsigned char)i;
        aasm_image_v1 img = {image, sizeof(image)};
        rc = aasm_plan_create_v1(raw, n, &img, 1, &p);
        if (rc) { puts(aasm_last_error_v1()); return 4; }
        aasm_binding_v1 *b;
        _Alignas(4096) unsigned char data[7][4096] = {{0}};
        aasm_span_v1 spans[7];
        for (int i = 0; i < 7; i++) spans[i] = (aasm_span_v1){(uintptr_t)data[i], 4096};
        spans[0].capacity_bytes = 1;
        if (aasm_bind_v1(p, spans, 7, &b) != AASM_E_BINDING || b) return 5;
        spans[0].capacity_bytes = 4096;
        spans[1].device_ptr = spans[0].device_ptr;
        if (aasm_bind_v1(p, spans, 7, &b) != AASM_E_BINDING || b) return 6;
        spans[1].device_ptr = (uintptr_t)data[1];
        if (aasm_bind_v1(p, spans, 7, &b)) return 7;
        aasm_plan_destroy_v1(p);
        if (aasm_enqueue_v1(b, 999) != AASM_E_CONTEXT) return 8;
        if (aasm_enqueue_v1(b, 42)) return 9;
        aasm_binding_destroy_v1(b);
    }
    return 0;
}
"""


def buffer(role="in", dtype="u8", shape=(3,), axis="static", alignment=16):
    return dict(role=role, dtype=dtype, shape=list(shape), axis=axis, alignment=alignment)


def spec():
    buffers = {
        "y": buffer("out", axis="step"),
        "x": buffer(axis="step"),
        "w": buffer("weight", "f16", (4, 8)),
        "s": buffer("state"),
        "io": buffer("inout"),
    }
    args = [["ptr", name, 0, 3] for name in ("y", "x", "s", "io", "w", "tmp")]
    args.extend([["step", 10], ["u32", "89abcdef"], ["tma", "w", [8, 4], [1, 1], 32]])
    launch = dict(image=0, entry="compute", kind="normal", grid=[1, 1, 1],
                  block=[32, 1, 1], smem=65536, args=args)
    second = dict(launch, entry="finish", kind="cooperative", smem=0, args=args[:1])
    return {
        "version": "aasm-exec/1",
        "contract": dict(version="aasm-contract/1", oracle="1" * 64, policy="2" * 64,
                         steps=2, buffers=buffers),
        "plan": dict(target="sm_90a", images=[DIGEST], scratch={"tmp": 3, "aux": 1},
                     launches=[launch, second]),
        "run": dict(device=0, mode="publish", graph=True, cache="displaced",
                    warmup=1, trials=3, checks=3),
    }


class TestExecEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="aasm-exec-")
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.parser = cls.work / "parser"
        cls.runner = cls.work / "aasm_run"
        cls.library = cls.work / "libaasm.so"
        lib = str(RUNNER / "libaasm.c")
        subprocess.run([*CC, "-O3", "-shared", "-fPIC", lib, "-o", str(cls.library), *LIBS], check=True)
        subprocess.run([*CC, "-x", "c", "-", lib, "-o", str(cls.parser), *LIBS],
                       input=HARNESS, text=True, check=True)
        subprocess.run([*CC, str(RUNNER / "aasm_run.c"), lib, "-o", str(cls.runner), *LIBS],
                       check=True)
        subprocess.run([*CC, "-shared", "-fPIC", "-x", "c", "-", "-o", str(cls.work / "libcuda.so.1")],
                       input=DRIVER, text=True, check=True)
        cls.env = os.environ.copy()
        cls.env.pop("TEST_FAULT", None)
        cls.env["DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"] = str(cls.work)
        (cls.work / (DIGEST + ".cubin")).write_bytes(IMAGE)
        for name, data in {"x": bytes(range(6)), "w": bytes(range(64)),
                           "s": b"ABC", "io": b"xyz"}.items():
            (cls.work / (name + ".bin")).write_bytes(data)

    def parse(self, obj, ok=True, program=False):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        args = [str(self.parser)] + (["program"] if program else [])
        p = subprocess.run(args, input=raw, capture_output=True, env=self.env)
        self.assertEqual(p.returncode, 0 if ok else 1, (p.stdout, p.stderr, raw[:300]))
        return p.stdout.decode()

    def reject(self, path, *values):
        for value in values:
            with self.subTest(path=path, value=value):
                obj = spec()
                target = obj
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                self.parse(obj, False)

    def test_cc_syntax(self):
        subprocess.run([*CC, "-fsyntax-only", "libaasm.c", "aasm_run.c"], cwd=RUNNER, check=True)

    def test_abi_errors_are_thread_local(self):
        lib = ctypes.CDLL(str(self.library))
        self.assertEqual(lib.aasm_abi_version(), 1)
        create = lib.aasm_plan_create_v1
        create.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint32,
                           ctypes.POINTER(ctypes.c_void_p)]
        create.restype = ctypes.c_int32
        lib.aasm_last_error_v1.restype = ctypes.c_char_p
        barrier = threading.Barrier(4)

        def error_for(i):
            key = f"duplicate_{i}"
            data = ('{"%s": 1, "%s": 2}' % (key, key)).encode()
            out = ctypes.c_void_p(1)
            rc = create(data, len(data), None, 0, ctypes.byref(out))
            barrier.wait(timeout=5)
            return rc, out.value, lib.aasm_last_error_v1()

        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, (rc, ptr, error) in enumerate(pool.map(error_for, range(4))):
                self.assertEqual(rc, -4)
                self.assertIsNone(ptr)
                self.assertIn(f"duplicate_{i}".encode(), error)

    def test_sizing_order_and_program_without_run(self):
        obj = spec()
        self.assertEqual(self.parse(obj).splitlines(), [
            "io 3 3", "s 3 3", "w 64 64", "x 3 6", "y 3 6", "aux 1 1", "tmp 3 3",
        ])
        del obj["run"]
        self.parse(obj, False)
        self.parse(obj, program=True)  # also validates lifetime, spans and stream context

    def test_strict_json_and_duplicate_decoded_keys(self):
        raw = json.dumps(spec()).encode()
        for invalid in (b"", b"[]", b"null", raw + b"\x00", raw + b"{}", raw[:-1] + b",}",
                        raw.replace(b'"steps": 2', b'"steps": 2, "st\\u0065ps": 3'),
                        raw.replace(b'"steps": 2', b'"steps": 02'),
                        raw.replace(b'"steps": 2', b'"steps": 2.0'),
                        raw.replace(b'"steps": 2', b'"steps": 2e0'),
                        raw.replace(b'"steps": 2', b'"steps": -1'),
                        raw.replace(b'"steps": 2', b'"steps": 18446744073709551616'),
                        raw.replace(b'"x":', b'"x": {}, "x":'), b"[" * 1024 + b"]" * 1024):
            self.parse(invalid, False)
        self.parse(raw.replace(b'"steps"', b'"st\\u0065ps"'))

    def test_unknown_and_missing_fields(self):
        for path in ([], ["contract"], ["contract", "buffers", "x"], ["plan"],
                     ["plan", "launches", 0], ["run"]):
            obj = spec()
            target = obj
            for key in path:
                target = target[key]
            target["extra"] = True
            self.parse(obj, False)
            del target["extra"]
            del target[next(iter(target))]
            self.parse(obj, False)

    def test_shapes_dtypes_and_overflow(self):
        p = ["contract", "buffers", "x"]
        self.reject(p + ["shape"], [0], [True], [1] * 9, [2**32], [2**31, 2**31, 8], [2**30, 2**22])
        self.reject(p + ["alignment"], 0, 3, 2048, 8192)
        self.reject(p + ["role"], "scratch", "input")
        self.reject(p + ["axis"], "token")
        self.reject(p + ["dtype"], "fp16", "uint8")
        for key in ("w", "s"):
            self.reject(["contract", "buffers", key, "axis"], "step")
        self.reject(["contract", "oracle"], "", "F" * 64, "0" * 65)
        self.reject(["contract", "policy"], "0" * 63, None)
        self.reject(["contract", "steps"], 0, 2**32)
        self.reject(["plan", "scratch"], {"x": 4}, {"foo": 0}, {"../foo": 32})
        sizes = {"u8": 1, "i8": 1, "u16": 2, "i16": 2, "u32": 4, "i32": 4,
                 "u64": 8, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8,
                 "e4m3fn": 1, "e5m2": 1, "bool": 1}
        obj = spec()
        obj["contract"]["buffers"].update({k: buffer(dtype=k, shape=()) for k in sizes})
        rows = self.parse(obj).splitlines()
        for name, size in sizes.items():
            self.assertIn(f"{name} {size} {size}", rows)

    def test_launch_and_pointer_slice_bounds(self):
        self.reject(["plan", "target"], "90a", "sm_9", "sm_9000", "sm_90x")
        self.reject(["plan", "images"], [], ["hello"], ["A" * 64])
        self.reject(["plan", "launches"], [])
        p = ["plan", "launches", 0]
        self.reject(p + ["image"], 1, -1)
        self.reject(p + ["entry"], "bad/name", "0entry")
        self.reject(p + ["grid"], [1], [0, 1, 1], [1, 65536, 1], [2**31, 1, 1])
        self.reject(p + ["block"], [1, 1, 65], [1024, 2, 1])
        self.reject(p + ["kind"], "async")
        self.reject(p + ["smem"], 2**32)
        self.reject(p + ["args", 0], ["ptr", "none", 0, 3], ["ptr", "y", 3, 0],
                    ["ptr", "x", 1, 3], ["ptr", "x", 0, 6], ["ptr", "aux", 1, 1],
                    ["ptr", "x", 2**64 - 1, 1], ["ptr", "x", 1, 2**64 - 1],
                    ["ptr", "y", 0], ["ptr", "y", 0, 3, 0], ["step", 2**32 - 1])

    def test_exact_scalar_encoding(self):
        args = ["plan", "launches", 0, "args"]
        obj = spec()
        for tag in ("u32", "i32", "f32", "u64", "i64", "f64"):
            bits = "f" * (int(tag[1:]) // 4)
            obj["plan"]["launches"][0]["args"].append([tag, bits])
            self.reject(args + [0], [tag, bits[:-1]], [tag, bits.upper()], [tag, 1])
        self.parse(obj)

    def test_tma(self):
        p = ["plan", "launches", 0, "args", 8]
        self.reject(p, ["tma", "w", [8], [1], 0], ["tma", "w", [8, 4], [1], 0],
                    ["tma", "w", [7, 4], [1, 1], 0], ["tma", "w", [257, 4], [1, 1], 0],
                    ["tma", "w", [8, 4], [1, 0], 0], ["tma", "w", [8, 4], [1, 9], 128],
                    ["tma", "w", [8, 4], [1, 1], 16], ["tma", "w", [64, 4], [1, 1], 32])
        self.reject(["contract", "buffers", "w", "alignment"], 8)
        self.reject(["contract", "buffers", "w", "shape"], [4, 7])
        self.reject(["plan", "target"], "sm_86")

    def test_measurement_policy(self):
        self.reject(["run", "checks"], 0, 2, 4, 2**32)
        self.reject(["run", "trials"], 0, 1)
        self.reject(["run", "mode"], "search")
        self.reject(["run", "graph"], 1, "yes")
        self.reject(["run", "cache"], "cold")
        for mode in ("verify", "bench"):
            obj = spec()
            obj["run"].update(mode=mode, checks=1)
            self.parse(obj)
            obj["run"]["checks"] = 4
            self.parse(obj, False)

    def execute(self, obj, fault="", legacy=None, ipc=False, extra=()):
        with tempfile.TemporaryDirectory(dir=self.work) as temp:
            out = Path(temp)
            path = out / "spec.json"
            path.write_text(json.dumps(obj))
            if legacy:
                image = str(self.work / (DIGEST + ".cubin"))
                args = [legacy, "0", "-", image, "legacy",
                        "verify", "1", "1", "1", "32", "1", "1", "0", "0", "0", "0", "1",
                        "3", "-", "--in-file", str(self.work / "x.bin")]
                if ipc:
                    args[-2:] = ["--in-ipc", "00" * 64 + ":6"]
                if legacy == "bench-ab":
                    args = [legacy, "0", "-", image, "legacy", "1", "32", image, "legacy",
                            "1", "32", "0", "0", "2", "2", "3", *args[-2:]]
            else:
                args = ["exec", str(path), "--images-dir", str(self.work), "--fixtures-dir",
                        str(self.work), "--out-dir", str(out)]
            p = subprocess.run([str(self.runner), *args, *extra], capture_output=True, text=True,
                               env={**self.env, "TEST_FAULT": fault})
            self.assertIn(p.returncode, (0, 1, 2), (p.stdout, p.stderr))
            verdict = json.loads(p.stdout)
            self.assertEqual(verdict["ok"], p.returncode == 0)
            self.assertEqual(verdict["verdict"], ("PASS", "FAIL", "ERROR")[p.returncode])
            return verdict, {f.name: f.read_bytes() for f in out.glob("*.bin")}

    def test_fixture_sizes_and_image_digest(self):
        obj = spec()
        obj["contract"]["buffers"]["x"]["shape"] = [4]
        self.assertEqual(self.execute(obj)[0]["stage"], "fixture_size")
        damaged = self.work / ("0" * 64 + ".cubin")
        damaged.write_bytes(IMAGE)
        obj = spec()
        obj["plan"]["images"] = ["0" * 64]
        result, _ = self.execute(obj)
        self.assertEqual(result["verdict"], "ERROR")
        self.assertIn("SHA-256", result["detail"])

    def test_private_ipc_and_bench_ab(self):
        for command in ("eval", "bench-ab"):
            result, _ = self.execute(None, legacy=command, ipc=True)
            self.assertTrue(result["ok"], result)
            if command == "bench-ab":
                self.assertEqual(len(result["a_ms"]), 2)
                self.assertEqual(len(result["b_ms"]), 2)
            result, _ = self.execute(None, "mutate", command, ipc=True)
            self.assertEqual(result["stage"], "input_immutability", result)

    def test_publish_graph_step_and_state(self):
        result, outputs = self.execute(spec())
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["checked_trials"], [0, 1, 2])
        self.assertEqual(result["trial_ms"], [3, 1, 2])
        self.assertEqual(result["median_ms"], 2)
        self.assertEqual(set(result["output_hashes"]), {"y", "io", "s"})
        expected = {"y": bytes([11, 12, 13, 15, 16, 17]), "io": b"zyz", "s": b"CBC"}
        for name, data in expected.items():
            for suffix in ("", ".0", ".1", ".2"):
                self.assertEqual(outputs[name + suffix + ".bin"], data)
        self.assertEqual(len(outputs), 12)

    def test_launch_resources_and_limits(self):
        obj = spec()
        result, _ = self.execute(obj)
        self.assertEqual(result["launches"], [
            dict(entry=name, block_threads=32, registers=37, static_bytes=1024,
                 dynamic_bytes=dynamic, local_bytes=12, active_blocks_per_sm=resident)
            for name, dynamic, resident in (("compute", 65536, 2), ("finish", 0, 1))
        ])
        self.assertNotIn("persist_l2", result)
        for fault in ("no_occupancy", "normal_residency", "no_optin", "optin_failure"):
            self.assertEqual(self.execute(obj, fault)[0]["stage"], "plan")
        obj["plan"]["launches"][1]["kind"] = "normal"
        result, _ = self.execute(obj, "no_occupancy")
        self.assertTrue(result["ok"], result)
        self.assertIsNone(result["launches"][0]["active_blocks_per_sm"])
        for smem in (65537, 2**31 - 1):
            obj["plan"]["launches"][0]["smem"] = smem
            self.assertIn("shared memory", self.execute(obj)[0]["detail"])

    def test_maximum_optin_once_per_function(self):
        obj = spec()
        obj["run"]["graph"] = False
        launches = obj["plan"]["launches"]
        launches.insert(0, dict(launches[0], smem=49152))
        result, _ = self.execute(obj)
        self.assertTrue(result["ok"], result)
        self.assertEqual([l["dynamic_bytes"] for l in result["launches"]], [49152, 65536, 0])

    def test_persist_l2(self):
        obj = spec()
        extra = ("--persist-l2", "w,16,32,128")
        self.assertEqual(self.execute(obj, extra=extra)[0]["stage"], "cli")
        obj["run"]["cache"] = "deployment"
        for graph in (False, True):
            obj["run"]["graph"] = graph
            result, _ = self.execute(obj, extra=extra)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["persist_l2"], dict(buffer="w", offset=16, bytes=32,
                                                       budget=128, actual_bytes=12, hit_ratio=0.375))
        for fault in ("no_l2_api", "zero_l2", "stream_error", "node_error", "launch"):
            self.assertEqual(self.execute(obj, fault, extra=extra)[0]["verdict"], "ERROR")
        self.assertTrue(self.execute(obj, "no_l2_api")[0]["ok"])
        for bad in ("y,0,1,1", "s,0,1,1", "tmp,0,1,1", "unknown,0,1,1", "w,0,0,1", "w,0,1,0",
                    "w,63,2,1", "w,1,18446744073709551615,1", "w,-1,1,1", "w,0,1,2,x", "w,0,1"):
            self.assertEqual(self.execute(obj, extra=("--persist-l2", bad))[0]["stage"], "cli")
        self.assertEqual(self.execute(obj, extra=("--persist-l2", "w,0,64,1"))[0]["stage"], "persist_l2")
        self.assertEqual(self.execute(obj, extra=extra * 2)[0]["stage"], "cli")

    def probe(self, *args, fault="", ok=True):
        command = [str(self.runner), "probe", "0", str(self.work / (DIGEST + ".cubin")), *args]
        p = subprocess.run(command, capture_output=True, text=True, timeout=5,
                           env={**self.env, "TEST_FAULT": fault})
        self.assertEqual(p.returncode, 0 if ok else 2, (p.stdout, p.stderr))
        return json.loads(p.stdout)

    def test_probe_soak_precision_and_checksum(self):
        profile = self.probe()
        self.assertEqual(profile["soak_ms"], 0)
        m = profile["measured"]
        self.assertEqual(m["fp32_to_fp16_ratio"], 0.5)
        self.assertAlmostEqual(m["tensor_i8_i32_tops"], 10 * 4 * 8 * 4097 * 131072 / 1e9, places=5)
        self.assertIsNone(m["tensor_fp8_f32_tflops"])
        hot = self.probe("--soak-ms", "12", fault="soak")
        self.assertEqual(hot["soak_ms"], 12)
        self.assertGreater(hot["measured"]["tensor_fp8_f32_tflops"], 0)
        legacy = self.probe("--soak-ms", "0", fault="legacy_probe")
        self.assertIsNone(legacy["measured"]["tensor_i8_i32_tops"])
        self.assertGreater(legacy["measured"]["tensor_f16_f16_tflops"], 0)
        for fault in ("stationary", "missing_lane"):
            self.assertEqual(self.probe(fault=fault, ok=False)["stage"], "mma_checksum")
        for fault in ("symbol_error", "zero_time"):
            self.assertFalse(self.probe(fault=fault, ok=False)["ok"])

    def test_probe_arguments(self):
        for args in (("--bad", "1"), ("--soak-ms",), ("--soak-ms", "0", "--soak-ms", "1"),
                     *(("--soak-ms", s) for s in ("-1", "+1", "1a", "60001", "18446744073709551616"))):
            self.assertEqual(self.probe(*args, ok=False)["stage"], "cli")

    def test_probes_in_runner_stamp(self):
        from anything_assembly import bare_metal

        def compile_runner(cmd, **kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"binary")
            return subprocess.CompletedProcess(cmd, 0, stderr="")

        with tempfile.TemporaryDirectory(dir=self.work) as tmp:
            src, out = Path(tmp), Path(tmp) / "bin"
            for name in bare_metal.RUNNER_SOURCES:
                (src / name).write_text(name)
            probes = src / "probes.ptx"
            probes.write_text("first")
            with mock.patch.object(bare_metal, "runner_source_dir", return_value=src), \
                    mock.patch.object(bare_metal.physics, "user_bin_dir", return_value=out), \
                    mock.patch.object(bare_metal.subprocess, "run", side_effect=compile_runner):
                self.assertTrue(bare_metal.ensure_runner()["built"])
                first = (out / "build.json").read_bytes()
                self.assertFalse(bare_metal.ensure_runner()["built"])
                probes.write_text("second")
                self.assertTrue(bare_metal.ensure_runner()["ok"])
                self.assertNotEqual(first, (out / "build.json").read_bytes())
                self.assertEqual((out / probes.name).read_text(), "second")
                (out / probes.name).unlink()
                self.assertTrue(bare_metal.ensure_runner()["ok"])
                self.assertEqual((out / probes.name).read_text(), "second")

    def test_sampling_and_unavailable_metadata(self):
        obj = spec()
        obj["run"].update(graph=False, mode="bench", checks=1, cache="deployment")
        result, outputs = self.execute(obj)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["checked_trials"]), 1)
        self.assertEqual(len(outputs), 6)
        for fault in ("metadata", "residency", "mismatch", "zero_time", "launch"):
            with self.subTest(fault=fault):
                result, _ = self.execute(obj, fault)
                self.assertEqual(result["verdict"], "ERROR", result)
        obj["run"]["checks"] = 5
        self.assertEqual(self.execute(obj)[0]["stage"], "spec")

    def hot(self, fault="", **over):
        obj = spec()
        obj["run"].update(cache="deployment", soak_ms=30, window_ms=50, **over)
        return self.execute(obj, fault)[0]

    def test_hot_window(self):
        for graph in (True, False):
            result = self.hot(graph=graph)
            self.assertTrue(result["ok"], result)
            hot = result["hot"]
            self.assertGreaterEqual(hot["window_ms"], 50)
            self.assertGreaterEqual(hot["calls"], 16)
            self.assertLess(hot["begin_unix"], hot["end_unix"])
        # a call that trusts what the previous one left behind is caught by the scrub
        for fault, stage in (("skip_late", "determinism"), ("mutate_late", "input_immutability"), ("over_late", "canary")):
            with self.subTest(fault=fault):
                self.assertTrue(self.execute(spec(), fault)[0]["ok"])  # cold trials alone do not see it
                self.assertEqual(self.hot(fault)["stage"], stage)
        obj = spec()
        obj["run"]["soak_ms"] = 30  # only valid together with window_ms
        self.parse(obj, False)
        self.assertNotIn("hot", self.execute(spec())[0])

    def test_hot_displacement_scrub_and_shadow(self):
        obj = spec()
        obj["run"].update(soak_ms=0, window_ms=50)
        result, _ = self.execute(obj, "check_scrub")
        self.assertTrue(result["ok"], result)
        result, files = self.execute(obj, "bad_shadow")
        self.assertEqual(result["stage"], "determinism")
        self.assertNotEqual(files["y.drift_a.bin"], files["y.drift_b.bin"])
        self.assertTrue(self.execute(spec(), "no_async")[0]["ok"])
        self.assertEqual(self.execute(obj, "no_async")[0]["stage"], "hot")
        self.reject(["run", "window_ms"], 50)
        for soak, window in ((0, 49), (60001, 50), (True, 50), (0, 60001)):
            obj["run"].update(soak_ms=soak, window_ms=window)
            self.parse(obj, False)

    def test_hot_fp64_scrub_with_l2(self):
        obj = spec()
        obj["contract"]["buffers"]["y"] = buffer("out", "f64", (1,), axis="step")
        for launch in obj["plan"]["launches"]:
            launch["args"][0][3] = 8
        obj["run"].update(cache="deployment", soak_ms=0, window_ms=50)
        result, files = self.execute(obj, "fp64", extra=("--persist-l2", "w,16,32,128"))
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(files["y.bin"]), 16)

    def test_guard_poison_immutability_and_legacy_verdicts(self):
        for fault, stage in (("tail", "determinism"), ("under", "canary"), ("over", "canary"),
                             ("mutate", "input_immutability"), ("weight", "input_immutability"),
                             ("scratch", "canary"), ("state", "canary"), ("io", "canary"),
                             ("late", "determinism")):
            with self.subTest(fault=fault):
                result, files = self.execute(spec(), fault)
                self.assertEqual((result["verdict"], result["stage"]), ("FAIL", stage), result)
                pairs = [n for n in files if n.endswith(".drift_a.bin")]
                self.assertEqual(bool(pairs), stage == "determinism")  # both versions are kept for the referee
                for n in pairs:
                    self.assertNotEqual(files[n], files[n.replace("drift_a", "drift_b")])
        for cmd in ("eval", "run"):
            self.assertTrue(self.execute(None, legacy=cmd)[0]["ok"])
            for fault in ("tail", "mutate", "over"):
                self.assertEqual(self.execute(None, fault, cmd)[0]["verdict"], "FAIL")


# A CPU driver for exercising the real loader, engine and CLI. Unsupported
# operations abort instead of letting an untested CUDA call silently pass.
DRIVER = r"""
#include "cuda_min.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#define CTX ((CUcontext)7)
#define COMPUTE ((CUfunction)10)
#define FINISH ((CUfunction)11)
#define LEGACY ((CUfunction)12)
#define FLUSH ((CUfunction)13)
#define EMPTY ((CUfunction)14)
#define COPY ((CUfunction)15)
#define FMA ((CUfunction)16)
#define MMA32 ((CUfunction)17)
#define MMA16 ((CUfunction)18)
#define MMA8 ((CUfunction)19)
#define FP8 ((CUfunction)20)
static int fault(const char *name) {
    const char *s = getenv("TEST_FAULT");
    return s && !strcmp(s, name);
}
static int capture, running, measured, flushed, displaced, loaded, optin;
static int probing, batch, batch_ms, warm_ms[4], tensor_index;
static size_t limit = 5;
static int policy, resets, node_attrs;
static void *window_base;
static void restored(void) {
    assert(limit == 5 && !policy && resets == 1);
}
static int cuCtxGetLimit(size_t *out, int which) {
    assert(which == 6);
    if (limit == 5) assert(!atexit(restored));
    *out = limit;
    return 0;
}
static int cuCtxSetLimit(int which, size_t bytes) {
    assert(which == 6 && (bytes == 16 || bytes == 5));
    if (bytes == 5) assert(!policy && resets == 1);
    limit = bytes == 5 ? 5 : fault("zero_l2") ? 0 : 12;
    return 0;
}
static int cuCtxResetPersistingL2Cache(void) { assert(!policy); resets++; return 0; }
static int cuStreamGetAttribute(CUstream st, int id, aasm_attr *attr) {
    assert(st == (CUstream)42 && id == 1 && !policy);
    memset(attr, 0, sizeof(*attr));
    attr->accessPolicyWindow.num_bytes = 11;
    return 0;
}
static int cuStreamSetAttribute(CUstream st, int id, const aasm_attr *attr) {
    assert(st == (CUstream)42 && id == 1 && limit == 12);
    aasm_window w = attr->accessPolicyWindow;
    if (policy) {
        assert(w.num_bytes == 11 && !w.base_ptr);
        policy = 0;
    } else {
        assert(w.num_bytes == 32 && w.hitRatio == 0.375f && w.hitProp == 2 && w.missProp == 0);
        if (fault("stream_error")) return 1;
        window_base = w.base_ptr;
        policy = 1;
    }
    return 0;
}
static int cuGraphGetNodes(CUgraph g, CUgraphNode *nodes, size_t *n) {
    assert(g && policy && !capture);
    if (nodes) {
        assert(*n == 4);
        for (unsigned i = 0; i < *n; i++) nodes[i] = (CUgraphNode)(uintptr_t)(i+1);
    }
    *n = 4;
    return 0;
}
static int cuGraphNodeGetType(CUgraphNode node, int *type) {
    assert(node); *type = 0; return 0;
}
static int cuGraphKernelNodeSetAttribute(CUgraphNode node, int id, const aasm_attr *attr) {
    assert(node && id == 1 && attr->accessPolicyWindow.base_ptr == window_base);
    node_attrs++;
    return fault("node_error");
}
static int unused(void) { abort(); }
static int cuInit(unsigned flags) { assert(!flags); return 0; }
static int cuGetErrorName(int err, const char **name) { (void)err; *name = "TEST_ERROR"; return 0; }
static int cuGetErrorString(int err, const char **s) { return cuGetErrorName(err, s); }
static int cuCtxGetCurrent(CUcontext *out) { *out = CTX; return 0; }
static int cuCtxGetDevice(CUdevice *dev) { *dev = 0; return 0; }
static int cuCtxCreate(CUcontext *ctx, unsigned flags, CUdevice dev) {
    assert(!flags && !dev); *ctx = CTX; return 0;
}
static int cuCtxDestroy(CUcontext ctx) { assert(ctx == CTX && !loaded); return 0; }
static int cuDeviceGet(CUdevice *dev, int i) { *dev = i; return 0; }
static int cuDeviceGetName(char *name, int n, CUdevice dev) {
    assert(n > 5 && !dev); strcpy(name, "test"); probing = 1; return 0;
}
static int cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) { assert(!dev); memset(uuid, 0, 16); return 0; }
static int cuDeviceTotalMem(size_t *bytes, CUdevice dev) { assert(!dev); *bytes = 1u << 30; return 0; }
static int cuDeviceGetAttribute(int *v, int attr, CUdevice d) {
    assert(!d);
    if (attr == 97 && fault("no_optin")) return CUDA_ERROR_INVALID_VALUE;
    *v = attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? 9 :
         attr == CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK ? 49152 :
         attr == CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN ? 66560 :
         attr == 108 ? 16 : attr == 109 ? 48 : attr == 38 ? 1024 :
         attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? fault("mismatch") : 1;
    return 0;
}
static int cuPointerGetAttribute(void *out, int attr, CUdeviceptr p) {
    assert(attr == CU_POINTER_ATTRIBUTE_CONTEXT && p); *(CUcontext *)out = CTX; return 0;
}
static int cuModuleLoadData(CUmodule *out, const void *img) {
    assert(img); *out = (CUmodule)1; loaded++; return 0;
}
static int cuModuleLoadDataEx(CUmodule *out, const void *img, unsigned n, int *opts, void **values) {
    assert(!n && !opts && !values); return cuModuleLoadData(out, img);
}
static int cuModuleUnload(CUmodule m) { assert(m); loaded--; return 0; }
static int cuModuleGetFunction(CUfunction *out, CUmodule m, const char *name) {
    assert(m);
    if (probing) {
        if (!strcmp(name, "probe_mma_s8_s32") && fault("symbol_error")) return 700;
        if ((!strcmp(name, "probe_mma_s8_s32") && fault("legacy_probe")) ||
            (!strcmp(name, "probe_mma_fp8_f32") && !fault("soak"))) return CUDA_ERROR_NOT_FOUND;
        *out = !strcmp(name,"probe_empty") ? EMPTY : !strcmp(name,"probe_bw_copy") ? COPY :
               !strcmp(name,"probe_fma_fp32") ? FMA : !strcmp(name,"probe_mma_f16_f32") ? MMA32 :
               !strcmp(name,"probe_mma_f16_f16") ? MMA16 : !strcmp(name,"probe_mma_s8_s32") ? MMA8 : FP8;
        return 0;
    }
    *out = !strcmp(name,"compute") ? COMPUTE : !strcmp(name,"finish") ? FINISH :
           !strcmp(name,"legacy") ? LEGACY : FLUSH;
    return 0;
}
static int cuFuncGetAttribute(int *value, int attr, CUfunction f) {
    assert(f);
    *value = attr == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ? 1024 :
             attr == CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES ? 1024 :
             attr == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES ? 12 :
             attr == CU_FUNC_ATTRIBUTE_NUM_REGS ? 37 : 48128;
    return 0;
}
static int cuFuncSetAttribute(CUfunction f, int attr, int n) {
    assert(f == COMPUTE && attr == 8 && n == 65536 && !capture && !optin);
    optin++;
    return fault("optin_failure");
}
static int cuFuncGetParamInfo(CUfunction f, size_t i, size_t *offset, size_t *size) {
    if (i >= (f == COMPUTE ? 9u : 1u)) return CUDA_ERROR_INVALID_VALUE;
    *offset = i * 8;
    *size = fault("metadata") ? 2 : i == 8 ? 128 : i >= 6 ? 4 : 8;
    return 0;
}
static int cuOccupancyMaxActiveBlocksPerMultiprocessor(int *n, CUfunction f, int threads, size_t smem) {
    assert(f && threads == 32);
    if (f == COMPUTE) {
        assert(optin == 1 && (smem == 65536 || smem == 49152));
        *n = fault("normal_residency") ? 0 : 2;
    } else {
        assert(!smem);
        *n = !fault("residency");
    }
    return 0;
}
static int cuTensorMapEncodeTiled(CUtensorMap *t, int type, uint32_t rank, void *ptr,
    const uint64_t *dim, const uint64_t *pitch, const uint32_t *box, const uint32_t *stride,
    int interleave, int swizzle, int promotion, int oob) {
    assert(!capture && !((uintptr_t)t % 128) && type == 6 && rank == 2);
    assert(dim[0] == 8 && dim[1] == 4 && pitch[0] == 16 && box[0] == 8 && stride[1] == 1);
    assert(!interleave && swizzle == 1 && !promotion && !oob);
    t->opaque[0] = (uintptr_t)ptr; return 0;
}
/* Exercise versioned dlsym fallback, independently of cuGetProcAddress. */
int cuMemAlloc_v2(CUdeviceptr *ptr, size_t n) {
    if (probing && n == (128u << 20)) n = 1;  /* bandwidth probe is a no-op */
    else if (probing) assert(n == 4 * 4 * 256);
    assert(!capture && !running); *ptr = (uintptr_t)malloc(n); return *ptr ? 0 : 2;
}
static unsigned char shared[6] = {0,1,2,3,4,5};
static int mapped;
static int cuIpcOpenMemHandle(CUdeviceptr *p, CUipcMemHandle h, unsigned flags) {
    assert(!h.reserved[0] && flags && !mapped); *p = (uintptr_t)shared; mapped = 1; return 0;
}
static int cuMemGetAddressRange(CUdeviceptr *base, size_t *n, CUdeviceptr p) {
    assert(mapped && p == (uintptr_t)shared); *base = p; *n = sizeof(shared); return 0;
}
static int cuIpcCloseMemHandle(CUdeviceptr p) {
    assert(mapped && p == (uintptr_t)shared); mapped = 0; return 0;
}
static int cuMemFree(CUdeviceptr p) {
    assert(!policy && limit == 5);
    free((void *)(uintptr_t)p);
    return 0;
}
static int cuMemcpyHtoD(CUdeviceptr p, const void *src, size_t n) {
    assert(!running); memcpy((void *)(uintptr_t)p, src, n); return 0;
}
static int cuMemcpyDtoH(void *dst, CUdeviceptr p, size_t n) {
    assert(!running); memcpy(dst, (const void *)(uintptr_t)p, n); return 0;
}
static int cuMemsetD32(CUdeviceptr p, unsigned x, size_t n) {
    assert(!running);
    if (probing && n == (32u << 20)) return 0;
    for (size_t i = 0; i < n; i++) ((unsigned *)(uintptr_t)p)[i] = x;
    return 0;
}
static int cuMemsetD32Async(CUdeviceptr p, unsigned x, size_t n, CUstream st) { assert(st == (CUstream)42); return cuMemsetD32(p, x, n); }
static unsigned tail_bytes;
static int cuMemsetD8Async(CUdeviceptr p, unsigned char x, size_t n, CUstream st) {
    assert(st == (CUstream)42 && !running && n == 1);
    memset((void *)(uintptr_t)p, x, n);
    tail_bytes++;
    return 0;
}
static int cuMemcpyDtoDAsync(CUdeviceptr d, CUdeviceptr p, size_t n, CUstream st) {
    assert(st == (CUstream)42 && !running);
    memcpy((void *)(uintptr_t)d, (const void *)(uintptr_t)p, n);
    if (fault("bad_shadow") && n == 6) *(unsigned char *)(uintptr_t)d ^= 1;
    return 0;
}
static int cuStreamGetCtx(CUstream st, CUcontext *ctx) {
    *ctx = st == (CUstream)42 ? CTX : NULL; return 0;
}
static int cuStreamCreate(CUstream *out, unsigned flags) {
    assert(flags == 1); *out = (CUstream)42; return 0;
}
static int cuStreamDestroy(CUstream st) { assert(st); return 0; }
static int cuStreamSynchronize(CUstream st) { (void)st; assert(!capture && !running); return 0; }
static int cuEventCreate(CUevent *ev, unsigned flags) { assert(!flags); *ev = (CUevent)1; return 0; }
static int cuEventRecord(CUevent ev, CUstream st) {
    assert(ev && st && !capture);
    if (!running) {
        assert(!displaced || flushed);
        flushed = 0;
        batch = batch_ms = 0;
        if (fault("check_scrub") && measured >= 3) {
            assert(tail_bytes == 6);  /* y[4:6], tmp[0:3], aux[0] */
            tail_bytes = 0;
        }
    }
    running = !running; return 0;
}
static int cuEventSynchronize(CUevent ev) { assert(ev && !running); return 0; }
static int cuEventDestroy(CUevent ev) { assert(ev); return 0; }
static int cuEventElapsedTime(float *ms, CUevent start, CUevent end) {
    assert(start && end && !running);
    if (batch_ms) {
        if (batch == 10) assert(!fault("soak") || warm_ms[tensor_index] >= 12);
        else {
            assert(batch == 3 || batch == 8);
            warm_ms[tensor_index] += batch_ms;
        }
        *ms = (float)batch_ms;
        return 0;
    }
    *ms = fault("zero_time") ? 0 : (float)((measured + 2) % 3 + 1); measured++; return 0;
}
typedef struct { CUfunction f; unsigned char *p[6]; uint32_t step; } call;
static call graph[4];
static unsigned count;
static int run(call c) {
    unsigned char *y = c.p[0], *x = c.p[1];
    assert(loaded && !mapped && x != shared && !shared[0]);
    if (fault("launch")) return 700;
    static unsigned total;
    int late = ++total > 400;  /* only the hot window launches this often */
    if (fault("skip_late") && late) return 0;  /* trusts what the last call left behind */
    if (c.f == FINISH) { y[0]++; y[1]++; y[2]++; return 0; }
    if (fault("fp64")) {
        uint64_t bits;
        memcpy(&bits, y, 8);
        assert((bits & UINT64_C(0x7ff8000000000000)) == UINT64_C(0x7ff8000000000000));
        memset(y, 0, 8);
    }
    for (int i = 0; i < (fault("tail") ? 2 : 3); i++) y[i] = x[i] + c.step;
    if (fault("under")) y[-1]++;
    if (fault("over") || (fault("over_late") && total == 403)) y[3]++;
    if (fault("mutate") || (fault("mutate_late") && late)) x[0] |= 128;
    if (fault("late") && measured == 2 && running) y[0]++;
    if (c.f == COMPUTE) {
        if (policy) assert(c.p[4] + 16 == window_base);
        c.p[2][0]++; c.p[3][0]++;
        if (fault("state")) c.p[2][-1]++;
        if (fault("io")) c.p[3][3]++;
        if (fault("weight")) c.p[4][0]++;
        if (fault("scratch")) c.p[5][3]++;
    }
    return 0;
}
static int cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
    unsigned by, unsigned bz, unsigned smem, CUstream st, void **args, void **extra) {
    assert(st == (CUstream)42 && !extra);
    if (probing) {
        if (f == EMPTY || f == COPY || f == FMA) return 0;
        assert(gx == 4 && bx == 256 && !smem);
        uint32_t *sink = (uint32_t *)(uintptr_t)*(CUdeviceptr *)args[0], iters = *(uint32_t *)args[1];
        unsigned words = fault("legacy_probe") || f == FP8 ? 1 : gx * bx;
        if (fault("missing_lane")) words--;
        for (unsigned i = 0; i < words; i++)
            sink[i] = fault("stationary") || (fault("legacy_probe") && f == MMA16) ? 0 : i + iters;
        if (running) {
            assert(iters == 4097);
            tensor_index = (int)((uintptr_t)f - (uintptr_t)MMA32);
            batch_ms = f == MMA32 ? 2 : 1;
            batch++;
        }
        return 0;
    }
    if (f == FLUSH) { assert(!running && !capture); flushed = displaced = 1; return 0; }
    assert(gx == 1 && gy == 1 && gz == 1 && bx == 32 && by == 1 && bz == 1);
    call c = {.f = f};
    for (int i = 0; i < (f == COMPUTE ? 6 : f == LEGACY ? 2 : 1); i++)
        c.p[i] = (unsigned char *)(uintptr_t)*(uint64_t *)args[i];
    if (f == COMPUTE) {
        assert(optin && (smem == 65536 || smem == 49152) && *(uint32_t *)args[7] == 0x89abcdef);
        assert(((CUtensorMap *)args[8])->opaque[0] == (uintptr_t)c.p[4]);
        c.step = *(uint32_t *)args[6];
    }
    if (capture) { assert(count < 4); graph[count++] = c; return 0; }
    return run(c);
}
static int cuLaunchCooperativeKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
    unsigned by, unsigned bz, unsigned smem, CUstream st, void **args) {
    assert(f == FINISH); return cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem, st, args, NULL);
}
static int cuStreamBeginCapture(CUstream st, int mode) {
    assert(st && !mode && !capture); capture = 1; return 0;
}
static int cuStreamEndCapture(CUstream st, CUgraph *out) {
    assert(st && capture && (probing || count == 4)); capture = 0; *out = (CUgraph)1; return 0;
}
static int cuGraphInstantiateWithFlags(CUgraphExec *exec, CUgraph g, unsigned long long flags) {
    assert(g && !flags && (!policy || node_attrs == 4)); *exec = (CUgraphExec)1; return 0;
}
static int cuGraphLaunch(CUgraphExec g, CUstream st) {
    assert(g && st && !capture);
    for (unsigned i = 0; i < count; i++) { int rc = run(graph[i]); if (rc) return rc; }
    return 0;
}
static int cuGraphDestroy(CUgraph g) { assert(g); return 0; }
static int cuGraphExecDestroy(CUgraphExec g) { assert(g); return 0; }

int cuGetProcAddress_v2(const char *name, void **out, int ver, uint64_t flags, int *status) {
    assert(!flags && ver > 0); *status = 0;
    if (!strcmp(name,"cuFuncGetParamCount") || !strcmp(name,"cuFuncLoad") ||
        !strcmp(name,"cuMemAlloc") || (fault("no_l2_api") && !strcmp(name,"cuCtxGetLimit")) ||
        (fault("no_async") && !strcmp(name,"cuMemcpyDtoDAsync")) ||
        (fault("no_occupancy") && !strcmp(name,"cuOccupancyMaxActiveBlocksPerMultiprocessor"))) {
        *out = NULL; return 0;
    }
    #define FIND(fn,version,suffix,args) if (!strcmp(name,#fn)) { *out = (void *)fn; return 0; }
    #define cuCtxPushCurrent unused
    #define cuCtxPopCurrent unused
    #define cuCtxSynchronize unused
    #define cuMemAlloc unused
    #define cuIpcGetMemHandle unused
    #define cuFuncGetParamCount unused
    #define cuFuncLoad unused
    AASM_CUDA_CORE(FIND)
    AASM_CUDA_OPTIONAL(FIND)
    AASM_CUDA_RUNNER(FIND)
    return 1;
}
"""

if __name__ == "__main__":
    unittest.main()
