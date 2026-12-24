# SPDX-License-Identifier: Apache-2.0
"""Bundled SM120 dispatch and the optional native CUDA backend."""
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import triton.language as tl
from triton.runtime.autotuner import Autotuner

import gemlite
from gemlite import core, ptx
from gemlite.helper import A4W4_NVFP_dynamic


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "Requires SM120 and the Triton NVIDIA backend",
)
class TestPTXExport(unittest.TestCase):
    def test_verify_assembly_rejects_modified_cubin(self):
        from types import SimpleNamespace

        import triton
        from gemlite.ptx.helper.export_dense import verify_assembly

        # Use a real compiled kernel so this checks the currently selected assembler,
        # including its actual flags, without running a full GEMM autotuning sweep.
        @triton.jit
        def copy_word(src, dst):
            tl.store(dst, tl.load(src))

        x = torch.ones(1, device="cuda")
        y = torch.empty_like(x)
        kernel = copy_word[(1,)](x, y)
        metadata = verify_assembly(kernel)
        self.assertTrue(metadata["verified_byte_identical"])
        self.assertTrue(Path(metadata["path"]).is_file())
        changed = SimpleNamespace(
            metadata=kernel.metadata,
            asm={"ptx": kernel.asm["ptx"], "cubin": kernel.asm["cubin"] + b"changed"},
        )
        with self.assertRaisesRegex(RuntimeError, "Triton CUBIN mismatch"):
            verify_assembly(changed)


class TestBackendSelection(unittest.TestCase):
    def test_strict_selection(self):
        self.assertEqual(gemlite.get_backend(), "triton")
        with self.assertRaises(ValueError):
            gemlite.set_backend("unknown")
        with patch.dict(os.environ, {"GEMLITE_PTX_MANIFEST": ""}):
            with self.assertRaises(ValueError):
                gemlite.set_backend("ptx")
        self.assertEqual(gemlite.get_backend(), "triton")


    def test_offline_shape_audits(self):
        from gemlite.ptx.helper.build_profiles import build, with_validated_shapes

        manifest = json.loads(ptx.DEFAULT_MANIFEST.read_text())
        gate = next(v for v in manifest["variants"] if v["file"] == "gemm_128x256x128_v2.ptx")
        row = dict(file=gate["file"], body_sha256=gate["body_sha256"], m=16384, k=6656, n=39936)
        audited = with_validated_shapes(manifest, [row, row])
        self.assertEqual(audited["ranking"], manifest["ranking"])
        self.assertEqual(audited["fallback"], manifest["fallback"])
        split = next(v for v in manifest["variants"] if v["file"] == "gemm_splitk_8x32x128.ptx")
        with self.assertRaisesRegex(ValueError, "Invalid shape"):
            with_validated_shapes(manifest, [dict(file=split["file"], body_sha256=split["body_sha256"],
                                                  m=4, n=1280, k=256)])
        for variant in audited["variants"]:
            expected = [[16384, 6656, 39936]] if variant["file"] == row["file"] else []
            self.assertEqual(variant["validated_shapes"], expected)
        timing = dict(row, m=8192, gpu="SM120", driver="test", sm_count=188, us=2800)
        rebuilt = build(audited, [timing])
        self.assertEqual(rebuilt["variants"], audited["variants"])
        for invalid in (dict(body_sha256="stale"), dict(file="missing.ptx"), dict(k=6655), dict(n=127)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                with_validated_shapes(manifest, [dict(row, **invalid)])
        with self.assertRaises(ValueError):
            with_validated_shapes(manifest, [])

    def test_reference_shapes(self):
        from gemlite.ptx.helper.shapes import reference_shapes

        shapes = reference_shapes()
        self.assertIn(("Muse Glimmer 1.5 30B", "gate_up"), shapes[6656, 39936])
        self.assertIn(("Muse Glimmer 1.5 3B assistant", "qkv"), shapes[6656, 6144])
        gemma = reference_shapes("Gemma 4 26B-A4B")
        self.assertIn((704, 2816), gemma)
        self.assertNotIn((768, 2816), gemma)
        self.assertIn((12288, 1536), reference_shapes("Gemma 4 E2B"))
        self.assertIn((256, 2560), reference_shapes("Gemma 4 E4B"))
        self.assertIn((3840, 30720), reference_shapes("Gemma 4 12B"))
        self.assertIn((5376, 43008), reference_shapes("Gemma 4 31B"))
        self.assertGreater(len(shapes[4096, 6144]), 1)
        with self.assertRaisesRegex(ValueError, "Unknown reference model"):
            reference_shapes("missing")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shapes.json"
            bad = {"schema": 1, "shape_order": ["N", "K"], "models": {"a": {"projections": {}}}}
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "order"):
                reference_shapes(path=path)
            bad["shape_order"] = ["K", "N"]
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "Missing reference"):
                reference_shapes(path=path)
            bad["models"]["a"]["projections"]["down"] = [1, -1]
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "Invalid"):
                reference_shapes(path=path)

    def test_bundled_artifacts(self):
        manifest = json.loads(ptx.DEFAULT_MANIFEST.read_text())
        folder = ptx.DEFAULT_MANIFEST.parent
        variants = {v["file"]: v for v in manifest["variants"]}
        self.assertEqual(set(variants), {p.name for p in folder.glob("*.ptx")})
        routed = {rule["file"] for profile in manifest["dispatch_profiles"] for rule in profile.get("rules", [])}
        self.assertEqual(set(variants), set(manifest["fallback"]["profiles"]))
        self.assertTrue(all(manifest["fallback"]["profiles"].values()))
        self.assertTrue(routed)
        spec = manifest["operations"][manifest["default_operation"]]
        quant_dir = folder.parent / spec["activation_bundle"]
        quant = json.loads((quant_dir / "manifest.json").read_text())
        self.assertEqual(quant["kernel_type"], "activation_quant")
        files = {v["file"] for v in quant["variants"]}
        self.assertEqual(files, {p.name for p in quant_dir.glob("*.ptx")})
        for variant in quant["variants"]:
            body = (quant_dir / variant["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(body).hexdigest(), variant["body_sha256"])
        for profile in quant["dispatch_profiles"]:
            self.assertEqual(profile["kernel_type"], quant["kernel_type"])
            self.assertEqual(profile["operation"], quant["default_operation"])
            self.assertEqual(profile["for_operation"], manifest["default_operation"])
            self.assertIn(profile["default_file"], files)
            self.assertTrue(set(profile["autotuned_shapes"].values()) <= files)
        for profile in manifest["dispatch_profiles"]:
            self.assertEqual(profile["kernel_type"], "dense")
            for file, (lo, hi) in profile.get("fast_m_ranges", {}).items():
                self.assertIn(file, variants)
                self.assertTrue(0 < lo <= hi <= 2**31 - 1)
            for rule in profile["rules"]:
                variant = variants[rule["file"]]
                for field in ("target", "operation", "layout"):
                    self.assertEqual(variant[field], profile[field])
                for dim in ("m_range", "k_range", "n_range"):
                    lo, hi = rule[dim]
                    self.assertTrue(0 < lo <= hi)
                fixed = variant["constraints"].get("fixed_m")
                if fixed is not None:
                    self.assertEqual(rule["m_range"], [fixed, fixed])
        self.assertEqual(manifest["weight_layout"], manifest["fallback"]["layout"])
        self.assertIn(manifest["weight_layout"], ptx.PACKERS)
        for row in manifest["ranking"]:
            self.assertTrue(row["fastest_first"])
            self.assertTrue(set(row["fastest_first"]) <= variants.keys())
        self.assertEqual(manifest["validated_shape_order"], ["M", "K", "N"])
        for file, variant in variants.items():
            with self.subTest(file=file):
                audited = variant["validated_shapes"]
                self.assertEqual(len(audited), len({tuple(shape) for shape in audited}))
                bm, bn, bk = variant["constraints"]["mnk_multiple"]
                for m, k, n in audited:
                    self.assertTrue(all(type(x) is int and x > 0 for x in (m, k, n)))
                    self.assertTrue(variant["constraints"].get("m_tail") or m % bm == 0)
                    self.assertEqual((n % bn, k % bk, k % 256), (0, 0, 0))
                raw, body = (folder / file).read_bytes().split(b"\n", 1)
                h = json.loads(raw.removeprefix(b"// gemlite_ptx "))
                self.assertEqual(h["id"] + ".ptx", file)
                algorithm = "gemm"
                if h["optimization"].get("variant") == "warp_cooperative_gemv":
                    algorithm = "gemv"
                elif variant["constraints"].get("k_splits", 1) > 1:
                    algorithm = "gemm_splitk"
                self.assertRegex(file, rf"^{algorithm}_{bm}x{bn}x{bk}(_v[1-9][0-9]*)?\.ptx$")
                launch = h["launch"]
                self.assertEqual(launch["abi"], "dense_nvfp4_v1")
                maps = launch["tensor_maps"]
                self.assertIn(len(maps), (0, 3, 4))
                self.assertEqual(len(launch["params"]), 7 if maps else 9)
                self.assertEqual(h["constexpr"]["use_tma"], bool(maps))
                self.assertNotIn(b"gemm_MX_kernel_param_", body)
                if maps:
                    self.assertEqual(maps[-1][0:2], ["c", 32])
                    self.assertEqual(maps[-1][3], 64)
                else:
                    self.assertNotIn(b"maps[", body)
                self.assertEqual(hashlib.sha256(body).hexdigest(), h["body_sha256"])
                for field in ("body_sha256", "layout", "constraints", "target", "operation"):
                    self.assertEqual(h[field], variant[field])


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    and Path(ptx.__file__).with_name("libgemlite_ptx.so").exists(),
    "Requires SM120 and make -C gemlite/ptx",
)
class TestPTX(unittest.TestCase):
    def setUp(self):
        self.manifest = Path(ptx.configure())
        self.addCleanup(gemlite.set_backend, "triton")
        if self.manifest == ptx.DEFAULT_MANIFEST:
            profile = json.loads(self.manifest.read_text())["fallback"]
            if torch.cuda.get_device_name() != profile["gpu"]:
                self.skipTest("This GPU needs its own PTX manifest")

    def test_manifest_selection(self):
        path = str(self.manifest)
        with patch.dict(os.environ, {"GEMLITE_PTX_MANIFEST": path}):
            self.assertEqual(ptx.configure(), path)
            self.assertEqual(ptx.configure(ptx.DEFAULT_MANIFEST), str(ptx.DEFAULT_MANIFEST))
            with self.assertRaises(FileNotFoundError):
                gemlite.set_backend("ptx", manifest=self.manifest.with_suffix(".missing"))
        with patch.dict(os.environ):
            os.environ.pop("GEMLITE_PTX_MANIFEST", None)
            self.assertEqual(ptx.configure(), str(ptx.DEFAULT_MANIFEST))
            gemlite.set_backend("ptx")
            self.assertEqual(gemlite.get_backend(), "ptx")

    def test_reject_unsupported(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        with self.assertRaisesRegex(RuntimeError, "Unsupported NVFP4 dimensions"):
            ptx.load(self.manifest, 37, 8192, 8191)
        with self.assertRaisesRegex(RuntimeError, "No compatible full tile"):
            ptx.load(self.manifest, 4096, 8191, 8192)
        # External manifests can require strict dispatch even on the bundled GPU.
        with tempfile.TemporaryDirectory() as tmp:
            strict = Path(tmp) / "manifest.json"
            strict.write_text(json.dumps({"schema": 1, "ranking": [], "variants": []}))
            with self.assertRaisesRegex(RuntimeError, "No offline ranking"):
                ptx.load(strict, 37, 16384, 8192)

    def test_bundled_dispatch(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Dispatch expectations are specific to the bundled manifest")
        manifest = json.loads(self.manifest.read_text())
        winners = manifest["dispatch_profiles"][0]["autotuned_shapes"]
        for key, file in winners.items():
            m, k, n = map(int, key.split("x"))
            with self.subTest(shape=key):
                self.assertEqual(ptx.load(self.manifest, m, n, k).kernel_id + ".ptx", file)
        for variant in manifest["variants"]:
            for m, k, n in variant["validated_shapes"]:
                with self.subTest(file=variant["file"], m=m, k=k, n=n):
                    # Audit history describes compatible files, independent of routing.
                    direct = ptx.load(self.manifest.with_name(variant["file"]), m, n, k)
                    self.assertEqual(direct.kernel_id + ".ptx", variant["file"])
        for m, n, k, expected in [
            (1, 4608, 6656, "gemv_1x16x128_v2"),
            (1, 1280, 8192, "gemv_1x16x128_v1"),
            (2, 1280, 8192, "gemv_2x16x128"),
            (2, 4608, 6656, "gemv_2x32x128"),
            (1, 6144, 2048, "gemm_1x32x128"),
            (2, 6144, 2048, "gemm_2x32x128"),
            (3, 4608, 6656, "gemm_8x32x128"),
            (4, 4608, 6656, "gemm_splitk_8x32x128"),
            (5, 4608, 6656, "gemm_8x32x128"),
            (8, 4608, 6656, "gemm_splitk_8x32x128"),
            (8, 4672, 6656, "gemm_8x32x128"),
            (16, 3072, 8192, "gemm_splitk_16x32x128"),
            (24, 2048, 768, "gemm_splitk_16x32x128"),
            (32, 2048, 33280, "gemm_splitk_16x32x128"),
            (33, 4608, 6656, "gemm_32x32x128"),
            (37, 39936, 6656, "gemm_64x128x128"),
            (49, 6656, 19968, "gemm_32x64x128"),
            (29, 8192, 6912, "gemm_32x32x128"),  # Same bucket, distant N. Use calibration.
            (29, 5888, 22016, "gemm_16x32x128"),  # Nearby N and K. Keep ranking.
            (160, 4608, 6656, "gemm_32x64x128"),
            (257, 39936, 6656, "gemm_128x256x128_v2"),
            (320, 39936, 6656, "gemm_128x256x128_v2"),
            (640, 39936, 6656, "gemm_128x128x128_v2"),
            (641, 39936, 6656, "gemm_128x256x128_v2"),
            (4096, 6656, 19968, "gemm_128x128x128_v2"),
            (4097, 6656, 19968, "gemm_128x256x128_v2"),
            (16384, 39936, 6656, "gemm_128x256x128_v2"),
            (16384, 6656, 19968, "gemm_128x256x128_v3"),
            (16384, 6784, 19968, "gemm_128x128x128_v2"),  # Only 128-wide tiles fit.
            (2561, 2304, 9216, "gemm_128x128x128_v2"),  # Small unranked grid.
            (37, 16384, 8192, "gemm_64x128x128"),  # Unranked N,K bucket.
            (257, 6720, 6656, "gemm_32x64x128"),   # Ranked N tile does not divide N.
        ]:
            with self.subTest(m=m, n=n, k=k):
                plan = ptx.load(None, m, n, k)
                routed = winners.get(f"{m}x{k}x{n}", expected + ".ptx")
                self.assertEqual(plan.kernel_id + ".ptx", routed)
                self.assertIs(plan, ptx.load(self.manifest, m, n, k))

    def test_splitk_limits(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled split-K profiles")
        # A rule miss can now reach a calibrated split-K kernel. A true
        # constraint miss (fewer than four K tiles) must still exclude it.
        for m, n, k in [(4, 64, 512), (16, 3136, 8192), (24, 2112, 8192),
                        (32, 2048, 33536), (31, 2048, 6656)]:
            with self.subTest(m=m, n=n, k=k):
                self.assertTrue(ptx.load(self.manifest, m, n, k).kernel_id.startswith("gemm_splitk_"))
                self.assertFalse(ptx.load(self.manifest, m, n, 256).kernel_id.startswith("gemm_splitk_"))
        for bm in (8, 16):
            path = self.manifest.with_name(f"gemm_splitk_{bm}x32x128.ptx")
            with self.assertRaisesRegex(RuntimeError, "Incompatible"):
                ptx.load(path, bm, 1280, 256)
            # Four 128-element K slices are sufficient for a direct launch.
            self.assertEqual(ptx.load(path, bm, 1280, 512).kernel_id, path.stem)

    def test_measured_dispatch(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled SM120 candidates")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        gemlite.set_backend("ptx")
        doc = json.loads(self.manifest.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "dense"
            folder.mkdir()
            # A prefill-only candidate is not even opened for this fast miss.
            deferred = self.manifest.with_name("gemm_128x256x128_v3.ptx")
            for src in self.manifest.parent.glob("*.ptx"):
                if src != deferred:
                    (folder / src.name).symlink_to(src)
            # No interval, ranking, or fallback covers this shape.
            doc["dispatch_profiles"][0].pop("rules")
            doc.pop("fallback")
            doc.pop("ranking")
            path = folder / "manifest.json"
            path.write_text(json.dumps(doc))
            for m, mode in ((7, "fast"), (9, "max")):
                gemlite.set_autotune(mode)
                bound = 8 if m == 7 else 16
                key = f"{bound}x512x512"
                plan = ptx.load(path, m, 512, 512)
                self.assertEqual((plan.m, plan.bucket_m), (m, bound))
                self.assertIsNone(plan.kernel_id)
                self.assertNotIn(key, plan.tuning_results()["dense"])
                args = self.dense_inputs(m, 512, 512)
                with self.assertRaisesRegex(RuntimeError, "before binding"):
                    plan.bind(*args)
                with self.assertRaisesRegex(RuntimeError, "before binding"):
                    plan.bind_weights(args[1], args[3])
                with torch.cuda.graph(torch.cuda.CUDAGraph()):
                    # A valid node keeps the graph nonempty when tuning is rejected.
                    alpha = args[-1].clone()
                    with self.assertRaisesRegex(RuntimeError, "Warm up"):
                        plan(*args[:-1], alpha)
                self.assertIsNone(plan.kernel_id)
                first = plan(*args)
                frozen = plan.bind(*args)
                weights = plan.bind_weights(args[1], args[3])
                self.assertTrue((first == 512).all().item())
                stats = plan.tuning_results()
                row = stats["dense"][key]
                self.assertEqual((row["measured_m"], row["bucket_m"]), (m, bound))
                times = row["median_us"]
                self.assertEqual(len(times), 8 if mode == "fast" else 13)
                self.assertTrue(all(us > 0 for us in times.values()))
                # CUDA event medians can tie. JSON key order differs from candidate order.
                self.assertEqual(row["file"], plan.kernel_id + ".ptx")
                self.assertEqual(row["mode"], mode)
                self.assertEqual(set(row["samples"]), set(times))
                final_count = 10 if mode == "fast" else 18
                self.assertTrue(set(row["samples"].values()) <= {2, final_count})
                self.assertEqual(row["samples"][row["file"]], row["trials"])
                self.assertEqual(row["trials"], max(row["samples"].values()))
                finalists = [times[name] for name, count in row["samples"].items() if count == row["trials"]]
                self.assertEqual(times[row["file"]], min(finalists))
                self.assertGreaterEqual(row["layers"], 1)
                self.assertEqual(row["replays"], 1)
                self.assertIn(row["pilot"], times)
                self.assertEqual(row["eviction_bytes"] + (row["layers"] - 1) * (512*512*9//16),
                                 row["l2_bytes"])
                self.assertGreaterEqual(row["warmup"], 1)
                self.assertLessEqual(row["eviction_bytes"], row["l2_bytes"])
                self.assertEqual(row["l2_bytes"], torch.cuda.get_device_properties(plan.device).L2_cache_size)
                self.assertTrue(torch.equal(plan(*args), first))
                self.assertTrue(torch.equal(frozen(), first))
                self.assertTrue(torch.equal(weights(args[0], args[2], args[4]), first))
                self.assertIs(ptx.load(path, m, 512, 512), plan)
                self.assertEqual(ptx.load(path, 1, 8192, 8192).tuning_results(), stats)
                self.assertEqual(ptx._load_packer(str(path), 512, 512, plan.device).tuning_results(), stats)
                gemlite.set_autotune("max" if mode == "fast" else "fast")
                if mode == "fast":
                    self.assertNotIn(deferred.name, row["samples"])
                    (folder / deferred.name).symlink_to(deferred)
                new = ptx.load(path, m, 512, 512)
                if mode == "fast":
                    self.assertIsNone(new.kernel_id)
                    self.assertNotEqual(new.handle, plan.handle)
                else:
                    self.assertEqual(new.handle, plan.handle)
                self.assertEqual(row["file"], plan.kernel_id + ".ptx")
                self.assertTrue(torch.equal(plan(*args), first))
                self.assertEqual(plan.tuning_results(), stats)
                self.assertTrue(torch.equal(new(*args), first))
                stats = new.tuning_results()
                upgraded = stats["dense"][key]
                self.assertEqual(upgraded["mode"], "max")
                self.assertIn(deferred.name, upgraded["samples"])
                self.assertEqual(len(upgraded["samples"]), 13)
                self.assertEqual(upgraded["trials"], 18)
                self.assertTrue(set(upgraded["samples"].values()) <= {2, 18})
                self.assertEqual(upgraded["file"], new.kernel_id + ".ptx")
                gemlite.set_autotune("fast")
                self.assertEqual(ptx.load(path, m, 512, 512).handle, new.handle)
                self.assertTrue(torch.equal(frozen(), first))
                self.assertTrue(torch.equal(weights(args[0], args[2], args[4]), first))
                self.assertEqual(plan.tuning_results(), stats)
            gemlite.set_autotune(None)
            with self.assertRaisesRegex(RuntimeError, "No offline ranking"):
                ptx.load(path, 7, 512, 512)
            ptx.set_autotune("max")
            self.assertEqual(ptx.load(path, 7, 512, 512).tuning_results(), stats)

    def test_bucket_reuse(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 candidates")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune("fast")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for src in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / src.name).symlink_to(src)
            doc = json.loads(self.manifest.read_text())
            doc["buckets"] = [1, 2, 4, 8, 16]
            doc["dispatch_profiles"][0]["autotuned_shapes"] = {
                "3x512x512": "gemm_8x32x128.ptx", "4x512x512": "gemm_16x32x128.ptx",
                "16x512x512": "gemm_32x64x128.ptx",
            }
            path.write_text(json.dumps(doc))
            # The plans exist before either GEMM. Warm the second one first.
            a = ptx.load(path, 5, 512, 512)
            b = ptx.load(path, 7, 512, 512)
            self.assertIsNone(a.kernel_id)
            self.assertIsNone(b.kernel_id)
            self.assertTrue((b(*self.dense_inputs(7, 512, 512)) == 512).all().item())
            report = b.tuning_results()["dense"]
            self.assertEqual(list(report), ["8x512x512"])
            self.assertEqual(report["8x512x512"]["measured_m"], 7)
            for m in (5, 6, 8):
                plan = ptx.load(path, m, 512, 512)
                self.assertEqual((plan.m, plan.bucket_m, plan.kernel_id), (m, 8, b.kernel_id))
                y = plan.bind(*self.dense_inputs(m, 512, 512))()
                self.assertEqual(tuple(y.shape), (m, 512))
                self.assertTrue((y == 512).all().item())

            # Exact entries win, then the upper bound. Overflow uses the last bound.
            self.assertEqual(ptx.load(path, 3, 512, 512).kernel_id, "gemm_8x32x128")
            self.assertEqual(ptx.load(path, 4, 512, 512).kernel_id, "gemm_16x32x128")
            for m in (9, 16, 33):
                plan = ptx.load(path, m, 512, 512)
                self.assertEqual((plan.bucket_m, plan.kernel_id), (16, "gemm_32x64x128"))
                self.assertTrue((plan(*self.dense_inputs(m, 512, 512)) == 512).all().item())
            self.assertEqual(plan.tuning_results()["dense"], report)

            # The upper bound's M=2 kernel cannot run on M=1.
            doc["buckets"] = [2, 8]
            doc["dispatch_profiles"][0]["autotuned_shapes"] = {"2x512x512": "gemm_2x32x128.ptx"}
            custom = path.with_name("fixed.json")
            custom.write_text(json.dumps(doc))
            self.assertEqual(ptx.load(custom, 2, 512, 512).kernel_id, "gemm_2x32x128")
            one = ptx.load(custom, 1, 512, 512)
            self.assertEqual(one.bucket_m, 1)
            self.assertTrue((one(*self.dense_inputs(1, 512, 512)) == 512).all().item())
            self.assertNotEqual(one.kernel_id, "gemm_2x32x128")

            # A measured fixed-M winner must also stay out of the M=1 plan.
            profile = doc["dispatch_profiles"][0]
            profile["autotuned_shapes"] = {}
            profile["fast_m_ranges"] = {
                v["file"]: [4, 32] for v in doc["variants"]
                if v["file"] not in ("gemm_1x32x128.ptx", "gemm_2x32x128.ptx")
            }
            measured = path.with_name("measured.json")
            measured.write_text(json.dumps(doc))
            for m in (2, 1):
                plan = ptx.load(measured, m, 512, 512)
                self.assertEqual(plan.bucket_m, m)
                self.assertIsNone(plan.kernel_id)
                self.assertTrue((plan(*self.dense_inputs(m, 512, 512)) == 512).all().item())
                self.assertEqual(plan.kernel_id, f"gemm_{m}x32x128")
            self.assertEqual(set(plan.tuning_results()["dense"]), {"1x512x512", "2x512x512"})

    def test_bucket_manifest_validation(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 candidates")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune("fast")
        doc = json.loads(self.manifest.read_text())
        doc.pop("buckets")
        with tempfile.TemporaryDirectory() as tmp:
            for src in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / src.name).symlink_to(src)
            for i, bad in enumerate((1, [0], [-1], [8, 4], [1, 1], [True], [1.5], [2**31])):
                path = Path(tmp) / f"bad{i}.json"
                path.write_text(json.dumps(dict(doc, buckets=bad)))
                with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "buckets"):
                    ptx.load(path, 7, 512, 512)
            # The last candidate would overflow the 32-bit grid estimate.
            for name, bundle in (("missing", doc), ("empty", dict(doc, buckets=[])),
                                 ("oversized", dict(doc, buckets=[2**31 - 1]))):
                path = Path(tmp) / f"{name}.json"
                path.write_text(json.dumps(bundle))
                for m in (5, 7):
                    plan = ptx.load(path, m, 512, 512)
                    self.assertEqual(plan.bucket_m, m)
                    plan(*self.dense_inputs(m, 512, 512))
                self.assertEqual(set(plan.tuning_results()["dense"]), {"5x512x512", "7x512x512"})

    def test_policy_at_resolution(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled dense profile")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        with tempfile.TemporaryDirectory() as tmp:
            for src in self.manifest.parent.glob("*"):
                (Path(tmp) / src.name).symlink_to(src)
            path = Path(tmp) / "manifest.json"
            args = self.dense_inputs(7, 512, 512)
            ptx.set_autotune("fast")
            plan = ptx.load(path, 7, 512, 512)
            self.assertIsNone(plan.kernel_id)
            ptx.set_autotune(None)
            offline = ptx.load(path, 7, 512, 512)
            self.assertNotEqual(plan.handle, offline.handle)
            self.assertTrue((offline.bind(*args)() == 512).all().item())
            self.assertFalse(plan.tuning_results()["dense"])
            self.assertIsNone(plan.kernel_id)

            # A previously resolved fast plan keeps its original policy.
            self.assertTrue((plan(*args) == 512).all().item())
            row = plan.tuning_results()["dense"]["8x512x512"]
            self.assertEqual(row["mode"], "fast")
            pilot = ptx.load(path, 8, 512, 512).kernel_id + ".ptx"
            if pilot in row["median_us"]:
                self.assertEqual(row["pilot"], pilot)
            frozen = plan.bind(*args)
            weights = plan.bind_weights(args[1], args[3])
            ptx.set_autotune("max")
            new = ptx.load(path, 7, 512, 512)
            self.assertIsNone(new.kernel_id)
            self.assertTrue((new(*args) == 512).all().item())
            report = new.tuning_results()
            self.assertEqual(report["dense"]["8x512x512"]["trials"], 18)
            self.assertEqual(plan.kernel_id + ".ptx", row["file"])
            self.assertTrue((frozen() == 512).all().item())
            self.assertTrue((weights(args[0], args[2], args[4]) == 512).all().item())
            self.assertEqual(plan.tuning_results(), report)

    @staticmethod
    def dense_inputs(m, n, k):
        return (torch.full((m, k // 2), 0x22, device="cuda", dtype=torch.uint8),
                torch.full((k // 128, n // 64, 4096), 0x22, device="cuda", dtype=torch.uint8),
                torch.ones((m, k // 16), device="cuda", dtype=torch.float8_e4m3fn),
                torch.ones((k // 128, n // 64, 512), device="cuda", dtype=torch.float8_e4m3fn),
                torch.ones(1, device="cuda"))

    def test_one_shot_plan_owns_its_measurement(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled dense profile")
        import ctypes as ct

        args = self.dense_inputs(11, 512, 512)
        out = torch.empty((11, 512), device="cuda", dtype=torch.bfloat16)
        buf = ptx._Buffers(*(t.data_ptr() for t in (*args, out)))
        lib = ptx._driver()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GEMLITE_PTX_AUTOTUNE": "fast"}):
            for src in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / src.name).symlink_to(src)
            path = Path(tmp) / "manifest.json"
            path.write_bytes(self.manifest.read_bytes())
            for mode in ("fast", "fast", "max"):
                os.environ["GEMLITE_PTX_AUTOTUNE"] = mode
                handle = ct.c_void_p()
                self.assertEqual(lib.glptx_load(os.fsencode(path), 11, 512, 512, ct.byref(handle)), 0)
                try:
                    self.assertEqual(lib.glptx_id(handle), b"")
                    stream = torch.cuda.current_stream()
                    self.assertEqual(lib.glptx_gemm_prepared(handle, ct.byref(buf), stream.cuda_stream), 0)
                    self.assertTrue((out == 512).all().item())
                    winner = lib.glptx_id(handle)
                    self.assertTrue(winner)
                    self.assertEqual(lib.glptx_gemm_prepared(handle, ct.byref(buf), stream.cuda_stream), 0)
                    self.assertEqual(lib.glptx_id(handle), winner)
                finally:
                    lib.glptx_release(handle)

    @torch.no_grad()
    def test_quantization_timing_cache(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 activation PTX")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "dense"
            folder.mkdir()
            for src in self.manifest.parent.glob("*"):
                (folder / src.name).symlink_to(src)
            quant = self.manifest.parent.parent / "act_quant_nvfp4"
            bundle = folder.parent / quant.name
            bundle.mkdir()
            for src in quant.glob("*.ptx"):
                (bundle / src.name).symlink_to(src)
            doc = json.loads((quant / "manifest.json").read_text())
            pilot = doc["dispatch_profiles"][0]["default_file"]
            doc["variants"].sort(key=lambda item: item["file"] == pilot)
            (bundle / "manifest.json").write_text(json.dumps(doc))
            path = folder / "manifest.json"
            x = torch.randn((7, 512), device="cuda", dtype=torch.bfloat16)
            meta = torch.ones(1, device="cuda")
            for mode in (None, "fast", "max"):
                ptx.set_autotune(mode)
                plan = ptx.load(path, 7, 512, 512)
                if mode == "fast":
                    with torch.cuda.graph(torch.cuda.CUDAGraph()):
                        batch = x.clone()
                        with self.assertRaisesRegex(RuntimeError, "Warm up"):
                            plan.quantize(batch)
                    self.assertFalse(plan.tuning_results()["activation_quant"])
                y = plan.quantize(x)
                stats = plan.tuning_results()
                if mode is None:
                    self.assertEqual(stats, {"activation_quant": {}, "dense": {}})
                    ref = y
                    continue
                key = "8x512x512x0x1x0x1"
                row = stats["activation_quant"][key]
                self.assertEqual((row["measured_m"], row["bucket_m"]), (7, 8))
                # M=3 has a different dense bucket (4) but the same quantizer bucket (8).
                smaller = ptx.load(path, 3, 512, 512)
                self.assertEqual(smaller.bucket_m, 4)
                self.assertEqual(tuple(smaller.quantize(x[:3])[0].shape), (3, 256))
                self.assertEqual(smaller.tuning_results(), stats)
                self.assertEqual(len(row["median_us"]), 3)
                self.assertEqual(row["mode"], mode)
                self.assertGreaterEqual(row["warmup"], 1)
                self.assertEqual(row["pilot"], pilot)
                self.assertEqual(row["replays"], 1)
                self.assertGreater(row["layers"], 1)
                self.assertLess(row["eviction_bytes"], row["l2_bytes"])
                self.assertEqual(row["l2_bytes"], torch.cuda.get_device_properties(x.device).L2_cache_size)
                for a, b in zip(ref, y):
                    self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
                plan.quantize(x)
                self.assertEqual(stats, plan.tuning_results())
                plan.quantize(x, meta)
                plan.quantize_for_gemm(x, meta)
                plan.quantize(x.half())
                self.assertEqual(len(plan.tuning_results()["activation_quant"]), 4)
                if mode == "max":
                    after = plan.tuning_results()["activation_quant"]
                    self.assertEqual(set(after), set(before))
                    self.assertTrue(all(r["mode"] == "fast" for r in before.values()))
                    self.assertTrue(all(r["mode"] == "max" and r["trials"] == 18 for r in after.values()))
                    self.assertIs(plan._dispatch, other._dispatch)
                    ptx.set_autotune("fast")
                    plan.quantize(x)
                    self.assertEqual(plan.tuning_results()["activation_quant"], after)
                # Changing N creates a dense plan but does not affect quantization.
                other = ptx.load(path, 7, 1024, 512)
                other.quantize(x)
                self.assertEqual(len(other.tuning_results()["activation_quant"]), 4)
                before = other.tuning_results()["activation_quant"]
                known = ptx.load(path, 256, 512, 19968)
                known.quantize(torch.randn((256, 39936), device="cuda", dtype=x.dtype), meta, "silu_and_mul")
                self.assertEqual(known.tuning_results()["activation_quant"], before)

    def test_activation_tuning_cache_size(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled NVFP4 activation profile")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune("fast")
        with tempfile.TemporaryDirectory() as tmp:
            base = self.manifest.parent
            (Path(tmp) / base.name).symlink_to(base, target_is_directory=True)
            # Exercise the tuner even when the bundled profile covers these widths.
            quant = base.parent / "act_quant_nvfp4"
            bundle = Path(tmp) / quant.name
            bundle.mkdir()
            for src in quant.glob("*.ptx"):
                (bundle / src.name).symlink_to(src)
            doc = json.loads((quant / "manifest.json").read_text())
            for profile in doc["dispatch_profiles"]:
                profile["autotuned_shapes"] = {}
            (bundle / "manifest.json").write_text(json.dumps(doc))
            path = Path(tmp) / base.name / self.manifest.name
            l2 = torch.cuda.get_device_properties(0).L2_cache_size
            k = 8192
            row_bytes = 2 * k
            full = (l2 + row_bytes - 1) // row_bytes
            x = torch.ones((full + 1, k), dtype=torch.bfloat16, device="cuda")
            meta = torch.ones(1, device="cuda")
            static_row = row_bytes + k // 2 + k // 16
            static_full = (l2 + static_row - 1) // static_row
            for m in (1029, 1103, static_full - 1, static_full, full - 1, full, full + 1):
                plan = ptx.load(path, m, 512, k)
                for scale in (None, meta):
                    packed, _, _ = plan.quantize(x[:m], scale)
                    self.assertEqual(tuple(packed.shape), (m, k // 2))
            rows = plan.tuning_results()["activation_quant"]
            # Cold-only timings must not decide the winner for cache-resident inputs.
            for dynamic, expected in ((0, {1536, 2048, static_full}), (1, {1536, 2048, full})):
                matched = {r["bucket_m"]: r for key, r in rows.items()
                           if key.endswith(f"x0x{dynamic}x0x1")}
                self.assertEqual(set(matched), expected)
                self.assertEqual(matched[1536]["measured_m"], 1029)
                for r in matched.values():
                    copies = (r["layers"] - 1) * r["measured_m"] * row_bytes
                    self.assertEqual(r["eviction_bytes"] + copies, l2)
                    self.assertLessEqual(copies, l2 // (8 if dynamic else 4))
                    reuse = not dynamic and copies + r["measured_m"] * static_row < l2
                    self.assertEqual(r["replays"], 2 if reuse else 1)

            # The Gemma 4 down projection produces a 44 MiB BF16 activation.
            plan = ptx.load(path, 8192, 512, 2816)
            source = x.flatten()[:8192 * 2816].view(8192, 2816)
            for mode in ("fast", "max"):
                ptx.set_autotune(mode)
                plan.quantize(source, meta)
                stats = plan.tuning_results()["activation_quant"]
                row = stats["2048x2816x2816x0x0x0x1"]
                self.assertEqual((row["mode"], row["layers"], row["replays"]), (mode, 1, 2))
                self.assertEqual(len(row["median_us"]), 3)
                plan.quantize(source, meta)
                self.assertEqual(plan.tuning_results()["activation_quant"], stats)

    def test_lazy_activation_module(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 activation PTX")
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        with tempfile.TemporaryDirectory() as tmp:
            dense = Path(tmp) / "dense"
            dense.mkdir()
            for src in self.manifest.parent.glob("*"):
                (dense / src.name).symlink_to(src)
            quant = self.manifest.parent.parent / "act_quant_nvfp4"
            target = Path(tmp) / quant.name
            target.mkdir()
            for name in ("manifest.json", "act_quant_1x1024.ptx"):
                (target / name).symlink_to(quant / name)
            # Other candidates deliberately missing. Only the default module
            # can be loaded for this uncached shape with measurement disabled.
            plan = ptx.load(dense / "manifest.json", 7, 512, 512)
            x = torch.ones((7, 512), dtype=torch.bfloat16, device="cuda")
            y = plan.quantize(x)
            self.assertEqual(y[0].shape, (7, 256))
            self.assertFalse(plan.tuning_results()["activation_quant"])

    def test_activation_bundle(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled activation profile")
        import ctypes as ct

        torch.cuda.init()
        torch.cuda.current_stream()
        lib = ptx._driver()
        ptr = ct.c_void_p
        lib.glptx_has_quantizer.argtypes = [ptr]
        lib.glptx_load_quantizer.argtypes = [ptr, ct.POINTER(ptr)]
        lib.glptx_release_quantizer.argtypes = [ptr]
        lib.glptx_release_quantizer.restype = None
        doc = json.loads(self.manifest.read_text())
        spec = doc["operations"][doc["default_operation"]]
        quant = self.manifest.parent.parent / spec["activation_bundle"] / "manifest.json"
        for path in (self.manifest, quant):
            dispatch = ptr()
            self.assertEqual(lib.glptx_open(os.fsencode(path), ct.byref(dispatch)), 0, lib.glptx_error())
            self.addCleanup(lib.glptx_close, dispatch)
            self.assertTrue(lib.glptx_has_quantizer(dispatch))
            handle = ptr()
            self.assertEqual(lib.glptx_load_quantizer(dispatch, ct.byref(handle)), 0, lib.glptx_error())
            self.addCleanup(lib.glptx_release_quantizer, handle)
            if path == quant:
                self.assertFalse(lib.glptx_resolve(dispatch, 1, 8192, 8192))
                self.assertIn(b"dense", lib.glptx_error())

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "dense"
            folder.mkdir()
            path = folder / "manifest.json"
            path.write_text(json.dumps(doc))
            dispatch = ptr()
            self.assertEqual(lib.glptx_open(os.fsencode(path), ct.byref(dispatch)), 0)
            self.addCleanup(lib.glptx_close, dispatch)
            self.assertFalse(lib.glptx_has_quantizer(dispatch))
            spec["activation_bundle"] = "../elsewhere"
            path.write_text(json.dumps(doc))
            self.assertNotEqual(lib.glptx_open(os.fsencode(path), ct.byref(ptr())), 0)
            self.assertIn(b"sibling", lib.glptx_error())

    @torch.no_grad()
    def test_activation_quant(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 activation PTX")
        from gemlite.quant_utils import scale_activations_nvfp4_triton

        for dtype in (torch.bfloat16, torch.float16):
            for m, k, stride, activation in [(1, 8192, 8192, "none"), (37, 2048, 2048, "none"),
                                              (13, 768, 1492, "silu_and_mul")]:
                plan = ptx.load(self.manifest, m, 1024, k)
                for dynamic in (False, True):
                    with self.subTest(dtype=dtype, m=m, dynamic=dynamic):
                        x = torch.randn((m, stride), dtype=dtype, device="cuda")
                        x[:, :32] = 0
                        meta = None if dynamic else torch.tensor([448.], device="cuda")
                        expected = scale_activations_nvfp4_triton(
                            x, meta, pre_activation=activation, output_width=k, autotune=False)
                        result = plan.quantize(x, meta, activation)
                        self.assertEqual(tuple(result[2].shape), (1,))
                        if dynamic:
                            size = 4 if m == 1 else 8
                            self.assertEqual(result[2].untyped_storage().nbytes(), size)
                        else:
                            self.assertEqual(result[2].data_ptr(), meta.data_ptr())
                        self.assertTrue(torch.equal(result[0], expected[0]))
                        self.assertTrue(torch.equal(result[1].view(torch.uint8), expected[1].view(torch.uint8)))
                        torch.testing.assert_close(result[2], expected[2])
        with self.assertRaisesRegex((ValueError, RuntimeError), "FP32"):
            plan.quantize(x, torch.ones(1, device="cuda", dtype=dtype), activation)
        with self.assertRaisesRegex(ValueError, "activation"):
            plan.quantize(x, None, "invalid")

    def test_bound_handle_lifetime(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled W64 layout")
        plan = ptx.load(self.manifest, 1, 256, 256)
        a, b, sa, sb, alpha = self.dense_inputs(1, 256, 256)
        plan(a, b, sa, sb, alpha)
        with patch.object(plan.lib, "glptx_unbind_weights", wraps=plan.lib.glptx_unbind_weights) as release:
            first = plan.bind_weights(b, sb)
            second = plan.bind_weights(b, sb)
            handle = first.handle
            self.assertTrue((first(a, sa, alpha) == 256).all().item())
            del first
            release.assert_called_once_with(handle)
            self.assertTrue((second(a, sa, alpha) == 256).all().item())
            b.transpose_(0, 1)
            with self.assertRaisesRegex(ValueError, "B tiles"):
                second(a, sa, alpha)
            b.transpose_(0, 1)
            sb.resize_(1)
            with self.assertRaisesRegex(ValueError, "B scales"):
                second(a, sa, alpha)
            del second
            self.assertEqual(release.call_count, 2)

    def test_audit_array_boundaries(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled routing profile")
        manifest = json.loads(self.manifest.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            for src in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / src.name).symlink_to(src)
            # Non-numeric annotations are cold. Leave their complete array to
            # JSON parsing, even when an inner array ends before a string.
            manifest["variants"][0]["validated_shapes"] = [[1, 256, 256], "annotation]"]
            manifest["dispatch_profiles"][0]["autotuned_shapes"] = {"1x8192x8192": "gemv_1x16x128_v1.ptx"}
            path = Path(tmp) / "audit.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(ptx.load(path, 1, 8192, 8192).kernel_id, "gemv_1x16x128_v1")
            bad = Path(tmp) / "bad.json"
            bad.write_text(path.read_text().replace('"annotation]"', 'invalid'))
            with self.assertRaisesRegex(RuntimeError, "parse_error"):
                ptx.load(bad, 1, 8192, 8192)

    def test_operation_descriptor(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled dense operation")
        import ctypes as ct

        doc = json.loads(self.manifest.read_text())
        name = doc["default_operation"]
        spec = doc["operations"][name]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for field, bad in (("group_size", 32), ("weight_bits", 8), ("has_alpha", False),
                               ("scale_dtype", "bogus"), ("abi", "unimplemented")):
                path = d / (field + ".json")
                path.write_text(json.dumps(dict(doc, operations={name: dict(spec, **{field: bad})})))
                with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "descriptor|ABI"):
                    ptx.load(path, 1, 8192, 8192)
            # A second operation with the same ABI and dimensions must not
            # inherit the first operation's cached winner or calibration.
            variant = next(v for v in doc["variants"] if v["file"] == "gemm_8x32x128.ptx")
            alias = "custom_dense"
            doc["operations"][alias] = spec
            variant["operation"] = alias
            doc["dispatch_profiles"].append(dict(doc["dispatch_profiles"][0], operation=alias,
                rules=[], autotuned_shapes={"1x8192x8192": variant["file"]}))
            path = d / "multi.json"
            path.write_text(json.dumps(doc))
            src = self.manifest.with_name(variant["file"])
            line, body = src.read_bytes().split(b"\n", 1)
            h = json.loads(line.removeprefix(b"// gemlite_ptx "))
            h["operation"] = alias
            (d / src.name).write_bytes(b"// gemlite_ptx " + json.dumps(h).encode() + b"\n" + body)
            lib = ptx._driver()
            lib.glptx_open_operation.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_void_p)]
            lib.glptx_plan_operation.argtypes = [ct.c_void_p]
            lib.glptx_plan_operation.restype = ct.c_char_p
            handle = ct.c_void_p()
            self.assertEqual(lib.glptx_open_operation(os.fsencode(path), alias.encode(), ct.byref(handle)), 0)
            self.addCleanup(lib.glptx_close, handle)
            plan = lib.glptx_resolve(handle, 1, 8192, 8192)
            self.assertTrue(plan)
            self.assertEqual(lib.glptx_id(plan), b"gemm_8x32x128")
            self.assertEqual(lib.glptx_plan_operation(plan), alias.encode())
            # The alias has no offline route for M=8. Measurement must only
            # see its own candidate, even when the default operation has a hit.
            with patch.dict(os.environ, {"GEMLITE_PTX_AUTOTUNE": "none"}):
                offline = ct.c_void_p()
                self.assertEqual(lib.glptx_open_operation(os.fsencode(path), alias.encode(), ct.byref(offline)), 0)
                self.addCleanup(lib.glptx_close, offline)
                self.assertFalse(lib.glptx_resolve(offline, 8, 8192, 8192))
            measured = ct.c_void_p()
            self.assertEqual(lib.glptx_open_tuned(os.fsencode(path), alias.encode(), b"fast", ct.byref(measured)), 0)
            self.addCleanup(lib.glptx_close, measured)
            handle = lib.glptx_resolve(measured, 8, 8192, 8192)
            self.assertTrue(handle)
            args = self.dense_inputs(8, 8192, 8192)
            out = torch.empty((8, 8192), dtype=torch.bfloat16, device="cuda")
            buf = ptx._Buffers(*(t.data_ptr() for t in (*args, out)))
            stream = torch.cuda.current_stream()
            self.assertEqual(lib.glptx_gemm_prepared(handle, ct.byref(buf), stream.cuda_stream), 0)
            stream.synchronize()
            report = json.loads(lib.glptx_tuning_results(measured, None))
            self.assertEqual(set(report["dense"]["8x8192x8192"]["median_us"]), {variant["file"]})

    @torch.no_grad()
    def test_fused_alpha(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 activation PTX")
        for m, k, name, fused in [(1, 19968, "silu_and_mul", True), (4, 8192, "none", True),
                                  (5, 8192, "none", False), (13, 768, "gelu_and_mul", False)]:
            with self.subTest(m=m, k=k, name=name):
                plan = ptx.load(self.manifest, m, 1024, k)
                width = 2*k if name.endswith("_and_mul") else k
                x = torch.randn(m, width, dtype=torch.bfloat16, device="cuda")
                weight = torch.tensor([331.125], dtype=torch.float32, device="cuda")
                a, sa, mult = plan.quantize(x, None, name)
                q, sq, alpha = plan.quantize_for_gemm(x, weight, name)
                self.assertEqual(alpha.untyped_storage().nbytes(), 4 if fused else 8)
                self.assertTrue(torch.equal(q, a))
                self.assertTrue(torch.equal(sq.view(torch.uint8), sa.view(torch.uint8)))
                self.assertTrue(torch.equal(alpha, 1.0 / (weight * mult)))

    @torch.no_grad()
    def test_persistent_tiles(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the persistent W64 kernels")
        # More tiles than SMs and an odd number of K256 pairs exercise
        # inter-tile ring wrap, scale parity, and a partial last tile.
        m, k, n = 1025, 768, 6656
        a = torch.full((m, k//2), 0x22, dtype=torch.uint8, device="cuda")
        b = torch.full((k//128, n//64, 4096), 0x22, dtype=torch.uint8, device="cuda")
        sa = torch.ones((m, k//16), dtype=torch.float8_e4m3fn, device="cuda")
        sb = torch.ones((k//128, n//64, 512), dtype=torch.float8_e4m3fn, device="cuda")
        alpha = torch.ones(1, device="cuda")
        for version in (2, 3):
            path = self.manifest.with_name(f"gemm_128x256x128_v{version}.ptx")
            result = ptx.load(path, m, n, k)(a, b, sa, sb, alpha)
            self.assertTrue(torch.all(result == k).item())

        # Nonuniform output catches swapped or missing 32-column strips.
        a.random_(0, 2).add_(1).mul_(0x22)
        b.random_(0, 2).add_(1).mul_(0x22)
        reference = ptx.load(self.manifest.with_name("gemm_32x64x128.ptx"), m, n, k)(a, b, sa, sb, alpha)
        for v in json.loads(self.manifest.read_text())["variants"]:
            path = self.manifest.with_name(v["file"])
            header = json.loads(path.read_bytes().split(b"\n", 1)[0].removeprefix(b"// gemlite_ptx "))
            if header["launch"]["tensor_maps"]:
                with self.subTest(kernel=path.name):
                    result = ptx.load(path, m, n, k)(a, b, sa, sb, alpha)
                    self.assertTrue(torch.equal(result, reference))

    def test_native_abi_validation(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled NVFP4 ABI")
        src = self.manifest.with_name("gemm_8x32x128.ptx")
        line, body = src.read_bytes().split(b"\n", 1)
        h = json.loads(line.removeprefix(b"// gemlite_ptx "))
        # A new split factor does not require a loader change. Wrong offsets,
        # map layouts or impossible thread counts must still fail.
        for tag in ("split", "params", "threads", "maps"):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as tmp:
                changed = json.loads(json.dumps(h))
                if tag == "split":
                    changed["constraints"]["k_splits"] = 2
                elif tag == "threads":
                    changed["launch"]["threads"] = 32768
                elif tag == "params":
                    changed["launch"]["params"].pop()
                else:
                    changed["launch"]["tensor_maps"] = [["bad", 0, 0, 0]]
                dest = Path(tmp) / src.name
                dest.write_bytes(b"// gemlite_ptx " + json.dumps(changed).encode() + b"\n" + body)
                if tag == "split":
                    self.assertEqual(ptx.load(dest, 8, 1280, 8192).kernel_id, src.stem)
                else:
                    with self.assertRaises(RuntimeError):
                        ptx.load(dest, 8, 1280, 8192)

        src = self.manifest.with_name("gemm_128x256x128_v3.ptx")
        line, body = src.read_bytes().split(b"\n", 1)
        for output_map in (
            ["c"], ["c", "32", 64, 64], ["c", 32.0, 64, 64],
            ["c", 32, 64, 128], ["c", 64, 64, 64], ["c", 128, 64, 256],
        ):
            with self.subTest(output_map=output_map), tempfile.TemporaryDirectory() as tmp:
                h = json.loads(line.removeprefix(b"// gemlite_ptx "))
                h["launch"]["tensor_maps"][-1] = output_map
                dest = Path(tmp) / src.name
                dest.write_bytes(b"// gemlite_ptx " + json.dumps(h).encode() + b"\n" + body)
                with self.assertRaisesRegex(RuntimeError, "tensor map"):
                    ptx.load(dest, 128, 512, 512)

    def test_driver_is_metadata(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled routing profile")
        with tempfile.TemporaryDirectory() as tmp:
            for path in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / path.name).symlink_to(path)
            for value in ("585.00.00", None):
                manifest = json.loads(self.manifest.read_text())
                for row in [*manifest["dispatch_profiles"], *manifest["ranking"], manifest["fallback"]]:
                    if value is None:
                        row.pop("driver", None)
                    else:
                        row["driver"] = value
                path = Path(tmp) / f"{value}.json"
                path.write_text(json.dumps(manifest))
                for m, n, k in [(512, 8192, 8192), (1, 4608, 6656), (37, 39936, 6656),
                                (37, 16384, 8192)]:
                    with self.subTest(driver=value, m=m, n=n):
                        self.assertEqual(ptx.load(path, m, n, k).kernel_id,
                                         ptx.load(self.manifest, m, n, k).kernel_id)
                device = torch.device("cuda", torch.cuda.current_device())
                self.assertTrue(ptx._load_packer(str(path), 4608, 6656, device).requires_pack)
                # Independently exercise ranking and fallback as packing authorities.
                del manifest["dispatch_profiles"]
                if value is None:
                    manifest["ranking"] = []
                else:
                    del manifest["fallback"]
                path = Path(tmp) / f"{value}-packer.json"
                path.write_text(json.dumps(manifest))
                self.assertTrue(ptx._load_packer(str(path), 4608, 6656, device).requires_pack)

    def test_dispatch_profiles(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled routing profile")
        manifest = json.loads(self.manifest.read_text())
        # Exercise profile rules without any exact override from the bundled cache.
        profile = dict(manifest["dispatch_profiles"][0], autotuned_shapes={})
        with tempfile.TemporaryDirectory() as tmp:
            for path in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / path.name).symlink_to(path)

            def load(name, profiles):
                path = Path(tmp) / (name + ".json")
                path.write_text(json.dumps(dict(manifest, dispatch_profiles=profiles)))
                return ptx.load(path, 1, 4608, 6656).kernel_id

            # Older schema-1 profiles predate kernel_type. A different type
            # can have its own shape keys and no dense-specific fields.
            legacy = dict(profile)
            del legacy["kernel_type"]
            self.assertEqual(load("legacy_dense", [legacy]), "gemv_1x16x128_v2")
            # Removing the optional distance limit restores the legacy bucket.
            unbounded = dict(profile)
            unbounded.pop("max_reference_ratio")
            path = Path(tmp) / "unbounded.json"
            path.write_text(json.dumps(dict(manifest, dispatch_profiles=[unbounded])))
            self.assertEqual(ptx.load(path, 29, 8192, 6912).kernel_id, "gemm_8x32x128")
            self.assertEqual(ptx.load(path, 29, 8192, 6912).tuning_results()["dense"], {})
            other_type = {"kernel_type": "activation_quant", "autotuned_shapes": {"1x6656": "q.ptx"}}
            self.assertEqual(load("mixed_types", [other_type, profile]), "gemv_1x16x128_v2")

            # This bucket also has a legacy rank, so a nonmatch must leave it alone.
            for field, value in [("operation", "dense_mxfp8_bf16"), ("target", "sm_100a"),
                                 ("gpu", "other"), ("layout", "other"),
                                 ("sm_count", 1), ("kernel_type", "activation_quant")]:
                other = dict(profile, **{field: value})
                self.assertEqual(load(field, [other]), "gemm_8x32x128")
                self.assertEqual(load(field + "_both", [other, profile]), "gemv_1x16x128_v2")
            with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
                load("duplicates", [profile, profile])
            hit = next(rule for rule in profile["rules"] if rule["file"] == "gemv_1x16x128_v2.ptx")
            for tag, rules, error in [
                ("overlap", [hit, hit], "Overlapping"),
                ("invalid", [dict(hit, k_range=[2048, 1])], "interval"),
                ("missing", [dict(hit, file="missing.ptx")], "incompatible"),
                ("wrong_m", [dict(hit, file="gemv_2x32x128.ptx")], "incompatible"),
            ]:
                with self.assertRaisesRegex(RuntimeError, error):
                    load(tag, [dict(profile, rules=rules)])
            with self.assertRaisesRegex(RuntimeError, "Incompatible"):
                ptx.load(self.manifest.with_name("gemv_1x16x128_v1.ptx"), 2, 1280, 8192)

    def test_autotuned_shapes(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires the bundled routing profile")
        manifest = json.loads(self.manifest.read_text())
        profile = manifest["dispatch_profiles"][0]
        with tempfile.TemporaryDirectory() as tmp:
            for path in self.manifest.parent.glob("*.ptx"):
                (Path(tmp) / path.name).symlink_to(path)

            def snapshot(name, *profiles):
                path = Path(tmp) / (name + ".json")
                path.write_text(json.dumps(dict(manifest, dispatch_profiles=profiles)))
                return path

            # Asymmetric keys catch N/K swaps. These two winners deliberately
            # override the normal rules. A different GPU must ignore them.
            tuned = dict(profile, autotuned_shapes={
                "1x6656x4608": "gemm_8x32x128.ptx",
                "1x4608x6656": "gemm_1x32x128.ptx",
            })
            exact_only = dict(tuned)
            del exact_only["rules"]
            exact_path = snapshot("only", exact_only)
            self.assertEqual(ptx.load(exact_path, 1, 4608, 6656).kernel_id, "gemm_8x32x128")
            legacy = dict(profile)
            del legacy["autotuned_shapes"]
            other = dict(tuned, gpu="other")
            path = snapshot("exact", other, tuned)
            plan = ptx.load(path, 1, 4608, 6656)
            self.assertEqual(plan.kernel_id, "gemm_8x32x128")
            path.unlink()
            self.assertEqual(ptx.load(path, 1, 6656, 4608).kernel_id, "gemm_1x32x128")
            self.assertEqual(ptx.load(path, 2, 4608, 6656).kernel_id, "gemv_2x32x128")
            self.assertEqual(ptx.load(snapshot("legacy", other, legacy), 1, 4608, 6656).kernel_id,
                             "gemv_1x16x128_v2")
            # Query the C API directly so Python's cached Plan cannot mask a miss.
            import ctypes as ct
            dispatch = ct.c_void_p()
            self.assertEqual(plan.lib.glptx_open_tuned(os.fsencode(exact_path), None, b"none", ct.byref(dispatch)), 0)
            self.addCleanup(plan.lib.glptx_close, dispatch)
            resolve = plan.lib.glptx_resolve
            first = resolve(dispatch, 1, 4608, 6656)
            self.assertTrue(first)
            second = resolve(dispatch, 2, 4608, 6656)
            self.assertTrue(second)
            self.assertEqual(resolve(dispatch, 2, 4608, 6656), second)
            for m in range(3, 70):
                self.assertTrue(resolve(dispatch, m, 4608, 6656))
            self.assertEqual(resolve(dispatch, 1, 4608, 6656), first)
            self.assertEqual(plan.lib.glptx_id(plan.handle), b"gemm_8x32x128")

            for i, (bad, error) in enumerate([
                ([], "autotuned_shapes object"),
                ({"01x6656x4608": "gemm_8x32x128.ptx"}, "key"),
                ({"1x6656x4608x": "gemm_8x32x128.ptx"}, "key"),
                ({"1x6656": "gemm_8x32x128.ptx"}, "key"),
                ({"2147483648x6656x4608": "gemm_8x32x128.ptx"}, "key"),
                ({"0x6656x4608": "gemm_8x32x128.ptx"}, "key"),
                ({"1x6656x4608": "missing.ptx"}, "incompatible"),
                ({"2x6656x4608": "gemv_1x16x128_v1.ptx"}, "incompatible"),
                ({"8x256x1280": "gemm_splitk_8x32x128.ptx"}, "incompatible"),
                ({"1x6656x4609": "gemm_8x32x128.ptx"}, "incompatible"),
                ({"1x6656x1000000": "gemm_8x32x128.ptx"}, "dimensions"),
            ]):
                with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, error):
                    ptx.load(snapshot(str(i), dict(profile, autotuned_shapes=bad)), 1, 4608, 6656)

    def test_explicit_file_and_corruption(self):
        self.addCleanup(ptx.set_autotune, ptx._autotune)
        ptx.set_autotune(None)
        plan = ptx.load(self.manifest, 4096, 8192, 8192)
        path = self.manifest.with_name(plan.kernel_id + ".ptx")
        direct = ptx.load(path, 4096, 8192, 8192)
        self.assertEqual(plan.kernel_id, direct.kernel_id)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / path.name
            bad.write_bytes(path.read_bytes() + b"// modified")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                ptx.load(bad, 4096, 8192, 8192)

    @torch.no_grad()
    def test_packed_and_regular(self):
        torch.manual_seed(13)
        for m, k, calibrated in [(4096, 8192, False), (16384, 16384, True)]:
            with self.subTest(m=m), torch.cuda.stream(torch.cuda.Stream()):
                self.compare(m, k, calibrated)
                torch.cuda.synchronize()

    @torch.no_grad()
    def test_decode_and_fallback(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled kernels with M tails")
        for m, n, k, calibrated in [
            (1, 4608, 6656, True), (1, 4096, 4096, True),
            (2, 1280, 8192, True), (2, 4096, 4096, True),
            (1, 6144, 2048, True), (2, 6144, 2048, True),
            (4, 4608, 6656, True), (8, 1280, 8192, False),
            (16, 3072, 8192, True), (24, 1408, 2816, False), (32, 2048, 768, True),
            (37, 16384, 8192, False),
        ]:
            with self.subTest(m=m, n=n, k=k), torch.cuda.stream(torch.cuda.Stream()):
                self.compare(m, k, calibrated, n=n)
                torch.cuda.synchronize()

    @torch.no_grad()
    def test_pack_once_and_checkpoint(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled W64 layout")
        n, k = 1024, 2048
        idx = torch.randint(16, (n, k), device="cuda", dtype=torch.uint8)
        packed = idx[:, ::2] | (idx[:, 1::2] << 4)
        sw = torch.rand(n, k // 16, device="cuda").add_(1).to(torch.float8_e4m3fn)
        args = dict(scales=sw, meta_scale=torch.tensor(256.), input_scale=torch.tensor([1. / 256]))
        helper = A4W4_NVFP_dynamic(dtype=torch.bfloat16)
        legacy = helper.from_packed_weights(packed, **args)
        self.assertEqual(len(legacy.get_meta_args()), 12)
        gemlite.set_backend("ptx")
        x = torch.randn(37, k, dtype=torch.bfloat16, device="cuda")
        with self.assertRaisesRegex(ValueError, "Backend and weight layout differ"):
            legacy(x)
        lib = ptx._driver()
        with patch.object(lib, "glptx_pack_weights", wraps=lib.glptx_pack_weights) as convert:
            layer = helper.from_weights(idx, **args)
            self.assertEqual(convert.call_count, 1)
            self.assertEqual(layer.W_q.untyped_storage().nbytes(), n * k // 2)
            self.assertEqual(layer.scales.untyped_storage().nbytes(), n * k // 16)
            self.assertNotEqual(layer.scales.data_ptr(), sw.data_ptr())
            self.assertEqual(layer.get_meta_args()[12:], [ptx.PACKERS["gemlite_nvfp4_w64_lane4"].id, n, k])
            checkpoint = io.BytesIO()
            torch.save(torch.nn.Sequential(layer).state_dict(), checkpoint)
            checkpoint.seek(0)
            loaded = torch.nn.Sequential(gemlite.GemLiteLinear())
            loaded.load_state_dict(torch.load(checkpoint, weights_only=True))
            for m in (1, 13, 37):
                self.assertTrue(torch.equal(layer(x[:m]), loaded(x[:m])))
            self.assertEqual(convert.call_count, 1)
            expected = helper.from_packed_weights(packed, **args)
            self.assertTrue(torch.equal(layer(x), expected(x)))
            self.assertEqual(convert.call_count, 2)

        bad = layer.state_dict()
        bad["scales"] = bad["scales"].flatten()
        with self.assertRaisesRegex(ValueError, "W64 B scales"):
            gemlite.GemLiteLinear().load_state_dict(bad)
        bad = layer.state_dict()
        bad["metadata"] = bad["metadata"].clone()
        bad["metadata"][12] = -1
        with self.assertRaisesRegex(ValueError, "Unknown GemLite PTX"):
            gemlite.GemLiteLinear().load_state_dict(bad)

    @torch.no_grad()
    def test_ptx_logical_k(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 kernels")
        gemlite.set_backend("ptx")
        helper = A4W4_NVFP_dynamic(dtype=torch.bfloat16)
        n = 2816
        for k, physical in ((704, 768), (2112, 2304)):
            w = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda")
            sw = torch.randint(38, 75, (n, k // 16), dtype=torch.uint8, device="cuda")
            indices = torch.stack((w & 15, w >> 4), -1).flatten(1)
            pad = physical - k
            for calibrated in (False, True):
                args = dict(meta_scale=torch.tensor(256.),
                            input_scale=torch.tensor([1. / 256]) if calibrated else None)
                layer = helper.from_packed_weights(w, scales=sw, **args)
                unpacked = helper.from_weights(indices, scales=sw.view(torch.float8_e4m3fn), **args)
                ref = helper.from_packed_weights(
                    torch.nn.functional.pad(w, (0, pad // 2)),
                    scales=torch.nn.functional.pad(sw, (0, pad // 16), value=0x38), **args)
                self.assertEqual(layer.get_meta_args()[13:], [n, physical, k])
                self.assertEqual(layer.orig_shape.tolist(), [n, k])
                for packed in (layer, unpacked):
                    self.assertTrue(torch.equal(packed.W_q, ref.W_q))
                    self.assertTrue(torch.equal(packed.scales.view(torch.uint8), ref.scales.view(torch.uint8)))
                    self.assertEqual(packed.W_q.untyped_storage().nbytes(), n * physical // 2)
                    self.assertEqual(packed.scales.untyped_storage().nbytes(), n * physical // 16)
                restored = gemlite.GemLiteLinear()
                restored.load_state_dict(layer.state_dict())
                self.assertEqual(restored.in_features, k)
                for m, activation in ((1, "none"), (16, "gelu_tanh_and_mul")):
                    layer.pre_activation = ref.pre_activation = restored.pre_activation = activation
                    parts = 1 if activation == "none" else 2
                    x = torch.randn((m, parts * k), device="cuda", dtype=torch.bfloat16)
                    padded = torch.cat([torch.nn.functional.pad(t, (0, pad)) for t in x.chunk(parts, -1)], -1)
                    expected = ref(padded)
                    with patch.object(torch.nn.functional, "pad", side_effect=AssertionError("forward pad")):
                        self.assertTrue(torch.equal(layer(x), expected))
                        self.assertTrue(torch.equal(restored(x), expected))
                    # A different logical width can have the same rounded K.
                    with self.assertRaisesRegex(ValueError, "logical weight width"):
                        layer(x[:, :parts * (k - 32)])
                state = layer.state_dict()
                state["metadata"] = state["metadata"].clone()
                state["metadata"][15] -= 64
                with self.assertRaisesRegex(ValueError, "logical width"):
                    restored.load_state_dict(state)
                truncated = layer.state_dict()
                truncated["metadata"] = truncated["metadata"][:15]
                with self.assertRaisesRegex(ValueError, "logical width"):
                    restored.load_state_dict(truncated)

        # Reject incomplete scale groups before nibble packing or padding.
        for bad_k, packed in ((703, False), (702, True), (0, True)):
            with self.subTest(k=bad_k, packed=packed), patch.object(layer, "in_features", bad_k):
                weights = w[:, :bad_k // 2] if packed else indices[:, :bad_k]
                with self.assertRaisesRegex(ValueError, "positive multiple of 16"):
                    layer.pack_ptx(weights, sw[:, :bad_k // 16], zeros=None, packed=packed)

    @torch.no_grad()
    def test_padded_ptx_graph(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled NVFP4 kernels")
        gemlite.set_backend("ptx")
        with torch.cuda.stream(torch.cuda.Stream()):
            linear = torch.nn.Linear(704, 512, bias=True, device="cuda", dtype=torch.bfloat16)
            layer = A4W4_NVFP_dynamic(dtype=torch.bfloat16).from_linear(linear, del_orig=False)
            self.assertEqual(layer.in_features, 704)
            x = torch.randn((2, 8, 704), device="cuda", dtype=torch.bfloat16)
            expected = layer(x)
            self.assertEqual(tuple(expected.shape), (2, 8, 512))
            torch.compiler.reset()
            compiled = torch.compile(layer, backend="eager", fullgraph=True)
            self.assertTrue(torch.equal(compiled(x), expected))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = layer(x)
            x.normal_()
            graph.replay()
            self.assertTrue(torch.equal(captured, layer(x)))

    def test_layout_selection_precedes_kernel_selection(self):
        if self.manifest != ptx.DEFAULT_MANIFEST:
            self.skipTest("Requires bundled W64 layout")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = json.loads(self.manifest.read_text())
            manifest["weight_layout"] = "unknown_layout"
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest))
            gemlite.set_backend("ptx", manifest=path)
            with self.assertRaisesRegex(RuntimeError, "No compatible PTX weight layout"):
                A4W4_NVFP_dynamic(dtype=torch.bfloat16).from_packed_weights(
                    torch.zeros(64, 128, device="cuda", dtype=torch.uint8),
                    scales=torch.ones(64, 16, device="cuda", dtype=torch.float8_e4m3fn),
                )
            with self.assertRaisesRegex(RuntimeError, "No compatible full tile"):
                ptx.load(path, 37, 4608, 6656)

    def compare(self, m, k, calibrated, n=None):
        n = k if n is None else n
        w = torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda")
        sw = torch.rand(n, k // 16, device="cuda").add_(1).to(torch.float8_e4m3fn)
        bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        gemlite.set_backend("ptx")
        layer = A4W4_NVFP_dynamic(dtype=torch.bfloat16).from_packed_weights(
            w,
            bias=bias,
            scales=sw,
            meta_scale=torch.tensor(256.0, device="cuda"),
            input_scale=torch.tensor([1.0 / 256], device="cuda") if calibrated else None,
        )
        batch = 2 if m % 2 == 0 else 1
        x = torch.randn((batch, m // batch, k), dtype=torch.bfloat16, device="cuda")
        with patch.object(Autotuner, "run", side_effect=AssertionError("runtime autotuning")):
            with patch.object(core, "scale_activations_nvfp4", side_effect=AssertionError("Triton activation")):
                y = layer(x)
            # Each case compiles a separate layer. Do not share the Dynamo
            # specialization budget across the independent shapes in this suite.
            torch.compiler.reset()
            compiled = torch.compile(layer, backend="eager", fullgraph=True)
            self.assertTrue(torch.equal(compiled(x), y))
            plan = ptx.load(self.manifest, m, n, k)
            q, sa, mx = core.scale_activations_nvfp4(x, meta_scale=layer.input_meta_scale, autotune=False)
            alpha = 1.0 / (layer.meta_scale * mx)
            tensors = (q, layer.W_q, sa, layer.scales, alpha)
            op = plan.bind(*tensors)
            bound = plan.bind_weights(layer.W_q, layer.scales)
            self.assertTrue(torch.equal(bound(q, sa, alpha), op()))
            # Keep the first output live while changing both pointers and values.
            other_q = torch.zeros_like(q)
            self.assertEqual(bound(other_q, sa.clone(), alpha.clone()).count_nonzero().item(), 0)
            self.assertTrue(torch.equal(bound(q, sa, alpha), op()))
            with self.assertRaisesRegex((ValueError, RuntimeError), "FP32"):
                bound(q, sa, alpha.to(torch.bfloat16))
            if m % 16:
                self.assertEqual(sa.shape[0], (m + 15) // 16 * 16)
                self.assertTrue(torch.equal(op(), plan(q, layer.W_q, sa[:m], layer.scales, alpha)))
                with self.assertRaisesRegex(ValueError, "A scales"):
                    plan.bind(q, layer.W_q, sa[:m - 1], layer.scales, alpha)
            if plan.requires_pack:
                for index in (1, 3):
                    self.assertIs(op._tensors[index], tensors[index])
                with patch.object(plan.lib, "glptx_pack_weights", side_effect=AssertionError("repack")):
                    self.assertTrue(torch.equal(layer(x), y))
                    self.assertTrue(torch.equal(plan.bind(*tensors)(), op()))
            with self.assertRaisesRegex(ValueError, "FP32"):
                plan.bind(q, layer.W_q, sa, layer.scales, alpha.bfloat16())
            with self.assertRaisesRegex(ValueError, "CUDA device"):
                plan.bind(q, layer.W_q, sa, layer.scales, alpha.cpu())
            with self.assertRaisesRegex(RuntimeError, "aligned"):
                offset = torch.ones(2, device="cuda")[1:]
                plan.bind(q, layer.W_q, sa, layer.scales, offset)
            with self.assertRaisesRegex(ValueError, "B scales"):
                plan.bind(q, layer.W_q, sa, layer.scales.flatten(), alpha)
            with self.assertRaisesRegex(ValueError, "dense NVFP4"):
                layer.forward_manual(x, "GEMM_SPLITK")
            self.assertTrue(torch.equal((op() + bias).view_as(y), y))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = layer(x)
                direct = op()
                weight_only = bound(q, sa, alpha)
            graph.replay()
            self.assertTrue(torch.equal(captured, y))
            self.assertTrue(torch.equal(weight_only, direct))
            self.assertTrue(torch.equal((direct + bias).view_as(y), y))
            if plan.requires_pack:
                # The direct API still accepts standard NVFP4 input views
                # at bind time. The resulting binding owns its packed tensors.
                raw = plan.bind(q, w.T, sa, sw.T.contiguous().T, alpha)
                self.assertTrue(torch.equal(raw(), op()))
                self.assertNotEqual(raw._tensors[1].data_ptr(), w.data_ptr())
                del raw
            q.zero_()
            self.assertEqual(op().count_nonzero().item(), 0)
            graph.replay()
            self.assertEqual(direct.count_nonzero().item(), 0)
            self.assertTrue(torch.equal(captured, y))
            self.assertTrue(torch.equal(weight_only, direct))

        gemlite.set_backend("triton")
        with self.assertRaisesRegex(ValueError, "Backend and weight layout differ"):
            layer(x)
        ref = A4W4_NVFP_dynamic(dtype=torch.bfloat16).from_packed_weights(
            w, bias=bias, scales=sw, meta_scale=torch.tensor(256.0, device="cuda"),
            input_scale=torch.tensor([1.0 / 256], device="cuda") if calibrated else None,
        )
        # The optimized PTX can use tile sizes and warp counts that Triton
        # does not support. Use a stock full-K configuration for the reference.
        from gemlite.triton_kernels.gemm_kernels import get_default_config_nvidia
        config = get_default_config_nvidia()[1].all_kwargs()
        config["NUM_STAGES"] = config["num_stages"]
        gemm = core.GEMLITE_TRITON_MAPPING["GEMM"].kernel[1]
        with patch.object(gemm, "run", lambda *a, **kw: gemm.fn.run(*a, **kw, **config)):
            expected = ref.forward_manual(x, "GEMM")
            if plan.kernel_id.startswith(("gemv_", "gemm_splitk_")):
                # The cooperative FP32 sum can cross a BF16 rounding boundary.
                error = (y.float() - expected.float()).norm() / expected.float().norm()
                self.assertLess(error.item(), 0.002)
            else:
                self.assertTrue(torch.equal(expected, y))


if __name__ == "__main__":
    unittest.main()
