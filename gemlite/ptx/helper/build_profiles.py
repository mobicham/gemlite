#!/usr/bin/env python3
"""Update SM120 fallback profiles and audited shapes from separate offline CSVs."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def _variants(manifest):
    if manifest["schema"] != 1:
        raise ValueError("Expected manifest schema 1")
    variants = {v["file"]: v for v in manifest["variants"]}
    if len(variants) != len(manifest["variants"]):
        raise ValueError("Repeated PTX filename")
    return variants


def _check_shape(manifest, variants, row):
    file = row["file"]
    if file not in variants:
        raise ValueError(f"Unknown PTX file {file}")
    v = variants[file]
    if row["body_sha256"] != v["body_sha256"]:
        raise ValueError(f"Stale PTX checksum for {file}")
    if "operations" in manifest:
        spec = manifest["operations"].get(v["operation"])
        if not spec or spec["kernel_type"] != "dense":
            raise ValueError(f"Unknown dense operation for {file}")
        alignment = spec["k_alignment"]
    else:
        if v["operation"] != "dense_nvfp4_bf16":
            raise ValueError(f"Unknown legacy operation for {file}")
        alignment = 256
    c = v["constraints"]
    m, n, k = (int(row[x]) for x in ("m", "n", "k"))
    bm, bn, bk = c["mnk_multiple"]
    if not (min(m, n, k, bm, bn, bk) > 0 and max(m*n, m*k, n*k) < 2**31
            and c["fixed_nk"] is None and c.get("fixed_m", m) == m
            and (c.get("m_tail", False) or m % bm == 0)
            and n % bn == k % bk == k % alignment == 0
            and k // bk >= c.get("k_splits", 1)
            and (v["layout"] != "gemlite_nvfp4_w64_lane4" or n % 64 == 0)):
        raise ValueError(f"Invalid shape for {file} at M={m}, N={n}, K={k}")
    return m, n, k


def with_validated_shapes(manifest, audits):
    """Replace coverage from a complete audit export, independently of timings."""
    variants = _variants(manifest)
    shapes = defaultdict(set)
    for row in audits:
        m, n, k = _check_shape(manifest, variants, row)
        shapes[row["file"]].add((m, k, n))
    if not shapes:
        raise ValueError("Expected at least one audited PTX shape")
    return dict(manifest, validated_shape_order=["M", "K", "N"], variants=[
        dict(v, validated_shapes=[list(shape) for shape in sorted(shapes[file])])
        for file, v in variants.items()
    ])


def build(manifest, measurements):
    variants = _variants(manifest)
    hardware = set()
    points = defaultdict(list)
    for r in measurements:
        m, n, k = _check_shape(manifest, variants, r)
        file = r["file"]
        v = variants[file]
        hardware.add((r["gpu"], r["driver"], int(r["sm_count"]), v["layout"], v["target"], v["operation"]))
        bm, bn, _ = v["constraints"]["mnk_multiple"]
        us = float(r["us"])
        if not math.isfinite(us) or us <= 0:
            raise ValueError(f"Invalid measurement for {file} at {(m, n, k)}")
        blocks = ((m + bm - 1) // bm) * (n // bn)
        points[file, blocks, n, k].append(us)
    if len(hardware) != 1:
        raise ValueError("Each profile must cover one GPU, driver, SM count, layout, target and operation")
    gpu, driver, sms, layout, target, operation = hardware.pop()
    if sms < 1 or not gpu or not driver:
        raise ValueError("Incomplete GPU metadata")
    profiles = defaultdict(list)
    for (file, blocks, n, k), times in points.items():
        profiles[file].append([blocks, n, k, round(statistics.median(times), 5)])
    return dict(manifest, fallback=dict(
        gpu=gpu, driver=driver, layout=layout, policy="tile_knn_v2",
        sm_count=sms, target=target, operation=operation, profiles=dict(profiles),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("measurements", type=Path, nargs="?", help="Offline timing CSV")
    parser.add_argument("output", type=Path)
    parser.add_argument("--validated-shapes", type=Path, help="Complete audited-shape CSV")
    args = parser.parse_args()
    if not args.measurements and not args.validated_shapes:
        parser.error("provide measurements or --validated-shapes")
    new = json.loads(args.manifest.read_text())
    if args.measurements:
        with args.measurements.open(newline="") as f:
            new = build(new, csv.DictReader(f))
    if args.validated_shapes:
        with args.validated_shapes.open(newline="") as f:
            new = with_validated_shapes(new, csv.DictReader(f))
    with args.output.open("x") as f:
        f.write(json.dumps(new, separators=(",", ":")) + "\n")
