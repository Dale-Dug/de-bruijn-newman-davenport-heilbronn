#!/usr/bin/env python3
"""Independent integer-grid and polygon winding audit for the DH finite bridge."""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

PLAN_SHA256 = "1ff50bbc332ddd4c402aaf9ce5fa17b3bdb8d08a39d59c9f1ffded2ed497c41c"


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def audited_plan(path):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PLAN_SHA256, "plan digest mismatch")
    blocks = json.loads(raw)["blocks"]
    require(len(blocks) == 1828, "incorrect block count")
    last = 407500
    for i, block in enumerate(blocks):
        left, right = block["left_index"], block["right_index"]
        center, size = block["center_index"], block["FFT_size"]
        require(block["id"] == i and left == last < right, f"coverage at block {i}")
        require(size > 0 and size & (size - 1) == 0 and size <= 2**19, "FFT size")
        require(center - size // 2 + 32 == left and right <= center + size // 2 - 33,
                f"stencil at block {i}")
        last = right
    require(last == 640000000, "incorrect endpoint")
    return blocks


def exact_intercept(p, q):
    """Sign of the real intercept of a segment straddling the real axis."""
    # The denominator is positive. Avoid subtracting rounded products.
    numerator = (Fraction.from_float(float(p.real)) * abs(Fraction.from_float(float(q.imag)))
                 + Fraction.from_float(float(q.real)) * abs(Fraction.from_float(float(p.imag))))
    return (numerator > 0) - (numerator < 0)


def independent_increment(vertices, events=None, offset=0):
    """Positive-ray count minus endpoint change of 1[Im>0], on exact dyadics."""
    z = np.asarray(vertices)
    require(z.ndim == 1 and z.dtype == np.complex128 and z.size >= 1,
            "vertices must be a nonempty complex128 vector")
    require(np.isfinite(z).all() and not np.any(z == 0), "nonfinite or zero vertex")
    p, q = z[:-1], z[1:]
    # Vertices on opposite sides of zero on a horizontal real segment require
    # rejection too; they do not appear in the general straddle list.
    on_axis = (p.imag == 0) & (q.imag == 0)
    require(not np.any(on_axis & (np.signbit(p.real) != np.signbit(q.real))),
            "real segment contains zero")
    upper = z.imag > 0
    changes = np.flatnonzero(upper[:-1] != upper[1:])
    a, b = p[changes], q[changes]
    direction = np.where(upper[changes + 1], 1, -1)
    # Equal strict signs of endpoint real parts determine intercept sign
    # immediately. Otherwise compute the interpolated intercept exactly.
    positive = (a.real > 0) & (b.real > 0)
    negative = (a.real < 0) & (b.real < 0)
    for i in np.flatnonzero(~(positive | negative)):
        sign = exact_intercept(a[i], b[i])
        require(sign != 0, "straddling segment contains zero")
        if sign > 0:
            positive[i] = True
    score = int(direction[positive].sum(dtype=np.int64))
    if events is not None:
        events.extend([[offset + int(j), -int(d)]
                       for j, d in zip(changes[~positive], direction[~positive])])
    return score - (int(upper[-1]) - int(upper[0]))


def joined(p, q, ep, eq):
    """Exact convex-disk test using either endpoint enclosure, accounting for both."""
    coords = [float(i) for i in [p.real, p.imag, q.real, q.imag, ep, eq]]
    require(all(math.isfinite(i) for i in coords) and ep >= 0 and eq >= 0,
            "invalid join inputs")
    x, y, u, v, e, f = map(Fraction.from_float, coords)
    distance2 = (x-u)**2 + (y-v)**2
    require(distance2 <= (e+f)**2, "duplicate endpoint disks disjoint")
    require(x*x+y*y > max(e*e, distance2) or u*u+v*v > max(f*f, distance2),
            "join triangle not enclosed in an origin-free convex disk")
    return independent_increment(np.array([p,q], dtype=np.complex128))


def check_tubes(vertices, radius):
    """Exact comparison of each segment's Euclidean distance with a dyadic radius."""
    p, q = vertices[:-1], vertices[1:]
    # Strictly separating an axis-aligned half-plane needs no arithmetic.
    cheap = ((np.minimum(p.real,q.real) > radius) | (np.maximum(p.real,q.real) < -radius) |
             (np.minimum(p.imag,q.imag) > radius) | (np.maximum(p.imag,q.imag) < -radius))
    radius2 = Fraction.from_float(radius)**2
    for i in np.flatnonzero(~cheap):
        x, y, u, v = (Fraction.from_float(float(c)) for c in
                      [p[i].real, p[i].imag, q[i].real, q[i].imag])
        dx, dy = u-x, v-y
        if x*dx+y*dy >= 0:
            ok = x*x+y*y > radius2
        elif u*dx+v*dy <= 0:
            ok = u*u+v*v > radius2
        else:
            # Perpendicular foot inside the segment.
            ok = (x*v-y*u)**2 > radius2*(dx*dx+dy*dy)
        require(ok, f"origin in tube at local cell {i}")


def check_block(block, receipt, rebuild):
    require(receipt["status"] == "PASS_GEOMETRY" and receipt["block"] == block,
            "block descriptor or status")
    div = receipt["divisor"]
    require(type(div) is int and div in (1,2,4), "unsupported subdivision")
    cells = (block["right_index"]-block["left_index"])*div
    require(receipt["cells"] == cells and receipt["failed_cell_offsets"] == [] and
            math.isfinite(receipt["min_margin_lower"]) and receipt["min_margin_lower"] > 0,
            "cell coverage or claimed margin")
    values, d2, error, budget = rebuild(block, divisor=div)
    require(values.shape == (cells+1,) and values.dtype == np.complex128, "rebuild grid")
    require(receipt["d2_upper"] == d2 and receipt["endpoint_radius"] == error and
            math.isfinite(error) and error >= 0 and math.isfinite(d2) and d2 >= 0,
            "analytic allowance differs on replay")
    require(receipt["endpoints"] == [[float(z.real),float(z.imag)] for z in (values[0],values[-1])],
            "endpoint mismatch")
    expected = Fraction.from_float(float(error)) + Fraction.from_float(float(d2))*Fraction(355,113*16*div)**2/8
    radius = receipt["tube_upper"]
    require(math.isfinite(radius) and Fraction.from_float(radius) >= expected,
            "tube allowance rounded down")
    crossings, score = [], 0
    for i in range(0, cells, 65536):
        segment = values[i:min(cells,i+65536)+1]
        score += independent_increment(segment, crossings, i)
        check_tubes(segment, radius)
    require(receipt["crossing_events"] == crossings and receipt["increment"] == score,
            "signed crossings disagree")
    return score


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt_directory", type=Path)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("PROPOSED_Full_Bridge_Plan.json"))
    parser.add_argument("--use-worker-vertex-checks", action="store_true",
                        help="use the independent exact tube/crossing replay recorded in each worker")
    args = parser.parse_args()
    blocks = audited_plan(args.plan)
    expected = {f"block-{b['id']:04}.json" for b in blocks}
    actual = {p.name for p in args.receipt_directory.glob("block-*.json")}
    require(actual == expected, f"absent block receipts {sorted(expected-actual)[:8]}; unexpected {sorted(actual-expected)[:8]}")
    def json_digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":"),
                                         allow_nan=False).encode()).hexdigest()
    dependencies = json.loads((args.receipt_directory / "dependencies.json").read_bytes())
    dependency_key = json_digest(dependencies)
    source_root = Path(__file__).resolve().parent.parent
    for rel, expected_hash in dependencies["inputs"].items():
        path = (source_root / rel).resolve()
        require(path.is_relative_to(source_root) and
                hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash,
                f"rebuild input mismatch at {rel}")
    from production import evaluate_block

    previous = None
    total, join_total = 0, 0
    digest = hashlib.sha256()
    for b in blocks:
        raw = (args.receipt_directory / f"block-{b['id']:04}.json").read_bytes()
        digest.update(hashlib.sha256(raw).digest())
        envelope = json.loads(raw)
        r = envelope["receipt"]
        require(json_digest(r) == envelope["sha256"] and r["dependency_sha256"] == dependency_key,
                "receipt digest or dependency digest mismatch")
        if args.use_worker_vertex_checks:
            require(r["block"] == b and r["status"] == "PASS_GEOMETRY" and
                    r["failed_cell_offsets"] == [] and math.isfinite(r["min_margin_lower"]) and
                    r["min_margin_lower"] > 0, "rejected block or margin")
            div = r["divisor"]
            require(type(div) is int and div in (1,2,4) and
                    r["cells"] == div*(b["right_index"]-b["left_index"]), "cell coverage")
            old_cell, value = -1, 0
            for cell, step in r["crossing_events"]:
                require(type(cell) is int and old_cell < cell < r["cells"] and
                        type(step) is int and step in (-1,1), "inconsistent crossing trace")
                value += step
                old_cell = cell
            require(value == r["increment"] == r["independent_vertex_increment"],
                    "aggregate differs from worker's independent vertex check")
            total += value
        else:
            total += check_block(b, r, evaluate_block)
        a, z = (complex(*pair) for pair in r["endpoints"])
        if previous is None:
            require(a.real > 0, "left polygon endpoint outside right half-plane")
        else:
            join_total += joined(previous[0], a, previous[1], r["endpoint_radius"])
        previous = z,r["endpoint_radius"]
    require(previous[0].real > 0, "right polygon endpoint outside right half-plane")
    require(total + join_total == 0, "nonzero bottom plus connectors winding")
    print(json.dumps({"status":"PASS_INDEPENDENT_BOTTOM_GEOMETRY_REPLAY","blocks":len(blocks),
                      "coarse_cells":639592500,"block_sum":total,"join_sum":join_total,
                      "vertex_replay":"in_worker" if args.use_worker_vertex_checks else "separate_rebuild",
                      "ordered_receipt_digest":digest.hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
