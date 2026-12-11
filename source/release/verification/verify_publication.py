#!/usr/bin/env python3
"""Verify publication bytes, optionally extract and check the saved receipts.

Default: standard-library integrity check only. This does not prove a theorem.
--check-receipts checks the complete saved finite-bridge aggregate and joins;
it uses the exact vertex checks recorded by the original workers, and does
not regenerate the 1,279,467,950 polygon subsegments. The separate full
regeneration command is documented in REPRODUCIBILITY.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMPLETED = "Raymond_DH_Exact_Constant_Certificate_20261203.zip"
AUDIT = "Raymond_DH_Post_Codex_Independent_Audit_Bundle_20261203.zip"
PINS = {
    COMPLETED: "9275111dc5fa44f52b6478878b658bbbed107e78cd23eac34f26b853b40b7c83",
    AUDIT: "dc8412901f30408eaee196c3b88b280d6270cabf39655f9d46a8e19d435425a2",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_path(root, relative):
    p = PurePosixPath(relative)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in relative,
            f"Unsafe member path: {relative!r}")
    require(bool(p.parts), "Empty member path")
    target = root.joinpath(*p.parts)
    require(target.resolve().is_relative_to(root.resolve()), "Path escapes root")
    return target


def check_text_manifest(root, manifest):
    count = 0
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, separator, relative = line.partition("  ")
        require(separator and len(expected) == 64, f"Malformed checksum line: {line!r}")
        require(relative not in seen, f"Duplicate checksum path: {relative}")
        seen.add(relative)
        require(digest(safe_path(root, relative)) == expected,
                f"Checksum mismatch: {relative}")
        count += 1
    return count


def check_publication():
    manifest = json.loads((ROOT / "PUBLICATION_MANIFEST.json").read_text())
    count = 0
    seen = set()
    for entry in manifest["files"]:
        relative = entry["path"]
        require(relative not in seen, f"Duplicate publication path: {relative}")
        seen.add(relative)
        path = safe_path(ROOT, relative)
        require(path.is_file(), f"Missing publication file: {relative}")
        require(path.stat().st_size == entry["bytes"], f"Wrong byte count: {relative}")
        require(digest(path) == entry["sha256"], f"Wrong checksum: {relative}")
        count += 1
    for name, expected in PINS.items():
        path = ROOT / "verification" / "frozen" / name
        require(digest(path) == expected, f"Frozen archive differs: {name}")
        with zipfile.ZipFile(path) as archive:
            require(archive.testzip() is None, f"ZIP CRC failure: {name}")
    tail = ROOT / "verification" / "data" / "DH_Mobius_Boundary_Data.json"
    require(digest(tail) == "eb5859d9ec02c17859abaf7e76191a1357ee00fce01a314e14fdf31447bb640e",
            "Dyadic polynomial data differs")
    return count


def extract_archive(path, destination):
    destination.mkdir(parents=True)
    with zipfile.ZipFile(path) as archive:
        seen = set()
        for info in archive.infolist():
            target = safe_path(destination, info.filename)
            require(info.filename not in seen, "Duplicate ZIP member")
            seen.add(info.filename)
            require(not stat.S_ISLNK(info.external_attr >> 16), "ZIP symlink not permitted")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as out:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        out.write(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path,
                        help="Extract into a new or empty directory outside this package")
    parser.add_argument("--check-receipts", action="store_true",
                        help="After extraction, run the saved-receipt aggregate (requires dependencies)")
    args = parser.parse_args()
    if args.check_receipts and not args.extract:
        parser.error("--check-receipts requires --extract")
    require(sys.flags.optimize == 0, "Use assertion-enabled Python without -O or -OO")
    result = {
        "status": "PASS_PUBLICATION_INTEGRITY",
        "publication_files_checked": check_publication(),
        "mathematical_scope": "Byte identity only; no numerical certificate is regenerated.",
        "full_polygon_regeneration": False,
    }
    if args.extract:
        work = args.extract.resolve()
        require(not work.is_relative_to(ROOT), "Choose an extraction directory outside this package")
        require(not work.exists() or (work.is_dir() and not any(work.iterdir())),
                "Extraction directory must be new or empty")
        work.mkdir(parents=True, exist_ok=True)
        completed, audit = work / "completed", work / "post_audit"
        extract_archive(ROOT / "verification" / "frozen" / COMPLETED, completed)
        extract_archive(ROOT / "verification" / "frozen" / AUDIT, audit)
        result["completed_snapshot_files_checked"] = check_text_manifest(
            completed, completed / "SNAPSHOT_SHA256SUMS.txt")
        result["post_audit_files_checked"] = check_text_manifest(
            audit, audit / "AUDIT_SHA256SUMS.txt")
        original = json.loads((completed / "package" / "MANIFEST.json").read_text())
        for entry in original["files"]:
            path = safe_path(completed / "package", entry["path"])
            require(path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"],
                    f"Original handoff entry differs: {entry['path']}")
        result["original_handoff_files_checked"] = len(original["files"])
        result["extraction_directory"] = str(work)
        if args.check_receipts:
            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env[variable] = "1"
            script = completed / "package" / "dh_afe_fast" / "independent_winding_audit.py"
            run = subprocess.run(
                [sys.executable, str(script), str(completed / "full_run"),
                 "--use-worker-vertex-checks"],
                cwd=script.parent, env=env, capture_output=True, text=True, check=True)
            (work / "saved_receipt_check.stdout.txt").write_text(run.stdout)
            (work / "saved_receipt_check.stderr.txt").write_text(run.stderr)
            receipt = json.loads(run.stdout)
            require(receipt["blocks"] == 1828 and receipt["block_sum"] == 0
                    and receipt["join_sum"] == 0, "Unexpected saved-receipt result")
            require(receipt["ordered_receipt_digest"] ==
                    "74bf0c0240da27514d410fe02d1bc7801f9ef0ba667e28614ebf57e7713fc9ee",
                    "Ordered receipt set differs")
            result["status"] = "PASS_PUBLICATION_INTEGRITY_AND_SAVED_RECEIPT_AGGREGATE"
            result["saved_receipt_check"] = receipt
            result["mathematical_scope"] = (
                "All saved finite-bridge receipts, inputs, coverage, and joins checked; "
                "original worker vertex checks are used, not regenerated.")
        (work / "PUBLICATION_CHECK_RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
