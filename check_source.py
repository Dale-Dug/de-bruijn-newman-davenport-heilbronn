#!/usr/bin/env python3
"""Verify the code mirror, optionally against the pinned public archive."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    args = parser.parse_args()
    meta = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    files = meta["files"]
    present = {p.relative_to(ROOT).as_posix() for p in (ROOT / "source").rglob("*") if p.is_file() or p.is_symlink()}
    if present != set(files):
        raise SystemExit("Source inventory differs from manifest")
    outer = None
    if args.archive:
        data = args.archive.read_bytes()
        if sha(data) != meta["archive_sha256"]:
            raise SystemExit("Published archive SHA-256 mismatch")
        outer = ZipFile(io.BytesIO(data))
    with_zip = {}
    for rel, item in files.items():
        p = ROOT / rel
        if p.is_symlink() or any(a.is_symlink() for a in p.relative_to(ROOT).parents if a.parts and (ROOT / a).is_symlink()):
            raise SystemExit(f"Unexpected symlink: {rel}")
        data = p.read_bytes()
        if len(data) != item["bytes"] or sha(data) != item["sha256"]:
            raise SystemExit(f"Source identity mismatch: {rel}")
        if outer:
            path = tuple(item["members"])
            if len(path) == 1:
                member = outer.read(path[0])
            elif len(path) == 2:
                if path[0] not in with_zip:
                    with_zip[path[0]] = ZipFile(io.BytesIO(outer.read(path[0])))
                member = with_zip[path[0]].read(path[1])
            else:
                raise SystemExit(f"Unexpected archive nesting: {rel}")
            if member != data:
                raise SystemExit(f"Archive member mismatch: {rel}")
    for z in with_zip.values():
        z.close()
    if outer:
        outer.close()
    print(f"PASS: {len(files)} files match " + ("the pinned public archive and manifest." if outer else "the source manifest."))
    print("Scope: source identity only; neither certificate replay nor proof verification.")

if __name__ == "__main__":
    main()
