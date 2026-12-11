#!/usr/bin/env python3
"""Verify every frozen payload byte. This is integrity checking, not a proof."""
from pathlib import Path, PurePosixPath
import hashlib
import json

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
errors = []
for entry in manifest['files']:
    rel = PurePosixPath(entry['path'])
    if rel.is_absolute() or '..' in rel.parts:
        errors.append(f'Unsafe manifest path: {rel}')
        continue
    path = ROOT.joinpath(*rel.parts)
    if not path.is_file():
        errors.append(f'Missing file: {rel}')
        continue
    data = path.read_bytes()
    if len(data) != entry['bytes']:
        errors.append(f'Wrong length: {rel}')
    if hashlib.sha256(data).hexdigest() != entry['sha256']:
        errors.append(f'Wrong SHA-256: {rel}')
result = {'status': 'FAIL' if errors else 'PASS_PAYLOAD_INTEGRITY',
          'checked_files': len(manifest['files']), 'errors': errors,
          'scope': 'Checks frozen bytes only; does not execute mathematical proofs.'}
print(json.dumps(result, indent=2))
raise SystemExit(bool(errors))
