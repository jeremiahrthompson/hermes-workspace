#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import time
from hashlib import sha256
from pathlib import Path


def run_probe(*, root: Path, artifact_dir: Path) -> list[dict[str, object]]:
    bundle = artifact_dir / 'path_only_bundle.txt'
    text = '\n'.join([
        '===== scripts/agents/cursor_agent_lane.py =====',
        (root / 'scripts/agents/cursor_agent_lane.py').read_text(),
        '===== tests/test_cursor_agent_lane.py =====',
        (root / 'tests/test_cursor_agent_lane.py').read_text(),
    ])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle.write_text(text)
    digest = sha256(text.encode()).hexdigest()
    rows: list[dict[str, object]] = []
    for permission in ['plan', 'default']:
        for cwd_kind, cwd in [('repo', root), ('empty', artifact_dir / 'empty-cwd')]:
            Path(cwd).mkdir(exist_ok=True)
            prompt = f'''You are a read-only reviewer lane. Review the attached code bundle by path and SHA.
Bundle path: {bundle}
Bundle SHA256: {digest}
Task:
- Inspect for safety/correctness issues.
- Do not edit files.
- End with exactly one line: VERDICT: APPROVE or VERDICT: REQUEST_CHANGES.
- Include the exact bundle SHA in your rationale.
'''
            case = artifact_dir / f'pathonly_{permission}_{cwd_kind}'
            case.mkdir(exist_ok=True)
            (case / 'prompt.txt').write_text(prompt)
            cmd = ['grok', '-p', prompt, '--output-format', 'json', '--cwd', str(cwd)]
            if permission != 'default':
                cmd += ['--permission-mode', permission]
            start = time.time()
            try:
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
                rc = proc.returncode
                out = proc.stdout
                err = proc.stderr
                elapsed = time.time() - start
            except subprocess.TimeoutExpired as exc:
                rc = 124
                out = exc.stdout or ''
                err = exc.stderr or ''
                elapsed = time.time() - start
                if isinstance(out, bytes):
                    out = out.decode(errors='replace')
                if isinstance(err, bytes):
                    err = err.decode(errors='replace')
            (case / 'stdout.raw').write_text(out)
            (case / 'stderr.raw').write_text(err)
            try:
                data = json.loads(out) if out.strip() else {}
            except Exception as exc:  # noqa: BLE001 - diagnostic probe
                data = {'parse_error': repr(exc)}
            txt = data.get('text', '') if isinstance(data, dict) else ''
            row = {
                'permission': permission,
                'cwd_kind': cwd_kind,
                'rc': rc,
                'elapsed_s': round(elapsed, 2),
                'text_len': len(txt),
                'stopReason': data.get('stopReason', '') if isinstance(data, dict) else '',
                'contains_sha': digest in txt,
                'contains_verdict': 'VERDICT:' in txt,
                'stdout_len': len(out),
                'stderr_len': len(err),
            }
            print(json.dumps(row), flush=True)
            rows.append(row)
    (artifact_dir / 'pathonly_probe.json').write_text(json.dumps(rows, indent=2))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/Users/jeremiah/hermes-workspace'))
    parser.add_argument('--artifact-dir', type=Path, default=None)
    args = parser.parse_args()
    artifact_dir = args.artifact_dir
    if artifact_dir is None:
        artifact_dir = Path('/tmp/grok-protocol-art').read_text().strip()
        artifact_dir = Path(artifact_dir)
    run_probe(root=args.root, artifact_dir=artifact_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
