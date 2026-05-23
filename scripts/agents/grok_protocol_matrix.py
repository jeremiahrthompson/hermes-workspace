#!/usr/bin/env python3
"""Empirical Grok Build CLI protocol matrix.

This is a research/protocol probe, not the production wrapper. It varies prompt
size, delivery mechanism, output format, permission mode, and workspace shape to
find reliable headless invocation patterns.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
import textwrap
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


ROOT = Path('/Users/jeremiah/hermes-workspace')
SOURCE = ROOT / 'scripts/agents/cursor_agent_lane.py'


@dataclass(frozen=True)
class Variant:
    name: str
    delivery: str  # inline | file
    output: str  # json | streaming-json
    permission: str | None
    cwd_kind: str  # repo | empty
    extra_flags: tuple[str, ...] = ()


def make_bundle(lines: int) -> str:
    src_lines = SOURCE.read_text().splitlines()
    selected = src_lines[:lines]
    numbered = '\n'.join(f'{i + 1:04d}: {line}' for i, line in enumerate(selected))
    digest = sha256(numbered.encode()).hexdigest()
    prompt = f"""You are a read-only code review lane.
Do not edit files. Do not use tools. Review only the text below.
Bundle kind: first {lines} lines of cursor_agent_lane.py, line-numbered.
Bundle SHA256: {digest}
Return concise findings.
You must include this exact SHA in your response: {digest}
End with exactly one line: VERDICT: APPROVE or VERDICT: REQUEST_CHANGES.

BEGIN_BUNDLE
{numbered}
END_BUNDLE
"""
    return prompt


def parse_output(output_format: str, stdout: str) -> tuple[str, str, str, str]:
    """Return text, stop_reason, request_id, parse_error."""
    if not stdout.strip():
        return '', '', '', ''
    try:
        if output_format == 'json':
            data = json.loads(stdout)
            text = data.get('text') or data.get('message') or data.get('delta') or ''
            stop = data.get('stopReason') or data.get('stop_reason') or data.get('type') or ''
            request_id = data.get('requestId') or data.get('request_id') or ''
            return str(text), str(stop), str(request_id), ''
        chunks = []
        data = {}
        saw_end = False
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get('type') == 'text':
                chunks.append(str(obj.get('data') or ''))
            elif obj.get('type') == 'end':
                saw_end = True
                data = obj
        text = ''.join(chunks)
        if not saw_end:
            raise ValueError('streaming-json missing end event')
        stop = data.get('stopReason') or data.get('stop_reason') or ''
        request_id = data.get('requestId') or data.get('request_id') or ''
        return text, str(stop), str(request_id), ''
    except Exception as exc:  # noqa: BLE001 - diagnostic script
        return '', '', '', repr(exc)


def classify(returncode: int, text: str, stop: str, stderr: str, expected_sha: str) -> str:
    if returncode != 0:
        return 'BLOCKED'
    if stop.lower() == 'cancelled':
        return 'NON_VERDICT'
    if not text.strip():
        return 'NON_VERDICT'
    if expected_sha not in text:
        return 'NON_VERDICT'
    final_lines = [line.strip() for line in text.splitlines() if line.strip()]
    final_verdict = bool(final_lines and final_lines[-1] in {'VERDICT: APPROVE', 'VERDICT: REQUEST_CHANGES'})
    if not final_verdict:
        return 'NON_VERDICT'
    if stop != 'EndTurn':
        return 'NON_VERDICT'
    return 'VERDICT'


def run_case(artifact_dir: Path, variant: Variant, lines: int, empty_cwd: Path, timeout: int) -> dict[str, str | int | float]:
    prompt = make_bundle(lines)
    expected_sha = sha256('\n'.join(f'{i + 1:04d}: {line}' for i, line in enumerate(SOURCE.read_text().splitlines()[:lines])).encode()).hexdigest()
    case_id = f'{variant.name}__{lines:04d}lines'
    case_dir = artifact_dir / 'cases' / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / 'prompt.txt').write_text(prompt)

    cwd = ROOT if variant.cwd_kind == 'repo' else empty_cwd
    cmd = ['grok']
    if variant.delivery == 'inline':
        cmd += ['-p', prompt]
    else:
        cmd += ['--prompt-file', str(case_dir / 'prompt.txt')]
    cmd += ['--output-format', variant.output, '--cwd', str(cwd)]
    if variant.permission:
        cmd += ['--permission-mode', variant.permission]
    cmd += list(variant.extra_flags)

    (case_dir / 'command.json').write_text(json.dumps(cmd, indent=2))
    start = time.time()
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        elapsed = time.time() - start
        stdout = proc.stdout
        stderr = proc.stderr
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - start
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b'').decode(errors='replace')
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b'').decode(errors='replace')
        returncode = 124

    (case_dir / 'stdout.raw').write_text(stdout)
    (case_dir / 'stderr.raw').write_text(stderr)
    text, stop, request_id, parse_error = parse_output(variant.output, stdout)
    classification = classify(returncode, text, stop, stderr, expected_sha)
    (case_dir / 'parsed.json').write_text(json.dumps({
        'text': text,
        'stopReason': stop,
        'requestId': request_id,
        'parse_error': parse_error,
        'classification': classification,
        'expected_sha': expected_sha,
    }, indent=2))
    return {
        'case_id': case_id,
        'variant': variant.name,
        'lines': lines,
        'delivery': variant.delivery,
        'output': variant.output,
        'permission': variant.permission or 'default',
        'cwd_kind': variant.cwd_kind,
        'extra_flags': ' '.join(variant.extra_flags),
        'returncode': returncode,
        'elapsed_s': round(elapsed, 2),
        'stdout_len': len(stdout),
        'stderr_len': len(stderr),
        'text_len': len(text),
        'stopReason': stop,
        'requestId': request_id,
        'parse_error': parse_error,
        'contains_verdict': str('VERDICT:' in text),
        'contains_sha': str(expected_sha in text),
        'classification': classification,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact-dir', required=True, type=Path)
    parser.add_argument('--timeout', type=int, default=90)
    parser.add_argument('--variants', help='Comma-separated variant names to run')
    parser.add_argument('--sizes', help='Comma-separated line counts to run')
    args = parser.parse_args()

    artifact_dir = args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    empty_cwd_obj = tempfile.TemporaryDirectory(prefix='grok-empty-cwd-')
    empty_cwd = Path(empty_cwd_obj.name)

    variants = [
        Variant('inline_json_default_repo', 'inline', 'json', None, 'repo'),
        Variant('inline_json_plan_repo', 'inline', 'json', 'plan', 'repo'),
        Variant('file_json_default_repo', 'file', 'json', None, 'repo'),
        Variant('file_json_plan_repo', 'file', 'json', 'plan', 'repo'),
        Variant('file_stream_plan_repo', 'file', 'streaming-json', 'plan', 'repo'),
        Variant('file_json_plan_notools_repo', 'file', 'json', 'plan', 'repo', ('--disable-web-search', '--no-subagents', '--no-memory')),
        Variant('file_json_plan_emptycwd', 'file', 'json', 'plan', 'empty'),
        Variant('inline_json_plan_emptycwd', 'inline', 'json', 'plan', 'empty'),
    ]
    sizes = [5, 20, 50, 100, 160, 240]
    if args.variants:
        wanted = {item.strip() for item in args.variants.split(',') if item.strip()}
        variants = [variant for variant in variants if variant.name in wanted]
    if args.sizes:
        sizes = [int(item.strip()) for item in args.sizes.split(',') if item.strip()]

    rows = []
    for variant in variants:
        for lines in sizes:
            row = run_case(artifact_dir, variant, lines, empty_cwd, args.timeout)
            rows.append(row)
            print(json.dumps(row), flush=True)

    csv_path = artifact_dir / 'matrix.csv'
    with csv_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for row in rows:
        key = row['variant']
        summary.setdefault(key, {'VERDICT': 0, 'NON_VERDICT': 0, 'BLOCKED': 0})
        summary[key][row['classification']] += 1
    (artifact_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('\nSUMMARY')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
