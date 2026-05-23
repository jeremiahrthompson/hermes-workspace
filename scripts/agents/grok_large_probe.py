#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import time
from hashlib import sha256
from pathlib import Path

ROOT = Path('/Users/jeremiah/hermes-workspace')
FILES = [
    ROOT / 'scripts/agents/cursor_agent_lane.py',
    ROOT / 'tests/test_cursor_agent_lane.py',
]

def all_lines():
    rows=[]
    for p in FILES:
        for i,line in enumerate(p.read_text().splitlines(), 1):
            rows.append(f'{p.relative_to(ROOT)}:{i:04d}: {line}')
    return rows

def run_case(art: Path, n: int, delivery: str, cwd_kind: str):
    lines=all_lines()[:n]
    body='\n'.join(lines)
    digest=sha256(body.encode()).hexdigest()
    prompt=f'''You are a read-only code review lane.
Do not edit files. Do not use tools. Review only the text below.
Bundle kind: first {n} line-numbered lines across cursor wrapper and tests.
Bundle SHA256: {digest}
You must include this exact SHA in your response: {digest}
End with exactly one line: VERDICT: APPROVE or VERDICT: REQUEST_CHANGES.

BEGIN_BUNDLE
{body}
END_BUNDLE
'''
    case=art/'large_cases'/f'{delivery}_{cwd_kind}_{n:04d}'
    case.mkdir(parents=True, exist_ok=True)
    (case/'prompt.txt').write_text(prompt)
    cwd=ROOT if cwd_kind=='repo' else Path(tempfile.mkdtemp(prefix='grok-large-empty-'))
    cmd=['grok']
    if delivery=='inline': cmd += ['-p', prompt]
    else: cmd += ['--prompt-file', str(case/'prompt.txt')]
    cmd += ['--output-format','json','--cwd',str(cwd),'--permission-mode','plan','--disable-web-search','--no-subagents','--no-memory']
    start=time.time()
    try:
        proc=subprocess.run(cmd,text=True,capture_output=True,timeout=120)
        rc=proc.returncode; stdout=proc.stdout; stderr=proc.stderr; elapsed=time.time()-start
    except subprocess.TimeoutExpired as e:
        rc=124; stdout=(e.stdout or ''); stderr=(e.stderr or ''); elapsed=time.time()-start
        if isinstance(stdout, bytes): stdout=stdout.decode(errors='replace')
        if isinstance(stderr, bytes): stderr=stderr.decode(errors='replace')
    (case/'stdout.raw').write_text(stdout)
    (case/'stderr.raw').write_text(stderr)
    text=''; stop=''; req=''; parse_error=''
    try:
        data=json.loads(stdout) if stdout.strip() else {}
        text=data.get('text',''); stop=data.get('stopReason',''); req=data.get('requestId','')
    except Exception as e:
        parse_error=repr(e)
    verdict_lines = [line.strip() for line in text.splitlines() if line.strip().startswith('VERDICT:')]
    final_verdict = bool(verdict_lines and text.strip().splitlines()[-1].strip() in {'VERDICT: APPROVE', 'VERDICT: REQUEST_CHANGES'})
    cls='VERDICT' if rc==0 and stop=='EndTurn' and text and digest in text and final_verdict else ('BLOCKED' if rc else 'NON_VERDICT')
    row={'n':n,'delivery':delivery,'cwd_kind':cwd_kind,'rc':rc,'elapsed_s':round(elapsed,2),'stdout_len':len(stdout),'stderr_len':len(stderr),'text_len':len(text),'stopReason':stop,'requestId':req,'contains_sha':digest in text,'contains_verdict':'VERDICT:' in text,'parse_error':parse_error,'classification':cls}
    print(json.dumps(row), flush=True)
    return row

def main():
    art=Path('/tmp/grok-large-probe-art').read_text().strip()
    art=Path(art)
    rows=[]
    total=len(all_lines())
    sizes=[300,450,600,total]
    for delivery in ['file','inline']:
        for cwd_kind in ['repo','empty']:
            for n in sizes:
                rows.append(run_case(art,n,delivery,cwd_kind))
    with (art/'large_probe.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__=='__main__': main()
