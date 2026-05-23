#!/usr/bin/env python3
"""Grok Build review-lane wrapper.

This is intentionally outside Hermes core. The first supported gate is a
read-only, embedded-bundle review lane using the protocol proven in the Grok
Build matrix:

- prompt file, not path-only bundle review
- JSON output
- plan permission mode
- web/subagents/memory disabled
- exact embedded-bundle SHA required in the response

Build/worktree support is deliberately not implemented yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional


DEFAULT_MODEL = "grok-build"
VALID_MODES = {"review", "build"}
VALID_OUTPUT_FORMATS = {"json"}


@dataclass
class GrokLaneConfig:
    workspace: Path
    custody_dir: Path
    mode: str = "review"
    output_format: str = "json"
    model: str = DEFAULT_MODEL
    timeout_seconds: int = 600
    disable_web_search: bool = True
    no_subagents: bool = True
    no_memory: bool = True
    permission_mode: str = "plan"


@dataclass
class ParsedGrokOutput:
    text: str = ""
    stop_reason: str = ""
    session_id: str = ""
    request_id: str = ""
    parse_error: Optional[str] = None
    raw_type: str = "json"


@dataclass
class GrokLaneResult:
    classification: str
    verdict: Optional[str]
    reason: str
    text: str
    stop_reason: str
    request_id: str = ""
    session_id: str = ""
    returncode: int = 0
    stderr: str = ""
    parse_error: Optional[str] = None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_dir(path: Path) -> str:
    h = hashlib.sha256()
    for child in sorted(path.rglob("*"), key=lambda p: str(p.relative_to(path))):
        rel = str(child.relative_to(path))
        st = child.lstat()
        if child.is_symlink():
            h.update(f"symlink:{rel}:{child.readlink()}:{st.st_mode}\n".encode())
        elif child.is_dir():
            h.update(f"dir:{rel}:{st.st_mode}\n".encode())
        elif child.is_file():
            h.update(f"file:{rel}:{st.st_mode}:{st.st_size}:{_sha256_file(child)}\n".encode())
    return h.hexdigest()


def _reject_standalone_delimiters(bundle_text: str) -> None:
    for line in bundle_text.splitlines():
        if line.strip() in {"BEGIN_BUNDLE", "END_BUNDLE"}:
            raise ValueError("embedded bundle contains standalone delimiter text")


def _validate_title(title: str) -> None:
    if any(ch in title for ch in "\r\n"):
        raise ValueError("title must be a single line")
    if title.strip() in {"BEGIN_BUNDLE", "END_BUNDLE"}:
        raise ValueError("title must not contain bundle delimiter text")


def build_embedded_review_prompt(*, bundle_text: str, title: str = "review bundle") -> tuple[str, str]:
    """Return a Grok-safe embedded-bundle review prompt and bundle SHA."""
    _reject_standalone_delimiters(bundle_text)
    _validate_title(title)
    digest = _sha256_text(bundle_text)
    prompt = f"""You are a read-only code review lane.
Do not edit files. Do not use tools. Review only the text below.
Bundle title: {title}
Bundle SHA256: {digest}
You must include this exact SHA in your response: {digest}
Return concise findings.
End with exactly one line: VERDICT: APPROVE or VERDICT: REQUEST_CHANGES.

BEGIN_BUNDLE
{bundle_text}
END_BUNDLE
"""
    return prompt, digest


def parse_grok_json(stdout: str) -> ParsedGrokOutput:
    try:
        data = json.loads(stdout) if stdout.strip() else {}
    except Exception as exc:  # noqa: BLE001 - parse boundary
        return ParsedGrokOutput(parse_error=f"JSON parse error: {exc}")
    if not isinstance(data, dict):
        return ParsedGrokOutput(parse_error="JSON output was not an object")
    return ParsedGrokOutput(
        text=str(data.get("text") or ""),
        stop_reason=str(data.get("stopReason") or data.get("stop_reason") or ""),
        session_id=str(data.get("sessionId") or data.get("session_id") or ""),
        request_id=str(data.get("requestId") or data.get("request_id") or ""),
        raw_type="json",
    )


def parse_grok_streaming_json(stdout: str) -> ParsedGrokOutput:
    chunks: list[str] = []
    stop_reason = ""
    session_id = ""
    request_id = ""
    parse_errors: list[str] = []
    saw_event = False
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            parse_errors.append(str(exc))
            continue
        if not isinstance(event, dict):
            continue
        saw_event = True
        if event.get("type") == "text":
            chunks.append(str(event.get("data") or ""))
        elif event.get("type") == "end":
            stop_reason = str(event.get("stopReason") or event.get("stop_reason") or "")
            session_id = str(event.get("sessionId") or event.get("session_id") or "")
            request_id = str(event.get("requestId") or event.get("request_id") or "")
    parse_error = None
    if parse_errors:
        parse_error = "streaming JSON parse error: " + parse_errors[0]
    elif not saw_event:
        parse_error = "streaming JSON parse error: no events parsed"
    elif not stop_reason:
        parse_error = "streaming JSON parse error: missing end event"
    return ParsedGrokOutput(
        text="".join(chunks),
        stop_reason=stop_reason,
        session_id=session_id,
        request_id=request_id,
        parse_error=parse_error,
        raw_type="streaming-json",
    )


def _parse_by_format(stdout: str, output_format: str) -> ParsedGrokOutput:
    if output_format == "json":
        return parse_grok_json(stdout)
    if output_format == "streaming-json":
        return parse_grok_streaming_json(stdout)
    return ParsedGrokOutput(parse_error=f"unsupported output format: {output_format}")


def _extract_verdict(text: str) -> Optional[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    final = lines[-1]
    if final == "VERDICT: REQUEST_CHANGES":
        return "REQUEST_CHANGES"
    if final == "VERDICT: APPROVE":
        return "APPROVE"
    return None


def _has_nonfinal_verdict(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    return any(line in {"VERDICT: APPROVE", "VERDICT: REQUEST_CHANGES"} for line in lines[:-1])


def _verdict_count(text: str) -> int:
    return sum(1 for line in (line.strip() for line in text.splitlines()) if line in {"VERDICT: APPROVE", "VERDICT: REQUEST_CHANGES"})


def classify_grok_result(
    *,
    stdout: str,
    stderr: str,
    returncode: int,
    expected_sha: str,
    output_format: str = "json",
) -> GrokLaneResult:
    parsed = _parse_by_format(stdout, output_format)
    if returncode != 0:
        reason = "nonzero exit"
        combined = f"{stderr}\n{stdout}"
        if "launch failure" in combined:
            reason = "launch failure"
        elif "403" in combined or "SuperGrok Heavy" in combined:
            reason = "entitlement or authorization failure"
        return GrokLaneResult(
            classification="BLOCKED",
            verdict=None,
            reason=reason,
            text=parsed.text,
            stop_reason=parsed.stop_reason,
            request_id=parsed.request_id,
            session_id=parsed.session_id,
            returncode=returncode,
            stderr=stderr,
            parse_error=parsed.parse_error,
        )
    if parsed.parse_error:
        return GrokLaneResult("NON_VERDICT", None, parsed.parse_error, parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    if parsed.stop_reason.lower() == "cancelled":
        return GrokLaneResult("NON_VERDICT", None, "stopReason was Cancelled", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    if parsed.stop_reason != "EndTurn":
        return GrokLaneResult("NON_VERDICT", None, f"unexpected stopReason: {parsed.stop_reason or 'missing'}", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    if not parsed.text.strip():
        return GrokLaneResult("NON_VERDICT", None, "empty text output", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    if expected_sha not in parsed.text:
        return GrokLaneResult("BLOCKED", None, "expected SHA missing from response", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    verdict = _extract_verdict(parsed.text)
    if _verdict_count(parsed.text) != 1:
        return GrokLaneResult("NON_VERDICT", None, "response must contain exactly one verdict line", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    if verdict is None:
        if _has_nonfinal_verdict(parsed.text):
            return GrokLaneResult("NON_VERDICT", None, "verdict must be the final non-empty line", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
        return GrokLaneResult("NON_VERDICT", None, "required verdict line missing", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)
    return GrokLaneResult(verdict, verdict, f"SHA-bound {verdict}", parsed.text, parsed.stop_reason, parsed.request_id, parsed.session_id, returncode, stderr, parsed.parse_error)


def _git_status(workspace: Path) -> str:
    try:
        proc = subprocess.run(["git", "status", "--short"], cwd=workspace, text=True, capture_output=True, timeout=20)
    except Exception as exc:  # noqa: BLE001
        return f"git status unavailable: {exc}"
    if proc.returncode != 0:
        return proc.stderr or proc.stdout
    return proc.stdout


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _is_lexical_relative_to(path: Path, root: Path) -> bool:
    try:
        path.absolute().relative_to(root.absolute())
        return True
    except ValueError:
        return False


def _symlink_snapshot(path: Path, stat_result: os.stat_result) -> str:
    parts = [f"symlink:{path.readlink()}:{stat_result.st_mode}"]
    try:
        target = path.resolve(strict=True)
    except FileNotFoundError:
        parts.append("target:missing")
        return ":".join(parts)
    except OSError as exc:
        parts.append(f"target:error:{exc.__class__.__name__}")
        return ":".join(parts)
    try:
        if target.is_file():
            target_stat = target.stat()
            parts.append(f"target-file:{target_stat.st_mode}:{target_stat.st_size}:{_sha256_file(target)}")
        elif target.is_dir():
            target_stat = target.stat()
            parts.append(f"target-dir:{target_stat.st_mode}:{_sha256_dir(target)}")
        else:
            target_stat = target.stat()
            parts.append(f"target-other:{target_stat.st_mode}:{target_stat.st_size}")
    except OSError as exc:
        parts.append(f"target:error:{exc.__class__.__name__}")
    return ":".join(parts)


def _workspace_snapshot(workspace: Path, custody_dir: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    workspace = workspace.resolve()
    custody = custody_dir.resolve()
    if not workspace.exists():
        return snapshot
    for path in workspace.rglob("*"):
        lexical = path.absolute()
        if _is_lexical_relative_to(lexical, custody):
            continue
        try:
            rel = str(lexical.relative_to(workspace))
        except ValueError:
            continue
        if rel == ".git" or rel.startswith(".git/"):
            continue
        stat = path.lstat()
        if path.is_symlink():
            snapshot[rel] = _symlink_snapshot(path, stat)
        elif path.is_dir():
            snapshot[rel] = f"dir:{stat.st_mode}"
        elif path.is_file():
            snapshot[rel] = f"file:{stat.st_mode}:{stat.st_size}:{_sha256_file(path.resolve())}"
    return snapshot


def _write_manifest(custody_dir: Path) -> None:
    lines = []
    for path in sorted(custody_dir.iterdir()):
        if path.name == "SHA256SUMS.txt":
            continue
        if path.is_symlink():
            raise ValueError(f"custody file must not be a symlink: {path}")
        if path.is_file():
            lines.append(f"{_sha256_file(path)}  {path.name}")
    _safe_write_custody_file(custody_dir, "SHA256SUMS.txt", "\n".join(lines) + ("\n" if lines else ""))


def _safe_write_custody_file(custody_dir: Path, name: str, text: str) -> None:
    path = custody_dir / name
    if path.name != name or path.parent != custody_dir:
        raise ValueError("invalid custody file name")
    if path.is_symlink():
        raise ValueError(f"custody file must not be a symlink: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def _validate_embedded_review_prompt(prompt: str, expected_sha: str) -> None:
    lines = prompt.splitlines()
    begin_lines = [i for i, line in enumerate(lines) if line.strip() == "BEGIN_BUNDLE"]
    end_lines = [i for i, line in enumerate(lines) if line.strip() == "END_BUNDLE"]
    if len(begin_lines) != 1 or len(end_lines) != 1 or end_lines[0] <= begin_lines[0]:
        raise ValueError("review prompt must contain embedded bundle markers in valid order")
    if any(line.strip() for line in lines[end_lines[0] + 1:]):
        raise ValueError("review prompt must not contain content after embedded bundle markers")
    preamble_lines = lines[:begin_lines[0]]
    preamble = "\n".join(preamble_lines)
    if "Bundle path:" in preamble:
        raise ValueError("path-only review prompts are not allowed; use embedded bundle text")
    bundle = "\n".join(lines[begin_lines[0] + 1:end_lines[0]])
    actual_sha = _sha256_text(bundle)
    if actual_sha != expected_sha:
        raise ValueError("expected SHA does not match embedded bundle")
    expected_prefix = [
        "You are a read-only code review lane.",
        "Do not edit files. Do not use tools. Review only the text below.",
    ]
    expected_suffix = [
        f"Bundle SHA256: {expected_sha}",
        f"You must include this exact SHA in your response: {expected_sha}",
        "Return concise findings.",
        "End with exactly one line: VERDICT: APPROVE or VERDICT: REQUEST_CHANGES.",
        "",
    ]
    if len(preamble_lines) != 8 or preamble_lines[:2] != expected_prefix or preamble_lines[3:] != expected_suffix:
        raise ValueError("review prompt preamble does not match the proven embedded-bundle protocol")
    title_line = preamble_lines[2]
    if not title_line.startswith("Bundle title: "):
        raise ValueError("review prompt preamble does not match the proven embedded-bundle protocol")
    _validate_title(title_line.removeprefix("Bundle title: "))


def run_grok_review_lane(
    *,
    prompt: str,
    expected_sha: str,
    workspace: Path | str,
    custody_dir: Path | str,
    mode: str = "review",
    output_format: str = "json",
    model: str = DEFAULT_MODEL,
    timeout_seconds: int = 600,
    runner: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    grok_binary: str = "grok",
) -> GrokLaneResult:
    workspace = Path(workspace).resolve()
    custody_input = Path(custody_dir)
    if custody_input.is_symlink():
        raise ValueError(f"custody directory must not be a symlink: {custody_input}")
    custody_dir = custody_input.resolve()
    if mode != "review":
        raise NotImplementedError("Grok build/worktree support is not implemented yet")
    if output_format not in VALID_OUTPUT_FORMATS:
        raise ValueError(f"unsupported output format: {output_format}")
    if not workspace.exists():
        raise FileNotFoundError(f"workspace does not exist: {workspace}")
    if custody_dir == workspace or _is_relative_to(workspace, custody_dir):
        raise ValueError("custody directory must be inside workspace or outside it, not the workspace itself or an ancestor")
    _validate_embedded_review_prompt(prompt, expected_sha)
    runner = runner or subprocess.run
    pre_snapshot = _workspace_snapshot(workspace, custody_dir)
    custody_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = custody_dir / "prompt.txt"
    _safe_write_custody_file(custody_dir, "prompt.txt", prompt)
    _safe_write_custody_file(custody_dir, "pre_git_status.txt", _git_status(workspace))

    cmd = [
        grok_binary,
        "--prompt-file",
        str(prompt_path),
        "--output-format",
        output_format,
        "--cwd",
        str(workspace),
        "--permission-mode",
        "plan",
        "--disable-web-search",
        "--no-subagents",
        "--no-memory",
    ]
    if model:
        cmd.extend(["--model", model])

    _safe_write_custody_file(custody_dir, "command.json", json.dumps({"mode": mode, "workspace": str(workspace), "argv": cmd, "expected_sha": expected_sha}, indent=2))
    try:
        proc = runner(cmd, text=True, capture_output=True, timeout=timeout_seconds)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        returncode = int(proc.returncode)
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(errors="replace")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(errors="replace")
        returncode = 124
    except OSError as exc:
        stdout = ""
        stderr = f"launch failure: {exc}"
        returncode = 127
    _safe_write_custody_file(custody_dir, "stdout.txt", stdout)
    _safe_write_custody_file(custody_dir, "stderr.txt", stderr)
    _safe_write_custody_file(custody_dir, "exitcode.txt", str(returncode))
    result = classify_grok_result(stdout=stdout, stderr=stderr, returncode=returncode, expected_sha=expected_sha, output_format=output_format)
    post_snapshot = _workspace_snapshot(workspace, custody_dir)
    if post_snapshot != pre_snapshot:
        result = GrokLaneResult(
            classification="BLOCKED",
            verdict=None,
            reason="workspace mutation detected during read-only review",
            text=result.text,
            stop_reason=result.stop_reason,
            request_id=result.request_id,
            session_id=result.session_id,
            returncode=result.returncode,
            stderr=result.stderr,
            parse_error=result.parse_error,
        )
    _safe_write_custody_file(custody_dir, "post_git_status.txt", _git_status(workspace))
    _safe_write_custody_file(custody_dir, "parsed_result.json", json.dumps(asdict(result), indent=2))
    _write_manifest(custody_dir)
    return result


def _read_bundle(paths: list[Path], root: Path) -> str:
    parts: list[str] = []
    root = root.resolve()
    for path in paths:
        path = path if path.is_absolute() else root / path
        path = path.resolve()
        if not _is_relative_to(path, root):
            raise ValueError(f"bundle file is outside workspace: {path}")
        display = path.relative_to(root)
        for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            parts.append(f"{display}:{i:04d}: {line}")
    return "\n".join(parts)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Grok Build embedded-bundle review lane")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--custody-dir", type=Path, required=True)
    parser.add_argument("--bundle-file", type=Path, action="append", required=True)
    parser.add_argument("--title", default="review bundle")
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--output-format", choices=sorted(VALID_OUTPUT_FORMATS), default="json")
    args = parser.parse_args(argv)

    bundle = _read_bundle(args.bundle_file, args.workspace)
    prompt, digest = build_embedded_review_prompt(bundle_text=bundle, title=args.title)
    result = run_grok_review_lane(
        prompt=prompt,
        expected_sha=digest,
        workspace=args.workspace,
        custody_dir=args.custody_dir,
        timeout_seconds=args.timeout_seconds,
        output_format=args.output_format,
    )
    print(json.dumps(asdict(result), indent=2))
    return 0 if result.classification == "APPROVE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
