#!/usr/bin/env python3
"""Safe output/ workspace retention & cleanup utility (never touches active locked runs)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]


def _is_locked(workspace: Path) -> bool:
    lock_file = workspace / ".execution.lock"
    if not lock_file.exists():
        return False
    if fcntl is None:
        return True
    try:
        fd = os.open(lock_file, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def _dir_size(path: Path) -> int:
    total = 0
    for entry in path.rglob("*"):
        if entry.is_file() and not entry.is_symlink():
            try:
                total += entry.stat().st_size
            except OSError:
                pass
    return total


def prune_workspaces(
    output_root: Path,
    *,
    keep_latest: int = 20,
    older_than_days: float = 0.0,
    failed_only: bool = False,
    dry_run: bool = True,
) -> dict[str, object]:
    """Prune old/failed run directories in *output_root* while skipping active locked runs."""
    root = Path(output_root).resolve()
    if not root.is_dir():
        return {"scanned": 0, "removed": [], "reclaimed_bytes": 0, "dry_run": dry_run}

    now = time.time()
    min_age_secs = max(0.0, older_than_days) * 86400.0
    candidates: list[tuple[float, Path, str]] = []
    for entry in root.iterdir():
        if not entry.is_dir() or entry.is_symlink():
            continue
        manifest_path = entry / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        status = str(manifest.get("status") or "unknown")
        mtime = manifest_path.stat().st_mtime
        candidates.append((mtime, entry, status))

    candidates.sort(key=lambda item: item[0], reverse=True)
    protected = {entry for _, entry, _ in candidates[: max(0, keep_latest)]}

    removed: list[str] = []
    reclaimed = 0
    for mtime, entry, status in candidates:
        if entry in protected:
            continue
        if failed_only and status not in {"failed", "interrupted", "created"}:
            continue
        if min_age_secs > 0 and (now - mtime) < min_age_secs:
            continue
        if _is_locked(entry):
            continue
        size = _dir_size(entry)
        if not dry_run:
            shutil.rmtree(entry)
        removed.append(entry.name)
        reclaimed += size

    return {
        "scanned": len(candidates),
        "removed": removed,
        "reclaimed_bytes": reclaimed,
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="安全清理 Seedance output/ 旧工作区（跳过运行中任务）")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    parser.add_argument("--keep-latest", type=int, default=20, help="至少保留最近 N 个工作区")
    parser.add_argument("--older-than-days", type=float, default=7.0, help="仅清理超过指定天数的目录")
    parser.add_argument("--failed-only", action="store_true", help="仅清理未成功的工作区")
    parser.add_argument("--apply", action="store_true", help="实际执行删除（默认 dry-run）")
    args = parser.parse_args(argv)
    report = prune_workspaces(
        args.output_root,
        keep_latest=args.keep_latest,
        older_than_days=args.older_than_days,
        failed_only=args.failed_only,
        dry_run=not args.apply,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
