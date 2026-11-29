"""SQLite-backed incremental run index for fast web workbench listing over large output/ dirs.

Inspired by seedance2.0_api_web_interface_Lite & KomaSlate: manifest.json remains the
authoritative source of truth, while `.runs_index.sqlite3` caches unchanged run summaries
keyed by `(run_id, manifest_mtime_ns)` so `GET /api/runs` avoids reparsing hundreds of JSON
files on every poll.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Callable


INDEX_FILENAME = ".runs_index.sqlite3"


class RunIndex:
    """Incremental SQLite summary cache scoped to a single output_root directory."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = Path(output_root).resolve()
        self.db_path = self.output_root / INDEX_FILENAME

    def _connect(self) -> sqlite3.Connection:
        self.output_root.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS run_summaries (
                run_id TEXT PRIMARY KEY,
                mtime_ns INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                summary_json TEXT NOT NULL
            )
            """
        )
        return conn

    def list_summaries(
        self,
        *,
        active_run_ids: set[str],
        summarize: Callable[[Path, bool], dict[str, Any] | None],
        is_locked: Callable[[Path], bool],
        manifest_filename: str = "run_manifest.json",
    ) -> list[dict[str, Any]]:
        """Sync changed/deleted workspaces into SQLite and return sorted run summaries."""
        if not self.output_root.is_dir():
            return []

        disk_entries: dict[str, tuple[Path, int]] = {}
        for entry in self.output_root.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            manifest_path = entry / manifest_filename
            try:
                stat = manifest_path.stat()
            except OSError:
                continue
            disk_entries[entry.name] = (entry, stat.st_mtime_ns)

        try:
            conn = self._connect()
        except sqlite3.Error:
            return self._fallback_scan(disk_entries, active_run_ids, summarize)

        try:
            cached: dict[str, tuple[int, str]] = {
                row[0]: (int(row[1]), row[2])
                for row in conn.execute("SELECT run_id, mtime_ns, summary_json FROM run_summaries")
            }

            stale_ids = [rid for rid in cached if rid not in disk_entries]
            if stale_ids:
                conn.executemany(
                    "DELETE FROM run_summaries WHERE run_id = ?",
                    [(rid,) for rid in stale_ids],
                )

            results: list[dict[str, Any]] = []
            upserts: list[tuple[str, int, str, str]] = []

            for run_id, (workspace, mtime_ns) in disk_entries.items():
                is_active = run_id in active_run_ids
                hit = cached.get(run_id)
                if hit is not None and hit[0] == mtime_ns and not is_active:
                    try:
                        summary = json.loads(hit[1])
                    except json.JSONDecodeError:
                        summary = None
                    if isinstance(summary, dict):
                        locked = is_locked(workspace)
                        # If lock state changed since caching, recompute once so stage/authorize/resume flags stay exact
                        if bool(summary.get("active")) == locked:
                            if summary.get("status") == "running" and not locked:
                                summary["status"] = "interrupted"
                            can_auth = bool(not locked and summary.get("can_authorize"))
                            summary["can_authorize"] = can_auth
                            summary["can_edit_storyboard"] = can_auth
                            summary["can_resume"] = (
                                not locked
                                and not can_auth
                                and summary.get("status") in {"created", "failed", "interrupted"}
                            )
                            results.append(summary)
                            continue

                summary = summarize(workspace, is_active)
                if not summary:
                    continue
                encoded = json.dumps(summary, ensure_ascii=False)
                upserts.append((run_id, mtime_ns, str(summary.get("updated_at") or ""), encoded))
                results.append(summary)

            if upserts:
                conn.executemany(
                    """
                    INSERT INTO run_summaries (run_id, mtime_ns, updated_at, summary_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        mtime_ns = excluded.mtime_ns,
                        updated_at = excluded.updated_at,
                        summary_json = excluded.summary_json
                    """,
                    upserts,
                )
            if stale_ids or upserts:
                conn.commit()
        except sqlite3.Error:
            return self._fallback_scan(disk_entries, active_run_ids, summarize)
        finally:
            conn.close()

        results.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return results

    @staticmethod
    def _fallback_scan(
        disk_entries: dict[str, tuple[Path, int]],
        active_run_ids: set[str],
        summarize: Callable[[Path, bool], dict[str, Any] | None],
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for run_id, (workspace, _mtime) in disk_entries.items():
            summary = summarize(workspace, run_id in active_run_ids)
            if summary:
                results.append(summary)
        results.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
        return results
