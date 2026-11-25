"""Export a Seedance run workspace as an editable JianYing / CapCut draft bundle.

Inspired by openfilm / easy-jianying / ai-short-drama-studio: exports structured
`draft_content.json` and `draft_meta_info.json` (packaged as a ZIP archive) so creators
can perform final micro-adjustments natively in JianYing / CapCut.
"""
from __future__ import annotations

import io
import json
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any


_US_PER_SEC = 1_000_000


def _new_id() -> str:
    return uuid.uuid4().hex.upper()


def build_jianying_draft(workspace: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(draft_content, draft_meta_info)` dicts from a Seedance run workspace."""
    workspace = Path(workspace).resolve()
    manifest_path = workspace / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"run_manifest.json not found in {workspace}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    storyboard_path = workspace / "storyboard.json"
    storyboard = (
        json.loads(storyboard_path.read_text(encoding="utf-8"))
        if storyboard_path.is_file()
        else {}
    )

    run_id = str(manifest.get("run_id") or workspace.name)
    title = str(storyboard.get("title") or run_id)
    options = manifest.get("options") if isinstance(manifest.get("options"), dict) else {}
    ratio = str(options.get("aspect_ratio") or storyboard.get("aspect_ratio") or "16:9")
    width, height = (496, 864) if ratio == "9:16" else (640, 640) if ratio == "1:1" else (864, 496)

    shots_state = manifest.get("shots") if isinstance(manifest.get("shots"), dict) else {}
    sb_shots = {
        str(s.get("shot_id")): s
        for s in (storyboard.get("shots") or [])
        if isinstance(s, dict) and s.get("shot_id") is not None
    }

    video_materials: list[dict[str, Any]] = []
    text_materials: list[dict[str, Any]] = []
    video_segments: list[dict[str, Any]] = []
    text_segments: list[dict[str, Any]] = []
    cursor_us = 0

    for shot_id in sorted(
        shots_state,
        key=lambda v: (0, int(v)) if str(v).isdigit() else (1, str(v)),
    ):
        state = shots_state.get(shot_id)
        if not isinstance(state, dict) or state.get("status") != "success":
            continue
        raw_local = state.get("local_path")
        if not raw_local:
            continue
        clip_path = Path(raw_local)
        if not clip_path.is_absolute():
            clip_path = (workspace / clip_path).resolve()
        if not clip_path.is_file():
            continue

        detail = sb_shots.get(str(shot_id), {})
        duration_us = max(500_000, int(round(float(detail.get("duration") or 5.0) * _US_PER_SEC)))
        mat_id = _new_id()
        video_materials.append({
            "id": mat_id,
            "type": "video",
            "path": str(clip_path),
            "material_name": clip_path.name,
            "duration": duration_us,
            "width": width,
            "height": height,
        })
        video_segments.append({
            "id": _new_id(),
            "material_id": mat_id,
            "source_timerange": {"start": 0, "duration": duration_us},
            "target_timerange": {"start": cursor_us, "duration": duration_us},
            "speed": 1.0,
            "volume": 1.0,
        })

        subtitle = str(detail.get("subtitle_text") or "").strip()
        if subtitle:
            text_id = _new_id()
            text_materials.append({
                "id": text_id,
                "type": "subtitle",
                "content": json.dumps({"text": subtitle}, ensure_ascii=False),
            })
            text_segments.append({
                "id": _new_id(),
                "material_id": text_id,
                "target_timerange": {"start": cursor_us, "duration": duration_us},
            })

        cursor_us += duration_us

    if not video_materials and manifest.get("final_path"):
        final_p = Path(manifest["final_path"])
        if not final_p.is_absolute():
            final_p = (workspace / final_p).resolve()
        if final_p.is_file():
            duration_us = max(500_000, int(round(float(storyboard.get("total_duration") or 10.0) * _US_PER_SEC)))
            mat_id = _new_id()
            video_materials.append({
                "id": mat_id,
                "type": "video",
                "path": str(final_p),
                "material_name": final_p.name,
                "duration": duration_us,
                "width": width,
                "height": height,
            })
            video_segments.append({
                "id": _new_id(),
                "material_id": mat_id,
                "source_timerange": {"start": 0, "duration": duration_us},
                "target_timerange": {"start": 0, "duration": duration_us},
                "speed": 1.0,
                "volume": 1.0,
            })
            cursor_us = duration_us

    if not video_materials:
        raise ValueError("该任务暂无可导出的本地视频镜头")

    tracks: list[dict[str, Any]] = [
        {"id": _new_id(), "type": "video", "segments": video_segments},
    ]
    if text_segments:
        tracks.append({"id": _new_id(), "type": "text", "segments": text_segments})

    draft_id = _new_id()
    now_us = int(time.time() * _US_PER_SEC)
    draft_content = {
        "id": draft_id,
        "name": title,
        "version": 360000,
        "fps": 24.0,
        "duration": cursor_us,
        "canvas_config": {"width": width, "height": height, "ratio": ratio},
        "materials": {
            "videos": video_materials,
            "texts": text_materials,
            "audios": [],
        },
        "tracks": tracks,
    }
    draft_meta = {
        "draft_id": draft_id,
        "draft_name": title,
        "draft_fold_path": str(workspace),
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_duration": cursor_us,
        "draft_removable_storage_device": "",
    }
    return draft_content, draft_meta


def build_jianying_zip(workspace: Path) -> bytes:
    """Package `draft_content.json` and `draft_meta_info.json` as an in-memory ZIP archive."""
    content, meta = build_jianying_draft(workspace)
    folder = f"{Path(workspace).name}_jianying_draft"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{folder}/draft_content.json", json.dumps(content, ensure_ascii=False, indent=2))
        zf.writestr(f"{folder}/draft_meta_info.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return buf.getvalue()
