"""Export a Seedance run workspace as an editable JianYing / CapCut draft bundle.

Exports structured `draft_content.json` and `draft_meta_info.json` (packaged as a ZIP archive)
aligned to the workspace's actual resolution, presented media, transition offsets, subtitles,
voiceover, and background music tracks.
"""
from __future__ import annotations

import io
import json
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from tools.nle_timeline import resolve_workspace_timeline


_US_PER_SEC = 1_000_000


def _new_id() -> str:
    return uuid.uuid4().hex.upper()


def _us(seconds: float) -> int:
    return max(0, int(round(seconds * _US_PER_SEC)))


def build_jianying_draft(workspace: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(draft_content, draft_meta_info)` dicts from a Seedance run workspace."""
    root = Path(workspace).resolve()
    timeline = resolve_workspace_timeline(root)

    video_materials: list[dict[str, Any]] = []
    text_materials: list[dict[str, Any]] = []
    audio_materials: list[dict[str, Any]] = []
    video_segments: list[dict[str, Any]] = []
    text_segments: list[dict[str, Any]] = []
    voiceover_segments: list[dict[str, Any]] = []
    music_segments: list[dict[str, Any]] = []

    vo_by_shot = {
        a.label.replace("VO Shot ", ""): a
        for a in timeline.audio_clips
        if a.role == "voiceover"
    }

    for clip in timeline.clips:
        start_us = _us(clip.start_seconds)
        duration_us = max(500_000, _us(clip.duration_seconds))
        mat_id = _new_id()
        video_materials.append({
            "id": mat_id,
            "type": "video",
            "path": str(clip.path),
            "material_name": clip.path.name,
            "duration": duration_us,
            "width": timeline.width,
            "height": timeline.height,
        })
        seg: dict[str, Any] = {
            "id": _new_id(),
            "material_id": mat_id,
            "source_timerange": {"start": 0, "duration": duration_us},
            "target_timerange": {"start": start_us, "duration": duration_us},
            "speed": 1.0,
            "volume": 1.0,
        }
        if clip.transition_after:
            seg["transition"] = {"type": clip.transition_after[0], "duration": _us(clip.transition_after[1])}
        video_segments.append(seg)

        if clip.subtitle_text:
            text_id = _new_id()
            vo = vo_by_shot.get(clip.shot_id)
            sub_start_us = _us(vo.start_seconds) if vo else start_us
            sub_dur_us = max(300_000, _us(vo.duration_seconds)) if vo else duration_us
            text_materials.append({
                "id": text_id,
                "type": "subtitle",
                "content": json.dumps({"text": clip.subtitle_text}, ensure_ascii=False),
            })
            text_segments.append({
                "id": _new_id(),
                "material_id": text_id,
                "target_timerange": {"start": sub_start_us, "duration": sub_dur_us},
            })

    for aclip in timeline.audio_clips:
        aud_id = _new_id()
        dur_us = max(200_000, _us(aclip.duration_seconds))
        audio_materials.append({
            "id": aud_id,
            "type": "extract_music" if aclip.role == "music" else "voiceover",
            "path": str(aclip.path),
            "name": aclip.label,
            "duration": dur_us,
        })
        seg = {
            "id": _new_id(),
            "material_id": aud_id,
            "source_timerange": {"start": 0, "duration": dur_us},
            "target_timerange": {"start": _us(aclip.start_seconds), "duration": dur_us},
            "speed": 1.0,
            "volume": 0.35 if aclip.role == "music" else 1.0,
        }
        if aclip.role == "music":
            music_segments.append(seg)
        else:
            voiceover_segments.append(seg)

    tracks: list[dict[str, Any]] = [
        {"id": _new_id(), "type": "video", "segments": video_segments},
    ]
    if text_segments:
        tracks.append({"id": _new_id(), "type": "text", "segments": text_segments})
    if voiceover_segments:
        tracks.append({"id": _new_id(), "type": "audio", "role": "voiceover", "segments": voiceover_segments})
    if music_segments:
        tracks.append({"id": _new_id(), "type": "audio", "role": "music", "segments": music_segments})

    total_us = _us(timeline.total_duration)
    draft_id = _new_id()
    now_us = int(time.time() * _US_PER_SEC)
    draft_content = {
        "id": draft_id,
        "name": timeline.title,
        "version": 360000,
        "fps": float(timeline.fps),
        "duration": total_us,
        "canvas_config": {
            "width": timeline.width,
            "height": timeline.height,
            "ratio": timeline.aspect_ratio,
        },
        "materials": {
            "videos": video_materials,
            "texts": text_materials,
            "audios": audio_materials,
        },
        "tracks": tracks,
    }
    draft_meta = {
        "draft_id": draft_id,
        "draft_name": timeline.title,
        "draft_fold_path": str(root),
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_duration": total_us,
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
