"""Shared timeline resolution for NLE exporters (FCPXML & JianYing/CapCut)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import config


@dataclass(frozen=True)
class TimelineClip:
    shot_id: str
    label: str
    path: Path
    start_seconds: float
    duration_seconds: float
    subtitle_text: str = ""
    transition_after: tuple[str, float] | None = None


@dataclass(frozen=True)
class TimelineAudioClip:
    label: str
    path: Path
    start_seconds: float
    duration_seconds: float
    role: str  # "voiceover" | "music"


@dataclass(frozen=True)
class WorkspaceTimeline:
    run_id: str
    title: str
    resolution: str
    aspect_ratio: str
    width: int
    height: int
    fps: int
    total_duration: float
    clips: list[TimelineClip] = field(default_factory=list)
    audio_clips: list[TimelineAudioClip] = field(default_factory=list)


def _resolve_dimensions(resolution: str, aspect_ratio: str) -> tuple[int, int]:
    res_map = config.SEEDANCE_OUTPUT_DIMENSIONS.get(resolution) or config.SEEDANCE_OUTPUT_DIMENSIONS["480p"]
    dim_str = res_map.get(aspect_ratio) or res_map.get("16:9", "864:496")
    w_str, h_str = dim_str.split(":", 1)
    return int(w_str), int(h_str)


def _resolve_workspace_file(workspace: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    candidate = (p if p.is_absolute() else (workspace / p)).resolve()
    return candidate if candidate.is_file() else None


def resolve_workspace_timeline(workspace: Path, *, fps: int = config.DEFAULT_FPS) -> WorkspaceTimeline:
    """Resolve presented clips, actual durations, transition overlaps, and audio tracks."""
    root = Path(workspace).resolve()
    manifest_path = root / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"run_manifest.json not found in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    storyboard_path = root / "storyboard.json"
    storyboard = (
        json.loads(storyboard_path.read_text(encoding="utf-8"))
        if storyboard_path.is_file()
        else {}
    )
    edit_inputs_path = root / "edit_inputs.json"
    local_edit = (
        json.loads(edit_inputs_path.read_text(encoding="utf-8"))
        if edit_inputs_path.is_file()
        else {}
    )

    run_id = str(manifest.get("run_id") or root.name)
    title = str(storyboard.get("title") or run_id)
    options = manifest.get("options") if isinstance(manifest.get("options"), dict) else {}
    resolution = str(options.get("resolution") or storyboard.get("resolution") or config.DEFAULT_RESOLUTION)
    aspect_ratio = str(options.get("aspect_ratio") or storyboard.get("aspect_ratio") or config.DEFAULT_RATIO)
    width, height = _resolve_dimensions(resolution, aspect_ratio)

    edit_progress = manifest.get("edit_progress") if isinstance(manifest.get("edit_progress"), dict) else {}
    assembly_durations = (
        (edit_progress.get("assembly") or {}).get("durations")
        if isinstance(edit_progress.get("assembly"), dict)
        else {}
    ) or {}
    transitions_raw = local_edit.get("transitions") if isinstance(local_edit.get("transitions"), list) else []

    shots_state = manifest.get("shots") if isinstance(manifest.get("shots"), dict) else {}
    sb_shots = {
        str(s.get("shot_id")): s
        for s in (storyboard.get("shots") or [])
        if isinstance(s, dict) and s.get("shot_id") is not None
    }

    raw_entries: list[tuple[str, str, Path, float, str]] = []
    for shot_id in sorted(
        shots_state,
        key=lambda v: (0, int(v)) if str(v).isdigit() else (1, str(v)),
    ):
        state = shots_state.get(shot_id)
        if not isinstance(state, dict) or state.get("status") != "success":
            continue
        clip_path = _resolve_workspace_file(root, state.get("local_path"))
        if clip_path is None:
            continue
        detail = sb_shots.get(str(shot_id), {})
        if detail.get("presentation_policy"):
            try:
                from pipeline.presentation_media import resolve_presentation
                presented = Path(resolve_presentation(str(clip_path), detail, root)).resolve()
                if presented.is_file():
                    clip_path = presented
            except (OSError, ValueError):
                pass
        dur_val = assembly_durations.get(str(shot_id))
        if dur_val is None and str(shot_id).isdigit():
            dur_val = assembly_durations.get(int(shot_id))
        duration = max(0.5, float(dur_val if dur_val is not None else (detail.get("duration") or 5.0)))
        label = f"Shot {int(shot_id):02d}" if str(shot_id).isdigit() else f"Shot {shot_id}"
        subtitle = str(detail.get("subtitle_text") or "").strip()
        raw_entries.append((str(shot_id), label, clip_path, duration, subtitle))

    clips: list[TimelineClip] = []
    shot_starts: dict[str, float] = {}
    cursor = 0.0
    for idx, (shot_id, label, clip_path, duration, subtitle) in enumerate(raw_entries):
        trans: tuple[str, float] | None = None
        if idx < len(raw_entries) - 1 and idx < len(transitions_raw):
            pair = transitions_raw[idx]
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                overlap = max(0.0, float(pair[1]))
                if overlap > 0:
                    trans = (str(pair[0]), min(overlap, duration * 0.5))
        shot_starts[shot_id] = cursor
        clips.append(
            TimelineClip(
                shot_id=shot_id,
                label=label,
                path=clip_path,
                start_seconds=cursor,
                duration_seconds=duration,
                subtitle_text=subtitle,
                transition_after=trans,
            )
        )
        cursor += duration - (trans[1] if trans else 0.0)

    if not clips and manifest.get("final_path"):
        final_p = _resolve_workspace_file(root, manifest.get("final_path"))
        if final_p is not None:
            total_dur = max(0.5, float(storyboard.get("total_duration") or 10.0))
            clips.append(
                TimelineClip(
                    shot_id="final",
                    label=title,
                    path=final_p,
                    start_seconds=0.0,
                    duration_seconds=total_dur,
                )
            )
            cursor = total_dur

    if not clips:
        raise ValueError("该任务暂无可导出的本地视频镜头")

    total_duration = max(c.start_seconds + c.duration_seconds for c in clips)

    audio_clips: list[TimelineAudioClip] = []
    voiceovers = edit_progress.get("voiceover") if isinstance(edit_progress.get("voiceover"), list) else []
    for row in voiceovers:
        if not isinstance(row, dict):
            continue
        vo_path = _resolve_workspace_file(root, row.get("audio_path"))
        if vo_path is None:
            continue
        sid = str(row.get("shot_id"))
        start = shot_starts.get(sid, 0.0) + 0.5
        dur = max(0.2, float(row.get("duration") or 2.0))
        audio_clips.append(
            TimelineAudioClip(
                label=f"VO Shot {sid}",
                path=vo_path,
                start_seconds=start,
                duration_seconds=dur,
                role="voiceover",
            )
        )

    music_path = _resolve_workspace_file(root, options.get("music_path"))
    if music_path is not None:
        audio_clips.append(
            TimelineAudioClip(
                label=music_path.stem,
                path=music_path,
                start_seconds=0.0,
                duration_seconds=total_duration,
                role="music",
            )
        )

    return WorkspaceTimeline(
        run_id=run_id,
        title=title,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        width=width,
        height=height,
        fps=fps,
        total_duration=total_duration,
        clips=clips,
        audio_clips=audio_clips,
    )
