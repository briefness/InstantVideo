"""Export a Seedance run workspace timeline as FCPXML 1.9 (for FCP / DaVinci / Premiere)."""
from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET


def build_fcpxml(workspace: Path, *, fps: int = 24) -> str:
    """Build an FCPXML 1.9 string from a run workspace's manifest and storyboard."""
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
    shots_state = manifest.get("shots") if isinstance(manifest.get("shots"), dict) else {}
    sb_shots = {
        str(s.get("shot_id")): s
        for s in (storyboard.get("shots") or [])
        if isinstance(s, dict) and s.get("shot_id") is not None
    }

    clips: list[tuple[str, Path, float]] = []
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
        duration = float(detail.get("duration") or 5.0)
        label = f"Shot {int(shot_id):02d}" if str(shot_id).isdigit() else f"Shot {shot_id}"
        clips.append((label, clip_path, max(0.5, duration)))

    if not clips and manifest.get("final_path"):
        final_p = Path(manifest["final_path"])
        if not final_p.is_absolute():
            final_p = (workspace / final_p).resolve()
        if final_p.is_file():
            total_dur = float(storyboard.get("total_duration") or 10.0)
            clips.append((title, final_p, max(0.5, total_dur)))

    if not clips:
        raise ValueError("该任务暂无可导出的本地视频镜头")

    fcpxml = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat480p{fps}",
        frameDuration=f"1/{fps}s",
        width="864",
        height="496",
    )

    total_frames = 0
    asset_entries: list[tuple[str, str, int]] = []
    for idx, (label, clip_path, duration) in enumerate(clips, start=2):
        asset_id = f"r{idx}"
        frames = max(1, int(round(duration * fps)))
        ET.SubElement(
            resources,
            "asset",
            id=asset_id,
            name=label,
            src=clip_path.as_uri(),
            start="0s",
            duration=f"{frames}/{fps}s",
            hasVideo="1",
            hasAudio="1",
            format="r1",
        )
        asset_entries.append((asset_id, label, frames))
        total_frames += frames

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name=title)
    project = ET.SubElement(event, "project", name=title)
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=f"{total_frames}/{fps}s",
        tcStart="0s",
        tcFormat="NDF",
    )
    spine = ET.SubElement(sequence, "spine")
    offset_frames = 0
    for asset_id, label, frames in asset_entries:
        ET.SubElement(
            spine,
            "asset-clip",
            name=label,
            ref=asset_id,
            offset=f"{offset_frames}/{fps}s",
            duration=f"{frames}/{fps}s",
            start="0s",
            format="r1",
        )
        offset_frames += frames

    ET.indent(fcpxml, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(
        fcpxml, encoding="unicode"
    )
