"""Export a Seedance run workspace timeline as FCPXML 1.9 (for FCP / DaVinci / Premiere)."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from tools.nle_timeline import resolve_workspace_timeline


def _frames(seconds: float, fps: int) -> int:
    return max(1, int(round(seconds * fps)))


def build_fcpxml(workspace: Path, *, fps: int = 24) -> str:
    """Build an FCPXML 1.9 string matching the workspace's actual resolution, transitions, and audio."""
    timeline = resolve_workspace_timeline(workspace, fps=fps)

    fcpxml = ET.Element("fcpxml", version="1.9")
    resources = ET.SubElement(fcpxml, "resources")
    ET.SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{timeline.resolution}{fps}",
        frameDuration=f"1/{fps}s",
        width=str(timeline.width),
        height=str(timeline.height),
    )

    next_id = 2
    video_assets: list[tuple[str, object]] = []
    for clip in timeline.clips:
        asset_id = f"r{next_id}"
        next_id += 1
        dur_frames = _frames(clip.duration_seconds, fps)
        ET.SubElement(
            resources,
            "asset",
            id=asset_id,
            name=clip.label,
            src=clip.path.as_uri(),
            start="0s",
            duration=f"{dur_frames}/{fps}s",
            hasVideo="1",
            hasAudio="1",
            format="r1",
        )
        video_assets.append((asset_id, clip))

    audio_assets: list[tuple[str, object]] = []
    for aclip in timeline.audio_clips:
        asset_id = f"r{next_id}"
        next_id += 1
        dur_frames = _frames(aclip.duration_seconds, fps)
        ET.SubElement(
            resources,
            "asset",
            id=asset_id,
            name=aclip.label,
            src=aclip.path.as_uri(),
            start="0s",
            duration=f"{dur_frames}/{fps}s",
            hasVideo="0",
            hasAudio="1",
        )
        audio_assets.append((asset_id, aclip))

    total_frames = _frames(timeline.total_duration, fps)
    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", name=timeline.title)
    project = ET.SubElement(event, "project", name=timeline.title)
    sequence = ET.SubElement(
        project,
        "sequence",
        format="r1",
        duration=f"{total_frames}/{fps}s",
        tcStart="0s",
        tcFormat="NDF",
    )
    spine = ET.SubElement(sequence, "spine")
    first_clip_el: ET.Element | None = None
    for idx, (asset_id, clip) in enumerate(video_assets):
        offset_frames = max(0, int(round(clip.start_seconds * fps)))
        dur_frames = _frames(clip.duration_seconds, fps)
        clip_el = ET.SubElement(
            spine,
            "asset-clip",
            name=clip.label,
            ref=asset_id,
            offset=f"{offset_frames}/{fps}s",
            duration=f"{dur_frames}/{fps}s",
            start="0s",
            format="r1",
        )
        if first_clip_el is None:
            first_clip_el = clip_el
        if clip.transition_after and idx < len(video_assets) - 1:
            t_name, t_dur = clip.transition_after
            t_frames = _frames(t_dur, fps)
            t_offset = max(0, int(round((clip.start_seconds + clip.duration_seconds - t_dur) * fps)))
            ET.SubElement(
                spine,
                "transition",
                name=t_name,
                offset=f"{t_offset}/{fps}s",
                duration=f"{t_frames}/{fps}s",
            )

    if first_clip_el is not None and audio_assets:
        for asset_id, aclip in audio_assets:
            lane = "-1" if aclip.role == "voiceover" else "-2"
            offset_frames = max(0, int(round(aclip.start_seconds * fps)))
            dur_frames = _frames(aclip.duration_seconds, fps)
            ET.SubElement(
                first_clip_el,
                "asset-clip",
                name=aclip.label,
                ref=asset_id,
                lane=lane,
                offset=f"{offset_frames}/{fps}s",
                duration=f"{dur_frames}/{fps}s",
                start="0s",
                role="dialogue" if aclip.role == "voiceover" else "music",
            )

    ET.indent(fcpxml, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(
        fcpxml, encoding="unicode"
    )
