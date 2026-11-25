"""Render a complete, local-only blocking previs directly from a storyboard.

The exporter deliberately converts only declared beats, framing and camera movement into
simple readable screen motion.  It does not call a model or invent scene-specific assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pipeline.camera_contract import compile_camera
from pipeline.performance_rig import _rest_pose
from pipeline.film_crew import apply_character_rhythm
from tools.blocking_animatic import FPS, contact_sheet, encode, pose_at, stage_at


def _ratio(value: object) -> float:
    text = str(value or "16:9")
    try:
        left, right = text.split(":", 1)
        result = float(left) / float(right)
    except (TypeError, ValueError, ZeroDivisionError):
        raise ValueError("分镜画幅必须形如 16:9") from None
    if not .4 <= result <= 2.5:
        raise ValueError("分镜画幅超出离线预演支持范围")
    return result


def _pose() -> dict[str, list[float]]:
    return {
        "root": [0.0, 0.0], "neck": [0.0, -0.22], "head": [0.0, -0.31],
        "ls": [-0.10, -0.20], "le": [-0.17, -0.09], "lw": [-0.23, 0.02],
        "rs": [0.10, -0.20], "re": [0.17, -0.09], "rw": [0.23, 0.02],
        "lh": [-0.07, 0.0], "lk": [-0.09, 0.17], "lf": [-0.12, 0.34],
        "rh": [0.07, 0.0], "rk": [0.09, 0.17], "rf": [0.12, 0.34],
    }


def _direction(actor: dict, target: dict) -> int:
    return 1 if target["root"][0] >= actor["root"][0] else -1


def _keys(beat: dict, actor: dict | None, target: dict | None) -> dict[str, list[int]]:
    """Bounded generic motion inferred from declared interaction geometry only."""
    result = {name: [0, 0] for name in (
        "travel", "gesture", "settle", "reaction", "via", "counter", "partner", "phrasing",
        "actor_pose", "response_pose",
    )}
    if actor is None:
        return result
    direction = _direction(actor, target) if target else 1
    if beat.get("activity") == "hold":
        return result
    geometry = beat.get("interaction_geometry") or {}
    directed = geometry.get("interaction_mode") == "directed_path"
    sweep = geometry.get("effect_motion") == "sweep"
    result["gesture"] = [3 * direction, 0]
    result["counter"] = [-direction, 0]
    if directed or sweep:
        # A path is expressed by the leading limb in this coarse rig. Root
        # translation would accumulate across alternating beats and violate
        # the readable, side-on working distance.
        result["settle"] = [0, 2 if sweep else 1]
    if beat.get("response_kind") == "evasion":
        result["reaction"] = [2 * direction, 0]
        result["response_pose"] = [0, 2]
    elif target is not None:
        # Keep an already reachable pair at its working distance. Repeated
        # contact beats articulate hands, not roots that pass through each other.
        result["partner"] = [-2 * direction, 0]
        # A target's own reaction is a compact, visible body phrase.  The
        # timing stays bound to effect/reaction marks rather than inventing a
        # second action or translating the pair apart.
        result["response_pose"] = [0, 1]
    return result


def _camera(shot: dict) -> dict:
    # The shared camera compiler owns vocabulary normalization (e.g. "close-up"
    # becomes the renderer's "close detail shot"), keeping previs in step with plans.
    _, compiled = compile_camera(shot)
    framing = compiled.get("camera_framing", {})
    start = framing.get("start", framing.get("end", "wide shot"))
    return {"camera_movement": compiled.get("camera_movement", "fixed"),
            "camera_speed": compiled.get("camera_speed", "slow"),
            "camera_framing": {"start": start, "end": framing.get("end", start)}}


def _timed_beats(shot: dict, duration: float) -> tuple[list[dict], str]:
    beats = shot.get("action_beats")
    if not isinstance(beats, list) or not beats or any(not isinstance(beat, dict) for beat in beats):
        raise ValueError(f"镜头 {shot['shot_id']} 缺少 action_beats，无法自动预演")
    timing_fields = ("start_seconds", "end_seconds", "effect_at_seconds", "reaction_at_seconds")
    if any(beat.get(key) is not None for beat in beats for key in timing_fields):
        if any(type(beat.get(key)) not in (int, float) or not math.isfinite(beat[key])
               for beat in beats for key in ("start_seconds", "end_seconds")):
            raise ValueError(f"镜头 {shot['shot_id']} 的已有时间码不完整或无效")
        return beats, "storyboard"
    # Older archived storyboards sometimes lack per-beat timing. Allocate the
    # complete shot deterministically and disclose that reconstruction in output.
    timed = []
    for index, beat in enumerate(beats):
        start, end = duration * index / len(beats), duration * (index + 1) / len(beats)
        timed.append({**beat, "start_seconds": start, "end_seconds": end,
                      "effect_at_seconds": start + (end - start) * .45,
                      "reaction_at_seconds": start + (end - start) * .75})
    return timed, "legacy_even_allocation"


def compile_storyboard(storyboard: dict) -> list[dict]:
    shots = storyboard.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("分镜必须包含非空 shots 数组")
    aspect = _ratio(storyboard.get("aspect_ratio", storyboard.get("ratio")))
    cast = {item.get("name"): item for item in storyboard.get("characters", []) if isinstance(item, dict)}
    performer_ids = {name: index for index, name in enumerate(cast)}
    roots: dict[str, list[float]] = {}
    previous_scene = object()
    scores = []
    shot_ids = set()
    for shot in shots:
        if (not isinstance(shot, dict) or type(shot.get("shot_id")) is not int
                or shot["shot_id"] < 1 or shot["shot_id"] in shot_ids):
            raise ValueError("每个镜头都必须有唯一的正整数 shot_id")
        shot_ids.add(shot["shot_id"])
        duration = shot.get("duration")
        if type(duration) not in (int, float) or not 0 < duration <= 15:
            raise ValueError(f"镜头 {shot['shot_id']} 时长不受支持")
        beats, timing_source = _timed_beats(shot, duration)
        people = []
        for beat in beats:
            for role in ("actor", "target"):
                name = beat.get(role)
                if isinstance(name, str) and name and name not in people:
                    people.append(name)
        if not people:
            raise ValueError(f"镜头 {shot['shot_id']} 没有可见参与者")
        if shot.get("scene_id") != previous_scene:
            roots = {}
        previous_scene = shot.get("scene_id")
        for index, name in enumerate(people):
            roots.setdefault(name, [0.35 + .30 * index, .55])
        bodies = {}
        for name in people:
            bipedal = name in cast and cast[name].get("mobility", "bipedal") in {"bipedal", "unspecified", None}
            # The renderer's close-detail lens is calibrated to a .58 scene-height
            # subject. Preserve that usable scale for an object silhouette too;
            # tiny boxes otherwise leave the camera looking at clipped edges.
            bodies[name] = {"root": list(roots[name]), "size": [.42, .58] if not bipedal else [.30, .58],
                            "pose": {}, "kind": "body" if bipedal else "object",
                            "velocity": [0.0, 0.0], "unit": .04 if bipedal else .0275,
                            "effector": "rw" if bipedal else None, "rig": bipedal}
        for name, body in bodies.items():
            if not body["rig"]:
                continue
            peer = next((beat.get("target") if beat.get("actor") == name else beat.get("actor")
                         for beat in beats if name in (beat.get("actor"), beat.get("target"))
                         and beat.get("actor") != beat.get("target") and beat.get("target") in bodies), None)
            facing = -1 if peer and bodies[peer]["root"][0] < body["root"][0] else 1
            body["pose"] = {key: value.tolist() for key, value in _rest_pose(body["size"][1], aspect, facing).items()}
        events = []
        partial = {"aspect": aspect, "duration": duration, "bodies": bodies, "beats": [],
                   "entry_seconds": 0.0, "camera": {"camera_movement": "fixed"}}
        for beat in beats:
            start, end = beat.get("start_seconds"), beat.get("end_seconds")
            accent = beat.get("effect_at_seconds", (start + end) / 2 if isinstance(start, (int, float)) and isinstance(end, (int, float)) else None)
            react = beat.get("reaction_at_seconds", end)
            if not all(type(value) in (int, float) and math.isfinite(value) for value in (start, end, accent, react)) or not 0 <= start <= accent <= react <= end <= duration:
                raise ValueError(f"镜头 {shot['shot_id']} 的节拍时间无效")
            start_roots, _ = stage_at(partial, start)
            actor, target = bodies.get(beat.get("actor")), bodies.get(beat.get("target"))
            if actor is None:
                raise ValueError(f"镜头 {shot['shot_id']} 的节拍缺少动作主体")
            moving_actor = {**actor, "root": start_roots[beat["actor"]].tolist()}
            moving_target = ({**target, "root": start_roots[beat["target"]].tolist()}
                             if target is not None else None)
            events.append({"actor": beat.get("actor"), "target": beat.get("target"), "start": start,
                           "end": end, "accent": accent, "react": react, "keys": _keys(beat, moving_actor, moving_target),
                           "share_frame": bool(target and (not actor.get("rig") or not target.get("rig")
                                               or (beat.get("interaction_geometry") or {}).get("must_share_frame")
                                               or (beat.get("interaction_geometry") or {}).get("line_of_action_visible"))),
                           "linked": bool(beat.get("flow_from_previous"))})
            partial["beats"] = events
        score = {"version": "successor-blocking-v3", "origin": "storyboard-only", "aspect": aspect,
                 "duration": duration, "camera": _camera(shot), "bodies": bodies, "beats": events,
                 "window": [0.0, 0.0, 1.0], "entry_seconds": 0.0,
                 "performer_marks": {name: performer_ids.setdefault(name, len(performer_ids)) for name in people},
                 "timing_source": timing_source}
        apply_character_rhythm(score, shot)
        _stage_direct_contacts(score, beats)
        _validate_blocking_space(score, beats)
        end_roots, _ = stage_at(score, duration)
        roots.update({name: value.tolist() for name, value in end_roots.items()})
        scores.append(score)
    return scores


def _torso_clearance(body_a: dict, body_b: dict) -> float:
    """Half-width sum from modeled shoulder span, with a small readable air gap."""
    widths = []
    for body in (body_a, body_b):
        pose = body["pose"]
        widths.append(abs(pose["rs"][0] - pose["ls"][0]))
    return sum(width / 2 for width in widths) + .01


def _forearm_length(body: dict, aspect: float) -> float:
    pose = body["pose"]
    return float(np.linalg.norm((np.asarray(pose["rw"]) - pose["re"]) * [aspect, 1.]))


def _wrist(body: dict, root: np.ndarray, gesture: np.ndarray, aspect: float) -> np.ndarray:
    points = pose_at(body, root, gesture, aspect)
    return points[body["effector"]]


def _stage_direct_contacts(score: dict, authored: list[dict]) -> None:
    """Bring declared contacts into a hand-sized working zone without torso overlap."""
    bodies, aspect = score["bodies"], score["aspect"]
    adjustments = []
    checks = []
    for index, (event, beat) in enumerate(zip(score["beats"], authored, strict=True), 1):
        if ((beat.get("interaction_geometry") or {}).get("interaction_mode") != "direct_contact"
                or event["target"] not in bodies):
            continue
        actor, target = bodies[event["actor"]], bodies[event["target"]]
        if not actor.get("rig") or not target.get("rig"):
            continue
        roots, gestures = stage_at(score, event["accent"])
        a_hand = _wrist(actor, roots[event["actor"]], gestures[event["actor"]], aspect)
        b_hand = _wrist(target, roots[event["target"]], gestures[event["target"]], aspect)
        gap = abs(float(a_hand[0] - b_hand[0]))
        desired = .20 * min(_forearm_length(actor, aspect), _forearm_length(target, aspect))
        root_gap = abs(float(roots[event["actor"]][0] - roots[event["target"]][0]))
        closure = min(max(0., gap - desired), max(0., root_gap - _torso_clearance(actor, target)))
        direction = 1 if roots[event["target"]][0] >= roots[event["actor"]][0] else -1
        for name, sign in ((event["actor"], direction), (event["target"], -direction)):
            offset = [sign * closure / 2, 0.]
            adjustments.extend((
                {"entity": name, "start": event["start"], "end": event["accent"], "offset": offset,
                 "beat": index, "purpose": "direct_contact_approach"},
                {"entity": name, "start": event["accent"], "end": event["end"],
                 "offset": [-offset[0], 0.], "beat": index, "purpose": "direct_contact_recover"},
            ))
        checks.append({"beat": index, "target_wrist_gap": desired, "unadjusted_wrist_gap": gap,
                       "applied_root_closure": closure, "torso_clearance": _torso_clearance(actor, target)})
    if adjustments:
        score["staging_adjustments"] = adjustments
    score["contact_checks"] = checks


def _validate_blocking_space(score: dict, authored: list[dict]) -> None:
    """Reject a planned overlap while retaining a hand-sized contact interval."""
    bodies = score["bodies"]
    pairs = {(event["actor"], event["target"]) for event in score["beats"]
             if event["target"] in bodies and event["actor"] in bodies
             and bodies[event["actor"]].get("rig") and bodies[event["target"]].get("rig")}
    for frame in range(round(score["duration"] * FPS)):
        roots, _ = stage_at(score, frame / FPS)
        for actor, target in pairs:
            minimum = _torso_clearance(bodies[actor], bodies[target])
            if np.linalg.norm(roots[target] - roots[actor]) + 1e-9 < minimum:
                raise ValueError("离线预演的参与者躯干发生重叠")
    for event, beat in zip(score["beats"], authored, strict=True):
        if ((beat.get("interaction_geometry") or {}).get("interaction_mode") != "direct_contact"
                or event["target"] not in bodies
                or not (bodies[event["actor"]].get("rig") and bodies[event["target"]].get("rig"))):
            continue
        roots, gestures = stage_at(score, event["accent"])
        actor, target = bodies[event["actor"]], bodies[event["target"]]
        gap = abs(float(_wrist(actor, roots[event["actor"]], gestures[event["actor"]], score["aspect"])[0]
                        - _wrist(target, roots[event["target"]], gestures[event["target"]], score["aspect"])[0]))
        allowance = .25 * min(_forearm_length(actor, score["aspect"]), _forearm_length(target, score["aspect"]))
        if gap > allowance + 1e-9:
            raise ValueError("离线预演的直接接触未进入手端工作区")


def _probe(path: Path) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=width,height,nb_frames,avg_frame_rate,duration", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True, timeout=20)
    return json.loads(result.stdout)["streams"][0]


def _join_movies(movies: list[Path], destination: Path) -> None:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
    for movie in movies:
        command.extend(("-i", str(movie)))
    inputs = "".join(f"[{index}:v]" for index in range(len(movies)))
    command.extend(("-filter_complex", f"{inputs}concat=n={len(movies)}:v=1:a=0[v]", "-map", "[v]",
                    "-an", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", "-movflags",
                    "+faststart", str(destination)))
    subprocess.run(command, check=True, timeout=120)


def _validate_visible_motion(movie: Path, score: dict) -> None:
    cap = cv2.VideoCapture(str(movie))
    try:
        if not cap.isOpened():
            raise RuntimeError("无法回读导出的预演视频")
        samples = []
        for time in sorted({0.0, score["duration"] - 1 / FPS,
                            *(event["accent"] for event in score["beats"]),
                            *(event["react"] for event in score["beats"])}):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(round(time * FPS), round(score["duration"] * FPS) - 1))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("无法读取预演关键帧")
            samples.append(frame)
        active = any(event["keys"]["gesture"] != [0, 0] for event in score["beats"])
        if active and not any(np.mean(cv2.absdiff(a, b)) > .2 for a, b in zip(samples, samples[1:])):
            raise RuntimeError("结构化动作未产生可见的关键帧差异")
    finally:
        cap.release()


def export_storyboard(storyboard_path: Path, output: Path) -> Path:
    raw = storyboard_path.read_bytes()
    storyboard = json.loads(raw)
    scores = compile_storyboard(storyboard)
    output = output.absolute()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise FileExistsError("输出目录必须是一个不存在的同级新目录")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("导出需要本地 ffmpeg 和 ffprobe")
    with tempfile.TemporaryDirectory(prefix=".storyboard-previs-", dir=output.parent) as temporary:
        stage = Path(temporary)
        movies = []
        reports = []
        for score in scores:
            index = len(movies)
            movie = stage / f"shot_{index + 1:03d}.mp4"
            encode(score, movie)
            sheet = contact_sheet(score)
            cv2.imwrite(str(stage / f"shot_{index + 1:03d}_contact_sheet.png"), sheet)
            probe = _probe(movie)
            expected = round(score["duration"] * FPS)
            if int(probe["nb_frames"]) != expected:
                raise RuntimeError("单镜头帧数与分镜时长不一致")
            _validate_visible_motion(movie, score)
            movies.append(movie)
            reports.append({"shot_id": storyboard["shots"][index]["shot_id"], "duration": score["duration"],
                            "frames": expected, "camera": score["camera"], "beat_count": len(score["beats"]),
                            "timing_source": score["timing_source"]})
        _join_movies(movies, stage / "previs.mp4")
        final_probe = _probe(stage / "previs.mp4")
        expected_frames = sum(item["frames"] for item in reports)
        if int(final_probe["nb_frames"]) != expected_frames:
            raise RuntimeError("整片帧数与镜头总和不一致")
        (stage / "storyboard_source.json").write_bytes(raw)
        (stage / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest = {"kind": "offline-storyboard-previs-v1", "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "fps": FPS, "total_duration": sum(item["duration"] for item in reports),
                    "total_frames": expected_frames, "shots": reports, "final_video": final_probe,
                    "limitations": ["planned blocking only; not generated footage", "automatic generic body rig",
                                    "no external API or paid submission"]}
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output.mkdir()
        published = []
        try:
            for item in stage.iterdir():
                destination = output / item.name
                os.link(item, destination)
                published.append(destination)
        except BaseException:
            for destination in reversed(published):
                destination.unlink(missing_ok=True)
            output.rmdir()
            raise
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 storyboard 自动导出整片离线动作预演")
    parser.add_argument("--storyboard", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(export_storyboard(args.storyboard, args.output))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        print(f"无法导出整片预演：{exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
