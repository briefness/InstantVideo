"""只读回放归档采样证据，并从实际像素计算独立的运动代理。

运动代理不是语义动作观察；本工具不会把像素差自动改判为 active/inactive。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from pipeline.performance import measured_performance
from pipeline.film_rhythm import planned_interaction_seconds
from pipeline.causality import compile_action_contract
from pipeline.sampled_timing import OBSERVATION_V2, timing_shape_issues


VERSION = "offline-sample-activity-v1"
STATUSES = {"active", "inactive", "unknown"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON 根必须是对象: {path}")
    return value


def decode_sampled_video(path: Path, timestamps: list) -> tuple[list[np.ndarray], float, int, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法解码视频: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    numeric = [float(value) for value in timestamps]
    indices = [int(timestamp * fps) for timestamp in numeric]
    if any(index < 0 or index >= declared for index in indices) or len(set(indices)) != len(indices):
        capture.release()
        raise ValueError("采样时间未唯一落在声明帧范围内")
    wanted = set(indices)
    sampled = {}
    decoded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[:2] != (height, width):
            capture.release()
            raise ValueError("解码帧尺寸不一致")
        if decoded in wanted:
            sampled[decoded] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        decoded += 1
    capture.release()
    if not np.isfinite(fps) or fps <= 0 or declared <= 0 or width <= 0 or height <= 0:
        raise ValueError("视频元数据无效")
    if decoded != declared:
        raise ValueError(f"解码帧数与声明不一致: decoded={decoded}, declared={declared}")
    if set(sampled) != wanted:
        raise ValueError("未能解码全部目标采样帧")
    return [sampled[index] for index in indices], fps, width, height, decoded


def sample_pixels(frames: list[np.ndarray], fps: float, timestamps: list,
                  *, frames_are_sampled: bool = False) -> list[dict]:
    if len(timestamps) < 2 or any(type(value) not in (int, float) for value in timestamps):
        raise ValueError("采样时间必须包含至少两个数字")
    numeric = [float(value) for value in timestamps]
    if numeric != sorted(numeric) or len(set(numeric)) != len(numeric) or numeric[0] < 0:
        raise ValueError("采样时间必须严格递增且非负")
    # 与生产语义审查的 frame_extractor 地址规则完全一致，非整帧时间向下取整。
    indices = [int(timestamp * fps) for timestamp in numeric]
    if frames_are_sampled:
        if len(frames) != len(indices):
            raise ValueError("目标采样帧数量不一致")
        selected = frames
    elif any(index < 0 or index >= len(frames) for index in indices):
        raise ValueError("采样时间超出实际解码帧")
    else:
        selected = [frames[index] for index in indices]
    if len(set(indices)) != len(indices):
        raise ValueError("多个采样时间解析到同一帧")
    observations = []
    previous = None
    for sample, (timestamp, frame_index, frame) in enumerate(zip(numeric, indices, selected), 1):
        proxy = None
        if previous is not None:
            difference = cv2.absdiff(previous, frame)
            proxy = {
                "basis": "decoded-grayscale-absdiff-from-previous-sample-v1",
                "previous_sample": sample - 1,
                "mean_absdiff": round(float(difference.mean()), 6),
                "changed_pixel_fraction": round(float(np.count_nonzero(difference >= 8) / difference.size), 6),
            }
        observations.append({
            "sample": sample,
            "timestamp_seconds": timestamp,
            "decoded_frame_index": frame_index,
            "semantic_activity_status": "unknown",
            "motion_proxy": proxy,
        })
        previous = frame
    return observations


def v1_issues(timing: object, sample_count: int) -> list[str]:
    if not isinstance(timing, dict):
        return ["missing_sampled_timing"]
    required = {"start_sample", "effect_sample", "reaction_sample", "end_sample", "active_sample_runs"}
    if set(timing) != required:
        return ["invalid_v1_fields"]
    addresses = [timing[name] for name in ("start_sample", "effect_sample", "reaction_sample", "end_sample")]
    if any(type(value) is not int or not 1 <= value <= sample_count for value in addresses):
        return ["invalid_causal_address"]
    start, effect, reaction, end = addresses
    issues = []
    if not start <= min(effect, reaction) <= max(effect, reaction) <= end:
        issues.append("causal_address_outside_event")
    runs = timing["active_sample_runs"]
    previous = start - 1
    if not isinstance(runs, list):
        return issues + ["invalid_active_runs"]
    for run in runs:
        if (not isinstance(run, dict) or set(run) != {"first_sample", "last_sample"}
                or any(type(run.get(name)) is not int for name in ("first_sample", "last_sample"))
                or not start <= run["first_sample"] <= run["last_sample"] <= end
                or run["first_sample"] <= previous):
            issues.append("active_run_outside_event_or_unordered")
            break
        previous = run["last_sample"]
    return issues


def partial_v2_replay(response: dict, sample_count: int, *, shot_id: int = 1,
                      event_references: dict[int, set[str]] | None = None) -> list[dict]:
    observations = response.get("observations", {})
    events = response.get("action_event_evidence", [])
    variants = set()
    for event in events:
        timing = event.get("sampled_timing") if isinstance(event, dict) else None
        if not isinstance(timing, dict):
            raise ValueError("归档事件缺少 sampled_timing")
        if "activity_samples" in timing:
            variants.add("v2")
        elif "active_sample_runs" in timing:
            variants.add("v1")
        else:
            raise ValueError("归档时间证据缺少活动状态字段")
    if len(variants) != 1:
        raise ValueError("同一归档不能混用 v1/v2 时间证据")
    results = []
    for event in events:
        timing = event.get("sampled_timing") if isinstance(event, dict) else None
        if variants == {"v2"}:
            issues = timing_shape_issues(event, sample_count, observation=OBSERVATION_V2)
            if issues:
                raise ValueError("；".join(issues))
            results.append({
                "event_id": event.get("event_id"),
                "provenance": "archived-sample-indices-v2-original",
                "legacy_v1_validation_issues": [],
                "identified_active_point_samples": [index for index, status in
                    enumerate(timing["activity_samples"], 1) if status == "active"],
                "supporting_observation_keys": [],
                "v2_candidate": deepcopy(timing),
                "address_provenance": "complete archived v2 timing retained unchanged",
                "interpretation": "archived v2 statuses validated and evaluated without relabeling",
            })
            continue
        issues = v1_issues(timing, sample_count)
        flags = all(event.get(name) is True for name in
                    ("causal_order_valid", "scope_valid", "time_window_valid")) if isinstance(event, dict) else False
        candidate = None
        identified = []
        supporting_keys = []
        if isinstance(timing, dict):
            causal = {name: timing.get(name) for name in ("effect_sample", "reaction_sample", "end_sample")}
            if all(type(value) is int and 1 <= value <= sample_count for value in causal.values()):
                activity = ["unknown"] * sample_count
                if flags:
                    points = {causal["effect_sample"], causal["reaction_sample"]}
                    beat_token = f"{shot_id}:{event.get('event_id', 0) - 1}"
                    allowed = (event_references or {}).get(event.get("event_id"), set())
                    for key, observation in observations.items():
                        indices = observation.get("sample_indices", []) if isinstance(observation, dict) else []
                        if (isinstance(observation, dict) and observation.get("status") == "satisfied"
                                and isinstance(indices, list) and points <= set(indices)
                                and "/units:" in key
                                and beat_token in key.rsplit("/units:", 1)[1].split("@")[0].split(",")
                                and (event_references is None
                                     or key.split("@", 1)[0] in allowed)):
                            supporting_keys.append(key)
                    identified = sorted(points) if supporting_keys else []
                    for sample in identified:
                        activity[sample - 1] = "active"
                candidate = {**causal, "activity_samples": activity}
        results.append({
            "event_id": event.get("event_id") if isinstance(event, dict) else None,
            "provenance": "automated-archived-point-replay-partial-evidence-v1",
            "legacy_v1_validation_issues": issues,
            "identified_active_point_samples": identified,
            "supporting_observation_keys": supporting_keys,
            "v2_candidate": candidate,
            "address_provenance": "effect/reaction/end copied unchanged from archived response",
            "interpretation": "isolated points only; no modeled span or independently confirmed duration",
        })
    return results


def measure_v2(candidates: list[dict], timestamps: list, policy: dict) -> dict:
    evidence = [{"event_id": row["event_id"], "sampled_timing": row["v2_candidate"]}
                for row in candidates if row["v2_candidate"] is not None]
    if not evidence:
        raise ValueError("没有可测量的 v2 因果地址")
    return {"policy": policy, "measurement": measured_performance(evidence, policy, timestamps)}


def event_completion_references(shot: dict) -> dict[int, set[str]]:
    result = {}
    shot_id = shot.get("shot_id")
    for beat_index, beat in enumerate(shot.get("action_beats", [])):
        references = set()
        for requirement in beat.get("completion_intent", {}).get("requirements", []):
            reference = requirement.get("reference")
            scope = requirement.get("scope")
            if (isinstance(reference, str) and (scope is None or any(
                    row.get("shot_id") == shot_id and row.get("beat_index") == beat_index
                    for row in scope if isinstance(row, dict)))):
                references.add(reference)
        result[beat_index + 1] = references
    return result


def build_report(run_dir: Path, shot: int = 1) -> dict:
    run_dir = run_dir.resolve()
    video = run_dir / "shots" / f"shot_{shot:03d}.mp4"
    generation = run_dir / "shots" / f"shot_{shot:03d}_generation.json"
    planning = run_dir / "planning_compiled.json"
    admission_path = run_dir / "result_admission.json"
    if (not video.is_file() or not generation.is_file() or not planning.is_file()
            or not admission_path.is_file()):
        raise ValueError("需要镜头视频、生成记录和编译计划")
    video_digest = sha256(video)
    evidence_dir = run_dir / "semantic_reviews"
    exact = evidence_dir / f"{video_digest}.evidence.json"
    if exact.is_file():
        value = load_json(exact)
        matches = [(exact, value)] if value.get("video_hash") == video_digest else []
    else:
        matches = []
        for path in sorted(evidence_dir.glob("*.evidence.json")):
            try:
                value = load_json(path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
                continue
            if value.get("video_hash") == video_digest:
                matches.append((path, value))
    if len(matches) != 1:
        raise ValueError(f"视频哈希必须唯一匹配语义证据: matches={len(matches)}")
    evidence_path, evidence = matches[0]
    plan = load_json(planning)
    admission = load_json(admission_path)
    timestamps = evidence.get("sample_timestamps")
    if not isinstance(timestamps, list):
        raise ValueError("证据缺少 sample_timestamps")
    frames, fps, width, height, decoded = decode_sampled_video(video, timestamps)
    observations = sample_pixels(frames, fps, timestamps, frames_are_sampled=True)
    response = evidence.get("response")
    if not isinstance(response, dict):
        raise ValueError("证据缺少原始 response")
    duration = evidence.get("media_duration")
    if type(duration) not in (int, float) or duration <= 0:
        raise ValueError("证据缺少有效 media_duration")
    shots = [row for row in plan.get("shots", []) if row.get("shot_id") == shot]
    if len(shots) != 1:
        raise ValueError("编译计划缺少唯一镜头")
    creative_allocation = float(planned_interaction_seconds(shots))
    execution_shots = [row for row in admission.get("execution_storyboard", {}).get("shots", [])
                       if row.get("shot_id") == shot]
    if len(execution_shots) != 1:
        raise ValueError("结果准入缺少唯一执行镜头")
    replay = partial_v2_replay(response, len(timestamps), shot_id=shot,
                               event_references=event_completion_references(execution_shots[0]))
    actual_policy = dict(compile_action_contract(execution_shots[0]).review_projection["performance_policy"])
    actual_policy.update(duration=float(duration), timing_observation="sample-indices-v2")
    creative_policy = {**actual_policy, "min_interaction_seconds": creative_allocation}
    all_unknown = []
    for row in replay:
        candidate = row["v2_candidate"]
        if candidate is not None:
            all_unknown.append({**row, "v2_candidate": {
                **candidate, "activity_samples": ["unknown"] * len(timestamps)}})
    return {
        "version": VERSION,
        "scope": "read-only-offline-observation",
        "sources": {
            "video": {"path": str(video), "sha256": video_digest},
            "evidence": {"path": str(evidence_path), "sha256": sha256(evidence_path)},
            "generation": {"path": str(generation), "sha256": sha256(generation)},
            "planning": {"path": str(planning), "sha256": sha256(planning)},
            "result_admission": {"path": str(admission_path), "sha256": sha256(admission_path)},
        },
        "video": {"decoded_frame_count": decoded, "retained_sample_frame_count": len(frames),
                  "fps": fps, "width": width, "height": height},
        "pixel_observations": observations,
        "semantic_activity_candidate": ["unknown"] * len(timestamps),
        "partial_event_replay": replay,
        "v2_measurements": {
            "actual_shot_contract_comparison": {
                "basis": "result_admission.execution_storyboard.shots[shot] compiled performance policy",
                "pixel_only_all_unknown_with_archived_causal_addresses": measure_v2(
                    all_unknown, timestamps, actual_policy),
                "archived_supported_points": measure_v2(replay, timestamps, actual_policy),
            },
            "creative_allocation_gap": {
                "basis": "compiled authored interaction beats; diagnostic only, not acceptance threshold",
                "planned_interaction_seconds": creative_allocation,
                "pixel_only_all_unknown_with_archived_causal_addresses": measure_v2(
                    all_unknown, timestamps, creative_policy),
                "archived_supported_points": measure_v2(replay, timestamps, creative_policy),
            },
        },
        "limitations": [
            "pixel motion proxies are observed measurements, not semantic active/inactive labels",
            "archived points are partial evidence and do not establish activity between samples",
            "invalid archived spans are reported and never repaired",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build_report(args.run_dir, args.shot)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = args.output.resolve()
        run_dir = args.run_dir.resolve()
        if output == run_dir or run_dir in output.parents:
            parser.error("输出不得写入原始 run 目录")
        output.write_text(serialized)
    else:
        print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
