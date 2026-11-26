"""Zero-cost local L1 visual pre-screen before remote VLM semantic review.

Inspired by VBench (motion smoothness / subject stability) and PySceneDetect (HSV histogram
cut detection): catches black screens, frozen/static renders, extreme blur, and unexpected
internal hard cuts locally with OpenCV + NumPy before spending VLM vision tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class PrescreenReport:
    passed: bool
    issues: list[str] = field(default_factory=list)
    metrics: dict[str, float | int] = field(default_factory=dict)


def prescreen_video(
    video_path: str | Path,
    *,
    sample_count: int = 16,
    max_black_ratio: float = 0.50,
    black_luma_threshold: float = 6.0,
    max_frozen_ratio: float = 0.85,
    max_internal_cuts: int = 1,
    cut_hist_threshold: float = 0.40,
    min_mean_sharpness: float = 4.0,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> PrescreenReport:
    """Run fast local L1 visual checks on *video_path* (respecting optional clip window)."""
    path = Path(video_path)
    if not path.is_file() or path.stat().st_size <= 0:
        return PrescreenReport(passed=False, issues=["视频文件不存在或为空"])

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return PrescreenReport(passed=False, issues=["OpenCV 无法打开视频文件"])

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total_frames <= 0:
            frames = []
            while len(frames) < sample_count:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        else:
            start_idx = 0
            end_idx = total_frames - 1
            if fps > 0:
                if start_seconds is not None and start_seconds > 0:
                    start_idx = min(end_idx, max(0, int(round(start_seconds * fps))))
                if end_seconds is not None and end_seconds > 0:
                    end_idx = max(start_idx, min(total_frames - 1, int(round(end_seconds * fps))))
            span_frames = max(1, end_idx - start_idx + 1)
            count = min(max(2, sample_count), span_frames)
            if span_frames == 1:
                indices = [start_idx]
            else:
                indices = sorted({
                    start_idx + int(round(i * (end_idx - start_idx) / (count - 1)))
                    for i in range(count)
                })
            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
    finally:
        cap.release()

    if len(frames) < 2:
        return PrescreenReport(passed=False, issues=["可解码视频帧不足 2 帧"])

    black_frames = 0
    frozen_pairs = 0
    internal_cuts = 0
    sharpness_scores: list[float] = []
    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    for frame in frames:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        if mean_luma < black_luma_threshold:
            black_frames += 1

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_scores.append(lap_var)

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        if prev_gray is not None and prev_hist is not None:
            mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
            if mad < 0.8:
                frozen_pairs += 1
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < cut_hist_threshold:
                internal_cuts += 1

        prev_gray = gray
        prev_hist = hist

    n = len(frames)
    black_ratio = black_frames / n
    frozen_ratio = frozen_pairs / max(1, n - 1)
    mean_sharpness = float(np.mean(sharpness_scores)) if sharpness_scores else 0.0

    issues: list[str] = []
    if black_ratio > max_black_ratio:
        issues.append(f"黑屏/极暗帧占比过高 ({black_ratio:.0%})")
    if frozen_ratio > max_frozen_ratio:
        issues.append(f"画面冻结/静止帧占比过高 ({frozen_ratio:.0%})")
    if internal_cuts > max_internal_cuts:
        issues.append(f"单镜头内检测到 {internal_cuts} 次异常硬切跳变")
    if mean_sharpness < min_mean_sharpness:
        issues.append(f"画面极度模糊 (清晰度 {mean_sharpness:.1f} < {min_mean_sharpness:.1f})")

    metrics: dict[str, float | int] = {
        "sampled_frames": n,
        "black_ratio": round(black_ratio, 3),
        "frozen_ratio": round(frozen_ratio, 3),
        "internal_cuts": internal_cuts,
        "mean_sharpness": round(mean_sharpness, 2),
    }
    if start_seconds is not None:
        metrics["window_start"] = round(float(start_seconds), 3)
    if end_seconds is not None:
        metrics["window_end"] = round(float(end_seconds), 3)
    return PrescreenReport(
        passed=not issues,
        issues=issues,
        metrics=metrics,
    )
