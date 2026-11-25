"""连续像素只提供重播反证，未命中不能证明语义推进。

在两个片段的完整选定区间内寻找连续匹配。
保守限定近似复制的动态序列，不将相同背景、静止保持或单帧相似当重播。
"""
import hashlib
import math
from pathlib import Path
import subprocess

import numpy as np

VERSION = 'dynamic-interval-reuse-v5'
FPS = 4


def compare_sequences(previous, current) -> dict:
    arrays = [np.asarray(a, dtype=np.float32) for a in (previous, current)]
    if any(a.ndim != 3 or a.shape[1:] != (36, 64) or len(a) > 120
           or not np.isfinite(a).all() or np.any((a < 0) | (a > 256)) for a in arrays):
        raise ValueError('重播测量采样无效')
    previous, current = arrays
    result = {'version': VERSION, 'status': 'inconclusive', 'sample_fps': FPS}
    # 需要至少四次独立空间变化，而不是让静态停留凑满固定两秒。
    # 4 FPS 下至少覆盖一秒运动；外观、运动方向与幅度均须匹配。
    runs = []
    for offset in range(5-len(current), len(previous)-4):
        p, c = max(0, offset), max(0, -offset)
        n = min(len(previous)-p, len(current)-c)
        close = np.mean(np.abs(previous[p:p+n]-current[c:c+n]), axis=(1, 2)) <= 5
        edges = np.flatnonzero(np.diff(np.r_[False, close, False]))
        runs.extend((c+i, p+i, j-i) for i,j in zip(edges[::2], edges[1::2]) if j-i >= 5)
    for current_start, start, count in sorted(runs):
        a, b = previous[start:start+count], current[current_start:current_start+count]
        da, db = np.diff(a, axis=0), np.diff(b, axis=0)
        energy = min(float(np.abs(da).mean()), float(np.abs(db).mean()))
        denominator = float(np.linalg.norm(da) * np.linalg.norm(db))
        correlation = float(np.sum(da*db)/denominator) if denominator else 0.
        # 去除整帧曝光变化；单次切换、闪烁、共同背景不能充当持续动作。
        spatial_a = da - da.mean(axis=(1,2), keepdims=True)
        spatial_b = db - db.mean(axis=(1,2), keepdims=True)
        norm = np.linalg.norm(spatial_a, axis=(1,2)) * np.linalg.norm(spatial_b, axis=(1,2))
        agreement = np.divide((spatial_a*spatial_b).sum(axis=(1,2)), norm,
                              out=np.zeros_like(norm), where=norm > 0)
        independent = (np.minimum(np.abs(spatial_a).mean(axis=(1,2)),
                                  np.abs(spatial_b).mean(axis=(1,2))) >= 2) & (agreement >= .9)
        if energy >= 2 and correlation >= .9 and np.count_nonzero(independent) >= 4:
            return {**result, 'status': 'replayed_interval' if current_start else 'replayed_prefix',
                    'previous_start_seconds': float(start/FPS),
                    'current_start_seconds': float(current_start/FPS), 'matched_seconds': float(count/FPS),
                    'matched_motion_transitions': int(np.count_nonzero(independent)),
                    'motion_correlation': round(correlation, 6), 'motion_energy': round(energy, 6)}
    return result


def measure_reuse(previous, current, previous_duration: float, current_duration: float) -> dict:
    frames, hashes = [], []
    for value, duration in ((previous, previous_duration), (current, current_duration)):
        path = Path(value)
        if (path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000_000
                or type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 30):
            raise ValueError('重播测量缺少有效有界原片')
        with path.open('rb') as stream:
            hashes.append(hashlib.file_digest(stream, 'sha256').hexdigest())
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-t', str(duration),
            '-vf', 'fps=4,scale=64:36,format=gray', '-frames:v', '120', '-f', 'rawvideo', '-'],
            capture_output=True, check=True, timeout=30).stdout
        if not raw or len(raw) % (36*64):
            raise ValueError('重播测量视频解码不完整')
        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36, 64))
    result = compare_sequences(*frames)
    if result['status'] == 'inconclusive' and min(map(len, frames)) >= 9:
        from tools.registered_reuse import registered_prefix
        detailed = []
        for value, duration in ((previous, previous_duration), (current, current_duration)):
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(value), '-t', str(duration),
                '-vf', 'fps=4,scale=320:180,format=gray', '-frames:v', '120', '-f', 'rawvideo', '-'],
                capture_output=True, check=True, timeout=30).stdout
            if not raw or len(raw) % (320*180):
                raise ValueError('重播配准采样不完整')
            detailed.append(np.frombuffer(raw, np.uint8).reshape(-1,180,320))
        result.update(registered_prefix(*detailed, FPS) or {})
    return {**result, 'previous_sha256': hashes[0], 'current_sha256': hashes[1],
            'previous_duration': previous_duration, 'current_duration': current_duration}
