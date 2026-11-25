"""固定身份用于独立比对，最近已接受观察用于生成；两种职责不相互覆盖。"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from pipeline.presentation_media import resolve_presentation, source_box
from pipeline.provider_materials import bind_derivation
from pipeline.readiness import GenerationReadinessError
from pipeline.run_state import RunWorkspace


class IdentityObservations:
    """仅由已接受镜头按顺序重建，不从目录中挑选未经审查的候选素材。"""

    def __init__(self, workspace: Path, *, has_submissions: bool = False):
        self.workspace = Path(workspace)
        policy = self.workspace / 'identity_reference_policy.json'
        if policy.exists():
            if policy.is_symlink() or policy.stat().st_size > 1024:
                raise GenerationReadinessError('人物参考策略文件无效，未更换参考')
            try:
                record = json.loads(policy.read_text(encoding='utf-8'))
            except (ValueError, OSError) as exc:
                raise GenerationReadinessError('人物参考策略不可读取，未更换参考') from exc
            if record not in ({'version': 'identity-observations-v1'}, {'version': 'canonical-v1'}):
                raise GenerationReadinessError('未知人物参考策略，未更换参考')
        else:
            historical = (has_submissions
                or any((self.workspace / 'shots').glob('*_generation.json'))
                or any((self.workspace / 'submission_requests').glob('*.json')))
            record = {'version': 'canonical-v1' if historical else 'identity-observations-v1'}
            RunWorkspace._atomic_write_json(policy, record)
        self.enabled = record['version'] == 'identity-observations-v1'
        self.latest: dict[str, tuple[str, str]] = {}
        self.owners: dict[str, str] = {}
        self.registered: dict[tuple, tuple[str, str]] = {}

    def references(self, anchors: dict[str, str], names: list[str]) -> list[str]:
        selected = []
        for name in names:
            if name not in anchors:
                continue
            observation = self.latest.get(name) if self.enabled else None
            path = Path(observation[0] if observation else anchors[name])
            if not path.is_file():
                raise GenerationReadinessError('已绑定的人物参考不可用，未丢弃参考或提交生成')
            if observation and hashlib.sha256(path.read_bytes()).hexdigest() != observation[1]:
                raise GenerationReadinessError('已接受的人物观察内容已变化，未提交生成')
            selected.append(str(path))
        return selected

    def bindings(self, anchors: dict[str, str], paths: list[str]) -> dict[str, str]:
        owners = dict(self.owners)
        for name, path in anchors.items():
            if path in owners and owners[path] != name:
                raise GenerationReadinessError('人物参考绑定冲突')
            owners[path] = name
        bound = {}
        for path in paths:
            if path in owners:
                name = owners[path]
                if name in bound and bound[name] != path:
                    raise GenerationReadinessError('同一人物存在多个生成身份输入')
                bound[name] = path
        return bound

    def register(self, *, shot_id: int, video_path: str, crop_boxes: dict,
                 shot: dict | None, anchors: dict[str, str], hashes: dict[str, str],
                 extract_frame, safe_filename) -> None:
        """调用方必须先完成接纳；旧运行只建立初始锚点，恢复重放同一审查记录。"""
        import cv2
        from pipeline.media_selection import resolve_media_window
        from tools.ffmpeg_ops import get_video_duration

        valid = {}
        for name, box in crop_boxes.items():
            if ((not self.enabled and name in anchors) or not isinstance(name, str)
                    or not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
                continue
            x1, y1, x2, y2 = box
            if (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
                    and x2 - x1 >= .1 and y2 - y1 >= .1):
                valid[name] = box
        if not valid:
            return
        midpoint_path = self.workspace / 'shots' / f'shot_{shot_id:03d}_identity_midpoint.jpg'
        try:
            presented = resolve_presentation(video_path, shot, self.workspace)
            window = resolve_media_window(shot, presented)
            timestamp = window['midpoint_seconds'] if window else get_video_duration(presented) * .5
            extract_frame(presented, str(midpoint_path), timestamp=timestamp)
            frame = cv2.imread(str(midpoint_path))
            if frame is None or frame.size == 0:
                return
            height, width = frame.shape[:2]
            with Path(video_path).open('rb') as handle:
                source_digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            for name, (x1, y1, x2, y2) in valid.items():
                key = (source_digest, name, timestamp, x1, y1, x2, y2)
                if self.enabled and key in self.registered:
                    self.latest[name] = self.registered[key]
                    continue
                left, top = max(0, min(width-1, round(x1*width))), max(0, min(height-1, round(y1*height)))
                right, bottom = max(left+1, min(width, round(x2*width))), max(top+1, min(height, round(y2*height)))
                crop = frame[top:bottom, left:right]
                if min(crop.shape[:2]) < 48:
                    continue
                directory = self.workspace / 'character_refs'
                filename = safe_filename(name)
                if name in anchors:
                    directory = directory / 'observations' / source_digest
                    location = json.dumps([timestamp, x1, y1, x2, y2], separators=(',', ':'))
                    filename += '_' + hashlib.sha256(location.encode()).hexdigest()[:16]
                directory.mkdir(parents=True, exist_ok=True)
                ref_path = directory / f'{filename}.jpg'
                temporary = ref_path.with_suffix('.tmp.jpg')
                try:
                    if not cv2.imwrite(str(temporary), crop):
                        continue
                    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
                    if digest in hashes and hashes[digest] != name:
                        continue
                    temporary.replace(ref_path)
                    bind_derivation(str(ref_path), video_path, kind='identity', timestamp=timestamp,
                        character=name, box=source_box(video_path, shot, self.workspace, [x1,y1,x2,y2]))
                finally:
                    temporary.unlink(missing_ok=True)
                # 保存媒体与来源均成功后才发布；不能让失败/不清晰的观察覆盖固定身份。
                anchors.setdefault(name, str(ref_path))
                hashes[digest] = name
                self.owners[str(ref_path)] = name
                if self.enabled:
                    self.latest[name] = (str(ref_path), digest)
                    self.registered[key] = (str(ref_path), digest)
        finally:
            midpoint_path.unlink(missing_ok=True)
