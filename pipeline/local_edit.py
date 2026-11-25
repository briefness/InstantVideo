"""按冻结的片源和实际产物恢复本地剪辑，执行期间由工作区锁串行保护。"""
import shutil
from pathlib import Path

from pipeline.delivery import _artifact, _context, _digest, _matches, _path
from pipeline.presentation_media import resolve_presentation
from pipeline.production_shape import duration_bounds
from pipeline.structured_response import load_unique_json
from tools import ffmpeg_ops


def edit_timeline(storyboard):
    shots = storyboard['shots']
    total = sum(shot['duration'] for shot in shots)
    plan = storyboard.get('production_plan') or {}
    intent = plan.get('director_intent') or {}
    target = intent.get('requested_duration_seconds') or plan.get('target_duration') or total
    lower, upper = (duration_bounds(target, intent) if intent.get('duration_mode') == 'approximate'
                    else (target, target))
    if not lower <= total <= upper:
        raise ValueError('冻结镜头时长之和不在请求的交付时长范围内')
    remaining = total - lower
    transitions = []
    for kind, seconds in ffmpeg_ops.infer_transitions(shots):
        # 已验收片段没有额外转场余量时，使用硬切保留完整表演和播放时长。
        if storyboard.get('content_focus') == 'action' or seconds > remaining + 1e-8:
            kind, seconds = 'cut', 0.
        transitions.append((kind, seconds))
        remaining -= seconds
    return transitions, total - sum(seconds for _, seconds in transitions)


def freeze_edit(workspace, storyboard, results, warnings=()):
    if workspace.manifest.edit_fingerprint:
        raise ValueError('本地剪辑输入已冻结，请恢复原剪辑')
    order = [shot['shot_id'] for shot in storyboard['shots']]
    if [r.shot_id for r in results] != order or any(r.status != 'success' for r in results):
        raise ValueError('剪辑需要按冻结顺序提供全部成功镜头')
    mode = workspace.options.delivery_mode
    warnings = list(warnings)
    if mode != 'preview':
        from pipeline.film_rhythm import ensure_observed_film_rhythm
        warnings.extend(ensure_observed_film_rhythm(storyboard, results, workspace.path,
                        **({'review_mode': 'normal'} if mode == 'normal' else {})) or [])
    clips = []
    for shot, result in zip(storyboard['shots'], results, strict=True):
        source = Path(result.local_path)
        if not source.is_absolute():
            source = _path(workspace, str(source))
        if source.is_relative_to(workspace.path):
            source = _path(workspace, str(source.relative_to(workspace.path)))
        media = Path(resolve_presentation(str(source), shot, workspace.path))
        if not media.is_relative_to(workspace.path):
            # 兼容提供本地绝对片源的调用方；恢复只允许读取工作区内的副本。
            local = _path(workspace, f'edit_inputs/shot_{result.shot_id:03d}.mp4')
            local.parent.mkdir(exist_ok=True)
            shutil.copyfile(media, local)
            media = local
        relative = str(media.relative_to(workspace.path))
        clips.append({'shot_id': result.shot_id, 'path': relative, 'artifact': _artifact(_path(workspace, relative)),
                      'acceptance_policy': result.acceptance_policy, 'semantic_accepted': result.semantic_accepted,
                      'warnings': result.review_warnings})
    transitions, duration = edit_timeline(storyboard)
    record = {'context': _context(workspace), 'storyboard': storyboard, 'clips': clips,
              'warnings': warnings, 'transitions': transitions, 'duration': duration}
    requirement = (storyboard.get('production_plan') or {}).get('interaction_duration_requirement')
    if requirement and mode != 'preview':
        from pipeline.edit_duration_evidence import freeze_duration_evidence
        record['duration_evidence'] = freeze_duration_evidence(
            workspace, requirement, clips, results, storyboard, transitions)
    workspace._atomic_write_json(_path(workspace, 'edit_inputs.json'), record)
    workspace.bind_edit(_digest(record))


def load_edit(workspace):
    record = load_unique_json(_path(workspace, 'edit_inputs.json').read_text())
    if _digest(record) != workspace.manifest.edit_fingerprint or record['context'] != _context(workspace):
        raise ValueError('冻结剪辑记录与原运行不一致，已保留素材')
    return record


class EditSteps:
    def __init__(self, workspace):
        self.workspace = workspace

    def media(self, name, inputs, render):
        path = _path(self.workspace, name)
        path.parent.mkdir(exist_ok=True)
        key = _digest(inputs)
        saved = (self.workspace.manifest.edit_progress or {}).get(name, {})
        if saved.get('key') == key and _matches(path, saved['artifact']):
            return str(path), saved['artifact']
        render(str(path))
        artifact = _artifact(path)
        self.workspace.record_edit_step(name, {'key': key, 'artifact': artifact})
        return str(path), artifact
