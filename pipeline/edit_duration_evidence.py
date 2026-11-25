"""Bind the observed interaction time to the same clips and trims used for delivery."""
import math

from pipeline.delivery import _artifact, _matches, _path
from pipeline.semantic_review import SemanticReviewUnavailableError
from pipeline.structured_response import load_unique_json


def freeze_duration_evidence(workspace, requirement, clips, results, storyboard, transitions):
    path = _path(workspace, 'film_rhythm_review.json')
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('时长报告超出容量')
        report = load_unique_json(path.read_text())
        field = {'continuous': 'continuous_interaction_seconds',
                 'cumulative': 'interaction_seconds'}[requirement['mode']]
        lower, upper = report[field]
        if (report['status'] != 'passed' or report['duration_requirement'] != requirement
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in (lower, upper))
                or not 0 < requirement['seconds'] <= lower <= upper):
            raise ValueError('已观察时长下界未满足冻结要求')
        for row, clip, result, shot in zip(report['clips'], clips, results, storyboard['shots'], strict=True):
            if (row['shot_id'] != clip['shot_id'] or row['video_sha256'] != clip['artifact']['sha256']
                    or not result.accepted_contract_fingerprint
                    or row['accepted_contract_fingerprint'] != result.accepted_contract_fingerprint
                    or row['edit_duration'] != shot['duration']):
                raise ValueError('时长证据与实际剪辑片源、合同或截取范围不一致')
        # JSON serializes transitions as pairs of values, including zero-length hard cuts.
        if report['transitions'] != [list(t) for t in transitions]:
            raise ValueError('时长证据与实际剪辑转场不一致')
        return {'requirement': requirement, 'observed_seconds': [lower, upper],
                'record': path.name, 'artifact': _artifact(path)}
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SemanticReviewUnavailableError('缺少绑定当前剪辑的连续或累计时长证据') from exc


def verify_render_timeline(workspace, edit, durations, *, starts=None):
    proof = edit.get('duration_evidence')
    requirement = edit['storyboard']['production_plan']['interaction_duration_requirement']
    if (not proof or proof['requirement'] != requirement
            or not _matches(_path(workspace, proof['record']), proof['artifact'])):
        raise SemanticReviewUnavailableError('冻结的时长证据缺失或已变化')
    # A different normalized length moves later cuts. The original intervals
    # cannot certify that different edit. Allow only floating-point round-off.
    shots = edit['storyboard']['shots']
    ids = {s['shot_id'] for s in shots}
    if set(durations) != ids or starts is not None and set(starts) != ids:
        raise SemanticReviewUnavailableError('实际剪辑切点与时长证据不一致')
    offset = 0.
    for i, shot in enumerate(shots):
        sid = shot['shot_id']
        if (not math.isclose(durations[sid], shot['duration'], rel_tol=0, abs_tol=1e-6) or
                starts is not None and not math.isclose(starts[sid], offset, rel_tol=0, abs_tol=1e-6)):
            raise SemanticReviewUnavailableError('实际剪辑切点与时长证据不一致')
        offset += shot['duration']
        if i < len(edit['transitions']):
            offset -= edit['transitions'][i][1]
    return proof
