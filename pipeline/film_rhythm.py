"""Whole-film rhythm budgeting and evidence admission; never submits or repairs takes."""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left
from pathlib import Path


def planned_interaction_seconds(shots: list[dict]) -> float:
    from pipeline.action_timing import action_timing_issues
    total = 0.
    for shot in shots:
        if action_timing_issues(shot):
            raise ValueError('全片节奏需要有效的逐镜动作时间轴')
        end = 0.
        for beat in shot.get('action_beats', []):
            if beat.get('activity') == 'interaction':
                total += max(0., beat['end_seconds'] - max(end, beat['start_seconds']))
                end = max(end, beat['end_seconds'])
    return total


def _planned_interaction_intervals(shots: list[dict],
                                   transitions: list[tuple[str, float]] | None = None
                                   ) -> list[tuple[float, float]]:
    from pipeline.action_timing import action_timing_issues
    intervals, offset = [], 0.
    transitions = transitions or [('cut', 0.)] * max(0, len(shots) - 1)
    for index, shot in enumerate(shots):
        if action_timing_issues(shot):
            raise ValueError('全片节奏需要有效的逐镜动作时间轴')
        leading = transitions[index - 1][1] if index else 0.
        trailing = transitions[index][1] if index < len(transitions) else 0.
        for beat in shot.get('action_beats', []):
            if beat.get('activity') == 'interaction':
                left = offset + max(leading, beat['start_seconds'])
                right = offset + min(shot['duration'] - trailing,
                                     beat['end_seconds'])
                if right > left:
                    intervals.append((left, right))
        offset += shot['duration'] - trailing
    return intervals


def _interval_total(intervals: list[tuple[float, float]]) -> float:
    total, end = 0., 0.
    for left, right in sorted(intervals):
        if right <= left:
            continue
        total += max(0., right - max(left, end))
        end = max(end, right)
    return total


def _merged_intervals(intervals):
    merged = []
    for left, right in sorted(intervals):
        if right <= left:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def _longest_run(intervals: list[tuple[float, float]]) -> float:
    return max((b - a for a, b in _merged_intervals(intervals)), default=0.)


def _continuous_bounds(events, policy, timestamps, duration, offset, retained):
    """Map adjacent event observations onto the presentation timeline."""
    from pipeline.sampled_timing import OBSERVATION_V2, resolve_samples
    from pipeline.media_selection import duration_evidence_samples
    if (policy.get('timing_observation') != OBSERVATION_V2 or duration < retained
            or tuple(timestamps) != duration_evidence_samples(retained)):
        raise ValueError('明确的时长验收需要覆盖剪辑首尾的完整逐样本观察')
    def edit_time(t):
        return offset + (retained if t == timestamps[-1] else t)
    lower, upper = [], []
    for raw in events:
        item = resolve_samples(raw, timestamps, observation=OBSERVATION_V2)
        for span in item['active_intervals']:
            if span['start_seconds'] < span['end_seconds']:
                lower.append((edit_time(span['start_seconds']), edit_time(span['end_seconds'])))
        end_index = raw['sampled_timing']['end_sample'] - 1
        for span in item['possible_active_intervals']:
            first = bisect_left(timestamps, span['start_seconds'])
            last = bisect_left(timestamps, span['end_seconds'])
            # A known inactive frame separates two possible runs. Open at that
            # frame so even a single observed break cannot join their lengths.
            left = math.nextafter(edit_time(timestamps[first-1]), math.inf) if first else offset
            right = (math.nextafter(edit_time(timestamps[last+1]), -math.inf)
                     if last < end_index else edit_time(timestamps[last]))
            upper.append((left, right))
    return lower, upper


def planning_rhythm_context(plan: dict, completed_shots: list[dict]) -> dict | None:
    from pipeline.action_timing import passive_floor_ms

    minimum = plan.get('min_interaction_seconds')
    if minimum is None:
        return None
    completed = planned_interaction_seconds(completed_shots)
    remaining = plan['slots'][len(completed_shots):]
    capacity = sum(s['duration'] - s.get('result_hold_seconds', 0) for s in remaining)
    required = max(0., minimum - completed)
    prior_capacity = sum(slot['duration'] - passive_floor_ms(
        [b['activity'] for b in shot['action_beats']], slot.get('result_hold_seconds', 0)) / 1000
        for shot, slot in zip(completed_shots, plan['slots']))
    if minimum > prior_capacity + capacity + 1e-6:
        raise ValueError('剩余镜头无法满足全片交互预算；停止创作，未提交视频')
    requirement = plan.get('interaction_duration_requirement') or {}
    return {'minimum_total_interaction_seconds': minimum,
            'interaction_duration_mode': requirement.get('mode', 'cumulative'),
            'completed_planned_interaction_seconds': round(completed, 3),
            'remaining_required_interaction_seconds': round(required, 3),
            'remaining_available_seconds': round(capacity, 3),
            'prior_reallocatable_seconds': round(max(0., prior_capacity - completed), 3)}


def planned_film_timing_issues(storyboard: dict) -> list[str]:
    from pipeline.performance import performance_projection
    plan = storyboard.get('production_plan') or {}
    if plan.get('min_interaction_seconds') is None:
        return []
    try:
        if any(performance_projection(shot).get('version') != 'performance-v2-outcomes'
               for shot in storyboard.get('shots', [])):
            return ['全片节奏验收需要每个镜头完整的独立结果合同；不能等生成后才发现证据不兼容']
        shots = storyboard.get('shots', [])
        requirement = plan.get('interaction_duration_requirement') or {}
        transitions = []
        if requirement:
            from pipeline.local_edit import edit_timeline
            transitions = edit_timeline(storyboard)[0]
            planned_intervals = _planned_interaction_intervals(shots, transitions)
            planned = _interval_total(planned_intervals)
        else:
            planned = planned_interaction_seconds(shots)
    except (KeyError, TypeError, ValueError):
        return ['全片节奏缺少有效动作时间轴']
    if planned + 1e-6 < plan['min_interaction_seconds']:
        return [f"全片交互时长 {planned:g} 秒不足 {plan['min_interaction_seconds']:g} 秒；不能以运镜或停顿补足"]
    if requirement.get('mode') == 'continuous':
        try:
            longest = _longest_run(planned_intervals)
        except (KeyError, TypeError, ValueError):
            return ['连续交互时长缺少有效动作时间轴']
        if longest + 1e-6 < requirement['seconds']:
            return [f"最长连续交互 {longest:g} 秒不足 {requirement['seconds']:g} 秒；不能累计分散动作"]
    return []


def ensure_observed_film_rhythm(storyboard: dict, results: list, workspace: Path,
                                *, review_mode: str = 'strict') -> list[str] | None:
    """Recompute from original accepted observations, not saved aggregate scores.

    Evidence is bound to media bytes and the actual accepted contract (which can
    include an observed-state continuation). No duplicate ledger or fresh review.
    """
    from pipeline.causality import CompiledActionContract
    from pipeline.performance import measured_performance
    from pipeline.run_state import RunWorkspace
    from pipeline.semantic_review import SemanticReviewUnavailableError, SemanticReview
    from pipeline.review_policy import decide_review, WARNING_POLICY

    if review_mode not in {'strict', 'normal'}:
        raise ValueError('无效审查模式')

    minimum = (storyboard.get('production_plan') or {}).get('min_interaction_seconds')
    requirement = (storyboard.get('production_plan') or {}).get('interaction_duration_requirement')
    if minimum is None and requirement is None:
        return
    workspace = Path(workspace).resolve()
    report = {'version': 'film-rhythm-v1', 'minimum_interaction_seconds': minimum,
              **({'duration_requirement': requirement} if requirement else {}),
              'status': 'unavailable', 'clips': []}
    try:
        ids = [r.shot_id for r in results]
        if ids != [s['shot_id'] for s in storyboard['shots']]:
            raise ValueError('全片节奏缺少完整有序镜头')
        from pipeline.local_edit import edit_timeline
        transitions = edit_timeline(storyboard)[0] if requirement else []
        low, high, continuous_low, continuous_high, timeline, offset = 0., 0., [], [], [], 0.
        seen_media = set()
        for shot, result in zip(storyboard['shots'], results):
            tolerated = review_mode == 'normal' and result.acceptance_policy == WARNING_POLICY
            if (result.status != 'success' or not result.local_path
                    or (result.semantic_accepted is not True and not tolerated)):
                raise ValueError('全片节奏只能使用已接受原片')
            from pipeline.presentation_media import resolve_presentation
            video = Path(resolve_presentation(result.local_path, shot, workspace)).resolve()
            if not video.is_relative_to(workspace):
                raise ValueError('原片不在当前工作区')
            with video.open('rb') as handle:
                digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            if digest in seen_media:
                raise ValueError('同一原片不能重复充当多个已生成镜头')
            seen_media.add(digest)
            cache = workspace / 'semantic_reviews' / f'{digest}.json'
            if cache.is_symlink() or cache.stat().st_size > 4 * 1024 * 1024:
                raise ValueError('节奏证据文件无效')
            saved = json.loads(cache.read_text())
            contract = CompiledActionContract(**saved['action_contract'])
            if (saved['video_hash'] != digest
                    or (saved['review']['accepted'] is not True and not tolerated)
                    or not result.accepted_contract_fingerprint
                    or contract.fingerprint() != result.accepted_contract_fingerprint):
                raise ValueError('节奏证据与已接受的原片或合同不一致')
            if review_mode == 'normal' and not decide_review(SemanticReview.from_dict(saved['review']), 'normal').allowed:
                raise ValueError('整片包含不能由正常模式容忍的审查问题')
            events = saved['action_event_evidence']
            if contract.event_evidence_issues(events):
                raise ValueError('节奏证据中的动作未通过逐事件检查')
            policy = contract.review_projection['performance_policy']
            if policy['version'] != 'performance-v2-outcomes':
                raise ValueError('缺少可比较的连续交互时间证据')
            measurement = measured_performance(events, {**policy, 'duration': saved['media_duration']},
                                               saved['sample_timestamps'], edit_duration=shot['duration'])
            if measurement['status'] != 'passed' and policy.get('time_basis') != 'sample-bounds-v1':
                raise ValueError('剪辑范围内的动作或结果停留时间不能确认通过')
            a, b = measurement['interaction_seconds']
            low += a
            high += b
            retained = shot['duration']
            transition = transitions[len(timeline)] if len(timeline) < len(transitions) else ('cut', 0.)
            if requirement:
                runs_low, runs_high = _continuous_bounds(events, policy, saved['sample_timestamps'],
                                                          saved['media_duration'], offset, retained)
                # Source observations cannot establish visibility in a blend.
                # Keep the overlap once in the possible union, out of confirmed time.
                first = offset + (transitions[len(timeline)-1][1] if timeline else 0.)
                last = offset + retained - transition[1]
                continuous_low.extend((max(a, first), min(b, last)) for a, b in runs_low)
                continuous_high.extend(runs_high)
            timeline.append({'shot_id': result.shot_id, 'start_seconds': offset,
                             'duration': retained, 'transition': transition[0], 'overlap_seconds': transition[1]})
            offset += retained - transition[1]
            report['clips'].append({'shot_id': result.shot_id, 'video_sha256': digest,
                                    'accepted_contract_fingerprint': result.accepted_contract_fingerprint,
                                    'edit_duration': shot['duration'],
                                    **({'measurement': measurement}
                                       if policy.get('time_basis') == 'sample-bounds-v1' else {}),
                                    'interaction_seconds': [a, b]})
        states = {clip['measurement']['status'] for clip in report['clips'] if 'measurement' in clip}
        limits = []
        if requirement:
            confirmed, possible = map(_merged_intervals, (continuous_low, continuous_high))
            low, high = (sum(b - a for a, b in intervals) for intervals in (confirmed, possible))
            run_low, run_high = (_longest_run(runs) for runs in (confirmed, possible))
            report.update(version='film-rhythm-v2-edit', edit_timeline=timeline, transitions=transitions,
                          confirmed_intervals=confirmed, possible_intervals=possible,
                          continuous_interaction_seconds=[run_low, run_high])
            if requirement['mode'] == 'continuous':
                limits.append((run_low, run_high, requirement['seconds']))
            else:
                limits.append((low, high, requirement['seconds']))
        if minimum is not None:
            limits.append((low, high, minimum))
        report.update(interaction_seconds=[low, high],
                      status=('failed' if 'failed' in states or any(hi < threshold for _, hi, threshold in limits)
                              else 'uncertain' if 'uncertain' in states or any(lo < threshold for lo, _, threshold in limits)
                              else 'passed'))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        report['reason'] = '已接受素材缺少可核对的全片时间证据'
        RunWorkspace._atomic_write_json(workspace / 'film_rhythm_review.json', report)
        raise SemanticReviewUnavailableError('全片时间证据缺失或不一致；保留已生成素材，不自动重拍') from exc
    if review_mode == 'normal':
        reversed_order = any(c.get('measurement', {}).get('causal_order', {}).get('status') == 'failed'
                             for c in report['clips'])
        strict_duration = bool(requirement)
        warnings = (['整片交互时长、结果停留或采样时序未达到严格标准，正常模式保留问题完成交付']
                    if report['status'] != 'passed' and not reversed_order and not strict_duration else [])
        report.update(review_mode='normal', delivery_allowed=not reversed_order and (
            not strict_duration or report['status'] == 'passed'), warnings=warnings)
        RunWorkspace._atomic_write_json(workspace / 'film_rhythm_review.json', report)
        if not reversed_order and not strict_duration:
            return warnings
    else:
        RunWorkspace._atomic_write_json(workspace / 'film_rhythm_review.json', report)
    if report['status'] == 'uncertain':
        raise SemanticReviewUnavailableError('全片时间证据语义不确定：采样无法确认时序或节奏阈值；保留原片，停止导出，不自动重拍')
    if report['status'] == 'failed':
        raise RuntimeError('整片的因果时序、实际交互时长或结果保持不足；保留原片，停止导出，不自动重拍')
