"""采样地址不是动作时长；在边界验证来源，再投影到共用计时器。

索引从 1 开始，run 的两端均是包含的观察帧。同一索引表示单点证据，
不能被补成正时长。旧秒数记录只读解释，不改写原始响应。
"""
from dataclasses import dataclass


SAMPLE_FIELDS = ('start_sample', 'effect_sample', 'reaction_sample', 'end_sample')
V2_CAUSAL_FIELDS = ('effect_sample', 'reaction_sample', 'end_sample')
SECOND_FIELDS = ('observed_start_seconds', 'observed_effect_seconds',
                 'observed_reaction_seconds', 'observed_end_seconds')
ACTIVITY_STATUSES = ('active', 'inactive', 'unknown')
INSTRUCTION = (
    ' Return sampled_timing using 1-based current sample indices, never seconds or planned times. '
    'end_sample is the first supplied frame '
    'where the response is already complete, excluding the subsequent held pose. '
    'effect_sample and reaction_sample locate the observed '
    'cause and response and may share a frame when temporally unresolved. '
    'active_sample_runs lists separate uninterrupted observed interactions with inclusive '
    'first_sample/last_sample. Equal endpoints are one observation, not a duration. '
    'Split at preparation, entrances, waits, resets, held poses and camera-only movement. '
    'Use an empty run list when no active interaction is observed. '
    'The program computes temporal bounds from the actual supplied frames; do not invent delays. '
)
OBSERVATION_V1 = 'sample-indices-v1'
OBSERVATION_V2 = 'sample-indices-v2'
V2_INSTRUCTION = (
    ' Return sampled_timing using 1-based current sample indices, never seconds or planned times. '
    'end_sample is the first supplied frame '
    'where the response is already complete, excluding the subsequent held pose. '
    'effect_sample and reaction_sample locate the observed cause and response and may share a frame '
    'when temporally unresolved. activity_samples must contain one ordered entry for every supplied '
    'sample, with status active, inactive or unknown. Mark active only when that exact sample visibly '
    'shows this event’s contracted participants performing this event’s external interaction; other visible '
    'activity never counts for this event. Mark inactive for observed preparation, entrances, waits, resets, held '
    'poses and camera-only movement; mark unknown when the sample cannot support either claim. '
    'The program alone joins adjacent active samples; never infer uninterrupted runs. '
    'The program computes temporal bounds from the actual supplied frames; do not invent delays. '
)


def timing_schema(sample_count: int | None = None, *, observation: str = OBSERVATION_V1) -> dict:
    if sample_count is not None and (type(sample_count) is not int or sample_count < 2):
        raise ValueError('时间观察必须绑定至少两个实际采样帧')
    address = {'type': 'integer', 'minimum': 1,
               **({'maximum': sample_count, 'enum': list(range(1, sample_count + 1))}
                  if sample_count is not None else {})}
    properties = {k: dict(address) for k in (SAMPLE_FIELDS if observation == OBSERVATION_V1 else V2_CAUSAL_FIELDS)}
    if observation == OBSERVATION_V1:
        properties['active_sample_runs'] = {'type': 'array', 'maxItems': sample_count or 64,
            'items': {'type': 'object', 'properties': {
                'first_sample': dict(address), 'last_sample': dict(address)},
                'required': ['first_sample', 'last_sample'], 'additionalProperties': False}}
    elif observation == OBSERVATION_V2:
        properties['activity_samples'] = {'type': 'array',
            **({'minItems': sample_count, 'maxItems': sample_count}
               if sample_count is not None else {'maxItems': 64}),
            'items': {'type': 'string', 'enum': list(ACTIVITY_STATUSES)}}
    else:
        raise ValueError('未知的采样观察协议')
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


def timing_shape_issues(item: dict, sample_count: int | None = None, *,
                        observation: str = OBSERVATION_V1) -> list[str]:
    value = item.get('sampled_timing')
    if any(k in item for k in (*SECOND_FIELDS, 'active_intervals')):
        return ['采样观察不能混用秒数或持续区间']
    if observation not in (OBSERVATION_V1, OBSERVATION_V2):
        return ['未知的采样观察协议']
    fields = SAMPLE_FIELDS if observation == OBSERVATION_V1 else V2_CAUSAL_FIELDS
    activity_field = 'active_sample_runs' if observation == OBSERVATION_V1 else 'activity_samples'
    if not isinstance(value, dict) or set(value) != {*fields, activity_field}:
        return ['时间观察必须完整引用采样帧']
    def address(i):
        return type(i) is int and i >= 1 and (sample_count is None or i <= sample_count)
    if not all(address(value[k]) for k in fields):
        return ['时间观察采样地址越界或类型无效']
    start = value['start_sample'] if observation == OBSERVATION_V1 else 1
    effect, reaction, end = (value[k] for k in V2_CAUSAL_FIELDS)
    if not start <= min(effect, reaction) <= max(effect, reaction) <= end:
        return ['时间观察的作用或反应超出事件范围']
    if observation == OBSERVATION_V1:
        runs = value['active_sample_runs']
        if not isinstance(runs, list) or len(runs) > (sample_count or 64):
            return ['时间观察活动采样范围列表无效']
        previous = start - 1
        for run in runs:
            if (not isinstance(run, dict) or set(run) != {'first_sample', 'last_sample'}
                    or not all(address(i) for i in run.values())
                    or not start <= run['first_sample'] <= run['last_sample'] <= end
                    or run['first_sample'] <= previous):
                return ['时间观察活动采样范围乱序、重复或越出事件']
            previous = run['last_sample']
    else:
        observations = value['activity_samples']
        if (not isinstance(observations, list) or len(observations) > (sample_count or 64)
                or (sample_count is not None and len(observations) != sample_count)):
            return ['时间观察活动采样状态列表无效']
        if any(status not in ACTIVITY_STATUSES for status in observations):
            return ['时间观察活动采样状态必须逐帧完整且有效']
        if any(status == 'active' for status in observations[end:]):
            return ['时间观察活动采样在事件完成后仍声明为活动']
    return []


def resolve_samples(item: dict, timestamps: list | tuple, *, observation: str = OBSERVATION_V1) -> dict:
    issues = timing_shape_issues(item, len(timestamps), observation=observation)
    if issues:
        raise ValueError('；'.join(issues))
    value = item['sampled_timing']
    if observation == OBSERVATION_V1:
        runs = possible_runs = value['active_sample_runs']
        observed = {key: timestamps[value[source] - 1]
                    for key, source in zip(SECOND_FIELDS, SAMPLE_FIELDS)}
    else:
        statuses = value['activity_samples']
        runs = _status_runs(statuses, lambda status: status == 'active')
        relevant_statuses = statuses[:value['end_sample']]
        possible_runs = _status_runs(relevant_statuses, lambda status: status != 'inactive')
        # Unknown can widen an activity bound but is not an observed event start.
        explicit_first_active = next((index for index, status in enumerate(relevant_statuses, start=1)
                                      if status == 'active'), None)
        first_active = explicit_first_active or value['effect_sample']
        # A causal marker can precede a later readable active sample without contradiction.
        first_supported = min(value['effect_sample'], first_active)
        first_noninactive = next((index for index, status in enumerate(relevant_statuses, start=1)
                                  if status != 'inactive'), value['effect_sample'])
        earliest_address = min(first_noninactive, value['effect_sample'], value['reaction_sample'])
        onset_lower = 0. if earliest_address == 1 else timestamps[earliest_address - 2]
        onset_upper = timestamps[min(first_active, value['effect_sample'], value['reaction_sample']) - 1]
        observed = {
            'observed_start_seconds': timestamps[first_supported - 1],
            'observed_effect_seconds': timestamps[value['effect_sample'] - 1],
            'observed_reaction_seconds': timestamps[value['reaction_sample'] - 1],
            'observed_end_seconds': timestamps[value['end_sample'] - 1],
        }
    def interval(run):
        first, last = ((run['first_sample'], run['last_sample']) if isinstance(run, dict) else run)
        return {'start_seconds': timestamps[first - 1], 'end_seconds': timestamps[last - 1]}
    return {**item, **observed, 'active_intervals': [interval(run) for run in runs],
            'possible_active_intervals': [interval(run) for run in possible_runs],
            **({'sampled_onset_bounds': [onset_lower, onset_upper]}
               if observation == OBSERVATION_V2 else {}),
            **({'sampled_first_active_seconds': timestamps[explicit_first_active - 1],
                'sampled_active_prefix_known': all(status == 'inactive'
                                                   for status in statuses[:explicit_first_active - 1])}
               if observation == OBSERVATION_V2 and explicit_first_active is not None else {})}


def _status_runs(statuses: list[str], includes) -> list[tuple[int, int]]:
    """Unknown and inactive samples break support; only adjacent observations may merge."""
    runs: list[tuple[int, int]] = []
    first = last = None
    for sample, status in enumerate(statuses, start=1):
        if includes(status):
            if first is None:
                first = sample
            last = sample
        elif first is not None:
            runs.append((first, last))
            first = last = None
    if first is not None:
        runs.append((first, last))
    return runs


@dataclass(frozen=True)
class ActivityObservation:
    first: float
    last: float
    is_point: bool


def activity_observations(item: dict, *, sample_based: bool, timestamps: list | tuple) -> list[ActivityObservation]:
    """旧 sample-bounds 允许点见证；精确持续区间仍必须有正长度。"""
    result = []
    previous = item['observed_start_seconds']
    for span in item['active_intervals']:
        first, last = span['start_seconds'], span['end_seconds']
        point = first == last
        if (not previous <= first <= last <= item['observed_end_seconds']
                or (point and (not sample_based or first not in timestamps))
                or (result and first == previous and (point or result[-1].is_point))):
            raise ValueError('时间证据交互区间乱序、重叠或越出事件；单点必须有采样来源')
        result.append(ActivityObservation(first, last, point))
        previous = last
    return result
