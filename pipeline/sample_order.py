"""采样只提供时间区间；顺序可证实、可证伪或未决，不补造亚帧时间。"""
from bisect import bisect_left


def sampled_causal_order(evidence: list[dict], policy: dict, samples: list[float]) -> dict:
    def bounds(t):
        i = bisect_left(samples, t)
        return [samples[max(0, i - 1)], samples[min(i, len(samples) - 1)]]

    relations = []

    def compare(label, left, right, strict):
        a, b = bounds(left), bounds(right)
        # 非严格依赖允许相邻动作共用交接边界；严格因果不能用同一帧证明。
        if not strict and left == right:
            status = 'passed'
        elif left < right and a[1] <= b[0]:
            status = 'passed'
        elif left > right and a[0] >= b[1]:
            status = 'failed'
        else:
            status = 'uncertain'
        relations.append({'relation': label, 'status': status,
                          'left_bounds': a, 'right_bounds': b})

    def compare_onset(label, left, right):
        """V2 unknown samples bound onset; they cannot prove a post-completion start."""
        a = bounds(left)
        if (not isinstance(right, list) or len(right) != 2
                or any(type(value) not in (int, float) for value in right)
                or right[0] > right[1]):
            raise ValueError('采样活动起点边界无效')
        status = 'passed' if a[1] <= right[0] else 'failed' if a[0] >= right[1] else 'uncertain'
        relations.append({'relation': label, 'status': status,
                          'left_bounds': a, 'right_bounds': right})

    def compare_onset_ranges(label, left, right):
        if any(not isinstance(value, list) or len(value) != 2 or value[0] > value[1]
               for value in (left, right)):
            raise ValueError('采样活动起点边界无效')
        status = 'passed' if left[1] <= right[0] else 'failed' if left[0] >= right[1] else 'uncertain'
        relations.append({'relation': label, 'status': status,
                          'left_bounds': left, 'right_bounds': right})

    prior = {}
    order = policy.get('event_order')
    if order is not None and (not isinstance(order, list) or len(order) != len(evidence)):
        raise ValueError('事件依赖合同格式无效')
    for index, event in enumerate(evidence):
        event_id = event.get('event_id')
        if type(event_id) is not int or event_id <= 0 or event_id in prior:
            raise ValueError('时间证据事件身份无效')
        compare(f'{event_id}:cause_before_response', event['observed_effect_seconds'],
                event['observed_reaction_seconds'], True)
        if order is not None:
            row = order[index]
            if (not isinstance(row, dict) or set(row) != {'event_id', 'after_ends', 'after_effects'}
                    or type(row['event_id']) is not int or row['event_id'] != event_id):
                raise ValueError('事件依赖与实际证据身份不一致')
            for field, earlier_key, later_key in (
                ('after_ends', 'observed_end_seconds', 'observed_start_seconds'),
                ('after_effects', 'observed_effect_seconds', 'observed_effect_seconds'),
            ):
                ids = row[field]
                if (not isinstance(ids, list) or any(type(i) is not int or i not in prior for i in ids)
                        or len(ids) != len(set(ids))):
                    raise ValueError('事件依赖必须指向已有事件，不能自引用、循环或重复')
                for previous in ids:
                    if field == 'after_ends' and 'sampled_onset_bounds' in event:
                        # A non-strict handoff may share one observed frame only when the new
                        # event first becomes explicitly active there and no unknown prefix exists.
                        if (event.get('sampled_active_prefix_known') is True
                                and event.get('sampled_first_active_seconds') == prior[previous][earlier_key]):
                            relations.append({'relation': f'{previous}->{event_id}:{field}', 'status': 'passed',
                                              'left_bounds': bounds(prior[previous][earlier_key]),
                                              'right_bounds': bounds(event['sampled_first_active_seconds'])})
                        else:
                            compare_onset(f'{previous}->{event_id}:{field}', prior[previous][earlier_key],
                                          event['sampled_onset_bounds'])
                    else:
                        compare(f'{previous}->{event_id}:{field}', prior[previous][earlier_key],
                                event[later_key], field == 'after_effects')
        elif prior:
            last = next(reversed(prior.values()))
            if 'sampled_onset_bounds' in last or 'sampled_onset_bounds' in event:
                if 'sampled_onset_bounds' not in last or 'sampled_onset_bounds' not in event:
                    relations.append({'relation': f'{last["event_id"]}->{event_id}:start_order',
                                      'status': 'uncertain'})
                else:
                    compare_onset_ranges(f'{last["event_id"]}->{event_id}:start_order',
                                         last['sampled_onset_bounds'], event['sampled_onset_bounds'])
            else:
                compare(f'{last["event_id"]}->{event_id}:start_order', last['observed_start_seconds'],
                        event['observed_start_seconds'], False)
            compare(f'{last["event_id"]}->{event_id}:effect_order', last['observed_effect_seconds'],
                    event['observed_effect_seconds'], True)
        prior[event_id] = event
    states = {r['status'] for r in relations}
    return {'status': 'failed' if 'failed' in states else 'uncertain' if 'uncertain' in states else 'passed',
            'relations': relations}
