"""Explicit synthetic witness annotations for offline service fixtures, never real footage."""
from copy import deepcopy
import json
import re


def annotated_assembly_response(task, boards):
    from test_full_production_flow import completion
    assert all(boards[i].startswith(b'\xff\xd8') for i in task['shots'])
    return completion({'verdict':'fulfilled', 'finding':'Synthetic transport annotation.',
                       'evidence':[f'{i}:{frame}' for i in task['shots'] for frame in (1,9)]})


def annotated_support_response(request):
    """明确的离线支持标注，只测试协议与编排，不评价任何原片。"""
    payload = json.loads(request['messages'][-1]['content'])
    assert payload['protocol'] in {'observation-support-v4-evidence-context', 'observation-support-v5-visual-evidence'}
    if payload['protocol'] == 'observation-support-v5-visual-evidence':
        assert any(s['scope'] == 'current_clip' for s in payload['visual_evidence']['sources'])
        assert any(p.get('type') == 'image_url' for m in request['messages']
                   if isinstance(m['content'], list) for p in m['content'])
    if payload.get('evidence_policy') == 'grounded-requirements-v2':
        assert 'observed_context' not in payload
        current = next(s for s in payload['visual_evidence']['sources'] if s['scope']=='current_clip')
        refs = [f'current_clip:{current["frames"][0]["index"]}', f'current_clip:{current["frames"][-1]["index"]}']
        previous = next((s for s in payload['visual_evidence']['sources'] if s['scope'].startswith('previous_')), None)
        decisions = {key:{'requirement':'fulfilled', 'issue':'none',
            'finding':'Offline annotation: completed.',
            'evidence':([f'{previous["scope"]}:{previous["frames"][-1]["index"]}'] + refs
                        if previous and case['requirement_context'].get('evidence_scopes') else refs)}
            for key,case in payload['cases'].items()}
        for key,case in payload['cases'].items():
            subjects = case['requirement_context'].get('cut_subjects')
            if subjects:
                decisions[key]['cut_states'] = {name:{'sites':['test work area'],'previous':1,
                    'opening':1,'passage':'gap'} for name in subjects}
                for name in case['requirement_context'].get('level_references',{}):
                    decisions[key]['cut_states'][name].update(previous_level='level',opening_level='level')
        from pipeline.support_witness import selection_contract
        selection, packed, _, _ = selection_contract(payload)
        if packed:
            for row in decisions.values():
                selected = set(row['evidence'])
                row['evidence'] = {
                    group: ''.join(letter for letter, ref in zip('ABCDEFGH', members) if ref in selected) or '-'
                    for group, members in selection.groups.items()}
        return {'decisions':decisions}
    assert 'observed_context' in payload
    if payload.get('evidence_policy') == 'witness-decisions-v1':
        return {'decisions': {key:{'observation':'verified','requirement':'fulfilled','issue':'none',
            'evidence':[f'current_clip:{i}' for i in case['sample_indices'][:8]]}
            for key,case in payload['cases'].items()}}
    return {'decisions': {key: 'supported' for key in payload['cases']}}


def annotated_observation_response(value, request):
    schema = request['response_format']['json_schema']['schema']
    if 'decisions' in schema['properties']:
        return annotated_support_response(request)
    value = annotated_sample_timing(value, request)
    if 'observations' not in schema['properties']:
        return value
    contract = json.JSONDecoder().raw_decode(request['messages'][-1]['content'][0]['text'].split('Shot contract:\n')[1])[0]
    criteria = contract['completion_contract']['criteria']
    requested = schema['properties']['observations']['properties']
    count = (next(iter(requested.values()))['properties']['sample_indices']['items']['maximum']
             if requested else schema['properties']['terminal_observation']['properties']['sample_index']['const'])
    result = {k: deepcopy(v) for k, v in value.items() if k in schema['properties']}
    for event in result.get('action_event_evidence', []):
        event.pop('result_visible', None)
    result['observations'] = {k: {'status': 'satisfied',
        'observation': 'Offline synthetic annotation: action completed with its functional response.',
        'sample_indices': [1, count]} for k in requested}
    for event in value.get('action_event_evidence', []):
        if event.get('result_visible') is False:
            key = f"beat:{event['event_id']}/completion"
            affected = criteria[key].get('supports', key)
            for target in affected if isinstance(affected, list) else [affected]:
                result['observations'][target].update(status='violated',
                    observation='Offline synthetic annotation: the intended function did not complete.')
    last = max((k for k in requested if criteria[k]['kind'] == 'completion'),
               key=lambda k: criteria[k]['beat_id'], default=next(iter(requested), None))
    state = value['observed_end_state']
    if last and result['observations'][last]['status'] == 'satisfied':
        result['observations'][last]['observation'] = '; '.join(state[k] for k in (
            'action_phase', 'pose_and_gaze', 'prop_state', 'open_motion') if state.get(k))
    result['end_state_context'] = {k: state.get(k, '') for k in schema['properties']['end_state_context']['properties']}
    if 'terminal_observation' in schema['properties']:
        result['terminal_observation'] = {'sample_index': count, 'status': 'observed',
            **{k: state.get(k, '') for k in ('action_phase', 'pose_and_gaze', 'prop_state', 'open_motion')}}
    else:
        result['end_state_sources'] = {k: [last] if state.get(k) else []
                                      for k in schema['properties']['end_state_sources']['properties']}
    return result


def annotated_sample_timing(value, request):
    """独立合成秒数标注投影到测试帧网格；不用于真实响应迁移。"""
    schema = request['response_format']['json_schema']['schema']
    properties = schema['properties'].get('action_event_evidence', {}).get('items', {}).get('properties', {})
    if 'sampled_timing' not in properties:
        return value
    from pipeline.sampled_timing import SAMPLE_FIELDS, SECOND_FIELDS, V2_CAUSAL_FIELDS
    timing = properties['sampled_timing']['properties']
    v2 = 'activity_samples' in timing
    count = timing['effect_sample']['maximum']
    samples = []
    for part in request['messages'][-1]['content']:
        match = re.fullmatch(r'Current sample (\d+)(?: \(temporal midpoint\))? at ([\d.]+)s:', part.get('text', ''))
        if match:
            samples.append((int(match[1]), float(match[2])))
    assert [i for i, _ in samples] == list(range(1, count + 1))
    def address(t):
        return min(samples, key=lambda pair: abs(pair[1] - t))[0]
    result = deepcopy(value)
    for event in result.get('action_event_evidence', []):
        if v2 and 'sampled_timing' in event and 'active_sample_runs' in event['sampled_timing']:
            legacy = event['sampled_timing']
            statuses = ['inactive'] * count
            for run in legacy['active_sample_runs']:
                for index in range(run['first_sample'], run['last_sample'] + 1):
                    statuses[index - 1] = 'active'
            event['sampled_timing'] = {key: legacy[key] for key in V2_CAUSAL_FIELDS}
            event['sampled_timing']['activity_samples'] = statuses
        if 'sampled_timing' not in event:
            indexed = {key: address(event.pop(source))
                       for key, source in zip(SAMPLE_FIELDS, SECOND_FIELDS)}
            runs = event.pop('active_intervals')
            if v2:
                statuses = ['inactive'] * count
                for run in runs:
                    for index in range(address(run['start_seconds']), address(run['end_seconds']) + 1):
                        statuses[index - 1] = 'active'
                event['sampled_timing'] = {key: indexed[key] for key in V2_CAUSAL_FIELDS}
                event['sampled_timing']['activity_samples'] = statuses
            else:
                event['sampled_timing'] = indexed
                event['sampled_timing']['active_sample_runs'] = [
                    {'first_sample': address(run['start_seconds']), 'last_sample': address(run['end_seconds'])}
                    for run in runs]
    return result
