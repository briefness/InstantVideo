"""原始证据只读回放；采样索引用例是独立离线标注，不代表视频质量。"""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from pipeline.causality import CompiledActionContract
from pipeline.event_assessment import assess_event_evidence
from pipeline.performance import measured_performance
from test_scheduled_production_flow import scheduled_services


FIXTURE = json.loads((Path(__file__).parent / 'fixtures/real_sample_point_failure.json').read_text())


def test_real_point_witness_is_uncertain_not_invalid_or_passed():
    original = deepcopy(FIXTURE)
    contract = CompiledActionContract(**FIXTURE['action_contract'])
    report = assess_event_evidence(contract, FIXTURE['action_event_evidence'],
        timestamps=FIXTURE['sample_timestamps'], media_duration=FIXTURE['media_duration'])
    assert FIXTURE['original_assessment']['timing']['status'] == 'invalid'
    assert report['timing']['status'] == 'uncertain'
    assert report['failure_kind'] == 'semantic_uncertainty'
    assert report['timing']['interaction_seconds'] == [2.75, 4.25]
    assert FIXTURE == original


def policy(**changes):
    return {'duration': 3., 'min_interaction_seconds': 0., 'result_hold_seconds': 0.,
            'time_basis': 'sample-bounds-v1', 'timing_observation': 'sample-indices-v1', **changes}


def v2_witness(effect=2, reaction=2, end=2, statuses=None):
    return {'event_id': 1, 'sampled_timing': {
        'effect_sample': effect, 'reaction_sample': reaction, 'end_sample': end,
        'activity_samples': statuses or ['inactive', 'active', 'inactive', 'inactive']}}


def witness(start=2, effect=2, reaction=2, end=2, runs=None):
    return {'event_id': 1, 'sampled_timing': {'start_sample': start, 'effect_sample': effect,
        'reaction_sample': reaction, 'end_sample': end,
        'active_sample_runs': [{'first_sample': start, 'last_sample': end}] if runs is None else runs}}


def test_point_does_not_certify_a_duration_or_causal_delay():
    result = measured_performance([witness()], policy(min_interaction_seconds=.2), [0, 1, 2, 3])
    assert result['interaction_seconds'] == [0., 2.]
    assert result['status'] == 'uncertain'
    assert result['causal_order']['status'] == 'uncertain'


def test_v2_compiler_joins_only_adjacent_active_samples_and_unknown_stays_uncertain():
    timestamps = [0., 1., 2., 3., 4.]
    p = policy(duration=4, timing_observation='sample-indices-v2', min_interaction_seconds=3.)
    supported = v2_witness(end=5, statuses=['active'] * 5)
    result = measured_performance([supported], p, timestamps)
    assert result['interaction_seconds'] == [2., 4.]
    assert result['status'] == 'uncertain'
    unresolved = v2_witness(end=5, statuses=['unknown'] * 5)
    uncertain = measured_performance([unresolved], p, timestamps)
    assert uncertain['interaction_seconds'] == [0., 4.]
    assert uncertain['status'] == 'uncertain'


def test_v2_rejects_legacy_runs_and_active_after_completion():
    row = v2_witness(end=2)
    row['sampled_timing']['active_sample_runs'] = []
    row['sampled_timing'].pop('activity_samples')
    with pytest.raises(ValueError, match='完整引用'):
        measured_performance([row], policy(timing_observation='sample-indices-v2'), [0, 1, 2, 3])
    with pytest.raises(ValueError, match='完成后'):
        measured_performance([v2_witness(end=2, statuses=['inactive', 'active', 'active', 'inactive'])],
                             policy(timing_observation='sample-indices-v2'), [0, 1, 2, 3])


def test_v2_unknown_is_not_an_observed_start_or_post_completion_duration():
    timestamps = [0., 1., 2., 3.]
    p = policy(duration=3, timing_observation='sample-indices-v2', min_interaction_seconds=.5,
               result_hold_seconds=2.)
    first = v2_witness(effect=2, reaction=2, end=2, statuses=['unknown', 'unknown', 'inactive', 'inactive'])
    second = {**v2_witness(effect=3, reaction=3, end=3, statuses=['unknown'] * 4), 'event_id': 2}
    p['event_order'] = [
        {'event_id': 1, 'after_ends': [], 'after_effects': []},
        {'event_id': 2, 'after_ends': [1], 'after_effects': []},
    ]
    result = measured_performance([first, second], p, timestamps)
    assert result['interaction_seconds'] == [0., 2.]
    assert result['result_hold_seconds'] == [1., 2.]
    assert result['causal_order']['status'] != 'failed'


def test_v2_after_end_requires_known_inactive_prefix_before_it_can_pass():
    timestamps = [0., 1., 2., 3.]
    p = policy(duration=3, timing_observation='sample-indices-v2')
    first = {**v2_witness(effect=1, reaction=1, end=1, statuses=['active', 'inactive', 'inactive', 'inactive']),
             'event_id': 1}
    second = {**v2_witness(effect=4, reaction=4, end=4,
                            statuses=['inactive', 'inactive', 'inactive', 'inactive']), 'event_id': 2}
    p['event_order'] = [
        {'event_id': 1, 'after_ends': [], 'after_effects': []},
        {'event_id': 2, 'after_ends': [1], 'after_effects': []},
    ]
    result = measured_performance([first, second], p, timestamps)
    relation = next(item for item in result['causal_order']['relations'] if item['relation'] == '1->2:after_ends')
    assert relation['status'] == 'passed'
    # A readable cause may precede the first readable active sample without making timing invalid.
    measured_performance([v2_witness(effect=2, reaction=3, end=4,
                                     statuses=['inactive', 'inactive', 'active', 'active'])],
                         {key: value for key, value in p.items() if key != 'event_order'}, timestamps)


def test_v2_after_end_allows_only_known_inactive_shared_handoff_frame():
    timestamps = [0., 1., 2.]
    p = policy(duration=2, timing_observation='sample-indices-v2')
    first = {**v2_witness(effect=1, reaction=1, end=2, statuses=['active', 'active', 'inactive']), 'event_id': 1}
    second = {**v2_witness(effect=2, reaction=2, end=3, statuses=['inactive', 'active', 'inactive']), 'event_id': 2}
    p['event_order'] = [
        {'event_id': 1, 'after_ends': [], 'after_effects': []},
        {'event_id': 2, 'after_ends': [1], 'after_effects': []},
    ]
    result = measured_performance([first, second], p, timestamps)
    relation = next(item for item in result['causal_order']['relations'] if item['relation'] == '1->2:after_ends')
    assert relation['status'] == 'passed'
    second['sampled_timing']['activity_samples'][0] = 'unknown'
    uncertain = measured_performance([first, second], p, timestamps)
    relation = next(item for item in uncertain['causal_order']['relations'] if item['relation'] == '1->2:after_ends')
    assert relation['status'] == 'uncertain'


@pytest.mark.parametrize('bad', [0, -1, True, 1.5, 5, None])
def test_sample_addresses_are_checked_against_actual_source(bad):
    row = witness()
    row['sampled_timing']['effect_sample'] = bad
    with pytest.raises(ValueError):
        measured_performance([row], policy(), [0, 1, 2, 3])


@pytest.mark.parametrize('runs', [
    [{'first_sample': 3, 'last_sample': 2}],
    [{'first_sample': 1, 'last_sample': 2}],
    [{'first_sample': 2, 'last_sample': 2}, {'first_sample': 2, 'last_sample': 3}],
])
def test_runs_cannot_reverse_overlap_or_escape_event(runs):
    with pytest.raises(ValueError):
        measured_performance([witness(end=3, runs=runs)], policy(), [0, 1, 2, 3])


def test_exact_duration_contract_still_rejects_zero_length():
    row = deepcopy(FIXTURE['action_event_evidence'][0])
    with pytest.raises(ValueError):
        measured_performance([row], {'duration': 6, 'min_interaction_seconds': 0,
            'result_hold_seconds': 0}, FIXTURE['sample_timestamps'])


def test_unsampled_legacy_point_cannot_invent_a_witness():
    row = deepcopy(FIXTURE['action_event_evidence'][0])
    row['active_intervals'] = [{'start_seconds': 1.76, 'end_seconds': 1.76}]
    row['observed_end_seconds'] = 2
    with pytest.raises(ValueError):
        measured_performance([row], {k:v for k,v in policy().items() if k != 'timing_observation'},
                             FIXTURE['sample_timestamps'][:13])


def test_real_source_records_and_pixels_are_unchanged():
    import hashlib
    root = Path(__file__).parents[1] / 'output/20261118_185621_991169'
    if not root.exists():
        pytest.skip('本地原始记录不存在；便携原始证据回放仍执行')
    for name, digest in FIXTURE['source_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((root/'shots/shot_001.mp4').read_bytes()).hexdigest() == \
        'f45bfb29c1de3418a1386acba65050514ac70a8906eb259aac9f46c36730cbcc'


def test_indices_are_bounded_in_request_and_have_one_contract_owner():
    from dataclasses import replace
    from jsonschema import Draft202012Validator
    contract = CompiledActionContract(**FIXTURE['action_contract'])
    projection = deepcopy(contract.review_projection)
    projection['performance_policy']['timing_observation'] = 'sample-indices-v1'
    new = replace(contract, review_projection=projection)
    schema = new.event_evidence_schema(25)
    from pipeline.llm_options import ark_output_schema
    wire = ark_output_schema(schema)
    assert wire['items']['properties']['sampled_timing']['properties']['start_sample']['enum'] == list(range(1, 26))
    assert 'observed_start_seconds' not in schema['items']['properties']
    assert 'active_intervals' not in schema['items']['properties']
    assert 'sampled_timing' in new.event_review_instruction()
    assert 'plus actual timestamped evidence' not in new.event_review_instruction()
    assert new.fingerprint() != contract.fingerprint()
    events = []
    from pipeline.sampled_timing import SECOND_FIELDS, SAMPLE_FIELDS
    for original in FIXTURE['action_event_evidence']:
        row = deepcopy(original)
        # 精确引用已有原始采样位置；不插值、不添加时间、内容或通过结论。
        row['sampled_timing'] = {key: FIXTURE['sample_timestamps'].index(row.pop(source)) + 1
            for key, source in zip(SAMPLE_FIELDS, SECOND_FIELDS)}
        row['sampled_timing']['active_sample_runs'] = [
            {'first_sample': FIXTURE['sample_timestamps'].index(span['start_seconds']) + 1,
             'last_sample': FIXTURE['sample_timestamps'].index(span['end_seconds']) + 1}
            for span in row.pop('active_intervals')]
        events.append(row)
    assert Draft202012Validator(schema).is_valid(events)
    args = dict(timestamps=FIXTURE['sample_timestamps'], media_duration=FIXTURE['media_duration'])
    indexed = assess_event_evidence(new, events, **args)
    legacy = assess_event_evidence(contract, FIXTURE['action_event_evidence'], **args)
    assert indexed['status'] == legacy['status'] == 'unavailable'
    assert indexed['timing']['interaction_seconds'] == legacy['timing']['interaction_seconds']
    assert indexed['timing']['causal_order'] == legacy['timing']['causal_order']
    events[0]['sampled_timing']['effect_sample'] = 26
    assert not Draft202012Validator(schema).is_valid(events)
    assert new.event_evidence_shape_issues(events, 25)


def test_observed_completion_has_happened_by_its_frame_not_the_next_frame():
    row = witness(1, 2, 3, 7)
    result = measured_performance([row], policy(duration=4, result_hold_seconds=1),
                                  [i/2 for i in range(9)])
    assert result['result_hold_seconds'] == [1., 1.5]
    assert result['status'] == 'passed'


def test_gaps_and_simultaneous_events_do_not_inflate_duration():
    samples = [i/4 for i in range(25)]
    row = witness(1, 2, 3, 25, runs=[{'first_sample': 1, 'last_sample': 5},
                                  {'first_sample': 21, 'last_sample': 25}])
    p = policy(duration=6, min_interaction_seconds=3)
    single = measured_performance([row], p, samples)
    duplicate = {**deepcopy(row), 'event_id': 2}
    both = measured_performance([row, duplicate], p, samples)
    assert single['interaction_seconds'] == both['interaction_seconds'] == [1., 2.5]
    assert single['status'] == 'failed'


def test_sparse_samples_cannot_prove_a_short_burst_and_clipping_cannot_count_a_later_result():
    row = witness(2, 2, 3, 4)
    sparse = measured_performance([row], policy(duration=7, min_interaction_seconds=2), [0, .2, 6, 7])
    assert sparse['interaction_seconds'][0] == 0
    assert sparse['status'] == 'uncertain'
    clipped = measured_performance([row], policy(duration=7), [0, .2, 6, 7], edit_duration=2)
    assert clipped['status'] == 'failed'
    assert clipped['result_hold_seconds'] == [0, 0]


@pytest.mark.parametrize('defect', ['same_sample', 'reversed', 'missing_result', 'bad_address'])
def test_modes_share_facts_but_do_not_share_quality_tolerance(defect):
    from pipeline.review_policy import decide_review
    from test_review_modes import reviewed
    contract = CompiledActionContract(**FIXTURE['action_contract'])
    events = deepcopy(FIXTURE['action_event_evidence'])
    if defect == 'reversed':
        events[-1]['observed_reaction_seconds'] = 3.25
        events[-1]['observed_effect_seconds'] = 5.5
    elif defect == 'missing_result':
        events[0]['result_visible'] = False
    elif defect == 'bad_address':
        events[0]['active_intervals'] = [{'start_seconds': 1.76, 'end_seconds': 1.76}]
    report = assess_event_evidence(contract, events, timestamps=FIXTURE['sample_timestamps'], media_duration=6)
    review = reviewed(accepted=False, action_timing_valid=False,
        action_sequence_valid=not report['issues'], event_assessment=report)
    assert not decide_review(review, 'strict').allowed
    assert decide_review(review, 'normal').allowed is (defect == 'same_sample')
    assert review.accepted is False


@pytest.mark.asyncio
@pytest.mark.parametrize('topic', ['双人舞', '货物交接', '绳索救援'])
@pytest.mark.parametrize('mode', ['normal', 'reviewed'])
async def test_sample_witness_reaches_formal_delivery_policy_and_resume(scheduled_services, monkeypatch, topic, mode):
    from pipeline.orchestrator import VideoPipeline
    from pipeline.semantic_review import SemanticReviewUnavailableError
    brief, services = scheduled_services(topic)
    create = services.create
    def observed(**request):
        response = create(**request)
        raw = json.loads(response.choices[0].message.content)
        if 'action_event_evidence' in raw:
            first = raw['action_event_evidence'][0]['sampled_timing']
            # 合成单帧见证隔离粗采样路径，不给任何真实视频改判。
            point = first['effect_sample']
            first.update(effect_sample=point, reaction_sample=point, end_sample=point,
                         activity_samples=['active' if i == point else 'inactive'
                                           for i in range(1, len(first['activity_samples']) + 1)])
            response.choices[0].message.content = json.dumps(raw)
        return response
    monkeypatch.setattr(services, 'create', observed)
    pipeline = VideoPipeline(resolution='480p', platforms=['youtube'], delivery_mode=mode,
                             paid_take_budget=3, take_policy='single_pass')
    if mode == 'reviewed':
        with pytest.raises(SemanticReviewUnavailableError, match='采样'):
            await pipeline.run(brief)
        assert len(services.submissions) == 1
        assert not (pipeline.workspace/'final.mp4').exists()
    else:
        output = await pipeline.run(brief)
        assert Path(output).is_file()
        rhythm = json.loads((pipeline.workspace/'film_rhythm_review.json').read_text())
        # 单点不能填满原来的动作配额：实际时长不足仍失败，正常模式仅允许带警告交付。
        assert rhythm['status'] == 'failed' and rhythm['delivery_allowed'] is True
        assert rhythm['interaction_seconds'][1] < rhythm['minimum_interaction_seconds']
        assert all(c['measurement']['causal_order']['status'] == 'uncertain' for c in rhythm['clips'])
        assert len(services.submissions) == len(services.reviews) == 3
        counts = (len(services.submissions), len(services.reviews), len(services.author.calls))
        assert await VideoPipeline.from_workspace(pipeline.workspace).run() == output
        assert counts == (len(services.submissions), len(services.reviews), len(services.author.calls))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['normal', 'reviewed'])
async def test_invalid_sample_source_stops_before_support_and_cannot_retry_on_resume(scheduled_services, monkeypatch, mode):
    from pipeline.orchestrator import VideoPipeline
    from pipeline.semantic_review import SemanticReviewUnavailableError
    brief, services = scheduled_services('货物交接')
    create = services.create
    calls = {'observation': 0, 'support': 0}
    def invalid(**request):
        schema = request['response_format']['json_schema']['schema'].get('properties', {})
        if 'decisions' in schema:
            calls['support'] += 1
        response = create(**request)
        if 'observations' in schema:
            calls['observation'] += 1
            raw = json.loads(response.choices[0].message.content)
            raw['action_event_evidence'][0]['sampled_timing']['effect_sample'] = 999
            # 语义 unknown 不能掩盖坏来源；先在解码处拒绝，不进行第二次核对。
            next(iter(raw['observations'].values()))['status'] = 'unknown'
            response.choices[0].message.content = json.dumps(raw)
        return response
    monkeypatch.setattr(services, 'create', invalid)
    pipeline = VideoPipeline(resolution='480p', platforms=['youtube'], delivery_mode=mode,
                             paid_take_budget=3, take_policy='single_pass')
    with pytest.raises(SemanticReviewUnavailableError, match='采样地址'):
        await pipeline.run(brief)
    assert calls == {'observation': 1, 'support': 0}
    assert len(services.submissions) == 1
    saved = next((pipeline.workspace/'semantic_reviews').glob('*.evidence.json'))
    evidence = json.loads(saved.read_text())
    assert evidence['failure_kind'] == 'observation_source_invalid'
    assert '采样地址' in evidence['failure_reason']
    assert evidence['response']['action_event_evidence'][0]['sampled_timing']['effect_sample'] == 999
    with pytest.raises(SemanticReviewUnavailableError):
        await VideoPipeline.from_workspace(pipeline.workspace).run()
    assert calls == {'observation': 1, 'support': 0}
    assert len(services.submissions) == 1
    assert not (pipeline.workspace/'final.mp4').exists()
