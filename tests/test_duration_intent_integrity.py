"""Explicit duration claims survive planning and fail closed before generation."""
from copy import deepcopy

import pytest

from pipeline.director_intent import director_intent_response_schema, resolve_director_intent
from pipeline.film_rhythm import planned_film_timing_issues, planning_rhythm_context
from pipeline.intent_evidence import (decode_intent_evidence, evidence_catalog,
                                      quantified_duration_candidates)
from pipeline.models import DirectorIntentSpec, ProductionPlanSpec
from pipeline.production_plan import build_production_plan
from test_director_intent import Responses, intent_reply


def duration_intent(brief, *, total=24, interaction=17, mode='cumulative'):
    return {
        'source_request': brief,
        **intent_reply(brief, focus='action', pacing='balanced'),
        'choreography': 'flexible',
        'requested_duration_seconds': total,
        'duration_evidence': brief,
        'duration_mode': 'approximate',
        'interaction_duration_requirement': {
            'seconds': interaction, 'mode': mode, 'evidence': brief,
        },
    }


def bind_candidate(value, brief, target='interaction', goal_index=None):
    candidates = quantified_duration_candidates(brief)
    assert len(candidates) == 1
    value['quantified_duration_bindings'] = [{
        'claim_id': candidates[0]['claim_id'], 'target': target,
        'completion_goal_index': goal_index,
    }]
    return value


def test_interaction_duration_uses_reference_schema_and_decoder():
    brief = '成片约24秒；主体交互至少17秒。'
    schema = director_intent_response_schema(brief)
    definition = schema['$defs']['InteractionDurationRequirement']
    assert definition['properties']['evidence']['properties']['references']
    key = next(key for key, item in evidence_catalog(brief).items()
               if '主体交互至少17秒' in item['text'])
    decoded = decode_intent_evidence({
        'interaction_duration_requirement': {
            'seconds': 17, 'mode': 'cumulative',
            'evidence': {'references': [key]},
        },
    }, brief)
    assert '主体交互至少17秒' in decoded[
        'interaction_duration_requirement']['evidence']['segments'][0]['text']


def test_binding_schema_exists_only_when_quantified_candidate_exists():
    assert 'quantified_duration_bindings' not in director_intent_response_schema(
        '制作约24秒的视频')['oneOf'][0]['properties']
    schema = director_intent_response_schema('制作24秒视频，其中连续17秒完成任务')
    assert 'quantified_duration_bindings' in schema['oneOf'][0]['properties']


def test_candidate_without_wire_disambiguation_stops():
    brief = '24秒视频，其中连续17秒完成设备交替校准。'
    value = duration_intent(brief, mode='continuous')
    value.pop('source_request')
    with pytest.raises(ValueError, match='无法可靠解析'):
        resolve_director_intent(Responses(value), brief)


def test_interaction_binding_evidence_must_cover_candidate_address():
    brief = '成片17秒，设备连续17秒完成校准。'
    value = duration_intent(brief, total=17, mode='continuous')
    value.pop('source_request')
    value['duration_evidence'] = '成片17秒'
    value['interaction_duration_requirement']['evidence'] = '成片17秒'
    bind_candidate(value, brief)
    with pytest.raises(ValueError, match='无法可靠解析'):
        resolve_director_intent(Responses(value), brief)


def test_formal_director_entry_preserves_distinct_film_and_interaction_durations():
    brief = '成片约24秒；主体动作累计至少17秒。'
    value = duration_intent(brief)
    value.pop('source_request')
    bind_candidate(value, brief)
    result = resolve_director_intent(Responses(value), brief)
    assert result['requested_duration_seconds'] == 24
    assert result['interaction_duration_requirement']['seconds'] == 17


@pytest.mark.parametrize('field,value', [
    ('requested_duration_seconds', 5),
    ('interaction_duration_requirement', {'seconds': 1, 'mode': 'cumulative',
                                          'evidence': '主体交互至少17秒。'}),
])
def test_clear_numeric_claim_cannot_be_rewritten_to_one_second(field, value):
    brief = '成片约24秒；主体交互至少17秒。'
    intent = duration_intent(brief)
    intent[field] = value
    with pytest.raises(ValueError, match='数值'):
        DirectorIntentSpec.model_validate(intent)


def test_film_duration_evidence_cannot_masquerade_as_interaction_duration():
    brief = '成片约24秒。主体交互至少17秒。'
    intent = duration_intent(brief)
    intent['interaction_duration_requirement']['evidence'] = '成片约24秒。'
    with pytest.raises(ValueError, match='交互时长数值'):
        DirectorIntentSpec.model_validate(intent)


@pytest.mark.parametrize('brief,requirement', [
    ('24秒视频，其中连续17秒双人舞', None),
    ('24秒视频，其中连续17秒两人过招', {'seconds': 17, 'mode': 'cumulative'}),
    ('24秒视频，累计至少17秒', {'seconds': 17, 'mode': 'continuous'}),
])
def test_new_director_wire_rejects_missing_or_mode_mismatched_scoped_claim(
        brief, requirement):
    value = duration_intent(brief, mode='continuous')
    value.pop('source_request')
    value['interaction_duration_requirement'] = requirement
    bind_candidate(value, brief)
    with pytest.raises(ValueError, match='无法可靠解析'):
        resolve_director_intent(Responses(value), brief)


@pytest.mark.parametrize('brief', [
    '24秒视频，其中连续17秒双人舞',
    '24秒视频，其中连续17秒两人过招',
    '24秒视频，其中两人要有17秒连续过招',
])
def test_new_director_wire_accepts_bound_continuous_claim_across_subjects(brief):
    value = duration_intent(brief, mode='continuous')
    value.pop('source_request')
    bind_candidate(value, brief)
    result = resolve_director_intent(Responses(value), brief)
    requirement = result['interaction_duration_requirement']
    assert requirement['seconds'] == 17 and requirement['mode'] == 'continuous'


def test_continuous_camera_phrase_does_not_force_interaction_field():
    brief = '制作24秒视频，其中连续17秒的长镜头。'
    value = duration_intent(brief)
    value.pop('source_request')
    value['interaction_duration_requirement'] = None
    bind_candidate(value, brief, target='completion_goal', goal_index=0)
    result = resolve_director_intent(Responses(value), brief)
    assert 'interaction_duration_requirement' not in result


def test_unseen_device_subject_is_classified_by_wire_not_code_vocabulary():
    brief, mode = '24秒视频，两台从未见过的设备连续17秒交替校准。', 'continuous'
    value = duration_intent(brief, mode=mode)
    value.pop('source_request')
    bind_candidate(value, brief)
    result = resolve_director_intent(Responses(value), brief)
    assert result['interaction_duration_requirement']['mode'] == mode


def test_unseen_extraction_subject_can_bind_other_goal_without_interaction():
    brief = '24秒视频，咖啡萃取累计至少17秒。'
    value = duration_intent(brief)
    value.pop('source_request')
    value['interaction_duration_requirement'] = None
    bind_candidate(value, brief, target='completion_goal', goal_index=0)
    result = resolve_director_intent(Responses(value), brief)
    assert 'interaction_duration_requirement' not in result


def test_unparsed_chinese_duration_words_remain_semantic_model_compatible():
    brief = '制作二十四秒视频，其中双人舞约半分钟。'
    intent = duration_intent(brief)
    intent['duration_evidence'] = '制作二十四秒视频'
    intent['interaction_duration_requirement'] = {
        'seconds': 30, 'mode': 'cumulative', 'evidence': '其中双人舞约半分钟。'}
    assert DirectorIntentSpec.model_validate(intent).requested_duration_seconds == 24


def test_ambiguous_duration_does_not_create_interaction_obligation():
    brief = '制作约24秒的视频。'
    value = duration_intent(brief)
    value.pop('source_request')
    value['interaction_duration_requirement'] = None
    result = resolve_director_intent(Responses(value), brief)
    assert 'interaction_duration_requirement' not in result
    plan = build_production_plan('action', 24, intent=result)
    assert all('duration_evidence_sampling' not in slot for slot in plan['slots'])


def test_compound_minutes_are_converted_without_rewriting_source_value():
    brief = '成片1分钟30秒，主体交互累计至少1分钟。'
    intent = duration_intent(brief, total=90, interaction=60)
    assert DirectorIntentSpec.model_validate(intent).requested_duration_seconds == 90


@pytest.mark.parametrize('brief', [
    '成片24秒，双人舞表演累计至少17秒。',
    '成片24秒，机械臂装配过程累计至少17秒。',
    '成片24秒，实验操作过程累计至少17秒。',
])
def test_explicit_seventeen_second_contract_is_planned_for_distinct_subjects(brief):
    plan = build_production_plan('action', 24, intent=duration_intent(brief))
    assert plan['min_interaction_seconds'] == 17
    assert planning_rhythm_context(plan, [])['remaining_required_interaction_seconds'] == 17
    assert all(slot['duration_evidence_sampling'] == 'edit-boundaries-v1'
               for slot in plan['slots'])
    ProductionPlanSpec.model_validate(plan)


def test_impossible_explicit_interaction_duration_stops_during_planning():
    brief = '成片16秒，主体交互累计至少17秒。'
    with pytest.raises(ValueError, match='超过计划可用动作时间'):
        build_production_plan('action', 16,
                              intent=duration_intent(brief, total=16))


def test_default_dense_quota_cannot_lower_explicit_seventeen_seconds():
    brief = '成片24秒，主体交互累计至少17秒。'
    intent = duration_intent(brief)
    intent['pacing'] = 'dense'
    plan = build_production_plan('action', 24, intent=intent)
    assert plan['min_interaction_seconds'] == 17


def test_continuous_requirement_rejects_fragmented_authored_timeline(monkeypatch):
    brief = '成片24秒，主体交互连续至少17秒。'
    plan = build_production_plan(
        'action', 24, intent=duration_intent(brief, mode='continuous'))
    shots = []
    for index, slot in enumerate(plan['slots']):
        shot = {'shot_id': index + 1, 'duration': slot['duration'],
                'production_slot': {**slot, 'authoring_protocol': None,
                                    'min_interaction_events': 0,
                                    'min_interaction_seconds': 0},
                'action_beats': [
                    {'phase': 'peak', 'activity': 'interaction', 'actor': 'A',
                     'target': 'B', 'action': 'acts', 'visible_result': 'B changes',
                     'start_seconds': 0., 'end_seconds': 5.},
                    {'phase': 'aftermath', 'activity': 'hold',
                     'start_seconds': 5., 'end_seconds': 6.},
                ]}
        shots.append(shot)
    monkeypatch.setattr('pipeline.performance.performance_projection',
                        lambda _: {'version': 'performance-v2-outcomes'})
    issues = planned_film_timing_issues({'production_plan': plan, 'shots': shots})
    assert issues and '连续' in issues[0]


def test_blended_edit_uses_only_confirmable_unblended_interaction_time(monkeypatch):
    brief = '成片约24秒，主体动作累计至少22秒。'
    intent = duration_intent(brief, interaction=22)
    intent['content_focus'] = 'balanced'
    plan = build_production_plan('balanced', 24, intent=intent)
    shots = []
    for slot in plan['slots']:
        shots.append({
            'shot_id': slot['shot_id'], 'duration': slot['duration'],
            'production_slot': {**slot, 'authoring_protocol': None},
            'camera': {'primary_movement': 'fixed'},
            'transition_to_next': 'crossfade',
            'action_beats': [{
                'phase': 'peak', 'activity': 'interaction', 'actor': 'A',
                'target': 'B', 'action': 'acts', 'visible_result': 'B changes',
                'start_seconds': 0., 'end_seconds': slot['duration'],
            }],
        })
    monkeypatch.setattr('pipeline.performance.performance_projection',
                        lambda _: {'version': 'performance-v2-outcomes'})
    issues = planned_film_timing_issues({
        'content_focus': 'balanced', 'production_plan': plan, 'shots': shots})
    assert issues and '不足 22 秒' in issues[0]


def test_old_frozen_plan_without_duration_contract_is_not_backfilled():
    brief = '旧动作需求'
    old = {'source_request': brief, **intent_reply(brief), 'choreography': 'flexible'}
    plan = build_production_plan('action', 24, intent=old,
                                 contract_version='production-plan-v7-film-rhythm')
    assert 'interaction_duration_requirement' not in plan
    assert all('duration_evidence_sampling' not in slot for slot in plan['slots'])
