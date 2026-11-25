from copy import deepcopy

import pytest

from pipeline.observation_support import SupportJudgmentError, apply_support
from pipeline.result_observations import ObservationUncertaintyError, decode_observations
from pipeline.review_policy import advisory_observations


CAMERA = 'boundary/camera_change'
GOAL = '/intent/completion_goals/0'


def observations(goal):
    criteria = {
        GOAL: {'kind': 'completion', 'source': {'reference': GOAL}, 'beat_id': 1, 'action': goal},
        CAMERA: {'kind': 'state', 'domain': 'camera', 'beat_id': 0, 'state': 'Change framing',
                 'source_sha256': 'a' * 64, 'previous_observed_state': {'camera': 'wide'}},
    }
    catalog = {'intent_policy': 'goal-allocation-v1', 'criteria': criteria}
    raw = {'end_state_context': {'location': 'set', 'subject': 'performer', 'camera': 'wide',
                                 'screen_direction': '', 'lighting': ''},
           'terminal_observation': {'status': 'observed', 'sample_index': 1, 'action_phase': 'done',
                                    'pose_and_gaze': '', 'prop_state': '', 'open_motion': ''},
           'composition_change_valid': True,
           'observations': {k: {'status': 'violated' if k == CAMERA else 'satisfied',
                                'sample_indices': [1], 'observation': 'Original observation'}
                            for k in criteria}}
    schema = {'properties': {k: {} for k in raw}}
    schema['properties']['end_state_context'] = {'properties': {k: {} for k in raw['end_state_context']}}
    proof = {'decisions': {k: {'verdict': 'supported', 'reason': 'Independent observation',
                               'requirement_quote': c.get('state') or c['action'],
                               'observation_quote': 'Original observation'} for k, c in criteria.items()}}
    return catalog, raw, proof, schema


@pytest.mark.parametrize('goal', ['两人交锋', '收件人签收包裹', '从全景切到杯口特写'])
def test_only_authored_staging_can_remain_unconfirmed(goal):
    catalog, raw, proof, schema = observations(goal)
    advisory = advisory_observations(catalog, 'normal')
    original = deepcopy(raw)
    checked = apply_support(catalog, raw, proof, advisory=advisory)
    assert checked['observations'][CAMERA]['status'] == 'unknown'
    review = decode_observations(checked, catalog, schema, 1, advisory=advisory)
    assert raw == original and review['primary_action_completed']
    assert not review['composition_change_valid'] and not review['accepted']
    with pytest.raises(SupportJudgmentError):
        apply_support(catalog, raw, proof, advisory=advisory_observations(catalog, 'strict'))
    raw['observations'][GOAL]['status'] = 'unknown'
    with pytest.raises(SupportJudgmentError) as error:
        apply_support(catalog, raw, proof, advisory=advisory)
    assert error.value.keys == [GOAL]
    with pytest.raises(ObservationUncertaintyError):
        decode_observations(raw, catalog, schema, 1, advisory=advisory)


def test_quality_warning_cannot_hide_bad_proof_or_missing_goal_provenance():
    catalog, raw, proof, _ = observations('交付工具')
    proof['decisions'][CAMERA]['observation_quote'] = 'unbound'
    with pytest.raises(ValueError, match='引用'):
        apply_support(catalog, raw, proof, advisory=advisory_observations(catalog, 'normal'))
    del catalog['criteria'][GOAL]['source']
    assert not advisory_observations(catalog, 'normal')


def test_uncertain_design_check_preserves_core_denial_and_checks_frame_addresses():
    catalog, raw, proof, schema = observations('货物到达收件人手中')
    advisory = advisory_observations(catalog, 'normal')
    raw['observations'][CAMERA]['status'] = 'unknown'
    raw['composition_change_valid'] = None
    proof['decisions'][GOAL]['verdict'] = 'contradicted'
    checked = apply_support(catalog, raw, proof, advisory=advisory)
    report = decode_observations(checked, catalog, schema, 1, advisory=advisory)
    assert not report['primary_action_completed'] and not report['composition_change_valid']
    raw['observations'][CAMERA]['sample_indices'] = [2]
    with pytest.raises(ValueError, match='越界'):
        decode_observations(raw, catalog, schema, 1, advisory=advisory)
