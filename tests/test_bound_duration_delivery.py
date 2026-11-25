"""E2E duration admission: sampled observations stay bound through frozen editing."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pipeline.causality import compile_action_contract
from pipeline.action_timing import action_timing_issues
from pipeline.edit_duration_evidence import verify_render_timeline
from pipeline.film_rhythm import ensure_observed_film_rhythm
from pipeline.generator import ShotResult
from pipeline.local_edit import freeze_edit, load_edit
from pipeline.media_selection import duration_evidence_samples
from pipeline.models import RunOptions
from pipeline.production_plan import apply_production_plan, build_production_plan
from pipeline.run_state import RunWorkspace
from pipeline.semantic_review import SemanticReviewUnavailableError, SemanticTakeReviewer
from test_performance_outcomes import outcome_response, outcome_shot
from test_sequence_review import LocalCompletions


SAMPLES = duration_evidence_samples(6)


def _shot(shot_id: int, subject: str) -> dict:
    shot = deepcopy(outcome_shot())
    shot.update(shot_id=shot_id, duration=6,
                scene_description=f'{subject} performs a visible paired operation.',
                execution_semantics='intent-bounded-v1',
                timing_observation='sample-indices-v2',
                media_selection='planned-prefix-v1')
    shot['production_slot'].update(
        choreography='flexible', min_interaction_seconds=0., result_hold_seconds=0.,
        duration_evidence_sampling='edit-boundaries-v1')
    # The inherited five-second fixture ends with a passive aftermath beat.
    # Preserve it as a real six-second result hold rather than leaving a gap.
    shot['action_beats'][-1]['end_seconds'] = 6.
    return shot


def _sampled_response(mode: str) -> dict:
    response = outcome_response()
    count = len(SAMPLES)
    for index, event in enumerate(response['action_event_evidence']):
        for field in ('observed_start_seconds', 'observed_effect_seconds',
                      'observed_reaction_seconds', 'observed_end_seconds',
                      'active_intervals'):
            event.pop(field, None)
        if mode == 'continuous':
            # Two separately identified events meet at sample 13: the full clip
            # is active, but cause/reaction order remains observable.
            first = index == 0
            event['sampled_timing'] = {
                'effect_sample': 2 if first else 14,
                'reaction_sample': 3 if first else 15,
                'end_sample': 13 if first else count,
                'activity_samples': (['active'] * 13 + ['inactive'] * 12
                                     if first else ['inactive'] * 12 + ['active'] * 13),
            }
        elif mode == 'single_frame':
            statuses = ['inactive'] * count
            statuses[6 if index == 0 else 18] = 'active'
            event['sampled_timing'] = {
                'effect_sample': 2 if index == 0 else 14,
                'reaction_sample': 3 if index == 0 else 15,
                'end_sample': 13 if index == 0 else count,
                'activity_samples': statuses,
            }
        elif mode == 'interrupted':
            statuses = (['active'] * 10 + ['inactive'] * 15 if index == 0 else
                        ['inactive'] * 15 + ['active'] * 10)
            event['sampled_timing'] = {
                'effect_sample': 2 if index == 0 else 20,
                'reaction_sample': 3 if index == 0 else 21,
                'end_sample': 13 if index == 0 else count,
                'activity_samples': statuses,
            }
        elif mode == 'unknown':
            statuses = (['unknown'] * 13 + ['inactive'] * 12 if index == 0 else
                        ['inactive'] * 12 + ['unknown'] * 13)
            event['sampled_timing'] = {
                'effect_sample': 2 if index == 0 else 14,
                'reaction_sample': 3 if index == 0 else 15,
                'end_sample': 13 if index == 0 else count,
                'activity_samples': statuses,
            }
        else:
            raise ValueError(mode)
    fields = compile_action_contract(_shot(1, 'evidence')).evidence_fields
    response['causal_sample_evidence'] = [
        {field: field != 'out_of_scope_reaction_visible' for field in fields}
        for _ in range(count)
    ]
    return response


def _six_second_local_video(path: Path, shade: int) -> None:
    """A real local stream keeps the media-window boundary in this E2E path."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24, (64, 48))
    assert writer.isOpened()
    for frame_index in range(144):
        frame = np.full((48, 64, 3), (shade + frame_index) % 255, dtype=np.uint8)
        cv2.putText(frame, str(frame_index), (2, 30), cv2.FONT_HERSHEY_SIMPLEX, .35,
                    (255 - shade, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()


def _reviewed_run(tmp_path, monkeypatch, mode='continuous'):
    """Use the real contract compiler and reviewer with an offline structured-response double."""
    workspace = RunWorkspace.create(tmp_path, RunOptions(request='24秒机械合奏，连续17秒协作', delivery_mode='normal'))
    shots = [_shot(index, 'mechanical ensemble') for index in range(1, 5)]
    plan = build_production_plan('action', 24, contract_version='production-plan-v7-film-rhythm')
    for slot in plan['slots']:
        slot.update(choreography='flexible', min_interaction_seconds=0., result_hold_seconds=0.,
                    duration_evidence_sampling='edit-boundaries-v1',
                    allowed_effect_phases=['active'], outcome_scope='single',
                    requires_visible_result=True, coverage_roles=['interaction'])
    plan.update(min_interaction_seconds=0.,
                interaction_duration_requirement={'mode': 'continuous', 'seconds': 17.,
                                                  'evidence': '连续17秒'})
    story = {'title': 'mechanical ensemble', 'mood': 'precise', 'content_focus': 'action',
             'shots': shots}
    apply_production_plan(story, plan)
    for shot in story['shots']:
        assert not action_timing_issues(shot)
        assert compile_action_contract(shot).review_projection['performance_policy']['version'] == \
            'performance-v2-outcomes'
    story = workspace.save_storyboard(story)
    shots = story['shots']
    results = []
    for shot in shots:
        video = workspace.path / f'original_{shot["shot_id"]}.mp4'
        _six_second_local_video(video, 30 + shot['shot_id'])
        reviewer = SemanticTakeReviewer(
            workspace.path,
            client=SimpleNamespace(chat=SimpleNamespace(completions=LocalCompletions(_sampled_response(mode)))),
            model='offline-vision', review_mode='normal')
        review = reviewer.review(str(video), shot)
        assert review.accepted
        results.append(ShotResult(shot_id=shot['shot_id'], status='success', local_path=str(video),
                                  semantic_accepted=True,
                                  accepted_contract_fingerprint=compile_action_contract(shot).fingerprint()))
    return workspace, story, results


def test_four_six_second_bound_clips_prove_seventeen_second_run_through_delivery(tmp_path, monkeypatch):
    workspace, story, results = _reviewed_run(tmp_path, monkeypatch)

    # The reviewer was called with the independent 25-point grid, not planned beat timestamps.
    for cache in (workspace.path / 'semantic_reviews').glob('*.json'):
        assert json.loads(cache.read_text())['sample_timestamps'] == list(SAMPLES)
    assert ensure_observed_film_rhythm(story, results, workspace.path, review_mode='normal') is None
    report = json.loads((workspace.path / 'film_rhythm_review.json').read_text())
    assert report['continuous_interaction_seconds'][0] >= 17.

    freeze_edit(workspace, story, results, warnings=[])
    edit = load_edit(workspace)
    proof = verify_render_timeline(workspace, edit, {i: 6. for i in range(1, 5)},
                                   starts={i: (i - 1) * 6. for i in range(1, 5)})
    assert proof['observed_seconds'] == [24., 24.]
    assert report['delivery_allowed'] is True
    with pytest.raises(SemanticReviewUnavailableError, match='切点'):
        verify_render_timeline(workspace, edit, {1: 5., 2: 6., 3: 6., 4: 6.})
    (workspace.path / proof['record']).write_text('{}')
    with pytest.raises(SemanticReviewUnavailableError, match='已变化'):
        verify_render_timeline(workspace, edit, {i: 6. for i in range(1, 5)})


@pytest.mark.parametrize('mode,expected', [('single_frame', 'failed'), ('interrupted', 'failed'),
                                           ('unknown', 'uncertain')])
def test_noncontinuous_or_unknown_samples_cannot_pass_film_duration_admission(tmp_path, monkeypatch, mode, expected):
    workspace, story, results = _reviewed_run(tmp_path, monkeypatch, mode)
    with pytest.raises((RuntimeError, SemanticReviewUnavailableError)):
        ensure_observed_film_rhythm(story, results, workspace.path, review_mode='normal')
    report = json.loads((workspace.path / 'film_rhythm_review.json').read_text())
    assert report['status'] == expected
    lower, upper = report['continuous_interaction_seconds']
    assert report['delivery_allowed'] is False and lower < 17.
    if mode == 'interrupted':
        assert report['interaction_seconds'][0] == 18.
    if expected == 'failed':
        assert upper < 17.
    else:
        assert upper >= 17.


def test_changed_contract_binding_cannot_reuse_otherwise_valid_sampled_duration(tmp_path, monkeypatch):
    workspace, story, results = _reviewed_run(tmp_path, monkeypatch)
    results[2].accepted_contract_fingerprint = 'changed-binding'
    with pytest.raises(SemanticReviewUnavailableError):
        ensure_observed_film_rhythm(story, results, workspace.path, review_mode='normal')
    assert json.loads((workspace.path / 'film_rhythm_review.json').read_text())['status'] == 'unavailable'
