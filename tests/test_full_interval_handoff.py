"""Offline checks across the generation request, raw responses and delivery decision."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.frame_selection import FrameSelection, subset_members


RUN = Path(__file__).resolve().parents[1]/'output/20261119_131931_947424'


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket.socket, 'connect', lambda *_: pytest.fail('offline only'))


@pytest.fixture
def originals():
    if not (RUN/'shots/shot_002.mp4').exists():
        pytest.skip('private originals are not distributed')
    return (read(RUN/'result_admission.json')['execution_storyboard']['shots'][0],
            read(RUN/'continuations/shot_002.json')['execution_shot'])


def test_every_group_subset_round_trips_all_spellings():
    for size in range(1,9):
        refs = [f'current_clip:{i+1}' for i in range(size)]
        selection = FrameSelection(refs+['current_clip:99']) if size==8 else FrameSelection(refs)
        for code, indices in subset_members(size).items():
            data = {'g1':code, **({'g2':'A'} if size==8 else {})}
            expected = [refs[i] for i in indices]+(['current_clip:99'] if size==8 else [])
            if expected:
                assert selection.expand(data) == expected
            else:
                with pytest.raises(ValueError):
                    selection.expand(data)
        for invalid in ('AA','BA','I','!','A*',1,[]):
            with pytest.raises(ValueError):
                selection.expand({'g1':invalid, **({'g2':'A'} if size==8 else {})})


def test_saved_support_response_replays_against_both_originals(tmp_path, originals):
    from pipeline.causality import compile_action_contract
    from pipeline.observation_support import verify_support
    from pipeline.support_record import recoverable_selection, response_body
    from pipeline.temporal_evidence import sample_clip, combine
    previous, shot = originals
    path = next((RUN/'semantic_reviews/support').glob('5d919ac7*.json'))
    record = read(path)
    bound = record['input']
    body = response_body(record['response'])
    assert recoverable_selection(path, record) == body
    source = RUN/'semantic_reviews/responses'/bound['video_hash']
    observation = response_body(read(next(source.glob('*.json')))['attempts'][0])
    current = bound['payload']['visual_evidence']['sources'][-1]
    evidence = combine(sample_clip(RUN/'shots/shot_001.mp4',previous,scope='previous_clip'),
        sample_clip(RUN/'shots/shot_002.mp4',shot,scope='current_clip',
                    timestamps=[f['timestamp'] for f in current['frames']]))
    (tmp_path/'support').mkdir()
    saved = tmp_path/'support'/path.name
    shutil.copyfile(path,saved)
    contract = compile_action_contract(shot).review_projection['completion_contract']
    for _ in range(2):
        _, proof = verify_support(contract, observation, client=None, model=bound['model'],
                                  cache_dir=tmp_path, video_hash=bound['video_hash'], visual_evidence=evidence)
        assert sorted(len(row['witness']['evidence']) for row in proof['decisions'].values()) == [2,2,26,26]
        for key, row in proof['decisions'].items():
            assert row['witness']['finding'] == body['decisions'][key]['finding']
            assert row['witness']['requirement'] == body['decisions'][key]['requirement'] == 'fulfilled'
    assert saved.read_bytes()==path.read_bytes()
    bad = deepcopy(record)
    next(iter(body['decisions'].values()))['evidence']['g5']='AA'
    bad['response']['choices'][0]['content']=json.dumps(body)
    assert recoverable_selection(path,bad) is None


@pytest.mark.parametrize('mode',['normal','strict'])
def test_real_interval_overrules_positive_independent_findings(tmp_path, originals, mode):
    from pipeline.semantic_review import SemanticTakeReviewer
    from pipeline.review_policy import decide_review
    previous,shot = originals
    reviewer = SemanticTakeReviewer(tmp_path, review_mode=mode, client=SimpleNamespace())
    review = reviewer.review(str(RUN/'shots/shot_002.mp4'),shot,
        previous_video_path=str(RUN/'shots/shot_001.mp4'),previous_shot=previous,
        previous_frame_path=str(RUN/'shots/shot_001_lastframe.jpg'))
    evidence = read(next((reviewer.cache_dir/'sequence_reuse').glob('*.json')))
    assert evidence['status']=='replayed_interval' and evidence['current_start_seconds']>=2
    assert evidence['matched_seconds']>=2 and not decide_review(review,mode).allowed


def test_historical_request_and_new_guide_share_all_source_bindings(originals):
    from pipeline.provider_operation import execution_intent
    from pipeline.provider_materials import material_plan, plan_evidence
    from pipeline.motion_matching import match_edit
    from pipeline.temporal_evidence import sample_clip
    previous, shot = originals
    expected = read(RUN/'submission_requests/shot_002_attempt_001.json')['provenance']['provider_materials']
    paths = {hashlib.sha256(p.read_bytes()).hexdigest():str(p) for suffix in ('*.png','*.jpg')
             for p in RUN.rglob(suffix)}
    refs = [paths[b.get('observation_sha256') or b['sha256']] for b in expected['bindings']]
    def material(s):
        return material_plan(refs,'reference_image',strict_generated=True,execution=execution_intent(s))
    old = material(shot)
    assert plan_evidence(old)==expected
    video = str(RUN/'shots/shot_001.mp4')
    sample = sample_clip(video,previous,scope='previous_tail')['manifest']['sources'][0]
    match = match_edit(video,sample,previous,shot,RUN/'shots/shot_001_lastframe.jpg')
    new = material({**shot,'motion_match':match})
    assert [r['action'] for r in match['events']]==[b['action'] for b in shot['action_beats']]
    assert new['content'][:-1]==old['content'][:-1] and new['bindings']==expected['bindings']
    assert new['content'][-1]!=old['content'][-1] and new['operation']['guide_scope']=='authored_timeline'


@pytest.mark.parametrize(('previous_start','current_start'),[(0,7),(9,3),(2,15)])
def test_dynamic_interval_at_arbitrary_time_without_reversed_false_match(previous_start,current_start):
    from tools.sequence_reuse import compare_sequences
    rng=np.random.default_rng(4)
    previous,current=rng.integers(0,255,(2,24,36,64),np.uint8)
    samples=previous[previous_start:previous_start+8]
    current[current_start:current_start+8]=samples
    result=compare_sequences(previous,current)
    assert (result['current_start_seconds'],result['previous_start_seconds'])==(current_start/4,previous_start/4)
    current[current_start:current_start+8]=samples[::-1]
    assert compare_sequences(previous,current)['status']=='inconclusive'


@pytest.mark.parametrize(('actor','target','next_action','alternative'), [
    ('Forklift', 'Pallet', 'Lift the loaded pallet', 'Lower the loaded pallet'),
    ('Dancer', 'Partner', 'Continue into a turn', 'Continue into a travelling step'),
])
def test_late_authored_change_alters_guide_independently_of_entry(
        monkeypatch, actor, target, next_action, alternative):
    import cv2
    from pipeline.motion_matching import plan_match
    from test_motion_matching import shot
    from tools.match_previs import guide_image

    # A cut with no trustworthy incoming body track still has an authored successor.
    monkeypatch.setattr('pipeline.motion_matching.measure_tail', lambda *_: {
        'tracks': [], 'aspect': 1.5, 'times': [.95]})
    source = {'video_sha256': 'offline', 'end_seconds': .95}
    authored = shot()
    opening, later = authored['action_beats']
    opening.update(actor=actor, target=target, action='Approach')
    later.update(actor=target, target=actor, action=next_action)
    first = plan_match(None, source, authored, cut=1.)
    later['action'] = alternative
    second = plan_match(None, source, authored, cut=1.)
    assert first['input_hash'] != second['input_hash']
    assert first['rhythm'] == second['rhythm'] and first['events'][0] == second['events'][0]
    with pytest.raises(ValueError, match='不符'):
        plan_match(None, source, authored, cut=1., cached=first)
    panels = [cv2.imdecode(np.frombuffer(guide_image(m),np.uint8),cv2.IMREAD_COLOR)
              for m in (first,second)]
    assert np.array_equal(panels[0][:400],panels[1][:400])
    assert not np.array_equal(panels[0][400:],panels[1][400:])
