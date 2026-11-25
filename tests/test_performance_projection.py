import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


RUN = Path(__file__).resolve().parents[1] / 'output/20261119_131931_947424-from-002-from-002'


def test_selected_landmarks_survive_a_one_sample_time_shift():
    from tools.registered_reuse import aligned_interval
    # current bin -> (source bin, number of registered moving landmarks).
    hits = [(i, i - int(i < 7), 21) for i in range(2, 13)]
    match = aligned_interval(hits, 4)
    assert match['status'] == 'replayed_interval'
    assert match['matched_source_bins_zero_based'] == [j for _, j, _ in hits]
    assert aligned_interval([(i, 20-i, 21) for i in range(12)], 4) is None
    assert aligned_interval([(i, i % 3, 21) for i in range(12)], 4) is None


@pytest.mark.parametrize('subject', ['dancer', 'trolley'])
def test_path_and_lens_have_independent_on_screen_effects(subject):
    from tools.blocking_animatic import camera_at, stage_at
    from pipeline.successor_previs import VERSION
    body = dict(root=[.45,.5], size=[.2,.45], unit=.05, velocity=[0.,0.], pose={})
    keys = dict(travel=[3,0], via=[0,-2], gesture=[0,0], settle=[0,0], reaction=[0,0],
                counter=[0,0])
    beat = dict(actor=subject, target=None, start=0, end=2, accent=1, react=1, keys=keys)
    score = dict(version=VERSION, duration=2, bodies={subject:body}, camera={},
                 beats=[beat], entry_seconds=0, window=[0,0,1])
    roots, tips = stage_at(score,1)
    assert roots[subject][1] == pytest.approx(.4)
    assert stage_at(score,2)[0][subject][1] == pytest.approx(.5)
    zoom = []
    for framing in ('wide shot','medium shot'):
        cam = dict(camera_movement='tracking',camera_framing=dict(start=framing,end=framing))
        zoom.append(camera_at({**score,'camera':cam},1,roots,tips)[1])
    assert zoom[1] > zoom[0]


def test_concurrent_pose_and_phrasing_change_pixels_without_changing_causal_times(tmp_path):
    from pipeline.successor_previs import CHANNELS, prepare_control
    from tools.blocking_animatic import frame_at, stage_at
    shot = dict(duration=3, action_beats=[dict(actor='carrier',target='receiver',start_seconds=0,
        end_seconds=3,effect_at_seconds=1.5,reaction_at_seconds=2.2,
        interaction_geometry={'must_share_frame':True})],
        motion_match=dict(source_sha256='a'*64,entry_seconds=0,measurement=dict(aspect=1.6,tracks=[])),
        spatial_guidance={'items':[dict(entity=n, region=[[x,.3],[x+.2,.7]])
                                    for n,x in [('carrier',.65),('receiver',.15)]]})
    keys = {k:[0,0] for k in CHANNELS}
    keys.update(travel=[2,0],gesture=[2,-2],partner=[2,0],reaction=[-2,0],phrasing=[-4,2])
    def compile_score(row):
        return prepare_control(shot,{'b1':row},tmp_path)['score']
    early = compile_score(keys)
    late = compile_score({**keys,'phrasing':[4,2]})
    still_partner = compile_score({**keys,'partner':[0,0]})
    assert early['beats'][0]['keys']['travel'] == [-2,0]
    assert early['beats'][0]['keys']['phrasing'] == [-4,2]
    assert early['beats'][0]['share_frame']
    for t in (0,1.5,3):
        np.testing.assert_array_equal(frame_at(early,t,(400,250)), frame_at(late,t,(400,250)))
    assert not np.array_equal(frame_at(early,.75,(400,250)),frame_at(late,.75,(400,250)))
    assert not np.array_equal(frame_at(early,.75,(400,250)),frame_at(still_partner,.75,(400,250)))
    assert stage_at(early,1.5)[0]['receiver'][0] == pytest.approx(.25)
    assert stage_at(early,2.2)[0]['receiver'][0] > .25
    approach = compile_score({**keys,'travel':[0,0],'via':[4,0]})
    # Four relational cells can close the visible gap even on a wide stage.
    # The authored end position still belongs to travel.
    assert stage_at(approach,1.5)[0]['carrier'][0] == pytest.approx(.45)
    assert stage_at(approach,3)[0]['carrier'][0] == pytest.approx(.75)


def test_join_preserves_speed_only_when_linked_and_travelling_onward():
    from tools.blocking_animatic import travel_at
    first = dict(actor='performer',start=0.,end=1.,linked=False,keys={'travel':[2,0]})
    second = {**first,'start':1.,'end':2.,'linked':True}
    def velocities(b):
        beats = [first,b]
        return ((travel_at(beats,0,1)-travel_at(beats,0,.999))/.001,
                travel_at(beats,1,1.001)/.001)
    before,after = velocities(second)
    np.testing.assert_allclose(before,after,atol=.01)
    assert before[0]>1.9
    for b in ({**second,'linked':False},{**second,'keys':{'travel':[-2,0]}}):
        assert all(np.linalg.norm(v)<.01 for v in velocities(b))


def test_measured_joint_motion_is_limited_to_entry_and_preserves_bone_length():
    from tools.blocking_animatic import entry_rig
    body = dict(pose={'root':[0,0],'neck':[0,-.18]},joint_velocity={'root':[.1,0],'neck':[.45,0]})
    score = dict(aspect=1.6,entry_seconds=.6, entry_profile={'carry_fraction':.7,'decay_seconds':.2})
    poses = [entry_rig(score,body,t)['pose']['neck'] for t in (0,.1,.6,3)]
    assert poses[1][0]>poses[0][0]
    np.testing.assert_allclose(poses[2],poses[3])
    for pose in poses:
        assert np.linalg.norm(pose*[1.6,1.]) == pytest.approx(.18)


@pytest.mark.skipif(not RUN.exists(), reason='private production originals')
def test_archived_requests_and_late_replay(tmp_path):
    from pipeline.provider_materials import _read
    from pipeline.successor_previs import prepare_control
    from tools.sequence_reuse import measure_reuse
    clips = [RUN/'shots'/name for name in ('shot_001.mp4','shot_002.mp4','shot_003_rejected_1.mp4')]
    for index in (2,3):
        request = _read(RUN/'submission_requests'/f'shot_{index:03}_attempt_001.json')
        control = request['provenance']['provider_materials']['execution']['successor_previs']
        video = RUN/'successor_previs'/(control['sha256']+'.mp4')
        assert request['reference_videos'] == [hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in (clips[index-2],video)]
        record = json.loads((RUN/'continuations'/f'shot_{index:03}.json').read_text())
        assert prepare_control(record['execution_shot'],record['plan']['motion_keys'],tmp_path,
                               cached=control) == control
        match = measure_reuse(*clips[index-2:index],6,6)
        assert match['status'] == ('replayed_interval' if index == 2 else 'replayed_prefix')
        if index == 2:
            assert match['current_start_seconds'] + match['matched_seconds'] >= 5


@pytest.mark.skipif(not RUN.exists(), reason='private production originals')
@pytest.mark.parametrize('mode',['normal','strict'])
def test_archived_second_shot_stops_on_measured_replay_before_model_review(tmp_path,mode):
    from types import SimpleNamespace
    from pipeline.review_policy import decide_review
    from pipeline.semantic_review import SemanticTakeReviewer
    current = RUN/'shots/shot_002.mp4'
    original = json.loads((RUN/'semantic_reviews'/(hashlib.sha256(current.read_bytes()).hexdigest()+'.json')).read_text())
    assert original['review']['action_handoff_valid'] is True
    shot = json.loads((RUN/'continuations/shot_002.json').read_text())['execution_shot']
    previous = json.loads((RUN/'result_admission.json').read_text())['execution_storyboard']['shots'][0]
    reviewer = SemanticTakeReviewer(tmp_path,review_mode=mode,client=SimpleNamespace())
    result = reviewer.review(str(current),shot, previous_video_path=str(RUN/'shots/shot_001.mp4'),
                             previous_shot=previous,previous_frame_path=str(RUN/'shots/shot_001_lastframe.jpg'))
    assert not result.action_handoff_valid and not decide_review(result,mode).allowed
