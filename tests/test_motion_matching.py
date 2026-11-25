"""Independent numerical and transport checks for a measured edit boundary."""
from copy import deepcopy
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from pipeline import provider_materials
from pipeline.motion_matching import digest, energy_at, plan_match, projected_points
from pipeline.motion_tracking import measure_tail
from pipeline.readiness import GenerationReadinessError
from test_provider_materials import original


def parcel_film(path, speed):
    width, height = 480, 320
    rng = np.random.default_rng(97)
    bg = rng.integers(45,150,(height,width+96),dtype=np.uint8)
    bg = cv2.GaussianBlur(bg,(3,3),0)
    parcel = rng.integers(15,245,(75,90),dtype=np.uint8)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),24,(width,height))
    assert writer.isOpened()
    for i in range(48):
        # Camera drifts left at 48 pixels/s. Parcel drifts independently
        # to the right, then reverses only in discarded footage after the cut.
        x = 102 + round(speed*(min(i,23)-max(0,i-23))) - i*2
        frame = bg[:,i*2:i*2+width].copy()
        frame[125:200,x:x+90] = parcel
        writer.write(cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR))
    writer.release()


def shot(tempo='fast',activity='interaction'):
    return {'duration':4,'camera':{'axis_change':'reestablish'},
            'continuity_from_previous':'intentional_cut',
            'production_slot':{'motion_timing':{'performer_tempo':tempo}},
            'action_beats':[{'activity':activity,'phase':'peak','start_seconds':0.,'end_seconds':1.,
                             'effect_at_seconds':.5},
                            {'activity':'hold','phase':'aftermath','start_seconds':1.,'end_seconds':4.}]}


@pytest.fixture
def parcel_match(tmp_path,monkeypatch):
    monkeypatch.setattr('pipeline.motion_tracking.body_landmarks',lambda f:([], 'no_body'))
    clip = tmp_path/'parcel.avi'
    parcel_film(clip,3.)
    return plan_match(clip,{'video_sha256':'offline','end_seconds':.95},shot(),cut=1.)


def test_object_velocity_at_selected_cut_and_real_time_handoff(parcel_match):
    m = parcel_match
    assert m['measurement']['times'][-1] == pytest.approx(23/24,abs=.00001)
    track = m['measurement']['tracks'][0]
    observed = np.median(list(track['velocity'].values()),axis=0)
    # 3 px/frame at 24 fps in a 480px image. Independent of the moving camera.
    assert observed == pytest.approx([.15,0],abs=.018)
    p0 = projected_points(track,0.,m)
    p1 = projected_points(track,1.e-5,m)
    for k in track['velocity']:
        assert p0[k] == pytest.approx(track['points'][k])
        assert (p1[k]-p0[k])/1.e-5 == pytest.approx(track['velocity'][k],abs=.0001)
    assert m['view_basis']=='subject_relative'
    assert energy_at(m['rhythm'],.5)>energy_at(m['rhythm'],.2)>energy_at(m['rhythm'],0.)
    assert energy_at(m['rhythm'],2.5)<energy_at(m['rhythm'],.5)


def test_global_pan_is_not_object_motion(tmp_path,monkeypatch):
    monkeypatch.setattr('pipeline.motion_tracking.body_landmarks',lambda f:([], 'no_body'))
    clip = tmp_path/'pan.avi'
    parcel_film(clip,0.)
    assert measure_tail(clip,1.)['tracks']==[]


def test_linked_actions_carry_energy_across_a_cut_in_the_beat_plan():
    from pipeline.motion_matching import rhythm
    action = shot()
    action['action_beats'][1].update(activity='performance',flow_from_previous='Continues the transfer.')
    timing = rhythm(action)
    for t in (1.-1.e-6,1.,1.+1.e-6):
        assert energy_at(timing,t)==pytest.approx(.18,abs=.0001)
    action['action_beats'][1]['activity']='hold'
    assert energy_at(rhythm(action),1.)==0.


def test_previs_plays_selected_prefix_and_complete_successor_rhythm_at_native_speed(tmp_path,parcel_match):
    from tools.match_previs import render_preview
    preview = tmp_path/'preview.mp4'
    render_preview(tmp_path/'parcel.avi',parcel_match,preview)
    video = cv2.VideoCapture(str(preview))
    try:
        assert video.get(cv2.CAP_PROP_FPS)==24.
        assert video.get(cv2.CAP_PROP_FRAME_COUNT)==120
    finally:
        video.release()


def test_pose_projection_preserves_limb_length_and_quiet_entry(parcel_match):
    track = {'kind':'body','points':{'root':[.3,.4],'neck':[.3,.2]},
             'velocity':{'root':[.1,0.],'neck':[.5,0.]}}
    first = parcel_match['rhythm']
    digest_before = digest(first)
    source = {'video_sha256':'offline','end_seconds':.95}
    with patch('pipeline.motion_matching.measure_tail',return_value=parcel_match['measurement']):
        quiet = plan_match(None,source,shot('deliberate','hold'),cut=1.)
    assert quiet['carry_fraction'] < parcel_match['carry_fraction']
    pos = projected_points(track,.2,quiet)
    assert np.linalg.norm((pos['neck']-pos['root'])*[quiet['measurement']['aspect'],1]) == pytest.approx(.2)
    assert digest(first)==digest_before
    with patch('pipeline.motion_matching.measure_tail',side_effect=AssertionError):
        assert plan_match(None,source,shot(),cut=1.,cached=parcel_match)==parcel_match
        with pytest.raises(ValueError,match='不符'):
            plan_match(None,source,shot('deliberate'),cut=1.,cached=parcel_match)


def test_transport_preserves_native_first_frame_and_full_capacity(original,parcel_match):
    tail,_ = original(kind='official_tail',character=None,box=None,timestamp=6.)
    match = deepcopy(parcel_match)
    match['cut_seconds']=6.08
    match['source_sha256'] = provider_materials.view_execution_capability(tail)['source_sha256']
    execution = {'boundary':'intentional_cut','intent':'successor-v2','motion_match':match}
    first = provider_materials.material_plan([tail],'first_frame',execution=execution)
    assert [item['role'] for item in first['content']]==['first_frame']
    assert first['operation']['motion_match_transport']=='entry_instruction'
    full = provider_materials.material_plan([tail,*[f'https://example.com/{i}.png' for i in range(8)]],
                                             'reference_image',execution=execution)
    assert len(full['content'])==9
    assert full['operation']['motion_match_transport']=='entry_instruction'
    match['cut_seconds']=2.
    with pytest.raises(GenerationReadinessError,match='终点不符'):
        provider_materials.material_plan([tail],'reference_image',execution=execution)
    match['source_sha256']='wrong'
    with pytest.raises(GenerationReadinessError,match='来源不符'):
        provider_materials.material_plan([tail],'reference_image',execution=execution)
