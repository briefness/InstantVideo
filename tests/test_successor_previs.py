import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest


RUN = Path(__file__).resolve().parents[1]/'output/20261119_131931_947424-from-002'


def test_real_replay_compiles_a_full_length_moving_camera_reference(tmp_path):
    from pipeline.successor_previs import prepare_control, archived_keys
    if not RUN.exists():
        pytest.skip('private original')
    shot = json.loads((RUN/'continuations/shot_002.json').read_text())['execution_shot']
    control = prepare_control(shot, archived_keys(shot), tmp_path)
    path = tmp_path/'successor_previs'/(control['sha256']+'.mp4')
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT)==144
        assert cap.get(cv2.CAP_PROP_FPS)==24
        frames = []
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            frames.append(frame)
        assert all(np.mean(cv2.absdiff(frames[i],frames[i+8]))>.2 for i in (4,43,85,120))
    finally:
        cap.release()


@pytest.mark.parametrize('actors,movement', [
    (('soloist','partner'),'tracking'), (('carriage','pallet'),'pan right')])
def test_later_action_and_camera_have_independent_pixel_effects(tmp_path, actors, movement, monkeypatch):
    from pipeline.successor_previs import prepare_control
    from tools.blocking_animatic import stage_at, frame_at, camera_at
    actor,target = actors
    def region(name, x):
        return dict(entity=name, region=[[x,.4],[x+.2,.4],[x+.2,.8],[x,.8]])
    def beat(start, end):
        return dict(actor=actor,target=target,start_seconds=start,end_seconds=end,
                    effect_at_seconds=start+.5,reaction_at_seconds=start+.75)
    shot = dict(duration=3, camera={'primary_movement':'fixed'}, action_beats=[beat(0,1),beat(1,3)],
        motion_match={'source_sha256':'a'*64,'measurement':{'aspect':1.6,'tracks':[]},'entry_seconds':.2},
        spatial_guidance={'items':[region(actor,.15),region(target,.58)]})
    first = dict(travel=[2,0],gesture=[1,-2],settle=[1,0],reaction=[0,0])
    second = dict(travel=[0,2],gesture=[2,0],settle=[0,1],reaction=[1,0])
    keys = dict(b1=first,b2=second)
    fixed = prepare_control(shot,keys,tmp_path)
    changed = prepare_control(shot,{**keys,'b2':{**second,'travel':[-3,0]}},tmp_path)
    moving = prepare_control({**shot,'camera':{'primary_movement':movement}},keys,tmp_path)
    def frame(control,t):
        return frame_at(control['score'],t,(480,300))
    assert np.array_equal(frame(fixed,.75),frame(changed,.75))
    assert not np.array_equal(frame(fixed,2.75),frame(changed,2.75))
    assert fixed['sha256'] != changed['sha256'] != moving['sha256']
    for control in (fixed,changed,moving):
        roots,ends = stage_at(control['score'],2.75)
        center,_,_ = camera_at(control['score'],2.75,roots,ends)
        if control is moving:
            assert not np.allclose(center,[.5,.5])
            np.testing.assert_allclose(roots[actor],stage_at(fixed['score'],2.75)[0][actor])
            assert not np.array_equal(frame(fixed,2.75)[:30],frame(moving,2.75)[:30])
        else:
            np.testing.assert_allclose(center,[.5,.5])
    with pytest.raises(ValueError,match='逐拍'):
        prepare_control(shot,{'b1':first},tmp_path)
    with pytest.raises(ValueError,match='二维'):
        prepare_control(shot,{**keys,'b2':{**second,'reaction':[0,5]}},tmp_path)
    # Frozen byte recovery does not depend on having the original encoder version installed.
    monkeypatch.setattr('pipeline.successor_previs.encode',lambda *_: pytest.fail('unexpected encoding'))
    assert prepare_control(shot,keys,tmp_path,cached=fixed)==fixed
    movie=tmp_path/'successor_previs'/(fixed['sha256']+'.mp4')
    movie.write_bytes(b'broken cache')
    with pytest.raises(ValueError,match='内容地址'):
        prepare_control(shot,keys,tmp_path,cached=fixed)


def test_hosted_control_never_displaces_original_or_overflows_fast_limits(monkeypatch):
    from pipeline.successor_previs import VERSION
    from pipeline.successor_transport import bind_control
    from pipeline.motion_matching import digest
    from pipeline.readiness import GenerationReadinessError
    sha = '1'*64
    score = dict(version=VERSION,origin='a'*64,duration=6)
    match = dict(source_sha256=score['origin'],rhythm={'duration':6})
    url = 'https://media.example.com/'+sha+'.mp4'
    control=dict(score=score,sha256=sha,score_sha256=digest(score),url=url)
    original=dict(type='video_url',video_url={'url':'https://example.com/original.mp4'},role='reference_video')
    source=dict(content=[original],video_duration=9)
    plan,op=deepcopy(source),{}
    checked=[]
    monkeypatch.setattr('pipeline.successor_transport.verify_reference_video_url',lambda *args:checked.append(args))
    bind_control(plan,op,control,match,'reference_image',live=True)
    assert op['previs_video']=='视频2' and checked==[(url,sha)]
    assert plan['content']==[original,{**original,'video_url':{'url':url}}] and plan['video_duration']==15
    for bad,role in (({**source,'video_duration':9.01},'reference_image'),
                     ({**source,'content':[original]*3},'reference_image'),(source,'first_frame')):
        with pytest.raises(GenerationReadinessError):
            bind_control(deepcopy(bad),{},control,match,role,live=True)
    assert checked==[(url,sha)]


def test_rig_preserves_observed_lengths_under_unreachable_targets():
    from tools.blocking_animatic import pose_at
    body=dict(effector='rw',pose={'rs':[0.,0.],'re':[.05,.12],'rw':[.13,.05]})
    aspect=1.75
    rest=pose_at(body,np.array([.4,.3]),np.zeros(2),aspect)
    for offset in ([-.1,.03],[5.,-.04],[-1.,1.]):
        moved=pose_at(body,np.array([.4,.3]),np.array(offset),aspect)
        for a,b in (('rs','re'),('re','rw')):
            assert np.linalg.norm((moved[a]-moved[b])*[aspect,1.]) == pytest.approx(
                np.linalg.norm((rest[a]-rest[b])*[aspect,1.]))


def test_required_host_rejects_unbound_live_or_legacy_execution(monkeypatch, tmp_path):
    from pipeline.successor_previs import VERSION
    from pipeline.successor_transport import bind_control, submission_materials
    from pipeline.motion_matching import digest
    from pipeline.readiness import GenerationReadinessError
    monkeypatch.setenv('SEEDANCE_PREVIS_HOST','quick_tunnel')
    score=dict(version=VERSION,origin='a'*64,duration=4)
    match=dict(source_sha256=score['origin'],rhythm={'duration':4})
    control=dict(sha256='f'*64, score=score, score_sha256=digest(score),transport='quick_tunnel')
    with pytest.raises(GenerationReadinessError,match='公网地址'):
        bind_control({}, {}, control, match, 'reference_image', live=True)
    with pytest.raises(GenerationReadinessError,match='历史续拍'):
        with submission_materials([], 'reference_image', {'motion_match':match}, tmp_path,strict_generated=True):
            pytest.fail('unbound request reached submission')
    with pytest.raises(GenerationReadinessError,match='原片来源'):
        with submission_materials([], 'reference_image', {'motion_match':match,'successor_previs':control},
                                  tmp_path, strict_generated=True):
            pytest.fail('missing original reached submission')


def test_changed_local_movie_cannot_start_public_lease(tmp_path, monkeypatch):
    from pipeline.readiness import GenerationReadinessError
    from tools.previs_tunnel import quick_tunnel
    monkeypatch.setattr('tools.previs_tunnel.shutil.which',lambda _: '/unused/cloudflared')
    movie=tmp_path/'previs.mp4'
    movie.write_bytes(b'changed')
    with pytest.raises(GenerationReadinessError,match='指纹'):
        with quick_tunnel(movie,'a'*64):
            pytest.fail('modified content published')
