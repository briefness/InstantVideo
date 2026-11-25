import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]/'output/20261119_185412_243135'


@pytest.mark.skipif(not ROOT.is_dir(),reason='private original media')
def test_signed_two_reference_failure_replays_as_articulated_cast(tmp_path):
    from tools.replay_successor_previs import replay, submitted_inputs
    record,request,_ = submitted_inputs(ROOT,2)
    old = record['execution_shot']['successor_previs']
    paths = (ROOT/'shots/shot_001.mp4',ROOT/'successor_previs'/(old['sha256']+'.mp4'))
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == request['reference_videos']
    assert {b['kind'] for b in old['score']['bodies'].values()} == {'object'}
    out = tmp_path/'new'
    replay(ROOT,2,out)
    d = json.loads((out/'comparison.json').read_text())
    score = d['control']['score']
    assert set(score['bodies']) == {'SU_XINGHE','LING_XIAO'}
    for body in score['bodies'].values():
        assert body['kind']=='body' and body['rig']['measured_joints']==[]
        assert {'rw','lw','lf','rf'} <= body['pose'].keys()
    assert d['submitted_operation']['previs_video']=='视频2'
    assert d['offline_operation']['previs_video']=='视频1'
    assert d['original_replay']['matched_seconds']>=5
    assert score['beats']==old['score']['beats'] or [
        (b['actor'],b['keys'],b.get('performance_bias')) for b in score['beats']
    ] == [(b['actor'],b['keys'],b.get('performance_bias')) for b in old['score']['beats']]
    clip = cv2.VideoCapture(str(out/'previs.mp4'))
    try:
        assert clip.get(cv2.CAP_PROP_FRAME_COUNT)==144 and clip.get(cv2.CAP_PROP_FPS)==24
    finally:
        clip.release()

    from tools.blocking_animatic import BONES, performing_body, stage_at
    # This take has a high travelling performer. Check the projected body itself,
    # not just the centres and the existence of joint names in the record.
    t = 2.3
    roots, gestures = stage_at(score,t)
    previous,_ = stage_at(score,t-1/24)
    name = 'LING_XIAO'
    body = score['bodies'][name]
    animated = performing_body(body,roots[name],previous[name],gestures[name],score['aspect'],1/24)['pose']
    camera_units = np.array([score['aspect'],1.])
    for parent,child in BONES:
        original_length = np.linalg.norm(np.subtract(body['pose'][child],body['pose'][parent])*camera_units)
        assert np.linalg.norm((animated[child]-animated[parent])*camera_units)==pytest.approx(original_length)
    for joint in ('neck','rk','lf'):
        assert np.linalg.norm(animated[joint]-body['pose'][joint])>1.e-4

    # Recovering an already submitted take must still reproduce its actual second input.
    from pipeline.successor_previs import prepare_control
    assert prepare_control(record['execution_shot'],record['plan']['motion_keys'],
                           tmp_path/'recovered',cached=old) == old


def rehearsal(tmp_path, names, mobility, commands, camera='fixed', contact=False):
    from pipeline.successor_previs import CHANNELS, prepare_control
    actor,partner = names
    shot = dict(duration=2,characters=list(names),camera={'primary_movement':camera},
                motion_match=dict(source_sha256='b'*64,entry_seconds=0,
                                  measurement={'aspect':1.6,'tracks':[]}),
                spatial_guidance={'items':[dict(entity=n,region=[[x,.3],[x+.18,.72]])
                                           for n,x in zip(names,[.2,.58])]},
                action_beats=[dict(actor=actor,target=partner,start_seconds=0,end_seconds=2,
                                   effect_at_seconds=1,reaction_at_seconds=1.5,
                                   interaction_geometry={'must_share_frame':True,
                                       'interaction_mode':'direct_contact' if contact else 'none'})])
    cast = [dict(name=n,mobility=m) for n,m in zip(names,mobility)]
    keys = {'b1':{**{k:[0,0] for k in CHANNELS},**commands}}
    control = prepare_control(shot,keys,tmp_path,cast=cast)
    video = cv2.VideoCapture(str(tmp_path/'successor_previs'/(control['sha256']+'.mp4')))
    try:
        assert video.get(cv2.CAP_PROP_FPS)==24
        frames = []
        for index in range(48):
            ok,frame = video.read()
            assert ok
            if index in (0,12,24,36,47):
                frames.append(frame)
        return control['score'],frames
    finally:
        video.release()


def test_duet_partner_and_lens_are_independently_visible_in_encoded_movie(tmp_path):
    from tools.blocking_animatic import COLORS
    names = ('dancer','partner')
    commands = dict(travel=[3,0],gesture=[2,-3],partner=[-3,-4])
    def duet(keys, camera='fixed'):
        return rehearsal(tmp_path,names,('bipedal','bipedal'),keys,camera,contact=True)
    score, dance = duet(commands)
    _, passive = duet({**commands,'partner':[0,0]})
    _, pan = duet(commands,'pan right')
    assert {move['entity'] for move in score['staging_adjustments']}=={'dancer'}
    def mask(frame,index):
        return np.max(np.abs(frame.astype(int)-COLORS[index]),axis=2)<42
    # The comparison clip differs only in the partner's performance. Look at the
    # decoded actors separately, allowing H.264 noise around a moving contour.
    actor_diff = np.count_nonzero(mask(dance[2],0)^mask(passive[2],0))
    partner_diff = np.count_nonzero(mask(dance[2],1)^mask(passive[2],1))
    assert partner_diff>150 and partner_diff>5*actor_diff
    assert np.mean(cv2.absdiff(dance[0],pan[0]))<1
    # At half a second the first background grid line is still in view.
    # A right pan moves it left; the fixed-camera take keeps it in place.
    def left_grid_line(frame):
        return np.where(frame[30:45,:,0].mean(axis=0)>47)[0][0]
    assert left_grid_line(dance[1])==left_grid_line(dance[0])
    assert left_grid_line(pan[0])-left_grid_line(pan[1])==pytest.approx(pan[0].shape[1]*.025,abs=2)


def test_stationary_presenter_and_moving_cart_keep_independent_forms(tmp_path):
    score,frames = rehearsal(tmp_path,('cart','presenter'),('wheeled','bipedal'),
                             {'travel':[3,0]})
    from tools.blocking_animatic import COLORS
    assert score['bodies']['cart']['kind']=='object' and 'rig' not in score['bodies']['cart']
    assert score['bodies']['presenter']['kind']=='body' and not score['staging_adjustments']
    def centroid(frame,color):
        y,x=np.where(np.max(np.abs(frame.astype(int)-color),axis=2)<42)
        assert len(x)>100
        return np.array([x.mean(),y.mean()])
    for index, color in enumerate(COLORS[:2]):
        delta = centroid(frames[-1],color)-centroid(frames[0],color)
        if index==0:
            assert delta[0]>20
        else:
            assert np.linalg.norm(delta)<1


def test_quiet_endpoint_keeps_observed_joints_without_velocity(monkeypatch):
    from pipeline import motion_tracking
    from pipeline.performance_rig import bind_rigs
    from pipeline.successor_previs import observed_bodies
    pose = {'root':[.31,.6],'rw':[.4,.42],'neck':[.32,.37]}
    monkeypatch.setattr(motion_tracking,'body_landmarks',lambda frame:([pose],'offline-fixture'))
    frames = [np.zeros((100,160,3),np.uint8)]*3
    monkeypatch.setattr(motion_tracking,'tail_frames',lambda *_:(frames,[0,.1,.2]))
    measurement = motion_tracking.measure_tail(None,.2)
    assert measurement['tracks']==[] and measurement['endpoint_poses']==[pose]
    shot = dict(characters=['reader'],action_beats=[],
                motion_match={'measurement':measurement},
                spatial_guidance={'items':[dict(entity='reader',region=[[.17,.2],[.49,.84]])]})
    bodies = observed_bodies(shot)
    bind_rigs(shot,bodies,[dict(name='reader',mobility='unspecified')],())
    body = bodies['reader']
    assert body['rig']['measured_joints']==sorted(pose) and body['velocity']==[0,0]
    for name,point in pose.items():
        np.testing.assert_allclose(np.add(body['root'],body['pose'][name]),point)
