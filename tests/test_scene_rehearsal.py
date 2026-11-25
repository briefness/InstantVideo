import hashlib

import cv2
import numpy as np
import pytest

from pipeline.successor_previs import CHANNELS, prepare_control
from tools.blocking_animatic import frame_at


@pytest.mark.parametrize('actor,receiver,mobility',[('dancer','partner','bipedal'),('parcel','worker','wheeled')])
def test_scene_and_response_have_separate_pixel_controls(tmp_path,actor,receiver,mobility):
    frame = tmp_path/'endpoint.png'
    original = np.zeros((180,320,3),np.uint8)
    original[90:] = (40,120,80)
    assert cv2.imwrite(str(frame),original)
    sha = hashlib.sha256(frame.read_bytes()).hexdigest()
    layout = dict(source_sha256=sha,items=[dict(entity=k,region=[[x,.3],[x+.2,.75]])
                  for k,x in [(actor,.1),(receiver,.6)]])
    shot = dict(duration=2,characters=[actor,receiver],camera={'primary_movement':'fixed'},
                spatial_guidance=layout,blocking_origins=layout,
                motion_match=dict(source_sha256='a'*64,entry_seconds=0,measurement={'aspect':16/9,'tracks':[]}),
                action_beats=[dict(actor=actor,target=receiver,start_seconds=0,end_seconds=2,
                                   effect_at_seconds=.5,reaction_at_seconds=1.5)])
    cast = [dict(name=actor,mobility=mobility),dict(name=receiver,mobility='bipedal')]
    row = {channel:[0,0] for channel in CHANNELS}
    def compile(response):
        return prepare_control(shot,{'b1':{**row,'response_pose':response}},tmp_path,
                               scene_frame=frame,cast=cast)['score']
    neutral, active = compile([0,0]),compile([-3,3])
    assert active['scene_plate']['source_sha256']==sha
    for time in [0,.5]:
        np.testing.assert_array_equal(frame_at(active,time,(320,180)),frame_at(neutral,time,(320,180)))
    a,b = (frame_at(score,1.5,(320,180)) for score in [active,neutral])
    assert (a!=b).any(axis=2).sum()>100
    neutral_pixels = frame_at(neutral,0,(320,180))
    assert neutral_pixels[20,10].tolist()!=neutral_pixels[155,10].tolist()
    frame.write_bytes(b'changed')
    with pytest.raises(ValueError,match='指纹'):
        compile([0,0])


@pytest.mark.parametrize('cut,expected',[(6.,'extend_after'),(3.,'generate_successor')])
def test_same_complete_inputs_route_by_source_time(cut,expected):
    from pipeline.motion_matching import digest
    from pipeline.provider_operation import compile_operation, operation_prefix
    from pipeline.successor_transport import bind_control, video_fingerprints
    prior,plate = 'a'*64,'b'*64
    binding = dict(usage='selected_state',logical_index=1,media_type='video_url',media_label='视频2',
                   timestamp=cut-.05,selected_end_seconds=cut,source_duration=6.04,source_fps='24/1',
                   source_task_id='fixture',source_sha256=prior)
    op = compile_operation([binding],dict(intent='successor-v2',boundary='intentional_cut'))
    original = dict(type='video_url',role='reference_video',video_url={'url':'https://original.example/clip'})
    plan = dict(bindings=[binding],content=[original],video_duration=6.04)
    score = dict(version='successor-blocking-v3',origin=prior,duration=5,render_operation='successor_timeline',
                 performer_marks={'subject':0},bodies={'subject':{}})
    control = dict(score=score,sha256=plate,score_sha256=digest(score),transport='quick_tunnel')
    bind_control(plan,op,control,dict(source_sha256=prior,rhythm={'duration':5}),'reference_image',live=False)
    assert op['task']==expected and op['timeline']['source_cut_seconds']==cut
    assert op['timeline']['new_range_seconds']==[0,5]
    plan.update(operation=op,execution={'successor_previs':control})
    assert video_fingerprints(plan)==[plate,prior] and plan['content'][1]==original
    assert ('向后延长视频2' in operation_prefix(op))==(expected=='extend_after')


def test_new_authoring_and_archived_path_use_their_own_contract():
    from pipeline.successor_previs import PATH_CHANNELS,keys_schema,validate_keys
    old = {'b1':{k:[0,0] for k in PATH_CHANNELS}}
    validate_keys(old,1,path_only=True)
    required = keys_schema(1)['properties']['b1']['required']
    assert set(required)-old['b1'].keys()=={'actor_pose','response_pose'}
    with pytest.raises(ValueError):
        validate_keys(old,1)


def test_clear_contact_preserves_pair_midpoint_and_only_applies_to_allocated_beats():
    from tools.scene_rehearsal import separate_contact
    def performer(x):
        return dict(size=[.2,.4],root=[x,.5],
                    pose={k:[dx,0] for k,dx in [('ls',-.05),('rs',.05),('le',-.08),('re',.08)]})
    beat = dict(actor='a',target='b',start=1,accent=1.5,react=1.75,end=2)
    score = dict(bodies={'a':performer(.2),'b':performer(.7)},beats=[beat],duration=2)
    for clear,t,gap in [(False,1.5,0.),(True,.5,0.),(True,1.5,.16)]:
        beat['clear_contact'] = clear
        roots = {name:np.array([.5,.5]) for name in ('a','b')}
        separate_contact(score,roots,t)
        assert (roots['b']-roots['a'])[0]==pytest.approx(gap)
        np.testing.assert_allclose((roots['a']+roots['b'])/2,[.5,.5])
