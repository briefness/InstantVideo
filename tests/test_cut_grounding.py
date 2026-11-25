import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.support_witness import CURRENT_POLICY, decode_witnesses
from pipeline.successor_previs import CHANNELS, prepare_control
from tools.blocking_animatic import frame_at
from tools.replay_successor_previs import submitted_inputs, opening_observation


RUN = Path(__file__).resolve().parents[1]/'output/20261119_185412_243135-from-002-from-002-from-002-from-002'


@pytest.mark.skipif(not RUN.exists(),reason='private media')
def test_actual_cut_preserves_partial_performer_and_frozen_history(tmp_path):
    row,req,refs = submitted_inputs(RUN,2)
    shot = row['execution_shot']
    old = shot['successor_previs']
    frozen = RUN/'successor_previs'/(old['sha256']+'.mp4')
    assert req['reference_videos']==[hashlib.sha256(frozen.read_bytes()).hexdigest()]
    kwargs = dict(hosting='quick_tunnel',cast=json.loads((RUN/'storyboard.json').read_text())['characters'],
                  scene_frame=opening_observation(RUN,shot),reference_images=refs)
    assert prepare_control(shot,row['plan']['motion_keys'],tmp_path,cached=old,**kwargs)==old
    score = prepare_control(shot,row['plan']['motion_keys'],tmp_path,**kwargs)['score']
    anchor = score['cut_observation']
    assert set(anchor['subjects'])=={'LING_XIAO','SU_XINGHE'}
    assert anchor['source_sha256']==shot['blocking_origins']['source_sha256']
    assert anchor['subjects']['LING_XIAO']==[.94,0.,1.,.14]
    from pipeline.observed_boundary import assessment_criteria
    key='boundary/physical_progress'
    criterion = assessment_criteria({**shot,'successor_previs':{'score':score}})[key]
    assert criterion['cut_subjects']==['LING_XIAO','SU_XINGHE']
    assert criterion['level_references']=={'SU_XINGHE':'LING_XIAO'}
    from pipeline.support_record import response_body, verify_recorded_proof
    from pipeline.support_witness import decision_schema, output_budget
    candidates = [json.loads(p.read_text()) for p in (RUN/'semantic_reviews/support').glob('*.json')]
    current_sha = hashlib.sha256((RUN/'shots/shot_002.mp4').read_bytes()).hexdigest()
    saved, = [c for c in candidates if key in c['input']['payload']['cases']
              and any(s['video_sha256']==current_sha for s in c['input']['payload']['visual_evidence']['sources'])]
    verify_recorded_proof(saved)
    assert saved['proof']['decisions'][key]['verdict']=='supported'
    payload = saved['input']['payload']
    payload['cases'][key]['requirement_context'].update(criterion)
    assert output_budget(payload)<=8192
    with pytest.raises(ValueError,match='required'):
        decode_witnesses(response_body(saved['response']),payload,wire=True,schema=decision_schema(payload))
    for t in [0.,.25]:
        assert np.any(frame_at(score,t,(480,270))!=frame_at(old['score'],t,(480,270)))
    assert np.array_equal(frame_at(score,.6,(480,270)),frame_at(old['score'],.6,(480,270)))


@pytest.mark.parametrize('subject,sites',[('parcel',['conveyor','loading bay']),('dancer',['upper platform','stage'])])
def test_unobserved_change_cannot_pass_as_general_progress(subject,sites):
    timestamps=[0.,.25,.5]
    manifest={'sources':[{'scope':s,'frames':[{'index':i+1,'timestamp':t} for i,t in enumerate(timestamps)]}
                         for s in ('previous_clip','current_clip')]}
    key='boundary/physical_progress'
    payload=dict(evidence_policy=CURRENT_POLICY, visual_evidence=manifest,cases={
        key:{'requirement_context':{'evidence_scopes':['previous','current'],'cut_subjects':[subject]}}})
    state=dict(sites=sites,previous=1,opening=2,passage='gap')
    row=dict(requirement='fulfilled',issue='none',finding='same cast and task',cut_states={subject:state},
             evidence=['previous_clip:2','previous_clip:3','current_clip:1','current_clip:2'])
    def assess():
        return decode_witnesses({'decisions':{key:row}},payload)[key]['verdict']
    assert assess()=='contradicted'
    state.update(passage='visible')
    assert assess()=='supported'
    row['evidence'].remove('previous_clip:2')
    assert assess()=='unknown'
    state.update(opening=1)
    assert assess()=='supported'
    state.update(opening=0)
    assert assess()=='unknown'
    # A coarse shared site ("the stage") cannot erase a change in level.
    payload['cases'][key]['requirement_context']['level_references']={subject:'partner'}
    state.update(opening=1,previous_level='above',opening_level='level',passage='gap')
    assert assess()=='contradicted'
    state.update(opening_level='unknown')
    assert assess()=='unknown'


@pytest.mark.parametrize('name,mobility',[('parcel','wheeled'),('dancer','bipedal')])
def test_offscreen_entry_uses_visible_scene_and_independent_new_motion(tmp_path,name,mobility):
    frame = tmp_path/'observed.png'
    pixels = np.full((180,320),30,np.uint8)
    cv2.line(pixels,(40,150),(309,55),150,3)
    cv2.circle(pixels,(318,6),19,230,-1)
    assert cv2.imwrite(str(frame),pixels)
    regions = dict(source_sha256=hashlib.sha256(frame.read_bytes()).hexdigest(),items=[
        dict(entity=name,region=[[.93,0],[1,0],[1,.16],[.93,.16]]),
        dict(entity='partner',region=[[.3,.5],[.5,.5],[.5,.9],[.3,.9]])])
    step = dict(actor=name,target='partner',start_seconds=0.,end_seconds=2.,
                effect_at_seconds=1.,reaction_at_seconds=1.5)
    shot = dict(duration=2.,characters=[name,'partner'],action_beats=[step],
                camera={'primary_movement':'tracking'},blocking_origins=regions,spatial_guidance=regions,
                motion_match=dict(source_sha256='a'*64,entry_seconds=.5,
                                  measurement={'aspect':16/9,'tracks':[]},cut_seconds=4.))
    cast = [dict(name=name,mobility=mobility),dict(name='partner',mobility='bipedal')]
    def rehearse(travel):
        row = {k:[0,0] for k in CHANNELS}
        return prepare_control(shot,{'b1':{**row,'travel':travel}},tmp_path,hosting='quick_tunnel',
                               scene_frame=frame,cast=cast)
    a,b = rehearse([3,0]),rehearse([-3,0])
    def decode(control):
        movie=cv2.VideoCapture(str(tmp_path/'successor_previs'/(control['sha256']+'.mp4')))
        try:
            assert movie.get(cv2.CAP_PROP_FRAME_COUNT)==48 and movie.get(cv2.CAP_PROP_FPS)==24
            success,first=movie.read()
            assert success
            return cv2.resize(cv2.cvtColor(first,cv2.COLOR_BGR2GRAY),(320,180))
        finally:
            movie.release()
    first = decode(a)
    assert np.corrcoef(first.flatten(),pixels.flatten())[0,1]>.90
    assert np.abs(first.astype(float)-decode(b)).mean()<2
    assert a['sha256']!=b['sha256']
    assert np.any(frame_at(a['score'],1.,(320,180))!=frame_at(b['score'],1.,(320,180)))
