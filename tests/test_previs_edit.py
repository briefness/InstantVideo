import hashlib
import json
from pathlib import Path

import pytest

from pipeline.provider_materials import material_plan, material_prompt, plan_evidence
from pipeline.provider_operation import execution_intent
from pipeline.successor_previs import CHANNELS, prepare_control
from pipeline.successor_transport import video_fingerprints
from test_provider_materials import original


RUN = Path(__file__).resolve().parents[1]/'output/20261119_185412_243135-from-002'


@pytest.mark.skipif(not RUN.exists(), reason='private Fast submission')
def test_rejected_take_archival_recovery_and_new_edit_operands(tmp_path):
    from tools.replay_successor_previs import submitted_inputs
    row, request, refs = submitted_inputs(RUN,2)
    shot = row['execution_shot']
    old = shot['successor_previs']
    before = material_plan(refs,'reference_image',execution=execution_intent(shot))
    assert plan_evidence(before)==request['provenance']['provider_materials']
    source = RUN/'shots/shot_001.mp4'
    prior_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    assert request['reference_videos']==[prior_sha,old['sha256']]
    cast = json.loads((RUN/'storyboard.json').read_text())['characters']
    control = prepare_control(shot,row['plan']['motion_keys'],tmp_path,hosting='quick_tunnel',
                              cast=cast,reference_images=refs)
    after = material_plan(refs,'reference_image',execution=execution_intent({**shot,'successor_previs':control}))
    op = after['operation']
    assert op['task']=='edit_previs'
    assert op['source']['media_label']=='视频2' and op['previs_video']=='视频1'
    assert op['source']['timestamp']==before['operation']['source']['timestamp']
    assert [v for v in after['content'] if v['type']=='video_url'][1:] == [
        v for v in before['content'] if v['type']=='video_url'][:1]
    assert [v for v in after['content'] if v['type']=='image_url']==[
        v for v in before['content'] if v['type']=='image_url']
    assert [b.get('observation_sha256') for b in before['bindings']]==[
        b.get('observation_sha256') for b in after['bindings']]
    assert after['video_duration']==before['video_duration']
    assert '严格编辑视频1' in material_prompt('Image 1',after)
    assert control['sha256']==old['sha256'] and video_fingerprints(after)==[old['sha256'],prior_sha]
    from tools.replay_successor_previs import recompile_recorded_prompt
    story = json.loads((RUN/'storyboard.json').read_text())
    lowered = recompile_recorded_prompt(request,before,after,shot,story)
    assert '入场时衣袂被夜风扬起' in request['prompt'] and '入场时衣袂被夜风扬起' not in lowered
    assert all(f'{mark}对应{name}' in lowered for name,mark in op['performer_marks'].items())


@pytest.mark.parametrize('names,mobility,boundary',[
    (('performer','partner'),('bipedal','bipedal'),'intentional_cut'),
    (('cart','presenter'),('wheeled','bipedal'),'seamless')])
def test_rehearsal_owns_edit_time_for_different_staging(tmp_path,original,names,mobility,boundary):
    from pipeline.motion_matching import VERSION
    from pipeline.provider_materials import bind_derivation
    tail,video = original(kind='selected_state',character=None,box=None,timestamp=3.95)
    bind_derivation(tail,str(video),kind='selected_state',timestamp=3.95,selected_end_seconds=4.)
    source = hashlib.sha256(video.read_bytes()).hexdigest()
    match = dict(version=VERSION,source_sha256=source,entry_seconds=0,cut_seconds=4.,
                 source_observation_seconds=3.95,measurement={'aspect':1.6,'tracks':[]},rhythm={'duration':2})
    shot = dict(duration=2,motion_match=match,continuity_from_previous=boundary,
                characters=list(names),action_beats=[dict(actor=names[0],target=names[1],start_seconds=0,end_seconds=2)],
                spatial_guidance={'items':[dict(entity=n,region=[[x,.3],[x+.2,.7]])
                                           for n,x in zip(names,(.15,.57))]})
    row = {k:[0,0] for k in CHANNELS}
    control = prepare_control(shot,{'b1':{**row,'travel':[2,0]}},tmp_path,hosting='quick_tunnel',
                              cast=[dict(name=n,mobility=m) for n,m in zip(names,mobility)])
    # Use a separate original as an identity reference. The selected-state video
    # is then third on the wire and its locator must follow it.
    identity,other = original(number=2,character=names[1])
    plan = material_plan([identity,tail],'reference_image',execution=execution_intent({**shot,'successor_previs':control}))
    op = plan['operation']
    assert op['task']=='edit_previs' and op['source']['media_label']=='视频3'
    assert op['source']['selected_end_seconds']==4. and op['camera_boundary']==(
        'continuous_camera' if boundary=='seamless' else 'cut_to_current_shot')
    assert video_fingerprints(plan)==[control['sha256'],hashlib.sha256(other.read_bytes()).hexdigest(),source]
    assert [b['media_label'] for b in plan['bindings']]==['视频2','视频3']
    text=material_prompt('Image 2',plan)
    assert '视频3在3.950秒' in text and all(n in text for n in names)
    assert control['score']['bodies'][names[0]]['kind']==('object' if mobility[0]=='wheeled' else 'body')
    from pipeline.provider_operation import render_cast
    cast = {'characters':[{'name':n,'description':'walks in','mobility':m} for n,m in zip(names,mobility)]}
    projected = render_cast(cast,plan)['characters']
    assert projected==[cast['characters'][0],{'name':names[1],'mobility':mobility[1]}]
    assert all(c['description']=='walks in' for c in cast['characters'])


@pytest.mark.skipif(not RUN.exists(), reason='private Fast submission')
def test_archived_fast_wire_serialization_without_network(tmp_path,monkeypatch):
    import asyncio
    from contextlib import contextmanager
    from tools import preflight_successor_video as pf
    from pipeline import provider_materials as media
    from tools.replay_successor_previs import submitted_inputs
    from pipeline.provider_materials import _source
    row,request,refs=submitted_inputs(RUN,2)
    receipt=_source(refs[0])[1]
    # Replay at submission time. Only substitute the external media hosts;
    # the real SDK serializes the request into the preflight HTTP transport.
    monkeypatch.setattr(media.time,'time',lambda:receipt['created_at']+30)
    monkeypatch.setenv('SEEDANCE_PREVIS_HOST','quick_tunnel')
    monkeypatch.delenv('SEEDANCE_PREVIS_PUBLIC_DIR',raising=False)
    monkeypatch.delenv('SEEDANCE_PREVIS_PUBLIC_URL',raising=False)
    @contextmanager
    def offline_lease(path,sha):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        yield 'https://example.com/'+sha+'.mp4'
    monkeypatch.setattr('tools.previs_tunnel.quick_tunnel',offline_lease)
    monkeypatch.setattr('pipeline.successor_transport.verify_reference_video_url',
                        lambda url,sha: url==f'https://example.com/{sha}.mp4' or pytest.fail('wrong plate'))
    def original_size(url,sha):
        assert url==receipt['video_url'] and sha==request['reference_videos'][0]
        return (RUN/'shots/shot_001.mp4').stat().st_size
    monkeypatch.setattr(pf,'verify_original',original_size)
    from pipeline.film_crew import character_rhythm_instruction, character_rhythm_projection
    directive = character_rhythm_instruction(character_rhythm_projection(row['execution_shot']))
    assert directive
    transport = pf.httpx.MockTransport
    def inspect_serialized_request(offline_handler):
        def capture(request):
            body = json.loads(request.content)
            assert any(directive in item['text'] for item in body['content'] if item['type'] == 'text')
            return offline_handler(request)
        return transport(capture)
    monkeypatch.setattr(pf.httpx, 'MockTransport', inspect_serialized_request)
    result=asyncio.run(pf.preflight(RUN,2,tmp_path/'sdk'))
    assert result['captured_http_requests']==1 and result['remote_video_submissions']==0
    assert [v['sha256'] for v in result['video_references']]==request['reference_videos'][::-1]


@pytest.mark.asyncio
@pytest.mark.skipif(not RUN.exists(), reason='private Fast submission')
async def test_normal_revision_builds_edit_before_budget_reservation(tmp_path,monkeypatch):
    from contextlib import contextmanager
    import shutil
    import socket
    from types import SimpleNamespace
    from pipeline import provider_materials as media
    from pipeline.orchestrator import VideoPipeline
    from pipeline.shot_revision import prepare_revision
    from pipeline.run_state import RunWorkspace
    from test_full_production_flow import completion
    parent = tmp_path/'parent'
    shutil.copytree(RUN,parent)
    child = prepare_revision(parent,2,3)
    raw = json.loads(next((RUN/'continuations/responses/shot_002').glob('*.json')).read_text())
    proposal = json.loads(raw['response']['choices'][0]['content'])
    # New authoring response fixture. Archived responses are exercised byte-for-byte above.
    proposal['motion_keys'] = {k:{**v,'actor_pose':[0,0],'response_pose':[0,0]}
                               for k,v in proposal['motion_keys'].items()}
    monkeypatch.setattr('pipeline.continuation.OpenAI',lambda **_:SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_:completion(proposal)))))
    def offline(*args,**kwargs):
        pytest.fail('unexpected external call')
    monkeypatch.setattr(socket.socket,'connect',offline)
    monkeypatch.setattr('pipeline.semantic_review.OpenAI',offline)
    receipt = media._read(media.receipt_path(parent/'shots/shot_001.mp4'))
    monkeypatch.setattr(media,'time',SimpleNamespace(time=lambda:receipt['created_at']+30))
    monkeypatch.setenv('SEEDANCE_PREVIS_HOST','quick_tunnel')
    @contextmanager
    def lease(path,sha):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        yield 'https://example.com/'+sha+'.mp4'
    monkeypatch.setattr('tools.previs_tunnel.quick_tunnel',lease)
    monkeypatch.setattr('pipeline.successor_transport.verify_reference_video_url',
                        lambda url,sha:url==f'https://example.com/{sha}.mp4' or pytest.fail('wrong lease'))
    class BeforePayment(BaseException):
        pass
    def stop(workspace,shot_id):
        assert shot_id==2 and workspace.options.delivery_mode=='normal'
        raise BeforePayment()
    monkeypatch.setattr(RunWorkspace,'reserve_paid_take',stop)
    with pytest.raises(BeforePayment):
        await VideoPipeline.from_workspace(child).run()
    draft=media._read(child/'submission_requests/shot_002_attempt_001.json')
    archived=media._read(RUN/'submission_requests/shot_002_attempt_001.json')
    plan=draft['provenance']['provider_materials']
    assert draft['model']==archived['model'] and draft['reference_videos']==[plan['execution']['successor_previs']['sha256']]
    assert plan['operation']['source']['source_sha256']==archived['reference_videos'][0]
    assert all(b['media_type']=='image_url' for b in plan['bindings'] if 'observation_sha256' in b)
    assert plan['operation']['task']=='animate_rehearsal' and '入场时衣袂被夜风扬起' not in draft['prompt']
    assert not RunWorkspace.resume(child).manifest.paid_take_budget.reservations
