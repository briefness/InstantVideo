import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageChops
from volcenginesdkarkruntime import Ark

from pipeline.provider_materials import material_plan, plan_evidence
from pipeline.provider_operation import execution_intent
from pipeline.readiness import GenerationReadinessError
from pipeline.static_observation import observation_input
from pipeline.successor_previs import prepare_control
from pipeline.successor_transport import video_fingerprints
from tools.preflight_successor_video import PreflightAPI
from tools.replay_successor_previs import (opening_observation, projection_keys,
                                          recompile_recorded_prompt, submitted_inputs)


@pytest.mark.asyncio
@pytest.mark.parametrize('suffix,old_task',[('-from-002'*2,'edit_previs'),('-from-002'*3,'extend_after')])
async def test_both_frozen_failures_recompile_into_one_motion_stream(tmp_path,monkeypatch,suffix,old_task):
    run = Path(__file__).resolve().parents[1]/'output'/('20261119_185412_243135'+suffix)
    if not run.is_dir():
        pytest.skip('private archived run unavailable')
    row, request, images = submitted_inputs(run,2)
    shot = row['execution_shot']
    story = json.loads((run/'storyboard.json').read_text())
    before = material_plan(images,'reference_image',execution=execution_intent(shot))
    assert plan_evidence(before)==request['provenance']['provider_materials']
    assert before['operation']['task']==old_task
    assert video_fingerprints(before)==request['reference_videos']
    keys,_,_ = projection_keys(shot,row['plan']['motion_keys'])
    control = prepare_control(shot,keys,tmp_path,hosting='quick_tunnel',cast=story['characters'],
                              reference_images=images,scene_frame=opening_observation(run,shot))
    sha = control['sha256']
    assert hashlib.sha256((tmp_path/'successor_previs'/(sha+'.mp4')).read_bytes()).hexdigest()==sha
    if old_task=='extend_after':
        assert control['score']['cut_observation']['subjects'] and sha!=shot['successor_previs']['sha256']
        assert control['score']['beats']==shot['successor_previs']['score']['beats']
    url = 'https://example.com/'+sha+'.mp4'
    def verify(url_in,sha_in):
        assert (url_in,sha_in)==(url,sha)
    monkeypatch.setattr('pipeline.successor_transport.verify_reference_video_url',verify)
    intent = execution_intent({**shot,'successor_previs':{**control,'url':url}})
    wire = material_plan(images,'reference_image',execution=intent,live=True,strict_generated=True)
    assert video_fingerprints(wire)==[sha]
    prompt = recompile_recorded_prompt(request,before,wire,shot,story)
    assert 'original video for appearance' not in prompt and 'bound still images for appearance' in prompt
    prior_sha = wire['operation']['source']['source_sha256']
    with pytest.raises(GenerationReadinessError,match='独立动作'):
        material_plan(images,'reference_image',execution={
            **intent,'successor_previs':{**control,'sha256':prior_sha}},strict_generated=True)
    payloads = []
    def capture(req):
        assert req.method=='POST' and req.url.path.endswith('/contents/generations/tasks')
        payloads.append(json.loads(req.content))
        return httpx.Response(200,json={'id':'offline'})
    opts = {k:request[k] for k in ('model','duration','ratio','resolution','generate_audio','return_last_frame')}
    with httpx.Client(transport=httpx.MockTransport(capture)) as http:
        api = PreflightAPI(Ark(api_key='offline',base_url='https://example.invalid/api/v3',http_client=http,max_retries=0))
        result = await api.generate(prompt=prompt,image_urls=images,image_role='reference_image',provider_materials=wire,**opts)
    assert result['status']=='preflight' and len(payloads)==1
    content = payloads[0]['content']
    assert [v['video_url']['url'] for v in content if v['type']=='video_url']==[url]
    imgs = [v['image_url']['url'] for v in content if v['type']=='image_url']
    signed = [b for b in wire['bindings'] if b.get('usage')]
    assert sorted(b['usage'] for b in signed)==['identity','identity','selected_state']
    for binding in signed:
        payload = base64.b64decode(imgs[int(binding['media_label'][2:])-1].split(',')[1],validate=True)
        assert hashlib.sha256(payload).hexdigest()==binding['wire_sha256']
        with Image.open(BytesIO(payload)) as sent, Image.open(images[binding['logical_index']-1]) as source:
            x,y = (sent.width-source.width)//2,(sent.height-source.height)//2
            region = sent.crop((x,y,x+source.width,y+source.height)).convert('RGB')
            assert ImageChops.difference(region,source.convert('RGB')).getbbox() is None
    assert wire['operation']['source']['selected_end_seconds']==shot['motion_match']['cut_seconds']


def test_motion_hidden_in_image_and_changed_observation_are_rejected(tmp_path):
    path = tmp_path/'transport.png'
    frames = [Image.new('RGB',(320,320),c) for c in ('red','blue')]
    frames[0].save(path,save_all=True,append_images=frames[1:])
    with pytest.raises(GenerationReadinessError,match='单帧'):
        observation_input(path,{'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    with pytest.raises(GenerationReadinessError,match='登记像素'):
        observation_input(path,{'image_sha256':'0'*64})
