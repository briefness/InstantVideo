import hashlib
import json
from pathlib import Path

import pytest

from pipeline.generator import VideoGenerator
from pipeline.provider_materials import material_plan, plan_evidence
from pipeline.provider_operation import execution_intent
from pipeline.successor_previs import prepare_control
from tools.replay_successor_previs import submitted_inputs, opening_observation, recompile_recorded_prompt
from tools.seedance_api import _provider_failure_payload


PARENT = Path(__file__).resolve().parents[1] / 'output' / ('20261119_185412_243135' + '-from-002'*4)


@pytest.mark.parametrize('summary', ['The dancer crosses the stage.', 'The parcel slides onto the conveyor.'])
def test_motion_observation_describes_history_without_assigning_a_media_role(summary):
    from pipeline.temporal_evidence import POLICY, motion_instruction
    source = {'scope':'previous_tail', 'video_sha256':'a'*64,'start_seconds':1.,'end_seconds':1.5,
              'frames':[{'index':i+1,'timestamp':t,'sha256':'b'*64} for i,t in enumerate([1.,1.5])]}
    shot = {'continuity_evidence':POLICY, 'motion_handoff':{
        'summary':summary,'sample_indices':[1,2],'evidence':{'version':POLICY,'sources':[source]}}}
    legacy = motion_instruction(shot)
    modeled = motion_instruction({**shot,'successor_previs':{
        'score':{'cut_handoff':{'history_source':'observation_only'}}}})
    assert summary in legacy and summary in modeled
    assert 'reference video' in legacy and 'reference video' not in modeled


@pytest.mark.parametrize('code,kind,locus', [
    ('InputTextSensitiveContentDetected.PolicyViolation','copyright_policy','input_text'),
    ('InputVideoSensitiveContentDetected.PolicyViolation','copyright_policy','input_reference'),
    ('OutputVideoSensitiveContentDetected.PrivacyInformation','privacy','output_video'),
    ('OutputAudioSensitiveContentDetected.PolicyViolation','copyright_policy','output_audio'),
    ('OutputVideoSensitiveContentDetected','moderation','output_video'),
])
def test_code_identifies_the_moderation_stage_without_an_english_message(code,kind,locus):
    payload = _provider_failure_payload({'code':code,'message':'审核未通过'})
    assert (payload['error_type'], payload['error_locus'], payload['error_code']) == (kind,locus,code)


@pytest.mark.parametrize('generation,number,expected', [
    (PARENT, 2, 'succeeded'), (PARENT, 3, 'failed'), (PARENT.with_name(PARENT.name+'-from-002'), 2, 'failed'),
])
def test_archived_operands_survive_prompt_recompile(tmp_path, generation, number, expected):
    if not generation.is_dir():
        pytest.skip('private archived run')
    row, request, images = submitted_inputs(generation, number)
    shot = row['execution_shot']
    story = json.loads((generation/'storyboard.json').read_text())
    def compile_plan(current):
        return material_plan(images, 'reference_image', strict_generated=True, execution=execution_intent(current))
    before = compile_plan(shot)
    assert plan_evidence(before) == request['provenance']['provider_materials']
    (sha,) = request['reference_videos']
    assert hashlib.sha256((generation/'successor_previs'/(sha+'.mp4')).read_bytes()).hexdigest() == sha
    result = json.loads((generation/'submission_results'/f'shot_{number:03d}_attempt_001.json').read_text())
    assert result['status'] == expected
    old_prompt = recompile_recorded_prompt(request, before, before, shot, story)
    assert old_prompt == request['prompt']
    assert 'original reference video is motion/identity guidance' in old_prompt
    control = prepare_control(shot, row['plan']['motion_keys'], tmp_path, hosting='quick_tunnel',
                              cast=story['characters'], reference_images=images, scene_frame=opening_observation(generation, shot))
    after = compile_plan({**shot, 'successor_previs':control})
    prompt = recompile_recorded_prompt(request,before,after,shot,story)
    assert before['bindings'] == after['bindings']
    assert len(images) == 4
    assert shot['motion_handoff']['summary'] in prompt
    assert 'original reference video is motion/identity guidance' not in prompt
    assert after['operation']['task'] == 'animate_rehearsal' and after['operation']['previs_video'] == '视频1'


@pytest.mark.parametrize('scene,mode', [('two dancers cross the stage','normal'),('a parcel crosses a conveyor','strict')])
@pytest.mark.asyncio
async def test_reviewed_generation_reports_terminal_policy_once(tmp_path,scene,mode):
    error = _provider_failure_payload({'code':'OutputVideoSensitiveContentDetected.PolicyViolation',
                                       'message':'生成的视频可能涉及版权限制。'})
    assert (error['error_type'], error['error_locus']) == ('copyright_policy','output_video')
    class LocalAPI:
        calls = 0
        supports_last_frame = True
        async def generate(self, **kwargs):
            self.calls += 1
            return {'status':'failed', **error, 'provider_task_id':'offline-task'}
    gen = VideoGenerator(str(tmp_path), review_mode=mode)
    gen.api = LocalAPI()
    shot = {'shot_id':1,'duration':5,'prompt_en':scene}
    result = await gen._generate_single_shot(shot,None,None,{'resolution':'480p','shots':[shot]})
    assert gen.api.calls == 1 and result.status == 'failed'
    assert result.provider_error_code == error['error_code']
    assert any('版权' in note for note in result.errors)
    assert all('澄清重试' not in note for note in result.errors)
