from pathlib import Path
import json

import pytest

from test_provider_materials import original
from pipeline import provider_materials as materials
from tools.sequence_reuse import measure_reuse


def test_original_reframed_repeat_and_actual_forward_cut():
    shots = Path(__file__).parents[1] / 'output/20261118_202354_606746/shots'
    if not shots.exists():
        pytest.skip('未分发历史原片')
    assert measure_reuse(shots/'shot_001.mp4', shots/'shot_002.mp4', 6, 6)['status'] == 'inconclusive'
    replay = measure_reuse(shots/'shot_002.mp4', shots/'shot_003_rejected_1.mp4', 6, 6)
    assert replay['status'] == 'replayed_prefix'
    assert replay['method'] == 'registered_motion_landmarks'
    assert replay['matched_seconds'] >= 2


@pytest.mark.parametrize('endpoint,anchored', [(6.08, True), (5.2, False)])
def test_state_is_separate_from_motion_only_at_original_end(original, endpoint, anchored):
    state, video = original(kind='selected_state', character=None, timestamp=endpoint-.05, box=None)
    materials.bind_derivation(state, str(video), kind='selected_state', timestamp=endpoint-.05,
                              selected_end_seconds=endpoint)
    identity, _ = original(character='traveler')
    old = {'boundary':'intentional_cut', 'intent':'successor-v1'}
    new = {**old, 'intent':'successor-v2'}
    original_plan = materials.material_plan([state, identity], 'reference_image', execution=old)
    plan = materials.material_plan([state, identity], 'reference_image', execution=new)
    assert plan['content'][:len(original_plan['content'])] == original_plan['content']
    assert plan['bindings'] == original_plan['bindings']
    imgs = [item for item in plan['content'] if item['type'] == 'image_url']
    if anchored:
        assert imgs == [{'type':'image_url', 'role':'reference_image',
                         'image_url':{'url':'https://example.com/official-1.png'}}]
        assert '图片1' in materials.material_prompt('Image 1 provides state', plan).splitlines()[0]
    else:
        assert imgs == []


@pytest.mark.parametrize('mode', ['normal', 'strict'])
def test_formal_reviewer_stops_on_reframed_motion_before_model(tmp_path, mode):
    from types import SimpleNamespace as NS
    from pipeline.review_policy import decide_review
    from pipeline.semantic_review import SemanticTakeReviewer
    root = Path(__file__).parents[1] / 'output/20261118_202354_606746'
    if not root.exists():
        pytest.skip('未分发历史原片')
    def forbidden(**_):
        pytest.fail('已有独立原片反证，不应调用模型')
    reviewer = SemanticTakeReviewer(tmp_path, review_mode=mode, client=NS(chat=NS(completions=NS(create=forbidden))))
    shot = json.loads((root/'continuations/shot_003.json').read_text())['execution_shot']
    prev = json.loads((root/'continuations/shot_002.json').read_text())['execution_shot']
    result = reviewer.review(str(root/'shots/shot_003_rejected_1.mp4'), shot,
        previous_video_path=str(root/'shots/shot_002.mp4'), previous_shot=prev,
        previous_frame_path=str(root/'shots/shot_002_lastframe.jpg'))
    assert not result.action_handoff_valid and not decide_review(result, mode).allowed


def test_registered_motion_requires_more_than_shared_set_or_camera():
    import cv2
    import numpy as np
    from tools.registered_reuse import registered_prefix
    rng = np.random.default_rng(387)
    background = cv2.GaussianBlur(rng.integers(0, 255, (210,370), np.uint8), (3,3), 0)
    sprite = rng.integers(0,255,(46,64),np.uint8)
    def clip(with_motion, reverse=False, lighting=False):
        out = []
        for i in range(16):
            frame = background[4:184, i:i+320].copy()
            if with_motion:
                k = 15-i if reverse else i
                x,y = 25+11*k, 30+int(19*np.sin(k/2))
                frame[y:y+46,x:x+64] = sprite
            if lighting:
                frame = cv2.convertScaleAbs(frame, alpha=1+(i%2)*.05, beta=i)
            out.append(frame)
        return out
    def reframe(sequence):
        return [cv2.resize(f[8:170,13:301], (320,180)) for f in sequence]
    static_pan = clip(False, lighting=True)
    assert registered_prefix(static_pan, reframe(static_pan), 4) is None
    assert registered_prefix(clip(True), reframe(clip(True, reverse=True)), 4) is None


def test_capacity_keeps_all_authored_images(original):
    state, video = original(kind='selected_state', character=None, timestamp=6.03, box=None)
    materials.bind_derivation(state, str(video), kind='selected_state', timestamp=6.03, selected_end_seconds=6.08)
    refs = [state, *(f'https://example.com/art-{i}.jpg' for i in range(9))]
    plan = materials.material_plan(refs, 'reference_image', execution={'boundary':'intentional_cut','intent':'successor-v2'})
    assert len(plan['content']) == 10 and 'endpoint_image' not in plan['operation']


def test_portable_two_moving_objects_survive_reframing_but_not_reversed_time():
    import cv2
    import numpy as np
    from tools.registered_reuse import registered_prefix
    rng = np.random.default_rng(4)
    background = cv2.GaussianBlur(rng.integers(0,255,(180,320),np.uint8), (3,3), 0)
    frames = []
    for i in range(16):
        frame = background.copy()
        for x,y in [(18+i*3,25+i%4*9),(225-i*4,105-i%3*9)]:
            pattern = rng.integers(0,255,(48,58),np.uint8)
            frame[y:y+48,x:x+58] = cv2.GaussianBlur(pattern,(3,3),0)
        frames.append(frame)
    reframed = [cv2.resize(f[8:170,13:301],(320,180)) for f in frames]
    assert registered_prefix(frames, reframed, 4)['matched_seconds'] == 4
    assert registered_prefix(frames, reframed[::-1], 4) is None


@pytest.mark.asyncio
async def test_official_tail_and_dynamic_original_reach_same_sdk_request(original):
    from unittest.mock import Mock
    from test_seedance_api_resume import api_with_fake_tasks
    from pipeline.provider_operation import execution_intent
    state, video = original(kind='selected_state', character=None, timestamp=6.03, box=None)
    materials.bind_derivation(state, str(video), kind='selected_state', timestamp=6.03, selected_end_seconds=6.08)
    image, _ = original(character='lead')
    refs = [state, image]
    execution = execution_intent({'continuity_from_previous':'intentional_cut', 'observed_origin':True,
                                  'endpoint_reference_policy':'official-endpoint-v1'})
    plan = materials.material_plan(refs, 'reference_image', execution=execution)
    api, tasks = api_with_fake_tasks()
    tasks.create = Mock(wraps=tasks.create)
    result = await api.generate(prompt=materials.material_prompt('Image 2 identifies lead.', plan),
        model='doubao-seedance-2.0-fast', image_urls=refs, image_role='reference_image', provider_materials=plan)
    assert result['status'] == 'succeeded' and tasks.created == 1
    assert tasks.create.call_args.kwargs['content'][1:] == plan['content']
