"""固定身份基准不能兼任不断重放的动作历史；只从已接受观察推进。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.generator import VideoGenerator, ShotResult
from pipeline.semantic_review import SemanticReview
from pipeline import provider_materials as media
from test_provider_materials import original


@pytest.fixture
def crops(monkeypatch):
    monkeypatch.setattr('tools.ffmpeg_ops.get_video_duration', lambda _: 6.)
    def extract(video, path, timestamp=None):
        value = hashlib.sha256(Path(video).read_bytes()).digest()[0]
        frame = np.zeros((200, 240, 3), dtype=np.uint8)
        frame[:, :120] = (value, 200, 40)
        frame[:, 120:] = (50, value, 220)
        cv2.imwrite(str(path), frame)
    monkeypatch.setattr('pipeline.generator.extract_frame', extract)
    return ((0., 0., .5, 1.), (.5, 0., 1., 1.))


@pytest.mark.parametrize('names', [('mother', 'daughter'), ('dancer', 'partner'), ('rescuer', 'hiker')])
def test_next_input_uses_recent_observation_but_review_anchor_is_immutable(tmp_path, original, crops, names):
    generator = VideoGenerator(str(tmp_path / 'run'))
    _, first = original(1)
    tail, second = original(2, kind='selected_state', character=None, timestamp=5.95, box=None)
    boxes = dict(zip(names, crops))
    generator._register_identity_crops(shot_id=1, video_path=str(first), crop_boxes=boxes)
    anchors = dict(generator.character_refs)
    frozen = {name: Path(path).read_bytes() for name, path in anchors.items()}
    generator._register_identity_crops(shot_id=2, video_path=str(second), crop_boxes=boxes)
    shot = dict(shot_id=3, characters=list(names), scene_id='same', continuity_from_previous='intentional_cut')
    refs, role = generator._build_image_refs(shot, tail, dict(scene_id='same'))
    plan = media.material_plan(refs, role, live=True)
    assert [c['video_url']['url'] for c in plan['content']] == ['https://example.com/original-2.mp4']
    assert len(plan['bindings']) == 3
    assert all(name in binding['label'] for name, binding in zip(names, plan['bindings'][1:]))
    assert generator.character_refs == anchors
    assert all(Path(anchors[name]).read_bytes() == frozen[name] for name in names)
    assert generator._generation_provenance(shot, refs, role)['identity_bindings'] == [
        {'image_index': 2, 'character': names[0]}, {'image_index': 3, 'character': names[1]}]
    # 正式恢复按已接受镜头顺序重放裁剪记录，无额外模型调用。
    restored = VideoGenerator(str(tmp_path / 'run'))
    for number, video in [(1, first), (2, second)]:
        restored._register_identity_crops(shot_id=number, video_path=str(video), crop_boxes=boxes)
    assert restored._build_image_refs(shot, tail, dict(scene_id='same')) == (refs, role)


@pytest.mark.asyncio
async def test_known_identities_are_observed_again_but_compared_with_fixed_anchor(tmp_path, original, crops):
    generator = VideoGenerator(str(tmp_path / 'run'))
    _, first = original(1)
    generator._register_identity_crops(shot_id=1, video_path=str(first), crop_boxes={'lead': crops[0]})
    captured = {}
    class Reviewer:
        def review(self, video, shot, **kwargs):
            captured.update(kwargs)
    generator.semantic_reviewer = Reviewer()
    await generator._review_take(str(first), {'shot_id': 2, 'characters': ['lead']},
        storyboard={'characters': [{'name': 'lead', 'reference_mode': 'identity'}]})
    assert captured['identity_crop_entities'] == ['lead']
    assert captured['identity_reference_paths'] == [generator.character_refs['lead']]


def test_rejected_identity_cannot_advance_reference(tmp_path, original, crops):
    generator = VideoGenerator(str(tmp_path / 'run'), review_mode='normal')
    _, first = original(1)
    _, second = original(2)
    generator._register_identity_crops(shot_id=1, video_path=str(first), crop_boxes={'lead': crops[0]})
    shot = {'shot_id': 2, 'characters': ['lead']}
    before = generator._build_image_refs(shot, None)
    rejected = SemanticReview(accepted=False, identity_continuity_valid=False,
        required_entities_visible={'lead': True}, action_geometry_valid=True, primary_action_completed=True,
        identity_crop_boxes={'lead': crops[0]}, observed_end_state={'location':'hall','subject':'lead','action_phase':'walking'})
    assert not generator._admit_review(ShotResult(2), rejected, shot, str(second), [], None)
    assert generator._build_image_refs(shot, None) == before


@pytest.mark.parametrize('box', [None, [], [0, 0, .05, .05], [0, 0, float('nan'), 1], [False, 0, .5, 1]])
def test_missing_or_invalid_observation_retains_last_reliable_identity(tmp_path, original, crops, box):
    generator = VideoGenerator(str(tmp_path / 'run'))
    _, first = original(1)
    _, second = original(2)
    generator._register_identity_crops(shot_id=1, video_path=str(first), crop_boxes={'lead': crops[0]})
    shot = {'shot_id': 3, 'characters': ['lead']}
    before = generator._build_image_refs(shot, None)
    generator._register_identity_crops(shot_id=2, video_path=str(second), crop_boxes={'lead': box})
    assert generator._build_image_refs(shot, None) == before


def test_registration_is_idempotent_and_duplicate_characters_cannot_share_observation(tmp_path, original, crops):
    generator = VideoGenerator(str(tmp_path / 'run'))
    _, first = original(1)
    _, second = original(2)
    boxes = {'lead': crops[0], 'partner': crops[1]}
    shot = {'shot_id': 3, 'characters': list(boxes)}
    for number, video in [(1, first), (2, second)]:
        generator._register_identity_crops(shot_id=number, video_path=str(video), crop_boxes=boxes)
        before = generator._build_image_refs(shot, None)
        generator._register_identity_crops(shot_id=number, video_path=str(video), crop_boxes=boxes)
        assert generator._build_image_refs(shot, None) == before
    generator._register_identity_crops(shot_id=2, video_path=str(second), crop_boxes={'partner': crops[0]})
    assert generator._build_image_refs(shot, None) == before


@pytest.mark.parametrize('damage', ['missing', 'changed'])
def test_selected_observation_corruption_does_not_silently_fall_back(tmp_path, original, crops, damage):
    from pipeline.readiness import GenerationReadinessError
    generator = VideoGenerator(str(tmp_path / 'run'))
    for i in (1, 2):
        _, video = original(i)
        generator._register_identity_crops(shot_id=i, video_path=str(video), crop_boxes={'lead': crops[0]})
    shot = {'shot_id': 3, 'characters': ['lead']}
    paths, _ = generator._build_image_refs(shot, None)
    path = Path(paths[0])
    if damage == 'missing':
        path.unlink()
    else:
        path.write_bytes(b'changed')
    with pytest.raises(GenerationReadinessError):
        generator._build_image_refs(shot, None)


@pytest.mark.parametrize('history', ['receipt', 'request', 'pending'])
def test_historical_run_keeps_original_reference_policy(tmp_path, original, crops, history):
    root = tmp_path / 'run'
    root.mkdir()
    if history != 'pending':
        folder = root / ('shots' if history == 'receipt' else 'submission_requests')
        folder.mkdir()
        (folder / ('shot_001_generation.json' if history == 'receipt' else 'shot_001_attempt_001.json')).write_text('{}')
    generator = VideoGenerator(str(root), resume_tasks={2: {'task_id':'offline'}} if history == 'pending' else None)
    assert not generator.identity_observations.enabled
    for i in (1, 2):
        _, video = original(i)
        generator._register_identity_crops(shot_id=i, video_path=str(video), crop_boxes={'lead': crops[0]})
    paths, _ = generator._build_image_refs({'shot_id':3, 'characters':['lead']}, None)
    assert paths == [generator.character_refs['lead']]
    assert not VideoGenerator(str(root)).identity_observations.enabled


def test_nested_observation_without_official_source_is_not_uploaded(tmp_path):
    from pipeline.readiness import GenerationReadinessError
    path = tmp_path / 'character_refs/observations/source/lead.jpg'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'untracked observation')
    with pytest.raises(GenerationReadinessError, match='缺少官方'):
        media.material_plan([str(path)], 'reference_image', strict_generated=True)


@pytest.mark.asyncio
async def test_generator_passes_every_submitted_reference_source_to_review(tmp_path, original):
    from pipeline.provider_operation import execution_intent
    from types import SimpleNamespace
    generator = VideoGenerator(str(tmp_path / 'run'))
    anchor, first = original(1, character='lead')
    tail, second = original(2, kind='selected_state', character=None, timestamp=5.95, box=None)
    shot = {'shot_id': 3, 'characters': ['lead'], 'continuity_evidence': 'temporal-window-v1',
            'observed_origin': {'version': 'observed-origin-v1'}, 'continuity_from_previous':'intentional_cut'}
    generator.character_refs['lead'] = anchor
    plan = media.material_plan([tail, anchor], 'reference_image', execution=execution_intent(shot))
    path = tmp_path / 'current.mp4'
    path.with_name('current_generation.json').write_text(json.dumps({'provider_materials': media.plan_evidence(plan)}))
    captured = {}
    def review(video, current, **kwargs):
        captured.update(kwargs)
    generator.semantic_reviewer = SimpleNamespace(review=review)
    await generator._review_take(str(path), shot, previous_frame_path=tail,
        previous_shot={'_accepted_video_path': str(second)}, storyboard={'characters': [{'name':'lead'}]})
    assert {Path(s['path']) for s in captured['replay_reference_sources']} == {first, second}


def test_actual_reference_scope_cannot_disappear_silently(tmp_path, original):
    from pipeline.reference_reuse import reference_sources
    from pipeline.provider_operation import execution_intent
    from pipeline.readiness import GenerationReadinessError
    anchor, first = original(1)
    tail, second = original(2, kind='selected_state', character=None, box=None)
    plan = media.material_plan([tail, anchor], 'reference_image', execution=execution_intent({}))
    with pytest.raises(GenerationReadinessError, match='实际请求'):
        reference_sources([tail], {'provider_materials': media.plan_evidence(plan)})
