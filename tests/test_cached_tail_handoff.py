"""Replay the accepted take through the production resume and pre-submit boundary."""
import hashlib
import json
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace

import pytest

from pipeline import provider_materials
from pipeline.orchestrator import VideoPipeline
from pipeline.run_state import RunWorkspace
from tools.seedance_api import SeedanceAPI
from test_scheduled_production_flow import scheduled_services
from test_selected_media import long_video


@pytest.mark.asyncio
async def test_original_resume_builds_next_request_before_reservation(tmp_path, monkeypatch):
    from test_full_production_flow import completion
    run = Path(__file__).resolve().parents[1] / 'output/20261119_131931_947424'
    if (not (run / 'continuations/shot_002.json').is_file()
            or (run/'submission_requests/shot_002_attempt_001.json').exists()):
        pytest.skip('requires the private pre-submission checkpoint of shot 2')
    root = tmp_path / 'run'
    shutil.copytree(run, root)
    video = root / 'shots/shot_001.mp4'
    source = json.loads(provider_materials.receipt_path(video).read_text())
    original = hashlib.sha256(video.read_bytes()).hexdigest()
    assert original == source['video_sha256']
    old = json.loads((root / 'continuations/shot_002.json').read_text())
    raw = json.loads(next((root / 'continuations/responses/shot_002').glob('*.json')).read_text())
    saved_reviews = {p.relative_to(root): p.read_bytes() for p in (root / 'semantic_reviews').rglob('*.json')}
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail('external service or additional review during offline replay')

    def replay(**request):
        # This is a transport fixture for the changed input, not a new visual observation.
        data = json.loads(request['messages'][-1]['content'])
        assert data['camera_view']['execution_capability']['source_sha256'] == original
        assert data['tail_sha256'] != old['input']['tail_sha256']
        calls.append(data['tail_sha256'])
        return completion(json.loads(raw['response']['choices'][0]['content']))

    class AtReservation(BaseException):
        pass

    def stop(workspace, shot_id):
        assert shot_id == 2
        raise AtReservation()

    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr('pipeline.continuation.OpenAI', lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=replay))))
    monkeypatch.setattr('pipeline.semantic_review.OpenAI', forbidden)
    monkeypatch.setattr(provider_materials, 'time', SimpleNamespace(time=lambda: source['created_at'] + 900))
    monkeypatch.setattr(RunWorkspace, 'reserve_paid_take', stop)
    for name in ('generate', 'poll_task', 'download_video'):
        monkeypatch.setattr(SeedanceAPI, name, forbidden)

    for _ in range(2):
        with pytest.raises(AtReservation):
            await VideoPipeline.from_workspace(root).run()
    tail = root / 'shots/shot_001_lastframe.jpg'
    receipt = json.loads(provider_materials.derivation_path(tail).read_text())
    assert receipt['video'] == str(video) and receipt['video_sha256'] == original
    assert receipt['kind'] == 'selected_state' and receipt['timestamp'] == 5.95
    assert receipt['selected_end_seconds'] == 6
    assert calls == [receipt['image_sha256']] == [hashlib.sha256(tail.read_bytes()).hexdigest()]
    request = json.loads((root / 'submission_requests/shot_002_attempt_001.json').read_text())
    assert request['model'] == 'doubao-seedance-2.0-fast'
    plan = request['provenance']['provider_materials']
    origins = [row for row in plan['bindings'] if 'usage' in row]
    assert [row['usage'] for row in origins] == ['selected_state', 'identity', 'identity']
    assert all(row['source_sha256'] == original for row in origins)
    assert plan['operation']['motion_match_transport'] == 'reference_image'
    archived, = (root / 'continuations/superseded/shot_002').glob('*.json')
    assert json.loads(archived.read_text()) == old
    assert json.loads((root / 'continuations/shot_002.json').read_text())['input']['tail_sha256'] == calls[0]
    assert all((root / name).read_bytes() == value for name, value in saved_reviews.items())
    assert len(RunWorkspace.resume(root).manifest.paid_take_budget.reservations) == 1
    assert hashlib.sha256(video.read_bytes()).hexdigest() == original


@pytest.mark.asyncio
@pytest.mark.parametrize('topic', ['双人舞', '货物交接'])
@pytest.mark.parametrize('mode', ['normal', 'reviewed'])
async def test_interrupted_first_take_rebuilds_identical_binding(scheduled_services, monkeypatch, topic, mode):
    from pipeline.generator import VideoGenerator
    from test_full_production_flow import original_task_response
    brief, services = scheduled_services(topic)
    services.requires_original_materials = True
    generate = services.generate

    async def offline_generate(**kwargs):
        result = await generate(**kwargs)
        task = result['provider_task_id']
        original = original_task_response(task)
        result['provider_output'] = dict(task_id=task, model=original.model, created_at=original.created_at,
            video_url=original.content.video_url, last_frame_url=original.content.last_frame_url)
        return result

    class Interrupted(BaseException):
        pass

    class NextRequest(BaseException):
        pass

    extract = VideoGenerator._extract_local_tail_frame
    expected = {}
    def interrupt_after_extraction(self, shot_id, source, shot):
        path = Path(extract(self, shot_id, source, shot))
        sidecar = provider_materials.derivation_path(path)
        expected.update(tail=path.read_bytes(), receipt=sidecar.read_bytes())
        sidecar.unlink()  # Fault injection at the historical interruption boundary.
        path.write_bytes(b'stale derived image')
        raise Interrupted

    monkeypatch.setattr(services, 'generate', offline_generate)
    pipeline = VideoPipeline(resolution='480p', platforms=['youtube'], delivery_mode=mode,
                             take_policy='single_pass', paid_take_budget=3)
    with monkeypatch.context() as fault:
        fault.setattr(VideoGenerator, '_extract_local_tail_frame', interrupt_after_extraction)
        with pytest.raises(Interrupted):
            await pipeline.run(brief)
    def stop(_, shot_id):
        assert shot_id == 2
        raise NextRequest
    monkeypatch.setattr(RunWorkspace, 'reserve_paid_take', stop)
    with pytest.raises(NextRequest):
        await VideoPipeline.from_workspace(pipeline.workspace).run()
    tail = pipeline.workspace / 'shots/shot_001_lastframe.jpg'
    assert tail.read_bytes() == expected['tail']
    assert provider_materials.derivation_path(tail).read_bytes() == expected['receipt']
    assert len(services.submissions) == len(services.reviews) == 1
    assert (pipeline.workspace / 'submission_requests/shot_002_attempt_001.json').is_file()


@pytest.mark.parametrize('locked_by', ['pending_task', 'request'])
def test_bound_continuation_cannot_be_replanned(tmp_path, locked_by):
    from pipeline.continuation import ContinuationUnavailableError, prepare_continuation
    from test_continuation import Planner, scenario
    shot, previous, tail = scenario(tmp_path)
    planner = Planner()
    prepare_continuation(shot, previous, str(tail), tmp_path, client=planner)
    record = tmp_path / 'continuations/shot_002.json'
    before = record.read_bytes()
    if locked_by == 'request':
        provider_materials.record_request(tmp_path, 2, 1, {'model': 'offline'})
    tail.write_bytes(b'changed image')
    with pytest.raises(ContinuationUnavailableError, match='不匹配'):
        prepare_continuation(shot, previous, str(tail), tmp_path,
                             client=planner, allow_create=locked_by == 'request')
    assert len(planner.calls) == 1 and record.read_bytes() == before
    record.unlink()
    with pytest.raises(ContinuationUnavailableError, match='缺少续拍来源'):
        prepare_continuation(shot, previous, str(tail), tmp_path,
                             client=planner, allow_create=locked_by == 'request')
    assert len(planner.calls) == 1 and not record.exists()


def test_failed_tail_write_cannot_bind_stale_pixels(tmp_path, long_video, monkeypatch):
    from pipeline.generator import VideoGenerator
    monkeypatch.setattr('pipeline.generator.SeedanceAPI', lambda: None)
    generator = VideoGenerator(str(tmp_path), review_content=False)
    tail = tmp_path / 'shots/shot_001_lastframe.jpg'
    tail.write_bytes(b'stale pixels')
    monkeypatch.setattr('cv2.imwrite', lambda *args: False)
    with pytest.raises(OSError, match='写入'):
        generator._extract_local_tail_frame(1, str(long_video))
    assert not provider_materials.derivation_path(tail).exists()


def test_same_pixels_can_gain_motion_provenance_without_a_camera_proposal(monkeypatch, tmp_path):
    from pipeline.continuation import _changed_draft_source, ContinuationUnavailableError
    from pipeline.continuation_context import serialized
    from pipeline.motion_matching import digest
    def record(seconds):
        match = {'source_sha256': 'original', 'source_observation_seconds': seconds}
        source = {'tail_sha256': 'same-pixels', 'motion_match': {'digest': digest(match)}}
        return {'input': source, 'input_fingerprint': hashlib.sha256(serialized(source).encode()).hexdigest(),
                'execution_shot': {'motion_match': match}}
    capability = {'mode': 'original_video_guidance', 'source_sha256': 'original', 'timestamp': 3.5}
    monkeypatch.setattr(provider_materials, 'view_execution_capability', lambda _: capability)
    assert _changed_draft_source(record(None), tmp_path, 'same-pixels')
    assert not _changed_draft_source(record(3.5), tmp_path, 'same-pixels')
    capability.clear()
    with pytest.raises(ContinuationUnavailableError, match='来源缺失'):
        _changed_draft_source(record(3.5), tmp_path, 'same-pixels')
