"""受理后的局部处理失败只能恢复同一任务，不能消耗第二次提交。"""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import socket

import pytest

from pipeline.generator import VideoGenerator
from pipeline.models import RunOptions
from pipeline.run_state import RunWorkspace
from test_run_state import storyboard


class SubmittedVideo:
    supports_last_frame = True

    def __init__(self):
        self.creates = 0
        self.polls = []
        self.downloads = 0
        self.download_sources = []

    async def generate(self, **kwargs):
        self.creates += 1
        kwargs['on_submitted']('offline-authoritative-task')
        return self.result()

    def result(self):
        return {'status': 'succeeded', 'provider_task_id': 'offline-authoritative-task',
                'video_url': 'offline-footage'}

    async def poll_task(self, task_id, **kwargs):
        self.polls.append(task_id)
        return self.result()

    async def download_video(self, source, destination):
        self.downloads += 1
        self.download_sources.append(source)
        Path(destination).write_bytes(b'immutable offline footage')


def generator_for(run, api, monkeypatch):
    def progress(result):
        fields = asdict(result)
        fields.pop('character_ref_path')
        run.record_shot(**fields)

    generator = VideoGenerator(str(run.path), on_progress=progress,
        reserve_paid_take=run.reserve_paid_take, check_paid_take=run.check_paid_take,
        confirm_paid_take_submission=run.confirm_paid_take_submission,
        reconcile_paid_take=run.reconcile_paid_take,
        release_unsubmitted_paid_take=run.release_unsubmitted_paid_take,
        resume_tasks=run.resumable_pending_tasks(), review_content=False)
    generator.api = api
    tail = run.path / 'shots/shot_001_lastframe.jpg'
    tail.write_bytes(b'offline tail')
    monkeypatch.setattr(generator, '_extract_local_tail_frame', lambda *_: str(tail))
    return generator


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', ['single_pass', 'completion_first'])
@pytest.mark.parametrize('failure', ['capture_output', 'acceptance_context', 'timeout', 'sensitive_error'])
async def test_post_submission_failure_preserves_task_and_resumes_materialization(
        tmp_path, monkeypatch, policy, failure):
    monkeypatch.setattr(socket.socket, 'connect', lambda *_: pytest.fail('offline only'))
    monkeypatch.setattr('pipeline.generator.check_video_quality',
                        lambda _: {'pass': True, 'quality_score': 100, 'issues': []})
    # 有充足预算，确保无第二次提交来自生命周期边界，而不是碰巧被额度拦住。
    run = RunWorkspace.create(tmp_path, RunOptions(
        request='offline scene', paid_take_budget=10, take_policy=policy))
    story = run.save_storyboard(storyboard())
    api = SubmittedVideo()
    generator = generator_for(run, api, monkeypatch)

    def interrupted(*_, **__):
        if failure == 'sensitive_error':
            raise OSError('download https://example.invalid/video?signature=PRIVATE_TEST_SIGNATURE Authorization: PRIVATE_TEST_KEY')
        raise TimeoutError('local processing interrupted') if failure == 'timeout' else OSError('local disk full')

    with monkeypatch.context() as failed:
        if failure == 'acceptance_context':
            failed.setattr(generator, '_write_acceptance_context', interrupted)
        else:
            failed.setattr('pipeline.generator.capture_output', interrupted)
        result = await generator._generate_single_shot(story['shots'][0], None, None, story)

    assert result.status == 'running'
    assert not any('PRIVATE_TEST_' in error or 'https://' in error for error in result.errors)
    assert api.creates == 1 and not api.polls
    assert Path(result.local_path).is_file()
    run = RunWorkspace.resume(run.path)
    assert 'PRIVATE_TEST_' not in run.manifest_path.read_text()
    run.ensure_recoverable_submissions()
    pending = run.resumable_pending_tasks()[1]
    assert pending['task_id'] == 'offline-authoritative-task'
    assert pending['resume_from'] == 'provider_result'
    assert len(run.manifest.paid_take_budget.reservations) == 1
    assert run.manifest.paid_take_budget.reservations[0].status == 'reconciled'

    resumed = generator_for(run, api, monkeypatch)
    result = await resumed._generate_single_shot(story['shots'][0], None, None, story)
    assert result.status == 'success'
    assert result.provider_task_id == 'offline-authoritative-task'
    assert api.creates == 1 and api.polls == ['offline-authoritative-task']
    assert api.downloads == 2  # Existing but unfinished bytes cannot bypass source materialization.
    assert len(RunWorkspace.resume(run.path).manifest.paid_take_budget.reservations) == 1


@pytest.mark.asyncio
async def test_completion_first_missing_accepted_media_recovers_same_task(tmp_path, monkeypatch):
    import config
    from pipeline.provider_materials import _write, receipt_path

    monkeypatch.setattr(config, 'ARK_API_KEY_SEEDANCE', 'offline-test-key')
    monkeypatch.setattr('pipeline.generator.check_video_quality',
                        lambda _: {'pass': True, 'quality_score': 100, 'issues': []})
    run = RunWorkspace.create(tmp_path, RunOptions(
        request='offline scene', paid_take_budget=10, take_policy='completion_first'))
    story = run.save_storyboard(storyboard())
    api = SubmittedVideo()
    first = generator_for(run, api, monkeypatch)
    result = await first._generate_single_shot(story['shots'][0], None, None, story)
    assert result.status == 'success'
    path = Path(result.local_path)
    _write(receipt_path(path), {
        'task_id': 'offline-authoritative-task',
        'video_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'video_url': 'https://expired.invalid/old-signed-result',
    })
    path.unlink()

    async def refreshed_result(task_id, **kwargs):
        api.polls.append(task_id)
        return {
            **api.result(),
            'video_url': 'fresh-signed-result',
            'provider_output': {'video_url': 'fresh-signed-result'},
        }
    monkeypatch.setattr(api, 'poll_task', refreshed_result)

    restored = RunWorkspace.resume(run.path)
    assert restored.accepted_shot_artifacts() == {}
    pending = restored.resumable_pending_tasks()[1]
    assert pending['task_id'] == 'offline-authoritative-task'
    assert pending['resume_from'] == 'provider_result'
    assert pending['recovery_reason'] == 'accepted_local_media_missing'

    resumed = generator_for(restored, api, monkeypatch)
    result = await resumed._generate_single_shot(story['shots'][0], None, None, story)
    assert result.status == 'success'
    assert api.creates == 1 and api.polls == ['offline-authoritative-task']
    assert api.downloads == 2
    assert api.download_sources[-1] == 'fresh-signed-result'
    assert 'expired.invalid' in receipt_path(result.local_path).read_text()
    ledger = RunWorkspace.resume(run.path).manifest.paid_take_budget.reservations
    assert [(item.reservation_id, item.status) for item in ledger] == [('1:1', 'reconciled')]


@pytest.mark.asyncio
@pytest.mark.parametrize('defect', ['absent', 'wrong_task', 'unsigned', 'missing_task_id'])
async def test_successful_legacy_shot_without_bound_source_never_enters_paid_scheduler(
        tmp_path, monkeypatch, defect):
    import config
    from pipeline.provider_materials import _write, receipt_path

    monkeypatch.setattr(config, 'ARK_API_KEY_SEEDANCE', 'offline-test-key')
    monkeypatch.setattr('pipeline.generator.check_video_quality',
                        lambda _: {'pass': True, 'quality_score': 100, 'issues': []})
    run = RunWorkspace.create(tmp_path, RunOptions(request='offline assembly', paid_take_budget=4,
                                                   take_policy='completion_first'))
    story = run.save_storyboard(storyboard())
    api = SubmittedVideo()
    result = await generator_for(run, api, monkeypatch)._generate_single_shot(story['shots'][0], None, None, story)
    path = Path(result.local_path)
    payload = {'task_id': api.result()['provider_task_id'], 'video_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if defect == 'unsigned':
        receipt_path(path).write_text(json.dumps(payload))
    elif defect != 'absent':
        _write(receipt_path(path), {**payload, 'task_id': 'other' if defect == 'wrong_task' else payload['task_id']})
    restored = RunWorkspace.resume(run.path)
    restored.manifest.paid_take_budget.reservations.clear()  # Historical state with no reservation list.
    if defect == 'missing_task_id':
        restored.manifest.shots['1'].provider_task_id = None
    path.write_bytes(b'')
    assert restored.accepted_shot_artifacts() == {}
    for checkpoint in (restored.ensure_recoverable_submissions, restored.resumable_pending_tasks):
        with pytest.raises(RuntimeError, match='原任务'):
            checkpoint()
    assert api.creates == 1 and not api.polls


@pytest.mark.asyncio
@pytest.mark.parametrize('mismatch', ['bytes', 'task'])
async def test_missing_accepted_media_rejects_changed_provider_result(
        tmp_path, monkeypatch, mismatch):
    import config
    from pipeline.provider_materials import _write, receipt_path

    monkeypatch.setattr(config, 'ARK_API_KEY_SEEDANCE', 'offline-test-key')
    monkeypatch.setattr('pipeline.generator.check_video_quality',
                        lambda _: {'pass': True, 'quality_score': 100, 'issues': []})
    run = RunWorkspace.create(tmp_path, RunOptions(
        request='offline scene', paid_take_budget=10, take_policy='completion_first'))
    story = run.save_storyboard(storyboard())
    api = SubmittedVideo()
    first = generator_for(run, api, monkeypatch)
    result = await first._generate_single_shot(story['shots'][0], None, None, story)
    path = Path(result.local_path)
    original_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(receipt_path(path), {
        'task_id': 'offline-authoritative-task', 'video_sha256': original_digest})
    path.unlink()

    if mismatch == 'bytes':
        async def changed_download(source, destination):
            api.downloads += 1
            Path(destination).write_bytes(b'different provider bytes')
        monkeypatch.setattr(api, 'download_video', changed_download)
    else:
        async def wrong_task(task_id, **kwargs):
            api.polls.append(task_id)
            return {**api.result(), 'provider_task_id': 'different-task'}
        monkeypatch.setattr(api, 'poll_task', wrong_task)

    restored = RunWorkspace.resume(run.path)
    resumed = generator_for(restored, api, monkeypatch)
    result = await resumed._generate_single_shot(story['shots'][0], None, None, story)
    assert result.status == 'failed'
    assert result.provider_error_type == (
        'provider_result_mismatch' if mismatch == 'bytes' else 'provider_identity_mismatch')
    assert api.creates == 1 and api.polls == ['offline-authoritative-task']
    assert api.downloads == (2 if mismatch == 'bytes' else 1)
    ledger = RunWorkspace.resume(run.path).manifest.paid_take_budget.reservations
    assert [(item.reservation_id, item.status) for item in ledger] == [('1:1', 'reconciled')]


@pytest.mark.asyncio
async def test_technical_qa_exception_retries_only_local_checkpoint(tmp_path, monkeypatch):
    import config
    from pipeline.provider_materials import _write, receipt_path

    monkeypatch.setattr(config, 'ARK_API_KEY_SEEDANCE', 'offline-test-key')
    run = RunWorkspace.create(tmp_path, RunOptions(
        request='offline scene', paid_take_budget=10, take_policy='completion_first'))
    story = run.save_storyboard(storyboard())
    api = SubmittedVideo()
    generator = generator_for(run, api, monkeypatch)

    def receipt(video, result):
        path = Path(video)
        _write(receipt_path(path), {
            'task_id': result['provider_task_id'],
            'video_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        })

    with monkeypatch.context() as failed:
        failed.setattr('pipeline.generator.capture_output', receipt)
        failed.setattr('pipeline.generator.check_video_quality',
                       lambda _: (_ for _ in ()).throw(OSError('temporary decoder outage')))
        result = await generator._generate_single_shot(story['shots'][0], None, None, story)

    assert result.status == 'running' and result.provider_error_locus == 'local_processing'
    assert api.creates == api.downloads == 1 and not api.polls
    restored = RunWorkspace.resume(run.path)
    pending = restored.resumable_pending_tasks()[1]
    assert pending['resume_from'] == 'local_result'

    monkeypatch.setattr('pipeline.generator.check_video_quality',
        lambda _: (_ for _ in ()).throw(OSError('decoder still unavailable')))
    still_pending = generator_for(restored, api, monkeypatch)
    result = await still_pending._generate_single_shot(story['shots'][0], None, None, story)
    assert result.status == 'running' and result.provider_error_locus == 'local_processing'
    assert api.creates == api.downloads == 1 and not api.polls

    restored = RunWorkspace.resume(run.path)
    monkeypatch.setattr('pipeline.generator.check_video_quality',
                        lambda _: {'pass': True, 'quality_score': 100, 'issues': []})
    resumed = generator_for(restored, api, monkeypatch)
    result = await resumed._generate_single_shot(story['shots'][0], None, None, story)
    assert result.status == 'success'
    assert api.creates == api.downloads == 1 and not api.polls
    ledger = RunWorkspace.resume(run.path).manifest.paid_take_budget.reservations
    assert [(item.reservation_id, item.status) for item in ledger] == [('1:1', 'reconciled')]
