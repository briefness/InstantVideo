from pathlib import Path
import subprocess
from unittest.mock import Mock

import cv2
import pytest

from pipeline import assembly_review
from pipeline.local_edit import edit_timeline
from pipeline.orchestrator import VideoPipeline
from pipeline.run_state import RunWorkspace
from pipeline.semantic_review import SemanticReviewUnavailableError
from tools import ffmpeg_ops
from test_director_export import clip
from test_full_production_flow import completion, production_services


def test_long_audio_cannot_hide_short_video(tmp_path):
    path = tmp_path / 'short-picture.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=160x90:r=24:d=2',
                    '-f', 'lavfi', '-i', 'sine=duration=4', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', str(path)], check=True)
    with pytest.raises(RuntimeError, match='视频轨时长偏差'):
        ffmpeg_ops.validate_publish_ready(str(path), expected_duration=4, duration_tolerance=.15)


@pytest.mark.asyncio
async def test_missing_committed_voice_never_resubmits(tmp_path):
    from pipeline.models import RunOptions
    from pipeline.postproduction import voice_segments
    from tools.voiceover_state import VoiceoverStateError
    workspace = RunWorkspace.create(tmp_path, RunOptions(request='口播恢复'))
    workspace.bind_edit('a' * 64)
    workspace.record_edit_step('voiceover', [{'audio_path': 'voiceover/clip.m4a',
                                              'artifact': {'size': 10, 'sha256': 'b' * 64}}])
    synthesize = Mock(side_effect=AssertionError('unexpected paid synthesis'))
    with pytest.raises(VoiceoverStateError, match='口播文件缺失'):
        await voice_segments(workspace, {}, synthesize)
    synthesize.assert_not_called()


def test_web_running_state_tracks_real_execution_owner(tmp_path):
    from pipeline.models import RunOptions
    from web_server import _run_summary
    workspace = RunWorkspace.create(tmp_path, RunOptions(request='本地恢复测试'))
    workspace.checkpoint('postprocessing')
    with workspace.execution():
        active = _run_summary(workspace.path)
        assert active['active'] and not active['can_resume']
    stopped = _run_summary(workspace.path)
    assert stopped['status'] == 'interrupted' and stopped['can_resume']


@pytest.mark.parametrize('mode,expected', [('exact', 15), ('approximate', 14)])
def test_timeline_and_platforms_keep_duration_and_full_frame(tmp_path, mode, expected):
    import numpy as np
    story = {'production_plan': {'director_intent': {'duration_mode': mode, 'requested_duration_seconds': 15}},
             'shots': [{'shot_id': i, 'duration': 5} for i in (1, 2, 3)]}
    joins, duration = edit_timeline(story)
    assert duration == expected
    src = tmp_path / 'source.mp4'
    clip(src, duration=5)
    master = str(tmp_path / 'master.mp4')
    ffmpeg_ops.concat_with_transitions([str(src)] * 3, joins, master)
    ffmpeg_ops.validate_publish_ready(master, expected_duration=expected, duration_tolerance=.15)
    for platform in ('youtube', 'tiktok'):
        target = str(tmp_path / f'{platform}.mp4')
        ffmpeg_ops.export_for_platform(master, platform, target)
        ffmpeg_ops.validate_publish_ready(target, platform=platform, expected_duration=expected, duration_tolerance=.15)
        a, b = cv2.VideoCapture(master), cv2.VideoCapture(target)
        try:
            for idx in (0, 90, 180, 270):
                for stream in (a, b):
                    stream.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, before = a.read()
                valid, after = b.read()
                assert ok and valid
                h, w = before.shape[:2]
                H, W = after.shape[:2]
                scale = min(W/w, H/h)
                width, height = round(w*scale), round(h*scale)
                x, y = (W-width)//4*2, (H-height)//4*2
                fitted = cv2.resize(before, (width, height))
                error = np.abs(fitted.astype(float) - after[y:y+height, x:x+width])
                assert max(error[:, :width//8].mean(), error[:, -width//8:].mean(), error.mean()) < 12
        finally:
            a.release()
            b.release()


@pytest.mark.asyncio
async def test_review_timeout_resumes_only_failed_goal(production_services, monkeypatch):
    brief, services = production_services
    goals = [{'key': k, 'shots': [1, 2, 3], 'scope': 'film', 'goal': k} for k in ('顺序', '连续性')]
    monkeypatch.setattr(assembly_review, 'scheduled_goals', lambda _: [dict(g) for g in goals])
    good = completion({'verdict': 'fulfilled', 'finding': 'offline annotation', 'evidence': ['1:1','2:1','3:1']})
    observer = Mock(side_effect=[good, TimeoutError(), good])
    monkeypatch.setattr(assembly_review, 'observe', observer)
    pipeline = VideoPipeline(paid_take_budget=3, platforms=['youtube', 'tiktok'])
    with pytest.raises(SemanticReviewUnavailableError):
        await pipeline.run(brief)
    reservations = pipeline.run_workspace.manifest.paid_take_budget.model_dump()
    before = (pipeline.workspace / 'visual_final.mp4').stat().st_mtime_ns
    monkeypatch.setattr('pipeline.orchestrator.VideoGenerator', lambda *a, **k: pytest.fail('reentered generation'))
    monkeypatch.setattr('pipeline.postproduction.render_edit', lambda *a: pytest.fail('rerendered accepted edit'))
    output = await VideoPipeline.from_workspace(pipeline.workspace).run()
    assert Path(output).is_file() and observer.call_count == 3
    assert [c.args[0]['key'] for c in observer.call_args_list] == ['顺序', '连续性', '连续性']
    assert len(list((pipeline.workspace/'assembly_reviews').glob('*.json'))) == 3
    assert (pipeline.workspace / 'visual_final.mp4').stat().st_mtime_ns == before
    assert RunWorkspace.resume(pipeline.workspace).manifest.paid_take_budget.model_dump() == reservations
    assert len(services.submissions) == 3


@pytest.mark.asyncio
async def test_resume_after_partial_normalization(production_services, monkeypatch):
    brief, services = production_services
    normalize = ffmpeg_ops.normalize_video
    calls = []
    def interrupted(src, dest, **opts):
        calls.append(Path(dest).name)
        if len(calls) == 2:
            raise OSError('local disk unavailable')
        normalize(src, dest, **opts)
    monkeypatch.setattr(ffmpeg_ops, 'normalize_video', interrupted)
    pipeline = VideoPipeline(paid_take_budget=3, platforms=['youtube'])
    with pytest.raises(OSError, match='disk unavailable'):
        await pipeline.run(brief)
    monkeypatch.setattr('pipeline.orchestrator.VideoGenerator', lambda *a, **k: pytest.fail('reentered generation'))
    await VideoPipeline.from_workspace(pipeline.workspace).run()
    assert calls == ['shot_001.mp4', 'shot_002.mp4', 'shot_002.mp4', 'shot_003.mp4']
    assert len(services.submissions) == 3
