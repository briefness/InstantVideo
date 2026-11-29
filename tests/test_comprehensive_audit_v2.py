"""Comprehensive Round-2 Audit Regression Suite:
Covers object_storage modeled previs, credential/URL sanitization, SSRF/cap guards,
cleanup protection for paid/draft runs, revision fork inheritance, CLI resume guards,
SQLite RunIndex can_authorize/can_resume invariants, Web token auth, and non-overlapping SRT cues.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
import pytest
import requests

import config
from pipeline.models import RunOptions, RunStatus
from pipeline.orchestrator import VideoPipeline
from pipeline.provider_materials import bind_derivation, capture_output, material_plan
from pipeline.run_index import RunIndex
from pipeline.run_state import RunWorkspace
from pipeline.shot_revision import prepare_revision
from tools.cleanup_output import prune_workspaces
from tools.image_api import AnchorImageAPI
from tools.object_storage import ObjectStorageConfig, upload_and_presign
from tools.seedance_api import SeedanceAPI
from tools.tts import TTSSegment
from web_server import _run_summary, create_app


def test_object_storage_modeled_successor_allowed_in_material_plan_and_sanitizes_errors(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(config, "ARK_API_KEY_SEEDANCE", "test-seal-secret")
    monkeypatch.setattr(config, "ARK_BASE_URL_SEEDANCE", "https://ark.cn-beijing.volces.com/api/v3")

    shots_dir = tmp_path / "shots"
    shots_dir.mkdir(parents=True)
    video_file = shots_dir / "shot_001.mp4"
    video_file.write_bytes(b"fake-video-bytes")
    state_img = shots_dir / "shot_001_lastframe.jpg"
    # Valid minimal PNG so static_observation can decode pixels
    import cv2
    import numpy as np

    img_arr = np.full((360, 640, 3), 120, dtype=np.uint8)
    ok, png_bytes = cv2.imencode(".png", img_arr)
    assert ok
    state_img = shots_dir / "shot_001_state.png"
    state_img.write_bytes(png_bytes.tobytes())

    with patch(
        "tools.ffmpeg_ops.get_video_info",
        return_value={
            "streams": [
                {
                    "codec_type": "video",
                    "duration": "5.0",
                    "width": 864,
                    "height": 496,
                    "avg_frame_rate": "24/1",
                    "codec_name": "h264",
                }
            ]
        },
    ):
        capture_output(
            str(video_file),
            {
                "provider_task_id": "t-1",
                "provider_output": {
                    "task_id": "t-1",
                    "model": "doubao-seedance-2.0-fast",
                    "created_at": 1_900_000_000.0,
                    "video_url": "https://cdn.example.com/v1.mp4",
                    "last_frame_url": "https://cdn.example.com/v1.jpg",
                },
            },
        )
    bind_derivation(str(state_img), str(video_file), kind="selected_state", timestamp=4.8, selected_end_seconds=5.0)

    from pipeline.fs_utils import sha256_file
    from pipeline.motion_matching import VERSION as MATCH_PROTOCOL, digest as score_digest

    video_sha = sha256_file(video_file)
    score = {
        "version": "successor-blocking-v3",
        "origin": video_sha,
        "duration": 5,
        "render_operation": "modeled_successor",
        "scene_plate": {"width": 640, "height": 360},
        "bodies": {"hero": {"root": [0.5, 0.5]}},
        "performer_marks": {"hero": 0},
        "beats": [{"actor": "hero", "start": 0.0, "end": 5.0}],
    }
    execution = {
        "boundary": "intentional_cut",
        "motion_match": {
            "version": MATCH_PROTOCOL,
            "source_sha256": video_sha,
            "cut_seconds": 5.0,
            "rhythm": {"duration": 5},
        },
        "successor_previs": {
            "score": score,
            "score_sha256": score_digest(score),
            "sha256": "b" * 64,
            "transport": "object_storage",
        },
    }

    # Previously raised GenerationReadinessError because only quick_tunnel was permitted!
    planned = material_plan([str(state_img)], "reference_image", strict_generated=True, execution=execution)
    assert planned is not None
    assert planned["operation"]["previs_video"] == "视频1"

    # Also verify object_storage PUT failure never leaks X-Amz-Credential / secret query URLs
    cfg = ObjectStorageConfig(
        endpoint="https://tos-s3-cn-beijing.volces.com",
        bucket="my-bucket",
        region="cn-beijing",
        access_key="SENSITIVE_AK_DO_NOT_LEAK",
        secret_key="SENSITIVE_SK_DO_NOT_LEAK",
    )
    sample = tmp_path / "previs.mp4"
    sample.write_bytes(b"mp4-content")

    def failing_put(url, **_kw):
        resp = SimpleNamespace(status_code=403)
        raise requests.HTTPError(f"403 Client Error for url: {url}", response=resp)

    with (
        patch("tools.object_storage.requests.head", side_effect=requests.ConnectionError("offline")),
        patch("tools.object_storage.requests.put", side_effect=failing_put),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            upload_and_presign(sample, cfg=cfg)
        msg = str(exc_info.value)
        assert "SENSITIVE_AK_DO_NOT_LEAK" not in msg
        assert "X-Amz-Signature" not in msg
        assert "HTTP 403" in msg


def test_cleanup_protects_planning_ready_pending_and_paid_workspaces(tmp_path: Path):
    # 1. Empty failed run -> SHOULD be pruned
    empty_failed = RunWorkspace.create(tmp_path, RunOptions(request="empty fail", platforms=["youtube"]))
    empty_failed.mark_failed("early validation error")

    # 2. planning_ready draft -> MUST be protected
    draft_ws = RunWorkspace.create(tmp_path, RunOptions(request="draft", platforms=["youtube"], paid_take_budget=0))
    draft_ws.checkpoint("planning_ready", RunStatus.interrupted)

    # 3. Interrupted run with reconciled paid shot -> MUST be protected by default
    paid_ws = RunWorkspace.create(tmp_path, RunOptions(request="partial paid", platforms=["youtube"], paid_take_budget=3))
    clip = paid_ws.path / "shots" / "shot_001.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"paid-mp4")
    rid = paid_ws.reserve_paid_take(1)
    paid_ws.confirm_paid_take_submission(rid, "task-paid-1")
    paid_ws.reconcile_paid_take(rid, "task-paid-1")
    paid_ws.record_shot(shot_id=1, status="success", provider_task_id="task-paid-1", local_path=str(clip), quality_score=90)
    paid_ws.mark_failed("shot 2 failed")

    # 4. Run with unresolved submitted remote task -> NEVER deleted even with include_paid=True
    live_remote_ws = RunWorkspace.create(tmp_path, RunOptions(request="in-flight remote", platforms=["youtube"], paid_take_budget=2))
    rid2 = live_remote_ws.reserve_paid_take(1)
    live_remote_ws.confirm_paid_take_submission(rid2, "task-live-99")
    live_remote_ws.mark_interrupted("remote task still running")

    report_default = prune_workspaces(tmp_path, keep_latest=0, older_than_days=0, failed_only=True, dry_run=False)
    assert report_default["removed"] == [empty_failed.path.name]
    assert report_default["skipped_protected"] == 3
    assert draft_ws.path.exists()
    assert paid_ws.path.exists()
    assert live_remote_ws.path.exists()

    # With include_paid=True: paid_ws is now eligible, while draft_ws and live_remote_ws STILL remain protected!
    report_paid = prune_workspaces(
        tmp_path, keep_latest=0, older_than_days=0, failed_only=True, include_paid=True, dry_run=False
    )
    assert report_paid["removed"] == [paid_ws.path.name]
    assert draft_ws.path.exists()
    assert live_remote_ws.path.exists()


def test_revision_fork_preserves_anchors_and_self_contained_material_receipts(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config, "ARK_API_KEY_SEEDANCE", "test-seal-secret")
    monkeypatch.setattr(config, "ARK_BASE_URL_SEEDANCE", "https://ark.cn-beijing.volces.com/api/v3")

    parent = RunWorkspace.create(
        tmp_path,
        RunOptions(request="继承锚图与来源测试", platforms=["youtube"], paid_take_budget=2, pregen_anchors=True),
    )
    parent.save_storyboard({
        "title": "重拍继承",
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "shots": [
            {"shot_id": 1, "duration": 5, "scene_id": "s1", "scene_description": "镜头1", "prompt_en": "Shot 1"},
            {"shot_id": 2, "duration": 5, "scene_id": "s2", "scene_description": "镜头2", "prompt_en": "Shot 2"},
        ],
    })
    (parent.path / "anchors" / "characters").mkdir(parents=True)
    (parent.path / "anchors" / "characters" / "hero.png").write_bytes(b"char-anchor")
    (parent.path / "anchors" / "anchor_manifest.json").write_text('{"version":"keyframe-anchors-v1"}', encoding="utf-8")

    shot1 = parent.path / "shots" / "shot_001.mp4"
    shot1.parent.mkdir(parents=True, exist_ok=True)
    shot1.write_bytes(b"shot1-video-bytes")
    tail1 = parent.path / "shots" / "shot_001_lastframe.jpg"
    tail1.write_bytes(b"tail-jpg")

    with patch(
        "tools.ffmpeg_ops.get_video_info",
        return_value={
            "streams": [
                {
                    "codec_type": "video",
                    "duration": "5.0",
                    "width": 864,
                    "height": 496,
                    "avg_frame_rate": "24/1",
                    "codec_name": "h264",
                }
            ]
        },
    ):
        capture_output(
            str(shot1),
            {
                "provider_task_id": "t-p1",
                "provider_output": {
                    "task_id": "t-p1",
                    "model": "doubao-seedance-2.0-fast",
                    "created_at": 1_900_000_000.0,
                    "video_url": "https://cdn.example.com/p1.mp4",
                    "last_frame_url": "https://cdn.example.com/p1.jpg",
                },
            },
        )
    bind_derivation(str(tail1), str(shot1), kind="official_tail", timestamp=4.9)

    from pipeline.fs_utils import sha256_file

    vhash = sha256_file(shot1)
    rev_dir = parent.path / "semantic_reviews"
    rev_dir.mkdir(parents=True)
    (rev_dir / f"{vhash}.json").write_text(f'{{"video_hash": "{vhash}", "accepted": true}}', encoding="utf-8")

    rid = parent.reserve_paid_take(1)
    parent.confirm_paid_take_submission(rid, "t-p1")
    parent.reconcile_paid_take(rid, "t-p1")
    parent.record_shot(
        shot_id=1,
        status="success",
        provider_task_id="t-p1",
        local_path="shots/shot_001.mp4",
        last_frame_url="shots/shot_001_lastframe.jpg",
        quality_score=95,
        technical_quality_score=95,
        semantic_accepted=True,
        acceptance_policy="semantic_reviewed",
    )

    forked_path = prepare_revision(parent.path, 2, 1)
    assert (forked_path / "anchors" / "characters" / "hero.png").is_file()

    # Even if parent's shot_001.mp4 is later removed, forked workspace's copied derivation still resolves cleanly!
    shot1.unlink()
    copied_tail = forked_path / "shots" / "shot_001_lastframe.jpg"
    resolved_plan = material_plan([str(copied_tail)], "first_frame", strict_generated=True)
    assert resolved_plan is not None


def test_run_index_preserves_planning_ready_can_authorize_and_can_resume(tmp_path: Path):
    ws = RunWorkspace.create(tmp_path, RunOptions(request="draft index check", platforms=["youtube"], paid_take_budget=0))
    ws.save_storyboard({
        "title": "草稿",
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "shots": [{"shot_id": 1, "duration": 5, "scene_description": "S1", "prompt_en": "P1"}],
    })
    ws.checkpoint("planning_ready", RunStatus.interrupted)

    index = RunIndex(tmp_path)
    first = index.list_summaries(
        active_run_ids=set(),
        summarize=lambda p, a: _run_summary(p, active=a, include_storyboard=False),
        is_locked=lambda _p: False,
    )
    second = index.list_summaries(
        active_run_ids=set(),
        summarize=lambda p, a: _run_summary(p, active=a, include_storyboard=False),
        is_locked=lambda _p: False,
    )
    assert first[0]["can_authorize"] is True
    assert first[0]["can_resume"] is False
    # SQLite cache hit on second call MUST preserve can_authorize=True and can_resume=False!
    assert second[0]["can_authorize"] is True
    assert second[0]["can_resume"] is False


@pytest.mark.asyncio
async def test_web_token_authentication_and_cookie_bootstrap(tmp_path: Path):
    class DummyPipeline:
        @classmethod
        def from_workspace(cls, workspace: Path):
            return cls()

        async def run(self):
            return ""

    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=DummyPipeline, web_token="s3cr3t-token"))
    client = TestClient(server)
    await client.start_server()
    try:
        # Unauthenticated /api/runs blocked with 401
        unauth = await client.get("/api/runs")
        assert unauth.status == 401

        # Header auth succeeds
        ok_header = await client.get("/api/runs", headers={"Authorization": "Bearer s3cr3t-token"})
        assert ok_header.status == 200

        # Visiting /?token=... sets HttpOnly cookie enabling subsequent API/SSE/media calls
        boot = await client.get("/?token=s3cr3t-token")
        assert boot.status == 200
        assert "seedance_token" in boot.cookies
        ok_cookie = await client.get("/api/config")
        assert ok_cookie.status == 200
    finally:
        await client.close()


def test_cli_resume_rejects_pregen_anchors_and_no_parallel_overrides(monkeypatch):
    import main as cli_main

    monkeypatch.setattr("sys.argv", ["main.py", "--resume", "output/some_run", "--pregen-anchors"])
    with pytest.raises(SystemExit) as exc:
        cli_main.main()
    assert exc.value.code == 2

    monkeypatch.setattr("sys.argv", ["main.py", "--resume", "output/some_run", "--no-parallel"])
    with pytest.raises(SystemExit) as exc2:
        cli_main.main()
    assert exc2.value.code == 2


def test_ssrf_and_scheme_guards_on_video_and_anchor_downloads(tmp_path: Path):
    with pytest.raises(ValueError, match="禁止从非公网 IP"):
        SeedanceAPI._download_video_sync("https://127.0.0.1/internal.mp4", str(tmp_path / "out.mp4"))
    with pytest.raises(ValueError, match="禁止从非公网 IP"):
        SeedanceAPI._download_video_sync("http://169.254.169.254/latest/meta-data", str(tmp_path / "out.mp4"))

    bad_resp = SimpleNamespace(data=[SimpleNamespace(b64_json=None, url="http://example.com/cleartext.png")])
    with pytest.raises(ValueError, match="无效的锚图下载 URL"):
        AnchorImageAPI._extract_image_bytes(bad_resp)
    private_resp = SimpleNamespace(data=[SimpleNamespace(b64_json=None, url="https://10.0.0.5/internal.png")])
    with pytest.raises(ValueError, match="无效的锚图下载 URL"):
        AnchorImageAPI._extract_image_bytes(private_resp)


def test_srt_generation_clamps_long_voiceover_preventing_cue_overlap(tmp_path: Path):
    pipeline = VideoPipeline()
    pipeline._transitions = [("crossfade", 0.5)]
    pipeline._shot_media_durations = {1: 4.0, 2: 4.0}
    storyboard = {
        "shots": [
            {"shot_id": 1, "duration": 4, "subtitle_text": "超长第一句口播测试"},
            {"shot_id": 2, "duration": 4, "subtitle_text": "第二句口播"},
        ]
    }
    srt_path = tmp_path / "test.srt"
    # Shot 1 VO is 5.5s, which would normally run to 6.0s and overlap Shot 2's cue starting at 4.0s!
    pipeline._generate_srt(
        storyboard,
        str(srt_path),
        vo_segments=[
            TTSSegment(shot_id=1, text="超长第一句口播测试", audio_path="vo1.m4a", duration=5.5),
            TTSSegment(shot_id=2, text="第二句口播", audio_path="vo2.m4a", duration=2.0),
        ],
    )
    content = srt_path.read_text(encoding="utf-8")
    cue_lines = [line for line in content.splitlines() if "-->" in line]
    assert len(cue_lines) == 2

    def _to_sec(tc: str) -> float:
        hms, ms = tc.strip().split(",")
        h, m, s = (int(x) for x in hms.split(":"))
        return h * 3600 + m * 60 + s + int(ms) / 1000.0

    s1, e1 = (_to_sec(p) for p in cue_lines[0].split("-->"))
    s2, e2 = (_to_sec(p) for p in cue_lines[1].split("-->"))
    assert s1 < e1 <= s2
    assert s2 < e2 <= 7.5  # Total film duration = 4 + 4 - 0.5 = 7.5s
