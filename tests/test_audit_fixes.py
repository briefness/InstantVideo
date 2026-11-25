"""Regression tests for critical/high issues found during deep project audit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

import config
from pipeline.generator import ShotResult, VideoGenerator
from pipeline.models import InteractionGeometrySpec, RunOptions
from pipeline.orchestrator import VideoPipeline
from pipeline.production_plan import classify_framing
from pipeline.run_state import RunWorkspace
from pipeline.semantic_review import SemanticReview
from tools import ffmpeg_ops
from tools.seedance_api import SeedanceAPI
from web_server import create_app


def test_semantic_review_preserves_explicit_vlm_rejection():
    review = SemanticReview.from_dict({
        "accepted": False,
        "required_entities_visible": {"hero": True},
        "action_geometry_valid": True,
        "primary_action_completed": True,
        "observed_end_state": {"subject": "hero"},
        "failure_reason": "严重画面撕裂与畸形",
    })
    assert review.accepted is False
    assert review.failure_reason == "严重画面撕裂与畸形"


@pytest.mark.asyncio
async def test_resumed_rejected_take_fails_cleanly_instead_of_staying_running(tmp_path: Path):
    shots_dir = tmp_path / "shots"
    shots_dir.mkdir(parents=True)
    rejected = shots_dir / "shot_001_rejected_1.mp4"
    rejected.write_bytes(b"fake-video")

    class FakeReviewer:
        async def review_async(self, *_args, **_kwargs):
            return SemanticReview(
                accepted=False,
                required_entities_visible={"hero": True},
                action_geometry_valid=False,
                primary_action_completed=False,
                observed_end_state={},
                failure_reason="动作未完成",
            )

        def review(self, *_args, **_kwargs):
            return SemanticReview(
                accepted=False,
                required_entities_visible={"hero": True},
                action_geometry_valid=False,
                primary_action_completed=False,
                observed_end_state={},
                failure_reason="动作未完成",
            )

    recorded: list[ShotResult] = []
    generator = VideoGenerator(
        str(tmp_path),
        review_mode="strict",
        on_progress=lambda r: recorded.append(r),
    )
    generator.semantic_reviewer = FakeReviewer()
    shot = {"shot_id": 1, "duration": 5, "prompt_en": "Hero leaps."}

    with patch("pipeline.generator.check_video_quality", return_value={"pass": True, "quality_score": 90, "issues": []}):
        result = await generator._generate_single_shot(
            shot, None, None, {"resolution": "480p", "aspect_ratio": "16:9", "shots": [shot]}
        )

    assert result.status == "failed"
    assert recorded[-1].status == "failed"


@pytest.mark.asyncio
async def test_pre_submission_value_error_releases_reservation_without_retrying(tmp_path: Path):
    workspace = RunWorkspace.create(
        tmp_path,
        RunOptions(request="test video", paid_take_budget=2, platforms=["youtube"]),
    )
    generator = VideoGenerator(
        str(workspace.path),
        reserve_paid_take=workspace.reserve_paid_take,
        confirm_paid_take_submission=workspace.confirm_paid_take_submission,
        reconcile_paid_take=workspace.reconcile_paid_take,
        release_unsubmitted_paid_take=workspace.release_unsubmitted_paid_take,
    )
    generator.semantic_reviewer = None

    calls = 0

    class FailingPreflightProvider:
        supports_last_frame = True

        async def generate(self, **_kwargs):
            nonlocal calls
            calls += 1
            raise ValueError("invalid reference payload before submit")

    generator.api = FailingPreflightProvider()
    shot = {"shot_id": 1, "duration": 5, "prompt_en": "A clean test shot."}

    result = await generator._generate_single_shot(
        shot, None, None, {"resolution": "480p", "aspect_ratio": "16:9", "shots": [shot]}
    )

    assert result.status == "failed"
    assert calls == 1
    reservations = workspace.manifest.paid_take_budget.reservations
    assert len(reservations) == 1
    assert reservations[0].status == "released"
    workspace.ensure_recoverable_submissions()


def test_accepted_shot_artifacts_and_record_shot_preserve_provider_task_id(tmp_path: Path):
    workspace = RunWorkspace.create(
        tmp_path,
        RunOptions(request="test video", platforms=["youtube"]),
    )
    clip = workspace.path / "shots" / "shot_001.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"valid-clip")

    workspace.record_shot(
        shot_id=1,
        status="success",
        provider_task_id="task-abc-123",
        local_path=str(clip),
        quality_score=90,
        technical_quality_score=90,
        semantic_accepted=True,
        observed_end_state={"subject": "hero"},
        acceptance_policy="semantic_reviewed",
    )
    artifacts = workspace.accepted_shot_artifacts()
    assert artifacts[1]["provider_task_id"] == "task-abc-123"

    # Simulate restoring with provider_task_id=None still preserving previous ID
    workspace.record_shot(
        shot_id=1,
        status="success",
        provider_task_id=None,
        local_path=str(clip),
        quality_score=90,
        technical_quality_score=90,
        semantic_accepted=True,
        observed_end_state={"subject": "hero"},
        acceptance_policy="semantic_reviewed",
    )
    assert workspace.manifest.shots["1"].provider_task_id == "task-abc-123"


def test_parse_duration_ignores_english_words_starting_with_s():
    assert VideoPipeline._parse_duration("2 soldiers fighting in the rain") == 30
    assert VideoPipeline._parse_duration("3 samurai duel at dawn") == 30
    assert VideoPipeline._parse_duration("15s coffee ad") == 15
    assert VideoPipeline._parse_duration("15秒咖啡广告") == 15
    assert VideoPipeline._parse_duration("2min documentary") == 120


def test_effect_phase_and_framing_classification_precedence():
    geom = InteractionGeometrySpec(effect_phase="aftermath of fire attack")
    assert geom.effect_phase == "aftermath"
    assert classify_framing("medium shot with rich detail") == "medium"
    assert classify_framing("detail insert") == "close_detail"


def test_ffmpeg_escaping_and_short_transitions_alignment():
    escaped_path = ffmpeg_ops._escape_filter_path(r"a\b'c:d,e=f;g[h] i")
    assert escaped_path == r"a\\b\'c\:d\,e\=f\;g\[h\]\ i"

    escaped_text = ffmpeg_ops._escape_drawtext_text("Title: %{localtime}; 'hi', [1]")
    assert "%%{localtime}" in escaped_text
    assert r"\:" in escaped_text
    assert r"\;" in escaped_text
    assert r"\," in escaped_text

    # Regression: len(transitions) < len(video_files) - 1 must not raise IndexError
    with (
        patch.object(ffmpeg_ops, "get_video_duration", return_value=5.0),
        patch.object(ffmpeg_ops, "subprocess") as mock_sub,
    ):
        ffmpeg_ops.concat_with_transitions(["a.mp4", "b.mp4", "c.mp4"], [("crossfade", 0.5)], "out.mp4")
        assert mock_sub.run.called


@pytest.mark.asyncio
async def test_seedance_api_download_validation_and_missing_content_poll(tmp_path: Path):
    api = SeedanceAPI.__new__(SeedanceAPI)
    with pytest.raises(ValueError, match="无效的视频下载 URL"):
        await api.download_video("file:///etc/passwd", str(tmp_path / "out.mp4"))

    api.ark_client = SimpleNamespace(
        content_generation=SimpleNamespace(
            tasks=SimpleNamespace(
                get=lambda task_id: SimpleNamespace(status="succeeded", content=None)
            )
        )
    )
    res = await api._poll_ark("task-1", timeout=5)
    assert res["status"] == "failed"
    assert res["error_type"] == "invalid_provider_response"


def test_config_lut_filenames_exist_with_exact_case():
    actual_names = {p.name for p in config.LUTS_DIR.iterdir() if p.is_file()}
    for mood, filename in config.MOOD_LUT_MAP.items():
        assert filename in actual_names, f"LUT for mood {mood!r} missing exact match: {filename}"
        assert "Log" not in filename and "LOG" not in filename and "Slog" not in filename, (
            f"Rec709 LUT map should not use Log LUT: {mood} -> {filename}"
        )


class _CapturingPipeline:
    captured_kwargs: dict = {}

    def __init__(self, *, run_workspace: RunWorkspace, **kwargs):
        self.run_workspace = run_workspace
        self._resuming = True
        _CapturingPipeline.captured_kwargs = dict(kwargs)

    @classmethod
    def from_workspace(cls, workspace: Path):
        return cls(run_workspace=RunWorkspace.resume(workspace))

    async def run(self):
        return ""


@pytest_asyncio.fixture
async def security_client(tmp_path: Path):
    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=_CapturingPipeline))
    client = TestClient(server)
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_web_server_csrf_guards_headers_and_take_policy_forwarding(security_client: TestClient):
    # Cross-origin Origin blocked
    resp = await security_client.post(
        "/api/runs",
        json={"request": "test", "platforms": ["youtube"]},
        headers={"Origin": "https://evil.example"},
    )
    assert resp.status == 403
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"

    # Cross-site Sec-Fetch-Site blocked
    resp = await security_client.post(
        "/api/runs",
        json={"request": "test", "platforms": ["youtube"]},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert resp.status == 403

    # Simple text/plain POST blocked
    resp = await security_client.post(
        "/api/runs",
        data='{"request":"test","platforms":["youtube"]}',
        headers={"Content-Type": "text/plain"},
    )
    assert resp.status == 415

    # Valid JSON POST forwards take_policy to pipeline_factory
    resp = await security_client.post(
        "/api/runs",
        json={"request": "test", "platforms": ["youtube"], "take_policy": "single_pass"},
    )
    assert resp.status == 202
    assert _CapturingPipeline.captured_kwargs.get("take_policy") == "single_pass"


@pytest.mark.asyncio
async def test_web_sse_and_fcpxml_export_and_cleanup_utility(tmp_path: Path):
    from tools.cleanup_output import prune_workspaces
    from xml.etree import ElementTree as ET

    workspace = RunWorkspace.create(
        tmp_path,
        RunOptions(request="15秒产品广告", platforms=["youtube"]),
    )
    shot_file = workspace.path / "shots" / "shot_001.mp4"
    shot_file.parent.mkdir(parents=True, exist_ok=True)
    shot_file.write_bytes(b"mp4-bytes")
    workspace.save_storyboard({
        "title": "产品演示",
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "shots": [{"shot_id": 1, "duration": 5, "scene_description": "镜头1", "prompt_en": "Shot 1"}],
    })
    workspace.record_shot(
        shot_id=1,
        status="success",
        provider_task_id="task-1",
        local_path=str(shot_file),
        quality_score=92,
        technical_quality_score=92,
        semantic_accepted=True,
        observed_end_state={"subject": "product"},
        acceptance_policy="semantic_reviewed",
    )
    workspace.mark_succeeded(str(shot_file))

    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=_CapturingPipeline))
    client = TestClient(server)
    await client.start_server()
    try:
        # SSE endpoint returns initial snapshot and closes for terminal succeeded run
        sse_resp = await client.get(f"/api/runs/{workspace.path.name}/events")
        assert sse_resp.status == 200
        assert "text/event-stream" in sse_resp.headers["Content-Type"]
        body = await sse_resp.text()
        assert "event: run" in body
        assert '"status": "succeeded"' in body

        # FCPXML export produces valid XML with asset-clip
        xml_resp = await client.get(f"/api/runs/{workspace.path.name}/export/fcpxml")
        assert xml_resp.status == 200
        root = ET.fromstring(await xml_resp.text())
        assert root.tag == "fcpxml"
        assert root.find(".//asset-clip") is not None
    finally:
        await client.close()

    # Cleanup prunes failed workspaces while respecting keep_latest & dry_run
    failed_ws = RunWorkspace.create(tmp_path, RunOptions(request="failed run", platforms=["youtube"]))
    failed_ws.mark_failed("boom")
    dry = prune_workspaces(tmp_path, keep_latest=1, failed_only=True, dry_run=True)
    assert dry["dry_run"] is True
    assert workspace.path.name not in dry["removed"]


def test_semantic_review_max_frames_cap_respected(monkeypatch):
    from pipeline.causality import compile_action_contract
    from pipeline.semantic_review import SemanticTakeReviewer

    monkeypatch.setattr(config, "SEMANTIC_REVIEW_MAX_FRAMES", 10)
    contract = compile_action_contract({"shot_id": 1, "duration": 10})
    ts = SemanticTakeReviewer._select_sample_timestamps(
        10.0,
        causal_review=False,
        action_contract=contract,
        action_events=None,
        outcome_review=True,
        window=None,
    )
    assert len(ts) == 10


def test_sqlite_run_index_caches_unchanged_workspaces(tmp_path: Path):
    from pipeline.run_index import RunIndex

    ws = RunWorkspace.create(tmp_path, RunOptions(request="index test", platforms=["youtube"]))
    calls = 0

    def summarize(path: Path, is_active: bool):
        nonlocal calls
        calls += 1
        return {
            "run_id": path.name,
            "status": "created",
            "updated_at": "2026-11-25T10:00:00Z",
            "active": is_active,
            "can_resume": not is_active,
        }

    index = RunIndex(tmp_path)
    first = index.list_summaries(active_run_ids=set(), summarize=summarize, is_locked=lambda _p: False)
    second = index.list_summaries(active_run_ids=set(), summarize=summarize, is_locked=lambda _p: False)
    assert len(first) == 1 and len(second) == 1
    assert calls == 1  # Second call served from SQLite cache without re-reading JSON


@pytest.mark.asyncio
async def test_jianying_zip_export_and_nle_asset_links(tmp_path: Path):
    import io
    import json
    import zipfile

    ws = RunWorkspace.create(
        tmp_path,
        RunOptions(request="15秒产品广告", aspect_ratio="9:16", platforms=["youtube"]),
    )
    clip = ws.path / "shots" / "shot_001.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"mp4-bytes")
    ws.save_storyboard({
        "title": "剪映测试",
        "aspect_ratio": "9:16",
        "resolution": "480p",
        "shots": [
            {
                "shot_id": 1,
                "duration": 5,
                "scene_description": "镜头1",
                "prompt_en": "Shot 1",
                "subtitle_text": "开场字幕",
            }
        ],
    })
    ws.record_shot(
        shot_id=1,
        status="success",
        provider_task_id="task-jy-1",
        local_path=str(clip),
        quality_score=90,
        technical_quality_score=90,
        semantic_accepted=True,
        observed_end_state={"subject": "item"},
        acceptance_policy="semantic_reviewed",
    )
    ws.mark_succeeded(str(clip))

    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=_CapturingPipeline))
    client = TestClient(server)
    await client.start_server()
    try:
        detail_resp = await client.get(f"/api/runs/{ws.path.name}")
        detail = await detail_resp.json()
        assert detail["assets"]["fcpxml_url"].endswith("/export/fcpxml")
        assert detail["assets"]["jianying_url"].endswith("/export/jianying")

        jy_resp = await client.get(detail["assets"]["jianying_url"])
        assert jy_resp.status == 200
        assert jy_resp.content_type == "application/zip"
        with zipfile.ZipFile(io.BytesIO(await jy_resp.read())) as zf:
            names = zf.namelist()
            content_name = next(n for n in names if n.endswith("draft_content.json"))
            meta_name = next(n for n in names if n.endswith("draft_meta_info.json"))
            draft = json.loads(zf.read(content_name))
            meta = json.loads(zf.read(meta_name))
            assert draft["canvas_config"]["ratio"] == "9:16"
            assert len(draft["materials"]["videos"]) == 1
            assert len(draft["materials"]["texts"]) == 1
            assert meta["draft_name"] == "剪映测试"
    finally:
        await client.close()


def test_object_storage_sigv4_presign_and_edge_tts_factory(monkeypatch):
    from datetime import datetime, timezone
    from tools.object_storage import ObjectStorageConfig, presign_url
    from tools.tts import EdgeTTSEngine, _voiceover_profile, get_tts_engine

    cfg = ObjectStorageConfig(
        endpoint="https://tos-s3-cn-beijing.volces.com",
        bucket="seedance-media",
        region="cn-beijing",
        access_key="AKTEST123",
        secret_key="SKTEST456",
    )
    url = presign_url(
        cfg,
        method="GET",
        object_key="seedance-previs/abc.mp4",
        expires_seconds=900,
        now=datetime(2026, 11, 25, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert url.startswith("https://tos-s3-cn-beijing.volces.com/seedance-media/seedance-previs/abc.mp4?")
    assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in url
    assert "X-Amz-Signature=" in url

    monkeypatch.setattr(config, "TTS_ENGINE", "edge")
    monkeypatch.setattr(config, "EDGE_TTS_VOICE", "zh-CN-YunxiNeural")
    engine = get_tts_engine({})
    assert isinstance(engine, EdgeTTSEngine)
    profile = _voiceover_profile(engine)
    assert profile["engine"] == "edge"
    assert profile["voice"] == "zh-CN-YunxiNeural"


def test_media_prescreen_detects_black_frozen_clip_and_short_circuits_vlm(tmp_path: Path, monkeypatch):
    import cv2
    import numpy as np
    from pipeline.semantic_review import SemanticTakeReviewer
    from tools.media_prescreen import prescreen_video

    bad_video = tmp_path / "black.mp4"
    writer = cv2.VideoWriter(str(bad_video), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 90))
    black_frame = np.zeros((90, 160, 3), dtype=np.uint8)
    for _ in range(24):
        writer.write(black_frame)
    writer.release()

    report = prescreen_video(bad_video)
    assert report.passed is False
    assert any("黑屏" in issue for issue in report.issues)

    # Verify SemanticTakeReviewer skips remote VLM call when prescreen is enabled
    monkeypatch.setattr(config, "SEMANTIC_REVIEW_PRESCREEN_ENABLED", True)

    class FailIfCalledClient:
        @property
        def chat(self):
            raise AssertionError("VLM must not be called when L1 prescreen rejects video")

    reviewer = SemanticTakeReviewer(tmp_path, client=FailIfCalledClient(), model="vision-test")
    review = reviewer.review(str(bad_video), {"shot_id": 1, "required_visible_entities": ["hero"]})
    assert review.accepted is False
    assert "L1 视觉初筛" in review.failure_reason


def test_cn_en_nlp_heuristics_and_local_image_data_uri_hardening(tmp_path: Path):
    from pipeline.causality import _depth_rank, _horizontal_rank
    from pipeline.participants import _entity_tokens
    from pipeline.storyboard import _check_prop_continuity

    # Chinese entity tokens preserved
    assert "剑客" in _entity_tokens("白衣 剑客")
    # Horizontal sweep does not collapse "left to right" to -1
    assert _horizontal_rank("moving left to right") is None
    assert _horizontal_rank("从左到右") is None
    assert _horizontal_rank("屏幕左侧") == -1
    assert _depth_rank("前景右侧") == 0

    # Punctuated & Chinese introduction verbs accepted
    warnings_en = _check_prop_continuity([
        {"shot_id": 1, "scene_id": "cafe", "continuity_props": [], "prompt_en": "Barista stands at counter."},
        {"shot_id": 2, "scene_id": "cafe", "continuity_props": ["latte_cup"], "prompt_en": "Barista is placing, gently, the latte_cup on wood."},
    ])
    assert warnings_en == []
    warnings_zh = _check_prop_continuity([
        {"shot_id": 1, "scene_id": "hall", "continuity_props": [], "prompt_en": ""},
        {"shot_id": 2, "scene_id": "hall", "continuity_props": ["长剑"], "prompt_en": "", "visual_description": "侠客拔出长剑指向前方"},
    ])
    assert warnings_zh == []

    # Local image data URI rejects non-image files like .env
    secret_file = tmp_path / ".env"
    secret_file.write_text("ARK_API_KEY=secret", encoding="utf-8")
    with pytest.raises(ValueError, match="仅允许读取图片格式"):
        SeedanceAPI._local_image_to_data_uri(str(secret_file))


@pytest.mark.asyncio
async def test_run_options_anchor_persistence_and_web_cleanup_and_csrf_redo(tmp_path: Path):
    ws = RunWorkspace.create(
        tmp_path,
        RunOptions(
            request="anchor resume test",
            platforms=["youtube"],
            pregen_anchors=True,
            parallel_waves=False,
        ),
    )
    resumed = VideoPipeline.from_workspace(ws.path)
    assert resumed.pregen_anchors is True
    assert resumed.parallel_waves is False

    # Default RunOptions omits None anchor/wave keys to preserve legacy checkpoint hashes
    legacy_opts = RunOptions(request="legacy", platforms=["youtube"]).model_dump(mode="json")
    assert "pregen_anchors" not in legacy_opts
    assert "parallel_waves" not in legacy_opts

    failed_ws = RunWorkspace.create(tmp_path, RunOptions(request="old failed", platforms=["youtube"]))
    failed_ws.mark_failed("boom")

    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=_CapturingPipeline))
    client = TestClient(server)
    await client.start_server()
    try:
        cfg = await (await client.get("/api/config")).json()
        assert "anchor_pregen_enabled" in cfg
        assert "parallel_wave_execution" in cfg

        # CSRF Content-Type check enforced on /redo and /cleanup too
        bad_redo = await client.post(
            f"/api/runs/{ws.path.name}/shots/1/redo",
            data="{}",
            headers={"Content-Type": "text/plain"},
        )
        assert bad_redo.status == 415

        bad_cleanup = await client.post(
            "/api/maintenance/cleanup",
            data="{}",
            headers={"Content-Type": "text/plain"},
        )
        assert bad_cleanup.status == 415

        # Valid dry-run cleanup reports reclaimable failed run
        dry = await client.post(
            "/api/maintenance/cleanup",
            json={"keep_latest": 0, "older_than_days": 0, "failed_only": True, "dry_run": True},
        )
        assert dry.status == 200
        body = await dry.json()
        assert body["dry_run"] is True
        assert failed_ws.path.name in body["removed"]
    finally:
        await client.close()


def test_previs_object_storage_host_config_and_presigned_validation(monkeypatch):
    from pipeline.successor_previs import configured_host
    from tools.reference_video_url import validate_public_video_url

    monkeypatch.delenv("SEEDANCE_PREVIS_PUBLIC_DIR", raising=False)
    monkeypatch.delenv("SEEDANCE_PREVIS_PUBLIC_URL", raising=False)
    monkeypatch.setenv("SEEDANCE_PREVIS_HOST", "object_storage")
    monkeypatch.delenv("SEEDANCE_OBJECT_STORAGE_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="SEEDANCE_OBJECT_STORAGE_"):
        configured_host()

    monkeypatch.setenv("SEEDANCE_OBJECT_STORAGE_ENDPOINT", "https://tos-cn-beijing.volces.com")
    monkeypatch.setenv("SEEDANCE_OBJECT_STORAGE_BUCKET", "seedance-demo")
    monkeypatch.setenv("SEEDANCE_OBJECT_STORAGE_ACCESS_KEY", "ak_test")
    monkeypatch.setenv("SEEDANCE_OBJECT_STORAGE_SECRET_KEY", "sk_test")
    assert configured_host() == "object_storage"

    sha = "a" * 64
    signed_url = (
        f"https://tos-cn-beijing.volces.com/seedance-demo/seedance-previs/{sha}.mp4"
        "?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeef"
    )
    with pytest.raises(ValueError):
        validate_public_video_url(signed_url)
    parts = validate_public_video_url(signed_url, allow_query=True)
    assert parts.path.endswith(f"/{sha}.mp4")
    assert "X-Amz-Signature=deadbeef" in parts.query


@pytest.mark.asyncio
async def test_web_plan_only_edit_storyboard_authorize_and_cancel(tmp_path: Path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from pipeline.models import RunStatus
    from pipeline.run_state import RunWorkspace
    from web_server import create_app

    class PlanAndSleepPipeline:
        def __init__(self, *, run_workspace: RunWorkspace, plan_only: bool = False, **_kwargs):
            self.run_workspace = run_workspace
            self.plan_only = plan_only
            self._resuming = True

        @classmethod
        def from_workspace(cls, workspace: Path):
            return cls(run_workspace=RunWorkspace.resume(workspace), plan_only=False)

        async def run(self):
            if self.plan_only:
                self.run_workspace.save_storyboard({
                    "title": "草稿标题",
                    "aspect_ratio": "16:9",
                    "resolution": "480p",
                    "shots": [
                        {
                            "shot_id": 1,
                            "duration": 5,
                            "scene_description": "原始场景描述",
                            "prompt_en": "Original English prompt for shot 1",
                            "subtitle_text": "原字幕",
                        }
                    ],
                })
                self.run_workspace.checkpoint("planning_ready", RunStatus.interrupted)
                return str(self.run_workspace.path / "storyboard.json")
            self.run_workspace.checkpoint("generating", RunStatus.running)
            if "SLEEP_ME" in self.run_workspace.options.request:
                await asyncio.sleep(30)
            final_path = self.run_workspace.path / "final.mp4"
            final_path.write_bytes(b"authorized-video")
            self.run_workspace.mark_succeeded(str(final_path))
            return str(final_path)

    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=PlanAndSleepPipeline))
    client = TestClient(server)
    await client.start_server()
    try:
        # 1. Create plan_only run -> stops at planning_ready with budget 0
        resp = await client.post(
            "/api/runs",
            json={
                "request": "15秒咖啡广告",
                "resolution": "480p",
                "aspect_ratio": "16:9",
                "platforms": ["youtube"],
                "plan_only": True,
            },
        )
        assert resp.status == 202
        created = await resp.json()
        run_id = created["run_id"]

        for _ in range(40):
            await asyncio.sleep(0.02)
            detail = await (await client.get(f"/api/runs/{run_id}")).json()
            if detail["stage"] == "planning_ready" and not detail["active"]:
                break

        assert detail["stage"] == "planning_ready"
        assert detail["can_authorize"] is True
        assert detail["can_edit_storyboard"] is True
        assert detail["options"]["paid_take_budget"] == 0
        assert detail["shots"][0]["prompt_en"] == "Original English prompt for shot 1"

        # CSRF 415 check on PATCH /storyboard and POST /authorize
        bad_patch = await client.patch(
            f"/api/runs/{run_id}/storyboard",
            data="{}",
            headers={"Content-Type": "text/plain"},
        )
        assert bad_patch.status == 415
        bad_auth = await client.post(
            f"/api/runs/{run_id}/authorize",
            data="{}",
            headers={"Content-Type": "text/plain"},
        )
        assert bad_auth.status == 415

        # 2. Edit storyboard draft
        patch_resp = await client.patch(
            f"/api/runs/{run_id}/storyboard",
            json={
                "shots": [
                    {
                        "shot_id": 1,
                        "scene_description": "修订后的咖啡萃取特写",
                        "prompt_en": "Macro shot of rich espresso extraction in warm light",
                        "subtitle_text": "新字幕",
                    }
                ]
            },
        )
        assert patch_resp.status == 200
        patched = await patch_resp.json()
        assert patched["shots"][0]["scene_description"] == "修订后的咖啡萃取特写"
        assert patched["shots"][0]["prompt_en"] == "Macro shot of rich espresso extraction in warm light"
        assert patched["shots"][0]["subtitle_text"] == "新字幕"
        assert patched["can_authorize"] is True

        # 3. Authorize & launch generation
        auth_resp = await client.post(
            f"/api/runs/{run_id}/authorize",
            json={"paid_take_budget": 2},
        )
        assert auth_resp.status == 202
        for _ in range(40):
            await asyncio.sleep(0.02)
            done = await (await client.get(f"/api/runs/{run_id}")).json()
            if done["status"] == "succeeded":
                break
        assert done["status"] == "succeeded"
        assert done["options"]["paid_take_budget"] == 2
        assert done["can_edit_storyboard"] is False

        # Editing after completion is rejected
        late_patch = await client.patch(
            f"/api/runs/{run_id}/storyboard",
            json={"shots": [{"shot_id": 1, "scene_description": "不允许修改"}]},
        )
        assert late_patch.status == 400

        # 4. Active run cancellation
        sleep_resp = await client.post(
            "/api/runs",
            json={
                "request": "SLEEP_ME 测试取消运行",
                "resolution": "480p",
                "aspect_ratio": "16:9",
                "platforms": ["youtube"],
            },
        )
        assert sleep_resp.status == 202
        sleep_id = (await sleep_resp.json())["run_id"]
        await asyncio.sleep(0.05)

        cancel_resp = await client.post(f"/api/runs/{sleep_id}/cancel")
        assert cancel_resp.status == 200
        cancelled = await cancel_resp.json()
        assert cancelled["active"] is False
        assert cancelled["status"] == "interrupted"

        # Cancelling an already stopped run returns 409
        again = await client.post(f"/api/runs/{sleep_id}/cancel")
        assert again.status == 409
    finally:
        await client.close()





