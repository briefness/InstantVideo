"""Regression tests for pipeline hardening: draft contracts, wave safety, anchors, TOS/S3, L1 prescreen, and NLE exports."""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET
import zipfile

from aiohttp.test_utils import TestClient, TestServer
import cv2
import numpy as np
import pytest

import config
from pipeline.generator import ShotResult, VideoGenerator
from pipeline.keyframe_anchor import prepare_keyframe_anchors
from pipeline.models import RunOptions, RunStatus
from pipeline.run_state import RunWorkspace
from pipeline.semantic_review import SemanticTakeReviewer
from pipeline.shot_scheduler import plan_shot_waves
from tools.fcpxml import build_fcpxml
from tools.image_api import AnchorImageAPI
from tools.jianying_export import build_jianying_draft, build_jianying_zip
from tools.media_prescreen import prescreen_video
from tools.object_storage import ObjectStorageConfig, presign_url, upload_and_presign
from web_server import create_app


def _make_textured_png_bytes(seed: int = 1, width: int = 160, height: int = 90) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 220, size=(height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), (255, 255, 255), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.mark.asyncio
async def test_action_contract_draft_edit_guard_and_stale_artifact_archival(tmp_path: Path):
    ws = RunWorkspace.create(
        tmp_path,
        RunOptions(request="15秒竹林对决", platforms=["youtube"], paid_take_budget=0),
    )
    ws.save_storyboard({
        "title": "竹林对决",
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "shots": [
            {
                "shot_id": 1,
                "duration": 5,
                "scene_id": "bamboo",
                "scene_description": "青衫剑客拔剑迎敌",
                "visual_description": "细雨竹林，青灰冷调光线",
                "prompt_en": "Legacy unused prompt",
                "subtitle_text": "风起竹林",
                "interaction_geometry": {"effect_phase": "active"},
            }
        ],
    })
    ws.checkpoint("planning_ready", RunStatus.interrupted)
    (ws.path / "result_admission.json").write_text('{"stale": true}', encoding="utf-8")
    (ws.path / "scene_binding_review.json").write_text('{"stale": true}', encoding="utf-8")
    (ws.path / "generation_preview.json").write_text('{"stale": true}', encoding="utf-8")

    class DummyPipeline:
        @classmethod
        def from_workspace(cls, workspace: Path):
            return cls()

        async def run(self):
            return ""

    server = TestServer(create_app(output_root=tmp_path, pipeline_factory=DummyPipeline))
    client = TestClient(server)
    await client.start_server()
    try:
        detail = await (await client.get(f"/api/runs/{ws.path.name}")).json()
        assert detail["shots"][0]["has_action_contract"] is True
        assert detail["shots"][0]["visual_description"] == "细雨竹林，青灰冷调光线"

        # Editing prompt_en on an Action Contract shot is rejected with explicit guidance
        blocked = await client.patch(
            f"/api/runs/{ws.path.name}/storyboard",
            json={"shots": [{"shot_id": 1, "prompt_en": "Trying to bypass contract"}]},
        )
        assert blocked.status == 400
        err = await blocked.json()
        assert "结构化动作合约" in err["error"]

        # Editing visual_description & subtitle_text succeeds and archives stale planning artifacts
        ok_resp = await client.patch(
            f"/api/runs/{ws.path.name}/storyboard",
            json={
                "shots": [
                    {
                        "shot_id": 1,
                        "visual_description": "细雨竹林，晨雾逆光与湿润竹叶反光",
                        "subtitle_text": "剑出寒光",
                    }
                ]
            },
        )
        assert ok_resp.status == 200
        updated = await ok_resp.json()
        assert updated["shots"][0]["visual_description"] == "细雨竹林，晨雾逆光与湿润竹叶反光"
        assert updated["shots"][0]["subtitle_text"] == "剑出寒光"

        # Stale artifacts moved to draft_revisions/<stamp>/ rather than deleted
        assert not (ws.path / "result_admission.json").exists()
        assert not (ws.path / "scene_binding_review.json").exists()
        assert not (ws.path / "generation_preview.json").exists()
        archived = list((ws.path / "draft_revisions").glob("*/result_admission.json"))
        assert len(archived) == 1
    finally:
        await client.close()


def test_same_scene_shots_stay_serialized_even_with_pregenerated_anchors():
    shots = [
        {"shot_id": 1, "scene_id": "alley", "continuity_from_previous": "none", "characters": ["hero"]},
        {"shot_id": 2, "scene_id": "alley", "continuity_from_previous": "intentional_cut", "characters": ["hero"]},
        {"shot_id": 3, "scene_id": "roof", "continuity_from_previous": "intentional_cut", "characters": ["hero"]},
    ]
    waves = plan_shot_waves(
        shots,
        pregenerated_characters=["hero"],
        pregenerated_anchor_shot_ids=[1, 2, 3],
    )
    # Shot 2 is same-scene as Shot 1 -> MUST wait for Shot 1; cross-scene Shot 3 can run with Shot 1!
    assert [[n.shot_id for n in w] for w in waves] == [[1, 3], [2]]


@pytest.mark.asyncio
async def test_parallel_wave_settles_sibling_success_before_raising_exception(tmp_path: Path):
    storyboard = {
        "title": "异常收敛测试",
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "shots": [
            {"shot_id": 1, "duration": 5, "scene_id": "s1", "continuity_from_previous": "none", "prompt_en": "Shot 1"},
            {"shot_id": 2, "duration": 5, "scene_id": "s2", "continuity_from_previous": "intentional_cut", "prompt_en": "Shot 2"},
        ],
    }
    recorded: list[ShotResult] = []
    clip1 = tmp_path / "shots" / "shot_001.mp4"
    clip1.parent.mkdir(parents=True, exist_ok=True)
    clip1.write_bytes(b"mp4-1")

    generator = VideoGenerator(
        str(tmp_path),
        on_progress=lambda r: recorded.append(r),
        review_content=False,
        parallel_waves=True,
    )

    async def fake_generate_single(shot, prev_last_frame, prev_shot, storyboard):
        if shot["shot_id"] == 1:
            await asyncio.sleep(0.01)
            return ShotResult(
                shot_id=1,
                status="success",
                local_path=str(clip1),
                technical_quality_score=95,
                quality_score=95,
                model_used="mock",
            )
        raise RuntimeError("shot 2 network boom")

    with (
        patch.object(generator, "_generate_single_shot", side_effect=fake_generate_single),
        patch("pipeline.generator.ensure_storyboard_ready"),
        patch("pipeline.generator.resolve_presentation", side_effect=lambda p, *_a, **_kw: p),
    ):
        with pytest.raises(RuntimeError, match="shot 2 network boom"):
            await generator.generate_all(storyboard)

    # Even though Shot 2 raised, Shot 1's completed result MUST have been settled & persisted!
    assert any(r.shot_id == 1 and r.status == "success" for r in recorded)


@pytest.mark.asyncio
async def test_keyframe_anchors_skip_same_scene_and_pass_character_references(tmp_path: Path):
    seen_calls: list[dict] = []
    png_b64 = base64.b64encode(_make_textured_png_bytes(11)).decode("ascii")

    def fake_generate(**kwargs):
        seen_calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(b64_json=png_b64, url=None)])

    fake_client = SimpleNamespace(images=SimpleNamespace(generate=fake_generate))
    api = AnchorImageAPI(api_key="k", base_url="https://api.example.com", model="seedream-test", client=fake_client)

    storyboard = {
        "aspect_ratio": "16:9",
        "mood": "cinematic",
        "characters": [{"name": "hero", "appearance": "silver armor"}],
        "shots": [
            {"shot_id": 1, "scene_id": "hall", "continuity_from_previous": "none", "characters": ["hero"], "prompt_en": "Hero enters hall"},
            {"shot_id": 2, "scene_id": "hall", "continuity_from_previous": "intentional_cut", "characters": ["hero"], "prompt_en": "Close up in same hall"},
            {"shot_id": 3, "scene_id": "courtyard", "continuity_from_previous": "intentional_cut", "characters": ["hero"], "prompt_en": "Hero in courtyard"},
        ],
    }

    bundle = await prepare_keyframe_anchors(tmp_path, storyboard, image_api=api)
    assert "hero" in bundle.character_anchors
    # Shot 2 shares scene_id="hall" with Shot 1 -> skipped to preserve real tail-frame handoff
    assert set(bundle.shot_anchors.keys()) == {1, 3}
    # Shot anchor calls received character portrait via extra_body={"image": ...}
    shot_calls = [c for c in seen_calls if "Cinematic film keyframe still" in c["prompt"]]
    assert len(shot_calls) == 2
    assert all("extra_body" in c and "image" in c["extra_body"] for c in shot_calls)


def test_object_storage_virtual_host_and_head_dedup(tmp_path: Path):
    cfg = ObjectStorageConfig(
        endpoint="https://tos-s3-cn-beijing.volces.com",
        bucket="seedance-media",
        region="cn-beijing",
        access_key="AKTEST",
        secret_key="SKTEST",
        addressing_style="virtual",
    )
    now = datetime(2026, 11, 26, 8, 0, 0, tzinfo=timezone.utc)
    url = presign_url(cfg, method="GET", object_key="seedance-previs/clip.mp4", expires_seconds=600, now=now)
    assert url.startswith("https://seedance-media.tos-s3-cn-beijing.volces.com/seedance-previs/clip.mp4?")

    # Already bucket-prefixed endpoint must not double-prefix bucket
    cfg_prefixed = ObjectStorageConfig(
        endpoint="https://seedance-media.tos-s3-cn-beijing.volces.com",
        bucket="seedance-media",
        region="cn-beijing",
        access_key="AKTEST",
        secret_key="SKTEST",
        addressing_style="virtual",
    )
    url2 = presign_url(cfg_prefixed, method="GET", object_key="seedance-previs/clip.mp4", expires_seconds=600, now=now)
    assert url2.startswith("https://seedance-media.tos-s3-cn-beijing.volces.com/seedance-previs/clip.mp4?")

    # HEAD hit skips redundant PUT upload
    movie = tmp_path / "sample.mp4"
    movie.write_bytes(b"0123456789abcdef")

    put_called = False

    def fake_head(_url, **_kw):
        return SimpleNamespace(status_code=200, headers={"Content-Length": str(movie.stat().st_size)})

    def fake_put(*_a, **_kw):
        nonlocal put_called
        put_called = True
        return SimpleNamespace(raise_for_status=lambda: None)

    with patch("tools.object_storage.requests.head", side_effect=fake_head), patch(
        "tools.object_storage.requests.put", side_effect=fake_put
    ):
        res = upload_and_presign(movie, cfg=cfg)
    assert res["reused"] is True
    assert put_called is False


def test_prescreen_respects_window_dark_scene_and_persists_audit(tmp_path: Path, monkeypatch):
    # Video: first 1s has textured moving frames (24 frames), second 1s is pure black (24 frames)
    clip = tmp_path / "mixed.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 90))
    rng = np.random.default_rng(42)
    base = rng.integers(50, 180, size=(90, 160, 3), dtype=np.uint8)
    for i in range(24):
        frame = np.roll(base, shift=i * 3, axis=1)
        writer.write(frame)
    black = np.zeros((90, 160, 3), dtype=np.uint8)
    for _ in range(24):
        writer.write(black)
    writer.release()

    # Windowed to first 0.9s -> valid!
    ok_report = prescreen_video(clip, start_seconds=0.0, end_seconds=0.9)
    assert ok_report.passed is True
    assert ok_report.metrics["window_end"] == 0.9

    # Windowed to black second half -> fails!
    bad_report = prescreen_video(clip, start_seconds=1.1, end_seconds=2.0)
    assert bad_report.passed is False

    # Verify SemanticTakeReviewer persists structured .prescreen.json audit file
    black_clip = tmp_path / "all_black.mp4"
    w2 = cv2.VideoWriter(str(black_clip), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 90))
    for _ in range(24):
        w2.write(black)
    w2.release()

    monkeypatch.setattr(config, "SEMANTIC_REVIEW_PRESCREEN_ENABLED", True)

    class NeverCallClient:
        @property
        def chat(self):
            raise AssertionError("VLM should not be called")

    reviewer = SemanticTakeReviewer(tmp_path, client=NeverCallClient(), model="vision-test")
    review = reviewer.review(str(black_clip), {"shot_id": 1, "required_visible_entities": ["hero"]})
    assert review.accepted is False
    audit_files = list((tmp_path / "semantic_reviews").glob("*.prescreen.json"))
    assert len(audit_files) == 1
    audit = json.loads(audit_files[0].read_text(encoding="utf-8"))
    assert audit["version"] == "prescreen-audit-v1"
    assert audit["passed"] is False
    assert audit["issues"]


def test_fcpxml_and_jianying_exporters_preserve_720p_transitions_and_audio(tmp_path: Path):
    bgm = tmp_path / "bgm.mp3"
    bgm.write_bytes(b"fake-bgm")
    ws = RunWorkspace.create(
        tmp_path,
        RunOptions(
            request="720p竖屏测试",
            resolution="720p",
            aspect_ratio="9:16",
            music_path=str(bgm),
            platforms=["tiktok"],
        ),
    )
    shot1 = ws.path / "shots" / "shot_001.mp4"
    shot2 = ws.path / "shots" / "shot_002.mp4"
    shot1.parent.mkdir(parents=True, exist_ok=True)
    shot1.write_bytes(b"mp4-1")
    shot2.write_bytes(b"mp4-2")
    vo1 = ws.path / "vo_001.mp3"
    vo1.write_bytes(b"vo-1")

    ws.save_storyboard({
        "title": "高清竖屏成片",
        "aspect_ratio": "9:16",
        "resolution": "720p",
        "shots": [
            {"shot_id": 1, "duration": 5, "scene_description": "镜头1", "prompt_en": "S1", "subtitle_text": "第一句旁白"},
            {"shot_id": 2, "duration": 4, "scene_description": "镜头2", "prompt_en": "S2", "subtitle_text": ""},
        ],
    })
    for sid, clip in ((1, shot1), (2, shot2)):
        ws.record_shot(
            shot_id=sid,
            status="success",
            provider_task_id=f"t-{sid}",
            local_path=str(clip),
            quality_score=90,
            technical_quality_score=90,
            semantic_accepted=True,
            acceptance_policy="semantic_reviewed",
        )
    ws.bind_edit("e" * 64)
    ws.record_edit_step(
        "voiceover",
        [{"shot_id": 1, "text": "第一句旁白", "duration": 2.5, "audio_path": "vo_001.mp3", "artifact": {"size": 4, "sha256": "0" * 64}}],
    )
    (ws.path / "edit_inputs.json").write_text(
        json.dumps({"transitions": [["crossfade", 0.5]]}),
        encoding="utf-8",
    )

    # FCPXML checks
    xml_text = build_fcpxml(ws.path, fps=24)
    root = ET.fromstring(xml_text)
    fmt = root.find(".//format")
    assert fmt is not None
    assert fmt.attrib["width"] == "720"
    assert fmt.attrib["height"] == "1280"
    assert root.find(".//transition") is not None
    audio_clips = [el for el in root.findall(".//asset-clip") if el.attrib.get("lane") in {"-1", "-2"}]
    assert len(audio_clips) == 2

    # JianYing checks
    draft, _meta = build_jianying_draft(ws.path)
    assert draft["canvas_config"] == {"width": 720, "height": 1280, "ratio": "9:16"}
    assert len(draft["materials"]["videos"]) == 2
    assert len(draft["materials"]["audios"]) == 2
    # Shot 2 starts at 5.0 - 0.5 = 4.5s due to crossfade overlap
    assert draft["tracks"][0]["segments"][1]["target_timerange"]["start"] == 4_500_000
    # Subtitle aligned to voiceover start (0.5s) and duration (2.5s)
    text_track = next(t for t in draft["tracks"] if t["type"] == "text")
    assert text_track["segments"][0]["target_timerange"] == {"start": 500_000, "duration": 2_500_000}

    archive = build_jianying_zip(ws.path)
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        assert any(n.endswith("draft_content.json") for n in zf.namelist())


def test_web_app_js_uses_native_dialog_instead_of_blocking_prompt_confirm():
    app_js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(encoding="utf-8")
    assert "window.prompt(" not in app_js
    assert "window.confirm(" not in app_js
    assert "openActionDialog(" in app_js
