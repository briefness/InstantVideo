"""Tests for Stage 1.5 Storyboard-Anchored Keyframes and DAG Wave Parallel Execution."""
from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from pipeline.generator import VideoGenerator
from pipeline.keyframe_anchor import prepare_keyframe_anchors, validate_anchor_image
from pipeline.models import RunOptions
from pipeline.run_state import RunWorkspace
from pipeline.shot_scheduler import plan_shot_waves
from tools.image_api import AnchorImageAPI
from web_server import _run_summary


def _make_textured_png_bytes(seed: int = 1, width: int = 160, height: int = 90) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 220, size=(height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (width - 20, height - 20), (255, 255, 255), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class FakeAnchorImageAPI(AnchorImageAPI):
    def __init__(self, *, black: bool = False):
        super().__init__(api_key="test-key", base_url="https://example.invalid", model="seedream-test")
        self.calls: list[str] = []
        self.black = black

    def _generate_bytes_sync(self, *, prompt: str, size: str) -> bytes:
        self.calls.append(prompt)
        if self.black:
            img = np.zeros((90, 160, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".png", img)
            assert ok
            return buf.tobytes()
        return _make_textured_png_bytes(seed=len(self.calls))


@pytest.mark.asyncio
async def test_anchor_image_api_b64_and_url_validation(tmp_path: Path):
    png_b64 = base64.b64encode(_make_textured_png_bytes(7)).decode("ascii")
    fake_client = SimpleNamespace(
        images=SimpleNamespace(
            generate=lambda **_kw: SimpleNamespace(data=[SimpleNamespace(b64_json=png_b64, url=None)])
        )
    )
    api = AnchorImageAPI(api_key="k", base_url="https://api.example.com", model="seedream-test", client=fake_client)
    out = await api.generate_image(prompt="test frame", output_path=tmp_path / "a.png", aspect_ratio="16:9")
    assert Path(out.path).is_file()
    assert len(out.sha256) == 64
    ok, _ = validate_anchor_image(out.path)
    assert ok is True

    bad_client = SimpleNamespace(
        images=SimpleNamespace(
            generate=lambda **_kw: SimpleNamespace(data=[SimpleNamespace(b64_json=None, url="file:///etc/passwd")])
        )
    )
    bad_api = AnchorImageAPI(api_key="k", base_url="https://api.example.com", client=bad_client)
    with pytest.raises(ValueError, match="无效的锚图下载 URL"):
        await bad_api.generate_image(prompt="bad", output_path=tmp_path / "b.png")


@pytest.mark.asyncio
async def test_prepare_keyframe_anchors_caches_and_skips_seamless(tmp_path: Path):
    storyboard = {
        "aspect_ratio": "16:9",
        "mood": "cinematic",
        "characters": [
            {"name": "hero", "appearance": "tall courier in dark coat"},
        ],
        "shots": [
            {"shot_id": 1, "scene_id": "alley", "continuity_from_previous": "none", "prompt_en": "Hero enters alley"},
            {"shot_id": 2, "scene_id": "alley", "continuity_from_previous": "seamless", "prompt_en": "Hero runs"},
            {"shot_id": 3, "scene_id": "roof", "continuity_from_previous": "intentional_cut", "prompt_en": "Hero on roof"},
        ],
    }
    api = FakeAnchorImageAPI()
    first = await prepare_keyframe_anchors(tmp_path, storyboard, image_api=api)
    assert "hero" in first.character_anchors
    assert set(first.shot_anchors.keys()) == {1, 3}  # Shot 2 is seamless -> skipped
    assert first.contact_sheet_path and Path(first.contact_sheet_path).is_file()
    assert first.generated_count == 3
    assert first.reused_count == 0
    assert len(api.calls) == 3

    # Second run reuses 100% of cached anchors with zero new API calls
    second = await prepare_keyframe_anchors(tmp_path, storyboard, image_api=api)
    assert second.generated_count == 0
    assert second.reused_count == 3
    assert len(api.calls) == 3


@pytest.mark.asyncio
async def test_prepare_keyframe_anchors_rejects_black_image(tmp_path: Path):
    storyboard = {
        "aspect_ratio": "16:9",
        "shots": [{"shot_id": 1, "scene_id": "s1", "prompt_en": "test"}],
    }
    api = FakeAnchorImageAPI(black=True)
    with pytest.raises(RuntimeError, match="校验失败"):
        await prepare_keyframe_anchors(tmp_path, storyboard, image_api=api)


def test_plan_shot_waves_respects_continuity_and_unlocks_parallelism():
    shots = [
        {"shot_id": 1, "scene_id": "alley", "continuity_from_previous": "none", "characters": ["hero"]},
        {"shot_id": 2, "scene_id": "alley", "continuity_from_previous": "seamless", "characters": ["hero"]},
        {"shot_id": 3, "scene_id": "roof", "continuity_from_previous": "intentional_cut", "characters": ["hero"]},
        {"shot_id": 4, "scene_id": "sky", "continuity_from_previous": "intentional_cut", "characters": []},
    ]

    # Without pre-generated character anchor: Shot 3 waits for Shot 1 (hero anchor); Shot 4 runs in Wave 1 with Shot 1!
    waves_no_pregen = plan_shot_waves(shots)
    assert [[n.shot_id for n in w] for w in waves_no_pregen] == [[1, 4], [2, 3]]

    # With pre-generated character anchor + shot anchors: Shots 1, 3, 4 run together in Wave 1; seamless Shot 2 waits for Shot 1!
    waves_anchored = plan_shot_waves(
        shots,
        pregenerated_characters=["hero"],
        pregenerated_anchor_shot_ids=[1, 3, 4],
    )
    assert [[n.shot_id for n in w] for w in waves_anchored] == [[1, 3, 4], [2]]

    # Strict serial fallback when parallel_enabled=False
    waves_serial = plan_shot_waves(shots, parallel_enabled=False)
    assert [[n.shot_id for n in w] for w in waves_serial] == [[1], [2], [3], [4]]


@pytest.mark.asyncio
async def test_generator_runs_pregen_anchors_and_parallel_waves_concurrently(tmp_path: Path):
    storyboard = {
        "title": "并行锚图测试",
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "mood": "cinematic",
        "characters": [{"name": "hero", "appearance": "courier in red jacket"}],
        "shots": [
            {
                "shot_id": 1,
                "duration": 5,
                "scene_id": "street",
                "continuity_from_previous": "none",
                "characters": ["hero"],
                "prompt_en": "Hero stands on a rainy neon street at dusk.",
            },
            {
                "shot_id": 2,
                "duration": 5,
                "scene_id": "rooftop",
                "continuity_from_previous": "intentional_cut",
                "characters": ["hero"],
                "prompt_en": "Hero surveys the skyline from a quiet rooftop.",
            },
            {
                "shot_id": 3,
                "duration": 5,
                "scene_id": "bridge",
                "continuity_from_previous": "intentional_cut",
                "characters": [],
                "prompt_en": "Rain ripples across an empty steel bridge under warm streetlights.",
            },
        ],
    }

    in_flight = 0
    max_in_flight = 0
    seen_refs: dict[int, tuple[list[str] | None, str | None]] = {}

    class ConcurrentFakeProvider:
        supports_last_frame = True

        async def generate(self, **kwargs):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            prompt = kwargs["prompt"]
            sid = 1 if "neon street" in prompt else 2 if "rooftop" in prompt else 3
            seen_refs[sid] = (kwargs.get("image_urls"), kwargs.get("image_role"))
            await asyncio.sleep(0.05)
            in_flight -= 1
            return {
                "status": "succeeded",
                "provider_task_id": f"task-{sid}",
                "video_url": f"https://example.invalid/shot_{sid}.mp4",
                "last_frame_url": None,
            }

        async def download_video(self, _url: str, save_path: str) -> str:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            Path(save_path).write_bytes(b"fake-mp4-bytes")
            return save_path

    ws = RunWorkspace.create(tmp_path, RunOptions(request="parallel anchor test", platforms=["youtube"]))
    anchor_api = FakeAnchorImageAPI()
    generator = VideoGenerator(
        str(ws.path),
        review_content=False,
        pregen_anchors=True,
        anchor_api=anchor_api,
        parallel_waves=True,
    )
    generator.api = ConcurrentFakeProvider()

    with (
        patch("pipeline.generator.check_video_quality", return_value={"pass": True, "quality_score": 92, "issues": []}),
        patch("pipeline.generator.extract_frame", side_effect=lambda _v, out, timestamp=None: Path(out).write_bytes(b"jpg")),
        patch("tools.ffmpeg_ops.get_video_duration", return_value=5.0),
        patch("pipeline.generator.capture_output"),
        patch("pipeline.generator.ensure_presentation", side_effect=lambda path, *_a, **_kw: path),
        patch("pipeline.generator.resolve_presentation", side_effect=lambda path, *_a, **_kw: path),
        patch("pipeline.generator.ensure_storyboard_ready"),
    ):
        results = await generator.generate_all(storyboard)

    assert [r.shot_id for r in results] == [1, 2, 3]
    assert all(r.status == "success" for r in results)
    # All 3 independent pre-anchored shots executed concurrently in Wave 1!
    assert max_in_flight >= 2
    # Shot 1 & 2 received BOTH keyframe anchor AND pre-generated character portrait!
    assert seen_refs[1][1] == "reference_image" and len(seen_refs[1][0] or []) == 2
    assert seen_refs[2][1] == "reference_image" and len(seen_refs[2][0] or []) == 2
    # Character-free Shot 3 received its keyframe anchor as first_frame!
    assert seen_refs[3][1] == "first_frame" and len(seen_refs[3][0] or []) == 1

    # Web summary exposes anchor_url & contact_sheet_url
    ws.record_shot(
        shot_id=1,
        status="success",
        provider_task_id="task-1",
        local_path=results[0].local_path,
        quality_score=92,
        technical_quality_score=92,
    )
    summary = _run_summary(ws.path)
    assert summary is not None
    assert summary["shots"][0]["anchor_url"].endswith("/anchors/shot_001_anchor.png")
    assert summary["assets"]["contact_sheet_url"].endswith("/anchors/contact_sheet.jpg")
