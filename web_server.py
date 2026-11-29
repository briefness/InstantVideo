#!/usr/bin/env python3
"""Local web workbench for the existing Seedance pipeline."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlparse

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from aiohttp import web

import config
from pipeline.models import RunOptions
from pipeline.orchestrator import VideoPipeline
from pipeline.run_state import MANIFEST_FILENAME, RunWorkspace


WEB_ROOT = Path(__file__).parent / "web"
LOGGER = logging.getLogger(__name__)

OUTPUT_ROOT_KEY = web.AppKey("output_root", Path)
ACTIVE_RUNS_KEY = web.AppKey("active_runs", dict[str, asyncio.Task[None]])
ACTIVE_CANCELLERS_KEY = web.AppKey("active_cancellers", dict[str, Callable[[], None]])
PIPELINE_FACTORY_KEY = web.AppKey("pipeline_factory", object)
WEB_TOKEN_KEY = web.AppKey("web_token", str | None)
MAX_CONCURRENT_WEB_RUNS = max(1, int(os.getenv("SEEDANCE_MAX_CONCURRENT_WEB_RUNS", "4")))

STYLE_OPTIONS = (
    "cinematic",
    "energetic",
    "warm",
    "cold",
    "dramatic",
    "futuristic",
    "premium",
)
MEDIA_SUFFIXES = {".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp", ".srt"}


def _json_error(message: str, *, status: int = 400) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _workspace_path(output_root: Path, run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id:
        raise web.HTTPNotFound()
    workspace = (output_root / run_id).resolve()
    if workspace.parent != output_root.resolve():
        raise web.HTTPNotFound()
    if not (workspace / MANIFEST_FILENAME).is_file():
        raise web.HTTPNotFound()
    return workspace


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _media_url(run_id: str, workspace: Path, value: str | None) -> str | None:
    if not value or value.startswith(("http://", "https://", "data:")):
        return None
    path = Path(value)
    candidate = (path if path.is_absolute() else workspace / path).resolve()
    try:
        relative = candidate.relative_to(workspace.resolve())
    except ValueError:
        return None
    if not candidate.is_file() or candidate.suffix.lower() not in MEDIA_SUFFIXES:
        return None
    return f"/media/{quote(run_id)}/{quote(relative.as_posix(), safe='/')}"


def _execution_locked(workspace: Path) -> bool:
    if fcntl is None:
        return (workspace / ".execution.lock").exists()
    try:
        fd = os.open(workspace / '.execution.lock', os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def _run_summary(
    workspace: Path,
    *,
    active: bool = False,
    include_storyboard: bool = True,
) -> dict[str, Any] | None:
    manifest = _read_json(workspace / MANIFEST_FILENAME)
    if not manifest:
        return None

    run_id = str(manifest.get("run_id") or workspace.name)
    options = manifest.get("options") if isinstance(manifest.get("options"), dict) else {}
    shots_state = manifest.get("shots") if isinstance(manifest.get("shots"), dict) else {}
    storyboard = _read_json(workspace / "storyboard.json") if include_storyboard else None
    storyboard_shots = {
        str(shot.get("shot_id")): shot
        for shot in (storyboard or {}).get("shots", [])
        if isinstance(shot, dict) and shot.get("shot_id") is not None
    }

    shots: list[dict[str, Any]] = []
    for shot_id in sorted(
        shots_state,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    ):
        state = shots_state.get(shot_id)
        if not isinstance(state, dict):
            continue
        detail = storyboard_shots.get(str(shot_id), {})
        video_url = _media_url(run_id, workspace, state.get('local_path'))
        errors = list(state.get('errors', []))
        if video_url and detail.get('presentation_policy'):
            from pipeline.presentation_media import resolve_presentation
            raw_path = Path(state['local_path'])
            raw_path = raw_path if raw_path.is_absolute() else workspace / raw_path
            try:
                presented = resolve_presentation(str(raw_path), detail, workspace)
                video_url = _media_url(run_id, workspace, presented)
            except (OSError, ValueError):
                video_url = None
                if state.get('semantic_accepted') is not None:
                    errors.append('镜头呈现文件缺失或已变化，暂不可预览；原片保留。')
        from pipeline.provider_prompt import has_explicit_action_contract

        action_contract = bool(detail and has_explicit_action_contract(detail))
        previs_url: str | None = None
        if str(shot_id).isdigit():
            cont_data = _read_json(workspace / "continuations" / f"shot_{int(shot_id):03d}.json")
            previs_sha = ((cont_data or {}).get("successor_previs") or {}).get("sha256")
            if isinstance(previs_sha, str) and len(previs_sha) == 64:
                previs_url = _media_url(run_id, workspace, f"successor_previs/{previs_sha}.mp4")
        shots.append(
            {
                "shot_id": state.get("shot_id", shot_id),
                "status": state.get("status", "pending"),
                "duration": detail.get("duration"),
                "scene_description": detail.get("scene_description", ""),
                "visual_description": detail.get("visual_description", ""),
                "primary_action": detail.get("primary_action", ""),
                "prompt_en": detail.get("prompt_en", ""),
                "subtitle_text": detail.get("subtitle_text", ""),
                "has_action_contract": action_contract,
                "camera": (detail.get("camera") or {}).get("composition", "")
                if isinstance(detail.get("camera"), dict)
                else "",
                "quality_score": state.get("quality_score", 0),
                "technical_quality_score": state.get("technical_quality_score", 0),
                "semantic_accepted": state.get("semantic_accepted"),
                "review_warnings": state.get('review_warnings', []),
                "rejection_evidence": state.get("rejection_evidence", []),
                "attempts": state.get("attempts", 0),
                "errors": errors,
                "video_url": video_url,
                "poster_url": _media_url(run_id, workspace, state.get("last_frame_url")),
                "anchor_url": (
                    _media_url(run_id, workspace, f"anchors/shot_{int(shot_id):03d}_anchor.png")
                    if str(shot_id).isdigit() else None
                ),
                "previs_url": previs_url,
                "take_history": [
                    {
                        "take_id": item.get("take_id"),
                        "disposition": item.get("disposition"),
                        "quality_score": item.get("quality_score", 0),
                        "semantic_accepted": item.get("semantic_accepted"),
                        "video_url": _media_url(run_id, workspace, item.get("local_path")),
                    }
                    for item in (state.get("take_history") or [])
                    if isinstance(item, dict)
                ],
            }
        )

    successful_shots = sum(shot["status"] == "success" for shot in shots)
    reservations = (manifest.get("paid_take_budget") or {}).get("reservations", [])
    used_takes = sum(
        isinstance(item, dict) and item.get("status") in {"submitted", "reconciled"}
        for item in reservations
    )
    final_url = _media_url(run_id, workspace, manifest.get("final_path"))
    exports = {
        platform: _media_url(run_id, workspace, f"exports/{platform}.mp4")
        for platform in options.get("platforms", [])
    }
    exports = {name: url for name, url in exports.items() if url}
    poster_url = next((shot["poster_url"] for shot in reversed(shots) if shot["poster_url"]), None)
    status = str(manifest.get("status", "created"))
    in_memory_active = active
    active = active or _execution_locked(workspace)
    if status == 'running' and not active:
        status = 'interrupted'
    has_submissions = bool(reservations) or any(
        isinstance(state, dict)
        and (state.get("provider_task_id") or state.get("pending_task") or state.get("take_history"))
        for state in shots_state.values()
    )
    can_authorize = (
        not active
        and manifest.get("stage") == "planning_ready"
        and status == "interrupted"
        and not has_submissions
        and (workspace / "storyboard.json").is_file()
    )
    delivery = _read_json(workspace / 'delivery_report.json') or {}
    review_warnings = delivery.get('warnings', [f"Shot {s['shot_id']}: {w}"
                                               for s in shots for w in s['review_warnings']])

    return {
        "run_id": run_id,
        "status": status,
        "stage": manifest.get("stage", "initialized"),
        "created_at": manifest.get("created_at"),
        "updated_at": manifest.get("updated_at"),
        "request": options.get("request", ""),
        "options": {
            "resolution": options.get("resolution", config.DEFAULT_RESOLUTION),
            "aspect_ratio": options.get("aspect_ratio", config.DEFAULT_RATIO),
            "style": options.get("style", "cinematic"),
            "crew": options.get("crew"),
            "music": Path(options["music_path"]).name if options.get("music_path") else None,
            "platforms": options.get("platforms", []),
            "paid_take_budget": options.get("paid_take_budget"),
            "take_policy": options.get("take_policy", "completion_first"),
            "motion_control": options.get("motion_control", "auto"),
            "delivery_mode": options.get("delivery_mode", "reviewed"),
            "pregen_anchors": options.get("pregen_anchors"),
            "parallel_waves": options.get("parallel_waves"),
        },
        "assigned_crew": ((storyboard.get('production_plan') or {}).get('performance_team') or 'off')
                         if storyboard and options.get('crew') else None,
        "title": (storyboard or {}).get("title", "") if include_storyboard else "",
        "mood": (storyboard or {}).get("mood", "") if include_storyboard else "",
        "total_duration": (storyboard or {}).get("total_duration") if include_storyboard else None,
        "shots": shots if include_storyboard else [],
        "review_warnings": review_warnings,
        "progress": {"completed": successful_shots, "total": len(shots)},
        "budget": {
            "used": used_takes,
            "limit": options.get("paid_take_budget"),
            "estimated": (manifest.get("paid_take_budget") or {}).get("estimated_takes", 0),
        },
        "assets": {
            "final_url": final_url,
            "poster_url": poster_url,
            "exports": exports,
            "contact_sheet_url": _media_url(run_id, workspace, "anchors/contact_sheet.jpg"),
            "fcpxml_url": f"/api/runs/{quote(run_id)}/export/fcpxml" if (final_url or successful_shots > 0) else None,
            "jianying_url": f"/api/runs/{quote(run_id)}/export/jianying" if (final_url or successful_shots > 0) else None,
        },
        "error": manifest.get("error"),
        "active": active,
        "can_cancel": in_memory_active,
        "can_authorize": can_authorize,
        "can_edit_storyboard": can_authorize,
        "can_resume": not active and not can_authorize and status in {"created", "failed", "interrupted"},
    }


def _music_options() -> list[dict[str, str]]:
    if not config.MUSIC_DIR.is_dir():
        return []
    return [
        {"value": path.name, "label": path.stem.replace("_", " ")}
        for path in sorted(config.MUSIC_DIR.iterdir())
        if path.is_file() and path.suffix.lower() in {".mp3", ".wav", ".m4a", ".flac"}
    ]


def _parse_create_payload(payload: Any) -> RunOptions:
    if not isinstance(payload, dict):
        raise ValueError("请求格式无效")
    request = str(payload.get("request", "")).strip()
    if not request:
        raise ValueError("视频需求不能为空")
    if len(request) > 4000:
        raise ValueError("视频需求不能超过 4000 个字符")

    music_name = payload.get("music")
    music_path: str | None = None
    if music_name:
        if Path(str(music_name)).name != str(music_name):
            raise ValueError("背景音乐无效")
        candidate = (config.MUSIC_DIR / str(music_name)).resolve()
        if candidate.parent != config.MUSIC_DIR.resolve() or not candidate.is_file():
            raise ValueError("背景音乐不存在")
        music_path = str(candidate)

    platforms = payload.get("platforms", ["youtube", "tiktok"])
    if not isinstance(platforms, list) or not platforms:
        raise ValueError("至少选择一个导出平台")

    budget = payload.get("paid_take_budget")
    if budget in ("", None):
        budget = None
    elif isinstance(budget, bool):
        raise ValueError("付费 Take 预算必须是非负整数")
    else:
        try:
            budget = int(budget)
        except (TypeError, ValueError) as exc:
            raise ValueError("付费 Take 预算必须是非负整数") from exc

    take_policy = payload.get('take_policy', 'completion_first')
    if take_policy not in ('completion_first', 'single_pass'):
        raise ValueError('生成策略必须为保留各镜头首次机会或每镜头仅提交一次')
    pregen_anchors = payload.get("pregen_anchors")
    if pregen_anchors is not None:
        pregen_anchors = bool(pregen_anchors)
    parallel_waves = payload.get("parallel_waves")
    if parallel_waves is not None:
        parallel_waves = bool(parallel_waves)
    return RunOptions(
        request=request,
        resolution=str(payload.get("resolution", config.DEFAULT_RESOLUTION)),
        aspect_ratio=str(payload.get("aspect_ratio", config.DEFAULT_RATIO)),
        style=str(payload.get("style", "cinematic")).strip(),
        crew=payload.get('crew','auto'),
        music_path=music_path,
        platforms=[str(platform) for platform in platforms],
        paid_take_budget=budget,
        take_policy=take_policy,
        delivery_mode=('reviewed' if payload.get('delivery_mode') == 'strict'
                       else payload.get("delivery_mode", "reviewed")),
        motion_control=payload.get("motion_control", "auto"),
        pregen_anchors=pregen_anchors,
        parallel_waves=parallel_waves,
    )


def _run_pipeline_in_thread(pipeline: Any, cancel_state: dict[str, Any]) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        inner_task = loop.create_task(pipeline.run())
        with cancel_state["lock"]:
            cancel_state["loop"] = loop
            cancel_state["inner_task"] = inner_task
            already_cancelled = cancel_state["cancelled"]
        if already_cancelled:
            inner_task.cancel()
        loop.run_until_complete(inner_task)
    except asyncio.CancelledError:
        workspace = getattr(pipeline, "run_workspace", None)
        if workspace is not None and workspace.manifest.status.value in {"created", "running"}:
            try:
                workspace.mark_interrupted("任务已手动取消")
            except Exception:
                LOGGER.debug("mark_interrupted skipped after cancel", exc_info=True)
    finally:
        with cancel_state["lock"]:
            cancel_state["loop"] = None
            cancel_state["inner_task"] = None
        loop.close()


async def _execute_pipeline(
    app: web.Application,
    run_id: str,
    pipeline: Any,
    cancel_state: dict[str, Any],
) -> None:
    try:
        await asyncio.to_thread(_run_pipeline_in_thread, pipeline, cancel_state)
    except Exception:
        LOGGER.exception("Seedance run %s stopped", run_id)
    finally:
        app[ACTIVE_RUNS_KEY].pop(run_id, None)
        app[ACTIVE_CANCELLERS_KEY].pop(run_id, None)


def _start_pipeline(app: web.Application, run_id: str, pipeline: Any) -> None:
    cancel_state: dict[str, Any] = {
        "lock": threading.Lock(),
        "loop": None,
        "inner_task": None,
        "cancelled": False,
    }

    def _trigger_cancel() -> None:
        with cancel_state["lock"]:
            cancel_state["cancelled"] = True
            loop = cancel_state.get("loop")
            inner = cancel_state.get("inner_task")
        if loop is not None and inner is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(inner.cancel)
            except RuntimeError:
                pass

    app[ACTIVE_CANCELLERS_KEY][run_id] = _trigger_cancel
    task = asyncio.create_task(_execute_pipeline(app, run_id, pipeline, cancel_state))
    app[ACTIVE_RUNS_KEY][run_id] = task


async def index(_request: web.Request) -> web.StreamResponse:
    return web.FileResponse(WEB_ROOT / "index.html")


async def get_config(_request: web.Request) -> web.Response:
    return web.json_response(
        {
            "resolutions": list(config.SUPPORTED_RESOLUTIONS),
            "aspect_ratios": list(config.SUPPORTED_ASPECT_RATIOS),
            "platforms": list(config.SUPPORTED_PLATFORMS),
            "styles": list(STYLE_OPTIONS),
            "music": _music_options(),
            "api_ready": bool(config.ARK_API_KEY or config.ARK_API_KEY_SEEDANCE),
            "semantic_review_enabled": config.SEMANTIC_REVIEW_ENABLED,
            "anchor_pregen_enabled": config.ANCHOR_PREGEN_ENABLED,
            "parallel_wave_execution": config.PARALLEL_WAVE_EXECUTION,
            "tts_engine": config.TTS_ENGINE,
        }
    )


def _collect_run_summaries(output_root: Path, active_run_ids: set[str]) -> list[dict[str, Any]]:
    from pipeline.run_index import RunIndex

    index = RunIndex(output_root)
    return index.list_summaries(
        active_run_ids=active_run_ids,
        summarize=lambda ws, is_active: _run_summary(ws, active=is_active, include_storyboard=False),
        is_locked=_execution_locked,
        manifest_filename=MANIFEST_FILENAME,
    )


async def list_runs(request: web.Request) -> web.Response:
    output_root = request.app[OUTPUT_ROOT_KEY]
    active_ids = set(request.app[ACTIVE_RUNS_KEY])
    runs = await asyncio.to_thread(_collect_run_summaries, output_root, active_ids)
    return web.json_response({"runs": runs})


async def get_run(request: web.Request) -> web.Response:
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    summary = await asyncio.to_thread(
        _run_summary,
        workspace,
        active=workspace.name in request.app[ACTIVE_RUNS_KEY],
    )
    if not summary:
        raise web.HTTPNotFound()
    return web.json_response(summary)


async def create_run(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
        options = _parse_create_payload(payload)
    except json.JSONDecodeError:
        return _json_error("请求格式无效")
    except ValueError as exc:
        return _json_error(str(exc))

    plan_only = bool(payload.get("plan_only", False))
    if plan_only and options.paid_take_budget is None:
        options = options.model_copy(update={"paid_take_budget": 0})

    if len(request.app[ACTIVE_RUNS_KEY]) >= MAX_CONCURRENT_WEB_RUNS:
        return _json_error(
            f"当前并发运行任务已达上限 ({MAX_CONCURRENT_WEB_RUNS})，请等待已有任务完成",
            status=429,
        )

    workspace = RunWorkspace.create(request.app[OUTPUT_ROOT_KEY], options)
    pipeline_factory = request.app[PIPELINE_FACTORY_KEY]
    extra_kwargs: dict[str, Any] = {}
    if options.pregen_anchors is not None:
        extra_kwargs["pregen_anchors"] = options.pregen_anchors
    if options.parallel_waves is not None:
        extra_kwargs["parallel_waves"] = options.parallel_waves
    if plan_only:
        extra_kwargs["plan_only"] = True
    pipeline = pipeline_factory(
        resolution=options.resolution,
        aspect_ratio=options.aspect_ratio,
        style=options.style,
        crew=options.crew,
        music_path=options.music_path,
        platforms=options.platforms,
        paid_take_budget=options.paid_take_budget,
        take_policy=options.take_policy,
        delivery_mode=options.delivery_mode,
        motion_control=options.motion_control,
        run_workspace=workspace,
        **extra_kwargs,
    )
    pipeline._resuming = False
    _start_pipeline(request.app, workspace.path.name, pipeline)
    return web.json_response(
        _run_summary(workspace.path, active=True),
        status=202,
    )


async def cancel_run(request: web.Request) -> web.Response:
    """Cancel an active in-process run cleanly without killing the server."""
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    run_id = workspace.name
    canceller = request.app[ACTIVE_CANCELLERS_KEY].get(run_id)
    task = request.app[ACTIVE_RUNS_KEY].get(run_id)
    if canceller is None or task is None:
        return _json_error("该任务当前未在本服务中运行", status=409)
    canceller()
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
        pass
    summary = _run_summary(workspace, active=run_id in request.app[ACTIVE_RUNS_KEY])
    return web.json_response(summary or {"run_id": run_id, "status": "interrupted"})


async def update_storyboard(request: web.Request) -> web.Response:
    """Edit storyboard draft fields before authorizing paid video generation."""
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    run_id = workspace.name
    if run_id in request.app[ACTIVE_RUNS_KEY] or _execution_locked(workspace):
        return _json_error("任务正在运行，无法编辑分镜", status=409)
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _json_error("请求格式无效")
    if not isinstance(payload, dict):
        return _json_error("请求格式无效")

    try:
        ws = RunWorkspace.resume(workspace)
        storyboard = ws.load_storyboard(include_observations=False)
    except ValueError as exc:
        return _json_error(str(exc), status=400)

    if "title" in payload:
        title = str(payload["title"]).strip()
        if not title:
            return _json_error("标题不能为空")
        storyboard["title"] = title

    shot_updates = payload.get("shots")
    if shot_updates is not None:
        if not isinstance(shot_updates, list):
            return _json_error("shots 必须为列表")
        by_id = {
            int(shot["shot_id"]): shot
            for shot in storyboard.get("shots", [])
            if isinstance(shot, dict) and shot.get("shot_id") is not None
        }
        from pipeline.provider_prompt import has_explicit_action_contract

        legacy_editable_fields = ("scene_description", "prompt_en", "visual_description", "subtitle_text")
        contract_editable_fields = ("visual_description", "subtitle_text")
        for patch in shot_updates:
            if not isinstance(patch, dict) or "shot_id" not in patch:
                return _json_error("每个镜头修改项必须包含 shot_id")
            try:
                sid = int(patch["shot_id"])
            except (TypeError, ValueError):
                return _json_error("无效的镜头编号")
            target = by_id.get(sid)
            if target is None:
                return _json_error(f"镜头 {sid} 不存在于分镜草稿中")
            is_contract = has_explicit_action_contract(target)
            if is_contract:
                for blocked in ("scene_description", "prompt_en"):
                    if blocked in patch:
                        incoming = patch[blocked]
                        if not isinstance(incoming, str):
                            return _json_error(f"镜头 {sid} 的 {blocked} 必须为字符串")
                        if incoming.strip() != str(target.get(blocked) or "").strip():
                            return _json_error(
                                f"镜头 {sid} 使用结构化动作合约，修改 {blocked} 不会改变视频指令；"
                                "请编辑 visual_description 或 subtitle_text"
                            )
            allowed = contract_editable_fields if is_contract else legacy_editable_fields
            for field in allowed:
                if field in patch:
                    val = patch[field]
                    if not isinstance(val, str):
                        return _json_error(f"镜头 {sid} 的 {field} 必须为字符串")
                    cleaned = val.strip()
                    if field in ("scene_description", "prompt_en") and not cleaned:
                        return _json_error(f"镜头 {sid} 的 {field} 不能为空")
                    target[field] = cleaned

    try:
        await asyncio.to_thread(ws.update_draft_storyboard, storyboard)
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), status=400)
    return web.json_response(_run_summary(workspace, active=False))


async def authorize_run(request: web.Request) -> web.Response:
    """Authorize a planning_ready draft workspace and start video generation."""
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    run_id = workspace.name
    if run_id in request.app[ACTIVE_RUNS_KEY] or _execution_locked(workspace):
        return _json_error("该任务正在运行", status=409)
    if len(request.app[ACTIVE_RUNS_KEY]) >= MAX_CONCURRENT_WEB_RUNS:
        return _json_error(
            f"当前并发运行任务已达上限 ({MAX_CONCURRENT_WEB_RUNS})，请等待已有任务完成",
            status=429,
        )

    payload: dict[str, Any] = {}
    if request.can_read_body:
        try:
            body = await request.json()
            if isinstance(body, dict):
                payload = body
        except json.JSONDecodeError:
            return _json_error("请求格式无效")

    budget = payload.get("paid_take_budget")
    if budget in ("", None):
        storyboard = _read_json(workspace / "storyboard.json") or {}
        budget = max(1, len(storyboard.get("shots") or []))
    elif isinstance(budget, bool):
        return _json_error("授权提交次数必须是正整数")
    else:
        try:
            budget = int(budget)
        except (TypeError, ValueError):
            return _json_error("授权提交次数必须是正整数")

    try:
        ws = RunWorkspace.resume(workspace)
        await asyncio.to_thread(ws.authorize_planned_generation, budget)
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), status=400)

    pipeline_factory = request.app[PIPELINE_FACTORY_KEY]
    pipeline = pipeline_factory.from_workspace(workspace)
    pipeline.plan_only = False
    _start_pipeline(request.app, run_id, pipeline)
    return web.json_response(_run_summary(workspace, active=True), status=202)


async def resume_run(request: web.Request) -> web.Response:
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    run_id = workspace.name
    if run_id in request.app[ACTIVE_RUNS_KEY] or _execution_locked(workspace):
        return _json_error("该任务正在运行", status=409)
    if len(request.app[ACTIVE_RUNS_KEY]) >= MAX_CONCURRENT_WEB_RUNS:
        return _json_error(
            f"当前并发运行任务已达上限 ({MAX_CONCURRENT_WEB_RUNS})，请等待已有任务完成",
            status=429,
        )

    pipeline_factory = request.app[PIPELINE_FACTORY_KEY]
    pipeline = pipeline_factory.from_workspace(workspace)
    _start_pipeline(request.app, run_id, pipeline)
    return web.json_response(_run_summary(workspace, active=True), status=202)


async def stream_run_events(request: web.Request) -> web.StreamResponse:
    """Server-Sent Events stream for live run status updates."""
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    run_id = workspace.name
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)
    last_payload: str | None = None
    try:
        while True:
            summary = await asyncio.to_thread(
                _run_summary,
                workspace,
                active=run_id in request.app[ACTIVE_RUNS_KEY],
            )
            if not summary:
                break
            encoded = json.dumps(summary, ensure_ascii=False)
            if encoded != last_payload:
                await response.write(f"event: run\ndata: {encoded}\n\n".encode("utf-8"))
                last_payload = encoded
            if not summary["active"] and summary["status"] in {"succeeded", "failed", "interrupted"}:
                break
            await asyncio.sleep(1.0)
    except (asyncio.CancelledError, ConnectionResetError):
        pass
    return response


async def export_fcpxml(request: web.Request) -> web.Response:
    """Export accepted shots or final render as an FCPXML 1.9 timeline."""
    from tools.fcpxml import build_fcpxml

    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    try:
        xml_text = await asyncio.to_thread(build_fcpxml, workspace)
    except (FileNotFoundError, ValueError) as exc:
        return _json_error(str(exc), status=400)
    filename = f"{workspace.name}.fcpxml"
    return web.Response(
        text=xml_text,
        content_type="application/xml",
        charset="utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def export_jianying(request: web.Request) -> web.Response:
    """Export accepted shots/subtitles as a JianYing / CapCut draft ZIP bundle."""
    from tools.jianying_export import build_jianying_zip

    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    try:
        archive = await asyncio.to_thread(build_jianying_zip, workspace)
    except (FileNotFoundError, ValueError) as exc:
        return _json_error(str(exc), status=400)
    filename = f"{workspace.name}_jianying_draft.zip"
    return web.Response(
        body=archive,
        content_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def redo_from_shot(request: web.Request) -> web.Response:
    """Non-destructively fork a revision from *shot_id* preserving prior accepted shots."""
    from pipeline.shot_revision import prepare_revision

    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    run_id = workspace.name
    if run_id in request.app[ACTIVE_RUNS_KEY] or _execution_locked(workspace):
        return _json_error("父任务正在运行，请等待完成后再发起重拍", status=409)
    if len(request.app[ACTIVE_RUNS_KEY]) >= MAX_CONCURRENT_WEB_RUNS:
        return _json_error(
            f"当前并发运行任务已达上限 ({MAX_CONCURRENT_WEB_RUNS})，请等待已有任务完成",
            status=429,
        )
    try:
        shot_id = int(request.match_info["shot_id"])
    except ValueError:
        return _json_error("无效的镜头编号")

    payload: dict[str, Any] = {}
    if request.can_read_body:
        try:
            body = await request.json()
            if isinstance(body, dict):
                payload = body
        except json.JSONDecodeError:
            return _json_error("请求格式无效")

    budget = payload.get("paid_take_budget")
    if budget is None:
        storyboard = _read_json(workspace / "storyboard.json") or {}
        ids = [s.get("shot_id") for s in (storyboard.get("shots") or []) if isinstance(s, dict)]
        budget = max(1, len(ids) - ids.index(shot_id)) if shot_id in ids else 1
    elif isinstance(budget, bool):
        return _json_error("重拍预算必须为正整数")
    else:
        try:
            budget = int(budget)
        except (TypeError, ValueError):
            return _json_error("重拍预算必须为正整数")

    try:
        revision_workspace = await asyncio.to_thread(prepare_revision, workspace, shot_id, budget)
    except (ValueError, OSError) as exc:
        return _json_error(str(exc), status=400)

    pipeline_factory = request.app[PIPELINE_FACTORY_KEY]
    pipeline = pipeline_factory.from_workspace(revision_workspace)
    _start_pipeline(request.app, revision_workspace.name, pipeline)
    return web.json_response(_run_summary(revision_workspace, active=True), status=202)


async def cleanup_runs(request: web.Request) -> web.Response:
    """Safely inspect or prune old/failed workspaces without touching locked active runs."""
    from tools.cleanup_output import prune_workspaces

    try:
        payload = await request.json() if request.can_read_body else {}
    except json.JSONDecodeError:
        return _json_error("请求格式无效")
    if not isinstance(payload, dict):
        return _json_error("请求格式无效")
    try:
        keep_latest = max(0, int(payload.get("keep_latest", 20)))
        older_than_days = max(0.0, float(payload.get("older_than_days", 0.0)))
    except (TypeError, ValueError):
        return _json_error("清理参数必须为非负数值")
    failed_only = bool(payload.get("failed_only", True))
    include_paid = bool(payload.get("include_paid", False))
    dry_run = bool(payload.get("dry_run", True))

    report = await asyncio.to_thread(
        prune_workspaces,
        request.app[OUTPUT_ROOT_KEY],
        keep_latest=keep_latest,
        older_than_days=older_than_days,
        failed_only=failed_only,
        include_paid=include_paid,
        dry_run=dry_run,
    )
    return web.json_response(report)


async def get_media(request: web.Request) -> web.StreamResponse:
    workspace = _workspace_path(request.app[OUTPUT_ROOT_KEY], request.match_info["run_id"])
    relative = request.match_info["path"]
    candidate = (workspace / relative).resolve()
    try:
        candidate.relative_to(workspace)
    except ValueError:
        raise web.HTTPNotFound() from None
    if not candidate.is_file() or candidate.suffix.lower() not in MEDIA_SUFFIXES:
        raise web.HTTPNotFound()
    return web.FileResponse(candidate)


def _apply_security_headers(response: web.StreamResponse) -> web.StreamResponse:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    return response


def _expected_web_token() -> str:
    return (os.getenv("SEEDANCE_WEB_TOKEN") or "").strip()


def _request_has_valid_token(request: web.Request, expected: str) -> bool:
    auth = (request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        candidate = auth[7:].strip()
        if candidate and hmac.compare_digest(candidate, expected):
            return True
    header_tok = (request.headers.get("X-Seedance-Token") or "").strip()
    if header_tok and hmac.compare_digest(header_tok, expected):
        return True
    cookie_tok = (request.cookies.get("seedance_token") or "").strip()
    if cookie_tok and hmac.compare_digest(cookie_tok, expected):
        return True
    return False


@web.middleware
async def _security_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
    configured = request.app.get(WEB_TOKEN_KEY)
    expected_token = _expected_web_token() if configured is None else configured
    set_auth_cookie = False
    if expected_token:
        if request.path == "/" and request.method == "GET":
            query_tok = (request.query.get("token") or "").strip()
            if query_tok and hmac.compare_digest(query_tok, expected_token):
                set_auth_cookie = True
        elif request.path.startswith(("/api/", "/media/")):
            if not _request_has_valid_token(request, expected_token):
                return _apply_security_headers(
                    _json_error("未授权访问，请提供有效的 SEEDANCE_WEB_TOKEN", status=401)
                )

    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        fetch_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if fetch_site and fetch_site not in {"same-origin", "same-site", "none"}:
            return _apply_security_headers(_json_error("禁止跨站写操作", status=403))
        origin = (request.headers.get("Origin") or "").strip()
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme not in {"http", "https"} or parsed.netloc != request.host:
                return _apply_security_headers(_json_error("禁止跨源写操作", status=403))
        if (
            request.path in {"/api/runs", "/api/maintenance/cleanup"}
            or request.path.endswith(("/redo", "/storyboard", "/authorize"))
        ) and request.content_type != "application/json":
            return _apply_security_headers(_json_error("请求 Content-Type 必须为 application/json", status=415))

    response = _apply_security_headers(await handler(request))
    if set_auth_cookie:
        response.set_cookie(
            "seedance_token",
            expected_token,
            httponly=True,
            samesite="Strict",
            path="/",
        )
    return response


async def _shutdown_active_runs(app: web.Application) -> None:
    for canceller in list(app[ACTIVE_CANCELLERS_KEY].values()):
        canceller()
    tasks = list(app[ACTIVE_RUNS_KEY].values())
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def create_app(
    *,
    output_root: Path | None = None,
    pipeline_factory: Any = VideoPipeline,
    web_token: str | None = None,
) -> web.Application:
    app = web.Application(
        client_max_size=128 * 1024,
        middlewares=[_security_middleware],
    )
    app[OUTPUT_ROOT_KEY] = (output_root or config.OUTPUT_DIR).resolve()
    app[ACTIVE_RUNS_KEY] = {}
    app[ACTIVE_CANCELLERS_KEY] = {}
    app[PIPELINE_FACTORY_KEY] = pipeline_factory
    app[WEB_TOKEN_KEY] = None if web_token is None else web_token.strip()
    app.on_shutdown.append(_shutdown_active_runs)
    app.router.add_get("/", index)
    app.router.add_get("/api/config", get_config)
    app.router.add_get("/api/runs", list_runs)
    app.router.add_post("/api/runs", create_run)
    app.router.add_get("/api/runs/{run_id}", get_run)
    app.router.add_get("/api/runs/{run_id}/events", stream_run_events)
    app.router.add_get("/api/runs/{run_id}/export/fcpxml", export_fcpxml)
    app.router.add_get("/api/runs/{run_id}/export/jianying", export_jianying)
    app.router.add_post("/api/runs/{run_id}/shots/{shot_id}/redo", redo_from_shot)
    app.router.add_patch("/api/runs/{run_id}/storyboard", update_storyboard)
    app.router.add_post("/api/runs/{run_id}/authorize", authorize_run)
    app.router.add_post("/api/runs/{run_id}/cancel", cancel_run)
    app.router.add_post("/api/runs/{run_id}/resume", resume_run)
    app.router.add_post("/api/maintenance/cleanup", cleanup_runs)
    app.router.add_get("/media/{run_id}/{path:.+}", get_media)
    app.router.add_static("/static", WEB_ROOT, show_index=False)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Seedance Web 工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not _expected_web_token():
        LOGGER.warning(
            "Web 工作台正在监听非本机回环地址 (%s) 且未设置 SEEDANCE_WEB_TOKEN；建议配置令牌以保护付费 API 额度",
            args.host,
        )
    web.run_app(create_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
