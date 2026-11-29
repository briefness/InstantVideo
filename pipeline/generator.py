"""Stage 2: 视频生成 — 角色一致性 + 降级策略 + 即时下载"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from pathlib import Path
from dataclasses import dataclass, field
from collections.abc import Callable, Mapping
from typing import Optional

import config
from pipeline.continuation import prepare_continuation
from contextlib import ExitStack
from pipeline.successor_transport import submission_materials, video_fingerprints
from pipeline.presentation_media import ensure_presentation, resolve_presentation, source_box
from pipeline.visual_assets import prepare_identity_assets, identity_reference_bindings
from pipeline.identity_observations import IdentityObservations
from tools.seedance_api import (
    SeedanceAPI,
    GenerationResult,
    GenerationStatus,
    SubmittedTaskCheckpointError,
)
from tools.frame_extractor import extract_frame, check_video_quality
from pipeline.storyboard import (
    _apply_coverage_defaults,
    _normalize_continuity_contract,
    _scene_id,
    _should_use_previous_tail_reference,
)
from pipeline.production_plan import reference_policy
from pipeline.reference_binding import resolve_image_references, observed_start_state
from pipeline.provider_operation import execution_intent, render_cast
from pipeline.provider_materials import (
    capture_output, bind_derivation, derivation_path, material_plan, material_prompt, plan_evidence,
    record_request, move_original, receipt_path,
)
from pipeline.participants import visible_character_names
from pipeline.causality import ACTION_CONTRACT_VERSION, compile_action_contract
from pipeline.provider_prompt import (
    compile_normal_provider_prompt,
    compile_policy_safe_prompt,
    has_explicit_action_contract,
)
from pipeline.semantic_review import (
    SEMANTIC_REVIEW_VERSION,
    SemanticReview,
    SemanticReviewUnavailableError,
    SemanticTakeReviewer,
)
from pipeline.readiness import (
    GenerationReadinessError,
    ensure_provider_submission_ready,
    ensure_shot_ready,
    ensure_storyboard_ready,
)
from pipeline.run_state import PaidTakeBudgetExhaustedError
from pipeline.motion_reference import (
    ensure_motion_lineage, motion_prompt_suffix, motion_reference_context,
    prepare_motion_reference, validate_video_reference, validate_workspace_motion,
)
from pipeline.visual_invariants import (
    VISUAL_INVARIANTS_VERSION,
    visual_invariants_fingerprint,
)
from pipeline.failure_evidence import (
    pipeline_state_failure_evidence,
    provider_failure_evidence,
    semantic_review_failure_evidence,
    technical_failure_evidence,
)


_REFERENCE_ROLE_UNSET = object()


@dataclass
class ShotResult:
    shot_id: int
    status: str = "pending"
    local_path: Optional[str] = None
    last_frame_url: Optional[str] = None
    character_ref_path: Optional[str] = None
    quality_score: int = 0
    model_used: str = ""
    resolution_used: str = ""
    attempts: int = 0
    errors: list = field(default_factory=list)
    provider_task_id: Optional[str] = None
    provider_error_type: Optional[str] = None
    provider_error_code: Optional[str] = None
    provider_error_message: Optional[str] = None
    provider_error_locus: Optional[str] = None
    prompt_profile: Optional[str] = None
    prompt_fingerprint: Optional[str] = None
    compiled_contract_version: Optional[str] = None
    compiled_contract_fingerprint: Optional[str] = None
    accepted_contract_version: Optional[str] = None
    accepted_contract_fingerprint: Optional[str] = None
    semantic_evaluator_version: Optional[str] = None
    acceptance_policy: Optional[str] = None
    review_warnings: list[str] = field(default_factory=list)
    recovery_actions: list[str] = field(default_factory=list)
    prompt_attempts: list[dict] = field(default_factory=list)
    rejection_evidence: list[dict] = field(default_factory=list)
    technical_quality_score: int = 0
    semantic_accepted: Optional[bool] = None
    observed_end_state: dict[str, str] = field(default_factory=dict)
    reference_chain_depth: Optional[int] = None


class RemoteTaskPendingError(RuntimeError):
    """A paid remote task is still unresolved, so the run must pause."""

    def __init__(self, result: ShotResult, workspace: Path):
        self.result = result
        self.workspace = workspace
        task_id = result.provider_task_id or "unknown"
        super().__init__(
            f"远端任务 {task_id} 仍在处理，流水线已暂停且不会提交后续镜头；"
            f"请稍后运行 python main.py --resume {workspace}"
        )


class ProgressPersistenceError(RuntimeError):
    """Run state could not be persisted; continuing could duplicate paid work."""


class SubmissionInspected(GenerationReadinessError):
    def __init__(self, report):
        super().__init__('正式请求已核验，停止于付费预留前')
        self.report = report


class VideoGenerator:
    """视频生成引擎 — 角色一致性优先 + 画面衔接"""

    def __init__(
        self,
        output_dir: str,
        on_progress: Callable[[ShotResult], None] | None = None,
        reserve_paid_take: Callable[[int], str] | None = None,
        confirm_paid_take_submission: Callable[[str, str], None] | None = None,
        reconcile_paid_take: Callable[[str, str | None], None] | None = None,
        release_unsubmitted_paid_take: Callable[[str], None] | None = None,
        resume_tasks: Mapping[int, Mapping[str, object]] | None = None,
        resume_task_ids: Mapping[int, str] | None = None,
        accepted_shot_artifacts: Mapping[int, Mapping[str, object]] | None = None,
        check_paid_take: Callable[[int], None] | None = None,
        review_content: bool | None = None,
        review_mode: str | None = None,
        submission_probe=None,
        pregen_anchors: bool | None = None,
        anchor_api: object | None = None,
        parallel_waves: bool | None = None,
    ):
        if review_mode not in (None, 'strict', 'normal') or (review_mode and review_content is False):
            raise ValueError('审查模式不能与跳过审查同时使用')
        self.review_mode = review_mode
        self.pregen_anchors = (
            config.ANCHOR_PREGEN_ENABLED if pregen_anchors is None else bool(pregen_anchors)
        )
        self.anchor_api = anchor_api
        self.parallel_waves = (
            config.PARALLEL_WAVE_EXECUTION if parallel_waves is None else bool(parallel_waves)
        )
        self.api = SeedanceAPI()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "shots").mkdir(exist_ok=True)
        (self.output_dir / "character_refs").mkdir(exist_ok=True)
        self.character_refs: dict[str, str] = {}  # name → 本地图片路径
        self.character_ref_hashes: dict[str, str] = {}  # sha256 → character name
        self._state_lock = threading.Lock()
        self.on_progress = on_progress
        self.reserve_paid_take = reserve_paid_take
        self.submission_probe = submission_probe
        self.check_paid_take = check_paid_take
        self.confirm_paid_take_submission = confirm_paid_take_submission
        self.reconcile_paid_take = reconcile_paid_take
        self.release_unsubmitted_paid_take = release_unsubmitted_paid_take
        # 显式预览只绑定真实参考素材，不把未审查画面补写成已验收末态。
        self._reference_only_delivery = review_content is False
        self.resume_tasks = {
            int(shot_id): dict(descriptor)
            for shot_id, descriptor in (resume_tasks or {}).items()
        }
        self._legacy_resume_task_ids: dict[int, str] = {}
        # Kept only so callers on the older constructor fail closed instead of
        # silently polling an identity that lacks prompt/contract provenance.
        self.resume_task_ids = resume_task_ids or {}
        self.accepted_shot_artifacts = {
            int(shot_id): dict(artifact)
            for shot_id, artifact in (accepted_shot_artifacts or {}).items()
        }
        self.identity_observations = IdentityObservations(self.output_dir,
            has_submissions=bool(self.resume_tasks or self.accepted_shot_artifacts or self.resume_task_ids))
        self.semantic_reviewer = (
            SemanticTakeReviewer(
                self.output_dir, model=config.SEMANTIC_REVIEW_MODEL,
                **({'review_mode': 'normal'} if review_mode == 'normal' else {}),
            )
            if review_mode or (config.SEMANTIC_REVIEW_ENABLED if review_content is None else review_content)
            else None
        )

    @property
    def resume_task_ids(self) -> dict[int, str]:
        """Compatibility view for callers that only retained a provider task ID."""
        return dict(self._legacy_resume_task_ids)

    @resume_task_ids.setter
    def resume_task_ids(self, task_ids: Mapping[int, str]) -> None:
        self._legacy_resume_task_ids = {
            int(shot_id): str(task_id)
            for shot_id, task_id in task_ids.items()
        }
        for shot_id, task_id in self._legacy_resume_task_ids.items():
            self.resume_tasks.setdefault(shot_id, {"task_id": task_id})

    def _notify_progress(self, result: ShotResult) -> None:
        if self.on_progress:
            try:
                self.on_progress(result)
            except Exception as exc:
                raise ProgressPersistenceError(
                    f"Shot {result.shot_id} 状态保存失败，已停止以避免重复生成: {exc}"
                ) from exc

    async def generate_all(self, storyboard: dict) -> list[ShotResult]:
        """
        Generate shots strictly in canonical order.

        角色一致性策略:
        ┌─────────────────────────────────────────────────────────────────┐
        │ 合格镜头: 从已验收中点帧裁出无污染角色身份参考                  │
        │ seamless: first_frame (仅上一尾帧，锁定真实起始状态)            │
        │ 同场景切镜: 已验收尾帧 reference_image，允许新镜头构图       │
        │ 跨场景 intentional_cut: 仅 canonical 角色身份                  │
        └─────────────────────────────────────────────────────────────────┘
        """
        validate_workspace_motion(
            storyboard, self.output_dir, config.SEEDANCE_MODEL,
            accepted_artifacts=self.accepted_shot_artifacts,
        )
        shots = storyboard["shots"]
        self._normalize_continuity(shots)
        ensure_storyboard_ready(storyboard)
        prepared_refs = prepare_identity_assets(
            self.output_dir, storyboard,
            has_submissions=bool(self.resume_tasks or self.accepted_shot_artifacts))
        self.character_refs.update(prepared_refs)
        for name, path in prepared_refs.items():
            with Path(path).open('rb') as handle:
                self.character_ref_hashes[hashlib.file_digest(handle, 'sha256').hexdigest()] = name

        pregenerated_anchor_ids: set[int] = set()
        if self.pregen_anchors and self.submission_probe is None:
            from pipeline.keyframe_anchor import prepare_keyframe_anchors

            print("\n  🖼️ Stage 1.5: 预生成角色定妆锚图与分镜关键帧锚图...")
            anchor_bundle = await prepare_keyframe_anchors(
                self.output_dir,
                storyboard,
                image_api=self.anchor_api,
            )
            for name, path in anchor_bundle.character_anchors.items():
                if name not in self.character_refs:
                    self.character_refs[name] = path
                    with Path(path).open('rb') as handle:
                        self.character_ref_hashes[hashlib.file_digest(handle, 'sha256').hexdigest()] = name
            for shot in shots:
                sid = int(shot["shot_id"])
                if sid in anchor_bundle.shot_anchors:
                    shot["_keyframe_anchor_path"] = anchor_bundle.shot_anchors[sid]
                    pregenerated_anchor_ids.add(sid)
            print(
                f"     ✓ 锚图就绪 (角色: {len(anchor_bundle.character_anchors)}, "
                f"镜头关键帧: {len(anchor_bundle.shot_anchors)}, "
                f"新生成: {anchor_bundle.generated_count}, 复用缓存: {anchor_bundle.reused_count})"
            )

        from pipeline.shot_scheduler import plan_shot_waves

        waves = plan_shot_waves(
            shots,
            pregenerated_characters=self.character_refs.keys(),
            pregenerated_anchor_shot_ids=pregenerated_anchor_ids,
            parallel_enabled=self.parallel_waves and self.submission_probe is None,
        )
        results: list[ShotResult] = [None] * len(shots)  # type: ignore
        accepted_last_frames: dict[int, Optional[str]] = {}
        accepted_prev_shots: dict[int, dict] = {}
        sem = asyncio.Semaphore(max(1, config.MAX_CONCURRENT_GENERATIONS))

        async def _run_node(node) -> tuple[int, Optional[str], Optional[dict], ShotResult]:
            idx = node.index
            shot = shots[idx]
            incoming_last_frame = accepted_last_frames.get(idx - 1) if idx > 0 else None
            incoming_prev_shot = accepted_prev_shots.get(idx - 1) if idx > 0 else None
            if not node.uses_previous_handoff and len(wave) > 1:
                incoming_last_frame = None
                incoming_prev_shot = None
            async with sem:
                print(f"\n  🎬 生成 Shot {shot['shot_id']}...")
                res = await self._generate_single_shot(
                    shot=shot,
                    prev_last_frame=incoming_last_frame,
                    prev_shot=incoming_prev_shot,
                    storyboard=storyboard,
                )
            return idx, incoming_last_frame, incoming_prev_shot, res

        for wave_idx, wave in enumerate(waves, start=1):
            if len(wave) > 1:
                shot_list = ", ".join(f"Shot {n.shot_id}" for n in wave)
                print(f"\n  ⚡ Wave {wave_idx}: 并行执行 {len(wave)} 个无依赖镜头 ({shot_list})")
                raw_outcomes = await asyncio.gather(
                    *(_run_node(node) for node in wave),
                    return_exceptions=True,
                )
            else:
                raw_outcomes = [await _run_node(wave[0])]

            await self._settle_wave_outcomes(
                wave=wave,
                raw_outcomes=raw_outcomes,
                shots=shots,
                storyboard=storyboard,
                results=results,
                accepted_last_frames=accepted_last_frames,
                accepted_prev_shots=accepted_prev_shots,
            )

        return results

    async def _settle_wave_outcomes(
        self,
        *,
        wave,
        raw_outcomes: list,
        shots: list[dict],
        storyboard: dict,
        results: list[ShotResult],
        accepted_last_frames: dict[int, Optional[str]],
        accepted_prev_shots: dict[int, dict],
    ) -> None:
        """先落盘同波次全部已完成镜头的交接与账本状态，再统一上报异常/挂起/失败。"""
        wave_exceptions: list[BaseException] = []
        pending_result: ShotResult | None = None
        failed_shot: tuple[int, ShotResult] | None = None

        for outcome in raw_outcomes:
            if isinstance(outcome, BaseException):
                wave_exceptions.append(outcome)
                continue
            idx, incoming_last_frame, incoming_prev_shot, result = outcome
            shot = shots[idx]
            results[idx] = result

            if result.status == "success":
                provenance = (
                    self._read_generation_provenance(result.local_path)
                    if result.local_path else {}
                )
                role_argument = (
                    provenance.get("image_role")
                    if "image_role" in provenance else _REFERENCE_ROLE_UNSET
                )
                result.reference_chain_depth = self._next_reference_depth(
                    shot,
                    incoming_prev_shot,
                    incoming_last_frame,
                    reference_role=role_argument,
                    reference_fingerprints=provenance.get('reference_fingerprints'),
                    reference_source_fingerprints=provenance.get('reference_source_fingerprints'),
                )
                shot["output_reference_depth"] = result.reference_chain_depth
                self._notify_progress(result)
                accepted_last_frames[idx] = result.last_frame_url
                if result.observed_end_state:
                    shot["observed_end_state"] = result.observed_end_state

                semantic_label = (
                    "通过" if result.semantic_accepted is True
                    else "未启用" if result.semantic_accepted is None
                    else "未通过"
                )
                print(
                    f"     ✓ Shot {shot['shot_id']} 完成 (技术质量: {result.technical_quality_score}, "
                    f"语义验收: {semantic_label}, 模型: {result.model_used})"
                )
                if shot.get("extract_character_ref") and not self.semantic_reviewer:
                    await self._extract_character_ref(shot, result.local_path, storyboard)
                accepted_prev_shots[idx] = {
                    **shot,
                    '_accepted_video_path': resolve_presentation(result.local_path, shot, self.output_dir),
                }
            elif result.status == "running" and pending_result is None:
                pending_result = result
            elif result.status != "success" and failed_shot is None:
                failed_shot = (int(shot["shot_id"]), result)

        if wave_exceptions:
            # 优先保留状态持久化失败或挂起任务异常，避免掩盖不可恢复的账本问题
            for exc_type in (ProgressPersistenceError, RemoteTaskPendingError, PaidTakeBudgetExhaustedError):
                for exc in wave_exceptions:
                    if isinstance(exc, exc_type):
                        raise exc
            raise wave_exceptions[0]

        if pending_result is not None:
            print(
                f"     ⏸ 远端任务 {pending_result.provider_task_id or 'unknown'} "
                "状态未决，暂停后续镜头"
            )
            raise RemoteTaskPendingError(pending_result, self.output_dir)
        if failed_shot is not None:
            sid, bad = failed_shot
            print(f"     ✗ 失败: {bad.errors[-1] if bad.errors else 'unknown'}")
            raise RuntimeError(
                f"Shot {sid} 生成失败，已停止后续镜头；"
                "失败镜头不会成为连续性参考"
            )

    @staticmethod
    def _normalize_continuity(shots: list[dict]) -> None:
        """生成入口再次收紧契约，覆盖旧工作区和外部分镜。"""
        for correction in _normalize_continuity_contract(shots):
            print(f"  [连续性校正] {correction}，改为 intentional_cut")
        _apply_coverage_defaults(shots)

    def _find_independent_shots(self, shots: list[dict]) -> set[int]:
        """识别可独立生成的镜头 (无角色 + 有意切镜 = 纯 T2V, 不依赖前帧)

        保守策略: 只在确定无依赖时才标记为独立, 避免影响画面一致性。
        """
        independent = set()
        for i in range(1, len(shots)):
            shot = shots[i]
            prev = shots[i - 1]

            # 条件 1: 无角色 (insert shot)
            if shot.get("characters"):
                continue
            # 条件 2: 同场景镜头依赖上一镜已接受尾帧，即使摄影机切镜。
            if _scene_id(shot) == _scene_id(prev):
                continue
            # 条件 3: 剪辑契约不依赖上一镜头的尾帧
            continuity = shot.get("continuity_from_previous")
            if continuity == "seamless":
                continue
            # 条件 4: 非首镜 (首镜不需要预生成, 本来就是 T2V)
            independent.add(i)

        if independent:
            ids = [shots[i]["shot_id"] for i in sorted(independent)]
            print(f"  [OPT] 识别到 {len(independent)} 个独立镜头可预生成: Shot {ids}")
        return independent

    @staticmethod
    def _shot_has_character(shot: dict) -> bool:
        """判断镜头是否含角色 (用于设定角色锚点)"""
        return bool(
            shot.get("extract_character_ref")
            or shot.get("characters")
            or shot.get("has_character")
        )

    def _retake_allowed(self, result: ShotResult) -> bool:
        if self.review_mode is not None:
            return False
        if self.check_paid_take:
            try:
                self.check_paid_take(result.shot_id)
            except PaidTakeBudgetExhaustedError as exc:
                result.errors.append(str(exc))
                result.status = 'failed'
                self._notify_progress(result)
                return False
        return True

    def _admit_review(self, result, review, shot, video_path, image_urls, role) -> bool:
        """只在交付层容忍已分类瑕疵，保留原始审查和可交接的真实末态。"""
        from pipeline.review_policy import decide_review, WARNING_POLICY
        result.semantic_accepted = review.accepted
        result.observed_end_state = review.observed_end_state
        decision = decide_review(review, self.review_mode or 'strict')
        if not decision.allowed:
            return False
        result.review_warnings = list(decision.warnings)
        result.accepted_contract_version = ACTION_CONTRACT_VERSION
        result.accepted_contract_fingerprint = self._compiled_contract_fingerprint(shot)
        result.semantic_evaluator_version = SEMANTIC_REVIEW_VERSION
        result.acceptance_policy = WARNING_POLICY if decision.warnings else 'semantic_reviewed'
        result.rejection_evidence = []
        self._write_acceptance_context(shot['shot_id'], video_path, shot, image_urls, role,
                                       policy=result.acceptance_policy)
        self._register_identity_crops(shot_id=shot['shot_id'], video_path=video_path,
                                      crop_boxes=review.identity_crop_boxes, shot=shot)
        if decision.warnings:
            print('     ⚠ 正常模式保留质量警告继续：' + '；'.join(decision.warnings))
        return True

    async def _generate_single_shot(
        self, shot: dict, prev_last_frame: Optional[str],
        prev_shot: Optional[dict], storyboard: dict
    ) -> ShotResult:
        """生成单个镜头 (含缓存 + 降级链 + 429 限流退避)"""

        requested_resolution = storyboard.get("resolution", config.DEFAULT_RESOLUTION)
        prepared_identity_refs = {}
        if (self.output_dir / 'visual_asset_binding.json').exists():
            # Recheck before every submission/recovery; never silently drop an asset
            # that disappeared or changed after the initial preparation stage.
            prepared_identity_refs = prepare_identity_assets(
                self.output_dir, storyboard,
                has_submissions=bool(self.resume_tasks or self.accepted_shot_artifacts))
        self._reconcile_start_state(shot, prev_shot)
        ensure_shot_ready(
            shot,
            previous_frame=prev_last_frame,
            previous_shot=prev_shot,
            character_refs=self.character_refs,
        )
        expected_refs, expected_role = self._build_image_refs(
            shot, prev_last_frame, prev_shot
        )
        if (not self._reference_only_delivery
                and self._has_state_reference(shot, prev_shot, prev_last_frame, expected_refs, expected_role)):
            shot = await asyncio.to_thread(
                prepare_continuation, shot, prev_shot, prev_last_frame, self.output_dir,
                cast=storyboard.get('characters',[]),reference_images=expected_refs or (),
                allow_create=(
                    self.submission_probe is None
                    and shot["shot_id"] not in self.resume_tasks
                    and shot["shot_id"] not in self.accepted_shot_artifacts
                    and not self._generation_provenance_path(shot["shot_id"]).exists()
                ),
            )
            ensure_shot_ready(shot, previous_frame=prev_last_frame,
                              previous_shot=prev_shot, character_refs=self.character_refs)
            expected_refs, expected_role = self._build_image_refs(shot, prev_last_frame, prev_shot)
        motion = prepare_motion_reference(
            shot, storyboard.get("aspect_ratio", "16:9"), self.output_dir, config.SEEDANCE_MODEL
        )
        ensure_motion_lineage(shot, self.output_dir / "shots" / f"shot_{shot['shot_id']:03d}.mp4")
        if motion and (prev_last_frame or prev_shot):
            raise ValueError("动作参考仅支持独立镜头；不能替代上一镜的状态交接")
        if motion:
            validate_video_reference(
                motion.get("video_url") or motion["asset_uri"], config.SEEDANCE_MODEL,
                expected_role, len(expected_refs),
            )
        state_reference_required = self._has_state_reference(
            shot, prev_shot, prev_last_frame, expected_refs, expected_role
        )
        resume_descriptor = self.resume_tasks.pop(shot["shot_id"], None)
        resume_task_id = (
            str(resume_descriptor.get("task_id", "")).strip()
            if isinstance(resume_descriptor, dict)
            else None
        ) or None
        restored = self.accepted_shot_artifacts.pop(shot["shot_id"], None)
        if self.submission_probe is not None and resume_task_id:
            raise GenerationReadinessError('冻结预检不能接管未结算任务')
        if restored:
            return await self._try_restore_accepted_shot(
                restored=restored,
                shot=shot,
                prev_last_frame=prev_last_frame,
                prev_shot=prev_shot,
                storyboard=storyboard,
                expected_refs=expected_refs,
                expected_role=expected_role,
            )

        result = ShotResult(
            shot_id=shot["shot_id"],
            status="running",
            compiled_contract_version=ACTION_CONTRACT_VERSION,
            compiled_contract_fingerprint=self._compiled_contract_fingerprint(shot),
            provider_task_id=resume_task_id,
        )
        if resume_descriptor is None:
            self._notify_progress(result)
        semantic_failure = ""
        rejected_takes = self._unique_rejected_takes(shot["shot_id"])
        rejected_provider_task_ids = self._rejected_provider_task_ids(
            shot["shot_id"]
        )
        if resume_task_id in rejected_provider_task_ids:
            resume_task_id = None
            resume_descriptor = None
            result.provider_task_id = None
        semantic_retake_count = len(rejected_takes)
        prior_outcome, semantic_failure = await self._handle_prior_rejected_takes(
            result=result,
            shot=shot,
            rejected_takes=rejected_takes,
            prev_last_frame=prev_last_frame,
            prev_shot=prev_shot,
            storyboard=storyboard,
            expected_refs=expected_refs,
            expected_role=expected_role,
        )
        if prior_outcome is not None:
            return prior_outcome

        # ─── 缓存检查: dependent takes need matching state provenance ───
        (
            cache_outcome,
            semantic_retake_count,
            semantic_failure,
            resume_task_id,
            resume_descriptor,
        ) = await self._try_reuse_local_cache(
            result=result,
            shot=shot,
            prev_last_frame=prev_last_frame,
            prev_shot=prev_shot,
            storyboard=storyboard,
            expected_refs=expected_refs,
            expected_role=expected_role,
            state_reference_required=state_reference_required,
            resume_task_id=resume_task_id,
            resume_descriptor=resume_descriptor,
            semantic_retake_count=semantic_retake_count,
            semantic_failure=semantic_failure,
        )
        if cache_outcome is not None:
            return cache_outcome

        rate_limit_backoff = 0
        max_rate_limit_retries = 3
        copyright_retry_used = False
        input_text_recompile_used = False

        use_refs = True  # 是否使用参考图 (失败后会关闭)
        for level, deg_config in enumerate(
            config.GENERATION_CHAINS[requested_resolution]
        ):
            if rate_limit_backoff >= max_rate_limit_retries:
                break

            for attempt in range(3):
                # 准备请求尚不等于提交 Take。先隔离候选状态，预算预留成功
                # 才发布，避免准备失败丢失真实任务，也避免新回调串用旧素材。
                candidate = ShotResult(
                    shot_id=result.shot_id,
                    status="running",
                    attempts=result.attempts + 1,
                    model_used=deg_config["model"],
                    resolution_used=deg_config["resolution"],
                    provider_task_id=resume_task_id if resume_descriptor is not None else None,
                    errors=list(result.errors),
                    recovery_actions=list(result.recovery_actions),
                    prompt_attempts=list(result.prompt_attempts),
                    compiled_contract_version=result.compiled_contract_version,
                    compiled_contract_fingerprint=result.compiled_contract_fingerprint,
                    reference_chain_depth=result.reference_chain_depth,
                )

                hosting = ExitStack()
                reservation_id = None
                reservation_settled = False
                try:
                    if resume_descriptor is None and self.check_paid_take:
                        self.check_paid_take(shot['shot_id'])
                    # 先选择参考职责，prompt 才能准确说明每张图的权限边界。
                    if not use_refs:
                        image_urls, role = [], None
                    else:
                        image_urls, role = self._build_image_refs(
                            shot, prev_last_frame, prev_shot
                        )
                    has_state_reference = self._has_state_reference(
                        shot, prev_shot, prev_last_frame, image_urls, role
                    )
                    execution = execution_intent(shot)
                    if resume_descriptor is None:
                        materials = await asyncio.to_thread(
                            hosting.enter_context,
                            submission_materials(
                                image_urls, role, execution, self.output_dir,
                                strict_generated=getattr(self.api, 'requires_original_materials', False),
                            ),
                        )
                    else:
                        materials = material_plan(image_urls, role, execution=execution)
                    if materials and motion:
                        raise GenerationReadinessError('原始人物/状态参考与独立动作参考需联合分配容量；当前不能混用，也不删参考试错')
                    resuming_existing_task = resume_descriptor is not None
                    if resuming_existing_task:
                        if not self._pending_descriptor_matches(
                            resume_descriptor,
                            shot,
                            image_urls,
                            role,
                        ):
                            result.status = "failed"
                            result.errors.append(
                                "待恢复远端任务的提交描述符、编译合同、有效提示词或参考职责与当前请求不匹配；"
                                "已停止且未轮询、未提交新的付费任务"
                            )
                            self._notify_progress(result)
                            return result
                        prompt_profile = str(resume_descriptor["prompt_profile"])
                        prompt_fingerprint = str(resume_descriptor["prompt_fingerprint"])
                        # Polling has no prompt. The submitted prompt remains
                        # immutable in the persisted descriptor and lineage.
                        prompt = ""
                    else:
                        prompt_profile = (
                            "policy_safe" if input_text_recompile_used else "normal"
                        )
                        prompt = ""
                    if not resuming_existing_task and prompt_profile == "policy_safe":
                        prompt = compile_policy_safe_prompt(
                            shot,
                            storyboard=render_cast(storyboard,materials),
                            has_state_reference=has_state_reference,
                            image_role=role,
                            reference_count=len(image_urls),
                            retake_instruction=(
                                compile_action_contract(shot).safe_retake_instruction()
                                if semantic_failure
                                else None
                            ),
                        )
                    elif not resuming_existing_task:
                        if has_explicit_action_contract(shot):
                            prompt = compile_normal_provider_prompt(
                                shot,
                                render_cast(storyboard,materials),
                                has_observed_start=has_state_reference,
                            )
                        else:
                            # Legacy persisted storyboards have no phase owner.
                            prompt = self._inject_character_description(
                                shot["prompt_en"], shot, storyboard
                            )
                            prompt = self._inject_scene_continuity(
                                prompt, shot, prev_shot
                            )
                            prompt = self._inject_shot_contract(
                                prompt, shot, has_observed_start=has_state_reference
                            )
                        if semantic_failure:
                            prompt = (
                                compile_action_contract(shot).retake_instruction(
                                    semantic_failure
                                )
                                + " "
                                + prompt
                            )
                        if copyright_retry_used:
                            prompt = self._inject_copyright_boundary(prompt)
                        if not has_explicit_action_contract(shot) and shot.get("negative_prompt"):
                            prompt += f". {shot['negative_prompt']}"

                        from pipeline.spatial_guidance import reference_kind
                        prompt = self._inject_reference_scope(
                            prompt,
                            role,
                            reference_count=len(image_urls),
                            has_state_reference=has_state_reference,
                            spatial_reference=reference_kind(shot),
                        )
                    if not resuming_existing_task:
                        if prepared_identity_refs:
                            try:
                                prepare_identity_assets(self.output_dir, storyboard, has_submissions=True)
                            except ValueError as exc:
                                raise GenerationReadinessError(str(exc)) from exc
                        prompt = identity_reference_bindings(image_urls, role,
                            self.identity_observations.bindings(self.character_refs, image_urls)) + prompt
                        if motion:
                            validate_video_reference(
                                motion.get("video_url") or motion["asset_uri"],
                                deg_config["model"], role, len(image_urls),
                            )
                            if deg_config["model"] != motion["model"]:
                                raise ValueError("动作参考不允许隐式切换模型")
                            prompt += motion_prompt_suffix(shot)
                        if materials:
                            prompt = material_prompt(prompt, materials)
                        provider_duration = shot["duration"]
                        ensure_provider_submission_ready(
                            prompt,
                            shot,
                            storyboard,
                            prompt_profile=prompt_profile,
                            model=deg_config["model"],
                            resolution=deg_config["resolution"],
                            duration=provider_duration,
                        )
                        prompt_fingerprint = hashlib.sha256(prompt.encode()).hexdigest()
                    generation_provenance = self._generation_provenance(
                        shot,
                        image_urls,
                        role,
                        prompt_profile=prompt_profile,
                        prompt_fingerprint=prompt_fingerprint,
                    )
                    generation_provenance.update(
                        model_used=deg_config['model'], resolution_used=deg_config['resolution'])
                    candidate.prompt_profile = prompt_profile
                    candidate.prompt_fingerprint = prompt_fingerprint
                    prompt_attempt = {
                        "attempt": candidate.attempts,
                        "profile": prompt_profile,
                        "fingerprint": prompt_fingerprint,
                        "outcome": "pending",
                    }
                    reservation_id = None

                    if not resuming_existing_task:
                        if self.submission_probe is not None:
                            report = await self.submission_probe(shot['shot_id'],prompt,materials,image_urls,role,
                                dict(duration=provider_duration,ratio=storyboard.get('aspect_ratio','16:9'),
                                     model=deg_config['model'],resolution=deg_config['resolution'],
                                     generate_audio=shot.get('generate_audio',True),
                                     return_last_frame=self.api.supports_last_frame))
                            raise SubmissionInspected(report)
                        record_request(self.output_dir, shot['shot_id'], candidate.attempts, {
                            'prompt': prompt, 'duration': provider_duration,
                            'ratio': storyboard.get('aspect_ratio', '16:9'),
                            'model': deg_config['model'], 'resolution': deg_config['resolution'],
                            'generate_audio': shot.get('generate_audio', True),
                            'return_last_frame': self.api.supports_last_frame,
                            'provenance': generation_provenance,
                            **({'reference_videos':video_fingerprints(materials)}
                               if materials and materials['operation'].get('previs_video') else {}),
                        })

                    # A new provider task is paid work. Persist its authorization
                    # before the call; existing remote tasks are polling only.
                    reservation_id = None
                    reservation_settled = False
                    if not resuming_existing_task and self.reserve_paid_take:
                        reservation_id = self.reserve_paid_take(shot["shot_id"])
                    result = candidate
                    result.prompt_attempts.append(prompt_attempt)

                    # 调用 API
                    def remember_submission(task_id: str) -> None:
                        nonlocal reservation_settled
                        if reservation_id and self.confirm_paid_take_submission:
                            self.confirm_paid_take_submission(reservation_id, task_id)
                            reservation_settled = True
                        self._write_generation_provenance(
                            shot["shot_id"], generation_provenance, task_id
                        )
                        result.provider_task_id = task_id
                        prompt_attempt["provider_task_id"] = task_id
                        self._notify_progress(result)

                    if resuming_existing_task:
                        gen_result = await self._poll_existing_task(
                            resume_task_id or ""
                        )
                    else:
                        gen_result = await self.api.generate(
                            prompt=prompt,
                            duration=provider_duration,
                            ratio=storyboard.get("aspect_ratio", "16:9"),
                            resolution=deg_config["resolution"],
                            model=deg_config["model"],
                            generate_audio=shot.get("generate_audio", True),
                            return_last_frame=self.api.supports_last_frame,
                            image_urls=image_urls if image_urls else None,
                            image_role=role,
                            **({'provider_materials': materials} if materials else {}),
                            timeout=config.GENERATION_TIMEOUT,
                            task_id=None,
                            on_submitted=remember_submission,
                            **({"reference_video": motion.get("video_url") or motion["asset_uri"],
                                "reference_video_sha256": motion["sha256"]} if motion else {}),
                        )
                    if not resuming_existing_task:
                        from tools.submission_evidence import record_submission_result
                        record_submission_result(self.output_dir, shot['shot_id'], result.attempts, gen_result)
                    if gen_result.get('submission_diagnostic') is not None:
                        prompt_attempt['submission_diagnostic'] = gen_result['submission_diagnostic']
                    if gen_result.get("error_type") == "submission_unknown":
                        # 保留 reserved 账本；没有任务 ID 不等于供应商没有创建任务。
                        reservation_settled = True
                        prompt_attempt["outcome"] = "pending"
                        result.provider_error_type = "submission_unknown"
                        result.provider_error_message = gen_result['error']
                        result.provider_error_locus = 'task_creation'
                        result.status = "running"
                        result.errors.append(gen_result["error"])
                        self._notify_progress(result)
                        return result
                    if gen_result.get("error_type") in {"reference_validation", "authentication", "permission_denied"}:
                        if reservation_id and self.release_unsubmitted_paid_take:
                            self.release_unsubmitted_paid_take(reservation_id)
                        reservation_settled = True
                        prompt_attempt["outcome"] = "failed"
                        result.provider_error_type = gen_result["error_type"]
                        result.provider_error_code = gen_result.get("error_code")
                        result.status = "failed"
                        result.errors.append(gen_result["error"])
                        self._notify_progress(result)
                        return result
                    returned_task_id = gen_result.get("provider_task_id")
                    if (resuming_existing_task and returned_task_id
                            and str(returned_task_id) != str(resume_task_id)):
                        result.status = 'failed'
                        result.provider_error_type = 'provider_identity_mismatch'
                        result.provider_error_locus = 'provider_result'
                        result.errors.append(
                            '恢复查询返回了不同的 provider task；已停止且未下载、未提交新任务')
                        self._notify_progress(result)
                        return result
                    if not resuming_existing_task:
                        resume_task_id = None
                        resume_descriptor = None
                    if returned_task_id:
                        result.provider_task_id = str(returned_task_id)
                        prompt_attempt["provider_task_id"] = result.provider_task_id
                        self._notify_progress(result)
                    if reservation_id and result.provider_task_id and self.reconcile_paid_take:
                        self.reconcile_paid_take(
                            reservation_id,
                            result.provider_task_id,
                        )
                        reservation_settled = True
                    elif reservation_id and self.release_unsubmitted_paid_take:
                        # SeedanceAPI returns no task ID only when task creation
                        # failed before a provider identity existed.
                        self.release_unsubmitted_paid_take(reservation_id)
                        reservation_settled = True
                    if self._is_privacy_failure(gen_result):
                        gen_result["error_type"] = "privacy"
                    if gen_result["status"] == "succeeded":
                        result.provider_error_type = None
                        result.provider_error_code = None
                        result.provider_error_message = None
                        result.provider_error_locus = None
                        prompt_attempt["outcome"] = "succeeded"
                    else:
                        result.provider_error_type = str(
                            gen_result.get("error_type", "unknown")
                        )
                        result.provider_error_code = (
                            str(gen_result["error_code"])
                            if gen_result.get("error_code") else None
                        )
                        result.provider_error_message = str(
                            gen_result.get("error", "unknown")
                        )
                        result.provider_error_locus = str(
                            gen_result.get("error_locus", "unknown")
                        )
                        prompt_attempt["outcome"] = (
                            "pending"
                            if (gen_result.get("status") == "pending"
                                or gen_result.get("error_type") in {"poll_error", "poll_timeout"})
                            else "failed"
                        )
                        prompt_attempt["provider_error_locus"] = (
                            result.provider_error_locus
                        )
                        if result.provider_error_code:
                            prompt_attempt["provider_error_code"] = (
                                result.provider_error_code
                            )
                        prompt_attempt["failure_evidence"] = provider_failure_evidence(
                            result.provider_error_type,
                            error_code=result.provider_error_code,
                            error_locus=result.provider_error_locus,
                        )

                    if (
                        resuming_existing_task
                        and gen_result["status"] not in {"succeeded", "pending"}
                        and gen_result.get("error_type") not in {"poll_error", "poll_timeout"}
                    ):
                        result.status = "failed"
                        result.errors.append(
                            "恢复的远端任务已返回终态失败；不会基于当前状态重新提交新任务"
                        )
                        self._notify_progress(result)
                        return result

                    if gen_result["status"] == "succeeded":
                        # Persist immutable submission lineage before any local
                        # materialization. A download outage must be resumable
                        # as the same remote task, never a new paid submission.
                        self._write_generation_provenance(
                            shot["shot_id"],
                            generation_provenance,
                            result.provider_task_id,
                        )
                        # ⚡ 立即下载
                        local_path = str(
                            self.output_dir / "shots" / f"shot_{shot['shot_id']:03d}.mp4"
                        )
                        prior_receipt = receipt_path(local_path)
                        had_prior_receipt = prior_receipt.is_file()
                        try:
                            await self.api.download_video(
                                gen_result["video_url"], local_path
                            )
                        except Exception as exc:
                            result.status = "running"
                            result.errors.append(
                                "远端任务已成功，但本地下载暂不可用；已保留同一任务身份，"
                                f"恢复时只会继续获取该结果: {exc}"
                            )
                            self._notify_progress(result)
                            return result
                        result.local_path = local_path
                        result.last_frame_url = gen_result.get("last_frame_url")
                        verified_prior_receipt = False
                        if resuming_existing_task and had_prior_receipt:
                            if not self._local_result_receipt_matches(
                                    local_path, resume_task_id or ''):
                                result.status = 'failed'
                                result.provider_error_type = 'provider_result_mismatch'
                                result.provider_error_locus = 'provider_result'
                                result.errors.append(
                                    '同一任务重新取得的原片字节与既有 provider 收据不一致；'
                                    '已停止且不会把变更媒体当作旧 accepted')
                                self._notify_progress(result)
                                return result
                            # Signed result URLs may legitimately rotate or expire.
                            # The sealed task/hash receipt remains authoritative and
                            # must not be rewritten merely because polling returned a
                            # fresh URL for the same immutable bytes.
                            verified_prior_receipt = True
                        if not verified_prior_receipt:
                            capture_output(local_path, gen_result)

                        # 质量检测
                        try:
                            presented = ensure_presentation(local_path, shot, prev_last_frame, self.output_dir)
                            qa = check_video_quality(presented)
                        except Exception as exc:
                            # The original bytes and provider receipt are already
                            # durable. Retry only local presentation/QA on resume.
                            result.status = "running"
                            result.provider_error_type = "local_processing"
                            result.provider_error_locus = "local_processing"
                            result.rejection_evidence = technical_failure_evidence(
                                unavailable=True
                            )
                            result.errors.append(
                                "远端任务已成功，但本地技术 QA 暂不可用；"
                                "恢复时只重试本地步骤且不会重新下载或提交: "
                                f"{exc}"
                            )
                            self._notify_progress(result)
                            return result
                        result.quality_score = qa["quality_score"]
                        result.technical_quality_score = qa["quality_score"]
                        self._write_generation_provenance(
                            shot["shot_id"], generation_provenance,
                            result.provider_task_id,
                        )

                        if not qa["pass"]:
                            result.rejection_evidence = technical_failure_evidence()
                            result.errors.append(f"QA 不通过: {qa['issues']}")
                            result.status = "failed"
                            self._notify_progress(result)
                            print(f"     ⚠ QA 不通过: {qa['issues']}, 停止以避免重复提交")
                            return result

                        # Persist the downloaded take before remote semantic review.
                        # If review is unavailable, resume reuses this local video.
                        result.status = "running"
                        self._notify_progress(result)

                        if self.semantic_reviewer:
                            review = await self._review_take(
                                local_path,
                                shot,
                                previous_frame_path=prev_last_frame,
                                previous_shot=prev_shot,
                                storyboard=storyboard,
                            )
                            result.semantic_accepted = review.accepted
                            result.observed_end_state = review.observed_end_state
                            if not self._admit_review(result, review, shot, local_path, image_urls, role):
                                reason = review.failure_reason or "镜头未满足动作与空间契约"
                                result.rejection_evidence = (
                                    semantic_review_failure_evidence(review)
                                )
                                result.errors.append(f"语义验收不通过: {reason}")
                                rejected_path = self._preserve_rejected_take(
                                    shot["shot_id"], local_path
                                )
                                result.local_path = rejected_path
                                result.last_frame_url = None
                                if semantic_retake_count >= 1 or not self._retake_allowed(result):
                                    result.local_path = rejected_path
                                    result.last_frame_url = None
                                    result.status = "failed"
                                    self._notify_progress(result)
                                    return result
                                semantic_retake_count += 1
                                semantic_failure = reason
                                result.status = "failed"
                                result.local_path = rejected_path
                                result.last_frame_url = None
                                self._notify_progress(result)
                                print(
                                    "     ⚠ 语义验收不通过，执行唯一一次定向重拍: "
                                    f"{reason}"
                                )
                                continue

                        try:
                            result.last_frame_url = self._extract_local_tail_frame(
                                shot["shot_id"], local_path, shot
                            )
                        except Exception as exc:
                            # The paid take is already accepted; never regenerate it
                            # just because local observation failed. Keep provider tail
                            # when available and stop before a dependent next shot.
                            remote_tail = gen_result.get("last_frame_url")
                            if (remote_tail and not receipt_path(local_path).exists()
                                    and not shot.get('media_selection') and not shot.get('presentation_policy')):
                                result.last_frame_url = remote_tail
                                result.errors.append(
                                    f"本地尾帧提取失败，保留 provider 尾帧: {exc}"
                                )
                            else:
                                raise GenerationReadinessError(
                                    f"Shot {shot['shot_id']} 已生成但无法记录已接受尾帧: {exc}"
                                ) from exc
                        if not self.semantic_reviewer:
                            result.accepted_contract_version = ACTION_CONTRACT_VERSION
                            result.accepted_contract_fingerprint = self._compiled_contract_fingerprint(shot)
                            result.acceptance_policy = "technical_only"
                            self._write_acceptance_context(
                                shot["shot_id"],
                                local_path,
                                shot,
                                image_urls,
                                role,
                                policy="technical_only",
                            )
                        result.status = "success"
                        self._notify_progress(result)
                        return result

                    elif (
                        gen_result.get("status") == "pending"
                        or gen_result.get("error_type") in {"poll_error", "poll_timeout"}
                    ):
                        result.errors.append(
                            f"远端任务 {result.provider_task_id} 状态暂不可确认: "
                            f"{gen_result.get('error', 'unknown')}"
                        )
                        result.status = "running"
                        self._notify_progress(result)
                        return result

                    elif gen_result.get("error_type") == "privacy":
                        result.errors.append(
                            '人物素材隐私审核拒绝；保留全部身份和连续性要求，停止自动重试。'
                            '需核对同账号原始产物的来源/有效期，或使用官方已授权/预置人像 asset。')
                        result.status = 'failed'
                        self._notify_progress(result)
                        return result

                    elif gen_result.get("error_type") == "copyright_policy":
                        detail = self._provider_failure_detail(gen_result)
                        output_video = (gen_result.get("error_locus") == "output_video" or
                                        gen_result.get("error_code") == "OutputVideoSensitiveContentDetected.PolicyViolation")
                        if output_video and not copyright_retry_used and self._retake_allowed(result):
                            copyright_retry_used = True
                            result.errors.append(
                                f"L{level}: 输出触发版权策略，执行唯一一次版权边界澄清重试 "
                                f"({detail})"
                            )
                            print("     ⚠ 输出触发版权策略，保持镜头合同并进行一次版权边界澄清重试")
                            continue
                        scope = '生成的视频' if output_video else '本次请求'
                        result.errors.append(f"L{level}: 供应商版权策略提示{scope}可能涉及版权限制，生成已停止 ({detail})")
                        result.status = "failed"
                        self._notify_progress(result)
                        return result

                    elif gen_result.get("error_type") == "moderation":
                        detail = self._provider_failure_detail(gen_result)
                        locus = str(gen_result.get("error_locus", "unknown"))
                        if locus == "input_text" and not input_text_recompile_used:
                            input_text_recompile_used = True
                            result.recovery_actions.append(
                                "recompile_input_text_policy_safe"
                            )
                            result.errors.append(
                                f"L{level}: 输入文本审核拒绝，执行唯一一次合同等价重编译 "
                                f"({detail})"
                            )
                            print("     ⚠ 输入文本审核拒绝，使用精简制片语言重编译一次")
                            continue
                        result.errors.append(
                            f"L{level}: 内容审核拒绝，已停止重试 ({detail})"
                        )
                        result.status = "failed"
                        self._notify_progress(result)
                        return result

                    elif gen_result.get("error_type") == "transient_provider":
                        detail = self._provider_failure_detail(gen_result)
                        result.errors.append(f"L{level}: 服务暂时异常 ({detail})")
                        print(f"     ⚠ L{level} 服务暂时异常: {detail[:200]}")

                    elif gen_result.get("error_type") == "rate_limit":
                        rate_limit_backoff += 1
                        if rate_limit_backoff >= max_rate_limit_retries:
                            result.errors.append(
                                f"L{level}: 配额耗尽, 已退避 {rate_limit_backoff} 次仍失败"
                            )
                            break
                        wait_secs = 30 * (2 ** (rate_limit_backoff - 1))
                        result.errors.append(
                            f"L{level}: 429 限流, 第 {rate_limit_backoff} 次退避 {wait_secs}s..."
                        )
                        print(f"     ⏳ 429 限流, 等待 {wait_secs}s 后重试...")
                        await asyncio.sleep(wait_secs)
                        continue

                    else:
                        err_msg = gen_result.get("error", "unknown")
                        result.errors.append(f"L{level}: {err_msg}")
                        print(f"     ⚠ L{level} 错误: {err_msg[:200]}")

                        err_low = err_msg.lower()
                        is_ref_error = use_refs and any(
                            kw in err_low for kw in [
                                "download image", "image format", "image size",
                                "invalid image", "fetch image", "image url",
                                "cannot be mixed", "first_frame", "last_frame",
                                "reference_image", "首帧", "参考图",
                            ]
                        )
                        if is_ref_error:
                            result.errors.append('参考素材不可用，保留完整引用并停止；不删除参考或改为纯文本重试')
                            result.status = 'failed'
                            self._notify_progress(result)
                            return result

                except (
                    ProgressPersistenceError,
                    SubmittedTaskCheckpointError,
                    GenerationReadinessError,
                    SemanticReviewUnavailableError,
                ):
                    raise
                except PaidTakeBudgetExhaustedError as exc:
                    result.errors.append(str(exc))
                    result.status = "failed"
                    self._notify_progress(result)
                    return result
                except Exception as e:
                    if self.submission_probe is not None:
                        raise
                    if result is candidate and result.provider_task_id:
                        # 受理后的本地失败只能恢复这个任务；磁盘/来源保存异常
                        # 不能穿过通用重试循环，再创建一个已经成功生成的 Take。
                        result.status = 'running'
                        result.provider_error_type = 'local_processing'
                        result.provider_error_locus = 'local_processing'
                        from pipeline.operation_failure import failure_evidence
                        result.errors.append(
                            f"任务 {result.provider_task_id} 已受理，后续处理未完成；"
                            "已保留同一任务，恢复时继续物化且不会重新提交: "
                            + json.dumps(failure_evidence(e), ensure_ascii=False)
                        )
                        self._notify_progress(result)
                        return result
                    if reservation_id and not reservation_settled:
                        if isinstance(e, (ValueError, OSError)):
                            if self.release_unsubmitted_paid_take:
                                self.release_unsubmitted_paid_take(reservation_id)
                            result.errors.append(f"L{level}: 提交前校验/素材异常，已释放预留额度并停止: {str(e)}")
                            result.status = "failed"
                            self._notify_progress(result)
                            return result
                        result.provider_error_type = "submission_unknown"
                        result.provider_error_locus = "task_creation"
                        result.status = "running"
                        result.errors.append(
                            f"L{level}: 预留后调用异常且未获任务 ID，已停止重试以避免重复扣费: {str(e)}"
                        )
                        self._notify_progress(result)
                        return result
                    result.errors.append(f"L{level}: {str(e)}")
                    print(f"     ⚠ L{level} 异常: {str(e)[:200]}")

                finally:
                    hosting.close()

                await asyncio.sleep(5 * (attempt + 1))

        result.status = "failed"
        self._notify_progress(result)
        return result

    async def _try_restore_accepted_shot(
        self,
        *,
        restored: dict,
        shot: dict,
        prev_last_frame: Optional[str],
        prev_shot: Optional[dict],
        storyboard: dict,
        expected_refs: list[str],
        expected_role: Optional[str],
    ) -> ShotResult:
        """Restore an already-accepted shot or offline-revalidate it if provenance drifted."""
        ensure_motion_lineage(shot, str(restored["local_path"]))
        if not self._restored_provenance_matches(
            restored,
            str(restored["local_path"]),
            shot,
            expected_refs,
            expected_role,
        ):
            if self.submission_probe is not None:
                raise GenerationReadinessError('前段验收来源发生变化，冻结预检停止')
            result = ShotResult(
                shot_id=shot["shot_id"],
                status="failed",
                local_path=str(restored["local_path"]),
                errors=[
                    "已接受镜头的编译合同、有效提示词或状态参考与当前请求不匹配；"
                    "必须由当前语义验收器离线复核，且不会在 resume 中隐式提交新的付费生成任务"
                ],
                rejection_evidence=pipeline_state_failure_evidence(
                    "acceptance_context_mismatch"
                ),
            )
            if self.semantic_reviewer and Path(result.local_path).is_file():
                review = await self._review_rejected_take(
                    result,
                    shot,
                    Path(result.local_path),
                    previous_frame_path=prev_last_frame,
                    previous_shot=prev_shot,
                    storyboard=storyboard,
                )
                if review and self._admit_review(result, review, shot, result.local_path, expected_refs, expected_role):
                    result.status = "success"
                    result.last_frame_url = self._extract_local_tail_frame(
                        shot["shot_id"], result.local_path, shot
                    )
                    result.recovery_actions.append("offline_revalidate_accepted_take")
                    result.rejection_evidence = []
                    result.errors = []
                    self._notify_progress(result)
                    return result
                if review is None:
                    result.rejection_evidence = technical_failure_evidence()
                elif not review.accepted:
                    result.rejection_evidence = semantic_review_failure_evidence(review)
            self._notify_progress(result)
            return result

        result = ShotResult(
            shot_id=shot["shot_id"],
            status="success",
            provider_task_id=restored.get("provider_task_id"),
            local_path=str(restored["local_path"]),
            last_frame_url=(
                str(restored["last_frame_url"])
                if restored.get("last_frame_url")
                else None
            ),
            quality_score=int(restored.get("quality_score", 0)),
            technical_quality_score=int(restored.get("technical_quality_score", 0)),
            semantic_accepted=restored.get("semantic_accepted"),
            observed_end_state=dict(restored.get("observed_end_state", {})),
            model_used=str(restored.get("model_used", "")),
            resolution_used=str(restored.get("resolution_used", "")),
            attempts=int(restored.get("attempts", 0)),
            errors=list(restored.get("errors", [])),
            provider_error_locus=restored.get("provider_error_locus"),
            prompt_profile=restored.get("prompt_profile"),
            prompt_fingerprint=restored.get("prompt_fingerprint"),
            compiled_contract_version=restored.get("compiled_contract_version"),
            compiled_contract_fingerprint=restored.get("compiled_contract_fingerprint"),
            accepted_contract_version=restored.get("accepted_contract_version"),
            accepted_contract_fingerprint=restored.get("accepted_contract_fingerprint"),
            semantic_evaluator_version=restored.get("semantic_evaluator_version"),
            acceptance_policy=restored.get("acceptance_policy"),
            review_warnings=list(restored.get('review_warnings', [])),
            recovery_actions=list(restored.get("recovery_actions", [])),
            prompt_attempts=list(restored.get("prompt_attempts", [])),
            reference_chain_depth=int(restored.get("reference_chain_depth", 0)),
        )
        if (receipt_path(result.local_path).exists() or shot.get('media_selection')
                or shot.get('presentation_policy') or not result.last_frame_url
                or not Path(result.last_frame_url).is_file()):
            result.last_frame_url = self._extract_local_tail_frame(
                shot["shot_id"], result.local_path, shot
            )
        if self.semantic_reviewer and (result.semantic_accepted is True
                or result.acceptance_policy == 'reviewed_with_warnings'):
            accepted_boxes = self.semantic_reviewer.accepted_identity_crop_boxes(
                resolve_presentation(result.local_path, shot, self.output_dir)
            )
            if accepted_boxes:
                self._register_identity_crops(
                    shot_id=shot["shot_id"],
                    video_path=result.local_path,
                    crop_boxes=accepted_boxes,
                    shot=shot,
                )
        self._notify_progress(result)
        print("     ♻️ 恢复已接受镜头，不重新生成或重新判定")
        return result

    async def _handle_prior_rejected_takes(
        self,
        *,
        result: ShotResult,
        shot: dict,
        rejected_takes: list[Path],
        prev_last_frame: Optional[str],
        prev_shot: Optional[dict],
        storyboard: dict,
        expected_refs: list[str],
        expected_role: Optional[str],
    ) -> tuple[ShotResult | None, str]:
        """Re-evaluate archived rejected takes before authorizing any new paid submission."""
        semantic_retake_count = len(rejected_takes)
        if semantic_retake_count >= 2:
            if self.semantic_reviewer:
                reassessed = await self._reassess_latest_rejected_take(
                    result,
                    shot,
                    rejected_takes[-1],
                    previous_frame_path=prev_last_frame,
                    previous_shot=prev_shot,
                    storyboard=storyboard,
                    image_urls=expected_refs,
                    image_role=expected_role,
                )
                return reassessed, ""
            result.status = "failed"
            result.errors.append(
                "语义验收已达到上限（原始 take + 1 次定向重拍），"
                "必须修改分镜契约后创建新运行"
            )
            self._notify_progress(result)
            return result, ""
        if semantic_retake_count == 1:
            if not self.semantic_reviewer:
                result.status = "failed"
                result.local_path = str(rejected_takes[0])
                result.rejection_evidence = pipeline_state_failure_evidence(
                    "semantic_reviewer_unavailable"
                )
                result.errors.append(
                    "已有 rejected take，但语义验收器未启用；为避免无依据消耗唯一重拍预算，已停止"
                )
                self._notify_progress(result)
                return result, ""
            review = await self._review_rejected_take(
                result,
                shot,
                rejected_takes[0],
                previous_frame_path=prev_last_frame,
                previous_shot=prev_shot,
                storyboard=storyboard,
            )
            if review is None:
                result.status = "failed"
                result.rejection_evidence = technical_failure_evidence()
                self._notify_progress(result)
                return result, ""
            from pipeline.review_policy import decide_review
            if decide_review(review, self.review_mode or 'strict').allowed:
                promoted = self._promote_rejected_take(
                    result,
                    shot,
                    rejected_takes[0],
                    review,
                    image_urls=expected_refs,
                    image_role=expected_role,
                )
                return promoted, ""
            semantic_failure = review.failure_reason or "镜头未满足动作与空间契约"
            result.rejection_evidence = semantic_review_failure_evidence(review)
            result.errors.append(f"历史镜头语义验收不通过: {semantic_failure}")
            result.local_path = str(rejected_takes[0])
            if not self._retake_allowed(result):
                result.status = "failed"
                self._notify_progress(result)
                return result, semantic_failure
            self._notify_progress(result)
            return None, semantic_failure
        return None, ""

    async def _try_reuse_local_cache(
        self,
        *,
        result: ShotResult,
        shot: dict,
        prev_last_frame: Optional[str],
        prev_shot: Optional[dict],
        storyboard: dict,
        expected_refs: list[str],
        expected_role: Optional[str],
        state_reference_required: bool,
        resume_task_id: Optional[str],
        resume_descriptor: Optional[dict],
        semantic_retake_count: int,
        semantic_failure: str,
    ) -> tuple[ShotResult | None, int, str, Optional[str], Optional[dict]]:
        """Validate and reuse compatible local shot media before submitting a new provider task."""
        cached_path = str(self.output_dir / "shots" / f"shot_{shot['shot_id']:03d}.mp4")
        resume_materialization = bool(
            resume_descriptor and resume_descriptor.get('resume_from') == 'provider_result'
        )
        resume_local_result = bool(
            resume_descriptor and resume_descriptor.get('resume_from') == 'local_result'
        )
        if resume_local_result and not self._local_result_receipt_matches(cached_path, resume_task_id or ''):
            result.status = 'failed'
            result.provider_error_type = 'local_processing'
            result.provider_error_locus = 'local_processing'
            result.errors.append('本地原片或供应商结果收据无法核对；已停止且不会轮询或提交新的付费任务')
            self._notify_progress(result)
            return result, semantic_retake_count, semantic_failure, resume_task_id, resume_descriptor
        cache_is_compatible = (
            not state_reference_required
            or self._provenance_matches(cached_path, shot, expected_refs, expected_role)
        )
        if (
            not resume_materialization
            and Path(cached_path).exists()
            and Path(cached_path).stat().st_size > 0
            and cache_is_compatible
        ):
            try:
                presented = ensure_presentation(cached_path, shot, prev_last_frame, self.output_dir)
                qa = check_video_quality(presented)
            except Exception as exc:
                if not resume_local_result:
                    raise
                result.status = 'running'
                result.provider_error_type = 'local_processing'
                result.provider_error_locus = 'local_processing'
                result.local_path = cached_path
                result.errors.append(f'本地技术 QA 仍不可用；保留原片与结果收据，未下载或提交: {exc}')
                self._notify_progress(result)
                return result, semantic_retake_count, semantic_failure, resume_task_id, resume_descriptor
            if qa["pass"]:
                result.status = "success"
                result.local_path = cached_path
                result.quality_score = qa["quality_score"]
                result.technical_quality_score = qa["quality_score"]
                self._restore_local_provenance(result, cached_path)
                cache_accepted = True
                if self.semantic_reviewer:
                    review = await self._review_take(
                        cached_path,
                        shot,
                        previous_frame_path=prev_last_frame,
                        previous_shot=prev_shot,
                        storyboard=storyboard,
                    )
                    result.semantic_accepted = review.accepted
                    result.observed_end_state = review.observed_end_state
                    if not self._admit_review(result, review, shot, cached_path, expected_refs, expected_role):
                        reason = review.failure_reason or "镜头未满足动作与空间契约"
                        result.rejection_evidence = semantic_review_failure_evidence(review)
                        result.errors.append(f"缓存镜头语义验收不通过: {reason}")
                        rejected_path = self._preserve_rejected_take(shot["shot_id"], cached_path)
                        result.local_path = rejected_path
                        result.last_frame_url = None
                        cache_accepted = False
                        if semantic_retake_count >= 1 or not self._retake_allowed(result):
                            result.status = "failed"
                            self._notify_progress(result)
                            return result, semantic_retake_count, semantic_failure, resume_task_id, resume_descriptor
                        semantic_retake_count += 1
                        semantic_failure = reason
                        result.status = "running"
                        result.provider_task_id = None
                        resume_task_id = None
                        resume_descriptor = None
                        self._notify_progress(result)
                        print(f"     ⚠ 缓存镜头语义验收不通过，执行唯一一次定向重拍: {reason}")

                if cache_accepted:
                    if not self.semantic_reviewer:
                        result.accepted_contract_version = ACTION_CONTRACT_VERSION
                        result.accepted_contract_fingerprint = self._compiled_contract_fingerprint(shot)
                        result.acceptance_policy = "technical_only"
                        self._write_acceptance_context(
                            shot["shot_id"],
                            cached_path,
                            shot,
                            expected_refs,
                            expected_role,
                            policy="technical_only",
                        )
                    result.last_frame_url = self._extract_local_tail_frame(shot["shot_id"], cached_path, shot)
                    print(f"     ♻️ 缓存命中: {cached_path} (技术质量: {qa['quality_score']})")
                    if shot.get("extract_character_ref") and not self.semantic_reviewer:
                        await self._extract_character_ref(shot, cached_path, storyboard)
                    self._notify_progress(result)
                    return result, semantic_retake_count, semantic_failure, resume_task_id, resume_descriptor
            else:
                print(f"     ⚠ 缓存文件 QA 不通过 ({qa['issues']}), 重新生成")
        elif not resume_materialization and Path(cached_path).exists() and Path(cached_path).stat().st_size > 0:
            result.status = "failed"
            result.local_path = cached_path
            result.rejection_evidence = pipeline_state_failure_evidence("reference_provenance_mismatch")
            result.errors.append(
                "本地镜头的状态参考溯源与当前合同不匹配；已停止，"
                "缓存冲突本身不授权提交新的付费生成任务"
            )
            self._notify_progress(result)
            return result, semantic_retake_count, semantic_failure, resume_task_id, resume_descriptor
        return None, semantic_retake_count, semantic_failure, resume_task_id, resume_descriptor

    async def _poll_existing_task(self, task_id: str) -> dict:
        """Keep polling recovery separate from prompt compilation/submission.

        ``SeedanceAPI`` exposes ``poll_task``. The narrow fallback only supports
        older in-process test doubles; production never sends a placeholder
        prompt while resuming an existing provider task.
        """
        poll_task = getattr(self.api, "poll_task", None)
        if callable(poll_task):
            return await poll_task(task_id, timeout=config.GENERATION_TIMEOUT)
        return await self.api.generate(
            prompt="",
            duration=4,
            ratio="16:9",
            resolution=config.DEFAULT_RESOLUTION,
            model=config.SEEDANCE_MODEL,
            generate_audio=True,
            return_last_frame=self.api.supports_last_frame,
            image_urls=None,
            image_role=None,
            timeout=config.GENERATION_TIMEOUT,
            task_id=task_id,
            on_submitted=None,
        )

    @staticmethod
    def _local_result_receipt_matches(video_path: str, task_id: str) -> bool:
        """Trust local recovery only when sealed receipt, task and bytes agree."""
        from pipeline.provider_materials import _hash, _read, receipt_path
        path = Path(video_path)
        try:
            receipt = _read(receipt_path(path))
            digest = _hash(path)
        except (OSError, ValueError, GenerationReadinessError):
            return False
        return receipt.get('task_id') == task_id and receipt.get('video_sha256') == digest

    @staticmethod
    def _compiled_contract_fingerprint(shot: dict) -> str:
        """Fingerprint the canonical prompt/review projection, never raw shot prose."""
        return compile_action_contract(shot).fingerprint()

    @staticmethod
    def _reference_fingerprint(value: str) -> str:
        if not value.startswith(("http://", "https://", "data:")):
            path = Path(value)
            try:
                if path.is_file():
                    return hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                pass
        return hashlib.sha256(str(value).encode()).hexdigest()

    def _generation_provenance(
        self,
        shot: dict,
        image_urls: list[str],
        role: Optional[str],
        *,
        prompt_profile: str | None = None,
        prompt_fingerprint: str | None = None,
    ) -> dict:
        provenance = {
            "version": "generation-provenance-v3",
            "motion_reference": motion_reference_context(shot),
            "compiled_contract_version": ACTION_CONTRACT_VERSION,
            "compiled_contract_fingerprint": self._compiled_contract_fingerprint(shot),
            "image_role": role,
            "reference_fingerprints": [
                self._reference_fingerprint(value) for value in image_urls
            ],
        }
        provenance['identity_bindings'] = [
            {'image_index': index, 'character': name}
            for index, path in enumerate(image_urls, 1)
            for name, reference in self.identity_observations.bindings(self.character_refs, image_urls).items()
            if role == 'reference_image' and reference == path
        ]
        materials = plan_evidence(material_plan(image_urls, role, execution=execution_intent(shot)))
        if materials is not None:
            provenance['provider_materials'] = materials
        if shot.get('reference_view'):
            provenance['reference_view'] = shot['reference_view']
            provenance['reference_source_fingerprints'] = [shot['reference_view']['source_sha256']]
        if shot.get('reference_view_decision'):
            provenance['reference_view_decision'] = shot['reference_view_decision']
        if shot.get('spatial_guidance') is not None:
            from pipeline.spatial_guidance import checked_guidance
            provenance['spatial_guidance'] = checked_guidance(shot)
        if shot.get('visual_description') is not None:
            provenance['visual_direction_fingerprint'] = hashlib.sha256(
                shot['visual_description'].encode('utf-8')).hexdigest()
        from pipeline.staging_direction import staging_projection
        direction = staging_projection(shot, profile=prompt_profile or 'normal')
        if direction['fingerprint'] is not None:
            provenance['staging_direction_fingerprint'] = direction['fingerprint']
            if prompt_profile:
                provenance['omitted_staging_fields'] = direction['omitted_fields']
        from pipeline.media_selection import media_selection_policy
        selection = media_selection_policy(shot)
        if selection:
            provenance['media_selection'] = selection
        if prompt_profile and prompt_fingerprint:
            provenance.update({
                "prompt_profile": prompt_profile,
                "prompt_fingerprint": prompt_fingerprint,
            })
        return provenance

    def _generation_provenance_path(self, shot_id: int, *, video_path: str | None = None) -> Path:
        if video_path:
            path = Path(video_path)
            return path.with_name(f"{path.stem}_generation.json")
        return self.output_dir / "shots" / f"shot_{shot_id:03d}_generation.json"

    @staticmethod
    def _atomic_write_json_file(path: Path, payload: dict) -> None:
        from pipeline.fs_utils import atomic_write_json
        atomic_write_json(path, payload)

    def _write_generation_provenance(
        self, shot_id: int, provenance: dict, task_id: str | None
    ) -> None:
        payload = {**provenance, "provider_task_id": task_id}
        path = self._generation_provenance_path(shot_id)
        self._atomic_write_json_file(path, payload)

    def _acceptance_context(
        self,
        shot: dict,
        image_urls: list[str],
        role: Optional[str],
        *,
        policy: str = "semantic_reviewed",
    ) -> dict:
        """Record the context under which a local take was accepted.

        This is deliberately separate from the immutable provider submission
        lineage. A later offline review may accept the same video against a new
        upstream tail; that must not rewrite what was originally submitted.
        """
        context = {
            "version": "acceptance-context-v1",
            "motion_reference": motion_reference_context(shot),
            "policy": policy,
            "compiled_contract_version": ACTION_CONTRACT_VERSION,
            "compiled_contract_fingerprint": self._compiled_contract_fingerprint(shot),
            "semantic_evaluator_version": (
                SEMANTIC_REVIEW_VERSION if policy != "technical_only" else None
            ),
            "image_role": role,
            "reference_fingerprints": [
                self._reference_fingerprint(value) for value in image_urls
            ],
        }
        materials = plan_evidence(material_plan(image_urls, role, execution=execution_intent(shot)))
        if materials is not None:
            context['provider_materials'] = materials
        invariants_fingerprint = visual_invariants_fingerprint(shot)
        if shot.get('visual_description') is not None:
            context['visual_direction_fingerprint'] = hashlib.sha256(
                shot['visual_description'].encode('utf-8')).hexdigest()
        from pipeline.staging_direction import staging_projection
        direction = staging_projection(shot)
        if direction['fingerprint'] is not None:
            context['staging_direction_fingerprint'] = direction['fingerprint']
        from pipeline.media_selection import media_selection_policy
        selection = media_selection_policy(shot)
        if selection:
            context['media_selection'] = selection
        if shot.get('presentation_policy'):
            context['presentation_policy'] = shot['presentation_policy']
        if policy != "technical_only" and invariants_fingerprint:
            context.update({
                "visual_invariants_version": VISUAL_INVARIANTS_VERSION,
                "visual_invariants_fingerprint": invariants_fingerprint,
            })
        return context

    def _write_acceptance_context(
        self,
        shot_id: int,
        video_path: str,
        shot: dict,
        image_urls: list[str],
        role: Optional[str],
        *,
        policy: str = "semantic_reviewed",
    ) -> None:
        path = self._generation_provenance_path(shot_id, video_path=video_path)
        stored = self._read_generation_provenance(video_path)
        if not stored:
            # A local cache may predate remote lineage tracking.  Its acceptance
            # context is still authoritative for resume, but it must never be
            # mistaken for a provider submission record.
            stored = {
                "version": "acceptance-only-v1",
                "provider_task_id": None,
            }
        stored["acceptance_context"] = self._acceptance_context(
            shot, image_urls, role, policy=policy
        )
        self._atomic_write_json_file(path, stored)

    def _provenance_matches(
        self, video_path: str, shot: dict, image_urls: list[str], role: Optional[str]
    ) -> bool:
        path = self._generation_provenance_path(
            int(shot["shot_id"]), video_path=video_path
        )
        if not path.is_file():
            return False
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        expected = self._generation_provenance(shot, image_urls, role)
        return all(stored.get(key) == value for key, value in expected.items())

    def _pending_descriptor_matches(
        self,
        descriptor: Mapping[str, object],
        shot: dict,
        image_urls: list[str],
        role: Optional[str],
    ) -> bool:
        task_id = str(descriptor.get("task_id", "")).strip()
        prompt_profile = str(descriptor.get("prompt_profile", "")).strip()
        prompt_fingerprint = str(descriptor.get("prompt_fingerprint", "")).strip()
        contract_version = str(
            descriptor.get("compiled_contract_version", "")
        ).strip()
        contract_fingerprint = str(
            descriptor.get("compiled_contract_fingerprint", "")
        ).strip()
        if (
            not task_id
            or prompt_profile not in {"normal", "policy_safe"}
            or len(prompt_fingerprint) != 64
            or contract_version != ACTION_CONTRACT_VERSION
            or contract_fingerprint != self._compiled_contract_fingerprint(shot)
        ):
            return False
        path = self._generation_provenance_path(int(shot["shot_id"]))
        if not path.is_file():
            return False
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        expected = self._generation_provenance(
            shot,
            image_urls,
            role,
            prompt_profile=prompt_profile,
            prompt_fingerprint=prompt_fingerprint,
        )
        return (
            stored.get("provider_task_id") == task_id
            and all(stored.get(key) == value for key, value in expected.items())
        )

    def _restored_provenance_matches(
        self,
        restored: Mapping[str, object],
        video_path: str,
        shot: dict,
        image_urls: list[str],
        role: Optional[str],
    ) -> bool:
        stored = self._read_generation_provenance(video_path)
        acceptance_context = stored.get("acceptance_context")
        if not isinstance(acceptance_context, dict):
            return False
        policy = restored.get("acceptance_policy")
        if policy not in {"semantic_reviewed", "reviewed_with_warnings", "technical_only"}:
            return False
        if policy == 'reviewed_with_warnings' and self.review_mode != 'normal':
            return False
        if policy == 'technical_only' and self.review_mode:
            return False
        expected_context = self._acceptance_context(
            shot, image_urls, role, policy=str(policy)
        )
        return (
            all(
                acceptance_context.get(key) == value
                for key, value in expected_context.items()
            )
            and restored.get("accepted_contract_version") == ACTION_CONTRACT_VERSION
            and restored.get("accepted_contract_fingerprint")
            == self._compiled_contract_fingerprint(shot)
            and (
                restored.get("semantic_evaluator_version") == SEMANTIC_REVIEW_VERSION
                if policy != "technical_only"
                else restored.get("semantic_evaluator_version") is None
            )
        )

    def _read_generation_provenance(self, video_path: str) -> dict:
        path = self._generation_provenance_path(0, video_path=video_path)
        if not path.is_file():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _preserve_incompatible_take(self, shot_id: int, video_path: str) -> str:
        source = Path(video_path)
        if not source.is_file():
            return video_path
        existing = len(list(
            source.parent.glob(f"shot_{shot_id:03d}_incompatible_*.mp4")
        ))
        rejected = source.with_name(
            f"shot_{shot_id:03d}_incompatible_{existing + 1}.mp4"
        )
        move_original(source, rejected)
        provenance = self._generation_provenance_path(shot_id, video_path=str(source))
        if provenance.is_file():
            provenance.replace(
                self._generation_provenance_path(shot_id, video_path=str(rejected))
            )
        return str(rejected)

    def _build_image_refs(
        self,
        shot: dict,
        prev_last_frame: Optional[str],
        prev_shot: Optional[dict] = None,
    ) -> tuple[list[str], Optional[str]]:
        """新取景锁定派生首帧，其余引用仍按剪辑边界和身份职责解析。"""
        from pipeline.spatial_guidance import append_guidance
        if shot.get('reference_view'):
            from pipeline.reference_view import materialize_view
            if not prev_last_frame:
                raise ValueError('新取景缺少实际来源尾帧')
            view = materialize_view(shot, prev_last_frame, self.output_dir)
            # 原始素材不能裁剪后上传；可选取景转为基于原件的定位指令。
            # 原摄影要求仍由影片审查验证，不宣称物理裁剪已经实现了镜头变化。
            role = 'reference_image' if derivation_path(view).exists() else 'first_frame'
            capability = shot['reference_view'].get('execution_capability')
            if capability and capability['mode'] == 'original_video_guidance':
                # 状态视窗不替代人物身份。分别绑定，供应商层再按原视频去重。
                identities = self.identity_observations.references(self.character_refs, shot.get('characters', []))
                if any(not os.path.isfile(path) for path in identities):
                    raise ValueError('已绑定的身份参考不可用；未丢弃身份或提交生成')
                refs = list(dict.fromkeys([view, *identities]))
                if len(refs) > 9:
                    raise ValueError('取景状态与身份参考超过 9 张；未丢弃参考或提交生成')
                return append_guidance(shot, refs, role, prev_last_frame, self.output_dir)
            return append_guidance(shot, [view], role, prev_last_frame, self.output_dir)
        identities = self.identity_observations.references(self.character_refs, shot.get('characters', []))
        refs, role = resolve_image_references(shot, prev_last_frame, prev_shot, identities)
        anchor_path = shot.get("_keyframe_anchor_path")
        same_scene_prev = prev_shot is not None and _scene_id(shot) == _scene_id(prev_shot)
        if (
            anchor_path
            and os.path.isfile(anchor_path)
            and not same_scene_prev
            and str(shot.get("continuity_from_previous") or "").strip().lower() != "seamless"
        ):
            if not refs:
                refs = [anchor_path]
                role = "first_frame"
            else:
                refs = list(dict.fromkeys([anchor_path, *refs]))[:9]
                role = "reference_image"
        print(f"     [REF] {shot.get('continuity_from_previous') or 'legacy'}: {role or 'T2V'}, {len(refs)} 张")
        return append_guidance(shot, refs, role, prev_last_frame, self.output_dir)

    async def _review_take(
        self,
        video_path: str,
        shot: dict,
        *,
        previous_frame_path: str | None = None,
        previous_shot: dict | None = None,
        storyboard: dict | None = None,
    ):
        storyboard = storyboard or {}
        character_catalog = {
            str(character.get("name")): character
            for character in storyboard.get("characters", [])
            if character.get("name")
        }
        visible_characters = visible_character_names(shot, character_catalog)
        identity_entities = [
            name
            for name in visible_characters
            if name in self.character_refs
        ]
        identity_paths = [self.character_refs[name] for name in identity_entities]
        crop_entities = [
            name
            for name in visible_characters
            if (self.identity_observations.enabled or name not in self.character_refs)
            and name in character_catalog
            and character_catalog[name].get("reference_mode", "identity") == "identity"
        ]
        boundary_context = {}
        if previous_shot is not None:
            previous_state = previous_shot.get("observed_end_state", {})
            provenance = self._read_generation_provenance(video_path)
            boundary_context = {
                "same_scene": _scene_id(shot) == _scene_id(previous_shot),
                "previous_scene_id": _scene_id(previous_shot),
                "state_reference_role": provenance.get("image_role"),
                "previous_observed_end_state": (
                    dict(previous_state) if isinstance(previous_state, dict) else {}
                ),
            }
            if provenance.get('provider_materials'):
                boundary_context['state_reference_role'] = provenance['provider_materials']['image_role']
            if provenance.get('reference_view'):
                boundary_context['reference_view_version'] = provenance['reference_view']['version']
        try:
            presented = ensure_presentation(video_path, shot, previous_frame_path, self.output_dir)
            from pipeline.temporal_evidence import enabled
            temporal_args = ({'previous_video_path': previous_shot.get('_accepted_video_path'),
                              'previous_shot': previous_shot}
                             if enabled(shot) and previous_shot is not None else {})
            if temporal_args and shot.get('observed_origin'):
                from pipeline.reference_reuse import reference_sources
                refs = self.identity_observations.references(self.character_refs, visible_characters)
                temporal_args['replay_reference_sources'] = reference_sources(
                    [*refs, *([previous_frame_path] if previous_frame_path else [])], provenance)
            return await asyncio.to_thread(
                self.semantic_reviewer.review,
                presented,
                shot,
                previous_frame_path=previous_frame_path,
                identity_reference_paths=identity_paths,
                identity_reference_entities=identity_entities,
                boundary_context=boundary_context,
                identity_crop_entities=crop_entities,
                **temporal_args,
            )
        except SemanticReviewUnavailableError:
            raise
        except Exception as exc:
            raise SemanticReviewUnavailableError(
                f"Shot {shot.get('shot_id', '?')} 已生成，但语义验收暂不可用；"
                "已保留视频，恢复运行不会重复生成"
            ) from exc

    def _next_reference_depth(
        self,
        shot: dict,
        previous_shot: Optional[dict],
        previous_frame: Optional[str],
        *,
        reference_role: object = _REFERENCE_ROLE_UNSET,
        reference_fingerprints: list[str] | None = None,
        reference_source_fingerprints: list[str] | None = None,
    ) -> int:
        if previous_shot is None or not previous_frame:
            return 0
        if reference_fingerprints is not None:
            # reference_image 也可能承接上一尾帧；角色名不能冒充身份重锚成功。
            lineage = reference_source_fingerprints or reference_fingerprints
            uses_tail = bool(lineage and lineage[0]
                             == self._reference_fingerprint(previous_frame))
            return int(previous_shot.get('output_reference_depth', 0)) + 1 if uses_tail else 0
        if reference_role is not _REFERENCE_ROLE_UNSET:
            return (
                int(previous_shot.get("output_reference_depth", 0)) + 1
                if reference_role == "first_frame" else 0
            )
        has_identity_reference = any(
            name in self.character_refs for name in shot.get("characters", [])
        )
        if not _should_use_previous_tail_reference(
            shot,
            previous_shot,
            has_identity_reference=has_identity_reference,
        ):
            if (
                reference_policy(shot) == "identity_only"
                and not has_identity_reference
                and previous_frame
            ):
                return int(previous_shot.get("output_reference_depth", 0)) + 1
            return 0
        return int(previous_shot.get("output_reference_depth", 0)) + 1

    def _build_state_only_refs(
        self,
        shot: dict,
        prev_last_frame: Optional[str],
        prev_shot: Optional[dict],
    ) -> tuple[list[str], Optional[str]]:
        """移除身份图不改变剪辑边界，不能退回会锁死切镜构图的首帧。"""
        if shot.get('reference_view'):
            return self._build_image_refs(shot, prev_last_frame, prev_shot)
        return resolve_image_references(shot, prev_last_frame, prev_shot, [])

    @staticmethod
    def _has_removable_identity_refs(
        image_urls: list[str], role: Optional[str], *, has_state_reference: bool = False
    ) -> bool:
        """参考模式不等于身份职责；第一张状态图不能被当作可移除身份图。"""
        return role == 'reference_image' and len(image_urls) > int(has_state_reference)

    @staticmethod
    def _is_privacy_failure(result: Mapping[str, object]) -> bool:
        declared_type = str(result.get("error_type", "")).strip()
        if declared_type == "privacy":
            return True
        if declared_type and declared_type != "unknown":
            return False
        message = str(result.get("error", "")).casefold()
        return any(keyword in message for keyword in (
            "real person", "privacy", "privacyinformation",
            "人脸", "真人", "肖像",
        ))

    @staticmethod
    def _provider_failure_detail(result: Mapping[str, object]) -> str:
        code = str(result.get("error_code", "")).strip()
        message = str(result.get("error", "unknown")).strip()
        return f"{code}: {message}" if code else message

    @staticmethod
    def _inject_copyright_boundary(prompt: str) -> str:
        return (
            "[Copyright boundary clarification: preserve only the subjects and visual "
            "requirements explicitly stated in the shot contract. Do not introduce any "
            "unstated franchise, copyrighted character, existing film scene, logo, brand, "
            "music, or signature visual motif. Use independently designed supporting "
            "costumes, settings, and props unless the contract explicitly says otherwise. "
            "Do not conceal or alter the user's intent.] "
            + prompt
        )

    @staticmethod
    def _has_state_reference(
        shot: dict,
        prev_shot: Optional[dict],
        prev_last_frame: Optional[str],
        image_urls: list[str],
        role: Optional[str],
    ) -> bool:
        if not prev_last_frame or not image_urls or role not in {'first_frame', 'reference_image'}:
            return False
        if image_urls[0] == prev_last_frame:
            return True
        from pipeline.reference_view import matches_view
        return matches_view(shot, prev_last_frame, image_urls[0])

    def _inject_character_description(
        self, prompt: str, shot: dict, storyboard: dict
    ) -> str:
        """将角色外观描述注入 prompt (文字层面的双重保障)。

        即使有角色参考图, prompt 中也要包含角色描述,
        强化模型对角色特征的理解。
        """
        characters = storyboard.get("characters", [])
        shot_chars = shot.get("characters", [])
        if not characters or not shot_chars:
            return prompt

        char_descs = []
        for char in characters:
            if char.get("name") in shot_chars and char.get("description"):
                char_descs.append(f'{char["name"]}: {char["description"]}')

        if char_descs:
            desc_block = "; ".join(char_descs)
            prompt = f"[Character reference — {desc_block}] {prompt}"

        return prompt

    @staticmethod
    def _inject_shot_contract(
        prompt: str,
        shot: dict,
        *,
        has_observed_start: bool = False,
    ) -> str:
        """把一个主动作和明确起止状态编译为紧凑自然语言约束。"""
        start = VideoGenerator._state_summary(shot.get("start_state"))
        parts = []
        if shot.get("continuity_from_previous") == "seamless":
            parts.append(
                "start exactly from the supplied first frame and preserve its visible state"
            )
        elif has_observed_start:
            parts.append(
                "begin from the observed physical and action state in Image 1 "
                "while applying the current camera composition"
            )
        elif start:
            parts.append(f"start exactly with {start}")
        required_visible = [
            str(entity).strip()
            for entity in shot.get("required_visible_entities", [])
            if str(entity).strip()
        ]
        if required_visible:
            parts.append(
                "keep these required entities clearly visible: "
                + ", ".join(required_visible)
            )
        parts.extend(compile_action_contract(shot).prompt_parts)
        camera = shot.get("camera", {})
        positions = camera.get("screen_positions", {}) if isinstance(camera, dict) else {}
        composition_change = str(shot.get("composition_change", "")).strip()
        start_framing = str(camera.get("start_framing", "")).strip() if isinstance(camera, dict) else ""
        end_framing = str(camera.get("end_framing", "")).strip() if isinstance(camera, dict) else ""
        if composition_change in {"medium", "large"}:
            framing = start_framing or end_framing
            change_scope = "a clearly different shot size or angle" if composition_change == "medium" else "unmistakably different coverage"
            if framing:
                parts.append(
                    f"use a {framing} with {change_scope} from the supplied previous tail; "
                    "do not copy the previous framing"
                )
            else:
                parts.append(
                    f"use {change_scope} from the supplied previous tail; "
                    "do not copy the previous framing"
                )
        if positions:
            placement = ", ".join(
                f"{name}={position}" for name, position in positions.items()
            )
            parts.append(f"keep screen positions {placement}")
        blocking = shot.get("blocking", {})
        if isinstance(blocking, dict):
            for name, intent in blocking.items():
                if not isinstance(intent, dict):
                    continue
                details = [
                    f"frame position {intent.get('frame_position')}",
                    f"body oriented {intent.get('body_orientation')}",
                    f"facing {intent.get('facing_target')}",
                    f"eyeline on {intent.get('eyeline_target')}",
                    f"travel direction {intent.get('travel_direction')}",
                    f"action directed at {intent.get('action_target')}",
                ]
                present = [detail for detail in details if not detail.endswith((" None", " "))]
                if present:
                    parts.append(f"{name}: {', '.join(present)}")
        if not parts:
            return prompt
        return (
            f"[Shot contract — {'; '.join(parts)}; "
            "do not introduce another major action] "
            f"{prompt}"
        )

    @staticmethod
    def _inject_reference_scope(
        prompt: str,
        role: Optional[str],
        *,
        reference_count: int = 1,
        has_state_reference: bool = False,
        spatial_reference: bool | str = False,
    ) -> str:
        """Assign one non-overlapping responsibility to every reference image."""
        if spatial_reference:
            from pipeline.spatial_guidance import reference_clauses
            return '[' + '; '.join(reference_clauses(reference_count, role, has_state_reference,
                observed_layout=spatial_reference == 'observed-layout-v1')) + '] ' + prompt
        if role != "reference_image":
            return prompt
        if has_state_reference:
            identity_scope = ""
            if reference_count == 2:
                identity_scope = (
                    " Image 2 controls identity and appearance only; ignore its pose, "
                    "framing, background, and camera angle."
                )
            elif reference_count > 2:
                identity_scope = (
                    f" Images 2-{reference_count} control identity and appearance only; "
                    "ignore their pose, framing, background, and camera angle."
                )
            return (
                "[Reference scope — Image 1 is the accepted previous-shot tail and "
                "controls only the observed physical and scene state: environment layout, "
                "lighting, props, subject positions, pose, and action result; do not copy "
                "its camera framing or use it as canonical identity."
                f"{identity_scope} The current shot contract controls camera composition "
                f"and new action.] {prompt}"
            )
        return (
            "[Reference scope — use the supplied image for identity and appearance only; "
            "ignore its pose, framing, background, and camera angle; obey the current "
            f"shot contract and camera composition] {prompt}"
        )

    @staticmethod
    def _state_summary(state: object) -> str:
        if not isinstance(state, dict):
            return ""
        values = [
            str(state.get(key, "")).strip()
            for key in (
                "location", "subject", "action_phase", "camera",
                "screen_direction", "pose_and_gaze", "prop_state", "open_motion",
            )
        ]
        return ", ".join(value for value in values if value)

    def _extract_local_tail_frame(self, shot_id: int, video_path: str, shot: dict | None = None) -> str:
        """Persist the accepted take's actual end state for continuation/resume."""
        from tools.ffmpeg_ops import get_video_duration

        output_path = str(
            self.output_dir / "shots" / f"shot_{shot_id:03d}_lastframe.jpg"
        )
        from pipeline.media_selection import resolve_media_window
        presented = resolve_presentation(video_path, shot, self.output_dir)
        box = source_box(video_path, shot, self.output_dir)
        window = resolve_media_window(shot, presented)
        duration = window['duration'] if window else get_video_duration(presented)
        extracted = extract_frame(
            presented, output_path,
            timestamp=window['last_sample_seconds'] if window else max(0.0, duration - 0.1)
        )
        bind_derivation(extracted, video_path,
                        kind='selected_state' if window or box else 'official_tail',
                        timestamp=window['last_sample_seconds'] if window else max(0., duration - .1), box=box,
                        selected_end_seconds=window['end_seconds'] if window else None)
        return extracted

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _unique_rejected_takes(self, shot_id: int) -> list[Path]:
        """Return provider Takes, not filesystem copies left by interrupted resumes."""
        candidates = sorted(
            (self.output_dir / "shots").glob(
                f"shot_{shot_id:03d}_rejected_*.mp4"
            ),
            key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
        )
        unique: list[Path] = []
        provider_ids: set[str] = set()
        content_hashes: set[str] = set()
        for path in candidates:
            provenance = self._read_generation_provenance(str(path))
            provider_id = str(provenance.get("provider_task_id") or "").strip()
            try:
                content_hash = self._file_sha256(path)
            except OSError:
                content_hash = ""
            if (
                provider_id and provider_id in provider_ids
            ) or (
                content_hash and content_hash in content_hashes
            ):
                continue
            unique.append(path)
            if provider_id:
                provider_ids.add(provider_id)
            if content_hash:
                content_hashes.add(content_hash)
        return unique

    def _rejected_provider_task_ids(self, shot_id: int) -> set[str]:
        task_ids = set()
        for path in (self.output_dir / "shots").glob(
            f"shot_{shot_id:03d}_rejected_*.mp4"
        ):
            task_id = self._read_generation_provenance(str(path)).get(
                "provider_task_id"
            )
            if task_id:
                task_ids.add(str(task_id))
        return task_ids

    def _preserve_rejected_take(self, shot_id: int, video_path: str) -> str:
        source = Path(video_path)
        existing_numbers = []
        prefix = f"shot_{shot_id:03d}_rejected_"
        for path in source.parent.glob(f"{prefix}*.mp4"):
            suffix = path.stem.removeprefix(prefix)
            if suffix.isdigit():
                existing_numbers.append(int(suffix))
        take_number = max(existing_numbers, default=0) + 1
        rejected = self.output_dir / "shots" / (
            f"shot_{shot_id:03d}_rejected_{take_number}.mp4"
        )
        move_original(source, rejected)
        provenance = self._generation_provenance_path(
            shot_id, video_path=str(source)
        )
        if provenance.is_file():
            provenance.replace(
                self._generation_provenance_path(
                    shot_id, video_path=str(rejected)
                )
            )
        return str(rejected)

    def _restore_local_provenance(self, result: ShotResult, video_path: str) -> None:
        provenance = self._read_generation_provenance(video_path)
        for key in ('provider_task_id', 'model_used', 'resolution_used', 'prompt_profile',
                    'prompt_fingerprint', 'compiled_contract_version', 'compiled_contract_fingerprint'):
            value = provenance.get(key)
            if isinstance(value, str) and value:
                setattr(result, key, value)
        # 恢复方式不是生成模型；旧 sidecar 缺失的来源不猜测、不覆盖账本历史。
        if 'reused_local_take' not in result.recovery_actions:
            result.recovery_actions.append('reused_local_take')

    async def _review_rejected_take(
        self,
        result: ShotResult,
        shot: dict,
        rejected_path: Path,
        *,
        previous_frame_path: str | None,
        previous_shot: dict | None,
        storyboard: dict,
    ) -> SemanticReview | None:
        qa = check_video_quality(str(rejected_path))
        result.local_path = str(rejected_path)
        result.quality_score = qa["quality_score"]
        result.technical_quality_score = qa["quality_score"]
        self._restore_local_provenance(result, str(rejected_path))
        if not qa["pass"]:
            result.errors.append(
                f"历史 rejected take 技术 QA 不通过: {qa['issues']}"
            )
            return None
        review = await self._review_take(
            str(rejected_path),
            shot,
            previous_frame_path=previous_frame_path,
            previous_shot=previous_shot,
            storyboard=storyboard,
        )
        result.semantic_accepted = review.accepted
        result.observed_end_state = review.observed_end_state
        return review

    def _promote_rejected_take(
        self,
        result: ShotResult,
        shot: dict,
        rejected_path: Path,
        review: SemanticReview,
        *,
        image_urls: list[str],
        image_role: Optional[str],
    ) -> ShotResult:
        from pipeline.review_policy import decide_review
        if not decide_review(review, self.review_mode or 'strict').allowed:
            raise ValueError('当前模式不允许复用该审查结果')
        canonical_path = (
            self.output_dir / "shots" / f"shot_{shot['shot_id']:03d}.mp4"
        )
        rejected_provenance = self._generation_provenance_path(
            shot["shot_id"], video_path=str(rejected_path)
        )
        provenance = self._read_generation_provenance(str(rejected_path))
        move_original(rejected_path, canonical_path)
        if rejected_provenance.is_file():
            rejected_provenance.replace(
                self._generation_provenance_path(shot["shot_id"])
            )
        result.local_path = str(canonical_path)
        self._register_identity_crops(
            shot_id=shot['shot_id'], video_path=str(canonical_path),
            crop_boxes=review.identity_crop_boxes, shot=shot,
        )
        result.last_frame_url = self._extract_local_tail_frame(
            shot["shot_id"], str(canonical_path), shot
        )
        provider_task_id = provenance.get("provider_task_id")
        result.provider_task_id = (
            str(provider_task_id) if provider_task_id else None
        )
        self._admit_review(result, review, shot, str(canonical_path), image_urls, image_role)
        result.status = "success"
        self._notify_progress(result)
        print("     ♻️ 使用当前验收器复核通过本地 take，不重新调用视频生成")
        return result

    async def _reassess_latest_rejected_take(
        self,
        result: ShotResult,
        shot: dict,
        rejected_path: Path,
        *,
        previous_frame_path: str | None,
        previous_shot: dict | None,
        storyboard: dict,
        image_urls: list[str],
        image_role: Optional[str],
    ) -> ShotResult:
        """Re-review local footage after evaluator changes without regenerating it."""
        review = await self._review_rejected_take(
            result,
            shot,
            rejected_path,
            previous_frame_path=previous_frame_path,
            previous_shot=previous_shot,
            storyboard=storyboard,
        )
        if review is None:
            result.status = "failed"
            result.errors.append(
                "语义重拍预算已达到上限"
            )
            self._notify_progress(result)
            return result
        from pipeline.review_policy import decide_review
        if not decide_review(review, self.review_mode or 'strict').allowed:
            result.status = "failed"
            result.errors.append(
                "按当前验收器复核仍不通过，语义重拍预算已达到上限: "
                + review.failure_reason
            )
            self._notify_progress(result)
            return result
        return self._promote_rejected_take(
            result,
            shot,
            rejected_path,
            review,
            image_urls=image_urls,
            image_role=image_role,
        )

    def _register_identity_crops(
        self,
        *,
        shot_id: int,
        video_path: str,
        crop_boxes: Mapping[str, tuple[float, float, float, float]],
        shot: dict | None = None,
    ) -> None:
        with self._state_lock:
            self.identity_observations.register(shot_id=shot_id, video_path=video_path,
                crop_boxes=crop_boxes, shot=shot, anchors=self.character_refs,
                hashes=self.character_ref_hashes, extract_frame=extract_frame,
                safe_filename=self._safe_character_filename)

    @staticmethod
    def _safe_character_filename(name: str) -> str:
        original = str(name)
        safe = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in original
        ).strip("._")
        digest = hashlib.sha256(original.encode()).hexdigest()[:12]
        if not safe:
            return digest
        return safe if safe == original else f"{safe}_{digest}"

    @staticmethod
    def _reconcile_start_state(shot: dict, previous_shot: Optional[dict]) -> None:
        if previous_shot is None or _scene_id(shot) != _scene_id(previous_shot):
            return
        observed = previous_shot.get("observed_end_state")
        if not isinstance(observed, dict) or not any(observed.values()):
            return
        shot['start_state'] = observed_start_state(shot, observed)

    async def _extract_character_ref(
        self, shot: dict, video_path: str, storyboard: dict
    ) -> None:
        """Register one canonical identity from a single-subject source frame."""
        character_names = [
            item.get("name")
            for item in storyboard.get("characters", [])
            if item.get("name")
        ]
        shot_characters = visible_character_names(shot, character_names)
        if len(shot_characters) != 1:
            print("     ⚠ 跳过角色参考: 多主体整帧不能作为独立身份锚点")
            return

        char_name = shot_characters[0]
        character = next(
            (item for item in storyboard.get("characters", []) if item.get("name") == char_name),
            {},
        )
        if character.get("reference_mode", "identity") != "identity":
            print(f"     ⚠ 跳过角色参考: {char_name} 不是 identity 角色")
            return
        with self._state_lock:
            if char_name in self.character_refs:
                return

        filename = self._safe_character_filename(char_name)
        ref_path = str(self.output_dir / "character_refs" / f"{filename}.jpg")
        from tools.ffmpeg_ops import get_video_duration

        # Legacy fallback used only when semantic review is disabled.
        from pipeline.media_selection import resolve_media_window
        presented = resolve_presentation(video_path, shot, self.output_dir)
        window = resolve_media_window(shot, presented)
        midpoint = window['midpoint_seconds'] if window else get_video_duration(presented) * 0.5
        extract_frame(presented, ref_path, timestamp=midpoint)
        digest = hashlib.sha256(Path(ref_path).read_bytes()).hexdigest()
        with self._state_lock:
            if char_name in self.character_refs:
                return
            existing = self.character_ref_hashes.get(digest)
            if existing and existing != char_name:
                print(
                    f"     ⚠ 拒绝重复角色参考: {char_name} 与 {existing} 使用了同一画面"
                )
                Path(ref_path).unlink(missing_ok=True)
                return
            self.character_refs[char_name] = ref_path
            self.character_ref_hashes[digest] = char_name
        bind_derivation(ref_path, video_path, kind='identity', timestamp=midpoint,
                        character=char_name, box=source_box(video_path, shot, self.output_dir))
        print(f"     📸 角色参考帧已提取: {char_name} → {ref_path}")

    @staticmethod
    def _inject_scene_continuity(
        prompt: str, current_shot: dict, prev_shot: Optional[dict]
    ) -> str:
        """注入上一镜头的环境承接信息, 帮助 Seedance 生成视觉一致的画面。

        策略 (保守, 避免 prompt 超长):
        - 仅在同场景连续镜头时注入
        - 仅注入: 光线条件 + 关键道具名称
        - 承接描述控制在 20 词以内
        - 不同场景的镜头不注入 (新场景有自己的世界)
        """
        if prev_shot is None:
            return prompt

        prev_scene = _scene_id(prev_shot)
        curr_scene = _scene_id(current_shot)

        # 不同场景 → 不注入 (新场景有自己的环境)
        if prev_scene != curr_scene:
            return prompt

        # 构建承接描述片段
        continuity_parts: list[str] = []

        # 1. 光线条件延续
        prev_lighting = prev_shot.get("lighting", "")
        if prev_lighting:
            # 取前 5 个词作为简洁的光线描述
            light_brief = " ".join(prev_lighting.split()[:5])
            continuity_parts.append(f"maintaining {light_brief}")

        # 2. 关键道具延续 (上一镜头的 key_props 中与当前镜头共有的)
        prev_props = set(
            p.lower().strip() for p in prev_shot.get("key_props", [])
        )
        curr_props = set(
            p.lower().strip() for p in current_shot.get("key_props", [])
        )
        shared_props = prev_props & curr_props
        if shared_props:
            # 只取前 3 个, 避免过长
            props_str = ", ".join(list(shared_props)[:3])
            continuity_parts.append(f"{props_str} still present")

        if not continuity_parts:
            return prompt

        continuity_hint = "; ".join(continuity_parts)
        return f"[Scene continuity — {continuity_hint}] {prompt}"
