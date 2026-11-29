"""主编排器 — 7 Stage 顺序执行的完整流水线"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

import config
from pipeline.storyboard import generate_storyboard
from pipeline.generator import RemoteTaskPendingError, VideoGenerator, ShotResult
from pipeline.models import RunOptions, RunStatus
from pipeline.readiness import ensure_storyboard_ready
from pipeline.planning_review import ensure_planning_semantics
from pipeline.scene_binding import resolve_scene_bindings
from pipeline.run_state import RunWorkspace
from pipeline.delivery import prepare_delivery, resume_delivery
from pipeline.planning_checkpoint import PlanningCheckpoint, FILENAME as PLANNING_CHECKPOINT_FILENAME
from pipeline.motion_reference import validate_workspace_motion
from pipeline.motion_preparation import prepare_motion_previsualization
from pipeline.semantic_review import SemanticReviewUnavailableError
from tools import ffmpeg_ops, beat_analyzer
from tools.tts import synthesize_voiceover, TTSSegment

console = Console()


class MotionPreparationRequiredError(RuntimeError):
    """A required input is unavailable; no fallback or paid video submission."""


class VideoPipeline:
    """Seedance 电影级视频生成流水线"""

    def __init__(
        self,
        resolution: str = config.DEFAULT_RESOLUTION,
        aspect_ratio: str = config.DEFAULT_RATIO,
        style: str = "cinematic",
        music_path: str | None = None,
        platforms: list[str] | None = None,
        paid_take_budget: int | None = None,
        run_workspace: RunWorkspace | None = None,
        motion_control: str = "auto",
        plan_only: bool = False,
        take_policy: str = 'completion_first',
        delivery_mode: str = 'reviewed',
        planning_repair: bool = True,
        crew: str | None = 'auto',
        pregen_anchors: bool | None = None,
        parallel_waves: bool | None = None,
    ):
        self.resolution = resolution
        self.aspect_ratio = aspect_ratio
        self.style = style
        self.crew = crew
        self.music_path = music_path
        self.platforms = platforms or ["youtube", "tiktok"]
        self.paid_take_budget = paid_take_budget
        self.take_policy = take_policy
        self.delivery_mode = delivery_mode
        self.motion_control = motion_control
        self.plan_only = plan_only
        self.planning_repair = planning_repair
        self.pregen_anchors = pregen_anchors
        self.parallel_waves = parallel_waves
        self.run_workspace = run_workspace
        self.workspace = run_workspace.path if run_workspace else None
        self._resuming = run_workspace is not None

    @classmethod
    def from_workspace(cls, workspace: str | Path) -> "VideoPipeline":
        run_workspace = RunWorkspace.resume(workspace)
        options = run_workspace.options
        return cls(
            resolution=options.resolution,
            aspect_ratio=options.aspect_ratio,
            style=options.style,
            music_path=options.music_path,
            platforms=options.platforms,
            paid_take_budget=options.paid_take_budget,
            run_workspace=run_workspace,
            motion_control=options.motion_control,
            take_policy=options.take_policy,
            delivery_mode=options.delivery_mode,
            planning_repair=options.planning_repair,
            crew=options.crew,
            pregen_anchors=options.pregen_anchors,
            parallel_waves=options.parallel_waves,
        )

    async def run(self, user_request: str | None = None) -> str:
        """Execute a new or resumed one-click run and return the final video."""
        if self.run_workspace:
            stored_request = self.run_workspace.options.request
            if user_request and user_request.strip() != stored_request:
                raise ValueError("恢复运行不能修改原始视频需求")
            user_request = stored_request
        else:
            if not user_request or not user_request.strip():
                raise ValueError("视频需求不能为空")
            options = RunOptions(
                request=user_request.strip(),
                resolution=self.resolution,
                aspect_ratio=self.aspect_ratio,
                style=self.style,
                crew=self.crew,
                music_path=self.music_path,
                platforms=self.platforms,
                paid_take_budget=self.paid_take_budget,
                take_policy=self.take_policy,
                delivery_mode=self.delivery_mode,
                planning_repair=self.planning_repair,
                motion_control=self.motion_control,
                pregen_anchors=self.pregen_anchors,
                parallel_waves=self.parallel_waves,
            )
            self.run_workspace = RunWorkspace.create(config.OUTPUT_DIR, options)
            self.workspace = self.run_workspace.path
            user_request = options.request

        with self.run_workspace.execution():
            return await self._run_owned(user_request)

    async def _run_owned(self, user_request: str) -> str:
        """仅持有工作区执行权时读取恢复输入、运行与写入结束状态。"""
        from pipeline.operation_failure import record_run_failure
        # 母版交付是纯本地阶段，不因外部素材过期重新进入规划、生成或口播。
        try:
            if self.plan_only and self.run_workspace.manifest.edit_fingerprint:
                self.run_workspace.load_storyboard(include_observations=False)
                return str(self.workspace / 'storyboard.json')
            delivered = await asyncio.to_thread(resume_delivery, self.run_workspace)
            if delivered:
                console.print(f"[green]✓ 已核对成片并完成平台导出: {delivered}[/green]")
                return delivered
            if self.run_workspace.manifest.edit_fingerprint:
                return await self._finish_edit(retry_review=self._resuming)
            if self._resuming and not (self.workspace / 'storyboard.json').exists():
                # 仅新协议的纯规划进度可恢复；已建立镜头/付费记录却丢稿不能重新规划。
                if (self.run_workspace.manifest.shots
                        or self.run_workspace.manifest.paid_take_budget.reservations
                        or not (self.workspace / PLANNING_CHECKPOINT_FILENAME).exists()):
                    self.run_workspace.load_storyboard()
            elif self._resuming:
                validate_workspace_motion(
                    self.run_workspace.load_storyboard(), self.run_workspace.path, config.SEEDANCE_MODEL,
                    accepted_artifacts=self.run_workspace.accepted_shot_artifacts(),
                )
            completed = self.run_workspace.completed_output()
            if completed:
                console.print(f"[green]✓ 运行已完成，复用现有成片: {completed}[/green]")
                return completed
        except SemanticReviewUnavailableError as exc:
            self.run_workspace.mark_interrupted(str(exc))
            raise
        except asyncio.CancelledError:
            self.run_workspace.mark_interrupted()
            raise
        except Exception as exc:
            record_run_failure(self.run_workspace, exc)
            raise

        try:
            self.run_workspace.ensure_recoverable_submissions()
            return await self._run(user_request)
        except (RemoteTaskPendingError, MotionPreparationRequiredError) as exc:
            self.run_workspace.mark_interrupted(str(exc))
            raise
        except SemanticReviewUnavailableError as exc:
            self.run_workspace.mark_interrupted(str(exc))
            raise
        except asyncio.CancelledError:
            self.run_workspace.mark_interrupted()
            raise
        except Exception as exc:
            record_run_failure(self.run_workspace, exc)
            raise

    def _prepare_execution_inputs(self, storyboard: dict) -> None:
        """Resolve required control before constructing any paid-task generator."""
        options = self.run_workspace.options
        intent = (storyboard.get("production_plan") or {}).get("director_intent") or {}
        required = (options.motion_control == "reference_motion"
                    or intent.get("motion_control") == "reference_motion")
        # 显式文字模式不能覆盖已冻结的用户动作参考要求。
        report = {"version": "execution-control-v1", "requested": options.motion_control,
                  "reference_required": required, "shots": []}
        if required:
            console.print("\n[bold cyan]🦴 准备动作参考...[/bold cyan]")
            preparation = prepare_motion_previsualization(storyboard, self.workspace)
            report.update(status=preparation["status"], preparation="motion_preparation.json")
            report["shots"] = [{"shot_id": entry["shot_id"], "mode": "reference_motion",
                                "status": entry["status"]} for entry in preparation.get("shots", [])]
            self._save_json("execution_control.json", report)
            if preparation["status"] != "ready":
                reasons = [entry.get("reason", "") for entry in preparation.get("shots", [])]
                reason = preparation.get("reason") or "；".join(dict.fromkeys(filter(None, reasons)))
                raise MotionPreparationRequiredError(
                    f"动作参考尚不能用于生成（{preparation['status']}）：{reason}。"
                    f"详情：{self.workspace / 'motion_preparation.json'}；未退回文字生成。")
        else:
            # 描述实际输入能力，不把文本动作事件宣称为骨架或轨迹控制。
            validate_workspace_motion(storyboard, self.workspace, config.SEEDANCE_MODEL,
                                      accepted_artifacts=self.run_workspace.accepted_shot_artifacts())
            report.update(status="ready", shots=[{
                "shot_id": shot["shot_id"],
                "mode": "reference_motion" if shot.get("motion_reference") else "text_guided",
            } for shot in storyboard["shots"]])
            self._save_json("execution_control.json", report)

    async def _run(self, user_request: str) -> str:
        """Run pipeline stages after workspace identity has been established."""
        if self.workspace is None or self.run_workspace is None:
            raise RuntimeError("运行工作区尚未初始化")

        console.print(Panel(
            f"[bold]🎬 Seedance 电影级视频流水线[/bold]\n\n{user_request}",
            title="开始", border_style="cyan",
        ))

        # ─── Stage 1: 分镜生成 ───
        target_dur = self._parse_duration(user_request)
        if self._resuming and (self.workspace / 'storyboard.json').exists():
            console.print("\n[bold cyan]📋 Stage 1: 恢复已确认分镜...[/bold cyan]")
            # Admission and scene binding read the same authored input as the
            # first run. The generator restores accepted observations in order
            # from accepted_shot_artifacts, before planning each continuation.
            storyboard = self.run_workspace.load_storyboard(include_observations=False)
        else:
            console.print("\n[bold cyan]📋 Stage 1: 恢复规划进度...[/bold cyan]" if self._resuming
                          else "\n[bold cyan]📋 Stage 1: 生成分镜脚本...[/bold cyan]")
            planning_checkpoint = PlanningCheckpoint(self.run_workspace, resume=self._resuming)
            storyboard = await asyncio.to_thread(
                generate_storyboard,
                user_request=user_request,
                target_duration=target_dur,
                motion_control=self.run_workspace.options.motion_control,
                save_diagnostic=self._save_json,
                aspect_ratio=self.aspect_ratio,
                resolution=self.resolution,
                style=self.style,
                planning_checkpoint=planning_checkpoint,
                **({'crew':self.run_workspace.options.crew} if self.run_workspace.options.crew else {}),
                **({'allow_repair': False} if not self.run_workspace.options.planning_repair else {}),
            )
            self._save_json("storyboard_draft.json", storyboard)

            # ─── Stage 1.5: 音乐卡点 (可选) ───
            if self.music_path:
                console.print("\n[bold cyan]🎵 Stage 1.5: 音乐节拍分析...[/bold cyan]")
                music_analysis = await asyncio.to_thread(beat_analyzer.analyze_beats, self.music_path)
                console.print(f"   ✓ BPM: {music_analysis['bpm']:.0f}, 节拍数: {len(music_analysis['beat_times'])}")
                # 冻结计划同时拥有动作时间轴和镜头边界；配乐不能在此重写它。
                if not storyboard.get("production_plan"):
                    aligned = beat_analyzer.align_durations_to_beats(
                        music_analysis, len(storyboard["shots"])
                    )
                    for i, shot in enumerate(storyboard["shots"]):
                        shot["duration"] = aligned[i]
                self._save_json("storyboard_aligned.json", storyboard)

            storyboard = self.run_workspace.save_storyboard(storyboard)

        console.print(f"   ✓ {len(storyboard['shots'])} 个镜头, 风格: {storyboard['mood']}, 目标时长: {target_dur}s")

        # ─── Stage 2: 视频生成 ───
        ensure_storyboard_ready(storyboard)
        storyboard = await asyncio.to_thread(ensure_planning_semantics, storyboard, self.workspace, self._save_json)
        from pipeline.review_schedule import scheduled_goals
        scheduled_goals(storyboard)
        locked_shots = {state.shot_id for state in self.run_workspace.manifest.shots.values()
                        if state.provider_task_id or state.take_history}
        storyboard = await asyncio.to_thread(resolve_scene_bindings, storyboard, self.workspace,
                                             self._save_json, locked_shot_ids=locked_shots)
        ensure_storyboard_ready(storyboard)
        from pipeline.local_edit import edit_timeline
        edit_timeline(storyboard)
        if self.plan_only:
            if any(s.get('generation_direction') or (s.get('production_slot') or {}).get('creative_direction')
                   for s in storyboard['shots']):
                from pipeline.provider_prompt import compile_generation_preview
                preview = compile_generation_preview(storyboard, model=config.SEEDANCE_MODEL)
                self._save_json('generation_preview.json', preview)
                issues = [issue for row in preview['shots'] for profile in row['profiles'].values()
                          for issue in profile['preflight_issues']]
                if issues:
                    raise ValueError('规划请求投影未通过现有提交预检：' + '；'.join(issues))
            use_anchors = config.ANCHOR_PREGEN_ENABLED if self.pregen_anchors is None else bool(self.pregen_anchors)
            if use_anchors:
                from pipeline.keyframe_anchor import prepare_keyframe_anchors
                console.print("\n[bold cyan]🖼️ Stage 1.5: 预生成角色与关键帧锚图（供授权前预览）...[/bold cyan]")
                await prepare_keyframe_anchors(self.workspace, storyboard)
            self.run_workspace.checkpoint('planning_ready', RunStatus.interrupted)
            return str(self.workspace / 'storyboard.json')
        await asyncio.to_thread(self._prepare_execution_inputs, storyboard)
        unresolved_legacy_tasks = self.run_workspace.unresolved_legacy_provider_tasks()
        if unresolved_legacy_tasks:
            shot_ids = ", ".join(str(shot_id) for shot_id in sorted(unresolved_legacy_tasks))
            raise RuntimeError(
                "恢复运行包含缺少不可变提交描述的历史远端任务 "
                f"(Shot {shot_ids})；为避免重复付费生成，已停止且不会轮询或重新提交。"
            )
        terminal_materialization_tasks = self.run_workspace.terminal_materialization_tasks()
        if terminal_materialization_tasks:
            shot_ids = ", ".join(
                str(shot_id) for shot_id in sorted(terminal_materialization_tasks)
            )
            raise RuntimeError(
                "恢复运行包含已返回但本地物化或技术 QA 失败的远端镜头 "
                f"(Shot {shot_ids})；为避免重复付费生成，已停止且不会重新提交。"
            )
        console.print("\n[bold cyan]🎥 Stage 2: 生成视频片段...[/bold cyan]")
        def record_progress(result: ShotResult) -> None:
            self.run_workspace.record_shot(
                shot_id=result.shot_id,
                status=result.status,
                provider_task_id=result.provider_task_id,
                provider_error_type=result.provider_error_type,
                provider_error_code=result.provider_error_code,
                provider_error_message=result.provider_error_message,
                provider_error_locus=result.provider_error_locus,
                prompt_profile=result.prompt_profile,
                prompt_fingerprint=result.prompt_fingerprint,
                compiled_contract_version=result.compiled_contract_version,
                compiled_contract_fingerprint=result.compiled_contract_fingerprint,
                accepted_contract_version=result.accepted_contract_version,
                accepted_contract_fingerprint=result.accepted_contract_fingerprint,
                semantic_evaluator_version=result.semantic_evaluator_version,
                acceptance_policy=result.acceptance_policy,
                review_warnings=result.review_warnings,
                recovery_actions=result.recovery_actions,
                prompt_attempts=result.prompt_attempts,
                rejection_evidence=result.rejection_evidence,
                local_path=result.local_path,
                last_frame_url=result.last_frame_url,
                quality_score=result.quality_score,
                technical_quality_score=result.technical_quality_score,
                semantic_accepted=result.semantic_accepted,
                observed_end_state=result.observed_end_state,
                reference_chain_depth=result.reference_chain_depth,
                model_used=result.model_used,
                resolution_used=result.resolution_used,
                attempts=result.attempts,
                errors=result.errors,
            )

        preview_delivery = self.run_workspace.options.delivery_mode == 'preview'
        generator = VideoGenerator(
            str(self.workspace),
            on_progress=record_progress,
            reserve_paid_take=self.run_workspace.reserve_paid_take,
            check_paid_take=self.run_workspace.check_paid_take,
            confirm_paid_take_submission=(
                self.run_workspace.confirm_paid_take_submission
            ),
            reconcile_paid_take=self.run_workspace.reconcile_paid_take,
            release_unsubmitted_paid_take=self.run_workspace.release_unsubmitted_paid_take,
            resume_tasks=self.run_workspace.resumable_pending_tasks(),
            accepted_shot_artifacts=self.run_workspace.accepted_shot_artifacts(),
            review_content=False if preview_delivery else None,
            review_mode=None if preview_delivery else ('normal' if self.delivery_mode == 'normal' else 'strict'),
            pregen_anchors=self.pregen_anchors,
            parallel_waves=self.parallel_waves,
        )
        results = await generator.generate_all(storyboard)
        self._save_json("generation_results.json", [r.__dict__ for r in results])

        success_results = [r for r in results if r.status == "success"]
        console.print(
            f"   ✓ 成功 {len(success_results)}/{len(results)} 个镜头"
        )
        if len(success_results) != len(results):
            failed_ids = [str(r.shot_id) for r in results if r.status != "success"]
            raise RuntimeError(
                f"镜头 {', '.join(failed_ids)} 生成失败；运行状态已保存，可使用 --resume 继续"
            )

        from pipeline.local_edit import freeze_edit
        freeze_edit(self.run_workspace, storyboard, success_results)
        return await self._finish_edit()

    async def _finish_edit(self, *, retry_review=False):
        from pipeline.local_edit import load_edit
        from pipeline.postproduction import render_edit
        from pipeline.assembly_review import review_assembly
        from pipeline.delivery import artifact_matches, artifact_path, read_artifact

        workspace = self.run_workspace
        edit = load_edit(workspace)
        preview = workspace.options.delivery_mode == 'preview'
        compiled = (workspace.manifest.edit_progress or {}).get('assembly')
        visual = artifact_path(workspace, 'visual_final.mp4')
        if not compiled or not artifact_matches(visual, compiled['artifact']):
            console.print('[cyan]正在本地剪辑、混音和调色，复用已完成的步骤…[/cyan]')
            compiled = await render_edit(self, edit, synthesize_voiceover)
            workspace.record_edit_step('assembly', compiled)
        else:
            console.print('[green]已核对并复用原剪辑。[/green]')
        storyboard = edit['storyboard']
        self._transitions = [tuple(t) for t in edit['transitions']]
        self._shot_media_durations = {int(k): v for k, v in compiled['durations'].items()}
        proofs = []
        duration_evidence = None
        if not preview:
            if (storyboard.get('production_plan') or {}).get('interaction_duration_requirement'):
                from pipeline.edit_duration_evidence import verify_render_timeline
                duration_evidence = verify_render_timeline(workspace, edit, self._shot_media_durations)
            reviewed = (workspace.manifest.edit_progress or {}).get('reviewed_assembly')
            if reviewed and reviewed['artifact'] == compiled['artifact']:
                if not duration_evidence:
                    from pipeline.review_schedule import scheduled_goals
                    if any(t.get('unbound_duration_minimum') for t in scheduled_goals(storyboard)):
                        raise ValueError('原剪辑审查缺少时长下限的区间证据，已保留素材')
                proofs = reviewed['proofs']
                if any(read_artifact(artifact_path(workspace, p['record']))['sha256'] != p['proof_sha256'] for p in proofs):
                    raise ValueError('已完成的整片审查记录发生变化')
            else:
                console.print('[cyan]正在核对整片剪辑…[/cyan]')
                starts = self._calc_shot_start_times(storyboard, self._transitions, self._shot_media_durations)
                proofs = await asyncio.to_thread(review_assembly, storyboard, str(visual), starts,
                    self._shot_media_durations, self._transitions, self.workspace,
                    **({'retry_unavailable': True} if retry_review else {}))
                workspace.record_edit_step('reviewed_assembly', {'artifact': compiled['artifact'], 'proofs': proofs})
        final = artifact_path(workspace, 'preview.mp4' if preview else 'final.mp4')
        shutil.copyfile(visual, final)
        if not artifact_matches(final, compiled['artifact']):
            raise ValueError('交付副本与已核对的剪辑画面不一致')
        shots = [{k: clip[k] for k in ('shot_id', 'acceptance_policy', 'semantic_accepted', 'warnings')}
                 for clip in edit['clips']]
        warnings = [*edit['warnings'], *[f"Shot {s['shot_id']}: {w}" for s in shots for w in s['warnings']]]
        passed = not preview and all(s['semantic_accepted'] is True for s in shots)
        prepare_delivery(workspace, str(final), expected_duration=edit['duration'], report={
            'version': 'delivery-v1', 'mode': workspace.options.delivery_mode, 'output': final.name,
            'technical_validation': 'passed', 'assembly_reviews': proofs, 'warnings': warnings,
            **({'duration_evidence': duration_evidence} if duration_evidence else {}),
            'content_acceptance': 'with_warnings' if warnings else 'passed' if passed else 'not_reviewed',
            'shots': shots})
        console.print('[cyan]母版已通过技术验收，正在导出平台版本…[/cyan]')
        return resume_delivery(workspace)

    def _generate_srt(
        self,
        storyboard: dict,
        output_path: str,
        vo_segments: list[TTSSegment] | None = None,
    ):
        """根据分镜生成 SRT 字幕

        如果有 TTS 口播, 用语音真实时长控制字幕显示时长 (与语音同步);
        如果没有, 退回按镜头时长机械计算 (向下兼容)。
        """
        # 建立 shot_id → TTS 时长的映射
        vo_dur_map: dict[int, float] = {}
        if vo_segments:
            for seg in vo_segments:
                vo_dur_map[seg.shot_id] = seg.duration

        shot_starts = self._calc_shot_start_times(
            storyboard,
            transitions=getattr(self, '_transitions', None),
            media_durations=getattr(self, '_shot_media_durations', None),
        )
        lines = []
        idx = 1

        total_end = sum(
            getattr(self, '_shot_media_durations', {}).get(s["shot_id"], s["duration"])
            for s in storyboard["shots"]
        ) - sum(
            t[1] for t in (getattr(self, '_transitions', None) or [])[: max(0, len(storyboard["shots"]) - 1)]
        )
        voiced_shots = [shot for shot in storyboard["shots"] if shot.get("subtitle_text", "")]
        for pos, shot in enumerate(voiced_shots):
            text = shot.get("subtitle_text", "")
            base_start = shot_starts.get(shot["shot_id"], 0.0)
            media_duration = getattr(self, '_shot_media_durations', {}).get(
                shot["shot_id"], shot["duration"]
            )
            lead_in = min(0.5, max(0.0, media_duration * 0.2))
            start = base_start + lead_in

            if shot["shot_id"] in vo_dur_map:
                raw_end = start + vo_dur_map[shot["shot_id"]]
            else:
                raw_end = base_start + media_duration - lead_in

            # Clamp cue end so adjacent subtitles never overlap or exceed total film duration
            ceiling = total_end if total_end > start + 0.2 else raw_end
            if pos + 1 < len(voiced_shots):
                next_shot = voiced_shots[pos + 1]
                next_base = shot_starts.get(next_shot["shot_id"], ceiling)
                next_dur = getattr(self, '_shot_media_durations', {}).get(
                    next_shot["shot_id"], next_shot["duration"]
                )
                next_start = next_base + min(0.5, max(0.0, next_dur * 0.2))
                if next_start > start + 0.25:
                    ceiling = min(ceiling, next_start - 0.05)

            end = max(start + 0.2, min(raw_end, ceiling))

            lines.append(f"{idx}")
            lines.append(f"{self._fmt_time(start)} --> {self._fmt_time(end)}")
            lines.append(text)
            lines.append("")
            idx += 1

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def _calc_shot_start_times(
        self,
        storyboard: dict,
        transitions: list[tuple[str, float]] | None = None,
        media_durations: dict[int, float] | None = None,
    ) -> dict[int, float]:
        """计算每个镜头在成片中的起始时间

        考虑 xfade 转场的时间重叠: 转场会让相邻镜头重叠 transition_duration,
        所以实际起始时间 = sum(prev_durations) - sum(prev_transition_overlaps)
        """
        result = {}
        t = 0.0
        shots = storyboard["shots"]
        for i, shot in enumerate(shots):
            result[shot["shot_id"]] = t
            t += (
                media_durations.get(shot["shot_id"], shot["duration"])
                if media_durations
                else shot["duration"]
            )
            # 减去与下一镜头的转场重叠时长
            if transitions and i < len(transitions):
                t -= transitions[i][1]  # transitions[i] = (type, duration)
        return result

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    def _save_json(self, filename: str, data):
        from pipeline.fs_utils import atomic_write_json
        atomic_write_json(self.workspace / filename, data)

    def _auto_select_music(self, storyboard: dict) -> str | None:
        """根据分镜 mood/music_style 自动匹配本地音乐"""
        from pipeline.creative_direction import CreativeDirectionSpec
        direction = ((storyboard.get('production_plan') or {}).get('director_intent') or {}).get('creative_direction')
        if direction and CreativeDirectionSpec.model_validate(direction).sound == 'native_only':
            return None
        music_style = storyboard.get("music_style", "").lower()
        mood = storyboard.get("mood", "").lower()

        # 在 MUSIC_LIBRARY 中模糊匹配
        for key, filename in config.MUSIC_LIBRARY.items():
            if key in music_style or key in mood:
                full_path = str(config.MUSIC_DIR / filename)
                if Path(full_path).exists():
                    return full_path

        # 默认: 用 cinematic
        default = config.MUSIC_LIBRARY.get("cinematic")
        if default:
            full_path = str(config.MUSIC_DIR / default)
            if Path(full_path).exists():
                return full_path

        return None

    @staticmethod
    def _parse_duration(user_request: str) -> int:
        """从用户请求中解析目标时长 (秒)

        支持: "15秒", "15s", "30秒的", "1分钟", "2min" 等
        无法解析时默认 30 秒
        """
        import re

        # 秒: "15秒", "15s", "15 秒" (避免误匹配 "2 soldiers" / "3 samurai")
        m = re.search(r'(\d+)\s*(?:秒|s(?:ec(?:ond)?s?)?(?![a-zA-Z]))', user_request, re.IGNORECASE)
        if m:
            return int(m.group(1))

        # 分钟: "1分钟", "2min"
        m = re.search(r'(\d+)\s*(?:分钟|min(?:ute)?s?(?![a-zA-Z]))', user_request, re.IGNORECASE)
        if m:
            return int(m.group(1)) * 60

        return 30  # 默认
