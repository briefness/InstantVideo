"""Seedance 2.0 API 封装 — 双路径: Volcengine Ark (首选) + fal.ai (备选)

Cherry-picked from OpenMontage seedance_video.py, simplified for single-project use.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
import requests
from pathlib import Path
from collections.abc import Callable
from typing import Any, Optional
from dataclasses import dataclass, field
from enum import Enum

import config
from pipeline.motion_reference import validate_video_reference
from tools.reference_video_url import verify_reference_video_url


# Ark uses the same suffix at different input/output stages. The documented
# family is authoritative even when the accompanying message is localized.
_ARK_MEDIA_LOCI = {
    'inputtext': 'input_text', 'inputimage': 'input_reference', 'inputvideo': 'input_reference',
    'inputaudio': 'input_reference', 'outputimage': 'output_image', 'outputvideo': 'output_video',
    'outputaudio': 'output_audio',
}


def _provider_error_field(error: object, field: str) -> str:
    if isinstance(error, dict):
        value = error.get(field)
    else:
        value = getattr(error, field, None)
    return "" if value is None else str(value).strip()


def _classify_provider_error(code: str, message: str) -> str:
    """Classify provider failures without conflating policy families."""
    code_low = code.casefold()
    media, marker, subtype = code_low.partition('sensitivecontentdetected')
    if marker and media in _ARK_MEDIA_LOCI:
        if subtype == '.policyviolation':
            return 'copyright_policy'
        if subtype == '.privacyinformation':
            return 'privacy'
        if subtype:
            return 'moderation'
    message_low = message.casefold()
    combined = f"{code_low} {message_low}"
    if "copyright" in combined:
        return "copyright_policy"
    if any(marker in combined for marker in (
        "privacyinformation", "privacy information", "privacy",
        "realperson", "real person", "personal data", "likeness",
        "人脸", "真人", "肖像",
    )):
        return "privacy"
    if any(marker in combined for marker in (
        "ratelimit", "rate limit", "quotaexceeded", "toomanyrequests", "429",
    )):
        return "rate_limit"
    if any(marker in code_low for marker in (
        "sensitivecontentdetected", "policyviolation", "moderation",
        "contentfilter", "contentmoderation",
    )) or "content policy" in message_low:
        return "moderation"
    if any(marker in combined for marker in (
        "serviceunavailable", "internalserviceerror", "temporarily unavailable",
        "connection error", "connection reset", "timed out", "timeout",
    )):
        return "transient_provider"
    return "unknown"


def _classify_provider_error_locus(code: str) -> str:
    """Locate a provider failure from its structured code family."""
    code_low = code.casefold()
    media, marker, _ = code_low.partition('sensitivecontentdetected')
    if marker and media in _ARK_MEDIA_LOCI:
        return _ARK_MEDIA_LOCI[media]
    if "inputtext" in code_low:
        return "input_text"
    if any(marker in code_low for marker in (
        "inputimage", "inputreference", "referenceimage",
        "privacyinformation", "realperson",
    )):
        return "input_reference"
    if "outputvideo" in code_low:
        return "output_video"
    return "unknown"


def _provider_failure_payload(error: object) -> dict[str, str]:
    code = _provider_error_field(error, "code")
    message = _provider_error_field(error, "message") or str(error).strip()
    payload = {
        "error": message,
        "error_type": _classify_provider_error(code, message),
        "error_locus": _classify_provider_error_locus(code),
    }
    if code:
        payload["error_code"] = code
    return payload


class SubmittedTaskCheckpointError(RuntimeError):
    """A remote task exists, but its identity could not be persisted locally."""

    def __init__(self, task_id: str, cause: Exception):
        self.task_id = task_id
        super().__init__(f"远端任务 {task_id} 已创建，但本地状态保存失败: {cause}")


class GenerationStatus(Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"
    MODERATION = "moderation"


@dataclass
class GenerationResult:
    """单个镜头的生成结果"""
    shot_id: int
    status: GenerationStatus
    video_url: Optional[str] = None
    local_path: Optional[str] = None
    last_frame_url: Optional[str] = None
    audio_url: Optional[str] = None
    model_used: str = ""
    resolution_used: str = ""
    duration: float = 0
    cost_usd: float = 0
    error: Optional[str] = None
    attempt: int = 0


class SeedanceAPI:
    """Seedance 2.0 统一接口 — 自动选择最佳可用路径"""

    requires_original_materials = True

    def __init__(self):
        self.ark_client = None
        self._init_clients()

    def _init_clients(self):
        """初始化视频客户端；凭据与网关由配置成对选择。"""
        if config.ARK_API_KEY_SEEDANCE:
            try:
                from volcenginesdkarkruntime import Ark
                self.ark_client = Ark(
                    api_key=config.ARK_API_KEY_SEEDANCE,
                    base_url=config.ARK_BASE_URL_SEEDANCE,
                    max_retries=0,
                )
                print(f"  ✓ Volcengine Ark 客户端已配置 (视频生成: {config.ARK_BASE_URL_SEEDANCE}；尚未验证鉴权)")
            except ImportError:
                print("  ⚠ volcengine SDK 未安装: pip install 'volcengine-python-sdk[ark]'")
                raise
        else:
            raise RuntimeError("未设置视频接口凭据。请在 .env 中配置 ARK_API_KEY 或 ARK_API_KEY_SEEDANCE。")

    @property
    def supports_last_frame(self) -> bool:
        """是否支持返回尾帧"""
        return True

    # ─── 主入口: 生成单个镜头 ───

    async def generate(
        self,
        prompt: str,
        duration: int = 5,
        ratio: str = "16:9",
        resolution: str = config.DEFAULT_RESOLUTION,
        model: str = config.SEEDANCE_MODEL,
        generate_audio: bool = True,
        return_last_frame: bool = True,
        image_urls: list[str] | None = None,
        image_role: str | None = None,
        timeout: int = 300,
        task_id: str | None = None,
        on_submitted: Callable[[str], None] | None = None,
        reference_video: str | None = None,
        reference_video_sha256: str | None = None,
        provider_materials: dict | None = None,
    ) -> dict:
        """
        生成视频 — 通过火山引擎 Ark

        Args:
            image_urls: 参考图 URL 列表 (远程 URL 或本地文件路径)
            image_role: 参考图角色, 由调用方指定:
                - "first_frame": I2V 强衔接 (只能 1 张)
                - "reference_image": 主体/角色参考 (可多张)
                - None: 自动推断 (1张=first_frame, 多张=reference_image)
            reference_video: asset:// 素材或公网 HTTPS 直链；只能搭配 reference_image。
            reference_video_sha256: HTTPS 输入必填；创建任务前比对远端字节。

        Returns:
            {"status": "succeeded", "video_url": "...", "last_frame_url": "...", ...}
            {"status": "failed", "error": "...", "error_code": "...", "error_type": "..."}
        """
        from pipeline.provider_capabilities import execution_request_issues
        if not isinstance(model, str) or not model.strip():
            raise ValueError('provider model 必须是有效的配置标识')
        issues = execution_request_issues(model=model, resolution=resolution, ratio=ratio, duration=duration)
        if issues:
            raise ValueError('Provider 提交预检失败: ' + '; '.join(issues))

        return await self._generate_ark(
            prompt=prompt,
            duration=duration,
            ratio=ratio,
            resolution=resolution,
            model=model,
            generate_audio=generate_audio,
            return_last_frame=return_last_frame,
            image_urls=image_urls,
            image_role=image_role,
            timeout=timeout,
            task_id=task_id,
            on_submitted=on_submitted,
            reference_video=reference_video,
            reference_video_sha256=reference_video_sha256,
            provider_materials=provider_materials,
        )

    async def poll_task(self, task_id: str, *, timeout: int) -> dict:
        """Poll an existing Ark task without rebuilding or resubmitting content."""
        if not str(task_id).strip():
            raise ValueError("恢复远端任务必须提供 task_id")
        return await self._poll_ark(str(task_id), timeout)

    # ─── Volcengine Ark 路径 ───

    async def _generate_ark(
        self, prompt, duration, ratio, resolution, model,
        generate_audio, return_last_frame, image_urls, image_role, timeout,
        task_id=None, on_submitted=None, reference_video=None, reference_video_sha256=None,
        provider_materials=None,
    ) -> dict:
        """通过火山引擎 Ark 官方 API 生成"""
        if task_id is None:
            from pipeline.provider_materials import material_plan
            execution = (provider_materials or {}).get('execution')
            try:
                current_materials = await asyncio.to_thread(
                    material_plan,
                    image_urls or [],
                    image_role,
                    live=True,
                    strict_generated=True,
                    execution=execution,
                )
            except (ValueError, OSError):
                if ((execution or {}).get('successor_previs') or {}).get('transport') not in ('quick_tunnel', 'object_storage'):
                    raise
                return {'status':'failed', 'error_type':'reference_validation',
                        'error':'创建任务前续拍素材复核失败；请求未发送'}
            if current_materials != provider_materials:
                return {'status': 'failed', 'error_type': 'reference_validation',
                        'error': '素材来源与已编译请求不一致；未提交生成'}
            if current_materials and 'operation' in current_materials:
                from pipeline.provider_operation import operation_prefix
                if not prompt.startswith(operation_prefix(current_materials['operation'])):
                    return {'status': 'failed', 'error_type': 'reference_validation',
                            'error': '素材执行操作与最终请求不一致；未提交生成'}
            if reference_video is not None:
                validate_video_reference(reference_video, model, image_role, len(image_urls or []))
                if reference_video.startswith("https://"):
                    try:
                        await asyncio.to_thread(verify_reference_video_url, reference_video, reference_video_sha256)
                    except ValueError as exc:
                        return {"status": "failed", "error_type": "reference_validation", "error": str(exc)}
            content = [{"type": "text", "text": prompt}]
            if provider_materials is not None:
                # Recheck the frozen media plan before serializing exactly its operands.
                current = current_materials
                if current != provider_materials or reference_video is not None:
                    return {'status': 'failed', 'error_type': 'reference_validation',
                            'error': '原始素材清单发生变化或与动作参考冲突；未提交生成'}
                for item in current['content']:
                    item = {**item, item['type']: dict(item[item['type']])}
                    url = item[item['type']]['url']
                    if item['type'] == 'image_url' and os.path.isfile(url):
                        item['image_url']['url'] = self._local_image_to_data_uri(url)
                    content.append(item)
            elif image_urls:
                role = image_role or (
                    "first_frame" if len(image_urls) == 1 else "reference_image"
                )
                for url in image_urls:
                    actual_url = (
                        self._local_image_to_data_uri(url) if os.path.isfile(url) else url
                    )
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": actual_url},
                        "role": role,
                    })
            if reference_video is not None:
                content.append({
                    "type": "video_url", "video_url": {"url": reference_video},
                    "role": "reference_video",
                })

            phase = 'create_request'
            try:
                print(f"     [API] model={model}, duration={duration}, resolution={resolution}")
                print(f"     [API] content items: {len(content)} (types: {[c['type'] for c in content]})")
                if len(content) > 1:
                    print(f"     [API] image roles: {[c.get('role') for c in content if c['type']=='image_url']}")
                resp = await asyncio.to_thread(
                    self.ark_client.content_generation.tasks.create,
                    model=model,
                    content=content,
                    resolution=resolution,
                    ratio=ratio,
                    duration=duration,
                    generate_audio=generate_audio,
                    return_last_frame=return_last_frame,
                    watermark=False,
                )
                phase = 'create_response'
                from tools.submission_evidence import identifier
                task_id = getattr(resp, 'id', None)
                if identifier(task_id) != task_id or not task_id:
                    raise ValueError('创建响应没有有效任务标识')
            except Exception as exc:
                from tools.submission_evidence import creation_diagnostic
                diagnostic = creation_diagnostic(exc, phase=phase)
                status = getattr(exc, "status_code", None)
                # SDK 也可能在 HTTP 2xx 后解析响应失败；缺少有效任务 ID
                # 时，这不构成未受理的证据，不能释放预算或再次创建。
                if not (type(status) is int and 400 <= status < 500 and status != 408):
                    return {"status": "failed", "error_type": "submission_unknown",
                            'submission_diagnostic': diagnostic,
                            "error": "创建任务结果未知；请核对供应商任务记录，禁止自动重新提交"}
                failure = self._failure_from_error(exc)
                failure['submission_diagnostic'] = diagnostic
                if status in (401, 403):
                    failure["error_type"] = "authentication" if status == 401 else "permission_denied"
                return failure

            if on_submitted:
                try:
                    on_submitted(task_id)
                except Exception as exc:
                    raise SubmittedTaskCheckpointError(task_id, exc) from exc
        else:
            print(f"     [API] 恢复远端任务: {task_id}")

        return await self._poll_ark(task_id, timeout)

    async def _poll_ark(self, task_id: str, timeout: int) -> dict:
        """Poll an existing Ark task so recovery never needs to resubmit it."""
        start_time = time.monotonic()
        wait = 10.0
        consecutive_errors = 0
        last_poll_failure: dict | None = None

        while True:
            elapsed = time.monotonic() - start_time
            if elapsed >= timeout:
                break
            try:
                result = await asyncio.to_thread(
                    self.ark_client.content_generation.tasks.get,
                    task_id=task_id,
                )
                consecutive_errors = 0
                status = result.status

                if status == "succeeded":
                    content = getattr(result, "content", None)
                    video_url = getattr(content, "video_url", None) if content is not None else None
                    if not video_url:
                        return {
                            "status": "failed",
                            "provider_task_id": task_id,
                            "error": "任务返回 succeeded 但缺少 video_url",
                            "error_type": "invalid_provider_response",
                        }
                    last_frame_url = getattr(content, "last_frame_url", None)
                    audio_url = getattr(content, "audio_url", None)
                    return {
                        "status": "succeeded",
                        "provider_task_id": task_id,
                        "video_url": video_url,
                        "last_frame_url": last_frame_url,
                        "audio_url": audio_url,
                        "provider_output": {
                            "task_id": task_id,
                            "model": getattr(result, 'model', None),
                            "created_at": getattr(result, 'created_at', None),
                            "video_url": video_url,
                            "last_frame_url": last_frame_url,
                        },
                    }
                elif status in ("failed", "expired", "cancelled"):
                    error_msg = getattr(result, "error", status)
                    return {
                        "status": "failed",
                        "provider_task_id": task_id,
                        **_provider_failure_payload(error_msg),
                    }

            except Exception as exc:
                failure = self._failure_from_error(exc)
                failure["status"] = "pending"
                failure["provider_task_id"] = task_id
                failure["error_type"] = "poll_error"
                last_poll_failure = failure
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    return failure
                remaining = max(0.0, timeout - (time.monotonic() - start_time))
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.25 * (2 ** (consecutive_errors - 1)), remaining))
                continue

            remaining = max(0.0, timeout - (time.monotonic() - start_time))
            if remaining <= 0:
                break
            await asyncio.sleep(min(wait, remaining))
            wait = min(wait * 1.5, 60.0)

        return last_poll_failure or {
            "status": "pending",
            "provider_task_id": task_id,
            "error": f"Timeout ({timeout}s)",
            "error_type": "poll_timeout",
        }

    @staticmethod
    def _failure_from_error(exc: Exception) -> dict:
        return {"status": "failed", **_provider_failure_payload(exc)}

    # ─── 工具方法 ───

    _ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
    _MAX_LOCAL_IMAGE_BYTES = 20 * 1024 * 1024

    @classmethod
    def _local_image_to_data_uri(cls, filepath: str) -> str:
        """将本地图片转为 base64 data URI（限制图片扩展名、非符号链接与体积上限）"""
        import mimetypes

        path = Path(filepath)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"无效的本地参考图路径: {filepath!r}")
        if path.suffix.lower() not in cls._ALLOWED_IMAGE_SUFFIXES:
            raise ValueError(f"仅允许读取图片格式参考文件: {path.suffix!r}")
        size = path.stat().st_size
        if size <= 0 or size > cls._MAX_LOCAL_IMAGE_BYTES:
            raise ValueError(f"本地参考图大小超出限制 ({size} bytes)")
        mime_type = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        img_bytes = path.read_bytes()
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    async def download_video(self, video_url: str, save_path: str) -> str:
        """下载生成的视频到本地 (URL 24h 过期, 必须立即下载，非阻塞线程 + 原子落盘)"""
        return await asyncio.to_thread(self._download_video_sync, video_url, save_path)

    _MAX_DOWNLOAD_VIDEO_BYTES = 512 * 1024 * 1024

    @classmethod
    def _download_video_sync(cls, video_url: str, save_path: str) -> str:
        import ipaddress
        import tempfile
        from urllib.parse import urlparse

        parsed = urlparse(video_url)
        host = (parsed.hostname or "").strip().lower()
        if parsed.scheme not in {"http", "https"} or not host:
            raise ValueError(f"无效的视频下载 URL: {video_url!r}")
        if host in {"localhost"} or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError("禁止从本地或内网域名下载视频")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            if not ip.is_global or ip.is_multicast:
                raise ValueError("禁止从非公网 IP 下载视频")
        target = Path(save_path)
        if target.is_symlink():
            raise ValueError("视频保存目标不能是符号链接")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".part",
        )
        try:
            with requests.get(video_url, stream=True, timeout=120, allow_redirects=False) as resp:
                resp.raise_for_status()
                written = 0
                with os.fdopen(fd, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            written += len(chunk)
                            if written > cls._MAX_DOWNLOAD_VIDEO_BYTES:
                                raise ValueError("远端视频体积超出安全上限 (512 MiB)")
                            f.write(chunk)
                    if written <= 0:
                        raise ValueError("远端视频下载内容为空")
                    f.flush()
                    os.fsync(f.fileno())
            os.replace(tmp_name, target)
        except requests.RequestException as exc:
            try:
                os.close(fd)
            except OSError:
                pass
            Path(tmp_name).unlink(missing_ok=True)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {status}" if status else type(exc).__name__
            raise RuntimeError(f"远端视频下载失败 ({detail})") from None
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return save_path
