"""HMAC-sealed receipt I/O bound to the active video provider credential."""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

import config
from pipeline.errors import GenerationReadinessError
from pipeline.fs_utils import atomic_write_json, canonical_json_bytes


def seal_payload(value: dict) -> str:
    key = str(config.ARK_API_KEY_SEEDANCE or "").encode()
    if not key:
        raise GenerationReadinessError("缺少视频凭据，不能核对原始素材所属调用范围")
    return hmac.new(key, canonical_json_bytes(value, allow_nan=True), hashlib.sha256).hexdigest()


def write_sealed_json(path: Path, payload: dict) -> None:
    # 地址可能含短期签名；不写日志，记录只允许当前系统用户读取。
    atomic_write_json(path, {**payload, "seal": seal_payload(payload)})
    path.chmod(0o600)


def read_sealed_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128_000:
        raise GenerationReadinessError("素材来源记录缺失或大小无效；不能把本地加工图当作受信原图")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        signature = payload.pop("seal")
        if not isinstance(signature, str) or not hmac.compare_digest(signature, seal_payload(payload)):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError):
        raise GenerationReadinessError("素材来源记录已变化或不属于当前视频凭据；未提交生成") from None
    return payload


def receipt_path(video: str | Path) -> Path:
    path = Path(video)
    return path.with_name(path.stem + "_provider_output.json")
