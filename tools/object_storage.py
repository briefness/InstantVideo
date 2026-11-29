"""Zero-dependency S3 / Volcengine TOS SigV4 presigned uploader for reference media.

Inspired by seedance2.0_api_web_interface_Lite: provides an enterprise-grade, short-lived
presigned HTTPS URL alternative to local Cloudflare Quick Tunnels when
`SEEDANCE_OBJECT_STORAGE_*` credentials are configured.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import mimetypes
import os
from pathlib import Path
from urllib.parse import quote, urlencode, urlparse

import requests


@dataclass(frozen=True)
class ObjectStorageConfig:
    endpoint: str
    bucket: str
    region: str
    access_key: str
    secret_key: str
    prefix: str = "seedance-previs"
    addressing_style: str = "path"  # "path" | "virtual"


def load_object_storage_config() -> ObjectStorageConfig | None:
    endpoint = (os.getenv("SEEDANCE_OBJECT_STORAGE_ENDPOINT") or "").strip().rstrip("/")
    bucket = (os.getenv("SEEDANCE_OBJECT_STORAGE_BUCKET") or "").strip()
    region = (os.getenv("SEEDANCE_OBJECT_STORAGE_REGION") or "cn-beijing").strip()
    access_key = (os.getenv("SEEDANCE_OBJECT_STORAGE_ACCESS_KEY") or "").strip()
    secret_key = (os.getenv("SEEDANCE_OBJECT_STORAGE_SECRET_KEY") or "").strip()
    prefix = (os.getenv("SEEDANCE_OBJECT_STORAGE_PREFIX") or "seedance-previs").strip("/")
    addressing_style = (os.getenv("SEEDANCE_OBJECT_STORAGE_ADDRESSING_STYLE") or "path").strip().lower()
    if not (endpoint and bucket and access_key and secret_key):
        return None
    if addressing_style not in {"path", "virtual"}:
        raise ValueError("SEEDANCE_OBJECT_STORAGE_ADDRESSING_STYLE 必须为 path 或 virtual")
    parsed = urlparse(endpoint)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("SEEDANCE_OBJECT_STORAGE_ENDPOINT 必须为有效的 https:// 地址")
    return ObjectStorageConfig(
        endpoint=endpoint,
        bucket=bucket,
        region=region,
        access_key=access_key,
        secret_key=secret_key,
        prefix=prefix,
        addressing_style=addressing_style,
    )


def is_configured() -> bool:
    return load_object_storage_config() is not None


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_key: str, datestamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _sign(("AWS4" + secret_key).encode("utf-8"), datestamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    return _sign(k_service, "aws4_request")


def presign_url(
    cfg: ObjectStorageConfig,
    *,
    method: str,
    object_key: str,
    expires_seconds: int = 3600,
    now: datetime | None = None,
) -> str:
    """Generate an AWS SigV4 / Volcengine TOS-S3 compatible presigned URL (path-style)."""
    if method not in {"GET", "PUT", "HEAD"}:
        raise ValueError(f"Unsupported HTTP method for presign: {method}")
    if not 60 <= int(expires_seconds) <= 604800:
        raise ValueError("expires_seconds 必须在 60 到 604800 之间")

    ts = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    amz_date = ts.strftime("%Y%m%dT%H%M%SZ")
    datestamp = ts.strftime("%Y%m%d")

    parsed = urlparse(cfg.endpoint)
    clean_key = object_key.lstrip("/")
    if cfg.addressing_style == "virtual":
        if parsed.netloc.lower().startswith(f"{cfg.bucket.lower()}."):
            host = parsed.netloc
            base_url = cfg.endpoint
        else:
            host = f"{cfg.bucket}.{parsed.netloc}"
            base_url = f"{parsed.scheme}://{host}"
        canonical_uri = f"/{quote(clean_key, safe='/')}"
    else:
        host = parsed.netloc
        base_url = cfg.endpoint
        canonical_uri = f"/{quote(cfg.bucket, safe='')}/{quote(clean_key, safe='/')}"
    credential_scope = f"{datestamp}/{cfg.region}/s3/aws4_request"

    query_params = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{cfg.access_key}/{credential_scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(int(expires_seconds)),
        "X-Amz-SignedHeaders": "host",
    }
    canonical_query = urlencode(sorted(query_params.items()), quote_via=quote)
    canonical_headers = f"host:{host}\n"
    canonical_request = "\n".join([
        method,
        canonical_uri,
        canonical_query,
        canonical_headers,
        "host",
        "UNSIGNED-PAYLOAD",
    ])
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        credential_scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])
    signature = hmac.new(
        _signing_key(cfg.secret_key, datestamp, cfg.region),
        string_to_sign.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{base_url}{canonical_uri}?{canonical_query}&X-Amz-Signature={signature}"


def upload_and_presign(
    local_path: str | Path,
    *,
    cfg: ObjectStorageConfig | None = None,
    expires_seconds: int = 3600,
    timeout: int = 120,
    skip_head_check: bool = False,
) -> dict[str, object]:
    """Upload *local_path* via presigned PUT (deduped via HEAD) and return a presigned GET URL."""
    resolved_cfg = cfg or load_object_storage_config()
    if resolved_cfg is None:
        raise ValueError("未配置对象存储凭据 (SEEDANCE_OBJECT_STORAGE_*)")
    raw_path = Path(local_path)
    if raw_path.is_symlink():
        raise ValueError("待上传文件不能是符号链接")
    path = raw_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"待上传文件不存在: {path}")

    local_size = path.stat().st_size
    if local_size <= 0:
        raise ValueError("待上传文件为空")
    with path.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    suffix = path.suffix.lower() or ".mp4"
    object_key = f"{resolved_cfg.prefix}/{sha256}{suffix}" if resolved_cfg.prefix else f"{sha256}{suffix}"

    reused = False
    if not skip_head_check:
        head_url = presign_url(resolved_cfg, method="HEAD", object_key=object_key, expires_seconds=min(300, expires_seconds))
        try:
            head_resp = requests.head(head_url, timeout=min(15, timeout), allow_redirects=False)
            remote_len = head_resp.headers.get("Content-Length")
            if head_resp.status_code == 200 and remote_len is not None and remote_len.isdecimal() and int(remote_len) == local_size:
                reused = True
        except requests.RequestException:
            reused = False

    if not reused:
        put_url = presign_url(resolved_cfg, method="PUT", object_key=object_key, expires_seconds=min(600, expires_seconds))
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"

        try:
            with path.open("rb") as handle:
                resp = requests.put(
                    put_url,
                    data=handle,
                    headers={"Content-Type": content_type},
                    timeout=timeout,
                    allow_redirects=False,
                )
            if not (200 <= getattr(resp, "status_code", 200) < 300):
                raise RuntimeError(f"对象存储 PUT 上传被拒绝 (HTTP {resp.status_code})")
            resp.raise_for_status()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {status}" if status else type(exc).__name__
            raise RuntimeError(f"对象存储上传请求失败 ({detail})；已隐藏预签名凭据") from None

    get_url = presign_url(resolved_cfg, method="GET", object_key=object_key, expires_seconds=expires_seconds)
    return {
        "url": get_url,
        "sha256": sha256,
        "object_key": object_key,
        "bucket": resolved_cfg.bucket,
        "reused": reused,
    }
