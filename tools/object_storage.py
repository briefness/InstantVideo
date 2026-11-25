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


def load_object_storage_config() -> ObjectStorageConfig | None:
    endpoint = (os.getenv("SEEDANCE_OBJECT_STORAGE_ENDPOINT") or "").strip().rstrip("/")
    bucket = (os.getenv("SEEDANCE_OBJECT_STORAGE_BUCKET") or "").strip()
    region = (os.getenv("SEEDANCE_OBJECT_STORAGE_REGION") or "cn-beijing").strip()
    access_key = (os.getenv("SEEDANCE_OBJECT_STORAGE_ACCESS_KEY") or "").strip()
    secret_key = (os.getenv("SEEDANCE_OBJECT_STORAGE_SECRET_KEY") or "").strip()
    prefix = (os.getenv("SEEDANCE_OBJECT_STORAGE_PREFIX") or "seedance-previs").strip("/")
    if not (endpoint and bucket and access_key and secret_key):
        return None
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
    host = parsed.netloc
    clean_key = object_key.lstrip("/")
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
    return f"{cfg.endpoint}{canonical_uri}?{canonical_query}&X-Amz-Signature={signature}"


def upload_and_presign(
    local_path: str | Path,
    *,
    cfg: ObjectStorageConfig | None = None,
    expires_seconds: int = 3600,
    timeout: int = 120,
) -> dict[str, str]:
    """Upload *local_path* via presigned PUT and return a short-lived presigned GET URL."""
    resolved_cfg = cfg or load_object_storage_config()
    if resolved_cfg is None:
        raise ValueError("未配置对象存储凭据 (SEEDANCE_OBJECT_STORAGE_*)")
    path = Path(local_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"待上传文件不存在: {path}")

    with path.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    suffix = path.suffix.lower() or ".mp4"
    object_key = f"{resolved_cfg.prefix}/{sha256}{suffix}" if resolved_cfg.prefix else f"{sha256}{suffix}"
    put_url = presign_url(resolved_cfg, method="PUT", object_key=object_key, expires_seconds=min(600, expires_seconds))
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"

    with path.open("rb") as handle:
        resp = requests.put(
            put_url,
            data=handle,
            headers={"Content-Type": content_type},
            timeout=timeout,
        )
        resp.raise_for_status()

    get_url = presign_url(resolved_cfg, method="GET", object_key=object_key, expires_seconds=expires_seconds)
    return {
        "url": get_url,
        "sha256": sha256,
        "object_key": object_key,
        "bucket": resolved_cfg.bucket,
    }
