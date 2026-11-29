"""Async-safe T2I anchor image client (Volcengine Ark Seedream / OpenAI-compatible)."""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse

from openai import OpenAI
import requests

import config


ASPECT_RATIO_IMAGE_SIZES: dict[str, str] = {
    "16:9": "1280x720",
    "9:16": "720x1280",
    "4:3": "1152x864",
    "3:4": "864x1152",
    "1:1": "1024x1024",
    "21:9": "1512x648",
}


@dataclass(frozen=True)
class GeneratedAnchorImage:
    path: str
    sha256: str
    model: str
    size: str


class AnchorImageAPI:
    """Thin wrapper over Ark / OpenAI-compatible `/images/generations` for low-cost anchors."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        client: object | None = None,
    ) -> None:
        self.api_key = api_key or getattr(config, "IMAGE_ANCHOR_API_KEY", None) or config.ARK_API_KEY
        self.base_url = base_url or getattr(config, "IMAGE_ANCHOR_BASE_URL", None) or config.ARK_BASE_URL
        self.model = model or getattr(config, "IMAGE_ANCHOR_MODEL", "doubao-seedream-3-0-t2i-250415")
        self._client = client

    def _get_client(self) -> object:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("未配置图像生成 API Key (ARK_API_KEY / IMAGE_ANCHOR_API_KEY)")
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    @staticmethod
    def size_for_ratio(aspect_ratio: str) -> str:
        return ASPECT_RATIO_IMAGE_SIZES.get(aspect_ratio, "1280x720")

    async def generate_image(
        self,
        *,
        prompt: str,
        output_path: str | Path,
        aspect_ratio: str = "16:9",
        size: str | None = None,
        reference_images: list[str] | None = None,
    ) -> GeneratedAnchorImage:
        """Generate a single anchor image and write it atomically to *output_path*."""
        resolved_size = size or self.size_for_ratio(aspect_ratio)
        refs = [str(p) for p in (reference_images or []) if p and Path(p).is_file()]
        if refs:
            raw_bytes = await asyncio.to_thread(
                self._generate_with_references_sync,
                prompt=prompt,
                size=resolved_size,
                reference_images=refs,
            )
        else:
            raw_bytes = await asyncio.to_thread(
                self._generate_bytes_sync,
                prompt=prompt,
                size=resolved_size,
            )
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        digest = hashlib.sha256(raw_bytes).hexdigest()
        return GeneratedAnchorImage(
            path=str(target),
            sha256=digest,
            model=self.model,
            size=resolved_size,
        )

    @staticmethod
    def _encode_reference_data_uri(path: str | Path) -> str:
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
            suffix, "image/png"
        )
        encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def _generate_with_references_sync(
        self,
        *,
        prompt: str,
        size: str,
        reference_images: list[str],
    ) -> bytes:
        """Attempt character-conditioned image generation; fall back gracefully if unsupported."""
        if type(self)._generate_bytes_sync is not AnchorImageAPI._generate_bytes_sync:
            return self._generate_bytes_sync(prompt=prompt, size=size)
        client = self._get_client()
        encoded_refs = [self._encode_reference_data_uri(p) for p in reference_images[:4]]
        image_payload: str | list[str] = encoded_refs[0] if len(encoded_refs) == 1 else encoded_refs
        try:
            response = client.images.generate(
                model=self.model,
                prompt=prompt,
                size=size,
                response_format="b64_json",
                extra_body={"image": image_payload},
            )
            return self._extract_image_bytes(response)
        except Exception:
            return self._generate_bytes_sync(prompt=prompt, size=size)

    def _generate_bytes_sync(self, *, prompt: str, size: str) -> bytes:
        client = self._get_client()
        response = client.images.generate(
            model=self.model,
            prompt=prompt,
            size=size,
            response_format="b64_json",
        )
        return self._extract_image_bytes(response)

    @staticmethod
    def _extract_image_bytes(response: object) -> bytes:
        data = getattr(response, "data", None) or []
        if not data:
            raise RuntimeError("锚图生成接口返回空数据")
        item = data[0]
        b64_payload = getattr(item, "b64_json", None)
        if b64_payload:
            return base64.b64decode(b64_payload)
        url = getattr(item, "url", None)
        if url:
            import ipaddress

            parsed = urlparse(url)
            host = (parsed.hostname or "").strip().lower()
            if parsed.scheme != "https" or not host:
                raise ValueError(f"无效的锚图下载 URL: {url!r}")
            if host in {"localhost"} or host.endswith((".localhost", ".local", ".internal")):
                raise ValueError(f"无效的锚图下载 URL: {url!r}")
            try:
                ip = ipaddress.ip_address(host)
            except ValueError:
                pass
            else:
                if not ip.is_global or ip.is_multicast:
                    raise ValueError(f"无效的锚图下载 URL: {url!r}")
            max_bytes = 20 * 1024 * 1024
            buf = bytearray()
            with requests.get(url, stream=True, timeout=60, allow_redirects=False) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        buf.extend(chunk)
                        if len(buf) > max_bytes:
                            raise ValueError("锚图体积超出 20 MiB 安全上限")
            if not buf:
                raise RuntimeError("锚图下载返回空数据")
            return bytes(buf)
        raise RuntimeError("锚图响应缺少 b64_json 与 url")
