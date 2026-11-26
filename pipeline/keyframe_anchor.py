"""Stage 1.5 — Storyboard-Anchored Keyframe & Character Sheet Pre-Generation.

Inspired by STAGE, ViMax, and KomaSlate:
1. Pre-generates canonical character anchor portraits BEFORE Shot 1 video generation,
   eliminating the chicken-and-egg problem where early shots lack visual identity refs.
2. Concurrently pre-generates low-cost keyframe anchor images for independent / cut shots
   and validates them locally (OpenCV luminance & sharpness) before committing paid video takes.
3. Builds an optional `anchors/contact_sheet.jpg` for single-glance consistency review and
   caches every generated anchor by SHA-256 prompt fingerprint for zero-waste resume.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

import config
from pipeline.fs_utils import atomic_write_json, sha256_file
from tools.image_api import AnchorImageAPI


ANCHOR_MANIFEST_FILENAME = "anchor_manifest.json"


@dataclass
class AnchorPreparationResult:
    character_anchors: dict[str, str] = field(default_factory=dict)
    shot_anchors: dict[int, str] = field(default_factory=dict)
    contact_sheet_path: str | None = None
    reused_count: int = 0
    generated_count: int = 0


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", str(name).strip()).strip("_")
    return slug or hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:12]


def _prompt_fingerprint(
    prompt: str,
    model: str,
    size: str,
    reference_hashes: list[str] | None = None,
) -> str:
    payload: dict[str, Any] = {"prompt": prompt, "model": model, "size": size}
    if reference_hashes:
        payload["reference_hashes"] = list(reference_hashes)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _character_anchor_prompt(character: dict, style: str) -> str:
    name = str(character.get("name") or "character").strip()
    desc = str(
        character.get("appearance")
        or character.get("description")
        or character.get("visual_description")
        or name
    ).strip()
    outfit = str(character.get("outfit") or character.get("costume") or "").strip()
    parts = [
        f"Clean cinematic character reference portrait of {name}",
        desc,
        f"wearing {outfit}" if outfit else "",
        f"visual style: {style}" if style else "",
        "front three-quarter view, clear face and silhouette, neutral uncluttered background, sharp focus, no text, no watermark",
    ]
    return ", ".join(part for part in parts if part)


def _shot_anchor_prompt(shot: dict, storyboard: dict) -> str:
    style = str(storyboard.get("style") or storyboard.get("mood") or "cinematic").strip()
    prompt_en = str(shot.get("prompt_en") or "").strip()
    visual_desc = str(shot.get("visual_description") or "").strip()
    scene_desc = str(shot.get("scene_description") or "").strip()
    lighting = str(shot.get("lighting") or "").strip()
    camera = shot.get("camera") if isinstance(shot.get("camera"), dict) else {}
    framing = str(camera.get("start_framing") or camera.get("composition") or "").strip()
    base = prompt_en or visual_desc or scene_desc or f"Shot {shot.get('shot_id')}"
    char_catalog = {
        str(c.get("name") or "").strip(): c
        for c in (storyboard.get("characters") or [])
        if isinstance(c, dict) and str(c.get("name") or "").strip()
    }
    char_notes = []
    for cname in shot.get("characters") or []:
        c = char_catalog.get(str(cname).strip())
        if not c:
            continue
        appearance = str(c.get("appearance") or c.get("description") or "").strip()
        outfit = str(c.get("outfit") or c.get("costume") or "").strip()
        if appearance or outfit:
            char_notes.append(f"{cname} ({', '.join(filter(None, [appearance, outfit]))})")
    parts = [
        "Cinematic film keyframe still",
        base,
        f"visual details: {visual_desc}" if visual_desc and visual_desc != base else "",
        f"characters consistent with reference: {'; '.join(char_notes)}" if char_notes else "",
        f"framing: {framing}" if framing else "",
        f"lighting: {lighting}" if lighting else "",
        f"style: {style}" if style else "",
        "single clean frame, coherent physics, no text, no watermark",
    ]
    return ", ".join(part for part in parts if part)


def _is_shot_anchor_eligible(shot: dict, index: int, prev_shot: dict | None = None) -> bool:
    """Seamless and same-scene follow-up shots inherit the prior clip's real tail frame, not a fresh T2I still."""
    if index == 0:
        return True
    continuity = str(shot.get("continuity_from_previous") or "").strip().lower()
    if continuity == "seamless":
        return False
    if shot.get("reference_view"):
        return False
    if prev_shot is not None:
        from pipeline.storyboard import _scene_id
        if _scene_id(shot) == _scene_id(prev_shot):
            return False
    return True


def validate_anchor_image(path: str | Path, *, min_luma: float = 10.0, min_sharpness: float = 8.0) -> tuple[bool, str]:
    """Fast local OpenCV check ensuring an anchor image is decodable, non-black, and not severely blurred."""
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        return False, "锚图无法解码或为空"
    h, w = img.shape[:2]
    if min(h, w) < 64:
        return False, f"锚图尺寸过小 ({w}x{h})"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    if mean_luma < min_luma:
        return False, f"锚图过暗/黑屏 (luma={mean_luma:.1f})"
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < min_sharpness:
        return False, f"锚图清晰度不足 (laplacian={sharpness:.1f})"
    return True, "ok"


def build_contact_sheet(shot_anchors: dict[int, str], output_path: Path, *, thumb_width: int = 320) -> str | None:
    """Assemble all shot keyframe anchors into one visual contact sheet for rapid audit."""
    if not shot_anchors:
        return None
    tiles: list[np.ndarray] = []
    for shot_id in sorted(shot_anchors):
        img = cv2.imread(shot_anchors[shot_id])
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        thumb_h = max(1, int(round(h * (thumb_width / max(1, w)))))
        resized = cv2.resize(img, (thumb_width, thumb_h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            resized,
            f"Shot {shot_id:02d}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(resized)
    if not tiles:
        return None
    target_h = max(tile.shape[0] for tile in tiles)
    padded = [
        cv2.copyMakeBorder(tile, 0, target_h - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(16, 16, 16))
        for tile in tiles
    ]
    cols = min(3, len(padded))
    rows_imgs: list[np.ndarray] = []
    blank = np.full((target_h, thumb_width, 3), 16, dtype=np.uint8)
    for start in range(0, len(padded), cols):
        row = padded[start : start + cols]
        while len(row) < cols:
            row.append(blank)
        rows_imgs.append(np.hstack(row))
    sheet = np.vstack(rows_imgs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)
    return str(output_path)


async def prepare_keyframe_anchors(
    workspace: str | Path,
    storyboard: dict[str, Any],
    *,
    image_api: AnchorImageAPI | None = None,
    max_concurrency: int | None = None,
) -> AnchorPreparationResult:
    """Pre-generate and cache canonical character portraits + per-shot keyframe anchors."""
    root = Path(workspace).resolve()
    anchors_dir = root / "anchors"
    chars_dir = anchors_dir / "characters"
    anchors_dir.mkdir(parents=True, exist_ok=True)
    chars_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = anchors_dir / ANCHOR_MANIFEST_FILENAME
    manifest: dict[str, Any] = {"version": "keyframe-anchors-v1", "characters": {}, "shots": {}}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest["characters"] = dict(loaded.get("characters") or {})
                manifest["shots"] = dict(loaded.get("shots") or {})
        except (OSError, json.JSONDecodeError):
            pass

    api = image_api or AnchorImageAPI()
    aspect_ratio = str(storyboard.get("aspect_ratio") or config.DEFAULT_RATIO)
    style = str(storyboard.get("style") or storyboard.get("mood") or "cinematic")
    sem = asyncio.Semaphore(max(1, max_concurrency or config.MAX_CONCURRENT_GENERATIONS))
    result = AnchorPreparationResult()

    # 1. Character portrait anchors (1:1 studio sheets)
    characters = [
        c for c in (storyboard.get("characters") or [])
        if isinstance(c, dict) and str(c.get("name") or "").strip()
        and c.get("reference_mode", "identity") == "identity"
    ]

    async def _ensure_character(character: dict) -> tuple[str, str]:
        name = str(character["name"]).strip()
        prompt = _character_anchor_prompt(character, style)
        size = api.size_for_ratio("1:1")
        fp = _prompt_fingerprint(prompt, api.model, size)
        target = chars_dir / f"{_safe_slug(name)}.png"
        cached = manifest["characters"].get(name)
        if (
            isinstance(cached, dict)
            and cached.get("fingerprint") == fp
            and target.is_file()
            and sha256_file(target) == cached.get("sha256")
        ):
            result.reused_count += 1
            return name, str(target)

        async with sem:
            generated = await api.generate_image(
                prompt=prompt,
                output_path=target,
                aspect_ratio="1:1",
                size=size,
            )
        ok, reason = validate_anchor_image(generated.path)
        if not ok:
            Path(generated.path).unlink(missing_ok=True)
            raise RuntimeError(f"角色锚图 {name} 本地质量校验失败: {reason}")
        manifest["characters"][name] = {
            "path": str(Path(generated.path).relative_to(root)),
            "sha256": generated.sha256,
            "fingerprint": fp,
            "model": generated.model,
            "size": generated.size,
        }
        result.generated_count += 1
        return name, generated.path

    if characters:
        char_pairs = await asyncio.gather(*(_ensure_character(c) for c in characters))
        for name, path in char_pairs:
            result.character_anchors[name] = path

    # 2. Shot keyframe anchors (concurrently bounded by semaphore)
    shots = storyboard.get("shots") or []

    async def _ensure_shot_anchor(idx: int, shot: dict) -> tuple[int, str] | None:
        prev_shot = shots[idx - 1] if idx > 0 else None
        if not _is_shot_anchor_eligible(shot, idx, prev_shot):
            return None
        shot_id = int(shot["shot_id"])
        prompt = _shot_anchor_prompt(shot, storyboard)
        size = api.size_for_ratio(aspect_ratio)
        shot_char_refs = [
            result.character_anchors[str(cname).strip()]
            for cname in (shot.get("characters") or [])
            if str(cname).strip() in result.character_anchors
        ]
        ref_hashes = [
            manifest["characters"][str(cname).strip()]["sha256"]
            for cname in (shot.get("characters") or [])
            if str(cname).strip() in manifest["characters"]
            and manifest["characters"][str(cname).strip()].get("sha256")
        ]
        fp = _prompt_fingerprint(prompt, api.model, size, reference_hashes=ref_hashes or None)
        target = anchors_dir / f"shot_{shot_id:03d}_anchor.png"
        cached = manifest["shots"].get(str(shot_id))
        if (
            isinstance(cached, dict)
            and cached.get("fingerprint") == fp
            and target.is_file()
            and sha256_file(target) == cached.get("sha256")
        ):
            result.reused_count += 1
            return shot_id, str(target)

        async with sem:
            generated = await api.generate_image(
                prompt=prompt,
                output_path=target,
                aspect_ratio=aspect_ratio,
                size=size,
                reference_images=shot_char_refs or None,
            )
        ok, reason = validate_anchor_image(generated.path)
        if not ok:
            Path(generated.path).unlink(missing_ok=True)
            raise RuntimeError(f"Shot {shot_id} 关键帧锚图校验失败: {reason}")
        manifest["shots"][str(shot_id)] = {
            "path": str(Path(generated.path).relative_to(root)),
            "sha256": generated.sha256,
            "fingerprint": fp,
            "model": generated.model,
            "size": generated.size,
            "character_reference_hashes": ref_hashes,
        }
        result.generated_count += 1
        return shot_id, generated.path

    shot_pairs = await asyncio.gather(
        *(_ensure_shot_anchor(idx, shot) for idx, shot in enumerate(shots))
    )
    for pair in shot_pairs:
        if pair is not None:
            result.shot_anchors[pair[0]] = pair[1]

    sheet_path = build_contact_sheet(result.shot_anchors, anchors_dir / "contact_sheet.jpg")
    if sheet_path:
        result.contact_sheet_path = sheet_path
        manifest["contact_sheet"] = str(Path(sheet_path).relative_to(root))

    atomic_write_json(manifest_path, manifest)
    return result
