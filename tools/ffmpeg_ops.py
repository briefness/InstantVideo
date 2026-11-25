"""FFmpeg 操作合集 — 拼接/转场/调色/字幕/混音/导出

Cherry-picked patterns from OpenMontage video_stitch.py, simplified.
"""

from __future__ import annotations

import os
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import config

_FFPROBE_TIMEOUT = 30
_FFMPEG_TIMEOUT = 600


def get_video_duration(filepath: str) -> float:
    """获取视频时长 (秒)"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", filepath],
        capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"ffprobe 获取时长失败 ({filepath}): {result.stderr.strip()}")
    return float(result.stdout.strip())


def get_video_info(filepath: str) -> dict:
    """获取视频完整信息"""
    import json
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", filepath],
        capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"ffprobe 获取视频信息失败 ({filepath}): {result.stderr.strip()}")
    return json.loads(result.stdout)


def has_audio_track(filepath: str) -> bool:
    """检查视频是否包含音频轨"""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", filepath],
        capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe 检测音轨失败 ({filepath}): {result.stderr.strip()}")
    return "audio" in result.stdout


# ─── 规格统一 ───

def normalize_video(
    input_path: str,
    output_path: str,
    fps: int = 24,
    resolution: str = "1920:1080",
    pixel_format: str = "yuv420p",
    duration: float | None = None,
):
    """统一视频规格 (帧率/分辨率/编码)，确保后续拼接不报错

    关键: 始终保证输出带一条音轨。有原生音频则重编码；无音频则补静音轨,
    否则后续 acrossfade 拼接会因某些片段缺音频流而报错。
    """
    if duration is not None:
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("镜头剪辑时长必须是有限正数")
        streams = get_video_info(input_path).get("streams", [])
        video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
        available = float(video.get("duration") or 0)
        if available + 1 / fps < duration:
            raise ValueError("原始视频短于计划镜头时长；不能用定格或补帧掩盖缺失动作")
    vf = (
        f"fps={fps},"
        f"scale={resolution}:force_original_aspect_ratio=decrease,"
        f"pad={resolution}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1:1"
    )

    if has_audio_track(input_path):
        # 有原生音频 → 正常重编码
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", pixel_format,
            "-c:a", "aac", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            output_path,
        ]
    else:
        # 无音频 → 用 anullsrc 补一条与视频等长的静音轨
        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-vf", vf,
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", pixel_format,
            "-c:a", "aac", "-ar", "48000", "-ac", "2",
            "-shortest",  # 静音轨随视频长度截断
            "-movflags", "+faststart",
            output_path,
        ]
    if duration is not None:
        cmd[-1:-1] = ["-t", str(duration)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


# ─── 视频拼接 & 转场 ───


_TRANSITION_ALIASES = {
    "hard cut": "cut",
    "hard_cut": "cut",
    "straight cut": "cut",
    "fade out": "fade_to_black",
    "fadeout": "fade_to_black",
}


def _normalize_transition_type(value: object) -> str:
    normalized = str(value or "").strip().lower()
    return _TRANSITION_ALIASES.get(normalized, normalized)


def infer_transitions(shots: list[dict]) -> list[tuple[str, float]]:
    """根据相邻镜头运动方向智能推导转场类型和时长

    返回 [(transition_type, duration), ...]

    时长策略:
    - cut: 0 (硬切无转场)
    - 快速运动: 0.3s (短促利落)
    - 慢速/升华: 0.8s (柔和过渡)
    - 默认: 0.5s
    """
    if len(shots) < 2:
        return []

    transitions = []
    for i in range(len(shots) - 1):
        current = shots[i]
        next_shot = shots[i + 1]

        from pipeline.creative_direction import creative_direction_projection
        if creative_direction_projection(current).get('editing') == 'cut':
            transitions.append(('cut', 0.0))
            continue

        # 提取运动信息
        cam_cur = current.get("camera", {})
        cam_nxt = next_shot.get("camera", {})
        move_cur = cam_cur.get("primary_movement", "").lower()
        move_nxt = cam_nxt.get("primary_movement", "").lower()
        speed_cur = cam_cur.get("speed", "").lower()
        speed_nxt = cam_nxt.get("speed", "").lower()

        # 如果分镜明确指定了非默认转场, 尊重它
        explicit = _normalize_transition_type(current.get("transition_to_next", ""))
        if explicit and explicit != "crossfade":
            dur = _speed_to_transition_duration(speed_cur, speed_nxt, explicit)
            transitions.append((explicit, dur))
            continue

        # 快速运动之间 → 硬切
        if speed_cur in ("fast", "quick", "rapid") or "fast" in move_cur:
            transitions.append(("cut", 0.0))
        # 收束/升华镜头 (pull-out, crane-up, pull-back) → 渐黑
        elif any(kw in move_cur for kw in ("pull-out", "pull-back", "crane-up", "drone-up")):
            transitions.append(("fade_to_black", 0.8))
        # 相同运动方向衔接 → dissolve
        elif move_cur and move_nxt and _extract_direction(move_cur) == _extract_direction(move_nxt):
            transitions.append(("dissolve", 0.5))
        # 方向突变 → 标准 fade
        elif move_cur and move_nxt and _extract_direction(move_cur) != _extract_direction(move_nxt):
            transitions.append(("crossfade", 0.5))
        # 默认
        else:
            transitions.append(("crossfade", 0.5))

    return transitions


def _speed_to_transition_duration(
    speed_cur: str, speed_nxt: str, transition_type: str
) -> float:
    """根据相邻镜头速度推导转场时长"""
    if transition_type == "cut":
        return 0.0
    # 任一侧是快速 → 短转场
    fast_keywords = {"fast", "quick", "rapid"}
    if speed_cur in fast_keywords or speed_nxt in fast_keywords:
        return 0.3
    # 任一侧是慢速 → 长转场
    slow_keywords = {"slow", "gentle", "smooth"}
    if speed_cur in slow_keywords or speed_nxt in slow_keywords:
        return 0.8
    return 0.5


def _extract_direction(movement: str) -> str:
    """从运镜描述中提取核心方向关键词"""
    for d in ("push-in", "pull-out", "pull-back", "pan-left", "pan-right",
              "pan", "orbit", "tracking", "crane-up", "crane-down",
              "drone", "fixed", "handheld", "tilt-up", "tilt-down"):
        if d in movement:
            return d
    return movement.split()[0] if movement else "unknown"


TRANSITION_MAP = {
    "crossfade": "fade",
    "fade_to_black": "fadeblack",
    "fade_to_white": "fadewhite",
    "cut": None,
    "dissolve": "dissolve",
    "wipe_left": "wipeleft",
    "wipe_right": "wiperight",
    "slide_left": "slideleft",
}


def concat_with_transitions(
    video_files: list[str],
    transitions: list[tuple[str, float]],
    output_path: str,
):
    """使用 FFmpeg xfade 拼接视频片段并添加转场效果

    Args:
        transitions: [(type, duration), ...] — 由 infer_transitions 返回
    """

    if len(video_files) == 0:
        raise ValueError("没有视频文件")

    if len(video_files) == 1:
        shutil.copy2(video_files[0], output_path)
        return

    # 获取每个视频的时长
    durations = [get_video_duration(f) for f in video_files]

    # 提取类型和时长（按边界数 len(video_files) - 1 对齐，不足时回退默认转场）
    boundary_count = len(video_files) - 1
    t_types = [
        transitions[i][0] if i < len(transitions) else "crossfade"
        for i in range(boundary_count)
    ]
    t_durs = [
        transitions[i][1] if i < len(transitions) else 0.5
        for i in range(boundary_count)
    ]

    # 检查是否全是硬切
    all_cuts = all(
        TRANSITION_MAP.get(_normalize_transition_type(t_types[i]), "fade") is None
        for i in range(len(video_files) - 1)
    )
    if all_cuts:
        concat_simple(video_files, output_path)
        return

    # Build one ordered graph. A cut is concat (zero overlap); a visual
    # transition is xfade/acrossfade (real overlap). Mixing both is valid.
    source_parts = []
    for index in range(len(video_files)):
        source_parts.extend([
            f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS[vsrc{index}]",
            (
                f"[{index}:a]aresample=48000,aformat=sample_fmts=fltp:"
                "sample_rates=48000:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[asrc{index}]"
            ),
        ])

    v_parts = []
    a_parts = []
    current_duration = durations[0]
    v_prev = "[vsrc0]"
    a_prev = "[asrc0]"

    for i in range(len(video_files) - 1):
        transition_type = _normalize_transition_type(t_types[i])
        transition_duration = float(t_durs[i])
        xfade_name = TRANSITION_MAP.get(transition_type, "fade")
        is_cut = xfade_name is None or transition_duration <= 0

        v_next = f"[vsrc{i+1}]"
        a_next = f"[asrc{i+1}]"
        # 最后一次输出用 [vout]/[aout]
        is_last = i == len(video_files) - 2
        v_out = "[vout]" if is_last else f"[v{i}]"
        a_out = "[aout]" if is_last else f"[a{i}]"

        if is_cut:
            v_parts.append(f"{v_prev}{v_next}concat=n=2:v=1:a=0{v_out}")
            a_parts.append(f"{a_prev}{a_next}concat=n=2:v=0:a=1{a_out}")
            current_duration += durations[i + 1]
        else:
            transition_duration = min(
                transition_duration,
                max(0.05, current_duration - 0.05),
                max(0.05, durations[i + 1] - 0.05),
            )
            offset = current_duration - transition_duration
            v_parts.append(
                f"{v_prev}{v_next}xfade=transition={xfade_name}"
                f":duration={transition_duration}:offset={offset:.3f}{v_out}"
            )
            a_parts.append(
                f"{a_prev}{a_next}acrossfade=d={transition_duration}{a_out}"
            )
            current_duration += durations[i + 1] - transition_duration

        v_prev = v_out
        a_prev = a_out

    filter_complex = ";".join(source_parts + v_parts + a_parts)

    # 构建命令
    cmd = ["ffmpeg", "-y"]
    for f in video_files:
        cmd += ["-i", f]
    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


def concat_simple(video_files: list[str], output_path: str):
    """拼接无转场片段，并在时间基不兼容时重建时间戳。"""
    if not video_files:
        raise ValueError("没有视频文件")
    if len(video_files) == 1:
        shutil.copy2(video_files[0], output_path)
        return

    if _stream_copy_compatible(video_files):
        parent = Path(output_path).parent
        parent.mkdir(parents=True, exist_ok=True)
        fd, list_file = tempfile.mkstemp(dir=str(parent), prefix=".concat_", suffix=".txt")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for video_file in video_files:
                    abs_path = os.path.abspath(video_file)
                    if "\n" in abs_path or "\r" in abs_path:
                        raise ValueError(f"视频路径包含非法换行符: {video_file!r}")
                    escaped = abs_path.replace("'", r"'\''")
                    f.write(f"file '{escaped}'\n")
            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                    "-i", list_file,
                    "-c", "copy",
                    "-movflags", "+faststart",
                    output_path,
                ],
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT,
            )
            if result.returncode == 0:
                return
        finally:
            Path(list_file).unlink(missing_ok=True)

    cmd = ["ffmpeg", "-y"]
    for video_file in video_files:
        cmd += ["-i", video_file]

    filters = []
    concat_inputs = []
    for index in range(len(video_files)):
        filters.extend([
            (
                f"[{index}:v]settb=AVTB,setpts=PTS-STARTPTS,"
                f"fps={config.DEFAULT_FPS},setsar=1,format=yuv420p[v{index}]"
            ),
            (
                f"[{index}:a]aresample=48000,"
                "aformat=sample_fmts=fltp:sample_rates=48000:"
                f"channel_layouts=stereo,asetpts=PTS-STARTPTS[a{index}]"
            ),
        ])
        concat_inputs.append(f"[v{index}][a{index}]")
    filters.append(
        "".join(concat_inputs)
        + f"concat=n={len(video_files)}:v=1:a=1[vout][aout]"
    )

    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


def _stream_copy_compatible(video_files: list[str]) -> bool:
    """Only copy streams when concat demuxer can preserve their timestamps."""
    signatures = []
    for video_file in video_files:
        streams = get_video_info(video_file).get("streams", [])
        video = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if not video or not audio:
            return False
        signatures.append((
            video.get("codec_name"),
            video.get("profile"),
            video.get("pix_fmt"),
            video.get("width"),
            video.get("height"),
            video.get("time_base"),
            video.get("r_frame_rate"),
            audio.get("codec_name"),
            audio.get("sample_rate"),
            audio.get("channels"),
            audio.get("channel_layout"),
            audio.get("time_base"),
        ))
    return all(signature == signatures[0] for signature in signatures[1:])


# ─── 帧提取工具 ───

def extract_middle_frame(video_path: str, output_path: str):
    """从视频中间位置提取一帧 (用于片头背景等)"""
    dur = get_video_duration(video_path)
    ts = dur / 2
    cmd = [
        "ffmpeg", "-y", "-ss", f"{ts:.2f}",
        "-i", video_path, "-frames:v", "1",
        "-q:v", "2", output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


# ─── 调色 ───

def _escape_filter_path(path: str) -> str:
    r"""转义 FFmpeg filter 中的路径特殊字符

    先转义反斜杠，再转义 : ; , = ' [ ] 与空格，避免二次破坏转义序列。
    """
    if "\n" in path or "\r" in path:
        raise ValueError(f"FFmpeg 滤镜路径包含非法换行符: {path!r}")
    for ch in ("\\", "'", ":", ";", ",", "=", "[", "]"):
        path = path.replace(ch, f"\\{ch}")
    path = path.replace(" ", "\\ ")
    return path


def _sanitize_ass_style_value(value: str) -> str:
    """移除 ASS force_style 键值中的分隔与注入字符。"""
    return "".join(ch for ch in str(value) if ch not in {"'", '"', ":", ";", ",", "[", "]", "\\", "\n", "\r"})


def _escape_drawtext_text(text: str) -> str:
    r"""安全转义 FFmpeg drawtext 的 text 参数，阻断滤镜注入与 %{...} 宏展开。"""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\\", "\\\\")
    cleaned = cleaned.replace("%", "%%")
    cleaned = cleaned.replace("'", "\\'")
    cleaned = cleaned.replace(":", "\\:")
    cleaned = cleaned.replace(";", "\\;")
    cleaned = cleaned.replace(",", "\\,")
    cleaned = cleaned.replace("[", "\\[").replace("]", "\\]")
    cleaned = cleaned.replace("\n", "\\n")
    return cleaned


def apply_lut(
    input_path: str,
    lut_path: str,
    output_path: str,
    intensity: float = 0.80,
):
    """应用 3D LUT 调色 (支持强度控制)"""
    safe_lut = _escape_filter_path(lut_path)
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-filter_complex",
        (
            f"[0:v]split[a][b];"
            f"[a]lut3d=file={safe_lut}[graded];"
            f"[b][graded]blend=all_mode=normal:all_opacity={intensity}[vout]"
        ),
        "-map", "[vout]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


def apply_visual_filters(
    input_path: str,
    output_path: str,
    lut_path: str | None = None,
    srt_path: str | None = None,
    lut_intensity: float = 0.80,
    font_name: str = "PingFang SC",
    font_size: int = 24,
):
    """合并 LUT 调色 + 字幕烧录为单次编码, 减少画质损失

    单次编码 vs 分两步:
    - 分两步: concat → LUT(CRF18) → subtitle(CRF18) = 2 次编码
    - 合并后: concat → LUT+subtitle(CRF18) = 1 次编码
    """
    vf_parts = []

    # LUT 调色 (如果有)
    if lut_path and Path(lut_path).exists():
        safe_lut = _escape_filter_path(lut_path)
        # split → lut3d → blend 实现可控强度
        vf_parts.append(
            f"split[_a][_b];"
            f"[_a]lut3d=file={safe_lut}[_graded];"
            f"[_b][_graded]blend=all_mode=normal:all_opacity={lut_intensity}"
        )

    # 字幕烧录 (如果有)
    if srt_path and Path(srt_path).exists() and Path(srt_path).stat().st_size > 10:
        safe_srt = _escape_filter_path(srt_path)
        safe_font = _sanitize_ass_style_value(font_name)
        force_style = (
            f"FontName={safe_font},"
            f"FontSize={int(font_size)},"
            f"PrimaryColour=&H00FFFFFF,"
            f"OutlineColour=&H00000000,"
            f"BackColour=&H80000000,"
            f"BorderStyle=4,"
            f"Outline=1,Shadow=0,"
            f"Alignment=2,MarginV=30"
        )
        vf_parts.append(f"subtitles=filename={safe_srt}:force_style='{force_style}'")

    if not vf_parts:
        # 无滤镜需要应用, 直接复制
        shutil.copy2(input_path, output_path)
        return

    # 构建 filter: 如果只有一个滤镜直接用 -vf, 多个用 -filter_complex
    if len(vf_parts) == 1 and "split" not in vf_parts[0]:
        # 简单滤镜 (仅字幕)
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-vf", vf_parts[0],
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            output_path,
        ]
    else:
        # 复杂滤镜 (LUT 或 LUT+字幕)
        if len(vf_parts) == 1:
            # 仅 LUT
            filter_complex = f"[0:v]{vf_parts[0]}[vout]"
        else:
            # LUT + 字幕: LUT 输出 → 字幕滤镜
            filter_complex = f"[0:v]{vf_parts[0]}[_lut];[_lut]{vf_parts[1]}[vout]"

        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            output_path,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT)
    if result.returncode != 0:
        print(f"  ⚠ 合并视觉滤镜失败, 回退分步处理: {result.stderr[-200:]}")
        # 回退: 分步处理
        intermediate = input_path
        lut_temp_path: Path | None = None
        try:
            if lut_path and Path(lut_path).exists():
                fd, lut_out = tempfile.mkstemp(
                    dir=str(Path(output_path).parent),
                    prefix="._lut_temp_",
                    suffix=".mp4",
                )
                os.close(fd)
                lut_temp_path = Path(lut_out)
                apply_lut(input_path, lut_path, lut_out, lut_intensity)
                intermediate = lut_out
            if srt_path and Path(srt_path).exists() and Path(srt_path).stat().st_size > 10:
                burn_subtitles(intermediate, srt_path, output_path, font_name, font_size)
            elif intermediate != output_path:
                shutil.copy2(intermediate, output_path)
        finally:
            if lut_temp_path is not None:
                lut_temp_path.unlink(missing_ok=True)


# ─── 音频混合 ───

def add_background_music(
    video_path: str,
    music_path: str,
    output_path: str,
    music_volume: float = 0.35,
    fade_in: float = 2.0,
    fade_out: float = 3.0,
):
    """为视频添加背景音乐 (音量调节 + 淡入淡出)"""
    video_duration = get_video_duration(video_path)
    has_audio = has_audio_track(video_path)
    eff_fade_in = max(0.0, min(fade_in, video_duration / 2.0))
    eff_fade_out = max(0.0, min(fade_out, video_duration / 2.0))
    fade_out_start = max(0.0, video_duration - eff_fade_out)

    if has_audio:
        # 视频已有音频 (Seedance 原生) → 混音
        filter_complex = (
            f"[1:a]atrim=0:{video_duration},"
            f"afade=t=in:st=0:d={eff_fade_in},"
            f"afade=t=out:st={fade_out_start}:d={eff_fade_out},"
            f"volume={music_volume}[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=3[aout]"
        )
    else:
        # 视频无音频 → 直接加音乐
        filter_complex = (
            f"[1:a]atrim=0:{video_duration},"
            f"afade=t=in:st=0:d={eff_fade_in},"
            f"afade=t=out:st={fade_out_start}:d={eff_fade_out},"
            f"volume={music_volume}[aout]"
        )

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", music_path,
        "-filter_complex", filter_complex,
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


def mix_voiceover_with_ducking(
    video_path: str,
    voiceover_segments: list[dict],
    output_path: str,
    vo_volume: float = 1.0,
    ducking_ratio: float = 4.0,
):
    """将口播语音混入视频，带 ducking（人声出现时自动压低背景）

    voiceover_segments: [{"audio_path": str, "start_time": float, "duration": float}, ...]
    ducking_ratio: 侧链压缩比，越大 BGM 压得越狠 (推荐 3-6)
    """
    if not voiceover_segments:
        # 无口播，直接复制
        shutil.copy2(video_path, output_path)
        return

    video_duration = get_video_duration(video_path)
    video_has_audio = has_audio_track(video_path)

    # 策略: 先把所有口播片段用 adelay+amix 合并成一条完整的口播轨,
    # 再用 sidechaincompress 让口播轨控制背景音量 (ducking)。
    #
    # 输入流:
    #   0 = 视频 (含 BGM + 原生音频)
    #   1..N = 各口播音频

    cmd = ["ffmpeg", "-y", "-i", video_path]
    for seg in voiceover_segments:
        cmd += ["-i", seg["audio_path"]]

    n = len(voiceover_segments)

    # 构建 filter_complex
    parts = []

    # 1. 每段口播做延迟定位 + 音量
    for i, seg in enumerate(voiceover_segments):
        delay_ms = max(0, int(seg["start_time"] * 1000))
        parts.append(
            f"[{i+1}:a]adelay={delay_ms}|{delay_ms},"
            f"apad=whole_dur={video_duration},"
            f"volume={vo_volume}[vo{i}]"
        )

    # 2. 所有口播混合成一条轨
    if n == 1:
        parts.append("[vo0]acopy[voall]")
    else:
        vo_inputs = "".join(f"[vo{i}]" for i in range(n))
        parts.append(
            f"{vo_inputs}amix=inputs={n}:duration=longest:normalize=0[voall]"
        )

    if video_has_audio:
        # 3. 用 sidechaincompress 做 ducking: 口播轨作为侧链输入,
        #    控制视频原始音频的压缩量。人声出现时背景被压低。
        parts.append(
            f"[0:a][voall]sidechaincompress="
            f"threshold=0.02:ratio={ducking_ratio}:attack=200:release=1000[bg_ducked]"
        )
        # 4. 把 ducked 背景 + 口播混在一起
        parts.append(
            "[bg_ducked][voall]amix=inputs=2:duration=first:normalize=0[aout]"
        )
    else:
        parts.append("[voall]acopy[aout]")

    filter_complex = ";".join(parts)

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        output_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)


# ─── 字幕 ───

def burn_subtitles(
    video_path: str,
    srt_path: str,
    output_path: str,
    font_name: str = "PingFang SC",
    font_size: int = 24,
):
    """硬字幕烧录（严格转义字幕路径与样式参数）"""
    safe_srt = _escape_filter_path(srt_path)
    safe_font = _sanitize_ass_style_value(font_name)
    force_style = (
        f"FontName={safe_font},"
        f"FontSize={int(font_size)},"
        f"PrimaryColour=&H00FFFFFF,"
        f"OutlineColour=&H00000000,"
        f"BackColour=&H80000000,"
        f"BorderStyle=4,"
        f"Outline=1,Shadow=0,"
        f"Alignment=2,MarginV=30"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-map", "0:v", "-map", "0:a?",
        "-vf", f"ass={safe_srt}" if srt_path.endswith('.ass') else
               f"subtitles=filename={safe_srt}:force_style='{force_style}'",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT)
    if result.returncode != 0:
        print(f"  ⚠ subtitles 滤镜失败, 尝试 drawtext 方案...")
        _burn_with_drawtext(video_path, srt_path, output_path, font_name, font_size)


def _burn_with_drawtext(video_path: str, srt_path: str, output_path: str,
                         font_name: str, font_size: int):
    """备选字幕方案: 解析 SRT 后用 drawtext 滤镜逐条渲染 (不依赖 libass)"""
    import pysrt

    try:
        subs = pysrt.open(srt_path, encoding='utf-8')
    except Exception:
        print("  ⚠ SRT 解析失败, 跳过字幕")
        shutil.copy2(video_path, output_path)
        return

    if not subs:
        shutil.copy2(video_path, output_path)
        return

    drawtext_filters = []
    for sub in subs:
        start = sub.start.ordinal / 1000.0
        end = sub.end.ordinal / 1000.0
        text = _escape_drawtext_text(sub.text)

        drawtext_filters.append(
            f"drawtext=text='{text}'"
            f":fontsize={int(font_size)}:fontcolor=white:borderw=2:bordercolor=black"
            f":x=(w-text_w)/2:y=h-th-40"
            f":enable='between(t,{start:.2f},{end:.2f})'"
        )

    if not drawtext_filters:
        shutil.copy2(video_path, output_path)
        return

    vf = ",".join(drawtext_filters)

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT)
    if result.returncode != 0:
        print("  ⚠ drawtext 也失败, 跳过字幕")
        shutil.copy2(video_path, output_path)


# ─── 片头片尾 ───

_TITLE_FONT_FAMILIES = (
    "Heiti SC",
    "Hiragino Sans GB",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
)
_TITLE_FONT_PATHS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msyh.ttc",
)


def _resolve_title_font(text: str) -> str:
    codepoints = " ".join(
        f"{ord(char):x}" for char in dict.fromkeys(text) if not char.isspace()
    )
    if codepoints and shutil.which("fc-match"):
        for family in _TITLE_FONT_FAMILIES:
            result = subprocess.run(
                ["fc-match", "-f", "%{file}\n", f"{family}:charset={codepoints}"],
                capture_output=True,
                text=True,
                timeout=_FFPROBE_TIMEOUT,
            )
            font_path = result.stdout.splitlines()[0].strip() if result.stdout else ""
            if result.returncode == 0 and font_path and Path(font_path).is_file():
                return font_path
    for font_path in _TITLE_FONT_PATHS:
        if Path(font_path).is_file():
            return font_path
    raise RuntimeError("未找到覆盖片头文字的可用字体；已停止，避免输出缺字或纯黑片头")

def generate_title_card(
    title: str,
    subtitle: str = "",
    output_path: str = "output/title.mp4",
    duration: float = 3.0,
    resolution: str = "1920:1080",
    **_kwargs,
):
    """生成片头黑底白字定版 (支持中文)

    片头也输出静音 AAC 轨。否则它与后续正片拼接时，concat demuxer
    会按第一段流结构输出，导致整条成片音频被丢弃。
    """
    font_file = _escape_filter_path(_resolve_title_font(title + subtitle))
    size = resolution.replace(":", "x")

    safe_title = _escape_drawtext_text(title)
    safe_subtitle = _escape_drawtext_text(subtitle) if subtitle else ""

    filter_parts = [
        f"color=c=black:s={size}:d={duration}[bg]",
        (
            f"[bg]drawtext=fontfile={font_file}"
            f":text='{safe_title}'"
            f":fontsize=64:fontcolor=white"
            f":x=(w-text_w)/2:y=(h-text_h)/2-30"
            f":alpha='if(lt(t,1),t,1)'[t1]"
        ),
    ]

    if safe_subtitle:
        filter_parts.append(
            f"[t1]drawtext=fontfile={font_file}"
            f":text='{safe_subtitle}'"
            f":fontsize=32:fontcolor=white@0.7"
            f":x=(w-text_w)/2:y=(h/2)+40"
            f":alpha='if(lt(t,1.5),t/1.5,1)'[vout]"
        )
    else:
        filter_parts.append("[t1]copy[vout]")

    filter_parts.append(
        f"anullsrc=channel_layout=stereo:sample_rate=48000,"
        f"atrim=0:{duration}[aout]"
    )

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-t", str(duration),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-movflags", "+faststart",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT)
    if result.returncode != 0:
        raise RuntimeError(f"片头生成失败: {result.stderr[-500:]}")


# ─── 多平台导出 ───

PLATFORM_SPECS = {
    "youtube": {
        "resolution": config.SEEDANCE_OUTPUT_DIMENSIONS["480p"]["16:9"],
        "ratio": "16:9",
    },
    "tiktok": {
        "resolution": config.SEEDANCE_OUTPUT_DIMENSIONS["480p"]["9:16"],
        "ratio": "9:16",
    },
    "bilibili": {
        "resolution": config.SEEDANCE_OUTPUT_DIMENSIONS["480p"]["16:9"],
        "ratio": "16:9",
    },
    "instagram_reels": {
        "resolution": config.SEEDANCE_OUTPUT_DIMENSIONS["480p"]["9:16"],
        "ratio": "9:16",
    },
    "instagram_feed": {
        "resolution": config.SEEDANCE_OUTPUT_DIMENSIONS["480p"]["1:1"],
        "ratio": "1:1",
    },
}


def validate_publish_ready(
    filepath: str,
    *,
    platform: str | None = None,
    expected_duration: float | None = None,
    duration_tolerance: float = 1.0,
    require_audio: bool = True,
    min_duration: float = 1.0,
) -> dict:
    """校验导出文件是否达到可发布的基础技术门槛。

    这不是审美/内容审核，而是 CI 级 guardrail: 文件可读、有视频流、
    有音频流、时长合理、平台尺寸正确、像素格式/像素比例适合主流平台。
    校验失败会抛 RuntimeError，避免坏文件继续流到人工发布环节。
    """
    path = Path(filepath)
    issues: list[str] = []

    if not path.exists():
        raise RuntimeError(f"发布校验失败: 文件不存在: {filepath}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"发布校验失败: 文件为空: {filepath}")

    try:
        info = get_video_info(filepath)
    except Exception as exc:
        raise RuntimeError(f"发布校验失败: ffprobe 无法读取 {filepath}: {exc}") from exc

    streams = info.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not video_streams:
        issues.append("缺少视频流")
    if require_audio and not audio_streams:
        issues.append("缺少音频流")

    duration = float(info.get("format", {}).get("duration") or 0.0)
    if not math.isfinite(duration) or duration < min_duration:
        issues.append(f"时长过短: {duration:.2f}s < {min_duration:.2f}s")
    if expected_duration is not None:
        delta = abs(duration - expected_duration)
        if delta > duration_tolerance:
            issues.append(
                f"时长偏差过大: 实际 {duration:.2f}s, 预期 {expected_duration:.2f}s, "
                f"偏差 {delta:.2f}s"
            )

    report = {
        "path": filepath,
        "duration": duration,
        "has_audio": bool(audio_streams),
        "video_codec": None,
        "audio_codec": audio_streams[0].get("codec_name") if audio_streams else None,
        "width": None,
        "height": None,
        "pix_fmt": None,
        "sample_aspect_ratio": None,
    }

    if video_streams:
        video = video_streams[0]
        width = int(video.get("width") or 0)
        height = int(video.get("height") or 0)
        pix_fmt = video.get("pix_fmt")
        sar = video.get("sample_aspect_ratio")
        picture_duration = float(video.get("duration") or 0)
        if expected_duration is not None and (
            not math.isfinite(picture_duration) or abs(picture_duration - expected_duration) > duration_tolerance
        ):
            issues.append(f"视频轨时长偏差：实际 {picture_duration:.3f}s，预期 {expected_duration:.3f}s")

        report.update({
            "video_codec": video.get("codec_name"),
            "video_duration": picture_duration,
            "width": width,
            "height": height,
            "pix_fmt": pix_fmt,
            "sample_aspect_ratio": sar,
        })

        if video.get("codec_name") != "h264":
            issues.append(f"视频编码不是 h264: {video.get('codec_name')}")
        if pix_fmt != "yuv420p":
            issues.append(f"像素格式不是 yuv420p: {pix_fmt}")
        if sar not in (None, "1:1"):
            issues.append(f"像素比例不是 1:1: {sar}")

        if platform:
            spec = PLATFORM_SPECS.get(platform)
            if not spec:
                issues.append(f"未知平台: {platform}")
            else:
                expected_width, expected_height = _parse_resolution(spec["resolution"])
                if (width, height) != (expected_width, expected_height):
                    issues.append(
                        f"{platform} 尺寸不匹配: 实际 {width}x{height}, "
                        f"预期 {expected_width}x{expected_height}"
                    )

    if audio_streams and audio_streams[0].get("codec_name") != "aac":
        issues.append(f"音频编码不是 aac: {audio_streams[0].get('codec_name')}")

    if issues:
        joined = "; ".join(issues)
        raise RuntimeError(f"发布校验失败 ({filepath}): {joined}")

    return report


def _parse_resolution(resolution: str) -> tuple[int, int]:
    width, height = resolution.split(":")
    return int(width), int(height)


def export_for_platform(
    source: str,
    platform: str,
    output_path: str,
    crop: str = "fit",
):
    """导出指定平台规格的视频"""
    if platform not in PLATFORM_SPECS:
        raise ValueError(f"不支持的导出平台: {platform}")
    spec = PLATFORM_SPECS[platform]
    res = spec["resolution"]

    if crop == "center":
        vf = f"scale={res}:force_original_aspect_ratio=increase,crop={res},setsar=1"
    else:
        vf = (
            f"scale={res}:force_original_aspect_ratio=decrease,"
            f"pad={res}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
        )

    if has_audio_track(source):
        cmd = [
            "ffmpeg", "-y", "-i", source,
            "-vf", vf,
            "-map", "0:v:0", "-map", "0:a",
            "-c:v", "libx264", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            output_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", source,
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-vf", vf,
            "-map", "0:v:0", "-map", "1:a",
            "-c:v", "libx264", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            output_path,
        ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=_FFMPEG_TIMEOUT)
