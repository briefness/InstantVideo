"""在本地执行冻结剪辑，并按实际输入与输出指纹复用已完成的步骤。"""
from dataclasses import asdict
from pathlib import Path

import config
from pipeline.delivery import _artifact, _matches, _path
from pipeline.local_edit import EditSteps
from tools import ffmpeg_ops
from tools.tts import TTSSegment
from tools.voiceover_state import VoiceoverStateError


async def voice_segments(workspace, storyboard, synthesize):
    saved = (workspace.manifest.edit_progress or {}).get('voiceover')
    if saved is not None:
        if any(not _matches(_path(workspace, row['audio_path']), row['artifact']) for row in saved):
            raise VoiceoverStateError('已确认的口播文件缺失或变化，请恢复原音频后继续')
        return [TTSSegment(shot_id=row['shot_id'], text=row['text'], duration=row['duration'],
                           audio_path=str(_path(workspace, row['audio_path']))) for row in saved]
    segments = await synthesize(storyboard, str(workspace.path))
    rows = []
    for segment in segments:
        path = Path(segment.audio_path).resolve()
        relative = str(path.relative_to(workspace.path))
        rows.append({**asdict(segment), 'audio_path': relative, 'artifact': _artifact(_path(workspace, relative))})
    workspace.record_edit_step('voiceover', rows)
    return segments


async def render_edit(pipeline, edit, synthesize):
    workspace = pipeline.run_workspace
    steps = EditSteps(workspace)
    storyboard = edit['storyboard']
    resolution = config.SEEDANCE_OUTPUT_DIMENSIONS[pipeline.resolution][pipeline.aspect_ratio]
    files, artifacts, durations = [], [], {}
    for shot, clip in zip(storyboard['shots'], edit['clips'], strict=True):
        sid = shot['shot_id']
        def normalize(dest):
            source = _path(workspace, clip['path'])
            if not _matches(source, clip['artifact']):
                raise ValueError(f'镜头 {sid} 的已验收素材缺失或变化，已停止本地剪辑')
            ffmpeg_ops.normalize_video(str(source), dest, resolution=resolution, duration=shot['duration'])
        path, artifact = steps.media(f'normalized/shot_{sid:03d}.mp4',
            [clip['artifact'], resolution, shot['duration']], normalize)
        files.append(path)
        artifacts.append(artifact)
        durations[sid] = ffmpeg_ops.get_video_duration(path)
    transitions = [tuple(t) for t in edit['transitions']]
    audio, identity = steps.media('concat.mp4', [artifacts, transitions],
        lambda dest: ffmpeg_ops.concat_with_transitions(files, transitions, dest))
    music = pipeline.music_path or pipeline._auto_select_music(storyboard)
    if music and Path(music).is_file():
        audio, identity = steps.media('with_audio.mp4', [identity, _artifact(Path(music).resolve())],
            lambda dest: ffmpeg_ops.add_background_music(audio, str(music), dest))

    segments = await voice_segments(workspace, storyboard, synthesize)
    pipeline._shot_media_durations = durations
    pipeline._transitions = transitions
    if segments:
        starts = pipeline._calc_shot_start_times(storyboard, transitions, durations)
        mix = [{'audio_path': s.audio_path, 'start_time': starts[s.shot_id] + .5,
                'duration': s.duration} for s in segments]
        audio, identity = steps.media('with_voiceover.mp4', [identity, workspace.manifest.edit_progress['voiceover'], starts],
            lambda dest: ffmpeg_ops.mix_voiceover_with_ducking(audio, mix, dest))
    srt = _path(workspace, 'subtitles.srt')
    pipeline._generate_srt(storyboard, str(srt), vo_segments=segments)
    mood = storyboard.get('mood', 'cinematic').lower()
    lut = config.LUTS_DIR / next((v for k, v in config.MOOD_LUT_MAP.items() if k in mood),
                                  'IWLTBAP Coronado - Standard.cube')
    def render_visual(dest):
        ffmpeg_ops.apply_visual_filters(audio, dest, lut_path=str(lut) if lut.is_file() else None, srt_path=str(srt))
        ffmpeg_ops.validate_publish_ready(dest, expected_duration=edit['duration'], duration_tolerance=.15)

    _, artifact = steps.media('visual_final.mp4',
        [identity, _artifact(lut) if lut.is_file() else None, _artifact(srt) if srt.stat().st_size else None],
        render_visual)
    return {'artifact': artifact, 'durations': durations}
