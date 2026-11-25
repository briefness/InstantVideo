"""Local successor motion control. Measurements stay in the previous camera's frame."""
import hashlib
import json
import math

import numpy as np

from pipeline.motion_tracking import measure_tail


VERSION = 'observed-motion-match-v1'
# Parent before child. Render only measured landmarks; unsupported joints stay absent.
BONES = [('root', 'neck'), ('neck', 'head'), ('neck', 'ls'), ('ls', 'le'), ('le', 'lw'),
         ('neck', 'rs'), ('rs', 're'), ('re', 'rw'), ('root', 'lh'), ('lh', 'lk'),
         ('lk', 'lf'), ('root', 'rh'), ('rh', 'rk'), ('rk', 'rf')]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def rhythm(shot):
    beats = []
    for beat in shot['action_beats']:
        start, end = beat['start_seconds'], beat['end_seconds']
        effect = beat.get('effect_at_seconds')
        if not 0 <= start < end <= shot['duration'] or effect is not None and not start <= effect <= end:
            raise ValueError('动作匹配节拍超出已编译的分镜时间')
        activity = beat.get('activity', 'performance')
        beats.append({'start': start, 'end': end, 'effect': effect, 'activity': activity,
                      'linked': bool(beat.get('flow_from_previous')), 'phase': beat.get('phase')})
    if not beats:
        raise ValueError('动作匹配缺少已编译的节拍')
    attacks = [beat['effect']-beat['start'] for beat in beats if beat['effect'] is not None]
    return {'duration': shot['duration'], 'beats': beats,
            'typical_attack': float(np.median(attacks)) if attacks else None,
            'tempo': (shot.get('production_slot', {}).get('motion_timing') or {}).get('performer_tempo'),
            'axis': (shot.get('camera') or {}).get('axis_change'),
            'boundary': shot.get('continuity_from_previous')}


def plan_match(path, source, shot, *, cut, cached=None, original_sha=None, observation_seconds=None):
    if not math.isfinite(cut) or not 0 <= source['end_seconds'] <= cut + .001 or cut <= 0:
        raise ValueError('原片观察与剪辑终点不一致')
    timing = rhythm(shot)
    inputs = {'presentation': source['video_sha256'], 'observation': source['end_seconds'], 'end': cut,
              'source_observation_seconds': observation_seconds,
              'original': original_sha or source['video_sha256'], 'rhythm': timing}
    # Keep previously submitted guide bytes reproducible. New guides bind the
    # successor's performance to time independently of the preceding footage.
    if cached is None or 'events' in cached:
        events = [{key: beat[key] for key in ('actor', 'action', 'target', 'response_kind',
                                              'reaction_at_seconds') if beat.get(key) is not None}
                  for beat in shot['action_beats']]
        if all(row.get('action') for row in events):
            inputs['events'] = events
    key = digest(inputs)
    if cached is not None:
        if (cached.get('version') != VERSION or cached.get('input_hash') != key
                or cached.get('events') != inputs.get('events')):
            raise ValueError('动作匹配记录与原片、剪辑点或当前节拍不符')
        return cached
    measured = measure_tail(path, inputs['end'])
    first = timing['beats'][0]
    # The first authored emphasis bounds the inertial handoff. A quiet opening
    # absorbs incoming momentum earlier; no new contact or action is invented.
    span = (first['effect'] if first['effect'] is not None else first['end']) - first['start']
    quiet = first['activity'] == 'hold' or first['phase'] == 'aftermath'
    tau = min(.22, max(.06, span / (5 if quiet else 3)))
    # The tangent at the cut comes entirely from footage. The authored first
    # beat determines how much of that incoming velocity survives the entry.
    carry = 0. if quiet else {'fast': .72, 'deliberate': .18}.get(timing['tempo'], .4)
    reframe = timing['boundary'] == 'intentional_cut' and timing['axis'] != 'hold'
    return {'version': VERSION, 'input_hash': key, 'source_sha256': inputs['original'],
            'view_basis': 'subject_relative' if reframe else 'prior_camera',
            'cut_seconds': cut, 'source_observation_seconds': observation_seconds,
            'measurement': measured, 'rhythm': timing,
            **({'events': inputs['events']} if 'events' in inputs else {}),
            'carry_fraction': carry, 'decay_seconds': round(tau, 4),
            'entry_seconds': min(first['end'], round(3*tau, 4))}


def match_edit(path, source, previous, shot, tail, *, cached=None):
    from pipeline.media_selection import resolve_media_window
    from pipeline.provider_materials import view_execution_capability
    from tools.ffmpeg_ops import get_video_info

    window = resolve_media_window(previous, path)
    if window:
        cut = window['end_seconds']
    else:
        streams = get_video_info(str(path))['streams']
        cut = float(next(s['duration'] for s in streams if s.get('codec_type') == 'video'))
    capability = view_execution_capability(str(tail)) if tail else {}
    return plan_match(path, source, shot, cut=cut, cached=cached,
                      original_sha=capability.get('source_sha256'), observation_seconds=capability.get('timestamp'))


def projected_points(track, seconds, match):
    """A short inertial entry, with fixed projected bone length in square pixels."""
    aspect = match['measurement']['aspect']
    scale = np.array([aspect, 1.])
    pos = {k: np.asarray(p)*scale for k, p in track['points'].items()}
    vel = {k: np.asarray(v)*scale for k, v in track['velocity'].items()}
    tau = match['decay_seconds']
    carry = match['carry_fraction']
    dt = carry * seconds - (1-carry) * tau * math.expm1(-seconds/tau)
    projected = {k: p + vel.get(k, np.zeros(2))*dt for k, p in pos.items()}
    for parent, child in BONES if track['kind'] == 'body' else ():
        if parent not in pos or child not in pos:
            continue
        bone = pos[child]-pos[parent]
        relative = vel[child]-vel[parent] if parent in vel and child in vel else np.zeros(2)
        length2 = np.dot(bone, bone)
        angle = ((bone[0]*relative[1]-bone[1]*relative[0])/length2)*dt if length2 > .00001 else 0.
        c, s = math.cos(angle), math.sin(angle)
        projected[child] = projected[parent] + np.array([c*bone[0]-s*bone[1], s*bone[0]+c*bone[1]])
    return {k: v/scale for k,v in projected.items()}


def energy_at(timing, t):
    """Normalized staging guide, not an observed force or playback speed."""
    energy = 0.
    beats = timing['beats']
    for index,beat in enumerate(beats):
        if not beat['start'] <= t <= beat['end']:
            continue
        span = beat['end']-beat['start']
        peak = beat['effect']
        if peak is None:
            peak = beat['start'] + span*.5
        weight = .95 if beat['effect'] is not None else (.2 if beat['activity']=='hold' else .55)
        if beat['effect'] is not None and timing['typical_attack']:
            weight *= min(1.05,max(.65,(timing['typical_attack']/max(.04,peak-beat['start']))**.5))
        width = (peak-beat['start'] if t < peak else beat['end']-peak)
        phase = min(1., abs(t-peak)/max(.001,width))
        pulse = .5+.5*math.cos(math.pi*phase)
        # Faster performance gathers and releases around the same authored
        # event time. Neither event duration nor video playback rate changes.
        pulse **= {'fast':1.8,'deliberate':.7}.get(timing['tempo'],1.)
        # Keep a common nonzero trough across authored handoffs. Separate
        # actions and deliberate holds may still come to rest.
        seam = index if t < peak else index+1
        linked = (0 < seam < len(beats) and beats[seam]['linked']
                  and abs(beats[seam]['start']-beats[seam-1]['end'])<.001
                  and 'hold' not in (beats[seam]['activity'],beats[seam-1]['activity']))
        floor = .18 if linked else 0.
        energy = max(energy, floor+(weight-floor)*pulse)
    return energy


def match_instruction(match):
    measurement = match['measurement']
    if not measurement['tracks']:
        return '末段缺少可可靠分离的主体速度，沿用已观察状态和本镜已有节拍。'
    vectors = []
    for track in measurement['tracks']:
        if 'root' in track['velocity']:
            anchor,velocity = track['points']['root'],track['velocity']['root']
        else:
            anchor = np.median(list(track['points'].values()),axis=0)
            velocity = np.median(list(track['velocity'].values()),axis=0)
        vectors.append(f"({anchor[0]:.2f},{anchor[1]:.2f})→({velocity[0]:+.2f},{velocity[1]:+.2f})")
    return ("前镜坐标(右、下)，锚点→来速(画幅/秒) "+' '.join(vectors)
            + f"。约{match['entry_seconds']:g}秒内接入本镜首拍，按当前机位重新构图。"
            + ('重新建立轴线，示意图仅传递相对姿态和节奏。' if match['view_basis']=='subject_relative' else ''))
