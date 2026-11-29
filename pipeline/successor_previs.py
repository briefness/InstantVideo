"""Compile successor blocking from the observed layout, authored beats and camera contract."""
import hashlib
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pipeline.camera_contract import compile_camera
from pipeline.motion_matching import digest
from tools.blocking_animatic import encode
from tools.reference_video_url import validate_public_video_url


LEGACY_CHANNELS = ('travel','gesture','settle','reaction')
PATH_CHANNELS = (*LEGACY_CHANNELS,'via','counter','partner','phrasing')
CHANNELS = (*PATH_CHANNELS,'actor_pose','response_pose')
LEGACY_VERSION = 'successor-blocking-v1'
PERFORMANCE_VERSION = 'successor-blocking-v2'
VERSION = 'successor-blocking-v3'
INSTRUCTION = (' For motion_keys, stage each existing beat in the coordinate system of the opening view, '
    'before camera motion. Two integer cells [right,down], each -4..4, about one eighth of a subject size per '
    'cell. travel is the actor root displacement by beat end; gesture and settle are the active endpoint '
    'offsets at the accent and end, relative to its pose at beat start. reaction is target root displacement '
    'after the accent. Use zeros for stillness or unsupported motion. State carries into the next beat.')


PERFORMANCE_INSTRUCTION = (
    ' For each motion_keys beat use two integer cells per channel in [-4,4]. A cell is one eighth '
    'of subject size. For two located participants, positive horizontal means from actor toward '
    'target in the opening layout (same basis for all spatial channels); otherwise positive is screen right. '
    'Positive vertical is down. travel is root displacement. via is a deviation at accent, zero for '
    'straight travel. For a shared interaction its scale is at least one quarter of the visible gap '
    'between participant bounds, so a path can span that gap and continue. gesture and settle displace the leading hand or object tip '
    'at accent and end. counter moves the other hand simultaneously at accent; partner is the '
    'other participant’s own concurrent gesture, independent of its later root reaction. '
    'phrasing is not a position: its two cells bias arrival and recovery timing inside their own '
    'intervals (negative=move early, zero=balanced, positive=move late); preserve the event times. '
    'Carry the authored performer’s characteristic path, rhythm and overlap through the shot; '
    'use zero for stillness. Camera movement is projected separately.')


def keys_schema(count, *, legacy=False, path_only=False):
    vector = {'type':'array','items':{'type':'integer','enum':list(range(-4,5))},'minItems':2,'maxItems':2}
    channels = LEGACY_CHANNELS if legacy else PATH_CHANNELS if path_only else CHANNELS
    beat = {'type':'object','properties':dict.fromkeys(channels,vector),
            'required':list(channels),'additionalProperties':False}
    fields = {f'b{i+1}':beat for i in range(count)}
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}


def validate_keys(keys, count, *, legacy=False, path_only=False):
    if not isinstance(keys,dict) or set(keys)!={f'b{i+1}' for i in range(count)}:
        raise ValueError('预演关键帧必须逐拍对应冻结分镜')
    for row in keys.values():
        if not isinstance(row,dict) or set(row)!=set(LEGACY_CHANNELS if legacy else PATH_CHANNELS if path_only else CHANNELS):
            raise ValueError('动作关键帧缺少参与者或响应通道')
        for xy in row.values():
            if (not isinstance(xy,list) or len(xy)!=2
                    or any(type(v) is not int or abs(v)>4 for v in xy)):
                raise ValueError('动作关键帧必须使用有界二维位移')


def observed_bodies(shot, *, joint_motion=False):
    match = shot['motion_match']
    tracks = match['measurement']['tracks']
    bodies = {}
    layout = shot.get('blocking_origins') or shot['spatial_guidance']
    regions = {r['entity']:np.asarray(r['region']) for r in layout['items']}
    for name,region in regions.items():
        lo,hi = region.min(axis=0),region.max(axis=0)
        size = hi-lo
        root = (lo+hi)/2
        pose,kind,velocity = {},'object',[0.,0.]
        candidates = []
        for track in tracks:
            pt = track['points'].get('root')
            if pt is None or track['kind']!='body' or name not in shot.get('characters',[]):
                continue
            owners = [k for k,r in regions.items() if k in shot.get('characters',[])
                      and np.all(pt>=r.min(axis=0)) and np.all(pt<=r.max(axis=0))]
            if owners==[name]:
                candidates.append(track)
        if len(candidates)==1:
            track = candidates[0]
            root = np.asarray(track['points']['root'])
            pose = {k:(v-root).tolist() for k,v in track['points'].items()}
            kind,velocity = 'body',track['velocity'].get('root',[0.,0.])
        elif not candidates:
            samples = []
            for track in tracks:
                if track['kind'] != 'feature_group':
                    continue
                for key, point in track['points'].items():
                    owners = [entity for entity, poly in regions.items()
                              if np.all(point >= poly.min(axis=0)) and np.all(point <= poly.max(axis=0))]
                    if owners == [name] and key in track['velocity']:
                        samples.append(track['velocity'][key])
            if len(samples) >= 3:
                velocity = np.median(samples, axis=0).tolist()
        # Effector identity is a staging choice. Only draw measured joints.
        hand = next((k for k in ('rw','lw') if k in pose),None)
        bodies[name] = dict(root=root.tolist(),size=size.tolist(),pose=pose,kind=kind,
            velocity=velocity,unit=min(size)/8,effector=hand)
        if joint_motion and kind=='body':
            bodies[name]['joint_velocity'] = track['velocity']
    return bodies


def archived_keys(shot):
    """Coarse blocking for offline reconstruction of old records lacking authored pose keys."""
    bodies = observed_bodies(shot)
    keys = {}
    for i,beat in enumerate(shot['action_beats']):
        row = {k:[0,0] for k in CHANNELS}
        actor,target = (bodies.get(beat.get(k)) for k in ('actor','target'))
        if actor and target and beat.get('activity')!='hold':
            direction = np.array(target['root'])-actor['root']
            direction /= max(np.linalg.norm(direction),1e-8)
            direction[0] = abs(direction[0])  # participant-relative horizontal basis
            row['gesture'] = np.rint(3*direction).astype(int).tolist()
            if beat.get('response_kind')=='evasion':
                row['reaction'] = np.rint(2*direction).astype(int).tolist()
            if beat.get('interaction_geometry',{}).get('effect_motion')=='sweep':
                row['settle'] = [-row['gesture'][1],row['gesture'][0]]
        keys[f'b{i+1}'] = row
    return keys


def prepare_control(shot, keys, root, *, hosting=None, cached=None, cast=(), reference_images=(), scene_frame=None):
    match = shot['motion_match']
    beats = shot['action_beats']
    legacy = isinstance(keys,dict) and bool(keys) and all(
        isinstance(row,dict) and set(row)==set(LEGACY_CHANNELS) for row in keys.values())
    path_only = isinstance(keys,dict) and all(isinstance(row,dict) and set(row)==set(PATH_CHANNELS)
                                              for row in keys.values())
    validate_keys(keys,len(beats),legacy=legacy,path_only=path_only)
    version = LEGACY_VERSION if legacy else VERSION
    cached_score = cached.get('score') if isinstance(cached,dict) else None
    if not legacy and isinstance(cached_score,dict) and cached_score.get('version')==PERFORMANCE_VERSION:
        version = PERFORMANCE_VERSION
    observed_shot = shot
    if version==VERSION:
        nonhuman = {c['name'] for c in cast if c.get('mobility') not in ('bipedal','unspecified',None)}
        observed_shot = {**shot,'characters':[c for c in shot.get('characters',[]) if c not in nonhuman]}
    bodies = observed_bodies(observed_shot,joint_motion=not legacy)
    if version==VERSION:
        from pipeline.performance_rig import bind_rigs
        bind_rigs(shot,bodies,cast,reference_images)
    participants = {b.get(role) for b in beats for role in ('actor', 'target')} - {None, ''}
    if not participants.intersection(bodies):
        if hosting in ('quick_tunnel', 'object_storage'):
            raise ValueError('找不到能用于动态预演的已定位主体；双视频续拍未提交')
        return None  # Unlocated participants cannot furnish observed starting coordinates.
    _,camera = compile_camera(shot)
    source_view = (shot.get('reference_view') or {}).get('window') or {}
    score = dict(version=version,origin=match['source_sha256'],aspect=match['measurement']['aspect'],
                 duration=shot['duration'],camera=camera,bodies=bodies,beats=[],
                 unlocated=sorted(participants.difference(bodies)),
                 window=[source_view.get('left',0.),source_view.get('top',0.),source_view.get('scale',1.)],
                 entry_seconds=match['entry_seconds'])
    # Freeze the edit target and the actor-to-screen marks together. Unmarked
    # submitted scores retain the original transport and palette on recovery.
    if version==VERSION and (cached is None or isinstance(cached_score,dict) and cached_score.get('render_operation') in ('edit_previs','successor_timeline','modeled_successor')):
        score['render_operation'] = 'edit_previs'
        score['performer_marks'] = {name:i for i,name in enumerate(bodies)}
        if scene_frame is not None and (cached is None or 'scene_plate' in cached_score):
            from tools.scene_rehearsal import scene_plate
            score['scene_plate'] = scene_plate(scene_frame,shot['blocking_origins'],reference_images,match)
            score['render_operation'] = 'successor_timeline'
            if (cached_score or {}).get('render_operation')=='modeled_successor' or (cached is None and hosting):
                score['render_operation'] = 'modeled_successor'
    if not legacy and 'decay_seconds' in match and 'carry_fraction' in match:
        score['entry_profile'] = {key:match[key] for key in ('decay_seconds','carry_fraction')}
    if not .4 <= score['aspect'] <= 2.5 or not 2 <= score['duration'] <= 15:
        raise ValueError('动态预演画幅或时长超出 Fast 素材范围')
    rhythm_baseline = cached_score if cached is not None else ((shot.get('successor_previs') or {}).get('score') if isinstance(shot.get('successor_previs'), dict) else None)
    for i,b in enumerate(beats):
        start,end = b['start_seconds'],b['end_seconds']
        accent=b.get('effect_at_seconds')
        accent=(start+end)/2 if accent is None else accent
        react=b.get('reaction_at_seconds')
        react=end if react is None else react
        if not all(math.isfinite(t) for t in (start,end,accent,react)) or not 0<=start<=accent<=react<=end<=score['duration']:
            raise ValueError('动态预演与冻结节拍的时序不一致')
        row = keys[f'b{i+1}']
        actor,target = bodies.get(b['actor']),bodies.get(b.get('target'))
        if not legacy and actor and target and target['root'][0]<actor['root'][0]:
            row = {key:[x if key=='phrasing' else -x,y] for key,(x,y) in row.items()}
        event = dict(actor=b['actor'],target=b.get('target'),start=start,end=end,
                     accent=accent,react=react,keys=row)
        if not legacy:
            geometry = b.get('interaction_geometry') or {}
            event['share_frame'] = bool(geometry.get('must_share_frame') or geometry.get('line_of_action_visible'))
            if ('scene_plate' in score and (shot.get('production_slot') or {}).get('choreography')!='exact'
                    and geometry.get('interaction_mode')=='direct_contact' and event['share_frame']
                    and geometry.get('occlusion_policy')=='none' and actor and target
                    and actor.get('rig') and target.get('rig') and actor is not target):
                event['clear_contact'] = True
            if event['share_frame'] and actor and target:
                gap = (np.abs(np.subtract(actor['root'],target['root']))
                       -(np.asarray(actor['size'])+target['size'])/2)
                event['via_unit'] = np.maximum(actor['unit'],gap/4).tolist()
            event['linked'] = bool(b.get('flow_from_previous'))
            slot = shot.get('production_slot') or {}
            if (rhythm_baseline is not None and 'character_rhythm' not in rhythm_baseline
                    and slot.get('performance_team') and slot.get('choreography')!='exact'):
                quality = (shot.get('performer_qualities') or {}).get(b['actor'])
                if quality:
                    from pipeline.film_crew import QUALITIES
                    event['performance_bias'] = list(QUALITIES[quality])
        score['beats'].append(event)
    if not legacy and (rhythm_baseline is None or 'character_rhythm' in rhythm_baseline):
        from pipeline.film_crew import apply_character_rhythm
        apply_character_rhythm(score, shot)
    if version==VERSION and (shot.get('production_slot') or {}).get('choreography')!='exact':
        from pipeline.performance_rig import stage_shared_space
        stage_shared_space(score,beats)
    if (score.get('render_operation')=='modeled_successor' and
            (cached is None or 'cut_handoff' in cached_score)):
        from tools.cut_observation import capture_cut
        cut = capture_cut(scene_frame,shot['blocking_origins'],score)
        if cut:
            score['cut_observation'] = cut
        first = min(beat['start'] for beat in score['beats'])
        involved = {beat[role] for beat in score['beats'] if beat['start']==first
                    for role in ('actor','target')}
        score['cut_handoff'] = dict(source_sha256=shot['blocking_origins']['source_sha256'],
                                    subjects=sorted(involved.intersection(bodies)))
        # An observed interval can inform the cut without being a submitted video.
        # Freeze that distinction for new requests and reproduce older scores exactly.
        if cached is None or 'history_source' in cached_score['cut_handoff']:
            score['cut_handoff']['history_source'] = 'observation_only'
        # Disjoint visible bands nominate a question; perspective alone cannot
        # establish a difference of physical level. The reviewer sees both clips.
        regions = {item['entity']:np.asarray(item['region'])[:,1] for item in shot['blocking_origins']['items']}
        peers = {}
        for beat in score['beats']:
            actor,target = beat['actor'],beat['target']
            if beat['start']==first and actor in bodies and target in bodies:
                a,b = regions[actor],regions[target]
                if a.max()<b.min() or b.max()<a.min():
                    peers.setdefault(actor,target)
        if peers:
            score['cut_handoff']['level_references'] = peers
    folder = Path(root)/'successor_previs'
    folder.mkdir(parents=True,exist_ok=True)
    score_sha = digest(score)
    if cached is not None:
        if (not isinstance(cached, dict) or cached.get('score') != score
                or cached.get('score_sha256') != score_sha
                or not re.fullmatch('[a-f0-9]{64}', str(cached.get('sha256')))):
            raise ValueError('动态预演分镜或来源与已冻结记录不符')
        existing = folder/(cached['sha256']+'.mp4')
        if existing.is_symlink() or existing.exists():
            if existing.is_symlink() or hashlib.sha256(existing.read_bytes()).hexdigest()!=cached['sha256']:
                raise ValueError('已缓存预演文件与内容地址不符')
            return cached
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)/'reference.mp4'
        encode(score,staging)
        sha = hashlib.sha256(staging.read_bytes()).hexdigest()
        if cached is not None and sha != cached['sha256']:
            raise ValueError('重新编码的预演与已提交文件不同')
        name = sha+'.mp4'
        out = folder/name
        if out.exists() and (out.is_symlink() or hashlib.sha256(out.read_bytes()).hexdigest()!=sha):
            raise ValueError('已缓存预演文件与内容地址不符')
        os.replace(staging,out)
        control = dict(score=score,score_sha256=score_sha,sha256=sha)
        if hosting in ('quick_tunnel', 'object_storage'):
            control['transport'] = hosting
        elif hosting:
            directory,base = hosting
            url = base.rstrip('/')+'/'+name
            validate_public_video_url(url)
            # Only an explicitly configured static web root is published to.
            # Atomic link of a complete file, also across different volumes.
            with TemporaryDirectory(dir=directory) as publish:
                prepared = Path(publish)/name
                prepared.write_bytes(out.read_bytes())
                public = Path(directory)/name
                try:
                    os.link(prepared,public)
                except FileExistsError:
                    if public.is_symlink() or hashlib.sha256(public.read_bytes()).hexdigest()!=sha:
                        raise ValueError('托管位置已有不同内容，未覆盖')
            control['url'] = url
    return cached if cached is not None else control


def configured_host():
    folder,base = (os.getenv(k) for k in ('SEEDANCE_PREVIS_PUBLIC_DIR','SEEDANCE_PREVIS_PUBLIC_URL'))
    mode = os.getenv('SEEDANCE_PREVIS_HOST','').strip()
    if mode:
        if mode not in ('quick_tunnel', 'object_storage') or folder or base:
            raise ValueError('预演托管请选择 quick_tunnel、object_storage 或一组静态目录与 HTTPS 基址')
        if mode == 'object_storage':
            from tools.object_storage import is_configured
            if not is_configured():
                raise ValueError('object_storage 托管需要配置 SEEDANCE_OBJECT_STORAGE_ENDPOINT/BUCKET/ACCESS_KEY/SECRET_KEY')
        return mode
    if bool(folder)!=bool(base):
        raise ValueError('预演托管需要同时配置静态目录与 HTTPS 基址')
    return (folder,base) if folder else None
