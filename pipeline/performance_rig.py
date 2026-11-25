"""Bind a rehearsal skeleton to a located performer without promoting staging to observation."""
import math

import numpy as np

from pipeline.motion_matching import BONES
from pipeline.motion_plan import BONES as RIG_BONES


def _rest_pose(height, aspect, facing):
    # Use the project's two-dimensional rig lengths in square-pixel space.
    # Local rotations define a relaxed, bent rest pose with room for IK.
    lengths = {k:v[1] for k,v in RIG_BONES.items()}
    points = {'root':np.zeros(2)}
    def attach(name,parent,length,angle):
        a = math.radians(angle)
        points[name] = points[parent]+length*np.array([facing*math.cos(a),math.sin(a)])
    attach('neck','root',lengths['neck'],-92)
    attach('head','neck',lengths['head'],-85)
    for side,lead in [('r',True),('l',False)]:
        prefix = 'lead_' if lead else 'rear_'
        attach(side+'s','neck',lengths[prefix+'shoulder'],12 if lead else 168)
        attach(side+'e',side+'s',lengths[prefix+'elbow'],68 if lead else 110)
        attach(side+'w',side+'e',lengths[prefix+'hand'],-36 if lead else 44)
        attach(side+'h','root',lengths[prefix+'shoulder']*.65,0 if lead else 180)
        attach(side+'k',side+'h',lengths[prefix+'knee'],62 if lead else 100)
        attach(side+'f',side+'k',lengths[prefix+'foot'],103 if lead else 116)
    span = np.ptp([p[1] for p in points.values()])
    return {k:p*(height*.91/span)/[aspect,1.] for k,p in points.items()}


def _identity_extents(images, source, cut):
    from pipeline.provider_materials import _source
    sizes = {}
    for path in images:
        bound = _source(str(path))
        if bound is None:
            continue
        obs,receipt = bound
        if (obs.get('kind')!='identity' or receipt['video_sha256']!=source
                or not 0<=obs['timestamp']<=cut or not obs.get('character')):
            continue
        x,y,r,b = obs['box']
        if 0<x<r<1 and 0<y<b<1:
            sizes[obs['character']] = ([r-x,b-y],obs['image_sha256'])
    return sizes


def bind_rigs(shot, bodies, cast, images):
    match = shot['motion_match']
    measurement = match['measurement']
    aspect = measurement['aspect']
    mobility = {c['name']:c.get('mobility') for c in cast}
    layout = shot.get('blocking_origins') or shot['spatial_guidance']
    regions = {r['entity']:np.asarray(r['region']) for r in layout['items']}
    # Static joint evidence may exist without sufficiently reliable optical flow.
    # Assign it only if root containment identifies exactly one named performer.
    static = {}
    for pose in measurement.get('endpoint_poses',[]):
        owners = [name for name,region in regions.items() if name in shot.get('characters',[])
                  and np.all(pose['root']>=region.min(axis=0)) and np.all(pose['root']<=region.max(axis=0))]
        if len(owners)==1:
            static.setdefault(owners[0],[]).append(pose)
    extents = None
    for name,body in bodies.items():
        if name not in shot.get('characters',[]) or mobility.get(name) not in ('bipedal','unspecified',None):
            continue
        measured = dict(body['pose'])
        if not measured and len(static.get(name,[]))==1:
            pose = static[name][0]
            body['root'] = pose['root']
            measured = {k:(np.asarray(v)-pose['root']).tolist() for k,v in pose.items()}
        if not measured and mobility.get(name)!='bipedal':
            continue
        region = regions[name]
        size = np.asarray(body['size'])
        clipped = (region.min(axis=0)<=.001)|(region.max(axis=0)>=.999)
        rig = {'basis':'measured_and_modeled' if measured else 'modeled',
               'measured_joints':sorted(measured),'extent_basis':'opening_region'}
        if clipped.any() and images:
            if extents is None:
                extents = _identity_extents(images,match['source_sha256'],match['cut_seconds'])
            if name in extents:
                hint,sha = extents[name]
                size = np.where(clipped,np.maximum(size,hint),size)
                rig.update(extent_basis='opening_region_and_identity_extent',identity_observation_sha256=sha)
        peer = next((b['target'] if b['actor']==name else b['actor'] for b in shot['action_beats']
                     if name in (b['actor'],b.get('target')) and b['actor']!=b.get('target')
                     and b['actor'] in bodies and b.get('target') in bodies),None)
        facing = -1 if peer and bodies[peer]['root'][0]<body['root'][0] else 1
        rest = _rest_pose(size[1],aspect,facing)
        offsets = {'root':[0.,0.]}
        for parent,child in BONES:
            offsets[child] = measured.get(child)
            if offsets[child] is None:
                offsets[child] = (offsets[parent]+(rest[child]-rest[parent])).tolist()
        body.update(kind='body',pose=offsets,effector=body['effector'] or 'rw',
                    size=size.tolist(),unit=min(size)/8,rig=rig)


def stage_shared_space(score, authored):
    """Fit authored travel to a shared working area at contact accents in the new view."""
    from tools.blocking_animatic import stage_at
    bodies = score['bodies']
    closed = {}
    moves = []
    score['staging_adjustments'] = moves
    for index in sorted(range(len(authored)),key=lambda i:score['beats'][i]['accent']):
        event = score['beats'][index]
        a,b = event['actor'],event['target']
        if ((authored[index].get('interaction_geometry') or {}).get('interaction_mode')!='direct_contact'
                or a==b or a not in bodies or b not in bodies or not all(bodies[n].get('rig') for n in (a,b))):
            continue
        at = event['accent']
        positions,_ = stage_at(score,at)
        delta = positions[b]-positions[a]
        # Use a shared two-dimensional working envelope. It allows reach without
        # equating a prop interaction or a partnered move with wrist-to-wrist contact.
        mean_height = (bodies[a]['size'][1]+bodies[b]['size'][1])/2
        radii = mean_height*np.array([.7/score['aspect'],.30])
        separation = np.linalg.norm(delta/radii)
        candidates = {}
        if separation>1:
            for beat in score['beats']:
                name = beat['actor']
                if (name in (a,b) and closed.get(name,0.)<=beat['start']<at
                        and (any(beat['keys']['travel']) or any(beat['keys']['via']))):
                    finish = min(at,beat['end'])
                    if finish>beat['start']:
                        candidates[name] = (beat['start'],finish)
            for name,(start,end) in candidates.items():
                shift = delta*(1-1/separation)*(1 if name==a else -1)/len(candidates)
                moves.append(dict(entity=name,start=start,end=end,offset=shift.tolist(),beat=index+1))
        closed[a] = closed[b] = at
