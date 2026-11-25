"""Orthographic blocking for people and objects. Stage motion is evaluated before the camera."""
import math
import subprocess

import cv2
import numpy as np

from pipeline.motion_matching import BONES, projected_points

FPS = 24
COLORS = [(221,196,64),(85,161,246),(182,114,207),(122,212,145)]
COLOR_NAMES = ('青蓝','橙','紫','绿')


def ramp(time, start, end):
    if end <= start:
        return float(time >= end)
    u = min(1.,max(0.,(time-start)/(end-start)))
    return u*u*(3.-2.*u)


def _phrase_progress(time, start, accent, end, phrasing, bias=None):
    """Evaluate one readable prepare/accent/recover phrase without moving its marks."""
    arrival,recovery = phrasing
    if bias is not None:
        lead,release = bias
        arrival = max(-4,min(4,arrival+lead))
        recovery = max(-4,min(4,recovery+release))
    def progress(a,b,bias):
        if not bias or a==b:
            return ramp(time,a,b)
        u = min(1.,max(0.,(time-a)/(b-a)))
        return ramp(u**(2**(bias/4)),0,1)
    return progress(start,accent,arrival),progress(accent,end,recovery)


def beat_progress(beat,time):
    start,accent,end = (beat[k] for k in ('start','accent','end'))
    arrival,recovery = beat['keys'].get('phrasing',(0,0))
    return _phrase_progress(time,start,accent,end,(arrival,recovery),beat.get('performance_bias'))


def response_progress(beat,time):
    """Target-only response, preserving the authored effect/reaction marks exactly."""
    return _phrase_progress(time,beat['accent'],beat['react'],beat['end'],(0,0),
                            beat.get('response_performance_bias'))


def entry_clock(score,time):
    duration = score['entry_seconds']
    if not duration:
        return 0.
    u = min(1.,max(0.,time/duration))
    # Unit derivative at the cut, zero at the end. Never sample the old phrase again.
    return duration*u*(1-u/2)


def entry_rig(score,body,time):
    if 'joint_velocity' not in body or 'entry_profile' not in score:
        return body
    track = dict(kind='body',points=body['pose'],velocity=body['joint_velocity'])
    state = projected_points(track,entry_clock(score,time),
                             {'measurement':{'aspect':score['aspect']},**score['entry_profile']})
    return {**body,'pose':{key:p-state['root'] for key,p in state.items()}}


def travel_at(beats,index,time):
    beat = beats[index]
    start,end = beat['start'],beat['end']
    travel = np.asarray(beat['keys']['travel'],dtype=float)
    base = travel*ramp(time,start,end)
    if 'linked' not in beat or not start<time<end:
        return base
    u = (time-start)/(end-start)
    speed = travel/(end-start)
    # Shape-preserving Hermite tangents at authored joins. A reversal or a hold
    # retains zero velocity; compatible adjoining travel passes through the key.
    for j, linked, basis in ((index-1,beat['linked'],u*(1-u)**2),
                             (index+1,index+1<len(beats) and beats[index+1].get('linked'),u*u*(u-1))):
        if not linked or not 0<=j<len(beats):
            continue
        other = beats[j]
        if (other['actor']!=beat['actor'] or other['end']<=other['start']
                or (other['end']!=start if j<index else other['start']!=end)):
            continue
        adjacent = np.asarray(other['keys']['travel'])/(other['end']-other['start'])
        tangent = np.divide(2*speed*adjacent,speed+adjacent,out=np.zeros(2),where=speed*adjacent>0)
        base += (end-start)*basis*tangent
    return base


def stage_at(score, time):
    roots = {name:np.array(body['root']) for name,body in score['bodies'].items()}
    tau = score['entry_seconds']/3
    if tau>0:
        distance = -tau*math.expm1(-time/tau)
        if 'entry_profile' in score:
            t = entry_clock(score,time)
            tau = score['entry_profile']['decay_seconds']
            carry = score['entry_profile']['carry_fraction']
            distance = carry*t-(1-carry)*tau*math.expm1(-t/tau)
        for name,body in score['bodies'].items():
            roots[name] += np.asarray(body['velocity'])*distance
    gestures = {name:np.zeros(2) for name in roots}
    for index,beat in enumerate(score['beats']):
        start,end,accent,react = (beat[k] for k in ('start','end','accent','react'))
        if time < start:
            continue
        actor,target = beat['actor'],beat['target']
        if actor in roots:
            unit = score['bodies'][actor]['unit']
            keys = beat['keys']
            roots[actor] += (unit*travel_at(score['beats'],index,time) if 'linked' in beat else
                             unit*np.array(keys['travel'])*ramp(time,start,end))
            if 'via' in keys and start < time < end:
                peak = accent if start<accent<end else (start+end)/2
                envelope = ramp(time,start,peak)*(1-ramp(time,peak,end))
                roots[actor] += np.asarray(beat.get('via_unit',unit))*keys['via']*envelope
            attack,settle = beat_progress(beat,time)
            gestures[actor] += unit*(np.array(keys['gesture'])*attack*(1-settle)
                                     + np.array(keys['settle'])*settle)
        if target in roots and target != actor:
            if 'partner' in beat['keys']:
                attack,settle = beat_progress(beat,time)
                gestures[target] += (score['bodies'][target]['unit']*np.asarray(beat['keys']['partner'])
                                     *attack*(1-settle))
            roots[target] += (score['bodies'][target]['unit']*np.array(beat['keys']['reaction'])
                              *ramp(time,accent,react))
    for move in score.get('staging_adjustments',[]):
        roots[move['entity']] += np.asarray(move['offset'])*ramp(time,move['start'],move['end'])
    if 'scene_plate' in score:
        from tools.scene_rehearsal import separate_contact
        separate_contact(score,roots,time)
    return roots,gestures


def camera_at(score, time, roots, gestures):
    camera = score['camera']
    move = camera.get('camera_movement','fixed')
    t = time/score['duration']
    amount = {'fast':.17,'slow':.055}.get(camera.get('camera_speed'),.10)
    center = np.array([.5,.5])
    zoom,angle = 1.,0.
    if move=='tracking' and roots:
        centroid = np.mean(list(roots.values()),axis=0)
        base = np.mean([score['bodies'][k]['root'] for k in roots],axis=0)
        center += .8*(centroid-base)
        # Bias the lens toward the active participant, returning smoothly at handoffs.
        for beat in score['beats']:
            actor = beat['actor']
            if actor in roots and beat['start']<time<beat['end']:
                u = (time-beat['start'])/(beat['end']-beat['start'])
                weight = math.sin(math.pi*u)**2
                center += weight*amount*(roots[actor]+gestures[actor]-centroid)
    elif move in ('zoom in','dolly in','zoom out','dolly out'):
        zoom = math.exp((1 if move.endswith('in') else -1)*amount*2*t)
    elif move in ('pan','pan right','truck right','truck left','pan left'):
        center[0] += (-1 if move.endswith('left') else 1)*amount*t
    elif move in ('tilt up','crane up','tilt down','crane down'):
        center[1] += (-1 if move.endswith('up') else 1)*amount*t
    elif move=='orbit':
        angle = t*amount*2
    elif move=='handheld':
        center += amount*.04*np.array([math.sin(7*time),math.sin(5*time)])
    framing = camera.get('camera_framing',{})
    if score.get('version') in ('successor-blocking-v2','successor-blocking-v3') and framing and roots:
        center,zoom = framed_view(score, roots, center, zoom, move, framing, t)
    return center,zoom,angle


def framed_view(score, roots, center, zoom, move, framing, progress):
    # The observation window is in source coordinates. Compose the requested lens
    # with that window once, so a medium source can also cut out to a wide view.
    bodies = score['bodies']
    cast = {b[k] for b in score['beats'] for k in ('actor','target')} & roots.keys()
    if not cast:
        return center,zoom
    names = sorted(cast)
    sizes = np.asarray([bodies[k]['size'] for k in names])
    follows = move=='tracking'
    positions = np.asarray([roots[k] if follows else bodies[k]['root'] for k in names])
    lo,hi = (positions-sizes/2).min(axis=0),(positions+sizes/2).max(axis=0)
    heights = {'wide shot':.52, 'medium shot':.86, 'close detail shot':1.45}
    start = framing.get('start') or framing['end']
    end = framing.get('end',start)
    height = heights[start]**(1-progress)*heights[end]**progress
    scale = height/max(.001,float(sizes[:,1].max()))
    if start==end=='wide shot':
        scale = min(scale,.88/max(.001,hi[0]-lo[0]),.9/max(.001,hi[1]-lo[1]))
    elif any(b.get('share_frame') for b in score['beats']):
        # Reserve space for both participating centres even for a closer lens.
        # Keep the framing constraint active through the handoff between beats.
        spread = positions.max(axis=0)-positions.min(axis=0)
        scale = min(scale,.84/max(.001,float(max(spread))))
        if score.get('version')=='successor-blocking-v3' and end!='close detail shot':
            scale = min(scale,.9/max(.001,float(max(hi-lo))))
    window = np.asarray(score['window'])
    lens = zoom*scale*window[2]
    movement = center-np.array([.5,.5])
    if follows:
        # The envelope already follows world translation. Retain only the active
        # performer's lead from the tracking move, inside the available screen margin.
        movement -= .8*np.mean([roots[k]-bodies[k]['root'] for k in roots],axis=0)
        margin = np.maximum(0., .5/scale-(hi-lo)/2)
        movement = np.clip(movement,-margin,margin)
    return (lo+hi)/2 + movement + (.5-window[:2]-window[2]/2)/lens,lens


def pose_at(body, root, offset, aspect):
    points = {key:root+xy for key,xy in body['pose'].items()}
    wrist = body.get('effector')
    if not wrist or not np.any(offset):
        return points
    elbow,shoulder = wrist[0]+'e',wrist[0]+'s'
    if elbow not in points or shoulder not in points:
        return points
    # Solve the two observed limb lengths in square-pixel space. An unreachable
    # target saturates at full reach instead of stretching the measured arm.
    scale = np.array([aspect,1.])
    joint = (points[elbow]-points[shoulder])*scale
    tip = (points[wrist]-points[shoulder])*scale
    upper,lower = np.linalg.norm(joint),np.linalg.norm(tip-joint)
    target = tip+offset*scale
    norm = np.linalg.norm(target)
    if min(upper,lower,norm)<1e-8:
        return points
    direction = target/norm
    distance = np.clip(norm,max(1e-8,abs(upper-lower)),upper+lower)
    along = (upper**2-lower**2+distance**2)/(2*distance)
    bend = -1 if tip[0]*joint[1]-tip[1]*joint[0]<0 else 1
    perpendicular = np.array([-direction[1],direction[0]])
    points[wrist] = points[shoulder]+direction*distance/scale
    points[elbow] = points[shoulder]+(direction*along + perpendicular*bend*
                                      math.sqrt(max(0.,upper**2-along**2)))/scale
    return points


def body_phrase(score,name,time):
    pose = np.zeros(2)
    for beat in score['beats']:
        if not beat['start']<=time<=beat['end'] or 'actor_pose' not in beat['keys']:
            continue
        if name==beat['actor']:
            attack,release = beat_progress(beat,time)
            pose += np.asarray(beat['keys']['actor_pose'])*attack*(1-release)
        elif name==beat['target']:
            attack,release = response_progress(beat,time)
            pose += np.asarray(beat['keys']['response_pose'])*attack*(1-release)
    return np.clip(pose,-4,4)


def performing_body(body,root,prior,gesture,aspect,dt,phrase=(0.,0.)):
    """Pose the rehearsal rig from stage velocity and reach; never add an idle cycle."""
    if not body.get('rig') or dt<=0:
        return body
    metric = np.array([aspect,1.])
    height = body['size'][1]
    speed = np.clip((root-prior)*metric/(dt*height),-2,2)
    reach = np.clip(gesture*metric/height,-1,1)
    # Advance the supporting leg with distance travelled, independent of frame rate.
    distance = (root[0]-body['root'][0])*aspect/height
    stride = np.sin(2*math.pi*distance/.85)*min(1.,abs(speed[0]))
    lean = .24*speed[0]+.42*reach[0]+.15*phrase[0]
    flex = .22*abs(speed[1])+.10*abs(speed[0])
    angles = {'neck':lean,'head':lean*.6}
    for side,sign in [('r',1),('l',-1)]:
        for k in ('s','e','w'):
            angles[side+k] = lean
        direction = np.sign(body['pose'][side+'k'][0]-body['pose'][side+'h'][0]) or 1
        angles[side+'k'] = sign*.56*stride-flex-direction*.16*phrase[1]
        angles[side+'f'] = -sign*.35*stride+flex+direction*.18*phrase[1]
    original = {k:np.asarray(v)*metric for k,v in body['pose'].items()}
    local = {'root':original['root']}
    for parent,child in BONES:
        angle = angles.get(child,0.)
        c,s = math.cos(angle),math.sin(angle)
        x,y = original[child]-original[parent]
        local[child] = local[parent]+[c*x-s*y,s*x+c*y]
    if phrase[1]:
        shift = max(original[k][1] for k in ('lf','rf'))-max(local[k][1] for k in ('lf','rf'))
        local = {k:p+[0.,shift] for k,p in local.items()}
    return {**body,'pose':{k:p/metric for k,p in local.items()}}


def frame_at(score, time, size):
    w,h=size
    roots, gestures = stage_at(score,time)
    dt = min(time,1/FPS)
    previous = (stage_at(score,time-dt)[0] if dt and any(b.get('rig') for b in score['bodies'].values())
                else roots)
    center,zoom,angle = camera_at(score,time,roots,gestures)
    cut = score.get('cut_observation')
    reveal = ramp(time,0.,cut['release_seconds']) if cut else 1.
    if reveal<1.:
        # Start inside the selected observation window. The planned lens can
        # reveal unseen space as the independently authored shot moves forward.
        center = .5+(center-.5)*reveal
        zoom = 1.+(zoom-1.)*reveal
        angle *= reveal
    view = score['window']
    def pixel(pt,depth=1.):
        x,y = np.asarray(pt)-center
        x = x*math.cos(angle)+math.sin(angle)*(depth-.7)
        p = ((np.array([x,y])*zoom + .5 - view[:2])/view[2])*[w,h]
        return tuple(np.rint(p).astype(int))
    plate = score.get('scene_plate')
    if plate:
        from tools.scene_rehearsal import paint_scene, paint_figure
        canvas = paint_scene(plate,pixel,size)
    else:
        canvas = np.full((h,w,3),(35,31,27),np.uint8)
        for x in np.arange(-.4,1.6,.12):
            cv2.line(canvas,pixel((x,.03),.2),pixel((x,.92),.2),(63,56,50),1)
        for y in np.arange(-.2,1.3,.14):
            cv2.line(canvas,pixel((-.4,y),.2),pixel((1.5,y),.2),(63,56,50),1)
    for i,(name,body) in enumerate(score['bodies'].items()):
        body = entry_rig(score,body,time)
        root = roots[name]
        body = performing_body(body,root,previous[name],gestures[name],score['aspect'],dt,body_phrase(score,name,time))
        mark = score.get('performer_marks',{}).get(name,i)
        color = COLORS[mark%len(COLORS)]
        points = pose_at(body,root,gestures[name],score['aspect'])
        if body['kind']=='body':
            if score.get('version') in ('successor-blocking-v2','successor-blocking-v3'):
                other = 'lw' if body['effector']=='rw' else 'rw'
                if other in points:
                    offset = np.zeros(2)
                    for beat in score['beats']:
                        if beat['actor']==name and beat['start']<time<beat['end']:
                            attack,settle = beat_progress(beat,time)
                            amount = attack*(1-settle)
                            offset += body['unit']*np.asarray(beat['keys']['counter'])*amount
                    secondary = pose_at({**body,'effector':other},root,offset,score['aspect'])
                    for key in (other,other[0]+'e'):
                        if key in secondary:
                            points[key] = secondary[key]
                torso = [pixel(points[k]) for k in ('ls','rs','rh','lh') if k in points]
                if len(torso)>=3:
                    cv2.fillConvexPoly(canvas,cv2.convexHull(np.int32(torso)),color,cv2.LINE_AA)
                if 'neck' in points and 'head' in points:
                    radius = int(np.linalg.norm(np.subtract(pixel(points['head']),pixel(points['neck'])))*.6)
                    cv2.circle(canvas,pixel(points['head']),max(3,radius),color,-1,cv2.LINE_AA)
            for a,b in BONES:
                if a in points and b in points:
                    cv2.line(canvas,pixel(points[a]),pixel(points[b]),color,5,cv2.LINE_AA)
            for xy in points.values():
                cv2.circle(canvas,pixel(xy),4,color,-1,cv2.LINE_AA)
        else:
            half = np.array(body['size'])*.5
            cv2.rectangle(canvas,pixel(root-half),pixel(root+half),color,3,cv2.LINE_AA)
            cv2.line(canvas,pixel(root),pixel(root+gestures[name]),color,4,cv2.LINE_AA)
        cv2.circle(canvas,pixel(root),5,color,-1,cv2.LINE_AA)
        if plate and body['kind']=='body':
            paint_figure(canvas,points,pixel,color,plate['costume_colors'].get(name,color),BONES)
        if score.get('performer_marks') and len(score['bodies'])>len(COLORS):
            cv2.putText(canvas,str(mark+1),pixel(root),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    if reveal<1.:
        from tools.cut_observation import project_cut
        observed = project_cut(cut,score['bodies'],roots,pixel,canvas)
        canvas = cv2.addWeighted(observed,1.-reveal,canvas,reveal,0.)
    return canvas


def dimensions(aspect):
    w = 2*math.ceil(math.sqrt(414720*aspect)/2)
    h = 2*math.ceil(math.sqrt(414720/aspect)/2)
    return w,h


def encode(score, path):
    w,h = dimensions(score['aspect'])
    command = ['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24',
               '-s',f'{w}x{h}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','1',
               '-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            for i in range(round(score['duration']*FPS)):
                proc.stdin.write(frame_at(score,i/FPS,(w,h)).tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise ValueError('动态预演编码失败')


def contact_sheet(score):
    times = sorted({0., score['duration']-1/FPS, *(b['accent'] for b in score['beats']),
                    *(b['react'] for b in score['beats'])})
    cols = min(3,len(times))
    w,h = 320,round(320/score['aspect'])
    sheet = np.full((math.ceil(len(times)/cols)*(h+23),cols*w,3),24,np.uint8)
    for i,t in enumerate(times):
        x,y = (i%cols)*w,(i//cols)*(h+23)
        sheet[y:y+h,x:x+w] = frame_at(score,t,(w,h))
        cv2.putText(sheet,f'{t:.2f}s',(x+6,y+h+17),cv2.FONT_HERSHEY_SIMPLEX,.46,(230,230,230),1,cv2.LINE_AA)
    return sheet
