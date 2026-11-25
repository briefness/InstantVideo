"""Paint a static scene from a bound observation. Only the new score can animate it."""
import base64
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np


def separate_contact(score,roots,time):
    """Keep two torso envelopes readable around the same authored contact point."""
    from tools.blocking_animatic import ramp
    for i,beat in enumerate(score['beats']):
        if not beat.get('clear_contact') or not beat['start']<=time<=beat['end']:
            continue
        a,b = beat['actor'],beat['target']
        first,second = (score['bodies'][k] for k in (a,b))
        dx = second['root'][0]-first['root'][0]
        # An overhead or axially stacked pair has no observed screen-side ordering.
        if abs(dx)<1.e-6:
            continue
        heights = first['size'][1]+second['size'][1]
        if abs(roots[a][1]-roots[b][1])>=heights/2:
            continue
        # Use the posed shoulder span, including the upper arms' working space.
        def half_width(body):
            pose = body['pose']
            return max(abs(pose[j][0]) for j in ('ls','rs','le','re'))
        sign = float(np.sign(dx))
        shortfall = half_width(first)+half_width(second)-sign*(roots[b][0]-roots[a][0])
        if shortfall<=0:
            continue
        def same(other):
            return other.get('clear_contact') and {a,b}=={other['actor'],other['target']}
        linked = any(same(prev) and prev['end']==beat['start'] for prev in score['beats'][:i])
        strength = 1. if linked else ramp(time,beat['start'],beat['accent'])
        if beat['end']<score['duration'] and not any(
                same(nxt) and nxt['start']==beat['end'] for nxt in score['beats'][i+1:]):
            strength *= 1-ramp(time,beat['react'],beat['end'])
        correction = sign*shortfall*strength/2
        roots[a][0] -= correction
        roots[b][0] += correction


def scene_plate(frame, layout, images, match):
    from pipeline.provider_materials import _source

    data = Path(frame).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != layout.get('source_sha256'):
        raise ValueError('场景底片与开场观察指纹不符')
    still = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if still is None:
        raise ValueError('场景观察不可解码')
    # Store a small colour matte. Remove located subjects before resampling so
    # that their old silhouettes are not left behind when the new cast moves.
    h,w = still.shape[:2]
    size = (64,max(1,round(64*h/w)))
    if size[1]>192:
        raise ValueError('场景观察画幅异常')
    mask = np.zeros(size[::-1],np.uint8)
    for item in layout['items']:
        corners = np.asarray(item['region'])*size
        lo = np.floor(corners.min(axis=0)-2).astype(int)
        hi = np.ceil(corners.max(axis=0)+2).astype(int)
        cv2.rectangle(mask,tuple(lo),tuple(hi),255,-1)
    matte = cv2.resize(still,size,interpolation=cv2.INTER_AREA)
    matte = (cv2.inpaint(matte,mask,3,cv2.INPAINT_NS) if np.any(mask==0)
             else np.full_like(matte,np.median(matte,axis=(0,1))))
    ok,png = cv2.imencode('.png',matte//12*12)
    if not ok:
        raise ValueError('场景色块编码失败')
    colors = {}
    for path in images:
        bound = _source(str(path))
        if not bound:
            continue
        observation, receipt = bound
        if (observation.get('kind')!='identity' or receipt['video_sha256']!=match['source_sha256']
                or not 0<=observation['timestamp']<=match['cut_seconds']):
            continue
        crop = cv2.imread(str(path))
        if crop is None:
            raise ValueError('已登记的人物观察不可解码')
        patch = cv2.resize(crop,(8,12),interpolation=cv2.INTER_AREA)
        colors[observation['character']] = np.median(patch[3:9,3:5],axis=(0,1)).astype(int).tolist()
    return dict(version=1,source_sha256=sha,matte=base64.b64encode(png).decode(),costume_colors=colors)


@lru_cache(maxsize=8)
def _decode(matte):
    return cv2.imdecode(np.frombuffer(base64.b64decode(matte,validate=True),np.uint8),cv2.IMREAD_COLOR)


def paint_scene(plate,pixel,size):
    image = _decode(plate['matte'])
    h,w = image.shape[:2]
    corners = np.float32([pixel(p,.2) for p in [(0.,0.),(1.,0.),(0.,1.)]])
    transform = cv2.getAffineTransform(np.float32([[0,0],[w,0],[0,h]]),corners)
    return cv2.warpAffine(image,transform,size,borderMode=cv2.BORDER_REPLICATE)


def paint_figure(canvas,points,pixel,mark,garment,bones):
    pts = {key:pixel(value) for key,value in points.items()}
    extent = np.ptp([p[1] for p in pts.values()])
    thickness = max(3,round(extent*.065))
    for a,b in bones:
        if a in pts and b in pts:
            cv2.line(canvas,pts[a],pts[b],mark,thickness+2,cv2.LINE_AA)
            cv2.line(canvas,pts[a],pts[b],garment,thickness,cv2.LINE_AA)
    torso = [pts[k] for k in ('ls','rs','rh','lh') if k in pts]
    if len(torso)>=3:
        hull = cv2.convexHull(np.int32(torso))
        cv2.fillConvexPoly(canvas,hull,garment,cv2.LINE_AA)
        cv2.polylines(canvas,[hull],True,mark,2,cv2.LINE_AA)
    if 'head' in pts:
        cv2.circle(canvas,pts['head'],max(3,round(extent*.07)),mark,-1,cv2.LINE_AA)
