"""A visible fragment constrains the opening, even when a whole-body pose cannot be measured."""
import base64
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np


def capture_cut(frame, layout, score):
    subjects = {}
    by_name = {item['entity']:item['region'] for item in layout['items']}
    for name, body in score['bodies'].items():
        poly = np.asarray(by_name[name])
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        if body.get('rig',{}).get('measured_joints') or body.get('joint_velocity'):
            continue
        if not body.get('rig') and not (np.any(lo<=0) or np.any(hi>=1)):
            continue
        subjects[name] = [*lo.tolist(),*hi.tolist()]
    if not subjects:
        return None
    data = Path(frame).read_bytes()
    if hashlib.sha256(data).hexdigest()!=layout['source_sha256']:
        raise ValueError('切点观察与冻结的场景帧不一致')
    image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError('切点观察无法解码')
    h,w = image.shape
    scale = min(1.,256/max(h,w))
    small = cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    # Keep the surroundings in the same coordinate system: a detached silhouette
    # or a rectangle around an actor cannot establish their physical support.
    drawing = np.maximum(small//16*16,cv2.Canny(small,35,85)//2)
    ok,png = cv2.imencode('.png',drawing)
    if not ok:
        raise ValueError('切点观察图编码失败')
    release = score['entry_seconds'] or next(
        (t for beat in score['beats'] for t in (beat['accent'],beat['end']) if t>0),0.)
    if release<=0:
        raise ValueError('切点只有局部观察，缺少可承接的时间区间')
    return dict(version=1,source_sha256=layout['source_sha256'],release_seconds=release,
                drawing=base64.b64encode(png).decode(),subjects=subjects)


@lru_cache(maxsize=32)
def _drawing(data):
    return cv2.imdecode(np.frombuffer(base64.b64decode(data,validate=True),np.uint8),cv2.IMREAD_GRAYSCALE)


def project_cut(cut, bodies, roots, pixel, canvas):
    drawing = _drawing(cut['drawing'])
    h,w = drawing.shape
    yy,xx = np.indices((h,w),dtype=np.float32)
    coordinates = np.stack((xx,yy),axis=-1)
    offset = np.zeros_like(coordinates)
    total = np.zeros((h,w,1),np.float32)
    # Move only the local neighbourhood of each observed subject. Overlapping
    # influences are normalized, so two actors cannot double the displacement.
    for name,body in bodies.items():
        delta = (roots[name]-np.asarray(body['root']))*[w,h]
        bounds = cut['subjects'].get(name)
        if bounds:
            lo,hi = np.reshape(bounds,(2,2))
            center,extent = (lo+hi)/2,hi-lo
        else:
            center,extent = np.asarray(body['root']),np.asarray(body['size'])
        radius = np.maximum(extent*[w,h]*.5,1.)
        distance = (coordinates-(center*[w,h]+delta))/radius
        weight = np.exp(-np.sum(distance**2,axis=-1,keepdims=True))
        offset += weight*delta
        total += weight
    grid = coordinates-offset/np.maximum(total,1.)
    warped = cv2.remap(drawing,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    dst = np.float32([pixel(p) for p in ((0.,0.),(1.,0.),(0.,1.))])
    matrix = cv2.getAffineTransform(np.float32([(0,0),(w,0),(0,h)]),dst)
    # Outside the previous field of view only the new stage has pixels.
    visible = cv2.cvtColor(warped,cv2.COLOR_GRAY2BGR)
    return cv2.warpAffine(visible,matrix,canvas.shape[1::-1],dst=canvas.copy(),
                          borderMode=cv2.BORDER_TRANSPARENT)
