"""Measure the approach to the selected edit point in the previous camera's image plane."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np


def body_landmarks(frame):
    swift = shutil.which('swift') if sys.platform == 'darwin' else None
    if not swift:
        return [], 'body_detector_unavailable'
    source = Path(__file__).resolve().parents[1] / 'tools/body_landmarks.swift'
    ok, encoded = cv2.imencode('.jpg', frame)
    if not ok:
        raise ValueError('动作测量尾帧无法编码')
    try:
        result = subprocess.run([swift, str(source)], input=encoded.tobytes(), capture_output=True,
                                timeout=45, check=True)
        bodies = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return [], 'body_detector_unavailable'
    return sorted(bodies, key=lambda b: b['root'][0]), 'vision_2d'


def tail_frames(path, end):
    cap = cv2.VideoCapture(str(path))
    frames, times = [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError('缺少可用的原片帧率')
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0., end-.55)*1000)
        for _ in range(math.ceil(fps*.55)+6):
            ok, frame = cap.read()
            if not ok:
                break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if pts >= end-1e-7:
                break
            if not math.isfinite(pts) or (times and pts <= times[-1]):
                raise ValueError('原片缺少递增的运动采样时间')
            h,w = frame.shape[:2]
            scale = min(1.,640/max(h,w))
            frames.append(cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA))
            times.append(pts)
        if not times or end-times[-1] > 1/fps+.005:
            raise ValueError('动作测量未覆盖选定剪辑末端')
        return frames, times
    finally:
        cap.release()


def paired_points(last, earlier, points):
    pts = np.array(points,np.float32).reshape(-1,1,2)
    back, found, _ = cv2.calcOpticalFlowPyrLK(last,earlier,pts,None)
    if back is None:
        return np.zeros((len(pts),2)), np.zeros(len(pts),bool)
    again, returned, _ = cv2.calcOpticalFlowPyrLK(earlier,last,back,None)
    if again is None:
        return back[:,0], np.zeros(len(pts),bool)
    valid = (found[:,0] == 1) & (returned[:,0] == 1)
    valid &= np.linalg.norm(again[:,0]-pts[:,0],axis=1) < 1.5
    return back[:,0], valid


def measure_tail(path, end):
    frames, times = tail_frames(path,end)
    bodies, detector = body_landmarks(frames[-1])
    last = cv2.cvtColor(frames[-1],cv2.COLOR_BGR2GRAY)
    h,w = last.shape
    scale = np.array([w,h])
    # Allocate features across the image so a highly textured moving subject
    # cannot monopolize the background estimator's voting population.
    cells = []
    for row in range(4):
        for col in range(6):
            x,y = w*col//6,h*row//4
            tile = last[y:h*(row+1)//4,x:w*(col+1)//6]
            if min(tile.shape)<5:
                continue
            corners = cv2.goodFeaturesToTrack(tile,18,.012,5)
            if corners is not None:
                cells.append(corners + np.array([x,y],np.float32))
    features = np.concatenate(cells) if cells else None
    result = {'detector':detector, 'times':[round(t,5) for t in times],
              'aspect':round(w/h,5),'tracks':[], 'basis':'prior_camera_compensated_2d'}
    if bodies:
        result['endpoint_poses'] = bodies
    if features is None or len(features)<16 or len(times)<3:
        return result
    # Anonymous anatomical joints at the endpoint; no left/right screen order is used for identity.
    labels = [(i,k) for i,b in enumerate(bodies) for k in b]
    points = features[:,0]
    n = len(points)
    if labels:
        points = np.vstack([points,[np.array(bodies[i][k])*scale for i,k in labels]])
    background = np.ones(n,bool)
    for body in bodies:
        coords = np.array(list(body.values()))*scale
        lo, hi = coords.min(axis=0)-5, coords.max(axis=0)+5
        background &= ~np.all((points[:n]>=lo)&(points[:n]<=hi),axis=1)
    velocities = []
    camera_samples = []
    for i in range(len(times)-2,-1,-1):
        dt = times[-1]-times[i]
        if dt < .035 or dt > .23:
            continue
        prior, valid = paired_points(last,cv2.cvtColor(frames[i],cv2.COLOR_BGR2GRAY),points)
        anchors = valid[:n] & background
        if anchors.sum()<14:
            continue
        # Background must span the view. A single isolated moving object cannot establish a camera frame.
        src = prior[:n][anchors]
        dst = points[:n][anchors]
        matrix, inliers = cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=1.6)
        if matrix is None or inliers is None or inliers.mean()<.65:
            continue
        # An extended background strip is usable; a line or a tiny patch is not.
        hull = cv2.convexHull(dst[inliers.ravel().astype(bool)].astype(np.float32))
        if cv2.contourArea(hull)/(w*h)<.12:
            continue
        aligned = prior @ matrix[:,:2].T + matrix[:,2]
        velocity = (points-aligned)/scale/dt
        velocity[~valid] = np.nan
        velocities.append(velocity)
        camera_samples.append((i,matrix))
    if len(velocities)<2:
        return result
    data = np.array(velocities)
    enough = np.isfinite(data[:,:,0]).sum(axis=0) >= max(2, math.ceil(len(data)/2))
    v = np.zeros_like(points)
    v[enough] = np.nanmedian(data[:,enough],axis=0)
    # A joint can cross a silhouette or move too fast for local optical flow.
    # Use an independently detected prior pose only for unambiguous mutual matches.
    missing = [i for i,body in enumerate(bodies) if not enough[n+labels.index((i,'root'))]]
    if missing:
        fi,matrix = camera_samples[len(camera_samples)//2]
        earlier,_ = body_landmarks(frames[fi])
        if earlier:
            def align(p):
                return ((np.asarray(p)*scale) @ matrix[:,:2].T+matrix[:,2])/scale
            costs = np.full((len(bodies),len(earlier)),np.inf)
            for a,body in enumerate(bodies):
                for b,old in enumerate(earlier):
                    shared = body.keys() & old.keys()
                    if len(shared)>=5:
                        costs[a,b] = np.median([np.linalg.norm(body[k]-align(old[k])) for k in shared])
            for a in missing:
                b = costs[a].argmin()
                alternatives = [*np.delete(costs[a],b), *np.delete(costs[:,b],a)]
                if costs[a,b] >= min(.16, .65*min(alternatives,default=np.inf)):
                    continue
                for k in bodies[a].keys() & earlier[b].keys():
                    j = n+labels.index((a,k))
                    if not enough[j]:
                        v[j] = (bodies[a][k]-align(earlier[b][k]))/(times[-1]-times[fi])
                        enough[j] = True
    def track(kind, names, indices):
        return {'kind':kind,'points':{k:np.round(points[j]/scale,4).tolist() for k,j in zip(names,indices)},
                'velocity':{k:np.round(v[j],4).tolist() for k,j in zip(names,indices) if enough[j]}}
    for i,body in enumerate(bodies):
        indices = [n+j for j,(b,k) in enumerate(labels) if b==i]
        if enough[indices].sum()>=3 and enough[indices[list(body).index('root')]]:
            result['tracks'].append(track('body',list(body),indices))
    if result['tracks']:
        return result
    # For objects, track a spatially connected moving constellation. These features carry no human joint labels.
    moving = enough[:n] & (np.linalg.norm(v[:n],axis=1)>.035)
    mask = np.zeros((h,w),np.uint8)
    for x,y in points[:n][moving].astype(int):
        cv2.circle(mask,(x,y),max(5,round(h*.032)),255,-1)
    count, components = cv2.connectedComponents(mask)
    xy = points[:n].astype(int)
    ids = components[xy[:,1],xy[:,0]]
    clusters = [np.where(moving & (ids==label))[0] for label in range(1,count)]
    for group in sorted(clusters,key=len,reverse=True)[:4]:
        if len(group)<4:
            continue
        group = group[np.linspace(0,len(group)-1,min(8,len(group)),dtype=int)]
        result['tracks'].append(track('feature_group',[f'p{k}' for k in range(len(group))],group))
    return result
