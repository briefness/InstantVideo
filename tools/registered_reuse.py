"""在不同取景下寻找按同一时间顺序再次出现的动态局部特征。"""
import cv2
import numpy as np


def _features(frame):
    points, descriptors = cv2.SIFT_create(nfeatures=600).detectAndCompute(frame, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def _matches(a, b):
    if a is None or b is None or min(len(a), len(b)) < 8:
        return []
    return [m for m, n in cv2.BFMatcher().knnMatch(a, b, k=2) if m.distance < .72 * n.distance]


def _geometry(a, b, *, min_fraction=.45):
    matches = _matches(a[1], b[1])
    if len(matches) < 8:
        return None
    src, dst = (a[0][[m.queryIdx for m in matches]], b[0][[m.trainIdx for m in matches]])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2.)
    if matrix is None or inliers is None:
        return None
    valid = inliers.ravel().astype(bool)
    if valid.sum() < 8 or valid.mean() < min_fraction:
        return None
    return matrix, src[valid], dst[valid]


def _moving(frames):
    features = [_features(frame) for frame in frames]
    moving = []
    for i, (points, descriptors) in enumerate(features):
        j = i - 1 if i else 1
        fit = _geometry(features[j], features[i], min_fraction=0.)
        h, w = frames[i].shape
        corners = cv2.goodFeaturesToTrack(frames[i], maxCorners=900, qualityLevel=.001, minDistance=4)
        if corners is None:
            moving.append(None)
            continue
        # 静止机位也作为候选变换，不能只跟随运动主体上最显眼的一簇匹配点。
        x, y = corners.reshape(-1,2).T.astype(int)
        best, count = None, 0
        for matrix in [np.eye(2,3)] + ([fit[0]] if fit is not None else []):
            aligned = cv2.warpAffine(frames[j], matrix, (w, h))
            valid = cv2.warpAffine(np.full((h,w), 255, np.uint8), matrix, (w,h))
            overlap = cv2.erode(valid, np.ones((11,11), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0) == 255
            if overlap.mean() < .55:
                continue
            diff = frames[i].astype(np.float32) - aligned.astype(np.float32)
            diff -= np.median(diff[overlap])
            stable = (cv2.blur(np.abs(diff), (7,7))[y,x] <= 5) & overlap[y,x]
            support = int(stable.sum())
            if support >= 20 and support > count and cv2.contourArea(cv2.convexHull(corners[stable])) >= .2*h*w:
                best, count = (diff, overlap), support
        if best is None:
            moving.append(None)
            continue
        diff, overlap = best
        change = cv2.blur(np.abs(cv2.GaussianBlur(diff, (5,5), 0)), (7,7))
        active = (change > 12) & overlap
        px, py = points.T.astype(int)
        dynamic = active[py,px]
        moving.append(((points, descriptors), active,
                       (points[dynamic], descriptors[dynamic] if descriptors is not None else None)))
    return moving


def aligned_interval(anchors, fps):
    """Join independently registered moving frames across a single sampling-bin phase change."""
    candidates = []
    offsets = {j-i for i,j,_ in anchors}
    for offset in sorted(offsets | {v-1 for v in offsets}):
        band = [hit for hit in anchors if offset <= hit[1]-hit[0] <= offset+1]
        paths = []
        for i,j,n in band:
            # Both clocks must advance. Repeated poses cannot extend the evidence.
            prior = (p for p in paths if 0 < i-p[-1][0] <= fps and 0 < j-p[-1][1] <= fps)
            path = max(prior, key=len, default=[]) + [(i,j,n)]
            paths.append(path)
            start,source,_ = path[0]
            if len(path)<5 or min(i-start,j-source)<2*fps:
                continue
            prefix = start<=1 and source>=start
            times = [h[0] for h in path]
            if not prefix and not any(b-a==fps for a,b in zip(times,times[fps:])):
                continue
            candidates.append((len(path),i-start,path,prefix))
    if not candidates:
        return None
    _,_,path,prefix = max(candidates, key=lambda x:x[:2])
    times,sources,counts = map(list,zip(*path))
    start = 0 if prefix else times[0]
    return dict(status='replayed_prefix' if prefix else 'replayed_interval',
                method='registered_motion_landmarks', current_start_seconds=start/fps,
                previous_start_seconds=(sources[0]-times[0]+start)/fps,
                matched_seconds=(times[-1]+1-start)/fps, matched_bins_zero_based=times,
                matched_source_bins_zero_based=sources, inlier_counts=counts)


def registered_prefix(previous, current, fps):
    """只将有多个独立时间定位和空间一致性的动态序列作为反证。"""
    if min(len(previous), len(current)) < 9:
        return None
    # The caller bounds each clip to 120 samples. Extract features once per frame.
    b = _moving(current)
    a = _moving(previous)
    anchors = []
    for i, item in enumerate(b):
        if item is None:
            continue
        features, active, foreground = item
        scores = []
        for j, prev in enumerate(a):
            score = 0
            # A reframe can put foreground and distant scenery under different
            # transforms. Fit moving features independently as well as the whole view.
            for fit in ((_geometry(prev[0], features), _geometry(prev[2], foreground)) if prev else ()):
                if fit is None:
                    continue
                _, src, dst = fit
                x,y = src.T.astype(int)
                xx,yy = dst.T.astype(int)
                mask = prev[1][y,x] & active[yy,xx]
                if mask.sum() >= 8 and min(cv2.contourArea(cv2.convexHull(p[mask]))
                                            for p in (src, dst)) >= .008*previous[0].size:
                    score = max(score, int(mask.sum()))
            scores.append(score)
        j = int(np.argmax(scores))
        # 若同一姿态/背景在别的时间也同样匹配，就不能用它定位事件。
        rival = max((v for t,v in enumerate(scores) if abs(t-j)>1), default=0)
        if scores[j] >= max(8, 2*rival):
            anchors.append((i,j,scores[j]))
    return aligned_interval(anchors, fps)
