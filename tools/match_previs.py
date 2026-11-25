"""Replay a recorded edit with the same motion plan and reference image used by Fast."""
import argparse
import base64
import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pipeline.motion_matching import BONES, energy_at, match_edit, projected_points


COLORS = [(230, 201, 62), (78, 167, 246), (190, 140, 230), (155, 215, 100)]


def draw_pose(canvas, match, seconds, box, *, observed=False):
    x,y,w,h = box
    panel = canvas[y:y+h,x:x+w]
    aspect = match['measurement']['aspect']
    fw, fh = min(w,h*aspect), min(h,w/aspect)
    tracks = match['measurement']['tracks']
    for i,track in enumerate(tracks):
        lead = match['cut_seconds'] - match['measurement']['times'][-1]
        points = projected_points(track, 0. if observed else seconds+lead, match)
        if match['view_basis']=='subject_relative':
            # Across an unregistered angle change the new screen velocity is
            # unknowable. Show articulation in independent body-centered slots.
            center = points.get('root', np.mean(list(points.values()),axis=0))
            anchor = np.array([(i+.5)/len(tracks), .5])
            points = {k: p-center+anchor for k,p in points.items()}
        xy = {key:(round((w-fw)/2+p[0]*fw),round((h-fh)/2+p[1]*fh)) for key,p in points.items()}
        color = COLORS[i%len(COLORS)]
        for a,b in BONES if track['kind']=='body' else ():
            if a in xy and b in xy:
                cv2.line(panel,xy[a],xy[b],color,2,cv2.LINE_AA)
        for k,p in sorted(xy.items()):
            cv2.circle(panel,p,3,color if k in track['velocity'] else (120,120,120),-1,cv2.LINE_AA)


def label(canvas, value, point, size=.5):
    cv2.putText(canvas,value,point,cv2.FONT_HERSHEY_SIMPLEX,size,(230,231,229),1,cv2.LINE_AA)


def draw_rhythm(canvas, match, x,y,w,h):
    timing = match['rhythm']
    pts = np.array([(x+i,round(y+h-h*energy_at(timing,i*timing['duration']/(w-1)))) for i in range(w)])
    cv2.polylines(canvas,[pts.astype(np.int32)],False,(93,202,244),2,cv2.LINE_AA)


def guide_image(match):
    canvas = np.full((400,768,3),30,np.uint8)
    basis = 'subject-relative poses' if match['view_basis']=='subject_relative' else 'prior camera coordinates'
    label(canvas,'Motion reference | '+basis,(16,31),.7)
    for i,t in enumerate((0., match['entry_seconds']/2, match['entry_seconds'])):
        x = 8+i*252
        draw_pose(canvas,match,t,(x,50,248,192),observed=i==0)
        relative_time = match['measurement']['times'][-1]-match['cut_seconds'] if i==0 else t
        label(canvas,('Observed' if i==0 else 'Planned')+f'  {relative_time:.2f}s',(x+8,257))
    label(canvas,'Next shot | relative emphasis over authored beats',(16,300))
    draw_rhythm(canvas,match,16,317,735,51)
    label(canvas,'0s',(16,390))
    label(canvas,f"{match['rhythm']['duration']:g}s",(715,390))
    if match.get('events'):
        from tools.beat_guide import cue_sheet
        canvas = np.vstack((canvas, cue_sheet(match, canvas.shape[1])))
    ok,png = cv2.imencode('.png',canvas)
    if not ok:
        raise ValueError('无法编码动作匹配参考图')
    return png.tobytes()


def guide_uri(match):
    return 'data:image/png;base64,'+base64.b64encode(guide_image(match)).decode('ascii')


def render_preview(path, match, destination):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    end = match['measurement']['times'][-1]
    if not math.isfinite(fps) or not 1 <= fps <= 120:
        cap.release()
        raise ValueError('缺少源帧率')
    command = ['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24',
               '-s','768x480','-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
               '-movflags','+faststart',str(destination)]
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
            def write(frame, title, planned_time=None):
                canvas = np.full((480,768,3),26,np.uint8)
                canvas[38:416] = frame
                label(canvas,title,(13,26),.62)
                label(canvas,'Next shot | planned accents',(15,432),.42)
                draw_rhythm(canvas,match,15,437,738,28)
                if planned_time is not None:
                    x = 15+round(737*planned_time/match['rhythm']['duration'])
                    cv2.line(canvas,(x,435),(x,470),(244,244,244),2)
                proc.stdin.write(canvas.tobytes())
            start = max(0.,end-2.)
            cap.set(cv2.CAP_PROP_POS_MSEC,start*1000)
            # Resample by presentation timestamp so variable-frame-rate inputs
            # keep their wall-clock pace on the constant-rate preview timeline.
            tick = 0
            last = None
            while True:
                ok,frame = cap.read()
                pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not ok or pts>end+.001:
                    break
                h,w = frame.shape[:2]
                scale = min(768/w,378/h)
                size = (round(w*scale),round(h*scale))
                current = np.zeros((378,768,3),np.uint8)
                x,y = (768-size[0])//2,(378-size[1])//2
                current[y:y+size[1],x:x+size[0]] = cv2.resize(frame,size)
                while start+tick/fps < pts-.0001:
                    write(current if last is None else last,'Observed | original speed')
                    tick += 1
                last = current
            if last is None:
                raise ValueError('原速预演缺少选定末段')
            while start+tick/fps <= end+.001:
                write(last,'Observed | original speed')
                tick += 1
            tracks = match['measurement']['tracks']
            timing = match['rhythm']
            timeline = None
            if match.get('events'):
                from tools.beat_guide import cue_sheet
                sheet = cue_sheet(match,768)
                height = min(378, sheet.shape[0])
                width = round(sheet.shape[1]*height/sheet.shape[0])
                timeline = cv2.resize(sheet,(width,height),interpolation=cv2.INTER_AREA)
            for i in range(math.ceil(timing['duration']*fps)):
                t = i/fps
                frame = np.full((378,768,3),32,np.uint8)
                if t < match['entry_seconds']:
                    draw_pose(frame,match,t,(0,0,768,378))
                    if not tracks:
                        label(frame,'Insufficient subject motion evidence',(110,180),.8)
                    title = 'Planned handoff | '+match['view_basis'].replace('_',' ')+' | 1x'
                elif timeline is not None:
                    h,w = timeline.shape[:2]
                    frame[:h,(768-w)//2:(768+w)//2] = timeline
                    title = f'Authored action timeline | {t:.2f}s | 1x'
                else:
                    # The authored timeline spans the shot. Extrapolating
                    # measured joints for that long would fabricate choreography.
                    active = [b['activity'] for b in timing['beats'] if b['start']<=t<b['end']]
                    label(frame,f"{t:.2f}s / {timing['duration']:g}s",(32,49),.8)
                    label(frame,' + '.join(active) or 'between beats',(32,83),.65)
                    strength = energy_at(timing,t)
                    cv2.circle(frame,(384,191),round(10+70*strength),(93,202,244),-1,cv2.LINE_AA)
                    title = 'Planned rhythm | relative emphasis | 1x'
                write(frame,title,planned_time=t)
            proc.stdin.close()
            if proc.wait():
                raise ValueError('原速预演编码失败')
    finally:
        cap.release()


def replay(run, shot_id, out):
    from pipeline.temporal_evidence import sample_clip
    from pipeline.presentation_media import resolve_presentation
    shots = json.loads((run/'result_admission.json').read_text())['execution_storyboard']['shots']
    index = next((i for i,s in enumerate(shots) if s['shot_id']==shot_id),None)
    if not index:
        raise ValueError('请指定存在且有前镜的分镜编号')
    previous,shot = shots[index-1:index+1]
    if not shot.get('scene_id') or shot['scene_id'] != previous.get('scene_id'):
        raise ValueError('跨场景没有已绑定的动作承接来源')
    if out.exists() or out.is_symlink():
        raise FileExistsError('预演目录已存在，请保留原记录并使用新的输出目录')
    base = run/'shots'/f"shot_{previous['shot_id']:03d}"
    source = resolve_presentation(str(base.with_suffix('.mp4')),previous,run)
    manifest = sample_clip(source,previous,scope='previous_tail')['manifest']['sources'][0]
    tail = str(base.with_name(base.name+'_lastframe.jpg'))
    match = match_edit(source,manifest,previous,shot,tail if Path(tail).exists() else None)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.match-previs-') as temp:
        stage = Path(temp)/'preview'
        stage.mkdir()
        (stage/'match.json').write_text(json.dumps(match,indent=2,ensure_ascii=False),encoding='utf-8')
        (stage/'reference.png').write_bytes(guide_image(match))
        render_preview(source,match,stage/'preview.mp4')
        stage.rename(out)
    return match


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--shot',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    replay(args.run,args.shot,args.output)
