"""Offline comparison of a submitted successor request and an independently rendered blocking plan."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from pipeline.provider_materials import derivation_path, material_plan, material_prompt, plan_evidence, _read
from pipeline.provider_operation import execution_intent, render_cast
from pipeline.provider_prompt import compile_normal_provider_prompt, compile_policy_safe_prompt
from pipeline.successor_transport import video_fingerprints
from pipeline.successor_previs import (CHANNELS, LEGACY_CHANNELS, PATH_CHANNELS, archived_keys, observed_bodies,
                                      prepare_control, validate_keys)
from tools.blocking_animatic import contact_sheet
from tools.sequence_reuse import measure_reuse


def submitted_inputs(run, shot_id):
    run = run.resolve()
    shot_file = f'shot_{shot_id:03d}'
    record = json.loads((run/'continuations'/f'{shot_file}.json').read_text())
    requests = sorted((run/'submission_requests').glob(f'{shot_file}_attempt_*.json'))
    if len(requests)!=1:
        raise ValueError('本次回放需要一个可唯一识别的原请求')
    request = _read(requests[0])
    submitted = request['provenance']['provider_materials']
    paths = {}
    for suffix in ('*.png','*.jpg'):
        for p in sorted(run.rglob(suffix)):
            if not p.is_symlink():
                paths.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(),[]).append(p)
    inputs = []
    for b in submitted['bindings']:
        candidates = paths.get(b.get('observation_sha256') or b.get('sha256'),[])
        if len(candidates)>1 and b.get('usage') in {'selected_state','official_tail'}:
            window = (request['provenance'].get('reference_view') or {}).get('window')
            candidates = [p for p in candidates if derivation_path(str(p)).is_file()
                          and _read(derivation_path(str(p))).get('view_window')==window]
        if not candidates:
            raise ValueError('缺少与原请求像素和观察范围一致的素材')
        inputs.append(str(candidates[0]))
    return record, request, inputs


def projection_keys(shot, keys):
    """Re-express archived screen vectors losslessly; never infer missing performance."""
    if keys is None:
        return archived_keys(shot), 'derived_from_historical_geometry', list(CHANNELS)
    if isinstance(keys,dict) and keys and all(isinstance(r,dict) and set(r)==set(PATH_CHANNELS)
                                              for r in keys.values()):
        validate_keys(keys,len(shot['action_beats']),path_only=True)
        return keys,'authored',[k for k in CHANNELS if k not in PATH_CHANNELS]
    if isinstance(keys,dict) and all(isinstance(r,dict) and set(r)==set(LEGACY_CHANNELS)
                                     for r in keys.values()):
        validate_keys(keys,len(shot['action_beats']),legacy=True)
        bodies = observed_bodies(shot)
        missing = [key for key in CHANNELS if key not in LEGACY_CHANNELS]
        rows = {}
        for i,b in enumerate(shot['action_beats'],1):
            actor,target = bodies.get(b['actor']),bodies.get(b.get('target'))
            sign = -1 if actor and target and target['root'][0]<actor['root'][0] else 1
            row = {key:[sign*x,y] for key,(x,y) in keys[f'b{i}'].items()}
            rows[f'b{i}'] = {**row,**{key:[0,0] for key in missing}}
        return rows,'archived_screen_vectors',missing
    return keys,'authored',[]


def recompile_recorded_prompt(request, before, after, shot, story):
    """Recover logical locators from the sealed request; require a byte-exact round trip."""
    modeled = after['operation']['task']=='animate_rehearsal'
    def origins(plan):
        transport_keys = {'label','media_label'}
        if modeled:
            transport_keys.update(('media_type','wire_sha256','input_class','observation'))
        return [{k:v for k,v in b.items() if k not in transport_keys} for b in plan['bindings']]
    if origins(before)!=origins(after):
        raise ValueError('原片或身份观察来源发生变化')
    if modeled and any(b.get('media_type')!='image_url' or not b.get('wire_sha256')
                       for b in after['bindings'] if b.get('observation_sha256')):
        raise ValueError('缺少绑定到实际静态图片的承接或身份观察')
    prompt = request['prompt']
    header = material_prompt('',before)
    if not prompt.startswith(header):
        raise ValueError('封存请求与历史操作不匹配')
    labels = {b['label']:b['logical_index'] for b in before['bindings']}
    pattern = '|'.join(re.escape(k) for k in sorted(labels,key=len,reverse=True))
    body = prompt[len(header):]
    previous_body = current_body = ''
    if render_cast(story,after)!=render_cast(story,before) or modeled:
        def compile_body(plan, *, legacy_rhythm=False):
            cast = render_cast(story,plan)
            render_shot = {**shot,'successor_previs':plan['execution'].get('successor_previs')}
            if legacy_rhythm:
                # Archived text had the cast qualities but no per-role timing instruction.
                render_shot['production_slot'] = {k:v for k,v in (shot.get('production_slot') or {}).items()
                                                  if k != 'performance_team'}
            if request['provenance']['prompt_profile']=='policy_safe':
                return compile_policy_safe_prompt(render_shot,storyboard=cast,has_state_reference=True,
                    image_role=request['provenance']['image_role'],reference_count=len(plan['bindings']))
            return compile_normal_provider_prompt(render_shot,cast,has_observed_start=True)
        previous_body = compile_body(before)
        if previous_body:
            frozen = material_prompt(previous_body,before)[len(header):]
            if not body.endswith(frozen) and (shot.get('production_slot') or {}).get('performance_team'):
                previous_body = compile_body(before, legacy_rhythm=True)
                frozen = material_prompt(previous_body,before)[len(header):]
            if not body.endswith(frozen):
                raise ValueError('当前编译器无法无损复原封存的分镜正文')
            body = body[:-len(frozen)]
        # The receipt validates the old body above. A prospective operation
        # goes through today's compiler and its normal pre-submission checks.
        current_body = compile_body(after)
    logical = re.sub(pattern,lambda m:f'Image {labels[m[0]]}',body)
    if material_prompt(logical+previous_body,before)!=prompt:
        raise ValueError('无法无损复原封存请求中的素材定位')
    return material_prompt(logical+current_body,after)


def opening_observation(run,shot):
    sha = (shot.get('blocking_origins') or {}).get('source_sha256')
    if not sha:
        return None
    for path in sorted(run.rglob('*.jpg'),key=lambda p:not p.name.endswith('_lastframe.jpg')):
        if not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==sha:
            return path
    raise ValueError('缺少与已登记开场观察指纹一致的场景帧')


def aligned_comparison(source,returned,frozen,rehearsal,out):
    """Same playback origin and rate for detecting replay. Labels identify the media timelines."""
    command = ['ffmpeg','-v','error','-nostdin','-y']
    labels = ['Previous original','Returned successor','Submitted rehearsal','New local rehearsal']
    filters = []
    for i,media in enumerate((source,returned,frozen,rehearsal)):
        command.extend(['-i',str(media)])
        filters.append(f'[{i}:v]setpts=PTS-STARTPTS,fps=24,scale=480:270:force_original_aspect_ratio=decrease,'
                       f'pad=480:300:(ow-iw)/2:(270-ih)/2,setsar=1,'
                       f"drawtext=text='{labels[i]}  %{{pts}}':x=8:y=275:fontsize=16:fontcolor=white[v{i}]")
    filters.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|480_0|0_300|480_300:shortest=1[screen]')
    subprocess.run([*command,'-filter_complex',';'.join(filters),'-map','[screen]','-an','-c:v','libx264',
                    '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    # This describes same-clock visual similarity; it never decides admission.
    scale = 'setpts=PTS-STARTPTS,fps=24,scale=256:144,setsar=1,format=yuv420p'
    measure = subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(source),'-i',str(returned),
        '-filter_complex',f'[0:v]{scale}[a];[1:v]{scale}[b];[a][b]ssim=shortest=1:stats_file=-',
        '-an','-f','null','-'],check=True,capture_output=True,text=True)
    values = [float(s) for s in re.findall(r'\bAll:([0-9.\-]+)',measure.stdout)]
    if not values:
        raise ValueError('原片共同时间范围内缺少相似度样本')
    return dict(fps=24,comparison_size=[256,144],frames=len(values),
                mean_ssim_by_second=[round(sum(values[i:i+24])/len(values[i:i+24]),4)
                                     for i in range(0,len(values),24)])


def cut_comparison(previous,cut,returned,frozen,revised,out):
    """Play the same selected outgoing second before each incoming take, at native speed."""
    width,height = 480,270
    normalize = (f'fps=24,scale={width}:{height}:force_original_aspect_ratio=decrease,'
                 f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p')
    filters = [f'[0:v]trim=start={max(0.,cut-1.)}:end={cut},setpts=PTS-STARTPTS,{normalize},split=3[a1][a2][a3]']
    args = ['ffmpeg','-v','error','-nostdin','-y']
    for path in (previous,returned,frozen,revised):
        args.extend(['-i',str(path)])
    for i,label in enumerate(('Returned take','Submitted rehearsal','Revised rehearsal'),1):
        filters.extend([f'[{i}:v]setpts=PTS-STARTPTS,{normalize}[b{i}]',
            f"[a{i}][b{i}]concat=n=2:v=1:a=0,pad=480:300:0:0,drawtext=text='{label}  %{{pts}}':"
            f'x=8:y=275:fontsize=16:fontcolor=white[c{i}]'])
    filters.append('[c1][c2][c3]hstack=inputs=3:shortest=1[v]')
    subprocess.run([*args,'-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264',
                    '-crf','19','-movflags','+faststart',str(out)],check=True)


def replay(run, shot_id, out, *, aligned=False):
    if out.exists() or out.is_symlink():
        raise FileExistsError('回放需要新的输出目录')
    shot_file = f'shot_{shot_id:03d}'
    record, request, inputs = submitted_inputs(run, shot_id)
    shot = record['execution_shot']
    submitted = request['provenance']['provider_materials']
    def compile_plan(s):
        return material_plan(inputs,'reference_image',strict_generated=True,execution=execution_intent(s))
    before = compile_plan(shot)
    if plan_evidence(before)!=submitted:
        raise ValueError('回放重建的请求与记录不符')
    generation = list((run/'shots').glob(f'{shot_file}*.mp4'))
    if len(generation)!=1:
        raise ValueError('无法唯一确定本次生成的原片')
    source_sha = submitted['operation']['source']['source_sha256']
    sources = [p for p in (run/'shots').glob('*.mp4') if hashlib.sha256(p.read_bytes()).hexdigest()==source_sha]
    if len(sources)!=1:
        raise ValueError('缺少经指纹匹配的前一段原片')
    reuse = measure_reuse(sources[0],generation[0],submitted['operation']['source']['selected_end_seconds'],
                          shot['duration'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'replay'
        keys,source_of_keys,missing = projection_keys(shot,record['plan'].get('motion_keys'))
        # Only compile a local wire plan. No lease is started and no URLs are published.
        video_reference = submitted['operation'].get('previs_video')
        story = json.loads((run/'storyboard.json').read_text())
        control = prepare_control(shot,keys,stage, hosting='quick_tunnel' if video_reference else None,
                                  cast=story['characters'],reference_images=inputs,
                                  scene_frame=opening_observation(run,shot))
        if not control:
            raise ValueError('原始记录缺少可定位的主体')
        after = compile_plan({**shot,'successor_previs':control})
        new_prompt = recompile_recorded_prompt(request,before,after,shot,story)
        score=control['score']
        cv2.imwrite(str(stage/'keyframes.png'),contact_sheet(score))
        movie = stage/'successor_previs'/(control['sha256']+'.mp4')
        movie.rename(stage/'previs.mp4')
        (stage/'successor_previs').rmdir()
        alignment = None
        if aligned:
            old_sha = shot['successor_previs']['sha256']
            frozen = run/'successor_previs'/(old_sha+'.mp4')
            if (video_fingerprints(before)!=request.get('reference_videos') or old_sha not in request['reference_videos']
                    or hashlib.sha256(frozen.read_bytes()).hexdigest()!=old_sha):
                raise ValueError('原请求和冻结预演指纹不一致')
            alignment = aligned_comparison(sources[0],generation[0],frozen,stage/'previs.mp4',stage/'aligned.mp4')
            if score.get('cut_handoff'):
                cut = shot['motion_match']['cut_seconds']
                cut_comparison(sources[0],cut,generation[0],frozen,stage/'previs.mp4',stage/'cut.mp4')
        report = dict(source_of_keys=source_of_keys,unrecorded_channels=missing,
                      original_replay=reuse,submitted_operation=before['operation'],
                      offline_operation=after['operation'],original_content_sha256=submitted['content_sha256'],
                      compiled_content_sha256=plan_evidence(after)['content_sha256'],
                      compiled_prompt_sha256=hashlib.sha256(new_prompt.encode()).hexdigest(),
                      ordered_video_sha256=video_fingerprints(after) if video_reference else [],control=control)
        report['submitted_video_sha256'] = request.get('reference_videos', [])
        report['compiled_static_observations'] = [{k:b[k] for k in ('logical_index','usage','timestamp',
            'source_sha256','observation_sha256','wire_sha256','media_label','observation')}
            for b in after['bindings'] if b.get('input_class')=='ordinary_static_image']
        if alignment:
            report['originals_same_clock'] = alignment
        (stage/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        stage.rename(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--shot',required=True,type=int)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--aligned',action='store_true',help='同时输出两段原片、真实提交预演和新版预演的原速四画面对照')
    args=parser.parse_args()
    replay(args.run,args.shot,args.output,aligned=args.aligned)
