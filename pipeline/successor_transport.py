"""Deliver planned pixels separately from historical identity/state references."""
import base64
import re
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from pipeline.errors import GenerationReadinessError
from pipeline.motion_matching import digest
from pipeline.successor_previs import LEGACY_VERSION, PERFORMANCE_VERSION, VERSION
from tools.blocking_animatic import COLOR_NAMES, contact_sheet
from tools.reference_video_url import validate_public_video_url, verify_reference_video_url


MANAGED_TRANSPORTS = ('quick_tunnel', 'object_storage')


def edits_rehearsal(control):
    return bool(control and (control.get('url') or control.get('transport') in MANAGED_TRANSPORTS)
                and control['score'].get('render_operation') in ('edit_previs','successor_timeline'))


def video_fingerprints(plan):
    """Derive the ledger from the same media ordinals as the serialized content."""
    labels = {b['media_label']:b['source_sha256'] for b in plan['bindings'] if b.get('media_type')=='video_url'}
    labels[plan['operation']['previs_video']] = plan['execution']['successor_previs']['sha256']
    count = sum(item['type']=='video_url' for item in plan['content'])
    if labels.keys()!={f'视频{i}' for i in range(1,count+1)}:
        raise GenerationReadinessError('视频编号与已登记素材不一致')
    return [labels[f'视频{i}'] for i in range(1,count+1)]


def bind_control(plan, operation, control, match, role, *, live):
    score = control['score']
    if (not match or score.get('version') not in {LEGACY_VERSION,PERFORMANCE_VERSION,VERSION} or score['origin']!=match['source_sha256'] or control['score_sha256']!=digest(score)
            or score['duration']!=match['rhythm']['duration'] or not re.fullmatch('[a-f0-9]{64}',control['sha256'])):
        raise GenerationReadinessError('预演来源或时长与当前续拍不一致')
    url = control.get('url')
    transport = control.get('transport')
    allow_query = transport == 'object_storage'
    if url or transport in MANAGED_TRANSPORTS:
        if url:
            parts = (
                validate_public_video_url(url, allow_query=True)
                if allow_query
                else validate_public_video_url(url)
            )
            if parts.path.rsplit('/',1)[-1] != control['sha256']+'.mp4':
                raise GenerationReadinessError('动态预演地址与内容指纹不符')
        elif live:
            raise GenerationReadinessError('动态预演尚未取得公网地址；未提交')
        seconds = plan['video_duration'] + score['duration']
        count = sum(item['type']=='video_url' for item in plan['content'])
        modeled = score.get('render_operation')=='modeled_successor'
        state = operation.get('source') or {}
        if modeled and (count or role!='reference_image' or state.get('source_sha256')!=score['origin']
                or any(b.get('source_sha256')==control['sha256'] for b in plan['bindings'])
                or not 2<=score['duration']<=15 or not score.get('scene_plate')
                or not score.get('beats')):
            raise GenerationReadinessError('建模续拍的独立动作、起始观察或表演映射不完整')
        if count>=3 or seconds>15 or role=='first_frame' or (transport in MANAGED_TRANSPORTS and
                not modeled and
                not any(b.get('source_sha256')==score['origin'] and b.get('media_type')=='video_url'
                        for b in plan['bindings'])):
            raise GenerationReadinessError('上一镜原件与动态预演合用超出 Fast 素材通道；未提交')
        if live:
            if allow_query:
                verify_reference_video_url(url, control['sha256'], allow_query=True)
            else:
                verify_reference_video_url(url, control['sha256'])
        item = {'type':'video_url','video_url':{'url':url or 'previs:'+control['sha256']},'role':'reference_video'}
        if modeled or edits_rehearsal(control):
            marks = score['performer_marks']
            source = state
            state_type = 'image_url' if modeled else 'video_url'
            if (not any(b.get('media_type')==state_type and b.get('source_sha256')==score['origin']
                        and b.get('media_label')==source.get('media_label') for b in plan['bindings'])
                    or set(marks)!=set(score['bodies'])
                    or sorted(marks.values())!=list(range(len(marks)))):
                raise GenerationReadinessError('预演编辑缺少承接来源或表演主体映射')
            plan['content'].insert(0,item)
            terminal = operation.get('terminal_selection',operation['task']=='extend_after')
            timeline = score['render_operation']=='successor_timeline'
            task = ('extend_after' if terminal else 'generate_successor') if timeline else 'edit_previs'
            if modeled:
                source['selected_end_seconds'] = match['cut_seconds']
                operation.update(version='provider-operation-v6',task='animate_rehearsal',transport_control='reference_video')
            else:
                operation.update(version='provider-operation-v5' if timeline else 'provider-operation-v4',
                                 task=task,transport_control='semantic_reference' if task=='generate_successor' else 'prompt_dispatch')
            operation.update(previs_video='视频1',performer_marks={
                                 name:COLOR_NAMES[i%len(COLOR_NAMES)]+'色'+(f'{i+1}号' if len(marks)>len(COLOR_NAMES) else '')
                                 for name,i in marks.items()})
            if modeled or timeline:
                operation['timeline'] = dict(source_cut_seconds=source.get('selected_end_seconds'),
                    observed_seconds=source['timestamp'],new_range_seconds=[0,score['duration']],
                    action_and_camera=operation['previs_video'],prior_state=source['media_label'])
        else:
            plan['content'].append(item)
            operation['previs_video'] = f'视频{count+1}'
        plan['video_duration'] = seconds
    else:
        if operation.get('motion_match_transport') != 'reference_image':
            raise GenerationReadinessError('没有容纳动态预演关键帧的参考图通道；未提交')
        item = plan['content'][-1]['image_url']
        head,payload=item['url'].split(',',1)
        guide=cv2.imdecode(np.frombuffer(base64.b64decode(payload,validate=True),np.uint8),cv2.IMREAD_COLOR)
        sheet = contact_sheet(score)
        width = guide.shape[1]
        sheet = cv2.resize(sheet,(width,round(sheet.shape[0]*width/sheet.shape[1])),interpolation=cv2.INTER_AREA)
        combined = np.vstack((guide,sheet))
        height,width = combined.shape[:2]
        padding = max(0, int(np.ceil(height * .4)) - width)
        combined = cv2.copyMakeBorder(combined,0,0,padding//2,padding-padding//2,cv2.BORDER_CONSTANT)
        if max(combined.shape[:2])>6000:
            factor = 6000/max(combined.shape[:2])
            combined = cv2.resize(combined,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        ok,png=cv2.imencode('.png',combined)
        if not ok:
            raise GenerationReadinessError('预演关键帧图编码失败')
        item['url'] = head+','+base64.b64encode(png).decode('ascii')
        operation['previs_frames'] = operation['motion_guide']


@contextmanager
def submission_materials(images, role, execution, root, *, strict_generated):
    """Validate fixed operands, lease moving pixels, then compile the real wire operands."""
    from pipeline.provider_materials import material_plan
    from pipeline.successor_previs import configured_host
    from tools.previs_host import hosted_movie
    control = execution.get('successor_previs')
    transport = (control or {}).get('transport')
    managed = transport in MANAGED_TRANSPORTS
    if execution.get('motion_match') and not managed and not (control or {}).get('url') and configured_host() in MANAGED_TRANSPORTS:
        raise GenerationReadinessError('历史续拍未冻结动态视频托管；请从该镜头新开正式运行以保留原记录')
    if not managed:
        yield material_plan(images, role, live=True, strict_generated=strict_generated, execution=execution)
        return
    control = {**control, 'transport': transport}
    execution = {**execution, 'successor_previs': control}
    planned = material_plan(images, role, strict_generated=strict_generated, execution=execution)
    if not planned or not planned['operation'].get('previs_video'):
        raise GenerationReadinessError('续拍缺少可核验的原片来源或动态预演')
    sha = control['sha256']
    local_movie = Path(root) / 'successor_previs' / (sha + '.mp4')
    if transport == 'object_storage':
        from tools.object_storage import upload_and_presign
        try:
            uploaded = upload_and_presign(local_movie)
            if uploaded.get('sha256') != sha:
                raise ValueError('上传预演文件指纹与冻结记录不一致')
            bound = {**execution, 'successor_previs': {**control, 'url': uploaded['url']}}
            wire = material_plan(images, role, strict_generated=strict_generated, execution=bound, live=True)
        except Exception as exc:
            if isinstance(exc, GenerationReadinessError):
                raise
            raise GenerationReadinessError(f'对象存储预演上传或预检失败：{exc}') from exc
        yield wire
        return
    with hosted_movie(local_movie, sha) as url:
        bound = {**execution,'successor_previs':{**control,'url':url}}
        try:
            wire = material_plan(images, role, strict_generated=strict_generated, execution=bound, live=True)
        except (ValueError, OSError) as exc:
            raise GenerationReadinessError(f'续拍素材提交预检失败：{exc}') from exc
        yield wire
