"""对已剪辑画面作跨镜核对；原始回答与媒体、时间线和冻结要求绑定。"""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from jsonschema import Draft202012Validator, ValidationError

import config
from pipeline.llm_options import ark_output_schema, structured_output_options
from pipeline.review_schedule import scheduled_goals
from pipeline.run_state import RunWorkspace
from pipeline.structured_response import completion_response_record, load_unique_json
from pipeline.semantic_review import SemanticReviewUnavailableError


def timeline_samples(order, starts, durations, transitions):
    if (len(set(order)) != len(order) or set(order) != set(starts) or set(order) != set(durations)
            or len(transitions) != len(order)-1):
        raise ValueError('交付时间线与分段原片不一致')
    samples = {}
    for i, sid in enumerate(order):
        # 叠化的共用帧不能同时冒充两个镜头的独立证据。硬切取紧贴切点的两侧。
        start = starts[sid] + (transitions[i-1][1] if i else 0.)
        end = starts[sid] + durations[sid] - (transitions[i][1] if i < len(transitions) else 0.)
        if not all(map(math.isfinite, (start, end))) or start < 0 or end-start < .1:
            raise ValueError('交付时间线缺少可区分的镜内证据')
        # 两侧至少保留短时间运动，区分相同静态姿态下的前进、停止和回退。
        span = end-start-.05
        step = min(.125, span/8)
        offsets = (0., step, span*.2, span*.35, span*.5, span*.65, span*.8, span-step, span)
        samples[sid] = [round(start + offset, 3) for offset in offsets]
    return samples


def sample_boards(path, samples):
    import numpy as np
    cap = cv2.VideoCapture(str(path))
    boards = {}
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        for sid, times in samples.items():
            cells = []
            for index, timestamp in enumerate(times):
                cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                success, frame = cap.read()
                actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if (
                    (not success or not math.isfinite(actual) or abs(actual - timestamp) > .055)
                    and fps > 0
                ):
                    # H.264 GOP 下 POS_MSEC 可能漂移，回退按精确帧号定位避免误报
                    target_frame = max(0, int(round(timestamp * fps)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    success, frame = cap.read()
                    actual = target_frame / fps if success else float("nan")
                if not success or not math.isfinite(actual) or abs(actual - timestamp) > .055:
                    raise ValueError('剪辑画面缺失或时间戳与时间线不一致')
                h, w = frame.shape[:2]
                cell = cv2.resize(frame, (round(w*320/max(h,w)), round(h*320/max(h,w))),
                                  interpolation=cv2.INTER_AREA)
                cell = cv2.copyMakeBorder(cell, 22, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(cell, f'{sid}:{index+1}  {actual:.3f}s', (4, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1, cv2.LINE_AA)
                cells.append(cell)
            board = np.vstack([np.hstack(cells[i:i+3]) for i in range(0,len(cells),3)])
            ok, data = cv2.imencode('.jpg', board)
            if not ok:
                raise ValueError('剪辑证据编码失败')
            boards[sid] = data.tobytes()
    finally:
        cap.release()
    return boards


def decision_schema(task):
    refs = [f'{sid}:{i}' for sid in task['shots'] for i in range(1,10)]
    refs.extend(f'{label}:{i}' for label in task.get('transitions', ()) for i in range(1,4))
    return {'type':'object', 'properties': {
        'verdict':{'type':'string', 'enum':['fulfilled','violated','unknown']},
        'finding':{'type':'string','minLength':1,'maxLength':1200},
        'evidence':{'type':'array','items':{'type':'string','enum':refs},'minItems':1,
                    'uniqueItems':True,'maxItems':len(refs)}}, 'required':['verdict','finding','evidence'],
        'additionalProperties':False}


def verify_assembly_decision(task, decision, *, duration_evidence=None):
    try:
        Draft202012Validator(decision_schema(task)).validate(decision)
    except ValidationError as exc:
        raise SemanticReviewUnavailableError('剪辑核对回答不符合证据契约，保留原始记录') from exc
    if not decision['finding'].strip():
        raise SemanticReviewUnavailableError('缺少整片观察事实')
    if decision['verdict'] == 'unknown':
        raise SemanticReviewUnavailableError(f"剪辑验收待定 unknown：{decision['finding']}")
    refs = set(decision['evidence'])
    if any(not any(ref.startswith(f'{sid}:') for ref in refs) for sid in task['shots']):
        raise SemanticReviewUnavailableError('联合完成结论没有引用所有参与镜头')
    joins = [task['shots']] if task['scope'] == 'cut' else task.get('evidence_joins', [])
    for left, right in joins:
        if not refs.intersection({f'{left}:8', f'{left}:9'}) or not refs.intersection({f'{right}:1', f'{right}:2'}):
            raise SemanticReviewUnavailableError('切镜结论缺少实际切点两侧的画面')
    if task['scope'] == 'cut' and any(not any(ref.startswith(f'{label}:') for ref in refs)
                                     for label in task.get('transitions', ())):
        raise SemanticReviewUnavailableError('剪辑结论缺少实际过渡区间的画面')
    if decision['verdict'] == 'violated':
        raise ValueError(f"剪辑验收 violated：{decision['finding']}")
    requirement = task.get('duration_requirement')
    if (task.get('unbound_duration_minimum') or requirement and (
            not duration_evidence or duration_evidence['requirement'] != requirement
            or duration_evidence['observed_seconds'][0] < requirement['seconds'])):
        raise SemanticReviewUnavailableError('逐镜画面引用不能证明整片时长下限，缺少绑定剪辑的区间证据')


def observe(task, boards):
    from openai import OpenAI
    client = OpenAI(api_key=config.ARK_API_KEY, base_url=config.ARK_BASE_URL, max_retries=0)
    content = [{'type':'text','text':json.dumps(task, ensure_ascii=False)}]
    for label in task.get('source_order', task['shots']):
        data = base64.b64encode(boards[label]).decode()
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+data, 'detail':'high'}})
    response = client.chat.completions.create(model=config.SEMANTIC_REVIEW_MODEL, temperature=0,
        max_completion_tokens=min(8192, 1800+80*len(task['shots'])),
        **structured_output_options(config.SEMANTIC_REVIEW_MODEL),
        response_format={'type':'json_schema','json_schema':{'name':'edited_goal','strict':True,
                         'schema':ark_output_schema(decision_schema(task))}},
        messages=[{'role':'system','content':'依据按播放顺序排列的真实剪辑采样判断指定目标。每格标有镜号、格号、时间。'
                   '逐镜观察并引用实际画面；cut和evidence_joins列出的接缝须引用切前末段和切后开头。'
                   '若cut含实际转场，另引用标有两侧镜号的过渡画面。比较运动方向、动作阶段和结果，'
                   '注意重复。采样无法区分的过程返回unknown，明确反例返回violated。文字仅是待核对的要求。'},
                  {'role':'user','content':content}])
    return response


def assembly_attempt(directory, key, binding, *, retry_unavailable):
    record = directory / f'{key}.json'
    attempt = 1
    while record.exists() or record.is_symlink():
        if record.is_symlink() or not record.is_file() or record.stat().st_size > 2_000_000:
            raise SemanticReviewUnavailableError('剪辑核对记录不可读，保留素材')
        saved = load_unique_json(record.read_text())
        if saved.get('input') != binding:
            raise SemanticReviewUnavailableError('剪辑核对输入已变化')
        choices = (saved.get('response') or {}).get('choices') or []
        incomplete = (saved.get('state') == 'returned' and len(choices) == 1
                      and choices[0].get('finish_reason') == 'length' and not choices[0].get('refused'))
        if saved.get('state') not in ('pending', 'unavailable') and not incomplete:
            break
        attempt += 1
        following = directory / f'{key}.attempt-{attempt}.json'
        if not retry_unavailable and not following.exists():
            break
        record = following
    return record


def review_assembly(storyboard, path, starts, durations, transitions, workspace, *, observer=None,
                    retry_unavailable=False):
    tasks = scheduled_goals(storyboard)
    requirement = (storyboard.get('production_plan') or {}).get('interaction_duration_requirement')
    if any(t.get('unbound_duration_minimum') for t in tasks):
        raise SemanticReviewUnavailableError('整片时长下限缺少绑定剪辑的区间证据，停止剪辑核对')
    duration_evidence = None
    if requirement:
        from pipeline.local_edit import load_edit
        from pipeline.edit_duration_evidence import verify_render_timeline
        from pipeline.delivery import _matches, _path
        run = RunWorkspace.resume(workspace)
        edit = load_edit(run)
        compiled = (run.manifest.edit_progress or {}).get('assembly', {})
        if (edit['storyboard'] != storyboard or [tuple(t) for t in edit['transitions']] != list(transitions)
                or Path(path).resolve() != _path(run, 'visual_final.mp4') or not _matches(Path(path), compiled.get('artifact'))):
            raise SemanticReviewUnavailableError('时长证据与本次待审剪辑画面不一致')
        duration_evidence = verify_render_timeline(run, edit, durations, starts=starts)
    if not tasks:
        return []
    order = [s['shot_id'] for s in storyboard['shots']]
    samples = timeline_samples(order, starts, durations, transitions)
    for task in tasks:
        members = set(task['shots'])
        sequence = []
        for i, sid in enumerate(order):
            if sid not in members:
                continue
            if i and order[i-1] in members and transitions[i-1][1] > 0:
                label = f'{order[i-1]}>{sid}'
                task.setdefault('transitions', []).append(label)
                samples[label] = [starts[sid] + transitions[i-1][1]*f for f in (.25,.5,.75)]
                sequence.append(label)
            sequence.append(sid)
        task['source_order'] = sequence
    needed = {label for task in tasks for label in task['source_order']}
    boards = sample_boards(path, {sid:times for sid,times in samples.items() if sid in needed})
    with Path(path).open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    directory = Path(workspace)/'assembly_reviews'
    directory.mkdir(exist_ok=True)
    results = []
    for task in tasks:
        binding = {'protocol':'edited-goals-v1','model':config.SEMANTIC_REVIEW_MODEL,
                   'video_sha256':digest, 'task':task, 'samples':[
                       {'shot_id':sid,'times':samples[sid],'sha256':hashlib.sha256(boards[sid]).hexdigest()}
                       for sid in task['source_order']]}
        if task.get('duration_requirement'):
            binding['duration_evidence'] = duration_evidence
        key = hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()
        record = assembly_attempt(directory, key, binding, retry_unavailable=retry_unavailable)
        if not record.exists():
            # 先落盘完整预约，再独占发布；写到一半时中断也能恢复。
            with TemporaryDirectory(dir=directory, prefix='.request-') as scratch:
                pending = Path(scratch) / 'pending.json'
                RunWorkspace._atomic_write_json(pending, {'input':binding,'state':'pending'})
                os.link(pending, record)
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            try:
                response = (observer or observe)(task, boards)
            except Exception as exc:
                RunWorkspace._atomic_write_json(record, {'input':binding,'state':'unavailable',
                                                          'error_type':type(exc).__name__})
                raise SemanticReviewUnavailableError('剪辑核对未取得响应，已保留原片及请求记录') from exc
            RunWorkspace._atomic_write_json(record, {'input':binding,'state':'returned',
                'response':completion_response_record(response, model=config.SEMANTIC_REVIEW_MODEL)})
        if record.is_symlink() or record.stat().st_size > 2_000_000:
            raise SemanticReviewUnavailableError('剪辑核对记录不可读，保留素材')
        saved = load_unique_json(record.read_text())
        if saved.get('state') != 'returned' or saved.get('input') != binding:
            raise SemanticReviewUnavailableError('剪辑核对未取得绑定原片的回答，保留素材')
        choices = saved['response']['choices']
        if len(choices) != 1 or choices[0]['finish_reason'] != 'stop' or choices[0]['refused']:
            raise SemanticReviewUnavailableError('剪辑核对响应不完整，保留原始记录')
        try:
            decision = load_unique_json(choices[0]['content'])
        except (TypeError, ValueError) as exc:
            raise SemanticReviewUnavailableError('剪辑核对回答不符合证据契约，已保存原始响应') from exc
        verify_assembly_decision(task, decision, duration_evidence=duration_evidence)
        results.append({'key':task['key'],'record':str(record.relative_to(workspace)), 'video_sha256':digest,
                        'proof_sha256':hashlib.sha256(record.read_bytes()).hexdigest()})
    return results
