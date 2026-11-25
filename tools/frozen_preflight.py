"""Inspect the next frozen take through the production compiler with local-only SDK dispatch."""
import hashlib
import json
from pathlib import Path

import httpx
from volcenginesdkarkruntime import Ark

import config
from pipeline.generator import SubmissionInspected, VideoGenerator
from pipeline.readiness import GenerationReadinessError
from pipeline.run_state import RunWorkspace
from pipeline.successor_previs import configured_host
from pipeline.successor_transport import video_fingerprints
from tools.previs_host import prepare_host


async def frozen_preflight(run,shot_id,out, *, renew_host=False):
    from tools.preflight_successor_video import PreflightAPI, verify_original
    workspace = RunWorkspace.resume(run)
    if out.exists():
        raise ValueError('预检报告目录已存在')
    with workspace.execution():
        accepted = workspace.accepted_shot_artifacts()
        ids = [s['shot_id'] for s in workspace.load_storyboard(include_observations=False)['shots']]
        pending = [i for i in ids if i not in accepted]
        if (not pending or pending[0]!=shot_id or workspace.resumable_pending_tasks()
                or any(r.shot_id==shot_id for r in workspace.manifest.paid_take_budget.reservations)
                or any((run/'submission_requests').glob(f'shot_{shot_id:03d}_attempt_*.json'))):
            raise ValueError('请选择尚未提交的下一镜，已提交任务使用原记录')
        shot = json.loads((run/'continuations'/f'shot_{shot_id:03d}.json').read_text())['execution_shot']
        control = shot['successor_previs']
        if (configured_host()!='quick_tunnel' or control.get('transport')!='quick_tunnel'
                or 'fast' not in config.SEEDANCE_MODEL.lower()):
            raise ValueError('本入口需要已冻结的 Fast 临时托管预演')
        sha = control['sha256']
        movie = run/'successor_previs'/(sha+'.mp4')
        lease = prepare_host(movie,sha, renew=renew_host)
        story = json.loads((run/'result_admission.json').read_text())['execution_storyboard']
        async def inspect(actual_id,prompt,materials,images,role,options):
            if (actual_id!=shot_id or options['model']!=config.SEEDANCE_MODEL or not materials
                    or materials['execution']['successor_previs']!={**control,'url':lease['url']}):
                raise GenerationReadinessError('正式请求与冻结预演、已核验租约或模型不符')
            bodies = []
            def intercept(request):
                if bodies or request.method!='POST' or not request.url.path.endswith('/contents/generations/tasks'):
                    raise GenerationReadinessError('预检只能在本地截获一个创建请求')
                bodies.append(json.loads(request.content))
                return httpx.Response(200,json={'id':'preflight'})
            with httpx.Client(transport=httpx.MockTransport(intercept)) as local:
                api = PreflightAPI(Ark(api_key='local-preflight',base_url='https://preflight.invalid/api/v3',
                                       max_retries=0,http_client=local))
                res = await api.generate(prompt=prompt,image_urls=images,image_role=role,
                                         provider_materials=materials,**options)
            if len(bodies)!=1 or res.get('status')!='preflight':
                raise GenerationReadinessError('本地 SDK 提交前核验失败')
            videos = [v for v in bodies[0]['content'] if v['type']=='video_url']
            hashes = video_fingerprints(materials)
            if (hashes.count(sha)!=1 or videos!=[v for v in materials['content'] if v['type']=='video_url']
                    or videos[hashes.index(sha)]['video_url']['url']!=lease['url']):
                raise GenerationReadinessError('SDK 最终视频引用与已核验链接不同')
            refs = []
            for item,digest in zip(videos,hashes,strict=True):
                url = item['video_url']['url']
                size = movie.stat().st_size if digest==sha else verify_original(url,digest)
                refs.append(dict(sha256=digest,bytes=size,https_url_sha256=hashlib.sha256(url.encode()).hexdigest()))
            return dict(shot=shot_id,model=options['model'],operation=materials['operation']['task'],
                        video_references=refs,expires_at=lease['expires_at'],previs_sha256=sha,
                        remote_video_submissions=0,captured_http_requests=1)
        generator = VideoGenerator(str(run),accepted_shot_artifacts=accepted,submission_probe=inspect,
            review_mode='normal' if workspace.options.delivery_mode=='normal' else 'strict')
        try:
            await generator.generate_all(story)
        except SubmissionInspected as done:
            out.mkdir(parents=True,exist_ok=False)
            RunWorkspace._atomic_write_json(out/'preflight.json',done.report)
            return done.report
        raise GenerationReadinessError('未到达冻结镜头的提交边界')
