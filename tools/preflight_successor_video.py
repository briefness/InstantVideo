"""Exercise the Fast wire path with live media and an in-process-only Ark HTTP transport."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from volcenginesdkarkruntime import Ark

import config
from pipeline.provider_materials import material_plan, plan_evidence
from pipeline.provider_operation import execution_intent, operation_prefix
from pipeline.readiness import ensure_provider_submission_ready
from pipeline.successor_previs import archived_keys, configured_host, prepare_control
from pipeline.successor_transport import submission_materials, video_fingerprints
from tools.replay_successor_previs import opening_observation, recompile_recorded_prompt, submitted_inputs
from tools.seedance_api import SeedanceAPI


class PreflightAPI(SeedanceAPI):
    def __init__(self, client):
        self.ark_client = client

    async def _poll_ark(self, task_id, timeout):
        return {'status':'preflight'}  # the transport never creates a task


def verify_original(url, sha):
    calculated = hashlib.sha256()
    size = 0
    try:
        with httpx.stream('GET',url,follow_redirects=False,timeout=20) as response:
            if response.status_code != 200:
                raise ValueError(f'官方原片读取失败（HTTP {response.status_code}）')
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > 200_000_000:
                    raise ValueError('官方原片超出 Fast 输入容量')
                calculated.update(chunk)
    except httpx.HTTPError:
        raise ValueError('官方原片公网读回失败') from None
    if calculated.hexdigest()!=sha:
        raise ValueError('官方原片读回指纹不符')
    return size


async def preflight(run, shot_id, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError('预检需要新的输出目录')
    host = configured_host()
    if not host:
        raise ValueError('双视频预检需要配置预演托管')
    record, old, images = submitted_inputs(run, shot_id)
    if old['model'] != config.SEEDANCE_MODEL or 'fast' not in old['model'].lower():
        raise ValueError('已提交请求与当前 Fast 配置不匹配')
    shot = record['execution_shot']
    role = old['provenance']['image_role']
    before = material_plan(images,role,strict_generated=True,execution=execution_intent(shot))
    if plan_evidence(before)!=old['provenance']['provider_materials']:
        raise ValueError('原请求的素材与封存记录不符')
    old_prefix = operation_prefix(before['operation'])
    if not old['prompt'].startswith(old_prefix):
        raise ValueError('原分镜请求的素材指令不匹配')
    story = json.loads((run/'result_admission.json').read_text())['execution_storyboard']
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)
        keys = record['plan'].get('motion_keys')
        prior = shot.get('successor_previs') or {}
        timeline = prior.get('score',{}).get('render_operation') in ('successor_timeline','modeled_successor')
        control = prepare_control(shot, archived_keys(shot) if keys is None else keys, root, hosting=host,
                                  cast=story['characters'],reference_images=images,
                                  scene_frame=opening_observation(run,shot) if timeline else None,
                                  cached=prior if timeline else None)
        if not control:
            raise ValueError('本镜缺少可用于双视频验证的走位预演')
        if timeline and control['sha256']!=prior['sha256']:
            raise ValueError('回查时预演与正式提交记录不符')
        execution = execution_intent({**shot,'successor_previs':control})
        with submission_materials(images,role,execution,root,strict_generated=True) as wire:
            prompt = recompile_recorded_prompt(old,before,wire,shot,story)
            options = {k:old[k] for k in ('duration','ratio','model','resolution','generate_audio','return_last_frame')}
            ensure_provider_submission_ready(prompt,shot,story,prompt_profile=old['provenance']['prompt_profile'],
                model=old['model'],resolution=old['resolution'],duration=old['duration'])
            payloads = []
            def capture(request):
                if request.method!='POST' or not request.url.path.endswith('/contents/generations/tasks') or payloads:
                    raise ValueError('SDK 请求未命中唯一创建任务的本地截获点')
                payloads.append(json.loads(request.content))
                return httpx.Response(200, json={'id':'preflight'})
            with httpx.Client(transport=httpx.MockTransport(capture)) as transport:
                client = Ark(api_key='local-preflight',base_url='https://preflight.invalid/api/v3',
                             max_retries=0,http_client=transport)
                result = await PreflightAPI(client).generate(prompt=prompt, image_urls=images, image_role=role,
                                                            provider_materials=wire, **options)
            if result.get('status')!='preflight' or len(payloads)!=1:
                raise ValueError('SDK 未完成双视频请求序列化')
            body = payloads[0]
            videos = [v for v in body['content'] if v['type']=='video_url']
            hashes = video_fingerprints(wire)
            source = before['operation']['source']['source_sha256']
            archived_videos = [v for v in before['content'] if v['type']=='video_url']
            previous_plate = before['operation'].get('previs_video')
            originals = [v for i,v in enumerate(archived_videos,1) if f'视频{i}'!=previous_plate]
            plate = control['sha256']
            modeled = wire['operation']['task']=='animate_rehearsal'
            if ((hashes!=[plate] if modeled else not (2<=len(videos)<=3 and source in hashes))
                    or videos!=[x for x in wire['content'] if x['type']=='video_url']
                    or any(v['role']!='reference_video' for v in videos) or body['model']!=old['model']
                    or hashes.count(plate)!=1
                    or [v for v,sha in zip(videos,hashes,strict=True) if sha!=plate]!=originals
                    or videos[hashes.index(plate)]['video_url']['url']!=wire['execution']['successor_previs']['url']):
                raise ValueError('最终请求缺少匹配的双视频引用')
            sizes = {sha:verify_original(v['video_url']['url'],sha) for v,sha in zip(videos,hashes,strict=True)
                     if sha!=plate}
            sizes[plate]=(root/'successor_previs'/(plate+'.mp4')).stat().st_size
            refs = [{'role':v['role'], 'type':v['type'], 'sha256':sha,'bytes':sizes[sha],
                     'https_url_sha256':hashlib.sha256(v['video_url']['url'].encode()).hexdigest()}
                    for v,sha in zip(videos,hashes,strict=True)]
            report = dict(model=body['model'],shot=shot_id,duration=body['duration'],video_references=refs,
                          reference_seconds=wire['video_duration'],wire_content_types=[x['type'] for x in body['content']],
                          sdk_body_sha256=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest(),
                          source_of_keys='archived_geometry' if keys is None else 'authored',
                          captured_http_requests=len(payloads),remote_video_submissions=0)
        stage=root/'report'
        stage.mkdir()
        (stage/'preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        stage.rename(out)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--shot',required=True,type=int)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--frozen',action='store_true',help='核验当前工作区未提交的冻结镜头，保留同一托管链接供正式恢复')
    parser.add_argument('--renew-host', action='store_true', help='为尚未提交的同一冻结预演重新取得并核验公网地址')
    args=parser.parse_args()
    try:
        from tools.frozen_preflight import frozen_preflight
        submitted = list((args.run/'submission_requests').glob(f'shot_{args.shot:03d}_attempt_*.json'))
        if args.frozen or args.renew_host or not submitted:
            check = frozen_preflight(args.run.resolve(), args.shot, args.output, renew_host=args.renew_host)
        else:
            check = preflight(args.run.resolve(), args.shot, args.output)
        print(json.dumps(asyncio.run(check),ensure_ascii=False))
    except (ValueError,OSError) as exc:
        parser.exit(2,f'提交前验证停止：{exc}\n')
