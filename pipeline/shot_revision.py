"""Start a separately budgeted suffix of a frozen production without editing its parent."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from pipeline.fs_utils import sha256_file as digest
from pipeline.models import RunManifest, RunOptions, ShotRevision, ShotStatus, ShotTaskState
from pipeline.presentation_media import resolve_presentation


def local(root, path):
    path = Path(path)
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file():
        raise ValueError('继承素材必须是工作区中的常规文件')
    return path


def verify_retained(workspace, accepted):
    revision = workspace.manifest.revision
    if digest(local(workspace.path, workspace.path/'storyboard.json')) != revision.storyboard_sha256:
        raise ValueError('新轮次的冻结分镜已变化')
    for key, expected in revision.retained.items():
        shot = accepted.get(int(key))
        if not shot or digest(local(workspace.path, shot['local_path'])) != expected['video']:
            raise ValueError(f'继承镜头 {key} 的已验收原片缺失或变化')
        proof = workspace.path/'semantic_reviews'/(expected['presentation']+'.json')
        if digest(local(workspace.path, proof)) != expected['review']:
            raise ValueError(f'继承镜头 {key} 的审查记录已变化')


def copy_inputs(root, dest, prefixes, hashes):
    def copy(path):
        source = local(root, path)
        target = dest/source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    names = {'storyboard.json', 'execution_storyboard.json', 'result_admission.json',
             'visual_asset_binding.json', 'visual_assets.json', 'identity_reference_policy.json',
             'motion_preparation.json', 'authorship.json', 'authored_input.json'}
    for path in root.iterdir():
        if path.name in names or (path.suffix == '.json' and path.name.startswith(('planning_', 'scene_binding_'))):
            copy(path)
    for directory in ('visual_assets', 'motion_previs', 'reference_views', 'spatial_guidance', 'anchors'):
        for path in (root/directory).rglob('*'):
            if path.is_file() and not path.is_symlink():
                copy(path)
    # Copy only canonical or retained-shot character reference observations (never rejected/redone shots)
    char_refs_dir = root / 'character_refs'
    if char_refs_dir.is_dir():
        from pipeline.sealed_receipt import read_sealed_json
        for path in char_refs_dir.rglob('*'):
            if not path.is_file() or path.is_symlink() or path.name.endswith('.material.json'):
                continue
            rel_parts = path.relative_to(char_refs_dir).parts
            if len(rel_parts) >= 2 and rel_parts[0] == 'observations':
                if rel_parts[1] not in hashes:
                    continue
            mat_path = Path(str(path) + '.material.json')
            if mat_path.is_file():
                try:
                    mat_record = read_sealed_json(mat_path)
                    if mat_record.get('video_sha256') not in hashes:
                        continue
                except Exception:
                    continue
                copy(path)
                copy(mat_path)
            elif len(rel_parts) == 1:
                copy(path)
    for shot_id in prefixes:
        stem = f'shot_{shot_id:03d}'
        for folder, pattern in [('shots',stem+'.*'), ('shots',stem+'_*'),
                                ('submission_requests',stem+'_attempt_*.json'),
                                ('submission_results',stem+'_attempt_*.json'), ('continuations',stem+'.json')]:
            for path in (root/folder).glob(pattern):
                if path.is_file():
                    copy(path)
        cont_file = root / 'continuations' / f'{stem}.json'
        if cont_file.is_file():
            try:
                cont_data = json.loads(local(root, cont_file).read_text())
                previs_sha = ((cont_data.get('successor_previs') if isinstance(cont_data, dict) else None) or {}).get('sha256')
                if isinstance(previs_sha, str) and len(previs_sha) == 64:
                    previs_mp4 = root / 'successor_previs' / f'{previs_sha}.mp4'
                    if previs_mp4.is_file():
                        copy(previs_mp4)
            except (OSError, ValueError, TypeError):
                pass
    for path in (root/'presentations').glob('*.json'):
        data = json.loads(local(root,path).read_text())
        if data['identity']['shot_id'] in prefixes:
            copy(path)
            if data['mode'] == 'crop':
                copy(path.with_suffix('.mp4'))
    for path in (root/'semantic_reviews').rglob('*.json'):
        if (path.name.split('.')[0] in hashes or path.parent.name in hashes or
                (path.parent.name=='support' and
                 json.loads(local(root,path).read_text())['input']['video_hash'] in hashes)):
            copy(path)


def prepare_revision(parent_path, first, limit):
    from pipeline.run_state import RunWorkspace
    parent = RunWorkspace.resume(parent_path)
    root = parent.path
    with parent.execution():
        if parent.options.delivery_mode == 'preview':
            raise ValueError('预览工作区缺少内容验收')
        parent.ensure_recoverable_submissions()
        if any(r.status not in {'reconciled','released'} for r in parent.manifest.paid_take_budget.reservations):
            raise ValueError('父运行仍有未结算的提交')
        for task in parent.manifest.shots.values():
            if task.pending_task:
                settled = any(r.shot_id==task.shot_id and r.provider_task_id==task.pending_task.task_id
                              and r.status=='reconciled' for r in parent.manifest.paid_take_budget.reservations)
                if not settled:
                    raise ValueError('父运行仍有未结算的远端任务')
        story = parent.load_storyboard(include_observations=False)
        ids = [s['shot_id'] for s in story['shots']]
        if type(first) is not int or first not in ids or type(limit) is not int or limit <= 0:
            raise ValueError('镜头编号或新增额度无效')
        n = ids.index(first)
        if limit < len(ids)-n:
            raise ValueError('本轮额度不足以完成指定镜头至片尾')
        accepted = parent.accepted_shot_artifacts()
        retained = {}
        hashes = set()
        for shot in story['shots'][:n]:
            k = shot['shot_id']
            take = accepted.get(k)
            state = parent.manifest.shots[str(k)]
            if (not take or state.status!=ShotStatus.success or take['acceptance_policy'] not in
                    {'semantic_reviewed', 'reviewed_with_warnings'}):
                raise ValueError(f'镜头 {k} 缺少可继承的已验收结果')
            video = local(root,take['local_path'])
            if video.parent != root/'shots' or Path(state.local_path or '').is_absolute():
                raise ValueError('继承原片必须使用工作区内可恢复的相对路径')
            presented = local(root,resolve_presentation(str(video),shot,root))
            raw, view = digest(video), digest(presented)
            proof = local(root,root/'semantic_reviews'/(view+'.json'))
            if json.loads(proof.read_text()).get('video_hash') != view:
                raise ValueError(f'镜头 {k} 的审查与原片不匹配')
            retained[str(k)] = dict(video=raw, presentation=view, review=digest(proof))
            hashes.update((raw,view))
        revision = ShotRevision(parent_run_id=parent.manifest.run_id, from_shot=first,
                                storyboard_sha256=digest(local(root,root/'storyboard.json')), retained=retained)
        target = root.with_name(f'{root.name}-from-{first:03d}')
        options = RunOptions.model_validate({**parent.options.model_dump(), 'take_policy':'single_pass',
                                             'paid_take_budget':limit})
        if target.is_symlink():
            raise ValueError('新轮次路径无效')
        if target.exists():
            existing = RunWorkspace.resume(target)
            if existing.manifest.revision != revision or existing.options != options:
                raise ValueError('已有轮次与此次继承来源或额度不一致')
            return target
        with TemporaryDirectory(dir=root.parent, prefix='.shot-revision-') as temp:
            stage = Path(temp)/'run'
            stage.mkdir(mode=0o700)
            copy_inputs(root, stage, ids[:n], hashes)
            now = datetime.now(timezone.utc).isoformat()
            manifest = RunManifest(run_id=target.name, options=options, created_at=now, updated_at=now,
                revision=revision, shots={str(k):parent.manifest.shots[str(k)].model_copy(deep=True)
                                          if str(k) in retained else ShotTaskState(shot_id=k) for k in ids})
            manifest.paid_take_budget.estimated_takes = len(ids)-n
            workspace = RunWorkspace(stage,manifest)
            workspace._save_manifest()
            workspace.accepted_shot_artifacts()
            stage.rename(target)
        return target
