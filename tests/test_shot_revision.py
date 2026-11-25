import json
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace

import pytest

from pipeline.orchestrator import VideoPipeline
from pipeline.run_state import PaidTakeBudgetExhaustedError, RunWorkspace
from pipeline.shot_revision import prepare_revision
from test_full_production_flow import completion
from test_scheduled_production_flow import scheduled_services


@pytest.mark.asyncio
@pytest.mark.parametrize(('mode','topic'), [('normal','货物交接'),('reviewed','双人舞')])
async def test_revision_of_completed_run_keeps_prefix_and_limits_suffix(scheduled_services, mode, topic):
    brief, services = scheduled_services(topic)
    pipeline = VideoPipeline(resolution='480p',platforms=['youtube'],delivery_mode=mode,
                             take_policy='single_pass',paid_take_budget=3)
    await pipeline.run(brief)
    child = prepare_revision(pipeline.workspace,3,1)
    workspace = RunWorkspace.resume(child)
    assert set(workspace.accepted_shot_artifacts())=={1,2}
    for inherited in (1,2):
        with pytest.raises(PaidTakeBudgetExhaustedError):
            workspace.check_paid_take(inherited)
    reservation = workspace.reserve_paid_take(3)
    assert reservation=='3:1'
    assert prepare_revision(pipeline.workspace,3,1)==child
    with pytest.raises(PaidTakeBudgetExhaustedError):
        RunWorkspace.resume(child).reserve_paid_take(3)
    with pytest.raises(RuntimeError,match='提交结果尚未确认'):
        prepare_revision(child,3,1)
    assert len(services.submissions)==3


@pytest.mark.asyncio
async def test_offline_revision_uses_reviewed_prefix_and_new_request(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1]/'output/20261119_131931_947424'
    if not (source/'shots/shot_002.mp4').is_file():
        pytest.skip('private production record')
    parent = tmp_path/'parent'
    shutil.copytree(source,parent)
    before = (parent/'run_manifest.json').read_bytes()
    with pytest.raises(ValueError,match='额度不足'):
        prepare_revision(parent,2,2)
    child = prepare_revision(parent,2,3)
    assert child == prepare_revision(parent,2,3)
    assert not (child/'shots/shot_002.mp4').exists()
    workspace = RunWorkspace.resume(child)
    assert workspace.options.delivery_mode=='normal' and not workspace.manifest.paid_take_budget.reservations
    with pytest.raises(PaidTakeBudgetExhaustedError):
        workspace.check_paid_take(1)

    def offline(*args, **kwargs):
        pytest.fail('unexpected provider call during offline revision')
    monkeypatch.setattr(socket.socket,'connect',offline)
    raw = json.loads(next((parent/'continuations/responses/shot_002').glob('*.json')).read_text())
    class BeforePayment(BaseException):
        pass
    def stop(ws, shot_id):
        ws.check_paid_take(shot_id)
        assert shot_id==2
        raise BeforePayment()
    monkeypatch.setattr(RunWorkspace,'reserve_paid_take',stop)
    monkeypatch.setattr('pipeline.semantic_review.OpenAI',offline)
    def plan(**kw):
        from pipeline.successor_previs import archived_keys
        archived = json.loads((parent/'continuations/shot_002.json').read_text())['execution_shot']
        proposal = json.loads(raw['response']['choices'][0]['content'])
        # Offline transport for a new planning protocol; the recorded response remains immutable.
        proposal['motion_keys'] = archived_keys(archived)
        return completion(proposal)
    monkeypatch.setattr('pipeline.continuation.OpenAI', lambda **kw: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=plan))))
    from pipeline import provider_materials
    receipt = json.loads(provider_materials.receipt_path(parent/'shots/shot_001.mp4').read_text())
    monkeypatch.setattr(provider_materials,'time',SimpleNamespace(time=lambda:receipt['created_at']+900))
    with pytest.raises(BeforePayment):
        await VideoPipeline.from_workspace(child).run()
    plan = json.loads((child/'submission_requests/shot_002_attempt_001.json').read_text())
    assert plan['provenance']['provider_materials']['operation']['guide_scope']=='authored_timeline'
    assert plan['provenance']['provider_materials']['operation']['previs_frames']
    assert plan['model']==receipt['model'] and (parent/'run_manifest.json').read_bytes()==before
    assert not RunWorkspace.resume(child).manifest.paid_take_budget.reservations
    with pytest.raises(ValueError,match='额度不一致'):
        prepare_revision(parent,2,4)
    (child/'shots/shot_001.mp4').write_bytes(b'changed')
    with pytest.raises(ValueError,match='原片缺失或变化'):
        RunWorkspace.resume(child).accepted_shot_artifacts()
